"""Compare ES-MoE parameter groups using cached frozen teacher activations and development AP."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.suite import collect_environment
from scripts.evaluate_router_choices import RouterChoice, supported_layers
from scripts.finetune_sparse_detector import verify_manifest
from scripts.sparse_kd_losses import feature_distillation
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset

GROUPS = {"router": ("routing",), "experts": ("experts",), "joint": ("routing", "experts")}
LAYER = "model.12"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def cache_features(model, block, loader, device):
    """Share exact paired inputs and targets across arms because all preceding layers are frozen."""
    pairs = []

    def capture(module, inputs, output):
        pairs.append((inputs[0].clone(), output.clone()))

    handle = block.register_forward_hook(capture)
    try:
        for batch in loader:
            model(batch["img"].to(device).float() / 255)
    finally:
        handle.remove()
    if len(pairs) != len(loader):
        raise RuntimeError("expected one target invocation per batch")
    return tuple(torch.cat(items) for items in zip(*pairs))


def fit(block, features, targets, orders, arm, batch):
    """Optimize a fresh copy with the same Top-2 execution policy as validation."""
    student = copy.deepcopy(block).eval().requires_grad_(False)
    groups = GROUPS[arm]
    for name in groups:
        getattr(student, name).requires_grad_(True)
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=1e-4)
    history = []
    with RouterChoice(student, "native_top2") as routing:
        routing.active = True
        for order in orders:
            losses = []
            for ids in order.split(batch):
                optimizer.zero_grad(set_to_none=True)
                loss = feature_distillation(student(features[ids]), targets[ids])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 10.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.detach())
            history.append(float(torch.stack(losses).mean()))
        counts = routing.summary()
    if counts["router_samples"] != len(orders) * len(features) or counts["executed_experts_per_sample"] != 2:
        raise RuntimeError("unexpected training execution budget")
    original = block.state_dict()
    changed = [k for k, v in student.state_dict().items() if not torch.equal(v, original[k])]
    allowed = {k for k, p in student.named_parameters() if p.requires_grad}
    if not set(changed) <= allowed or {k.split(".")[0] for k in changed} != set(groups):
        raise RuntimeError(f"unexpected parameter updates: {changed}")
    return student, {
        "changed": changed,
        "trainable": sum(p.numel() for p in params),
        "losses": history,
        "routing": counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    path = args.dataset / "manifest.json"
    manifest = json.loads(path.read_text())
    verify_manifest(manifest)
    data = check_det_dataset(str(args.dataset / "dev.yaml"), autodownload=False)
    cfg = get_cfg(overrides={"imgsz": 320, "task": "detect", "rect": False})
    dataset = build_yolo_dataset(cfg, str(args.dataset / "train.txt"), 4, data, mode="val", rect=False)
    if len(dataset) != 512 or set(dataset.im_files) != {r["image"] for r in manifest["splits"]["train"]}:
        raise ValueError("expected frozen 512-image training split")
    args.output.mkdir(parents=True)
    report = {
        "weights_sha256": sha(args.weights),
        "manifest_sha256": sha(path),
        "script_sha256": sha(Path(__file__)),
        "environment": collect_environment(),
        "arms": GROUPS,
        "seeds": [42, 43],
        "epochs": 6,
        "batch": 4,
        "lr": 1e-4,
        "selection": "highest mean development AP across both seeds",
        "runs": {},
    }

    def save():
        temp = args.output / "report.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False, default=str))
        temp.replace(args.output / "report.json")

    save()
    model = YOLO(str(args.weights)).model.to(args.device).float().eval().requires_grad_(False)
    block = supported_layers(model)[LAYER]
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, collate_fn=dataset.collate_fn)
    features, targets = cache_features(model, block, loader, args.device)
    print("Cached", features.shape, flush=True)
    candidates = []
    for seed in report["seeds"]:
        generator = torch.Generator().manual_seed(seed)
        orders = [torch.randperm(len(dataset), generator=generator) for _ in range(6)]
        for arm in GROUPS:
            name = f"{arm}_{seed}"
            student, stats = fit(block, features, targets, orders, arm, 4)
            state = {k: v.cpu() for k, v in model.state_dict().items()}
            state.update({f"{LAYER}.{k}": v.cpu() for k, v in student.state_dict().items()})
            candidate = args.output / f"{name}.state.pt"
            torch.save({"state_dict": state, "layer": LAYER, "policy": "native_top2"}, candidate)
            candidates.append(candidate)
            report["runs"][name] = dict(**stats, state_sha256=sha(candidate))
            save()
            print(name, stats["losses"], flush=True)
    command = [
        sys.executable,
        str(ROOT / "scripts/evaluate_sparse_checkpoints.py"),
        "--weights",
        str(args.weights),
        "--data",
        str(args.dataset / "dev.yaml"),
        "--max-images",
        "128",
        "--device",
        args.device,
        "--output",
        str(args.output / "dev"),
        "--candidates",
        *map(str, candidates),
    ]
    subprocess.run(command, check=True)
    dev = json.loads((args.output / "dev/report.json").read_text())
    if {Path(r["image"]).name for r in dev["data"]} != {Path(r["image"]).name for r in manifest["splits"]["dev"]}:
        raise RuntimeError("development split mismatch")
    for case in dev["cases"][2:-1]:
        report["runs"][case["name"].split("__")[-1][:-6]]["ap"] = case["metrics"]["metrics/mAP50-95(B)"] * 100
    report["mean_ap"] = {arm: sum(report["runs"][f"{arm}_{s}"]["ap"] for s in report["seeds"]) / 2 for arm in GROUPS}
    report["selected"] = max(report["mean_ap"], key=report["mean_ap"].get)
    save()


if __name__ == "__main__":
    main()
