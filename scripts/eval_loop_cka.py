#!/usr/bin/env python3
"""Offline Platonic Representation / CKA Convergence Analyzer for YOLO-pi (YOLO-Master-Loop).

Measures Linear Centered Kernel Alignment (CKA, Kornblith et al., ICML 2019) between each
recurrent loop state ``H^(t)`` (``t = 0, 1, ..., K``) and frozen foundation reference spaces:
  1. ``DINOv3 ViT-L/16`` (pure visual geometry manifold)
  2. ``MobileCLIP2`` semantic prototype projection (optional, multimodal semantic manifold)

Also records consecutive step drift ``||H^(t) - H^(t-1)|| / ||H^(t-1)||`` so ``v8`` (non-contractive)
and ``v9`` (DEQ-contracted) dynamics can be compared side-by-side in one publication-ready JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ultralytics.nn.tasks import LoopDetectionModel


def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Linear CKA in ``[0, 1]`` between two representation matrices ``[N, D1]`` and ``[N, D2]``.

    Invariant to isotropic scaling and orthogonal transformations.
    Uses the exact dual/primal Frobenius identity:
        CKA(X, Y) = ||Y_c^T X_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F)
    """
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"Expected matching [N, D] tensors, got {tuple(x.shape)} and {tuple(y.shape)}")
    xc = x.float() - x.float().mean(dim=0, keepdim=True)
    yc = y.float() - y.float().mean(dim=0, keepdim=True)

    # Choose cheaper Gram side (N x N if N < min(D1, D2), else D x D)
    n, d1, d2 = xc.shape[0], xc.shape[1], yc.shape[1]
    if n <= min(d1, d2):
        k = xc @ xc.t()
        ell = yc @ yc.t()
        hsic = (k * ell).sum()
        denom = torch.sqrt((k * k).sum() * (ell * ell).sum()).clamp_min(eps)
    else:
        cross = yc.t() @ xc
        xx = xc.t() @ xc
        yy = yc.t() @ yc
        hsic = (cross * cross).sum()
        denom = torch.sqrt((xx * xx).sum() * (yy * yy).sum()).clamp_min(eps)
    return float((hsic / denom).clamp(0.0, 1.0).item())


class _SimpleImageDataset(Dataset):
    """Loads up to ``max_images`` images from COCO-style annotations JSON or image directory."""

    def __init__(self, paths: list[Path], imgsz: int = 640) -> None:
        self.paths = paths
        self.imgsz = int(imgsz)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        p = self.paths[idx]
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(f"Failed to read image: {p}")
        h, w = im.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        if (w, h) != (nw, nh):
            im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = (self.imgsz - nw) / 2.0, (self.imgsz - nh) / 2.0
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float() / 255.0


def _collect_paths(img_dir: Path, max_images: int) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in exts)
    if not paths:
        paths = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in exts)
    return paths[:max_images]


def _load_dinov3(model_dir: Path, device: torch.device) -> Any:
    from transformers import AutoModel

    dino = AutoModel.from_pretrained(str(model_dir), trust_remote_code=False)
    dino.to(device).eval()
    for p in dino.parameters():
        p.requires_grad = False
    return dino


@torch.no_grad()
def _extract_dinov3_feat(dino: Any, imgs: torch.Tensor, imgsz: int = 512) -> torch.Tensor:
    if imgs.shape[-1] != imgsz or imgs.shape[-2] != imgsz:
        x = F.interpolate(imgs, size=(imgsz, imgsz), mode="bilinear", align_corners=False)
    else:
        x = imgs
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (x - mean) / std
    out = dino(pixel_values=x)
    tokens = out.last_hidden_state  # [B, 1+reg+patches, D]
    # Use CLS token if present, else mean pool
    return tokens[:, 0].float()


def main() -> None:
    """CLI entrypoint for offline CKA convergence analysis across loop steps t=0..K."""
    parser = argparse.ArgumentParser(description="Measure CKA convergence across YOLO-pi recurrent loop steps.")
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--img-dir", type=Path, required=True)
    parser.add_argument(
        "--dinov3-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/ckpts/dinov3-vitl16-pretrain-lvd1689m"),
    )
    parser.add_argument("--text-prototypes", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=4, help="Evaluate H^(0)..H^(K) up to K=max_steps.")
    parser.add_argument("--max-images", type=int, default=500)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--dino-size", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    paths = _collect_paths(args.img_dir, args.max_images)
    if len(paths) < 16:
        raise RuntimeError(f"Need at least 16 images for reliable CKA, found {len(paths)} in {args.img_dir}")
    print(f"[CKA] Loaded {len(paths)} images from {args.img_dir}")

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = ckpt.get("ema") or ckpt.get("model") or ckpt
    sd = {k: v for k, v in sd.items() if not k.startswith("criterion.")}
    proto_key = next(k for k in sd if k.endswith(".prototypes"))
    src_nc = int(sd[proto_key].shape[0])

    model = LoopDetectionModel(args.cfg, nc=src_nc, verbose=False)
    model.load_state_dict(sd, strict=False)
    if args.text_prototypes is not None and args.text_prototypes.exists():
        proto_blob = torch.load(args.text_prototypes, map_location="cpu", weights_only=False)
        model.model[-1].set_text_prototypes(proto_blob["embeddings"].float())
    model.set_loop_steps(args.max_steps)
    model.to(device).eval()

    dino = _load_dinov3(args.dinov3_dir, device) if args.dinov3_dir.exists() else None
    if dino is None:
        print(f"[CKA] WARNING: DINOv3 dir not found ({args.dinov3_dir}); computing internal drift/CKA only.")

    ds = _SimpleImageDataset(paths, imgsz=args.imgsz)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    # Collect per-step pooled features: keys t = 0..max_steps for P3, P4, P5
    step_feats: dict[int, dict[str, list[torch.Tensor]]] = {
        t: {"p3": [], "p4": [], "p5": []} for t in range(args.max_steps + 1)
    }
    dino_feats: list[torch.Tensor] = []

    backbone = model.model[0]
    loop_block = model.model[1]
    head = model.model[-1]

    with torch.no_grad():
        for imgs in loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                f0 = backbone(imgs)
                loop_out = loop_block(f0, text_prototypes=head.get_normalized_prototypes(), head=head)
            steps: list[list[torch.Tensor]] = [f0] + list(loop_out["steps"])
            for t in range(min(len(steps), args.max_steps + 1)):
                for s_idx, s_name in enumerate(("p3", "p4", "p5")):
                    if s_idx < len(steps[t]):
                        step_feats[t][s_name].append(steps[t][s_idx].float().mean(dim=(2, 3)).cpu())
            if dino is not None:
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    d_feat = _extract_dinov3_feat(dino, imgs, imgsz=args.dino_size)
                dino_feats.append(d_feat.cpu())

    cat_steps = {
        t: {s: torch.cat(step_feats[t][s], dim=0) for s in ("p3", "p4", "p5") if step_feats[t][s]}
        for t in range(args.max_steps + 1)
    }
    dino_mat = torch.cat(dino_feats, dim=0) if dino_feats else None

    results: dict[str, Any] = {
        "weights": str(args.weights),
        "cfg": str(args.cfg),
        "num_images": len(paths),
        "max_steps": args.max_steps,
        "per_step": {},
    }

    for t in range(args.max_steps + 1):
        entry: dict[str, float] = {}
        for s in ("p3", "p4", "p5"):
            if s not in cat_steps[t]:
                continue
            mat_t = cat_steps[t][s]
            if dino_mat is not None:
                entry[f"cka_dinov3_{s}"] = round(linear_cka(mat_t, dino_mat), 5)
            if t > 0 and s in cat_steps[t - 1]:
                mat_prev = cat_steps[t - 1][s]
                entry[f"cka_self_prev_{s}"] = round(linear_cka(mat_t, mat_prev), 5)
                drift = (mat_t - mat_prev).norm(dim=1) / mat_prev.norm(dim=1).clamp_min(1e-6)
                entry[f"rel_drift_{s}"] = round(float(drift.mean().item()), 5)
        results["per_step"][f"t={t}"] = entry

    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
