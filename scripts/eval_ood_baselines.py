"""Zero-training-cost Detection OOD horizontal benchmark for YOLO-Master-Loop.

Compares standard post-hoc OOD detectors (MSP, MaxLogit, Energy, Shannon Entropy)
against YOLO-Master-Loop's zero-parameter recurrent trajectory scores (``S_unk``,
``U_unk``, ``S_fn``, ``U_fn``) on the exact same post-NMS foreground proposals
(Known vs Unknown on ``val2017_open``, 5,000 images).

Example:
    python scripts/eval_ood_baselines.py \
        --cfg ultralytics/cfg/models/loop/yolo_master_loop_ov_m.yaml \
        --ckpt runs/loop_ov/routeB_ovm_mclip2b_joint50e/epoch_050.pt \
        --data /comp_robot/home/xu.lin/datasets/voc_coco_t1/voc_coco_t1.yaml \
        --text-prototypes /comp_robot/home/xu.lin/datasets/clip_prototypes/voc20_mclip2b.pt \
        --num-steps 2 --out-json runs/eval_results/ood_bench_uni10m_k2.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from scripts.eval_loop_open import _box_iou_np, _load_gt_letterboxed
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.metrics_open import compute_auroc_fpr95
from ultralytics.utils.ops import xywh2xyxy


@torch.no_grad()
def main() -> None:
    """CLI entrypoint for Detection OOD horizontal comparison."""
    parser = argparse.ArgumentParser(description="Post-hoc Detection OOD horizontal benchmark.")
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--text-prototypes", type=str, default="")
    parser.add_argument("--num-steps", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--nms-iou", type=float, default=0.60)
    parser.add_argument("--max-det", type=int, default=100)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data_dict = check_det_dataset(args.data)
    nc = int(data_dict["nc"])
    hyp = get_cfg()
    hyp.imgsz = args.imgsz

    val_ds = build_yolo_dataset(
        cfg=hyp, img_path=data_dict["val"], batch=args.batch, data=data_dict, mode="val", rect=False, stride=32
    )
    val_loader = build_dataloader(val_ds, batch=args.batch, workers=4, shuffle=False, rank=-1)
    open_dir = Path(data_dict.get("path", Path(args.data).parent)) / data_dict.get(
        "val_open_labels", "labels/val2017_open"
    )

    model = LoopDetectionModel(args.cfg, nc=nc, verbose=False).to(device)
    model.set_loop_steps(args.num_steps)
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd = state.get("ema") or state.get("model") or state
    sd = {k: v for k, v in sd.items() if not k.startswith("criterion.")}
    cur_sd = model.state_dict()
    sd = {k: v for k, v in sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
    model.load_state_dict(sd, strict=False)
    if args.text_prototypes:
        blob = torch.load(args.text_prototypes, map_location="cpu", weights_only=False)
        emb = blob["embeddings"] if isinstance(blob, dict) else blob
        model.model[-1].set_text_prototypes(emb.to(device))
    model.eval()

    buckets: dict[str, list[np.ndarray]] = {
        "MSP (1-max_p)": [],
        "MaxLogit (-max_s)": [],
        "Energy (E_K)": [],
        "Shannon Entropy": [],
        "Ours S_unk (E_K + dE)": [],
        "Ours U_unk": [],
        "Ours S_fn (drift + ent)": [],
        "Ours U_fn": [],
    }
    labels_list: list[np.ndarray] = []

    for batch in val_loader:
        imgs = batch["img"].to(device, non_blocking=True).float() / 255.0
        out = model(imgs)
        dbox_xyxy = xywh2xyxy(out["dbox"].transpose(1, 2))
        sim_last = out["sim_last"].float()
        cos_last = out.get("cos_logits_last", sim_last).float()
        cls_probs = torch.sigmoid(sim_last)
        max_p = cls_probs.max(dim=-1).values
        neg_max_logit = -sim_last.max(dim=-1).values
        soft_p = F.softmax(cos_last, dim=-1)
        entropy = -(soft_p * torch.log(soft_p.clamp_min(1e-7))).sum(dim=-1) / math.log(max(nc, 2))

        obj_k = out["obj_last"].float()
        e_k = out["E_K"].float()
        s_unk = out.get("S_unk", out["U_unk"]).float()
        u_unk = out["U_unk"].float()
        s_fn = out.get("S_fn", out["U_fn"]).float()
        u_fn = out["U_fn"].float()

        for i in range(imgs.shape[0]):
            stem = Path(batch["im_file"][i]).stem
            gk, _, _, gu = _load_gt_letterboxed(
                open_dir / f"{stem}.txt", batch["ori_shape"][i], batch["ratio_pad"][i], nc_known=nc
            )
            scores_rank = obj_k[i]
            pre_keep = torch.topk(scores_rank, k=min(1000, scores_rank.shape[0])).indices
            keep_rel = torchvision.ops.nms(dbox_xyxy[i, pre_keep], scores_rank[pre_keep], iou_threshold=args.nms_iou)
            keep = pre_keep[keep_rel[: args.max_det]]

            cb = dbox_xyxy[i, keep].cpu().numpy()
            iou_k = _box_iou_np(cb, gk).max(axis=1) if (len(cb) > 0 and len(gk) > 0) else np.zeros(len(cb))
            iou_u = _box_iou_np(cb, gu).max(axis=1) if (len(cb) > 0 and len(gu) > 0) else np.zeros(len(cb))
            km = iou_k >= 0.5
            um = (~km) & (iou_u >= 0.5)
            fg = km | um
            if not fg.any():
                continue

            buckets["MSP (1-max_p)"].append((1.0 - max_p[i, keep]).cpu().numpy()[fg])
            buckets["MaxLogit (-max_s)"].append(neg_max_logit[i, keep].cpu().numpy()[fg])
            buckets["Energy (E_K)"].append(e_k[i, keep].cpu().numpy()[fg])
            buckets["Shannon Entropy"].append(entropy[i, keep].cpu().numpy()[fg])
            buckets["Ours S_unk (E_K + dE)"].append(s_unk[i, keep].cpu().numpy()[fg])
            buckets["Ours U_unk"].append(u_unk[i, keep].cpu().numpy()[fg])
            buckets["Ours S_fn (drift + ent)"].append(s_fn[i, keep].cpu().numpy()[fg])
            buckets["Ours U_fn"].append(u_fn[i, keep].cpu().numpy()[fg])
            labels_list.append(um[fg].astype(np.int32))

    y_true = np.concatenate(labels_list)
    summary: dict[str, dict[str, float]] = {}
    for name, arrs in buckets.items():
        m = compute_auroc_fpr95(np.concatenate(arrs), y_true)
        summary[name] = {"auroc": round(float(m["auroc"]), 5), "fpr95": round(float(m["fpr95"]), 5)}

    print(json.dumps(summary, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
