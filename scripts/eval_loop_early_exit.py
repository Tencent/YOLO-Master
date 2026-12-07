"""Frame-level Early Exit (Ours-E) Pareto frontier evaluator for YOLO-Master-Loop.

Runs Stage-1 (K=1) and Stage-2 (K=2) inference once on ``val2017_open`` (5,000 images),
records per-image ``frame_risk_score`` from Stage 1 (zero extra overhead), and sweeps
exit quantiles ``0%, 20%, 40%, 60%, 80%, 100%`` to measure the exact **Average GFLOPs
vs Known mAP50-95 / Val-Hard mAP / U-Recall / A-OSE** Pareto curve (Feishu §4.3 & §5.2).

Example:
    python scripts/eval_loop_early_exit.py \
        --cfg ultralytics/cfg/models/loop/yolo_master_loop_s.yaml \
        --ckpt runs/loop_final_300e/ours_k2_tts_ema/epoch_300.pt \
        --data /comp_robot/home/xu.lin/datasets/voc_coco_t1/voc_coco_t1.yaml \
        --out-json runs/eval_results/ours_e_pareto_curve.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torchvision

from scripts.eval_loop_open import _box_iou_np, _compute_ap_per_class, _load_gt_letterboxed
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.metrics_open import compute_owod_metrics
from ultralytics.utils.ops import xywh2xyxy


@torch.no_grad()
def _collect_step_preds(
    model: LoopDetectionModel,
    val_loader,
    open_dir: Path,
    device: torch.device,
    imgsz: int,
    num_steps: int,
    nms_iou: float = 0.60,
    max_det: int = 100,
) -> tuple[list[dict], list[dict], np.ndarray]:
    """Run one pass at ``num_steps`` and collect per-image post-NMS predictions, GTs, and risk scores."""
    model.set_loop_steps(num_steps)
    per_img_preds: list[dict] = []
    per_img_gts: list[dict] = []
    risk_scores: list[float] = []

    for batch in val_loader:
        imgs = batch["img"].to(device, non_blocking=True).float() / 255.0
        out = model(imgs)

        dbox_xyxy = xywh2xyxy(out["dbox"].transpose(1, 2))
        cls_probs = torch.sigmoid(out["sim_last"])
        max_p, pred_cls = cls_probs.max(dim=-1)
        obj_k = out["obj_last"]
        u_unk = out["U_unk"]
        frame_risk = out["frame_risk_score"]

        bs = imgs.shape[0]
        im_files = batch.get("im_file", [])
        ori_shapes = batch["ori_shape"]
        ratio_pads = batch["ratio_pad"]

        for i in range(bs):
            stem = Path(im_files[i]).stem
            gk, gc, g_hard, gu = _load_gt_letterboxed(
                open_dir / f"{stem}.txt", batch["ori_shape"][i], batch["ratio_pad"][i]
            )

            scores_rank = obj_k[i]
            pre_keep = torch.topk(scores_rank, k=min(1000, scores_rank.shape[0])).indices
            keep_rel = torchvision.ops.nms(dbox_xyxy[i, pre_keep], scores_rank[pre_keep], iou_threshold=nms_iou)
            keep = pre_keep[keep_rel[:max_det]]

            cb = dbox_xyxy[i, keep].cpu().numpy()
            c_obj = obj_k[i, keep].cpu().numpy()
            c_maxp = max_p[i, keep].cpu().numpy()
            c_cls = pred_cls[i, keep].cpu().numpy()
            c_uunk = u_unk[i, keep].cpu().numpy()

            per_img_preds.append(
                {
                    "boxes": cb,
                    "conf": c_obj * c_maxp,
                    "cls": c_cls,
                    "u_unk": c_uunk,
                }
            )
            per_img_gts.append({"gk": gk, "gc": gc, "g_hard": g_hard, "gu": gu})
            risk_scores.append(float(frame_risk[i].item()))

    return per_img_preds, per_img_gts, np.asarray(risk_scores, dtype=np.float32)


def _score_mixed(
    preds_k1: list[dict],
    preds_k2: list[dict],
    gts: list[dict],
    use_k2_mask: np.ndarray,
    known_conf_thresh: float = 0.25,
    unk_score_thresh: float = 0.25,
) -> dict[str, float]:
    """Compute Known mAP, Val-Hard mAP, U-Recall, A-OSE, and WI for a mixed K=1 / K=2 exit decision."""
    iou_thresholds = np.linspace(0.50, 0.95, 10, dtype=np.float32)
    all_tp, all_conf, all_pcls, all_tcls = [], [], [], []
    hard_tp, hard_conf, hard_pcls, hard_tcls = [], [], [], []
    owod_preds, owod_gts = [], []

    for i, gt in enumerate(gts):
        p = preds_k2[i] if use_k2_mask[i] else preds_k1[i]
        cb, c_conf, c_cls, c_uunk = p["boxes"], p["conf"], p["cls"], p["u_unk"]
        gk, gc, g_hard, gu = gt["gk"], gt["gc"], gt["g_hard"], gt["gu"]

        all_tcls.append(gc)
        hard_tcls.append(gc[g_hard] if len(gc) else np.zeros((0,), dtype=np.int64))

        tp = np.zeros((len(cb), len(iou_thresholds)), dtype=np.float32)
        tp_hard = np.zeros((len(cb), len(iou_thresholds)), dtype=np.float32)
        if len(cb) > 0 and len(gk) > 0:
            iou_k = _box_iou_np(cb, gk)
            order_det = np.argsort(-c_conf)
            for j_idx, thr in enumerate(iou_thresholds):
                matched = np.zeros(len(gk), dtype=bool)
                for d_i in order_det:
                    cls_match = gc == c_cls[d_i]
                    if not cls_match.any():
                        continue
                    cand_ious = np.where(cls_match & (~matched), iou_k[d_i], -1.0)
                    best_g = int(np.argmax(cand_ious))
                    if cand_ious[best_g] >= thr:
                        matched[best_g] = True
                        tp[d_i, j_idx] = 1.0
                        if g_hard[best_g]:
                            tp_hard[d_i, j_idx] = 1.0

        all_tp.append(tp)
        all_conf.append(c_conf)
        all_pcls.append(c_cls)
        hard_tp.append(tp_hard)
        hard_conf.append(c_conf)
        hard_pcls.append(c_cls)

        is_known_pred = c_conf >= known_conf_thresh
        is_unk_pred = (~is_known_pred) & (c_uunk >= unk_score_thresh)
        owod_preds.append({"known_boxes": cb[is_known_pred], "unknown_boxes": cb[is_unk_pred]})
        owod_gts.append({"known_boxes": gk, "unknown_boxes": gu})

    map50, map5095 = _compute_ap_per_class(
        np.concatenate(all_tp), np.concatenate(all_conf), np.concatenate(all_pcls), np.concatenate(all_tcls), nc=20
    )
    h_map50, h_map5095 = _compute_ap_per_class(
        np.concatenate(hard_tp), np.concatenate(hard_conf), np.concatenate(hard_pcls), np.concatenate(hard_tcls), nc=20
    )
    owod = compute_owod_metrics(owod_preds, owod_gts, iou_thresh=0.5)
    return {
        "known_map50": map50,
        "known_map5095": map5095,
        "val_hard_map50": h_map50,
        "val_hard_map5095": h_map5095,
        "u_recall": owod["u_recall"],
        "a_ose": owod["a_ose"],
        "wi": owod["wi"],
    }


def main() -> None:
    """CLI entrypoint for Ours-E Frame-level Early Exit Pareto curve."""
    parser = argparse.ArgumentParser(description="Evaluate Frame-level Early Exit Pareto frontier (Ours-E).")
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--flops-k1", type=float, default=18.62)
    parser.add_argument("--flops-k2", type=float, default=22.28)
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
    state = torch.load(args.ckpt, map_location=device, weights_only=False)
    sd = state.get("ema") or state.get("model") or state
    sd = {k: v for k, v in sd.items() if not k.startswith("criterion.")}
    model.load_state_dict(sd, strict=False)
    model.eval()

    preds_k1, gts, risk_k1 = _collect_step_preds(model, val_loader, open_dir, device, args.imgsz, num_steps=1)
    preds_k2, _, _ = _collect_step_preds(model, val_loader, open_dir, device, args.imgsz, num_steps=2)

    # Sweep fraction of images exiting early at K=1 (sorted by lowest Stage-1 frame_risk_score)
    results = []
    for exit_rate in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
        if exit_rate <= 0.0:
            use_k2 = np.ones(len(risk_k1), dtype=bool)
            thresh = -1.0
        elif exit_rate >= 1.0:
            use_k2 = np.zeros(len(risk_k1), dtype=bool)
            thresh = float("inf")
        else:
            thresh = float(np.quantile(risk_k1, exit_rate))
            use_k2 = risk_k1 > thresh
        actual_k2_frac = float(use_k2.mean())
        avg_flops = (1.0 - actual_k2_frac) * args.flops_k1 + actual_k2_frac * args.flops_k2
        m = _score_mixed(preds_k1, preds_k2, gts, use_k2)
        row = {
            "target_exit_rate": exit_rate,
            "actual_exit_rate": round(1.0 - actual_k2_frac, 4),
            "risk_threshold": round(thresh, 5) if np.isfinite(thresh) else "inf",
            "avg_gflops": round(avg_flops, 2),
            **{k: round(float(v), 5) for k, v in m.items()},
        }
        results.append(row)

    print(json.dumps(results, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
