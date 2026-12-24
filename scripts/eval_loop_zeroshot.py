"""Zero-shot open-vocabulary evaluation for YOLO-Master-Loop (Mode B) on COCO and LVIS.

Swaps the frozen CLIP text prototype bank at test time (e.g., 365 Objects365 classes ->
80 COCO classes or 1,203 LVIS v1 classes) without retraining, runs LetterBox-aligned
batched inference at ``K = 1, 2, 3`` loop steps, and reports standard detection AP
(including LVIS ``AP_r / AP_c / AP_f`` rare/common/frequent breakdown).

Example:
    # Zero-shot COCO val2017 (80 classes)
    python scripts/eval_loop_zeroshot.py \
        --cfg ultralytics/cfg/models/loop/yolo_master_loop_ov_s.yaml \
        --weights runs/loop_ov/o365_k2_tts_ema/epoch_030.pt \
        --text-prototypes /comp_robot/home/xu.lin/datasets/clip_prototypes/coco_clip_vitb32.pt \
        --ann-json /comp_robot/home/shared/pipeline_dev/test_data/coco_annotations_trainval2017/instances_val2017.json \
        --img-dir /comp_robot/home/shared/pipeline_dev/test_data/coco_val2017 \
        --dataset coco --num-steps 2

    # Zero-shot LVIS v1 val (1,203 classes)
    python scripts/eval_loop_zeroshot.py \
        --cfg ultralytics/cfg/models/loop/yolo_master_loop_ov_s.yaml \
        --weights runs/loop_ov/o365_k2_tts_ema/epoch_030.pt \
        --text-prototypes /comp_robot/home/xu.lin/datasets/clip_prototypes/lvis_clip_vitb32.pt \
        --ann-json /comp_robot/home/xu.lin/public_data/lvis/lvis_v1_val.json \
        --img-dir /comp_robot/home/xu.lin/public_data/lvis/images \
        --dataset lvis --num-steps 2
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset

from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.ops import xywh2xyxy


def _letterbox(img_bgr: np.ndarray, imgsz: int = 640) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image with stride-32 LetterBox, returning RGB float32 tensor, ratio, and (pad_w, pad_h)."""
    h, w = img_bgr.shape[:2]
    r = min(imgsz / h, imgsz / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw = (imgsz - new_w) / 2.0
    dh = (imgsz - new_h) / 2.0

    if (w, h) != (new_w, new_h):
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_bgr

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    return chw, r, (dw, dh)


def _resolve_img_path(img_info: dict[str, Any], img_dir: Path) -> Path:
    """Resolve COCO or LVIS image path robustly across nested train2017/val2017 layouts."""
    fname = img_info.get("file_name")
    if fname:
        p = img_dir / fname
        if p.exists():
            return p
        p_base = img_dir / Path(fname).name
        if p_base.exists():
            return p_base

    coco_url = img_info.get("coco_url", "")
    if coco_url:
        parts = coco_url.rstrip("/").split("/")
        if len(parts) >= 2:
            sub = Path(parts[-2]) / parts[-1]
            for cand in (img_dir / sub, img_dir / parts[-1], img_dir.parent / sub):
                if cand.exists():
                    return cand

    img_id = int(img_info["id"])
    for sub in (
        f"{img_id:012d}.jpg",
        f"val2017/{img_id:012d}.jpg",
        f"train2017/{img_id:012d}.jpg",
        f"val/{img_id:012d}.jpg",
        f"train/{img_id:012d}.jpg",
        f"test/{img_id:012d}.jpg",
    ):
        cand = img_dir / sub
        if cand.exists():
            return cand

    raise FileNotFoundError(f"Could not resolve image path for id={img_id} in {img_dir}: {img_info}")


class _EvalImageDataset(Dataset):
    """Lightweight image dataset for zero-shot COCO/LVIS evaluation."""

    def __init__(self, images: list[dict[str, Any]], img_dir: Path, imgsz: int = 640) -> None:
        self.images = images
        self.img_dir = img_dir
        self.imgsz = imgsz

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        info = self.images[idx]
        path = _resolve_img_path(info, self.img_dir)
        img_bgr = cv2.imread(str(path))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {path}")
        orig_h, orig_w = img_bgr.shape[:2]
        chw, ratio, (dw, dh) = _letterbox(img_bgr, self.imgsz)
        return {
            "img": torch.from_numpy(chw),
            "img_id": int(info["id"]),
            "orig_w": orig_w,
            "orig_h": orig_h,
            "ratio": float(ratio),
            "dw": float(dw),
            "dh": float(dh),
        }


def _compute_ap_101(rec: np.ndarray, prec: np.ndarray) -> float:
    """Compute COCO/LVIS 101-point interpolated Average Precision."""
    if rec.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    recall_thresholds = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(mrec, recall_thresholds, side="left")
    ap = np.zeros(101, dtype=np.float64)
    for idx, i in enumerate(inds):
        if i < mpre.size:
            ap[idx] = mpre[i]
    return float(ap.mean())


def _evaluate_lvis_federated(
    ann_data: dict[str, Any],
    detections: list[dict[str, Any]],
    max_per_cat: int = 0,
) -> dict[str, float]:
    """Evaluate LVIS v1 federated AP (AP, AP50, AP75, AP_r, AP_c, AP_f) without requiring lvis-api."""
    # Map image_id -> sets of annotated/not_exhaustive/neg category ids
    img_not_exh: dict[int, set[int]] = {}
    img_neg: dict[int, set[int]] = {}
    for im in ann_data["images"]:
        iid = int(im["id"])
        img_not_exh[iid] = set(int(c) for c in im.get("not_exhaustive_category_ids", []))
        img_neg[iid] = set(int(c) for c in im.get("neg_category_ids", []))

    # Group GT boxes by (cat_id, img_id)
    gt_by_cat: dict[int, dict[int, list[list[float]]]] = defaultdict(lambda: defaultdict(list))
    img_pos_cats: dict[int, set[int]] = defaultdict(set)
    for ann in ann_data["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        cid = int(ann["category_id"])
        iid = int(ann["image_id"])
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            continue
        gt_by_cat[cid][iid].append([x, y, x + w, y + h])
        img_pos_cats[iid].add(cid)

    # Group predictions by cat_id, keeping only images where cat_id is annotated (pos or neg)
    det_by_cat: dict[int, list[tuple[float, int, list[float]]]] = defaultdict(list)
    for d in detections:
        cid = int(d["category_id"])
        iid = int(d["image_id"])
        if cid in img_pos_cats.get(iid, set()) or cid in img_neg.get(iid, set()):
            x, y, w, h = d["bbox"]
            det_by_cat[cid].append((float(d["score"]), iid, [x, y, x + w, y + h]))

    iou_thrs = np.linspace(0.5, 0.95, 10)
    cat_freq = {int(c["id"]): c.get("frequency", "c") for c in ann_data["categories"]}

    ap_all, ap50_all, ap75_all = [], [], []
    ap_by_freq: dict[str, list[float]] = {"r": [], "c": [], "f": []}

    for cat in ann_data["categories"]:
        cid = int(cat["id"])
        gt_imgs = gt_by_cat.get(cid, {})
        n_gt = sum(len(v) for v in gt_imgs.values())
        if n_gt == 0:
            continue

        preds = det_by_cat.get(cid, [])
        if not preds:
            ap_all.append(0.0)
            ap50_all.append(0.0)
            ap75_all.append(0.0)
            freq = cat_freq.get(cid, "c")
            if freq in ap_by_freq:
                ap_by_freq[freq].append(0.0)
            continue

        preds.sort(key=lambda x: -x[0])
        if max_per_cat > 0:
            preds = preds[:max_per_cat]
        n_p = len(preds)
        tp = np.zeros((len(iou_thrs), n_p), dtype=np.float64)
        fp = np.zeros((len(iou_thrs), n_p), dtype=np.float64)

        gt_np = {iid: np.asarray(boxes, dtype=np.float64) for iid, boxes in gt_imgs.items()}
        matched = {iid: np.zeros((len(iou_thrs), len(boxes)), dtype=bool) for iid, boxes in gt_imgs.items()}

        for p_idx, (_, iid, pbox) in enumerate(preds):
            gboxes = gt_np.get(iid)
            if gboxes is None:
                # Negative image (since unannotated images were filtered out above)
                fp[:, p_idx] = 1.0
                continue
            ix1 = np.maximum(pbox[0], gboxes[:, 0])
            iy1 = np.maximum(pbox[1], gboxes[:, 1])
            ix2 = np.minimum(pbox[2], gboxes[:, 2])
            iy2 = np.minimum(pbox[3], gboxes[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            area_p = max(0.0, pbox[2] - pbox[0]) * max(0.0, pbox[3] - pbox[1])
            area_g = np.maximum(0.0, gboxes[:, 2] - gboxes[:, 0]) * np.maximum(0.0, gboxes[:, 3] - gboxes[:, 1])
            ious = inter / np.maximum(area_p + area_g - inter, 1e-9)

            is_not_exh = cid in img_not_exh.get(iid, set())
            for t_idx, thr in enumerate(iou_thrs):
                best_g = -1
                best_iou = thr
                for g_idx in range(len(gboxes)):
                    if not matched[iid][t_idx, g_idx] and ious[g_idx] >= best_iou:
                        best_iou = float(ious[g_idx])
                        best_g = g_idx
                if best_g >= 0:
                    tp[t_idx, p_idx] = 1.0
                    matched[iid][t_idx, best_g] = True
                elif not is_not_exh:
                    fp[t_idx, p_idx] = 1.0

        aps_t = []
        for t_idx in range(len(iou_thrs)):
            tp_c = np.cumsum(tp[t_idx])
            fp_c = np.cumsum(fp[t_idx])
            rec = tp_c / float(n_gt)
            prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
            aps_t.append(_compute_ap_101(rec, prec))

        cat_ap = float(np.mean(aps_t))
        ap_all.append(cat_ap)
        ap50_all.append(float(aps_t[0]))
        ap75_all.append(float(aps_t[5]))
        freq = cat_freq.get(cid, "c")
        if freq in ap_by_freq:
            ap_by_freq[freq].append(cat_ap)

    return {
        "AP": float(np.mean(ap_all)) if ap_all else 0.0,
        "AP50": float(np.mean(ap50_all)) if ap50_all else 0.0,
        "AP75": float(np.mean(ap75_all)) if ap75_all else 0.0,
        "AP_r": float(np.mean(ap_by_freq["r"])) if ap_by_freq["r"] else 0.0,
        "AP_c": float(np.mean(ap_by_freq["c"])) if ap_by_freq["c"] else 0.0,
        "AP_f": float(np.mean(ap_by_freq["f"])) if ap_by_freq["f"] else 0.0,
        "n_eval_cats": len(ap_all),
    }


def main() -> None:
    """CLI entrypoint for zero-shot COCO / LVIS evaluation."""
    parser = argparse.ArgumentParser(description="Zero-shot COCO/LVIS evaluator for YOLO-Master-Loop Mode B.")
    parser.add_argument("--cfg", type=str, default="ultralytics/cfg/models/loop/yolo_master_loop_ov_s.yaml")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--text-prototypes", type=Path, required=True)
    parser.add_argument("--ann-json", type=Path, required=True)
    parser.add_argument("--img-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=str, choices=["coco", "lvis"], required=True)
    parser.add_argument("--num-steps", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--conf-thresh", type=float, default=0.001)
    parser.add_argument("--iou-thresh", type=float, default=0.65)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument(
        "--max-nms",
        type=int,
        default=30000,
        help="Pre-NMS top-K candidates (default 30000, aligned with YOLOE/Ultralytics).",
    )
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default="fp16",
        choices=["fp16", "fp32", "bf16"],
        help="Inference autocast dtype (default fp16; box decoding is always FP32).",
    )
    parser.add_argument("--score-mode", type=str, default="obj_cls", choices=["obj_cls", "cls", "obj_sqrt_cls"])
    parser.add_argument(
        "--eval-tau-scale",
        type=float,
        default=1.0,
        help="Optional post-hoc logit temperature multiplier for zero-training calibration (e.g. 0.85).",
    )
    parser.add_argument(
        "--eval-bias-shift",
        type=float,
        default=0.0,
        help="Optional post-hoc logit bias shift for zero-training calibration (e.g. +0.5).",
    )
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument(
        "--lvis-minival",
        action="store_true",
        help="Evaluate on standard LVIS minival (4,809 val2017 images, aligned with YOLOE/YOLO-World/GLIP).",
    )
    parser.add_argument(
        "--fixed-ap",
        action="store_true",
        help="Use Fixed AP protocol (top-10,000 detections per category globally, default max_det=1000/img).",
    )
    parser.add_argument("--max-images", type=int, default=0, help="Optional subset limit for quick smoke checks.")
    parser.add_argument("--backbone-molora", action="store_true", help="Wrap MobileCLIP2 backbone Stage 3-4 with MoLoRA before loading checkpoint.")
    parser.add_argument("--molora-rank", type=int, default=8)
    parser.add_argument("--molora-experts", type=int, default=4)
    parser.add_argument("--molora-top-k", type=int, default=2)
    parser.add_argument("--molora-router", type=str, default="linear", choices=["linear", "spatial", "hybrid"])
    parser.add_argument(
        "--scale-damp",
        type=str,
        default="",
        help="Optional Ultra-v9 per-scale residual damping for step>=1, e.g. '0.25,0.65,1.0'.",
    )
    parser.add_argument(
        "--p5-broadcast",
        action="store_true",
        help="Enable Ultra-v9 zero-init P5 global context broadcast (auto-enabled if present in checkpoint).",
    )
    parser.add_argument(
        "--nms-free",
        action="store_true",
        help="End-to-end NMS-Free decoding: skip batched_nms and emit direct top-K detections.",
    )
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()
    if args.fixed_ap and args.max_det == 300:
        args.max_det = 1000

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    proto_blob = torch.load(args.text_prototypes, map_location="cpu", weights_only=False)
    text_emb = proto_blob["embeddings"]
    cat_ids: list[int] = [int(x) for x in proto_blob["cat_ids"]]
    nc_target = int(text_emb.shape[0])

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = ckpt.get("model") if args.no_ema else (ckpt.get("ema") or ckpt.get("model") or ckpt)
    sd = {k: v for k, v in sd.items() if not k.startswith("criterion.")}
    proto_keys = [k for k in sd if k.endswith(".prototypes")]
    src_nc = int(sd[proto_keys[0]].shape[0]) if proto_keys else 365

    model = LoopDetectionModel(args.cfg, nc=src_nc, verbose=False).to(device)
    has_p5_bcast = args.p5_broadcast or any(".p5_ctx_to_p4." in k or ".p5_ctx_to_p3." in k for k in sd)
    if has_p5_bcast or args.scale_damp:
        lb = model.get_loop_block()
        if lb is not None:
            if has_p5_bcast and getattr(lb, "p5_ctx_to_p4", None) is None:
                c_lb = int(lb.channels)
                lb.use_p5_broadcast = True
                lb.p5_ctx_to_p4 = torch.nn.Conv2d(c_lb, c_lb, 1, bias=True).to(device)
                lb.p5_ctx_to_p3 = torch.nn.Conv2d(c_lb, c_lb, 1, bias=True).to(device)
                torch.nn.init.zeros_(lb.p5_ctx_to_p4.weight)
                torch.nn.init.zeros_(lb.p5_ctx_to_p4.bias)
                torch.nn.init.zeros_(lb.p5_ctx_to_p3.weight)
                torch.nn.init.zeros_(lb.p5_ctx_to_p3.bias)
                print(f"[Ultra-v9 Eval] Enabled p5_broadcast (channels={c_lb})", flush=True)
            if args.scale_damp:
                damp_vals = tuple(float(x.strip()) for x in args.scale_damp.split(",") if x.strip())
                if len(damp_vals) != 3:
                    raise ValueError(f"--scale-damp must have 3 comma-separated floats, got {args.scale_damp!r}")
                lb.scale_damp = damp_vals
                print(f"[Ultra-v9 Eval] Set scale_damp={damp_vals}", flush=True)
    if args.backbone_molora or any(".experts." in k or ".router." in k for k in sd if ".backbone." in k):
        from ultralytics.nn.peft.molora import MoLoRAConfig, get_peft_molora_model

        bb = model.model[0].backbone
        target_names = [
            n
            for n, m in bb.named_modules()
            if (
                ("stages_2" in n or "stages_3" in n)
                and any(tok in n for tok in (".mlp.fc1", ".mlp.fc2"))
                and isinstance(m, torch.nn.Conv2d)
                and m.groups == 1
            )
        ]
        molora_cfg = MoLoRAConfig(
            r=int(args.molora_rank),
            alpha=float(args.molora_rank * 2),
            num_experts=int(args.molora_experts),
            top_k=min(int(args.molora_top_k), int(args.molora_experts)),
            router_type=str(args.molora_router),
            target_modules=target_names,
            balance_loss_coef=0.01,
        )
        get_peft_molora_model(bb, molora_cfg)
        model.to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed_zero_init = (".fb_convs.", ".fb_sem_proj.", ".fb_sem_convs.", ".alpha_geo.", ".text_adapter")
    bad_missing = [k for k in missing if not any(tag in k for tag in allowed_zero_init)]
    if bad_missing or unexpected:
        raise RuntimeError(f"State dict mismatch! missing={bad_missing[:10]}, unexpected={unexpected[:10]}")
    model.model[-1].set_text_prototypes(text_emb.to(device))
    model.model[-1].fuse_text_adapter()
    model.set_loop_steps(args.num_steps)
    model.eval()

    with args.ann_json.open("r", encoding="utf-8") as f:
        ann_data = json.load(f)

    images = ann_data["images"]
    if args.dataset == "lvis" and args.lvis_minival:
        images = [im for im in images if "/val2017/" in im.get("coco_url", "")]
    if args.max_images > 0:
        images = images[: args.max_images]
    if len(images) != len(ann_data["images"]):
        kept_ids = {int(im["id"]) for im in images}
        ann_data = {
            **ann_data,
            "images": images,
            "annotations": [a for a in ann_data["annotations"] if int(a["image_id"]) in kept_ids],
        }

    dataset = _EvalImageDataset(images, args.img_dir, imgsz=args.imgsz)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    detections: list[dict[str, Any]] = []
    drift_sum, de_sum, n_batches = 0.0, 0.0, 0
    t0 = time.time()

    amp_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}
    amp_dtype = amp_map[args.amp_dtype]
    use_amp = device.type == "cuda" and amp_dtype is not None

    with torch.no_grad():
        for batch in loader:
            imgs = batch["img"].to(device, non_blocking=True).float() / 255.0
            with torch.amp.autocast(
                device_type=device.type,
                dtype=(amp_dtype if amp_dtype is not None else torch.float32),
                enabled=use_amp,
            ):
                out = model(imgs)

            dbox_xyxy = xywh2xyxy(out["dbox"].float().transpose(1, 2))  # [B, N, 4]
            logits = out["sim_last"].float()
            if args.eval_tau_scale != 1.0 or args.eval_bias_shift != 0.0:
                logits = logits * float(args.eval_tau_scale) + float(args.eval_bias_shift)
            cls_probs = torch.sigmoid(logits)  # [B, N, Nc]
            obj_k = out["obj_last"].float().unsqueeze(-1)  # [B, N, 1]

            if args.score_mode == "obj_cls":
                scores = cls_probs * obj_k
            elif args.score_mode == "obj_sqrt_cls":
                scores = cls_probs * obj_k.clamp_min(1e-6).sqrt()
            else:
                scores = cls_probs

            drift_sum += float(out["drift"].float().mean().item())
            de_sum += float(out["delta_E"].float().mean().item())
            n_batches += 1

            bs = imgs.shape[0]
            for i in range(bs):
                sc_i = scores[i]  # [N, Nc]
                bx_i = dbox_xyxy[i]  # [N, 4]

                # Top-K multi-label selection (NMS-Free skips batched_nms completely for end-to-end latency)
                flat = sc_i.reshape(-1)
                eff_max_det = max(int(args.max_det), 1000) if args.fixed_ap else int(args.max_det)
                if args.nms_free:
                    k_pre = min(eff_max_det, flat.numel())
                else:
                    k_pre = min(max(int(args.max_nms), eff_max_det * 5), flat.numel())
                top_vals, top_idx = torch.topk(flat, k=k_pre)
                keep_mask = top_vals >= args.conf_thresh
                if not keep_mask.any():
                    continue
                top_vals = top_vals[keep_mask]
                top_idx = top_idx[keep_mask]

                anc_idx = torch.div(top_idx, nc_target, rounding_mode="floor")
                cls_idx = top_idx % nc_target
                cand_boxes = bx_i[anc_idx]

                if args.nms_free:
                    keep = torch.arange(cand_boxes.shape[0], device=cand_boxes.device)
                else:
                    keep = torchvision.ops.batched_nms(cand_boxes, top_vals, cls_idx, args.iou_thresh)
                    keep = keep[:eff_max_det]

                final_boxes = cand_boxes[keep].cpu().numpy()
                final_scores = top_vals[keep].cpu().numpy()
                final_cls = cls_idx[keep].cpu().numpy()

                ratio = float(batch["ratio"][i])
                dw = float(batch["dw"][i])
                dh = float(batch["dh"][i])
                orig_w = float(batch["orig_w"][i])
                orig_h = float(batch["orig_h"][i])
                img_id = int(batch["img_id"][i])

                final_boxes[:, [0, 2]] = np.clip((final_boxes[:, [0, 2]] - dw) / ratio, 0.0, orig_w)
                final_boxes[:, [1, 3]] = np.clip((final_boxes[:, [1, 3]] - dh) / ratio, 0.0, orig_h)
                bw = final_boxes[:, 2] - final_boxes[:, 0]
                bh = final_boxes[:, 3] - final_boxes[:, 1]

                for j in range(len(keep)):
                    if bw[j] <= 0.0 or bh[j] <= 0.0:
                        continue
                    detections.append(
                        {
                            "image_id": img_id,
                            "category_id": cat_ids[int(final_cls[j])],
                            "bbox": [
                                round(float(final_boxes[j, 0]), 2),
                                round(float(final_boxes[j, 1]), 2),
                                round(float(bw[j]), 2),
                                round(float(bh[j]), 2),
                            ],
                            "score": round(float(final_scores[j]), 5),
                        }
                    )

    elapsed = time.time() - t0
    metrics: dict[str, Any] = {
        "dataset": args.dataset,
        "num_steps": args.num_steps,
        "score_mode": args.score_mode,
        "nms_free": bool(args.nms_free),
        "num_images": len(images),
        "num_detections": len(detections),
        "elapsed_s": round(elapsed, 2),
        "fps": round(len(images) / max(elapsed, 1e-6), 2),
        "mean_drift": round(drift_sum / max(n_batches, 1), 5),
        "mean_delta_E": round(de_sum / max(n_batches, 1), 5),
    }

    if args.dataset == "coco":
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        coco_gt = COCO(str(args.ann_json))
        if detections:
            coco_dt = coco_gt.loadRes(detections)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            if args.max_images > 0:
                coco_eval.params.imgIds = [int(im["id"]) for im in images]
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
            s = coco_eval.stats
            metrics.update(
                {
                    "AP": float(s[0]),
                    "AP50": float(s[1]),
                    "AP75": float(s[2]),
                    "AP_s": float(s[3]),
                    "AP_m": float(s[4]),
                    "AP_l": float(s[5]),
                }
            )
    else:
        metrics["lvis_split"] = "minival" if args.lvis_minival else "val"
        metrics["fixed_ap"] = bool(args.fixed_ap)
        metrics.update(_evaluate_lvis_federated(ann_data, detections, max_per_cat=(10000 if args.fixed_ap else 0)))

    print(json.dumps(metrics, indent=2))
    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
