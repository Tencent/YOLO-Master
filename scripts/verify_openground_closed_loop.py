#!/usr/bin/env python3
"""Stage C of OpenGround-2.3M: Closed-Loop Self-Verification & WBF Box Refinement via Ultra-v4 E16.

Uses our 100% human-labeled YOLO-Master-Loop detector's class-agnostic universal objectness (``obj``)
and sharp DFL bounding-box regression (``dbox``) to purify Florence-2-large pseudo-boxes across 8 GPUs:
  1. Preserves 100% of human-verified GT boxes (O365v1 + 1.67M OpenImages V7) untouched.
  2. Hallucination Filter: drops Florence-2 pseudo-boxes where ``Ultra`` universal objectness sees
     no foreground object (fails ``(iou >= 0.35 & obj >= 0.20) or (iou >= 0.25 & obj >= 0.35)``).
  3. WBF Box Refinement: when ``Ultra`` finds a matching tight proposal (``iou >= 0.65 & obj >= 0.45``),
     refines Florence-2's 1000-grid quantized box via weighted fusion (``0.60 * Ultra + 0.40 * Florence2``),
     sharpening AP75 localization accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision

from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.ops import xywh2xyxy


def _letterbox(img_bgr: np.ndarray, imgsz: int = 640) -> tuple[np.ndarray, float, float, float, int, int]:
    """Letterbox BGR image to ``imgsz x imgsz`` and return RGB CHW uint8 + scale/pad/orig dims."""
    h, w = img_bgr.shape[:2]
    r = min(imgsz / h, imgsz / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = (imgsz - new_w) / 2.0, (imgsz - new_h) / 2.0
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (w != new_w or h != new_h) else img_bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb_chw = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
    return rgb_chw, float(r), float(dw), float(dh), int(w), int(h)


def _iou_xyxy_np(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a1 = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    a2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a1 + a2 - inter, 1e-9)


def _load_verifier_model(cfg: str, weights: Path, num_steps: int, device: torch.device) -> LoopDetectionModel:
    """Load YOLO-Master-Loop checkpoint (auto-mounting MoLoRA) with 1 dummy prototype for max-speed obj+box inference."""
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    sd = ckpt.get("ema") or ckpt.get("model") or ckpt
    sd = {k: v for k, v in sd.items() if not k.startswith("criterion.")}
    proto_keys = [k for k in sd if k.endswith(".prototypes")]
    src_nc = int(sd[proto_keys[0]].shape[0]) if proto_keys else 365

    model = LoopDetectionModel(cfg, nc=src_nc, verbose=False).to(device)
    if any(".experts." in k or ".router." in k for k in sd if ".backbone." in k):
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
        lora_a_keys = [k for k in sd if ".backbone." in k and ".experts.0.lora_A.weight" in k]
        r = int(sd[lora_a_keys[0]].shape[0]) if lora_a_keys else 8
        e = max(int(k.split(".experts.")[1].split(".")[0]) for k in sd if ".backbone." in k and ".experts." in k) + 1
        get_peft_molora_model(
            bb,
            MoLoRAConfig(
                r=r,
                alpha=float(r * 2),
                num_experts=e,
                top_k=min(2, e),
                router_type="linear",
                target_modules=target_names,
                balance_loss_coef=0.01,
            ),
        )
        model.to(device)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed = (".fb_convs.", ".fb_sem_proj.", ".fb_sem_convs.", ".alpha_geo.", ".text_adapter")
    bad_missing = [k for k in missing if not any(tag in k for tag in allowed)]
    if bad_missing or unexpected:
        raise RuntimeError(f"Verifier state_dict mismatch: missing={bad_missing[:6]}, unexpected={unexpected[:6]}")

    # Replace 10K-class prototypes with 1 unit vector -> zero prototype matmul overhead (only obj + dbox needed!)
    dummy_proto = torch.zeros(1, model.model[-1].text_dim, device=device)
    dummy_proto[0, 0] = 1.0
    model.model[-1].set_text_prototypes(dummy_proto)
    model.model[-1].fuse_text_adapter()
    model.set_loop_steps(num_steps)
    model.eval()
    return model


class _VerifyDataset(Dataset):
    """Loads images that have >=1 Florence-2 pseudo-box to verify."""

    def __init__(self, records: list[dict[str, Any]], imgsz: int = 640) -> None:
        self.records = records
        self.imgsz = imgsz

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        img_bgr = cv2.imread(rec["img"])
        if img_bgr is None:
            return {"valid": False, "idx": idx}
        chw, r, dw, dh, w, h = _letterbox(img_bgr, self.imgsz)
        return {"valid": True, "idx": idx, "img": torch.from_numpy(chw), "r": r, "dw": dw, "dh": dh, "w": w, "h": h}


def _collate(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [x for x in batch if x["valid"]]


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Stage C: Closed-Loop Self-Verification & WBF Refinement for OpenGround-2.3M.")
    parser.add_argument("--meta-jsonl", type=Path, default=Path("/comp_robot/home/xu.lin/datasets/openground_2m3/stage_b_meta/records.jsonl"))
    parser.add_argument("--cfg", type=str, default="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v3_semfb.yaml")
    parser.add_argument("--weights", type=Path, required=True, help="Trained Ultra checkpoint (e.g. Ultra-v4 epoch_016.pt).")
    parser.add_argument("--num-steps", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--obj-min", type=float, default=0.20, help="Min universal objectness at IoU>=0.35 to keep pseudo-box.")
    parser.add_argument("--obj-strong", type=float, default=0.35, help="Min universal objectness at IoU>=0.25 to keep pseudo-box.")
    parser.add_argument("--wbf-iou", type=float, default=0.65, help="Min IoU with Ultra box to trigger WBF box sharpening.")
    parser.add_argument("--wbf-obj", type=float, default=0.45, help="Min Ultra objectness to trigger WBF box sharpening.")
    parser.add_argument("--wbf-alpha", type=float, default=0.60, help="Weight on Ultra sharp DFL box in WBF fusion.")
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default="fp16",
        choices=["fp16", "fp32", "bf16"],
        help="Inference autocast dtype (default fp16; box decoding is always FP32).",
    )
    parser.add_argument(
        "--out-label-dir",
        type=Path,
        default=None,
        help="Optional output directory to write purified labels without overwriting Stage B/v1 labels.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    # Load shard of Stage-B metadata records that have >=1 pseudo-box
    shard_recs: list[dict[str, Any]] = []
    skipped_no_pseudo = 0
    with args.meta_jsonl.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if (line_idx % args.num_shards) != args.shard_id:
                continue
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("pseudo"):
                shard_recs.append(rec)
            else:
                skipped_no_pseudo += 1

    print(
        f"[ClosedLoop-Verify shard {args.shard_id}/{args.num_shards}] "
        f"to_verify={len(shard_recs):,} imgs (gt_only_untouched={skipped_no_pseudo:,})",
        flush=True,
    )
    if not shard_recs:
        return

    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    model = _load_verifier_model(args.cfg, args.weights, args.num_steps, device)
    loader = DataLoader(
        _VerifyDataset(shard_recs, imgsz=args.imgsz),
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=_collate,
        prefetch_factor=2 if args.workers > 0 else None,
    )

    t0 = time.time()
    n_imgs = 0
    n_pseudo_in = 0
    n_pseudo_kept = 0
    n_wbf_refined = 0
    n_gt_kept = 0

    amp_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}
    amp_dtype = amp_map[args.amp_dtype]
    use_amp = device.type == "cuda" and amp_dtype is not None

    with torch.no_grad():
        for b_idx, items in enumerate(loader):
            if not items:
                continue
            imgs = torch.stack([x["img"] for x in items], dim=0).to(device, non_blocking=True).float() / 255.0
            with torch.amp.autocast(
                device_type=device.type,
                dtype=(amp_dtype if amp_dtype is not None else torch.float32),
                enabled=use_amp,
            ):
                out = model(imgs)
            dbox_xyxy = xywh2xyxy(out["dbox"].float().transpose(1, 2))  # [B, N, 4] in imgsz coords
            obj_all = out["obj_last"].float()  # [B, N]

            for i, meta in enumerate(items):
                rec = shard_recs[meta["idx"]]
                gt_list = rec.get("gt", [])
                pseudo_list = rec.get("pseudo", [])
                n_gt_kept += len(gt_list)
                n_pseudo_in += len(pseudo_list)

                # Extract top-200 class-agnostic proposals with obj >= 0.15 and NMS (IoU 0.70)
                obj_i = obj_all[i]
                cand_mask = obj_i >= 0.15
                if bool(cand_mask.any().item()):
                    p_obj = obj_i[cand_mask]
                    p_box = dbox_xyxy[i][cand_mask]
                    if p_obj.numel() > 400:
                        topv, topi = torch.topk(p_obj, k=400)
                        p_obj, p_box = topv, p_box[topi]
                    keep_idx = torchvision.ops.nms(p_box, p_obj, iou_threshold=0.70)[:150]
                    u_boxes = p_box[keep_idx].cpu().numpy()
                    u_objs = p_obj[keep_idx].cpu().numpy()
                    # Un-letterbox to normalized [0..1] xyxy
                    r, dw, dh, w, h = meta["r"], meta["dw"], meta["dh"], meta["w"], meta["h"]
                    u_boxes[:, [0, 2]] = np.clip((u_boxes[:, [0, 2]] - dw) / (r * w), 0.0, 1.0)
                    u_boxes[:, [1, 3]] = np.clip((u_boxes[:, [1, 3]] - dh) / (r * h), 0.0, 1.0)
                else:
                    u_boxes = np.zeros((0, 4), dtype=np.float32)
                    u_objs = np.zeros((0,), dtype=np.float32)

                verified_pseudo: list[tuple[int, float, float, float, float]] = []
                for p_entry in pseudo_list:
                    cid = int(p_entry[0])
                    cx, cy, nw, nh = float(p_entry[1]), float(p_entry[2]), float(p_entry[3]), float(p_entry[4])
                    p_xyxy = np.array([cx - nw * 0.5, cy - nh * 0.5, cx + nw * 0.5, cy + nh * 0.5], dtype=np.float32)
                    if u_boxes.shape[0] == 0:
                        continue
                    ious = _iou_xyxy_np(p_xyxy, u_boxes)
                    best_j = int(np.argmax(ious))
                    best_iou = float(ious[best_j])
                    best_obj = float(u_objs[best_j])
                    if not ((best_iou >= 0.35 and best_obj >= args.obj_min) or (best_iou >= 0.25 and best_obj >= args.obj_strong)):
                        continue
                    if best_iou >= args.wbf_iou and best_obj >= args.wbf_obj:
                        a = float(args.wbf_alpha)
                        ref = a * u_boxes[best_j] + (1.0 - a) * p_xyxy
                        cx = float((ref[0] + ref[2]) * 0.5)
                        cy = float((ref[1] + ref[3]) * 0.5)
                        nw = float(max(ref[2] - ref[0], 1e-4))
                        nh = float(max(ref[3] - ref[1], 1e-4))
                        n_wbf_refined += 1
                    verified_pseudo.append((cid, cx, cy, nw, nh))
                    n_pseudo_kept += 1

                # Atomically update label file: 100% human GT + verified & WBF-refined pseudo-boxes
                lines = [f"{int(g[0])} {float(g[1]):.6f} {float(g[2]):.6f} {float(g[3]):.6f} {float(g[4]):.6f}" for g in gt_list]
                lines.extend(f"{c} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}" for c, cx, cy, nw, nh in verified_pseudo)
                src_lbl_p = Path(rec["lbl"])
                lbl_p = (args.out_label_dir / src_lbl_p.name) if args.out_label_dir is not None else src_lbl_p
                if lines:
                    lbl_p.parent.mkdir(parents=True, exist_ok=True)
                    lbl_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                n_imgs += 1

            if (b_idx + 1) % 100 == 0:
                dt = max(time.time() - t0, 1e-3)
                keep_pct = n_pseudo_kept / max(n_pseudo_in, 1) * 100.0
                wbf_pct = n_wbf_refined / max(n_pseudo_kept, 1) * 100.0
                print(
                    f"[Verify shard {args.shard_id:02d}] {n_imgs:,}/{len(shard_recs):,} imgs ({n_imgs/dt:.1f} img/s) | "
                    f"pseudo_kept={keep_pct:.1f}%, wbf_refined={wbf_pct:.1f}%",
                    flush=True,
                )

    dt = max(time.time() - t0, 1e-3)
    print(
        f"[Verify shard {args.shard_id:02d} DONE] {n_imgs:,} imgs in {dt/60:.1f} min ({n_imgs/dt:.1f} img/s) | "
        f"human_GT={n_gt_kept:,} | pseudo={n_pseudo_kept:,}/{n_pseudo_in:,} "
        f"({n_pseudo_kept/max(n_pseudo_in,1)*100:.1f}% kept, {n_wbf_refined:,} WBF-refined)",
        flush=True,
    )


if __name__ == "__main__":
    main()
