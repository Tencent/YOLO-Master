#!/usr/bin/env python3
"""Zero-training Visual Prompt & Hybrid (Visual + Text) Prompt evaluator for YOLO-Master-Loop.

Implements the exact zero-parameter hyperspherical Visual Prompt protocol:
  1. Support prototype extraction from ``lvis_v1_train.json`` (leak-free; up to ``--shots-per-cat``
     reference boxes per category) using Step-K foreground-weighted pooling:
        w_c^{vis} = Normalize( sum_{j in B_ref} (O_j^(K))^2 * G(j, B_ref) * V_j^(K) / Z - lambda_bg * V_bg )
     where ``O_j^(K)`` is class-agnostic objectness, ``G(j, B_ref)`` is a box-centered 2D Gaussian
     kernel suppressing border background pixels, and ``V_bg`` is the non-box image background mean.
  2. Two-scalar cross-modal calibration ``(tau_vis, b_vis)`` aligning visual-visual cosine geometry
     to the visual-text logit scale without retraining a single weight.
  3. Evaluates **Visual-Only Prompt** and **Hybrid (Text + Visual) Prompt** on LVIS ``minival Fixed AP``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import batched_nms

from scripts.eval_loop_zeroshot import (
    _evaluate_lvis_federated,
    _resolve_img_path,
)
from ultralytics.nn.modules.head_open import OpenCodaHead
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.visual_prompt_loop import calibrate_visual_prompt_scalars, slerp_hypersphere


def _letterbox(im: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad image to square ``imgsz x imgsz`` preserving aspect ratio."""
    h, w = im.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (w, h) != (nw, nh):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return im, r, (dw, dh)


class _ImageListDataset(Dataset):
    """Minimal letterbox image dataset for support extraction and LVIS evaluation."""

    def __init__(self, img_infos: list[dict], img_dir: Path, imgsz: int = 640) -> None:
        self.img_infos = img_infos
        self.img_dir = img_dir
        self.imgsz = imgsz

    def __len__(self) -> int:
        return len(self.img_infos)

    def __getitem__(self, idx: int) -> dict:
        info = self.img_infos[idx]
        path = _resolve_img_path(info, self.img_dir)
        im_bgr = cv2.imread(str(path))
        if im_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {path}")
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = im_rgb.shape[:2]
        im_lb, ratio, (dw, dh) = _letterbox(im_rgb, self.imgsz)
        tensor = torch.from_numpy(im_lb).permute(2, 0, 1).contiguous()
        return {
            "img": tensor,
            "img_id": int(info["id"]),
            "orig_hw": (orig_h, orig_w),
            "ratio": float(ratio),
            "pad": (float(dw), float(dh)),
        }


def _collate(batch: list[dict]) -> dict:
    return {
        "img": torch.stack([b["img"] for b in batch], dim=0),
        "img_id": [b["img_id"] for b in batch],
        "orig_hw": [b["orig_hw"] for b in batch],
        "ratio": [b["ratio"] for b in batch],
        "pad": [b["pad"] for b in batch],
    }


def _grid_centers(imgsz: int, strides: tuple[int, ...] = (8, 16, 32), device: torch.device = torch.device("cpu")):
    """Return flattened anchor centers ``(cx, cy)`` in pixel coordinates ``[N, 2]``."""
    pts = []
    for s in strides:
        g = imgsz // s
        gy, gx = torch.meshgrid(
            (torch.arange(g, device=device, dtype=torch.float32) + 0.5) * s,
            (torch.arange(g, device=device, dtype=torch.float32) + 0.5) * s,
            indexing="ij",
        )
        pts.append(torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1))
    return torch.cat(pts, dim=0)  # [N, 2]


@torch.no_grad()
def extract_visual_prototypes(
    model: LoopDetectionModel,
    support_json: Path,
    img_dir: Path,
    cat_ids: list[int],
    shots_per_cat: int,
    lambda_bg: float,
    imgsz: int,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract foreground-weighted, background-whitened visual prototypes ``[Nc, D]`` from support JSON."""
    data = json.loads(support_json.read_text(encoding="utf-8"))
    cid_to_idx = {int(cid): i for i, cid in enumerate(cat_ids)}
    img_by_id = {int(im["id"]): im for im in data["images"]}

    # Select up to `shots_per_cat` largest, cleanest boxes per category from support set
    anns_by_cat: dict[int, list[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        cidx = cid_to_idx.get(int(ann["category_id"]))
        if cidx is None or ann.get("iscrowd", 0):
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        if w < 12.0 or h < 12.0:
            continue
        anns_by_cat[cidx].append(ann)

    img_to_boxes: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    for cidx, anns in anns_by_cat.items():
        anns.sort(key=lambda a: float(a["bbox"][2]) * float(a["bbox"][3]), reverse=True)
        for ann in anns[:shots_per_cat]:
            img_to_boxes[int(ann["image_id"])].append((cidx, [float(v) for v in ann["bbox"]]))

    support_infos = [img_by_id[iid] for iid in img_to_boxes if iid in img_by_id]
    print(
        f"[VisualPrompt] Selected {len(support_infos):,} support images covering "
        f"{len(anns_by_cat)}/{len(cat_ids)} categories (up to {shots_per_cat} shots/cat)."
    )

    head: OpenCodaHead = model.model[-1]
    d_dim = int(head.text_dim)
    proto_sum = torch.zeros(len(cat_ids), d_dim, dtype=torch.float32)
    proto_cnt = torch.zeros(len(cat_ids), dtype=torch.float32)

    centers = _grid_centers(imgsz, device=device)  # [N, 2]
    ds = _ImageListDataset(support_infos, img_dir, imgsz=imgsz)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=_collate)

    for batch in loader:
        imgs = batch["img"].to(device, non_blocking=True).float() / 255.0
        out = model(imgs)
        emb = out["emb_last"].float()  # [B, N, embed_dim]
        if head.text_proj is not None and emb.shape[-1] != d_dim:
            emb = F.normalize(head.text_proj(emb.to(head.text_proj.weight.dtype)).float(), dim=-1)
        obj = out["obj_last"].float()  # [B, N]

        for bi, iid in enumerate(batch["img_id"]):
            ratio = batch["ratio"][bi]
            dw, dh = batch["pad"][bi]
            emb_i = emb[bi]  # [N, D]
            obj_i = obj[bi]  # [N]

            # Build union mask of all support boxes on this image to compute clean background mean V_bg
            any_box = torch.zeros(centers.shape[0], dtype=torch.bool, device=device)
            scaled_boxes: list[tuple[int, float, float, float, float]] = []
            for cidx, (bx, by, bw, bh) in img_to_boxes[iid]:
                x1 = bx * ratio + dw
                y1 = by * ratio + dh
                x2 = (bx + bw) * ratio + dw
                y2 = (by + bh) * ratio + dh
                inside = (centers[:, 0] >= x1) & (centers[:, 0] <= x2) & (centers[:, 1] >= y1) & (centers[:, 1] <= y2)
                any_box |= inside
                scaled_boxes.append((cidx, x1, y1, x2, y2))

            bg_mask = ~any_box
            v_bg = emb_i[bg_mask].mean(dim=0) if bg_mask.any() else emb_i.mean(dim=0)

            for cidx, x1, y1, x2, y2 in scaled_boxes:
                inside = (centers[:, 0] >= x1) & (centers[:, 0] <= x2) & (centers[:, 1] >= y1) & (centers[:, 1] <= y2)
                if not inside.any():
                    # Fallback to nearest anchor center to box center
                    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    nearest = ((centers[:, 0] - cx).pow(2) + (centers[:, 1] - cy).pow(2)).argmin()
                    v_raw = emb_i[nearest]
                else:
                    pts = centers[inside]
                    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                    sx, sy = max(0.25 * (x2 - x1), 4.0), max(0.25 * (y2 - y1), 4.0)
                    gauss = torch.exp(-0.5 * (((pts[:, 0] - cx) / sx).pow(2) + ((pts[:, 1] - cy) / sy).pow(2)))
                    w_fg = obj_i[inside].clamp_min(1e-3).pow(2) * gauss
                    w_fg = w_fg / w_fg.sum().clamp_min(1e-6)
                    v_raw = (w_fg.unsqueeze(-1) * emb_i[inside]).sum(dim=0)

                v_clean = F.normalize(v_raw - lambda_bg * v_bg, dim=-1).cpu()
                proto_sum[cidx] += v_clean
                proto_cnt[cidx] += 1.0

    valid = proto_cnt > 0
    vis_protos = torch.zeros_like(proto_sum)
    vis_protos[valid] = F.normalize(proto_sum[valid] / proto_cnt[valid].unsqueeze(-1), dim=-1)
    print(f"[VisualPrompt] Extracted visual prototypes for {int(valid.sum().item())}/{len(cat_ids)} categories.")
    return vis_protos, valid


@torch.no_grad()
def evaluate_prompt_mode(
    model: LoopDetectionModel,
    loader: DataLoader,
    text_protos: torch.Tensor,
    vis_protos: torch.Tensor,
    vis_valid: torch.Tensor,
    cat_ids: list[int],
    ann_data: dict,
    mode: str,
    tau_vis: float,
    bias_vis: float,
    alpha_hybrid: float,
    conf_thresh: float,
    iou_thresh: float,
    max_det: int,
    device: torch.device,
    fusion_mode: str = "calibrated_logit",
    max_nms: int = 30000,
) -> dict[str, float]:
    """Evaluate ``text``, ``visual``, or ``hybrid`` prompt mode on LVIS minival Fixed AP."""
    head: OpenCodaHead = model.model[-1]
    t_proto = F.normalize(text_protos.to(device).float(), dim=-1)
    if head.text_adapter is not None and head.text_adapter_scale is not None:
        delta = head.text_adapter(t_proto.to(head.text_adapter[0].weight.dtype)).float()
        t_proto = F.normalize(t_proto + head.text_adapter_scale.float() * delta, dim=-1)
    v_proto = F.normalize(vis_protos.to(device).float(), dim=-1)
    v_mask = vis_valid.to(device)
    tau_t = float(head.tau.detach().item())
    bias_t = float(head.cls_bias.detach().item())
    slerp_proto = (
        slerp_hypersphere(t_proto, v_proto, alpha_vis=(1.0 - alpha_hybrid), valid_vis_mask=v_mask)
        if (mode == "hybrid" and fusion_mode == "slerp")
        else None
    )

    detections: list[dict] = []
    t0 = time.time()
    for batch in loader:
        imgs = batch["img"].to(device, non_blocking=True).float() / 255.0
        out = model(imgs)
        dbox = xywh2xyxy(out["dbox"].transpose(1, 2).float())  # [B, N, 4]
        obj = out["obj_last"].float()  # [B, N]
        if "emb_match_last" in out and out["emb_match_last"].shape[-1] == t_proto.shape[-1]:
            emb = out["emb_match_last"].float()
        else:
            emb = out["emb_last"].float()
            if head.text_proj is not None and emb.shape[-1] != t_proto.shape[-1]:
                emb = F.normalize(head.text_proj(emb.to(head.text_proj.weight.dtype)).float(), dim=-1)

        if mode == "text":
            logits = tau_t * torch.matmul(emb, t_proto.t()) + bias_t
        elif mode == "visual":
            logits = tau_vis * torch.matmul(emb, v_proto.t()) + bias_vis
            if (~v_mask).any():
                logits[:, :, ~v_mask] = -1e4
        elif slerp_proto is not None:
            tau_hyb = alpha_hybrid * tau_t + (1.0 - alpha_hybrid) * tau_vis
            bias_hyb = alpha_hybrid * bias_t + (1.0 - alpha_hybrid) * bias_vis
            l_slerp = tau_hyb * torch.matmul(emb, slerp_proto.t()) + bias_hyb
            l_txt = tau_t * torch.matmul(emb, t_proto.t()) + bias_t
            logits = torch.where(v_mask.view(1, 1, -1), l_slerp, l_txt)
        else:  # hybrid: calibrated logit fusion (falls back to text where visual support missing)
            l_txt = tau_t * torch.matmul(emb, t_proto.t()) + bias_t
            l_vis = tau_vis * torch.matmul(emb, v_proto.t()) + bias_vis
            l_hyb = alpha_hybrid * l_txt + (1.0 - alpha_hybrid) * l_vis
            logits = torch.where(v_mask.view(1, 1, -1), l_hyb, l_txt)

        scores = obj.unsqueeze(-1) * torch.sigmoid(logits)  # [B, N, Nc]
        bs = imgs.shape[0]
        for bi in range(bs):
            img_id = batch["img_id"][bi]
            orig_h, orig_w = batch["orig_hw"][bi]
            ratio = batch["ratio"][bi]
            dw, dh = batch["pad"][bi]
            sc = scores[bi]  # [N, Nc]
            bx = dbox[bi]  # [N, 4]

            # Fast top-k candidate pre-filter across all classes
            flat_sc = sc.reshape(-1)
            keep_mask = flat_sc > conf_thresh
            if not keep_mask.any():
                continue
            nz = keep_mask.nonzero(as_tuple=False).squeeze(1)
            vals = flat_sc[nz]
            if vals.numel() > max_nms:
                vals, top_i = torch.topk(vals, k=max_nms)
                nz = nz[top_i]
            nc = sc.shape[1]
            anc_idx = nz // nc
            cls_idx = nz % nc
            sel_boxes = bx[anc_idx]
            keep = batched_nms(sel_boxes, vals, cls_idx, iou_thresh)[:max_det]
            sel_boxes = sel_boxes[keep].cpu().numpy()
            vals_np = vals[keep].cpu().numpy()
            cls_np = cls_idx[keep].cpu().numpy()

            sel_boxes[:, [0, 2]] = np.clip((sel_boxes[:, [0, 2]] - dw) / ratio, 0.0, orig_w)
            sel_boxes[:, [1, 3]] = np.clip((sel_boxes[:, [1, 3]] - dh) / ratio, 0.0, orig_h)
            for box_xyxy, score_val, c_i in zip(sel_boxes, vals_np, cls_np):
                w = float(box_xyxy[2] - box_xyxy[0])
                h = float(box_xyxy[3] - box_xyxy[1])
                if w <= 0.5 or h <= 0.5:
                    continue
                detections.append(
                    {
                        "image_id": img_id,
                        "category_id": int(cat_ids[int(c_i)]),
                        "bbox": [round(float(box_xyxy[0]), 2), round(float(box_xyxy[1]), 2), round(w, 2), round(h, 2)],
                        "score": round(float(score_val), 5),
                    }
                )

    elapsed = time.time() - t0
    metrics = _evaluate_lvis_federated(ann_data, detections, max_per_cat=10000)
    metrics["mode"] = mode
    metrics["elapsed_s"] = round(elapsed, 2)
    metrics["num_detections"] = len(detections)
    return metrics


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Zero-training Visual & Hybrid Prompt LVIS evaluator.")
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--text-prototypes", type=Path, required=True)
    parser.add_argument(
        "--support-json", type=Path, default=Path("/comp_robot/home/xu.lin/public_data/lvis/lvis_v1_train.json")
    )
    parser.add_argument(
        "--ann-json", type=Path, default=Path("/comp_robot/home/xu.lin/public_data/lvis/lvis_v1_val.json")
    )
    parser.add_argument("--img-dir", type=Path, default=Path("/comp_robot/home/xu.lin/datasets/coco2017_unified"))
    parser.add_argument("--num-steps", type=int, default=2)
    parser.add_argument("--shots-per-cat", type=int, default=3)
    parser.add_argument("--lambda-bg", type=float, default=0.3)
    parser.add_argument("--tau-vis", type=float, default=10.0)
    parser.add_argument("--bias-vis", type=float, default=-5.5)
    parser.add_argument("--alpha-hybrid", type=float, default=0.75)
    parser.add_argument("--calib-mode", type=str, default="none", choices=["none", "quantile"])
    parser.add_argument("--fusion-mode", type=str, default="calibrated_logit", choices=["calibrated_logit", "slerp"])
    parser.add_argument("--vis-prototypes", type=Path, default=None, help="Optional cached visual prototype .pt file.")
    parser.add_argument(
        "--save-vis-prototypes", type=Path, default=None, help="Optional path to save visual prototypes."
    )
    parser.add_argument("--prompt-modes", type=str, default="visual,hybrid", help="Comma-separated modes to evaluate.")
    parser.add_argument("--backbone-molora", action="store_true", help="Wrap MobileCLIP2 backbone Stage 3-4 with MoLoRA before loading checkpoint.")
    parser.add_argument("--molora-rank", type=int, default=8)
    parser.add_argument("--molora-experts", type=int, default=4)
    parser.add_argument("--molora-top-k", type=int, default=2)
    parser.add_argument("--molora-router", type=str, default="linear", choices=["linear", "spatial", "hybrid"])
    parser.add_argument(
        "--max-nms",
        type=int,
        default=30000,
        help="Pre-NMS top-K candidates (default 30000, aligned with YOLOE/Ultralytics).",
    )
    parser.add_argument("--save-json", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proto_data = torch.load(args.text_prototypes, map_location="cpu", weights_only=False)
    text_protos = proto_data["embeddings"].float()
    cat_ids = [int(c) for c in proto_data["cat_ids"]]

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = ckpt.get("ema", ckpt.get("model", ckpt))
    proto_key = next(k for k in sd if k.endswith(".prototypes"))
    train_nc = int(sd[proto_key].shape[0])

    sd = {k: v for k, v in sd.items() if not k.startswith("criterion.")}
    model = LoopDetectionModel(args.cfg, nc=train_nc, verbose=False)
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
        lora_a_keys = [k for k in sd if ".backbone." in k and ".experts.0.lora_A.weight" in k]
        inferred_rank = int(sd[lora_a_keys[0]].shape[0]) if lora_a_keys else int(args.molora_rank)
        expert_idxs = [int(k.split(".experts.")[1].split(".")[0]) for k in sd if ".backbone." in k and ".experts." in k]
        inferred_experts = (max(expert_idxs) + 1) if expert_idxs else int(args.molora_experts)
        molora_cfg = MoLoRAConfig(
            r=inferred_rank,
            alpha=float(inferred_rank * 2),
            num_experts=inferred_experts,
            top_k=min(int(args.molora_top_k), inferred_experts),
            router_type=str(args.molora_router),
            target_modules=target_names,
            balance_loss_coef=0.01,
        )
        get_peft_molora_model(bb, molora_cfg)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed_zero_init = (".fb_convs.", ".fb_sem_proj.", ".fb_sem_convs.", ".alpha_geo.", ".text_adapter")
    bad_missing = [k for k in missing if not any(tag in k for tag in allowed_zero_init)]
    if bad_missing or unexpected:
        raise RuntimeError(f"State dict mismatch! missing={bad_missing[:10]}, unexpected={unexpected[:10]}")
    model.set_loop_steps(args.num_steps)
    model.model[-1].set_text_prototypes(text_protos)
    model.to(device).eval()

    # 1. Load cached or extract leak-free visual prototypes from lvis_v1_train.json
    if args.vis_prototypes is not None and args.vis_prototypes.exists():
        vis_blob = torch.load(args.vis_prototypes, map_location="cpu", weights_only=False)
        vis_protos = vis_blob["embeddings"].float()
        vis_valid = vis_blob["valid_mask"].bool()
        print(f"[VisualPrompt] Loaded cached visual prototypes from {args.vis_prototypes}")
    else:
        vis_protos, vis_valid = extract_visual_prototypes(
            model=model,
            support_json=args.support_json,
            img_dir=args.img_dir,
            cat_ids=cat_ids,
            shots_per_cat=args.shots_per_cat,
            lambda_bg=args.lambda_bg,
            imgsz=args.imgsz,
            batch_size=args.batch,
            workers=args.workers,
            device=device,
        )
        if args.save_vis_prototypes is not None:
            args.save_vis_prototypes.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"embeddings": vis_protos, "valid_mask": vis_valid, "cat_ids": cat_ids}, args.save_vis_prototypes
            )

    # 2. Build LVIS minival (4,809 val2017 images) dataloader
    val_data = json.loads(args.ann_json.read_text(encoding="utf-8"))
    val_infos = [im for im in val_data["images"] if "val2017" in str(im.get("coco_url", ""))]
    if not val_infos:
        val_infos = list(val_data["images"])
    minival_ids = {int(im["id"]) for im in val_infos}
    minival_ann_data = {
        "images": val_infos,
        "annotations": [a for a in val_data["annotations"] if int(a["image_id"]) in minival_ids],
        "categories": val_data["categories"],
    }
    val_ds = _ImageListDataset(val_infos, args.img_dir, imgsz=args.imgsz)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=_collate)

    tau_vis = float(args.tau_vis)
    bias_vis = float(args.bias_vis)
    if args.calib_mode == "quantile":
        head: OpenCodaHead = model.model[-1]
        v_chunks, o_chunks = [], []
        with torch.no_grad():
            for b_i, cal_batch in enumerate(val_loader):
                if b_i >= 4:
                    break
                cal_imgs = cal_batch["img"].to(device).float() / 255.0
                cal_out = model(cal_imgs)
                v_chunks.append(cal_out["emb_match_last"].detach().float().reshape(-1, head.text_dim))
                o_chunks.append(cal_out["obj_last"].detach().float().reshape(-1))
        if v_chunks:
            with torch.no_grad():
                cal = calibrate_visual_prompt_scalars(
                    v_samples=torch.cat(v_chunks, dim=0),
                    obj_samples=torch.cat(o_chunks, dim=0),
                    w_text=head.get_normalized_prototypes(),
                    w_vis=vis_protos.to(device),
                    tau_text=float(head.tau.detach().item()),
                    b_text=float(head.cls_bias.detach().item()),
                    valid_vis_mask=vis_valid.to(device),
                    mode="quantile",
                )
            tau_vis = cal["tau_vis"]
            bias_vis = cal["b_vis"]
            del v_chunks, o_chunks
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[Calibration] Auto-calibrated tau_vis={tau_vis:.3f}, bias_vis={bias_vis:.3f}")

    # 3. Evaluate requested Prompt modes
    modes = [m.strip() for m in args.prompt_modes.split(",") if m.strip()]
    all_res: dict[str, dict] = {}
    for mode in modes:
        res = evaluate_prompt_mode(
            model=model,
            loader=val_loader,
            text_protos=text_protos,
            vis_protos=vis_protos,
            vis_valid=vis_valid,
            cat_ids=cat_ids,
            ann_data=minival_ann_data,
            mode=mode,
            tau_vis=tau_vis,
            bias_vis=bias_vis,
            alpha_hybrid=args.alpha_hybrid,
            conf_thresh=0.001,
            iou_thresh=0.65,
            max_det=1000,
            device=device,
            fusion_mode=args.fusion_mode,
            max_nms=args.max_nms,
        )
        all_res[mode] = res
        print(f"=== LVIS minival Fixed AP ({mode.upper()} prompt, K={args.num_steps}) ===")
        print(json.dumps(res, indent=2))

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
