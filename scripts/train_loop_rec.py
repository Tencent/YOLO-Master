#!/usr/bin/env python3
"""Mode C (VL-Loop Recurrent-REC) trainer and evaluator for YOLO-Master-Loop.

Freezes a trained Zero-Shot OVD flagship checkpoint (e.g. Ultra-v6 / Ultra-v7, with automatic
MoLoRA backbone restoration) and trains ONLY the pluggable ``VLLoopModule`` (~3-6M params)
on Referring Expression Comprehension datasets (RefCOCO / RefCOCO+ / RefCOCOg / G-RefCOCO /
HumanRef-CoT) without touching or contaminating Zero-Shot OVD weights.

Key features:
  - Strict OVD base freeze (``model.freeze_ovd_base_for_rec``) keeping frozen BN stats intact;
  - Token-level text encoding via ``CLIPTokenTextEncoder`` (e.g. ``mobileclip2_s4.pt``) with
    in-memory expression caching;
  - Intra-batch hard-negative expression swapping (``--neg-expr-prob``) to train G-RefCOCO
    no-target rejection (``N-acc``) alongside single- and multi-target REC;
  - Built-in academic evaluator reporting ``Acc@0.5``, ``Pr(F1=1, IoU>=0.5)``, ``N-acc``,
    ``T-acc``, and ``mean_iou`` (supports ``--eval-only``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from ultralytics.nn.modules.vl_loop import CLIPTokenTextEncoder
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.loss_rec import RecurrentRECLoss, compute_rec_metrics, decode_rec_predictions


def _letterbox_image_and_boxes(
    img_bgr: np.ndarray,
    boxes_xyxy_norm: list[list[float]],
    imgsz: int,
    hflip: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple[float, float, float, float]]:
    """Resize/pad image with Ultralytics letterbox and transform normalized ``xyxy`` boxes to letterbox ``xywh``."""
    h0, w0 = img_bgr.shape[:2]
    scale = min(imgsz / max(h0, 1), imgsz / max(w0, 1))
    nh, nw = max(1, round(h0 * scale)), max(1, round(w0 * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w = (imgsz - nw) / 2.0
    pad_h = (imgsz - nh) / 2.0
    top, bottom = round(pad_h - 0.1), round(pad_h + 0.1)
    left, right = round(pad_w - 0.1), round(pad_w + 0.1)
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if canvas.shape[0] != imgsz or canvas.shape[1] != imgsz:
        canvas = cv2.resize(canvas, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)

    # Convert BGR -> RGB CHW float [0, 1]
    img_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    if hflip:
        img_rgb = np.ascontiguousarray(img_rgb[:, ::-1])
    img_t = torch.from_numpy(img_rgb).permute(2, 0, 1).contiguous().float() / 255.0

    out_boxes: list[list[float]] = []
    for bb in boxes_xyxy_norm:
        x1 = (bb[0] * nw + left) / float(imgsz)
        y1 = (bb[1] * nh + top) / float(imgsz)
        x2 = (bb[2] * nw + left) / float(imgsz)
        y2 = (bb[3] * nh + top) / float(imgsz)
        if hflip:
            x1, x2 = 1.0 - x2, 1.0 - x1
        x1, x2 = max(0.0, min(x1, 1.0)), max(0.0, min(x2, 1.0))
        y1, y2 = max(0.0, min(y1, 1.0)), max(0.0, min(y2, 1.0))
        bw, bh = x2 - x1, y2 - y1
        if bw > 1e-4 and bh > 1e-4:
            out_boxes.append([(x1 + x2) * 0.5, (y1 + y2) * 0.5, bw, bh])

    boxes_t = torch.tensor(out_boxes, dtype=torch.float32) if out_boxes else torch.zeros((0, 4), dtype=torch.float32)
    return img_t, boxes_t, (float(nw), float(nh), float(left), float(top))


def _swap_left_right_phrase(expr: str) -> str:
    """Swap directional words when horizontal flip augmentation is applied (safe REC flip)."""
    tokens = expr.split()
    swapped: list[str] = []
    lut = {
        "left": "right",
        "right": "left",
        "leftmost": "rightmost",
        "rightmost": "leftmost",
        "left-most": "right-most",
        "right-most": "left-most",
        "left,": "right,",
        "right,": "left,",
        "left.": "right.",
        "right.": "left.",
    }
    for tok in tokens:
        low = tok.lower()
        swapped.append(lut.get(low, tok))
    return " ".join(swapped)


class RECJsonlDataset(Dataset):
    """Canonical REC JSONL dataset loader produced by ``scripts/prepare_rec_datasets.py``.

    Each JSONL line has schema:
        ``{"image": "/abs/path.jpg", "expression": "...", "boxes": [[x1, y1, x2, y2], ...],
           "source": "refcoco", "is_empty": false}``
    where ``boxes`` are normalized ``xyxy`` in ``[0, 1]`` (empty list for G-RefCOCO no-target).
    """

    def __init__(
        self,
        manifest_path: str | Path,
        imgsz: int = 640,
        augment: bool = False,
        hflip_prob: float = 0.0,
        max_samples: int = 0,
    ) -> None:
        """Load canonical REC manifest into memory."""
        self.manifest_path = Path(manifest_path)
        self.imgsz = int(imgsz)
        self.augment = bool(augment)
        self.hflip_prob = float(hflip_prob) if augment else 0.0
        self.records: list[dict[str, Any]] = []
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.records.append(json.loads(line))
                if max_samples > 0 and len(self.records) >= max_samples:
                    break

    def __len__(self) -> int:
        """Return number of (image, expression) pairs."""
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Load image, apply letterbox + optional direction-aware hflip, and return sample dict."""
        rec = self.records[idx]
        img_path = rec["image"]
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Failed to read REC image: {img_path}")
        expr = str(rec["expression"])
        boxes = rec.get("boxes", [])
        do_flip = self.augment and self.hflip_prob > 0.0 and (random.random() < self.hflip_prob)
        if do_flip:
            expr = _swap_left_right_phrase(expr)
        img_t, boxes_xywh, lb_meta = _letterbox_image_and_boxes(img, boxes, self.imgsz, hflip=do_flip)
        return {
            "img": img_t,
            "bboxes": boxes_xywh,  # [M, 4] normalized xywh in letterbox coords
            "expression": expr,
            "has_target": 1.0 if len(boxes_xywh) > 0 else 0.0,
            "source": str(rec.get("source", "rec")),
            "lb_meta": lb_meta,
        }


def rec_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate variable-target REC samples into a batched dict compatible with ``RecurrentRECLoss``."""
    imgs = torch.stack([b["img"] for b in batch], dim=0)
    exprs = [b["expression"] for b in batch]
    sources = [b["source"] for b in batch]
    has_target = torch.tensor([b["has_target"] for b in batch], dtype=torch.float32)

    b_idx_list: list[torch.Tensor] = []
    boxes_list: list[torch.Tensor] = []
    per_img_gt_xyxy_px: list[torch.Tensor] = []
    imgsz = float(imgs.shape[-1])
    for i, item in enumerate(batch):
        bb = item["bboxes"]
        if bb.numel() > 0:
            b_idx_list.append(torch.full((bb.shape[0],), float(i), dtype=torch.float32))
            boxes_list.append(bb)
            # Pixel xyxy in letterbox space for exact eval IoU against decoded dbox
            cx, cy, w, h = bb[:, 0] * imgsz, bb[:, 1] * imgsz, bb[:, 2] * imgsz, bb[:, 3] * imgsz
            xyxy = torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)
            per_img_gt_xyxy_px.append(xyxy)
        else:
            per_img_gt_xyxy_px.append(torch.zeros((0, 4), dtype=torch.float32))

    if boxes_list:
        batch_idx = torch.cat(b_idx_list, dim=0)
        bboxes = torch.cat(boxes_list, dim=0)
    else:
        batch_idx = torch.zeros((0,), dtype=torch.float32)
        bboxes = torch.zeros((0, 4), dtype=torch.float32)

    return {
        "img": imgs,
        "batch_idx": batch_idx,
        "bboxes": bboxes,
        "has_target": has_target,
        "expressions": exprs,
        "sources": sources,
        "gt_xyxy_px": per_img_gt_xyxy_px,
    }


def inject_hard_negative_expressions(
    batch: dict[str, Any],
    neg_prob: float,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Swap expressions across distinct images in-batch with probability ``neg_prob`` for no-target training.

    Converts selected positive samples into synthetic G-RefCOCO no-target negatives (``has_target=0``,
    empty GT boxes) when paired with a mismatched expression from another image in the same batch.
    """
    bs = len(batch["expressions"])
    if neg_prob <= 0.0 or bs < 2:
        return batch
    r = rng if rng is not None else random
    orig_exprs = list(batch["expressions"])
    exprs = list(orig_exprs)
    has_target = batch["has_target"].clone()
    dropped_indices: set[int] = set()

    for i in range(bs):
        if has_target[i].item() <= 0.5:
            continue
        if r.random() < neg_prob:
            # Pick a partner with a different original expression string
            candidates = [j for j in range(bs) if j != i and orig_exprs[j] != orig_exprs[i]]
            if not candidates:
                continue
            partner = r.choice(candidates)
            exprs[i] = orig_exprs[partner]
            has_target[i] = 0.0
            dropped_indices.add(i)

    if not dropped_indices:
        return batch

    keep_mask = torch.tensor([int(bi.item()) not in dropped_indices for bi in batch["batch_idx"]], dtype=torch.bool)
    out = dict(batch)
    out["expressions"] = exprs
    out["has_target"] = has_target
    out["batch_idx"] = batch["batch_idx"][keep_mask] if batch["batch_idx"].numel() > 0 else batch["batch_idx"]
    out["bboxes"] = batch["bboxes"][keep_mask] if batch["bboxes"].numel() > 0 else batch["bboxes"]
    return out


class CachedTokenEncoder:
    """Wrapper around ``CLIPTokenTextEncoder`` + CLIP tokenizer with LRU/dict caching."""

    def __init__(self, encoder: CLIPTokenTextEncoder, device: torch.device, max_cache: int = 500_000) -> None:
        """Initialize cached token encoder on ``device``."""
        import clip

        self._tokenize = clip.tokenize
        self.encoder = encoder.to(device).eval()
        self.device = device
        self.max_cache = int(max_cache)
        self._cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def encode_batch(self, expressions: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode a list of referring strings to ``(tokens [B, L, D], mask [B, L], pooled [B, D])``."""
        # Evict BEFORE computing missing so in-batch cache hits are never dropped mid-call.
        if len(self._cache) + len(expressions) > self.max_cache:
            self._cache.clear()
        missing = [e for e in expressions if e not in self._cache]
        if missing:
            uniq = list(dict.fromkeys(missing))
            tok_ids = self._tokenize(uniq, truncate=True).to(self.device)
            toks, mask, pooled = self.encoder(tok_ids)
            # Trim to actual max valid length per cached item (saves CPU RAM cleanly)
            for idx, expr in enumerate(uniq):
                vlen = max(1, int(mask[idx].sum().item()))
                self._cache[expr] = (
                    toks[idx, :vlen].half().cpu(),
                    mask[idx, :vlen].cpu(),
                    pooled[idx].half().cpu(),
                )

        items = [self._cache[e] for e in expressions]
        max_len = max(int(t.shape[0]) for t, _, _ in items)
        dim = int(items[0][0].shape[-1])
        bs = len(items)
        out_toks = torch.zeros((bs, max_len, dim), dtype=torch.float32)
        out_mask = torch.zeros((bs, max_len), dtype=torch.bool)
        out_pooled = torch.zeros((bs, dim), dtype=torch.float32)
        for i, (t, m, p) in enumerate(items):
            ll = int(t.shape[0])
            out_toks[i, :ll] = t.float()
            out_mask[i, :ll] = m
            out_pooled[i] = p.float()
        return out_toks.to(self.device), out_mask.to(self.device), out_pooled.to(self.device)


def load_ovd_base_checkpoint(
    model: LoopDetectionModel,
    weights_path: str | Path,
    device: torch.device,
    semfb_proto_cap: int = 365,
) -> dict[str, int]:
    """Load a trained Zero-Shot OVD checkpoint (auto-mounting MoLoRA & real prefix prototypes for V3-SemFB)."""
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    sd = ckpt.get("ema") or ckpt.get("model") or ckpt.get("state_dict") or ckpt if isinstance(ckpt, dict) else ckpt
    sd = {k: v for k, v in sd.items() if not k.startswith("criterion.")}

    # Auto-detect MoLoRA backbone weights (mirrors scripts/eval_loop_visual_prompt.py)
    has_molora = any(".experts." in k and ".backbone." in k for k in sd)
    if has_molora and hasattr(model.model[0], "backbone"):
        from ultralytics.nn.peft.molora import MoLoRAConfig, get_peft_molora_model

        bb = model.model[0].backbone
        # Infer rank & num_experts from first MoLoRA expert tensor
        rank, num_experts = 8, 4
        for k, v in sd.items():
            if ".experts.0.lora_A" in k and v.ndim >= 2:
                rank = int(v.shape[0])
                prefix = k.split(".experts.0.lora_A")[0]
                exp_ids = {
                    int(ek.split(".experts.")[1].split(".")[0]) for ek in sd if ek.startswith(prefix + ".experts.")
                }
                num_experts = max(exp_ids) + 1 if exp_ids else 4
                break
        target_modules = sorted(
            {
                k.split("model.0.backbone.")[1].split(".base_layer.")[0]
                for k in sd
                if k.startswith("model.0.backbone.") and ".base_layer." in k
            }
        )
        if target_modules:
            molora_cfg = MoLoRAConfig(
                r=rank,
                alpha=float(rank * 2),
                num_experts=num_experts,
                top_k=min(2, num_experts),
                target_modules=target_modules,
            )
            get_peft_molora_model(bb, molora_cfg)

    model_sd = model.state_dict()
    filtered = {k: v for k, v in sd.items() if k in model_sd and model_sd[k].shape == v.shape}
    model.load_state_dict(filtered, strict=False)
    # Install real canonical prefix prototypes (0..364 O365 core) so V3-SemFB uses a valid semantic manifold
    proto_keys = [k for k in sd if k.endswith(".prototypes") and sd[k].ndim == 2]
    n_protos = 0
    if proto_keys and hasattr(model.model[-1], "set_text_prototypes"):
        p_raw = sd[proto_keys[0]]
        n_keep = min(int(p_raw.shape[0]), max(1, int(semfb_proto_cap)))
        model.model[-1].set_text_prototypes(p_raw[:n_keep])
        if hasattr(model.model[-1], "fuse_text_adapter"):
            model.model[-1].fuse_text_adapter()
        n_protos = n_keep
    model.to(device)
    return {"loaded": len(filtered), "total_ckpt": len(sd), "has_molora": int(has_molora), "semfb_protos": n_protos}


@torch.no_grad()
def evaluate_rec(
    model: LoopDetectionModel,
    loader: DataLoader,
    text_encoder: CachedTokenEncoder,
    device: torch.device,
    eval_mode: str = "single",
    score_thr: float = 0.35,
    nms_iou: float = 0.55,
    exist_thr: float = 0.50,
    num_steps: int | None = None,
    use_amp: bool = True,
    is_ddp: bool = False,
) -> dict[str, Any]:
    """Evaluate Mode C Recurrent-REC globally and per source subset (supports 8-GPU DDP parallel eval)."""
    raw = model.module if isinstance(model, DDP) else model
    was_vl_train = bool(raw.vl_loop.training)
    raw.eval()

    pred_single_local: list[torch.Tensor] = []
    pred_multi_local: list[torch.Tensor] = []
    gt_boxes_local: list[torch.Tensor] = []
    sources_local: list[str] = []
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_amp and device.type == "cuda")
        else nullcontext()
    )

    for batch in loader:
        imgs = batch["img"].to(device, non_blocking=True)
        toks, mask, pooled = text_encoder.encode_batch(batch["expressions"])
        with amp_ctx:
            out = raw.forward_rec(imgs, toks, text_mask=mask, text_pooled=pooled, num_steps=num_steps)
        dec_s = decode_rec_predictions(
            dbox=out["dbox"],
            rec_prob=out["rec_prob"],
            exist_prob=None,
            mode="single",
        )
        dec_m = decode_rec_predictions(
            dbox=out["dbox"],
            rec_prob=out["rec_prob"],
            exist_prob=out["exist_prob"],
            mode="multi",
            score_thr=score_thr,
            nms_iou=nms_iou,
            exist_thr=exist_thr,
        )
        for (ps, _), (pm, _), gb, src in zip(dec_s, dec_m, batch["gt_xyxy_px"], batch["sources"]):
            pred_single_local.append(ps.cpu())
            pred_multi_local.append(pm.cpu())
            gt_boxes_local.append(gb.cpu())
            sources_local.append(str(src))

    if was_vl_train:
        raw.vl_loop.train()

    if is_ddp and dist.is_initialized():
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        local_payload = [
            (ps.tolist(), pm.tolist(), gb.tolist(), src)
            for ps, pm, gb, src in zip(pred_single_local, pred_multi_local, gt_boxes_local, sources_local)
        ]
        gathered: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_payload)
        if rank != 0:
            return {}
        n_exact = len(loader.dataset)
        pred_single_all: list[torch.Tensor] = []
        pred_multi_all: list[torch.Tensor] = []
        gt_boxes_all: list[torch.Tensor] = []
        sources_all: list[str] = []
        max_shard = max(len(g) for g in gathered)
        for j in range(max_shard):
            for r_idx in range(world_size):
                if j < len(gathered[r_idx]) and len(gt_boxes_all) < n_exact:
                    ps_l, pm_l, gb_l, src = gathered[r_idx][j]
                    pred_single_all.append(torch.tensor(ps_l, dtype=torch.float32).reshape(-1, 4))
                    pred_multi_all.append(torch.tensor(pm_l, dtype=torch.float32).reshape(-1, 4))
                    gt_boxes_all.append(torch.tensor(gb_l, dtype=torch.float32).reshape(-1, 4))
                    sources_all.append(src)
    else:
        pred_single_all = pred_single_local
        pred_multi_all = pred_multi_local
        gt_boxes_all = gt_boxes_local
        sources_all = sources_local

    main_preds = pred_multi_all if eval_mode == "multi" else pred_single_all
    metrics: dict[str, Any] = compute_rec_metrics(main_preds, gt_boxes_all, iou_thr=0.5)

    per_source: dict[str, dict[str, float]] = {}
    for src in sorted(set(sources_all)):
        idxs = [i for i, s in enumerate(sources_all) if s == src]
        use_multi = src in {"grefcoco", "humanref_cot"}
        p_sub = [pred_multi_all[i] if use_multi else pred_single_all[i] for i in idxs]
        g_sub = [gt_boxes_all[i] for i in idxs]
        per_source[src] = compute_rec_metrics(p_sub, g_sub, iou_thr=0.5)
    metrics["per_source"] = per_source
    return metrics


class _RECForwardWrapper(torch.nn.Module):
    """Thin wrapper routing ``forward(...)`` to ``LoopDetectionModel.forward_rec(...)`` for DDP gradient sync."""

    def __init__(self, model: LoopDetectionModel) -> None:
        """Bind wrapper to a ``LoopDetectionModel`` with attached ``vl_loop``."""
        super().__init__()
        self.model = model

    def forward(
        self,
        imgs: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        text_pooled: torch.Tensor,
        num_steps: int,
    ) -> dict[str, object]:
        """Delegate to ``self.model.forward_rec`` so DDP hooks fire cleanly."""
        return self.model.forward_rec(
            imgs,
            text_tokens,
            text_mask=text_mask,
            text_pooled=text_pooled,
            num_steps=num_steps,
        )


def main() -> None:
    """CLI entrypoint for Mode C (VL-Loop Recurrent-REC) training and evaluation."""
    parser = argparse.ArgumentParser(description="Train/evaluate Mode C VL-Loop Recurrent-REC on frozen OVD base.")
    parser.add_argument("--cfg", type=str, required=True, help="LoopDetectionModel YAML path.")
    parser.add_argument("--weights", type=str, required=True, help="Trained OVD base checkpoint (e.g. Ultra-v6/v7).")
    parser.add_argument(
        "--rec-weights", type=str, default="", help="Optional Mode C vl_loop checkpoint to resume/eval."
    )
    parser.add_argument(
        "--text-ckpt",
        type=str,
        default="/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S4/mobileclip2_s4.pt",
        help="CLIP/MobileCLIP2 checkpoint containing text transformer weights for token-level encoding.",
    )
    parser.add_argument("--train-manifest", type=str, default="", help="Canonical training REC JSONL manifest.")
    parser.add_argument("--val-manifest", type=str, required=True, help="Canonical validation REC JSONL manifest.")
    parser.add_argument("--eval-mode", type=str, choices=("single", "multi"), default="single")
    parser.add_argument("--eval-only", action="store_true", help="Run evaluation only without training.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="Per-GPU batch size.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--steps", type=int, default=2, help="Recurrent loop steps K during REC training/eval.")
    parser.add_argument("--num-heads", type=int, default=4, help="Cross-attention heads in VLLoopAdapter.")
    parser.add_argument("--rec-dim", type=int, default=128, help="REC readout embedding dimension.")
    parser.add_argument("--neg-expr-prob", type=float, default=0.15, help="In-batch negative expression swap prob.")
    parser.add_argument("--hflip-prob", type=float, default=0.35, help="Direction-aware horizontal flip prob.")
    parser.add_argument("--unfreeze-box-head", action="store_true", help="Optionally unfreeze OpenCodaHead.cv_box.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--save-dir", type=Path, default=Path("runs/loop_rec/exp"))
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    is_ddp = local_rank >= 0
    if is_ddp:
        dist.init_process_group(backend="nccl", timeout=timedelta(minutes=60))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        rank = dist.get_rank()
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        rank = 0

    def log(msg: str) -> None:
        if rank == 0:
            print(msg, flush=True)

    # 1. Load token-level text encoder
    tok_enc_mod = CLIPTokenTextEncoder.from_checkpoint(args.text_ckpt, map_location="cpu")
    text_dim = int(tok_enc_mod.output_dim)
    text_encoder = CachedTokenEncoder(tok_enc_mod, device=device)
    log(f"[ModeC-REC] Loaded CLIPTokenTextEncoder from {args.text_ckpt} (text_dim={text_dim})")

    # 2. Build LoopDetectionModel, restore OVD base weights, attach VL-Loop Mode C
    model = LoopDetectionModel(args.cfg, nc=80, verbose=False)
    model.set_loop_steps(args.steps)
    load_info = load_ovd_base_checkpoint(model, args.weights, device=device)
    log(
        f"[ModeC-REC] Loaded OVD base {args.weights}: "
        f"{load_info['loaded']}/{load_info['total_ckpt']} tensors (molora={bool(load_info['has_molora'])})"
    )

    model.attach_vl_loop(text_dim=text_dim, num_heads=args.num_heads, rec_dim=args.rec_dim)
    if args.rec_weights:
        r_ck = torch.load(args.rec_weights, map_location="cpu", weights_only=False)
        r_sd = r_ck.get("vl_loop", r_ck) if isinstance(r_ck, dict) else r_ck
        model.vl_loop.load_state_dict(r_sd, strict=True)
        log(f"[ModeC-REC] Restored vl_loop weights from {args.rec_weights}")

    n_train, n_frozen = model.freeze_ovd_base_for_rec(unfreeze_box_head=args.unfreeze_box_head)
    log(
        f"[ModeC-REC] Strict OVD freeze active | trainable={n_train / 1e6:.2f}M (vl_loop), "
        f"frozen={n_frozen / 1e6:.2f}M (Zero-Shot OVD base 100% untouched)"
    )

    val_ds = RECJsonlDataset(args.val_manifest, imgsz=args.imgsz, augment=False)
    val_sampler = DistributedSampler(val_ds, shuffle=False, drop_last=False) if is_ddp else None
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch * 2,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=rec_collate_fn,
    )

    if args.eval_only:
        metrics = evaluate_rec(
            model,
            val_loader,
            text_encoder,
            device=device,
            eval_mode=args.eval_mode,
            num_steps=args.steps,
            is_ddp=is_ddp,
        )
        if rank == 0:
            log(f"[ModeC-REC Eval] {json.dumps(metrics, indent=2)}")
        if is_ddp:
            dist.destroy_process_group()
        return

    if not args.train_manifest:
        raise ValueError("--train-manifest is required unless --eval-only is set.")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    train_ds = RECJsonlDataset(args.train_manifest, imgsz=args.imgsz, augment=True, hflip_prob=args.hflip_prob)
    sampler = DistributedSampler(train_ds, shuffle=True) if is_ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        collate_fn=rec_collate_fn,
    )

    criterion = RecurrentRECLoss(model).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = min(500, max(1, total_steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    rec_wrapper: torch.nn.Module = _RECForwardWrapper(model)
    ddp_runner: torch.nn.Module = (
        DDP(rec_wrapper, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else rec_wrapper
    )
    amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    best_score = -1.0
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.model.eval()
        model.vl_loop.train()

        t0 = time.time()
        running = torch.zeros(5, device=device)
        for step_i, batch in enumerate(train_loader, start=1):
            batch = inject_hard_negative_expressions(batch, neg_prob=args.neg_expr_prob)
            imgs = batch["img"].to(device, non_blocking=True)
            toks, mask, pooled = text_encoder.encode_batch(batch["expressions"])

            optimizer.zero_grad(set_to_none=True)
            with amp_ctx:
                preds = ddp_runner(imgs, toks, mask, pooled, args.steps)
                loss, items = criterion(preds, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            running += items.to(device)

            if rank == 0 and (step_i % 100 == 0 or step_i == len(train_loader)):
                avg = (running / step_i).tolist()
                log(
                    f"  [E{epoch:02d}/{args.epochs:02d} step {step_i}/{len(train_loader)}] "
                    f"t={time.time() - t0:.0f}s lr={scheduler.get_last_lr()[0]:.2e} "
                    f"box={avg[0]:.3f} rec={avg[1]:.3f} dfl={avg[2]:.3f} exist={avg[3]:.3f} mono={avg[4]:.3f}"
                )

        # Save checkpoint BEFORE eval so weights are always safe on disk
        if rank == 0:
            ckpt_payload = {
                "epoch": epoch,
                "vl_loop": model.vl_loop.state_dict(),
                "text_dim": text_dim,
                "num_heads": args.num_heads,
                "rec_dim": args.rec_dim,
                "ovd_base_weights": str(args.weights),
            }
            torch.save(ckpt_payload, args.save_dir / f"vl_loop_e{epoch:02d}.pt")

        # 8-GPU parallel distributed evaluation (~80s instead of 11 min single-GPU!)
        metrics = evaluate_rec(
            model,
            val_loader,
            text_encoder,
            device=device,
            eval_mode=args.eval_mode,
            num_steps=args.steps,
            is_ddp=is_ddp,
        )
        if rank == 0:
            score = metrics["pr_f1_1"] if args.eval_mode == "multi" else metrics["acc_at_05"]
            log(
                f"[E{epoch:02d} VAL] Acc@0.5={metrics['acc_at_05'] * 100:.2f}% | "
                f"Pr(F1=1)={metrics['pr_f1_1'] * 100:.2f}% | N-acc={metrics['n_acc'] * 100:.2f}% | "
                f"T-acc={metrics['t_acc'] * 100:.2f}% | mIoU={metrics['mean_iou'] * 100:.2f}%"
            )
            for s_name, s_m in metrics.get("per_source", {}).items():
                log(
                    f"  [E{epoch:02d} {s_name:12s}] Acc@0.5={s_m['acc_at_05'] * 100:.2f}% | "
                    f"Pr(F1=1)={s_m['pr_f1_1'] * 100:.2f}% | mIoU={s_m['mean_iou'] * 100:.2f}% "
                    f"(n={int(s_m['n_samples'])})"
                )
            ckpt_payload["metrics"] = metrics
            torch.save(ckpt_payload, args.save_dir / f"vl_loop_e{epoch:02d}.pt")
            if score > best_score:
                best_score = score
                torch.save(ckpt_payload, args.save_dir / "vl_loop_best.pt")
        if is_ddp:
            dist.barrier()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
