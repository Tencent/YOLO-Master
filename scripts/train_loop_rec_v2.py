#!/usr/bin/env python3
"""DDP Trainer & Evaluator for Mode C ``VL-Loop v2`` (Geometry-Aware Object-Query Recurrent REC).

Strictly freezes the Mode A/B ``LoopDetectionModel`` backbone + neck + loop + detection head
(zero contamination, zero overhead for Mode A/B), extracts Top-Q class-agnostic object proposals
from ``cv_obj``, and trains ONLY ``VLLoopV2Refiner`` (~8-12M params):
  - Multi-hop ``Region <-> Region (10-D 2D relative geometry bias) <-> Text`` reasoning loop
  - Zero-initialized ``Delta-Box`` refinement head (CIoU + L1)
  - GLIP-style ``Token-Region`` fine-grained alignment loss (for attribute grounding in RefCOCO+)
  - G-RefCOCO no-target existence BCE
  - Pluggable upstream text encoder: ``mobileclip2_s4`` (768-d) or any local HuggingFace bidirectional
    encoder (e.g. ``DeBERTa-v3-large`` 1024-d).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from scripts.train_loop_rec import (
    CachedTokenEncoder,
    RECJsonlDataset,
    inject_hard_negative_expressions,
    load_ovd_base_checkpoint,
    rec_collate_fn,
)
from ultralytics.nn.modules.vl_loop import CLIPTokenTextEncoder
from ultralytics.nn.modules.vl_loop_v2 import VLLoopV2Refiner
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.loss_rec import compute_rec_metrics
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy


class FrozenHFTextTokenEncoder:
    """Frozen HuggingFace causal/encoder LLM token extractor (e.g. local Qwen3-0.6B) in bf16/fp16."""

    def __init__(
        self,
        ckpt_path: Path,
        device: torch.device,
        max_len: int = 48,
        max_cache: int = 8192,
    ) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.max_len = int(max_len)
        self.max_cache = int(max_cache)
        self._cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path), trust_remote_code=True, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        self.dtype = dtype if device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(
            str(ckpt_path),
            torch_dtype=self.dtype,
            trust_remote_code=True,
            local_files_only=True,
        ).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.output_dim = int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode_batch(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(tokens [B, L, D], mask [B, L] bool)`` on ``self.device``."""
        if len(self._cache) >= self.max_cache:
            self._cache.clear()
        miss = list(dict.fromkeys(t for t in texts if t not in self._cache))
        batch_local: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if miss:
            enc = self.tokenizer(
                miss,
                padding=True,
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            hidden = out.last_hidden_state.detach()  # [M, L, D]
            mask = enc["attention_mask"].bool()
            for i, txt in enumerate(miss):
                vlen = int(mask[i].sum().item())
                item = (hidden[i, : max(1, vlen)].to(dtype=torch.float16).cpu(), mask[i, : max(1, vlen)].cpu())
                batch_local[txt] = item
                if len(self._cache) < self.max_cache:
                    self._cache[txt] = item

        seqs = [batch_local[t] if t in batch_local else self._cache[t] for t in texts]
        max_l = max(int(s[0].shape[0]) for s in seqs)
        bs = len(seqs)
        out_t = torch.zeros((bs, max_l, self.output_dim), device=self.device, dtype=torch.float32)
        out_m = torch.zeros((bs, max_l), device=self.device, dtype=torch.bool)
        for i, (h_i, m_i) in enumerate(seqs):
            li = int(h_i.shape[0])
            out_t[i, :li] = h_i.to(device=self.device, dtype=torch.float32)
            out_m[i, :li] = m_i.to(device=self.device)
        return out_t, out_m


class VisionDominantDualTextRefiner(torch.nn.Module):
    """Wraps ``VLLoopV2Refiner`` with a vision-dominant gated projection of auxiliary LLM tokens.

    Keeps the aligned ``MobileCLIP2`` token stream intact and appends gated projected LLM tokens
    (gate initialized conservatively via ``tanh(0.15)`` so visual grounding leads at step 0 while
    letting gradients recruit LLM semantics for attribute/reasoning expressions).
    """

    def __init__(
        self,
        refiner: VLLoopV2Refiner,
        aux_dim: int,
        text_dim: int,
        gate_init: float = 0.15,
    ) -> None:
        super().__init__()
        self.refiner = refiner
        self.aux_proj = torch.nn.Linear(int(aux_dim), int(text_dim), bias=False)
        self.aux_norm = torch.nn.LayerNorm(int(text_dim))
        self.aux_gate = torch.nn.Parameter(torch.tensor(float(gate_init)))

    def forward(
        self,
        feats: list[torch.Tensor],
        prop_boxes_xyxy: torch.Tensor,
        prop_obj: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        *,
        aux_tokens: torch.Tensor | None = None,
        aux_mask: torch.Tensor | None = None,
        img_h: float = 640.0,
        img_w: float = 640.0,
        num_steps: int = 3,
    ) -> dict[str, Any]:
        if aux_tokens is not None and aux_mask is not None:
            g = torch.tanh(self.aux_gate).to(dtype=text_tokens.dtype)
            proj_aux = g * self.aux_norm(self.aux_proj(aux_tokens.to(dtype=self.aux_proj.weight.dtype)))
            text_tokens = torch.cat([text_tokens, proj_aux.to(dtype=text_tokens.dtype)], dim=1)
            text_mask = torch.cat([text_mask, aux_mask.to(device=text_mask.device, dtype=text_mask.dtype)], dim=1)
        return self.refiner(
            feats,
            prop_boxes_xyxy,
            prop_obj,
            text_tokens,
            text_mask,
            img_h=img_h,
            img_w=img_w,
            num_steps=num_steps,
        )


def _box_iou_matrix(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU ``[Q, G]`` between ``xyxy`` boxes."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), device=boxes1.device, dtype=torch.float32)
    b1, b2 = boxes1.float(), boxes2.float()
    lt = torch.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = torch.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    a1 = ((b1[:, 2] - b1[:, 0]).clamp(min=0.0) * (b1[:, 3] - b1[:, 1]).clamp(min=0.0))[:, None]
    a2 = ((b2[:, 2] - b2[:, 0]).clamp(min=0.0) * (b2[:, 3] - b2[:, 1]).clamp(min=0.0))[None, :]
    return inter / (a1 + a2 - inter).clamp(min=1e-7)


def compute_vl_loop_v2_loss(
    out: dict[str, Any],
    prop_boxes_xyxy: torch.Tensor,
    gt_batch_idx: torch.Tensor,
    gt_boxes_xywh_norm: torch.Tensor,
    has_target: torch.Tensor,
    text_mask: torch.Tensor,
    *,
    img_h: float,
    img_w: float,
    pos_iou_thr: float = 0.50,
    w_box: float = 2.0,
    w_exist: float = 1.0,
    w_mono: float = 0.3,
    w_tok_align: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Deep-supervised loss for ``VLLoopV2Refiner`` over Top-Q proposals.

    Returns ``(total_loss, stats_dict)``.
    """
    step_logits: list[torch.Tensor] = out["step_logits"]
    step_boxes: list[torch.Tensor] = out["step_boxes"]
    exist_logit: torch.Tensor = out["exist_logit"]
    tok_region_logits: torch.Tensor = out["tok_region_logits"]

    bs, num_q = step_logits[-1].shape
    device = step_logits[-1].device

    # Build soft IoU-weighted proposal targets [B, Q] and matched GT xyxy boxes [B, Q, 4]
    targets = torch.zeros((bs, num_q), device=device, dtype=torch.float32)
    pos_mask = torch.zeros((bs, num_q), device=device, dtype=torch.bool)
    matched_gt = torch.zeros((bs, num_q, 4), device=device, dtype=torch.float32)

    if gt_boxes_xywh_norm.numel() > 0:
        gt_xyxy_px = xywh2xyxy(gt_boxes_xywh_norm.float())
        gt_xyxy_px[:, [0, 2]] *= float(img_w)
        gt_xyxy_px[:, [1, 3]] *= float(img_h)
        b_idx = gt_batch_idx.long()
        for b in range(bs):
            gb = gt_xyxy_px[b_idx == b]
            if gb.numel() == 0:
                continue
            ious = _box_iou_matrix(prop_boxes_xyxy[b], gb)  # [Q, G]
            max_iou, best_g = ious.max(dim=-1)
            # Always keep the single best overlapping proposal for each GT box
            best_q_per_gt = ious.argmax(dim=0)
            pm = max_iou >= float(pos_iou_thr)
            pm[best_q_per_gt] = True
            pos_mask[b] = pm
            targets[b, pm] = max_iou[pm].clamp(0.1, 1.0)
            matched_gt[b] = gb[best_g]

    # 1. Deep step-wise proposal referring BCE (final step gets highest weight)
    n_steps = len(step_logits)
    step_weights = [0.5] * (n_steps - 1) + [1.0] if n_steps > 1 else [1.0]
    w_sum = sum(step_weights)
    l_cls = torch.zeros((), device=device, dtype=torch.float32)
    pos_w = torch.tensor(4.0, device=device, dtype=torch.float32)
    for sw, logits_s in zip(step_weights, step_logits):
        l_cls = l_cls + (sw / w_sum) * F.binary_cross_entropy_with_logits(
            logits_s.float(), targets, pos_weight=pos_w
        )

    # 2. Delta-Box refinement CIoU + normalized L1 on matched proposals
    l_box = torch.zeros((), device=device, dtype=torch.float32)
    if pos_mask.any():
        pb_last = step_boxes[-1][pos_mask].float()
        gb_pos = matched_gt[pos_mask].float()
        ciou = bbox_iou(pb_last, gb_pos, xywh=False, CIoU=True).squeeze(-1)
        l_ciou = (1.0 - ciou).mean()
        scale_wh = torch.tensor([img_w, img_h, img_w, img_h], device=device, dtype=torch.float32)
        l_l1 = F.smooth_l1_loss(pb_last / scale_wh, gb_pos / scale_wh, beta=0.05)
        l_box = l_ciou + l_l1

    # 3. Target-existence BCE for G-RefCOCO no-target rejection
    l_exist = F.binary_cross_entropy_with_logits(exist_logit.float(), has_target.float().to(device))

    # 4. Monotonic refinement margin across recurrent steps (step K sharper than step 1 on positives)
    l_mono = torch.zeros((), device=device, dtype=torch.float32)
    if n_steps >= 2 and pos_mask.any():
        l_mono = F.relu(step_logits[0][pos_mask].detach().float() - step_logits[-1][pos_mask].float() + 0.05).mean()

    # 5. GLIP-style Token-Region alignment (mean valid token logit matches proposal target)
    l_tok = torch.zeros((), device=device, dtype=torch.float32)
    if w_tok_align > 0.0:
        valid_t = text_mask.to(device=device, dtype=torch.float32)
        tok_mean = (tok_region_logits.float() * valid_t.unsqueeze(1)).sum(dim=-1) / valid_t.sum(
            dim=-1, keepdim=True
        ).clamp_min(1.0)
        l_tok = F.binary_cross_entropy_with_logits(tok_mean, targets, pos_weight=pos_w)

    total = l_cls + float(w_box) * l_box + float(w_exist) * l_exist + float(w_mono) * l_mono + float(w_tok_align) * l_tok
    stats = {
        "loss": float(total.detach()),
        "cls": float(l_cls.detach()),
        "box": float(l_box.detach()),
        "exist": float(l_exist.detach()),
        "mono": float(l_mono.detach()),
        "tok": float(l_tok.detach()),
        "pos_q": float(pos_mask.sum().item()),
    }
    return total, stats


@torch.no_grad()
def extract_ovd_proposals(
    base_model: LoopDetectionModel,
    imgs: torch.Tensor,
    top_q: int = 64,
    pooled_text: torch.Tensor | None = None,
    lang_prop_alpha: float = 0.0,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Run frozen Mode A/B OVD base and return ``(feats [P3,P4,P5], top_boxes_xyxy [B,Q,4], top_obj [B,Q])``."""
    base_model.eval()
    out = base_model(imgs)
    feats = list(out["feats"])
    dbox_xywh = out["dbox"]  # [B, 4, N]
    obj_probs = out["obj_last"]  # [B, N]

    bs, num_a = obj_probs.shape
    q_eff = min(int(top_q), num_a)
    obj_f = obj_probs.float()
    sel_score = obj_f
    if lang_prop_alpha > 0.0 and pooled_text is not None:
        steps_pred = out.get("steps_pred") or []
        last_step = steps_pred[-1] if steps_pred else {}
        emb_src = last_step.get("emb_match")
        if emb_src is None:
            emb_src = last_step.get("emb")
        if emb_src is not None and int(emb_src.shape[-1]) == int(pooled_text.shape[-1]):
            emb_n = torch.nn.functional.normalize(emb_src.float(), dim=-1)
            txt_n = torch.nn.functional.normalize(pooled_text.float(), dim=-1).unsqueeze(1)
            lang_sim = (emb_n * txt_n).sum(dim=-1).clamp(0.0, 1.0)
            a = float(max(0.0, min(1.0, lang_prop_alpha)))
            sel_score = obj_f.clamp_min(1e-6).pow(1.0 - a) * (lang_sim + 1e-4).pow(a)

    _, top_idx = torch.topk(sel_score, k=q_eff, dim=-1)
    top_obj = torch.gather(obj_f, dim=1, index=top_idx)
    boxes_xyxy = xywh2xyxy(dbox_xywh.transpose(1, 2).float())
    top_boxes = torch.gather(boxes_xyxy, dim=1, index=top_idx.unsqueeze(-1).expand(bs, q_eff, 4))
    return feats, top_boxes, top_obj


@torch.no_grad()
def evaluate_v2(
    base_model: LoopDetectionModel,
    refiner: VLLoopV2Refiner,
    loader: DataLoader,
    text_encoder: CachedTokenEncoder,
    *,
    device: torch.device,
    top_q: int = 64,
    num_steps: int = 3,
    eval_mode: str = "single",
    imgsz: int = 640,
    lang_prop_alpha: float = 0.0,
    aux_text_encoder: FrozenHFTextTokenEncoder | None = None,
) -> dict[str, Any]:
    """Evaluate VL-Loop v2 refiner on REC / G-RefCOCO validation manifest."""
    refiner.eval()
    all_pred: list[torch.Tensor] = []
    all_gt: list[torch.Tensor] = []
    per_src_pred: dict[str, list[torch.Tensor]] = {}
    per_src_gt: dict[str, list[torch.Tensor]] = {}

    for batch in loader:
        imgs = batch["img"].to(device, non_blocking=True)
        toks, mask, pooled = text_encoder.encode_batch(batch["expressions"])
        feats, p_boxes, p_obj = extract_ovd_proposals(
            base_model, imgs, top_q=top_q, pooled_text=pooled, lang_prop_alpha=lang_prop_alpha
        )
        if aux_text_encoder is not None:
            aux_toks, aux_mask = aux_text_encoder.encode_batch(batch["expressions"])
            out = refiner(
                feats,
                p_boxes,
                p_obj,
                toks,
                mask,
                aux_tokens=aux_toks,
                aux_mask=aux_mask,
                img_h=float(imgsz),
                img_w=float(imgsz),
                num_steps=num_steps,
            )
            mask_eval = torch.cat([mask, aux_mask.to(device=mask.device, dtype=mask.dtype)], dim=1)
        else:
            out = refiner(
                feats, p_boxes, p_obj, toks, mask, img_h=float(imgsz), img_w=float(imgsz), num_steps=num_steps
            )
            mask_eval = mask
        _ = mask_eval
        probs = out["rec_prob"].float()
        boxes = out["refined_boxes"].float()
        e_prob = out["exist_prob"].float()

        for b in range(int(imgs.shape[0])):
            if eval_mode == "multi" and float(e_prob[b].item()) < 0.5:
                pred_b = boxes.new_zeros((0, 4))
            else:
                ti = int(probs[b].argmax().item())
                pred_b = boxes[b, ti : ti + 1]
            gt_b = batch["gt_xyxy_px"][b]
            src = str(batch["sources"][b])
            all_pred.append(pred_b.cpu())
            all_gt.append(gt_b.cpu())
            per_src_pred.setdefault(src, []).append(pred_b.cpu())
            per_src_gt.setdefault(src, []).append(gt_b.cpu())

    metrics = compute_rec_metrics(all_pred, all_gt, iou_thr=0.5)
    metrics["per_source"] = {
        s: compute_rec_metrics(per_src_pred[s], per_src_gt[s], iou_thr=0.5) for s in sorted(per_src_pred)
    }
    return metrics


def main() -> None:
    """CLI entrypoint for VL-Loop v2 DDP training."""
    parser = argparse.ArgumentParser(description="Train pluggable VL-Loop v2 Geometry-Aware REC Refiner.")
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Frozen OVD base checkpoint (Ultra-v6/v7/v8).")
    parser.add_argument("--text-ckpt", type=Path, required=True, help="MobileCLIP2-S4 checkpoint for token encoder.")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--top-q", type=int, default=64, help="Top-Q object proposals per image (default 64).")
    parser.add_argument(
        "--lang-prop-alpha",
        type=float,
        default=0.0,
        help="Mode C v3-a: language-conditioned proposal scoring blend (0=obj only, e.g. 0.35).",
    )
    parser.add_argument(
        "--aux-llm-ckpt",
        type=str,
        default="",
        help="Mode C v3-b: optional frozen local HuggingFace LLM path (e.g. Qwen3-0.6B) for vision-dominant dual text.",
    )
    parser.add_argument("--aux-llm-maxlen", type=int, default=48, help="Max token length for auxiliary LLM encoder.")
    parser.add_argument(
        "--aux-gate-init",
        type=float,
        default=0.15,
        help="Initial tanh gate parameter for auxiliary LLM token stream (vision-dominant).",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=3, help="Recurrent geometry reasoning hops (default 3).")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--neg-expr-prob", type=float, default=0.15)
    parser.add_argument("--hflip-prob", type=float, default=0.35)
    parser.add_argument("--eval-mode", type=str, default="single", choices=["single", "multi"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-dir", type=Path, default=Path("runs/loop_rec_v2/exp"))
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

    tok_enc_mod = CLIPTokenTextEncoder.from_checkpoint(args.text_ckpt, map_location="cpu")
    text_dim = int(tok_enc_mod.output_dim)
    text_encoder = CachedTokenEncoder(tok_enc_mod, device=device, max_cache=500_000)
    aux_text_encoder: FrozenHFTextTokenEncoder | None = None
    if str(args.aux_llm_ckpt).strip():
        aux_text_encoder = FrozenHFTextTokenEncoder(
            Path(args.aux_llm_ckpt),
            device=device,
            max_len=args.aux_llm_maxlen,
        )
        log(f"[VL-Loop v3-b] Frozen aux LLM loaded: {args.aux_llm_ckpt} (dim={aux_text_encoder.output_dim})")

    base_model = LoopDetectionModel(args.cfg, nc=80, verbose=False)
    base_model.set_loop_steps(2)
    load_info = load_ovd_base_checkpoint(base_model, args.weights, device=device)
    base_model.to(device).eval()
    for p in base_model.parameters():
        p.requires_grad = False
    feat_ch = int(base_model.model[1].channels)
    log(
        f"[VL-Loop v2] Frozen OVD base {args.weights} ({load_info['loaded']}/{load_info['total_ckpt']}) | "
        f"feat_ch={feat_ch}, text_dim={text_dim}, top_q={args.top_q}, steps={args.steps}"
    )

    refiner_core = VLLoopV2Refiner(
        feat_channels=feat_ch,
        text_dim=text_dim,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_steps=args.steps,
        use_delta_box=True,
    )
    refiner: torch.nn.Module = (
        VisionDominantDualTextRefiner(
            refiner_core,
            aux_dim=aux_text_encoder.output_dim,
            text_dim=text_dim,
            gate_init=args.aux_gate_init,
        )
        if aux_text_encoder is not None
        else refiner_core
    ).to(device)
    n_train = sum(p.numel() for p in refiner.parameters())
    log(f"[VL-Loop v2] Trainable refiner params: {n_train / 1e6:.2f}M (base 100% frozen)")

    args.save_dir.mkdir(parents=True, exist_ok=True)
    train_ds = RECJsonlDataset(args.train_manifest, imgsz=args.imgsz, augment=True, hflip_prob=args.hflip_prob)
    val_ds = RECJsonlDataset(args.val_manifest, imgsz=args.imgsz, augment=False)
    tr_sampler = DistributedSampler(train_ds, shuffle=True) if is_ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=(tr_sampler is None),
        sampler=tr_sampler,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        collate_fn=rec_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch * 2,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=rec_collate_fn,
    )

    ddp_refiner: torch.nn.Module = DDP(refiner, device_ids=[local_rank]) if is_ddp else refiner
    optimizer = torch.optim.AdamW(ddp_refiner.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup = min(500, max(1, total_steps // 20))

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        p = float(s - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    best_acc = -1.0
    for ep in range(args.epochs):
        if tr_sampler is not None:
            tr_sampler.set_epoch(ep)
        ddp_refiner.train()
        for step, batch in enumerate(train_loader, start=1):
            batch = inject_hard_negative_expressions(batch, neg_prob=args.neg_expr_prob)
            imgs = batch["img"].to(device, non_blocking=True)
            toks, mask, pooled = text_encoder.encode_batch(batch["expressions"])
            feats, p_boxes, p_obj = extract_ovd_proposals(
                base_model, imgs, top_q=args.top_q, pooled_text=pooled, lang_prop_alpha=args.lang_prop_alpha
            )
            if aux_text_encoder is not None:
                aux_toks, aux_mask = aux_text_encoder.encode_batch(batch["expressions"])
                out = ddp_refiner(
                    feats,
                    p_boxes,
                    p_obj,
                    toks,
                    mask,
                    aux_tokens=aux_toks,
                    aux_mask=aux_mask,
                    img_h=float(args.imgsz),
                    img_w=float(args.imgsz),
                    num_steps=args.steps,
                )
                loss_mask = torch.cat([mask, aux_mask.to(device=mask.device, dtype=mask.dtype)], dim=1)
            else:
                out = ddp_refiner(
                    feats, p_boxes, p_obj, toks, mask, img_h=float(args.imgsz), img_w=float(args.imgsz), num_steps=args.steps
                )
                loss_mask = mask
            loss, st = compute_vl_loop_v2_loss(
                out,
                p_boxes,
                batch["batch_idx"].to(device),
                batch["bboxes"].to(device),
                batch["has_target"].to(device),
                loss_mask,
                img_h=float(args.imgsz),
                img_w=float(args.imgsz),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_refiner.parameters(), max_norm=10.0)
            optimizer.step()
            scheduler.step()
            if rank == 0 and (step % 200 == 0 or step == len(train_loader)):
                log(
                    f"  [E{ep + 1:02d}/{args.epochs} step {step}/{len(train_loader)}] "
                    f"lr={scheduler.get_last_lr()[0]:.2e} loss={st['loss']:.3f} cls={st['cls']:.3f} "
                    f"box={st['box']:.3f} exist={st['exist']:.3f} tok={st['tok']:.3f}"
                )

        if rank == 0:
            raw_r = ddp_refiner.module if is_ddp else ddp_refiner
            if isinstance(raw_r, VisionDominantDualTextRefiner):
                ckpt_payload: dict[str, Any] = {
                    "vl_loop_v2": raw_r.refiner.state_dict(),
                    "aux_llm_proj": raw_r.aux_proj.state_dict(),
                    "aux_llm_norm": raw_r.aux_norm.state_dict(),
                    "aux_llm_gate": raw_r.aux_gate.detach().cpu(),
                    "epoch": ep + 1,
                }
            else:
                ckpt_payload = {"vl_loop_v2": raw_r.state_dict(), "epoch": ep + 1}
            torch.save(ckpt_payload, args.save_dir / f"vl_loop_v2_e{ep + 1:02d}.pt")
            metrics = evaluate_v2(
                base_model,
                raw_r,
                val_loader,
                text_encoder,
                device=device,
                top_q=args.top_q,
                num_steps=args.steps,
                eval_mode=args.eval_mode,
                imgsz=args.imgsz,
                lang_prop_alpha=args.lang_prop_alpha,
                aux_text_encoder=aux_text_encoder,
            )
            if isinstance(raw_r, VisionDominantDualTextRefiner):
                metrics["aux_gate_tanh"] = float(torch.tanh(raw_r.aux_gate.detach()).item())
            log(f"[E{ep + 1:02d} VAL] {json.dumps(metrics)}")
            if metrics["acc_at_05"] > best_acc:
                best_acc = metrics["acc_at_05"]
                ckpt_payload["metrics"] = metrics
                torch.save(ckpt_payload, args.save_dir / "vl_loop_v2_best.pt")
        if is_ddp:
            dist.barrier()

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
