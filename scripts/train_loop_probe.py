"""DDP training & Go/No-Go diagnostic probe script for YOLO-Master-Loop on 2xA800 nodes.

Runs ``LoopDetectionModel`` with Ultralytics' native detection dataloader and logs:
1. All 6 loss components (``box, cls, obj, mono, open, proto``) + ``mean_drift`` + ``tau``.
2. ``Known / Unknown / BG`` mean Agnostic Objectness ``O^(K)`` (Agnostic Obj health check).
3. OWOD metrics (``U-Recall``, ``A-OSE``, ``WI``) on ``val2017_open`` (20 Known + 60 Unknown).
4. Gate 2 AUROC / FPR@95TPR comparing ``U_unk`` (with ``delta_E`` damping) against
   static energy ``E^(K)`` and static confidence ``1 - max p^(K)``.

Example (launch in parallel on two 2xA800 nodes):
    # Node 1: Loop-GeoConsistency (primary)
    torchrun --nproc_per_node=2 scripts/train_loop_probe.py \\
        --data /data/voc_coco_t1/voc_coco_t1.yaml \\
        --obj-neg-mode loop_geo --num-steps 2 --epochs 100 --batch 128 \\
        --save-dir runs/loop_probe/loop_geo_k2

    # Node 2: EMA-Soft (PROB-style ablation)
    torchrun --nproc_per_node=2 scripts/train_loop_probe.py \\
        --data /data/voc_coco_t1/voc_coco_t1.yaml \\
        --obj-neg-mode ema_soft --num-steps 2 --epochs 100 --batch 128 \\
        --save-dir runs/loop_probe/ema_soft_k2
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.metrics_open import compute_auroc_fpr95, compute_obj_health_stats, compute_owod_metrics
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.torch_utils import ModelEMA


def _setup_ddp() -> tuple[int, int, int, torch.device]:
    """Initialize DDP if launched via ``torchrun``; otherwise run single-GPU/CPU."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        from datetime import timedelta

        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=120))
        return rank, local_rank, world_size, device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def _cleanup_ddp(world_size: int) -> None:
    """Destroy DDP process group cleanly."""
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def _unwrap(model: torch.nn.Module) -> LoopDetectionModel:
    """Return underlying ``LoopDetectionModel`` from DDP wrapper."""
    return model.module if isinstance(model, DDP) else model


def _load_open_gt_boxes(label_path: Path, imgsz: int) -> tuple[np.ndarray, np.ndarray]:
    """Load Known (0..19) and Unknown (20) GT boxes in ``xyxy`` pixel coordinates."""
    known, unk = [], []
    if label_path.exists():
        for raw in label_path.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, w, h = (float(v) * imgsz for v in parts[1:5])
            box = [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
            if cls_id < 20:
                known.append(box)
            else:
                unk.append(box)
    k_arr = np.asarray(known, dtype=np.float32).reshape(-1, 4) if known else np.zeros((0, 4), dtype=np.float32)
    u_arr = np.asarray(unk, dtype=np.float32).reshape(-1, 4) if unk else np.zeros((0, 4), dtype=np.float32)
    return k_arr, u_arr


def _pairwise_iou_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between ``[N, 4]`` and ``[M, 4]`` xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-7)


@torch.no_grad()
def evaluate_open_probe(
    model: LoopDetectionModel,
    val_loader,
    open_labels_dir: Path,
    device: torch.device,
    imgsz: int,
    max_batches: int = 40,
    known_conf_thresh: float = 0.25,
    unk_score_thresh: float = 0.25,
) -> dict[str, float]:
    """Run fast open-set & Gate 2 uncertainty diagnostic probe on ``val2017_open``."""
    model.eval()
    owod_preds: list[dict[str, np.ndarray]] = []
    owod_gts: list[dict[str, np.ndarray]] = []

    all_obj, all_k_mask, all_u_mask, all_bg_mask = [], [], [], []
    all_u_unk, all_e_k, all_stat_conf, all_ood_label = [], [], [], []

    for b_idx, batch in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        imgs = batch["img"].to(device, non_blocking=True).float() / 255.0
        out = model(imgs)
        bs = imgs.shape[0]
        im_files = batch.get("im_file", [])

        dbox_xyxy = xywh2xyxy(out["dbox"].transpose(1, 2))  # [B, N, 4]
        cls_probs = torch.sigmoid(out["sim_last"])  # [B, N, Nc]
        max_p = cls_probs.max(dim=-1).values  # [B, N]
        obj_k = out["obj_last"]  # [B, N]
        u_unk = out["U_unk"]  # [B, N]
        e_k = out["E_K"]  # [B, N]

        for i in range(bs):
            stem = Path(im_files[i]).stem if i < len(im_files) else f"{b_idx}_{i}"
            g_known, g_unk = _load_open_gt_boxes(open_labels_dir / f"{stem}.txt", imgsz=imgsz)

            boxes_i = dbox_xyxy[i].cpu().numpy()
            max_p_i = max_p[i].cpu().numpy()
            obj_i = obj_k[i].cpu().numpy()
            u_unk_i = u_unk[i].cpu().numpy()
            e_k_i = e_k[i].cpu().numpy()

            # Subsample top-200 foreground candidates by objectness for fast probe diagnostics
            top_idx = np.argsort(-obj_i)[:200]
            cand_boxes = boxes_i[top_idx]
            cand_obj = obj_i[top_idx]
            cand_max_p = max_p_i[top_idx]
            cand_u_unk = u_unk_i[top_idx]
            cand_e_k = e_k_i[top_idx]

            iou_k = _pairwise_iou_np(cand_boxes, g_known).max(axis=1) if len(g_known) > 0 else np.zeros(len(top_idx))
            iou_u = _pairwise_iou_np(cand_boxes, g_unk).max(axis=1) if len(g_unk) > 0 else np.zeros(len(top_idx))

            k_mask = iou_k >= 0.5
            u_mask = (~k_mask) & (iou_u >= 0.5)
            bg_mask = (iou_k < 0.1) & (iou_u < 0.1)

            all_obj.append(cand_obj)
            all_k_mask.append(k_mask)
            all_u_mask.append(u_mask)
            all_bg_mask.append(bg_mask)

            # Gate 2 OOD separation among foreground proposals (Known vs Unknown)
            fg_eval = k_mask | u_mask
            if fg_eval.any():
                all_u_unk.append(cand_u_unk[fg_eval])
                all_e_k.append(cand_e_k[fg_eval])
                all_stat_conf.append(1.0 - cand_max_p[fg_eval])
                all_ood_label.append(u_mask[fg_eval].astype(np.int32))

            p_known = cand_boxes[(cand_obj * cand_max_p) >= known_conf_thresh]
            p_unk = cand_boxes[cand_u_unk >= unk_score_thresh]
            owod_preds.append({"known_boxes": p_known, "unknown_boxes": p_unk})
            owod_gts.append({"known_boxes": g_known, "unknown_boxes": g_unk})

    metrics: dict[str, float] = {}
    metrics.update(compute_owod_metrics(owod_preds, owod_gts, iou_thresh=0.5))

    if all_obj:
        metrics.update(
            compute_obj_health_stats(
                np.concatenate(all_obj),
                np.concatenate(all_k_mask),
                np.concatenate(all_u_mask),
                np.concatenate(all_bg_mask),
            )
        )
    if all_ood_label:
        labels = np.concatenate(all_ood_label)
        m_u_unk = compute_auroc_fpr95(np.concatenate(all_u_unk), labels)
        m_e_k = compute_auroc_fpr95(np.concatenate(all_e_k), labels)
        m_conf = compute_auroc_fpr95(np.concatenate(all_stat_conf), labels)
        metrics["auroc_u_unk"] = m_u_unk["auroc"]
        metrics["fpr95_u_unk"] = m_u_unk["fpr95"]
        metrics["auroc_static_energy"] = m_e_k["auroc"]
        metrics["auroc_static_conf"] = m_conf["auroc"]
        metrics["auroc_gain_vs_energy"] = m_u_unk["auroc"] - m_e_k["auroc"]

    model.train()
    return metrics


@torch.no_grad()
def _compute_ema_k3_teacher(
    ema_model: LoopDetectionModel,
    imgs: torch.Tensor,
    active_ids: torch.Tensor | None,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> dict[str, torch.Tensor]:
    """Run EMA teacher at ``K=3`` slow-thinking steps to generate missing-label exemption & promotion signals."""
    ema_model.eval()
    prev_k = ema_model.get_loop_block().num_steps if ema_model.get_loop_block() is not None else 2
    ema_model.set_loop_steps(3)
    ema_head = ema_model.model[-1]
    ema_head.set_active_classes(active_ids.to(imgs.device) if active_ids is not None else None)
    try:
        with torch.amp.autocast(device_type=imgs.device.type, dtype=amp_dtype, enabled=use_amp):
            out3 = ema_model(imgs)
            b1_dist = ema_head.forward_box(out3["first_feats"], f0=out3.get("f0"))["box_dist"]
            dbox1 = ema_head.decode_boxes(b1_dist, out3["first_feats"])
        box1_xyxy = xywh2xyxy(dbox1.float().transpose(1, 2))
        box3_xyxy = xywh2xyxy(out3["dbox"].float().transpose(1, 2))
        iou_1_3 = bbox_iou(box1_xyxy, box3_xyxy, xywh=False).squeeze(-1).clamp(0.0, 1.0)
        return {
            "obj": out3["obj_last"].detach().float(),
            "sim": out3["sim_last"].detach().float(),
            "drift": out3["drift"].detach().float(),
            "delta_E": out3["delta_E"].detach().float(),
            "box_iou_1_k": iou_1_3.detach().float(),
        }
    finally:
        ema_head.set_active_classes(None)
        ema_model.set_loop_steps(prev_k)


@torch.no_grad()
def build_hard_neg_table(
    prototypes: torch.Tensor,
    min_cos: float = 0.55,
    max_cos: float = 0.80,
    k_hn: int = 24,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Precompute semantic-safe hard-negative table ``[Nc, k_hn]`` with cosine strictly in ``[min_cos, max_cos]``.

    Entries outside ``[min_cos, max_cos]`` (including self and near-synonyms ``> max_cos``) are stored as ``-1``
    so callers never mine near-synonyms or unrelated random classes as hard negatives.
    """
    nc = int(prototypes.shape[0])
    k_eff = min(int(k_hn), max(1, nc - 1))
    if nc <= 1:
        return torch.full((nc, 1), -1, dtype=torch.int32)

    w_all = torch.nn.functional.normalize(prototypes.detach().float(), dim=-1).to(device)
    chunks: list[torch.Tensor] = []
    for s0 in range(0, nc, 2048):
        s1 = min(s0 + 2048, nc)
        sim_c = torch.matmul(w_all[s0:s1], w_all.t())  # [chunk, Nc]
        # Mask diagonal (self), near-synonyms (> max_cos), and unrelated low-similarity classes (< min_cos)
        row_ids = torch.arange(s0, s1, device=device)
        sim_c[torch.arange(s1 - s0, device=device), row_ids] = -2.0
        invalid = (sim_c > float(max_cos)) | (sim_c < float(min_cos))
        sim_c.masked_fill_(invalid, -2.0)
        top_vals, top_idx = torch.topk(sim_c, k=k_eff, dim=-1)
        top_idx = torch.where(top_vals > -1.5, top_idx, torch.full_like(top_idx, -1))
        chunks.append(top_idx.cpu().to(torch.int32))
    del w_all
    return torch.cat(chunks, dim=0)


def build_rare_neg_probs(labels: list[dict], nc: int, power: float = 0.5) -> torch.Tensor | None:
    """Build inverse-frequency rare-class sampling distribution ``p_c ∝ (f_c + 1)^(-power)`` over active classes."""
    if nc <= 0 or not labels:
        return None
    counts = np.zeros(int(nc), dtype=np.int64)
    for item in labels:
        cls_arr = item.get("cls")
        if cls_arr is None or len(cls_arr) == 0:
            continue
        c = np.asarray(cls_arr).reshape(-1).astype(np.int64, copy=False)
        valid = c[(c >= 0) & (c < nc)]
        if valid.size > 0:
            counts += np.bincount(valid, minlength=nc)
    active = counts > 0
    if not bool(active.any()):
        return None
    weights = np.zeros(int(nc), dtype=np.float64)
    weights[active] = np.power(counts[active].astype(np.float64) + 1.0, -float(power))
    total = float(weights.sum())
    if total <= 0.0:
        return None
    probs = torch.from_numpy((weights / total).astype(np.float32))
    return probs


def sample_dynamic_vocab(
    pos_cls: torch.Tensor,
    nc: int,
    dynamic_vocab: int,
    hard_neg_table: torch.Tensor | None = None,
    hard_neg_ratio: float = 0.0,
    rare_neg_probs: torch.Tensor | None = None,
    rare_neg_ratio: float = 0.0,
    core_k: int = 0,
) -> torch.Tensor:
    """3-tier Dynamic Batch Vocabulary sampler: (1) Semantic-Safe Hard, (2) Inverse-Freq Rare, (3) Global/Core."""
    pos_cls = pos_cls.view(-1).long().cpu()
    pos_cls = pos_cls[(pos_cls >= 0) & (pos_cls < nc)].unique()
    n_neg = max(0, int(dynamic_vocab) - int(pos_cls.numel()))
    if n_neg <= 0:
        out = pos_cls.sort().values
        return out if out.numel() > 0 else torch.arange(min(int(dynamic_vocab), nc), dtype=torch.long)

    neg_parts: list[torch.Tensor] = []
    used = pos_cls
    n_rem = n_neg

    # Tier 1: Semantic-safe moderate-similarity hard negatives (cos in [min_cos, max_cos])
    if hard_neg_table is not None and hard_neg_ratio > 0.0 and pos_cls.numel() > 0 and n_rem > 0:
        n_hard = min(n_rem, max(1, round(n_neg * float(hard_neg_ratio))))
        hn_pool = hard_neg_table[pos_cls].reshape(-1).long()
        hn_pool = hn_pool[hn_pool >= 0].unique()
        if used.numel() > 0 and hn_pool.numel() > 0:
            hn_pool = hn_pool[~torch.isin(hn_pool, used)]
        if hn_pool.numel() > 0:
            perm = torch.randperm(hn_pool.numel())
            neg_hard = hn_pool[perm[:n_hard]]
            neg_parts.append(neg_hard)
            used = torch.cat([used, neg_hard]) if used.numel() > 0 else neg_hard
            n_rem = max(0, n_rem - int(neg_hard.numel()))

    # Tier 2: Inverse-frequency rare-prioritized negatives (ensures 10K-50K long-tail classes get regular coverage)
    if rare_neg_probs is not None and rare_neg_ratio > 0.0 and n_rem > 0:
        n_rare = min(n_rem, max(1, round(n_neg * float(rare_neg_ratio))))
        draw_k = max(n_rare * 3 + 32, n_rare)
        rare_cand = torch.multinomial(rare_neg_probs, num_samples=draw_k, replacement=True).long().unique()
        if used.numel() > 0 and rare_cand.numel() > 0:
            rare_cand = rare_cand[~torch.isin(rare_cand, used)]
        if rare_cand.numel() > 0:
            perm = torch.randperm(rare_cand.numel())
            neg_rare = rare_cand[perm[:n_rare]]
            neg_parts.append(neg_rare)
            used = torch.cat([used, neg_rare]) if used.numel() > 0 else neg_rare
            n_rem = max(0, n_rem - int(neg_rare.numel()))

    # Tier 3: Global uniform / core-tail stratified negatives (maintains global calibration)
    if n_rem > 0 and 0 < int(core_k) < nc:
        n_core = min(n_rem // 2, int(core_k))
        n_tail = n_rem - n_core
        core_pool = torch.randperm(int(core_k), dtype=torch.long)
        if used.numel() > 0:
            core_pool = core_pool[~torch.isin(core_pool, used)]
        neg_core = core_pool[:n_core]
        if neg_core.numel() > 0:
            neg_parts.append(neg_core)
            used = torch.cat([used, neg_core]) if used.numel() > 0 else neg_core
        n_tail = n_rem - int(neg_core.numel())
        if n_tail > 0:
            tail_cand = torch.randint(int(core_k), nc, (n_tail * 3 + 32,), dtype=torch.long).unique()
            if used.numel() > 0 and tail_cand.numel() > 0:
                tail_cand = tail_cand[~torch.isin(tail_cand, used)]
            if tail_cand.numel() > 0:
                perm = torch.randperm(tail_cand.numel())
                neg_parts.append(tail_cand[perm[:n_tail]])
    elif n_rem > 0:
        neg_cand = torch.randint(0, nc, (n_rem * 3 + 32,), dtype=torch.long).unique()
        if used.numel() > 0 and neg_cand.numel() > 0:
            neg_cand = neg_cand[~torch.isin(neg_cand, used)]
        if neg_cand.numel() > 0:
            perm = torch.randperm(neg_cand.numel())
            neg_parts.append(neg_cand[perm[:n_rem]])

    active_ids = torch.cat([pos_cls] + neg_parts).unique().sort().values
    if active_ids.numel() == 0:
        active_ids = torch.arange(min(int(dynamic_vocab), nc), dtype=torch.long)
    return active_ids


def main() -> None:
    """CLI entrypoint for YOLO-Master-Loop DDP probe training."""
    parser = argparse.ArgumentParser(description="Train and probe YOLO-Master-Loop on VOC-COCO Task-1.")
    parser.add_argument("--cfg", type=str, default="ultralytics/cfg/models/loop/yolo_master_loop_s.yaml")
    parser.add_argument("--data", type=str, required=True, help="Path to voc_coco_t1.yaml.")
    parser.add_argument(
        "--shard-manifest",
        type=str,
        default="",
        help="Optional OpenGround-v3 tar shard manifest (.jsonl/.parquet); bypasses train.txt and labels.cache.",
    )
    parser.add_argument(
        "--ontology-dag",
        type=str,
        default="",
        help="Optional HierarchicalOntologyMask DAG JSON path (e.g. super_ontology_50k_dag.json).",
    )
    parser.add_argument(
        "--use-soft-label-weights",
        action="store_true",
        help="Enable OpenGround-v3 6-column soft pseudo-label weighting inside OpenLoopLoss.",
    )
    parser.add_argument(
        "--use-step-gates",
        action="store_true",
        help="Ultra-v10: enable fused scale/objectness-modulated DW context inside _DenseSoftGate.",
    )
    parser.add_argument(
        "--reuse-sem-topk-idx",
        action="store_true",
        help="Ultra-v10: enable explicit energy-gated SemFB Top-K index reuse across steps.",
    )
    parser.add_argument(
        "--high-step-alpha-init",
        type=float,
        default=None,
        help="Ultra-v10: optional zero-init learnable residual scale for step>=2 (e.g. 0.0 -> K=4==K=3==K=2 at init).",
    )
    parser.add_argument(
        "--res-clamp",
        type=float,
        default=0.0,
        help="Ultra-v10: optional FP32 residual accumulation clamp (e.g. 50.0) for FP16 NaN immunity.",
    )
    parser.add_argument(
        "--nms-free",
        action="store_true",
        help="Enable NMS-Free One-to-One (topk=1) auxiliary supervision on final loop step.",
    )
    parser.add_argument(
        "--lambda-o2o",
        type=float,
        default=0.0,
        help="Weight for One-to-One (topk=1) NMS-Free loss term (e.g. 0.5).",
    )
    parser.add_argument("--obj-neg-mode", type=str, default="loop_geo", choices=["loop_geo", "ema_soft", "bce"])
    parser.add_argument("--num-steps", type=int, default=2, help="Loop steps K (1 for B1, 2 for Ours-F).")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=128, help="Global batch size across all GPUs.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument(
        "--save-steps",
        type=int,
        default=0,
        help="Optional intra-epoch checkpoint interval in optimizer steps (0 disables; useful on interruptible nodes).",
    )
    parser.add_argument("--close-mosaic", type=int, default=15, help="Disable mosaic for final N epochs.")
    parser.add_argument(
        "--p-step1",
        type=float,
        default=0.0,
        help="Stochastic Step Dropout probability of running K=1 per batch (e.g. 0.25) to boost K=1 early-exit AP.",
    )
    parser.add_argument("--p-step3", type=float, default=0.0, help="Probability of sampling K=3 per batch for TTS.")
    parser.add_argument(
        "--p-step4", type=float, default=0.0, help="Ultra-v9: probability of sampling K=4 per batch for TTS."
    )
    parser.add_argument(
        "--k-curriculum",
        action="store_true",
        help="Ultra-v9: linearly ramp p_step3/p_step4 from 0 to full over first 50%% of training.",
    )
    parser.add_argument(
        "--scale-damp",
        type=str,
        default="",
        help="Ultra-v9: comma-separated per-scale residual damping for t>=2 (e.g. '0.25,0.65,1.0').",
    )
    parser.add_argument(
        "--p5-broadcast",
        action="store_true",
        help="Ultra-v9: enable zero-init lightweight P5 global context broadcast into P3/P4 for t>=2.",
    )
    parser.add_argument(
        "--lambda-deq",
        type=float,
        default=0.0,
        help="Ultra-v9: DEQ contraction regularization weight when K>=3 (e.g. 0.15).",
    )
    parser.add_argument(
        "--deq-rho",
        type=float,
        default=0.70,
        help="Ultra-v9: target contraction factor rho for DEQ regularization (default 0.70).",
    )
    parser.add_argument(
        "--cascade-power",
        type=float,
        default=0.0,
        help="Ultra-v9: Cascade step-wise weight exponent (e.g. 1.5 -> w_t ~ (t+1)^1.5; 0 keeps default).",
    )
    parser.add_argument("--use-ema", action="store_true", help="Enable ModelEMA weight smoothing.")
    parser.add_argument("--amp-dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument(
        "--text-prototypes",
        type=str,
        default="",
        help="Optional Mode B offline CLIP/SigLIP text prototype .pt file (expects 'embeddings' [Nc, D]).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="",
        help="Optional checkpoint .pt to load initial weights from (skips mismatched prototype shapes).",
    )
    parser.add_argument("--log-steps", type=int, default=500, help="Print intra-epoch progress every N steps.")
    parser.add_argument("--lambda-mono", type=float, default=1.0, help="Weight for L_mono (set 0.0 for ablation).")
    parser.add_argument(
        "--lambda-open",
        type=float,
        default=0.25,
        help="Weight for L_open open-set pseudo-unknown repulsion (set 0.0 in Mode B OV pretraining to protect unlabeled long-tail objects).",
    )
    parser.add_argument("--eta-anti-assim", type=float, default=1.5, help="Weight for L_open anti-assimilation term.")
    parser.add_argument(
        "--disable-f0", action="store_true", help="Ablation: disable Prelude F0 input injection for t>=2."
    )
    parser.add_argument(
        "--disable-film", action="store_true", help="Ablation: disable StepFiLM modulation (gamma=0, beta=0, alpha=1)."
    )
    parser.add_argument("--shared-bn", action="store_true", help="Ablation: force Shared BN across all loop steps.")
    parser.add_argument(
        "--freeze-obj",
        action="store_true",
        help="Freeze Agnostic Objectness head (cv_obj_feat/cv_obj_out) for Uni-OWD adaptation.",
    )
    parser.add_argument(
        "--backbone-lr-scale",
        type=float,
        default=1.0,
        help="LR multiplier for pretrained vision backbone (e.g., 0.2 for MobileCLIP2-S0).",
    )
    parser.add_argument(
        "--reprta-lr-scale",
        type=float,
        default=1.0,
        help="LR multiplier for RepRTA text_adapter (e.g., 0.1 to prevent long-schedule LVIS drift).",
    )
    parser.add_argument(
        "--dynamic-vocab",
        type=int,
        default=0,
        help="Dynamic batch vocabulary size M (e.g. 128 or 160) for Region-Text Grounding; 0 disables.",
    )
    parser.add_argument(
        "--dynamic-vocab-core",
        type=int,
        default=0,
        help="Stratified hard-negative core boundary (e.g. 365 for O365): samples 50%% negatives from [0, core) and 50%% from [core, nc).",
    )
    parser.add_argument(
        "--stal-small-boost",
        type=float,
        default=0.0,
        help="STAL small-target (<32x32 px) progressive weight boost in OpenLoopLoss (e.g. 1.0).",
    )
    parser.add_argument(
        "--lambda-distill",
        type=float,
        default=0.0,
        help="Cross-Step Self-Distillation (CS-SD) weight from step K to step 1 on foreground regions (e.g. 0.2).",
    )
    parser.add_argument(
        "--hard-neg-ratio",
        type=float,
        default=0.0,
        help="Tier-1 fraction of dynamic-vocab negatives mined from semantic hard neighbors (cos in [min_cos, max_cos]).",
    )
    parser.add_argument(
        "--hard-neg-min-cos",
        type=float,
        default=0.55,
        help="Lower cosine similarity bound for Tier-1 semantic hard negatives (default 0.55).",
    )
    parser.add_argument(
        "--hard-neg-max-cos",
        type=float,
        default=0.80,
        help="Upper cosine similarity bound for Tier-1 semantic hard negatives (default 0.80, strictly below synonym zone).",
    )
    parser.add_argument(
        "--rare-neg-ratio",
        type=float,
        default=0.0,
        help="Tier-2 fraction of dynamic-vocab negatives sampled via inverse-frequency rare-class weighting (e.g. 0.35).",
    )
    parser.add_argument(
        "--rare-neg-power",
        type=float,
        default=0.5,
        help="Inverse-frequency exponent alpha in p_c ∝ (f_c + 1)^(-alpha) for Tier-2 rare negative sampling (default 0.5).",
    )
    parser.add_argument(
        "--sem-neg-ignore-thr",
        type=float,
        default=0.0,
        help="Semantic-Aware Negative Masking threshold: ignore negative cls BCE when cos(proto_pos, proto_neg) > thr (e.g. 0.82); 0 disables.",
    )
    parser.add_argument(
        "--use-progloss",
        action="store_true",
        help="Enable Progressive Loss Balancing (semantic early -> box/DFL AP75 sharpening late).",
    )
    parser.add_argument(
        "--multi-scale",
        action="store_true",
        help="Enable DDP-synchronized multi-scale training (stride-32 multiples in [512, 768]).",
    )
    parser.add_argument(
        "--teacher-cfg",
        type=str,
        default="",
        help="Optional larger family tier YAML (e.g. Ultra/XLarge) for Top-Down Family Distillation.",
    )
    parser.add_argument(
        "--teacher-weights",
        type=str,
        default="",
        help="Optional frozen teacher checkpoint .pt for Top-Down Family Distillation (U -> L/M/S/N).",
    )
    parser.add_argument(
        "--teacher-distill-weight",
        type=float,
        default=1.0,
        help="Weight for Top-Down Family Distillation loss (hyperspherical emb + soft KL + obj).",
    )
    parser.add_argument(
        "--rdd-mode",
        type=str,
        default="full",
        choices=["full", "traj", "final", "feat"],
        help="Table D RDD ablation mode: full (emb+kl+obj+dyn), traj (emb+kl+obj), final (kl+obj), feat (emb only).",
    )
    parser.add_argument(
        "--distill-temp",
        type=float,
        default=2.0,
        help="Temperature tau_d for dynamics-safe CS-SD Top-M Logit KL distillation (default 2.0).",
    )
    parser.add_argument(
        "--distill-mode",
        type=str,
        default="logit_kl",
        choices=["logit_kl", "low_drift_cos"],
        help="CS-SD mode: 'logit_kl' (default, preserves step drift) or 'low_drift_cos'.",
    )
    parser.add_argument(
        "--cls-neg-exempt",
        action="store_true",
        help="Stage-1 slow-thinking classification negative-gradient exemption for missing O365/GoldG labels.",
    )
    parser.add_argument(
        "--pseudo-pos",
        action="store_true",
        help="Stage-2 final-20%%-epoch dynamic per-class quantile pseudo-positive promotion.",
    )
    parser.add_argument(
        "--ema-slow-teacher",
        action="store_true",
        help="Use EMA teacher at K=3 steps to generate slow-thinking exemption & promotion signals.",
    )
    parser.add_argument(
        "--text-jitter",
        type=float,
        default=0.0,
        help="Hyperspherical Gaussian jitter std applied to active text prototypes during training (e.g. 0.03) to prevent phrase memorization.",
    )
    parser.add_argument(
        "--tau-max",
        type=float,
        default=0.0,
        help="Optional upper clamp on learnable logit temperature tau after each step (e.g. 15.0) to prevent zero-shot calibration collapse; 0 disables.",
    )
    parser.add_argument(
        "--backbone-molora",
        action="store_true",
        help="Freeze pretrained MobileCLIP2 backbone and inject YOLO-PEFT MoLoRA into Stage 3-4 semantic Conv2d layers (Neck/Loop/Head remain fully trainable).",
    )
    parser.add_argument("--molora-rank", type=int, default=8, help="LoRA rank r for --backbone-molora (default 8).")
    parser.add_argument("--molora-experts", type=int, default=4, help="Number of MoLoRA experts (default 4).")
    parser.add_argument(
        "--molora-top-k", type=int, default=2, help="Top-K active experts per token/feature (default 2)."
    )
    parser.add_argument(
        "--molora-router",
        type=str,
        default="linear",
        choices=["linear", "spatial", "hybrid"],
        help="Router type for --backbone-molora (default linear).",
    )
    parser.add_argument(
        "--molora-mode",
        type=str,
        default="semantic_only",
        choices=["semantic_only", "freeze_all"],
        help=(
            "Backbone freezing policy under --backbone-molora: 'semantic_only' (default) unfreezes Stage 1-2 (P2/P3) "
            "and spatial downsample/token_mixer convs for sharp AP75/AP_s localization while freezing Stage 3-4 CLIP "
            "semantic FFN & global attention; 'freeze_all' freezes the entire base backbone."
        ),
    )
    parser.add_argument(
        "--unk-theta-obj",
        type=float,
        default=0.65,
        help="Objectness threshold for L_open pseudo-unknown mining (default 0.65).",
    )
    parser.add_argument(
        "--unk-max-cos-thr",
        type=float,
        default=0.0,
        help="Semantic safety gate for L_open unknown mining: only mine when max_c cos(V_K, W_c) < thr (e.g. 0.25); 0 disables.",
    )
    parser.add_argument(
        "--hard-neg-focal-gamma",
        type=float,
        default=0.0,
        help="Optional asymmetric focal exponent on negative cls BCE targets (e.g. 0.5) to sharpen hard-negative boundaries; 0 disables.",
    )
    parser.add_argument(
        "--dense-teacher",
        type=str,
        default="",
        help="Optional local DINOv3/DINOv2 directory (e.g. ModelScope facebook/dinov3-vitl16-pretrain-lvd1689m) for training-only P3/P4 distillation (0 inference overhead).",
    )
    parser.add_argument(
        "--dense-teacher-weight",
        type=float,
        default=0.0,
        help="Loss weight for --dense-teacher Cosine+Gram P3/P4 distillation (typical: 0.2-0.5).",
    )
    parser.add_argument(
        "--dense-teacher-size",
        type=int,
        default=512,
        help="Input resolution fed to frozen --dense-teacher (default 512).",
    )
    parser.add_argument("--save-dir", type=Path, default=Path("runs/loop_probe/default"))
    args = parser.parse_args()

    rank, local_rank, world_size, device = _setup_ddp()
    is_main = rank == 0
    if is_main:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    data_dict = check_det_dataset(args.data)
    nc = int(data_dict["nc"])
    hyp = get_cfg()
    hyp.imgsz = args.imgsz

    per_gpu_batch = max(1, args.batch // world_size)
    # Optional fast-path when labels.cache was already pre-verified externally (avoids 5.84M VePFS stat() per rank).
    trust_hash = os.environ.get("YOLO_TRUST_CACHE_HASH", "").strip()
    if trust_hash:
        import ultralytics.data.dataset as _uds

        _uds.get_hash = lambda _paths, _h=trust_hash: _h
        if is_main:
            print(f"[CacheFast] Trusting pre-verified labels.cache hash={trust_hash[:12]} (skipping stat loop).")
    if args.shard_manifest:
        from ultralytics.data.openground_v3_shard import build_openground_v3_dataloader

        train_dataset, train_loader = build_openground_v3_dataloader(
            args.shard_manifest,
            batch=per_gpu_batch,
            imgsz=int(args.imgsz),
            workers=int(args.workers),
            rank=rank,
            world_size=world_size,
            hflip_prob=float(getattr(hyp, "fliplr", 0.5)),
        )
        if is_main:
            print(
                f"[OpenGround-v3] Streaming {train_dataset.total_samples:,} imgs from "
                f"{train_dataset.num_shards} sequential tar shards (0 os.stat loops!)."
            )
    else:
        # Build/load dataset cache strictly on rank 0 first to avoid 8-rank race/deadlock on VePFS.
        if world_size > 1 and not is_main:
            dist.barrier()
        train_dataset = build_yolo_dataset(
            cfg=hyp, img_path=data_dict["train"], batch=per_gpu_batch, data=data_dict, mode="train", rect=False, stride=32
        )
        if world_size > 1 and is_main:
            dist.barrier()
        train_loader = build_dataloader(train_dataset, batch=per_gpu_batch, workers=args.workers, shuffle=True, rank=rank)

    val_loader = None
    has_open_val = "val_open_labels" in data_dict
    open_labels_dir = Path(data_dict.get("path", Path(args.data).parent)) / data_dict.get(
        "val_open_labels", "labels/val2017_open"
    )
    if is_main and (has_open_val or open_labels_dir.exists()) and open_labels_dir.exists():
        val_dataset = build_yolo_dataset(
            cfg=hyp, img_path=data_dict["val"], batch=per_gpu_batch, data=data_dict, mode="val", rect=False, stride=32
        )
        val_loader = build_dataloader(val_dataset, batch=per_gpu_batch, workers=args.workers, shuffle=False, rank=-1)

    model = LoopDetectionModel(args.cfg, nc=nc, verbose=is_main, obj_neg_mode=args.obj_neg_mode).to(device)
    loaded_ckpt_sd: dict[str, torch.Tensor] | None = None
    if args.weights:
        ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
        sd = ckpt.get("ema") or ckpt.get("model") or ckpt
        if not args.backbone_molora:
            from scripts.merge_molora_checkpoint import has_molora_keys, merge_molora_state_dict

            if has_molora_keys(sd):
                sd, merge_st = merge_molora_state_dict(sd, mode="ema", alpha_mult=2.0, use_rslora=True)
                if is_main:
                    print(
                        f"[YOLO-PEFT MoLoRA -> Plain] Auto-merged {merge_st['layers_merged']} MoLoRA layers "
                        f"(mode={merge_st['mode']}, ema_used={merge_st.get('ema_buffers_used', 0)}, "
                        f"mean_rel_delta={merge_st.get('mean_delta_rel_norm', 0.0):.4f}) from {args.weights}."
                    )
        loaded_ckpt_sd = sd
        cur_sd = model.state_dict()
        filtered = {k: v for k, v in sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
        missing, _unexpected = model.load_state_dict(filtered, strict=False)
        if is_main:
            print(
                f"[Weights] Loaded {len(filtered)}/{len(cur_sd)} tensors from {args.weights} (missing={len(missing)})"
            )
    if args.text_prototypes:
        proto_blob = torch.load(args.text_prototypes, map_location="cpu", weights_only=False)
        text_emb = proto_blob["embeddings"] if isinstance(proto_blob, dict) else proto_blob
        if text_emb.shape[0] < nc:
            raise ValueError(
                f"Text prototype count ({text_emb.shape[0]}) < dataset nc ({nc}) in {args.text_prototypes}"
            )
        if text_emb.shape[0] > nc and is_main:
            print(
                f"[SuperOntology] Expanding negative vocabulary pool: {nc:,} positive-grounded -> "
                f"{text_emb.shape[0]:,} total prototypes."
            )
        model.model[-1].set_text_prototypes(text_emb.to(device))
        if is_main:
            print(f"[Mode B] Loaded frozen text prototypes {tuple(text_emb.shape)} from {args.text_prototypes}")
    model.set_loop_steps(args.num_steps)
    if (
        args.disable_f0
        or args.disable_film
        or args.shared_bn
        or args.scale_damp
        or args.p5_broadcast
        or args.use_step_gates
        or args.reuse_sem_topk_idx
        or args.high_step_alpha_init is not None
        or args.res_clamp > 0.0
    ):
        from ultralytics.nn.modules.loop import SharedLoopBlock, StepPrivateBN, _DenseSoftGate

        damp_vals: tuple[float, float, float] | None = None
        if args.scale_damp:
            parts = [float(x.strip()) for x in args.scale_damp.split(",") if x.strip()]
            if len(parts) != 3:
                raise ValueError(f"--scale-damp expects 3 comma-separated floats, got {args.scale_damp!r}")
            damp_vals = (parts[0], parts[1], parts[2])
        for mod in model.modules():
            if isinstance(mod, SharedLoopBlock):
                if args.disable_f0:
                    mod.disable_input_injection = True
                if getattr(args, "disable_film", False):
                    mod.disable_film = True
                if damp_vals is not None:
                    mod.scale_damp = damp_vals
                if args.p5_broadcast and not mod.use_p5_broadcast:
                    import torch.nn as _nn

                    mod.use_p5_broadcast = True
                    mod.p5_ctx_to_p4 = _nn.Conv2d(mod.channels, mod.channels, 1, bias=True).to(device)
                    mod.p5_ctx_to_p3 = _nn.Conv2d(mod.channels, mod.channels, 1, bias=True).to(device)
                    _nn.init.zeros_(mod.p5_ctx_to_p4.weight)
                    _nn.init.zeros_(mod.p5_ctx_to_p4.bias)
                    _nn.init.zeros_(mod.p5_ctx_to_p3.weight)
                    _nn.init.zeros_(mod.p5_ctx_to_p3.bias)
                if args.use_step_gates and not mod.use_step_gates:
                    import torch.nn as _nn

                    mod.use_step_gates = True
                    mod.gates = _nn.ModuleList(
                        _DenseSoftGate(
                            mod.channels,
                            max_steps=mod.max_steps,
                            use_dw_ctx=True,
                            step_bias_init=mod.scale_step_bias[i],
                        ).to(device)
                        for i in range(3)
                    )
                if args.reuse_sem_topk_idx:
                    mod.reuse_sem_topk_idx = True
                if args.high_step_alpha_init is not None and mod.high_step_alpha is None:
                    import torch.nn as _nn

                    n_hi = max(1, mod.max_steps - 2)
                    mod.high_step_alpha = _nn.Parameter(
                        torch.full((n_hi, 3), float(args.high_step_alpha_init), dtype=torch.float32, device=device)
                    )
                if args.res_clamp > 0.0:
                    mod.res_clamp = float(args.res_clamp)
            if args.shared_bn and isinstance(mod, StepPrivateBN):
                mod.force_shared_bn = True
        if is_main:
            print(
                f"[Ablation/v9/v10] disable_f0={args.disable_f0}, shared_bn={args.shared_bn}, "
                f"scale_damp={damp_vals}, p5_broadcast={args.p5_broadcast}, "
                f"use_step_gates={args.use_step_gates}, reuse_sem_topk={args.reuse_sem_topk_idx}, "
                f"high_step_alpha_init={args.high_step_alpha_init}, res_clamp={args.res_clamp}"
            )
    if args.freeze_obj:
        head = model.model[-1]
        for attr in ("cv_obj_feat", "cv_obj_out"):
            sub = getattr(head, attr, None)
            if sub is not None:
                for p in sub.parameters():
                    p.requires_grad = False
        if is_main:
            print("[Uni-OWD] Froze cv_obj_feat & cv_obj_out to preserve pretrained universal objectness.")
    model.args = hyp
    model.criterion = model.init_criterion()
    model.criterion.lambda_mono = float(args.lambda_mono)
    model.criterion.lambda_open = float(args.lambda_open)
    model.criterion.eta = float(args.eta_anti_assim)
    model.criterion.stal_small_boost = float(args.stal_small_boost)
    model.criterion.lambda_distill = float(args.lambda_distill)
    model.criterion.use_progloss = bool(args.use_progloss)
    model.criterion.distill_temp = float(args.distill_temp)
    model.criterion.distill_mode = str(args.distill_mode)
    model.criterion.cls_neg_exempt = bool(args.cls_neg_exempt)
    model.criterion.pseudo_pos_enabled = bool(args.pseudo_pos)
    model.criterion.sem_neg_ignore_thr = float(args.sem_neg_ignore_thr)
    if args.ontology_dag:
        model.criterion.set_ontology_dag(args.ontology_dag, cos_ignore_thr=float(args.sem_neg_ignore_thr))
        if is_main:
            print(f"[OpenGround-v3] Attached HierarchicalOntologyMask DAG: {args.ontology_dag}")
    if args.use_soft_label_weights:
        model.criterion.use_soft_label_weights = True
        if is_main:
            print("[OpenGround-v3] Enabled 6-column soft pseudo-label weighting in OpenLoopLoss.")
    if args.nms_free and args.lambda_o2o > 0.0:
        model.criterion.use_nms_free = True
        model.criterion.lambda_o2o = float(args.lambda_o2o)
        if is_main:
            print(f"[NMS-Free] Enabled One-to-One (topk=1) supervision (lambda_o2o={args.lambda_o2o}).")
    model.criterion.theta_obj = float(args.unk_theta_obj)
    model.criterion.unk_max_cos_thr = float(args.unk_max_cos_thr)
    model.criterion.hard_neg_focal_gamma = float(args.hard_neg_focal_gamma)
    model.criterion.lambda_deq = float(args.lambda_deq)
    model.criterion.deq_rho = float(args.deq_rho)
    model.criterion.cascade_power = float(args.cascade_power)
    if is_main and (args.lambda_deq > 0.0 or args.cascade_power > 0.0):
        print(
            f"[Ultra-v9] lambda_deq={args.lambda_deq:.3f}, deq_rho={args.deq_rho:.2f}, "
            f"cascade_power={args.cascade_power:.2f}, p_step4={args.p_step4:.2f}, k_curriculum={args.k_curriculum}"
        )
    if args.freeze_obj:
        model.criterion.alpha_bg = 0.0
    if is_main and args.sem_neg_ignore_thr > 0.0:
        print(f"[SemNegMask] Enabled Semantic-Aware Negative Masking: ignore negative cls BCE when cos > {args.sem_neg_ignore_thr:.2f}.")

    # Optional YOLO-PEFT MoLoRA on pretrained MobileCLIP2 backbone Stage 3-4 (locks zero-shot hypersphere against overfitting)
    if args.backbone_molora:
        bb = getattr(model.model[0], "backbone", None)
        if bb is None:
            raise RuntimeError("--backbone-molora requires a MobileCLIP2Backbone at model.model[0].backbone.")
        from ultralytics.nn.peft.molora import MoLoRAConfig, get_peft_molora_model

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
        if not target_names:
            raise RuntimeError("--backbone-molora found 0 target Conv2d/Linear layers in stages_2/stages_3.")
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
        if loaded_ckpt_sd is not None and any(
            ".experts." in k or ".router." in k for k in loaded_ckpt_sd if ".backbone." in k
        ):
            cur_sd_m = model.state_dict()
            molora_filtered = {
                k: v
                for k, v in loaded_ckpt_sd.items()
                if ".backbone." in k
                and any(tok in k for tok in (".base_layer.", ".experts.", ".router.", "._step_count", "._usage_ema"))
                and k in cur_sd_m
                and cur_sd_m[k].shape == v.shape
            }
            model.load_state_dict(molora_filtered, strict=False)
            if is_main:
                print(
                    f"[YOLO-PEFT MoLoRA] Restored {len(molora_filtered)} MoLoRA backbone/adapter/router tensors "
                    f"from {args.weights}."
                )
        n_spatial_unfrozen = 0
        if args.molora_mode == "semantic_only":
            # Re-unfreeze spatial localization layers (Stage 1-2 P2/P3 + spatial downsample/local token_mixer)
            # while keeping Stage 3-4 CLIP semantic FFN base weights (wrapped by MoLoRA) & global attention frozen.
            for pname, p in bb.named_parameters():
                if p.requires_grad:
                    continue
                is_early_spatial = pname.startswith(("stem.", "stages_0.", "stages_1."))
                is_mid_spatial = (
                    ("stages_2." in pname or "stages_3." in pname)
                    and any(tok in pname for tok in (".downsample.", ".token_mixer."))
                    and not any(tok in pname for tok in (".qkv.", ".proj."))
                )
                if is_early_spatial or is_mid_spatial:
                    p.requires_grad = True
                    n_spatial_unfrozen += 1
        if is_main:
            bb_train = sum(p.numel() for p in bb.parameters() if p.requires_grad) / 1e6
            bb_total = sum(p.numel() for p in bb.parameters()) / 1e6
            head_train = sum(p.numel() for p in model.model[1:].parameters() if p.requires_grad) / 1e6
            print(
                f"[YOLO-PEFT MoLoRA] mode={args.molora_mode} | Wrapped {len(target_names)} Stage 3-4 FFN layers "
                f"(r={args.molora_rank}, E={args.molora_experts}, top_k={molora_cfg.top_k}, router={args.molora_router}) | "
                f"Spatial tensors unfrozen: {n_spatial_unfrozen} | "
                f"Backbone trainable: {bb_train:.2f}M / {bb_total:.2f}M | Neck+Loop+Head trainable: {head_train:.2f}M"
            )
    loaded_ckpt_sd = None

    # Optional frozen Top-Down Family Teacher (e.g. Ultra/XLarge -> M/S/N) on shared 512-d hypersphere
    family_teacher: LoopDetectionModel | None = None
    if args.teacher_cfg and args.teacher_weights:
        t_ckpt = torch.load(args.teacher_weights, map_location="cpu", weights_only=False)
        t_sd = t_ckpt.get("ema", t_ckpt.get("model", t_ckpt))
        t_sd = {k: v for k, v in t_sd.items() if not k.startswith("criterion.")}
        from scripts.merge_molora_checkpoint import has_molora_keys, merge_molora_state_dict

        if has_molora_keys(t_sd):
            t_sd, t_merge_st = merge_molora_state_dict(t_sd, mode="ema", alpha_mult=2.0, use_rslora=True)
            if is_main:
                print(
                    f"[FamilyKD] Auto-merged {t_merge_st['layers_merged']} MoLoRA layers in teacher "
                    f"{args.teacher_weights} (mean_rel_delta={t_merge_st.get('mean_delta_rel_norm', 0.0):.4f})."
                )
        t_proto_key = next((k for k in t_sd if k.endswith(".prototypes")), None)
        t_nc = int(t_sd[t_proto_key].shape[0]) if t_proto_key is not None else nc
        family_teacher = LoopDetectionModel(args.teacher_cfg, nc=t_nc, verbose=False)
        # Auto-enable Ultra-v10 / Hyper Loop attributes present in teacher checkpoint (avoid silent skip).
        t_lb = family_teacher.get_loop_block()
        if t_lb is not None:
            has_t_p5 = any(".p5_ctx_to_p4." in k or ".p5_ctx_to_p3." in k for k in t_sd)
            has_t_sg = any(".step_bias" in k for k in t_sd)
            has_t_hi = any(k.endswith(".high_step_alpha") for k in t_sd)
            if has_t_p5 and getattr(t_lb, "p5_ctx_to_p4", None) is None:
                import torch.nn as _nn

                c_t = int(t_lb.channels)
                t_lb.use_p5_broadcast = True
                t_lb.p5_ctx_to_p4 = _nn.Conv2d(c_t, c_t, 1, bias=True)
                t_lb.p5_ctx_to_p3 = _nn.Conv2d(c_t, c_t, 1, bias=True)
            if has_t_sg and not getattr(t_lb, "use_step_gates", False):
                import torch.nn as _nn
                from ultralytics.nn.modules.loop import _DenseSoftGate

                t_lb.use_step_gates = True
                t_lb.gates = _nn.ModuleList(
                    _DenseSoftGate(
                        t_lb.channels,
                        max_steps=t_lb.max_steps,
                        use_dw_ctx=True,
                        step_bias_init=t_lb.scale_step_bias[i],
                    )
                    for i in range(3)
                )
                t_lb.reuse_sem_topk_idx = True
            if has_t_hi and getattr(t_lb, "high_step_alpha", None) is None:
                import torch.nn as _nn

                n_hi_t = max(1, t_lb.max_steps - 2)
                t_lb.high_step_alpha = _nn.Parameter(torch.zeros((n_hi_t, 3), dtype=torch.float32))
            if has_t_p5 or has_t_sg or has_t_hi:
                t_lb.res_clamp = 50.0
        family_teacher.load_state_dict(t_sd, strict=False)
        if args.text_prototypes:
            s_proto = model.model[-1].prototypes.detach().cpu()
            t_proto = family_teacher.model[-1].prototypes.detach().cpu()
            if int(s_proto.shape[-1]) != int(t_proto.shape[-1]):
                raise ValueError(
                    f"[FamilyKD] Text prototype dim mismatch: student={s_proto.shape[-1]}d vs teacher={t_proto.shape[-1]}d. "
                    f"Use a matching {t_proto.shape[-1]}d student YAML for RDD distillation."
                )
            family_teacher.model[-1].set_text_prototypes(s_proto)
        family_teacher.set_loop_steps(args.num_steps)
        family_teacher.to(device).eval()
        for p in family_teacher.parameters():
            p.requires_grad = False
        if is_main:
            t_params = sum(p.numel() for p in family_teacher.parameters()) / 1e6
            print(
                f"[FamilyKD] Loaded frozen teacher {args.teacher_cfg} ({t_params:.2f}M) from {args.teacher_weights} "
                f"(weight={args.teacher_distill_weight})."
            )

    # Optional frozen DINOv3 / DINOv2 dense geometric teacher for training-only P3/P4 distillation (0 inference cost)
    dense_teacher = None
    dense_distiller = None
    if args.dense_teacher and args.dense_teacher_weight > 0.0:
        from ultralytics.nn.modules.dense_distill import DenseFoundationDistiller, FrozenDINOv3Teacher

        dense_teacher = FrozenDINOv3Teacher(
            args.dense_teacher, device=device, dtype=torch.bfloat16, input_size=int(args.dense_teacher_size)
        )
        student_ch = [int(c) for c in (getattr(model.model[1], "channels", 384),)] * 3
        dense_distiller = DenseFoundationDistiller(
            student_channels=student_ch,
            teacher_dim=dense_teacher.hidden_size,
            scale_indices=(0, 1),
            gram_weight=0.5,
        ).to(device)
        if is_main:
            print(
                f"[DenseKD] Loaded frozen DINOv3 teacher {args.dense_teacher} (dim={dense_teacher.hidden_size}, "
                f"sz={args.dense_teacher_size}, weight={args.dense_teacher_weight}) for P3/P4 zero-overhead distill."
            )

    # Precompute Tier-1 semantic-safe hard-negative lookup table [Nc, K_hn] (cos in [hard_neg_min_cos, hard_neg_max_cos])
    hard_neg_table: torch.Tensor | None = None
    if args.hard_neg_ratio > 0.0 and args.dynamic_vocab > 0 and args.dynamic_vocab < nc:
        hard_neg_table = build_hard_neg_table(
            model.model[-1].prototypes,
            min_cos=float(args.hard_neg_min_cos),
            max_cos=float(args.hard_neg_max_cos),
            k_hn=24,
            device=device,
        )
        if is_main:
            valid_frac = float((hard_neg_table >= 0).float().mean().item()) * 100.0
            print(
                f"[HardNeg] Built Tier-1 semantic-safe hard-negative table {tuple(hard_neg_table.shape)} "
                f"(ratio={args.hard_neg_ratio:.2f}, cos in [{args.hard_neg_min_cos:.2f}, {args.hard_neg_max_cos:.2f}], "
                f"valid_slots={valid_frac:.1f}%)."
            )

    # Precompute Tier-2 inverse-frequency rare-class negative sampling distribution p_c ∝ (f_c + 1)^(-power)
    rare_neg_probs: torch.Tensor | None = None
    if args.rare_neg_ratio > 0.0 and args.dynamic_vocab > 0 and args.dynamic_vocab < nc:
        rare_neg_probs = build_rare_neg_probs(getattr(train_dataset, "labels", []), nc=nc, power=float(args.rare_neg_power))
        if is_main and rare_neg_probs is not None:
            active_cls = int((rare_neg_probs > 0).sum().item())
            print(
                f"[RareNeg] Built Tier-2 inverse-frequency distribution over {active_cls:,}/{nc:,} active classes "
                f"(ratio={args.rare_neg_ratio:.2f}, power={args.rare_neg_power:.2f})."
            )

    if world_size > 1:
        ddp_model: torch.nn.Module = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )
    else:
        ddp_model = model

    if args.backbone_lr_scale != 1.0 or args.reprta_lr_scale != 1.0:
        bb_params, reprta_params, other_params = [], [], []
        for name, p in ddp_model.named_parameters():
            if not p.requires_grad:
                continue
            if ".model.0.backbone." in name or name.startswith("model.0.backbone."):
                # Freshly initialized MoLoRA adapters/routers train at full 1.0x LR; pretrained spatial backbone uses backbone_lr_scale
                if any(tok in name for tok in (".experts.", ".router.", ".lora_")):
                    other_params.append(p)
                else:
                    bb_params.append(p)
            elif "text_adapter" in name:
                reprta_params.append(p)
            else:
                other_params.append(p)
        param_groups = []
        if bb_params:
            param_groups.append(
                {
                    "params": bb_params,
                    "lr": args.lr0 * args.backbone_lr_scale,
                    "lr_scale": float(args.backbone_lr_scale),
                }
            )
        if reprta_params:
            param_groups.append(
                {
                    "params": reprta_params,
                    "lr": args.lr0 * args.reprta_lr_scale,
                    "lr_scale": float(args.reprta_lr_scale),
                    "weight_decay": max(args.weight_decay, 1e-2),
                }
            )
        if other_params:
            param_groups.append({"params": other_params, "lr": args.lr0, "lr_scale": 1.0})
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr0, weight_decay=args.weight_decay)
        if is_main:
            print(
                f"[Optimizer] Differential LR: {len(bb_params)} backbone (scale={args.backbone_lr_scale}), "
                f"{len(reprta_params)} RepRTA (scale={args.reprta_lr_scale}), {len(other_params)} neck/head (scale=1.0)."
            )
    else:
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=args.lr0, weight_decay=args.weight_decay)
    if dense_distiller is not None:
        optimizer.add_param_group({"params": list(dense_distiller.parameters()), "lr": args.lr0, "lr_scale": 1.0})
    use_amp = device.type == "cuda" and args.amp_dtype != "fp32"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.amp_dtype == "fp16"))
    ema = ModelEMA(model) if ((is_main or args.ema_slow_teacher) and (args.use_ema or args.ema_slow_teacher)) else None

    log_file = args.save_dir / "probe_metrics.jsonl"
    mosaic_closed = False

    for epoch in range(args.epochs):
        t0 = time.time()
        raw_model = _unwrap(ddp_model)
        raw_model.set_epoch_progress(epoch, args.epochs)
        ddp_model.train()

        # Close Mosaic augmentation for the final N epochs (standard YOLO convergence boost)
        if (
            args.close_mosaic > 0
            and not mosaic_closed
            and epoch >= (args.epochs - args.close_mosaic)
            and hasattr(train_dataset, "close_mosaic")
        ):
            train_dataset.close_mosaic(hyp)
            mosaic_closed = True
            if is_main:
                print(f"[Epoch {epoch + 1:03d}] Closing Mosaic augmentation for final {args.close_mosaic} epochs.")

        if hasattr(train_dataset, "set_epoch"):
            train_dataset.set_epoch(epoch)
        if world_size > 1 and hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        # Linear 3-epoch warmup -> cosine decay to 0.01 * lr0
        if epoch < 3:
            lr = args.lr0 * float(epoch + 1) / 3.0
        else:
            progress = float(epoch - 3) / float(max(args.epochs - 3, 1))
            lr = args.lr0 * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * pg.get("lr_scale", 1.0)

        running_items = torch.zeros(6, device=device)
        n_steps = 0

        for batch in train_loader:
            batch["img"] = batch["img"].to(device, non_blocking=True).float() / 255.0
            if args.multi_scale and not mosaic_closed:
                ms_choices = (512, 544, 576, 608, 640, 672, 704, 736, 768)
                sz_draw = ms_choices[int(torch.randint(0, len(ms_choices), (1,)).item())] if is_main else args.imgsz
                sz_t = torch.tensor([sz_draw], device=device, dtype=torch.int32)
                if world_size > 1:
                    dist.broadcast(sz_t, src=0)
                target_sz = int(sz_t.item())
                if target_sz != batch["img"].shape[-1]:
                    batch["img"] = torch.nn.functional.interpolate(
                        batch["img"], size=(target_sz, target_sz), mode="bilinear", align_corners=False
                    )
            optimizer.zero_grad(set_to_none=True)

            # DDP-synchronized Stochastic Step Dropout (p_step1 -> K=1) & Test-Time Scaling (K=3, K=4)
            step_k = args.num_steps
            if (args.p_step1 > 0.0 or args.p_step3 > 0.0 or args.p_step4 > 0.0) and args.num_steps >= 2:
                sampled = args.num_steps
                if is_main:
                    ramp = min(1.0, max(0.0, float(epoch) / max(1.0, 0.5 * float(args.epochs)))) if args.k_curriculum else 1.0
                    eff_p3 = float(args.p_step3) * ramp
                    eff_p4 = float(args.p_step4) * ramp
                    u_draw = float(torch.rand(1).item())
                    if u_draw < args.p_step1:
                        sampled = 1
                    elif u_draw < (args.p_step1 + eff_p3):
                        sampled = 3
                    elif u_draw < (args.p_step1 + eff_p3 + eff_p4):
                        sampled = 4
                step_tensor = torch.tensor([sampled], device=device, dtype=torch.int32)
                if world_size > 1:
                    dist.broadcast(step_tensor, src=0)
                step_k = int(step_tensor.item())
            raw_model.set_loop_steps(step_k)

            # Optional 3-Tier Dynamic Batch Vocabulary (Hard + Inverse-Freq Rare + Global/Core; scales to 50K+ classes)
            active_ids: torch.Tensor | None = None
            if args.dynamic_vocab > 0 and args.dynamic_vocab < nc:
                active_ids = sample_dynamic_vocab(
                    pos_cls=batch["cls"],
                    nc=nc,
                    dynamic_vocab=int(args.dynamic_vocab),
                    hard_neg_table=hard_neg_table,
                    hard_neg_ratio=float(args.hard_neg_ratio),
                    rare_neg_probs=rare_neg_probs,
                    rare_neg_ratio=float(args.rare_neg_ratio),
                    core_k=int(args.dynamic_vocab_core),
                )
                raw_model.model[-1].set_active_classes(active_ids.to(device))
                batch["active_class_ids"] = active_ids
            else:
                raw_model.model[-1].set_active_classes(None)
                batch.pop("active_class_ids", None)

            if args.ema_slow_teacher and ema is not None:
                batch["ema_k3"] = _compute_ema_k3_teacher(
                    ema_model=ema.ema,
                    imgs=batch["img"],
                    active_ids=active_ids,
                    amp_dtype=amp_dtype,
                    use_amp=use_amp,
                )
            else:
                batch.pop("ema_k3", None)

            # Optional Hyperspherical Text Prototype Jitter (prevents 45K phrase memorization)
            saved_protos: torch.Tensor | None = None
            head_ref = raw_model.model[-1]
            if args.text_jitter > 0.0 and getattr(head_ref, "text_prototypes", None) is not None:
                with torch.no_grad():
                    if active_ids is not None:
                        dev_ids = active_ids.to(device)
                        saved_protos = head_ref.text_prototypes[dev_ids].clone()
                        jittered = torch.nn.functional.normalize(
                            saved_protos.float() + torch.randn_like(saved_protos.float()) * float(args.text_jitter),
                            dim=-1,
                        ).to(dtype=saved_protos.dtype)
                        head_ref.text_prototypes[dev_ids] = jittered
                    else:
                        saved_protos = head_ref.text_prototypes.clone()
                        head_ref.text_prototypes.copy_(
                            torch.nn.functional.normalize(
                                saved_protos.float() + torch.randn_like(saved_protos.float()) * float(args.text_jitter),
                                dim=-1,
                            ).to(dtype=saved_protos.dtype)
                        )

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                preds = ddp_model(batch["img"])
                loss, loss_items = raw_model.criterion(preds, batch)
                if args.backbone_molora:
                    from ultralytics.nn.modules.routing_protocol import collect_aux_loss

                    molora_aux = collect_aux_loss(raw_model, device=device, include_kinds=("molora",))
                    if molora_aux is not None and molora_aux.requires_grad:
                        loss = loss + molora_aux * float(batch["img"].shape[0])
                if family_teacher is not None and args.teacher_distill_weight > 0.0:
                    from ultralytics.nn.modules.head_open import compute_free_energy

                    t_head = family_teacher.model[-1]
                    s_head = raw_model.model[-1]
                    t_head.set_active_classes(active_ids.to(device) if active_ids is not None else None)
                    with torch.no_grad():
                        t_out = family_teacher(batch["img"])
                        t_obj = t_out["obj_last"].float()  # [B, N]
                        t_emb = t_out["emb_last"].float()
                        if t_head.text_proj is not None and t_emb.shape[-1] != t_head.text_dim:
                            t_emb = torch.nn.functional.normalize(
                                t_head.text_proj(t_emb.to(t_head.text_proj.weight.dtype)).float(), dim=-1
                            )
                        t_sim = t_out["sim_last"].float()  # [B, N, M]
                        t_dE = t_out["delta_E"].float()  # [B, N] = E_1 - E_K
                        t_drift = t_out["drift"].float()  # [B, N] = 1 - cos(V_K, V_1)
                    t_head.set_active_classes(None)

                    s_first = preds["steps"][0]
                    s_last = preds["steps"][-1]
                    s_obj = s_last["obj"].float()
                    s_emb = s_last["emb"].float()
                    if s_head.text_proj is not None and s_emb.shape[-1] != s_head.text_dim:
                        s_emb = torch.nn.functional.normalize(
                            s_head.text_proj(s_emb.to(s_head.text_proj.weight.dtype)).float(), dim=-1
                        )
                    s_sim = s_last["sim"].float()

                    # Recurrent Dynamics Distillation (RDD): align BOTH static endpoint AND step-wise (Delta E, Drift) dynamics
                    fg_t = t_obj > 0.25
                    if fg_t.any():
                        w_t = t_obj[fg_t]
                        w_sum = w_t.sum().clamp_min(1.0)
                        l_emb_kd = (
                            (1.0 - (s_emb[fg_t] * t_emb[fg_t]).sum(dim=-1).clamp(-1.0, 1.0)) * w_t
                        ).sum() / w_sum
                        t_kd = 2.0
                        l_kl_kd = (
                            (
                                torch.nn.functional.kl_div(
                                    torch.nn.functional.log_softmax(s_sim[fg_t] / t_kd, dim=-1),
                                    torch.nn.functional.softmax(t_sim[fg_t] / t_kd, dim=-1),
                                    reduction="none",
                                ).sum(dim=-1)
                                * w_t
                            ).sum()
                            / w_sum
                            * (t_kd * t_kd)
                        )
                        if len(preds["steps"]) >= 2:
                            s_tau = preds["tau"]
                            s_e1 = compute_free_energy(s_first.get("cos_logits", s_first["sim"]), s_tau)
                            s_ek = compute_free_energy(s_last.get("cos_logits", s_last["sim"]), s_tau)
                            s_dE = s_e1 - s_ek
                            # Per-image Z-score standardization makes energy dynamics scale-invariant across tiers
                            s_dE_z = (s_dE - s_dE.mean(dim=-1, keepdim=True)) / s_dE.std(
                                dim=-1, keepdim=True
                            ).clamp_min(1e-4)
                            t_dE_z = (t_dE - t_dE.mean(dim=-1, keepdim=True)) / t_dE.std(
                                dim=-1, keepdim=True
                            ).clamp_min(1e-4)
                            l_dE_kd = (
                                torch.nn.functional.smooth_l1_loss(s_dE_z[fg_t], t_dE_z[fg_t], reduction="none") * w_t
                            ).sum() / w_sum
                            s_drift = 1.0 - (s_last["emb"].float() * s_first["emb"].float()).sum(dim=-1).clamp(
                                -1.0, 1.0
                            )
                            l_drift_kd = (
                                torch.nn.functional.smooth_l1_loss(s_drift[fg_t], t_drift[fg_t], reduction="none") * w_t
                            ).sum() / w_sum
                            l_dyn_kd = 0.25 * (l_dE_kd + l_drift_kd)
                        else:
                            l_dyn_kd = s_emb.sum() * 0.0
                    else:
                        l_emb_kd = s_emb.sum() * 0.0
                        l_kl_kd = s_sim.sum() * 0.0
                        l_dyn_kd = s_emb.sum() * 0.0
                    l_obj_kd = torch.nn.functional.mse_loss(s_obj, t_obj)
                    if args.rdd_mode == "feat":
                        rdd_loss = l_emb_kd
                    elif args.rdd_mode == "final":
                        rdd_loss = 0.5 * l_kl_kd + l_obj_kd
                    elif args.rdd_mode == "traj":
                        rdd_loss = l_emb_kd + 0.5 * l_kl_kd + l_obj_kd
                    else:
                        rdd_loss = l_emb_kd + 0.5 * l_kl_kd + l_obj_kd + l_dyn_kd
                    bs_cur = float(batch["img"].shape[0])
                    loss = loss + float(args.teacher_distill_weight) * rdd_loss * bs_cur
                if dense_teacher is not None and dense_distiller is not None and args.dense_teacher_weight > 0.0:
                    with torch.no_grad():
                        t_dense_map = dense_teacher(batch["img"])
                    l_dense_kd = dense_distiller(preds["feats"], t_dense_map)
                    loss = loss + float(args.dense_teacher_weight) * l_dense_kd * float(batch["img"].shape[0])

            raw_model.model[-1].set_active_classes(None)
            batch.pop("ema_k3", None)

            scaler.scale(loss).backward()
            if saved_protos is not None and getattr(head_ref, "text_prototypes", None) is not None:
                with torch.no_grad():
                    if active_ids is not None:
                        head_ref.text_prototypes[active_ids.to(device)] = saved_protos
                    else:
                        head_ref.text_prototypes.copy_(saved_protos)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            if args.tau_max > 0.0 and hasattr(raw_model.model[-1], "logit_scale"):
                raw_model.model[-1].logit_scale.data.clamp_(max=math.log(float(args.tau_max)))
            if ema is not None:
                ema.update(raw_model)

            if is_main and args.save_steps > 0 and ((n_steps + 1) % args.save_steps == 0):
                ckpt_payload = {
                    "epoch": epoch + 1,
                    "step": n_steps + 1,
                    "model": raw_model.state_dict(),
                    "ema": ema.ema.state_dict() if ema is not None else None,
                    "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                }
                tmp_ckpt = args.save_dir / "step_latest.pt.tmp"
                torch.save(ckpt_payload, tmp_ckpt)
                tmp_ckpt.replace(args.save_dir / "step_latest.pt")
                torch.save(ckpt_payload, args.save_dir / "last.pt")

            running_items += loss_items.to(device)
            n_steps += 1
            if is_main and args.log_steps > 0 and (n_steps % args.log_steps == 0):
                cur = (running_items / n_steps).cpu().tolist()
                diag_s = getattr(raw_model.criterion, "last_diagnostics", {})
                elapsed = time.time() - t0
                print(
                    f"  [E{epoch + 1:03d} step {n_steps}/{len(train_loader)}] t={elapsed:.0f}s "
                    f"box={cur[0]:.3f} cls={cur[1]:.3f} obj={cur[2]:.3f} mono={cur[3]:.3f} "
                    f"open={cur[4]:.3f} drift={diag_s.get('mean_drift', 0.0):.4f} "
                    f"tau={diag_s.get('tau', 0.0):.2f}",
                    flush=True,
                )
        raw_model.set_loop_steps(args.num_steps)

        avg_items = (running_items / max(n_steps, 1)).cpu().tolist()
        dt = time.time() - t0

        if is_main:
            diag = getattr(raw_model.criterion, "last_diagnostics", {})
            record = {
                "epoch": epoch + 1,
                "lr": lr,
                "time_s": round(dt, 1),
                "loss_box": avg_items[0],
                "loss_cls": avg_items[1],
                "loss_obj": avg_items[2],
                "loss_mono": avg_items[3],
                "loss_open": avg_items[4],
                "loss_proto": avg_items[5],
                **diag,
            }

            should_save = ((epoch + 1) % args.eval_interval == 0) or ((epoch + 1) == args.epochs)
            if val_loader is not None and should_save:
                eval_model = ema.ema if ema is not None else raw_model
                eval_model.set_loop_steps(args.num_steps)
                val_metrics = evaluate_open_probe(
                    eval_model, val_loader, open_labels_dir=open_labels_dir, device=device, imgsz=args.imgsz
                )
                record.update({f"val_{k}": v for k, v in val_metrics.items()})

            if should_save:
                ckpt_payload = {
                    "epoch": epoch + 1,
                    "model": raw_model.state_dict(),
                    "ema": ema.ema.state_dict() if ema is not None else None,
                    "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                }
                torch.save(ckpt_payload, args.save_dir / f"epoch_{epoch + 1:03d}.pt")
                torch.save(ckpt_payload, args.save_dir / "last.pt")

            with log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            print(
                f"[Epoch {epoch + 1:03d}/{args.epochs}] lr={lr:.2e} t={dt:.1f}s "
                f"box={avg_items[0]:.3f} cls={avg_items[1]:.3f} obj={avg_items[2]:.3f} "
                f"mono={avg_items[3]:.3f} open={avg_items[4]:.3f} proto={avg_items[5]:.3f} "
                f"drift={diag.get('mean_drift', 0.0):.4f} tau={diag.get('tau', 0.0):.2f} "
                f"unk_mined={int(diag.get('pseudo_unk_count', 0))}"
            )
            if "val_u_recall" in record:
                print(
                    f"  [Val Probe] U-Recall={record['val_u_recall']:.4f} A-OSE={record['val_a_ose']:.0f} "
                    f"Obj(K/U/BG)={record.get('val_known_obj_mean', 0):.3f}/"
                    f"{record.get('val_unknown_obj_mean', 0):.3f}/{record.get('val_bg_obj_mean', 0):.3f} "
                    f"AUROC(U_unk={record.get('val_auroc_u_unk', 0):.4f}, "
                    f"E_K={record.get('val_auroc_static_energy', 0):.4f}, "
                    f"gain={record.get('val_auroc_gain_vs_energy', 0):+.4f})"
                )

    _cleanup_ddp(world_size)


if __name__ == "__main__":
    main()
