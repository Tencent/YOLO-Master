"""Open-set detection and step-wise uncertainty evaluation metrics for YOLO-Master-Loop.

Provides:
- ``compute_auroc_fpr95``: AUROC and FPR@95TPR for OOD / FN high-risk detection (Gate 2).
- ``compute_owod_metrics``: Open-World Object Detection metrics (``U-Recall``, ``A-OSE``,
  and Wilderness Impact ``WI``) on VOC-COCO Task-1 (20 Known + 60 Unknown).
- ``compute_obj_health_stats``: Diagnostic summary of Agnostic Objectness ``O^(K)`` across
  Known GT, Unknown GT, and Pure Background regions for early M2 probe verification.
"""

from __future__ import annotations

import numpy as np
import torch


def compute_auroc_fpr95(scores: np.ndarray | torch.Tensor, labels: np.ndarray | torch.Tensor) -> dict[str, float]:
    """Compute AUROC and FPR@95TPR where ``labels == 1`` indicates high-risk (FN or OOD).

    Args:
        scores (np.ndarray | torch.Tensor): 1D risk scores (higher = more risky/unknown).
        labels (np.ndarray | torch.Tensor): 1D binary labels (1 = positive/risk, 0 = negative).

    Returns:
        (dict[str, float]): ``{"auroc": float, "fpr95": float}``.
    """
    s = scores.detach().cpu().numpy().reshape(-1).astype(np.float64) if isinstance(scores, torch.Tensor) else np.asarray(scores, dtype=np.float64).reshape(-1)
    y = labels.detach().cpu().numpy().reshape(-1).astype(np.int32) if isinstance(labels, torch.Tensor) else np.asarray(labels, dtype=np.int32).reshape(-1)

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {"auroc": 0.0, "fpr95": 1.0}

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])

    auroc = float(np.trapz(tpr, fpr)) if hasattr(np, "trapz") else float(np.trapezoid(tpr, fpr))
    idx_95 = int(np.searchsorted(tpr, 0.95, side="left"))
    fpr95 = float(fpr[min(idx_95, len(fpr) - 1)])
    return {"auroc": auroc, "fpr95": fpr95}


def _box_iou_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two ``[N, 4]`` and ``[M, 4]`` xyxy box arrays."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    union = np.maximum(area1[:, None] + area2[None, :] - inter, 1e-7)
    return inter / union


def compute_owod_metrics(
    predictions: list[dict[str, np.ndarray]],
    ground_truths: list[dict[str, np.ndarray]],
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    """Compute OWOD metrics: Unknown Recall (``U-Recall``), ``A-OSE``, and Wilderness Impact (``WI``).

    Each item in ``predictions`` should contain:
    - ``known_boxes`` ``[Nk, 4]`` (xyxy)
    - ``unknown_boxes`` ``[Nu, 4]`` (xyxy)

    Each item in ``ground_truths`` should contain:
    - ``known_boxes`` ``[Gk, 4]`` (xyxy)
    - ``unknown_boxes`` ``[Gu, 4]`` (xyxy)

    Returns:
        (dict[str, float]): ``{"u_recall", "a_ose", "wi", "known_tp", "known_fp", "total_unknown_gt"}``.
    """
    total_unk_gt = 0
    matched_unk_gt = 0
    a_ose = 0
    known_tp = 0
    known_fp = 0

    for pred, gt in zip(predictions, ground_truths):
        p_known = np.asarray(pred.get("known_boxes", np.zeros((0, 4))), dtype=np.float32).reshape(-1, 4)
        p_unk = np.asarray(pred.get("unknown_boxes", np.zeros((0, 4))), dtype=np.float32).reshape(-1, 4)
        g_known = np.asarray(gt.get("known_boxes", np.zeros((0, 4))), dtype=np.float32).reshape(-1, 4)
        g_unk = np.asarray(gt.get("unknown_boxes", np.zeros((0, 4))), dtype=np.float32).reshape(-1, 4)

        total_unk_gt += len(g_unk)

        # 1. U-Recall: fraction of Unknown GTs matched by predicted unknown boxes
        if len(g_unk) > 0 and len(p_unk) > 0:
            iou_u = _box_iou_np(p_unk, g_unk)
            matched_unk_gt += int((iou_u.max(axis=0) >= iou_thresh).sum())

        # 2. Known TP / FP and A-OSE (Unknown GTs misclassified as Known)
        if len(p_known) > 0:
            iou_pk_gk = _box_iou_np(p_known, g_known)
            iou_pk_gu = _box_iou_np(p_known, g_unk)

            matched_gk = np.zeros(len(g_known), dtype=bool)
            for idx in range(len(p_known)):
                hit_known = False
                if len(g_known) > 0:
                    best_g = int(np.argmax(iou_pk_gk[idx]))
                    if iou_pk_gk[idx, best_g] >= iou_thresh and not matched_gk[best_g]:
                        matched_gk[best_g] = True
                        known_tp += 1
                        hit_known = True
                if not hit_known:
                    known_fp += 1
                    if len(g_unk) > 0 and float(iou_pk_gu[idx].max()) >= iou_thresh:
                        a_ose += 1

    u_recall = float(matched_unk_gt) / float(max(total_unk_gt, 1))
    prec_closed = float(known_tp) / float(max(known_tp + known_fp - a_ose, 1))
    prec_open = float(known_tp) / float(max(known_tp + known_fp, 1))
    wi = (prec_closed / max(prec_open, 1e-7)) - 1.0 if known_tp > 0 else 0.0

    return {
        "u_recall": u_recall,
        "a_ose": float(a_ose),
        "wi": float(max(wi, 0.0)),
        "known_tp": float(known_tp),
        "known_fp": float(known_fp),
        "total_unknown_gt": float(total_unk_gt),
    }


def compute_obj_health_stats(
    obj_scores: np.ndarray | torch.Tensor,
    known_mask: np.ndarray | torch.Tensor,
    unknown_mask: np.ndarray | torch.Tensor,
    bg_mask: np.ndarray | torch.Tensor,
) -> dict[str, float]:
    """Compute mean Agnostic Objectness on Known GT, Unknown GT, and Pure Background regions."""
    o = obj_scores.detach().cpu().numpy().reshape(-1) if isinstance(obj_scores, torch.Tensor) else np.asarray(obj_scores).reshape(-1)
    km = known_mask.detach().cpu().numpy().reshape(-1).astype(bool) if isinstance(known_mask, torch.Tensor) else np.asarray(known_mask, dtype=bool).reshape(-1)
    um = unknown_mask.detach().cpu().numpy().reshape(-1).astype(bool) if isinstance(unknown_mask, torch.Tensor) else np.asarray(unknown_mask, dtype=bool).reshape(-1)
    bm = bg_mask.detach().cpu().numpy().reshape(-1).astype(bool) if isinstance(bg_mask, torch.Tensor) else np.asarray(bg_mask, dtype=bool).reshape(-1)

    return {
        "known_obj_mean": float(o[km].mean()) if km.any() else 0.0,
        "unknown_obj_mean": float(o[um].mean()) if um.any() else 0.0,
        "bg_obj_mean": float(o[bm].mean()) if bm.any() else 0.0,
    }
