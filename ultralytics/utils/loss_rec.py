"""Loss, decoding, and academic evaluation metrics for Mode C Recurrent-REC (VL-Loop).

Supports:
- Single-target Referring Expression Comprehension (``RefCOCO``, ``RefCOCO+``, ``RefCOCOg``)
- Multi-target & No-target Generalized REC (``G-RefCOCO``, ``HumanRef-CoT``)
- Deep recurrent step supervision (``t = 1..K``) with monotonic referring refinement margin
  and image-expression target existence supervision.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import TaskAlignedAssigner, dist2bbox, make_anchors


def _box_iou_matrix(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Compute pairwise IoU matrix ``[N, M]`` between ``xyxy`` box sets."""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), device=boxes1.device, dtype=torch.float32)
    b1 = boxes1.float()
    b2 = boxes2.float()
    lt = torch.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = torch.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area1 = ((b1[:, 2] - b1[:, 0]).clamp(min=0.0) * (b1[:, 3] - b1[:, 1]).clamp(min=0.0))[:, None]
    area2 = ((b2[:, 2] - b2[:, 0]).clamp(min=0.0) * (b2[:, 3] - b2[:, 1]).clamp(min=0.0))[None, :]
    union = (area1 + area2 - inter).clamp(min=1e-7)
    return inter / union


def _simple_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float) -> torch.Tensor:
    """Pure-PyTorch greedy NMS returning kept indices sorted by descending score."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() > 0:
        i = int(order[0].item())
        keep.append(i)
        if order.numel() == 1:
            break
        ious = _box_iou_matrix(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def decode_rec_predictions(
    dbox: torch.Tensor,
    rec_prob: torch.Tensor,
    exist_prob: torch.Tensor | None = None,
    mode: str = "single",
    score_thr: float = 0.35,
    nms_iou: float = 0.55,
    exist_thr: float = 0.50,
    max_det: int = 10,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Decode ``LoopDetectionModel.forward_rec`` eval outputs into per-image ``(boxes_xyxy, scores)``.

    Args:
        dbox (torch.Tensor): Decoded boxes ``[B, 4, N]`` in pixel ``xywh`` format.
        rec_prob (torch.Tensor): Anchor referring probabilities ``[B, N]``.
        exist_prob (torch.Tensor | None): Optional target-existence probabilities ``[B]``
            for G-RefCOCO no-target gating.
        mode (str): ``"single"`` (RefCOCO/+/g top-1 box) or ``"multi"`` (G-RefCOCO/HumanRef NMS).
        score_thr (float): Minimum anchor referring probability in ``"multi"`` mode.
        nms_iou (float): NMS IoU threshold in ``"multi"`` mode.
        exist_thr (float): Minimum ``exist_prob`` required to emit predictions when provided.
        max_det (int): Maximum boxes per image in ``"multi"`` mode.

    Returns:
        (list[tuple[torch.Tensor, torch.Tensor]]): Per-image ``(boxes_xyxy [K, 4], scores [K])``.
    """
    if mode not in {"single", "multi"}:
        raise ValueError(f"decode_rec_predictions mode must be 'single' or 'multi', got {mode!r}")

    bs = int(dbox.shape[0])
    boxes_xyxy = xywh2xyxy(dbox.transpose(1, 2).float())  # [B, N, 4]
    probs_f = rec_prob.float()
    results: list[tuple[torch.Tensor, torch.Tensor]] = []

    for b in range(bs):
        if exist_prob is not None and float(exist_prob[b].item()) < exist_thr:
            empty_b = boxes_xyxy.new_zeros((0, 4))
            empty_s = probs_f.new_zeros((0,))
            results.append((empty_b, empty_s))
            continue

        if mode == "single":
            top_idx = int(probs_f[b].argmax().item())
            results.append((boxes_xyxy[b, top_idx : top_idx + 1], probs_f[b, top_idx : top_idx + 1]))
        else:
            mask = probs_f[b] >= score_thr
            if not mask.any():
                # In multi-target mode with exist_prob >= exist_thr, emit empty only if score_thr not met
                results.append((boxes_xyxy.new_zeros((0, 4)), probs_f.new_zeros((0,))))
                continue
            cand_b = boxes_xyxy[b, mask]
            cand_s = probs_f[b, mask]
            keep = _simple_nms(cand_b, cand_s, iou_thr=nms_iou)[:max_det]
            results.append((cand_b[keep], cand_s[keep]))
    return results


def compute_rec_metrics(
    pred_boxes_list: list[torch.Tensor],
    gt_boxes_list: list[torch.Tensor],
    iou_thr: float = 0.5,
) -> dict[str, float]:
    """Compute academic REC & G-RefCOCO metrics over a dataset split.

    Metrics returned:
      - ``acc_at_05``: Single-target ``Acc@0.5`` over non-empty GT samples (top-1 pred IoU >= thr).
      - ``pr_f1_1``: G-RefCOCO ``Pr(F1=1, IoU>=0.5)`` (exact 1-to-1 match on multi-target and
        exact empty match on no-target samples).
      - ``n_acc``: G-RefCOCO No-target accuracy (fraction of empty-GT samples predicted empty).
      - ``t_acc``: G-RefCOCO Target-present accuracy (fraction of non-empty-GT samples predicted non-empty).
      - ``mean_iou``: Mean top-1 IoU across target-present samples.
      - ``n_samples``, ``n_pos``, ``n_neg``: Sample counts.
    """
    if len(pred_boxes_list) != len(gt_boxes_list):
        raise ValueError(f"Mismatched prediction ({len(pred_boxes_list)}) vs GT ({len(gt_boxes_list)}) lengths.")

    n_total = len(gt_boxes_list)
    n_pos = 0
    n_neg = 0
    top1_hits = 0
    iou_sum = 0.0
    f1_1_hits = 0
    n_acc_hits = 0
    t_acc_hits = 0

    for pred_b, gt_b in zip(pred_boxes_list, gt_boxes_list):
        p = pred_b.detach().float().cpu().reshape(-1, 4)
        g = gt_b.detach().float().cpu().reshape(-1, 4)
        n_p, n_g = int(p.shape[0]), int(g.shape[0])

        if n_g == 0:
            n_neg += 1
            if n_p == 0:
                n_acc_hits += 1
                f1_1_hits += 1
            continue

        n_pos += 1
        if n_p > 0:
            t_acc_hits += 1
            ious = _box_iou_matrix(p, g)  # [n_p, n_g]
            top1_iou = float(ious[0].max().item())
            iou_sum += top1_iou
            if top1_iou >= iou_thr:
                top1_hits += 1

            # Greedy 1-to-1 matching by highest IoU for exact G-RefCOCO Pr(F1=1, IoU>=thr)
            if n_p == n_g:
                used_g = set()
                matched = 0
                # Flatten pairs sorted descending by IoU
                flat_vals, flat_idx = ious.reshape(-1).sort(descending=True)
                used_p = set()
                for val, idx in zip(flat_vals.tolist(), flat_idx.tolist()):
                    if val < iou_thr:
                        break
                    pi, gi = divmod(idx, n_g)
                    if pi not in used_p and gi not in used_g:
                        used_p.add(pi)
                        used_g.add(gi)
                        matched += 1
                if matched == n_g:
                    f1_1_hits += 1

    return {
        "acc_at_05": top1_hits / max(n_pos, 1),
        "pr_f1_1": f1_1_hits / max(n_total, 1),
        "n_acc": n_acc_hits / max(n_neg, 1) if n_neg > 0 else 1.0,
        "t_acc": t_acc_hits / max(n_pos, 1) if n_pos > 0 else 1.0,
        "mean_iou": iou_sum / max(n_pos, 1),
        "n_samples": float(n_total),
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
    }


class RecurrentRECLoss(nn.Module):
    """Deep-supervised recurrent Referring Expression Comprehension loss (Mode C).

    Combines:
      1. Quality-aware BCE (STAL-clamped to ``[0, 1]``) on anchor referring logits ``[B, N]``
         (handles single-target, multi-target, and zero-target negative expressions).
      2. CIoU + DFL bounding-box regression on assigned referring anchors.
      3. Image-expression target existence BCE on ``exist_logit [B]`` (for G-RefCOCO ``N-acc``).
      4. Monotonic referring refinement margin loss encouraging step ``K`` to sharpen positive
         referring logits over step ``1``.
    """

    def __init__(
        self,
        model: nn.Module,
        box_gain: float = 5.0,
        rec_gain: float = 2.0,
        dfl_gain: float = 1.5,
        exist_gain: float = 1.0,
        mono_gain: float = 0.25,
        mono_margin: float = 0.15,
        tal_topk: int = 10,
    ) -> None:
        """Initialize RecurrentRECLoss bound to a ``LoopDetectionModel``."""
        super().__init__()
        head = model.model[-1]
        self.device = next(head.parameters()).device
        self.stride = head.stride
        self.reg_max = int(head.reg_max)
        self.use_dfl = self.reg_max > 1

        self.box_gain = float(box_gain)
        self.rec_gain = float(rec_gain)
        self.dfl_gain = float(dfl_gain)
        self.exist_gain = float(exist_gain)
        self.mono_gain = float(mono_gain)
        self.mono_margin = float(mono_margin)

        self.assigner = TaskAlignedAssigner(topk=tal_topk, num_classes=1, alpha=0.5, beta=6.0)
        self.bbox_loss = BboxLoss(self.reg_max).to(self.device)
        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.proj = torch.arange(self.reg_max, dtype=torch.float32, device=self.device)
        self.last_diagnostics: dict[str, float] = {}

    def _preprocess_targets(
        self,
        batch_idx: torch.Tensor,
        bboxes_xywh: torch.Tensor,
        batch_size: int,
        scale_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build padded ``(gt_labels [B, M, 1], gt_bboxes [B, M, 4], mask_gt [B, M, 1])``."""
        dev = batch_idx.device
        if bboxes_xywh.numel() == 0:
            z_lbl = torch.zeros((batch_size, 1, 1), device=dev, dtype=torch.float32)
            z_box = torch.zeros((batch_size, 1, 4), device=dev, dtype=torch.float32)
            z_msk = torch.zeros((batch_size, 1, 1), device=dev, dtype=torch.bool)
            return z_lbl, z_box, z_msk

        b_idx = batch_idx.long().view(-1)
        counts = torch.bincount(b_idx, minlength=batch_size)
        max_gt = max(int(counts.max().item()), 1)

        gt_bboxes = torch.zeros((batch_size, max_gt, 4), device=dev, dtype=torch.float32)
        gt_labels = torch.zeros((batch_size, max_gt, 1), device=dev, dtype=torch.float32)
        mask_gt = torch.zeros((batch_size, max_gt, 1), device=dev, dtype=torch.bool)

        xyxy_px = xywh2xyxy(bboxes_xywh.float()) * scale_tensor
        for b in range(batch_size):
            sel = b_idx == b
            n_b = int(sel.sum().item())
            if n_b > 0:
                gt_bboxes[b, :n_b] = xyxy_px[sel]
                mask_gt[b, :n_b, 0] = True
        return gt_labels, gt_bboxes, mask_gt

    def _bbox_decode(self, anchor_points: torch.Tensor, pred_dist: torch.Tensor) -> torch.Tensor:
        """Decode DFL distributions ``[B, N, 4*reg_max]`` to anchor-grid ``xyxy`` boxes."""
        if self.use_dfl:
            b, a, c = pred_dist.shape
            pred_dist = (
                pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.to(pred_dist.device, pred_dist.dtype))
            )
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def forward(self, preds: dict[str, object], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute total Mode C loss and detached 5-element breakdown ``[box, rec, dfl, exist, mono]``."""
        steps: list[dict[str, torch.Tensor]] = preds["steps"]  # type: ignore[assignment]
        exist_logit: torch.Tensor = preds["exist_logit"]  # type: ignore[assignment]
        k_steps = len(steps)

        feats_0 = steps[-1]["feats"]
        dev = feats_0[0].device
        dtype = feats_0[0].dtype
        bs = int(feats_0[0].shape[0])
        stride = self.stride.to(dev)

        anchor_points, stride_tensor = make_anchors(feats_0, stride, 0.5)
        imgsz = torch.tensor(feats_0[0].shape[2:], device=dev, dtype=torch.float32) * stride[0]
        scale_tensor = imgsz[[1, 0, 1, 0]]  # [W, H, W, H]

        batch_idx = batch["batch_idx"].to(dev)
        bboxes = batch["bboxes"].to(dev)
        gt_labels, gt_bboxes, mask_gt = self._preprocess_targets(batch_idx, bboxes, bs, scale_tensor)

        if "has_target" in batch:
            has_target = batch["has_target"].to(device=dev, dtype=torch.float32).view(bs)
        else:
            has_target = mask_gt.any(dim=1).squeeze(-1).float()  # [B]

        # Increasing deep supervision weights across recurrent steps (final step weight = 1.0)
        if k_steps == 1:
            step_weights = [1.0]
        else:
            step_weights = [0.35 + 0.65 * (t / float(k_steps - 1)) for t in range(k_steps)]
        w_norm = sum(step_weights)

        total_box = torch.zeros((), device=dev, dtype=torch.float32)
        total_rec = torch.zeros((), device=dev, dtype=torch.float32)
        total_dfl = torch.zeros((), device=dev, dtype=torch.float32)
        last_fg_mask: torch.Tensor | None = None

        for t_idx, (st, w_t) in enumerate(zip(steps, step_weights)):
            rec_logits = st["rec_logits"].float()  # [B, N]
            pred_distri = st["box_dist"].transpose(1, 2).contiguous()  # [B, N, 4*reg_max]
            pred_bboxes = self._bbox_decode(anchor_points, pred_distri)  # [B, N, 4] in grid units

            _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
                rec_logits.detach().sigmoid().unsqueeze(-1).to(dtype),
                (pred_bboxes.detach() * stride_tensor).to(gt_bboxes.dtype),
                anchor_points * stride_tensor,
                gt_labels,
                gt_bboxes,
                mask_gt,
            )
            # Clamp STAL quality targets strictly to [0, 1] (prevents BCE >1.0 inversion bug)
            target_scores_1d = target_scores.squeeze(-1).float().clamp(0.0, 1.0)
            target_scores_sum = max(float(target_scores_1d.sum().item()), 1.0)

            l_rec_t = self.bce(rec_logits, target_scores_1d).sum() / target_scores_sum
            total_rec = total_rec + (w_t / w_norm) * l_rec_t

            if fg_mask.any():
                target_bboxes_grid = target_bboxes / stride_tensor
                loss_iou, loss_dfl = self.bbox_loss(
                    pred_distri,
                    pred_bboxes,
                    anchor_points,
                    target_bboxes_grid,
                    target_scores,
                    target_scores_sum,
                    fg_mask,
                    imgsz,
                    stride_tensor,
                )
                total_box = total_box + (w_t / w_norm) * loss_iou
                total_dfl = total_dfl + (w_t / w_norm) * loss_dfl

            if t_idx == k_steps - 1:
                last_fg_mask = fg_mask

        # Existence loss (G-RefCOCO no-target rejection)
        loss_exist = F.binary_cross_entropy_with_logits(exist_logit.float(), has_target)

        # Monotonic referring refinement margin between t=1 and t=K on final positive anchors
        loss_mono = torch.zeros((), device=dev, dtype=torch.float32)
        if k_steps >= 2 and self.mono_gain > 0.0 and last_fg_mask is not None and last_fg_mask.any():
            r_first = steps[0]["rec_logits"].float()
            r_last = steps[-1]["rec_logits"].float()
            loss_mono = F.relu(self.mono_margin + r_first[last_fg_mask] - r_last[last_fg_mask]).mean()

        loss_total = (
            self.box_gain * total_box
            + self.rec_gain * total_rec
            + self.dfl_gain * total_dfl
            + self.exist_gain * loss_exist
            + self.mono_gain * loss_mono
        ) * float(bs)

        loss_items = torch.stack(
            [
                (self.box_gain * total_box).detach(),
                (self.rec_gain * total_rec).detach(),
                (self.dfl_gain * total_dfl).detach(),
                (self.exist_gain * loss_exist).detach(),
                (self.mono_gain * loss_mono).detach(),
            ]
        )
        self.last_diagnostics = {
            "fg_anchors": float(last_fg_mask.sum().item()) if last_fg_mask is not None else 0.0,
            "pos_samples": float(has_target.sum().item()),
            "neg_samples": float((1.0 - has_target).sum().item()),
            "mean_exist_prob": float(torch.sigmoid(exist_logit.detach().float()).mean().item()),
        }
        return loss_total, loss_items
