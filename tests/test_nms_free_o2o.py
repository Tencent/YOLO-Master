"""Unit tests for NMS-Free One-to-One (topk=1) assignment used by OpenLoopLoss."""

from __future__ import annotations

import torch

from ultralytics.utils.tal import TaskAlignedAssigner


def test_o2o_assigner_picks_at_most_one_anchor_per_gt() -> None:
    """TaskAlignedAssigner(topk=1) assigns at most one foreground anchor per ground-truth box."""
    torch.manual_seed(0)
    bs, num_a, nc, num_gt = 2, 16, 4, 2
    assigner = TaskAlignedAssigner(topk=1, num_classes=nc, alpha=0.5, beta=6.0, stride=[8.0])
    # 4x4 grid of anchor centers
    xs, ys = torch.meshgrid(torch.arange(4), torch.arange(4), indexing="xy")
    anc_pts = (torch.stack([xs, ys], dim=-1).reshape(num_a, 2).float() + 0.5) * 8.0
    pd_scores = torch.rand(bs, num_a, nc).clamp(0.1, 0.99)
    # Place identical boxes near GT centers so multiple anchors overlap strongly
    gt_boxes = torch.tensor(
        [
            [[0.0, 0.0, 16.0, 16.0], [16.0, 16.0, 32.0, 32.0]],
            [[0.0, 16.0, 16.0, 32.0], [16.0, 0.0, 32.0, 16.0]],
        ]
    )
    gt_labels = torch.tensor([[[0.0], [2.0]], [[1.0], [3.0]]])
    mask_gt = torch.ones((bs, num_gt, 1), dtype=torch.float32)
    pd_bboxes = torch.stack([gt_boxes[0, 0]] * 8 + [gt_boxes[0, 1]] * 8, dim=0).unsqueeze(0).expand(bs, -1, -1).clone()

    _, _, _, fg_mask, target_gt_idx = assigner(pd_scores, pd_bboxes, anc_pts, gt_labels, gt_boxes, mask_gt)
    for b in range(bs):
        assert int(fg_mask[b].sum().item()) <= num_gt
        matched_ids = target_gt_idx[b][fg_mask[b]].tolist()
        assert len(matched_ids) == len(set(matched_ids))  # strictly 1-to-1!
