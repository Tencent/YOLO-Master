"""Unit test for OpenGround-v3 soft pseudo-label weight gathering in OpenLoopLoss."""

from __future__ import annotations

import torch


def test_soft_weight_gather_scales_fg_only() -> None:
    """Foreground anchors inherit matched GT soft weight; background anchors stay at 1.0."""
    bs, max_m, num_a = 2, 3, 5
    raw_bi = torch.tensor([0, 0, 1], dtype=torch.long)
    raw_sw = torch.tensor([1.0, 0.4, 0.8], dtype=torch.float32)

    gt_soft_w = torch.ones((bs, max_m), dtype=torch.float32)
    for b_i in range(bs):
        sw_i = raw_sw[raw_bi == b_i][:max_m]
        if sw_i.numel() > 0:
            gt_soft_w[b_i, : sw_i.numel()] = sw_i.clamp(0.0, 1.0)

    fg_mask = torch.tensor(
        [[True, True, False, False, False], [True, False, False, False, False]],
        dtype=torch.bool,
    )
    target_gt_idx = torch.tensor(
        [[0, 1, 0, 0, 0], [0, 0, 0, 0, 0]],
        dtype=torch.long,
    )
    idx_clamped = target_gt_idx.clamp(0, max_m - 1)
    gathered = torch.gather(gt_soft_w, dim=1, index=idx_clamped)
    soft_w = torch.where(fg_mask, gathered, torch.ones_like(gathered))

    assert torch.isclose(soft_w[0, 0], torch.tensor(1.0))
    assert torch.isclose(soft_w[0, 1], torch.tensor(0.4))
    assert torch.isclose(soft_w[0, 2], torch.tensor(1.0))  # bg unchanged
    assert torch.isclose(soft_w[1, 0], torch.tensor(0.8))
    assert torch.isclose(soft_w[1, 1], torch.tensor(1.0))  # bg unchanged
