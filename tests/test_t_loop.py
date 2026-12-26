"""Unit tests for pluggable Temporal-Loop (T-Loop) streaming modules."""

from __future__ import annotations

import torch

from ultralytics.nn.modules.t_loop import (
    MotionGatedTemporalCell,
    TemporalLoopAdapter,
    TemporalState,
    compute_box_jitter,
)


def test_motion_cell_frame0_identity_and_bounded_alpha() -> None:
    """Frame-0 (no history) must be exact identity, and fused alpha must stay bounded."""
    cell = MotionGatedTemporalCell(channels=32, max_alpha=0.55)
    cur = torch.randn(2, 32, 16, 16)
    fused0, alpha0 = cell(cur, None)
    assert torch.allclose(fused0, cur)
    assert alpha0.abs().max().item() == 0.0

    prev = cur + 0.05 * torch.randn_like(cur)
    fused1, alpha1 = cell(cur, prev)
    assert fused1.shape == cur.shape
    assert 0.0 <= float(alpha1.min().item())
    assert float(alpha1.max().item()) <= 0.55 + 1e-6


def test_adapter_scene_cut_reset_and_adaptive_k() -> None:
    """Static scenes recommend K=1, while large scene cuts trigger reset and K=3."""
    adapter = TemporalLoopAdapter(channels_list=[16, 32, 64], max_alpha=0.55, scene_cut_thr=0.40)
    state = TemporalState()

    f0 = [torch.randn(1, 16, 16, 16), torch.randn(1, 32, 8, 8), torch.randn(1, 64, 4, 4)]
    fused0, info0 = adapter(f0, state)
    assert len(fused0) == 3
    assert info0["is_scene_cut"] is False
    assert info0["recommended_k"] == 3  # no history -> full steps
    adapter.update_state(state, f0)
    assert state.frame_idx == 1

    # Nearly identical static frame -> K=1, no reset
    f_static = [t + 1e-3 * torch.randn_like(t) for t in f0]
    _, info_s = adapter(f_static, state)
    assert info_s["is_scene_cut"] is False
    assert info_s["recommended_k"] == 1

    # Completely unrelated frame -> hard scene-cut reset, K=3
    f_cut = [-t + 2.0 * torch.randn_like(t) for t in f0]
    fused_c, info_c = adapter(f_cut, state)
    assert info_c["is_scene_cut"] is True
    assert state.num_resets == 1
    assert info_c["recommended_k"] == 3
    assert all(torch.allclose(a, b) for a, b in zip(fused_c, f_cut))


def test_compute_box_jitter_metrics() -> None:
    """Identical boxes yield 0 jitter / 0 flicker; shifted boxes yield expected pixel jitter."""
    b0 = torch.tensor([[10.0, 20.0, 110.0, 120.0]])
    s0 = torch.tensor([0.9])
    m_static = compute_box_jitter([b0, b0.clone()], [s0, s0.clone()])
    assert m_static["mean_jitter_px"] == 0.0
    assert m_static["flicker_rate"] == 0.0

    b1 = b0 + 2.0
    m_shift = compute_box_jitter([b0, b1], [s0, s0])
    assert abs(m_shift["mean_jitter_px"] - 2.0) < 1e-3
    assert m_shift["flicker_rate"] == 0.0
