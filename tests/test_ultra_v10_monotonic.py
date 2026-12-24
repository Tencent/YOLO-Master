"""Unit tests for Ultra-v10 monotonic depth scaling (max_steps=4, zero-init high_step_alpha, FP32 res_clamp)."""

from __future__ import annotations

import torch

from ultralytics.nn.modules.loop import SharedLoopBlock


def test_zero_init_high_step_alpha_preserves_exact_k2_identity() -> None:
    """With high_step_alpha_init=0.0, K=4 == K=3 == K=2 identically at init, and alpha receives gradients."""
    torch.manual_seed(0)
    feats = [torch.randn(1, 32, 16, 16), torch.randn(1, 32, 8, 8), torch.randn(1, 32, 4, 4)]
    lb = SharedLoopBlock(
        channels=32,
        num_steps=2,
        max_steps=4,
        num_heads=4,
        use_step_gates=True,
        high_step_alpha_init=0.0,
        res_clamp=50.0,
    )
    assert lb.high_step_alpha is not None and lb.high_step_alpha.shape == (2, 3)

    steps = lb(feats, num_steps=4)["steps"]
    for a, b, c in zip(steps[1], steps[2], steps[3]):
        assert torch.allclose(a, b, atol=1e-6)
        assert torch.allclose(a, c, atol=1e-6)

    loss = sum(t.mean() for t in steps[3])
    loss.backward()
    assert lb.high_step_alpha.grad is not None and lb.high_step_alpha.grad.abs().sum() > 0.0


def test_fp32_res_clamp_prevents_fp16_overflow_nan() -> None:
    """Extreme residuals stay finite in FP16 when res_clamp=50.0."""
    torch.manual_seed(1)
    feats = [torch.full((1, 16, 8, 8), 60000.0, dtype=torch.float16), torch.zeros(1, 16, 4, 4, dtype=torch.float16), torch.zeros(1, 16, 2, 2, dtype=torch.float16)]
    lb = SharedLoopBlock(channels=16, num_steps=2, max_steps=4, num_heads=4, res_clamp=50.0).half()
    steps = lb(feats, num_steps=4)["steps"]
    for s in steps:
        for t in s:
            assert torch.isfinite(t).all()
