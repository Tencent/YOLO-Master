"""Unit tests for zero-inference-overhead DenseFoundationDistiller (DINOv3/DINOv2 P3/P4 distillation)."""

from __future__ import annotations

import torch

from ultralytics.nn.modules.dense_distill import DenseFoundationDistiller


def test_dense_foundation_distiller_cosine_and_gram_gradients() -> None:
    """Distiller aligns multi-scale P3/P4 features to frozen teacher maps and backprops cleanly."""
    torch.manual_seed(0)
    distiller = DenseFoundationDistiller(
        student_channels=(64, 64, 64),
        teacher_dim=128,
        scale_indices=(0, 1),
        gram_weight=0.5,
        gram_max_grid=8,
    )
    p3 = torch.randn(2, 64, 40, 40, requires_grad=True)
    p4 = torch.randn(2, 64, 20, 20, requires_grad=True)
    p5 = torch.randn(2, 64, 10, 10, requires_grad=True)
    teacher_map = torch.randn(2, 128, 16, 16)

    loss, stats = distiller([p3, p4, p5], teacher_map, return_stats=True)
    assert torch.isfinite(loss)
    assert stats["cos"] > 0.0 and stats["gram"] >= 0.0
    loss.backward()
    assert p3.grad is not None and p4.grad is not None
    # P5 not in scale_indices -> untouched
    assert p5.grad is None
    assert torch.isfinite(p3.grad).all() and torch.isfinite(p4.grad).all()


def test_dense_foundation_distiller_zero_loss_on_identical_teacher() -> None:
    """Cosine and Gram losses vanish when student projection matches teacher map identically."""
    distiller = DenseFoundationDistiller(
        student_channels=(16, 16, 16),
        teacher_dim=16,
        scale_indices=(0,),
        gram_weight=0.5,
        gram_max_grid=8,
    )
    # Bypass adapter with identity by setting weight=I and evaluating normalized match
    with torch.no_grad():
        teacher_map = torch.randn(2, 16, 8, 8)
        distiller.adapters["0"] = torch.nn.Identity()
    loss, stats = distiller([teacher_map, teacher_map, teacher_map], teacher_map, return_stats=True)
    assert stats["cos"] < 1e-5
    assert stats["gram"] < 1e-5
    assert float(loss) < 1e-5
