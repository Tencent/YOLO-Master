"""Unit tests for Linear CKA helper in scripts/eval_loop_cka.py."""

from __future__ import annotations

import torch

from scripts.eval_loop_cka import linear_cka


def test_linear_cka_invariances() -> None:
    """Linear CKA must equal 1 for self/scaled/rotated features and be lower for unrelated noise."""
    torch.manual_seed(0)
    x = torch.randn(64, 32)
    assert abs(linear_cka(x, x) - 1.0) < 1e-5
    assert abs(linear_cka(x, 7.5 * x) - 1.0) < 1e-5

    q, _ = torch.linalg.qr(torch.randn(32, 32))
    assert abs(linear_cka(x, x @ q) - 1.0) < 1e-4

    y_noise = torch.randn(64, 48)
    assert linear_cka(x, y_noise) < 0.75
