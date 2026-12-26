"""Unit tests for Ultra-v9 SharedLoopBlock and OpenLoopLoss upgrades."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ultralytics.nn.modules.loop import SharedLoopBlock


def _make_pyramid(b: int = 2, c: int = 32) -> list[torch.Tensor]:
    """Create a synthetic (P3, P4, P5) feature pyramid."""
    return [
        torch.randn(b, c, 16, 16),
        torch.randn(b, c, 8, 8),
        torch.randn(b, c, 4, 4),
    ]


def test_scale_damp_preserves_k1_and_damps_step2() -> None:
    """scale_damp leaves step 0 (K=1) unchanged and scales the residual delta at step >= 1."""
    torch.manual_seed(0)
    feats = _make_pyramid()
    block_ref = SharedLoopBlock(channels=32, num_steps=2, max_steps=4, num_heads=4)
    block_ref.eval()
    block_damp = SharedLoopBlock(channels=32, num_steps=2, max_steps=4, num_heads=4, scale_damp=(0.25, 0.65, 1.0))
    block_damp.load_state_dict(block_ref.state_dict())
    block_damp.eval()

    with torch.no_grad():
        out_ref = block_ref(feats, num_steps=2)["steps"]
        out_damp = block_damp(feats, num_steps=2)["steps"]

    # Step 0 (K=1) must be bit-for-bit identical across all 3 scales.
    for s in range(3):
        assert torch.allclose(out_ref[0][s], out_damp[0][s], atol=1e-6), f"Step 0 scale {s} changed unexpectedly"

    # Step 1 (K=2): residual delta = H_2 - H_1 must match exact damping factors (0.25, 0.65, 1.0).
    for s, factor in enumerate((0.25, 0.65, 1.0)):
        delta_ref = out_ref[1][s] - out_ref[0][s]
        delta_damp = out_damp[1][s] - out_damp[0][s]
        assert torch.allclose(delta_damp, factor * delta_ref, atol=1e-5), f"Step 1 scale {s} damping mismatch"


def test_p5_broadcast_zero_init_identity_and_grad() -> None:
    """Zero-initialized P5 broadcast starts as exact identity and receives gradients for t>=2."""
    torch.manual_seed(1)
    feats = _make_pyramid()
    block_ref = SharedLoopBlock(channels=32, num_steps=2, max_steps=4, num_heads=4)
    block_v9 = SharedLoopBlock(channels=32, num_steps=2, max_steps=4, num_heads=4, use_p5_broadcast=True)
    block_v9.load_state_dict(block_ref.state_dict(), strict=False)
    block_ref.eval()
    block_v9.eval()

    with torch.no_grad():
        out_ref = block_ref(feats, num_steps=2)["steps"]
        out_v9 = block_v9(feats, num_steps=2)["steps"]

    for t in range(2):
        for s in range(3):
            assert torch.allclose(out_ref[t][s], out_v9[t][s], atol=1e-6), f"Identity violated at t={t}, s={s}"

    block_v9.train()
    out_train = block_v9(feats, num_steps=2)["steps"]
    loss = out_train[1][0].mean() + out_train[1][1].mean()
    loss.backward()
    assert block_v9.p5_ctx_to_p3 is not None and block_v9.p5_ctx_to_p3.weight.grad is not None
    assert block_v9.p5_ctx_to_p4 is not None and block_v9.p5_ctx_to_p4.weight.grad is not None
    assert block_v9.p5_ctx_to_p3.weight.grad.abs().sum() > 0.0
    assert block_v9.p5_ctx_to_p4.weight.grad.abs().sum() > 0.0


def test_deq_contraction_penalty_formula() -> None:
    """DEQ contraction penalty is zero when contracting below rho and positive when diverging."""
    rho = 0.70
    eps = 1e-4

    # Contracting sequence: ||v1 - v0|| = 1.0, ||v2 - v1|| = 0.5 <= 0.70
    v0 = torch.zeros(4, 8)
    v1 = torch.zeros(4, 8)
    v1[:, 0] = 1.0
    v2_good = torch.zeros(4, 8)
    v2_good[:, 0] = 1.5
    d_prev = (v1 - v0).detach().norm(dim=-1)
    d_good = (v2_good - v1).norm(dim=-1)
    l_good = F.relu(d_good / (d_prev + eps) - rho).pow(2).mean()
    assert float(l_good.item()) == 0.0

    # Diverging sequence: ||v2 - v1|| = 1.2 > 0.70
    v2_bad = torch.zeros(4, 8, requires_grad=True)
    with torch.no_grad():
        v2_bad[:, 0] = 2.2
    d_bad = (v2_bad - v1).norm(dim=-1)
    l_bad = F.relu(d_bad / (d_prev + eps) - rho).pow(2).mean()
    assert float(l_bad.item()) > 0.2
    l_bad.backward()
    assert v2_bad.grad is not None and v2_bad.grad.abs().sum() > 0.0


def test_cascade_step_weights_normalization() -> None:
    """Cascade weights with power > 0 sum to 1.0 and emphasize later loop steps."""
    k_steps = 4
    power = 1.5
    raw_w = [float(t + 1) ** power for t in range(k_steps)]
    weights = [w / sum(raw_w) for w in raw_w]
    assert abs(sum(weights) - 1.0) < 1e-6
    assert all(weights[i] < weights[i + 1] for i in range(k_steps - 1))
