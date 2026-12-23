"""Unit tests for Loop upgrades: Gated Progressive Updates & Sparse SemFB Top-K Index Reuse."""

from __future__ import annotations

import torch

from ultralytics.nn.modules.loop import SharedLoopBlock


def _make_pyramid(b: int = 2, c: int = 32) -> list[torch.Tensor]:
    return [torch.randn(b, c, 16, 16), torch.randn(b, c, 8, 8), torch.randn(b, c, 4, 4)]


def test_step_pos_gates_bias_init_and_grad() -> None:
    """Per-step spatial gates start open on step 0 (~0.73) and tighter on step >= 1 (~0.38), with valid grads."""
    torch.manual_seed(0)
    feats = _make_pyramid()
    block = SharedLoopBlock(channels=32, num_steps=2, max_steps=3, num_heads=4, use_step_gates=True)
    assert block.step_pos_gates is not None
    assert float(torch.sigmoid(block.step_pos_gates[0][0].bias).item()) > 0.70
    assert float(torch.sigmoid(block.step_pos_gates[1][0].bias).item()) < 0.42

    out = block(feats, num_steps=2)["steps"]
    loss = out[0][0].mean() + out[1][0].mean()
    loss.backward()
    for s in range(2):
        g = block.step_pos_gates[s][0].weight.grad
        assert g is not None and g.abs().sum() > 0.0


def test_sparse_sem_topk_index_reuse() -> None:
    """With reuse_sem_topk_idx=True, step >= 2 reuses step 1 cached Top-K category indices."""
    torch.manual_seed(1)
    bs, c, nc, r = 1, 16, 64, 8
    feats = [torch.randn(bs, c, 4, 4), torch.randn(bs, c, 2, 2), torch.randn(bs, c, 1, 1)]
    n_tot = 16 + 4 + 1
    protos = torch.randn(nc, r)
    block = SharedLoopBlock(
        channels=c,
        num_steps=2,
        max_steps=3,
        num_heads=4,
        use_feedback=True,
        sem_fb_dim=r,
        sem_fb_rank=r,
        reuse_sem_topk_idx=True,
    )
    block.eval()

    cos1 = torch.randn(bs, n_tot, nc)
    obj = torch.full((bs, n_tot), 0.8)
    emb = torch.randn(bs, n_tot, r)
    maps1 = block.build_sem_feedback_maps({"cos_logits": cos1, "obj": obj, "emb": emb}, feats, protos, top_k=4)
    assert "last_top_idx" in block._sem_fb_cache
    idx1 = block._sem_fb_cache["last_top_idx"].clone()
    assert idx1.shape == (bs, n_tot, 4)

    # Second call with completely different cos_logits must reuse idx1 verbatim!
    cos2 = -cos1
    maps2 = block.build_sem_feedback_maps({"cos_logits": cos2, "obj": obj, "emb": emb}, feats, protos, top_k=4)
    assert torch.equal(block._sem_fb_cache["last_top_idx"], idx1)
    assert len(maps1) == len(maps2) == 3

    # clear_sem_fb_cache resets index cleanly
    block.clear_sem_fb_cache()
    assert "last_top_idx" not in block._sem_fb_cache
