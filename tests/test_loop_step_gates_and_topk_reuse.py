"""Unit and smoke tests for YOLO-native Loop upgrades: fused scale/objectness gates & explicit Top-K reuse."""

from __future__ import annotations

import torch

from ultralytics.nn.modules.loop import SharedLoopBlock, _DenseSoftGate


def _make_pyramid(b: int = 2, c: int = 32) -> list[torch.Tensor]:
    return [torch.randn(b, c, 16, 16), torch.randn(b, c, 8, 8), torch.randn(b, c, 4, 4)]


def test_fused_dense_soft_gate_scale_bias_and_grad() -> None:
    """Fused _DenseSoftGate starts neutral at step 0 and uses per-scale bias (P3 tighter than P5) at step >= 1."""
    torch.manual_seed(0)
    feats = _make_pyramid()
    block = SharedLoopBlock(
        channels=32,
        num_steps=2,
        max_steps=3,
        num_heads=4,
        use_step_gates=True,
        scale_step_bias=(-0.6, -0.2, 0.0),
    )
    assert not hasattr(block, "step_pos_gates")
    p3_b, p4_b, p5_b = (g.step_bias for g in block.gates)
    assert p3_b is not None and p4_b is not None and p5_b is not None
    assert float(p3_b[0].detach()) == 0.0 and float(p4_b[0].detach()) == 0.0 and float(p5_b[0].detach()) == 0.0
    assert float(p3_b[1].detach()) < float(p4_b[1].detach()) < float(p5_b[1].detach()) == 0.0

    out = block(feats, num_steps=2)["steps"]
    loss = sum(t.mean() for step_out in out for t in step_out)
    loss.backward()
    for gate in block.gates:
        assert gate.dw_ctx is not None and gate.dw_ctx.weight.grad is not None
        assert gate.step_bias is not None and gate.step_bias.grad is not None


def test_objectness_modulated_background_damping() -> None:
    """At step >= 1, background (obj=0) is damped while foreground (obj=1) stays open."""
    torch.manual_seed(2)
    gate = _DenseSoftGate(c=16, max_steps=3, use_dw_ctx=True, step_bias_init=-0.8)
    h = torch.randn(1, 16, 8, 8)
    d = torch.randn(1, 16, 8, 8)
    obj = torch.zeros(1, 1, 8, 8)
    obj[:, :, :4, :] = 1.0  # top half foreground, bottom half background

    g_step0 = gate(h, d, step=0, obj_map=obj)
    assert torch.allclose(g_step0, torch.full_like(g_step0, 0.5), atol=1e-5)

    g_step1 = gate(h, d, step=1, obj_map=obj)
    fg_mean = float(g_step1[:, :, :4, :].mean().item())
    bg_mean = float(g_step1[:, :, 4:, :].mean().item())
    assert abs(fg_mean - 0.5) < 1e-4
    assert bg_mean < 0.35


def test_explicit_topk_reuse_no_leak_and_energy_refresh() -> None:
    """No global cache leakage across calls; confident cells reuse prev_top_idx while uncertain cells refresh."""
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

    # Default return type is backward-compatible list[Tensor] and never populates global last_top_idx.
    plain_maps = block.build_sem_feedback_maps({"cos_logits": cos1, "obj": obj, "emb": emb}, feats, protos, top_k=4)
    assert isinstance(plain_maps, list) and len(plain_maps) == 3
    assert "last_top_idx" not in block._sem_fb_cache

    # Independent call with inverted logits MUST compute fresh Top-K (zero cross-image contamination).
    _, idx1 = block.build_sem_feedback_maps(
        {"cos_logits": cos1, "obj": obj, "emb": emb}, feats, protos, top_k=4, return_top_idx=True
    )
    _, idx_fresh = block.build_sem_feedback_maps(
        {"cos_logits": -cos1, "obj": obj, "emb": emb}, feats, protos, top_k=4, return_top_idx=True
    )
    assert not torch.equal(idx1, idx_fresh)

    # Construct mixed logits: first 10 cells sharply confident (low energy), remaining 11 uncertain (high energy).
    cos2 = torch.zeros(bs, n_tot, nc)
    cos2[:, :10, 5] = 20.0  # very low free energy
    cos2[:, 10:, :] = -cos1[:, 10:, :]  # high energy -> must refresh
    _, idx_mix = block.build_sem_feedback_maps(
        {"cos_logits": cos2, "obj": obj, "emb": emb},
        feats,
        protos,
        tau=16.0,
        top_k=4,
        prev_top_idx=idx1,
        reuse_energy_thresh=-0.5,
        return_top_idx=True,
    )
    assert torch.equal(idx_mix[:, :10, :], idx1[:, :10, :])
    assert torch.equal(idx_mix[:, 10:, :], torch.topk(cos2[:, 10:, :], k=4, dim=-1).indices)


def test_smoke_forward_backward_with_feedback_and_sem_fb() -> None:
    """Full 2-step closed-loop smoke test combining fused gates, objectness feedback, and explicit Top-K reuse."""
    torch.manual_seed(3)
    bs, c, nc, r = 2, 16, 32, 8
    feats = [torch.randn(bs, c, 8, 8), torch.randn(bs, c, 4, 4), torch.randn(bs, c, 2, 2)]
    n_tot = 64 + 16 + 4
    protos = torch.randn(nc, r)
    block = SharedLoopBlock(
        channels=c,
        num_steps=2,
        max_steps=3,
        num_heads=4,
        use_feedback=True,
        sem_fb_dim=r,
        sem_fb_rank=r,
        use_step_gates=True,
        scale_step_bias=(-0.6, -0.2, 0.0),
        reuse_sem_topk_idx=True,
    )
    f0 = block.prepare_anchors(feats)
    h1 = block.forward_step(f0, f0, step=0)
    fb = [torch.rand(bs, 2, f.shape[-2], f.shape[-1]) for f in feats]
    sem_obj = {"cos_logits": torch.randn(bs, n_tot, nc), "obj": torch.rand(bs, n_tot), "emb": torch.randn(bs, n_tot, r)}
    sem_maps, top_idx = block.build_sem_feedback_maps(sem_obj, feats, protos, top_k=4, return_top_idx=True)
    h2 = block.forward_step(h1, f0, step=1, feedback=fb, sem_feedback=sem_maps)
    sem_maps2, _ = block.build_sem_feedback_maps(
        sem_obj, feats, protos, top_k=4, prev_top_idx=top_idx, reuse_energy_thresh=-0.35, return_top_idx=True
    )
    h3 = block.forward_step(h2, f0, step=2, feedback=fb, sem_feedback=sem_maps2)
    loss = sum(t.mean() for t in h3)
    loss.backward()
    for p in block.parameters():
        if p.requires_grad:
            assert p.grad is None or torch.isfinite(p.grad).all()


def test_step_gate_clone_and_fuse_compat() -> None:
    """Fused _DenseSoftGate remains intact and numerically matches after clone_and_fuse_loop_for_step."""
    from ultralytics.engine.exporter_loop import clone_and_fuse_loop_for_step

    torch.manual_seed(4)
    feats = _make_pyramid(b=1, c=32)
    fb = [torch.rand(1, 2, f.shape[-2], f.shape[-1]) for f in feats]
    block = SharedLoopBlock(
        channels=32,
        num_steps=2,
        max_steps=3,
        num_heads=4,
        use_feedback=True,
        use_step_gates=True,
        scale_step_bias=(-0.6, -0.2, 0.0),
    ).eval()
    f0 = block.prepare_anchors(feats)
    h1_ref = block.forward_step(f0, f0, step=0)
    h2_ref = block.forward_step(h1_ref, f0, step=1, feedback=fb)

    fused1 = clone_and_fuse_loop_for_step(block, step=1)
    h2_fused = fused1.forward_step(h1_ref, f0, step=1, feedback=fb)
    for a, b in zip(h2_ref, h2_fused):
        assert torch.allclose(a, b, atol=1e-4, rtol=1e-4)

