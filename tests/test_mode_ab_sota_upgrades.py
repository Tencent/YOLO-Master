"""Unit tests for Mode A/B SOTA upgrades: Nc/tau-invariant energy, safe L_open gate, focal neg, and v7/v8 YAMLs."""

from __future__ import annotations

import torch

from ultralytics.nn.modules.head_open import compute_loop_uncertainty
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.loss_open_loop import OpenLoopLoss


def test_normalized_free_energy_is_nc_and_tau_invariant_at_zero_cosine() -> None:
    """E_K_norm must equal 0.0 at cos=0 regardless of vocabulary size Nc or temperature tau."""
    emb = torch.nn.functional.normalize(torch.randn(2, 16, 32), dim=-1)
    obj = torch.full((2, 16), 0.8)

    for nc in (20, 80, 1203):
        for tau in (8.0, 15.0, 20.0):
            zero_cos_logits = torch.zeros(2, 16, nc)
            unc = compute_loop_uncertainty(
                emb_first=emb,
                sim_first=zero_cos_logits,
                obj_first=obj,
                emb_last=emb,
                sim_last=zero_cos_logits,
                obj_last=obj,
                tau=tau,
            )
            torch.testing.assert_close(unc["E_1_norm"], torch.zeros(2, 16), atol=1e-5, rtol=0.0)
            torch.testing.assert_close(unc["E_K_norm"], torch.zeros(2, 16), atol=1e-5, rtol=0.0)
            torch.testing.assert_close(unc["delta_E"], torch.zeros(2, 16), atol=1e-5, rtol=0.0)
            # Known object with high cosine similarity must have strongly negative E_K_norm and lower S_unk_norm
            known_logits = torch.zeros(2, 16, nc)
            known_logits[..., 0] = 0.75 * tau
            unc_k = compute_loop_uncertainty(
                emb_first=emb,
                sim_first=known_logits,
                obj_first=obj,
                emb_last=emb,
                sim_last=known_logits,
                obj_last=obj,
                tau=tau,
            )
            assert float(unc_k["E_K_norm"].max()) < -0.03
            if tau >= 15.0:
                assert float(unc_k["E_K_norm"].max()) < -0.25
            assert float(unc_k["S_unk_norm"].max()) < float(unc["S_unk_norm"].min())


def test_safe_l_open_semantic_gate_and_hard_neg_focal() -> None:
    """Semantic safety gate blocks high-cos unannotated knowns from L_open while allowing low-cos unknowns."""
    torch.manual_seed(0)
    model = LoopDetectionModel("ultralytics/cfg/models/loop/yolo_master_loop_ov_s.yaml", nc=10, verbose=False)
    model.set_loop_steps(2)
    loss_fn = OpenLoopLoss(model, obj_neg_mode="bce", lambda_open=0.1, warmup_ratio=0.0, theta_obj=0.2)
    loss_fn.epoch_progress = 1.0
    loss_fn.unk_max_cos_thr = 0.25
    loss_fn.hard_neg_focal_gamma = 0.5

    imgs = torch.randn(1, 3, 128, 128)
    preds = model(imgs)
    batch = {
        "img": imgs,
        "batch_idx": torch.tensor([0.0]),
        "cls": torch.tensor([[1.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]),
    }

    # Force high obj everywhere and set cos_logits to high similarity (> 0.25) -> 0 pseudo-unknowns mined
    tau_val = float(preds["tau"].item())
    for step in preds["steps"]:
        step["obj"] = torch.full_like(step["obj"], 0.9)
        step["cos_logits"] = torch.full_like(step["cos_logits"], 0.6 * tau_val)
    total_hi, _ = loss_fn(preds, batch)
    assert torch.isfinite(total_hi)
    assert loss_fn.last_diagnostics["pseudo_unk_count"] == 0.0

    # Now set cos_logits to 0.0 (< 0.25) -> genuine novel foreground anchors should be mined safely
    for step in preds["steps"]:
        step["cos_logits"] = torch.zeros_like(step["cos_logits"])
    total_lo, _ = loss_fn(preds, batch)
    assert torch.isfinite(total_lo)
    assert loss_fn.last_diagnostics["pseudo_unk_count"] > 0.0


def test_ultra_v7_and_v8_768d_yaml_configs_parse_and_forward() -> None:
    """Verify Ultra-v7 (512-d + box shortcut) and Ultra-v8 (768-d + box shortcut) build and forward cleanly."""
    import os

    old_ckpt = os.environ.get("MOBILECLIP2_CKPT")
    os.environ["MOBILECLIP2_CKPT"] = "/nonexistent_skip_pretrained_for_unit_test.pt"
    try:
        m7 = LoopDetectionModel("ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v7_sota.yaml", nc=20, verbose=False)
        assert m7.model[-1].text_dim == 512
        assert m7.model[-1].use_box_shortcut is True
        assert m7.model[-1].alpha_geo is not None

        m8 = LoopDetectionModel(
            "ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v8_s4_768d.yaml", nc=20, verbose=False
        )
        assert m8.model[-1].text_dim == 768
        assert m8.model[-1].use_box_shortcut is True
        assert m8.model[-1].alpha_geo is not None
        assert m8.model[1].sem_fb_dim == 768

        m8.eval()
        with torch.no_grad():
            out = m8(torch.randn(1, 3, 128, 128))
        assert "E_K_norm" in out and "S_unk_norm" in out and "U_unk_norm" in out
        assert out["preds"].shape[:2] == (1, 24)
    finally:
        if old_ckpt is None:
            os.environ.pop("MOBILECLIP2_CKPT", None)
        else:
            os.environ["MOBILECLIP2_CKPT"] = old_ckpt
