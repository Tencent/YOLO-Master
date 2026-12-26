"""Unit tests for YOLO-Master-Loop M1 skeleton, budget, loss stability, and Step-Private BN fusion."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ultralytics.engine.exporter_loop import LoopDualEngineExporter
from ultralytics.nn.modules.head_open import TAU_MAX, TAU_MIN
from ultralytics.nn.modules.loop import SharedConvStepPrivateBN
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.metrics_open import compute_auroc_fpr95, compute_obj_health_stats, compute_owod_metrics

LOOP_CFG = "ultralytics/cfg/models/loop/yolo_master_loop_s.yaml"


def _make_dummy_batch(batch_size: int = 2, imgsz: int = 256, nc: int = 20) -> dict[str, torch.Tensor]:
    """Build a minimal Ultralytics-format detection batch."""
    return {
        "img": torch.randn(batch_size, 3, imgsz, imgsz),
        "batch_idx": torch.tensor([0, 0, 1], dtype=torch.float32),
        "cls": torch.tensor([[1.0], [5.0], [3.0]], dtype=torch.float32),
        "bboxes": torch.tensor(
            [
                [0.5, 0.5, 0.25, 0.25],
                [0.25, 0.75, 0.2, 0.2],
                [0.6, 0.4, 0.3, 0.35],
            ],
            dtype=torch.float32,
        ),
    }


def test_loop_model_build_and_param_budget():
    """Verify YOLO-Master-Loop-s builds cleanly from YAML and stays within s-scale param budget."""
    model = LoopDetectionModel(LOOP_CFG, nc=20, verbose=False)
    total_params = sum(p.numel() for p in model.parameters())
    assert 4_000_000 <= total_params <= 6_500_000, f"Unexpected s-scale param count: {total_params:,}"
    assert torch.allclose(model.stride, torch.tensor([8.0, 16.0, 32.0]))


@pytest.mark.parametrize("k_steps", [1, 2, 3])
def test_loop_forward_shapes_and_test_time_scaling(k_steps: int):
    """Verify train/eval forward shapes and zero-parameter uncertainty outputs for K=1, 2, 3."""
    model = LoopDetectionModel(LOOP_CFG, nc=20, verbose=False)
    model.set_loop_steps(k_steps)
    x = torch.randn(2, 3, 256, 256)

    # Expected total anchors for 256x256 with strides [8, 16, 32]: 32*32 + 16*16 + 8*8 = 1344
    expected_n = 32 * 32 + 16 * 16 + 8 * 8

    model.train()
    train_out = model(x)
    assert len(train_out["steps"]) == k_steps
    for step_pred in train_out["steps"]:
        assert step_pred["box_dist"].shape == (2, 64, expected_n)
        assert step_pred["emb"].shape == (2, expected_n, 128)
        assert step_pred["sim"].shape == (2, expected_n, 20)
        assert step_pred["obj"].shape == (2, expected_n)

    model.eval()
    with torch.no_grad():
        eval_out = model(x)
    assert eval_out["preds"].shape == (2, 24, expected_n)
    assert eval_out["U_unk"].shape == (2, expected_n)
    assert eval_out["U_fn"].shape == (2, expected_n)
    assert eval_out["frame_risk_score"].shape == (2,)
    assert torch.isfinite(eval_out["U_unk"]).all()
    assert torch.isfinite(eval_out["U_fn"]).all()


def test_loop_mode_b_text_prototype_swap():
    """Verify Mode B zero-shot prototype replacement changes nc dynamically at inference."""
    model = LoopDetectionModel(LOOP_CFG, nc=20, verbose=False)
    head = model.model[-1]
    new_protos = torch.randn(35, head.embed_dim)
    head.set_text_prototypes(new_protos)
    assert head.mode == "text"
    assert head.nc == 35

    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 256, 256))
    assert out["preds"].shape[1] == 4 + 35
    assert out["sim_last"].shape[-1] == 35


@pytest.mark.parametrize("obj_neg_mode", ["loop_geo", "ema_soft", "bce"])
def test_open_loop_loss_backward_and_tau_clamp(obj_neg_mode: str):
    """Verify OpenLoopLoss computes finite losses/gradients across all 3 obj_neg_modes and warmup phases."""
    model = LoopDetectionModel(LOOP_CFG, nc=20, verbose=False, obj_neg_mode=obj_neg_mode)
    model.train()
    head = model.model[-1]

    # Stress-test temperature clamping redline [1.0, 30.0]
    with torch.no_grad():
        head.logit_scale.fill_(100.0)
    assert float(head.tau.item()) == pytest.approx(TAU_MAX)
    with torch.no_grad():
        head.logit_scale.fill_(-100.0)
    assert float(head.tau.item()) == pytest.approx(TAU_MIN)
    with torch.no_grad():
        head.logit_scale.fill_(2.302585)  # tau ~= 10.0

    batch = _make_dummy_batch(batch_size=2, imgsz=256, nc=20)

    # Warmup phase (epoch_progress = 0.05 < 0.20): L_open must be 0
    model.criterion = model.init_criterion()
    model.set_epoch_progress(epoch=5, epochs=100)
    loss_warmup, items_warmup = model.loss(batch)
    assert items_warmup.shape == (6,)
    assert float(items_warmup[4].item()) == 0.0
    assert torch.isfinite(loss_warmup)

    # Post-warmup phase (epoch_progress = 0.50 >= 0.20): L_open active
    model.set_epoch_progress(epoch=50, epochs=100)
    model.zero_grad(set_to_none=True)
    loss, items = model.loss(batch)
    assert torch.isfinite(loss)
    assert torch.isfinite(items).all()
    loss.backward()

    grad_count = sum(1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert grad_count > 0


def test_step_private_bn_fusion_numerical_equivalence():
    """Verify SharedConvStepPrivateBN.fuse_for_step(t) matches unfused output per step without mutating shared W."""
    torch.manual_seed(42)
    layer = SharedConvStepPrivateBN(32, 48, k=3, max_steps=3, act=True)

    # Populate distinct running stats for step 0 and step 1
    layer.train()
    for _ in range(5):
        _ = layer(torch.randn(2, 32, 16, 16) * 1.0 + 0.5, step=0)
        _ = layer(torch.randn(2, 32, 16, 16) * 2.5 - 1.2, step=1)

    layer.eval()
    x = torch.randn(2, 32, 16, 16)
    with torch.no_grad():
        y0_ref = layer(x, step=0)
        y1_ref = layer(x, step=1)
        assert not torch.allclose(y0_ref, y1_ref, atol=1e-3)

        fused_0 = layer.fuse_for_step(0).eval()
        fused_1 = layer.fuse_for_step(1).eval()
        y0_fused = fused_0(x)
        y1_fused = fused_1(x)

    assert torch.max(torch.abs(y0_ref - y0_fused)).item() < 1e-4
    assert torch.max(torch.abs(y1_ref - y1_fused)).item() < 1e-4


def test_dual_engine_exporter_equivalence():
    """Verify fused Stage 1 + Stage 2 wrappers match unfused LoopDetectionModel(K=2) numerically."""
    model = LoopDetectionModel(LOOP_CFG, nc=20, verbose=False)
    exporter = LoopDualEngineExporter(model, imgsz=256)
    diffs = exporter.verify_equivalence(device="cpu", atol=1e-4)
    for k, v in diffs.items():
        assert v < 1e-4, f"Dual-engine diff {k}={v:.2e} exceeded 1e-4"


@pytest.mark.parametrize(
    ("cfg_path", "expected_steps"),
    [
        ("ultralytics/cfg/models/loop/yolo_master_loop_b1_k1.yaml", 1),
        ("ultralytics/cfg/models/loop/yolo_master_loop_b2_unshared.yaml", 2),
        ("ultralytics/cfg/models/loop/yolo_master_loop_b3_deeper.yaml", 1),
    ],
)
def test_iso_flops_baseline_yamls_forward(cfg_path: str, expected_steps: int):
    """Verify B1 (K=1), B2 (Unshared), and B3 (Deeper-Prelude) baseline YAMLs build and forward cleanly."""
    model = LoopDetectionModel(cfg_path, nc=20, verbose=False)
    x = torch.randn(1, 3, 256, 256)
    model.train()
    train_out = model(x)
    assert len(train_out["steps"]) == expected_steps
    model.eval()
    with torch.no_grad():
        eval_out = model(x)
    assert eval_out["preds"].shape == (1, 24, 1344)
    assert torch.isfinite(eval_out["U_unk"]).all()


def test_metrics_open_sanity():
    """Verify AUROC/FPR95, OWOD metrics, and Agnostic Obj health stats."""
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([1, 1, 0, 0])
    res = compute_auroc_fpr95(scores, labels)
    assert res["auroc"] == pytest.approx(1.0)
    assert res["fpr95"] == pytest.approx(0.0)

    preds = [
        {"known_boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30]]), "unknown_boxes": np.array([[50, 50, 60, 60]])}
    ]
    gts = [{"known_boxes": np.array([[0, 0, 10, 10]]), "unknown_boxes": np.array([[20, 20, 30, 30], [50, 50, 60, 60]])}]
    owod = compute_owod_metrics(preds, gts, iou_thresh=0.5)
    assert owod["u_recall"] == pytest.approx(0.5)
    assert owod["a_ose"] == pytest.approx(1.0)
    assert owod["wi"] > 0.0

    health = compute_obj_health_stats(
        obj_scores=np.array([0.8, 0.5, 0.02]),
        known_mask=np.array([True, False, False]),
        unknown_mask=np.array([False, True, False]),
        bg_mask=np.array([False, False, True]),
    )
    assert health["known_obj_mean"] == pytest.approx(0.8)
    assert health["unknown_obj_mean"] == pytest.approx(0.5)
    assert health["bg_obj_mean"] == pytest.approx(0.02)


def test_mode_b_open_vocab_clip_prototypes_and_swap():
    """Verify Mode B (text_dim=512) trains with frozen CLIP prototypes and swaps to COCO/LVIS zero-shot."""
    model = LoopDetectionModel("ultralytics/cfg/models/loop/yolo_master_loop_ov_s.yaml", nc=365, verbose=False)
    head = model.model[-1]
    assert head.mode == "text"
    assert head.text_dim == 512
    assert head.text_proj is not None

    # Load 365-class Objects365 text prototypes and verify train + backward pass
    o365_proto = torch.randn(365, 512)
    head.set_text_prototypes(o365_proto)
    x = torch.randn(1, 3, 256, 256)
    model.train()
    preds = model(x)
    assert preds["steps"][-1]["sim"].shape == (1, 1344, 365)

    criterion = model.init_criterion()
    criterion.set_epoch_progress(5, 10)  # Past warmup
    batch = {
        "batch_idx": torch.tensor([0.0]),
        "cls": torch.tensor([[42.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]),
    }
    loss, items = criterion(preds, batch)
    assert torch.isfinite(loss)
    assert items[5].item() == pytest.approx(0.0)  # L_proto disabled in Mode B
    loss.backward()

    # Zero-shot prototype swap: 365 -> 80 (COCO) and 365 -> 1203 (LVIS)
    model.eval()
    with torch.no_grad():
        head.set_text_prototypes(torch.randn(80, 512))
        out_coco = model(x)
        assert out_coco["sim_last"].shape == (1, 1344, 80)
        assert out_coco["preds"].shape == (1, 84, 1344)

        head.set_text_prototypes(torch.randn(1203, 512))
        out_lvis = model(x)
        assert out_lvis["sim_last"].shape == (1, 1344, 1203)
        assert out_lvis["preds"].shape == (1, 1207, 1344)
        assert torch.isfinite(out_lvis["U_unk"]).all()


def test_v2_closed_loop_feedback_and_reprta_folding():
    """Verify V2 Closed-Loop Predictive-Coding Feedback + Zero-Cost RepRTA gradient flow & fusion."""
    model = LoopDetectionModel("ultralytics/cfg/models/loop/yolo_master_loop_ov_m_v2.yaml", nc=80, verbose=False)
    loop_block = model.get_loop_block()
    head = model.model[-1]
    assert loop_block is not None and loop_block.use_feedback and loop_block.fb_convs is not None
    assert head.use_reprta and head.text_adapter is not None

    head.set_text_prototypes(torch.randn(80, 512))
    x = torch.randn(1, 3, 256, 256)
    model.train()
    preds = model(x)
    assert len(preds["steps"]) == 2
    criterion = model.init_criterion()
    batch = {
        "batch_idx": torch.tensor([0.0]),
        "cls": torch.tensor([[7.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]]),
    }
    loss, _ = criterion(preds, batch)
    assert torch.isfinite(loss)
    loss.backward()

    # Verify gradients reach BOTH closed-loop feedback convs AND RepRTA text adapter
    assert any(c.weight.grad is not None and c.weight.grad.abs().sum() > 0 for c in loop_block.fb_convs)
    assert head.text_adapter[-1].weight.grad is not None and head.text_adapter[-1].weight.grad.abs().sum() > 0

    # Perturb RepRTA weights and verify fuse_text_adapter() is numerically identical with 0 extra params
    with torch.no_grad():
        head.text_adapter[-1].weight.fill_(0.02)
    model.eval()
    with torch.no_grad():
        out_before = model(x)["preds"].clone()
        head.fuse_text_adapter()
        assert head.text_adapter is None
        out_after = model(x)["preds"]
    assert (out_before - out_after).abs().max().item() < 1e-5


def test_mobileclip2_fastvit_v2_backbone_and_feedback():
    """Verify MobileCLIP2-S0 (fastvit_mci0) Prelude backbone + V2 Closed-Loop Feedback."""
    pytest.importorskip("timm")
    model = LoopDetectionModel("ultralytics/cfg/models/loop/yolo_master_loop_fastvit_v2.yaml", nc=80, verbose=False)
    head = model.model[-1]
    head.set_text_prototypes(torch.randn(80, 512))
    x = torch.randn(1, 3, 256, 256)
    model.train()
    preds = model(x)
    assert len(preds["steps"]) == 2
    criterion = model.init_criterion()
    batch = {
        "batch_idx": torch.tensor([0.0]),
        "cls": torch.tensor([[3.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]),
    }
    loss, _ = criterion(preds, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.model[0].parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.model[1].fb_convs.parameters())

    model.eval()
    with torch.no_grad():
        out = model(x)
        assert out["preds"].shape == (1, 84, 1344)
        assert torch.isfinite(out["U_unk"]).all()


def test_dynamic_batch_vocabulary_and_stal():
    """Verify Dynamic Batch Vocabulary (nc=5000 -> M=64) + STAL small-target boost + RepRTA backward."""
    model = LoopDetectionModel("ultralytics/cfg/models/loop/yolo_master_loop_ov_m_v2.yaml", nc=5000, verbose=False)
    head = model.model[-1]
    head.set_text_prototypes(torch.randn(5000, 512))
    criterion = model.init_criterion()
    criterion.stal_small_boost = 1.0

    # Batch with 1 tiny GT box (<32x32 px) and 1 medium GT box using high class IDs
    active_ids = torch.tensor(sorted({42, 4999} | set(range(100, 162))), dtype=torch.long)
    head.set_active_classes(active_ids)

    x = torch.randn(1, 3, 256, 256)
    model.train()
    preds = model(x)
    assert preds["steps"][-1]["sim"].shape[-1] == len(active_ids)

    batch = {
        "batch_idx": torch.tensor([0.0, 0.0]),
        "cls": torch.tensor([[42.0], [4999.0]]),
        "bboxes": torch.tensor([[0.25, 0.25, 0.06, 0.06], [0.7, 0.7, 0.3, 0.3]]),
        "active_class_ids": active_ids,
    }
    loss, _ = criterion(preds, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert head.text_adapter[-1].weight.grad is not None and head.text_adapter[-1].weight.grad.abs().sum() > 0

    # Clear active classes and verify full-vocab eval works cleanly
    head.set_active_classes(None)
    model.eval()
    with torch.no_grad():
        out = model(x)
        assert out["sim_last"].shape[-1] == 5000


def test_v3_semfb_hypothesis_residual_and_cssd():
    """Verify V3-SemFB Top-4 predictive-coding semantic residual feedback + CS-SD cross-step distillation."""
    pytest.importorskip("timm")
    model = LoopDetectionModel(
        "ultralytics/cfg/models/loop/yolo_master_loop_fastvit_v3_semfb.yaml", nc=80, verbose=False
    )
    loop_block = model.get_loop_block()
    head = model.model[-1]
    assert loop_block is not None and loop_block.fb_sem_convs is not None
    head.set_text_prototypes(torch.randn(80, 512))

    criterion = model.init_criterion()
    criterion.lambda_distill = 0.2
    x = torch.randn(1, 3, 256, 256)
    model.train()
    preds = model(x)
    batch = {
        "batch_idx": torch.tensor([0.0]),
        "cls": torch.tensor([[5.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.25, 0.25]]),
    }
    loss, _ = criterion(preds, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(b[-1].weight.grad is not None and b[-1].weight.grad.abs().sum() > 0 for b in loop_block.fb_sem_convs)

    model.eval()
    with torch.no_grad():
        out = model(x)
        assert out["preds"].shape == (1, 84, 1344)


def test_scheme5_zero_retrain_visual_and_hybrid_prompting():
    """Verify Scheme 5 foreground-Gaussian pooling, background whitening, 2-scalar calibration & folded Hybrid Prompt."""
    from ultralytics.utils.visual_prompt_loop import (
        build_effective_prompt_bank,
        calibrate_visual_prompt_scalars,
        extract_visual_prototypes_from_pyramid,
        slerp_hypersphere,
    )

    torch.manual_seed(7)
    model = LoopDetectionModel("ultralytics/cfg/models/loop/yolo_master_loop_ov_s.yaml", nc=32, verbose=False).eval()
    head = model.model[-1]
    w_text = torch.nn.functional.normalize(torch.randn(32, 512), dim=-1)
    head.set_text_prototypes(w_text)

    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        out = model(x)
    emb_match = out["emb_match_last"]
    obj_last = out["obj_last"]
    assert emb_match.shape == (2, 1344, 512)

    ref_boxes = [
        torch.tensor([[16.0, 16.0, 40.0, 40.0], [48.0, 48.0, 160.0, 160.0]]),
        torch.tensor([[20.0, 20.0, 220.0, 220.0]]),
    ]
    protos_fg, confs_fg = extract_visual_prototypes_from_pyramid(
        emb_match=emb_match,
        obj_probs=obj_last,
        pyramid_hw=[(32, 32), (16, 16), (8, 8)],
        strides=[8.0, 16.0, 32.0],
        ref_boxes_per_img=ref_boxes,
        lambda_bg=0.5,
        use_fg_prior=True,
    )
    assert protos_fg[0].shape == (2, 512)
    assert protos_fg[1].shape == (1, 512)
    assert torch.allclose(protos_fg[0].norm(dim=-1), torch.ones(2), atol=1e-5)
    assert (confs_fg[0] > 0).all()

    w_vis = torch.nn.functional.normalize(torch.randn(32, 512) + 0.6, dim=-1)
    valid_mask = torch.ones(32, dtype=torch.bool)
    valid_mask[-2:] = False

    # Verify SLERP boundaries and valid_vis_mask fallback
    assert torch.allclose(slerp_hypersphere(w_text, w_vis, alpha_vis=0.0, valid_vis_mask=valid_mask), w_text, atol=1e-5)
    s_half = slerp_hypersphere(w_text, w_vis, alpha_vis=0.5, valid_vis_mask=valid_mask)
    assert torch.allclose(s_half.norm(dim=-1), torch.ones(32), atol=1e-5)
    assert torch.allclose(s_half[-2:], w_text[-2:], atol=1e-5)

    cal = calibrate_visual_prompt_scalars(
        v_samples=emb_match.reshape(-1, 512),
        obj_samples=obj_last.reshape(-1),
        w_text=w_text,
        w_vis=w_vis,
        tau_text=float(head.tau.item()),
        b_text=float(head.cls_bias.item()),
        valid_vis_mask=valid_mask,
        pos_vis_cosines=torch.full((16,), 0.78),
        neg_vis_cosines=torch.full((64,), 0.42),
        mode="platt",
    )
    assert 1.0 <= cal["tau_vis"] <= 40.0
    assert np.isfinite(cal["b_vis"])

    # Verify offline-folded Hybrid Prompt GEMM matches explicit two-branch calibrated logit blend to < 1e-5
    t_txt = float(head.tau.item())
    b_txt = float(head.cls_bias.item())
    alpha = 0.45
    w_eff, b_eff, eff_tau = build_effective_prompt_bank(
        w_text=w_text,
        w_vis=w_vis,
        tau_text=t_txt,
        b_text=b_txt,
        tau_vis=cal["tau_vis"],
        b_vis=cal["b_vis"],
        prompt_mode="hybrid",
        fusion_mode="calibrated_logit",
        alpha_vis=alpha,
        valid_vis_mask=valid_mask,
    )
    head.set_calibrated_prototypes(w_eff, b_eff, eff_tau=eff_tau)
    with torch.no_grad():
        hyb_out = model(x)
        z_txt = torch.matmul(emb_match.float(), w_text.t()) * t_txt + b_txt
        z_vis = torch.matmul(emb_match.float(), w_vis.t()) * cal["tau_vis"] + cal["b_vis"]
        z_ref = torch.where(valid_mask.view(1, 1, -1), (1.0 - alpha) * z_txt + alpha * z_vis, z_txt)
    assert (hyb_out["sim_last"].float() - z_ref).abs().max().item() < 1e-4


def test_scheme1_low_rank_v3_semfb_algebraic_equivalence_and_ood_gate():
    """Verify OV-M 50e zero-init warm-start identity, 64-D algebraic equivalence M(r)==A(Br), and OOD gating."""
    torch.manual_seed(11)
    base_m = LoopDetectionModel("ultralytics/cfg/models/loop/yolo_master_loop_ov_m.yaml", nc=64, verbose=False).eval()
    v3_m = LoopDetectionModel(
        "ultralytics/cfg/models/loop/yolo_master_loop_ov_m_v3_semfb.yaml", nc=64, verbose=False
    ).eval()

    protos = torch.nn.functional.normalize(torch.randn(64, 512), dim=-1)
    base_m.model[-1].set_text_prototypes(protos)
    v3_m.model[-1].set_text_prototypes(protos)

    # 1. Load OV-M V1 weights into OV-M V3-SemFB: epoch-0 predictions must be 100% identical (< 1e-6)
    base_sd = base_m.state_dict()
    cur_sd = v3_m.state_dict()
    matched = {k: v for k, v in base_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
    v3_m.load_state_dict(matched, strict=False)
    v3_m.model[-1].set_text_prototypes(protos)

    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        y_base = base_m(x)["preds"]
        y_v3_init = v3_m(x)["preds"]
    assert (y_base - y_v3_init).abs().max().item() < 1e-6

    # 2. Verify exact 64-D algebraic equivalence: B(alpha_par * V - W_hat_512) == alpha_par * (BV) - sum p_c (B w_c)
    lb = v3_m.get_loop_block()
    head = v3_m.model[-1]
    assert lb is not None and lb.fb_sem_proj is not None and lb.fb_sem_convs is not None
    with torch.no_grad():
        h1 = [torch.randn(1, 256, 32, 32), torch.randn(1, 256, 16, 16), torch.randn(1, 256, 8, 8)]
        sem_obj = head.forward_sem_obj(h1)
        maps_folded = lb.build_sem_feedback_maps(
            sem_obj=sem_obj,
            feats=h1,
            protos=head.get_normalized_prototypes(),
            tau=head.tau,
            text_proj=head.text_proj,
            top_k=4,
        )
        # Reconstruct full 512-D tangent residual explicitly and project with B
        v_512 = sem_obj["emb_match"].float()
        w_512 = head.get_normalized_prototypes().float()
        cos_l = sem_obj["cos_logits"].float()
        top_v, top_i = torch.topk(cos_l, k=4, dim=-1)
        top_p = torch.softmax(top_v, dim=-1)
        w_hat_512 = (top_p.unsqueeze(-1) * w_512[top_i]).sum(dim=-2)
        dot_vw = (v_512 * w_hat_512).sum(dim=-1, keepdim=True)
        r_tan_512 = dot_vw * v_512 - w_hat_512

        # Verify tangent orthogonality <V_i, r_perp_i> == 0 on S^511
        assert (v_512 * r_tan_512).sum(dim=-1).abs().max().item() < 1e-5

        e_cal = -torch.logsumexp(cos_l, dim=-1) / head.tau.float() + np.log(64.0 / 160.0) / float(head.tau.item())
        gate = (sem_obj["obj"].float() * torch.sigmoid(lb.sem_fb_beta * (lb.sem_fb_m_out - e_cal))).unsqueeze(-1)
        ref_64 = gate * lb.fb_sem_proj(r_tan_512)
        got_64 = torch.cat([m[:, : lb.sem_fb_rank].flatten(2) for m in maps_folded], dim=2).transpose(1, 2)
    assert (ref_64 - got_64).abs().max().item() < 1e-5

    # 3. Verify gradient flow reaches BOTH fb_sem_convs (A_l) AND fb_sem_proj (B) once A_l is non-zero
    v3_m.train()
    with torch.no_grad():
        for b in lb.fb_sem_convs:
            b[-1].weight.normal_(0.0, 0.02)
    crit = v3_m.init_criterion()
    preds = v3_m(x)
    loss, _ = crit(
        preds,
        {
            "batch_idx": torch.tensor([0.0]),
            "cls": torch.tensor([[3.0]]),
            "bboxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]]),
        },
    )
    loss.backward()
    assert lb.fb_sem_proj.weight.grad is not None and lb.fb_sem_proj.weight.grad.abs().sum().item() > 0.0
    assert head.alpha_geo is not None and any(a.grad is not None for a in head.alpha_geo)


def test_scheme3_safe_cssd_logit_kl_and_two_stage_missing_label_protection():
    """Verify dynamics-safe Top-M Logit KL CS-SD, Stage-1 cls negative exemption, and Stage-2 pseudo-positives."""
    torch.manual_seed(19)
    model = LoopDetectionModel("ultralytics/cfg/models/loop/yolo_master_loop_ov_s.yaml", nc=40, verbose=False)
    model.model[-1].set_text_prototypes(torch.randn(40, 512))
    x = torch.randn(1, 3, 256, 256)
    model.train()
    preds = model(x)

    # Inject synthetic high-confidence slow-thinking EMA teacher signal on unmatched anchor 100
    n_anc = preds["steps"][-1]["sim"].shape[1]
    ema_obj = torch.full((1, n_anc), 0.02)
    ema_obj[0, 100] = 0.88
    ema_sim = torch.full((1, n_anc, 40), -5.0)
    ema_sim[0, 100, 12] = 4.0  # sigmoid(4.0) ~= 0.982 > dynamic class quantile threshold
    ema_k3 = {
        "obj": ema_obj,
        "sim": ema_sim,
        "drift": torch.full((1, n_anc), 0.05),
        "delta_E": torch.full((1, n_anc), 0.20),
        "box_iou_1_k": torch.full((1, n_anc), 0.92),
    }

    batch = {
        "batch_idx": torch.tensor([0.0]),
        "cls": torch.tensor([[2.0]]),
        "bboxes": torch.tensor([[0.8, 0.8, 0.15, 0.15]]),
        "ema_k3": ema_k3,
    }

    crit = model.init_criterion()
    crit.lambda_distill = 0.25
    crit.distill_mode = "logit_kl"
    crit.distill_temp = 2.0
    crit.cls_neg_exempt = True
    crit.pseudo_pos_enabled = True

    # Early epoch (0.40 < 0.80): Stage-1 exemption active, Stage-2 promotion gated off
    crit.set_epoch_progress(4, 10)
    loss_early, _ = crit(preds, batch)
    assert torch.isfinite(loss_early)
    assert crit.last_diagnostics["cls_exempt_count"] >= 1.0
    assert crit.last_diagnostics["pseudo_pos_count"] == 0.0

    # Final 20% epoch (0.85 >= 0.80): Stage-2 dynamic-quantile promotion activates cleanly
    crit.set_epoch_progress(9, 10)
    loss_late, _ = crit(preds, batch)
    assert torch.isfinite(loss_late)
    assert crit.last_diagnostics["pseudo_pos_count"] >= 1.0
    loss_late.backward()


def test_scheme2_tile_sparse_stage2_and_v3_dual_engine_export(tmp_path):
    """Verify V3-SemFB dual-engine equivalence AND static Tile-SparseLoop full-tile equivalence + ONNX export."""
    torch.manual_seed(23)
    model = LoopDetectionModel(
        "ultralytics/cfg/models/loop/yolo_master_loop_ov_m_v3_semfb.yaml", nc=32, verbose=False
    ).eval()
    lb = model.get_loop_block()
    head = model.model[-1]
    head.set_text_prototypes(torch.randn(32, 512))
    assert lb is not None and lb.fb_convs is not None and lb.fb_sem_convs is not None and head.alpha_geo is not None

    # Activate non-zero V2 feedback, V3-SemFB 64-D readout, RepRTA, and Anchor-Shortcut weights
    with torch.no_grad():
        for c in lb.fb_convs:
            c.weight.normal_(0.0, 0.05)
        for b in lb.fb_sem_convs:
            b[-1].weight.normal_(0.0, 0.05)
        for a in head.alpha_geo:
            a.fill_(0.15)
        if head.text_adapter is not None:
            head.text_adapter[-1].weight.normal_(0.0, 0.02)

    exporter = LoopDualEngineExporter(model, imgsz=256)
    diffs = exporter.verify_equivalence(device="cpu", atol=2e-4)
    assert diffs["preds_max_diff"] < 2e-4, f"V3-SemFB dual-engine preds diff={diffs['preds_max_diff']:.2e}"
    assert diffs["u_unk_max_diff"] < 1e-5
    assert diffs["u_fn_max_diff"] < 1e-5
    assert diffs["risk_max_diff"] < 1e-5

    # Full-tile (k_tiles = 16/16 at 256x256, coda_halo=2) Tile-SparseLoop must match dense Stage 2 to < 1e-4
    s1, _, s2_dense = exporter.build_wrappers()
    s2_full_tile = exporter.build_tile_sparse_stage2(tile_size=8, k_tiles=16, coda_halo=2)
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        s1_out = s1(x)
        out_dense = s2_dense(*s1_out[:9])
        out_tile_full = s2_full_tile(*s1_out[:9])
    assert (out_dense[0][:, :4] - out_tile_full[0][:, :4]).abs().max().item() < 2e-4
    assert (out_dense[0][:, 4:] - out_tile_full[0][:, 4:]).abs().max().item() < 1e-6

    # 25% sparse tiles (k_tiles = 4/16 at 256x256 -> static [B*4, C, 10, 10]) forward & ONNX export
    s2_sparse = exporter.build_tile_sparse_stage2(tile_size=8, k_tiles=4, coda_halo=1)
    with torch.no_grad():
        out_sparse = s2_sparse(*s1_out[:9])
    assert out_sparse[0].shape == out_dense[0].shape
    assert torch.isfinite(out_sparse[0]).all()
    assert torch.isfinite(out_sparse[5]).all()

    import importlib.util

    if importlib.util.find_spec("onnx") is not None:
        onnx_paths = exporter.export_tile_sparse_onnx(tmp_path, tile_size=8, k_tiles=4, coda_halo=1)
        assert onnx_paths["stage2_tile_sparse"].exists()
        assert onnx_paths["stage2_tile_sparse"].stat().st_size > 0


def test_eval_loop_visual_prompt_pipeline_end_to_end(tmp_path):
    """Verify extract_visual_prototypes & evaluate_prompt_mode in scripts/eval_loop_visual_prompt.py."""
    import json

    import cv2
    from torch.utils.data import DataLoader

    from scripts.eval_loop_visual_prompt import (
        _collate,
        _ImageListDataset,
        evaluate_prompt_mode,
        extract_visual_prototypes,
    )

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for iid in (1, 2):
        dummy = np.full((120, 160, 3), 128, dtype=np.uint8)
        cv2.rectangle(dummy, (30, 25), (100, 95), (20, 220, 40), -1)
        cv2.imwrite(str(img_dir / f"{iid:012d}.jpg"), dummy)

    ref_json = tmp_path / "lvis_mini_train.json"
    ref_payload = {
        "images": [
            {"id": 1, "file_name": "000000000001.jpg", "width": 160, "height": 120, "neg_category_ids": [20, 30]},
            {"id": 2, "file_name": "000000000002.jpg", "width": 160, "height": 120, "neg_category_ids": [10, 30]},
        ],
        "categories": [
            {"id": 10, "name": "cat_a", "frequency": "r"},
            {"id": 20, "name": "cat_b", "frequency": "f"},
            {"id": 30, "name": "cat_unseen", "frequency": "r"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 10, "bbox": [30, 25, 70, 70], "iscrowd": 0},
            {"id": 2, "image_id": 2, "category_id": 20, "bbox": [25, 20, 80, 75], "iscrowd": 0},
        ],
    }
    ref_json.write_text(json.dumps(ref_payload), encoding="utf-8")

    model = LoopDetectionModel("ultralytics/cfg/models/loop/yolo_master_loop_ov_s.yaml", nc=3, verbose=False).eval()
    t_protos = torch.nn.functional.normalize(torch.randn(3, 512), dim=-1)
    model.model[-1].set_text_prototypes(t_protos)
    vis_protos, valid_mask = extract_visual_prototypes(
        model=model,
        support_json=ref_json,
        img_dir=img_dir,
        cat_ids=[10, 20, 30],
        shots_per_cat=2,
        lambda_bg=0.3,
        imgsz=256,
        batch_size=2,
        workers=0,
        device=torch.device("cpu"),
    )
    assert vis_protos.shape == (3, 512)
    assert valid_mask.tolist() == [True, True, False]
    assert torch.allclose(vis_protos[:2].norm(dim=-1), torch.ones(2), atol=1e-5)

    val_ds = _ImageListDataset(ref_payload["images"], img_dir, imgsz=256)
    val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0, collate_fn=_collate)
    for f_mode in ("calibrated_logit", "slerp"):
        res_hyb = evaluate_prompt_mode(
            model=model,
            loader=val_loader,
            text_protos=t_protos,
            vis_protos=vis_protos,
            vis_valid=valid_mask,
            cat_ids=[10, 20, 30],
            ann_data=ref_payload,
            mode="hybrid",
            tau_vis=10.0,
            bias_vis=-5.5,
            alpha_hybrid=0.75,
            conf_thresh=0.001,
            iou_thresh=0.65,
            max_det=100,
            device=torch.device("cpu"),
            fusion_mode=f_mode,
        )
        assert "AP" in res_hyb and np.isfinite(res_hyb["AP"])
