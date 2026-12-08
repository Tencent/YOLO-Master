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

    preds = [{"known_boxes": np.array([[0, 0, 10, 10], [20, 20, 30, 30]]), "unknown_boxes": np.array([[50, 50, 60, 60]])}]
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
    model = LoopDetectionModel("ultralytics/cfg/models/loop/yolo_master_loop_fastvit_v3_semfb.yaml", nc=80, verbose=False)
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
