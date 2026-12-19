"""Unit tests for VL-Loop v2 Geometry-Aware Object-Query Recurrent Referring Refiner."""

from __future__ import annotations

import torch

from ultralytics.nn.modules.vl_loop_v2 import (
    VLLoopV2Refiner,
    apply_delta_boxes,
    compute_pairwise_2d_geo_features,
    grid_sample_roi_pool,
)


def test_pairwise_2d_geo_features_sign_and_iou() -> None:
    """Verify signed left/right geometry features and self-IoU = 1.0."""
    boxes = torch.tensor(
        [
            [
                [10.0, 100.0, 110.0, 200.0],  # box 0 (left)
                [310.0, 100.0, 410.0, 200.0],  # box 1 (right)
            ]
        ]
    )
    geo = compute_pairwise_2d_geo_features(boxes, img_h=640.0, img_w=640.0)
    assert geo.shape == (1, 2, 2, 10)
    # Self IoU == 1.0, cross IoU == 0.0
    assert torch.isclose(geo[0, 0, 0, 7], torch.tensor(1.0), atol=1e-4)
    assert torch.isclose(geo[0, 0, 1, 7], torch.tensor(0.0), atol=1e-4)
    # box 1 is to the RIGHT of box 0 -> positive dx and horiz_diff
    assert float(geo[0, 0, 1, 0]) > 0.0
    assert float(geo[0, 0, 1, 9]) > 0.0
    assert float(geo[0, 1, 0, 0]) < 0.0


def test_grid_sample_roi_pool_and_delta_box_identity() -> None:
    """Verify differentiable RoI pooling shapes and zero-delta identity box preservation."""
    fm = torch.randn(2, 32, 40, 40, requires_grad=True)
    boxes = torch.tensor(
        [
            [[0.0, 0.0, 100.0, 100.0], [200.0, 200.0, 400.0, 400.0]],
            [[50.0, 50.0, 150.0, 150.0], [300.0, 100.0, 500.0, 300.0]],
        ]
    )
    pooled = grid_sample_roi_pool(fm, boxes, img_h=640.0, img_w=640.0, grid_size=3)
    assert pooled.shape == (2, 2, 32)
    pooled.sum().backward()
    assert fm.grad is not None and torch.isfinite(fm.grad).all()

    same = apply_delta_boxes(boxes, torch.zeros(2, 2, 4), img_h=640.0, img_w=640.0)
    torch.testing.assert_close(same, boxes, atol=1e-4, rtol=1e-4)


def test_vl_loop_v2_refiner_arbitrary_text_dim_and_gradients() -> None:
    """Refiner must work seamlessly across DeBERTa/CLIP/Qwen text_dim, start at zero-delta boxes, and pass grads."""
    torch.manual_seed(0)
    for text_dim in (768, 1024):
        refiner = VLLoopV2Refiner(feat_channels=64, text_dim=text_dim, hidden_dim=64, num_heads=4, num_steps=3)
        feats = [
            torch.randn(2, 64, 40, 40),
            torch.randn(2, 64, 20, 20),
            torch.randn(2, 64, 10, 10),
        ]
        boxes = torch.tensor(
            [
                [[20.0, 20.0, 120.0, 120.0], [200.0, 150.0, 360.0, 350.0], [400.0, 50.0, 550.0, 220.0]],
                [[10.0, 10.0, 90.0, 90.0], [180.0, 120.0, 310.0, 280.0], [420.0, 300.0, 580.0, 500.0]],
            ]
        )
        obj = torch.tensor([[0.9, 0.8, 0.7], [0.85, 0.75, 0.65]])
        text_tokens = torch.randn(2, 12, text_dim)
        text_mask = torch.zeros(2, 12, dtype=torch.bool)
        text_mask[0, :7] = True
        text_mask[1, :10] = True

        out = refiner(feats, boxes, obj, text_tokens, text_mask, img_h=640.0, img_w=640.0, num_steps=3)
        assert out["rec_logits"].shape == (2, 3)
        assert len(out["step_logits"]) == 3
        assert out["refined_boxes"].shape == (2, 3, 4)
        assert out["tok_region_logits"].shape == (2, 3, 12)
        assert out["exist_logit"].shape == (2,)
        # Zero-init Delta-Box guarantees exact identity initial boxes
        torch.testing.assert_close(out["refined_boxes"], boxes, atol=1e-4, rtol=1e-4)

        loss = out["rec_logits"].sum() + out["tok_region_logits"].sum() + out["exist_logit"].sum()
        loss.backward()
        assert torch.isfinite(loss)
        n_grads = sum(1 for p in refiner.parameters() if p.grad is not None)
        assert n_grads > 0


def test_compute_vl_loop_v2_loss_handles_pos_and_no_target() -> None:
    """Loss must stay finite and match proposal targets across mixed positive and no-target samples."""
    from scripts.train_loop_rec_v2 import compute_vl_loop_v2_loss

    torch.manual_seed(1)
    refiner = VLLoopV2Refiner(feat_channels=32, text_dim=64, hidden_dim=32, num_heads=4, num_steps=2)
    feats = [torch.randn(2, 32, 20, 20), torch.randn(2, 32, 10, 10), torch.randn(2, 32, 5, 5)]
    boxes = torch.tensor(
        [
            [[64.0, 64.0, 256.0, 256.0], [320.0, 320.0, 480.0, 480.0]],
            [[100.0, 100.0, 300.0, 300.0], [350.0, 100.0, 500.0, 250.0]],
        ]
    )
    obj = torch.tensor([[0.9, 0.7], [0.8, 0.6]])
    text_tokens = torch.randn(2, 8, 64)
    text_mask = torch.zeros(2, 8, dtype=torch.bool)
    text_mask[0, :5] = True
    text_mask[1, :6] = True

    out = refiner(feats, boxes, obj, text_tokens, text_mask, img_h=640.0, img_w=640.0, num_steps=2)
    # Sample 0 has 1 positive GT matching box 0; Sample 1 is a no-target negative expression
    loss, stats = compute_vl_loop_v2_loss(
        out,
        boxes,
        gt_batch_idx=torch.tensor([0.0]),
        gt_boxes_xywh_norm=torch.tensor([[0.25, 0.25, 0.30, 0.30]]),
        has_target=torch.tensor([1.0, 0.0]),
        text_mask=text_mask,
        img_h=640.0,
        img_w=640.0,
    )
    assert torch.isfinite(loss)
    assert stats["pos_q"] >= 1.0
    loss.backward()
    assert refiner.rec_head.weight.grad is not None
    assert refiner.delta_box_head[-1].weight.grad is not None

