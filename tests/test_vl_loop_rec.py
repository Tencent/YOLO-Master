"""Unit tests for Mode C (VL-Loop Recurrent-REC) modules, loss, metrics, and REC data pipeline."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from prepare_rec_datasets import (
    clean_expression,
    parse_locateanything_rec_jsonl,
    sanitize_boxes_1000,
)
from train_loop_rec import (
    _letterbox_image_and_boxes,
    _swap_left_right_phrase,
    inject_hard_negative_expressions,
)

from ultralytics.nn.modules.vl_loop import (
    CLIPTokenTextEncoder,
    Sinusoidal2DCoordEncoder,
    VLLoopAdapter,
)
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.loss_rec import (
    RecurrentRECLoss,
    compute_rec_metrics,
    decode_rec_predictions,
)

LOOP_S_CFG = str(REPO_ROOT / "ultralytics/cfg/models/loop/yolo_master_loop_s.yaml")


def test_mode_ab_bit_exact_unchanged_after_attach_vl_loop() -> None:
    """Attaching Mode C vl_loop must cause zero numerical or structural change to Mode A/B forward."""
    torch.manual_seed(42)
    model = LoopDetectionModel(LOOP_S_CFG, nc=8, verbose=False)
    model.set_loop_steps(2)
    model.eval()

    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        out_before = model(x)

    model.attach_vl_loop(text_dim=64, num_heads=4, rec_dim=64)
    model.eval()
    with torch.no_grad():
        out_after = model(x)

    assert torch.equal(out_before["preds"], out_after["preds"])
    assert torch.equal(out_before["dbox"], out_after["dbox"])
    assert torch.equal(out_before["U_unk"], out_after["U_unk"])


def test_zero_init_identity_and_frozen_ovd_isolation() -> None:
    """Verify freeze_ovd_base_for_rec isolates Mode C params and VLLoopAdapter starts at exact visual identity."""
    torch.manual_seed(7)
    model = LoopDetectionModel(LOOP_S_CFG, nc=8, verbose=False)
    model.attach_vl_loop(text_dim=64, num_heads=4, rec_dim=64)
    n_train, n_frozen = model.freeze_ovd_base_for_rec(unfreeze_box_head=False)

    assert n_train > 0 and n_frozen > 0
    assert all(not p.requires_grad for p in model.model.parameters())
    assert all(p.requires_grad for p in model.vl_loop.parameters())
    assert not model.model.training
    assert model.vl_loop.training

    # VLLoopAdapter zero-init gates must preserve visual pyramid identically at step 0
    c = model.get_loop_block().channels
    adapter = VLLoopAdapter(channels=c, text_dim=64, num_heads=4)
    feats = [torch.randn(2, c, 16, 16), torch.randn(2, c, 8, 8), torch.randn(2, c, 4, 4)]
    toks = torch.randn(2, 6, 64)
    mask = torch.tensor([[True, True, True, False, False, False], [True, True, True, True, True, False]])
    t_mem, _, mask = adapter.encode_text_memory(toks, mask)
    fused, _, _ = adapter.step_fuse(feats, t_mem, mask, step=0)
    for f_in, f_out in zip(feats, fused):
        assert torch.allclose(f_in, f_out, atol=1e-6)


def test_vl_loop_2d_coord_sensitivity_and_padding_invariance() -> None:
    """Verify 2D coordinate encoding distinguishes spatial positions and masked pad tokens have zero effect."""
    torch.manual_seed(11)
    coord = Sinusoidal2DCoordEncoder(channels=64)
    dummy = torch.zeros(1, 64, 8, 8)
    pos = coord(dummy)
    assert pos.shape == (1, 64, 8, 8)
    # Left vs right and top vs bottom must differ significantly
    assert not torch.allclose(pos[:, :, 4, 0], pos[:, :, 4, 7], atol=1e-3)
    assert not torch.allclose(pos[:, :, 0, 4], pos[:, :, 7, 4], atol=1e-3)

    # Padding tokens filled with huge junk values must NOT affect outputs
    adapter = VLLoopAdapter(channels=64, text_dim=32, num_heads=4)
    # Give non-zero gates so attention actually contributes
    with torch.no_grad():
        adapter.vl_p5.gate_v.fill_(0.5)
        adapter.vl_p5.gate_t.fill_(0.5)
        adapter.vl_p4.gate_v.fill_(0.5)
        adapter.vl_p4.gate_t.fill_(0.5)

    mask = torch.tensor([[True, True, True, False, False], [True, True, False, False, False]])
    toks_a = torch.randn(2, 5, 32)
    toks_b = toks_a.clone()
    toks_b[~mask] = 9999.0  # Extreme garbage in padded positions

    t_mem_a, t_glob_a, _ = adapter.encode_text_memory(toks_a, mask)
    t_mem_b, t_glob_b, _ = adapter.encode_text_memory(toks_b, mask)
    assert torch.allclose(t_mem_a, t_mem_b, atol=1e-5)
    assert torch.allclose(t_glob_a, t_glob_b, atol=1e-5)

    feats = [torch.randn(2, 64, 16, 16), torch.randn(2, 64, 8, 8), torch.randn(2, 64, 4, 4)]
    out_a, tm_a, tg_a = adapter.step_fuse(feats, t_mem_a, mask, step=0)
    out_b, tm_b, tg_b = adapter.step_fuse(feats, t_mem_b, mask, step=0)
    for fa, fb in zip(out_a, out_b):
        assert torch.allclose(fa, fb, atol=1e-5)
    assert torch.allclose(tm_a, tm_b, atol=1e-5)
    assert torch.allclose(tg_a, tg_b, atol=1e-5)

    # All-False degenerate mask must remain finite (no NaN)
    zero_mask = torch.zeros(2, 5, dtype=torch.bool)
    tm_z, _tg_z, _ = adapter.encode_text_memory(toks_a, zero_mask)
    out_z, tm_z2, tg_z2 = adapter.step_fuse(feats, tm_z, zero_mask, step=0)
    assert torch.isfinite(tm_z2).all() and torch.isfinite(tg_z2).all()
    assert all(torch.isfinite(f).all() for f in out_z)


def test_forward_rec_multistep_gradients_and_eval_decode() -> None:
    """Test Mode C K=2/K=3 forward, mixed 1/2/0-target RecurrentRECLoss backward, and eval decoding."""
    torch.manual_seed(123)
    model = LoopDetectionModel(LOOP_S_CFG, nc=8, verbose=False)
    model.set_loop_steps(2)
    model.attach_vl_loop(text_dim=64, num_heads=4, rec_dim=64)
    model.freeze_ovd_base_for_rec(unfreeze_box_head=False)

    # Slightly nudge gates off zero so gradients flow cleanly through both V<-T and T<-V on step 1
    with torch.no_grad():
        for blk in (model.vl_loop.adapter.vl_p5, model.vl_loop.adapter.vl_p4):
            blk.gate_v.fill_(0.1)
            blk.gate_v_ffn.fill_(0.1)
            blk.gate_t.fill_(0.1)

    bs = 3
    imgs = torch.randn(bs, 3, 128, 128)
    toks = torch.randn(bs, 7, 64)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False, False],
            [True, True, True, True, True, True, False],
            [True, True, True, False, False, False, False],
        ]
    )
    pooled = torch.randn(bs, 64)

    # Mixed batch: sample 0 has 1 target, sample 1 has 2 targets (multi-target), sample 2 has 0 targets (G-RefCOCO neg)
    batch = {
        "batch_idx": torch.tensor([0.0, 1.0, 1.0]),
        "bboxes": torch.tensor(
            [
                [0.5, 0.5, 0.3, 0.3],
                [0.25, 0.3, 0.2, 0.25],
                [0.75, 0.7, 0.2, 0.25],
            ],
            dtype=torch.float32,
        ),
        "has_target": torch.tensor([1.0, 1.0, 0.0]),
    }

    preds = model.forward_rec(imgs, toks, text_mask=mask, text_pooled=pooled, num_steps=2)
    assert preds["mode"] == "rec"
    assert len(preds["steps"]) == 2
    assert preds["exist_logit"].shape == (bs,)
    assert preds["rec_logits"].shape[0] == bs

    crit = RecurrentRECLoss(model)
    loss, items = crit(preds, batch)
    assert torch.isfinite(loss)
    assert items.shape == (5,)
    assert crit.last_diagnostics["pos_samples"] == 2.0
    assert crit.last_diagnostics["neg_samples"] == 1.0

    loss.backward()
    # Frozen OVD base must receive ZERO gradients
    assert all(p.grad is None for p in model.model.parameters())
    # Key Mode C components must receive non-zero finite gradients
    assert model.vl_loop.adapter.text_in_proj[0].weight.grad is not None
    assert model.vl_loop.adapter.vl_p5.v_q.weight.grad is not None
    assert model.vl_loop.adapter.vl_p4.v_q.weight.grad is not None
    assert model.vl_loop.adapter.rec_fb_convs[0].weight.grad is not None
    assert model.vl_loop.readout.exist_head[0].weight.grad is not None

    # Test-time compute scaling K=3 in eval mode + single & multi-target decoding
    model.eval()
    with torch.no_grad():
        eval_out = model.forward_rec(imgs, toks, text_mask=mask, text_pooled=pooled, num_steps=3)
    assert len(eval_out["steps"]) == 3
    assert eval_out["dbox"].shape[:2] == (bs, 4)

    single_dec = decode_rec_predictions(eval_out["dbox"], eval_out["rec_prob"], mode="single")
    assert len(single_dec) == bs
    assert all(b.shape == (1, 4) for b, _ in single_dec)

    # Force sample 2 exist_prob below threshold -> must decode to empty box tensor
    forced_exist = torch.tensor([0.9, 0.9, 0.1])
    multi_dec = decode_rec_predictions(
        eval_out["dbox"], eval_out["rec_prob"], exist_prob=forced_exist, mode="multi", score_thr=0.0, exist_thr=0.5
    )
    assert multi_dec[2][0].shape == (0, 4)
    assert multi_dec[0][0].shape[0] >= 1


def test_rec_metrics_single_multi_and_notarget() -> None:
    """Verify exact Acc@0.5, G-RefCOCO Pr(F1=1, IoU>=0.5), N-acc, and T-acc calculations."""
    gt = [
        torch.tensor([[10.0, 10.0, 50.0, 50.0]]),  # 1-target hit
        torch.tensor([[10.0, 10.0, 50.0, 50.0]]),  # 1-target miss
        torch.tensor([[0.0, 0.0, 20.0, 20.0], [50.0, 50.0, 80.0, 80.0]]),  # 2-target exact match
        torch.tensor([[0.0, 0.0, 20.0, 20.0], [50.0, 50.0, 80.0, 80.0]]),  # 2-target partial match (only 1 pred)
        torch.zeros((0, 4)),  # 0-target true negative (correctly empty)
        torch.zeros((0, 4)),  # 0-target false positive (wrongly predicted a box)
    ]
    pred = [
        torch.tensor([[12.0, 12.0, 50.0, 50.0]]),
        torch.tensor([[100.0, 100.0, 150.0, 150.0]]),
        torch.tensor([[50.0, 50.0, 80.0, 80.0], [1.0, 1.0, 20.0, 20.0]]),
        torch.tensor([[0.0, 0.0, 20.0, 20.0]]),
        torch.zeros((0, 4)),
        torch.tensor([[5.0, 5.0, 25.0, 25.0]]),
    ]
    m = compute_rec_metrics(pred, gt, iou_thr=0.5)
    assert m["n_pos"] == 4.0 and m["n_neg"] == 2.0
    assert pytest.approx(m["acc_at_05"], abs=1e-6) == 3.0 / 4.0
    assert pytest.approx(m["pr_f1_1"], abs=1e-6) == 3.0 / 6.0  # samples 0, 2, 4
    assert pytest.approx(m["n_acc"], abs=1e-6) == 1.0 / 2.0
    assert pytest.approx(m["t_acc"], abs=1e-6) == 4.0 / 4.0


def test_clip_token_text_encoder_roundtrip_and_mask(tmp_path: Path) -> None:
    """Verify CLIPTokenTextEncoder loads OpenCLIP/MobileCLIP2-style checkpoints and masks padding cleanly."""
    torch.manual_seed(0)
    enc_src = CLIPTokenTextEncoder(vocab_size=256, context_length=16, width=64, layers=2, heads=2, output_dim=64)
    with torch.no_grad():
        torch.nn.init.normal_(enc_src.positional_embedding, std=0.02)
        torch.nn.init.normal_(enc_src.text_projection, std=0.05)

    ckpt_path = tmp_path / "mock_mobileclip2_s4.pt"
    prefixed_sd = {f"module.text.{k}": v for k, v in enc_src.state_dict().items()}
    torch.save({"state_dict": prefixed_sd}, ckpt_path)

    enc = CLIPTokenTextEncoder.from_checkpoint(ckpt_path, map_location="cpu")
    # Simulate CLIP BPE tokens: SOT=10, content tokens, EOT=255 (max ID), pad=0
    tok_ids = torch.tensor(
        [
            [10, 42, 77, 255, 0, 0, 0, 0],
            [10, 15, 22, 33, 44, 255, 0, 0],
        ],
        dtype=torch.long,
    )
    toks, mask, pooled = enc(tok_ids)
    assert toks.shape == (2, 8, 64)
    assert mask.shape == (2, 8)
    assert pooled.shape == (2, 64)
    assert mask[0].tolist() == [True, True, True, True, False, False, False, False]
    assert mask[1].tolist() == [True, True, True, True, True, True, False, False]
    assert torch.equal(toks[~mask], torch.zeros_like(toks[~mask]))
    assert torch.allclose(pooled.norm(dim=-1), torch.ones(2), atol=1e-5)


def test_prepare_rec_datasets_parser_and_zero_leakage_split(tmp_path: Path) -> None:
    """Verify REC JSONL cleaning, multi/no-target handling, and zero cross-subset image leakage."""
    assert clean_expression('  "the   left  cat"  ') == "the left cat"
    assert sanitize_boxes_1000([[100, 200, 500, 600], [100, 200, 500, 600], [10, 10, 10, 10]]) == [[0.1, 0.2, 0.5, 0.6]]

    # Build synthetic RefCOCO + GRefCOCO views sharing identical COCO image IDs
    ref_jsonl = tmp_path / "refcoco.jsonl"
    gref_jsonl = tmp_path / "grefcoco.jsonl"
    ref_rows = []
    gref_rows = []
    for i in range(40):
        rel = f"m/{i:012d}.jpg"
        ref_rows.append(
            {
                "image": {"kind": "image", "path": rel},
                "query": {
                    f"  woman on left {i}  ": [[100, 100, 400, 600]],
                    f"WOMAN ON LEFT {i}": [[100, 100, 400, 600]],  # case-insensitive dup
                    " ": [[10, 10, 50, 50]],  # empty expr dropped
                },
            }
        )
        gref_rows.append(
            {
                "image": {"kind": "image", "path": rel},
                "query": {
                    f"both bears {i}": [[50, 50, 300, 300], [600, 500, 900, 900]],  # multi-target
                    f"nonexistent plane {i}": [],  # explicit no-target
                },
            }
        )

    ref_jsonl.write_text("\n".join(json.dumps(r) for r in ref_rows) + "\n", encoding="utf-8")
    gref_jsonl.write_text("\n".join(json.dumps(r) for r in gref_rows) + "\n", encoding="utf-8")

    r_tr, r_va, r_st = parse_locateanything_rec_jsonl(
        ref_jsonl, "refcoco", "coco", tmp_path, val_ratio=0.25, allow_missing_images=True
    )
    g_tr, g_va, g_st = parse_locateanything_rec_jsonl(
        gref_jsonl, "grefcoco", "coco", tmp_path, val_ratio=0.25, allow_missing_images=True
    )

    assert r_st["kept_queries"] == 40
    assert r_st["dropped_dup_expr"] == 40
    assert r_st["dropped_empty_expr"] == 40
    assert g_st["multi_target"] == 40
    assert g_st["no_target"] == 40

    # Zero image leakage across train/val AND identical image assignment across RefCOCO & GRefCOCO!
    tr_imgs = {x["rel_image"] for x in r_tr + g_tr}
    va_imgs = {x["rel_image"] for x in r_va + g_va}
    assert len(tr_imgs & va_imgs) == 0
    assert {x["rel_image"] for x in r_va} == {x["rel_image"] for x in g_va}


def test_rec_dataset_hflip_direction_swap_and_hard_neg_injection() -> None:
    """Verify direction-aware phrase flip, letterbox flip geometry, and in-batch hard-negative swapping."""
    assert _swap_left_right_phrase("the leftmost man on the left") == "the rightmost man on the right"

    img = np.zeros((100, 200, 3), dtype=np.uint8)
    _, b_noflip, _ = _letterbox_image_and_boxes(img, [[0.1, 0.2, 0.3, 0.6]], imgsz=128, hflip=False)
    _, b_flip, _ = _letterbox_image_and_boxes(img, [[0.1, 0.2, 0.3, 0.6]], imgsz=128, hflip=True)
    # cx mirrors around 0.5 while cy, w, h stay identical
    assert torch.allclose(b_noflip[0, 0] + b_flip[0, 0], torch.tensor(1.0), atol=1e-4)
    assert torch.allclose(b_noflip[0, 1:], b_flip[0, 1:], atol=1e-4)

    batch = {
        "img": torch.zeros(3, 3, 64, 64),
        "batch_idx": torch.tensor([0.0, 1.0, 2.0]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.4, 0.4, 0.2, 0.2], [0.6, 0.6, 0.2, 0.2]]),
        "has_target": torch.tensor([1.0, 1.0, 1.0]),
        "expressions": ["red car", "blue dog", "tall tree"],
        "sources": ["refcoco", "refcoco", "refcoco"],
        "gt_xyxy_px": [],
    }
    neg_batch = inject_hard_negative_expressions(batch, neg_prob=1.0, rng=random.Random(0))
    assert (neg_batch["has_target"] == 0.0).all()
    assert neg_batch["bboxes"].shape[0] == 0
    assert neg_batch["batch_idx"].shape[0] == 0
    for orig, swapped in zip(batch["expressions"], neg_batch["expressions"]):
        assert orig != swapped


def test_cached_token_encoder_eviction_never_drops_in_batch_hits() -> None:
    """Cache eviction must happen before missing-lookup so in-batch hits never raise KeyError."""
    from scripts.train_loop_rec import CachedTokenEncoder

    enc = CLIPTokenTextEncoder(vocab_size=256, context_length=8, width=32, layers=1, heads=2, output_dim=32)
    cached = CachedTokenEncoder.__new__(CachedTokenEncoder)
    cached._tokenize = lambda texts, truncate=True: torch.tensor(
        [[10, (abs(hash(t)) % 200) + 11, 255, 0, 0, 0, 0, 0] for t in texts], dtype=torch.long
    )
    cached.encoder = enc.eval()
    cached.device = torch.device("cpu")
    cached.max_cache = 3
    cached._cache = {}

    # Fill cache to capacity (3 entries)
    t1, m1, p1 = cached.encode_batch(["a", "b", "c"])
    assert t1.shape[0] == 3 and m1.shape[0] == 3 and p1.shape[0] == 3

    # Mix an existing hit ("a") with new entries ("d", "e") that trigger cache eviction
    t2, m2, p2 = cached.encode_batch(["a", "d", "e"])
    assert t2.shape[0] == 3 and m2.shape[0] == 3 and p2.shape[0] == 3
    assert set(cached._cache.keys()) == {"a", "d", "e"}
