"""Unit tests for Semantic-Aware Negative Masking and 3-Tier Dynamic Vocabulary Sampling."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from train_loop_probe import build_hard_neg_table, build_rare_neg_probs, sample_dynamic_vocab  # noqa: E402
from ultralytics.nn.tasks import LoopDetectionModel  # noqa: E402
from ultralytics.utils.loss_open_loop import OpenLoopLoss  # noqa: E402


def _make_structured_prototypes() -> torch.Tensor:
    """Create 4 normalized prototypes with controlled pairwise cosines:
    - (0, 1): cos = 0.90 (near-synonym > 0.82 -> MUST be ignored in BCE & excluded from hard negs)
    - (0, 2): cos = 0.70 (moderate hard negative in [0.55, 0.80])
    - (0, 3): cos = 0.00 (orthogonal global negative)
    """
    p0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    p1 = torch.tensor([0.90, math.sqrt(1.0 - 0.90**2), 0.0, 0.0])
    p2 = torch.tensor([0.70, 0.0, math.sqrt(1.0 - 0.70**2), 0.0])
    p3 = torch.tensor([0.0, 0.0, 0.0, 1.0])
    return F.normalize(torch.stack([p0, p1, p2, p3], dim=0), dim=-1)


def test_sem_conflict_matrix_and_keep_mask() -> None:
    """Verify _build_sem_conflict_matrix and _compute_sem_neg_keep_mask isolate only cos > thr on positive anchors."""
    cfg = str(REPO_ROOT / "ultralytics/cfg/models/loop/yolo_master_loop_s.yaml")
    model = LoopDetectionModel(cfg, nc=4, verbose=False)
    crit = OpenLoopLoss(model)
    protos = _make_structured_prototypes()

    # Disabled by default (thr=0.0)
    assert crit._build_sem_conflict_matrix(protos) is None

    crit.sem_neg_ignore_thr = 0.82
    conflict = crit._build_sem_conflict_matrix(protos)
    assert conflict is not None
    expected_conflict = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    assert torch.equal(conflict, expected_conflict)

    # Anchor 0: positive for class 0 -> class 1 (cos=0.90) must be masked (0.0); classes 0,2,3 stay 1.0
    # Anchor 1: background (all zeros) -> ALL classes must stay 1.0
    # Anchor 2: multi-label positive for BOTH class 0 and class 1 -> NEITHER positive may be masked!
    eff_targets = torch.tensor(
        [
            [
                [0.8, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.8, 0.7, 0.0, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    keep, ignored = crit._compute_sem_neg_keep_mask(eff_targets, conflict)
    assert keep is not None
    assert ignored == 1
    assert torch.equal(keep[0, 0], torch.tensor([1.0, 0.0, 1.0, 1.0]))
    assert torch.equal(keep[0, 1], torch.tensor([1.0, 1.0, 1.0, 1.0]))
    assert torch.equal(keep[0, 2], torch.tensor([1.0, 1.0, 1.0, 1.0]))


def test_sem_neg_masking_blocks_synonym_gradient_in_open_loop_loss() -> None:
    """Verify full OpenLoopLoss.forward/backward zeroes negative BCE gradient on cos > 0.82 near-synonyms."""
    torch.manual_seed(0)
    cfg = str(REPO_ROOT / "ultralytics/cfg/models/loop/yolo_master_loop_s.yaml")
    model = LoopDetectionModel(cfg, nc=4, verbose=False)
    model.set_loop_steps(2)
    head = model.model[-1]
    protos_4d = _make_structured_prototypes()
    protos_full = torch.zeros(4, head.text_dim)
    protos_full[:, :4] = protos_4d
    head.set_text_prototypes(protos_full)

    imgs = torch.randn(1, 3, 128, 128)
    batch = {
        "batch_idx": torch.tensor([0.0]),
        "cls": torch.tensor([[0.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]]),
    }

    # Compare loss with sem_neg_ignore_thr=0.0 vs 0.82 when class 1 has a high false-positive logit on all anchors
    preds_base = model(imgs)
    sim_last_0 = preds_base["steps"][-1]["sim"].detach().clone().requires_grad_(True)
    preds_0 = {
        **preds_base,
        "steps": [
            {**s, "sim": s["sim"].detach().clone().requires_grad_(True)}
            for s in preds_base["steps"][:-1]
        ]
        + [{**preds_base["steps"][-1], "sim": sim_last_0}],
    }
    crit_off = OpenLoopLoss(model, lambda_mono=0.0, lambda_open=0.0, lambda_proto=0.0)
    crit_off.sem_neg_ignore_thr = 0.0
    loss_off, _ = crit_off(preds_0, batch)
    loss_off.backward(retain_graph=True)
    assert crit_off.last_diagnostics["sem_neg_ignored"] == 0.0
    grad_off = sim_last_0.grad.detach().clone()

    sim_last_1 = preds_base["steps"][-1]["sim"].detach().clone().requires_grad_(True)
    preds_1 = {
        **preds_base,
        "steps": [
            {**s, "sim": s["sim"].detach().clone().requires_grad_(True)}
            for s in preds_base["steps"][:-1]
        ]
        + [{**preds_base["steps"][-1], "sim": sim_last_1}],
    }
    crit_on = OpenLoopLoss(model, lambda_mono=0.0, lambda_open=0.0, lambda_proto=0.0)
    crit_on.sem_neg_ignore_thr = 0.82
    loss_on, _ = crit_on(preds_1, batch)
    loss_on.backward()
    assert crit_on.last_diagnostics["sem_neg_ignored"] > 0.0
    grad_on = sim_last_1.grad.detach().clone()

    # Positive anchors assigned to class 0 have negative gradient on class 0 (< 0)
    pos_anchors = grad_off[0, :, 0] < 0
    assert pos_anchors.any(), "Expected at least one positive anchor assigned to class 0"
    # On those positive anchors, class 1 (cos=0.90) gradient must be strictly 0 with masking, non-zero without!
    assert (grad_off[0, pos_anchors, 1].abs() > 1e-6).all()
    assert torch.allclose(grad_on[0, pos_anchors, 1], torch.zeros_like(grad_on[0, pos_anchors, 1]), atol=1e-7)
    # Valid hard negative class 2 (cos=0.70) must retain identical non-zero gradient!
    assert torch.allclose(grad_on[0, pos_anchors, 2], grad_off[0, pos_anchors, 2], atol=1e-6)


def test_build_hard_neg_table_cosine_band() -> None:
    """Verify build_hard_neg_table strictly keeps cos in [min_cos, max_cos] and marks others -1."""
    protos = _make_structured_prototypes()
    tbl = build_hard_neg_table(protos, min_cos=0.55, max_cos=0.80, k_hn=3, device="cpu")
    assert tbl.shape == (4, 3)
    # Class 0: class 1 (0.90) excluded (>0.80), class 2 (0.70) included, class 3 (0.00) excluded (<0.55)
    assert tbl[0].tolist() == [2, -1, -1]
    # Class 3: orthogonal to all -> all slots -1
    assert tbl[3].tolist() == [-1, -1, -1]


def test_build_rare_neg_probs_and_three_tier_sampling() -> None:
    """Verify inverse-frequency weighting and 3-tier dynamic vocab invariants (no duplicates, exact size, rare boost)."""
    torch.manual_seed(42)
    nc = 200
    # Classes 0..9: frequent (1000 boxes each); 10..189: rare (1 box each); 190..199: dead (0 boxes)
    labels = [
        {"cls": np.repeat(np.arange(10, dtype=np.float32), 1000)},
        {"cls": np.arange(10, 190, dtype=np.float32)},
    ]
    probs = build_rare_neg_probs(labels, nc=nc, power=0.5)
    assert probs is not None
    assert probs.shape == (nc,)
    assert pytest.approx(float(probs.sum().item()), abs=1e-5) == 1.0
    assert (probs[190:] == 0.0).all()
    assert float(probs[10].item()) > 10.0 * float(probs[0].item())

    # Build synthetic prototypes where class 0 has moderate hard neighbors 50..59 (cos~0.70) and synonym 1 (cos~0.95)
    dim = 32
    base = F.normalize(torch.randn(nc, dim), dim=-1)
    base[0] = F.normalize(torch.tensor([1.0] + [0.0] * (dim - 1)), dim=-1)
    base[1] = F.normalize(torch.tensor([0.95, math.sqrt(1 - 0.95**2)] + [0.0] * (dim - 2)), dim=-1)
    for idx in range(50, 60):
        vec = torch.zeros(dim)
        vec[0] = 0.70
        vec[(idx - 49) % (dim - 2) + 2] = math.sqrt(1 - 0.70**2)
        base[idx] = F.normalize(vec, dim=-1)

    hn_tbl = build_hard_neg_table(base, min_cos=0.55, max_cos=0.80, k_hn=16, device="cpu")
    assert 1 not in hn_tbl[0].tolist()
    assert all(x in hn_tbl[0].tolist() for x in range(50, 60))

    pos_cls = torch.tensor([0, 2, 3])
    active = sample_dynamic_vocab(
        pos_cls=pos_cls,
        nc=nc,
        dynamic_vocab=40,
        hard_neg_table=hn_tbl,
        hard_neg_ratio=0.35,
        rare_neg_probs=probs,
        rare_neg_ratio=0.35,
        core_k=20,
    )
    assert active.ndim == 1
    assert active.numel() == 40
    assert torch.equal(active, active.unique().sort().values)
    for c in [0, 2, 3]:
        assert c in active.tolist()
    # Tier-1 hard negatives (50..59) should be strongly represented
    hard_hits = sum(1 for c in range(50, 60) if c in active.tolist())
    assert hard_hits >= 5
