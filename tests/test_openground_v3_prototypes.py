"""Unit tests for OpenGround-v3 shard format, soft-weight labels, and hierarchical ignore mask."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ultralytics.data.openground_v3_shard import (
    compute_soft_pseudo_weight,
    format_soft_label_lines,
    iter_tar_shard,
    load_shard_manifest,
    parse_soft_label_lines,
    save_shard_manifest,
    write_tar_shard,
)
from ultralytics.utils.hierarchical_ontology import HierarchicalOntologyMask, apply_soft_weight_bce


def test_soft_label_parse_and_format_roundtrip() -> None:
    """Supports legacy 5-col hard labels and 6-col soft-weighted labels cleanly."""
    raw = "0 0.5 0.5 0.2 0.4\n12 0.25 0.75 0.1 0.2 0.45\n5 0.1 0.1 0.3 0.3 0.0\n"
    cls, boxes, weights = parse_soft_label_lines(raw, default_weight=1.0)
    assert cls.tolist() == [0, 12]
    assert boxes.shape == (2, 4)
    assert np.allclose(weights, [1.0, 0.45], atol=1e-5)

    serialized = format_soft_label_lines(cls, boxes, weights)
    cls2, boxes2, weights2 = parse_soft_label_lines(serialized)
    assert cls2.tolist() == [0, 12]
    assert np.allclose(boxes2, boxes, atol=1e-5)
    assert np.allclose(weights2, weights, atol=1e-4)


def test_compute_soft_pseudo_weight_curve() -> None:
    """Soft weight maps low scores to 0, high scores to max_weight, and interpolates linearly."""
    assert compute_soft_pseudo_weight(0.05) == 0.0
    assert compute_soft_pseudo_weight(0.50) == 0.85
    mid = compute_soft_pseudo_weight(0.225, obj_drop_thr=0.10, obj_full_thr=0.35, min_weight=0.20, max_weight=0.85)
    assert abs(mid - 0.525) < 1e-5


def test_tar_shard_and_manifest_roundtrip(tmp_path: Path) -> None:
    """Tar shard writer/reader preserves image bytes, soft labels, and metadata."""
    shard_p = tmp_path / "shards" / "sample_00000.tar"
    samples = [
        ("img_0", b"\xff\xd8fakejpg0", ".jpg", "0 0.5 0.5 0.2 0.2 1.0\n3 0.2 0.3 0.1 0.1 0.35\n", {"src": "a"}),
        ("img_1", b"\xff\xd8fakejpg1", ".jpg", "7 0.4 0.6 0.3 0.4\n", {"src": "b"}),
    ]
    summary = write_tar_shard(shard_p, samples)
    assert summary["num_samples"] == 2
    assert summary["num_boxes"] == 3

    loaded = list(iter_tar_shard(shard_p))
    assert len(loaded) == 2
    assert loaded[0].key == "img_0" and loaded[0].img_bytes == b"\xff\xd8fakejpg0"
    assert loaded[0].cls.tolist() == [0, 3]
    assert np.allclose(loaded[0].weights, [1.0, 0.35], atol=1e-4)
    assert loaded[1].weights.tolist() == [1.0]

    manifest_out = save_shard_manifest(tmp_path / "manifest.jsonl", [summary])
    entries = load_shard_manifest(manifest_out)
    assert len(entries) == 1 and entries[0]["num_boxes"] == 3


def test_hierarchical_ontology_mask_and_soft_bce() -> None:
    """DAG ignore mask shields ancestors/descendants and unions with cosine near-synonyms."""
    # Tree: 0 (animal) -> 1 (dog) -> 2 (akita), 3 (cat) unrelated, 4 (puppy) synonym of 1
    masker = HierarchicalOntologyMask(
        num_classes=5,
        parents={1: [0], 2: [1], 3: [0]},
        max_ancestor_hops=2,
        max_descendant_hops=1,
    )
    protos = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.6, 0.8],  # cos(dog, akita)=0.6 < 0.82 (flat cosine alone misses this!)
            [0.0, 0.0, 1.0],
            [0.0, 0.99, 0.14],  # cos(dog, puppy) > 0.82
        ]
    )
    conflict = masker.build_conflict_matrix(prototypes=protos, sem_neg_ignore_thr=0.82)
    # Positive class = 2 (akita): shields 1 (parent dog) and 0 (grandparent animal), NOT 3 (cat)
    targets = torch.zeros(1, 1, 5)
    targets[0, 0, 2] = 1.0
    keep = masker.compute_keep_mask(targets, conflict)
    assert float(keep[0, 0, 2].item()) == 1.0  # positive itself stays active
    assert float(keep[0, 0, 1].item()) == 0.0  # parent dog shielded!
    assert float(keep[0, 0, 0].item()) == 0.0  # grandparent animal shielded!
    assert float(keep[0, 0, 3].item()) == 1.0  # unrelated cat stays penalized!

    # Check soft-weighted BCE scales gradient properly
    logits = torch.zeros(1, 2, 5, requires_grad=True)
    t_two = torch.zeros(1, 2, 5)
    t_two[0, 0, 2] = 1.0
    t_two[0, 1, 2] = 1.0
    k_two = masker.compute_keep_mask(t_two, conflict)
    w_two = torch.tensor([[1.0, 0.25]])
    loss = apply_soft_weight_bce(logits, t_two, anchor_weights=w_two, keep_mask=k_two)
    loss.backward()
    assert logits.grad is not None
    # Shielded parent grad must be exact 0.0
    assert float(logits.grad[0, 0, 1].item()) == 0.0
    # Soft-weighted anchor grad must be 0.25x the hard GT anchor grad
    assert abs(float(logits.grad[0, 1, 2].item()) - 0.25 * float(logits.grad[0, 0, 2].item())) < 1e-6
