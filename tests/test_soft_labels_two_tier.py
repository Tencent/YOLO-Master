"""Regression tests for scripts/build_openground_v3_soft_labels.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scripts import build_openground_v3_soft_labels as mod


def test_gt_not_duplicated_and_not_mislabeled_verified(tmp_path: Path) -> None:
    """Human GT in v2 labels must be stripped before matching pseudo-boxes, preventing dupes & false verified."""
    v2_dir = tmp_path / "v2"
    out_dir = tmp_path / "out"
    v2_dir.mkdir()
    # v2 file has: class 0 GT box at (0.5,0.5,0.2,0.2) + class 1 WBF-refined pseudo at (0.2,0.2,0.1,0.1)
    (v2_dir / "img1.txt").write_text(
        "0 0.500000 0.500000 0.200000 0.200000\n"
        "1 0.200000 0.200000 0.100000 0.100000\n",
        encoding="utf-8",
    )
    rec = {
        "img": "/fake/00/img1.jpg",
        "gt": [[0, 0.5, 0.5, 0.2, 0.2]],
        "pseudo": [
            [0, 0.5, 0.5, 0.2, 0.2, 0.99],  # overlaps human GT -> MUST be deduped!
            [1, 0.205, 0.205, 0.1, 0.1, 1.0],  # matches v2 pseudo -> verified (WBF coords, 0.85)
            [2, 0.8, 0.8, 0.1, 0.1, 0.90],  # dropped by v2 -> recovered (0.20..0.45)
        ],
    }
    res = mod._process_chunk(
        ([json.dumps(rec)], str(v2_dir), str(out_dir), 0.45, 0.70, 0.50, 1.00, 0.70, 0.85, 0.20, 0.45, False)
    )
    assert res["n_gt"] == 1
    assert res["n_dup_gt"] == 1
    assert res["n_ver"] == 1
    assert res["n_rec"] == 1
    lines = (out_dir / "00" / "img1.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3  # 1 GT + 1 verified pseudo + 1 recovered pseudo (NO duplicate GT!)
    assert lines[0].endswith("1.0000")
    assert lines[1].startswith("1 0.200000 0.200000") and lines[1].endswith("0.8500")
    assert lines[2].startswith("2 0.800000 0.800000") and lines[2].endswith("0.4000")


def test_main_consumes_all_futures_without_dropping(tmp_path: Path) -> None:
    """FIRST_COMPLETED loop must account for every single record across > 2*workers chunks."""
    v2_dir = tmp_path / "v2"
    out_dir = tmp_path / "out"
    v2_dir.mkdir()
    rec_path = tmp_path / "records.jsonl"
    n_records = 25
    with rec_path.open("w", encoding="utf-8") as f:
        for i in range(n_records):
            f.write(
                json.dumps(
                    {
                        "img": f"/fake/00/img_{i}.jpg",
                        "gt": [[0, 0.5, 0.5, 0.2, 0.2]],
                        "pseudo": [[2, 0.8, 0.8, 0.1, 0.1, 0.9]],
                    }
                )
                + "\n"
            )
    old_argv = sys.argv
    try:
        sys.argv = [
            "build_openground_v3_soft_labels.py",
            "--records",
            str(rec_path),
            "--v2-labels-dir",
            str(v2_dir),
            "--out-dir",
            str(out_dir),
            "--workers",
            "2",
            "--chunk-size",
            "2",
        ]
        mod.main()
    finally:
        sys.argv = old_argv

    stats = json.loads((out_dir / "stats.json").read_text(encoding="utf-8"))
    assert stats["records_processed"] == n_records
    assert stats["gt_boxes"] == n_records
    assert stats["recovered_dropped_pseudo_boxes"] == n_records
