#!/usr/bin/env python3
"""Generate OpenGround-v3 6-column continuous soft-weighted YOLO labels from Stage-B meta records.

Preserves 100% of human GT boxes (weight=1.0) and retains medium-confidence pseudo-boxes
from ``stage_b_meta/records.jsonl`` using continuous confidence weighting via
``compute_soft_pseudo_weight`` instead of hard dropping them.

Example:
    python scripts/build_openground_v3_soft_labels.py \
        --records /comp_robot/home/xu.lin/datasets/openground_2m3/stage_b_meta/records.jsonl \
        --out-dir /comp_robot/home/xu.lin/datasets/openground_v3_soft_labels \
        --drop-thr 0.10 --full-thr 0.35 --min-weight 0.20 --max-weight 0.85
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ultralytics.data.openground_v3_shard import compute_soft_pseudo_weight


def main() -> None:
    """Convert Stage-B meta records into 6-column soft-weighted YOLO label files."""
    parser = argparse.ArgumentParser(description="Build OpenGround-v3 6-column soft-weighted labels.")
    parser.add_argument("--records", type=Path, required=True, help="Path to stage_b_meta/records.jsonl.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for 6-col soft label .txt files.")
    parser.add_argument("--drop-thr", type=float, default=0.10)
    parser.add_argument("--full-thr", type=float, default=0.35)
    parser.add_argument("--min-weight", type=float, default=0.20)
    parser.add_argument("--max-weight", type=float, default=0.85)
    parser.add_argument("--v2-hard-thr", type=float, default=0.18, help="Reference hard threshold for recovery stats.")
    parser.add_argument("--max-records", type=int, default=0, help="Optional cap for quick verification.")
    parser.add_argument("--dry-run", action="store_true", help="Compute stats only without writing label files.")
    args = parser.parse_args()

    out_dir = args.out_dir
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_imgs = 0
    n_gt = 0
    n_pseudo_total = 0
    n_pseudo_kept_soft = 0
    n_pseudo_kept_hard = 0
    weight_sum = 0.0
    n_written = 0

    with args.records.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            gt_rows = rec.get("gt") or []
            pseudo_rows = rec.get("pseudo") or []

            lines_out: list[str] = []
            for box in gt_rows:
                if len(box) < 5:
                    continue
                c, cx, cy, w, h = int(box[0]), float(box[1]), float(box[2]), float(box[3]), float(box[4])
                if w <= 0.0 or h <= 0.0:
                    continue
                lines_out.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} 1.0000")
                n_gt += 1

            for box in pseudo_rows:
                if len(box) < 6:
                    continue
                c = int(box[0])
                cx, cy, w, h, sc = float(box[1]), float(box[2]), float(box[3]), float(box[4]), float(box[5])
                if w <= 0.0 or h <= 0.0:
                    continue
                n_pseudo_total += 1
                if sc >= args.v2_hard_thr:
                    n_pseudo_kept_hard += 1
                wt = compute_soft_pseudo_weight(
                    sc,
                    obj_drop_thr=args.drop_thr,
                    obj_full_thr=args.full_thr,
                    min_weight=args.min_weight,
                    max_weight=args.max_weight,
                )
                if wt > 0.0:
                    lines_out.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {wt:.4f}")
                    n_pseudo_kept_soft += 1
                    weight_sum += wt

            if not args.dry_run and lines_out:
                img_p = Path(rec["img"])
                shard_sub = img_p.parent.name if len(img_p.parent.name) <= 3 else "00"
                sub_dir = out_dir / shard_sub
                sub_dir.mkdir(parents=True, exist_ok=True)
                out_lbl = sub_dir / f"{img_p.stem}.txt"
                out_lbl.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
                n_written += 1

            n_imgs += 1
            if n_imgs % 200_000 == 0:
                dt = time.time() - t0
                print(
                    f"[SoftV3] imgs={n_imgs:,} gt={n_gt:,} pseudo_soft={n_pseudo_kept_soft:,}/{n_pseudo_total:,} "
                    f"({n_imgs/max(dt,1e-6):.0f} img/s)",
                    flush=True,
                )
            if args.max_records > 0 and n_imgs >= args.max_records:
                break

    dt = time.time() - t0
    stats = {
        "records_processed": n_imgs,
        "labels_written": n_written,
        "gt_boxes": n_gt,
        "pseudo_total": n_pseudo_total,
        "pseudo_kept_hard_ref": n_pseudo_kept_hard,
        "pseudo_kept_soft": n_pseudo_kept_soft,
        "pseudo_recovered_vs_hard": n_pseudo_kept_soft - n_pseudo_kept_hard,
        "mean_soft_weight": (weight_sum / n_pseudo_kept_soft) if n_pseudo_kept_soft > 0 else 0.0,
        "elapsed_s": round(dt, 2),
        "params": {
            "drop_thr": args.drop_thr,
            "full_thr": args.full_thr,
            "min_weight": args.min_weight,
            "max_weight": args.max_weight,
            "v2_hard_thr": args.v2_hard_thr,
        },
    }
    if not args.dry_run:
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[SoftV3 DONE] {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    main()
