#!/usr/bin/env python3
"""Generate OpenGround-v3 two-tier 6-column continuous soft-weighted YOLO labels.

Combines ``stage_b_meta/records.jsonl`` (100% human GT + all 18.15M Stage-B pseudo-boxes)
with ``openground_2m3_v2/labels/`` (teacher-verified & WBF-refined subset):
  - Human GT boxes: ``weight = 1.0`` (100% preserved)
  - Teacher-verified pseudo-boxes (matched in v2, IoU >= 0.45, same class):
    keeps WBF-refined coords from v2 with high soft weight in ``[0.70, 0.85]``.
  - Hard-dropped pseudo-boxes (only in Stage-B records):
    recovered with conservative continuous soft weight in ``[0.20, 0.45]``
    scaled by Stage-B semantic match confidence instead of being dropped to zero.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def _iou_xywh(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] * 0.5, a[1] - a[3] * 0.5, a[0] + a[2] * 0.5, a[1] + a[3] * 0.5
    bx1, by1, bx2, by2 = b[0] - b[2] * 0.5, b[1] - b[3] * 0.5, b[0] + b[2] * 0.5, b[1] + b[3] * 0.5
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(0.0, a[2] * a[3]) + max(0.0, b[2] * b[3]) - inter
    return inter / max(union, 1e-7)


def _scale_weight(score: float, s_lo: float, s_hi: float, w_lo: float, w_hi: float) -> float:
    frac = max(0.0, min(1.0, (float(score) - s_lo) / max(s_hi - s_lo, 1e-6)))
    return w_lo + frac * (w_hi - w_lo)


def _process_chunk(
    args_tuple: tuple[list[str], str, str, float, float, float, float, float, float, float, bool]
) -> dict[str, Any]:
    lines, v2_dir_s, out_dir_s, match_iou, s_lo, s_hi, ver_lo, ver_hi, rec_lo, rec_hi, dry_run = args_tuple
    v2_dir = Path(v2_dir_s)
    out_dir = Path(out_dir_s)

    n_imgs = 0
    n_written = 0
    n_gt = 0
    n_ver = 0
    n_rec = 0
    w_ver_sum = 0.0
    w_rec_sum = 0.0

    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        rec = json.loads(s)
        img_p = Path(rec["img"])
        stem = img_p.stem
        gt_rows = rec.get("gt") or []
        pseudo_rows = rec.get("pseudo") or []

        # Parse v2 verified label file if present (may contain GT + WBF-refined verified pseudo-boxes).
        v2_boxes_by_cls: dict[int, list[tuple[float, float, float, float]]] = {}
        v2_p = v2_dir / f"{stem}.txt"
        if v2_p.exists():
            txt = v2_p.read_text(encoding="utf-8", errors="ignore")
            for ln in txt.splitlines():
                parts = ln.split()
                if len(parts) < 5:
                    continue
                c = int(float(parts[0]))
                cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                if w > 0.0 and h > 0.0:
                    v2_boxes_by_cls.setdefault(c, []).append((cx, cy, w, h))

        out_lines: list[str] = []
        # 1. Human GT boxes (weight = 1.0)
        gt_by_cls: dict[int, list[tuple[float, float, float, float]]] = {}
        for box in gt_rows:
            if len(box) < 5:
                continue
            c, cx, cy, w, h = int(box[0]), float(box[1]), float(box[2]), float(box[3]), float(box[4])
            if w <= 0.0 or h <= 0.0:
                continue
            gt_by_cls.setdefault(c, []).append((cx, cy, w, h))
            out_lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} 1.0000")
            n_gt += 1

        # 2. Pseudo-boxes: verified (matched in v2 -> WBF coords + 0.70..0.85) vs dropped (recovered -> 0.20..0.45)
        for box in pseudo_rows:
            if len(box) < 6:
                continue
            c = int(box[0])
            cx, cy, w, h, sc = float(box[1]), float(box[2]), float(box[3]), float(box[4]), float(box[5])
            if w <= 0.0 or h <= 0.0:
                continue
            p_tup = (cx, cy, w, h)

            best_iou = 0.0
            best_v2: tuple[float, float, float, float] | None = None
            for vb in v2_boxes_by_cls.get(c, ()):
                iou = _iou_xywh(p_tup, vb)
                if iou > best_iou:
                    best_iou = iou
                    best_v2 = vb

            if best_v2 is not None and best_iou >= match_iou:
                bx, by, bw, bh = best_v2
                wt = _scale_weight(sc, s_lo, s_hi, ver_lo, ver_hi)
                out_lines.append(f"{c} {bx:.6f} {by:.6f} {bw:.6f} {bh:.6f} {wt:.4f}")
                n_ver += 1
                w_ver_sum += wt
            else:
                wt = _scale_weight(sc, s_lo, s_hi, rec_lo, rec_hi)
                out_lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {wt:.4f}")
                n_rec += 1
                w_rec_sum += wt

        if not dry_run and out_lines:
            sub = img_p.parent.name if len(img_p.parent.name) <= 3 else "00"
            d = out_dir / sub
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{stem}.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            n_written += 1

        n_imgs += 1

    return {
        "n_imgs": n_imgs,
        "n_written": n_written,
        "n_gt": n_gt,
        "n_ver": n_ver,
        "n_rec": n_rec,
        "w_ver_sum": w_ver_sum,
        "w_rec_sum": w_rec_sum,
    }


def main() -> None:
    """Build two-tier 6-column soft-weighted labels in parallel."""
    parser = argparse.ArgumentParser(description="Build OpenGround-v3 two-tier 6-column soft-weighted labels.")
    parser.add_argument("--records", type=Path, required=True, help="stage_b_meta/records.jsonl")
    parser.add_argument("--v2-labels-dir", type=Path, required=True, help="openground_2m3_v2/labels dir")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--match-iou", type=float, default=0.45)
    parser.add_argument("--score-lo", type=float, default=0.50)
    parser.add_argument("--score-hi", type=float, default=1.00)
    parser.add_argument("--ver-w-lo", type=float, default=0.70)
    parser.add_argument("--ver-w-hi", type=float, default=0.85)
    parser.add_argument("--rec-w-lo", type=float, default=0.20)
    parser.add_argument("--rec-w-hi", type=float, default=0.45)
    parser.add_argument("--chunk-size", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    totals = {"n_imgs": 0, "n_written": 0, "n_gt": 0, "n_ver": 0, "n_rec": 0, "w_ver_sum": 0.0, "w_rec_sum": 0.0}

    def _merge(r: dict[str, Any], done: int) -> None:
        for k in totals:
            totals[k] += r[k]
        if done <= 3 or done % 10 == 0:
            dt = time.time() - t0
            print(
                f"[SoftV3-2Tier] chunk={done} imgs={totals['n_imgs']:,} gt={totals['n_gt']:,} "
                f"ver={totals['n_ver']:,} rec={totals['n_rec']:,} ({totals['n_imgs']/max(dt,1e-6):.0f} img/s)",
                flush=True,
            )

    def _iter_chunks():
        buf: list[str] = []
        seen = 0
        with args.records.open("r", encoding="utf-8") as f:
            for line in f:
                buf.append(line)
                seen += 1
                if len(buf) >= args.chunk_size:
                    yield buf
                    buf = []
                if args.max_records > 0 and seen >= args.max_records:
                    break
        if buf:
            yield buf

    pending = []
    done_cnt = 0
    max_in_flight = max(1, int(args.workers)) * 2
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        for chunk in _iter_chunks():
            task = (
                chunk,
                str(args.v2_labels_dir),
                str(args.out_dir),
                float(args.match_iou),
                float(args.score_lo),
                float(args.score_hi),
                float(args.ver_w_lo),
                float(args.ver_w_hi),
                float(args.rec_w_lo),
                float(args.rec_w_hi),
                bool(args.dry_run),
            )
            pending.append(ex.submit(_process_chunk, task))
            if len(pending) >= max_in_flight:
                for fut in as_completed(pending[: args.workers]):
                    done_cnt += 1
                    _merge(fut.result(), done_cnt)
                pending = [f for f in pending if not f.done()]
        for fut in as_completed(pending):
            done_cnt += 1
            _merge(fut.result(), done_cnt)

    dt = time.time() - t0
    stats = {
        "records_processed": totals["n_imgs"],
        "labels_written": totals["n_written"],
        "gt_boxes": totals["n_gt"],
        "verified_pseudo_boxes": totals["n_ver"],
        "recovered_dropped_pseudo_boxes": totals["n_rec"],
        "mean_weight_verified": (totals["w_ver_sum"] / totals["n_ver"]) if totals["n_ver"] > 0 else 0.0,
        "mean_weight_recovered": (totals["w_rec_sum"] / totals["n_rec"]) if totals["n_rec"] > 0 else 0.0,
        "elapsed_s": round(dt, 2),
        "params": {
            "match_iou": args.match_iou,
            "score_range": [args.score_lo, args.score_hi],
            "verified_weight_range": [args.ver_w_lo, args.ver_w_hi],
            "recovered_weight_range": [args.rec_w_lo, args.rec_w_hi],
        },
    }
    if not args.dry_run:
        (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[SoftV3-2Tier DONE] {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    main()
