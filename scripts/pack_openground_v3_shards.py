#!/usr/bin/env python3
"""Pack loose YOLO image/label lists into OpenGround-v3 sequential tar shards + Parquet/JSONL manifest.

Supports multi-process shard-level parallelism (``--workers 16``) with zero lock contention:
each worker independently reads a slice of ``samples_per_shard`` paths and writes one complete
``.tar`` shard directly to disk.

Example:
    python scripts/pack_openground_v3_shards.py \
        --train-txt /comp_robot/home/xu.lin/datasets/super18k_openground_2m7_v2/train.txt \
        --out-dir /comp_robot/home/xu.lin/datasets/openground_v3_shards \
        --samples-per-shard 2048 --workers 16 --manifest-format parquet
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ultralytics.data.openground_v3_shard import save_shard_manifest, write_tar_shard


def _img_to_label_path(img_path: str) -> Path:
    parts = img_path.split("/images/")
    if len(parts) == 2:
        lbl_str = f"{parts[0]}/labels/{parts[1]}"
    else:
        lbl_str = img_path
    return Path(lbl_str).with_suffix(".txt")


def _pack_one_shard(task: tuple[int, list[str], str, str]) -> dict[str, Any]:
    """Worker function: pack one slice of image paths into a single sequential ``.tar`` shard."""
    shard_idx, img_paths, shards_dir_str, soft_dir_str = task
    shards_dir = Path(shards_dir_str)
    soft_dir = Path(soft_dir_str) if soft_dir_str else None
    buffer: list[tuple[str, bytes, str, str, dict[str, Any] | None]] = []
    missing = 0
    soft_hits = 0
    for im_str in img_paths:
        im_p = Path(im_str)
        if not im_p.exists():
            missing += 1
            continue
        lbl_txt = ""
        is_soft = False
        if soft_dir is not None:
            sub = im_p.parent.name if len(im_p.parent.name) <= 3 else "00"
            soft_p = soft_dir / sub / f"{im_p.stem}.txt"
            if soft_p.exists():
                lbl_txt = soft_p.read_text(encoding="utf-8", errors="ignore")
                is_soft = True
                soft_hits += 1
        if not is_soft:
            lb_p = _img_to_label_path(im_str)
            if lb_p.exists():
                lbl_txt = lb_p.read_text(encoding="utf-8", errors="ignore")
        key = f"{shard_idx:05d}_{len(buffer):06d}_{im_p.stem}"
        buffer.append((key, im_p.read_bytes(), im_p.suffix or ".jpg", lbl_txt, {"src": im_str, "soft": is_soft}))
    if not buffer:
        return {
            "shard_idx": shard_idx,
            "shard": "",
            "num_samples": 0,
            "num_boxes": 0,
            "bytes": 0,
            "missing": missing,
            "soft_hits": 0,
        }
    shard_path = shards_dir / f"openground_v3_{shard_idx:05d}.tar"
    summary = write_tar_shard(shard_path, buffer)
    summary["shard_idx"] = shard_idx
    summary["missing"] = missing
    summary["soft_hits"] = soft_hits
    return summary


def main() -> None:
    """CLI entrypoint to pack a train.txt file list into OpenGround-v3 shards."""
    parser = argparse.ArgumentParser(description="Pack YOLO image/label lists into sequential OpenGround-v3 shards.")
    parser.add_argument("--train-txt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--samples-per-shard", type=int, default=2048)
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap for quick dry-run packing.")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel shard-packing worker processes.")
    parser.add_argument(
        "--soft-labels-dir",
        type=str,
        default="",
        help="Optional directory of 6-column OpenGround-v3 soft labels ({sub}/{stem}.txt); overrides loose labels when present.",
    )
    parser.add_argument("--manifest-format", type=str, default="parquet", choices=["parquet", "jsonl"])
    args = parser.parse_args()

    out_dir = args.out_dir
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # Read image path list into memory once (~270 MB for 2.92M paths).
    all_paths: list[str] = []
    with args.train_txt.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            all_paths.append(s)
            if args.max_samples > 0 and len(all_paths) >= args.max_samples:
                break

    sps = max(1, int(args.samples_per_shard))
    soft_dir_str = str(args.soft_labels_dir).strip()
    tasks = [
        (i // sps, all_paths[i : i + sps], str(shards_dir), soft_dir_str)
        for i in range(0, len(all_paths), sps)
    ]
    print(
        f"[PackV3] Queued {len(tasks)} shards for {len(all_paths):,} images "
        f"(samples_per_shard={sps}, workers={args.workers}, soft_labels_dir={soft_dir_str or 'NONE'})",
        flush=True,
    )

    manifest_rows: list[dict[str, Any]] = []
    total_imgs = 0
    total_boxes = 0
    total_missing = 0
    total_soft = 0

    def _record(summary: dict[str, Any], done_count: int) -> None:
        nonlocal total_imgs, total_boxes, total_missing, total_soft
        total_imgs += int(summary["num_samples"])
        total_boxes += int(summary["num_boxes"])
        total_missing += int(summary.get("missing", 0))
        total_soft += int(summary.get("soft_hits", 0))
        if summary["num_samples"] > 0:
            manifest_rows.append(summary)
        if done_count <= 5 or done_count % 25 == 0 or done_count == len(tasks):
            print(
                f"[PackV3] [{done_count}/{len(tasks)}] shard {summary['shard_idx']:05d}: "
                f"{summary['num_samples']} imgs, {summary['num_boxes']} boxes, soft={summary.get('soft_hits', 0)}, "
                f"{summary['bytes'] / (1024 * 1024):.1f} MiB (cum_imgs={total_imgs:,}, miss={total_missing})",
                flush=True,
            )

    workers = max(1, int(args.workers))
    if workers == 1:
        for done, t in enumerate(tasks, start=1):
            _record(_pack_one_shard(t), done)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_pack_one_shard, t) for t in tasks]
            for done, fut in enumerate(as_completed(futs), start=1):
                _record(fut.result(), done)

    manifest_rows.sort(key=lambda r: int(r["shard_idx"]))
    ext = "parquet" if args.manifest_format == "parquet" else "jsonl"
    saved = save_shard_manifest(out_dir / f"manifest.{ext}", manifest_rows)
    print(
        f"[PackV3 DONE] total_imgs={total_imgs:,} total_boxes={total_boxes:,} total_soft_imgs={total_soft:,} "
        f"missing={total_missing} shards={len(manifest_rows)} manifest={saved}",
        flush=True,
    )


if __name__ == "__main__":
    main()
