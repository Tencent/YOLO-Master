#!/usr/bin/env python3
"""Pack loose YOLO image/label lists into OpenGround-v3 sequential tar shards + Parquet/JSONL manifest.

Example:
    python scripts/pack_openground_v3_shards.py \
        --train-txt /comp_robot/home/xu.lin/datasets/super18k_openground_2m7_v2/train.txt \
        --out-dir /comp_robot/home/xu.lin/datasets/openground_v3_shards \
        --samples-per-shard 2048 --manifest-format parquet
"""

from __future__ import annotations

import argparse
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


def main() -> None:
    """CLI entrypoint to pack a train.txt file list into OpenGround-v3 shards."""
    parser = argparse.ArgumentParser(description="Pack YOLO image/label lists into sequential OpenGround-v3 shards.")
    parser.add_argument("--train-txt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--samples-per-shard", type=int, default=2048)
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap for quick dry-run packing.")
    parser.add_argument("--manifest-format", type=str, default="parquet", choices=["parquet", "jsonl"])
    args = parser.parse_args()

    out_dir = args.out_dir
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    buffer: list[tuple[str, bytes, str, str, dict[str, Any] | None]] = []
    manifest_rows: list[dict[str, Any]] = []
    shard_idx = 0
    total = 0

    def _flush() -> None:
        nonlocal shard_idx
        if not buffer:
            return
        shard_path = shards_dir / f"openground_v3_{shard_idx:05d}.tar"
        summary = write_tar_shard(shard_path, buffer)
        summary["shard_idx"] = shard_idx
        manifest_rows.append(summary)
        print(
            f"[PackV3] shard {shard_idx:05d}: {summary['num_samples']} imgs, "
            f"{summary['num_boxes']} boxes, {summary['bytes'] / (1024 * 1024):.1f} MiB",
            flush=True,
        )
        shard_idx += 1
        buffer.clear()

    with args.train_txt.open("r", encoding="utf-8") as f:
        for line in f:
            im_str = line.strip()
            if not im_str:
                continue
            im_p = Path(im_str)
            if not im_p.exists():
                continue
            lb_p = _img_to_label_path(im_str)
            lbl_txt = lb_p.read_text(encoding="utf-8", errors="ignore") if lb_p.exists() else ""
            key = f"{shard_idx:05d}_{len(buffer):06d}_{im_p.stem}"
            buffer.append((key, im_p.read_bytes(), im_p.suffix or ".jpg", lbl_txt, {"src": im_str}))
            total += 1
            if len(buffer) >= args.samples_per_shard:
                _flush()
            if args.max_samples > 0 and total >= args.max_samples:
                break

    _flush()
    ext = "parquet" if args.manifest_format == "parquet" else "jsonl"
    saved = save_shard_manifest(out_dir / f"manifest.{ext}", manifest_rows)
    print(f"[PackV3 DONE] total_imgs={total:,} shards={len(manifest_rows)} manifest={saved}")


if __name__ == "__main__":
    main()
