#!/usr/bin/env python3
"""Prepare OpenImages V7 (601 boxable classes) in Ultralytics YOLO format for Open-Vocabulary grounding.

Uses normalized ``[XMin, XMax, YMin, YMax]`` directly from ``train_bbox.csv`` without decoding images,
filters out crowd ``IsGroupOf == 1`` annotations, and supports rare-class-prioritized subsampling
(``--max-images``) for balanced mega-vocabulary training alongside Objects365 + GQA.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Convert OpenImages V7 bbox CSV to YOLO format.")
    parser.add_argument(
        "--oi-root",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/public_data/openimages_v7"),
        help="Root directory of openimages_v7 containing images/, annotations/bbox/, metadata/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/openimages_v7_yolo"),
        help="Output directory for YOLO labels, train.txt, and openimages_v7.yaml.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=300000,
        help="Maximum number of training images to keep (0 = all). Rare classes are prioritized.",
    )
    parser.add_argument("--keep-group-of", action="store_true", help="Keep IsGroupOf==1 crowd boxes.")
    parser.add_argument("--min-box-size", type=float, default=0.005, help="Minimum normalized width/height.")
    return parser.parse_args()


def _index_available_images(images_root: Path) -> dict[str, Path]:
    """Scan ``train_0``..``train_f`` (and ``train``) shards once to map ``ImageID -> Path``."""
    img_map: dict[str, Path] = {}
    shards = [images_root / f"train_{c}" for c in "0123456789abcdef"] + [images_root / "train"]
    for shard in shards:
        if not shard.is_dir():
            continue
        with os.scandir(shard) as it:
            for entry in it:
                name = entry.name
                if name.endswith(".jpg"):
                    img_map[name[:-4]] = Path(entry.path)
    return img_map


def main() -> None:
    """Run OpenImages V7 -> YOLO conversion."""
    args = parse_args()
    meta_csv = args.oi_root / "metadata" / "class_descriptions_boxable.csv"
    bbox_csv = args.oi_root / "annotations" / "bbox" / "train_bbox.csv"
    images_root = args.oi_root / "images"

    # 1. Load 601 boxable class descriptions
    mid_to_idx: dict[str, int] = {}
    class_names: list[str] = []
    with meta_csv.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header and header[0].startswith("/m/"):
            mid_to_idx[header[0]] = 0
            class_names.append(header[1].strip())
        for row in reader:
            if len(row) < 2:
                continue
            mid, name = row[0].strip(), row[1].strip()
            if mid not in mid_to_idx:
                mid_to_idx[mid] = len(class_names)
                class_names.append(name)
    print(f"[OpenImagesV7] Loaded {len(class_names)} boxable classes.")

    # 2. Index available training images
    print(f"[OpenImagesV7] Indexing image shards under {images_root}...")
    img_map = _index_available_images(images_root)
    print(f"[OpenImagesV7] Indexed {len(img_map):,} local training images.")

    # 3. Stream train_bbox.csv
    img_boxes: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    cls_counts: Counter[int] = Counter()
    total_rows = 0
    kept_boxes = 0

    with bbox_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            img_id = row["ImageID"]
            if img_id not in img_map:
                continue
            if not args.keep_group_of and row.get("IsGroupOf", "0") == "1":
                continue
            cls_idx = mid_to_idx.get(row["LabelName"])
            if cls_idx is None:
                continue
            x1 = max(0.0, min(1.0, float(row["XMin"])))
            x2 = max(0.0, min(1.0, float(row["XMax"])))
            y1 = max(0.0, min(1.0, float(row["YMin"])))
            y2 = max(0.0, min(1.0, float(row["YMax"])))
            w = x2 - x1
            h = y2 - y1
            if w < args.min_box_size or h < args.min_box_size:
                continue
            xc = 0.5 * (x1 + x2)
            yc = 0.5 * (y1 + y2)
            img_boxes[img_id].append((cls_idx, xc, yc, w, h))
            cls_counts[cls_idx] += 1
            kept_boxes += 1
            if total_rows % 3_000_000 == 0:
                print(f"  streamed {total_rows:,} rows -> {len(img_boxes):,} imgs, {kept_boxes:,} boxes")

    print(
        f"[OpenImagesV7] Parsed {total_rows:,} rows -> {len(img_boxes):,} annotated imgs, "
        f"{kept_boxes:,} clean boxes across {len(cls_counts)}/{len(class_names)} classes."
    )

    # 4. Rare-class-prioritized subsampling if max_images > 0
    selected_ids = list(img_boxes.keys())
    if args.max_images > 0 and len(selected_ids) > args.max_images:
        # Score each image by the rarity of its rarest class (inverse frequency)
        def _img_rarity_score(iid: str) -> float:
            boxes = img_boxes[iid]
            min_freq = min(cls_counts[b[0]] for b in boxes)
            return 1.0 / max(min_freq, 1) + 1e-4 * len({b[0] for b in boxes})

        selected_ids.sort(key=_img_rarity_score, reverse=True)
        selected_ids = selected_ids[: args.max_images]
        print(f"[OpenImagesV7] Rare-class prioritized selection: kept {len(selected_ids):,} images.")

    # 5. Write symlinks (images/train/) + YOLO labels (labels/train/) + train.txt + YAML
    img_out = args.out_dir / "images" / "train"
    lbl_out = args.out_dir / "labels" / "train"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    train_txt = args.out_dir / "train.txt"
    written_boxes = 0
    covered_classes: set[int] = set()
    with train_txt.open("w", encoding="utf-8") as tf:
        for i, iid in enumerate(selected_ids):
            src_img = img_map[iid]
            dst_img = img_out / f"{iid}.jpg"
            if not dst_img.exists():
                os.symlink(src_img, dst_img)
            lbl_path = lbl_out / f"{iid}.txt"
            lines = []
            for cls_idx, xc, yc, w, h in img_boxes[iid]:
                lines.append(f"{cls_idx} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                covered_classes.add(cls_idx)
            lbl_path.write_text("".join(lines), encoding="utf-8")
            written_boxes += len(lines)
            tf.write(f"{dst_img}\n")
            if (i + 1) % 50_000 == 0:
                print(f"  wrote {i + 1:,}/{len(selected_ids):,} images...")

    yaml_path = args.out_dir / "openimages_v7.yaml"
    cfg = {
        "path": str(args.out_dir),
        "train": "train.txt",
        "val": "train.txt",
        "nc": len(class_names),
        "names": {idx: name for idx, name in enumerate(class_names)},
    }
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    print(
        f"[OpenImagesV7] Done! Saved {len(selected_ids):,} images, {written_boxes:,} boxes, "
        f"{len(covered_classes)}/{len(class_names)} classes covered -> {yaml_path}"
    )


if __name__ == "__main__":
    main()
