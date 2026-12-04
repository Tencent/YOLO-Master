"""Prepare VOC-COCO OWOD Task-1 dataset split (20 Known VOC classes + 60 Unknown COCO classes).

Supports BOTH:
1. Direct COCO JSON annotations (``--train-json``, ``--val-json``, ``--train-images``, ``--val-images``)
2. Ultralytics YOLO-format COCO directory (``--coco-dir``)

Creates a symlinked zero-duplication OWOD Task-1 workspace containing:
- ``images/train2017`` & ``images/val2017``: symlinks to original COCO2017 images.
- ``labels/train2017``: only the 20 PASCAL VOC Known classes remapped to ``0..19``
  (the remaining 60 COCO classes are masked out).
- ``labels/val2017``: 20 Known classes remapped to ``0..19``.
- ``labels/val2017_open``: 20 Known classes (``0..19``) + all 60 Unknown classes mapped to ``20``.
- ``voc_coco_t1.yaml``: Ultralytics dataset configuration file.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

# Exact 0-indexed COCO80 IDs corresponding to PASCAL VOC 20 classes (verified against coco.yaml).
VOC_COCO_IDS: list[int] = [
    0,   # person
    1,   # bicycle
    2,   # car
    3,   # motorcycle
    4,   # airplane
    5,   # bus
    6,   # train
    8,   # boat
    14,  # bird
    15,  # cat
    16,  # dog
    17,  # horse
    18,  # sheep
    19,  # cow
    39,  # bottle
    56,  # chair
    57,  # couch
    58,  # potted plant
    60,  # dining table
    62,  # tv
]

VOC_NAMES: list[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "boat",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "bottle",
    "chair",
    "couch",
    "potted plant",
    "dining table",
    "tv",
]

VOC_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(VOC_NAMES)}
COCO_TO_VOC: dict[int, int] = {coco_id: voc_id for voc_id, coco_id in enumerate(VOC_COCO_IDS)}
UNKNOWN_CLASS_ID: int = len(VOC_COCO_IDS)  # 20


def _ensure_symlink(src: Path, dst: Path) -> None:
    """Create or update a symlink ``dst -> src``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return
        dst.unlink()
    os.symlink(src.resolve(), dst)


def _convert_from_coco_json(
    ann_json: Path,
    images_link_dir: Path,
    dst_labels_dir: Path,
    *,
    include_unknown: bool,
    keep_empty_images: bool,
    list_file: Path | None = None,
) -> dict[str, int]:
    """Convert COCO instances JSON directly into VOC-COCO OWOD Task-1 YOLO label files."""
    dst_labels_dir.mkdir(parents=True, exist_ok=True)
    coco = json.loads(ann_json.read_text(encoding="utf-8"))

    # Map COCO category_id -> VOC class id (0..19) by exact category name
    cat_id_to_voc: dict[int, int] = {}
    for cat in coco.get("categories", []):
        name = str(cat["name"]).strip().lower()
        if name in VOC_NAME_TO_ID:
            cat_id_to_voc[int(cat["id"])] = VOC_NAME_TO_ID[name]
    if len(cat_id_to_voc) != 20:
        raise ValueError(f"Expected 20 VOC categories in {ann_json}, matched {len(cat_id_to_voc)}")

    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        anns_by_img[int(ann["image_id"])].append(ann)

    image_paths: list[str] = []
    stats = {"images_total": 0, "images_kept": 0, "known_boxes": 0, "unknown_boxes": 0}

    for img in coco.get("images", []):
        stats["images_total"] += 1
        img_id = int(img["id"])
        w = float(img["width"])
        h = float(img["height"])
        file_name = img["file_name"]
        stem = Path(file_name).stem
        if w <= 0 or h <= 0:
            continue

        out_lines: list[str] = []
        n_known = 0
        n_unk = 0
        for ann in anns_by_img.get(img_id, []):
            bx, by, bw, bh = ann["bbox"]
            if bw <= 0 or bh <= 0:
                continue
            cx = min(max((bx + 0.5 * bw) / w, 0.0), 1.0)
            cy = min(max((by + 0.5 * bh) / h, 0.0), 1.0)
            nw = min(max(bw / w, 0.0), 1.0)
            nh = min(max(bh / h, 0.0), 1.0)
            cat_id = int(ann["category_id"])
            if cat_id in cat_id_to_voc:
                out_lines.append(f"{cat_id_to_voc[cat_id]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                n_known += 1
            elif include_unknown:
                out_lines.append(f"{UNKNOWN_CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                n_unk += 1

        if n_known == 0 and not include_unknown and not keep_empty_images:
            continue

        stats["images_kept"] += 1
        stats["known_boxes"] += n_known
        stats["unknown_boxes"] += n_unk
        (dst_labels_dir / f"{stem}.txt").write_text(
            "\n".join(out_lines) + ("\n" if out_lines else ""),
            encoding="utf-8",
        )
        image_paths.append(str(images_link_dir / file_name))

    if list_file is not None:
        list_file.write_text("\n".join(image_paths) + "\n", encoding="utf-8")

    return stats


def _convert_label_split(
    src_labels_dir: Path,
    src_images_dir: Path,
    dst_labels_dir: Path,
    *,
    include_unknown: bool,
    keep_empty_images: bool,
    list_file: Path | None = None,
) -> dict[str, int]:
    """Filter and remap existing YOLO label files for a COCO split."""
    dst_labels_dir.mkdir(parents=True, exist_ok=True)
    image_paths: list[str] = []
    stats = {"images_total": 0, "images_kept": 0, "known_boxes": 0, "unknown_boxes": 0}

    for img_path in sorted(src_images_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        stats["images_total"] += 1
        lbl_src = src_labels_dir / f"{img_path.stem}.txt"
        out_lines: list[str] = []
        n_known = 0
        n_unk = 0

        if lbl_src.exists():
            for raw in lbl_src.read_text(encoding="utf-8").splitlines():
                parts = raw.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                if cls_id in COCO_TO_VOC:
                    out_lines.append(f"{COCO_TO_VOC[cls_id]} {' '.join(parts[1:5])}")
                    n_known += 1
                elif include_unknown:
                    out_lines.append(f"{UNKNOWN_CLASS_ID} {' '.join(parts[1:5])}")
                    n_unk += 1

        if n_known == 0 and not include_unknown and not keep_empty_images:
            continue

        stats["images_kept"] += 1
        stats["known_boxes"] += n_known
        stats["unknown_boxes"] += n_unk
        (dst_labels_dir / f"{img_path.stem}.txt").write_text(
            "\n".join(out_lines) + ("\n" if out_lines else ""),
            encoding="utf-8",
        )
        image_paths.append(str((dst_labels_dir.parent.parent / "images" / src_images_dir.name / img_path.name)))

    if list_file is not None:
        list_file.write_text("\n".join(image_paths) + "\n", encoding="utf-8")

    return stats


def write_dataset_yaml(out_dir: Path) -> Path:
    """Write ``voc_coco_t1.yaml`` for Ultralytics dataloaders."""
    yaml_path = out_dir / "voc_coco_t1.yaml"
    lines = [
        "# VOC-COCO OWOD Task-1 (20 Known PASCAL VOC classes; 60 COCO classes masked in train)",
        f"path: {out_dir.resolve()}",
        "train: train2017_known.txt",
        "val: images/val2017",
        "val_open_labels: labels/val2017_open",
        f"nc: {len(VOC_NAMES)}",
        "names:",
    ]
    for idx, name in enumerate(VOC_NAMES):
        lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def main() -> None:
    """CLI entrypoint for VOC-COCO OWOD Task-1 preparation."""
    parser = argparse.ArgumentParser(description="Prepare VOC-COCO OWOD Task-1 dataset split.")
    parser.add_argument("--coco-dir", type=Path, default=None, help="Ultralytics YOLO-format COCO2017 root directory.")
    parser.add_argument("--train-json", type=Path, default=None, help="COCO instances_train2017.json path.")
    parser.add_argument("--val-json", type=Path, default=None, help="COCO instances_val2017.json path.")
    parser.add_argument("--train-images", type=Path, default=None, help="COCO train2017 images directory.")
    parser.add_argument("--val-images", type=Path, default=None, help="COCO val2017 images directory.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for VOC-COCO Task-1.")
    parser.add_argument(
        "--keep-empty-train",
        action="store_true",
        help="Keep train images that contain 0 Known VOC objects (default: drop them per standard OWOD Task-1).",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.train_json is not None and args.val_json is not None:
        assert args.train_images is not None and args.val_images is not None
        train_img_link = out_dir / "images" / "train2017"
        val_img_link = out_dir / "images" / "val2017"
        _ensure_symlink(args.train_images, train_img_link)
        _ensure_symlink(args.val_images, val_img_link)

        train_stats = _convert_from_coco_json(
            ann_json=args.train_json,
            images_link_dir=train_img_link,
            dst_labels_dir=out_dir / "labels" / "train2017",
            include_unknown=False,
            keep_empty_images=args.keep_empty_train,
            list_file=out_dir / "train2017_known.txt",
        )
        val_known_stats = _convert_from_coco_json(
            ann_json=args.val_json,
            images_link_dir=val_img_link,
            dst_labels_dir=out_dir / "labels" / "val2017",
            include_unknown=False,
            keep_empty_images=True,
        )
        val_open_stats = _convert_from_coco_json(
            ann_json=args.val_json,
            images_link_dir=val_img_link,
            dst_labels_dir=out_dir / "labels" / "val2017_open",
            include_unknown=True,
            keep_empty_images=True,
        )
    elif args.coco_dir is not None:
        coco_dir = args.coco_dir.resolve()
        _ensure_symlink(coco_dir / "images" / "train2017", out_dir / "images" / "train2017")
        _ensure_symlink(coco_dir / "images" / "val2017", out_dir / "images" / "val2017")
        train_stats = _convert_label_split(
            src_labels_dir=coco_dir / "labels" / "train2017",
            src_images_dir=coco_dir / "images" / "train2017",
            dst_labels_dir=out_dir / "labels" / "train2017",
            include_unknown=False,
            keep_empty_images=args.keep_empty_train,
            list_file=out_dir / "train2017_known.txt",
        )
        val_known_stats = _convert_label_split(
            src_labels_dir=coco_dir / "labels" / "val2017",
            src_images_dir=coco_dir / "images" / "val2017",
            dst_labels_dir=out_dir / "labels" / "val2017",
            include_unknown=False,
            keep_empty_images=True,
        )
        val_open_stats = _convert_label_split(
            src_labels_dir=coco_dir / "labels" / "val2017",
            src_images_dir=coco_dir / "images" / "val2017",
            dst_labels_dir=out_dir / "labels" / "val2017_open",
            include_unknown=True,
            keep_empty_images=True,
        )
    else:
        raise ValueError("Specify either (--train-json, --val-json, --train-images, --val-images) or --coco-dir.")

    yaml_path = write_dataset_yaml(out_dir)
    print(f"[VOC-COCO T1] train: {train_stats}")
    print(f"[VOC-COCO T1] val (known): {val_known_stats}")
    print(f"[VOC-COCO T1] val (open 20+60): {val_open_stats}")
    print(f"[VOC-COCO T1] dataset YAML written to: {yaml_path}")


if __name__ == "__main__":
    main()
