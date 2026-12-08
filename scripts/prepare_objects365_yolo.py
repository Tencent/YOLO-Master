"""Convert Objects365v1 COCO-format JSON into a zero-duplication Ultralytics YOLO dataset.

Symlinks ``images/train`` and ``images/val`` to avoid duplicating ~100GB of JPEGs, maps
category IDs sorted by ``id`` to contiguous ``0..364`` (matching ``encode_clip_prototypes.py``),
and writes ``objects365_v1.yaml``.

Example:
    python scripts/prepare_objects365_yolo.py \\
        --o365-dir /comp_robot/home/xu.lin/public_data/objects365_v1/objects365 \\
        --out-dir  /comp_robot/home/xu.lin/datasets/o365_v1_yolo
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


def _ensure_symlink(src: Path, dst: Path) -> None:
    """Create or update symlink ``dst -> src``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return
        dst.unlink()
    os.symlink(src.resolve(), dst)


def _convert_split(
    ann_json: Path,
    img_link_dir: Path,
    dst_labels_dir: Path,
    cat_id_to_idx: dict[int, int],
    list_file: Path,
) -> dict[str, int]:
    """Convert one Objects365v1 split JSON to YOLO label files + image list."""
    dst_labels_dir.mkdir(parents=True, exist_ok=True)
    coco = json.loads(ann_json.read_text(encoding="utf-8"))

    anns_by_img: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        cid = int(ann["category_id"])
        if cid not in cat_id_to_idx:
            continue
        bx, by, bw, bh = ann["bbox"]
        if bw <= 0 or bh <= 0:
            continue
        anns_by_img[int(ann["image_id"])].append((cat_id_to_idx[cid], bx, by, bw, bh))

    img_paths: list[str] = []
    stats = {"images_total": 0, "images_kept": 0, "boxes": 0}

    for img in coco.get("images", []):
        stats["images_total"] += 1
        img_id = int(img["id"])
        w, h = float(img["width"]), float(img["height"])
        if w <= 0 or h <= 0:
            continue
        fname = Path(img["file_name"]).name
        img_full = img_link_dir / fname
        if not img_full.exists():
            continue

        boxes = anns_by_img.get(img_id, [])
        if not boxes:
            continue

        lines = []
        for cls_idx, bx, by, bw, bh in boxes:
            cx = min(max((bx + 0.5 * bw) / w, 0.0), 1.0)
            cy = min(max((by + 0.5 * bh) / h, 0.0), 1.0)
            nw = min(max(bw / w, 0.0), 1.0)
            nh = min(max(bh / h, 0.0), 1.0)
            lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        (dst_labels_dir / f"{Path(fname).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        img_paths.append(str(img_full))
        stats["images_kept"] += 1
        stats["boxes"] += len(lines)

    list_file.write_text("\n".join(img_paths) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    """CLI entrypoint for Objects365v1 YOLO conversion."""
    parser = argparse.ArgumentParser(description="Convert Objects365v1 JSON to Ultralytics YOLO format.")
    parser.add_argument("--o365-dir", type=Path, required=True, help="Unpacked objects365 directory.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output YOLO dataset directory.")
    args = parser.parse_args()

    o365 = args.o365_dir.resolve()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    train_json = o365 / "annotations" / "objects365_train.json"
    val_json = o365 / "annotations" / "objects365_val.json"
    cats = sorted(json.loads(val_json.read_text(encoding="utf-8"))["categories"], key=lambda c: int(c["id"]))
    cat_id_to_idx = {int(c["id"]): i for i, c in enumerate(cats)}
    names = [str(c["name"]) for c in cats]

    train_link = out / "images" / "train"
    val_link = out / "images" / "val"
    _ensure_symlink(o365 / "train", train_link)
    _ensure_symlink(o365 / "val", val_link)

    val_stats = _convert_split(val_json, val_link, out / "labels" / "val", cat_id_to_idx, out / "val.txt")
    print(f"[Objects365v1] val: {val_stats}", flush=True)
    train_stats = _convert_split(train_json, train_link, out / "labels" / "train", cat_id_to_idx, out / "train.txt")
    print(f"[Objects365v1] train: {train_stats}", flush=True)

    yaml_lines = [
        "# Objects365v1 (365 classes, contiguous 0..364 matching CLIP text prototypes)",
        f"path: {out}",
        "train: train.txt",
        "val: val.txt",
        f"nc: {len(names)}",
        "names:",
    ]
    for i, n in enumerate(names):
        safe_n = n.replace('"', "'")
        yaml_lines.append(f'  {i}: "{safe_n}"')
    yaml_path = out / "objects365_v1.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"[Objects365v1] YAML written to: {yaml_path}", flush=True)


if __name__ == "__main__":
    main()
