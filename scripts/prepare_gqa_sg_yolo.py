"""Convert GQA Scene Graphs (Visual Genome dense object boxes) to Ultralytics YOLO format.

Reads ``train_sceneGraphs.json`` and ``val_sceneGraphs.json`` directly from ``sceneGraphs.zip``,
filters categories by minimum box count (default ``>= 10`` to drop rare typos), writes YOLO
label files and ``gqa_sg.yaml``, and emits ``gqa_categories.json`` compatible with
``scripts/encode_clip_prototypes.py``.

Example:
    python scripts/prepare_gqa_sg_yolo.py \
        --sg-zip /comp_robot/home/xu.lin/public_data/GQA/raw/sceneGraphs.zip \
        --img-dir /comp_robot/home/xu.lin/datasets/gqa_sg_yolo/images \
        --out-dir /comp_robot/home/xu.lin/datasets/gqa_sg_yolo
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path


def _write_split(
    sg: dict,
    img_dir: Path,
    labels_dir: Path,
    name_to_idx: dict[str, int],
    list_file: Path,
) -> dict[str, int]:
    """Convert one GQA scene graph split into YOLO label files + image list."""
    labels_dir.mkdir(parents=True, exist_ok=True)
    kept_paths: list[str] = []
    total_boxes = 0

    for img_id, info in sg.items():
        w = float(info.get("width", 0))
        h = float(info.get("height", 0))
        if w <= 1.0 or h <= 1.0:
            continue
        img_path = img_dir / f"{img_id}.jpg"
        if not img_path.exists():
            continue

        lines: list[str] = []
        for obj in info.get("objects", {}).values():
            name = obj.get("name", "").strip().lower()
            cid = name_to_idx.get(name)
            if cid is None:
                continue
            bx = float(obj.get("x", 0))
            by = float(obj.get("y", 0))
            bw = float(obj.get("w", 0))
            bh = float(obj.get("h", 0))
            if bw <= 1.0 or bh <= 1.0:
                continue
            x1 = max(0.0, min(bx, w))
            y1 = max(0.0, min(by, h))
            x2 = max(0.0, min(bx + bw, w))
            y2 = max(0.0, min(by + bh, h))
            nw = (x2 - x1) / w
            nh = (y2 - y1) / h
            if nw <= 1e-4 or nh <= 1e-4:
                continue
            cx = (x1 + x2) * 0.5 / w
            cy = (y1 + y2) * 0.5 / h
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        if not lines:
            continue
        (labels_dir / f"{img_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        kept_paths.append(str(img_path.resolve()))
        total_boxes += len(lines)

    list_file.write_text("\n".join(kept_paths) + "\n", encoding="utf-8")
    return {"images_total": len(sg), "images_kept": len(kept_paths), "boxes": total_boxes}


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Convert GQA Scene Graphs to YOLO format.")
    parser.add_argument("--sg-zip", type=Path, required=True)
    parser.add_argument("--img-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-boxes", type=int, default=10, help="Minimum train boxes per category.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.sg_zip, "r") as zf:
        train_sg = json.loads(zf.read("train_sceneGraphs.json"))
        val_sg = json.loads(zf.read("val_sceneGraphs.json"))

    counts: Counter[str] = Counter()
    for info in train_sg.values():
        for obj in info.get("objects", {}).values():
            name = obj.get("name", "").strip().lower()
            if name:
                counts[name] += 1

    kept_names = sorted(name for name, cnt in counts.items() if cnt >= args.min_boxes)
    name_to_idx = {name: idx for idx, name in enumerate(kept_names)}

    # Write COCO-compatible categories JSON for encode_clip_prototypes.py
    cats_json = {"categories": [{"id": idx, "name": name} for idx, name in enumerate(kept_names)]}
    cats_path = args.out_dir / "gqa_categories.json"
    cats_path.write_text(json.dumps(cats_json), encoding="utf-8")

    # Ultralytics maps .../images/<id>.jpg -> .../labels/<id>.txt automatically
    labels_dir = args.img_dir.parent / "labels"
    train_stats = _write_split(train_sg, args.img_dir, labels_dir, name_to_idx, args.out_dir / "train.txt")
    val_stats = _write_split(val_sg, args.img_dir, labels_dir, name_to_idx, args.out_dir / "val.txt")

    yaml_lines = [
        f"path: {args.out_dir.resolve()}",
        "train: train.txt",
        "val: val.txt",
        f"nc: {len(kept_names)}",
        "names:",
    ]
    for idx, name in enumerate(kept_names):
        safe = name.replace('"', '\\"')
        yaml_lines.append(f'  {idx}: "{safe}"')
    yaml_path = args.out_dir / "gqa_sg.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    print(f"[GQA-SG] Categories kept (>={args.min_boxes} boxes): {len(kept_names)} / {len(counts)}")
    print(f"[GQA-SG] train: {train_stats}")
    print(f"[GQA-SG] val:   {val_stats}")
    print(f"[GQA-SG] YAML:  {yaml_path}")
    print(f"[GQA-SG] Cats:  {cats_path}")


if __name__ == "__main__":
    main()
