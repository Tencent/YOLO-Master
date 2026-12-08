#!/usr/bin/env python3
"""Convert official MDETR/GLIP/YOLOE GoldG JSONs (GQA/VG + Flickr30k) into YOLO format and merge with O365v1.

Reads:
  1. ``final_mixed_train_no_coco.json`` (46,380 VG/GQA images, 3.68M grounded phrase boxes)
  2. ``final_flickr_separateGT_train.json`` (29,783 Flickr30k images, 640K grounded phrase boxes)

Extracts clean open-vocabulary noun phrases via ``tokens_positive`` spans, deduplicates per-image
``(phrase, bbox)`` pairs across multi-caption entries, merges exact overlapping names with
Objects365v1 (preserving O365 class IDs ``0..364`` untouched), and writes a unified
``o365_goldg_joint.yaml`` + ``joint_categories.json`` for ``MobileCLIP2-B`` encoding and
Dynamic Batch Vocabulary training (``--dynamic-vocab 128``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

_ARTICLE_RE = re.compile(r"^(a|an|the)\s+")
_SPACE_RE = re.compile(r"\s+")


def _clean_phrase(caption: str, tokens_positive: list[list[int]]) -> str:
    """Extract and normalize a grounded phrase from ``caption`` using ``tokens_positive`` spans."""
    parts = [caption[s:e].strip() for s, e in tokens_positive if 0 <= s < e <= len(caption)]
    phrase = " ".join(p for p in parts if p).lower().strip(" .,;:!?\"'()-")
    phrase = _SPACE_RE.sub(" ", phrase)
    phrase = _ARTICLE_RE.sub("", phrase).strip()
    if len(phrase) < 2 or len(phrase) > 64:
        return ""
    return phrase


def _norm_key(name: str) -> str:
    """Normalize category name for exact case-insensitive merging with O365v1."""
    return _SPACE_RE.sub(" ", name.strip().lower().replace("_", " "))


def _collect_goldg_boxes(
    json_path: Path,
    img_dir: Path,
) -> tuple[dict[str, tuple[Path, int, int, list[tuple[str, float, float, float, float]]]], Counter[str]]:
    """Parse one MDETR/GLIP GoldG JSON into per-image deduplicated ``(phrase, cx, cy, nw, nh)``."""
    print(f"[GoldG] Loading {json_path.name}...")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    img_meta: dict[int, tuple[str, int, int, str]] = {}
    for im in data["images"]:
        w = int(float(im["width"]))
        h = int(float(im["height"]))
        if w <= 1 or h <= 1:
            continue
        img_meta[int(im["id"])] = (str(im["file_name"]), w, h, str(im.get("caption", "")))

    # Group by file_name (multiple caption entries share the same physical image)
    by_file: dict[str, tuple[Path, int, int, dict[tuple[str, int, int, int, int], tuple[str, float, float, float, float]]]] = {}
    phrase_counts: Counter[str] = Counter()
    missing_imgs = 0
    seen_missing: set[str] = set()

    for ann in data["annotations"]:
        meta = img_meta.get(int(ann["image_id"]))
        if meta is None:
            continue
        fname, w, h, caption = meta
        tp = ann.get("tokens_positive")
        if not tp:
            continue
        phrase = _clean_phrase(caption, tp)
        if not phrase:
            continue

        if fname not in by_file:
            if fname in seen_missing:
                continue
            p = img_dir / fname
            if not p.exists():
                seen_missing.add(fname)
                missing_imgs += 1
                continue
            by_file[fname] = (p.resolve(), w, h, {})

        bx, by, bw, bh = [float(v) for v in ann["bbox"]]
        if bw <= 1.0 or bh <= 1.0:
            continue
        x1 = max(0.0, min(bx, float(w)))
        y1 = max(0.0, min(by, float(h)))
        x2 = max(0.0, min(bx + bw, float(w)))
        y2 = max(0.0, min(by + bh, float(h)))
        nw = (x2 - x1) / float(w)
        nh = (y2 - y1) / float(h)
        if nw <= 1e-4 or nh <= 1e-4:
            continue
        cx = (x1 + x2) * 0.5 / float(w)
        cy = (y1 + y2) * 0.5 / float(h)

        # Quantize box to 1e-3 for clean deduplication across overlapping captions
        dedup_key = (phrase, int(cx * 1000), int(cy * 1000), int(nw * 1000), int(nh * 1000))
        box_map = by_file[fname][3]
        if dedup_key not in box_map:
            box_map[dedup_key] = (phrase, cx, cy, nw, nh)
            phrase_counts[phrase] += 1

    out = {fn: (p, w, h, list(bmap.values())) for fn, (p, w, h, bmap) in by_file.items() if bmap}
    total_boxes = sum(len(v[3]) for v in out.values())
    print(
        f"[GoldG] {json_path.name}: {len(out):,} images ({missing_imgs} missing), "
        f"{total_boxes:,} dedup boxes, {len(phrase_counts):,} unique phrases."
    )
    return out, phrase_counts


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Build official O365v1 + GoldG (GQA/VG + Flickr30k) YOLO dataset.")
    parser.add_argument("--o365-dir", type=Path, default=Path("/comp_robot/home/xu.lin/datasets/o365_v1_yolo"))
    parser.add_argument(
        "--mixed-json",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/goldg_annotations/final_mixed_train_no_coco.json"),
    )
    parser.add_argument(
        "--vg-img-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/gqa_sg_yolo/images"),
    )
    parser.add_argument(
        "--flickr-json",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/goldg_annotations/final_flickr_separateGT_train.json"),
    )
    parser.add_argument(
        "--flickr-img-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/goldg_annotations/flickr30k-images"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/o365_goldg_joint"),
    )
    parser.add_argument("--min-phrase-boxes", type=int, default=5, help="Minimum GoldG boxes per phrase.")
    parser.add_argument("--goldg-repeat", type=int, default=2, help="Repeat factor for GoldG images vs O365.")
    args = parser.parse_args()

    # 1. Load O365v1 classes (0..364 untouched)
    o365_cfg = yaml.safe_load((args.o365_dir / "objects365_v1.yaml").read_text(encoding="utf-8"))
    joint_names = [o365_cfg["names"][i] for i in range(int(o365_cfg["nc"]))]
    norm_to_id: dict[str, int] = {_norm_key(n): i for i, n in enumerate(joint_names)}

    # 2. Parse GoldG sources
    sources: list[tuple[str, dict[str, tuple[Path, int, int, list[tuple[str, float, float, float, float]]]]]] = []
    total_counts: Counter[str] = Counter()

    if args.mixed_json.exists() and args.vg_img_dir.exists():
        vg_data, vg_counts = _collect_goldg_boxes(args.mixed_json, args.vg_img_dir)
        sources.append(("vg", vg_data))
        total_counts.update(vg_counts)

    if args.flickr_json.exists() and args.flickr_img_dir.exists():
        fl_data, fl_counts = _collect_goldg_boxes(args.flickr_json, args.flickr_img_dir)
        sources.append(("flickr", fl_data))
        total_counts.update(fl_counts)

    if not sources:
        raise FileNotFoundError("No GoldG JSON + image directory pairs found.")

    # 3. Build unified vocabulary (O365 0..364 + GoldG phrases >= min_phrase_boxes)
    kept_phrases = sorted(p for p, c in total_counts.items() if c >= args.min_phrase_boxes)
    n_merged = 0
    for phrase in kept_phrases:
        k = _norm_key(phrase)
        if k in norm_to_id:
            n_merged += 1
        else:
            norm_to_id[k] = len(joint_names)
            joint_names.append(phrase)

    print(
        f"[O365+GoldG] Unified vocab nc={len(joint_names):,} "
        f"(O365=365, GoldG_merged={n_merged:,}, GoldG_new={len(joint_names) - 365:,})"
    )

    # 4. Write GoldG symlinks + YOLO labels under out_dir/goldg/{images,labels}
    img_out = args.out_dir / "goldg" / "images"
    lbl_out = args.out_dir / "goldg" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    goldg_train_paths: list[str] = []
    written_boxes = 0
    for prefix, src_map in sources:
        for fname, (src_path, _, _, boxes) in src_map.items():
            lines: list[str] = []
            for phrase, cx, cy, nw, nh in boxes:
                cid = norm_to_id.get(_norm_key(phrase))
                if cid is not None:
                    lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            if not lines:
                continue
            stem = f"{prefix}_{Path(fname).stem}"
            dst_img = img_out / f"{stem}.jpg"
            if not dst_img.exists() and not dst_img.is_symlink():
                os.symlink(src_path, dst_img)
            (lbl_out / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            goldg_train_paths.append(str(dst_img.absolute()))
            written_boxes += len(lines)

    o365_train_paths = [
        p.strip() for p in (args.o365_dir / "train.txt").read_text(encoding="utf-8").splitlines() if p.strip()
    ]
    joint_train = o365_train_paths + goldg_train_paths * max(1, args.goldg_repeat)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train.txt").write_text("\n".join(joint_train) + "\n", encoding="utf-8")

    cats_json = {"categories": [{"id": idx, "name": name} for idx, name in enumerate(joint_names)]}
    cats_path = args.out_dir / "joint_categories.json"
    cats_path.write_text(json.dumps(cats_json), encoding="utf-8")

    yaml_lines = [
        f"path: {args.out_dir.resolve()}",
        "train: train.txt",
        f"val: {(args.o365_dir / 'val.txt').resolve()}",
        f"nc: {len(joint_names)}",
        "names:",
    ]
    for idx, name in enumerate(joint_names):
        safe = name.replace('"', '\\"')
        yaml_lines.append(f'  {idx}: "{safe}"')
    yaml_path = args.out_dir / "o365_goldg_joint.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    print(
        f"[O365+GoldG] Done! GoldG imgs={len(goldg_train_paths):,} ({written_boxes:,} boxes), "
        f"Joint train={len(joint_train):,} (O365={len(o365_train_paths):,} + {args.goldg_repeat}x GoldG)"
    )
    print(f"[O365+GoldG] YAML: {yaml_path}")
    print(f"[O365+GoldG] Cats: {cats_path}")


if __name__ == "__main__":
    main()
