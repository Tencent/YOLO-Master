"""Build a zero-duplication Joint Objects365v1 + GQA-SG dataset for open-vocabulary pretraining.

Keeps Objects365v1 class IDs 0..364 intact (so all 600K O365 label files are reused untouched),
merges exact case-insensitive overlapping GQA category names into those 0..364 IDs, appends
GQA-only categories as 365..Nc-1, remaps only the 74K GQA label files, and writes a unified
``o365_gqa_joint.yaml`` + ``joint_categories.json`` for MobileCLIP2-B encoding.

Example:
    python scripts/prepare_o365_gqa_joint.py \
        --o365-dir /comp_robot/home/xu.lin/datasets/o365_v1_yolo \
        --gqa-dir /comp_robot/home/xu.lin/datasets/gqa_sg_yolo \
        --out-dir /comp_robot/home/xu.lin/datasets/o365_gqa_joint \
        --gqa-repeat 2
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml


def _norm_name(name: str) -> str:
    """Normalize category name for exact case-insensitive merging."""
    return " ".join(name.strip().lower().replace("_", " ").split())


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Build Joint Objects365v1 + GQA-SG YOLO dataset.")
    parser.add_argument("--o365-dir", type=Path, required=True)
    parser.add_argument("--gqa-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gqa-repeat", type=int, default=2, help="Repeat factor for GQA train images.")
    args = parser.parse_args()

    o365_cfg = yaml.safe_load((args.o365_dir / "objects365_v1.yaml").read_text(encoding="utf-8"))
    gqa_cfg = yaml.safe_load((args.gqa_dir / "gqa_sg.yaml").read_text(encoding="utf-8"))

    o365_names = [o365_cfg["names"][i] for i in range(int(o365_cfg["nc"]))]
    gqa_names = [gqa_cfg["names"][i] for i in range(int(gqa_cfg["nc"]))]

    joint_names = list(o365_names)
    norm_to_joint: dict[str, int] = {_norm_name(n): i for i, n in enumerate(joint_names)}

    gqa_to_joint: dict[int, int] = {}
    n_merged = 0
    for gid, gname in enumerate(gqa_names):
        key = _norm_name(gname)
        if key in norm_to_joint:
            gqa_to_joint[gid] = norm_to_joint[key]
            n_merged += 1
        else:
            new_id = len(joint_names)
            joint_names.append(gname)
            norm_to_joint[key] = new_id
            gqa_to_joint[gid] = new_id

    # Remap GQA label files into out_dir/gqa_remapped/{images,labels}
    gqa_remap_dir = args.out_dir / "gqa_remapped"
    remap_img_link = gqa_remap_dir / "images"
    remap_lbl_dir = gqa_remap_dir / "labels"
    remap_lbl_dir.mkdir(parents=True, exist_ok=True)
    if remap_img_link.is_symlink() or remap_img_link.exists():
        remap_img_link.unlink()
    os.symlink((args.gqa_dir / "images").resolve(), remap_img_link)

    gqa_train_paths = [p.strip() for p in (args.gqa_dir / "train.txt").read_text(encoding="utf-8").splitlines() if p.strip()]
    remapped_gqa_paths: list[str] = []
    for p_str in gqa_train_paths:
        stem = Path(p_str).stem
        src_lbl = args.gqa_dir / "labels" / f"{stem}.txt"
        if not src_lbl.exists():
            continue
        out_lines = []
        for raw in src_lbl.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if len(parts) < 5:
                continue
            gid = int(parts[0])
            jid = gqa_to_joint[gid]
            out_lines.append(f"{jid} " + " ".join(parts[1:5]))
        if not out_lines:
            continue
        (remap_lbl_dir / f"{stem}.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        remapped_gqa_paths.append(str((remap_img_link / f"{stem}.jpg").absolute()))

    o365_train_paths = [
        p.strip() for p in (args.o365_dir / "train.txt").read_text(encoding="utf-8").splitlines() if p.strip()
    ]
    joint_train = o365_train_paths + remapped_gqa_paths * max(1, args.gqa_repeat)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train.txt").write_text("\n".join(joint_train) + "\n", encoding="utf-8")

    # Categories JSON for MobileCLIP encoding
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
    yaml_path = args.out_dir / "o365_gqa_joint.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    print(
        f"[O365+GQA Joint] nc={len(joint_names)} (O365=365, GQA_merged={n_merged}, GQA_new={len(joint_names)-365})"
    )
    print(
        f"[O365+GQA Joint] train images={len(joint_train)} "
        f"(O365={len(o365_train_paths)} + {args.gqa_repeat}x GQA={len(remapped_gqa_paths)})"
    )
    print(f"[O365+GQA Joint] YAML={yaml_path}")


if __name__ == "__main__":
    main()
