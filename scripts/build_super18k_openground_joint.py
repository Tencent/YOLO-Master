#!/usr/bin/env python3
"""Build the zero-duplicate, zero-leakage ``Super18K + OpenGround-2.3M`` joint training manifest for Ultra-v7.

Combines:
  1. All Stage-C-refined ``OpenGround-2.3M`` images (full 1.67M OpenImages V7 + 600K Objects365v1,
     each keeping 100% human GT fused with Florence-2-large 18K pseudo-boxes verified & WBF-refined
     by Ultra-v6).
  2. All non-overlapping high-precision human datasets from ``Super18K``:
     - Denoised GoldG (2x)
     - V3Det (2x, 13,204 fine-grained categories)
     - EgoObjects (1x, ego-centric indoor/kitchen objects)

Explicitly excludes the older un-enriched O365v1 & OpenImages entries from ``Super18K`` to avoid
duplicating images that already exist in upgraded form inside ``OpenGround-2.3M``, and verifies
zero COCO/LVIS/PACO leakage.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

_FORBIDDEN_TOKENS = ("coco2017", "coco/val2017", "coco/train2017", "lvis", "paco")


def classify_super18k_source(path_str: str) -> str:
    """Classify a Super18K image path into its source dataset tag."""
    low = path_str.lower()
    if "goldg" in low or "flickr" in low or "gqa" in low or "vg_" in low:
        return "goldg"
    if "v3det" in low:
        return "v3det"
    if "ego" in low:
        return "ego"
    if "o365" in low or "obj365" in low or "objects365" in low:
        return "o365"
    if "openimages" in low or "/oi_" in low or "oi_v7" in low:
        return "openimages"
    return "other"


def build_joint_manifest(
    openground_train_txt: Path,
    super18k_train_txt: Path,
    ontology_proto: Path,
    out_dir: Path,
    *,
    val_txt: str = "/comp_robot/home/xu.lin/datasets/o365_v1_yolo/val.txt",
    openground_repeat: int = 1,
    extra_goldg_repeat: int = 1,
    extra_v3det_repeat: int = 1,
    extra_ego_repeat: int = 1,
) -> tuple[Path, dict[str, int]]:
    """Create ``train.txt`` and ``super18k_openground_18k.yaml`` in ``out_dir``."""
    og_lines = [ln.strip() for ln in openground_train_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    s18_lines = [ln.strip() for ln in super18k_train_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]

    counts: Counter[str] = Counter()
    kept_non_overlap: list[str] = []
    og_stems = {Path(p).stem for p in og_lines}

    for p in s18_lines:
        src = classify_super18k_source(p)
        if src in {"o365", "openimages"}:
            counts[f"dropped_overlap_{src}"] += 1
            continue
        if Path(p).stem in og_stems:
            counts["dropped_overlap_stem"] += 1
            continue
        rep = 1
        if src == "goldg":
            rep = max(1, int(extra_goldg_repeat))
        elif src == "v3det":
            rep = max(1, int(extra_v3det_repeat))
        elif src == "ego":
            rep = max(1, int(extra_ego_repeat))
        for _ in range(rep):
            kept_non_overlap.append(p)
            counts[f"kept_{src}"] += 1

    joint: list[str] = []
    for _ in range(max(1, int(openground_repeat))):
        joint.extend(og_lines)
    counts["openground_entries"] = len(joint)
    counts["openground_unique"] = len(set(og_lines))
    joint.extend(kept_non_overlap)

    # Zero-shot purity guardrail: assert no COCO/LVIS/PACO paths leaked into joint manifest
    leaked = [p for p in joint if any(tok in p.lower() for tok in _FORBIDDEN_TOKENS)]
    if leaked:
        raise RuntimeError(f"Zero-shot purity violation! Found {len(leaked)} forbidden paths, e.g. {leaked[:3]}")

    counts["total_entries"] = len(joint)
    counts["unique_physical_imgs"] = len(set(joint))

    proto_blob = torch.load(ontology_proto, map_location="cpu", weights_only=False)
    onto_names: list[str] = [str(n) for n in proto_blob["names"]]
    nc = len(onto_names)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "train.txt"
    train_out.write_text("\n".join(joint) + "\n", encoding="utf-8")

    yaml_lines = [
        f"path: {out_dir.resolve()}",
        "train: train.txt",
        f"val: {val_txt}",
        f"nc: {nc}",
        "names:",
    ]
    for idx, name in enumerate(onto_names):
        safe = name.replace("\\", "\\\\").replace('"', '\\"')
        yaml_lines.append(f'  {idx}: "{safe}"')
    yaml_path = out_dir / "super18k_openground_18k.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return yaml_path, dict(counts)


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Build Super18K + OpenGround-2.3M joint dataset YAML for Ultra-v7.")
    parser.add_argument(
        "--openground-train",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/openground_2m3/openground_2m3_train.txt"),
    )
    parser.add_argument(
        "--super18k-train",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/super_v3det_ego_joint/train.txt"),
    )
    parser.add_argument(
        "--ontology-proto",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_20k_mclip2b.pt"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/super18k_openground_2m7"),
    )
    parser.add_argument("--val-txt", type=str, default="/comp_robot/home/xu.lin/datasets/o365_v1_yolo/val.txt")
    parser.add_argument("--openground-repeat", type=int, default=1)
    parser.add_argument("--extra-goldg-repeat", type=int, default=1)
    parser.add_argument("--extra-v3det-repeat", type=int, default=1)
    parser.add_argument("--extra-ego-repeat", type=int, default=1)
    args = parser.parse_args()

    yaml_path, stats = build_joint_manifest(
        openground_train_txt=args.openground_train,
        super18k_train_txt=args.super18k_train,
        ontology_proto=args.ontology_proto,
        out_dir=args.out_dir,
        val_txt=args.val_txt,
        openground_repeat=args.openground_repeat,
        extra_goldg_repeat=args.extra_goldg_repeat,
        extra_v3det_repeat=args.extra_v3det_repeat,
        extra_ego_repeat=args.extra_ego_repeat,
    )
    print(f"[Super18K+OpenGround-2.3M] Exported -> {yaml_path}")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v:,}")


if __name__ == "__main__":
    main()
