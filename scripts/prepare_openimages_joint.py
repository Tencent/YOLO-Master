#!/usr/bin/env python3
"""Merge O365v1 + Denoised 3x GoldG + OpenImages V7 (300K rare-prioritized imgs) on shared MobileCLIP2-B hypersphere.

Non-destructive:
  - Preserves O365v1 (0..364) and Denoised GoldG (365..9473) IDs & files 100% untouched.
  - Encodes the 601 OpenImages V7 class names with MobileCLIP2-B (runs in ~8s on CPU, zero GPU required).
  - Anchors OpenImages classes via exact match / cosine similarity (O365 >= 0.93, GoldG >= 0.90)
    and appends genuinely novel fine-grained OpenImages classes (e.g. Accordion, Alpaca, Armadillo,
    Artichoke, Banjo, Woodpecker, Wok, ...) cleanly at the end of the vocabulary.
  - Uses a single directory symlink for OpenImages images (zero 300K-symlink inode overhead) and writes
    remapped, deduplicated YOLO labels in parallel under ``out_dir/openimages/labels/train/``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re

import torch
import torch.nn.functional as F
import yaml

PROMPT_TEMPLATES: list[str] = [
    "a photo of a {}.",
    "a {}.",
    "a photo of the {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
    "a close-up photo of a {}.",
    "an image of a {}.",
]

_SPACE_RE = re.compile(r"\s+")
# Ultra-abstract OpenImages taxonomic parent boxes that sit redundantly on top of fine-grained objects
_DROP_OI_ABSTRACT: set[str] = {
    "mammal",
    "carnivore",
    "invertebrate",
    "land vehicle",
    "fashion accessory",
    "sports equipment",
    "office supplies",
    "personal care",
    "baked goods",
    "fast food",
    "human body",
}


def _norm_key(name: str) -> str:
    return _SPACE_RE.sub(" ", name.strip().lower().replace("_", " "))


def _clean_oi_name(name: str) -> str:
    """Clean OpenImages category display name (e.g. 'Ball (Object)' -> 'ball')."""
    s = name.strip()
    s = re.sub(r"\s*\(Object\)\s*", "", s, flags=re.IGNORECASE)
    s = s.replace("(", " ").replace(")", " ")
    s = _SPACE_RE.sub(" ", s).strip().lower()
    return s


def _clean_category_name(name: str) -> str:
    """Match ``scripts/encode_clip_prototypes.py`` formatting."""
    return name.replace("_", " ").replace("/", " or ").strip()


@torch.no_grad()
def _encode_names_mclip(names: list[str], ts_model: str, device: str = "cpu") -> torch.Tensor:
    """Encode category names with 7-template MobileCLIP2-B prompt ensemble (CPU-safe)."""
    import clip

    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    ts_enc = torch.jit.load(ts_model, map_location=dev)
    ts_enc.eval()
    out = []
    batch_size = 64
    for start in range(0, len(names), batch_size):
        chunk = names[start : start + batch_size]
        chunk_acc = None
        for tmpl in PROMPT_TEMPLATES:
            texts = [tmpl.format(_clean_category_name(n)) for n in chunk]
            tokens = clip.tokenize(texts, truncate=True).to(dev)
            feat = F.normalize(ts_enc(tokens).float(), dim=-1)
            chunk_acc = feat if chunk_acc is None else (chunk_acc + feat)
        out.append(F.normalize(chunk_acc / float(len(PROMPT_TEMPLATES)), dim=-1).cpu())
    return torch.cat(out, dim=0)


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Build O365v1 + Denoised 3x GoldG + OpenImages V7 joint dataset.")
    parser.add_argument(
        "--base-yaml",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/o365_goldg_denoised_3x/o365_goldg_denoised_3x.yaml"),
    )
    parser.add_argument(
        "--base-proto",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/clip_prototypes/o365_goldg_denoised_3x_mclip2b.pt"),
    )
    parser.add_argument(
        "--base-train-txt",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/o365_goldg_denoised_3x/train_3x.txt"),
    )
    parser.add_argument(
        "--oi-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/openimages_v7_yolo"),
    )
    parser.add_argument(
        "--ts-model",
        type=str,
        default="/comp_robot/home/xu.lin/workspaces/YOLO-Master/mobileclip2_b.ts",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/o365_goldg_oi_joint"),
    )
    parser.add_argument(
        "--proto-out",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/clip_prototypes/o365_goldg_oi_joint_mclip2b.pt"),
    )
    parser.add_argument("--o365-sim-thr", type=float, default=0.93)
    parser.add_argument("--goldg-sim-thr", type=float, default=0.90)
    parser.add_argument("--oi-repeat", type=int, default=1)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu", help="Default cpu so active GPU training is never disturbed.")
    args = parser.parse_args()

    # 1. Load base (O365 + Denoised GoldG) vocabulary and prototypes
    base_cfg = yaml.safe_load(args.base_yaml.read_text(encoding="utf-8"))
    base_nc = int(base_cfg["nc"])
    joint_names = [str(base_cfg["names"][i]) for i in range(base_nc)]
    base_blob = torch.load(args.base_proto, map_location="cpu", weights_only=False)
    base_embs = F.normalize(base_blob["embeddings"].float(), dim=-1)
    assert base_embs.shape[0] == base_nc, f"Proto rows {base_embs.shape[0]} != YAML nc {base_nc}"
    norm_to_id = {_norm_key(n): i for i, n in enumerate(joint_names)}

    # 2. Load & encode OpenImages V7 classes
    oi_cfg = yaml.safe_load((args.oi_dir / "openimages_v7.yaml").read_text(encoding="utf-8"))
    oi_nc = int(oi_cfg["nc"])
    oi_raw_names = [str(oi_cfg["names"][i]) for i in range(oi_nc)]
    oi_clean_names = [_clean_oi_name(n) for n in oi_raw_names]
    print(f"[OI-Joint] Base nc={base_nc:,}; encoding {oi_nc} OpenImages classes on {args.device}...", flush=True)
    oi_embs = _encode_names_mclip(oi_clean_names, ts_model=args.ts_model, device=args.device)

    # 3. Map each OpenImages class -> O365 / GoldG / New ID (or drop abstract taxonomy parent)
    E_o365 = base_embs[:365]
    E_gg = base_embs[365:]
    sim_o365 = oi_embs @ E_o365.T
    sim_gg = oi_embs @ E_gg.T

    oi_remap: dict[int, int] = {}
    new_embs: list[torch.Tensor] = []
    n_drop, n_exact, n_o365, n_gg, n_new = 0, 0, 0, 0, 0
    sample_o365, sample_gg, sample_new = [], [], []

    for oi_id, cname in enumerate(oi_clean_names):
        if cname in _DROP_OI_ABSTRACT:
            n_drop += 1
            continue
        nk = _norm_key(cname)
        if nk in norm_to_id:
            oi_remap[oi_id] = norm_to_id[nk]
            n_exact += 1
            continue
        best_o365_s, best_o365_i = sim_o365[oi_id].max(dim=0)
        if float(best_o365_s.item()) >= args.o365_sim_thr:
            tgt = int(best_o365_i.item())
            oi_remap[oi_id] = tgt
            n_o365 += 1
            if len(sample_o365) < 10:
                sample_o365.append((cname, joint_names[tgt], round(float(best_o365_s.item()), 3)))
            continue
        best_gg_s, best_gg_i = sim_gg[oi_id].max(dim=0)
        if float(best_gg_s.item()) >= args.goldg_sim_thr:
            tgt = 365 + int(best_gg_i.item())
            oi_remap[oi_id] = tgt
            n_gg += 1
            if len(sample_gg) < 10:
                sample_gg.append((cname, joint_names[tgt], round(float(best_gg_s.item()), 3)))
            continue
        new_cid = len(joint_names)
        joint_names.append(cname)
        norm_to_id[nk] = new_cid
        new_embs.append(oi_embs[oi_id])
        oi_remap[oi_id] = new_cid
        n_new += 1
        if len(sample_new) < 20:
            sample_new.append(cname)

    joint_embs = torch.cat([base_embs] + ([torch.stack(new_embs, dim=0)] if new_embs else []), dim=0)
    print(
        f"[OI-Joint] Vocab merged: base={base_nc:,} + OI_new={n_new} -> final nc={len(joint_names):,} "
        f"(exact={n_exact}, anchored_o365={n_o365}, anchored_gg={n_gg}, dropped_abstract={n_drop})",
        flush=True,
    )
    print(f"[OI-Joint] Sample OI->O365: {sample_o365[:8]}", flush=True)
    print(f"[OI-Joint] Sample OI->GG:   {sample_gg[:8]}", flush=True)
    print(f"[OI-Joint] Sample OI new:   {sample_new[:15]}", flush=True)

    # 4. Symlink openimages/images dir once & remap 300K OpenImages YOLO labels in parallel
    oi_out_root = args.out_dir / "openimages"
    oi_img_link = oi_out_root / "images"
    oi_lbl_train_out = oi_out_root / "labels" / "train"
    oi_lbl_train_out.mkdir(parents=True, exist_ok=True)
    if not oi_img_link.exists() and not oi_img_link.is_symlink():
        os.symlink((args.oi_dir / "images").resolve(), oi_img_link)

    src_oi_paths = [
        p.strip() for p in (args.oi_dir / "train.txt").read_text(encoding="utf-8").splitlines() if p.strip()
    ]
    src_oi_lbl_dir = args.oi_dir / "labels" / "train"
    dst_oi_img_dir = (oi_img_link / "train").absolute()

    def _remap_one(src_img_str: str) -> tuple[str | None, int]:
        fname = Path(src_img_str).name
        stem = Path(fname).stem
        src_lbl = src_oi_lbl_dir / f"{stem}.txt"
        if not src_lbl.exists():
            return None, 0
        dedup: dict[tuple[int, int, int, int, int], str] = {}
        for line in src_lbl.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            old_cid = int(float(parts[0]))
            new_cid = oi_remap.get(old_cid)
            if new_cid is None:
                continue
            cx, cy, nw, nh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            dkey = (new_cid, int(cx * 1000), int(cy * 1000), int(nw * 1000), int(nh * 1000))
            if dkey not in dedup:
                dedup[dkey] = f"{new_cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
        if not dedup:
            return None, 0
        (oi_lbl_train_out / f"{stem}.txt").write_text("\n".join(dedup.values()) + "\n", encoding="utf-8")
        return str(dst_oi_img_dir / fname), len(dedup)

    print(f"[OI-Joint] Remapping {len(src_oi_paths):,} OpenImages labels ({args.workers} threads)...", flush=True)
    oi_train_paths: list[str] = []
    oi_boxes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for img_path, nb in pool.map(_remap_one, src_oi_paths):
            if img_path is not None:
                oi_train_paths.append(img_path)
                oi_boxes += nb

    # 5. Write unified train.txt, YAML, JSON, and MobileCLIP2-B prototypes
    base_train_paths = [
        p.strip() for p in args.base_train_txt.read_text(encoding="utf-8").splitlines() if p.strip()
    ]
    joint_train = base_train_paths + oi_train_paths * max(1, args.oi_repeat)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train.txt").write_text("\n".join(joint_train) + "\n", encoding="utf-8")

    cats_json = {"categories": [{"id": idx, "name": name} for idx, name in enumerate(joint_names)]}
    (args.out_dir / "joint_categories.json").write_text(json.dumps(cats_json), encoding="utf-8")

    yaml_lines = [
        f"path: {args.out_dir.resolve()}",
        "train: train.txt",
        f"val: {base_cfg['val']}",
        f"nc: {len(joint_names)}",
        "names:",
    ]
    for idx, name in enumerate(joint_names):
        safe = name.replace("\\", "\\\\").replace('"', '\\"')
        yaml_lines.append(f'  {idx}: "{safe}"')
    yaml_path = args.out_dir / "o365_goldg_oi_joint.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    args.proto_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embeddings": joint_embs.float(),
            "names": joint_names,
            "cat_ids": list(range(len(joint_names))),
            "frequencies": [""] * len(joint_names),
            "clip_model": args.ts_model,
        },
        args.proto_out,
    )
    print(
        f"[OI-Joint] DONE! OI kept={len(oi_train_paths):,} imgs ({oi_boxes:,} dedup boxes) | "
        f"Joint train={len(joint_train):,} (Base={len(base_train_paths):,} + {args.oi_repeat}x OI) | "
        f"Unique physical imgs~={len(set(base_train_paths)) + len(oi_train_paths):,}",
        flush=True,
    )
    print(f"[OI-Joint] YAML:  {yaml_path}", flush=True)
    print(f"[OI-Joint] Proto: {args.proto_out} {tuple(joint_embs.shape)}", flush=True)


if __name__ == "__main__":
    main()
