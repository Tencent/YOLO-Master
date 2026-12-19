#!/usr/bin/env python3
"""Export ALL 1.67M OpenImages V7 human-verified GT boxes onto our 18,126-class Super-Ontology + build OpenGround-2.3M manifest.

Pure CPU (~3-4 min), zero GPU required:
  1. Maps all 601 boxable OpenImages classes from ``class_descriptions_boxable.csv`` onto
     ``super_ontology_20k_mclip2b.pt`` (preserving O365 0..364 & GoldG/OI/V3Det IDs).
  2. Streams ``train_bbox.csv`` (14.6M rows), filters out group/inside boxes (IsGroupOf/IsInside),
     deduplicates per-image boxes, and writes 2-hex-sharded YOLO GT files under
     ``<out-dir>/oi_full_gt_labels/<id[:2]>/<ImageID>.txt`` (avoids 1.67M files in one directory).
  3. Builds the deterministic ``openground_2m3_images.txt`` manifest combining ALL 1,743,042 local
     OpenImages V7 images + 600,469 Objects365v1 images = 2,343,511 unique physical images.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import re
import time

import torch
import torch.nn.functional as F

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
    s = name.strip()
    s = re.sub(r"\s*\(Object\)\s*", "", s, flags=re.IGNORECASE)
    s = s.replace("(", " ").replace(")", " ")
    return _SPACE_RE.sub(" ", s).strip().lower()


@torch.no_grad()
def _build_mid_to_cid(
    class_csv: Path,
    onto_names: list[str],
    onto_embs: torch.Tensor,
    ts_model: str,
    o365_thr: float = 0.93,
    base_thr: float = 0.92,
) -> dict[str, int]:
    """Map OpenImages MID (/m/...) -> canonical Super-Ontology class ID."""
    import clip

    norm_to_id = {_norm_key(n): i for i, n in enumerate(onto_names)}
    mid_to_cid: dict[str, int] = {}
    to_encode: list[tuple[str, str]] = []
    n_drop = 0

    with class_csv.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2 or row[0] == "LabelName":
                continue
            mid, disp = row[0].strip(), row[1].strip()
            cname = _clean_oi_name(disp)
            if cname in _DROP_OI_ABSTRACT:
                n_drop += 1
                continue
            nk = _norm_key(cname)
            if nk in norm_to_id:
                mid_to_cid[mid] = norm_to_id[nk]
            else:
                to_encode.append((mid, cname))

    if to_encode:
        ts_enc = torch.jit.load(ts_model, map_location="cpu")
        ts_enc.eval()
        E_onto = F.normalize(onto_embs.float(), dim=-1)
        E_o365 = E_onto[:365]
        for s0 in range(0, len(to_encode), 64):
            chunk = to_encode[s0 : s0 + 64]
            acc = None
            for tmpl in PROMPT_TEMPLATES:
                texts = [tmpl.format(cn.replace("_", " ").replace("/", " or ")) for _, cn in chunk]
                toks = clip.tokenize(texts, truncate=True)
                feat = F.normalize(ts_enc(toks).float(), dim=-1)
                acc = feat if acc is None else (acc + feat)
            q = F.normalize(acc / float(len(PROMPT_TEMPLATES)), dim=-1)
            s_o365, i_o365 = (q @ E_o365.T).max(dim=1)
            s_all, i_all = (q @ E_onto.T).max(dim=1)
            for (mid, _), so, io, sa, ia in zip(
                chunk, s_o365.tolist(), i_o365.tolist(), s_all.tolist(), i_all.tolist()
            ):
                if so >= o365_thr:
                    mid_to_cid[mid] = int(io)
                elif sa >= base_thr:
                    mid_to_cid[mid] = int(ia)

    print(
        f"[OI-FullGT] Mapped {len(mid_to_cid)}/601 OpenImages MIDs onto {len(onto_names):,}-class Super-Ontology "
        f"(dropped {n_drop} abstract parents).",
        flush=True,
    )
    return mid_to_cid


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Export all 1.67M OpenImages human GT boxes + OpenGround-2.3M manifest.")
    parser.add_argument(
        "--oi-root",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/public_data/openimages_v7"),
    )
    parser.add_argument(
        "--o365-train-txt",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/o365_v1_yolo/train.txt"),
    )
    parser.add_argument(
        "--ontology-proto",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_20k_mclip2b.pt"),
    )
    parser.add_argument("--ts-model", type=str, default="/comp_robot/home/xu.lin/workspaces/YOLO-Master/mobileclip2_b.ts")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/openground_2m3"),
    )
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Super-Ontology & map 601 OpenImages MIDs
    blob = torch.load(args.ontology_proto, map_location="cpu", weights_only=False)
    onto_names = [str(n) for n in blob["names"]]
    onto_embs = blob["embeddings"].float()
    mid_to_cid = _build_mid_to_cid(
        args.oi_root / "metadata/class_descriptions_boxable.csv",
        onto_names=onto_names,
        onto_embs=onto_embs,
        ts_model=args.ts_model,
    )

    # 2. Index all 1.74M local OpenImages image paths (from existing manifest if present, else scan train_0..f)
    old_oi_manifest = Path("/comp_robot/home/xu.lin/datasets/openground_1m7/openimages_all_1m7.txt")
    if old_oi_manifest.exists():
        oi_paths = [p.strip() for p in old_oi_manifest.read_text(encoding="utf-8").splitlines() if p.strip()]
    else:
        img_root = args.oi_root / "images"
        subdirs = sorted([d for d in img_root.iterdir() if d.is_dir() and d.name.startswith("train_")])
        oi_paths = []
        for sd in subdirs:
            for entry in os.scandir(sd):
                if entry.is_file() and entry.name.lower().endswith((".jpg", ".jpeg", ".png")):
                    oi_paths.append(entry.path)
        oi_paths.sort()
    local_oi_ids = {Path(p).stem for p in oi_paths}
    print(f"[OI-FullGT] Local OpenImages indexed: {len(oi_paths):,} images ({time.time()-t0:.1f}s)", flush=True)

    # 3. Build unified OpenGround-2.3M manifest (OpenImages 1.74M + O365v1 600K)
    o365_paths = [p.strip() for p in args.o365_train_txt.read_text(encoding="utf-8").splitlines() if p.strip()]
    manifest_2m3 = args.out_dir / "openground_2m3_images.txt"
    manifest_2m3.write_text("\n".join(oi_paths + o365_paths) + "\n", encoding="utf-8")
    print(
        f"[OI-FullGT] Wrote OpenGround-2.3M manifest: {len(oi_paths):,} OI + {len(o365_paths):,} O365 "
        f"= {len(oi_paths) + len(o365_paths):,} images -> {manifest_2m3}",
        flush=True,
    )

    # 4. Stream train_bbox.csv (14.6M rows) and write 2-hex-sharded YOLO GT files
    gt_root = args.out_dir / "oi_full_gt_labels"
    for hx in range(256):
        (gt_root / f"{hx:02x}").mkdir(parents=True, exist_ok=True)

    bbox_csv = args.oi_root / "annotations/bbox/train_bbox.csv"
    print(f"[OI-FullGT] Streaming {bbox_csv}...", flush=True)

    by_img: dict[str, list[str]] = {}
    rows_seen = 0
    boxes_kept = 0
    with bbox_csv.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        # ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside,...
        idx_id = header.index("ImageID")
        idx_lbl = header.index("LabelName")
        idx_x1 = header.index("XMin")
        idx_x2 = header.index("XMax")
        idx_y1 = header.index("YMin")
        idx_y2 = header.index("YMax")
        idx_grp = header.index("IsGroupOf")
        idx_ins = header.index("IsInside")

        for row in reader:
            rows_seen += 1
            if rows_seen % 3_000_000 == 0:
                print(
                    f"  streamed {rows_seen:,} rows -> {len(by_img):,} imgs, {boxes_kept:,} clean GT boxes ({time.time()-t0:.1f}s)",
                    flush=True,
                )
            if row[idx_grp] == "1" or row[idx_ins] == "1":
                continue
            img_id = row[idx_id]
            if img_id not in local_oi_ids:
                continue
            cid = mid_to_cid.get(row[idx_lbl])
            if cid is None:
                continue
            x1 = max(0.0, min(float(row[idx_x1]), 1.0))
            x2 = max(0.0, min(float(row[idx_x2]), 1.0))
            y1 = max(0.0, min(float(row[idx_y1]), 1.0))
            y2 = max(0.0, min(float(row[idx_y2]), 1.0))
            nw, nh = x2 - x1, y2 - y1
            if nw <= 1e-4 or nh <= 1e-4:
                continue
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            by_img.setdefault(img_id, []).append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            boxes_kept += 1

    print(
        f"[OI-FullGT] Parsed {rows_seen:,} rows -> {len(by_img):,} annotated imgs, {boxes_kept:,} clean human GT boxes. "
        f"Writing 2-hex-sharded files ({args.workers} threads)...",
        flush=True,
    )

    def _write_img(item: tuple[str, list[str]]) -> int:
        img_id, lines = item
        sub = img_id[:2].lower()
        p = gt_root / sub / f"{img_id}.txt"
        # Quick dedup preserving order
        uniq = list(dict.fromkeys(lines))
        p.write_text("\n".join(uniq) + "\n", encoding="utf-8")
        return len(uniq)

    written_boxes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for nb in pool.map(_write_img, by_img.items()):
            written_boxes += nb

    print(
        f"[OI-FullGT] DONE in {(time.time()-t0)/60:.1f} min! "
        f"Wrote {len(by_img):,} human GT files ({written_boxes:,} dedup boxes) -> {gt_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
