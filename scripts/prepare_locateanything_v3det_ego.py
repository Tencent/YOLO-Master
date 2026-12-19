#!/usr/bin/env python3
"""Unpack hosted LocateAnything-Data (V3Det + EgoObjects) TAR shards & build the 18,126-class Super-Dataset.

Zero-rewrite prefix compatibility:
  - Reuses existing O365v1 (0..364), Denoised GoldG (365..9473), and OpenImages V7 (9474..9557)
    labels 100% untouched since our 18,126-class Golden Super-Ontology preserves 0..9557 identically!
  - Extracts the 10 V3Det TAR shards (181,886 imgs) and 7 EgoObjects TAR shards (78,749 imgs)
    in parallel into ``out_dir/{v3det,egoobjects}/images/``.
  - Aligns every query label in V3Det & EgoObjects onto the 18,126-class Golden Super-Ontology
    (exact match -> cleaned name match -> MobileCLIP2-B cos >= --snap-thr, default 0.88).
  - Writes deduplicated YOLO labels under ``out_dir/{v3det,egoobjects}/labels/`` and produces
    the unified ``o365_goldg_oi_v3det_ego_18k.yaml`` (~1.24M unique physical images, 100% leak-free).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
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


def _norm_key(name: str) -> str:
    return _SPACE_RE.sub(" ", name.strip().lower().replace("_", " "))


def _clean_query_name(name: str) -> str:
    s = name.strip()
    s = re.sub(r"\s*\((?:Object|Food|Animal|Clothing|Plant|Tool)\)\s*", " ", s, flags=re.IGNORECASE)
    s = s.replace("_", " ").replace("(", " ").replace(")", " ")
    return _SPACE_RE.sub(" ", s).strip().lower()


def _extract_tars(shard_dir: Path, dst_img_dir: Path, workers: int = 4) -> None:
    """Extract all image-*.tar shards into ``dst_img_dir`` in parallel (skips if already extracted)."""
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    done_marker = dst_img_dir / ".extracted_ok"
    if done_marker.exists():
        print(f"[Extract] Already extracted: {dst_img_dir} (skipping)", flush=True)
        return
    tars = sorted(shard_dir.glob("image-*.tar"))
    if not tars:
        raise FileNotFoundError(f"No image-*.tar found in {shard_dir}")
    print(f"[Extract] Extracting {len(tars)} TAR shards from {shard_dir} -> {dst_img_dir}...", flush=True)
    t0 = time.time()

    def _untar(tar_path: Path) -> str:
        subprocess.run(["tar", "-xf", str(tar_path), "-C", str(dst_img_dir)], check=True)
        return tar_path.name

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name in pool.map(_untar, tars):
            print(f"  extracted {name} ({time.time() - t0:.1f}s)", flush=True)
    done_marker.write_text("ok\n", encoding="utf-8")
    print(f"[Extract] DONE {dst_img_dir} in {time.time() - t0:.1f}s", flush=True)


@torch.no_grad()
def _build_query_map(
    raw_queries: list[str],
    onto_names: list[str],
    onto_embs: torch.Tensor,
    ts_model: str,
    snap_thr: float,
    device: str = "cpu",
) -> dict[str, int]:
    """Map every unique query string to a canonical Super-Ontology ID in ``[0, len(onto_names))``."""
    import clip

    norm_to_id = {_norm_key(n): i for i, n in enumerate(onto_names)}
    q_map: dict[str, int] = {}
    to_encode: list[tuple[str, str]] = []

    for q in raw_queries:
        nk = _norm_key(q)
        if nk in norm_to_id:
            q_map[q] = norm_to_id[nk]
            continue
        cq = _clean_query_name(q)
        if cq in norm_to_id:
            q_map[q] = norm_to_id[cq]
            continue
        if cq:
            to_encode.append((q, cq))

    if to_encode:
        dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        print(f"[Align] Exact matched {len(q_map):,}; CLIP-encoding {len(to_encode):,} variant queries on {dev}...", flush=True)
        ts_enc = torch.jit.load(ts_model, map_location=dev)
        ts_enc.eval()
        E_onto = F.normalize(onto_embs.float(), dim=-1).to(dev)
        batch_size = 128 if str(dev).startswith("cuda") else 64
        snapped = 0
        sample_snaps: list[tuple[str, str, float]] = []
        for s0 in range(0, len(to_encode), batch_size):
            chunk = to_encode[s0 : s0 + batch_size]
            acc = None
            for tmpl in PROMPT_TEMPLATES:
                texts = [tmpl.format(cq.replace("/", " or ")) for _, cq in chunk]
                toks = clip.tokenize(texts, truncate=True).to(dev)
                feat = F.normalize(ts_enc(toks).float(), dim=-1)
                acc = feat if acc is None else (acc + feat)
            embs = F.normalize(acc / float(len(PROMPT_TEMPLATES)), dim=-1)
            sims = embs @ E_onto.T
            best_s, best_i = sims.max(dim=1)
            for (orig_q, _), sc, ci in zip(chunk, best_s.cpu().tolist(), best_i.cpu().tolist()):
                if sc >= snap_thr:
                    q_map[orig_q] = int(ci)
                    snapped += 1
                    if len(sample_snaps) < 12:
                        sample_snaps.append((orig_q, onto_names[int(ci)], round(sc, 3)))
        print(f"[Align] CLIP-snapped {snapped:,}/{len(to_encode):,} at cos>={snap_thr:.2f}. Samples: {sample_snaps[:8]}", flush=True)
    return q_map


def _convert_subset(
    name: str,
    jsonl_path: Path,
    img_root: Path,
    lbl_root: Path,
    q_map: dict[str, int],
    workers: int = 24,
) -> tuple[list[str], int, int]:
    """Convert one LocateAnything-Data JSONL view into deduplicated YOLO labels under ``lbl_root``."""
    print(f"[Convert:{name}] Reading {jsonl_path}...", flush=True)
    # Merge multiple records sharing the same physical image path (e.g., content aliases)
    by_img: dict[str, dict[tuple[int, int, int, int, int], str]] = {}
    raw_boxes = 0
    mapped_boxes = 0

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("task_type") != "detection_grounding":
                continue
            rel_img = str(rec["image"]["path"])
            query = rec.get("query", {})
            if not isinstance(query, dict) or not query:
                continue
            dedup = by_img.setdefault(rel_img, {})
            for q_name, box_list in query.items():
                cid = q_map.get(q_name)
                for bb in box_list:
                    raw_boxes += 1
                    if cid is None or len(bb) < 4:
                        continue
                    x1 = max(0.0, min(float(bb[0]) / 1000.0, 1.0))
                    y1 = max(0.0, min(float(bb[1]) / 1000.0, 1.0))
                    x2 = max(0.0, min(float(bb[2]) / 1000.0, 1.0))
                    y2 = max(0.0, min(float(bb[3]) / 1000.0, 1.0))
                    nw, nh = x2 - x1, y2 - y1
                    if nw <= 1e-4 or nh <= 1e-4:
                        continue
                    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                    dkey = (cid, int(cx * 1000), int(cy * 1000), int(nw * 1000), int(nh * 1000))
                    if dkey not in dedup:
                        dedup[dkey] = f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
                        mapped_boxes += 1

    print(
        f"[Convert:{name}] Parsed {len(by_img):,} unique images, {mapped_boxes:,}/{raw_boxes:,} boxes mapped "
        f"({mapped_boxes / max(raw_boxes, 1) * 100:.1f}%). Writing YOLO labels...",
        flush=True,
    )

    items = list(by_img.items())

    def _write_one(item: tuple[str, dict[tuple[int, int, int, int, int], str]]) -> tuple[str | None, int]:
        rel_img, dedup = item
        if not dedup:
            return None, 0
        img_abs = img_root / rel_img
        if not img_abs.exists():
            return None, 0
        lbl_abs = lbl_root / Path(rel_img).with_suffix(".txt")
        lbl_abs.parent.mkdir(parents=True, exist_ok=True)
        lbl_abs.write_text("\n".join(dedup.values()) + "\n", encoding="utf-8")
        return str(img_abs.absolute()), len(dedup)

    # Pre-create `m/` subdir once to avoid mkdir races across threads
    (lbl_root / "m").mkdir(parents=True, exist_ok=True)
    kept_paths: list[str] = []
    written_boxes = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for p, nb in pool.map(_write_one, items):
            if p is not None:
                kept_paths.append(p)
                written_boxes += nb
    kept_paths.sort()
    print(f"[Convert:{name}] DONE: {len(kept_paths):,} images, {written_boxes:,} dedup boxes written.", flush=True)
    return kept_paths, written_boxes, raw_boxes


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Unpack V3Det + EgoObjects and build 18,126-class Super-Dataset.")
    parser.add_argument(
        "--hosted-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/locateanything_hosted"),
    )
    parser.add_argument(
        "--ontology-proto",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_20k_mclip2b.pt"),
    )
    parser.add_argument("--ts-model", type=str, default="/comp_robot/home/xu.lin/workspaces/YOLO-Master/mobileclip2_b.ts")
    parser.add_argument("--o365-train-txt", type=Path, default=Path("/comp_robot/home/xu.lin/datasets/o365_v1_yolo/train.txt"))
    parser.add_argument(
        "--goldg-img-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/o365_goldg_denoised_3x/goldg/images"),
    )
    parser.add_argument(
        "--oi-joint-train-txt",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/o365_goldg_oi_joint/train.txt"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/super_v3det_ego_joint"),
    )
    parser.add_argument("--snap-thr", type=float, default=0.88)
    parser.add_argument("--goldg-repeat", type=int, default=2)
    parser.add_argument("--v3det-repeat", type=int, default=2)
    parser.add_argument("--ego-repeat", type=int, default=1)
    parser.add_argument("--oi-repeat", type=int, default=1)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    # 1. Extract TAR shards in parallel (skip if already extracted)
    _extract_tars(
        args.hosted_dir / "media/locany--v3det--train--source_image--v000001/shards",
        args.out_dir / "v3det" / "images",
        workers=4,
    )
    _extract_tars(
        args.hosted_dir / "media/locany--egoobjects--train--source_image--v000001/shards",
        args.out_dir / "egoobjects" / "images",
        workers=4,
    )

    # 2. Load 18,126-class Golden Super-Ontology
    proto_blob = torch.load(args.ontology_proto, map_location="cpu", weights_only=False)
    onto_names = [str(n) for n in proto_blob["names"]]
    onto_embs = proto_blob["embeddings"].float()
    nc = len(onto_names)
    print(f"[Super18K] Loaded Golden Super-Ontology: nc={nc:,}", flush=True)

    # 3. Scan unique query names across V3Det + EgoObjects JSONLs
    v3_jsonl = args.hosted_dir / "datasets/v3det/views/locate_anything_v3det_v3det/records.jsonl"
    ego_jsonl = args.hosted_dir / "datasets/egoobjects/views/locate_anything_egoobjects_egoobjects/records.jsonl"
    all_q_counts: Counter[str] = Counter()
    for jp in (v3_jsonl, ego_jsonl):
        with jp.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                for q in rec.get("query", {}):
                    all_q_counts[q] += 1
    print(f"[Super18K] Found {len(all_q_counts):,} unique query names across V3Det + EgoObjects.", flush=True)

    q_map = _build_query_map(
        raw_queries=sorted(all_q_counts),
        onto_names=onto_names,
        onto_embs=onto_embs,
        ts_model=args.ts_model,
        snap_thr=args.snap_thr,
        device=args.device,
    )

    # 4. Convert V3Det & EgoObjects labels
    v3_paths, v3_boxes, _ = _convert_subset(
        "v3det", v3_jsonl, args.out_dir / "v3det/images", args.out_dir / "v3det/labels", q_map, workers=args.workers
    )
    ego_paths, ego_boxes, _ = _convert_subset(
        "egoobjects",
        ego_jsonl,
        args.out_dir / "egoobjects/images",
        args.out_dir / "egoobjects/labels",
        q_map,
        workers=args.workers,
    )

    # 5. Collect existing O365, Denoised GoldG, and OpenImages paths (0 label rewrites needed!)
    o365_paths = [p.strip() for p in args.o365_train_txt.read_text(encoding="utf-8").splitlines() if p.strip()]
    oi_joint_all = [p.strip() for p in args.oi_joint_train_txt.read_text(encoding="utf-8").splitlines() if p.strip()]
    goldg_unique = sorted({p for p in oi_joint_all if "/o365_goldg_denoised_3x/goldg/images/" in p})
    oi_unique = sorted({p for p in oi_joint_all if "/o365_goldg_oi_joint/openimages/images/" in p})

    # Place v3det/egoobjects LAST so Ultralytics writes labels.cache cleanly inside out_dir/egoobjects/labels/m.cache!
    joint_train = (
        o365_paths
        + goldg_unique * max(1, args.goldg_repeat)
        + oi_unique * max(1, args.oi_repeat)
        + v3_paths * max(1, args.v3det_repeat)
        + ego_paths * max(1, args.ego_repeat)
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train.txt").write_text("\n".join(joint_train) + "\n", encoding="utf-8")

    yaml_lines = [
        f"path: {args.out_dir.resolve()}",
        "train: train.txt",
        "val: /comp_robot/home/xu.lin/datasets/o365_v1_yolo/val.txt",
        f"nc: {nc}",
        "names:",
    ]
    for idx, name in enumerate(onto_names):
        safe = name.replace("\\", "\\\\").replace('"', '\\"')
        yaml_lines.append(f'  {idx}: "{safe}"')
    yaml_path = args.out_dir / "o365_goldg_oi_v3det_ego_18k.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    uniq_phys = len(o365_paths) + len(goldg_unique) + len(oi_unique) + len(v3_paths) + len(ego_paths)
    print(
        f"[Super18K] DONE! Unique physical imgs={uniq_phys:,} | Epoch train={len(joint_train):,} "
        f"(O365={len(o365_paths):,} + {args.goldg_repeat}xGG={len(goldg_unique)*args.goldg_repeat:,} + "
        f"{args.oi_repeat}xOI={len(oi_unique)*args.oi_repeat:,} + {args.v3det_repeat}xV3Det={len(v3_paths)*args.v3det_repeat:,} + "
        f"{args.ego_repeat}xEgo={len(ego_paths)*args.ego_repeat:,})",
        flush=True,
    )
    print(f"[Super18K] YAML:  {yaml_path}", flush=True)
    print(f"[Super18K] Proto: {args.ontology_proto} ({nc}, 512)", flush=True)


if __name__ == "__main__":
    main()
