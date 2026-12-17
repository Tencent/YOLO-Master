#!/usr/bin/env python3
"""Local Cap2M Data Engine: Ontology-Controlled Florence-2-large Pseudo-Labeling on Local OpenImages/O365.

Two decoupled, resumable stages (zero env conflict, infinitely re-snappable):

  Stage A (``--stage extract``, run in ``/comp_robot/home/xu.lin/envs/lf/bin/python``):
    - Sharded multi-GPU bf16 batched ``Florence-2-large`` inference (``<DENSE_REGION_CAPTION>``,
      optional ``--also-od``) over all 1.74M local OpenImages V7 images (or any image list / dir).
    - Writes compact, append-resumable JSONL shards: ``shard_XX_of_NN.jsonl`` with
      ``{"img": path, "w": W, "h": H, "bboxes": [[x1,y1,x2,y2], ...], "labels": [str, ...]}``.

  Stage B (``--stage snap``, run in ``yolo_master_coco_venv``):
    - Linguistically cleans raw Florence-2 phrases (strip determiners/clauses/pronouns).
    - Batch-encodes unique phrases with ``MobileCLIP2-B`` (7-template ensemble) and snaps each
      region strictly onto our ~20K Golden Super-Ontology (``cos >= --snap-thr``, default 0.88).
    - Applies geometric quality filter (no degenerate tiny/full-image boxes), per-class NMS
      (IoU > 0.70), cross-class near-synonym duplicate suppression (IoU > 0.90 & cos > 0.85),
      and optional fusion with existing human-verified OpenImages GT labels (human GT always
      preserved; pseudo-boxes only fill missing objects with IoU < 0.65).
    - Exports YOLO labels + train list + dataset YAML ready for ``train_loop_probe.py``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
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
_LEADING_DET_RE = re.compile(
    r"^(?:a|an|the|this|that|these|those|some|any|many|several|few|more|most|much|"
    r"each|every|both|all|no|another|other|my|his|her|its|their|our|your|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
)
_COLLECTIVE_RE = re.compile(
    r"^(?:pair|pairs|group|groups|bunch|bunches|couple|couples|set|sets|row|rows|"
    r"line|lines|crowd|crowds|herd|herds|flock|flocks|pack|packs|cluster|clusters)\s+of\s+"
)
_CLAUSE_SPLIT_RE = re.compile(
    r"\s+(?:with|wearing|holding|carrying|who|which|that|"
    r"sitting|standing|walking|running|playing|eating|drinking|looking|facing|"
    r"smiling|pointing|riding|driving|jumping|lying|sleeping|talking|reading|"
    r"watching|working|leaning|hanging|flying|swimming|grazing|parked|placed|"
    r"covered|filled|attached|connected|mounted|surrounded|lined|"
    r"in front of|next to|on top of|behind|under|underneath|beside|near|"
    r"around|against|across|along|between|inside|outside|above|below|"
    r"on the|in the|at the|by the|of the|to the|from the)\b.*$"
)
_STOP_PHRASES: set[str] = {
    "who", "what", "which", "where", "when", "why", "how",
    "i", "me", "my", "we", "us", "our", "you", "your",
    "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
    "this", "that", "these", "those", "there", "here",
    "someone", "somebody", "anyone", "anybody", "everyone", "everybody", "nobody",
    "something", "anything", "everything", "nothing",
    "one", "ones", "other", "others", "another", "both", "all", "some", "many",
    "left", "right", "top", "bottom", "front", "back", "middle", "center", "side",
    "part", "parts", "area", "place", "spot", "thing", "things", "stuff",
    "background", "foreground", "scene", "view", "image", "photo", "picture",
}


def clean_phrase(raw: str, max_words: int = 4) -> str:
    """Linguistically denoise a raw Florence-2 dense region phrase into a concise object noun phrase."""
    phrase = raw.lower().strip(" .,;:!?\"'()-[]")
    phrase = _SPACE_RE.sub(" ", phrase)
    if not phrase:
        return ""
    for _ in range(4):
        prev = phrase
        phrase = _LEADING_DET_RE.sub("", phrase).strip()
        phrase = _COLLECTIVE_RE.sub("", phrase).strip()
        if phrase == prev:
            break
    phrase = _CLAUSE_SPLIT_RE.sub("", phrase).strip(" .,;:!?\"'()-[]")
    if phrase.endswith("'s"):
        phrase = phrase[:-2].strip()
    elif phrase.endswith("s'"):
        phrase = phrase[:-1].strip()
    phrase = _LEADING_DET_RE.sub("", phrase).strip(" .,;:!?\"'()-[]")
    phrase = _SPACE_RE.sub(" ", phrase)
    if len(phrase) < 2 or len(phrase) > 48 or phrase in _STOP_PHRASES:
        return ""
    words = phrase.split(" ")
    if len(words) > max_words or all(w in _STOP_PHRASES or w.isdigit() for w in words):
        return ""
    return phrase


def _collect_image_paths(img_list: Path | None, img_root: Path | None, max_images: int = 0) -> list[str]:
    """Collect deterministic sorted image list from either a text manifest or OpenImages shard directories."""
    paths: list[str] = []
    if img_list is not None and img_list.exists():
        paths = [line.strip() for line in img_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif img_root is not None and img_root.exists():
        # OpenImages V7 layout: train_0 .. train_f (or flat images)
        subdirs = sorted([d for d in img_root.iterdir() if d.is_dir() and d.name.startswith("train_")])
        if subdirs:
            for sd in subdirs:
                for entry in os.scandir(sd):
                    if entry.is_file() and entry.name.lower().endswith((".jpg", ".jpeg", ".png")):
                        paths.append(entry.path)
        else:
            for p in sorted(img_root.rglob("*.jpg")):
                paths.append(str(p))
        paths.sort()
    else:
        raise FileNotFoundError("Provide --img-list or --img-root pointing to existing images.")
    if max_images > 0:
        paths = paths[:max_images]
    return paths


def _run_extract_stage(args: argparse.Namespace) -> None:
    """Stage A: Sharded multi-GPU bf16 batched Florence-2-large dense region extraction."""
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoProcessor

    all_paths = _collect_image_paths(args.img_list, args.img_root, max_images=args.max_images)
    shard_paths = [p for i, p in enumerate(all_paths) if (i % args.num_shards) == args.shard_id]

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.raw_dir / f"shard_{args.shard_id:02d}_of_{args.num_shards:02d}.jsonl"

    # Resume support: skip already-extracted image paths in this shard
    done_set: set[str] = set()
    if out_jsonl.exists() and not args.overwrite:
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done_set.add(json.loads(line)["img"])
                except Exception:
                    continue
    todo_paths = [p for p in shard_paths if p not in done_set]
    print(
        f"[Florence2-Extract shard {args.shard_id}/{args.num_shards}] "
        f"total_shard={len(shard_paths):,}, already_done={len(done_set):,}, todo={len(todo_paths):,}",
        flush=True,
    )
    if not todo_paths:
        print(f"[Florence2-Extract shard {args.shard_id}] Nothing left to do!", flush=True)
        return

    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(args.florence_ckpt, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.florence_ckpt,
        trust_remote_code=True,
        dtype=dtype,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    # Compatibility shim for transformers >= 4.49 DynamicCache (enables 5.7x faster use_cache=True decoding)
    _orig_prep = model.language_model.prepare_inputs_for_generation

    def _patched_prep(decoder_input_ids: Any, past_key_values: Any = None, *p_args: Any, **p_kwargs: Any) -> Any:
        if (
            past_key_values is not None
            and hasattr(past_key_values, "get_seq_length")
            and past_key_values.get_seq_length() == 0
        ):
            past_key_values = None
        return _orig_prep(decoder_input_ids, past_key_values=past_key_values, *p_args, **p_kwargs)

    model.language_model.prepare_inputs_for_generation = _patched_prep

    class _ImgDataset(Dataset):
        def __init__(self, paths: list[str]) -> None:
            self.paths = paths

        def __len__(self) -> int:
            return len(self.paths)

        def __getitem__(self, idx: int) -> tuple[str, Any, int, int]:
            p = self.paths[idx]
            try:
                im = Image.open(p).convert("RGB")
                return p, im, im.width, im.height
            except Exception:
                return p, None, 0, 0

    def _collate(batch: list[tuple[str, Any, int, int]]) -> list[tuple[str, Any, int, int]]:
        return [x for x in batch if x[1] is not None]

    loader = DataLoader(
        _ImgDataset(todo_paths),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=_collate,
        prefetch_factor=2 if args.workers > 0 else None,
    )

    tasks = ["<DENSE_REGION_CAPTION>"]
    if args.also_od:
        tasks.append("<OD>")

    t0 = time.time()
    processed = 0
    total_raw_boxes = 0
    mode = "w" if args.overwrite else "a"

    with out_jsonl.open(mode, encoding="utf-8") as fout:
        for batch_idx, batch in enumerate(loader):
            if not batch:
                continue
            b_paths = [x[0] for x in batch]
            b_imgs = [x[1] for x in batch]
            b_wh = [(x[2], x[3]) for x in batch]

            per_img_boxes: list[list[list[float]]] = [[] for _ in batch]
            per_img_labels: list[list[str]] = [[] for _ in batch]

            for task in tasks:
                inputs = processor(text=[task] * len(b_imgs), images=b_imgs, return_tensors="pt").to(device)
                if dtype != torch.float32 and "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(dtype=dtype)
                with torch.inference_mode():
                    gen_ids = model.generate(
                        input_ids=inputs["input_ids"],
                        pixel_values=inputs["pixel_values"],
                        max_new_tokens=args.max_new_tokens,
                        num_beams=1,
                        do_sample=False,
                        use_cache=True,
                    )
                decoded = processor.batch_decode(gen_ids, skip_special_tokens=False)
                for i, (txt, (w, h)) in enumerate(zip(decoded, b_wh)):
                    try:
                        parsed = processor.post_process_generation(txt, task=task, image_size=(w, h))
                        payload = parsed.get(task, {})
                        bboxes = payload.get("bboxes", [])
                        labels = payload.get("labels", [])
                        for bb, lbl in zip(bboxes, labels):
                            per_img_boxes[i].append([round(float(v), 2) for v in bb])
                            per_img_labels[i].append(str(lbl))
                    except Exception:
                        continue

            for p, (w, h), bbs, lbls in zip(b_paths, b_wh, per_img_boxes, per_img_labels):
                rec = {"img": p, "w": w, "h": h, "bboxes": bbs, "labels": lbls}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total_raw_boxes += len(bbs)
            processed += len(batch)

            if (batch_idx + 1) % 20 == 0:
                fout.flush()
                dt = max(time.time() - t0, 1e-3)
                rate = processed / dt
                eta_h = (len(todo_paths) - processed) / max(rate, 1e-6) / 3600.0
                print(
                    f"[Shard {args.shard_id:02d}] {processed:,}/{len(todo_paths):,} imgs "
                    f"({rate:.1f} img/s, {total_raw_boxes / max(processed, 1):.1f} boxes/img, ETA={eta_h:.2f}h)",
                    flush=True,
                )

        fout.flush()
    dt = max(time.time() - t0, 1e-3)
    print(
        f"[Shard {args.shard_id:02d} DONE] {processed:,} imgs, {total_raw_boxes:,} raw boxes in {dt:.1f}s "
        f"({processed / dt:.1f} img/s) -> {out_jsonl}",
        flush=True,
    )


def _iou_xyxy(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between one xyxy box `[4]` and array `[M, 4]`."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a1 = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    a2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a1 + a2 - inter, 1e-9)


def _run_snap_stage(args: argparse.Namespace) -> None:
    """Stage B: Snap Florence-2 raw JSONL shards onto the ~20K Super-Ontology & export YOLO dataset."""
    import clip

    proto_blob = torch.load(args.ontology_proto, map_location="cpu", weights_only=False)
    onto_names: list[str] = [str(n) for n in proto_blob["names"]]
    onto_embs = F.normalize(proto_blob["embeddings"].float(), dim=-1)
    nc = len(onto_names)
    norm_to_id = {_SPACE_RE.sub(" ", n.strip().lower().replace("_", " ")): i for i, n in enumerate(onto_names)}

    shard_files = sorted(args.raw_dir.glob("shard_*.jsonl"))
    if not shard_files:
        raise FileNotFoundError(f"No shard_*.jsonl files found in {args.raw_dir}")

    # Pass 1: Collect unique cleaned phrases across all shards
    print(f"[Cap2M-Snap] Pass 1: Scanning {len(shard_files)} JSONL shards for unique phrases...", flush=True)
    phrase_counts: Counter[str] = Counter()
    total_records = 0
    for sf in shard_files:
        with sf.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                total_records += 1
                for raw_l in rec.get("labels", []):
                    cp = clean_phrase(raw_l, max_words=args.max_words)
                    if cp:
                        phrase_counts[cp] += 1
    print(
        f"[Cap2M-Snap] Scanned {total_records:,} images, {sum(phrase_counts.values()):,} clean mentions, "
        f"{len(phrase_counts):,} unique phrases.",
        flush=True,
    )

    # Encode only non-exact unique phrases with MobileCLIP2-B and snap onto Super-Ontology
    phrase_snap: dict[str, tuple[int, float]] = {}
    to_encode: list[str] = []
    for p in phrase_counts:
        if p in norm_to_id:
            phrase_snap[p] = (norm_to_id[p], 1.0)
        else:
            to_encode.append(p)

    dev = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    if to_encode:
        print(f"[Cap2M-Snap] Encoding {len(to_encode):,} novel phrases with {args.ts_model} on {dev}...", flush=True)
        ts_enc = torch.jit.load(args.ts_model, map_location=dev)
        ts_enc.eval()
        E_onto = onto_embs.to(dev)
        batch_size = 256 if str(dev).startswith("cuda") else 64
        with torch.no_grad():
            for s0 in range(0, len(to_encode), batch_size):
                chunk = to_encode[s0 : s0 + batch_size]
                acc = None
                for tmpl in PROMPT_TEMPLATES:
                    texts = [tmpl.format(n.replace("_", " ").replace("/", " or ")) for n in chunk]
                    toks = clip.tokenize(texts, truncate=True).to(dev)
                    feat = F.normalize(ts_enc(toks).float(), dim=-1)
                    acc = feat if acc is None else (acc + feat)
                q = F.normalize(acc / float(len(PROMPT_TEMPLATES)), dim=-1)
                sims = q @ E_onto.T
                best_s, best_i = sims.max(dim=1)
                for p, sc, ci in zip(chunk, best_s.cpu().tolist(), best_i.cpu().tolist()):
                    if sc >= args.snap_thr:
                        phrase_snap[p] = (int(ci), float(sc))

    accepted_mentions = sum(cnt for p, cnt in phrase_counts.items() if p in phrase_snap)
    print(
        f"[Cap2M-Snap] Snapped {len(phrase_snap):,}/{len(phrase_counts):,} unique phrases "
        f"(mention accept rate={accepted_mentions / max(sum(phrase_counts.values()), 1) * 100:.1f}% at cos>={args.snap_thr:.2f}).",
        flush=True,
    )

    # Pass 2: Write clean deduplicated YOLO labels + 2-char sharded image symlinks + Stage-C sidecar metadata
    img_out = args.out_dir / "openground" / "images"
    lbl_out = args.out_dir / "openground" / "labels"
    meta_dir = args.out_dir / "stage_b_meta"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    oi_gt_dir = args.oi_gt_label_dir if (args.oi_gt_label_dir and args.oi_gt_label_dir.exists()) else None
    o365_gt_dir = args.o365_gt_label_dir if (args.o365_gt_label_dir and args.o365_gt_label_dir.exists()) else None
    E_onto_cpu = onto_embs.numpy()

    def _find_gt_file(stem: str, img_str: str) -> Path | None:
        if o365_gt_dir is not None and ("o365" in img_str or stem.startswith("obj365_")):
            cand = o365_gt_dir / f"{stem}.txt"
            if cand.exists():
                return cand
        if oi_gt_dir is not None:
            cand_sharded = oi_gt_dir / stem[:2].lower() / f"{stem}.txt"
            if cand_sharded.exists():
                return cand_sharded
            cand_flat = oi_gt_dir / f"{stem}.txt"
            if cand_flat.exists():
                return cand_flat
        return None

    def _process_record(rec: dict[str, Any]) -> tuple[str | None, int, int, dict[str, Any] | None]:
        img_str = str(rec["img"])
        img_p = Path(img_str)
        w = float(rec.get("w", 0))
        h = float(rec.get("h", 0))
        if w <= 1.0 or h <= 1.0 or not img_p.exists():
            return None, 0, 0, None
        stem = img_p.stem
        sub2 = stem[-2:].lower() if stem.startswith("obj365_") else stem[:2].lower()

        # Load existing human-verified GT (O365v1 or full 1.67M OpenImages V7) — always kept 100% untouched!
        gt_boxes: list[tuple[int, float, float, float, float]] = []
        gt_file = _find_gt_file(stem, img_str)
        if gt_file is not None:
            for line in gt_file.read_text(encoding="utf-8").splitlines():
                ps = line.strip().split()
                if len(ps) >= 5:
                    gt_boxes.append((int(float(ps[0])), float(ps[1]), float(ps[2]), float(ps[3]), float(ps[4])))

        gt_xyxy = (
            np.array(
                [[cx - nw * 0.5, cy - nh * 0.5, cx + nw * 0.5, cy + nh * 0.5] for _, cx, cy, nw, nh in gt_boxes],
                dtype=np.float32,
            )
            if gt_boxes
            else np.zeros((0, 4), dtype=np.float32)
        )
        gt_cids = [c for c, *_ in gt_boxes]

        # Collect snapped Florence-2 candidate boxes
        cands: list[tuple[float, int, float, float, float, float]] = []
        for bb, raw_l in zip(rec.get("bboxes", []), rec.get("labels", [])):
            cp = clean_phrase(raw_l, max_words=args.max_words)
            snap = phrase_snap.get(cp)
            if snap is None:
                continue
            cid, score = snap
            x1 = max(0.0, min(float(bb[0]) / w, 1.0))
            y1 = max(0.0, min(float(bb[1]) / h, 1.0))
            x2 = max(0.0, min(float(bb[2]) / w, 1.0))
            y2 = max(0.0, min(float(bb[3]) / h, 1.0))
            nw, nh = x2 - x1, y2 - y1
            if nw < args.min_box_side or nh < args.min_box_side or (nw * nh) > args.max_box_area:
                continue
            cands.append((score, cid, x1, y1, x2, y2))

        # Sort by snap cosine score descending and apply class-aware + near-synonym NMS
        cands.sort(key=lambda x: -x[0])
        kept_pseudo: list[tuple[int, float, float, float, float, float]] = []
        kept_xyxy: list[np.ndarray] = []
        kept_cids: list[int] = []

        for score, cid, x1, y1, x2, y2 in cands:
            box_arr = np.array([x1, y1, x2, y2], dtype=np.float32)
            # Check overlap against existing human GT (skip if duplicating same/similar GT object)
            if gt_xyxy.shape[0] > 0:
                ious_gt = _iou_xyxy(box_arr, gt_xyxy)
                dup_gt = False
                for g_idx in np.where(ious_gt >= 0.65)[0]:
                    gcid = gt_cids[int(g_idx)]
                    if gcid == cid or float(np.dot(E_onto_cpu[cid], E_onto_cpu[gcid])) >= 0.82:
                        dup_gt = True
                        break
                if dup_gt:
                    continue
            # Check overlap against already kept pseudo boxes
            if kept_xyxy:
                ious_p = _iou_xyxy(box_arr, np.stack(kept_xyxy, axis=0))
                dup_p = False
                for p_idx in np.where(ious_p >= 0.70)[0]:
                    pcid = kept_cids[int(p_idx)]
                    if pcid == cid:
                        dup_p = True
                        break
                    if ious_p[int(p_idx)] >= 0.90 and float(np.dot(E_onto_cpu[cid], E_onto_cpu[pcid])) >= 0.85:
                        dup_p = True
                        break
                if dup_p:
                    continue
            kept_xyxy.append(box_arr)
            kept_cids.append(cid)
            kept_pseudo.append((cid, (x1 + x2) * 0.5, (y1 + y2) * 0.5, x2 - x1, y2 - y1, float(score)))

        if not gt_boxes and not kept_pseudo:
            return None, 0, 0, None

        dst_img_dir = img_out / sub2
        dst_lbl_dir = lbl_out / sub2
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        dst_img = dst_img_dir / f"{stem}{img_p.suffix.lower()}"
        dst_lbl = dst_lbl_dir / f"{stem}.txt"
        if not dst_img.exists() and not dst_img.is_symlink():
            try:
                os.symlink(img_p.resolve(), dst_img)
            except FileExistsError:
                pass
        lines = [f"{c} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}" for c, cx, cy, nw, nh in gt_boxes]
        lines.extend(f"{c} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}" for c, cx, cy, nw, nh, _ in kept_pseudo)
        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

        meta_rec = {
            "img": str(dst_img.absolute()),
            "lbl": str(dst_lbl.absolute()),
            "gt": [[c, round(cx, 6), round(cy, 6), round(nw, 6), round(nh, 6)] for c, cx, cy, nw, nh in gt_boxes],
            "pseudo": [
                [c, round(cx, 6), round(cy, 6), round(nw, 6), round(nh, 6), round(sc, 4)]
                for c, cx, cy, nw, nh, sc in kept_pseudo
            ],
        }
        return str(dst_img.absolute()), len(gt_boxes), len(kept_pseudo), meta_rec

    train_paths: list[str] = []
    n_gt_tot, n_pseudo_tot = 0, 0
    meta_jsonl = meta_dir / "records.jsonl"
    # Stream shard by shard to keep peak RAM low even at 2.34M images!
    with meta_jsonl.open("w", encoding="utf-8") as mf:
        for sf in shard_files:
            shard_recs: list[dict[str, Any]] = []
            with sf.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        shard_recs.append(json.loads(line))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for p, ng, nps, mrec in pool.map(_process_record, shard_recs):
                    if p is not None and mrec is not None:
                        train_paths.append(p)
                        n_gt_tot += ng
                        n_pseudo_tot += nps
                        mf.write(json.dumps(mrec) + "\n")
            print(
                f"  [Snap] Finished {sf.name}: cumulative imgs={len(train_paths):,}, "
                f"human_GT={n_gt_tot:,}, pseudo={n_pseudo_tot:,}",
                flush=True,
            )
    train_paths.sort()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "openground_2m3_train.txt").write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    yaml_lines = [
        f"path: {args.out_dir.resolve()}",
        "train: openground_2m3_train.txt",
        "val: /comp_robot/home/xu.lin/datasets/o365_v1_yolo/val.txt",
        f"nc: {nc}",
        "names:",
    ]
    for idx, name in enumerate(onto_names):
        safe = name.replace("\\", "\\\\").replace('"', '\\"')
        yaml_lines.append(f'  {idx}: "{safe}"')
    yaml_path = args.out_dir / "openground_2m3.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(
        f"[OpenGround-2.3M Snap DONE] Exported {len(train_paths):,} images | "
        f"human_GT={n_gt_tot:,} + florence2_pseudo={n_pseudo_tot:,} "
        f"({(n_gt_tot + n_pseudo_tot) / max(len(train_paths), 1):.2f} boxes/img) -> {yaml_path}",
        flush=True,
    )


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="OpenGround-2.3M: Ontology-Controlled Florence-2-large Pseudo-Labeling Engine.")
    parser.add_argument("--stage", type=str, required=True, choices=["extract", "snap"])
    parser.add_argument("--florence-ckpt", type=str, default="/comp_robot/home/xu.lin/ckpts/Florence-2-large")
    parser.add_argument("--img-list", type=Path, default=Path("/comp_robot/home/xu.lin/datasets/openground_2m3/openground_2m3_images.txt"))
    parser.add_argument("--img-root", type=Path, default=Path("/comp_robot/home/xu.lin/public_data/openimages_v7/images"))
    parser.add_argument("--raw-dir", type=Path, default=Path("/comp_robot/home/xu.lin/datasets/openground_2m3/raw_florence2"))
    parser.add_argument("--out-dir", type=Path, default=Path("/comp_robot/home/xu.lin/datasets/openground_2m3"))
    parser.add_argument("--ontology-proto", type=Path, default=Path("/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_20k_mclip2b.pt"))
    parser.add_argument("--ts-model", type=str, default="/comp_robot/home/xu.lin/workspaces/YOLO-Master/mobileclip2_b.ts")
    parser.add_argument("--oi-gt-label-dir", type=Path, default=Path("/comp_robot/home/xu.lin/datasets/openground_2m3/oi_full_gt_labels"))
    parser.add_argument("--o365-gt-label-dir", type=Path, default=Path("/vepfs_comp_robot/comp_robot/home/xu.lin/datasets/o365_v1_yolo/labels/train"))
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--also-od", action="store_true", help="Also run <OD> task in addition to <DENSE_REGION_CAPTION>.")
    parser.add_argument("--max-images", type=int, default=0, help="Optional global image limit (0 = all 1.74M images).")
    parser.add_argument("--snap-thr", type=float, default=0.88, help="Min MobileCLIP2-B cosine similarity to keep a snapped pseudo-box.")
    parser.add_argument("--max-words", type=int, default=4)
    parser.add_argument("--min-box-side", type=float, default=0.012)
    parser.add_argument("--max-box-area", type=float, default=0.92)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.stage == "extract":
        _run_extract_stage(args)
    else:
        _run_snap_stage(args)


if __name__ == "__main__":
    main()
