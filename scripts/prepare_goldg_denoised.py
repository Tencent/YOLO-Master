#!/usr/bin/env python3
"""Build a denoised, CLIP-clustered, 3x-balanced O365v1 + GoldG YOLO dataset + MobileCLIP2-B prototypes.

Addresses the two root causes of late-epoch LVIS overfitting observed on raw 7x 45K-phrase GoldG:
  1. Phrase-noise memorization & false-negative BCE penalty across 45,216 redundant caption fragments
     (e.g., "zebra with its head down", "zebra standing", "zebras", "who", "what").
  2. Excessive 7x GoldG repetition (~70 passes over the same 76K images in 10 epochs).

Pipeline:
  1. Parse official MDETR/GLIP GoldG JSONs (VG/GQA + Flickr30k) and normalize phrases:
     - strip leading determiners/quantifiers/possessives/collective quantifiers
     - strip trailing prepositional/participial caption clauses
     - drop non-visual pronouns and pure spatial/filler words
     - enforce concise noun phrases (1..4 words)
  2. Encode unique candidate phrases (>= --min-raw-boxes) using the exact same 7-template
     MobileCLIP2-B prompt ensemble as ``scripts/encode_clip_prototypes.py``.
  3. Hyperspherical synonym clustering (frequency-ordered greedy merge):
     - Anchor near-identical phrases to Objects365v1 classes ``0..364`` (cos >= --o365-sim-thr).
     - Cluster remaining GoldG phrases into canonical representatives (cos >= --goldg-sim-thr).
     - Keep clusters with >= --min-cluster-boxes total unique boxes.
  4. Deduplicate per-image ``(new_cid, quantized_box)`` after remapping, write YOLO labels,
     build ``O365 + 3x GoldG`` training list, YAML, ``joint_categories.json``, and exact
     ``MobileCLIP2-B`` text prototype tensor ``.pt``.
"""

from __future__ import annotations

import argparse
from collections import Counter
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
_LEADING_DET_RE = re.compile(
    r"^(?:a|an|the|this|that|these|those|some|any|many|several|few|more|most|much|"
    r"each|every|both|all|no|another|other|my|his|her|its|their|our|your|"
    r"one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
)
_COLLECTIVE_RE = re.compile(
    r"^(?:pair|pairs|group|groups|bunch|bunches|couple|couples|set|sets|row|rows|"
    r"line|lines|crowd|crowds|herd|herds|flock|flocks|pack|packs|cluster|clusters|"
    r"collection|series|number|variety|assortment|lot|lots|part|parts)\s+of\s+"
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
    "one", "ones", "other", "others", "another", "each other",
    "themselves", "himself", "herself", "itself", "myself", "yourself",
    "both", "all", "some", "many", "few", "several", "none", "more", "most",
    "left", "right", "top", "bottom", "front", "back", "middle", "center", "side", "sides",
    "part", "parts", "area", "place", "spot", "thing", "things", "stuff",
    "way", "time", "day", "kind", "sort", "lot", "bit", "rest", "half", "end",
    "pair", "couple", "group", "groups", "row", "line", "set", "bunch",
    "background", "foreground", "scene", "view", "image", "photo",
}


def _norm_key(name: str) -> str:
    """Normalize category name for exact case-insensitive lookup."""
    return _SPACE_RE.sub(" ", name.strip().lower().replace("_", " "))


def _clean_category_name(name: str) -> str:
    """Match ``scripts/encode_clip_prototypes.py`` category formatting."""
    return name.replace("_", " ").replace("/", " or ").strip()


def _clean_phrase_denoised(caption: str, tokens_positive: list[list[int]], max_words: int = 4) -> str:
    """Extract and aggressively denoise a GoldG grounded noun phrase."""
    parts = [caption[s:e].strip() for s, e in tokens_positive if 0 <= s < e <= len(caption)]
    phrase = " ".join(p for p in parts if p).lower().strip(" .,;:!?\"'()-[]")
    phrase = _SPACE_RE.sub(" ", phrase)
    if not phrase:
        return ""

    # Iteratively strip leading determiners/quantifiers and collective prefixes
    for _ in range(4):
        prev = phrase
        phrase = _LEADING_DET_RE.sub("", phrase).strip()
        phrase = _COLLECTIVE_RE.sub("", phrase).strip()
        if phrase == prev:
            break

    # Strip trailing clauses/modifiers (preserves leading compounds like "dining table", "sleeping bag")
    phrase = _CLAUSE_SPLIT_RE.sub("", phrase).strip(" .,;:!?\"'()-[]")

    # Strip trailing possessives
    if phrase.endswith("'s"):
        phrase = phrase[:-2].strip()
    elif phrase.endswith("s'"):
        phrase = phrase[:-1].strip()

    # Re-strip leading determiners if exposed
    phrase = _LEADING_DET_RE.sub("", phrase).strip(" .,;:!?\"'()-[]")
    phrase = _SPACE_RE.sub(" ", phrase)

    if len(phrase) < 2 or len(phrase) > 48:
        return ""
    if phrase in _STOP_PHRASES:
        return ""
    words = phrase.split(" ")
    if len(words) > max_words:
        return ""
    if all(w in _STOP_PHRASES or w.isdigit() for w in words):
        return ""
    return phrase


def _collect_goldg_boxes(
    json_path: Path,
    img_dir: Path,
    max_words: int = 4,
) -> tuple[dict[str, tuple[Path, int, int, list[tuple[str, float, float, float, float]]]], Counter[str]]:
    """Parse one MDETR/GLIP GoldG JSON into per-image deduplicated denoised boxes."""
    print(f"[GoldG-Denoised] Loading {json_path.name}...", flush=True)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    img_meta: dict[int, tuple[str, int, int, str]] = {}
    for im in data["images"]:
        w = int(float(im["width"]))
        h = int(float(im["height"]))
        if w <= 1 or h <= 1:
            continue
        img_meta[int(im["id"])] = (str(im["file_name"]), w, h, str(im.get("caption", "")))

    by_file: dict[str, tuple[Path, int, int, dict[tuple[str, int, int, int, int], tuple[str, float, float, float, float]]]] = {}
    phrase_counts: Counter[str] = Counter()
    missing_imgs = 0
    seen_missing: set[str] = set()
    dropped_phrases = 0

    for ann in data["annotations"]:
        meta = img_meta.get(int(ann["image_id"]))
        if meta is None:
            continue
        fname, w, h, caption = meta
        tp = ann.get("tokens_positive")
        if not tp:
            continue
        phrase = _clean_phrase_denoised(caption, tp, max_words=max_words)
        if not phrase:
            dropped_phrases += 1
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

        dedup_key = (phrase, int(cx * 1000), int(cy * 1000), int(nw * 1000), int(nh * 1000))
        box_map = by_file[fname][3]
        if dedup_key not in box_map:
            box_map[dedup_key] = (phrase, cx, cy, nw, nh)
            phrase_counts[phrase] += 1

    out = {fn: (p, w, h, list(bmap.values())) for fn, (p, w, h, bmap) in by_file.items() if bmap}
    total_boxes = sum(len(v[3]) for v in out.values())
    print(
        f"[GoldG-Denoised] {json_path.name}: {len(out):,} images ({missing_imgs} missing), "
        f"{total_boxes:,} clean boxes ({dropped_phrases:,} noisy/clause boxes dropped), "
        f"{len(phrase_counts):,} unique phrases.",
        flush=True,
    )
    return out, phrase_counts


@torch.no_grad()
def _encode_names_mclip(names: list[str], ts_model: str, device: str = "cuda") -> torch.Tensor:
    """Encode category names with 7-template MobileCLIP2-B prompt ensemble."""
    import clip

    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    ts_enc = torch.jit.load(ts_model, map_location=dev)
    ts_enc.eval()
    out = []
    batch_size = 256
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
    parser = argparse.ArgumentParser(description="Build denoised 3x O365v1 + GoldG dataset + MobileCLIP2-B prototypes.")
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
        "--ts-model",
        type=str,
        default="/comp_robot/home/xu.lin/workspaces/YOLO-Master/mobileclip2_b.ts",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/o365_goldg_denoised_3x"),
    )
    parser.add_argument(
        "--proto-out",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/clip_prototypes/o365_goldg_denoised_3x_mclip2b.pt"),
    )
    parser.add_argument("--max-words", type=int, default=4)
    parser.add_argument("--min-raw-boxes", type=int, default=3, help="Min boxes for a normalized phrase before clustering.")
    parser.add_argument("--min-cluster-boxes", type=int, default=10, help="Min boxes per final clustered GoldG class.")
    parser.add_argument("--o365-sim-thr", type=float, default=0.93, help="Cosine threshold to anchor GoldG phrase to O365.")
    parser.add_argument("--goldg-sim-thr", type=float, default=0.90, help="Cosine threshold to merge GoldG synonym phrases.")
    parser.add_argument("--goldg-repeat", type=int, default=3, help="GoldG repeat factor vs O365 (default 3x).")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # 1. Load O365v1 classes (0..364 untouched)
    o365_cfg = yaml.safe_load((args.o365_dir / "objects365_v1.yaml").read_text(encoding="utf-8"))
    o365_names = [str(o365_cfg["names"][i]) for i in range(int(o365_cfg["nc"]))]
    o365_norm_to_id: dict[str, int] = {_norm_key(n): i for i, n in enumerate(o365_names)}
    assert len(o365_names) == 365, f"Expected 365 O365 classes, got {len(o365_names)}"

    # 2. Parse GoldG JSONs with linguistic denoising
    sources: list[tuple[str, dict[str, tuple[Path, int, int, list[tuple[str, float, float, float, float]]]]]] = []
    total_counts: Counter[str] = Counter()

    vg_data, vg_counts = _collect_goldg_boxes(args.mixed_json, args.vg_img_dir, max_words=args.max_words)
    sources.append(("vg", vg_data))
    total_counts.update(vg_counts)

    fl_data, fl_counts = _collect_goldg_boxes(args.flickr_json, args.flickr_img_dir, max_words=args.max_words)
    sources.append(("flickr", fl_data))
    total_counts.update(fl_counts)

    # Separate exact O365 matches from new GoldG candidate phrases (>= min_raw_boxes)
    phrase_to_o365: dict[str, int] = {}
    cand_phrases: list[str] = []
    for p, cnt in total_counts.items():
        nk = _norm_key(p)
        if nk in o365_norm_to_id:
            phrase_to_o365[p] = o365_norm_to_id[nk]
        elif cnt >= args.min_raw_boxes:
            cand_phrases.append(p)
    cand_phrases.sort(key=lambda p: (-total_counts[p], p))
    print(
        f"[GoldG-Denoised] Exact O365 matches={len(phrase_to_o365):,}, "
        f"GoldG candidates (>={args.min_raw_boxes} boxes)={len(cand_phrases):,}",
        flush=True,
    )

    # 3. Encode O365 + GoldG candidates with MobileCLIP2-B on GPU
    all_to_encode = o365_names + cand_phrases
    print(f"[GoldG-Denoised] Encoding {len(all_to_encode):,} phrases with {args.ts_model}...", flush=True)
    all_embs = _encode_names_mclip(all_to_encode, ts_model=args.ts_model, device=args.device)
    dev = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    E_o365 = F.normalize(all_embs[:365].to(dev), dim=-1)
    E_cand = F.normalize(all_embs[365:].to(dev), dim=-1)

    # 4a. Anchor near-identical GoldG phrases to O365v1
    sim_o365 = E_cand @ E_o365.T
    max_s, max_i = sim_o365.max(dim=1)
    max_s_list = max_s.cpu().tolist()
    max_i_list = max_i.cpu().tolist()

    phrase_to_target: dict[str, int | str] = dict(phrase_to_o365)  # int => O365 id, str => canonical GoldG rep
    rem_indices: list[int] = []
    o365_merges: list[tuple[str, str, float]] = []
    for idx, (p, s, ti) in enumerate(zip(cand_phrases, max_s_list, max_i_list)):
        if s >= args.o365_sim_thr:
            phrase_to_target[p] = int(ti)
            if len(o365_merges) < 20:
                o365_merges.append((p, o365_names[int(ti)], round(s, 3)))
        else:
            rem_indices.append(idx)

    # 4b. Frequency-ordered greedy clustering among remaining GoldG phrases
    rep_names: list[str] = []
    rep_emb_list: list[torch.Tensor] = []
    rep_buf = torch.zeros((len(rem_indices), E_cand.shape[1]), device=dev)
    n_reps = 0
    cluster_boxes: Counter[str] = Counter()
    gg_merges: list[tuple[str, str, float]] = []

    for idx in rem_indices:
        p = cand_phrases[idx]
        e = E_cand[idx]
        if n_reps > 0:
            sims = rep_buf[:n_reps] @ e
            best_s, best_idx = sims.max(dim=0)
            if best_s.item() >= args.goldg_sim_thr:
                rep = rep_names[int(best_idx.item())]
                phrase_to_target[p] = rep
                cluster_boxes[rep] += total_counts[p]
                if len(gg_merges) < 25:
                    gg_merges.append((p, rep, round(best_s.item(), 3)))
                continue
        rep_names.append(p)
        rep_emb_list.append(all_embs[365 + idx])
        rep_buf[n_reps] = e
        n_reps += 1
        phrase_to_target[p] = p
        cluster_boxes[p] += total_counts[p]

    # 5. Keep GoldG clusters with >= min_cluster_boxes and assign final IDs 365..Nc-1
    kept_reps: list[tuple[str, torch.Tensor]] = [
        (r, emb) for r, emb in zip(rep_names, rep_emb_list) if cluster_boxes[r] >= args.min_cluster_boxes
    ]
    joint_names = list(o365_names) + [r for r, _ in kept_reps]
    joint_embs = torch.cat([all_embs[:365]] + ([torch.stack([emb for _, emb in kept_reps], dim=0)] if kept_reps else []), dim=0)
    rep_to_cid = {r: 365 + i for i, (r, _) in enumerate(kept_reps)}

    phrase_to_cid: dict[str, int] = {}
    for p, tgt in phrase_to_target.items():
        if isinstance(tgt, int):
            phrase_to_cid[p] = tgt
        elif tgt in rep_to_cid:
            phrase_to_cid[p] = rep_to_cid[tgt]

    total_clean_boxes = sum(total_counts.values())
    kept_box_est = sum(cnt for p, cnt in total_counts.items() if p in phrase_to_cid)
    print(
        f"[GoldG-Denoised] Final vocab nc={len(joint_names):,} (O365=365 + GoldG={len(kept_reps):,}) | "
        f"o365_anchored={len(cand_phrases) - len(rem_indices):,}, raw_clusters={n_reps:,}, "
        f"clean_box_coverage={kept_box_est / max(total_clean_boxes, 1) * 100:.2f}%",
        flush=True,
    )
    print(f"[GoldG-Denoised] Sample O365 merges: {o365_merges[:10]}", flush=True)
    print(f"[GoldG-Denoised] Sample GoldG merges: {gg_merges[:12]}", flush=True)

    # 6. Write GoldG symlinks + per-image deduplicated YOLO labels in parallel
    img_out = args.out_dir / "goldg" / "images"
    lbl_out = args.out_dir / "goldg" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str, Path, list[tuple[str, float, float, float, float]]]] = []
    for prefix, src_map in sources:
        for fname, (src_path, _, _, boxes) in src_map.items():
            tasks.append((prefix, fname, src_path, boxes))

    def _write_one(item: tuple[str, str, Path, list[tuple[str, float, float, float, float]]]) -> tuple[str | None, int]:
        prefix, fname, src_path, boxes = item
        dedup: dict[tuple[int, int, int, int, int], str] = {}
        for phrase, cx, cy, nw, nh in boxes:
            cid = phrase_to_cid.get(phrase)
            if cid is None:
                continue
            dkey = (cid, int(cx * 1000), int(cy * 1000), int(nw * 1000), int(nh * 1000))
            if dkey not in dedup:
                dedup[dkey] = f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
        if not dedup:
            return None, 0
        stem = f"{prefix}_{Path(fname).stem}"
        dst_img = img_out / f"{stem}.jpg"
        if not dst_img.exists() and not dst_img.is_symlink():
            os.symlink(src_path, dst_img)
        (lbl_out / f"{stem}.txt").write_text("\n".join(dedup.values()) + "\n", encoding="utf-8")
        return str(dst_img.absolute()), len(dedup)

    goldg_train_paths: list[str] = []
    written_boxes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for img_path, n_b in pool.map(_write_one, tasks):
            if img_path is not None:
                goldg_train_paths.append(img_path)
                written_boxes += n_b
    goldg_train_paths.sort()

    # 7. Write 3x balanced train list, YAML, categories JSON, and MobileCLIP2-B prototypes
    o365_train_paths = [
        p.strip() for p in (args.o365_dir / "train.txt").read_text(encoding="utf-8").splitlines() if p.strip()
    ]
    joint_train = o365_train_paths + goldg_train_paths * max(1, args.goldg_repeat)
    train_txt_name = f"train_{args.goldg_repeat}x.txt"
    (args.out_dir / train_txt_name).write_text("\n".join(joint_train) + "\n", encoding="utf-8")

    cats_json = {"categories": [{"id": idx, "name": name} for idx, name in enumerate(joint_names)]}
    cats_path = args.out_dir / "joint_categories.json"
    cats_path.write_text(json.dumps(cats_json), encoding="utf-8")

    yaml_lines = [
        f"path: {args.out_dir.resolve()}",
        f"train: {train_txt_name}",
        f"val: {(args.o365_dir / 'val.txt').resolve()}",
        f"nc: {len(joint_names)}",
        "names:",
    ]
    for idx, name in enumerate(joint_names):
        safe = name.replace("\\", "\\\\").replace('"', '\\"')
        yaml_lines.append(f'  {idx}: "{safe}"')
    yaml_path = args.out_dir / f"o365_goldg_denoised_{args.goldg_repeat}x.yaml"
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
        f"[GoldG-Denoised] DONE! GoldG imgs={len(goldg_train_paths):,} ({written_boxes:,} dedup boxes), "
        f"Joint train={len(joint_train):,} (O365={len(o365_train_paths):,} + {args.goldg_repeat}x GoldG)",
        flush=True,
    )
    print(f"[GoldG-Denoised] YAML:  {yaml_path}", flush=True)
    print(f"[GoldG-Denoised] Proto: {args.proto_out} {tuple(joint_embs.shape)}", flush=True)


if __name__ == "__main__":
    main()
