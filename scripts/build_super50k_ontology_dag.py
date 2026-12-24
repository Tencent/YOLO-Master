#!/usr/bin/env python3
"""Expand Super-Ontology 18K -> Super50K and build HierarchicalOntologyMask DAG JSON.

Zero-Shot Purity: mines candidate visual noun phrases STRICTLY from existing
``super_ontology_20k.json`` + OpenImages ``raw_florence2/shard_*.jsonl`` (never touches
COCO, LVIS, PACO, or RefCOCO/+/g vocabularies).

Constructs parent -> child DAG edges using head-noun containment & multi-word modifier
hierarchy (e.g. ``red wine glass`` -> parent ``wine glass`` -> parent ``glass``) so
``HierarchicalOntologyMask`` shields ancestors/descendants from false negative BCE.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

_CLEAN_RE = re.compile(r"[^a-z0-9\s\-/]")
_BAD_PREFIXES = (
    "a ",
    "an ",
    "the ",
    "this ",
    "that ",
    "close up of ",
    "photo of ",
    "image of ",
    "picture of ",
    "view of ",
)
_BAD_CONTAIN = (" with ", " in ", " on ", " at ", " by ", " from ", " wearing ", " holding ", " standing ", " sitting ")


def _normalize_phrase(raw: str) -> str:
    s = raw.strip().lower()
    s = _CLEAN_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip(" -/")
    for pref in _BAD_PREFIXES:
        if s.startswith(pref):
            s = s[len(pref) :].strip()
    return s


def _is_object_phrase(s: str) -> bool:
    if not s or len(s) < 2 or len(s) > 42:
        return False
    if any(tok in f" {s} " for tok in _BAD_CONTAIN):
        return False
    words = s.split()
    if len(words) == 0 or len(words) > 4:
        return False
    if not any(ch.isalpha() for ch in s):
        return False
    return True


def main() -> None:
    """Build Super50K vocabulary JSON and HierarchicalOntologyMask DAG JSON."""
    parser = argparse.ArgumentParser(description="Build Super50K ontology and hierarchical DAG JSON.")
    parser.add_argument("--base-json", type=Path, required=True, help="Existing super_ontology_20k.json.")
    parser.add_argument("--florence-dir", type=Path, required=True, help="openground_2m3/raw_florence2 dir.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-nc", type=int, default=50000)
    parser.add_argument("--min-freq", type=int, default=3)
    parser.add_argument("--max-shards", type=int, default=0, help="0 = scan all shards.")
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_blob = json.loads(args.base_json.read_text(encoding="utf-8"))
    categories: list[dict] = list(base_blob["categories"])
    name_to_id: dict[str, int] = {}
    for cat in categories:
        norm = _normalize_phrase(cat["name"])
        if norm and norm not in name_to_id:
            name_to_id[norm] = int(cat["id"])
    base_nc = len(categories)
    print(f"[Super50K] Loaded base ontology: {base_nc:,} categories", flush=True)

    # Mine clean short visual object phrases strictly from OpenImages raw_florence2 shards.
    shards = sorted(args.florence_dir.glob("shard_*.jsonl"))
    if args.max_shards > 0:
        shards = shards[: args.max_shards]
    freq: Counter[str] = Counter()
    for si, sp in enumerate(shards, 1):
        with sp.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                for lbl in rec.get("labels") or []:
                    norm = _normalize_phrase(lbl)
                    if not _is_object_phrase(norm):
                        continue
                    if norm in name_to_id:
                        continue
                    freq[norm] += 1
        print(f"[Super50K] Scanned shard {si}/{len(shards)}: unique_new={len(freq):,}", flush=True)

    need = max(0, int(args.target_nc) - len(categories))
    added = 0
    for phrase, cnt in freq.most_common():
        if cnt < args.min_freq:
            break
        if phrase in name_to_id:
            continue
        cid = len(categories)
        categories.append({"id": cid, "name": phrase, "source": "openimages_florence2", "freq": int(cnt)})
        name_to_id[phrase] = cid
        added += 1
        if added >= need:
            break

    # Build lightweight parent -> child DAG using suffix head-noun containment:
    # e.g. "wooden dining chair" -> nearest shorter suffix in ontology ("dining chair" or "chair").
    parents: dict[str, list[int]] = {}
    n_edges = 0
    for cat in categories:
        cid = int(cat["id"])
        norm = _normalize_phrase(cat["name"])
        words = norm.split()
        if len(words) < 2:
            continue
        p_ids: list[int] = []
        for start in range(1, len(words)):
            suffix = " ".join(words[start:])
            pid = name_to_id.get(suffix)
            if pid is not None and pid != cid and pid not in p_ids:
                p_ids.append(int(pid))
                break  # link to immediate most-specific parent; BFS handles transitivity!
        if p_ids:
            parents[str(cid)] = p_ids
            n_edges += len(p_ids)

    ont_path = args.out_dir / "super_ontology_50k.json"
    dag_path = args.out_dir / "super_ontology_50k_dag.json"
    ont_blob = {
        "base_nc": base_nc,
        "added_nc": added,
        "total_nc": len(categories),
        "target_nc": int(args.target_nc),
        "categories": categories,
    }
    dag_blob = {
        "total_nc": len(categories),
        "num_parent_edges": n_edges,
        "num_nodes_with_parent": len(parents),
        "parents": parents,
    }
    ont_path.write_text(json.dumps(ont_blob, ensure_ascii=False), encoding="utf-8")
    dag_path.write_text(json.dumps(dag_blob, ensure_ascii=False), encoding="utf-8")
    dt = time.time() - t0
    print(
        f"[Super50K DONE] total_nc={len(categories):,} (base={base_nc:,}, added={added:,}) "
        f"dag_edges={n_edges:,} elapsed={dt:.1f}s -> {ont_path.name}, {dag_path.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
