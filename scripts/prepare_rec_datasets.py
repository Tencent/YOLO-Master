#!/usr/bin/env python3
"""Download, extract, clean, and split Mode C REC datasets from NVEagle/LocateAnything-Data.

Supports all 5 hosted REC views with zero redundant media downloads:
  - ``refcoco``      (datasets/coco/views/locate_anything_coco_refcoco)
  - ``refcoco_plus`` (datasets/coco/views/locate_anything_coco_refcoco_plus)
  - ``refcocog``     (datasets/coco/views/locate_anything_coco_refcocog)
  - ``grefcoco``     (datasets/coco/views/locate_anything_coco_grefcoco)
  - ``humanref_cot`` (datasets/humanref_cot/views/locate_anything_humanref_cot_humanref)

IMPORTANT (Zero-Shot OVD Isolation):
  This script writes strictly into a dedicated REC directory (default
  ``/comp_robot/home/xu.lin/datasets/rec_mode_c/``) completely isolated from the
  Zero-Shot OVD training datasets (O365 / GoldG / OpenImages / V3Det / EgoObjects /
  OpenGround-2.3M). Never mix COCO/RefCOCO data into Zero-Shot OVD training.

Outputs canonical JSONL manifests under ``<out_dir>/manifests/``:
  - ``<subset>_train.jsonl`` & ``<subset>_val.jsonl`` (image-level deterministic split,
    guaranteeing ZERO cross-subset image leakage across shared COCO images!)
  - ``rec_joint_train.jsonl`` & ``rec_joint_val.jsonl``
  - ``summary.json`` (full counts of images, single/multi/no-target expressions, box stats)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Mapping: subset -> (view_subpath, media_pool_name)
REC_VIEW_SPECS: dict[str, tuple[str, str]] = {
    "refcoco": ("datasets/coco/views/locate_anything_coco_refcoco", "coco"),
    "refcoco_plus": ("datasets/coco/views/locate_anything_coco_refcoco_plus", "coco"),
    "refcocog": ("datasets/coco/views/locate_anything_coco_refcocog", "coco"),
    "grefcoco": ("datasets/coco/views/locate_anything_coco_grefcoco", "coco"),
    "humanref_cot": ("datasets/humanref_cot/views/locate_anything_humanref_cot_humanref", "humanref"),
}

# Deduplicated media shard pools (shared across all 4 COCO REC views)
MEDIA_SHARD_SPECS: dict[str, str] = {
    "coco": "media/locany--coco--train--source_image--v000001/shards",
    "humanref": "media/locany--humanref--train--source_image--v000001/shards",
}

_SPACE_RE = re.compile(r"\s+")


def clean_expression(raw: str) -> str:
    """Normalize a referring expression string (collapse whitespace, strip outer quotes/spaces)."""
    s = _SPACE_RE.sub(" ", str(raw).strip())
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return s


def sanitize_boxes_1000(raw_boxes: list[Any], min_side: float = 1e-4) -> list[list[float]]:
    """Convert ``[0..1000]`` ``xyxy`` boxes to deduplicated normalized ``[0.0, 1.0]`` ``xyxy`` boxes."""
    dedup: dict[tuple[int, int, int, int], list[float]] = {}
    for bb in raw_boxes:
        if not isinstance(bb, (list, tuple)) or len(bb) < 4:
            continue
        x1 = max(0.0, min(float(bb[0]) / 1000.0, 1.0))
        y1 = max(0.0, min(float(bb[1]) / 1000.0, 1.0))
        x2 = max(0.0, min(float(bb[2]) / 1000.0, 1.0))
        y2 = max(0.0, min(float(bb[3]) / 1000.0, 1.0))
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        if (x2 - x1) <= min_side or (y2 - y1) <= min_side:
            continue
        key = (round(x1 * 1000), round(y1 * 1000), round(x2 * 1000), round(y2 * 1000))
        if key not in dedup:
            dedup[key] = [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]
    return list(dedup.values())


def is_val_image(media_pool: str, rel_img_path: str, val_ratio: float, seed: str = "yolo_master_rec_v1") -> bool:
    """Deterministic image-level split key preventing any cross-view image leakage."""
    if val_ratio <= 0.0:
        return False
    if val_ratio >= 1.0:
        return True
    digest = hashlib.sha256(f"{seed}:{media_pool}:{rel_img_path}".encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(1 << 32)
    return bucket < val_ratio


def parse_locateanything_rec_jsonl(
    jsonl_path: Path,
    subset_name: str,
    media_pool: str,
    img_root: Path,
    val_ratio: float = 0.05,
    allow_missing_images: bool = False,
    min_expr_len: int = 2,
    max_records: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Parse & clean one LocateAnything-Data REC JSONL view into ``(train_recs, val_recs, stats)``.

    Deduplicates ``(image_path, expression.lower())`` pairs, preserves single-target, multi-target,
    and explicit no-target (``boxes == []``) expressions, and assigns train/val strictly by image ID.
    """
    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    train_imgs: set[str] = set()
    val_imgs: set[str] = set()

    stats = {
        "subset": subset_name,
        "media_pool": media_pool,
        "raw_rows": 0,
        "raw_queries": 0,
        "kept_queries": 0,
        "train_queries": 0,
        "val_queries": 0,
        "single_target": 0,
        "multi_target": 0,
        "no_target": 0,
        "dropped_empty_expr": 0,
        "dropped_bad_boxes": 0,
        "dropped_missing_img": 0,
        "dropped_dup_expr": 0,
        "total_boxes": 0,
        "avg_expr_words": 0.0,
    }
    word_count_sum = 0

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stats["raw_rows"] += 1
            if max_records > 0 and stats["raw_rows"] > max_records:
                break

            rec = json.loads(line)
            img_info = rec.get("image") or {}
            rel_img = str(img_info.get("path", "")).strip()
            if not rel_img:
                continue
            img_abs = img_root / rel_img
            if not allow_missing_images and not img_abs.exists():
                stats["dropped_missing_img"] += 1
                continue

            query_dict = rec.get("query") or {}
            if not isinstance(query_dict, dict):
                continue

            to_val = is_val_image(media_pool, rel_img, val_ratio=val_ratio)
            img_str = str(img_abs.resolve()) if img_abs.exists() else str(img_abs)

            for raw_expr, raw_boxes in query_dict.items():
                stats["raw_queries"] += 1
                expr = clean_expression(raw_expr)
                if len(expr) < min_expr_len:
                    stats["dropped_empty_expr"] += 1
                    continue

                pair_key = (rel_img, expr.lower())
                if pair_key in seen_pairs:
                    stats["dropped_dup_expr"] += 1
                    continue
                seen_pairs.add(pair_key)

                if not isinstance(raw_boxes, list):
                    stats["dropped_bad_boxes"] += 1
                    continue

                is_explicit_empty = len(raw_boxes) == 0
                clean_boxes = sanitize_boxes_1000(raw_boxes) if not is_explicit_empty else []
                if not is_explicit_empty and len(clean_boxes) == 0:
                    stats["dropped_bad_boxes"] += 1
                    continue

                entry = {
                    "image": img_str,
                    "rel_image": rel_img,
                    "media_pool": media_pool,
                    "expression": expr,
                    "boxes": clean_boxes,
                    "is_empty": bool(len(clean_boxes) == 0),
                    "source": subset_name,
                }
                if to_val:
                    val_recs.append(entry)
                    val_imgs.add(rel_img)
                    stats["val_queries"] += 1
                else:
                    train_recs.append(entry)
                    train_imgs.add(rel_img)
                    stats["train_queries"] += 1

                stats["kept_queries"] += 1
                stats["total_boxes"] += len(clean_boxes)
                word_count_sum += len(expr.split())
                if len(clean_boxes) == 0:
                    stats["no_target"] += 1
                elif len(clean_boxes) == 1:
                    stats["single_target"] += 1
                else:
                    stats["multi_target"] += 1

    stats["train_images"] = len(train_imgs)
    stats["val_images"] = len(val_imgs)
    stats["avg_expr_words"] = round(word_count_sum / max(stats["kept_queries"], 1), 2)
    return train_recs, val_recs, stats


def _list_hf_dir(base: str, repo: str, subpath: str) -> list[tuple[str, int]]:
    """Query HF Hub / hf-mirror tree API for ``(path, byte_size)`` entries."""
    url = f"{base}/api/datasets/{repo}/tree/main/{subpath}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    items = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    out: list[tuple[str, int]] = []
    for x in items:
        if x.get("type") == "file":
            out.append((str(x["path"]), int(x.get("size", 0))))
    return sorted(out)


def _download_one(
    base: str,
    repo: str,
    rel_path: str,
    expected_bytes: int,
    out_root: Path,
    retries: int = 5,
) -> tuple[str, bool, int]:
    """Download one file with byte verification and ``curl -C -`` resume support."""
    dst = out_root / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and expected_bytes > 0 and dst.stat().st_size == expected_bytes:
        return rel_path, True, expected_bytes

    url = f"{base}/datasets/{repo}/resolve/main/{rel_path}?download=1"
    for attempt in range(1, retries + 1):
        cmd = [
            "curl",
            "-sSL",
            "-C",
            "-",
            "--connect-timeout",
            "20",
            "--retry",
            "3",
            "--retry-delay",
            "5",
            url,
            "-o",
            str(dst),
        ]
        res = subprocess.run(cmd, check=False)
        cur_sz = dst.stat().st_size if dst.exists() else 0
        if res.returncode == 0 and (expected_bytes <= 0 or cur_sz == expected_bytes):
            return rel_path, True, cur_sz
        print(
            f"  [retry {attempt}/{retries}] {rel_path}: rc={res.returncode}, size={cur_sz:,}/{expected_bytes:,}",
            flush=True,
        )
        time.sleep(3 * attempt)
    return rel_path, False, (dst.stat().st_size if dst.exists() else 0)


def _extract_tars(shard_dir: Path, dst_img_dir: Path, workers: int = 4) -> None:
    """Extract ``image-*.tar`` shards in parallel (idempotent via ``.extracted_ok``)."""
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    marker = dst_img_dir / ".extracted_ok"
    if marker.exists():
        print(f"[Extract] Already extracted: {dst_img_dir} (skipping)", flush=True)
        return
    tars = sorted(shard_dir.glob("image-*.tar"))
    if not tars:
        raise FileNotFoundError(f"No image-*.tar shards found in {shard_dir}")
    print(f"[Extract] Extracting {len(tars)} TAR shards from {shard_dir} -> {dst_img_dir}...", flush=True)
    t0 = time.time()

    def _untar(tar_path: Path) -> str:
        subprocess.run(["tar", "-xf", str(tar_path), "-C", str(dst_img_dir)], check=True)
        return tar_path.name

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name in pool.map(_untar, tars):
            print(f"  extracted {name} ({time.time() - t0:.1f}s)", flush=True)
    marker.write_text("ok\n", encoding="utf-8")
    print(f"[Extract] DONE {dst_img_dir} in {time.time() - t0:.1f}s", flush=True)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write records to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    """CLI entrypoint for downloading, extracting, and cleaning Mode C REC datasets."""
    parser = argparse.ArgumentParser(description="Prepare Mode C REC datasets from NVEagle/LocateAnything-Data.")
    parser.add_argument(
        "--subsets",
        type=str,
        default="refcoco,refcoco_plus,refcocog,grefcoco,humanref_cot",
        help="Comma-separated REC subsets to process.",
    )
    parser.add_argument("--base-url", type=str, default="https://hf-mirror.com")
    parser.add_argument("--repo", type=str, default="NVEagle/LocateAnything-Data")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/rec_mode_c"),
        help="Dedicated isolated REC root directory (NEVER mix with OVD zero-shot datasets).",
    )
    parser.add_argument("--download", action="store_true", help="Download views & deduplicated media TAR shards.")
    parser.add_argument("--views-only", action="store_true", help="With --download, download ONLY JSONL views (~82MB).")
    parser.add_argument("--extract", action="store_true", help="Extract downloaded media TAR shards into images/.")
    parser.add_argument("--clean", action="store_true", help="Parse, clean, and split views into canonical JSONL.")
    parser.add_argument(
        "--allow-missing-images", action="store_true", help="Keep records even if images not extracted."
    )
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Deterministic image-level holdout val ratio.")
    parser.add_argument("--max-records", type=int, default=0, help="Optional cap per view JSONL (0 = all).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers for download/extract.")
    args = parser.parse_args()

    wanted = [s.strip() for s in args.subsets.split(",") if s.strip()]
    for name in wanted:
        if name not in REC_VIEW_SPECS:
            raise ValueError(f"Unknown REC subset {name!r}; allowed: {sorted(REC_VIEW_SPECS)}")

    if not (args.download or args.extract or args.clean):
        args.download = True
        args.extract = True
        args.clean = True

    hosted_dir = args.out_dir / "raw_hosted"
    img_base_dir = args.out_dir / "images"
    manifest_dir = args.out_dir / "manifests"
    needed_pools = sorted({REC_VIEW_SPECS[s][1] for s in wanted})

    # Stage 1: Resumable byte-verified download (deduplicating shared COCO media pool)
    if args.download:
        tasks: list[tuple[str, int]] = []
        for s in wanted:
            view_sub, _ = REC_VIEW_SPECS[s]
            v_files = _list_hf_dir(args.base_url, args.repo, view_sub)
            print(f"[REC-DL] View {s}: {len(v_files)} files ({sum(sz for _, sz in v_files) / 1e6:.2f} MB)", flush=True)
            tasks.extend(v_files)
        if not args.views_only:
            for pool in needed_pools:
                s_files = _list_hf_dir(args.base_url, args.repo, MEDIA_SHARD_SPECS[pool])
                print(
                    f"[REC-DL] Media pool {pool}: {len(s_files)} shards ({sum(sz for _, sz in s_files) / 1e9:.2f} GB)",
                    flush=True,
                )
                tasks.extend(s_files)

        tot_bytes = sum(sz for _, sz in tasks)
        print(f"[REC-DL] Queue: {len(tasks)} files ({tot_bytes / 1e9:.2f} GB) -> {hosted_dir}", flush=True)
        t0 = time.time()
        ok_cnt, done_bytes, failed = 0, 0, []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(_download_one, args.base_url, args.repo, rp, sz, hosted_dir): (rp, sz) for rp, sz in tasks
            }
            for fut in as_completed(futs):
                rp, ok, sz = fut.result()
                if ok:
                    ok_cnt += 1
                    done_bytes += sz
                    mbps = done_bytes / max(time.time() - t0, 1e-3) / 1e6
                    print(
                        f"  [OK {ok_cnt:2d}/{len(tasks)}] {rp} ({sz / 1e6:.1f} MB) | "
                        f"{done_bytes / 1e9:.2f}/{tot_bytes / 1e9:.2f} GB ({mbps:.1f} MB/s)",
                        flush=True,
                    )
                else:
                    failed.append(rp)
                    print(f"  [FAIL] {rp}", flush=True)
        if failed:
            raise SystemExit(f"Download failed for {len(failed)} files: {failed}")

    # Stage 2: Extract deduplicated media TAR shards
    if args.extract:
        for pool in needed_pools:
            shard_dir = hosted_dir / MEDIA_SHARD_SPECS[pool]
            dst_dir = img_base_dir / pool
            _extract_tars(shard_dir, dst_dir, workers=args.workers)

    # Stage 3: Clean, deduplicate, and create zero-leakage image-level train/val manifests
    if args.clean:
        joint_train: list[dict[str, Any]] = []
        joint_val: list[dict[str, Any]] = []
        summary: dict[str, Any] = {"subsets": {}, "val_ratio": args.val_ratio}

        for s in wanted:
            view_sub, pool = REC_VIEW_SPECS[s]
            jsonl_path = hosted_dir / view_sub / "records.jsonl"
            if not jsonl_path.exists():
                raise FileNotFoundError(f"Missing REC view JSONL: {jsonl_path} (run with --download first)")
            tr, va, st = parse_locateanything_rec_jsonl(
                jsonl_path=jsonl_path,
                subset_name=s,
                media_pool=pool,
                img_root=img_base_dir / pool,
                val_ratio=args.val_ratio,
                allow_missing_images=args.allow_missing_images,
                max_records=args.max_records,
            )
            _write_jsonl(manifest_dir / f"{s}_train.jsonl", tr)
            _write_jsonl(manifest_dir / f"{s}_val.jsonl", va)
            joint_train.extend(tr)
            joint_val.extend(va)
            summary["subsets"][s] = st
            print(
                f"[REC-Clean:{s}] kept={st['kept_queries']:,} (train={st['train_queries']:,}, val={st['val_queries']:,}) | "
                f"1-box={st['single_target']:,}, multi={st['multi_target']:,}, empty={st['no_target']:,} | "
                f"avg_words={st['avg_expr_words']} | imgs={st['train_images']:,}/{st['val_images']:,}",
                flush=True,
            )

        _write_jsonl(manifest_dir / "rec_joint_train.jsonl", joint_train)
        _write_jsonl(manifest_dir / "rec_joint_val.jsonl", joint_val)
        summary["joint_train_queries"] = len(joint_train)
        summary["joint_val_queries"] = len(joint_val)
        (manifest_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"[REC-Clean] DONE -> {manifest_dir} | joint_train={len(joint_train):,}, joint_val={len(joint_val):,}",
            flush=True,
        )


if __name__ == "__main__":
    main()
