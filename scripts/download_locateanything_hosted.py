#!/usr/bin/env python3
"""Resumable, byte-verified downloader for zero-leakage hosted subsets of NVEagle/LocateAnything-Data.

Downloads ONLY selected leak-free hosted subsets (default: ``v3det`` 40.0 GB + ``egoobjects`` 27.2 GB)
from ``hf-mirror.com`` (or ``huggingface.co``), verifying exact byte size against the HF Hub API
and resuming partial downloads via ``curl -L -C -``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import time
import urllib.request

SUBSET_SPECS: dict[str, tuple[str, str]] = {
    "v3det": (
        "datasets/v3det/views/locate_anything_v3det_v3det",
        "media/locany--v3det--train--source_image--v000001/shards",
    ),
    "egoobjects": (
        "datasets/egoobjects/views/locate_anything_egoobjects_egoobjects",
        "media/locany--egoobjects--train--source_image--v000001/shards",
    ),
    "owdod": (
        "datasets/owdod/views/locate_anything_owdod_owdod",
        "media/locany--owdod--train--source_image--v000001/shards",
    ),
    "bdd100k": (
        "datasets/bdd100k/views/locate_anything_bdd100k_bdd100k",
        "media/locany--bdd100k--train--source_image--v000001/shards",
    ),
    "nuimages": (
        "datasets/nuimages/views/locate_anything_nuimages_nuimages",
        "media/locany--nuimages--train--source_image--v000001/shards",
    ),
}


def _list_hf_dir(base: str, repo: str, subpath: str) -> list[tuple[str, int]]:
    url = f"{base}/api/datasets/{repo}/tree/main/{subpath}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    items = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    out: list[tuple[str, int]] = []
    for x in items:
        if x.get("type") == "file":
            out.append((str(x["path"]), int(x.get("size", 0))))
    return sorted(out)


def _download_one(base: str, repo: str, rel_path: str, expected_bytes: int, out_root: Path, retries: int = 5) -> tuple[str, bool, int]:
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
            f"  [retry {attempt}/{retries}] {rel_path}: rc={res.returncode}, "
            f"size={cur_sz:,}/{expected_bytes:,}",
            flush=True,
        )
        time.sleep(3 * attempt)
    return rel_path, False, (dst.stat().st_size if dst.exists() else 0)


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Download hosted leak-free LocateAnything-Data subsets.")
    parser.add_argument("--subsets", type=str, default="v3det,egoobjects", help="Comma-separated subset names.")
    parser.add_argument("--base-url", type=str, default="https://hf-mirror.com")
    parser.add_argument("--repo", type=str, default="NVEagle/LocateAnything-Data")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/locateanything_hosted"),
    )
    parser.add_argument("--workers", type=int, default=4, help="Concurrent download streams (default 4).")
    args = parser.parse_args()

    wanted = [s.strip() for s in args.subsets.split(",") if s.strip()]
    tasks: list[tuple[str, int]] = []
    for name in wanted:
        if name not in SUBSET_SPECS:
            raise ValueError(f"Unknown subset {name!r}; allowed: {sorted(SUBSET_SPECS)}")
        view_dir, shard_dir = SUBSET_SPECS[name]
        v_files = _list_hf_dir(args.base_url, args.repo, view_dir)
        s_files = _list_hf_dir(args.base_url, args.repo, shard_dir)
        tot_gb = sum(sz for _, sz in v_files + s_files) / 1e9
        print(f"[LocateAnything-DL] Subset {name}: {len(v_files)} view files + {len(s_files)} shard files ({tot_gb:.2f} GB)", flush=True)
        tasks.extend(v_files)
        tasks.extend(s_files)

    tot_bytes = sum(sz for _, sz in tasks)
    print(f"[LocateAnything-DL] Total queue: {len(tasks)} files ({tot_bytes / 1e9:.2f} GB) -> {args.out_dir}", flush=True)

    t0 = time.time()
    ok_cnt = 0
    done_bytes = 0
    failed: list[str] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_download_one, args.base_url, args.repo, rp, sz, args.out_dir): (rp, sz)
            for rp, sz in tasks
        }
        for fut in as_completed(futs):
            rp, ok, sz = fut.result()
            if ok:
                ok_cnt += 1
                done_bytes += sz
                dt = max(time.time() - t0, 1e-3)
                mbps = done_bytes / dt / 1e6
                print(
                    f"  [OK {ok_cnt:2d}/{len(tasks)}] {rp} ({sz / 1e6:.1f} MB) | "
                    f"total={done_bytes / 1e9:.2f}/{tot_bytes / 1e9:.2f} GB ({mbps:.1f} MB/s)",
                    flush=True,
                )
            else:
                failed.append(rp)
                print(f"  [FAIL] {rp} ({sz / 1e6:.1f} MB)", flush=True)

    print(
        f"[LocateAnything-DL] FINISHED: {ok_cnt}/{len(tasks)} OK, {len(failed)} failed in {(time.time()-t0)/60:.1f} min.",
        flush=True,
    )
    if failed:
        raise SystemExit(f"Failed files: {failed}")


if __name__ == "__main__":
    main()
