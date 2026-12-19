#!/usr/bin/env python3
"""Build the ~20K Golden Super-Ontology (O365v1 + Denoised GoldG + OpenImages V7 + V3Det 13,204 classes).

Preserves existing IDs ``0..9557`` from ``o365_goldg_oi_joint`` 100% untouched (backwards compatible
with all O365, Denoised GoldG, and OpenImages labels), then encodes V3Det's 13,204 human-verified
fine-grained object categories with ``MobileCLIP2-B`` and appends genuinely novel concepts cleanly.

Outputs:
  - ``<out-dir>/super_ontology_20k.json`` (id, name, source, v3det_merged_count)
  - ``<out-dir>/super_ontology_20k.yaml`` (Ultralytics-compatible names map)
  - ``<proto-out>`` (``[Nc, 512]`` L2-normalized MobileCLIP2-B text prototypes)
"""

from __future__ import annotations

import argparse
import json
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


def _norm_key(name: str) -> str:
    return _SPACE_RE.sub(" ", name.strip().lower().replace("_", " "))


def _clean_category_name(name: str) -> str:
    return name.replace("_", " ").replace("/", " or ").strip()


@torch.no_grad()
def _encode_names_mclip(names: list[str], ts_model: str, device: str = "cpu") -> torch.Tensor:
    """Encode category names with 7-template MobileCLIP2-B prompt ensemble."""
    import clip

    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    ts_enc = torch.jit.load(ts_model, map_location=dev)
    ts_enc.eval()
    out = []
    batch_size = 128 if dev == "cuda" else 64
    for start in range(0, len(names), batch_size):
        chunk = names[start : start + batch_size]
        chunk_acc = None
        for tmpl in PROMPT_TEMPLATES:
            texts = [tmpl.format(_clean_category_name(n)) for n in chunk]
            tokens = clip.tokenize(texts, truncate=True).to(dev)
            feat = F.normalize(ts_enc(tokens).float(), dim=-1)
            chunk_acc = feat if chunk_acc is None else (chunk_acc + feat)
        out.append(F.normalize(chunk_acc / float(len(PROMPT_TEMPLATES)), dim=-1).cpu())
        if (start // batch_size) % 25 == 0 and start > 0:
            print(f"  encoded {min(start + batch_size, len(names)):,}/{len(names):,}...", flush=True)
    return torch.cat(out, dim=0)


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Build ~20K Golden Super-Ontology with V3Det 13,204 categories.")
    parser.add_argument(
        "--base-yaml",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/o365_goldg_oi_joint/o365_goldg_oi_joint.yaml"),
    )
    parser.add_argument(
        "--base-proto",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/clip_prototypes/o365_goldg_oi_joint_mclip2b.pt"),
    )
    parser.add_argument(
        "--v3det-names",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/public_data/V3Det___V3Det/raw/category_name_13204_v3det_2023_v1.txt"),
    )
    parser.add_argument(
        "--ts-model",
        type=str,
        default="/comp_robot/home/xu.lin/workspaces/YOLO-Master/mobileclip2_b.ts",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/super_ontology_20k"),
    )
    parser.add_argument(
        "--proto-out",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_20k_mclip2b.pt"),
    )
    parser.add_argument("--o365-sim-thr", type=float, default=0.93)
    parser.add_argument("--base-sim-thr", type=float, default=0.92)
    parser.add_argument("--v3det-self-thr", type=float, default=0.93)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    # 1. Load base (O365 + Denoised GoldG + OpenImages)
    base_cfg = yaml.safe_load(args.base_yaml.read_text(encoding="utf-8"))
    base_nc = int(base_cfg["nc"])
    joint_names = [str(base_cfg["names"][i]) for i in range(base_nc)]
    base_blob = torch.load(args.base_proto, map_location="cpu", weights_only=False)
    base_embs = F.normalize(base_blob["embeddings"].float(), dim=-1)
    assert base_embs.shape[0] == base_nc
    norm_to_id = {_norm_key(n): i for i, n in enumerate(joint_names)}

    # 2. Load & clean V3Det 13,204 categories
    raw_v3 = [line.strip() for line in args.v3det_names.read_text(encoding="utf-8").splitlines() if line.strip()]
    v3_candidates: list[str] = []
    n_exact = 0
    seen_v3: set[str] = set()
    for name in raw_v3:
        clean = _SPACE_RE.sub(" ", name.replace("_", " ")).strip().lower()
        if not clean:
            continue
        nk = _norm_key(clean)
        if nk in norm_to_id:
            n_exact += 1
            continue
        if nk in seen_v3:
            continue
        seen_v3.add(nk)
        v3_candidates.append(clean)

    print(
        f"[SuperOntology] Base nc={base_nc:,} | V3Det raw={len(raw_v3):,} "
        f"(exact_in_base={n_exact:,}, novel_candidates={len(v3_candidates):,})",
        flush=True,
    )

    # 3. Encode V3Det novel candidates with MobileCLIP2-B
    v3_embs = _encode_names_mclip(v3_candidates, ts_model=args.ts_model, device=args.device)

    # 4. Deduplicate against O365 (>=0.93), base (>=0.92), and previously added V3Det (>=0.93)
    dev = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    E_base = base_embs.to(dev)
    E_v3 = v3_embs.to(dev)

    # Chunked similarity against base [0..base_nc)
    max_o365_s = torch.empty(len(v3_candidates), dtype=torch.float32)
    max_base_s = torch.empty(len(v3_candidates), dtype=torch.float32)
    for s0 in range(0, len(v3_candidates), 1024):
        s1 = min(s0 + 1024, len(v3_candidates))
        sim_b = E_v3[s0:s1] @ E_base.T
        max_o365_s[s0:s1] = sim_b[:, :365].max(dim=1).values.cpu()
        max_base_s[s0:s1] = sim_b[:, 365:].max(dim=1).values.cpu()

    kept_v3_names: list[str] = []
    kept_v3_embs: list[torch.Tensor] = []
    v3_buf = torch.zeros((len(v3_candidates), E_v3.shape[1]), device=dev)
    n_v3_kept = 0
    n_m_o365, n_m_base, n_m_v3 = 0, 0, 0

    for idx, cname in enumerate(v3_candidates):
        if float(max_o365_s[idx].item()) >= args.o365_sim_thr:
            n_m_o365 += 1
            continue
        if float(max_base_s[idx].item()) >= args.base_sim_thr:
            n_m_base += 1
            continue
        e = E_v3[idx]
        if n_v3_kept > 0:
            best_s = float((v3_buf[:n_v3_kept] @ e).max().item())
            if best_s >= args.v3det_self_thr:
                n_m_v3 += 1
                continue
        kept_v3_names.append(cname)
        kept_v3_embs.append(v3_embs[idx])
        v3_buf[n_v3_kept] = e
        n_v3_kept += 1

    final_names = joint_names + kept_v3_names
    final_embs = torch.cat(
        [base_embs] + ([torch.stack(kept_v3_embs, dim=0)] if kept_v3_embs else []), dim=0
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cats_json = {
        "base_nc": base_nc,
        "v3det_added": len(kept_v3_names),
        "total_nc": len(final_names),
        "categories": [
            {"id": i, "name": n, "source": ("base" if i < base_nc else "v3det")}
            for i, n in enumerate(final_names)
        ],
    }
    json_path = args.out_dir / "super_ontology_20k.json"
    json_path.write_text(json.dumps(cats_json), encoding="utf-8")

    yaml_lines = [
        f"path: {args.out_dir.resolve()}",
        f"nc: {len(final_names)}",
        "names:",
    ]
    for idx, name in enumerate(final_names):
        safe = name.replace("\\", "\\\\").replace('"', '\\"')
        yaml_lines.append(f'  {idx}: "{safe}"')
    yaml_path = args.out_dir / "super_ontology_20k.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    args.proto_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embeddings": final_embs.float(),
            "names": final_names,
            "cat_ids": list(range(len(final_names))),
            "frequencies": [""] * len(final_names),
            "clip_model": args.ts_model,
        },
        args.proto_out,
    )
    print(
        f"[SuperOntology] DONE! Final nc={len(final_names):,} (Base={base_nc:,} + V3Det_new={len(kept_v3_names):,}) | "
        f"merged: exact={n_exact:,}, o365={n_m_o365:,}, base={n_m_base:,}, v3det_self={n_m_v3:,}",
        flush=True,
    )
    print(f"[SuperOntology] Sample V3Det additions: {kept_v3_names[:20]}", flush=True)
    print(f"[SuperOntology] Proto: {args.proto_out} {tuple(final_embs.shape)}", flush=True)


if __name__ == "__main__":
    main()
