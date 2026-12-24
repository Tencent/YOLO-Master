#!/usr/bin/env python3
"""Encode Super50K text prototypes reusing the exact existing 18,126 base MobileCLIP2-S4 768-d vectors."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ultralytics.nn.modules.vl_loop import CLIPTokenTextEncoder


def main() -> None:
    """Encode new Super50K category names and merge seamlessly with base 18K prototypes."""
    parser = argparse.ArgumentParser(description="Encode Super50K MobileCLIP2-S4 768-d prototypes.")
    parser.add_argument("--base-proto", type=Path, required=True)
    parser.add_argument("--ontology-json", type=Path, required=True)
    parser.add_argument("--text-ckpt", type=Path, required=True)
    parser.add_argument("--out-proto", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=512)
    args = parser.parse_args()

    t0 = time.time()
    base = torch.load(args.base_proto, map_location="cpu", weights_only=False)
    base_emb: torch.Tensor = base["embeddings"].float()
    base_names: list[str] = list(base["names"])
    base_nc = int(base_emb.shape[0])

    ont = json.loads(args.ontology_json.read_text(encoding="utf-8"))
    cats = ont["categories"]
    total_nc = len(cats)
    assert total_nc >= base_nc, f"Ontology ({total_nc}) smaller than base ({base_nc})"

    new_names = [str(c["name"]) for c in cats[base_nc:]]
    print(
        f"[Super50K Proto] Reusing {base_nc:,} base 768-d vectors, encoding {len(new_names):,} new phrases...",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import clip

    enc = CLIPTokenTextEncoder.from_checkpoint(args.text_ckpt, map_location="cpu").to(device)
    enc.eval()

    new_chunks: list[torch.Tensor] = []
    bs = max(1, int(args.batch))
    with torch.no_grad():
        for i in range(0, len(new_names), bs):
            prompts = [f"a photo of {n}" for n in new_names[i : i + bs]]
            tok_ids = clip.tokenize(prompts, truncate=True).to(device)
            _, _, pooled = enc(tok_ids)
            new_chunks.append(F.normalize(pooled.float(), dim=-1).cpu())
            if (i // bs) % 10 == 0 or i + bs >= len(new_names):
                print(f"  encoded {min(i + bs, len(new_names)):,}/{len(new_names):,}", flush=True)

    new_emb = torch.cat(new_chunks, dim=0) if new_chunks else torch.zeros((0, base_emb.shape[1]))
    all_emb = torch.cat([F.normalize(base_emb, dim=-1), new_emb], dim=0).contiguous()
    all_names = base_names + new_names
    all_ids = list(range(len(all_names)))
    all_freqs = [""] * len(all_names)

    out_blob = {
        "embeddings": all_emb,
        "names": all_names,
        "cat_ids": all_ids,
        "frequencies": all_freqs,
        "clip_model": base.get("clip_model", "mobileclip2_s4_768d"),
    }
    args.out_proto.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_blob, args.out_proto)
    dt = time.time() - t0
    print(
        f"[Super50K Proto DONE] shape={tuple(all_emb.shape)} dtype={all_emb.dtype} "
        f"elapsed={dt:.1f}s -> {args.out_proto}",
        flush=True,
    )


if __name__ == "__main__":
    main()
