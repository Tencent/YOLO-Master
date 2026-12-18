#!/usr/bin/env python3
"""Pre-encode native 768-d MobileCLIP2-S4 prototype banks (Super18K, COCO, LVIS-Syn, VOC20).

Uses Apple's native 12-layer 768-d text tower inside ``mobileclip2_s4.pt`` (loaded via
``CLIPTokenTextEncoder.from_checkpoint``) so ``Ultra-v8 (768-d)`` aligns the MobileCLIP2-S4
vision backbone directly with its own native DataCompDR-1B text hypersphere.

Optionally also builds ``lvis_mclip2b_syn_def.pt`` (512-d MobileCLIP2-B synonym + visual
definition Prompt Ensemble) for zero-training inference boosts on existing 512-d checkpoints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ultralytics.nn.modules.vl_loop import CLIPTokenTextEncoder

PROMPT_TEMPLATES: list[str] = [
    "a photo of a {}.",
    "a {}.",
    "a photo of the {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
    "a close-up photo of a {}.",
    "an image of a {}.",
]


@torch.no_grad()
def encode_texts_mclip2_s4(
    encoder: CLIPTokenTextEncoder,
    texts: list[str],
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    """Encode a list of strings with ``CLIPTokenTextEncoder`` to L2-normalized ``[N, 768]`` FP32 embeddings."""
    import clip

    outs: list[torch.Tensor] = []
    for s0 in range(0, len(texts), batch_size):
        chunk = texts[s0 : s0 + batch_size]
        tok_ids = clip.tokenize(chunk, truncate=True).to(device)
        _, _, pooled = encoder(tok_ids)
        outs.append(F.normalize(pooled.float(), dim=-1).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_names_7template(
    encoder: CLIPTokenTextEncoder,
    names: list[str],
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    """Encode class names with 7-template prompt averaging into ``[Nc, D]`` unit vectors."""
    acc: torch.Tensor | None = None
    for tmpl in PROMPT_TEMPLATES:
        prompts = [tmpl.format(n.replace("_", " ").replace("/", " or ")) for n in names]
        feat = encode_texts_mclip2_s4(encoder, prompts, device=device, batch_size=batch_size)
        acc = feat if acc is None else (acc + feat)
    assert acc is not None
    return F.normalize(acc / float(len(PROMPT_TEMPLATES)), dim=-1)


@torch.no_grad()
def encode_lvis_synonyms_and_defs(
    encoder: CLIPTokenTextEncoder,
    lvis_json: Path,
    device: torch.device,
    *,
    include_def: bool = False,
    def_weight: float = 0.25,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Encode all 1,203 LVIS categories using WordNet synonyms (+ optional concise visual definition)."""
    data = json.loads(lvis_json.read_text(encoding="utf-8"))
    cats = sorted(data["categories"], key=lambda c: int(c["id"]))

    flat_prompts: list[str] = []
    spans: list[tuple[int, int, int, int]] = []
    for c in cats:
        syns = [str(s).replace("_", " ").strip() for s in (c.get("synonyms") or [c["name"]]) if str(s).strip()]
        syns = list(dict.fromkeys(syns))[:4]
        s0 = len(flat_prompts)
        for s in syns:
            for tmpl in PROMPT_TEMPLATES:
                flat_prompts.append(tmpl.format(s))
        s1 = len(flat_prompts)
        d0 = s1
        if include_def and c.get("def"):
            cname = str(c["name"]).replace("_", " ").strip()
            cdef = str(c["def"]).strip().rstrip(".")
            flat_prompts.append(f"a photo of a {cname}, {cdef}.")
        d1 = len(flat_prompts)
        spans.append((s0, s1, d0, d1))

    all_embs = encode_texts_mclip2_s4(encoder, flat_prompts, device=device, batch_size=batch_size)
    cat_embs: list[torch.Tensor] = []
    for s0, s1, d0, d1 in spans:
        e_syn = F.normalize(all_embs[s0:s1].mean(dim=0), dim=-1)
        if d1 > d0:
            e_def = F.normalize(all_embs[d0:d1].mean(dim=0), dim=-1)
            e_cat = F.normalize((1.0 - def_weight) * e_syn + def_weight * e_def, dim=-1)
        else:
            e_cat = e_syn
        cat_embs.append(e_cat)

    return {
        "embeddings": torch.stack(cat_embs, dim=0),
        "names": [str(c["name"]) for c in cats],
        "cat_ids": [int(c["id"]) for c in cats],
        "frequencies": [str(c.get("frequency", "c")) for c in cats],
        "clip_model": "mobileclip2_s4_768d_syn_def" if include_def else "mobileclip2_s4_768d_syn",
    }


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Pre-encode native 768-d MobileCLIP2-S4 prototype banks.")
    parser.add_argument(
        "--text-ckpt",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S4/mobileclip2_s4.pt"),
    )
    parser.add_argument(
        "--proto-dir",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/datasets/clip_prototypes"),
    )
    parser.add_argument(
        "--lvis-json",
        type=Path,
        default=Path("/comp_robot/home/xu.lin/public_data/lvis/lvis_v1_val.json"),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--skip-super18k", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    encoder = CLIPTokenTextEncoder.from_checkpoint(args.text_ckpt, map_location="cpu").to(device).eval()
    print(f"[768d-Encode] Loaded MobileCLIP2-S4 text tower (dim={encoder.output_dim}) on {device}", flush=True)

    # 1. VOC-20 (Mode A)
    voc_ref = torch.load(args.proto_dir / "voc20_mclip2b.pt", map_location="cpu", weights_only=False)
    voc_emb = encode_names_7template(encoder, [str(n) for n in voc_ref["names"]], device, args.batch_size)
    voc_out = args.proto_dir / "voc20_mclip2s4_768d.pt"
    torch.save({**voc_ref, "embeddings": voc_emb, "clip_model": "mobileclip2_s4_768d"}, voc_out)
    print(f"  Saved {voc_out} {tuple(voc_emb.shape)}", flush=True)

    # 2. COCO-80
    coco_ref = torch.load(args.proto_dir / "coco_mclip2b.pt", map_location="cpu", weights_only=False)
    coco_emb = encode_names_7template(encoder, [str(n) for n in coco_ref["names"]], device, args.batch_size)
    coco_out = args.proto_dir / "coco_mclip2s4_768d.pt"
    torch.save({**coco_ref, "embeddings": coco_emb, "clip_model": "mobileclip2_s4_768d"}, coco_out)
    print(f"  Saved {coco_out} {tuple(coco_emb.shape)}", flush=True)

    # 3. LVIS-1203 (Synonyms + Synonyms+Def)
    if args.lvis_json.exists():
        lvis_syn = encode_lvis_synonyms_and_defs(
            encoder, args.lvis_json, device, include_def=False, batch_size=args.batch_size
        )
        lvis_syn_out = args.proto_dir / "lvis_mclip2s4_768d_syn.pt"
        torch.save(lvis_syn, lvis_syn_out)
        print(f"  Saved {lvis_syn_out} {tuple(lvis_syn['embeddings'].shape)}", flush=True)

        lvis_def = encode_lvis_synonyms_and_defs(
            encoder, args.lvis_json, device, include_def=True, def_weight=0.25, batch_size=args.batch_size
        )
        lvis_def_out = args.proto_dir / "lvis_mclip2s4_768d_syn_def.pt"
        torch.save(lvis_def, lvis_def_out)
        print(f"  Saved {lvis_def_out} {tuple(lvis_def['embeddings'].shape)}", flush=True)

    # 4. Super18K (18,126 Golden Super-Ontology)
    if not args.skip_super18k:
        sup_ref = torch.load(args.proto_dir / "super_ontology_20k_mclip2b.pt", map_location="cpu", weights_only=False)
        sup_emb = encode_names_7template(encoder, [str(n) for n in sup_ref["names"]], device, args.batch_size)
        sup_out = args.proto_dir / "super_ontology_20k_mclip2s4_768d.pt"
        torch.save({**sup_ref, "embeddings": sup_emb, "clip_model": "mobileclip2_s4_768d"}, sup_out)
        print(f"  Saved {sup_out} {tuple(sup_emb.shape)}", flush=True)

    print("[768d-Encode] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
