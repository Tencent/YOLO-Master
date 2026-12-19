"""Offline CLIP text prototype encoder for YOLO-Master-Loop Mode B (Open-Vocabulary).

Pre-encodes category names from any COCO / Objects365 / LVIS JSON file into L2-normalized
512-dim CLIP text prototypes saved as a ``.pt`` dictionary:
``{"embeddings": Tensor[Nc, 512], "names": list[str], "cat_ids": list[int]}``.

Example:
    python scripts/encode_clip_prototypes.py \\
        --ann-json /comp_robot/home/xu.lin/public_data/objects365_v1/objects365/annotations/objects365_train.json \\
        --out /comp_robot/home/xu.lin/datasets/o365_v1_yolo/o365_clip_vitb32.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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


def _clean_category_name(name: str) -> str:
    """Normalize LVIS/Objects365/COCO category names (replace underscores, strip parentheticals)."""
    return name.replace("_", " ").replace("/", " or ").strip()


@torch.no_grad()
def encode_with_clip(
    names: list[str],
    model_name: str = "ViT-B/32",
    ts_model: str = "",
    device: str = "cuda",
    synonyms_list: list[list[str]] | None = None,
) -> torch.Tensor:
    """Encode category names (with optional LVIS synonyms) using OpenAI CLIP or TorchScript MobileCLIP."""
    import clip

    dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    if ts_model:
        ts_enc = torch.jit.load(ts_model, map_location=dev)
        ts_enc.eval()
        encode_fn = lambda tok: ts_enc(tok)  # noqa: E731
    else:
        model, _ = clip.load(model_name, device=dev)
        model.eval()
        encode_fn = lambda tok: model.encode_text(tok)  # noqa: E731

    def _encode_flat(flat_names: list[str]) -> torch.Tensor:
        out = []
        batch_size = 128
        for start in range(0, len(flat_names), batch_size):
            chunk = flat_names[start : start + batch_size]
            chunk_acc = None
            for tmpl in PROMPT_TEMPLATES:
                texts = [tmpl.format(_clean_category_name(n)) for n in chunk]
                tokens = clip.tokenize(texts, truncate=True).to(dev)
                feat = F.normalize(encode_fn(tokens).float(), dim=-1)
                chunk_acc = feat if chunk_acc is None else (chunk_acc + feat)
            out.append(F.normalize(chunk_acc / float(len(PROMPT_TEMPLATES)), dim=-1).cpu())
        return torch.cat(out, dim=0)

    if synonyms_list is None:
        return _encode_flat(names)

    # Flatten all synonyms per category, encode in fast batches, then average & re-normalize per category
    flat_syns: list[str] = []
    spans: list[tuple[int, int]] = []
    for name, syns in zip(names, synonyms_list):
        uniq = list(dict.fromkeys([name] + [s for s in syns if s]))
        s0 = len(flat_syns)
        flat_syns.extend(uniq)
        spans.append((s0, len(flat_syns)))
    flat_embs = _encode_flat(flat_syns)
    return torch.stack([F.normalize(flat_embs[s0:s1].mean(dim=0), dim=-1) for s0, s1 in spans], dim=0)


def main() -> None:
    """CLI entrypoint for offline CLIP prototype generation."""
    parser = argparse.ArgumentParser(description="Encode COCO/Objects365/LVIS category names with CLIP/MobileCLIP.")
    parser.add_argument("--ann-json", type=Path, required=True, help="Path to COCO/O365/LVIS annotation JSON.")
    parser.add_argument("--out", type=Path, required=True, help="Output .pt file path.")
    parser.add_argument("--clip-model", type=str, default="ViT-B/32", help="CLIP architecture (default ViT-B/32).")
    parser.add_argument("--ts-model", type=str, default="", help="Optional TorchScript text encoder (e.g. mobileclip2_b.ts).")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--use-synonyms",
        action="store_true",
        help="Average prompt-ensembled embeddings across LVIS official category synonyms.",
    )
    args = parser.parse_args()

    data = json.loads(args.ann_json.read_text(encoding="utf-8"))
    cats = sorted(data["categories"], key=lambda c: int(c["id"]))
    names = [str(c["name"]) for c in cats]
    cat_ids = [int(c["id"]) for c in cats]
    freqs = [str(c.get("frequency", "")) for c in cats]
    synonyms_list = [[str(s) for s in c.get("synonyms", [])] for c in cats] if args.use_synonyms else None

    embs = encode_with_clip(
        names,
        model_name=args.clip_model,
        ts_model=args.ts_model,
        device=args.device,
        synonyms_list=synonyms_list,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embeddings": embs,
            "names": names,
            "cat_ids": cat_ids,
            "frequencies": freqs,
            "clip_model": args.ts_model or args.clip_model,
        },
        args.out,
    )
    print(f"[CLIP Prototypes] Encoded {len(names)} categories -> {tuple(embs.shape)} saved to {args.out}")


if __name__ == "__main__":
    main()
