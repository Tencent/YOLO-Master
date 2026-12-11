"""Zero-training WiSE-FT & Model Soup checkpoint merger for YOLO-Master-Loop.

Supports two zero-training anti-overfitting / generalization-recovery operations:
1. **Model Soup**: Linearly interpolate 2+ LoopDetectionModel checkpoints (e.g., peak early
   zero-shot checkpoint ``Ultra E04`` + sharp late-localization checkpoint ``Ultra E12``).
2. **Backbone WiSE-FT** (Wortsman et al., CVPR 2022): Interpolate fine-tuned MobileCLIP2
   backbone weights back toward the original Apple pretrained checkpoint to recover zero-shot
   hyperspherical alignment lost during long fine-tuning.

Example:
    # Model Soup: 0.5 * Ultra_E04 + 0.5 * Ultra_E12
    python scripts/wise_ft_soup.py \
        --ckpts runs/loop_ov/.../epoch_004.pt runs/loop_ov/.../epoch_012.pt \
        --ratios 0.5 0.5 \
        --out runs/loop_ov/.../soup_e04_e12.pt

    # Backbone WiSE-FT: 0.8 * Ultra_E12 + 0.2 * Apple MobileCLIP2-S4
    python scripts/wise_ft_soup.py \
        --ckpts runs/loop_ov/.../epoch_012.pt \
        --ratios 1.0 \
        --backbone-anchor /comp_robot/home/xu.lin/ckpts/MobileCLIP2-S4/mobileclip2_s4.pt \
        --anchor-alpha 0.2 \
        --out runs/loop_ov/.../wiseft_e12_a02.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch


def _extract_sd(blob: Any, use_ema: bool = True) -> dict[str, torch.Tensor]:
    """Extract state_dict from a YOLO-Master-Loop checkpoint."""
    if isinstance(blob, dict):
        if use_ema and isinstance(blob.get("ema"), dict):
            return blob["ema"]
        if isinstance(blob.get("model"), dict):
            return blob["model"]
        if isinstance(blob.get("state_dict"), dict):
            return blob["state_dict"]
    if not isinstance(blob, dict):
        raise ValueError("Unsupported checkpoint format (expected dict).")
    return blob


def _normalize_backbone_key(key: str) -> str:
    """Strip common Apple MobileCLIP2 / OpenCLIP prefixes to bare timm FastViT trunk key."""
    for prefix in ("image_encoder.model.", "module.visual.trunk.", "visual.trunk.", "module."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def main() -> None:
    """CLI entrypoint for WiSE-FT and Model Soup merging."""
    parser = argparse.ArgumentParser(description="WiSE-FT & Model Soup merger for YOLO-Master-Loop.")
    parser.add_argument("--ckpts", type=Path, nargs="+", required=True, help="One or more loop checkpoint .pt paths.")
    parser.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=None,
        help="Mixing weights for --ckpts (normalized to sum to 1.0; default: uniform average).",
    )
    parser.add_argument("--no-ema", action="store_true", help="Read 'model' instead of 'ema' state_dict.")
    parser.add_argument(
        "--backbone-anchor",
        type=Path,
        default=None,
        help="Optional pretrained MobileCLIP2 .pt checkpoint for backbone-only WiSE-FT interpolation.",
    )
    parser.add_argument(
        "--anchor-alpha",
        type=float,
        default=0.0,
        help="Interpolation weight toward --backbone-anchor (0.0 disables; typical: 0.1-0.3).",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output merged checkpoint .pt path.")
    args = parser.parse_args()

    n = len(args.ckpts)
    ratios = args.ratios if args.ratios is not None else [1.0 / n] * n
    if len(ratios) != n:
        raise ValueError(f"len(--ratios)={len(ratios)} must match len(--ckpts)={n}.")
    r_sum = sum(ratios)
    if r_sum <= 0.0:
        raise ValueError("--ratios must sum to a positive value.")
    ratios = [r / r_sum for r in ratios]

    use_ema = not args.no_ema
    sds = [_extract_sd(torch.load(p, map_location="cpu", weights_only=False), use_ema=use_ema) for p in args.ckpts]

    merged: dict[str, torch.Tensor] = {}
    keys = [k for k in sds[0].keys() if not k.startswith("criterion.")]
    n_interp = 0
    for k in keys:
        t0 = sds[0][k]
        if torch.is_floating_point(t0) and all(k in sd and sd[k].shape == t0.shape for sd in sds[1:]):
            acc = t0.float() * ratios[0]
            for sd, r in zip(sds[1:], ratios[1:]):
                acc = acc + sd[k].float() * r
            merged[k] = acc.to(dtype=t0.dtype)
            n_interp += 1
        else:
            merged[k] = t0.clone()

    n_wise = 0
    if args.backbone_anchor is not None and args.anchor_alpha > 0.0:
        alpha = float(args.anchor_alpha)
        raw_anchor = torch.load(args.backbone_anchor, map_location="cpu", weights_only=False)
        anchor_sd = raw_anchor.get("state_dict", raw_anchor) if isinstance(raw_anchor, dict) else raw_anchor
        anchor_map = {_normalize_backbone_key(k): v for k, v in anchor_sd.items() if isinstance(v, torch.Tensor)}

        for k, v in list(merged.items()):
            if not torch.is_floating_point(v):
                continue
            # Match MobileCLIP2Backbone keys: e.g., "model.0.backbone.<trunk_key>"
            if ".backbone." in k:
                trunk_k = k.split(".backbone.", 1)[1]
                if trunk_k in anchor_map and anchor_map[trunk_k].shape == v.shape:
                    merged[k] = ((1.0 - alpha) * v.float() + alpha * anchor_map[trunk_k].float()).to(dtype=v.dtype)
                    n_wise += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ema": merged, "model": merged, "meta": {"ckpts": [str(p) for p in args.ckpts], "ratios": ratios, "anchor": str(args.backbone_anchor), "anchor_alpha": args.anchor_alpha}}, args.out)
    print(
        f"[WiSE-FT/Soup] Saved {args.out} | soup_tensors={n_interp}/{len(keys)} | "
        f"backbone_wise_ft_tensors={n_wise} (alpha={args.anchor_alpha})"
    )


if __name__ == "__main__":
    main()
