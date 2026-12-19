"""Zero-training WiSE-FT & Model Soup checkpoint merger for YOLO-Master-Loop.

Supports two zero-training anti-overfitting / generalization-recovery operations:
1. **Model Soup**: Linearly interpolate 2+ LoopDetectionModel checkpoints (e.g.,
   ``Ultra-v4 E16`` + ``Ultra-v6 E10`` + ``Ultra-v7``). Automatically folds MoLoRA
   adapters into plain Conv2d weights when mixing MoLoRA and non-MoLoRA checkpoints.
2. **Backbone WiSE-FT** (Wortsman et al., CVPR 2022): Interpolate fine-tuned MobileCLIP2
   backbone weights back toward the original Apple pretrained checkpoint (including
   ``MobileCLIP2-S4`` ``stem.``/``stages.`` -> ``stem_``/``stages_`` timm feature-pyramid
   remapping and ``.base_layer.`` MoLoRA keys) to recover zero-shot hyperspherical alignment.

Example:
    # Model Soup: 0.25 * Ultra-v4_E16 + 0.35 * Ultra-v6_E10 + 0.40 * Ultra-v7
    python scripts/wise_ft_soup.py \
        --ckpts runs/.../v4_e16.pt runs/.../v6_e10.pt runs/.../v7_e08.pt \
        --ratios 0.25 0.35 0.40 \
        --out runs/loop_ov/soup_v4_v6_v7.pt

    # Backbone WiSE-FT: 0.85 * Ultra-v7 + 0.15 * Apple MobileCLIP2-S4
    python scripts/wise_ft_soup.py \
        --ckpts runs/.../v7_e08.pt \
        --ratios 1.0 \
        --backbone-anchor /comp_robot/home/xu.lin/ckpts/MobileCLIP2-S4/mobileclip2_s4.pt \
        --anchor-alpha 0.15 \
        --out runs/loop_ov/wiseft_v7_a015.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from scripts.merge_molora_checkpoint import has_molora_keys, merge_molora_state_dict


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
        raise TypeError("Unsupported checkpoint format (expected dict).")
    return blob


def _normalize_backbone_key(key: str) -> str:
    """Strip common Apple MobileCLIP2 / OpenCLIP prefixes to bare timm FastViT trunk key."""
    for prefix in ("image_encoder.model.", "module.visual.trunk.", "visual.trunk.", "module."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _build_anchor_map(anchor_sd: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Build lookup map supporting both raw timm trunk keys and features_only stem_/stages_ keys."""
    anchor_map: dict[str, torch.Tensor] = {}
    for k, v in anchor_sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        norm_k = _normalize_backbone_key(k)
        anchor_map[norm_k] = v
        feat_k = norm_k.replace("stem.", "stem_").replace("stages.", "stages_")
        if feat_k != norm_k:
            anchor_map.setdefault(feat_k, v)
    return anchor_map


def soup_state_dicts(
    sds: list[dict[str, torch.Tensor]],
    ratios: list[float],
    *,
    merge_molora: str = "auto",
    molora_mode: str = "ema",
    anchor_sd: dict[str, Any] | None = None,
    anchor_alpha: float = 0.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Interpolate multiple LoopDetectionModel state_dicts with optional MoLoRA folding and Backbone WiSE-FT."""
    if len(sds) != len(ratios):
        raise ValueError(f"len(sds)={len(sds)} must match len(ratios)={len(ratios)}.")
    r_sum = sum(ratios)
    if r_sum <= 0.0:
        raise ValueError("ratios must sum to a positive value.")
    norm_ratios = [float(r) / r_sum for r in ratios]

    molora_flags = [has_molora_keys(sd) for sd in sds]
    should_merge = (
        merge_molora == "always"
        or (merge_molora == "auto" and any(molora_flags) and (not all(molora_flags) or anchor_alpha > 0.0))
    )

    prepped_sds: list[dict[str, torch.Tensor]] = []
    molora_merged_counts: list[int] = []
    for sd, is_ml in zip(sds, molora_flags):
        if should_merge and is_ml:
            m_sd, st = merge_molora_state_dict(sd, mode=molora_mode, alpha_mult=2.0, use_rslora=True)
            prepped_sds.append(m_sd)
            molora_merged_counts.append(int(st["layers_merged"]))
        else:
            prepped_sds.append(sd)
            molora_merged_counts.append(0)

    merged: dict[str, torch.Tensor] = {}
    keys = [k for k in prepped_sds[0] if not k.startswith("criterion.")]
    n_interp = 0
    skipped_shape_or_missing: list[str] = []
    for k in keys:
        t0 = prepped_sds[0][k]
        if torch.is_floating_point(t0) and all(k in sd and sd[k].shape == t0.shape for sd in prepped_sds[1:]):
            acc = t0.float() * norm_ratios[0]
            for sd, r in zip(prepped_sds[1:], norm_ratios[1:]):
                acc = acc + sd[k].float() * r
            merged[k] = acc.to(dtype=t0.dtype)
            n_interp += 1
        else:
            merged[k] = t0.clone()
            if torch.is_floating_point(t0) and len(prepped_sds) > 1:
                skipped_shape_or_missing.append(k)

    n_wise = 0
    if anchor_sd is not None and anchor_alpha > 0.0:
        alpha = float(anchor_alpha)
        anchor_map = _build_anchor_map(anchor_sd)
        for k, v in list(merged.items()):
            if not torch.is_floating_point(v) or ".backbone." not in k:
                continue
            trunk_k = k.split(".backbone.", 1)[1]
            cand_keys = [trunk_k]
            if ".base_layer." in trunk_k:
                cand_keys.append(trunk_k.replace(".base_layer.", "."))
            matched = next((anchor_map[ck] for ck in cand_keys if ck in anchor_map and anchor_map[ck].shape == v.shape), None)
            if matched is not None:
                merged[k] = ((1.0 - alpha) * v.float() + alpha * matched.float()).to(dtype=v.dtype)
                n_wise += 1

    stats = {
        "ratios": norm_ratios,
        "soup_tensors": n_interp,
        "total_tensors": len(keys),
        "skipped_float_keys": skipped_shape_or_missing,
        "molora_merged_layers": molora_merged_counts,
        "backbone_wise_ft_tensors": n_wise,
        "anchor_alpha": float(anchor_alpha),
    }
    return merged, stats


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
        "--merge-molora",
        type=str,
        default="auto",
        choices=["auto", "always", "never"],
        help="Fold MoLoRA adapters into plain Conv2d before souping ('auto' merges on mixed checkpoints or WiSE-FT).",
    )
    parser.add_argument("--molora-mode", type=str, default="ema", choices=["ema", "uniform"])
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
    use_ema = not args.no_ema
    sds = [_extract_sd(torch.load(p, map_location="cpu", weights_only=False), use_ema=use_ema) for p in args.ckpts]

    anchor_sd: dict[str, Any] | None = None
    if args.backbone_anchor is not None and args.anchor_alpha > 0.0:
        raw_anchor = torch.load(args.backbone_anchor, map_location="cpu", weights_only=False)
        anchor_sd = raw_anchor.get("state_dict", raw_anchor) if isinstance(raw_anchor, dict) else raw_anchor

    merged, stats = soup_state_dicts(
        sds,
        ratios,
        merge_molora=args.merge_molora,
        molora_mode=args.molora_mode,
        anchor_sd=anchor_sd,
        anchor_alpha=args.anchor_alpha,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ema": merged,
            "model": merged,
            "meta": {
                "ckpts": [str(p) for p in args.ckpts],
                "anchor": str(args.backbone_anchor) if args.backbone_anchor else None,
                **stats,
            },
        },
        args.out,
    )
    print(
        f"[WiSE-FT/Soup] Saved {args.out} | soup_tensors={stats['soup_tensors']}/{stats['total_tensors']} | "
        f"molora_merged={stats['molora_merged_layers']} | "
        f"backbone_wise_ft_tensors={stats['backbone_wise_ft_tensors']} (alpha={args.anchor_alpha})"
    )
    if stats["skipped_float_keys"]:
        print(f"  [Skipped non-matching float keys ({len(stats['skipped_float_keys'])})]: {stats['skipped_float_keys'][:6]}")


if __name__ == "__main__":
    main()
