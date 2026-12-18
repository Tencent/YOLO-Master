#!/usr/bin/env python3
"""Lossless MoLoRA-to-plain-layer checkpoint merger for YOLO-Master-Loop.

Folds ``MoLoRALayer`` expert deltas (``W_merged = W_base + sum_e w_e * scale * B_e @ A_e``)
directly into standard ``nn.Conv2d`` / ``nn.Linear`` weights so that a MoLoRA-trained
checkpoint (e.g., ``Ultra-v6`` with 56 Stage 3-4 FFN ``MoLoRALayer`` blocks) can be:

1. Warm-started into full unfrozen low-LR training (``Ultra-v7``) without dropping the 56
   adapted backbone layers.
2. Loaded cleanly as a frozen ``family_teacher`` for Recurrent Dynamics Distillation (RDD).
3. Combined in zero-cost ``wise_ft_soup.py`` Model Soup with non-MoLoRA checkpoints.
4. Exported to ONNX / TensorRT FP16 with zero adapter routing overhead.

Example:
    python scripts/merge_molora_checkpoint.py \
        --in runs/loop_ov/v6_fastvit_u_s4_super18k_v3det_ego_from_v4e08_10e/epoch_006.pt \
        --out runs/loop_ov/v6_fastvit_u_s4_super18k_v3det_ego_from_v4e08_10e/epoch_006_merged.pt \
        --verify-cfg ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v3_semfb.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from ultralytics.nn.peft.molora.utils import _fold_delta_for_groups, _molora_scales


def has_molora_keys(sd: dict[str, Any]) -> bool:
    """Return True if a state_dict contains MoLoRA wrapper keys (``.base_layer.`` + ``.experts.``)."""
    has_base = any(".base_layer.weight" in k for k in sd)
    has_experts = any(".experts.0.lora_A.weight" in k for k in sd)
    return has_base and has_experts


def _extract_expert_indices(sd: dict[str, Any], prefix: str) -> list[int]:
    """Return sorted integer expert indices present under ``<prefix>.experts.<e>.lora_A.weight``."""
    marker = f"{prefix}.experts."
    suffix = ".lora_A.weight"
    indices: list[int] = []
    for k in sd:
        if k.startswith(marker) and k.endswith(suffix):
            mid = k[len(marker) : -len(suffix)]
            if mid.isdigit():
                indices.append(int(mid))
    return sorted(indices)


def _compute_expert_delta(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    base_weight: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Compute full-rank weight delta matching ``MoLoRALayer.merge_weights`` for Conv2d or Linear."""
    a_f = lora_a.detach().float()
    b_f = lora_b.detach().float()
    if base_weight.ndim == 4:
        # Conv2d: lora_A is [r, in_c, 1, 1], lora_B is [out_c, r // groups, kH, kW]
        a_2d = a_f.squeeze(-1).squeeze(-1)  # [r, in_c]
        r = a_2d.shape[0]
        r_per_g = b_f.shape[1]
        b_groups = max(1, r // max(r_per_g, 1))
        if b_groups == 1:
            delta = torch.einsum("orkw,ri->oikw", b_f, a_2d) * scale
        else:
            out_c = b_f.shape[0]
            bg = b_f.view(b_groups, out_c // b_groups, r_per_g, *b_f.shape[2:])
            ag = a_2d.view(b_groups, r_per_g, a_2d.shape[1])
            delta = torch.einsum("gorkw,gri->goikw", bg, ag).reshape(out_c, a_2d.shape[1], *b_f.shape[2:]) * scale
        base_groups = max(1, delta.shape[1] // max(base_weight.shape[1], 1))
        return _fold_delta_for_groups(delta, base_groups)
    if base_weight.ndim == 2:
        # Linear: lora_A is [r, in_f], lora_B is [out_f, r]
        return (b_f @ a_f) * scale
    raise ValueError(f"Unsupported MoLoRA base_weight ndim={base_weight.ndim} (expected 2 or 4).")


def merge_molora_state_dict(
    sd: dict[str, torch.Tensor],
    *,
    mode: str = "ema",
    alpha_mult: float = 2.0,
    alpha_override: float | None = None,
    use_rslora: bool = True,
    drop_criterion: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Fold all ``MoLoRALayer`` wrappers in a state_dict into plain Conv2d/Linear weights.

    Args:
        sd: Source state_dict (may or may not contain MoLoRA layers).
        mode: Expert weighting strategy, ``"ema"`` (uses stored ``_usage_ema`` buffer, matching
            ``MoLoRALayer.merge_weights(mode='ema')``) or ``"uniform"`` (``1 / E``).
        alpha_mult: Multiplier ``alpha = r * alpha_mult`` when ``alpha_override`` is None
            (matches ``train_loop_probe.py``'s ``alpha = float(molora_rank * 2)``).
        alpha_override: Explicit LoRA ``alpha`` if not equal to ``r * alpha_mult``.
        use_rslora: Whether rsLoRA scaling ``alpha / sqrt(r)`` was used (default True in ``MoLoRAConfig``).
        drop_criterion: If True, omit ``criterion.*`` keys from the returned state_dict.

    Returns:
        Tuple of ``(merged_state_dict, merge_stats)``.
    """
    if mode not in {"ema", "uniform"}:
        raise ValueError(f"Unsupported merge mode {mode!r}; expected 'ema' or 'uniform'.")

    prefixes: list[str] = []
    for k in sd:
        if k.endswith(".base_layer.weight"):
            prefix = k[: -len(".base_layer.weight")]
            if f"{prefix}.experts.0.lora_A.weight" in sd:
                prefixes.append(prefix)
    prefixes = sorted(set(prefixes))

    if not prefixes:
        out = {
            k: (v.clone() if isinstance(v, torch.Tensor) else v)
            for k, v in sd.items()
            if not (drop_criterion and k.startswith("criterion."))
        }
        return out, {"layers_merged": 0, "mode": mode, "use_rslora": use_rslora}

    prefix_markers = tuple(f"{p}." for p in prefixes)
    merged: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if drop_criterion and k.startswith("criterion."):
            continue
        if k.startswith(prefix_markers):
            continue
        merged[k] = v.clone() if isinstance(v, torch.Tensor) else v

    rel_norms: list[float] = []
    ranks_seen: set[int] = set()
    experts_seen: set[int] = set()
    ema_used_count = 0

    for prefix in prefixes:
        base_w = sd[f"{prefix}.base_layer.weight"]
        expert_ids = _extract_expert_indices(sd, prefix)
        if not expert_ids:
            merged[f"{prefix}.weight"] = base_w.clone()
            if f"{prefix}.base_layer.bias" in sd:
                merged[f"{prefix}.bias"] = sd[f"{prefix}.base_layer.bias"].clone()
            continue

        num_experts = len(expert_ids)
        experts_seen.add(num_experts)

        weights: list[float]
        usage_key = f"{prefix}._usage_ema"
        if mode == "ema" and usage_key in sd and sd[usage_key].numel() == num_experts:
            u = sd[usage_key].detach().float().cpu()
            if torch.isfinite(u).all() and float(u.clamp_min(0).sum()) > 0.0:
                u = u.clamp_min(0)
                weights = (u / u.sum()).tolist()
                ema_used_count += 1
            else:
                weights = [1.0 / num_experts] * num_experts
        else:
            weights = [1.0 / num_experts] * num_experts

        delta_acc = torch.zeros_like(base_w, dtype=torch.float32)
        for w_e, eid in zip(weights, expert_ids):
            lora_a = sd[f"{prefix}.experts.{eid}.lora_A.weight"]
            lora_b = sd[f"{prefix}.experts.{eid}.lora_B.weight"]
            r = int(lora_a.shape[0])
            ranks_seen.add(r)
            alpha = float(alpha_override) if alpha_override is not None else float(r) * float(alpha_mult)
            scale = _molora_scales(r, alpha, use_rslora=use_rslora) * float(w_e)
            delta_acc = delta_acc + _compute_expert_delta(lora_a, lora_b, base_w, scale)

        base_norm = float(base_w.detach().float().norm().item())
        delta_norm = float(delta_acc.norm().item())
        rel_norms.append(delta_norm / max(base_norm, 1e-8))

        merged[f"{prefix}.weight"] = (base_w.detach().float() + delta_acc).to(dtype=base_w.dtype)
        bias_key = f"{prefix}.base_layer.bias"
        if bias_key in sd:
            merged[f"{prefix}.bias"] = sd[bias_key].clone()

    stats = {
        "layers_merged": len(prefixes),
        "mode": mode,
        "ema_buffers_used": ema_used_count,
        "use_rslora": bool(use_rslora),
        "ranks": sorted(ranks_seen),
        "num_experts": sorted(experts_seen),
        "mean_delta_rel_norm": float(sum(rel_norms) / max(len(rel_norms), 1)),
        "max_delta_rel_norm": float(max(rel_norms)) if rel_norms else 0.0,
    }
    return merged, stats


def merge_molora_checkpoint(
    in_path: Path,
    out_path: Path,
    *,
    mode: str = "ema",
    alpha_mult: float = 2.0,
    alpha_override: float | None = None,
    use_rslora: bool = True,
    drop_criterion: bool = True,
) -> dict[str, Any]:
    """Load a YOLO-Master-Loop checkpoint, merge MoLoRA in both ``ema`` and ``model``, and save."""
    ckpt = torch.load(in_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError(f"Unsupported checkpoint format in {in_path}: expected dict.")

    out_ckpt: dict[str, Any] = {}
    stats_by_branch: dict[str, Any] = {}

    if "ema" in ckpt or "model" in ckpt:
        for k, v in ckpt.items():
            if k in {"ema", "model"} and isinstance(v, dict):
                merged_sd, st = merge_molora_state_dict(
                    v,
                    mode=mode,
                    alpha_mult=alpha_mult,
                    alpha_override=alpha_override,
                    use_rslora=use_rslora,
                    drop_criterion=drop_criterion,
                )
                out_ckpt[k] = merged_sd
                stats_by_branch[k] = st
            elif k == "args" and isinstance(v, dict):
                args_copy = dict(v)
                args_copy["backbone_molora"] = False
                args_copy["molora_merged_from"] = str(in_path)
                out_ckpt[k] = args_copy
            else:
                out_ckpt[k] = v
    else:
        merged_sd, st = merge_molora_state_dict(
            ckpt,
            mode=mode,
            alpha_mult=alpha_mult,
            alpha_override=alpha_override,
            use_rslora=use_rslora,
            drop_criterion=drop_criterion,
        )
        out_ckpt = {"ema": merged_sd, "model": merged_sd}
        stats_by_branch["state_dict"] = st

    out_ckpt["molora_merge_meta"] = {
        "source": str(in_path),
        "mode": mode,
        "alpha_mult": alpha_mult,
        "alpha_override": alpha_override,
        "use_rslora": use_rslora,
        "branches": stats_by_branch,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, out_path)
    return out_ckpt["molora_merge_meta"]


def _verify_against_cfg(out_path: Path, cfg: str) -> None:
    """Instantiate a plain LoopDetectionModel (without MoLoRA) and verify exact state_dict compatibility."""
    from ultralytics.nn.tasks import LoopDetectionModel

    ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("ema") or ckpt.get("model") or ckpt
    proto_keys = [k for k in sd if k.endswith(".prototypes")]
    nc = int(sd[proto_keys[0]].shape[0]) if proto_keys else 365
    model = LoopDetectionModel(cfg, nc=nc, verbose=False)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed = (".fb_convs.", ".fb_sem_proj.", ".fb_sem_convs.", ".alpha_geo.", ".text_adapter")
    bad_missing = [k for k in missing if not any(tok in k for tok in allowed)]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"[Verify FAILED] Merged checkpoint does not match plain {cfg}: "
            f"missing={bad_missing[:8]}, unexpected={unexpected[:8]}"
        )
    print(f"[Verify OK] Plain {cfg} (nc={nc}) loaded {len(sd)} merged tensors with 0 unexpected / 0 bad missing keys.")


def main() -> None:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Merge MoLoRA adapters into plain Conv2d/Linear weights.")
    parser.add_argument("--in", dest="in_path", type=Path, required=True, help="Input MoLoRA checkpoint .pt path.")
    parser.add_argument("--out", dest="out_path", type=Path, required=True, help="Output merged plain .pt path.")
    parser.add_argument("--mode", type=str, default="ema", choices=["ema", "uniform"])
    parser.add_argument("--alpha-mult", type=float, default=2.0, help="alpha = r * alpha_mult (default 2.0).")
    parser.add_argument("--alpha", type=float, default=None, help="Optional explicit alpha override.")
    parser.add_argument("--no-rslora", action="store_true", help="Disable rsLoRA scaling (use alpha/r instead).")
    parser.add_argument(
        "--verify-cfg",
        type=str,
        default="",
        help="Optional LoopDetectionModel YAML cfg to verify zero-mismatch loading after merge.",
    )
    args = parser.parse_args()

    meta = merge_molora_checkpoint(
        args.in_path,
        args.out_path,
        mode=args.mode,
        alpha_mult=args.alpha_mult,
        alpha_override=args.alpha,
        use_rslora=not args.no_rslora,
    )
    for branch, st in meta["branches"].items():
        print(
            f"[MoLoRA Merge:{branch}] layers={st['layers_merged']} | mode={st['mode']} | "
            f"ema_used={st.get('ema_buffers_used', 0)} | r={st.get('ranks')} | E={st.get('num_experts')} | "
            f"rslora={st['use_rslora']} | delta/base mean={st.get('mean_delta_rel_norm', 0.0):.4f}, "
            f"max={st.get('max_delta_rel_norm', 0.0):.4f}"
        )
    print(f"[MoLoRA Merge] Saved plain checkpoint -> {args.out_path}")
    if args.verify_cfg:
        _verify_against_cfg(args.out_path, args.verify_cfg)


if __name__ == "__main__":
    main()
