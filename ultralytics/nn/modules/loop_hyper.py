"""Hyper-tier Prelude backbone wrapping dense multi-teacher ViT encoders (e.g. C-RADIOv4-SO400M).

Converts single-stride ViT spatial patch tokens ``[B, H_p * W_p, D]`` into a multi-scale
``[P3/8, P4/16, P5/32]`` pyramid with unified channel width ``out_channels`` (default ``512``)
via a lightweight ViTDet-style convolutional pyramid adapter so ``SharedLoopBlock`` and
``OpenCodaHead`` plug in unchanged.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBNAct(nn.Module):
    """Compact Conv2d + BatchNorm2d + SiLU block (TensorRT FP16 friendly)."""

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, g: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, padding=k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ViTPyramidAdapter(nn.Module):
    """ViTDet-style multi-scale adapter: ``[B, D, H/16, W/16] -> [P3/8, P4/16, P5/32]``."""

    def __init__(self, in_dim: int, out_channels: int = 512) -> None:
        super().__init__()
        c = int(out_channels)
        # P3/8: upsample 2x then sharpen local boundaries with DWConv3x3 + PWConv1x1.
        self.p3_up = nn.Sequential(
            nn.ConvTranspose2d(in_dim, c, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(c, eps=1e-3, momentum=0.03),
            nn.SiLU(),
            _ConvBNAct(c, c, k=3, g=c),
            _ConvBNAct(c, c, k=1),
        )
        # P4/16: direct projection + local 3x3 depthwise mixing.
        self.p4_proj = nn.Sequential(
            _ConvBNAct(in_dim, c, k=1),
            _ConvBNAct(c, c, k=3, g=c),
            _ConvBNAct(c, c, k=1),
        )
        # P5/32: stride-2 downsampling for global semantic context.
        self.p5_down = nn.Sequential(
            _ConvBNAct(in_dim, c, k=1),
            _ConvBNAct(c, c, k=3, s=2, g=c),
            _ConvBNAct(c, c, k=1),
        )

    def forward(self, feat_p4: torch.Tensor, target_hw_p4: tuple[int, int] | None = None) -> list[torch.Tensor]:
        if target_hw_p4 is not None and feat_p4.shape[-2:] != target_hw_p4:
            feat_p4 = F.interpolate(feat_p4, size=target_hw_p4, mode="bilinear", align_corners=False)
        return [self.p3_up(feat_p4), self.p4_proj(feat_p4), self.p5_down(feat_p4)]


class RADIOPreludeBackbone(nn.Module):
    """Hyper-tier Prelude backbone backed by local ``C-RADIOv4-SO400M`` (or any compatible HuggingFace ViT).

    Args:
        model_path (str): Local directory (or HF repo id) for the pretrained vision encoder.
        out_channels (int): Unified output pyramid channel width ``C`` (default ``512``).
        freeze_backbone (bool): If True, freeze encoder trunk (except optional last N blocks).
        unfreeze_last_blocks (int): Number of final transformer blocks to keep trainable when frozen.
        patch_stride (int): Expected encoder patch stride (default ``16``).
    """

    def __init__(
        self,
        model_path: str = "/comp_robot/home/xu.lin/ckpts/C-RADIOv4-SO400M",
        out_channels: int = 512,
        freeze_backbone: bool = True,
        unfreeze_last_blocks: int = 4,
        patch_stride: int = 16,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.model_path = str(model_path)
        self.out_channels = int(out_channels)
        self.patch_stride = int(patch_stride)

        local_only = Path(self.model_path).exists()
        self.encoder = AutoModel.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            local_files_only=local_only,
        )
        # Infer hidden dimension across RADIO / ViT / SigLIP config conventions.
        in_dim = self._infer_embed_dim(self.encoder)
        self.in_dim = in_dim
        self.adapter = ViTPyramidAdapter(in_dim=in_dim, out_channels=self.out_channels)

        if freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad = False
            n_unfreeze = max(0, int(unfreeze_last_blocks))
            if n_unfreeze > 0:
                blocks = self._find_transformer_blocks(self.encoder)
                if not blocks:
                    raise RuntimeError(
                        f"Requested unfreeze_last_blocks={n_unfreeze}, but no transformer blocks found on "
                        f"{type(self.encoder).__name__}."
                    )
                for blk in blocks[-n_unfreeze:]:
                    for p in blk.parameters():
                        p.requires_grad = True
                # Also unfreeze final trunk norm if present right after the blocks.
                for owner in (
                    getattr(getattr(self.encoder, "radio_model", None), "model", None),
                    getattr(self.encoder, "model", None),
                    self.encoder,
                ):
                    norm = getattr(owner, "norm", None) if owner is not None else None
                    if isinstance(norm, nn.Module):
                        for p in norm.parameters():
                            p.requires_grad = True
                        break

    @staticmethod
    def _infer_embed_dim(encoder: nn.Module) -> int:
        candidates = (
            encoder,
            getattr(encoder, "radio_model", None),
            getattr(getattr(encoder, "radio_model", None), "model", None),
            getattr(encoder, "model", None),
            getattr(encoder, "config", None),
        )
        for obj in candidates:
            if obj is None:
                continue
            for attr in ("embed_dim", "hidden_size", "num_features"):
                v = getattr(obj, attr, None)
                if isinstance(v, int) and v > 0:
                    return v
        raise RuntimeError(f"Could not infer embedding dim from encoder {type(encoder).__name__}.")

    @staticmethod
    def _find_transformer_blocks(encoder: nn.Module) -> list[nn.Module]:
        """Locate transformer block sequence for partial unfreezing (supports ModuleList and Sequential)."""
        explicit_paths = (
            getattr(getattr(getattr(encoder, "radio_model", None), "model", None), "blocks", None),
            getattr(getattr(encoder, "model", None), "blocks", None),
            getattr(encoder, "blocks", None),
            getattr(getattr(encoder, "encoder", None), "layers", None),
            getattr(getattr(encoder, "encoder", None), "layer", None),
        )
        for cand in explicit_paths:
            if isinstance(cand, (nn.ModuleList, nn.Sequential)) and len(cand) > 0:
                return list(cand)
        best: list[nn.Module] = []
        for mod in encoder.modules():
            if isinstance(mod, (nn.ModuleList, nn.Sequential)) and len(mod) > len(best):
                best = list(mod)
        return best

    def _tokens_to_spatial(self, x: torch.Tensor, spatial_tokens: torch.Tensor) -> torch.Tensor:
        bs, n_tok, dim = spatial_tokens.shape
        h_in, w_in = int(x.shape[-2]), int(x.shape[-1])
        h_est = max(1, h_in // self.patch_stride)
        w_est = max(1, w_in // self.patch_stride)
        if h_est * w_est == n_tok:
            h_p, w_p = h_est, w_est
        else:
            side = int(round(math.sqrt(n_tok)))
            if side * side == n_tok:
                h_p, w_p = side, side
            else:
                raise RuntimeError(f"Cannot reshape {n_tok} spatial tokens for input {h_in}x{w_in}.")
        return spatial_tokens.transpose(1, 2).contiguous().view(bs, dim, h_p, w_p)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract ``[P3/8, P4/16, P5/32]`` pyramid at ``self.out_channels`` width."""
        out = self.encoder(x)
        # RADIO models return (summary, spatial_features) tuple; HF ViTs return BaseModelOutput.
        if isinstance(out, (tuple, list)):
            spatial = out[1]
        elif hasattr(out, "last_hidden_state"):
            spatial = out.last_hidden_state
            # Strip leading CLS token if present.
            n_tok = spatial.shape[1]
            h_est = max(1, int(x.shape[-2]) // self.patch_stride)
            w_est = max(1, int(x.shape[-1]) // self.patch_stride)
            if n_tok == h_est * w_est + 1:
                spatial = spatial[:, 1:, :]
        else:
            raise RuntimeError(f"Unsupported encoder output type: {type(out).__name__}")

        if spatial.ndim == 3:
            feat_p4 = self._tokens_to_spatial(x, spatial)
        elif spatial.ndim == 4:
            feat_p4 = spatial
        else:
            raise RuntimeError(f"Unexpected spatial feature shape: {tuple(spatial.shape)}")

        target_p4 = (max(1, int(x.shape[-2]) // 16), max(1, int(x.shape[-1]) // 16))
        return self.adapter(feat_p4.to(dtype=self.adapter.p4_proj[0].conv.weight.dtype), target_hw_p4=target_p4)
