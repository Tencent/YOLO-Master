"""Zero-inference-overhead Dense Foundation Teacher Distiller (DINOv3 / DINOv2 / SAM).

Aligns ``LoopDetectionModel``'s ``[P3, P4, P5]`` feature pyramid during **training only** to a
frozen self-supervised vision foundation encoder (e.g., ModelScope ``facebook/dinov3-vitl16-pretrain-lvd1689m``
or ``facebook/dinov3-convnext-large-pretrain-lvd1689m``). At inference/export time this module is
completely discarded (**0 extra parameters, 0 ms latency overhead**).

Combines two complementary geometric distillation losses on ``P3/P4`` (and optional ``P5``):
  1. **Spatial Cosine Feature Alignment**: ``1 - cos(proj(F_s), F_t)`` after bilinearly matching
     spatial grids — transfers sharp object boundaries, part structure, and small-object cues.
  2. **Patch-Affinity Gram Distillation** (inspired by DINOv3 Gram Anchoring): matches the
     normalized pairwise cosine similarity matrix ``S = F @ F^T`` on a strided spatial grid so
     foreground-vs-background and multi-object separation transfer without forcing exact channel scale.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn


class DenseFoundationDistiller(nn.Module):
    """Training-only ``1x1`` projection adapters + Cosine & Gram affinity distillation loss.

    Args:
        student_channels (list[int] | tuple[int, ...]): Channel widths for student ``[P3, P4, P5]``.
        teacher_dim (int): Channel dimension of the frozen dense teacher feature map (e.g., 1024
            for DINOv3 ViT-L/16, 384 for DINOv3 ViT-S/16, 1536 for DINOv3 ConvNeXt-Large).
        scale_indices (tuple[int, ...]): Which student pyramid indices to align (default ``(0, 1)``
            for ``P3`` and ``P4`` — highest ROI for ``AP75 / AP_s / AP_f``).
        gram_weight (float): Weight on patch-affinity Gram relational loss (default 0.5).
        gram_max_grid (int): Maximum spatial grid side when computing Gram matrix (default 16 -> 256 tokens).
    """

    def __init__(
        self,
        student_channels: list[int] | tuple[int, ...] = (384, 384, 384),
        teacher_dim: int = 1024,
        scale_indices: tuple[int, ...] = (0, 1),
        gram_weight: float = 0.5,
        gram_max_grid: int = 16,
    ) -> None:
        """Initialize training-only projection adapters."""
        super().__init__()
        self.student_channels = [int(c) for c in student_channels]
        self.teacher_dim = int(teacher_dim)
        self.scale_indices = tuple(int(i) for i in scale_indices if 0 <= int(i) < len(self.student_channels))
        self.gram_weight = float(gram_weight)
        self.gram_max_grid = max(4, int(gram_max_grid))

        self.adapters = nn.ModuleDict(
            {
                str(i): nn.Sequential(
                    nn.Conv2d(self.student_channels[i], self.teacher_dim, kernel_size=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, self.teacher_dim), num_channels=self.teacher_dim),
                )
                for i in self.scale_indices
            }
        )

    def _compute_gram_loss(self, fs_norm: torch.Tensor, ft_norm: torch.Tensor) -> torch.Tensor:
        """Match pairwise spatial cosine Gram matrix on a pooled grid (<= gram_max_grid^2 tokens)."""
        _bs, _c, h, w = ft_norm.shape
        if max(h, w) > self.gram_max_grid:
            gs = (self.gram_max_grid, self.gram_max_grid)
            fs_g = F.normalize(F.adaptive_avg_pool2d(fs_norm, gs), dim=1)
            ft_g = F.normalize(F.adaptive_avg_pool2d(ft_norm, gs), dim=1)
        else:
            fs_g, ft_g = fs_norm, ft_norm

        s_flat = fs_g.flatten(2).transpose(1, 2)  # [B, M, C]
        t_flat = ft_g.flatten(2).transpose(1, 2)  # [B, M, C]
        gram_s = torch.bmm(s_flat, s_flat.transpose(1, 2))  # [B, M, M]
        gram_t = torch.bmm(t_flat, t_flat.transpose(1, 2))  # [B, M, M]
        return F.smooth_l1_loss(gram_s, gram_t)

    def forward(
        self,
        student_feats: list[torch.Tensor],
        teacher_feat_map: torch.Tensor,
        return_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Compute combined Cosine + Gram dense distillation loss.

        Args:
            student_feats (list[torch.Tensor]): Student pyramid ``[P3, P4, P5]``.
            teacher_feat_map (torch.Tensor): Frozen teacher dense spatial map ``[B, C_t, H_t, W_t]``.
            return_stats (bool): If True, also return scalar diagnostics dict.

        Returns:
            Scalar loss tensor (or ``(loss, stats_dict)`` when ``return_stats=True``).
        """
        ft = teacher_feat_map.detach().float()
        t_h, t_w = int(ft.shape[-2]), int(ft.shape[-1])
        ft_norm = F.normalize(ft, dim=1)

        total_cos = ft.new_zeros(())
        total_gram = ft.new_zeros(())
        n_scales = 0
        for idx in self.scale_indices:
            if idx >= len(student_feats):
                continue
            fs = student_feats[idx]
            proj = self.adapters[str(idx)](fs).float()
            if proj.shape[-2:] != (t_h, t_w):
                proj = F.interpolate(proj, size=(t_h, t_w), mode="bilinear", align_corners=False)
            fs_norm = F.normalize(proj, dim=1)
            cos_loss = (1.0 - (fs_norm * ft_norm).sum(dim=1)).mean()
            total_cos = total_cos + cos_loss
            if self.gram_weight > 0.0:
                total_gram = total_gram + self._compute_gram_loss(fs_norm, ft_norm)
            n_scales += 1

        if n_scales == 0:
            zero = ft.new_zeros(())
            return (zero, {"cos": 0.0, "gram": 0.0}) if return_stats else zero

        avg_cos = total_cos / float(n_scales)
        avg_gram = total_gram / float(n_scales)
        total = avg_cos + self.gram_weight * avg_gram
        if return_stats:
            return total, {"cos": float(avg_cos.detach()), "gram": float(avg_gram.detach())}
        return total


class FrozenDINOv3Teacher:
    """Lightweight frozen wrapper returning dense spatial patch maps ``[B, C_t, H_t, W_t]``.

    Supports local directories (downloaded from ModelScope / HuggingFace) via ``transformers``
    or custom ``timm`` backbones, automatically dropping CLS + register tokens for ViT variants.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: torch.device,
        *,
        dtype: torch.dtype = torch.bfloat16,
        input_size: int = 512,
    ) -> None:
        """Load frozen DINOv3 / DINOv2 teacher onto ``device``."""
        self.model_path = str(model_path)
        self.device = device
        self.dtype = dtype if device.type == "cuda" else torch.float32
        self.input_size = int(input_size)

        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(self.model_path, trust_remote_code=True)
        self.model.to(device=device, dtype=self.dtype).eval()
        for p in self.model.parameters():
            p.requires_grad = False

        cfg = self.model.config
        self.num_register_tokens = int(getattr(cfg, "num_register_tokens", 0))
        self.patch_size = int(getattr(cfg, "patch_size", 16))
        self.hidden_size = int(getattr(cfg, "hidden_size", getattr(cfg, "hidden_sizes", [1024])[-1]))
        self._is_convnext = hasattr(cfg, "hidden_sizes") and not hasattr(cfg, "patch_size")

        self.register_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, imgs_01: torch.Tensor) -> torch.Tensor:
        """Extract frozen dense spatial feature map ``[B, C_t, H_t, W_t]`` from ``[0, 1]`` RGB images."""
        x = imgs_01.to(device=self.device, dtype=torch.float32)
        if x.shape[-2] != self.input_size or x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        x = ((x - self.register_mean) / self.register_std).to(dtype=self.dtype)

        out = self.model(pixel_values=x)
        h_last = out.last_hidden_state
        if h_last.ndim == 4:
            # ConvNeXt / hierarchical output already [B, C, H, W]
            return h_last.detach()
        # ViT output [B, 1 + R + H*W, C] -> strip CLS + register tokens
        prefix = 1 + self.num_register_tokens
        tokens = h_last[:, prefix:, :]
        bs, n_tok, c = tokens.shape
        gh = self.input_size // self.patch_size
        gw = gh
        if gh * gw != n_tok:
            side = round(n_tok**0.5)
            gh, gw = side, n_tok // max(side, 1)
        return tokens.transpose(1, 2).contiguous().view(bs, c, gh, gw).detach()


def build_teacher_from_callable(fn: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
    """Identity helper for unit tests / custom feature extractors."""
    return fn
