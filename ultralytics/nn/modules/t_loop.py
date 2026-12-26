"""Pluggable Temporal-Loop (T-Loop) modules for streaming video detection in YOLO-Master-Loop.

Extends within-frame recurrent refinement (``F_0 -> F_1 -> ... -> F_K``) across consecutive video
frames with zero heavy optical-flow networks and zero modification to frozen Mode A/B/C weights:

    H_t^(0) = (1 - a_t) * F_{0,t} + a_t * H_{t-1}^(K),   a_t = max_alpha * g_t

where ``g_t`` is a lightweight motion-difference gate driven by ``[F_{0,t} - H_{t-1}, |F_{0,t} - H_{t-1}|]``
with three built-in safeguards against classic streaming failure modes:
  1. **Motion smear / ghosting**: sharp feature differences drive ``g_t -> 0`` so fast-moving
     regions fall back immediately to the current frame ``F_{0,t}``.
  2. **Error accumulation / drift**: ``a_t`` is strictly bounded by ``max_alpha <= 0.60`` and a
     hard scene-cut detector resets ``H_{t-1}`` when the global frame change exceeds ``scene_cut_thr``.
  3. **Train-test horizon gap**: ``state_dropout`` randomly drops history during training so frame-0
     and post-cut recovery always stay well-calibrated.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class TemporalState:
    """Streaming hidden state carried across consecutive video frames."""

    pyramids: list[torch.Tensor] | None = None
    energy_k: float | None = None
    frame_idx: int = 0
    num_resets: int = 0

    def reset(self) -> None:
        """Clear cached temporal state (e.g. on video boundary or hard scene cut)."""
        self.pyramids = None
        self.energy_k = None
        self.frame_idx = 0
        self.num_resets += 1


class MotionGatedTemporalCell(nn.Module):
    """Single-scale motion-gated residual fusion cell (zero-flow, bounded residual anchor)."""

    def __init__(
        self,
        channels: int,
        max_alpha: float = 0.55,
        mid_channels: int = 0,
        init_bias: float = -2.0,
    ) -> None:
        """Initialize a lightweight depthwise-separable motion gate for one pyramid scale."""
        super().__init__()
        if not (0.0 < max_alpha < 1.0):
            raise ValueError(f"max_alpha must be in (0, 1), got {max_alpha}")
        self.channels = int(channels)
        self.max_alpha = float(max_alpha)
        hidden = int(mid_channels) if mid_channels > 0 else max(16, min(64, self.channels // 4))
        self.gate = nn.Sequential(
            nn.Conv2d(self.channels * 2, hidden, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1, bias=True),
        )
        # Near-closed initial gate so plugging onto a frozen OVD base is near-identity at step 0.
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, float(init_bias))

    def forward(
        self,
        cur_feat: torch.Tensor,
        prev_feat: torch.Tensor | None,
        *,
        state_dropout: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse ``cur_feat`` with optional ``prev_feat``. Returns ``(fused_feat, alpha_map)``."""
        if prev_feat is None or prev_feat.shape != cur_feat.shape:
            zeros = cur_feat.new_zeros((cur_feat.shape[0], 1, cur_feat.shape[2], cur_feat.shape[3]))
            return cur_feat, zeros

        diff = cur_feat - prev_feat
        inp = torch.cat([diff, diff.abs()], dim=1)
        gate_raw = torch.sigmoid(self.gate(inp))
        # Suppress history aggressively where normalized local feature difference is large.
        norm_diff = diff.abs().mean(dim=1, keepdim=True) / (cur_feat.abs().mean(dim=1, keepdim=True) + 1e-4)
        motion_damp = torch.exp(-2.0 * norm_diff.clamp(max=4.0))
        alpha = self.max_alpha * gate_raw * motion_damp

        if self.training and state_dropout > 0.0:
            keep = (torch.rand((cur_feat.shape[0], 1, 1, 1), device=cur_feat.device) >= state_dropout).to(alpha.dtype)
            alpha = alpha * keep

        fused = (1.0 - alpha) * cur_feat + alpha * prev_feat
        return fused, alpha


class TemporalLoopAdapter(nn.Module):
    """Multi-scale pluggable Temporal-Loop adapter for ``[P3, P4, P5]`` pyramid features."""

    def __init__(
        self,
        channels_list: list[int] | tuple[int, ...],
        max_alpha: float = 0.55,
        scene_cut_thr: float = 0.45,
        state_dropout: float = 0.15,
        static_motion_thr: float = 0.08,
        high_motion_thr: float = 0.25,
    ) -> None:
        """Initialize multi-scale motion-gated fusion + scene-cut reset + adaptive K controller."""
        super().__init__()
        self.channels_list = [int(c) for c in channels_list]
        self.max_alpha = float(max_alpha)
        self.scene_cut_thr = float(scene_cut_thr)
        self.state_dropout = float(state_dropout)
        self.static_motion_thr = float(static_motion_thr)
        self.high_motion_thr = float(high_motion_thr)
        self.cells = nn.ModuleList(
            [MotionGatedTemporalCell(c, max_alpha=self.max_alpha) for c in self.channels_list]
        )

    @staticmethod
    def compute_motion_score(cur_pyramid: list[torch.Tensor], prev_pyramid: list[torch.Tensor] | None) -> float:
        """Compute normalized global motion score in ``[0, 1+]`` across pyramid scales."""
        if prev_pyramid is None or len(prev_pyramid) != len(cur_pyramid):
            return 1.0
        scores: list[float] = []
        for cur, prev in zip(cur_pyramid, prev_pyramid):
            if cur.shape != prev.shape:
                return 1.0
            c_f, p_f = cur.detach().float(), prev.detach().float()
            rel_l1 = (c_f - p_f).abs().mean() / (c_f.abs().mean().clamp_min(1e-4))
            cos_dist = 1.0 - F.cosine_similarity(c_f.flatten(1), p_f.flatten(1), dim=1).mean()
            scores.append(float(0.5 * (rel_l1.clamp(0.0, 2.0) + cos_dist.clamp(0.0, 2.0))))
        return float(sum(scores) / max(len(scores), 1))

    def recommend_loop_steps(
        self,
        motion_score: float,
        *,
        is_scene_cut: bool = False,
        min_steps: int = 1,
        default_steps: int = 2,
        max_steps: int = 3,
    ) -> int:
        """Recommend per-frame recurrent loop count ``K`` from temporal motion score."""
        if is_scene_cut or motion_score >= self.high_motion_thr:
            return int(max_steps)
        if motion_score <= self.static_motion_thr:
            return int(min_steps)
        return int(default_steps)

    def forward(
        self,
        cur_pyramid: list[torch.Tensor],
        state: TemporalState | None = None,
    ) -> tuple[list[torch.Tensor], dict[str, float | int | bool]]:
        """Fuse current ``F_0`` pyramid with optional cached ``H_{t-1}^{(K)}``.

        Returns ``(fused_pyramid, info_dict)``.
        """
        if len(cur_pyramid) != len(self.cells):
            raise ValueError(f"Expected {len(self.cells)} pyramid levels, got {len(cur_pyramid)}.")

        prev_pyr = state.pyramids if state is not None else None
        motion_score = self.compute_motion_score(cur_pyramid, prev_pyr)
        is_scene_cut = prev_pyr is not None and motion_score >= self.scene_cut_thr

        if is_scene_cut and state is not None:
            state.reset()
            prev_pyr = None

        fused_list: list[torch.Tensor] = []
        alpha_means: list[float] = []
        for idx, (cell, cur) in enumerate(zip(self.cells, cur_pyramid)):
            prev = prev_pyr[idx] if (prev_pyr is not None and idx < len(prev_pyr)) else None
            fused, alpha = cell(cur, prev, state_dropout=self.state_dropout)
            fused_list.append(fused)
            alpha_means.append(float(alpha.detach().mean().item()))

        rec_k = self.recommend_loop_steps(motion_score, is_scene_cut=is_scene_cut)
        info: dict[str, float | int | bool] = {
            "motion_score": round(motion_score, 5),
            "is_scene_cut": bool(is_scene_cut),
            "mean_alpha": round(float(sum(alpha_means) / max(len(alpha_means), 1)), 5),
            "recommended_k": int(rec_k),
        }
        return fused_list, info

    @staticmethod
    def update_state(state: TemporalState, h_k_pyramid: list[torch.Tensor], energy_k: float | None = None) -> None:
        """Detach and store latest converged ``H_t^{(K)}`` into ``state`` for the next frame."""
        state.pyramids = [t.detach() for t in h_k_pyramid]
        state.energy_k = float(energy_k) if energy_k is not None else None
        state.frame_idx += 1


def compute_box_jitter(
    seq_boxes_xyxy: list[torch.Tensor],
    seq_scores: list[torch.Tensor],
    *,
    iou_match_thr: float = 0.50,
    score_thr: float = 0.25,
) -> dict[str, float]:
    """Measure temporal box jitter (px) and detection flicker rate across consecutive frames.

    Lower ``mean_jitter_px`` and lower ``flicker_rate`` indicate cleaner streaming stability.
    """
    jitters: list[float] = []
    matched_pairs = 0
    total_active = 0

    for t in range(1, len(seq_boxes_xyxy)):
        b_prev = seq_boxes_xyxy[t - 1].detach().float()
        s_prev = seq_scores[t - 1].detach().float()
        b_cur = seq_boxes_xyxy[t].detach().float()
        s_cur = seq_scores[t].detach().float()

        b_prev = b_prev[s_prev >= score_thr]
        b_cur = b_cur[s_cur >= score_thr]
        total_active += int(b_cur.shape[0])
        if b_prev.numel() == 0 or b_cur.numel() == 0:
            continue

        lt = torch.maximum(b_cur[:, None, :2], b_prev[None, :, :2])
        rb = torch.minimum(b_cur[:, None, 2:], b_prev[None, :, 2:])
        wh = (rb - lt).clamp(min=0.0)
        inter = wh[:, :, 0] * wh[:, :, 1]
        area_c = ((b_cur[:, 2] - b_cur[:, 0]).clamp(min=0.0) * (b_cur[:, 3] - b_cur[:, 1]).clamp(min=0.0))[:, None]
        area_p = ((b_prev[:, 2] - b_prev[:, 0]).clamp(min=0.0) * (b_prev[:, 3] - b_prev[:, 1]).clamp(min=0.0))[None, :]
        iou = inter / (area_c + area_p - inter).clamp(min=1e-7)

        best_iou, best_j = iou.max(dim=1)
        valid = best_iou >= iou_match_thr
        if valid.any():
            diff = (b_cur[valid] - b_prev[best_j[valid]]).abs().mean(dim=1)
            jitters.extend(diff.cpu().tolist())
            matched_pairs += int(valid.sum().item())

    mean_jitter = float(sum(jitters) / len(jitters)) if jitters else 0.0
    flicker_rate = 1.0 - (float(matched_pairs) / float(max(total_active, 1))) if total_active > 0 else 0.0
    return {
        "mean_jitter_px": round(mean_jitter, 4),
        "flicker_rate": round(max(0.0, flicker_rate), 4),
        "matched_pairs": float(matched_pairs),
        "total_active": float(total_active),
    }
