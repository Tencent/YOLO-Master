"""Vision-Language Recurrent Referring (Mode C: VL-Loop) modules for YOLO-Master-Loop.

Implements a lightweight, strictly pluggable Mode C extension on top of any frozen Mode A/B
``LoopDetectionModel`` without modifying or slowing down Mode A (Open-Set) or Mode B
(Open-Vocab) inference:

- ``Sinusoidal2DCoordEncoder``: Explicit normalized 2D spatial coordinate + sinusoidal position
  encoding injected into P4/P5 feature maps so cross-attention resolves spatial relations
  (e.g., "left of", "behind", "second from right").
- ``BiDirectionalVLCrossAttn``: Explicit-matmul (ONNX/TensorRT FP16 friendly) bidirectional
  Vision <-> Language cross-attention with zero-initialized residual gates so warm-starting
  from a frozen OVD flagship checkpoint (e.g., Ultra-v6/v7) begins smoothly at identity.
- ``VLLoopAdapter``: Step-wise recurrent visual-language conditioning module injected inside
  the ``SharedLoopBlock`` loop (``t = 1..K``), with closed-loop referring feedback maps
  ``[rec_prob^(t-1), obj^(t-1)]`` forming a real-time Visual Chain-of-Thought.
- ``RECReadoutHead``: Referring Expression Comprehension readout head producing anchor-wise
  referring logits ``[B, N]`` and a G-RefCOCO no-target existence logit ``[B]``.
- ``CLIPTokenTextEncoder``: Pure-PyTorch CLIP/MobileCLIP2 text transformer wrapper that
  loads standard ``mobileclip2_s4.pt`` / OpenCLIP text weights and returns full token-level
  embeddings ``[B, L, D]``, valid token mask ``[B, L]``, and EOS-pooled global embedding.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .conv import Conv, DWConv


class Sinusoidal2DCoordEncoder(nn.Module):
    """Explicit 2D sinusoidal positional encoding + normalized ``(x, y)`` coordinates.

    Maps any spatial grid ``(H, W)`` to a ``[1, channels, H, W]`` coordinate embedding
    combining multi-frequency sinusoidal harmonics and raw linear coordinates in ``[-1, 1]``.
    """

    def __init__(self, channels: int, num_pos_feats: int = 32, temperature: float = 10000.0) -> None:
        """Initialize 2D spatial coordinate encoder."""
        super().__init__()
        self.channels = int(channels)
        self.num_pos_feats = max(8, int(num_pos_feats))
        self.temperature = float(temperature)
        in_dim = self.num_pos_feats * 4 + 2  # sin/cos(x) + sin/cos(y) + raw (x, y)
        self.proj = nn.Conv2d(in_dim, self.channels, kernel_size=1, bias=False)
        nn.init.normal_(self.proj.weight, std=0.02)

    def _build_grid(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Build raw ``[1, 4*num_pos_feats + 2, H, W]`` 2D coordinate tensor in FP32."""
        y_lin = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=torch.float32)
        x_lin = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(y_lin, x_lin, indexing="ij")  # [H, W]

        # Scale [-1, 1] -> [0, 2*pi] for sinusoidal harmonics
        y_rad = (yy + 1.0) * math.pi
        x_rad = (xx + 1.0) * math.pi

        dim_t = torch.arange(self.num_pos_feats, device=device, dtype=torch.float32)
        dim_t = self.temperature ** (2.0 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_rad.unsqueeze(-1) / dim_t  # [H, W, num_pos_feats]
        pos_y = y_rad.unsqueeze(-1) / dim_t  # [H, W, num_pos_feats]
        pos_x = torch.cat([pos_x.sin(), pos_x.cos()], dim=-1)  # [H, W, 2*num_pos_feats]
        pos_y = torch.cat([pos_y.sin(), pos_y.cos()], dim=-1)  # [H, W, 2*num_pos_feats]

        coords = torch.cat([pos_x, pos_y, xx.unsqueeze(-1), yy.unsqueeze(-1)], dim=-1)  # [H, W, in_dim]
        return coords.permute(2, 0, 1).unsqueeze(0).to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``[1, channels, H, W]`` 2D coordinate encoding matching ``x``'s spatial size."""
        h, w = int(x.shape[-2]), int(x.shape[-1])
        grid = self._build_grid(h, w, device=x.device, dtype=x.dtype)
        return self.proj(grid)


class _BidirectionalTextSelfAttn(nn.Module):
    """Lightweight 1-layer bidirectional self-attention over text tokens.

    Unlocks bidirectional relational reasoning (e.g., binding prepositions and spatial modifiers
    across the full phrase) even when upstream embeddings come from a causal CLIP text encoder.
    """

    def __init__(self, channels: int, num_heads: int = 4, ffn_ratio: float = 2.0) -> None:
        """Initialize 1-layer bidirectional text encoder block."""
        super().__init__()
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.head_dim = self.channels // self.num_heads
        if self.head_dim * self.num_heads != self.channels:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.scale = self.head_dim**-0.5

        self.norm1 = nn.LayerNorm(self.channels)
        self.qkv = nn.Linear(self.channels, self.channels * 3)
        self.proj = nn.Linear(self.channels, self.channels)
        self.norm2 = nn.LayerNorm(self.channels)
        c_mid = int(self.channels * ffn_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(self.channels, c_mid),
            nn.SiLU(),
            nn.Linear(c_mid, self.channels),
        )

    def forward(self, t: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        """Apply masked bidirectional self-attention over ``t`` ``[B, L, C]``.

        Args:
            t (torch.Tensor): Text token embeddings ``[B, L, C]``.
            text_mask (torch.Tensor): Boolean mask ``[B, L]`` (``True`` = valid token).

        Returns:
            (torch.Tensor): Refined text tokens ``[B, L, C]`` with padding positions zeroed.
        """
        bs, seq_len, c = t.shape
        valid = text_mask.to(device=t.device, dtype=torch.bool)
        # Guard against all-False rows so softmax never produces NaN
        safe_valid = valid.clone()
        empty_rows = ~safe_valid.any(dim=-1)
        if empty_rows.any():
            safe_valid[empty_rows, 0] = True

        h = self.norm1(t)
        qkv = self.qkv(h).view(bs, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, L, d]

        attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale  # [B, H, L, L]
        key_pad = (~safe_valid).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        attn = attn.masked_fill(key_pad, -1e4)
        attn = attn.softmax(dim=-1).to(dtype=v.dtype)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bs, seq_len, c)
        t = t + self.proj(out)
        t = t + self.ffn(self.norm2(t))
        return t * valid.unsqueeze(-1).to(dtype=t.dtype)


class BiDirectionalVLCrossAttn(nn.Module):
    """Explicit-matmul bidirectional Vision <-> Language cross-attention block.

    Performs:
      1. ``V <- T``: Visual grid tokens (augmented with 2D coordinates) attend to text tokens.
      2. ``T <- V``: Text tokens attend back to visual tokens so the phrase memory accumulates
         grounded spatial anchors across recurrent steps ``t = 1 -> 2 -> 3``.
      3. Lightweight visual FFN refinement.

    All residual gates are zero-initialized (``tanh(0) = 0``) so attaching Mode C onto a
    frozen OVD base starts strictly at identity.
    """

    def __init__(self, channels: int, num_heads: int = 4, ffn_ratio: float = 2.0) -> None:
        """Initialize bidirectional VL cross-attention block."""
        super().__init__()
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.head_dim = self.channels // self.num_heads
        if self.head_dim * self.num_heads != self.channels:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        self.scale = self.head_dim**-0.5

        # V <- T projections
        self.norm_v1 = nn.LayerNorm(self.channels)
        self.norm_t1 = nn.LayerNorm(self.channels)
        self.v_q = nn.Linear(self.channels, self.channels)
        self.t_kv = nn.Linear(self.channels, self.channels * 2)
        self.v_out = nn.Linear(self.channels, self.channels)
        self.gate_v = nn.Parameter(torch.zeros(1, 1, self.channels))

        # Visual FFN
        self.norm_v2 = nn.LayerNorm(self.channels)
        c_mid = int(self.channels * ffn_ratio)
        self.v_ffn = nn.Sequential(
            nn.Linear(self.channels, c_mid),
            nn.SiLU(),
            nn.Linear(c_mid, self.channels),
        )
        self.gate_v_ffn = nn.Parameter(torch.zeros(1, 1, self.channels))

        # T <- V projections (updates text memory across recurrent steps)
        self.norm_t2 = nn.LayerNorm(self.channels)
        self.norm_v3 = nn.LayerNorm(self.channels)
        self.t_q = nn.Linear(self.channels, self.channels)
        self.v_kv = nn.Linear(self.channels, self.channels * 2)
        self.t_out = nn.Linear(self.channels, self.channels)
        self.gate_t = nn.Parameter(torch.zeros(1, 1, self.channels))

    def forward(
        self,
        v_map: torch.Tensor,
        pos_2d: torch.Tensor,
        t_mem: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse visual feature map ``[B, C, H, W]`` with text tokens ``[B, L, C]``.

        Args:
            v_map (torch.Tensor): Visual pyramid level ``[B, C, H, W]``.
            pos_2d (torch.Tensor): 2D coordinate encoding ``[1, C, H, W]``.
            t_mem (torch.Tensor): Text token memory ``[B, L, C]``.
            text_mask (torch.Tensor): Valid token mask ``[B, L]`` (``True`` = valid).

        Returns:
            (tuple[torch.Tensor, torch.Tensor]): Updated ``(v_map [B, C, H, W], t_mem [B, L, C])``.
        """
        bs, c, h, w = v_map.shape
        n_vis = h * w
        seq_len = int(t_mem.shape[1])

        valid = text_mask.to(device=v_map.device, dtype=torch.bool)
        has_valid = valid.any(dim=-1, keepdim=True)  # [B, 1]
        safe_valid = valid.clone()
        empty_rows = ~has_valid.squeeze(-1)
        if empty_rows.any():
            safe_valid[empty_rows, 0] = True

        v_tok = v_map.flatten(2).transpose(1, 2)  # [B, HW, C]
        p_tok = pos_2d.flatten(2).transpose(1, 2).to(dtype=v_tok.dtype)  # [1, HW, C]

        # 1. V <- T cross-attention (with explicit 2D coordinates on queries)
        vq = self.v_q(self.norm_v1(v_tok + p_tok)).view(bs, n_vis, self.num_heads, self.head_dim).transpose(1, 2)
        tkv = self.t_kv(self.norm_t1(t_mem)).view(bs, seq_len, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        tk, tv = tkv[0], tkv[1]  # [B, H, L, d]

        attn_vt = torch.matmul(vq.float(), tk.float().transpose(-2, -1)) * self.scale  # [B, H, HW, L]
        attn_vt = attn_vt.masked_fill((~safe_valid).unsqueeze(1).unsqueeze(2), -1e4)
        attn_vt = attn_vt.softmax(dim=-1).to(dtype=tv.dtype)

        v_delta = torch.matmul(attn_vt, tv).transpose(1, 2).contiguous().view(bs, n_vis, c)
        v_delta = self.v_out(v_delta) * has_valid.unsqueeze(-1).to(dtype=v_tok.dtype)
        v_tok = v_tok + torch.tanh(self.gate_v).to(dtype=v_tok.dtype) * v_delta
        v_tok = v_tok + torch.tanh(self.gate_v_ffn).to(dtype=v_tok.dtype) * self.v_ffn(self.norm_v2(v_tok))

        # 2. T <- V cross-attention (binds text memory to grounded 2D visual coordinates)
        tq = self.t_q(self.norm_t2(t_mem)).view(bs, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        vkv = (
            self.v_kv(self.norm_v3(v_tok + p_tok))
            .view(bs, n_vis, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        vk, vv = vkv[0], vkv[1]  # [B, H, HW, d]

        attn_tv = torch.matmul(tq.float(), vk.float().transpose(-2, -1)) * self.scale  # [B, H, L, HW]
        attn_tv = attn_tv.softmax(dim=-1).to(dtype=vv.dtype)
        t_delta = torch.matmul(attn_tv, vv).transpose(1, 2).contiguous().view(bs, seq_len, c)
        t_delta = self.t_out(t_delta) * valid.unsqueeze(-1).to(dtype=t_mem.dtype)
        t_mem_next = t_mem + torch.tanh(self.gate_t).to(dtype=t_mem.dtype) * t_delta

        v_map_next = v_tok.transpose(1, 2).contiguous().view(bs, c, h, w)
        return v_map_next, t_mem_next


class VLLoopAdapter(nn.Module):
    """Recurrent Vision-Language conditioning adapter for Mode C (Recurrent-REC).

    Injects token-level language conditioning and explicit 2D spatial coordinates into
    ``SharedLoopBlock``'s hidden pyramid ``[P3, P4, P5]`` at every loop step ``t = 0..K-1``:
      - ``P5 (20x20)`` & ``P4 (40x40)``: Full bidirectional ``BiDirectionalVLCrossAttn``
        with explicit 2D sinusoidal + ``(x, y)`` coordinates.
      - ``P3 (80x80)``: Zero-quadratic-cost language FiLM + upsampled P4 language residual
        to maintain 40-55 FPS real-time inference.
      - Closed-loop referring feedback: Zero-init 1x1 convs inject previous step's
        ``[rec_prob^(t-1), obj^(t-1)]`` maps back into the next step for multi-step spatial
        chain-of-thought disambiguation.

    Args:
        channels (int): Unified hidden pyramid channel width ``C`` (matching ``SharedLoopBlock``).
        text_dim (int): Input token embedding dimension (e.g., 512 for MobileCLIP2-B,
            768 for MobileCLIP2-S4, 896 for Qwen2.5-0.5B).
        num_heads (int): Number of cross-attention heads (default 4).
        max_steps (int): Maximum recurrent steps for step-conditioning embeddings (default 3).
    """

    def __init__(
        self,
        channels: int = 192,
        text_dim: int = 512,
        num_heads: int = 4,
        max_steps: int = 3,
    ) -> None:
        """Initialize VLLoopAdapter."""
        super().__init__()
        self.channels = int(channels)
        self.text_dim = int(text_dim)
        self.num_heads = int(num_heads)
        self.max_steps = max(1, int(max_steps))

        # 1. Text token projection + 1-layer bidirectional relational self-attention
        self.text_in_proj = nn.Sequential(
            nn.Linear(self.text_dim, self.channels),
            nn.LayerNorm(self.channels),
            nn.SiLU(),
            nn.Linear(self.channels, self.channels),
            nn.LayerNorm(self.channels),
        )
        self.text_self_attn = _BidirectionalTextSelfAttn(self.channels, num_heads=num_heads)
        self.text_pool_score = nn.Linear(self.channels, 1)
        self.pooled_fuse = nn.Sequential(
            nn.Linear(self.text_dim, self.channels),
            nn.LayerNorm(self.channels),
        )
        self.pooled_gate = nn.Parameter(torch.tensor(0.25))

        # 2. Explicit 2D spatial coordinate encoder (shared across P4/P5)
        self.coord_enc = Sinusoidal2DCoordEncoder(self.channels, num_pos_feats=32)

        # 3. Weight-shared bidirectional VL cross-attention on P5 and P4
        self.vl_p5 = BiDirectionalVLCrossAttn(self.channels, num_heads=num_heads)
        self.vl_p4 = BiDirectionalVLCrossAttn(self.channels, num_heads=num_heads)

        # 4. Top-down language context propagation (P5 -> P4 -> P3) + P3 language FiLM
        self.td_vl_p5_to_p4 = nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=False)
        self.td_vl_p4_to_p3 = nn.Conv2d(self.channels, self.channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.td_vl_p5_to_p4.weight)
        nn.init.zeros_(self.td_vl_p4_to_p3.weight)

        self.p3_film = nn.Sequential(
            nn.Linear(self.channels, self.channels),
            nn.SiLU(),
            nn.Linear(self.channels, self.channels * 2),
        )
        nn.init.zeros_(self.p3_film[-1].weight)
        nn.init.zeros_(self.p3_film[-1].bias)

        # 5. Step embedding for text memory modulation across loop steps t=0..K-1
        self.step_embed = nn.Embedding(self.max_steps, self.channels)
        nn.init.zeros_(self.step_embed.weight)

        # 6. Closed-loop referring feedback maps [rec_prob^(t-1), obj^(t-1)] -> [P3, P4, P5]
        self.rec_fb_convs = nn.ModuleList(nn.Conv2d(2, self.channels, kernel_size=1, bias=True) for _ in range(3))
        for conv in self.rec_fb_convs:
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)

    def pool_text_memory(
        self,
        t_mem: torch.Tensor,
        text_mask: torch.Tensor,
        text_pooled: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute attention-pooled global phrase representation ``[B, C]``."""
        valid = text_mask.to(device=t_mem.device, dtype=torch.bool)
        has_valid = valid.any(dim=-1, keepdim=True)
        safe_valid = valid.clone()
        empty_rows = ~has_valid.squeeze(-1)
        if empty_rows.any():
            safe_valid[empty_rows, 0] = True

        scores = self.text_pool_score(t_mem).squeeze(-1).float()  # [B, L]
        scores = scores.masked_fill(~safe_valid, -1e4)
        weights = scores.softmax(dim=-1).to(dtype=t_mem.dtype)  # [B, L]
        t_glob = (t_mem * weights.unsqueeze(-1)).sum(dim=1)  # [B, C]
        t_glob = t_glob * has_valid.to(dtype=t_mem.dtype)
        if text_pooled is not None:
            t_glob = t_glob + torch.tanh(self.pooled_gate).to(dtype=t_mem.dtype) * self.pooled_fuse(
                text_pooled.to(dtype=t_mem.dtype)
            )
        return t_glob

    def encode_text_memory(
        self,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        text_pooled: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project and bidirectionally contextualize raw token embeddings.

        Args:
            text_tokens (torch.Tensor): Token sequence ``[B, L, text_dim]``.
            text_mask (torch.Tensor | None): Optional valid token mask ``[B, L]`` (defaults to all True).
            text_pooled (torch.Tensor | None): Optional global text embedding ``[B, text_dim]``.

        Returns:
            (tuple[torch.Tensor, torch.Tensor, torch.Tensor]): ``(t_mem [B, L, C], t_global [B, C], mask [B, L])``.
        """
        if text_tokens.ndim != 3 or text_tokens.shape[-1] != self.text_dim:
            raise ValueError(f"Expected text_tokens of shape [B, L, {self.text_dim}], got {tuple(text_tokens.shape)}")
        bs, seq_len, _ = text_tokens.shape
        if text_mask is None:
            mask = torch.ones((bs, seq_len), device=text_tokens.device, dtype=torch.bool)
        else:
            mask = text_mask.to(device=text_tokens.device, dtype=torch.bool)
        t_mem = self.text_in_proj(text_tokens)
        t_mem = self.text_self_attn(t_mem, mask)
        t_global = self.pool_text_memory(t_mem, mask, text_pooled=text_pooled)
        return t_mem, t_global, mask

    @staticmethod
    def build_rec_feedback_maps(
        rec_logits: torch.Tensor,
        obj_probs: torch.Tensor,
        feats: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Reshape stop-gradient ``[sigmoid(rec_logits), obj_probs]`` into per-scale ``[B, 2, H_l, W_l]`` maps."""
        rec_p = torch.sigmoid(rec_logits.detach().float())  # [B, N]
        obj_p = obj_probs.detach().float()  # [B, N]
        bs = rec_p.shape[0]
        fb_maps: list[torch.Tensor] = []
        offset = 0
        for f in feats:
            h_l, w_l = int(f.shape[-2]), int(f.shape[-1])
            n_l = h_l * w_l
            r_l = rec_p[:, offset : offset + n_l].view(bs, 1, h_l, w_l)
            o_l = obj_p[:, offset : offset + n_l].view(bs, 1, h_l, w_l)
            fb_maps.append(torch.cat([r_l, o_l], dim=1))
            offset += n_l
        return fb_maps

    def step_fuse(
        self,
        feats: list[torch.Tensor],
        t_mem: torch.Tensor,
        text_mask: torch.Tensor,
        step: int = 0,
        rec_feedback: list[torch.Tensor] | None = None,
        text_pooled: torch.Tensor | None = None,
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Inject language & 2D spatial conditioning into ``[P3, P4, P5]`` at loop ``step``.

        Args:
            feats (list[torch.Tensor]): Multi-scale features ``[P3, P4, P5]`` after ``SharedLoopBlock``.
            t_mem (torch.Tensor): Current step text token memory ``[B, L, C]``.
            text_mask (torch.Tensor): Boolean valid token mask ``[B, L]``.
            step (int): 0-indexed loop iteration.
            rec_feedback (list[torch.Tensor] | None): Optional closed-loop referring feedback maps.
            text_pooled (torch.Tensor | None): Optional global pooled text embedding ``[B, text_dim]``.

        Returns:
            (tuple): ``(fused_feats [P3, P4, P5], updated_t_mem [B, L, C], updated_t_global [B, C])``.
        """
        p3, p4, p5 = feats

        # Optional closed-loop referring feedback from previous step (Visual CoT)
        if rec_feedback is not None:
            p3 = p3 + self.rec_fb_convs[0](rec_feedback[0].to(dtype=p3.dtype))
            p4 = p4 + self.rec_fb_convs[1](rec_feedback[1].to(dtype=p4.dtype))
            p5 = p5 + self.rec_fb_convs[2](rec_feedback[2].to(dtype=p5.dtype))

        # Step-conditioned text memory (clamped cleanly for K > max_steps extrapolation)
        step_idx = min(max(int(step), 0), self.max_steps - 1)
        s_emb = self.step_embed.weight[step_idx].to(dtype=t_mem.dtype).view(1, 1, self.channels)
        t_in = t_mem + s_emb * text_mask.unsqueeze(-1).to(dtype=t_mem.dtype)

        # 1. P5 (20x20): global spatial-relational VL cross-attention
        pos_p5 = self.coord_enc(p5)
        p5_out, t_mid = self.vl_p5(p5, pos_p5, t_in, text_mask)
        p5_delta = p5_out - p5

        # 2. P4 (40x40): top-down P5 language context + mid-scale VL cross-attention
        p4_in = p4 + F.interpolate(self.td_vl_p5_to_p4(p5_delta), size=p4.shape[-2:], mode="nearest")
        pos_p4 = self.coord_enc(p4_in)
        p4_out, t_next = self.vl_p4(p4_in, pos_p4, t_mid, text_mask)
        p4_delta = p4_out - p4

        # 3. P3 (80x80): real-time FiLM modulation + upsampled P4 language residual (0 O(N^2) cost)
        t_global = self.pool_text_memory(t_next, text_mask, text_pooled=text_pooled)
        gamma_beta = self.p3_film(t_global).view(-1, 2, self.channels, 1, 1).to(dtype=p3.dtype)
        gamma, beta = gamma_beta[:, 0], gamma_beta[:, 1]
        p3_out = (
            p3 * (1.0 + gamma) + beta + F.interpolate(self.td_vl_p4_to_p3(p4_delta), size=p3.shape[-2:], mode="nearest")
        )
        return [p3_out, p4_out, p5_out], t_next, t_global


class RECReadoutHead(nn.Module):
    """Referring Expression Comprehension readout head for Mode C.

    Produces:
      1. ``rec_logits [B, N]``: Anchor-wise referring match logits combining L2-normalized
         visual-language cosine similarity, lightweight spatial grounding residual, and
         optional frozen OVD objectness prior.
      2. ``exist_logit [B]``: Image-expression target existence logit for G-RefCOCO
         no-target rejection (``N-acc``).
    """

    def __init__(
        self,
        channels: int = 192,
        num_levels: int = 3,
        rec_dim: int = 128,
        use_obj_prior: bool = True,
    ) -> None:
        """Initialize RECReadoutHead."""
        super().__init__()
        self.channels = int(channels)
        self.nl = int(num_levels)
        self.rec_dim = int(rec_dim)
        self.use_obj_prior = bool(use_obj_prior)

        c_mid = max(96, min(self.channels, self.rec_dim))
        self.cv_rec = nn.ModuleList(
            nn.Sequential(
                DWConv(self.channels, self.channels, 3),
                Conv(self.channels, c_mid, 1),
                nn.Conv2d(c_mid, self.rec_dim, 1),
            )
            for _ in range(self.nl)
        )
        self.cv_spatial = nn.ModuleList(nn.Conv2d(self.channels, 1, kernel_size=1) for _ in range(self.nl))
        for conv in self.cv_spatial:
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)

        self.text_proj = nn.Linear(self.channels, self.rec_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.rec_bias = nn.Parameter(torch.tensor(math.log(0.01 / 0.99)))
        self.obj_prior_scale = nn.Parameter(torch.tensor(0.25 if self.use_obj_prior else 0.0))

        # No-target existence classifier (G-RefCOCO): inputs [max_logit, topk_mean_logit,
        # mean_drift, max_obj_prob, cosine_attn_pool] -> scalar logit
        self.exist_head = nn.Sequential(
            nn.Linear(self.rec_dim + 4, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    @property
    def tau(self) -> torch.Tensor:
        """Return referring similarity temperature clamped to ``[1.0, 30.0]``."""
        return self.logit_scale.exp().clamp(1.0, 30.0)

    def forward_step(
        self,
        feats: list[torch.Tensor],
        t_global: torch.Tensor,
        obj_logits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute anchor-wise referring logits ``[B, N]`` and visual embeddings ``[B, N, rec_dim]``."""
        vis_embs = []
        sp_logits = []
        for i in range(self.nl):
            e_i = self.cv_rec[i](feats[i])  # [B, rec_dim, H, W]
            e_i = F.normalize(e_i.float(), dim=1).to(dtype=e_i.dtype)
            vis_embs.append(e_i.flatten(2).transpose(1, 2))  # [B, HW, rec_dim]
            sp_logits.append(self.cv_spatial[i](feats[i]).flatten(2).squeeze(1))  # [B, HW]

        v_emb = torch.cat(vis_embs, dim=1)  # [B, N, rec_dim]
        sp = torch.cat(sp_logits, dim=1)  # [B, N]

        q = F.normalize(self.text_proj(t_global).float(), dim=-1)  # [B, rec_dim]
        cos_sim = (v_emb.float() * q.unsqueeze(1)).sum(dim=-1)  # [B, N]
        rec_logits = cos_sim * self.tau.float() + self.rec_bias.float() + sp.float()
        if self.use_obj_prior and obj_logits is not None:
            rec_logits = rec_logits + torch.tanh(self.obj_prior_scale).float() * obj_logits.detach().float()

        return {
            "rec_logits": rec_logits.to(dtype=v_emb.dtype),
            "rec_prob": torch.sigmoid(rec_logits).to(dtype=v_emb.dtype),
            "rec_emb": v_emb,
            "query_emb": q.to(dtype=v_emb.dtype),
        }

    def forward_existence(
        self,
        rec_logits_last: torch.Tensor,
        rec_emb_last: torch.Tensor,
        query_emb: torch.Tensor,
        rec_logits_first: torch.Tensor | None = None,
        obj_last: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict image-expression existence logit ``[B]`` for G-RefCOCO no-target rejection."""
        logits_f = rec_logits_last.float()  # [B, N]
        max_logit = logits_f.max(dim=-1, keepdim=True).values  # [B, 1]
        k_top = min(16, int(logits_f.shape[-1]))
        topk_vals, topk_idx = torch.topk(logits_f, k=k_top, dim=-1)
        topk_mean = topk_vals.mean(dim=-1, keepdim=True)  # [B, 1]

        if rec_logits_first is not None:
            drift = (torch.sigmoid(logits_f) - torch.sigmoid(rec_logits_first.float())).abs()
            mean_drift = drift.gather(1, topk_idx).mean(dim=-1, keepdim=True)  # [B, 1]
        else:
            mean_drift = torch.zeros_like(max_logit)

        if obj_last is not None:
            top_obj = obj_last.detach().float().gather(1, topk_idx).mean(dim=-1, keepdim=True)
        else:
            top_obj = torch.zeros_like(max_logit)

        # Attention-pooled top-k visual embedding modulated by query embedding
        top_w = torch.softmax(topk_vals, dim=-1).unsqueeze(-1)  # [B, k, 1]
        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, self.rec_dim)
        top_emb = rec_emb_last.float().gather(1, gather_idx)  # [B, k, rec_dim]
        pooled_vis = (top_emb * top_w).sum(dim=1)  # [B, rec_dim]
        inter_feat = pooled_vis * query_emb.float()  # [B, rec_dim]

        feat = torch.cat([inter_feat, max_logit, topk_mean, mean_drift, top_obj], dim=-1)
        return self.exist_head(feat.to(dtype=self.exist_head[0].weight.dtype)).squeeze(-1)


class VLLoopModule(nn.Module):
    """Unified pluggable Mode C container bundling ``VLLoopAdapter`` and ``RECReadoutHead``."""

    def __init__(
        self,
        channels: int = 192,
        text_dim: int = 512,
        num_heads: int = 4,
        max_steps: int = 3,
        num_levels: int = 3,
        rec_dim: int = 128,
        use_obj_prior: bool = True,
    ) -> None:
        """Initialize unified Mode C container."""
        super().__init__()
        self.adapter = VLLoopAdapter(
            channels=channels,
            text_dim=text_dim,
            num_heads=num_heads,
            max_steps=max_steps,
        )
        self.readout = RECReadoutHead(
            channels=channels,
            num_levels=num_levels,
            rec_dim=rec_dim,
            use_obj_prior=use_obj_prior,
        )


class _CLIPResBlock(nn.Module):
    """Standard OpenCLIP residual attention block for pure-PyTorch token-level extraction."""

    def __init__(self, width: int, heads: int) -> None:
        """Initialize one causal transformer block."""
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=False)
        self.ln_2 = nn.LayerNorm(width)
        self.mlp = nn.Module()
        self.mlp.c_fc = nn.Linear(width, width * 4)
        self.mlp.c_proj = nn.Linear(width * 4, width)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        """Apply pre-LN causal MHSA + QuickGELU/GELU MLP."""
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False, attn_mask=attn_mask)[0]
        m = self.ln_2(x)
        x = x + self.mlp.c_proj(F.gelu(self.mlp.c_fc(m)))
        return x


class CLIPTokenTextEncoder(nn.Module):
    """Pure-PyTorch token-level CLIP/MobileCLIP2 text encoder (zero pooling information loss).

    Loads weights directly from an OpenCLIP / MobileCLIP2 checkpoint (e.g. ``mobileclip2_s4.pt``)
    containing ``text.*`` or ``module.text.*`` tensors, and returns:
      - ``text_tokens [B, L, D]``: Contextualized token embeddings projected to CLIP space.
      - ``text_mask [B, L]``: Boolean mask (``True`` for tokens ``0..eos_idx``, ``False`` for pad).
      - ``text_pooled [B, D]``: Standard L2-normalized EOS-pooled CLIP embedding.
    """

    def __init__(
        self,
        vocab_size: int = 49408,
        context_length: int = 77,
        width: int = 768,
        layers: int = 12,
        heads: int = 12,
        output_dim: int | None = None,
        no_causal_mask: bool = True,
    ) -> None:
        """Initialize CLIP text transformer."""
        super().__init__()
        self.context_length = int(context_length)
        self.width = int(width)
        self.output_dim = int(output_dim) if output_dim is not None else self.width
        self.no_causal_mask = bool(no_causal_mask)

        self.token_embedding = nn.Embedding(vocab_size, self.width)
        self.positional_embedding = nn.Parameter(torch.empty(self.context_length, self.width))
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList([_CLIPResBlock(self.width, heads) for _ in range(layers)])
        self.ln_final = nn.LayerNorm(self.width)
        self.text_projection = nn.Parameter(torch.empty(self.width, self.output_dim))

        mask = torch.empty(self.context_length, self.context_length).fill_(float("-inf")).triu_(1)
        self.register_buffer("causal_mask", mask, persistent=False)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        map_location: str = "cpu",
        no_causal_mask: bool | None = None,
    ) -> CLIPTokenTextEncoder:
        """Instantiate and load weights from a MobileCLIP2 / OpenCLIP ``.pt`` checkpoint.

        Apple's ``MobileCLIP2`` text towers (S0–S4) use bidirectional self-attention
        (``"no_causal_mask": true`` in ``open_clip_config.json``); applying a causal mask
        collapses template embeddings to ``cos > 0.99``. Auto-enables bidirectional mode
        for ``mobileclip`` checkpoints unless overridden explicitly.
        """
        ckpt = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
        sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

        if no_causal_mask is None:
            no_causal_mask = "mobileclip" in str(ckpt_path).lower()

        text_sd: dict[str, torch.Tensor] = {}
        for prefix in ("module.text.", "text.", ""):
            matched = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix + "token_embedding")}
            if matched:
                text_sd = {
                    k[len(prefix) :]: v
                    for k, v in sd.items()
                    if k.startswith(prefix)
                    and (
                        k[len(prefix) :].startswith("token_embedding")
                        or k[len(prefix) :].startswith("positional_embedding")
                        or k[len(prefix) :].startswith("transformer.")
                        or k[len(prefix) :].startswith("ln_final")
                        or k[len(prefix) :].startswith("text_projection")
                    )
                }
                break
        if "token_embedding.weight" not in text_sd:
            raise ValueError(f"Checkpoint {ckpt_path} does not contain CLIP text transformer weights.")

        vocab_size, width = text_sd["token_embedding.weight"].shape
        context_length = int(text_sd["positional_embedding"].shape[0])
        out_dim = int(text_sd["text_projection"].shape[1]) if "text_projection" in text_sd else width
        layer_indices = {
            int(k.split(".")[2]) for k in text_sd if k.startswith("transformer.resblocks.") and len(k.split(".")) > 2
        }
        layers = max(layer_indices) + 1 if layer_indices else 12
        heads = max(1, width // 64)

        enc = cls(
            vocab_size=vocab_size,
            context_length=context_length,
            width=width,
            layers=layers,
            heads=heads,
            output_dim=out_dim,
            no_causal_mask=bool(no_causal_mask),
        )
        missing, _unexpected = enc.load_state_dict(text_sd, strict=False)
        non_buf_missing = [k for k in missing if k != "causal_mask"]
        if non_buf_missing:
            raise RuntimeError(f"Missing CLIP text encoder keys from {ckpt_path}: {non_buf_missing[:8]}")
        enc.eval()
        return enc

    @torch.no_grad()
    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode tokenized CLIP input ``[B, L]`` into token embeddings, mask, and pooled vector.

        Args:
            token_ids (torch.Tensor): Integer token IDs ``[B, L]`` (standard CLIP BPE tokens
                where ``0`` is padding and ``argmax(token_ids, dim=-1)`` marks the EOT token).

        Returns:
            (tuple): ``(text_tokens [B, L, D], text_mask [B, L], text_pooled [B, D])``.
        """
        seq_len = int(token_ids.shape[1])
        x = self.token_embedding(token_ids) + self.positional_embedding[:seq_len]
        x = x.permute(1, 0, 2)  # [L, B, W]
        attn_mask = (
            None if self.no_causal_mask else self.causal_mask[:seq_len, :seq_len].to(dtype=x.dtype, device=x.device)
        )
        for blk in self.transformer.resblocks:
            x = blk(x, attn_mask)
        x = self.ln_final(x.permute(1, 0, 2))  # [B, L, W]

        # Project all tokens to CLIP embedding space & build exact SOT..EOT valid mask
        tokens_proj = x @ self.text_projection  # [B, L, D]
        eot_idx = token_ids.argmax(dim=-1)  # [B]
        pos = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)  # [1, L]
        text_mask = pos <= eot_idx.unsqueeze(1)  # [B, L]
        tokens_proj = tokens_proj * text_mask.unsqueeze(-1).to(dtype=tokens_proj.dtype)

        pooled = tokens_proj[torch.arange(token_ids.shape[0], device=token_ids.device), eot_idx]
        pooled = F.normalize(pooled.float(), dim=-1).to(dtype=tokens_proj.dtype)
        return tokens_proj, text_mask, pooled
