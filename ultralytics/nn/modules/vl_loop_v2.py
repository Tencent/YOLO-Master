"""VL-Loop v2: Geometry-Aware Object-Query Recurrent Referring Refiner (Mode C SOTA Upgrade).

Addresses the three structural bottlenecks of VL-Loop v1 (which only used P4/P5 grid cross-attention
and a frozen box head) while remaining 100% pluggable on top of a frozen Mode A/B OVD backbone:

1. **Explicit 2D Pairwise Relative Geometry Bias** (``compute_pairwise_2d_geo_features``):
   Computes scale-invariant 10-D relative geometry features ``(dx, dy, log_dw, log_dh, dist,
   sin_theta, cos_theta, iou, area_ratio, horiz_rank_diff)`` between every pair of Top-Q object
   proposals so self-attention natively resolves ``"left of"``, ``"behind"``, ``"second from right"``,
   and ``"bigger than"``.
2. **Pure-PyTorch Differentiable 3x3 RoI Feature Pooling** (``grid_sample_roi_pool``):
   Extracts multi-scale aligned proposal embeddings from ``[P3, P4, P5]`` without custom CUDA ops
   (ONNX / TensorRT FP16 friendly).
3. **Recurrent Region <-> Region <-> Text Refinement Loop + Delta-Box + Token-Region Alignment**:
   - ``GeometryAwareRegionBlock`` runs ``L`` recurrent steps (``t = 1..K``) updating both proposal
     queries and grounded text token memory.
   - Outputs per-step referring logits ``[B, Q]``, zero-initialized ``Delta-Box`` refinement offsets
     ``[B, Q, 4]``, G-RefCOCO existence logit ``[B]``, and GLIP-style ``Token-Region`` alignment
     logits ``[B, Q, T]`` for fine-grained attribute grounding (``RefCOCO+``).
   - Accepts ANY upstream ``text_dim`` (e.g., 768 MobileCLIP2-S4, 1024 DeBERTa-v3-large,
     2048/2560 Qwen3-VL-2B/4B-Referring).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.utils.ops import xywh2xyxy


def compute_pairwise_2d_geo_features(
    boxes_xyxy: torch.Tensor,
    img_h: float,
    img_w: float,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Compute scale-invariant pairwise relative geometry tensor ``[B, Q, Q, 10]``.

    Args:
        boxes_xyxy (torch.Tensor): Proposal boxes ``[B, Q, 4]`` in pixel ``(x1, y1, x2, y2)`` format.
        img_h (float): Input image height in pixels.
        img_w (float): Input image width in pixels.
        eps (float): Numerical stability floor.

    Returns:
        (torch.Tensor): Relative geometry features ``[B, Q, Q, 10]`` in FP32.
    """
    b = boxes_xyxy.float()
    iw = max(float(img_w), 1.0)
    ih = max(float(img_h), 1.0)

    x1 = (b[..., 0] / iw).clamp(0.0, 1.0)
    y1 = (b[..., 1] / ih).clamp(0.0, 1.0)
    x2 = (b[..., 2] / iw).clamp(0.0, 1.0)
    y2 = (b[..., 3] / ih).clamp(0.0, 1.0)
    bw = (x2 - x1).clamp_min(eps)
    bh = (y2 - y1).clamp_min(eps)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    area = bw * bh

    # Pairwise deltas: target j relative to query i -> positive dx means j is to the RIGHT of i
    dx = (cx.unsqueeze(1) - cx.unsqueeze(2)) / bw.unsqueeze(2).clamp_min(0.05)  # [B, Q, Q]
    dy = (cy.unsqueeze(1) - cy.unsqueeze(2)) / bh.unsqueeze(2).clamp_min(0.05)  # [B, Q, Q]
    dx = dx.clamp(-10.0, 10.0) / 5.0
    dy = dy.clamp(-10.0, 10.0) / 5.0

    log_dw = torch.log((bw.unsqueeze(1) / bw.unsqueeze(2)).clamp(eps, 1.0 / eps)) / 2.0
    log_dh = torch.log((bh.unsqueeze(1) / bh.unsqueeze(2)).clamp(eps, 1.0 / eps)) / 2.0

    raw_dx = cx.unsqueeze(1) - cx.unsqueeze(2)
    raw_dy = cy.unsqueeze(1) - cy.unsqueeze(2)
    dist = torch.sqrt((raw_dx * raw_dx + raw_dy * raw_dy).clamp_min(eps * eps))
    sin_t = raw_dy / dist
    cos_t = raw_dx / dist

    # Pairwise IoU
    inter_x1 = torch.maximum(x1.unsqueeze(2), x1.unsqueeze(1))
    inter_y1 = torch.maximum(y1.unsqueeze(2), y1.unsqueeze(1))
    inter_x2 = torch.minimum(x2.unsqueeze(2), x2.unsqueeze(1))
    inter_y2 = torch.minimum(y2.unsqueeze(2), y2.unsqueeze(1))
    inter = (inter_x2 - inter_x1).clamp_min(0.0) * (inter_y2 - inter_y1).clamp_min(0.0)
    union = (area.unsqueeze(2) + area.unsqueeze(1) - inter).clamp_min(eps * eps)
    iou = inter / union

    area_ratio = torch.log((area.unsqueeze(1) / area.unsqueeze(2)).clamp(eps, 1.0 / eps)) / 4.0
    horiz_diff = raw_dx  # signed global horizontal displacement for ordinal left/right ranking

    return torch.stack([dx, dy, log_dw, log_dh, dist, sin_t, cos_t, iou, area_ratio, horiz_diff], dim=-1)


def grid_sample_roi_pool(
    feat_map: torch.Tensor,
    boxes_xyxy: torch.Tensor,
    img_h: float,
    img_w: float,
    grid_size: int = 3,
) -> torch.Tensor:
    """Pure-PyTorch differentiable ``grid_size x grid_size`` RoI feature pooling ``[B, Q, C]``.

    Args:
        feat_map (torch.Tensor): Spatial feature map ``[B, C, H, W]``.
        boxes_xyxy (torch.Tensor): Proposal boxes ``[B, Q, 4]`` in pixel ``xyxy`` coordinates.
        img_h (float): Image height in pixels.
        img_w (float): Image width in pixels.
        grid_size (int): Sampling grid resolution inside each box (default 3 -> 9 points/box).

    Returns:
        (torch.Tensor): Mean-pooled RoI embeddings ``[B, Q, C]``.
    """
    bs, _c, _fh, _fw = feat_map.shape
    num_q = int(boxes_xyxy.shape[1])
    g = int(grid_size)
    dev = feat_map.device
    dtype = feat_map.dtype

    # Normalized [0, 1] -> [-1, 1] grid coordinates for F.grid_sample(align_corners=True)
    x1 = (boxes_xyxy[..., 0].float() / max(float(img_w), 1.0)).clamp(0.0, 1.0) * 2.0 - 1.0
    y1 = (boxes_xyxy[..., 1].float() / max(float(img_h), 1.0)).clamp(0.0, 1.0) * 2.0 - 1.0
    x2 = (boxes_xyxy[..., 2].float() / max(float(img_w), 1.0)).clamp(0.0, 1.0) * 2.0 - 1.0
    y2 = (boxes_xyxy[..., 3].float() / max(float(img_h), 1.0)).clamp(0.0, 1.0) * 2.0 - 1.0

    lin = torch.linspace(0.15, 0.85, steps=g, device=dev, dtype=torch.float32)
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")  # [g, g]
    gx = gx.reshape(1, 1, g * g)
    gy = gy.reshape(1, 1, g * g)

    px = x1.unsqueeze(-1) + (x2 - x1).unsqueeze(-1) * gx  # [B, Q, g*g]
    py = y1.unsqueeze(-1) + (y2 - y1).unsqueeze(-1) * gy  # [B, Q, g*g]
    sample_grid = torch.stack([px, py], dim=-1).view(bs, num_q, g * g, 2).to(dtype=dtype)

    sampled = F.grid_sample(feat_map, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    # sampled: [B, C, Q, g*g] -> [B, Q, C]
    return sampled.mean(dim=-1).transpose(1, 2).contiguous()


def apply_delta_boxes(boxes_xyxy: torch.Tensor, deltas: torch.Tensor, img_h: float, img_w: float) -> torch.Tensor:
    """Apply bounded ``(dx, dy, dw, dh)`` refinements to ``xyxy`` boxes in pixel coordinates."""
    b = boxes_xyxy.float()
    d = deltas.float()
    bw = (b[..., 2] - b[..., 0]).clamp_min(1.0)
    bh = (b[..., 3] - b[..., 1]).clamp_min(1.0)
    cx = 0.5 * (b[..., 0] + b[..., 2])
    cy = 0.5 * (b[..., 1] + b[..., 3])

    # Bounded shifts prevent box explosion early in training
    dx = 0.5 * torch.tanh(d[..., 0]) * bw
    dy = 0.5 * torch.tanh(d[..., 1]) * bh
    scale_w = torch.exp(0.5 * torch.tanh(d[..., 2]))
    scale_h = torch.exp(0.5 * torch.tanh(d[..., 3]))

    ncx = cx + dx
    ncy = cy + dy
    nw = (bw * scale_w).clamp_min(1.0)
    nh = (bh * scale_h).clamp_min(1.0)

    x1 = (ncx - 0.5 * nw).clamp(0.0, max(float(img_w), 1.0))
    y1 = (ncy - 0.5 * nh).clamp(0.0, max(float(img_h), 1.0))
    x2 = (ncx + 0.5 * nw).clamp(0.0, max(float(img_w), 1.0))
    y2 = (ncy + 0.5 * nh).clamp(0.0, max(float(img_h), 1.0))
    return torch.stack([x1, y1, x2, y2], dim=-1).to(dtype=boxes_xyxy.dtype)


class GeometryAwareRegionBlock(nn.Module):
    """One recurrent hop of ``Region <-> Region (2D Geo Bias)`` + ``Region <-> Text`` + FFN."""

    def __init__(self, dim: int = 256, num_heads: int = 8, ffn_ratio: float = 2.0) -> None:
        """Initialize geometry-aware region-text reasoning block."""
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        if self.head_dim * self.num_heads != self.dim:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.scale = self.head_dim**-0.5

        # 1. Geometry-biased Region <-> Region self-attention
        self.norm_q1 = nn.LayerNorm(self.dim)
        self.rr_qkv = nn.Linear(self.dim, self.dim * 3)
        self.rr_proj = nn.Linear(self.dim, self.dim)
        self.geo_bias = nn.Sequential(
            nn.Linear(10, self.num_heads * 2),
            nn.SiLU(),
            nn.Linear(self.num_heads * 2, self.num_heads),
        )

        # 2. Region <- Text cross-attention
        self.norm_q2 = nn.LayerNorm(self.dim)
        self.norm_t1 = nn.LayerNorm(self.dim)
        self.rt_q = nn.Linear(self.dim, self.dim)
        self.rt_kv = nn.Linear(self.dim, self.dim * 2)
        self.rt_proj = nn.Linear(self.dim, self.dim)

        # 3. Text <- Region cross-attention (grounds phrase memory onto competing proposals)
        self.norm_t2 = nn.LayerNorm(self.dim)
        self.norm_q3 = nn.LayerNorm(self.dim)
        self.tr_q = nn.Linear(self.dim, self.dim)
        self.tr_kv = nn.Linear(self.dim, self.dim * 2)
        self.tr_proj = nn.Linear(self.dim, self.dim)

        # 4. Region FFN
        self.norm_q4 = nn.LayerNorm(self.dim)
        hid = int(self.dim * ffn_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, hid),
            nn.SiLU(),
            nn.Linear(hid, self.dim),
        )

    def forward(
        self,
        q: torch.Tensor,
        geo_feats: torch.Tensor,
        t_mem: torch.Tensor,
        text_mask: torch.Tensor,
        q_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one multi-hop geometry-aware region-language update.

        Args:
            q (torch.Tensor): Region query embeddings ``[B, Q, D]``.
            geo_feats (torch.Tensor): Pairwise relative geometry ``[B, Q, Q, 10]``.
            t_mem (torch.Tensor): Text token memory ``[B, L, D]``.
            text_mask (torch.Tensor): Boolean valid text mask ``[B, L]``.
            q_valid (torch.Tensor | None): Optional boolean valid proposal mask ``[B, Q]``.

        Returns:
            (tuple[torch.Tensor, torch.Tensor]): Updated ``(q [B, Q, D], t_mem [B, L, D])``.
        """
        bs, num_q, d = q.shape
        seq_len = int(t_mem.shape[1])

        valid_t = text_mask.to(device=q.device, dtype=torch.bool)
        has_t = valid_t.any(dim=-1, keepdim=True)
        safe_t = valid_t.clone()
        empty_t = ~has_t.squeeze(-1)
        if empty_t.any():
            safe_t[empty_t, 0] = True

        # 1. Region <-> Region with pairwise 2D relative geometry bias
        h_q = self.norm_q1(q)
        qkv = self.rr_qkv(h_q).view(bs, num_q, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        rq, rk, rv = qkv[0], qkv[1], qkv[2]
        attn_rr = torch.matmul(rq.float(), rk.float().transpose(-2, -1)) * self.scale
        bias = self.geo_bias(geo_feats.to(dtype=h_q.dtype)).float().permute(0, 3, 1, 2)  # [B, H, Q, Q]
        attn_rr = attn_rr + bias
        if q_valid is not None:
            attn_rr = attn_rr.masked_fill((~q_valid.bool()).unsqueeze(1).unsqueeze(2), -1e4)
        attn_rr = attn_rr.softmax(dim=-1).to(dtype=rv.dtype)
        out_rr = torch.matmul(attn_rr, rv).transpose(1, 2).contiguous().view(bs, num_q, d)
        q = q + self.rr_proj(out_rr)

        # 2. Region <- Text
        tq = self.rt_q(self.norm_q2(q)).view(bs, num_q, self.num_heads, self.head_dim).transpose(1, 2)
        tkv = self.rt_kv(self.norm_t1(t_mem)).view(bs, seq_len, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        tk, tv = tkv[0], tkv[1]
        attn_rt = torch.matmul(tq.float(), tk.float().transpose(-2, -1)) * self.scale
        attn_rt = attn_rt.masked_fill((~safe_t).unsqueeze(1).unsqueeze(2), -1e4)
        attn_rt = attn_rt.softmax(dim=-1).to(dtype=tv.dtype)
        out_rt = torch.matmul(attn_rt, tv).transpose(1, 2).contiguous().view(bs, num_q, d)
        q = q + self.rt_proj(out_rt) * has_t.unsqueeze(-1).to(dtype=q.dtype)

        # 3. Text <- Region
        t_q = self.tr_q(self.norm_t2(t_mem)).view(bs, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        r_kv = self.tr_kv(self.norm_q3(q)).view(bs, num_q, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        rk2, rv2 = r_kv[0], r_kv[1]
        attn_tr = torch.matmul(t_q.float(), rk2.float().transpose(-2, -1)) * self.scale
        if q_valid is not None:
            attn_tr = attn_tr.masked_fill((~q_valid.bool()).unsqueeze(1).unsqueeze(2), -1e4)
        attn_tr = attn_tr.softmax(dim=-1).to(dtype=rv2.dtype)
        out_tr = torch.matmul(attn_tr, rv2).transpose(1, 2).contiguous().view(bs, seq_len, d)
        t_mem = t_mem + self.tr_proj(out_tr) * valid_t.unsqueeze(-1).to(dtype=t_mem.dtype)

        # 4. Region FFN
        q = q + self.ffn(self.norm_q4(q))
        return q, t_mem


class VLLoopV2Refiner(nn.Module):
    """Pluggable VL-Loop v2 geometry-aware proposal refiner (supports arbitrary ``text_dim``)."""

    def __init__(
        self,
        feat_channels: int = 384,
        text_dim: int = 768,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_steps: int = 3,
        use_delta_box: bool = True,
    ) -> None:
        """Initialize VL-Loop v2 refiner."""
        super().__init__()
        self.feat_channels = int(feat_channels)
        self.text_dim = int(text_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_steps = int(num_steps)
        self.use_delta_box = bool(use_delta_box)

        # Multi-scale RoI projection (concat P3/P4/P5 pooled + 6-D absolute box geo + objectness)
        self.roi_proj = nn.Sequential(
            nn.Linear(self.feat_channels * 3 + 7, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        # Upstream text projection (supports CLIP 768, DeBERTa-v3-large 1024, Qwen3-VL 2048/2560, etc.)
        self.text_proj = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )
        # 1-layer bidirectional text mixer (critical when upstream tokens come from causal encoders)
        self.text_self_attn = nn.MultiheadAttention(self.hidden_dim, num_heads, batch_first=True)
        self.text_norm = nn.LayerNorm(self.hidden_dim)

        # Shared recurrent reasoning block (weight-tied across steps -> tiny parameter footprint!)
        self.region_block = GeometryAwareRegionBlock(dim=self.hidden_dim, num_heads=num_heads)
        self.step_emb = nn.Embedding(max(self.num_steps, 4), self.hidden_dim)

        # Readouts: referring logit + GLIP-style token-region alignment + zero-init Delta-Box + exist logit
        self.rec_head = nn.Linear(self.hidden_dim, 1)
        nn.init.constant_(self.rec_head.bias, math.log(0.05 / 0.95))
        self.tok_align_q = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.tok_align_t = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.align_scale = nn.Parameter(torch.tensor(math.log(10.0)))

        if self.use_delta_box:
            self.delta_box_head: nn.Module | None = nn.Sequential(
                nn.Linear(self.hidden_dim, self.hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(self.hidden_dim // 2, 4),
            )
            nn.init.zeros_(self.delta_box_head[-1].weight)
            nn.init.zeros_(self.delta_box_head[-1].bias)
        else:
            self.delta_box_head = None

        self.exist_head = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def select_top_proposals(
        self,
        dbox_xywh: torch.Tensor,
        obj_probs: torch.Tensor,
        top_q: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select Top-Q class-agnostic candidate boxes ``[B, Q, 4]`` (xyxy), obj scores, and anchor indices."""
        bs, num_a = obj_probs.shape
        q_eff = min(int(top_q), num_a)
        top_obj, top_idx = torch.topk(obj_probs.float(), k=q_eff, dim=-1)
        boxes_xyxy = xywh2xyxy(dbox_xywh.transpose(1, 2).float())  # [B, N, 4]
        gather_idx = top_idx.unsqueeze(-1).expand(bs, q_eff, 4)
        top_boxes = torch.gather(boxes_xyxy, dim=1, index=gather_idx)
        return top_boxes, top_obj, top_idx

    def forward(
        self,
        feats: list[torch.Tensor],
        boxes_xyxy: torch.Tensor,
        obj_scores: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        *,
        img_h: float = 640.0,
        img_w: float = 640.0,
        num_steps: int | None = None,
        q_valid: torch.Tensor | None = None,
    ) -> dict[str, object]:
        """Run recurrent geometry-aware referring refinement over Top-Q proposals."""
        steps = int(num_steps if num_steps is not None else self.num_steps)
        bs, num_q, _ = boxes_xyxy.shape

        # 1. Multi-scale RoI pooling from [P3, P4, P5]
        pooled = [grid_sample_roi_pool(fm, boxes_xyxy, img_h=img_h, img_w=img_w, grid_size=3) for fm in feats[:3]]
        while len(pooled) < 3:
            pooled.append(pooled[-1])

        iw = max(float(img_w), 1.0)
        ih = max(float(img_h), 1.0)
        bx1 = (boxes_xyxy[..., 0].float() / iw).clamp(0.0, 1.0)
        by1 = (boxes_xyxy[..., 1].float() / ih).clamp(0.0, 1.0)
        bx2 = (boxes_xyxy[..., 2].float() / iw).clamp(0.0, 1.0)
        by2 = (boxes_xyxy[..., 3].float() / ih).clamp(0.0, 1.0)
        bw = (bx2 - bx1).clamp_min(1e-4)
        bh = (by2 - by1).clamp_min(1e-4)
        abs_geo = torch.stack([bx1, by1, bx2, by2, bw, bh, obj_scores.float().clamp(0.0, 1.0)], dim=-1)

        roi_in = torch.cat([p.float() for p in pooled] + [abs_geo], dim=-1).to(dtype=feats[0].dtype)
        q = self.roi_proj(roi_in)

        # 2. Project & bidirectionally contextualize text tokens
        valid_t = text_mask.to(device=q.device, dtype=torch.bool)
        safe_t = valid_t.clone()
        empty_t = ~safe_t.any(dim=-1)
        if empty_t.any():
            safe_t[empty_t, 0] = True
        t_mem = self.text_proj(text_tokens.to(dtype=q.dtype))
        t_sa, _ = self.text_self_attn(t_mem, t_mem, t_mem, key_padding_mask=~safe_t, need_weights=False)
        t_mem = self.text_norm(t_mem + t_sa) * valid_t.unsqueeze(-1).to(dtype=t_mem.dtype)

        # 3. Recurrent Geometry-Aware Reasoning Loop (t = 1..K)
        cur_boxes = boxes_xyxy.float()
        step_logits: list[torch.Tensor] = []
        step_boxes: list[torch.Tensor] = []
        for s in range(steps):
            geo = compute_pairwise_2d_geo_features(cur_boxes, img_h=img_h, img_w=img_w)
            s_emb = self.step_emb(torch.tensor(min(s, self.step_emb.num_embeddings - 1), device=q.device))
            q, t_mem = self.region_block(q + s_emb.to(dtype=q.dtype), geo, t_mem, valid_t, q_valid=q_valid)
            step_logits.append(self.rec_head(q).squeeze(-1))  # [B, Q]
            if self.delta_box_head is not None:
                cur_boxes = apply_delta_boxes(cur_boxes, self.delta_box_head(q), img_h=img_h, img_w=img_w)
            step_boxes.append(cur_boxes)

        # 4. Token-Region contrastive alignment logits [B, Q, L] (GLIP-style attribute grounding)
        aq = F.normalize(self.tok_align_q(q).float(), dim=-1)
        at = F.normalize(self.tok_align_t(t_mem).float(), dim=-1)
        scale = self.align_scale.exp().clamp(1.0, 30.0).float()
        tok_region_logits = torch.matmul(aq, at.transpose(-2, -1)) * scale  # [B, Q, L]

        # 5. Global target-existence logit [B] (pools best proposal + masked mean text)
        best_q = q[torch.arange(bs, device=q.device), step_logits[-1].argmax(dim=-1)]
        denom = valid_t.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_t = (t_mem.float() * valid_t.unsqueeze(-1).float()).sum(dim=1) / denom
        exist_logit = self.exist_head(torch.cat([best_q, mean_t.to(dtype=best_q.dtype)], dim=-1)).squeeze(-1)

        return {
            "rec_logits": step_logits[-1],
            "rec_prob": torch.sigmoid(step_logits[-1].float()),
            "step_logits": step_logits,
            "refined_boxes": step_boxes[-1],
            "step_boxes": step_boxes,
            "tok_region_logits": tok_region_logits,
            "exist_logit": exist_logit,
            "exist_prob": torch.sigmoid(exist_logit.float()),
            "num_q": num_q,
        }
