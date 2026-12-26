"""Zero-parameter hypersphere Visual + Text Joint Prompting utilities for YOLO-Master-Loop.

Implements Scheme 5 (Zero-Retrain Dual-Modality Prompting on ``S^{D-1}``):
1. Foreground ``(O_j^(K))^2`` x 2D Box-Center Gaussian ``G(j, B_ref)`` sub-grid RoI pooling
   to eliminate within-box background edge contamination (Trap B).
2. ``(1 - O_m^(K))``-weighted non-box background mean whitening ``V_bg`` to suppress
   unannotated federated objects and remove image-level CLIP cone bias.
3. Dual-scalar modality calibration ``(tau_vis, b_vis)`` aligning same-modality ``V-V``
   cosine logits with cross-modality ``V-T`` cosine logits (Trap A).
4. Zero-FLOP offline-folded Calibrated Hybrid fusion and geodesic Hypersphere SLERP.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F


def make_box_gaussian_kernel(
    grid_size: int = 7, sigma: float = 0.55, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Create a 2D isotropic center-prior Gaussian kernel ``[1, 1, G, G]`` over ``[-1, 1]^2``.

    Examples:
        >>> kernel = make_box_gaussian_kernel(grid_size=3, sigma=0.55)
        >>> tuple(kernel.shape)
        (1, 1, 3, 3)
        >>> bool(kernel[0, 0, 1, 1] > kernel[0, 0, 0, 0])
        True
    """
    g = max(1, int(grid_size))
    sig = max(float(sigma), 1e-3)
    coords = torch.linspace(-1.0 + 1.0 / g, 1.0 - 1.0 / g, g, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx.pow(2) + yy.pow(2)) / (2.0 * sig * sig))
    return kernel.view(1, 1, g, g)


def _select_fpn_level(boxes_xyxy: torch.Tensor, num_levels: int = 3) -> torch.Tensor:
    """Assign each box ``[M, 4]`` (in letterbox pixels) to pyramid level ``0..num_levels-1`` by ``sqrt(w*h)``."""
    wh = (boxes_xyxy[:, 2:4] - boxes_xyxy[:, 0:2]).clamp_min(1.0)
    scale = torch.sqrt(wh[:, 0] * wh[:, 1])
    lvl = torch.zeros_like(scale, dtype=torch.long)
    if num_levels >= 2:
        lvl = torch.where(scale >= 64.0, torch.ones_like(lvl), lvl)
    if num_levels >= 3:
        lvl = torch.where(scale >= 192.0, torch.full_like(lvl, 2), lvl)
    return lvl.clamp(0, max(num_levels - 1, 0))


def _sample_box_subgrid(
    feat_map: torch.Tensor,
    obj_map: torch.Tensor,
    boxes_xyxy: torch.Tensor,
    stride: float,
    grid_size: int = 7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinearly sample ``[M, D, G, G]`` features and ``[M, 1, G, G]`` objectness inside ``boxes_xyxy``.

    Args:
        feat_map (torch.Tensor): Single-image pyramid feature map ``[1, D, H, W]``.
        obj_map (torch.Tensor): Single-image objectness map ``[1, 1, H, W]``.
        boxes_xyxy (torch.Tensor): Reference boxes ``[M, 4]`` in letterbox pixel coordinates.
        stride (float): Spatial stride of this pyramid level (e.g. 8.0, 16.0, 32.0).
        grid_size (int): Sub-grid resolution ``G`` per box.

    Returns:
        (tuple[torch.Tensor, torch.Tensor]): L2-normalized sampled features ``[M, D, G, G]``
            and sampled objectness probabilities ``[M, 1, G, G]``.
    """
    m_boxes = boxes_xyxy.shape[0]
    _, _, h_l, w_l = feat_map.shape
    g = max(1, int(grid_size))
    dev = feat_map.device

    # Convert pixel boxes to feature-map coordinates [0, W_l] x [0, H_l], then to grid_sample [-1, 1]
    bx = boxes_xyxy.float() / float(stride)
    x1, y1, x2, y2 = bx[:, 0:1], bx[:, 1:2], bx[:, 2:3], bx[:, 3:4]
    # Ensure at least half-cell width so tiny boxes still sample smoothly around their center
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    hw = torch.maximum(0.5 * (x2 - x1), torch.full_like(cx, 0.5))
    hh = torch.maximum(0.5 * (y2 - y1), torch.full_like(cy, 0.5))

    u = torch.linspace(-1.0 + 1.0 / g, 1.0 - 1.0 / g, g, device=dev, dtype=torch.float32)
    gx = (cx.view(m_boxes, 1, 1) + hw.view(m_boxes, 1, 1) * u.view(1, 1, g)).expand(m_boxes, g, g)
    gy = (cy.view(m_boxes, 1, 1) + hh.view(m_boxes, 1, 1) * u.view(1, g, 1)).expand(m_boxes, g, g)

    # align_corners=False mapping: norm_x = (2 * x / W) - 1
    norm_x = (2.0 * gx / max(float(w_l), 1.0) - 1.0).clamp(-1.0, 1.0)
    norm_y = (2.0 * gy / max(float(h_l), 1.0) - 1.0).clamp(-1.0, 1.0)
    sample_grid = torch.stack([norm_x, norm_y], dim=-1)  # [M, G, G, 2]

    feat_rep = feat_map.float().expand(m_boxes, -1, -1, -1)
    obj_rep = obj_map.float().expand(m_boxes, -1, -1, -1)
    sampled_feat = F.grid_sample(feat_rep, sample_grid, mode="bilinear", padding_mode="border", align_corners=False)
    sampled_feat = F.normalize(sampled_feat, dim=1)
    sampled_obj = F.grid_sample(obj_rep, sample_grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled_feat, sampled_obj.clamp(0.0, 1.0)


@torch.no_grad()
def extract_visual_prototypes_from_pyramid(
    emb_match: torch.Tensor,
    obj_probs: torch.Tensor,
    pyramid_hw: Sequence[tuple[int, int]],
    strides: Sequence[float],
    ref_boxes_per_img: Sequence[torch.Tensor],
    grid_size: int = 7,
    gaussian_sigma: float = 0.55,
    lambda_bg: float = 0.5,
    use_fg_prior: bool = True,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Extract whitened, foreground-Gaussian pooled visual prototypes ``w_vis in S^{D-1}`` per image.

    Implements:
        ``w_vis = Normalize( sum(O_j^2 * G_j * V_j) / sum(O_j^2 * G_j) - lambda_bg * V_bg )``
    where ``V_bg`` is the ``(1 - O_m)``-weighted average over non-box P3 background cells.

    Args:
        emb_match (torch.Tensor): L2-normalized hypersphere embeddings ``[B, N, D]``.
        obj_probs (torch.Tensor): Agnostic objectness probabilities ``[B, N]`` in ``(0, 1)``.
        pyramid_hw (Sequence[tuple[int, int]]): ``[(H_3, W_3), (H_4, W_4), (H_5, W_5)]``.
        strides (Sequence[float]): Pyramid strides ``[8.0, 16.0, 32.0]``.
        ref_boxes_per_img (Sequence[torch.Tensor]): List of ``B`` tensors ``[M_b, 4]`` in letterbox xyxy pixels.
        grid_size (int): RoI sub-grid size ``G`` (default 7).
        gaussian_sigma (float): Box-center Gaussian std in ``[-1, 1]^2`` (default 0.55).
        lambda_bg (float): Non-box background whitening strength in ``[0, 1]`` (default 0.5).
        use_fg_prior (bool): If False, falls back to uniform RoIAlign pooling (for Trap B ablation).

    Returns:
        (tuple[list[torch.Tensor], list[torch.Tensor]]):
            - ``protos_per_img``: list of ``[M_b, D]`` unit-norm visual exemplar embeddings
            - ``conf_per_img``: list of ``[M_b]`` Gaussian-weighted box objectness scores

    Examples:
        >>> _ = torch.manual_seed(0)
        >>> emb = F.normalize(torch.randn(1, 6, 4), dim=-1)
        >>> obj = torch.full((1, 6), 0.8)
        >>> boxes = [torch.tensor([[0.0, 0.0, 2.0, 2.0]])]
        >>> protos, confs = extract_visual_prototypes_from_pyramid(
        ...     emb, obj, pyramid_hw=[(2, 2), (1, 1), (1, 1)], strides=[1.0, 2.0, 4.0], ref_boxes_per_img=boxes
        ... )
        >>> tuple(protos[0].shape)
        (1, 4)
        >>> bool(torch.isfinite(protos[0]).all() and torch.isfinite(confs[0]).all())
        True
    """
    bs, _, d_dim = emb_match.shape
    dev = emb_match.device
    nl = len(pyramid_hw)
    g_kernel = make_box_gaussian_kernel(grid_size=grid_size, sigma=gaussian_sigma, device=dev)

    # Split flat [B, N, D] and [B, N] into pyramid maps per scale
    feat_lvls: list[torch.Tensor] = []
    obj_lvls: list[torch.Tensor] = []
    offset = 0
    for h_l, w_l in pyramid_hw:
        n_l = int(h_l) * int(w_l)
        f_l = emb_match[:, offset : offset + n_l, :].float().transpose(1, 2).reshape(bs, d_dim, h_l, w_l)
        o_l = obj_probs[:, offset : offset + n_l].float().reshape(bs, 1, h_l, w_l)
        feat_lvls.append(f_l)
        obj_lvls.append(o_l)
        offset += n_l

    h0, w0 = pyramid_hw[0]
    s0 = float(strides[0])
    yy0, xx0 = torch.meshgrid(
        (torch.arange(h0, device=dev, dtype=torch.float32) + 0.5) * s0,
        (torch.arange(w0, device=dev, dtype=torch.float32) + 0.5) * s0,
        indexing="ij",
    )

    protos_out: list[torch.Tensor] = []
    confs_out: list[torch.Tensor] = []

    for b in range(bs):
        boxes_b = ref_boxes_per_img[b].to(device=dev, dtype=torch.float32)
        m_b = boxes_b.shape[0]
        if m_b == 0:
            protos_out.append(torch.zeros(0, d_dim, device=dev, dtype=torch.float32))
            confs_out.append(torch.zeros(0, device=dev, dtype=torch.float32))
            continue

        # 1. Compute (1 - O_m)-weighted non-box background mean V_bg on P3
        f_p3 = feat_lvls[0][b]  # [D, H0, W0]
        o_p3 = obj_lvls[0][b, 0]  # [H0, W0]
        if lambda_bg > 0.0:
            pad_px = s0  # 1 P3 cell margin around reference boxes
            in_any_box = (
                (xx0.unsqueeze(0) >= (boxes_b[:, 0:1, None] - pad_px))
                & (xx0.unsqueeze(0) <= (boxes_b[:, 2:3, None] + pad_px))
                & (yy0.unsqueeze(0) >= (boxes_b[:, 1:2, None] - pad_px))
                & (yy0.unsqueeze(0) <= (boxes_b[:, 3:4, None] + pad_px))
            ).any(dim=0)
            bg_mask = (~in_any_box).float()
            bg_w = bg_mask * (1.0 - o_p3).clamp(0.05, 1.0)
            if float(bg_w.sum().item()) < 1.0:
                bg_w = (1.0 - o_p3).clamp(0.05, 1.0)
            v_bg = (f_p3 * bg_w.unsqueeze(0)).flatten(1).sum(dim=1) / bg_w.sum().clamp_min(1e-6)  # [D]
        else:
            v_bg = torch.zeros(d_dim, device=dev, dtype=torch.float32)

        # 2. Sample sub-grid features on each box's matched FPN scale
        lvls = _select_fpn_level(boxes_b, num_levels=nl)
        img_protos = torch.zeros(m_b, d_dim, device=dev, dtype=torch.float32)
        img_confs = torch.zeros(m_b, device=dev, dtype=torch.float32)

        for l_idx in range(nl):
            sel = torch.nonzero(lvls == l_idx, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            v_sub, o_sub = _sample_box_subgrid(
                feat_lvls[l_idx][b : b + 1],
                obj_lvls[l_idx][b : b + 1],
                boxes_b[sel],
                stride=float(strides[l_idx]),
                grid_size=grid_size,
            )
            if use_fg_prior:
                weights = o_sub.pow(2) * g_kernel + 1e-6  # [M_l, 1, G, G]
            else:
                weights = torch.ones_like(o_sub)
            mu_fg = (v_sub * weights).flatten(2).sum(dim=-1) / weights.flatten(2).sum(dim=-1).clamp_min(1e-6)
            w_vis = F.normalize(mu_fg - float(lambda_bg) * v_bg.unsqueeze(0), dim=-1)
            box_conf = (o_sub * g_kernel).flatten(2).sum(dim=-1).squeeze(1) / g_kernel.sum().clamp_min(1e-6)
            img_protos[sel] = w_vis
            img_confs[sel] = box_conf.clamp(1e-3, 1.0)

        protos_out.append(img_protos)
        confs_out.append(img_confs)

    return protos_out, confs_out


def slerp_hypersphere(
    w_text: torch.Tensor,
    w_vis: torch.Tensor,
    alpha_vis: float = 0.5,
    valid_vis_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Geodesic Spherical Linear Interpolation (SLERP) on ``S^{D-1}`` between text and visual prototypes.

    Args:
        w_text (torch.Tensor): Text prototypes ``[Nc, D]``.
        w_vis (torch.Tensor): Visual prototypes ``[Nc, D]``.
        alpha_vis (float): Interpolation weight on visual prototype in ``[0, 1]`` (0=text, 1=visual).
        valid_vis_mask (torch.Tensor | None): Optional boolean mask ``[Nc]``; False keeps ``w_text``.

    Returns:
        (torch.Tensor): Unit-norm interpolated prototypes ``[Nc, D]`` in FP32.

    Examples:
        >>> w_text = torch.tensor([[1.0, 0.0]])
        >>> w_vis = torch.tensor([[0.0, 1.0]])
        >>> mixed = slerp_hypersphere(w_text, w_vis, alpha_vis=0.5)
        >>> bool(torch.allclose(mixed.norm(dim=-1), torch.ones(1), atol=1e-6))
        True
        >>> bool(torch.allclose((mixed * w_text).sum(), (mixed * w_vis).sum(), atol=1e-6))
        True
    """
    wt = F.normalize(w_text.float(), dim=-1)
    wv = F.normalize(w_vis.float(), dim=-1)
    a = float(min(max(alpha_vis, 0.0), 1.0))
    if a == 0.0:
        return wt

    dot = (wt * wv).sum(dim=-1, keepdim=True).clamp(-0.999999, 0.999999)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)

    s_t = torch.sin((1.0 - a) * omega) / sin_omega.clamp_min(1e-5)
    s_v = torch.sin(a * omega) / sin_omega.clamp_min(1e-5)
    slerp_out = F.normalize(s_t * wt + s_v * wv, dim=-1)
    lerp_out = F.normalize((1.0 - a) * wt + a * wv, dim=-1)
    hyb = torch.where(sin_omega > 1e-4, slerp_out, lerp_out)

    if valid_vis_mask is not None:
        mask = valid_vis_mask.to(device=wt.device, dtype=torch.bool).unsqueeze(-1)
        hyb = torch.where(mask, hyb, wt)
    return hyb


def calibrate_visual_prompt_scalars(
    v_samples: torch.Tensor,
    obj_samples: torch.Tensor,
    w_text: torch.Tensor,
    w_vis: torch.Tensor,
    tau_text: float,
    b_text: float,
    valid_vis_mask: torch.Tensor | None = None,
    pos_vis_cosines: torch.Tensor | None = None,
    neg_vis_cosines: torch.Tensor | None = None,
    mode: str = "quantile",
) -> dict[str, float]:
    """Fit dual-scalar modality calibration ``(tau_vis, b_vis)`` aligning ``V-V`` to ``V-T`` logit scale.

    Supports:
    - ``"quantile"``: 100% label-free moment/quantile alignment matching ``V-V`` background median and
      foreground peak cosine quantiles to the pretrained ``V-T`` logit distribution.
    - ``"platt"``: Warm-starts from ``"quantile"`` and runs 80 steps of 2-parameter logistic BCE
      refinement on ``(pos_vis_cosines, neg_vis_cosines)`` extracted purely from reference train boxes.

    Examples:
        >>> _ = torch.manual_seed(0)
        >>> v_samples = torch.randn(40, 4)
        >>> obj_samples = torch.linspace(0.0, 1.0, 40)
        >>> w_text = torch.randn(3, 4)
        >>> w_vis = torch.randn(3, 4)
        >>> stats = calibrate_visual_prompt_scalars(v_samples, obj_samples, w_text, w_vis, tau_text=8.0, b_text=-4.6)
        >>> sorted(stats)[:2]
        ['b_text', 'b_vis']
        >>> bool(math.isfinite(stats["tau_vis"]) and stats["tau_vis"] > 0.0)
        True
    """
    v_f = F.normalize(v_samples.detach().float(), dim=-1)
    o_f = obj_samples.detach().float().view(-1)
    wt = F.normalize(w_text.detach().float(), dim=-1)
    wv = F.normalize(w_vis.detach().float(), dim=-1)
    if valid_vis_mask is not None and valid_vis_mask.any():
        wv_active = wv[valid_vis_mask.to(device=wv.device, dtype=torch.bool)]
    else:
        wv_active = wv

    with torch.no_grad():
        sim_t = torch.matmul(v_f, wt.t())  # [M, Nc]
        sim_v = torch.matmul(v_f, wv_active.t())  # [M, Nc_vis]

        bg_sel = o_f < 0.15
        if int(bg_sel.sum().item()) < 32:
            bg_sel = o_f <= torch.quantile(o_f, 0.50)

        fg_sel = o_f > 0.35
        if int(fg_sel.sum().item()) < 16:
            k_fg = min(64, o_f.numel())
            fg_idx = torch.topk(o_f, k=k_fg).indices
            fg_sel = torch.zeros_like(o_f, dtype=torch.bool)
            fg_sel[fg_idx] = True

        # Background baseline: median of per-anchor max cosine (controls false-positive floor before NMS)
        q_bg_t = float(torch.quantile(sim_t[bg_sel].max(dim=-1).values, 0.50).item())
        q_bg_v = float(torch.quantile(sim_v[bg_sel].max(dim=-1).values, 0.50).item())

        # Foreground peak: 90th percentile of top-1 cosine on confident foreground anchors
        q_fg_t = float(torch.quantile(sim_t[fg_sel].max(dim=-1).values, 0.90).item())
        q_fg_v = float(torch.quantile(sim_v[fg_sel].max(dim=-1).values, 0.90).item())

        span_t = max(q_fg_t - q_bg_t, 0.03)
        span_v = max(q_fg_v - q_bg_v, 0.03)
        gamma = min(max(span_t / span_v, 0.15), 2.50)

        tau_vis = float(tau_text) * gamma
        b_vis = float(b_text) + float(tau_text) * (q_bg_t - gamma * q_bg_v)

    if mode == "platt" and pos_vis_cosines is not None and neg_vis_cosines is not None:
        pos_c = pos_vis_cosines.detach().float().view(-1)
        neg_c = neg_vis_cosines.detach().float().view(-1)
        if pos_c.numel() >= 4 and neg_c.numel() >= 16:
            log_tau = torch.nn.Parameter(torch.tensor(math.log(max(tau_vis, 1.0)), device=pos_c.device))
            bias_p = torch.nn.Parameter(torch.tensor(b_vis, device=pos_c.device))
            opt = torch.optim.Adam([log_tau, bias_p], lr=0.05)
            # Target positive probability aligned with text branch positive confidence (~0.75-0.85)
            pos_weight = max(float(neg_c.numel()) / max(float(pos_c.numel()) * 20.0, 1.0), 1.0)
            for _ in range(80):
                opt.zero_grad()
                t_cur = log_tau.exp().clamp(1.0, 40.0)
                loss_p = F.binary_cross_entropy_with_logits(t_cur * pos_c + bias_p, torch.ones_like(pos_c))
                loss_n = F.binary_cross_entropy_with_logits(t_cur * neg_c + bias_p, torch.zeros_like(neg_c))
                loss_cal = pos_weight * loss_p + loss_n
                loss_cal.backward()
                opt.step()
            tau_vis = float(log_tau.detach().exp().clamp(1.0, 40.0).item())
            b_vis = float(bias_p.detach().item())

    return {
        "tau_vis": round(float(tau_vis), 4),
        "b_vis": round(float(b_vis), 4),
        "tau_text": round(float(tau_text), 4),
        "b_text": round(float(b_text), 4),
        "q_bg_text": round(q_bg_t, 4),
        "q_fg_text": round(q_fg_t, 4),
        "q_bg_vis": round(q_bg_v, 4),
        "q_fg_vis": round(q_fg_v, 4),
    }


def build_effective_prompt_bank(
    w_text: torch.Tensor,
    w_vis: torch.Tensor,
    tau_text: float,
    b_text: float,
    tau_vis: float,
    b_vis: float,
    prompt_mode: str = "hybrid",
    fusion_mode: str = "calibrated_logit",
    alpha_vis: float = 0.5,
    valid_vis_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Fold dual-modality prototypes and temperatures into a single ``[Nc, D]`` matrix ``W_eff`` and ``b_eff``.

    At inference time, ``sim = V @ W_eff.T + b_eff`` executes in one single GEMM with **0.00 extra FLOPs**
    and **0.0M extra parameters** compared to standard Text Prompt inference.

    Args:
        w_text (torch.Tensor): Unit-norm text prototypes ``[Nc, D]``.
        w_vis (torch.Tensor): Unit-norm visual prototypes ``[Nc, D]``.
        tau_text (float): Pretrained text logit temperature.
        b_text (float): Pretrained text classification bias.
        tau_vis (float): Calibrated visual logit temperature.
        b_vis (float): Calibrated visual classification bias.
        prompt_mode (str): ``"text"``, ``"visual"``, or ``"hybrid"``.
        fusion_mode (str): ``"calibrated_logit"`` (exact linear logit blend) or ``"slerp"`` (geodesic SLERP).
        alpha_vis (float): Visual prompt weight ``alpha in [0, 1]`` for hybrid fusion.
        valid_vis_mask (torch.Tensor | None): Boolean mask ``[Nc]`` indicating categories with visual shots.

    Returns:
        (tuple[torch.Tensor, torch.Tensor, float]): ``(w_eff [Nc, D], b_eff [Nc], eff_tau)``.

    Examples:
        >>> w_text = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        >>> w_vis = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        >>> w_eff, b_eff, eff_tau = build_effective_prompt_bank(
        ...     w_text, w_vis, tau_text=8.0, b_text=-4.6, tau_vis=10.0, b_vis=-6.5, alpha_vis=0.25
        ... )
        >>> tuple(w_eff.shape)
        (2, 2)
        >>> tuple(b_eff.shape)
        (2,)
        >>> bool(eff_tau == 8.5)
        True
    """
    if prompt_mode not in {"text", "visual", "hybrid"}:
        raise ValueError(f"prompt_mode must be 'text', 'visual', or 'hybrid', got {prompt_mode!r}")
    if fusion_mode not in {"calibrated_logit", "slerp"}:
        raise ValueError(f"fusion_mode must be 'calibrated_logit' or 'slerp', got {fusion_mode!r}")

    dev = w_text.device
    wt = F.normalize(w_text.detach().float(), dim=-1)
    wv = F.normalize(w_vis.detach().float().to(device=dev), dim=-1)
    nc = wt.shape[0]
    mask = (
        valid_vis_mask.to(device=dev, dtype=torch.bool)
        if valid_vis_mask is not None
        else torch.ones(nc, device=dev, dtype=torch.bool)
    )

    if prompt_mode == "text":
        w_eff = float(tau_text) * wt
        b_eff = torch.full((nc,), float(b_text), device=dev, dtype=torch.float32)
        return w_eff, b_eff, float(tau_text)

    if prompt_mode == "visual":
        w_eff = torch.where(mask.unsqueeze(-1), float(tau_vis) * wv, torch.zeros_like(wv))
        b_eff = torch.where(
            mask,
            torch.full((nc,), float(b_vis), device=dev, dtype=torch.float32),
            torch.full((nc,), -25.0, device=dev, dtype=torch.float32),
        )
        return w_eff, b_eff, float(tau_vis)

    # Hybrid Prompt mode
    a = float(min(max(alpha_vis, 0.0), 1.0))
    if fusion_mode == "calibrated_logit":
        # Exact linear folding: (1-a)*(tau_t*<V,w_t> + b_t) + a*(tau_v*<V,w_v> + b_v) == <V, W_eff> + b_eff
        w_hyb_scaled = (1.0 - a) * float(tau_text) * wt + a * float(tau_vis) * wv
        b_hyb = (1.0 - a) * float(b_text) + a * float(b_vis)
    else:
        w_slerp = slerp_hypersphere(wt, wv, alpha_vis=a, valid_vis_mask=mask)
        t_hyb = (1.0 - a) * float(tau_text) + a * float(tau_vis)
        w_hyb_scaled = t_hyb * w_slerp
        b_hyb = (1.0 - a) * float(b_text) + a * float(b_vis)

    w_eff = torch.where(mask.unsqueeze(-1), w_hyb_scaled, float(tau_text) * wt)
    b_eff = torch.where(
        mask,
        torch.full((nc,), float(b_hyb), device=dev, dtype=torch.float32),
        torch.full((nc,), float(b_text), device=dev, dtype=torch.float32),
    )
    eff_tau = (1.0 - a) * float(tau_text) + a * float(tau_vis)
    return w_eff, b_eff, float(eff_tau)
