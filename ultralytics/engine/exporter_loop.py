"""Dual static-graph ONNX / TensorRT FP16 exporter for YOLO-Master-Loop.

Splits inference into 100% static graphs with zero dynamic control flow and 100%
Conv+BN fusion (using Step-Private BN cloning for step 0 and step 1):
- Engine 1 (``stage1.onnx``): ``Prelude + Loop(t=1) + Coda_SemObj`` -> outputs
  ``(f0_p3, f0_p4, f0_p5, h1_p3, h1_p4, h1_p5, emb_1, sim_1, obj_1, frame_risk_score)``.
- Early-Exit Box (``stage1_exit_box.onnx``): lightweight ``Coda_Box(H_1)`` executed when
  ``frame_risk_score < threshold``.
- Engine 2 (``stage2.onnx``): ``Loop(t=2) + Coda_Full + UncertaintyReader`` -> outputs
  ``(preds, dbox, emb_2, sim_2, obj_2, U_unk, U_fn, delta_E, drift)``.
"""

from __future__ import annotations

import copy
import shutil
import subprocess
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.head_open import OpenCodaHead, compute_loop_uncertainty, compute_normalized_entropy
from ultralytics.nn.modules.loop import SharedConvStepPrivateBN, SharedLoopBlock
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import TORCH_2_4


class _FusedStepConvAdapter(nn.Module):
    """Wraps a step-fused Conv(+Act) so existing ``module(x, step=...)`` call sites remain valid."""

    def __init__(self, fused_module: nn.Module) -> None:
        """Store fused step-specific module."""
        super().__init__()
        self.fused = fused_module

    def forward(self, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        """Execute fused Conv(+Act), ignoring ``step`` since BN is already folded."""
        return self.fused(x)


def clone_and_fuse_loop_for_step(loop_block: SharedLoopBlock, step: int) -> SharedLoopBlock:
    """Deep-copy ``SharedLoopBlock`` and fold every ``SharedConvStepPrivateBN`` for ``step``.

    Args:
        loop_block (SharedLoopBlock): Source weight-shared loop block (must be in eval mode).
        step (int): 0-indexed loop iteration to specialize and fuse.

    Returns:
        (SharedLoopBlock): Independent copy with 100% Conv+BN folded for ``step``.
    """
    cloned = copy.deepcopy(loop_block).eval()

    def _replace(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, SharedConvStepPrivateBN):
                setattr(parent, name, _FusedStepConvAdapter(child.fuse_for_step(step)))
            else:
                _replace(child)

    _replace(cloned)
    return cloned


class _PreludeModule(nn.Module):
    """Runs all layers before ``SharedLoopBlock`` and returns ``[P3_0, P4_0, P5_0]``."""

    def __init__(self, model: LoopDetectionModel) -> None:
        """Extract and fuse the Prelude sub-graph from ``LoopDetectionModel``."""
        super().__init__()
        loop_idx = None
        for idx, m in enumerate(model.model):
            if isinstance(m, SharedLoopBlock):
                loop_idx = idx
                break
        if loop_idx is None:
            raise ValueError("LoopDetectionModel does not contain a SharedLoopBlock.")

        self.layers = copy.deepcopy(nn.ModuleList(list(model.model[:loop_idx]))).eval()
        self.loop_from = model.model[loop_idx].f
        self.save = set(model.save)

        # Fuse standard Conv+BN layers inside Prelude (safe because Prelude has no StepPrivateBN).
        from ultralytics.nn.modules.conv import Conv, Conv2, DWConv
        from ultralytics.utils.torch_utils import fuse_conv_and_bn

        for m in self.layers.modules():
            if isinstance(m, (Conv, Conv2, DWConv)) and hasattr(m, "bn"):
                if isinstance(m, Conv2):
                    m.fuse_convs()
                m.conv = fuse_conv_and_bn(m.conv, m.bn)
                delattr(m, "bn")
                m.forward = m.forward_fuse

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Run Prelude forward and return multi-scale anchor pyramid ``F0``."""
        y: list[torch.Tensor | None] = []
        for m in self.layers:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        if isinstance(self.loop_from, list):
            return [x if j == -1 else y[j] for j in self.loop_from]
        return [x]


class LoopStage1Wrapper(nn.Module):
    """Static Engine 1: ``Prelude + Loop(t=1, fused) + Coda_SemObj`` + ``frame_risk_score``."""

    def __init__(self, model: LoopDetectionModel) -> None:
        """Build static Stage 1 wrapper with step-0 Conv+BN fusion."""
        super().__init__()
        self.prelude = _PreludeModule(model)
        loop_block = model.get_loop_block()
        assert loop_block is not None
        self.loop_step0 = clone_and_fuse_loop_for_step(loop_block, step=0)
        self.head = copy.deepcopy(model.model[-1]).eval()
        assert isinstance(self.head, OpenCodaHead)
        self.head.fuse_text_adapter()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Execute Stage 1 and return flat tuple of intermediate tensors plus risk scalar."""
        f0 = self.loop_step0.prepare_anchors(self.prelude(x))
        h1 = self.loop_step0.forward_step(f0, f0, step=0)
        sem_obj = self.head.forward_sem_obj(h1)

        ent_1 = compute_normalized_entropy(sem_obj["cos_logits"])
        risk_1 = sem_obj["obj"].float() * ent_1
        k_top = min(32, risk_1.shape[-1])
        frame_risk_score = torch.topk(risk_1, k=k_top, dim=-1).values.mean(dim=-1)

        return (
            f0[0],
            f0[1],
            f0[2],
            h1[0],
            h1[1],
            h1[2],
            sem_obj["emb"],
            sem_obj["cos_logits"],
            sem_obj["obj"],
            frame_risk_score,
        )


class LoopEarlyExitBoxWrapper(nn.Module):
    """Lightweight static Early-Exit Box head ``Coda_Box(H_1)`` when ``frame_risk_score < thresh``."""

    def __init__(self, model: LoopDetectionModel) -> None:
        """Copy evaluated ``OpenCodaHead`` for Stage 1 early-exit box decoding."""
        super().__init__()
        self.head = copy.deepcopy(model.model[-1]).eval()
        assert isinstance(self.head, OpenCodaHead)
        self.head.fuse_text_adapter()

    def forward(
        self,
        h1_p3: torch.Tensor,
        h1_p4: torch.Tensor,
        h1_p5: torch.Tensor,
        f0_p3: torch.Tensor | None = None,
        f0_p4: torch.Tensor | None = None,
        f0_p5: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode ``xywh`` boxes directly from ``H_1`` (with optional ``F_0`` Anchor-Shortcut)."""
        h1 = [h1_p3, h1_p4, h1_p5]
        f0 = [f0_p3, f0_p4, f0_p5] if (f0_p3 is not None and f0_p4 is not None and f0_p5 is not None) else None
        box = self.head.forward_box(h1, f0=f0)
        return self.head.decode_boxes(box["box_dist"], h1)


class LoopStage2Wrapper(nn.Module):
    """Static Engine 2: ``Loop(t=2, fused) + Coda_Full + UncertaintyReader`` (supports V1, V2, and V3-SemFB)."""

    def __init__(self, model: LoopDetectionModel) -> None:
        """Build static Stage 2 wrapper with step-1 Conv+BN fusion and offline-folded RepRTA/V3-SemFB."""
        super().__init__()
        loop_block = model.get_loop_block()
        assert loop_block is not None
        self.loop_step1 = clone_and_fuse_loop_for_step(loop_block, step=1)
        self.head = copy.deepcopy(model.model[-1]).eval()
        assert isinstance(self.head, OpenCodaHead)
        self.head.fuse_text_adapter()

    def _compute_feedback(
        self,
        h1: list[torch.Tensor],
        emb_1: torch.Tensor,
        sim_1: torch.Tensor,
        obj_1: torch.Tensor,
    ) -> tuple[list[torch.Tensor] | None, list[torch.Tensor] | None]:
        """Build V2 scalar feedback and V3-SemFB 64-D low-rank feedback maps when enabled."""
        if not getattr(self.loop_step1, "use_feedback", False):
            return None, None
        sem_obj_1 = {"emb": emb_1, "cos_logits": sim_1, "obj": obj_1}
        cal_tau = getattr(self.head, "_calibrated_eff_tau", None)
        eff_tau = cal_tau if cal_tau is not None else self.head.tau
        fb_maps = LoopDetectionModel._build_feedback_maps(sem_obj_1, h1, eff_tau)
        sem_fb_maps = None
        if getattr(self.loop_step1, "fb_sem_convs", None) is not None:
            cal_w = getattr(self.head, "_calibrated_proto_weight", None)
            fb_protos = (
                F.normalize(cal_w.float(), dim=-1) if cal_w is not None else self.head.get_normalized_prototypes()
            )
            sem_fb_maps = self.loop_step1.build_sem_feedback_maps(
                sem_obj=sem_obj_1,
                feats=h1,
                protos=fb_protos,
                tau=eff_tau,
                text_proj=self.head.text_proj,
            )
        return fb_maps, sem_fb_maps

    def forward(
        self,
        f0_p3: torch.Tensor,
        f0_p4: torch.Tensor,
        f0_p5: torch.Tensor,
        h1_p3: torch.Tensor,
        h1_p4: torch.Tensor,
        h1_p5: torch.Tensor,
        emb_1: torch.Tensor,
        sim_1: torch.Tensor,
        obj_1: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Execute Stage 2 refinement and zero-parameter uncertainty reader."""
        f0 = [f0_p3, f0_p4, f0_p5]
        h1 = [h1_p3, h1_p4, h1_p5]
        fb_maps, sem_fb_maps = self._compute_feedback(h1, emb_1, sim_1, obj_1)
        h2 = self.loop_step1.forward_step(h1, f0, step=1, feedback=fb_maps, sem_feedback=sem_fb_maps)

        sem_obj_2 = self.head.forward_sem_obj(h2)
        box_2 = self.head.forward_box(h2, f0=f0)
        dbox = self.head.decode_boxes(box_2["box_dist"], h2)
        cls_probs = torch.sigmoid(sem_obj_2["sim"]).transpose(1, 2)
        preds = torch.cat([dbox, cls_probs], dim=1)

        cal_tau = getattr(self.head, "_calibrated_eff_tau", None)
        unc_tau = cal_tau if cal_tau is not None else self.head.tau
        unc = compute_loop_uncertainty(
            emb_first=emb_1,
            sim_first=sim_1,
            obj_first=obj_1,
            emb_last=sem_obj_2["emb"],
            sim_last=sem_obj_2["cos_logits"],
            obj_last=sem_obj_2["obj"],
            tau=unc_tau,
        )
        return (
            preds,
            dbox,
            sem_obj_2["emb"],
            sem_obj_2["sim"],
            sem_obj_2["obj"],
            unc["U_unk"],
            unc["U_fn"],
            unc["delta_E"],
            unc["drift"],
        )


def _build_static_tile_indices(
    h: int,
    w: int,
    tile_size: int,
    halo: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute 100% static 1D gather/scatter index tables for ``(gh * gw)`` tiles on an ``H x W`` map.

    Returns:
        (tuple[torch.Tensor, torch.Tensor]):
            - ``win_idx``: ``[n_tiles, (T + 2*halo)^2]`` indices into ``(H + 2*halo) * (W + 2*halo)`` padded map.
            - ``core_idx``: ``[n_tiles, T^2]`` indices into ``H * W`` unpadded map.
    """
    if h % tile_size != 0 or w % tile_size != 0:
        raise ValueError(f"Feature map ({h}x{w}) must be divisible by tile_size={tile_size}.")
    gh, gw = h // tile_size, w // tile_size
    wp = w + 2 * halo
    w_sz = tile_size + 2 * halo

    win_rows: list[torch.Tensor] = []
    core_rows: list[torch.Tensor] = []
    for tr in range(gh):
        for tc in range(gw):
            r0, c0 = tr * tile_size, tc * tile_size
            rr_w = torch.arange(r0, r0 + w_sz, dtype=torch.long).unsqueeze(1).expand(w_sz, w_sz)
            cc_w = torch.arange(c0, c0 + w_sz, dtype=torch.long).unsqueeze(0).expand(w_sz, w_sz)
            win_rows.append((rr_w * wp + cc_w).reshape(-1))

            rr_c = torch.arange(r0, r0 + tile_size, dtype=torch.long).unsqueeze(1).expand(tile_size, tile_size)
            cc_c = torch.arange(c0, c0 + tile_size, dtype=torch.long).unsqueeze(0).expand(tile_size, tile_size)
            core_rows.append((rr_c * w + cc_c).reshape(-1))
    return torch.stack(win_rows, dim=0), torch.stack(core_rows, dim=0)


class LoopTileSparseStage2Wrapper(nn.Module):
    """Static ``Tile-SparseLoop`` Stage 2 (Scheme 2): runs P3 Loop + P3 Open-Coda ONLY on fixed Top-K tiles.

    Packs the ``K_tiles`` (default 25 out of 100 ``8x8`` tiles at ``640x640``) highest-risk P3 tiles with
    explicit spatial halo into a 100% static dense batch tensor ``[B * K_tiles, C, T + 2*halo, T + 2*halo]``.
    Preserves 100% ``Conv+BN`` fusion and static ONNX/TensorRT shapes while skipping 75% of P3 Loop AND
    75% of P3 ``Open-Coda (Sem/Obj/Box + text_proj + Nc prototype GEMM)``.
    """

    def __init__(
        self,
        model: LoopDetectionModel,
        imgsz: int = 640,
        tile_size: int = 8,
        k_tiles: int = 25,
        coda_halo: int = 1,
    ) -> None:
        """Initialize static Tile-SparseLoop Stage 2 wrapper for resolution ``imgsz``."""
        super().__init__()
        loop_block = model.get_loop_block()
        assert loop_block is not None
        self.loop_step1 = clone_and_fuse_loop_for_step(loop_block, step=1)
        self.head = copy.deepcopy(model.model[-1]).eval()
        assert isinstance(self.head, OpenCodaHead)
        self.head.fuse_text_adapter()

        s_p3 = int(self.head.stride[0].item()) if self.head.stride.numel() > 0 else 8
        self.h3 = int(imgsz) // s_p3
        self.w3 = int(imgsz) // s_p3
        self.tile_size = int(tile_size)
        self.n_tiles = (self.h3 // self.tile_size) * (self.w3 // self.tile_size)
        self.k_tiles = min(max(1, int(k_tiles)), self.n_tiles)
        self.loop_halo = 1
        self.coda_halo = max(1, int(coda_halo))

        win_loop, core_idx = _build_static_tile_indices(self.h3, self.w3, self.tile_size, halo=self.loop_halo)
        win_coda, _ = _build_static_tile_indices(self.h3, self.w3, self.tile_size, halo=self.coda_halo)
        self.register_buffer("tile_win_loop", win_loop, persistent=False)
        self.register_buffer("tile_win_coda", win_coda, persistent=False)
        self.register_buffer("tile_core_idx", core_idx, persistent=False)

    def _gather_halo_tiles(
        self,
        fmap: torch.Tensor,
        top_tiles: torch.Tensor,
        win_table: torch.Tensor,
        halo: int,
    ) -> torch.Tensor:
        """Gather ``[B * K_tiles, C, T + 2*halo, T + 2*halo]`` static batch from ``[B, C, H3, W3]``."""
        bs, ch, _, _ = fmap.shape
        kt = self.k_tiles
        w_sz = self.tile_size + 2 * halo
        n_pix = w_sz * w_sz
        padded = F.pad(fmap, (halo, halo, halo, halo), mode="constant", value=0.0).reshape(bs, ch, -1)
        idx = win_table[top_tiles].reshape(bs, 1, kt * n_pix).expand(bs, ch, kt * n_pix)
        gathered = torch.gather(padded, dim=2, index=idx)
        return gathered.view(bs, ch, kt, w_sz, w_sz).permute(0, 2, 1, 3, 4).contiguous().view(bs * kt, ch, w_sz, w_sz)

    def _scatter_core_tiles(
        self,
        base_flat: torch.Tensor,
        tiles: torch.Tensor,
        top_tiles: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter ``[B * K_tiles, D, T, T]`` updated tiles onto ``[B, D, H3 * W3]`` canvas."""
        bs, d_dim, _ = base_flat.shape
        kt = self.k_tiles
        t2 = self.tile_size * self.tile_size
        src = tiles.contiguous().view(bs, kt, d_dim, t2).permute(0, 2, 1, 3).contiguous().view(bs, d_dim, kt * t2)
        idx = self.tile_core_idx[top_tiles].reshape(bs, 1, kt * t2).expand(bs, d_dim, kt * t2)
        return base_flat.scatter(dim=2, index=idx, src=src.to(dtype=base_flat.dtype))

    def _forward_scale_sem_obj(self, feat_l: torch.Tensor, scale_idx: int) -> tuple[torch.Tensor, ...]:
        """Run ``OpenCodaHead`` Semantic + Objectness on a single scale ``scale_idx``."""
        emb_i = self.head.cv_sem[scale_idx](feat_l)
        emb_i = F.normalize(emb_i.float(), dim=1).to(dtype=feat_l.dtype)
        emb_flat = emb_i.flatten(2).transpose(1, 2)  # [B, HW, D_emb]

        g_i = self.head.cv_obj_feat[scale_idx](feat_l)
        o_i = self.head.cv_obj_out[scale_idx](g_i).flatten(2).squeeze(1)  # [B, HW]
        obj_i = torch.sigmoid(o_i.float()).to(dtype=feat_l.dtype)

        emb_match = (
            F.normalize(self.head.text_proj(emb_flat).float(), dim=-1)
            if self.head.text_proj is not None
            else emb_flat.float()
        )
        cal_w = getattr(self.head, "_calibrated_proto_weight", None)
        cal_b = getattr(self.head, "_calibrated_cls_bias", None)
        if cal_w is not None and cal_b is not None:
            cos_l = torch.matmul(emb_match, cal_w.float().t())
            sim_l = (cos_l + cal_b.float()).to(dtype=feat_l.dtype)
        else:
            w_norm = self.head.get_normalized_prototypes()
            cos_l = torch.matmul(emb_match, w_norm.float().t()) * self.head.tau.float()
            sim_l = (cos_l + self.head.cls_bias.float()).to(dtype=feat_l.dtype)
        return emb_flat, sim_l, cos_l.to(dtype=feat_l.dtype), obj_i

    def forward(
        self,
        f0_p3: torch.Tensor,
        f0_p4: torch.Tensor,
        f0_p5: torch.Tensor,
        h1_p3: torch.Tensor,
        h1_p4: torch.Tensor,
        h1_p5: torch.Tensor,
        emb_1: torch.Tensor,
        sim_1: torch.Tensor,
        obj_1: torch.Tensor,
        dbox_1_p3: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Execute static Tile-SparseLoop Stage 2 over top-``k_tiles`` P3 tiles + dense P4/P5."""
        bs, ch, h3, w3 = h1_p3.shape
        n3 = h3 * w3
        kt = self.k_tiles
        ts = self.tile_size
        t2 = ts * ts
        h1 = [h1_p3, h1_p4, h1_p5]
        lb = self.loop_step1

        # 1. Select fixed K_tiles on P3 using Stage 1 per-pixel risk R^(1) = O^(1) * H_tilde^(1)
        ent_1_p3 = compute_normalized_entropy(sim_1[:, :n3, :])
        risk_p3 = (obj_1[:, :n3].float() * ent_1_p3).view(bs, 1, h3, w3)
        tile_risk = (0.5 * F.avg_pool2d(risk_p3, ts, ts) + 0.5 * F.max_pool2d(risk_p3, ts, ts)).view(bs, self.n_tiles)
        _, top_tiles = torch.topk(tile_risk, k=kt, dim=-1)  # [B, K_tiles]

        # 2. Anchor + optional V2/V3 feedback injection
        fb_maps, sem_fb_maps = None, None
        if getattr(lb, "use_feedback", False):
            sem_obj_1 = {"emb": emb_1, "cos_logits": sim_1, "obj": obj_1}
            cal_tau = getattr(self.head, "_calibrated_eff_tau", None)
            eff_tau = cal_tau if cal_tau is not None else self.head.tau
            fb_maps = LoopDetectionModel._build_feedback_maps(sem_obj_1, h1, eff_tau)
            if getattr(lb, "fb_sem_convs", None) is not None:
                cal_w = getattr(self.head, "_calibrated_proto_weight", None)
                fb_protos = (
                    F.normalize(cal_w.float(), dim=-1) if cal_w is not None else self.head.get_normalized_prototypes()
                )
                sem_fb_maps = lb.build_sem_feedback_maps(
                    sem_obj=sem_obj_1, feats=h1, protos=fb_protos, tau=eff_tau, text_proj=self.head.text_proj
                )

        x3 = h1_p3 + lb.w0_p3 * f0_p3
        x4 = lb.inj_p4(torch.cat([h1_p4, f0_p4], dim=1), step=1)
        x5 = lb.inj_p5(torch.cat([h1_p5, f0_p5], dim=1), step=1)
        if lb.fb_convs is not None and fb_maps is not None:
            x3 = x3 + lb.fb_convs[0](fb_maps[0].to(dtype=x3.dtype))
            x4 = x4 + lb.fb_convs[1](fb_maps[1].to(dtype=x4.dtype))
            x5 = x5 + lb.fb_convs[2](fb_maps[2].to(dtype=x5.dtype))
        if lb.fb_sem_convs is not None and sem_fb_maps is not None:
            x3 = x3 + lb.fb_sem_convs[0](sem_fb_maps[0].to(dtype=x3.dtype))
            x4 = x4 + lb.fb_sem_convs[1](sem_fb_maps[1].to(dtype=x4.dtype))
            x5 = x5 + lb.fb_sem_convs[2](sem_fb_maps[2].to(dtype=x5.dtype))

        # 3. Dense P5 & P4 top-down -> Static [B * K_tiles, C, 10, 10] fused P3 op_p3
        d5 = lb.op_p5(x5, step=1)
        d4_in = x4 + F.interpolate(lb.td_p5_to_p4(d5, step=1), size=x4.shape[-2:], mode="nearest")
        d4 = lb.op_p4(d4_in, step=1)
        d3_in = x3 + F.interpolate(lb.td_p4_to_p3(d4, step=1), size=(h3, w3), mode="nearest")

        d3_win = self._gather_halo_tiles(d3_in, top_tiles, self.tile_win_loop, halo=self.loop_halo)
        lh = self.loop_halo
        d3_tiles = lb.op_p3(d3_win, step=1)[:, :, lh : lh + ts, lh : lh + ts]  # [B*K, C, 8, 8]

        # Scatter sparse d3_tiles onto zero canvas for bottom-up P3->P4->P5 context bridge
        d3_zero = torch.zeros(bs, ch, n3, device=h1_p3.device, dtype=d3_tiles.dtype)
        d3_canvas = self._scatter_core_tiles(d3_zero, d3_tiles, top_tiles).view(bs, ch, h3, w3)
        d4 = d4 + lb.bu_p3_to_p4(d3_canvas, step=1)
        d5 = d5 + lb.bu_p4_to_p5(d4, step=1)

        film_params = lb.step_film(1, device=h1_p3.device, dtype=h1_p3.dtype)
        g3, b3, a3 = film_params[0]
        h1_tiles = self._gather_halo_tiles(h1_p3, top_tiles, self.tile_win_loop, halo=self.loop_halo)[
            :, :, lh : lh + ts, lh : lh + ts
        ]
        use_obj_gate = bool(getattr(lb, "use_step_gates", False)) and fb_maps is not None
        obj3_tiles = (
            self._gather_halo_tiles(fb_maps[0][:, 0:1], top_tiles, self.tile_win_loop, halo=self.loop_halo)[
                :, :, lh : lh + ts, lh : lh + ts
            ]
            if use_obj_gate
            else None
        )
        delta3 = (1.0 + g3) * d3_tiles + b3
        gate3 = lb.gates[0](h1_tiles, delta3, step=1, obj_map=obj3_tiles)
        h2_p3_tiles = h1_tiles + a3 * gate3 * delta3  # [B*K, C, 8, 8]
        h2_p3 = self._scatter_core_tiles(h1_p3.view(bs, ch, n3), h2_p3_tiles, top_tiles).view(bs, ch, h3, w3)

        g4, b4, a4 = film_params[1]
        delta4 = (1.0 + g4) * d4 + b4
        obj4 = fb_maps[1][:, 0:1] if use_obj_gate else None
        h2_p4 = h1_p4 + a4 * lb.gates[1](h1_p4, delta4, step=1, obj_map=obj4) * delta4

        g5, b5, a5 = film_params[2]
        delta5 = (1.0 + g5) * d5 + b5
        obj5 = fb_maps[2][:, 0:1] if use_obj_gate else None
        h2_p5 = h1_p5 + a5 * lb.gates[2](h1_p5, delta5, step=1, obj_map=obj5) * delta5
        h2 = [h2_p3, h2_p4, h2_p5]

        # 4. Tile-Sparse P3 Open-Coda: run cv_sem[0], cv_obj[0], cv_box[0] ONLY on [B * K_tiles, C, T+2*ch, T+2*ch]
        ch_h = self.coda_halo
        h2_coda_win = self._gather_halo_tiles(h2_p3, top_tiles, self.tile_win_coda, halo=ch_h)
        emb_p3_t = self.head.cv_sem[0](h2_coda_win)[:, :, ch_h : ch_h + ts, ch_h : ch_h + ts]
        emb_p3_t = F.normalize(emb_p3_t.float(), dim=1).to(dtype=h1_p3.dtype)  # [B*K, D_emb, 8, 8]

        g_p3_t = self.head.cv_obj_feat[0](h2_coda_win)
        o_p3_t = self.head.cv_obj_out[0](g_p3_t)[:, :, ch_h : ch_h + ts, ch_h : ch_h + ts]
        obj_p3_t = torch.sigmoid(o_p3_t.float()).to(dtype=h1_p3.dtype)  # [B*K, 1, 8, 8]

        box_in_p3 = (
            h2_p3 + self.head.alpha_geo[0].to(dtype=h2_p3.dtype) * f0_p3.to(dtype=h2_p3.dtype)
            if self.head.alpha_geo is not None
            else h2_p3
        )
        box_win_p3 = (
            h2_coda_win
            if self.head.alpha_geo is None
            else self._gather_halo_tiles(box_in_p3, top_tiles, self.tile_win_coda, halo=ch_h)
        )
        box_p3_t = self.head.cv_box[0](box_win_p3)[:, :, ch_h : ch_h + ts, ch_h : ch_h + ts]  # [B*K, 4*R, 8, 8]

        # Project & classify ONLY the 25 * 64 = 1600 active P3 tokens (75% skip of text_proj + Nc MatMul!)
        d_emb = emb_p3_t.shape[1]
        emb_p3_tok = emb_p3_t.flatten(2).transpose(1, 2).reshape(bs, kt * t2, d_emb)
        emb_match_t = (
            F.normalize(self.head.text_proj(emb_p3_tok).float(), dim=-1)
            if self.head.text_proj is not None
            else emb_p3_tok.float()
        )
        cal_w = getattr(self.head, "_calibrated_proto_weight", None)
        cal_b = getattr(self.head, "_calibrated_cls_bias", None)
        if cal_w is not None and cal_b is not None:
            cos_p3_tok = torch.matmul(emb_match_t, cal_w.float().t())
            sim_p3_tok = (cos_p3_tok + cal_b.float()).to(dtype=h1_p3.dtype)
            base_sim_p3 = (sim_1[:, :n3, :].float() + cal_b.float()).to(dtype=h1_p3.dtype)
        else:
            w_norm = self.head.get_normalized_prototypes()
            cos_p3_tok = torch.matmul(emb_match_t, w_norm.float().t()) * self.head.tau.float()
            sim_p3_tok = (cos_p3_tok + self.head.cls_bias.float()).to(dtype=h1_p3.dtype)
            base_sim_p3 = (sim_1[:, :n3, :].float() + self.head.cls_bias.float()).to(dtype=h1_p3.dtype)
        cos_p3_tok = cos_p3_tok.to(dtype=h1_p3.dtype)
        nc_out = sim_p3_tok.shape[-1]

        # Scatter updated 25 P3 tiles onto Stage 1 P3 predictions (75 background tiles reuse Stage 1!)
        emb_2_p3 = self._scatter_core_tiles(
            emb_1[:, :n3, :].transpose(1, 2).contiguous(),
            emb_p3_t,
            top_tiles,
        ).transpose(1, 2)
        cos_2_p3 = self._scatter_core_tiles(
            sim_1[:, :n3, :].transpose(1, 2).contiguous(),
            cos_p3_tok.reshape(bs * kt, t2, nc_out).transpose(1, 2).reshape(bs * kt, nc_out, ts, ts),
            top_tiles,
        ).transpose(1, 2)
        sim_2_p3 = self._scatter_core_tiles(
            base_sim_p3.transpose(1, 2).contiguous(),
            sim_p3_tok.reshape(bs * kt, t2, nc_out).transpose(1, 2).reshape(bs * kt, nc_out, ts, ts),
            top_tiles,
        ).transpose(1, 2)
        obj_2_p3 = self._scatter_core_tiles(
            obj_1[:, :n3].unsqueeze(1),
            obj_p3_t,
            top_tiles,
        ).squeeze(1)

        # Decode P3 boxes for active tiles + dense P4/P5
        reg_ch = 4 * self.head.reg_max
        base_box_p3 = torch.zeros(bs, reg_ch, n3, device=h1_p3.device, dtype=box_p3_t.dtype)
        box_dist_p3 = self._scatter_core_tiles(base_box_p3, box_p3_t, top_tiles)

        box_in_p4 = (
            h2_p4 + self.head.alpha_geo[1].to(dtype=h2_p4.dtype) * f0_p4.to(dtype=h2_p4.dtype)
            if self.head.alpha_geo is not None
            else h2_p4
        )
        box_in_p5 = (
            h2_p5 + self.head.alpha_geo[2].to(dtype=h2_p5.dtype) * f0_p5.to(dtype=h2_p5.dtype)
            if self.head.alpha_geo is not None
            else h2_p5
        )
        box_dist_p4 = self.head.cv_box[1](box_in_p4).view(bs, reg_ch, -1)
        box_dist_p5 = self.head.cv_box[2](box_in_p5).view(bs, reg_ch, -1)
        box_dist_all = torch.cat([box_dist_p3, box_dist_p4, box_dist_p5], dim=2)
        dbox = self.head.decode_boxes(box_dist_all, h2)
        if dbox_1_p3 is not None:
            # Optionally preserve Stage 1 decoded boxes on the 75 unrefined background P3 tiles
            dbox_p3_tiles = self._gather_halo_tiles(
                dbox[:, :, :n3].view(bs, 4, h3, w3), top_tiles, self.tile_core_idx, halo=0
            )
            dbox_p3_merged = self._scatter_core_tiles(dbox_1_p3, dbox_p3_tiles, top_tiles)
            dbox = torch.cat([dbox_p3_merged, dbox[:, :, n3:]], dim=2)

        # Dense P4 & P5 Semantic + Objectness (1600 + 400 = 2000 tokens)
        emb_2_p4, sim_2_p4, cos_2_p4, obj_2_p4 = self._forward_scale_sem_obj(h2_p4, scale_idx=1)
        emb_2_p5, sim_2_p5, cos_2_p5, obj_2_p5 = self._forward_scale_sem_obj(h2_p5, scale_idx=2)

        emb_2 = torch.cat([emb_2_p3, emb_2_p4, emb_2_p5], dim=1)
        sim_2 = torch.cat([sim_2_p3, sim_2_p4, sim_2_p5], dim=1)
        cos_2 = torch.cat([cos_2_p3, cos_2_p4, cos_2_p5], dim=1)
        obj_2 = torch.cat([obj_2_p3, obj_2_p4, obj_2_p5], dim=1)

        cls_probs = torch.sigmoid(sim_2).transpose(1, 2)
        preds = torch.cat([dbox, cls_probs], dim=1)

        cal_tau = getattr(self.head, "_calibrated_eff_tau", None)
        unc_tau = cal_tau if cal_tau is not None else self.head.tau
        unc = compute_loop_uncertainty(
            emb_first=emb_1,
            sim_first=sim_1,
            obj_first=obj_1,
            emb_last=emb_2,
            sim_last=cos_2,
            obj_last=obj_2,
            tau=unc_tau,
        )
        return (
            preds,
            dbox,
            emb_2,
            sim_2,
            obj_2,
            unc["U_unk"],
            unc["U_fn"],
            unc["delta_E"],
            unc["drift"],
        )


class LoopDualEngineExporter:
    """Exports YOLO-Master-Loop into dual static ONNX graphs and optional TensorRT FP16 engines."""

    def __init__(self, model: LoopDetectionModel, imgsz: int = 640, opset: int = 17) -> None:
        """Initialize exporter from a ``LoopDetectionModel``."""
        self.model = model.eval()
        self.imgsz = int(imgsz)
        self.opset = int(opset)

    def build_wrappers(self) -> tuple[LoopStage1Wrapper, LoopEarlyExitBoxWrapper, LoopStage2Wrapper]:
        """Build fused static Stage 1, Early-Exit Box, and Stage 2 wrappers."""
        return (
            LoopStage1Wrapper(self.model).eval(),
            LoopEarlyExitBoxWrapper(self.model).eval(),
            LoopStage2Wrapper(self.model).eval(),
        )

    def build_tile_sparse_stage2(
        self,
        tile_size: int = 8,
        k_tiles: int = 25,
        coda_halo: int = 1,
    ) -> LoopTileSparseStage2Wrapper:
        """Build static ``Tile-SparseLoop`` Stage 2 wrapper (Scheme 2, ``[B * K_tiles, C, 10, 10]``)."""
        return LoopTileSparseStage2Wrapper(
            self.model,
            imgsz=self.imgsz,
            tile_size=tile_size,
            k_tiles=k_tiles,
            coda_halo=coda_halo,
        ).eval()

    @torch.no_grad()
    def verify_equivalence(self, device: str | torch.device = "cpu", atol: float = 1e-4) -> dict[str, float]:
        """Verify fused Stage 1 + Stage 2 matches unfused ``LoopDetectionModel(K=2)`` numerically."""
        self.model.to(device).eval()
        self.model.set_loop_steps(2)
        s1, _, s2 = self.build_wrappers()
        s1, s2 = s1.to(device), s2.to(device)

        x = torch.randn(1, 3, self.imgsz, self.imgsz, device=device)
        ref = self.model(x)
        s1_out = s1(x)
        s2_out = s2(*s1_out[:9])

        diffs = {
            "preds_max_diff": float((ref["preds"] - s2_out[0]).abs().max().item()),
            "u_unk_max_diff": float((ref["U_unk"] - s2_out[5]).abs().max().item()),
            "u_fn_max_diff": float((ref["U_fn"] - s2_out[6]).abs().max().item()),
            "risk_max_diff": float((ref["frame_risk_score"] - s1_out[9]).abs().max().item()),
        }
        max_err = max(diffs.values())
        if max_err > atol:
            LOGGER.warning(f"Dual-engine numerical diff {max_err:.2e} exceeded atol={atol:.1e}: {diffs}")
        return diffs

    def export_onnx(self, out_dir: str | Path, device: str | torch.device = "cpu") -> dict[str, Path]:
        """Export ``stage1.onnx``, ``stage1_exit_box.onnx``, and ``stage2.onnx``."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        self.model.to(device).eval()
        s1, s1_box, s2 = self.build_wrappers()
        s1, s1_box, s2 = s1.to(device), s1_box.to(device), s2.to(device)

        x = torch.randn(1, 3, self.imgsz, self.imgsz, device=device)
        with torch.no_grad():
            s1_out = s1(x)

        p_s1 = out_path / "stage1.onnx"
        p_box = out_path / "stage1_exit_box.onnx"
        p_s2 = out_path / "stage2.onnx"
        onnx_kwargs = {"dynamo": False} if TORCH_2_4 else {}

        torch.onnx.export(
            s1,
            (x,),
            str(p_s1),
            opset_version=self.opset,
            input_names=["images"],
            output_names=[
                "f0_p3",
                "f0_p4",
                "f0_p5",
                "h1_p3",
                "h1_p4",
                "h1_p5",
                "emb_1",
                "sim_1",
                "obj_1",
                "frame_risk_score",
            ],
            **onnx_kwargs,
        )
        torch.onnx.export(
            s1_box,
            (s1_out[3], s1_out[4], s1_out[5]),
            str(p_box),
            opset_version=self.opset,
            input_names=["h1_p3", "h1_p4", "h1_p5"],
            output_names=["dbox_1"],
            **onnx_kwargs,
        )
        torch.onnx.export(
            s2,
            s1_out[:9],
            str(p_s2),
            opset_version=self.opset,
            input_names=["f0_p3", "f0_p4", "f0_p5", "h1_p3", "h1_p4", "h1_p5", "emb_1", "sim_1", "obj_1"],
            output_names=["preds", "dbox", "emb_2", "sim_2", "obj_2", "U_unk", "U_fn", "delta_E", "drift"],
            **onnx_kwargs,
        )
        LOGGER.info(f"Exported dual static ONNX graphs to {out_path}")
        return {"stage1": p_s1, "stage1_exit_box": p_box, "stage2": p_s2}

    def export_tile_sparse_onnx(
        self,
        out_dir: str | Path,
        tile_size: int = 8,
        k_tiles: int = 25,
        coda_halo: int = 1,
        device: str | torch.device = "cpu",
    ) -> dict[str, Path]:
        """Export Stage 1 + static ``Tile-SparseLoop`` Stage 2 ONNX graphs (100% static shapes for TensorRT)."""
        paths = self.export_onnx(out_dir=out_dir, device=device)
        out_path = Path(out_dir)
        s1 = LoopStage1Wrapper(self.model).to(device).eval()
        s2_tile = self.build_tile_sparse_stage2(tile_size=tile_size, k_tiles=k_tiles, coda_halo=coda_halo).to(device)

        x = torch.randn(1, 3, self.imgsz, self.imgsz, device=device)
        with torch.no_grad():
            s1_out = s1(x)
            _ = s2_tile(*s1_out[:9])  # Warm offline caches before ONNX trace

        p_tile = out_path / f"stage2_tile_sparse_k{s2_tile.k_tiles}.onnx"
        onnx_kwargs = {"dynamo": False} if TORCH_2_4 else {}
        torch.onnx.export(
            s2_tile,
            s1_out[:9],
            str(p_tile),
            opset_version=self.opset,
            input_names=["f0_p3", "f0_p4", "f0_p5", "h1_p3", "h1_p4", "h1_p5", "emb_1", "sim_1", "obj_1"],
            output_names=["preds", "dbox", "emb_2", "sim_2", "obj_2", "U_unk", "U_fn", "delta_E", "drift"],
            **onnx_kwargs,
        )
        paths["stage2_tile_sparse"] = p_tile
        LOGGER.info(
            f"Exported static Tile-SparseLoop Stage 2 ONNX ({s2_tile.k_tiles}/{s2_tile.n_tiles} tiles): {p_tile}"
        )
        return paths

    def build_trt_fp16(self, onnx_paths: dict[str, Path]) -> dict[str, Path]:
        """Compile exported ONNX graphs into TensorRT FP16 engines via ``trtexec`` if available."""
        trtexec = shutil.which("trtexec")
        if trtexec is None:
            raise RuntimeError("trtexec not found on PATH; run build_trt_fp16 on a TensorRT-enabled GPU host.")
        engines: dict[str, Path] = {}
        for name, onnx_path in onnx_paths.items():
            engine_path = onnx_path.with_suffix(".engine")
            cmd = [trtexec, f"--onnx={onnx_path}", f"--saveEngine={engine_path}", "--fp16"]
            LOGGER.info(f"Building TensorRT FP16 engine ({name}): {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
            engines[name] = engine_path
        return engines
