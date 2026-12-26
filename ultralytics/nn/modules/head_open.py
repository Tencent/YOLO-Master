"""Open-Coda decoupled open-set detection head and zero-parameter uncertainty reader.

Implements:
- ``OpenCodaHead``: weight-shared decoupled detection head with:
  1. DFL Box branch (``reg_max=16``): executed on all steps during training and only on
     the final exit step ``t=K`` during inference.
  2. Open-Set Semantic branch: L2-normalized embedding ``V_t`` + dual-mode prototype bank
     (Mode A learnable visual prototypes / Mode B offline frozen CLIP/SigLIP text
     prototypes) with temperature ``tau`` hard-clamped to ``[1.0, 30.0]``.
  3. Agnostic Objectness branch (``O_t``): structurally decoupled from the semantic branch
     so known-class classification gradients do not suppress unknown foreground recall.
- ``compute_loop_uncertainty``: zero-parameter step-wise uncertainty reader computing
  free energy ``E^(t)``, energy drop ``delta_E``, feature drift ``D``, open-set unknown
  score ``U_unk``, and false-negative / active-observation risk score ``U_fn``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.utils.tal import dist2bbox, make_anchors

from .block import DFL
from .conv import Conv, DWConv

TAU_MIN = 1.0
TAU_MAX = 12.0
TAU_MAX_TEXT = 30.0


def compute_free_energy(sim_logits: torch.Tensor, tau: torch.Tensor | float) -> torch.Tensor:
    """Compute known-class free energy ``E = -(1 / tau) * logsumexp(S, dim=-1)`` in FP32.

    Args:
        sim_logits (torch.Tensor): Similarity logits of shape ``[B, N, Nc]``.
        tau (torch.Tensor | float): Clamped temperature in ``[1.0, 30.0]``.

    Returns:
        (torch.Tensor): Free energy tensor of shape ``[B, N]`` in FP32.
    """
    tau_f = torch.as_tensor(tau, device=sim_logits.device, dtype=torch.float32).clamp(TAU_MIN, TAU_MAX_TEXT)
    return -torch.logsumexp(sim_logits.float(), dim=-1) / tau_f


def compute_normalized_entropy(sim_logits: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute normalized semantic entropy ``H_tilde in [0, 1]`` in FP32.

    Args:
        sim_logits (torch.Tensor): Similarity logits of shape ``[B, N, Nc]``.
        eps (float): Numerical epsilon for log stability.

    Returns:
        (torch.Tensor): Normalized entropy of shape ``[B, N]`` in FP32.
    """
    nc = sim_logits.shape[-1]
    if nc <= 1:
        return torch.zeros(sim_logits.shape[:-1], device=sim_logits.device, dtype=torch.float32)
    probs = F.softmax(sim_logits.float(), dim=-1)
    ent = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=-1)
    return (ent / math.log(nc)).clamp(0.0, 1.0)


def compute_loop_uncertainty(
    emb_first: torch.Tensor,
    sim_first: torch.Tensor,
    obj_first: torch.Tensor,
    emb_last: torch.Tensor,
    sim_last: torch.Tensor,
    obj_last: torch.Tensor,
    tau: torch.Tensor | float,
    m_out: float = -0.45,
    beta: float = 8.0,
    gamma: float = 2.0,
    lambda_drift: float = 0.5,
    lambda_ent: float = 0.5,
    m_out_norm: float = -0.15,
) -> dict[str, torch.Tensor]:
    """Zero-parameter step-wise uncertainty reader from ``t=1`` and ``t=K`` outputs.

    Args:
        emb_first (torch.Tensor): Step-1 L2-normalized embeddings ``[B, N, D]``.
        sim_first (torch.Tensor): Step-1 cosine similarity logits ``[B, N, Nc]``.
        obj_first (torch.Tensor): Step-1 agnostic objectness probabilities ``[B, N]``.
        emb_last (torch.Tensor): Step-K L2-normalized embeddings ``[B, N, D]``.
        sim_last (torch.Tensor): Step-K cosine similarity logits ``[B, N, Nc]``.
        obj_last (torch.Tensor): Step-K agnostic objectness probabilities ``[B, N]``.
        tau (torch.Tensor | float): Clamped temperature in ``[1.0, 30.0]``.
        m_out (float): Out-of-distribution energy threshold for raw energy ``E_K``.
        beta (float): Sigmoid slope on final energy.
        gamma (float): Exponential damping rate on positive energy drop ``delta_E > 0``.
        lambda_drift (float): Weight on step-wise feature drift in ``U_fn``.
        lambda_ent (float): Weight on normalized semantic entropy in ``U_fn``.
        m_out_norm (float): Universal OOD threshold for vocabulary/temperature-invariant
            normalized free energy ``E_K_norm = E_K + log(Nc) / tau`` (0 at cos=0).

    Returns:
        (dict[str, torch.Tensor]): Dictionary containing ``E_1``, ``E_K``, ``E_1_norm``,
            ``E_K_norm``, ``delta_E``, ``drift``, ``entropy_K``, ``S_unk``, ``S_unk_norm``,
            ``S_fn``, ``U_unk``, ``U_unk_norm``, ``U_fn``, and ``frame_risk_score``.
    """
    tau_f = torch.as_tensor(tau, device=sim_last.device, dtype=torch.float32).clamp(TAU_MIN, TAU_MAX_TEXT)
    e1 = compute_free_energy(sim_first, tau_f)
    ek = compute_free_energy(sim_last, tau_f)
    nc_offset = math.log(max(sim_last.shape[-1], 1)) / tau_f
    e1_norm = e1 + nc_offset
    ek_norm = ek + nc_offset
    delta_e = e1 - ek  # > 0 means contraction toward known manifold (occluded known); invariant to nc_offset

    cos_sim = (emb_last.float() * emb_first.float()).sum(dim=-1).clamp(-1.0, 1.0)
    drift = 1.0 - cos_sim  # in [0, 2]
    ent_k = compute_normalized_entropy(sim_last)
    ent_1 = compute_normalized_entropy(sim_first)

    ok = obj_last.float().clamp(1e-6, 1.0)
    o1 = obj_first.float().clamp(1e-6, 1.0)

    # Pure semantic-dynamic OOD & FN scores (debiased from Known-favoring O_K gap)
    damp = torch.exp(-gamma * F.relu(delta_e))
    s_unk = torch.sigmoid(beta * (ek - m_out)) * damp
    s_unk_norm = torch.sigmoid(beta * (ek_norm - m_out_norm)) * damp
    s_fn = lambda_drift * drift + lambda_ent * ent_k

    # Gentle background gating O_K^0.25 preserves energy+delta_E dominance over O_K bias
    ok_gate = ok.pow(0.25)
    u_unk = ok_gate * s_unk
    u_unk_norm = ok_gate * s_unk_norm
    u_fn = ok_gate * s_fn

    # Frame-level early-exit scalar computed purely from t=1 outputs (top-k mean)
    risk_1 = o1 * ent_1
    k_top = min(32, risk_1.shape[-1])
    frame_risk_score = torch.topk(risk_1, k=k_top, dim=-1).values.mean(dim=-1)

    return {
        "E_1": e1,
        "E_K": ek,
        "E_1_norm": e1_norm,
        "E_K_norm": ek_norm,
        "delta_E": delta_e,
        "drift": drift,
        "entropy_K": ent_k,
        "S_unk": s_unk,
        "S_unk_norm": s_unk_norm,
        "S_fn": s_fn,
        "U_unk": u_unk,
        "U_unk_norm": u_unk_norm,
        "U_fn": u_fn,
        "frame_risk_score": frame_risk_score,
    }


class OpenCodaHead(nn.Module):
    """Weight-shared decoupled open-set detection head for YOLO-Master-Loop.

    Args:
        nc (int): Number of known classes (default 80).
        embed_dim (int): Semantic embedding dimension ``D`` (default 128).
        reg_max (int): DFL bin count (default 16).
        mode (str): Prototype mode, ``"visual"`` (Mode A) or ``"text"`` (Mode B).
        ch (tuple[int, ...] | list[int]): Input channel widths per pyramid scale.
    """

    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(
        self,
        nc: int = 80,
        embed_dim: int = 128,
        reg_max: int = 16,
        mode: str = "visual",
        text_dim: int = 0,
        use_reprta: bool = False,
        use_box_shortcut: bool = False,
        ch: tuple[int, ...] | list[int] = (192, 192, 192),
    ) -> None:
        """Initialize OpenCodaHead with structurally decoupled Box, Obj, and Sem branches."""
        super().__init__()
        if mode not in {"visual", "text"}:
            raise ValueError(f"OpenCodaHead mode must be 'visual' or 'text', got {mode!r}")

        if isinstance(text_dim, (list, tuple)):
            ch = text_dim
            text_dim = 0
            use_reprta = False
            use_box_shortcut = False
        elif isinstance(use_reprta, (list, tuple)):
            ch = use_reprta
            use_reprta = False
            use_box_shortcut = False
        elif isinstance(use_box_shortcut, (list, tuple)):
            ch = use_box_shortcut
            use_box_shortcut = False
        self.nc = int(nc)
        self.embed_dim = int(embed_dim)
        self.text_dim = int(text_dim) if int(text_dim) > 0 else self.embed_dim
        self.use_reprta = bool(use_reprta)
        self.use_box_shortcut = bool(use_box_shortcut)
        self.reg_max = int(reg_max)
        self.mode = mode
        self.nl = len(ch)
        self.no = self.nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)

        c_box = max(64, ch[0] // 2)
        c_sem = max(96, min(ch[0], self.embed_dim))
        c_obj = max(64, ch[0] // 2)

        # 1. Box branch (DFL): shared across steps in training, final step only in eval.
        self.cv_box = nn.ModuleList(
            nn.Sequential(
                Conv(x, c_box, 3),
                Conv(c_box, c_box, 3),
                nn.Conv2d(c_box, 4 * self.reg_max, 1),
            )
            for x in ch
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()
        # Optional zero-init Anchor-Shortcut readout gate: H_box = H^(K) + alpha_geo * F_0 (100% weight-compatible)
        if self.use_box_shortcut:
            self.alpha_geo: nn.ParameterList | None = nn.ParameterList(
                nn.Parameter(torch.zeros(1, int(x), 1, 1)) for x in ch
            )
        else:
            self.alpha_geo = None

        # 2. Agnostic Objectness branch: physically decoupled from cv_sem to avoid known-class bias.
        self.cv_obj_feat = nn.ModuleList(
            nn.Sequential(
                DWConv(x, x, 3),
                Conv(x, c_obj, 1),
            )
            for x in ch
        )
        self.cv_obj_out = nn.ModuleList(nn.Conv2d(c_obj, 1, 1) for _ in ch)

        # 3. Open-Set Semantic branch: produces L2-normalized embedding V_t in S^{D-1}.
        self.cv_sem = nn.ModuleList(
            nn.Sequential(
                DWConv(x, x, 3),
                Conv(x, c_sem, 1),
                DWConv(c_sem, c_sem, 3),
                nn.Conv2d(c_sem, self.embed_dim, 1),
            )
            for x in ch
        )
        # Optional lightweight visual-to-text projection (e.g., 128 -> 512 for CLIP/SigLIP Mode B, +65K params)
        self.text_proj = (
            nn.Linear(self.embed_dim, self.text_dim, bias=False) if self.text_dim != self.embed_dim else None
        )
        # Optional zero-inference-cost RepRTA residual text adapter (folded into prototypes at deployment)
        if self.mode == "text" and self.use_reprta:
            self.text_adapter: nn.Module | None = nn.Sequential(
                nn.Linear(self.text_dim, self.text_dim, bias=False),
                nn.LayerNorm(self.text_dim),
                nn.SiLU(),
                nn.Linear(self.text_dim, self.text_dim, bias=False),
            )
            nn.init.zeros_(self.text_adapter[-1].weight)
            self.text_adapter_scale = nn.Parameter(torch.tensor(0.1))
        else:
            self.text_adapter = None
            self.text_adapter_scale = None

        # 4. Dual-mode prototype bank + clamped temperature tau in [1.0, 12.0].
        init_proto = F.normalize(torch.randn(self.nc, self.text_dim), dim=-1)
        if self.mode == "visual":
            self.prototypes = nn.Parameter(init_proto)
        else:
            self.register_buffer("prototypes", init_proto)

        # Initialize tau ~= 8.0 (clamped to [1.0, 12.0]) and RetinaNet/YOLO prior BCE bias ~= -4.6
        # so background/unknown sits at cos ~= 0.0 while known classes push cos -> +0.75..0.90.
        self.logit_scale = nn.Parameter(torch.tensor(math.log(8.0)))
        self.cls_bias = nn.Parameter(torch.tensor(math.log(0.01 / 0.99)))

    @property
    def tau(self) -> torch.Tensor:
        """Return temperature ``tau`` strictly clamped to ``[1.0, 12.0]`` (Mode A) or ``[1.0, 30.0]`` (Mode B)."""
        t_max = TAU_MAX_TEXT if self.mode == "text" else TAU_MAX
        return self.logit_scale.exp().clamp(TAU_MIN, t_max)

    def set_active_classes(self, active_ids: torch.Tensor | None) -> None:
        """Restrict training forward pass to a dynamic subset of class indices ``[M]``."""
        self._active_class_ids = active_ids

    def get_normalized_prototypes(self) -> torch.Tensor:
        """Return L2-normalized known-class prototypes ``[M, D]`` (with optional RepRTA residual adaptation)."""
        protos = self.prototypes
        active_ids = getattr(self, "_active_class_ids", None)
        if active_ids is not None:
            protos = protos[active_ids.to(device=protos.device, dtype=torch.long)]
        w = F.normalize(protos.float(), dim=-1)
        if self.text_adapter is not None and self.text_adapter_scale is not None:
            delta = self.text_adapter(w)
            w = F.normalize(w + self.text_adapter_scale.float() * delta, dim=-1)
        return w.to(dtype=self.prototypes.dtype)

    @torch.no_grad()
    def fuse_text_adapter(self) -> None:
        """Fold RepRTA text adapter into ``self.prototypes`` for zero-overhead inference deployment."""
        if self.text_adapter is None:
            return
        fused = self.get_normalized_prototypes().detach()
        if isinstance(self.prototypes, nn.Parameter):
            self.prototypes = nn.Parameter(fused, requires_grad=False)
        else:
            self.register_buffer("prototypes", fused)
        self.text_adapter = None
        self.text_adapter_scale = None

    @torch.no_grad()
    def set_text_prototypes(self, text_embeddings: torch.Tensor) -> None:
        """Load offline CLIP/SigLIP text prototypes (Mode B zero-shot class swapping).

        Args:
            text_embeddings (torch.Tensor): Text embeddings of shape ``[Nc, text_dim]``.
        """
        if text_embeddings.ndim != 2 or text_embeddings.shape[1] != self.text_dim:
            raise ValueError(
                f"Expected text_embeddings of shape [Nc, {self.text_dim}], got {tuple(text_embeddings.shape)}"
            )
        normed = F.normalize(text_embeddings.detach().float(), dim=-1).to(
            device=self.prototypes.device, dtype=self.prototypes.dtype
        )
        self.nc = normed.shape[0]
        self.no = self.nc + self.reg_max * 4
        if isinstance(self.prototypes, nn.Parameter):
            self.prototypes = nn.Parameter(normed, requires_grad=False)
        else:
            self.register_buffer("prototypes", normed)
        self.mode = "text"
        self.clear_calibrated_prototypes()

    @torch.no_grad()
    def set_calibrated_prototypes(
        self,
        scaled_prototypes: torch.Tensor,
        cls_bias: torch.Tensor | float,
        eff_tau: float | None = None,
    ) -> None:
        """Install pre-scaled Visual or folded Hybrid prototypes ``W_eff`` and bias ``b_eff`` (0 extra FLOPs).

        Evaluates ``sim = <V_i, W_eff[c]> + b_eff[c]`` directly, folding per-modality temperatures
        ``(tau_text, tau_vis)`` and biases ``(b_text, b_vis)`` offline into a single matrix multiply.
        """
        if scaled_prototypes.ndim != 2 or scaled_prototypes.shape[1] != self.text_dim:
            raise ValueError(
                f"Expected scaled_prototypes of shape [Nc, {self.text_dim}], got {tuple(scaled_prototypes.shape)}"
            )
        dev = self.prototypes.device
        w_eff = scaled_prototypes.detach().float().to(device=dev)
        b_eff = torch.as_tensor(cls_bias, dtype=torch.float32, device=dev)
        self._calibrated_proto_weight: torch.Tensor | None = w_eff
        self._calibrated_cls_bias: torch.Tensor | None = b_eff
        self._calibrated_eff_tau: float | None = float(eff_tau) if eff_tau is not None else None
        self.nc = int(w_eff.shape[0])
        self.no = self.nc + self.reg_max * 4

    def clear_calibrated_prototypes(self) -> None:
        """Clear folded calibrated visual/hybrid prototype overrides and revert to standard ``tau * <V, W> + b``."""
        self._calibrated_proto_weight = None
        self._calibrated_cls_bias = None
        self._calibrated_eff_tau = None

    def bias_init(self) -> None:
        """Initialize objectness and box biases for stable early convergence."""
        for conv_box, conv_obj, s in zip(self.cv_box, self.cv_obj_out, self.stride):
            conv_box[-1].bias.data[:] = 1.0
            # Prior foreground probability ~0.01 -> logit ~= -4.6
            conv_obj.bias.data[:] = math.log(0.01 / 0.99)

    def forward_sem_obj(self, feats: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run ONLY Semantic and Agnostic Objectness branches on a feature pyramid.

        Args:
            feats (list[torch.Tensor]): Multi-scale features ``[P3, P4, P5]``.

        Returns:
            (dict[str, torch.Tensor]): ``emb`` ``[B, N, D]``, ``emb_match`` ``[B, N, text_dim]``,
                ``sim`` ``[B, N, Nc]``, ``obj_logits`` ``[B, N]``, ``obj`` ``[B, N]``, ``geo_feat`` ``[B, N, C_obj]``.
        """
        bs = feats[0].shape[0]
        tau = self.tau

        embs, obj_logits_list, geo_feats = [], [], []
        for i in range(self.nl):
            emb_i = self.cv_sem[i](feats[i])  # [B, D, H, W]
            emb_i = F.normalize(emb_i.float(), dim=1).to(dtype=emb_i.dtype)
            embs.append(emb_i.flatten(2).transpose(1, 2))  # [B, HW, D]

            g_i = self.cv_obj_feat[i](feats[i])  # [B, C_obj, H, W]
            o_i = self.cv_obj_out[i](g_i)  # [B, 1, H, W]
            geo_feats.append(g_i.flatten(2).transpose(1, 2))
            obj_logits_list.append(o_i.flatten(2).squeeze(1))  # [B, HW]

        emb = torch.cat(embs, dim=1)  # [B, N, D]
        geo_feat = torch.cat(geo_feats, dim=1)  # [B, N, C_obj]
        obj_logits = torch.cat(obj_logits_list, dim=1)  # [B, N]
        if self.text_proj is not None:
            proj_raw = self.text_proj(emb).float()
            emb_proj_norm = proj_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            emb_match = proj_raw / emb_proj_norm
        else:
            emb_match = emb.float()
            emb_proj_norm = torch.ones(*emb.shape[:-1], 1, device=emb.device, dtype=torch.float32)

        cal_w = getattr(self, "_calibrated_proto_weight", None)
        cal_b = getattr(self, "_calibrated_cls_bias", None)
        if cal_w is not None and cal_b is not None and not self.training:
            cos_logits = torch.matmul(emb_match, cal_w.float().t())
            sim = (cos_logits + cal_b.float()).to(dtype=emb.dtype)
        else:
            w_norm = self.get_normalized_prototypes()
            cos_logits = torch.matmul(emb_match, w_norm.float().t()) * tau.float()
            sim = (cos_logits + self.cls_bias.float()).to(dtype=emb.dtype)
        cos_logits = cos_logits.to(dtype=emb.dtype)
        obj = torch.sigmoid(obj_logits.float()).to(dtype=emb.dtype)

        return {
            "emb": emb,
            "emb_match": emb_match.to(dtype=emb.dtype),
            "emb_proj_norm": emb_proj_norm.to(dtype=emb.dtype),
            "sim": sim,
            "cos_logits": cos_logits,
            "obj_logits": obj_logits,
            "obj": obj,
            "geo_feat": geo_feat,
            "batch_size": bs,
        }

    def forward_box(
        self,
        feats: list[torch.Tensor],
        f0: list[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run ONLY the DFL Box branch on a feature pyramid (with optional zero-init Anchor-Shortcut)."""
        bs = feats[0].shape[0]
        if self.alpha_geo is not None and f0 is not None:
            box_in = [
                f + a.to(dtype=f.dtype) * f_anc.to(dtype=f.dtype) for f, a, f_anc in zip(feats, self.alpha_geo, f0)
            ]
        else:
            box_in = feats
        box_dist = torch.cat([self.cv_box[i](box_in[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=2)
        return {"box_dist": box_dist}

    def decode_boxes(self, box_dist: torch.Tensor, feats: list[torch.Tensor]) -> torch.Tensor:
        """Decode DFL box distribution ``[B, 4*reg_max, N]`` into ``xywh`` boxes in input pixels (always FP32)."""
        shape = feats[0].shape
        if self.dynamic or self.shape != shape or self.anchors.device != box_dist.device:
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(feats, self.stride, 0.5))
            self.shape = shape
        # Always decode in FP32 to avoid bf16 2-4 px grid quantization at 640-800px pixel coordinates.
        with torch.amp.autocast(device_type=box_dist.device.type, enabled=False):
            box_dist_fp32 = box_dist.float()
            anchors_fp32 = self.anchors.to(device=box_dist.device, dtype=torch.float32).unsqueeze(0)
            strides_fp32 = self.strides.to(device=box_dist.device, dtype=torch.float32)
            # Ensure DFL projection matches FP32 input even if the model weights were cast to fp16/bf16.
            dfl_out = (
                self.dfl(box_dist_fp32)
                if self.dfl.conv.weight.dtype == torch.float32
                else torch.nn.functional.conv2d(
                    box_dist_fp32.view(box_dist_fp32.shape[0], 4, self.reg_max, -1).transpose(2, 1).softmax(1),
                    self.dfl.conv.weight.float(),
                ).view(box_dist_fp32.shape[0], 4, -1)
            )
            dbox = dist2bbox(dfl_out, anchors_fp32, xywh=True, dim=1) * strides_fp32
        return dbox  # [B, 4, N], float32

    def forward(self, loop_out: dict[str, list] | list[torch.Tensor]) -> dict[str, object]:
        """Process outputs from ``SharedLoopBlock`` (or a single pyramid list).

        Training returns all per-step predictions for deep supervision, monotonic loss,
        and loop-geometric objectness consistency.
        Evaluation runs ``Sem/Obj`` on ``t=1`` and ``t=K``, ``Box`` only on ``t=K``, and
        attaches zero-parameter uncertainty scores (``U_unk``, ``U_fn``, ``frame_risk_score``).
        """
        if isinstance(loop_out, dict) and "steps" in loop_out:
            step_pyramids: list[list[torch.Tensor]] = loop_out["steps"]
            f0 = loop_out.get("f0")
            precomputed_sem_obj: list[dict[str, torch.Tensor] | None] | None = loop_out.get("precomputed_sem_obj")
        else:
            step_pyramids = [loop_out]
            f0 = loop_out
            precomputed_sem_obj = None

        k_steps = len(step_pyramids)
        last_feats = step_pyramids[-1]

        if self.training:
            steps_pred = []
            for t_idx, feats in enumerate(step_pyramids):
                sem_obj = (
                    precomputed_sem_obj[t_idx]
                    if (
                        precomputed_sem_obj is not None
                        and t_idx < len(precomputed_sem_obj)
                        and precomputed_sem_obj[t_idx] is not None
                    )
                    else self.forward_sem_obj(feats)
                )
                box = self.forward_box(feats, f0=f0)
                steps_pred.append(
                    {
                        "feats": feats,
                        "box_dist": box["box_dist"],
                        "emb": sem_obj["emb"],
                        "emb_match": sem_obj["emb_match"],
                        "sim": sem_obj["sim"],
                        "cos_logits": sem_obj["cos_logits"],
                        "obj_logits": sem_obj["obj_logits"],
                        "obj": sem_obj["obj"],
                        "geo_feat": sem_obj["geo_feat"],
                    }
                )
            return {
                "feats": last_feats,
                "f0": f0,
                "steps": steps_pred,
                "tau": self.tau,
                "prototypes": self.get_normalized_prototypes(),
                "mode": self.mode,
            }

        # Evaluation mode: Sem/Obj on t=1 and t=K; Box ONLY on final exit step t=K.
        first_sem_obj = (
            precomputed_sem_obj[0]
            if (precomputed_sem_obj is not None and len(precomputed_sem_obj) > 0 and precomputed_sem_obj[0] is not None)
            else self.forward_sem_obj(step_pyramids[0])
        )
        if k_steps == 1:
            last_sem_obj = first_sem_obj
        elif (
            precomputed_sem_obj is not None
            and len(precomputed_sem_obj) >= k_steps
            and precomputed_sem_obj[-1] is not None
        ):
            last_sem_obj = precomputed_sem_obj[-1]
        else:
            last_sem_obj = self.forward_sem_obj(last_feats)
        last_box = self.forward_box(last_feats, f0=f0)
        dbox = self.decode_boxes(last_box["box_dist"], last_feats)  # [B, 4, N]

        cls_probs = torch.sigmoid(last_sem_obj["sim"]).transpose(1, 2)  # [B, Nc, N]
        preds = torch.cat([dbox, cls_probs], dim=1)  # [B, 4 + Nc, N] standard Ultralytics layout

        eff_tau = getattr(self, "_calibrated_eff_tau", None)
        unc_tau = eff_tau if eff_tau is not None else self.tau
        unc = compute_loop_uncertainty(
            emb_first=first_sem_obj["emb"],
            sim_first=first_sem_obj["cos_logits"],
            obj_first=first_sem_obj["obj"],
            emb_last=last_sem_obj["emb"],
            sim_last=last_sem_obj["cos_logits"],
            obj_last=last_sem_obj["obj"],
            tau=unc_tau,
        )

        return {
            "preds": preds,
            "dbox": dbox,
            "feats": last_feats,
            "first_feats": step_pyramids[0],
            "f0": f0,
            "emb_first": first_sem_obj["emb"],
            "emb_last": last_sem_obj["emb"],
            "emb_match_first": first_sem_obj["emb_match"],
            "emb_match_last": last_sem_obj["emb_match"],
            "sim_first": first_sem_obj["sim"],
            "sim_last": last_sem_obj["sim"],
            "cos_logits_first": first_sem_obj["cos_logits"],
            "cos_logits_last": last_sem_obj["cos_logits"],
            "obj_first": first_sem_obj["obj"],
            "obj_last": last_sem_obj["obj"],
            "tau": self.tau,
            **unc,
        }
