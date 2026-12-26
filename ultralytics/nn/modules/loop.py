"""Weight-shared single-frame recurrent loop modules for YOLO-Master-Loop.

Implements:
- ``StepPrivateBN`` and ``SharedConvStepPrivateBN``: weight-shared convolutions paired with
  per-step BatchNorm layers so each unrolled TensorRT static-graph engine achieves 100%
  Conv+BN fusion without cross-step running-statistic interference.
- ``StepFiLM``: continuous sinusoidal step encoding with AdaLN-Zero / FiLM modulation
  supporting test-time scaling beyond the training horizon (e.g., K=2 train -> K=3 eval).
- ``SharedLoopBlock``: asymmetric multi-scale recurrent refinement block (P5 MHSA, P4
  Step-Private C3k2, P3 high-frequency DWConv+PWConv) with Prelude anchor injection and
  dense soft-gated residual updates.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.torch_utils import fuse_conv_and_bn

from .conv import autopad


class StepPrivateBN(nn.Module):
    """Per-step BatchNorm2d bank for weight-shared recurrent blocks.

    When extrapolating beyond ``max_steps`` at test time (e.g., K=3 after K=2 training),
    the step index clamps cleanly to the last trained BN slot.
    """

    def __init__(self, num_features: int, max_steps: int = 3, eps: float = 1e-3, momentum: float = 0.03) -> None:
        """Initialize a bank of step-private BatchNorm2d layers."""
        super().__init__()
        self.num_features = num_features
        self.max_steps = max(1, int(max_steps))
        self.bns = nn.ModuleList(
            nn.BatchNorm2d(num_features, eps=eps, momentum=momentum) for _ in range(self.max_steps)
        )

    def get_bn(self, step: int) -> nn.BatchNorm2d:
        """Return the BatchNorm2d module corresponding to ``step`` (or shared slot 0 if ablated)."""
        if getattr(self, "force_shared_bn", False):
            return self.bns[0]
        idx = min(max(int(step), 0), self.max_steps - 1)
        return self.bns[idx]

    def forward(self, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        """Normalize ``x`` using the step-private BatchNorm layer for ``step``."""
        return self.get_bn(step)(x)


class SharedConvStepPrivateBN(nn.Module):
    """Weight-shared Conv2d paired with Step-Private BatchNorm and optional activation.

    During training and multi-step PyTorch inference, all loop steps share a single
    ``nn.Conv2d`` weight while maintaining independent BN statistics per step. For
    TensorRT static-graph export, :meth:`fuse_for_step` clones and fuses ``(conv, bn[t])``
    into a standard single ``nn.Conv2d`` with bias.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p: int | None = None,
        g: int = 1,
        d: int = 1,
        max_steps: int = 3,
        act: bool | nn.Module = True,
    ) -> None:
        """Initialize shared convolution with step-private BatchNorm."""
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = StepPrivateBN(c2, max_steps=max_steps)
        self.act = nn.SiLU() if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        """Apply shared convolution, step-private BN, and activation."""
        return self.act(self.bn(self.conv(x), step=step))

    def fuse_for_step(self, step: int) -> nn.Module:
        """Return a step-specific module with Conv and ``bn[step]`` fused into one Conv2d."""
        conv_copy = copy.deepcopy(self.conv)
        bn_copy = copy.deepcopy(self.bn.get_bn(step))
        fused_conv = fuse_conv_and_bn(conv_copy, bn_copy)
        if isinstance(self.act, nn.Identity):
            return fused_conv
        return nn.Sequential(fused_conv, copy.deepcopy(self.act))


class StepFiLM(nn.Module):
    """Continuous sinusoidal step embedding producing per-scale FiLM/AdaLN-Zero parameters.

    Outputs ``(gamma, beta, alpha)`` of shape ``[1, C, 1, 1]`` for each of the 3 pyramid
    scales. The residual gate ``alpha`` is zero-initialized (AdaLN-Zero) and ``(gamma, beta)``
    are zero-initialized so the loop starts smoothly at identity on epoch 0.
    """

    def __init__(self, channels: int, num_scales: int = 3, embed_dim: int = 64) -> None:
        """Initialize continuous sinusoidal step modulator."""
        super().__init__()
        self.channels = channels
        self.num_scales = num_scales
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, num_scales * channels * 3),
        )
        # Identity-init gamma=0, beta=0; warm-init alpha=0.25 to prevent loop identity collapse.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        with torch.no_grad():
            bias_view = self.mlp[-1].bias.view(num_scales, 3, channels)
            bias_view[:, 2, :].fill_(0.25)

    def _sinusoidal_embedding(self, step: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Compute a continuous sinusoidal embedding for 1-indexed step ``step + 1``."""
        half = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half - 1, 1)
        )
        t_val = torch.tensor(float(step + 1), device=device, dtype=torch.float32)
        angles = t_val * freqs
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=0)
        if self.embed_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.unsqueeze(0).to(dtype=dtype)

    def forward(self, step: int, device: torch.device, dtype: torch.dtype) -> list[tuple[torch.Tensor, ...]]:
        """Return ``[(gamma_s, beta_s, alpha_s), ...]`` for all scales at ``step``."""
        emb = self._sinusoidal_embedding(step, device=device, dtype=dtype)
        raw = self.mlp(emb).view(1, self.num_scales, 3, self.channels, 1, 1)
        return [(raw[:, s, 0], raw[:, s, 1], raw[:, s, 2]) for s in range(self.num_scales)]


class _StepPrivateBottleneck(nn.Module):
    """CSP bottleneck using SharedConvStepPrivateBN (zero cross-step BN sharing)."""

    def __init__(self, c: int, shortcut: bool = True, max_steps: int = 3) -> None:
        """Initialize bottleneck with two 3x3 step-private convolutions."""
        super().__init__()
        self.cv1 = SharedConvStepPrivateBN(c, c, k=3, max_steps=max_steps)
        self.cv2 = SharedConvStepPrivateBN(c, c, k=3, max_steps=max_steps)
        self.add = shortcut

    def forward(self, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        """Apply residual bottleneck at ``step``."""
        out = self.cv2(self.cv1(x, step=step), step=step)
        return x + out if self.add else out


class StepPrivateC3k2(nn.Module):
    """Lightweight C3k2-equivalent block with Step-Private BatchNorm for P4."""

    def __init__(self, c: int, n: int = 1, e: float = 0.5, max_steps: int = 3) -> None:
        """Initialize step-private C3k2 block preserving channel width ``c``."""
        super().__init__()
        self.c_mid = int(c * e)
        self.cv1 = SharedConvStepPrivateBN(c, 2 * self.c_mid, k=1, max_steps=max_steps)
        self.cv2 = SharedConvStepPrivateBN((2 + n) * self.c_mid, c, k=1, max_steps=max_steps)
        self.m = nn.ModuleList(_StepPrivateBottleneck(self.c_mid, shortcut=True, max_steps=max_steps) for _ in range(n))

    def forward(self, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        """Apply CSP split, bottleneck stack, and merge at ``step``."""
        y = list(self.cv1(x, step=step).chunk(2, dim=1))
        for block in self.m:
            y.append(block(y[-1], step=step))
        return self.cv2(torch.cat(y, dim=1), step=step)


class StepPrivateMHSA2d(nn.Module):
    """Lightweight 1-layer MHSA + DW-FFN with Step-Private BN for P5 (20x20 tokens)."""

    def __init__(self, c: int, num_heads: int = 4, attn_ratio: float = 0.5, max_steps: int = 3) -> None:
        """Initialize lightweight 2D MHSA block."""
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = c // num_heads
        self.key_dim = max(16, int(self.head_dim * attn_ratio))
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h_total = c + nh_kd * 2

        self.qkv = SharedConvStepPrivateBN(c, h_total, k=1, max_steps=max_steps, act=False)
        self.pe = SharedConvStepPrivateBN(c, c, k=3, g=c, max_steps=max_steps, act=False)
        self.proj = SharedConvStepPrivateBN(c, c, k=1, max_steps=max_steps, act=False)

        # Lightweight inverted-residual FFN
        self.ffn_pw1 = SharedConvStepPrivateBN(c, c * 2, k=1, max_steps=max_steps, act=True)
        self.ffn_dw = SharedConvStepPrivateBN(c * 2, c * 2, k=3, g=c * 2, max_steps=max_steps, act=True)
        self.ffn_pw2 = SharedConvStepPrivateBN(c * 2, c, k=1, max_steps=max_steps, act=False)

    def forward(self, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        """Compute explicit MHSA + FFN over P5 feature map at ``step``."""
        b, c, h, w = x.shape
        n_tok = h * w
        qkv = self.qkv(x, step=step).view(b, self.num_heads, self.key_dim * 2 + self.head_dim, n_tok)
        q, k, v = qkv.split([self.key_dim, self.key_dim, self.head_dim], dim=2)

        # Explicit matmul attention for deterministic ONNX/TensorRT FP16 export.
        attn = torch.matmul(q.transpose(-2, -1), k) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.matmul(v, attn.transpose(-2, -1)).reshape(b, c, h, w)
        out = out + self.pe(v.reshape(b, c, h, w), step=step)
        x = x + self.proj(out, step=step)
        x = x + self.ffn_pw2(self.ffn_dw(self.ffn_pw1(x, step=step), step=step), step=step)
        return x


class StepPrivateDWBlock(nn.Module):
    """High-frequency edge-preserving DWConv3x3 + PWConv1x1 block for P3 (80x80)."""

    def __init__(self, c: int, max_steps: int = 3) -> None:
        """Initialize P3 depthwise-separable refinement block."""
        super().__init__()
        self.dw = SharedConvStepPrivateBN(c, c, k=3, g=c, max_steps=max_steps, act=True)
        self.pw = SharedConvStepPrivateBN(c, c, k=1, max_steps=max_steps, act=True)

    def forward(self, x: torch.Tensor, step: int = 0) -> torch.Tensor:
        """Apply DWConv3x3 followed by PWConv1x1 at ``step``."""
        return self.pw(self.dw(x, step=step), step=step)


class _DenseSoftGate(nn.Module):
    """Regular dense spatial-channel soft gate (zero sparse-indexing overhead).

    Optionally fuses a lightweight 3x3 depthwise spatial-context residual and per-scale
    step bias (modulated by background mask ``1 - obj_map`` when objectness feedback is
    available) so repeated iterations damp background drift without suppressing small objects.
    """

    def __init__(
        self,
        c: int,
        max_steps: int = 3,
        use_dw_ctx: bool = False,
        step_bias_init: float = 0.0,
    ) -> None:
        """Initialize dense soft gate producing values in ``(0, 1)``."""
        super().__init__()
        self.max_steps = max(1, int(max_steps))
        c_mid = max(c // 4, 32)
        self.reduce = SharedConvStepPrivateBN(c * 2, c_mid, k=1, max_steps=max_steps, act=True)
        if use_dw_ctx:
            self.dw_ctx: nn.Conv2d | None = nn.Conv2d(c_mid, c_mid, 3, padding=1, groups=c_mid, bias=True)
            nn.init.zeros_(self.dw_ctx.weight)
            nn.init.zeros_(self.dw_ctx.bias)
            bias_init = torch.zeros(self.max_steps)
            if self.max_steps > 1:
                bias_init[1:] = float(step_bias_init)
            self.step_bias: nn.Parameter | None = nn.Parameter(bias_init)
        else:
            self.dw_ctx = None
            self.step_bias = None
        self.gate = nn.Conv2d(c_mid, c, kernel_size=1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(
        self,
        h_prev: torch.Tensor,
        delta_h: torch.Tensor,
        step: int = 0,
        obj_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute dense soft gate ``sigmoid(Gate([h_prev, delta_h]) + step_bias * bg_mask)``."""
        x = self.reduce(torch.cat([h_prev, delta_h], dim=1), step=step)
        if self.dw_ctx is not None:
            x = x + self.dw_ctx(x)
        logits = self.gate(x)
        if self.step_bias is not None:
            step_idx = min(max(int(step), 0), self.max_steps - 1)
            bias = self.step_bias[step_idx].to(dtype=logits.dtype)
            if obj_map is not None:
                # Damp primarily background cells (obj -> 0); keep foreground/object refinement open.
                bg_mask = 1.0 - obj_map.to(device=logits.device, dtype=logits.dtype).clamp(0.0, 1.0)
                logits = logits + bias * bg_mask
            else:
                logits = logits + bias
        return torch.sigmoid(logits)


class SharedLoopBlock(nn.Module):
    """Weight-shared multi-scale recurrent refinement block (Prelude -> Shared Loop -> Coda).

    Args:
        channels (int): Unified hidden channel width ``C`` across ``(P3, P4, P5)`` (default 192).
        num_steps (int): Default number of recurrent refinement steps ``K`` (default 2).
        max_steps (int): Number of step-private BN slots to allocate (default 3).
        num_heads (int): Number of attention heads for P5 MHSA (default 4).
        ch (list[int] | tuple[int, ...] | None): Optional input channel widths from ``parse_model``.
    """

    def __init__(
        self,
        channels: int = 192,
        num_steps: int = 2,
        max_steps: int = 3,
        num_heads: int = 4,
        use_feedback: bool = False,
        sem_fb_dim: int = 0,
        sem_fb_rank: int = 64,
        scale_damp: tuple[float, float, float] | None = None,
        use_p5_broadcast: bool = False,
        use_step_gates: bool = False,
        scale_step_bias: tuple[float, float, float] = (-0.6, -0.2, 0.0),
        reuse_sem_topk_idx: bool = False,
        high_step_alpha_init: float | None = None,
        res_clamp: float = 0.0,
        ch: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        """Initialize SharedLoopBlock with asymmetric scale operators and Step-Private BN."""
        super().__init__()
        if isinstance(use_feedback, (list, tuple)):
            ch = use_feedback
            use_feedback = False
            sem_fb_dim = 0
            sem_fb_rank = 64
        elif isinstance(sem_fb_dim, (list, tuple)):
            ch = sem_fb_dim
            sem_fb_dim = 0
            sem_fb_rank = 64
        elif isinstance(sem_fb_rank, (list, tuple)):
            ch = sem_fb_rank
            sem_fb_rank = 64
        self.channels = int(channels)
        self.num_steps = int(num_steps)
        self.max_steps = max(int(max_steps), self.num_steps)
        self.use_feedback = bool(use_feedback)
        self.sem_fb_dim = int(sem_fb_dim)
        self.sem_fb_rank = min(max(8, int(sem_fb_rank)), max(self.sem_fb_dim, 8)) if self.sem_fb_dim > 0 else 0
        self.sem_fb_tangent: bool = True
        self.sem_fb_m_out: float = -0.40
        self.sem_fb_beta: float = 8.0
        # Ultra-v9 optional per-scale damping (applied at step >= 1 so K=1 keeps full P3 sharpness).
        self.scale_damp: tuple[float, float, float] | None = (
            tuple(float(v) for v in scale_damp) if scale_damp is not None else None
        )
        self.use_p5_broadcast: bool = bool(use_p5_broadcast)
        if self.use_p5_broadcast:
            self.p5_ctx_to_p4: nn.Conv2d | None = nn.Conv2d(self.channels, self.channels, 1, bias=True)
            self.p5_ctx_to_p3: nn.Conv2d | None = nn.Conv2d(self.channels, self.channels, 1, bias=True)
            nn.init.zeros_(self.p5_ctx_to_p4.weight)
            nn.init.zeros_(self.p5_ctx_to_p4.bias)
            nn.init.zeros_(self.p5_ctx_to_p3.weight)
            nn.init.zeros_(self.p5_ctx_to_p3.bias)
        else:
            self.p5_ctx_to_p4 = None
            self.p5_ctx_to_p3 = None
        # Fused scale-aware step gate bias & DW spatial context inside _DenseSoftGate (default off).
        self.use_step_gates: bool = bool(use_step_gates)
        self.scale_step_bias: tuple[float, float, float] = tuple(float(v) for v in scale_step_bias)
        self.reuse_sem_topk_idx: bool = bool(reuse_sem_topk_idx)
        # Ultra-v10 optional zero-init residual scale for step >= 2 (guarantees K=4 == K=3 == K=2 at init)
        # and optional FP32 residual accumulation clamp for FP16/TensorRT NaN immunity.
        self.res_clamp: float = float(res_clamp)
        if high_step_alpha_init is not None:
            n_hi = max(1, self.max_steps - 2)
            self.high_step_alpha: nn.Parameter | None = nn.Parameter(
                torch.full((n_hi, 3), float(high_step_alpha_init), dtype=torch.float32)
            )
        else:
            self.high_step_alpha = None

        # Optional 1x1 alignment if Prelude outputs differ from unified channel width C.
        if ch is not None and any(int(ci) != self.channels for ci in ch):
            self.in_proj = nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(int(ci), self.channels, 1, bias=False),
                    nn.BatchNorm2d(self.channels, eps=1e-3, momentum=0.03),
                    nn.SiLU(),
                )
                for ci in ch
            )
        else:
            self.in_proj = None

        # 1. Input Injection: P3 uses learnable scalar residual; P4/P5 use Concat + 1x1 Conv.
        self.w0_p3 = nn.Parameter(torch.tensor(0.5))
        self.inj_p4 = SharedConvStepPrivateBN(self.channels * 2, self.channels, k=1, max_steps=self.max_steps)
        self.inj_p5 = SharedConvStepPrivateBN(self.channels * 2, self.channels, k=1, max_steps=self.max_steps)

        # 2. Asymmetric Cross-Scale Operators (P5 MHSA, P4 C3k2, P3 DWConv+PWConv).
        self.op_p5 = StepPrivateMHSA2d(self.channels, num_heads=num_heads, max_steps=self.max_steps)
        self.op_p4 = StepPrivateC3k2(self.channels, n=1, e=0.5, max_steps=self.max_steps)
        self.op_p3 = StepPrivateDWBlock(self.channels, max_steps=self.max_steps)

        # 3. Lightweight top-down & bottom-up context bridge so P5 global context reaches P4/P3.
        self.td_p5_to_p4 = SharedConvStepPrivateBN(self.channels, self.channels, k=1, max_steps=self.max_steps)
        self.td_p4_to_p3 = SharedConvStepPrivateBN(self.channels, self.channels, k=1, max_steps=self.max_steps)
        self.bu_p3_to_p4 = SharedConvStepPrivateBN(
            self.channels, self.channels, k=3, s=2, g=self.channels, max_steps=self.max_steps
        )
        self.bu_p4_to_p5 = SharedConvStepPrivateBN(
            self.channels, self.channels, k=3, s=2, g=self.channels, max_steps=self.max_steps
        )

        # 4. Step Modulation (FiLM / AdaLN-Zero) and Dense Soft Gates.
        self.step_film = StepFiLM(self.channels, num_scales=3, embed_dim=64)
        self.gates = nn.ModuleList(
            _DenseSoftGate(
                self.channels,
                max_steps=self.max_steps,
                use_dw_ctx=self.use_step_gates,
                step_bias_init=self.scale_step_bias[i] if self.use_step_gates else 0.0,
            )
            for i in range(3)
        )

        # 5. Optional V2 Closed-Loop Predictive-Coding Feedback: injects [sg(O^(t-1)), sg(E^(t-1))]
        #    via zero-initialized 1x1 Conv (<0.01G FLOPs) for smooth warm-start from V1 checkpoints.
        if self.use_feedback:
            self.fb_convs: nn.ModuleList | None = nn.ModuleList(
                nn.Conv2d(2, self.channels, 1, bias=True) for _ in range(3)
            )
            for conv in self.fb_convs:
                nn.init.zeros_(conv.weight)
                nn.init.zeros_(conv.bias)
        else:
            self.fb_convs = None

        # 6. Optional V3-SemFB Low-Rank Algebraically Folded + Manifold-Gated Semantic Residual Feedback:
        #    Factorizes M = A * B (B: D -> r shared linear projection, A_l: (r + 2) -> C zero-init 1x1 readout).
        #    At inference, w_tilde_c = B * w_c in R^r is cached offline (0 GFLOPs) and Top-4 Gather runs in
        #    r=64 dims (8x lower memory traffic, <0.28G FLOPs) with tangent-space orthogonal residual & OOD gate.
        if self.use_feedback and self.sem_fb_dim > 0:
            self.fb_sem_proj: nn.Linear | None = nn.Linear(self.sem_fb_dim, self.sem_fb_rank, bias=False)
            nn.init.orthogonal_(self.fb_sem_proj.weight)
            self.fb_sem_convs: nn.ModuleList | None = nn.ModuleList(
                nn.Sequential(nn.Conv2d(self.sem_fb_rank + 2, self.channels, 1, bias=True)) for _ in range(3)
            )
            for block in self.fb_sem_convs:
                nn.init.zeros_(block[-1].weight)
                nn.init.zeros_(block[-1].bias)
        else:
            self.fb_sem_proj = None
            self.fb_sem_convs = None
        self._sem_fb_cache: dict[str, object] = {}

    def clear_sem_fb_cache(self) -> None:
        """Invalidate offline-folded V3-SemFB prototype and projection caches."""
        self._sem_fb_cache.clear()

    def train(self, mode: bool = True) -> SharedLoopBlock:
        """Toggle train/eval mode and clear offline V3-SemFB inference caches whenever entering train or eval."""
        self.clear_sem_fb_cache()
        return super().train(mode)

    def build_sem_feedback_maps(
        self,
        sem_obj: dict[str, torch.Tensor],
        feats: list[torch.Tensor],
        protos: torch.Tensor,
        tau: torch.Tensor | float = 16.0,
        text_proj: nn.Module | None = None,
        top_k: int = 4,
        prev_top_idx: torch.Tensor | None = None,
        reuse_energy_thresh: float | None = None,
        return_top_idx: bool = False,
    ) -> list[torch.Tensor] | tuple[list[torch.Tensor], torch.Tensor]:
        """Compute low-rank folded, manifold-gated tangent semantic residual maps ``[B, r+2, H_l, W_l]``.

        Algebraic equivalence:
            ``B(alpha_par * V_i - sum_{c in TopK} p_{i,c} w_c) == alpha_par * (B V_i) - sum_{c in TopK} p_{i,c} (B w_c)``
        where ``alpha_par = <V_i, W_hat_i>`` projects ``V_i - W_hat_i`` onto the tangent space ``T_{V_i} S^{D-1}``
        (or ``alpha_par = 1`` when ``self.sem_fb_tangent`` is False). Multiplies by the in-manifold gate
        ``g_i = O_i * sigmoid(beta * (m_out - E_cal_i))`` so background and OOD regions are not pulled toward
        fabricated known prototypes, and appends ``[g_i * (1 - <V_i, W_hat_i>), g_i * ||W_hat_i||_2]``.
        """
        if self.fb_sem_proj is None:
            raise RuntimeError("build_sem_feedback_maps called on SharedLoopBlock without V3-SemFB enabled.")

        cos_logits = sem_obj["cos_logits"].detach().float()  # [B, N, Nc]
        o_prev = sem_obj["obj"].detach().float()  # [B, N]
        nc = max(int(cos_logits.shape[-1]), 1)
        tau_f = torch.as_tensor(tau, device=cos_logits.device, dtype=torch.float32).clamp(1.0, 30.0)

        # 1. Vocabulary-invariant free energy & in-manifold confidence gate g_i in (0, 1)
        e_raw = -torch.logsumexp(cos_logits, dim=-1) / tau_f  # [B, N]
        e_cal = e_raw + math.log(nc / 160.0) / tau_f
        gate = (o_prev * torch.sigmoid(self.sem_fb_beta * (self.sem_fb_m_out - e_cal))).unsqueeze(-1)  # [B, N, 1]

        # 2. Top-K hypothesis distribution & exact inner product <V_i, W_hat_i> from cos_logits / tau
        #    When prev_top_idx is passed explicitly (scoped to a single forward pass, zero cross-image
        #    leakage), reuse cached Top-K for confident cells (e_cal <= reuse_energy_thresh) and refresh
        #    uncertain cells (e.g. P3 small objects / ambiguous boundaries).
        k = min(int(top_k), nc)
        can_reuse = (
            prev_top_idx is not None
            and prev_top_idx.shape == (cos_logits.shape[0], cos_logits.shape[1], k)
            and prev_top_idx.device == cos_logits.device
        )
        if can_reuse:
            assert prev_top_idx is not None
            if reuse_energy_thresh is None:
                top_idx = prev_top_idx
                top_vals = torch.gather(cos_logits, dim=-1, index=top_idx)
            elif torch.onnx.is_in_onnx_export() or torch.jit.is_tracing():
                # Static-graph path for ONNX/TensorRT export (no boolean indexing or data-dependent branch).
                uncertain_mask = (e_cal > float(reuse_energy_thresh)).unsqueeze(-1)  # [B, N, 1]
                fresh_vals, fresh_idx = torch.topk(cos_logits, k=k, dim=-1)
                cached_vals = torch.gather(cos_logits, dim=-1, index=prev_top_idx)
                top_idx = torch.where(uncertain_mask, fresh_idx, prev_top_idx)
                top_vals = torch.where(uncertain_mask, fresh_vals, cached_vals)
            else:
                uncertain = e_cal > float(reuse_energy_thresh)  # [B, N]
                if not bool(uncertain.any()):
                    top_idx = prev_top_idx
                    top_vals = torch.gather(cos_logits, dim=-1, index=top_idx)
                elif bool(uncertain.all()):
                    top_vals, top_idx = torch.topk(cos_logits, k=k, dim=-1)
                else:
                    top_idx = prev_top_idx.clone()
                    top_vals = torch.gather(cos_logits, dim=-1, index=top_idx)
                    u_vals, u_idx = torch.topk(cos_logits[uncertain], k=k, dim=-1)
                    top_idx[uncertain] = u_idx
                    top_vals[uncertain] = u_vals
        else:
            top_vals, top_idx = torch.topk(cos_logits, k=k, dim=-1)  # [B, N, k]
        top_probs = torch.softmax(top_vals, dim=-1)  # [B, N, k]
        dot_vw = (top_probs * (top_vals / tau_f)).sum(dim=-1, keepdim=True)  # [B, N, 1] == <V_i, W_hat_i>

        # 3. Low-rank prototype projection w_tilde = B * w_c in R^r (offline cached in eval -> 0 GFLOPs)
        proj_dtype = self.fb_sem_proj.weight.dtype
        w_det = protos.detach()
        if not self.training:
            p_key = (w_det.data_ptr(), tuple(w_det.shape), w_det._version)
            if self._sem_fb_cache.get("p_key") == p_key:
                w_proj = self._sem_fb_cache["w_proj"]
                w_proj_norms = self._sem_fb_cache["w_proj_norms"]
            else:
                with torch.no_grad():
                    w_proj = self.fb_sem_proj(w_det.to(dtype=proj_dtype)).float()
                    w_proj_norms = w_proj.norm(dim=-1).clamp_min(1e-6)
                self._sem_fb_cache["p_key"] = p_key
                self._sem_fb_cache["w_proj"] = w_proj
                self._sem_fb_cache["w_proj_norms"] = w_proj_norms
        else:
            w_proj = self.fb_sem_proj(w_det.to(dtype=proj_dtype)).float()  # [Nc, r] (grad wrt fb_sem_proj!)
            w_proj_norms = w_proj.detach().norm(dim=-1).clamp_min(1e-6)

        # 4. Low-rank visual projection v_tilde = B * V_i in R^r (folds B @ text_proj in eval when available)
        if (
            not self.training
            and text_proj is not None
            and hasattr(text_proj, "weight")
            and "emb" in sem_obj
            and "emb_proj_norm" in sem_obj
        ):
            tp_w = text_proj.weight.detach()
            tp_key = (tp_w.data_ptr(), tuple(tp_w.shape), tp_w._version, tp_w.dtype)
            if self._sem_fb_cache.get("tp_key") == tp_key:
                bp_w = self._sem_fb_cache["bp_w"]
            else:
                with torch.no_grad(), torch.amp.autocast(device_type=tp_w.device.type, enabled=False):
                    bp_w = torch.matmul(self.fb_sem_proj.weight.detach().float(), tp_w.float())
                self._sem_fb_cache["tp_key"] = tp_key
                self._sem_fb_cache["bp_w"] = bp_w
            with torch.amp.autocast(device_type=tp_w.device.type, enabled=False):
                v_proj = F.linear(sem_obj["emb"].detach().float(), bp_w) / sem_obj[
                    "emb_proj_norm"
                ].detach().float().clamp_min(1e-12)
        else:
            if "emb_match" in sem_obj and sem_obj["emb_match"].shape[-1] == self.sem_fb_dim:
                v_prev = sem_obj["emb_match"].detach()
            else:
                v_raw = sem_obj["emb"].detach()
                if text_proj is not None and v_raw.shape[-1] != self.sem_fb_dim:
                    with torch.no_grad():
                        v_prev = F.normalize(text_proj(v_raw).float(), dim=-1)
                else:
                    v_prev = v_raw
            v_proj = self.fb_sem_proj(v_prev.to(dtype=proj_dtype)).float()  # [B, N, r]

        # 5. Gather in r=64 space ([B, N, 4, 64] -> 8x lower memory bandwidth than 512-D)
        w_sel = w_proj[top_idx]  # [B, N, k, r]
        w_hat_proj = (top_probs.unsqueeze(-1) * w_sel).sum(dim=-2)  # [B, N, r]

        alpha_par = dot_vw if self.sem_fb_tangent else torch.ones_like(dot_vw)
        resid_proj = alpha_par * v_proj - w_hat_proj  # [B, N, r]
        radial_gap = (1.0 - dot_vw).clamp(0.0, 2.0)  # [B, N, 1]

        denom_norm = (top_probs * w_proj_norms[top_idx]).sum(dim=-1, keepdim=True).clamp_min(1e-6)
        cons_norm = (w_hat_proj.detach().norm(dim=-1, keepdim=True) / denom_norm).clamp(0.0, 1.0)  # [B, N, 1]

        packet = torch.cat([gate * resid_proj, gate * radial_gap, gate * cons_norm], dim=-1)  # [B, N, r+2]
        packet = packet.transpose(1, 2).contiguous()  # [B, r+2, N]

        bs, ch_fb, _ = packet.shape
        sem_maps: list[torch.Tensor] = []
        offset = 0
        for f in feats:
            h_l, w_l = f.shape[-2], f.shape[-1]
            n_l = h_l * w_l
            sem_maps.append(packet[:, :, offset : offset + n_l].view(bs, ch_fb, h_l, w_l))
            offset += n_l
        if return_top_idx:
            return sem_maps, top_idx.detach()
        return sem_maps

    def prepare_anchors(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        """Project Prelude features to unified hidden width ``C`` if needed."""
        if self.in_proj is None:
            return list(feats)
        return [proj(f) for proj, f in zip(self.in_proj, feats)]

    def forward_step(
        self,
        h_prev: list[torch.Tensor],
        f0: list[torch.Tensor],
        step: int,
        feedback: list[torch.Tensor] | None = None,
        sem_feedback: list[torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        """Execute a single recurrent refinement step ``step`` (0-indexed).

        Args:
            h_prev (list[torch.Tensor]): Previous hidden pyramid ``[P3, P4, P5]``.
            f0 (list[torch.Tensor]): Read-only Prelude anchor pyramid ``[P3_0, P4_0, P5_0]``.
            step (int): 0-indexed loop iteration.
            feedback (list[torch.Tensor] | None): Optional V2 closed-loop predictive-coding maps
                ``[B, 2, H_l, W_l]`` carrying ``[sg(O^(t-1)), sg(E^(t-1))]`` for each scale.

        Returns:
            (list[torch.Tensor]): Updated hidden pyramid ``[P3_t, P4_t, P5_t]``.
        """
        h3, h4, h5 = h_prev
        if getattr(self, "disable_input_injection", False) and step > 0:
            f3 = torch.zeros_like(h3)
            f4 = torch.zeros_like(h4)
            f5 = torch.zeros_like(h5)
        else:
            f3, f4, f5 = f0

        # 1. Prelude anchor injection (+ optional V2 predictive-coding uncertainty feedback)
        x3 = h3 + self.w0_p3 * f3
        x4 = self.inj_p4(torch.cat([h4, f4], dim=1), step=step)
        x5 = self.inj_p5(torch.cat([h5, f5], dim=1), step=step)
        if self.fb_convs is not None and feedback is not None:
            x3 = x3 + self.fb_convs[0](feedback[0].to(dtype=x3.dtype))
            x4 = x4 + self.fb_convs[1](feedback[1].to(dtype=x4.dtype))
            x5 = x5 + self.fb_convs[2](feedback[2].to(dtype=x5.dtype))
        if self.fb_sem_convs is not None and sem_feedback is not None:
            x3 = x3 + self.fb_sem_convs[0](sem_feedback[0].to(dtype=x3.dtype))
            x4 = x4 + self.fb_sem_convs[1](sem_feedback[1].to(dtype=x4.dtype))
            x5 = x5 + self.fb_sem_convs[2](sem_feedback[2].to(dtype=x5.dtype))

        # 2. Asymmetric scale processing + top-down / bottom-up context bridge
        d5 = self.op_p5(x5, step=step)
        d4_in = x4 + F.interpolate(self.td_p5_to_p4(d5, step=step), size=x4.shape[-2:], mode="nearest")
        p5_ctx: torch.Tensor | None = None
        if self.p5_ctx_to_p4 is not None and self.p5_ctx_to_p3 is not None and step >= 1:
            p5_ctx = d5.mean(dim=(-2, -1), keepdim=True)
            d4_in = d4_in + self.p5_ctx_to_p4(p5_ctx)
        d4 = self.op_p4(d4_in, step=step)
        d3_in = x3 + F.interpolate(self.td_p4_to_p3(d4, step=step), size=x3.shape[-2:], mode="nearest")
        if p5_ctx is not None and self.p5_ctx_to_p3 is not None:
            d3_in = d3_in + self.p5_ctx_to_p3(p5_ctx)
        d3 = self.op_p3(d3_in, step=step)

        # Light bottom-up feedback so P3 edges enrich P4/P5
        d4 = d4 + self.bu_p3_to_p4(d3, step=step)
        d5 = d5 + self.bu_p4_to_p5(d4, step=step)

        # 3. Step-conditioned FiLM modulation + dense soft-gated residual update
        if getattr(self, "disable_film", False):
            zero_s = torch.zeros(1, h3.shape[1], 1, 1, device=h3.device, dtype=h3.dtype)
            one_s = torch.ones(1, h3.shape[1], 1, 1, device=h3.device, dtype=h3.dtype)
            film_params = [(zero_s, zero_s, one_s) for _ in range(3)]
        else:
            film_params = self.step_film(step, device=h3.device, dtype=h3.dtype)
        damp = self.scale_damp if (self.scale_damp is not None and step >= 1) else None
        h_next: list[torch.Tensor] = []
        for idx, (h_s, d_s, (gamma, beta, alpha)) in enumerate(zip((h3, h4, h5), (d3, d4, d5), film_params)):
            delta = (1.0 + gamma) * d_s + beta
            obj_map = (
                feedback[idx][:, 0:1]
                if (self.use_step_gates and feedback is not None and feedback[idx].shape[1] >= 1)
                else None
            )
            gate = self.gates[idx](h_s, delta, step=step, obj_map=obj_map)
            step_scale = float(damp[idx]) if damp is not None else 1.0
            upd = (alpha * step_scale) * gate * delta
            if self.high_step_alpha is not None and int(step) >= 2:
                hi_idx = min(int(step) - 2, int(self.high_step_alpha.shape[0]) - 1)
                upd = upd * self.high_step_alpha[hi_idx, idx].to(dtype=upd.dtype)
            if self.res_clamp > 0.0:
                c_val = float(self.res_clamp)
                upd_safe = torch.nan_to_num(upd.float(), nan=0.0, posinf=c_val, neginf=-c_val).clamp(-c_val, c_val)
                acc = h_s.float() + upd_safe
                if h_s.dtype == torch.float16:
                    acc = acc.clamp(-65000.0, 65000.0)
                h_next.append(acc.to(dtype=h_s.dtype))
            else:
                h_next.append(h_s + upd)
        return h_next

    def forward(
        self,
        feats: list[torch.Tensor],
        num_steps: int | None = None,
    ) -> dict[str, list[torch.Tensor] | list[list[torch.Tensor]]]:
        """Run ``K`` recurrent refinement steps starting from Prelude features ``feats``.

        Args:
            feats (list[torch.Tensor]): Multi-scale Prelude outputs ``[P3_0, P4_0, P5_0]``.
            num_steps (int | None): Optional override for test-time scaling (e.g., K=1, 2, 3).

        Returns:
            (dict): Dictionary with keys ``"f0"`` (anchor pyramid) and ``"steps"``
                (list of K hidden pyramids ``[H_1, ..., H_K]``).
        """
        k_steps = self.num_steps if num_steps is None else int(num_steps)
        f0 = self.prepare_anchors(feats)
        h = f0
        step_outputs: list[list[torch.Tensor]] = []
        for step in range(k_steps):
            h = self.forward_step(h, f0, step=step)
            step_outputs.append(h)
        return {"f0": f0, "steps": step_outputs}


class UnsharedLoopBlock(nn.Module):
    """Iso-FLOPs unshared-weight baseline (B2): independent loop weights for each step ``t=1..K``.

    Maintains the exact same per-step operator topology, anchor injection, and GFLOPs as
    :class:`SharedLoopBlock`, while allocating independent weights per refinement step to
    isolate the regularization and manifold-alignment benefits of weight sharing.
    """

    def __init__(
        self,
        channels: int = 192,
        num_steps: int = 2,
        max_steps: int = 2,
        num_heads: int = 4,
        ch: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        """Initialize ``num_steps`` independent step blocks."""
        super().__init__()
        self.channels = int(channels)
        self.num_steps = max(1, int(num_steps))
        self.max_steps = max(int(max_steps), self.num_steps)

        if ch is not None and any(int(ci) != self.channels for ci in ch):
            self.in_proj = nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(int(ci), self.channels, 1, bias=False),
                    nn.BatchNorm2d(self.channels, eps=1e-3, momentum=0.03),
                    nn.SiLU(),
                )
                for ci in ch
            )
        else:
            self.in_proj = None

        self.step_blocks = nn.ModuleList(
            SharedLoopBlock(channels=self.channels, num_steps=1, max_steps=1, num_heads=num_heads, ch=None)
            for _ in range(self.num_steps)
        )

    def prepare_anchors(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        """Project Prelude features to unified hidden width ``C`` if needed."""
        if self.in_proj is None:
            return list(feats)
        return [proj(f) for proj, f in zip(self.in_proj, feats)]

    def forward(
        self,
        feats: list[torch.Tensor],
        num_steps: int | None = None,
    ) -> dict[str, list[torch.Tensor] | list[list[torch.Tensor]]]:
        """Run ``K`` unshared refinement steps starting from Prelude features ``feats``."""
        k_steps = self.num_steps if num_steps is None else min(int(num_steps), len(self.step_blocks))
        f0 = self.prepare_anchors(feats)
        h = f0
        step_outputs: list[list[torch.Tensor]] = []
        for step in range(k_steps):
            h = self.step_blocks[step].forward_step(h, f0, step=0)
            step_outputs.append(h)
        return {"f0": f0, "steps": step_outputs}


class MobileCLIP2Backbone(nn.Module):
    """Pretrained MobileCLIP2 FastViT (e.g. ``fastvit_mci0``) vision-language Prelude backbone.

    Loads Apple's DataCompDR vision-language pretrained ``MobileCLIP2-S0`` weights losslessly
    into a ``timm`` multi-scale ``features_only`` pyramid returning ``[P3/8, P4/16, P5/32]``
    projected to a unified hidden channel width ``out_channels`` for ``SharedLoopBlock``.

    Args:
        model_name (str): ``timm`` FastViT model name (default ``"fastvit_mci0"``).
        out_channels (int): Unified output channel width ``C`` for ``[P3, P4, P5]``.
        ckpt_path (str): Optional path to Apple ``mobileclip2_s0.pt`` checkpoint.
    """

    PRESET_CKPTS: dict[str, str] = {
        "mobileclip2_s0": "/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S0/mobileclip2_s0.pt",
        "mobileclip_s1": "/comp_robot/home/xu.lin/ckpts/MobileCLIP-S1/mobileclip_s1.pt",
        "mobileclip2_s2": "/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S2/mobileclip2_s2.pt",
        "mobileclip2_s3": "/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S3/mobileclip2_s3.pt",
        "mobileclip2_s4": "/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S4/mobileclip2_s4.pt",
    }

    def __init__(
        self,
        model_name: str = "fastvit_mci0",
        out_channels: int = 256,
        ckpt_path: str = "",
    ) -> None:
        """Initialize MobileCLIP2Backbone with optional lossless pretrained weight loading."""
        super().__init__()
        import os
        from pathlib import Path

        import timm

        self.model_name = str(model_name)
        self.out_channels = int(out_channels)
        use_timm_pretrained = str(ckpt_path) == "timm_in1k"
        self.backbone = timm.create_model(
            self.model_name, pretrained=use_timm_pretrained, features_only=True, out_indices=(1, 2, 3)
        )

        resolved_ckpt = (
            ""
            if use_timm_pretrained
            else (os.environ.get("MOBILECLIP2_CKPT") or self.PRESET_CKPTS.get(str(ckpt_path), str(ckpt_path)))
        )
        self.loaded_tensors = len(self.backbone.state_dict()) if use_timm_pretrained else 0
        if resolved_ckpt and Path(resolved_ckpt).exists():
            from timm.models.fastvit import checkpoint_filter_fn

            ckpt = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)
            sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            vis_sd = {}
            is_timm_trunk = False
            for prefix in ("image_encoder.model.", "module.visual.trunk.", "visual.trunk."):
                matched = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
                if matched:
                    vis_sd = matched
                    is_timm_trunk = "visual.trunk." in prefix
                    break
            if vis_sd:
                if is_timm_trunk:
                    b_sd = vis_sd
                else:
                    base = timm.create_model(self.model_name, pretrained=False)
                    filt = checkpoint_filter_fn(vis_sd, base)
                    base.load_state_dict(filt, strict=False)
                    b_sd = base.state_dict()
                f_sd = self.backbone.state_dict()
                remapped = {}
                for k, v in b_sd.items():
                    fk = k.replace("stem.", "stem_").replace("stages.", "stages_")
                    if fk in f_sd and f_sd[fk].shape == v.shape:
                        remapped[fk] = v
                    elif k in f_sd and f_sd[k].shape == v.shape:
                        remapped[k] = v
                self.backbone.load_state_dict(remapped, strict=False)
                self.loaded_tensors = len(remapped)

        in_chs = list(self.backbone.feature_info.channels())
        self.projs = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(int(ci), self.out_channels, 1, bias=False),
                nn.BatchNorm2d(self.out_channels, eps=1e-3, momentum=0.03),
                nn.SiLU(),
            )
            for ci in in_chs
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract ``[P3/8, P4/16, P5/32]`` features projected to ``out_channels``."""
        feats = self.backbone(x)
        return [proj(f) for proj, f in zip(self.projs, feats)]
