"""Multi-objective open-set recurrent training loss for YOLO-Master-Loop.

Implements ``OpenLoopLoss``:
1. Increasing-weight Deep Supervision (``L_det^(t)``): CIoU+DFL box loss, known-class
   cosine-logit BCE/VFL, and decoupled Agnostic Objectness loss with IoU-guided soft
   positive targets and configurable unknown-safe negative weighting:
   - ``"loop_geo"`` (default): DFL edge sharpness + cross-step box IoU consistency
     continuous soft negative weighting (zero VOC-20 semantic bias, zero fixed Top-M).
   - ``"ema_soft"``: PROB-style online EMA diagonal Gaussian foreground likelihood
     continuous soft negative weighting.
   - ``"bce"``: standard hard-negative BCE baseline for ablation.
2. Anti-collapse Monotonic Refinement Loss (``L_mono``, ``t >= 2``) using stop-gradient
   and a unified final-step positive anchor mask to avoid cross-step TAL misalignment.
3. Open-Set Anti-Collapse & Step-Wise Anti-Assimilation Loss (``L_open``) with 20%
   epoch warmup gating.
4. Prototype Hypersphere Uniformity Loss (``L_proto``, Mode A visual prototypes only).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.nn.modules.head_open import compute_free_energy
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import TaskAlignedAssigner, dist2bbox, make_anchors


class OpenLoopLoss(nn.Module):
    """Joint multi-objective training criterion for YOLO-Master-Loop.

    Args:
        model (nn.Module): De-paralleled ``LoopDetectionModel`` instance.
        obj_neg_mode (str): Unknown-safe negative supervision mode for Agnostic Obj:
            ``"loop_geo"`` (default), ``"ema_soft"``, or ``"bce"``.
        lambda_mono (float): Weight for monotonic refinement loss ``L_mono``.
        lambda_open (float): Weight for open-set anti-collapse / anti-assimilation ``L_open``.
        lambda_proto (float): Weight for prototype hypersphere uniformity ``L_proto``.
        warmup_ratio (float): Fraction of total epochs before enabling ``L_open`` (default 0.20).
        theta_obj (float): Objectness threshold for pseudo-unknown mining (default 0.60).
        m_in (float): Known-class upper free-energy margin.
        m_out (float): Pseudo-unknown lower free-energy margin.
        eta (float): Step-wise anti-assimilation penalty weight on ``max(0, E^(1) - E^(K))``.
        m_proto (float): Cosine margin for prototype hypersphere uniformity.
        delta_cls (float): Margin for monotonic classification loss improvement.
        delta_box (float): Margin for monotonic box loss improvement.
        neg_gamma (float): Focusing exponent for continuous soft negative weight ``(1 - c)^gamma``.
        alpha_bg (float): Scaling factor for background objectness loss.
        dfl_bg_reg (float): Tiny uniform-entropy regularizer on confident background DFL logits
            in ``"loop_geo"`` mode to prevent spurious early background DFL spikes.
        tal_topk (int): Top-k candidates for ``TaskAlignedAssigner``.
    """

    def __init__(
        self,
        model: nn.Module,
        obj_neg_mode: str = "loop_geo",
        lambda_mono: float = 1.0,
        lambda_open: float = 0.25,
        lambda_proto: float = 0.1,
        warmup_ratio: float = 0.20,
        theta_obj: float = 0.65,
        m_in: float = -0.75,
        m_out: float = -0.40,
        eta: float = 1.5,
        eta_contract: float = 0.3,
        delta_e_contract: float = 0.05,
        m_proto: float = 0.1,
        delta_cls: float = 0.01,
        delta_box: float = 0.01,
        neg_gamma: float = 2.0,
        alpha_bg: float = 3.5,
        dfl_bg_reg: float = 0.01,
        max_pseudo_unk_per_img: int = 10,
        tal_topk: int = 10,
    ) -> None:
        """Initialize OpenLoopLoss with model strides, assigner, and open-set hyperparameters."""
        super().__init__()
        if obj_neg_mode not in {"loop_geo", "ema_soft", "bce"}:
            raise ValueError(f"obj_neg_mode must be 'loop_geo', 'ema_soft', or 'bce', got {obj_neg_mode!r}")

        device = next(model.parameters()).device
        m = model.model[-1]  # OpenCodaHead
        h = getattr(model, "args", None)

        self.device = device
        self.hyp = h
        self.stride = m.stride
        self.nc = m.nc
        self.reg_max = m.reg_max
        self.use_dfl = m.reg_max > 1
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

        self.obj_neg_mode = obj_neg_mode
        self.lambda_mono = float(lambda_mono)
        self.lambda_open = float(lambda_open)
        self.lambda_proto = float(lambda_proto)
        self.warmup_ratio = float(warmup_ratio)
        self.theta_obj = float(theta_obj)
        self.m_in = float(m_in)
        self.m_out = float(m_out)
        self.eta = float(eta)
        self.eta_contract = float(eta_contract)
        self.delta_e_contract = float(delta_e_contract)
        self.m_proto = float(m_proto)
        self.delta_cls = float(delta_cls)
        self.delta_box = float(delta_box)
        self.neg_gamma = float(neg_gamma)
        self.alpha_bg = float(alpha_bg)
        self.dfl_bg_reg = float(dfl_bg_reg)
        self.max_pseudo_unk_per_img = int(max_pseudo_unk_per_img)
        self.stal_small_boost: float = 0.0
        self.lambda_distill: float = 0.0
        self.use_progloss: bool = False
        # Ultra-v9 DEQ contraction regularization & Cascade step-wise weights (both default off).
        self.lambda_deq: float = 0.0
        self.deq_rho: float = 0.70
        self.deq_eps: float = 1e-4
        self.cascade_power: float = 0.0
        self.distill_temp: float = 2.0
        self.distill_mode: str = "logit_kl"  # "logit_kl" (dynamics-safe Top-M KL) or "low_drift_cos"
        self.cls_neg_exempt: bool = False  # Stage-1 slow-thinking classification negative-gradient exemption
        self.pseudo_pos_enabled: bool = False  # Stage-2 final-20%-epoch dynamic-quantile pseudo-positive promotion
        self.pseudo_pos_start_ratio: float = 0.80
        self.max_pseudo_pos_per_img: int = 3
        self.sem_neg_ignore_thr: float = 0.0  # Ignore negative cls BCE when cos(proto_pos, proto_neg) > thr (e.g. 0.82)
        self.ontology_dag_mask: Any = None  # Optional HierarchicalOntologyMask for DAG ancestor/descendant masking
        self.use_soft_label_weights: bool = False  # Optional OpenGround-v3 6-column soft pseudo-label weighting
        # Optional NMS-Free One-to-One dual assignment (t=K topk=1 suppression, default off).
        self.use_nms_free: bool = False
        self.lambda_o2o: float = 0.0
        self.o2o_assigner = TaskAlignedAssigner(
            topk=1,
            num_classes=self.nc,
            alpha=0.5,
            beta=6.0,
            stride=self.stride.tolist(),
        )
        self.unk_max_cos_thr: float = 0.0  # Semantic safety gate for L_open unknown mining (e.g. 0.25 in Mode B+A)
        self.hard_neg_focal_gamma: float = 0.0  # Optional asymmetric focal exponent on negative cls targets (e.g. 0.5)

        self.epoch_progress: float = 0.0  # Updated by trainer callback via set_epoch_progress
        self.ema_momentum: float = 0.99
        c_geo = int(m.cv_obj_out[0].in_channels) if hasattr(m, "cv_obj_out") else 96
        self.register_buffer("ema_mu", torch.zeros(c_geo, device=device))
        self.register_buffer("ema_var", torch.ones(c_geo, device=device))
        self.register_buffer("ema_cls_conf", torch.full((max(int(self.nc), 1),), 0.60, device=device))
        self.ema_initialized: bool = False

        self.assigner = TaskAlignedAssigner(
            topk=tal_topk,
            num_classes=self.nc,
            alpha=0.5,
            beta=6.0,
            stride=self.stride.tolist(),
        )
        self.bbox_loss = BboxLoss(m.reg_max).to(device)
        self.proj = torch.arange(m.reg_max, dtype=torch.float32, device=device)
        self.last_diagnostics: dict[str, float] = {}

    def set_epoch_progress(self, epoch: int, epochs: int) -> None:
        """Update normalized training progress ``epoch / max(epochs, 1)`` for warmup gating."""
        self.epoch_progress = float(epoch) / float(max(int(epochs), 1))

    def _preprocess_targets(self, targets: torch.Tensor, batch_size: int, scale_tensor: torch.Tensor) -> torch.Tensor:
        """Convert flat target tensor ``[M, 6]`` to padded ``[B, max_gt, 5]`` in xyxy pixel coords."""
        nl, ne = targets.shape
        if nl == 0:
            return torch.zeros(batch_size, 0, ne - 1, device=self.device)
        batch_idx = targets[:, 0].long()
        _, counts = batch_idx.unique(return_counts=True)
        out = torch.zeros(batch_size, int(counts.max().item()), ne - 1, device=self.device)
        offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=self.device)
        offsets.scatter_add_(0, batch_idx + 1, torch.ones_like(batch_idx))
        offsets = offsets.cumsum(0)
        within_idx = torch.arange(nl, device=self.device) - offsets[batch_idx]
        out[batch_idx, within_idx] = targets[:, 1:]
        out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def _decode_boxes(self, anchor_points: torch.Tensor, pred_dist: torch.Tensor) -> torch.Tensor:
        """Decode ``[B, N, 4*reg_max]`` DFL logits into ``[B, N, 4]`` xyxy boxes in grid units."""
        if self.use_dfl:
            b, a, c = pred_dist.shape
            pred_dist = (
                pred_dist.view(b, a, 4, c // 4)
                .softmax(3)
                .matmul(self.proj.to(device=pred_dist.device, dtype=pred_dist.dtype))
            )
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def _compute_max_gt_iou(
        self,
        pred_bboxes_px: torch.Tensor,
        gt_bboxes: torch.Tensor,
        mask_gt: torch.Tensor,
    ) -> torch.Tensor:
        """Compute maximum IoU between each predicted box ``[B, N, 4]`` and all valid GT boxes."""
        bs, n_anc, _ = pred_bboxes_px.shape
        if gt_bboxes.shape[1] == 0:
            return torch.zeros(bs, n_anc, device=pred_bboxes_px.device, dtype=torch.float32)

        # Pairwise IoU [B, N, M] computed cleanly in FP32 without grad.
        p = pred_bboxes_px.detach().float().unsqueeze(2)  # [B, N, 1, 4]
        g = gt_bboxes.detach().float().unsqueeze(1)  # [B, 1, M, 4]
        inter_x1 = torch.maximum(p[..., 0], g[..., 0])
        inter_y1 = torch.maximum(p[..., 1], g[..., 1])
        inter_x2 = torch.minimum(p[..., 2], g[..., 2])
        inter_y2 = torch.minimum(p[..., 3], g[..., 3])
        inter = (inter_x2 - inter_x1).clamp_min(0.0) * (inter_y2 - inter_y1).clamp_min(0.0)
        area_p = (p[..., 2] - p[..., 0]).clamp_min(0.0) * (p[..., 3] - p[..., 1]).clamp_min(0.0)
        area_g = (g[..., 2] - g[..., 0]).clamp_min(0.0) * (g[..., 3] - g[..., 1]).clamp_min(0.0)
        union = (area_p + area_g - inter).clamp_min(1e-7)
        iou = (inter / union) * mask_gt.squeeze(-1).unsqueeze(1).float()
        return iou.max(dim=-1).values  # [B, N]

    def _compute_dfl_edge_sharpness(self, pred_dist: torch.Tensor) -> torch.Tensor:
        """Compute class-agnostic DFL boundary sharpness ``c_edge in [0, 1]`` from ``[B, N, 4*R]``."""
        if not self.use_dfl:
            return torch.zeros(pred_dist.shape[:2], device=pred_dist.device, dtype=torch.float32)
        b, n, _ = pred_dist.shape
        probs = F.softmax(pred_dist.detach().float().view(b, n, 4, self.reg_max), dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(1e-7))).sum(dim=-1)  # [B, N, 4]
        norm_ent = ent.mean(dim=-1) / math.log(self.reg_max)
        return (1.0 - norm_ent).clamp(0.0, 1.0)

    @torch.no_grad()
    def _update_and_score_ema(self, geo_feat: torch.Tensor, fg_mask: torch.Tensor) -> torch.Tensor:
        """Update online diagonal Gaussian ``(mu_fg, var_fg)`` and return likelihood ``s_fg in [0, 1]``."""
        feat_f = geo_feat.detach().float()
        c_dim = feat_f.shape[-1]
        if fg_mask.any():
            pos_feat = feat_f[fg_mask]  # [N_pos, C]
            batch_mu = pos_feat.mean(dim=0)
            batch_var = pos_feat.var(dim=0, unbiased=False).clamp_min(1e-4)
            if not self.ema_initialized or self.ema_mu.numel() != c_dim:
                self.ema_mu = batch_mu.clone()
                self.ema_var = batch_var.clone()
                self.ema_initialized = True
            else:
                m = self.ema_momentum
                self.ema_mu.mul_(m).add_(batch_mu, alpha=1.0 - m)
                self.ema_var.mul_(m).add_(batch_var, alpha=1.0 - m)

        if not self.ema_initialized or self.ema_mu.numel() != c_dim:
            return torch.zeros(feat_f.shape[:2], device=feat_f.device, dtype=torch.float32)

        diff_sq = (feat_f - self.ema_mu.view(1, 1, c_dim)).pow(2)
        mahal = (diff_sq / (self.ema_var.view(1, 1, c_dim) + 1e-4)).mean(dim=-1)
        return torch.exp(-0.5 * mahal).clamp(0.0, 1.0)

    def _compute_agnostic_obj_loss(
        self,
        obj_logits: torch.Tensor,
        obj_probs: torch.Tensor,
        pred_dist: torch.Tensor,
        pred_bboxes_px: torch.Tensor,
        pred_bboxes_first_px: torch.Tensor,
        target_bboxes_px: torch.Tensor,
        fg_mask: torch.Tensor,
        max_gt_iou: torch.Tensor,
        geo_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute decoupled Agnostic Objectness loss with configurable unknown-safe negatives.

        Returns:
            (tuple): ``(loss_obj, geo_prior_score, dfl_bg_reg_loss)``.
        """
        num_pos = max(float(fg_mask.sum().item()), 1.0)

        # 1. Positive anchors: IoU-guided soft target q_i = sg(IoU(pred_box, assigned_gt))
        if fg_mask.any():
            pos_iou = (
                bbox_iou(pred_bboxes_px[fg_mask].detach().float(), target_bboxes_px[fg_mask].detach().float(), xywh=False)
                .squeeze(-1)
                .clamp(0.0, 1.0)
            )
            loss_pos = self.bce(obj_logits[fg_mask].float(), pos_iou).sum() / num_pos
        else:
            loss_pos = obj_logits.sum() * 0.0

        # 2. Negative anchors: unknown-safe continuous soft weighting
        far_bg_mask = (~fg_mask) & (max_gt_iou < 0.1)  # Excludes Known-halo [0.1, pos)
        c_geo = torch.zeros_like(max_gt_iou)
        dfl_reg = obj_logits.sum() * 0.0

        if self.obj_neg_mode == "bce":
            neg_mask = ~fg_mask
            if neg_mask.any():
                neg_bce = self.bce(obj_logits[neg_mask].float(), torch.zeros_like(obj_logits[neg_mask].float()))
                loss_neg = self.alpha_bg * (obj_probs[neg_mask].detach().float().pow(2) * neg_bce).sum() / num_pos
            else:
                loss_neg = obj_logits.sum() * 0.0
        elif self.obj_neg_mode == "ema_soft":
            s_fg = self._update_and_score_ema(geo_feat, fg_mask)
            c_geo = s_fg
            ramp = min(self.epoch_progress / 0.10, 1.0) if self.epoch_progress > 0.0 else 0.5
            soft_w = (1.0 - ramp * s_fg).clamp(0.0, 1.0).pow(self.neg_gamma)
            if far_bg_mask.any():
                neg_bce = self.bce(obj_logits[far_bg_mask].float(), torch.zeros_like(obj_logits[far_bg_mask].float()))
                focal = obj_probs[far_bg_mask].detach().float()
                loss_neg = self.alpha_bg * (soft_w[far_bg_mask] * focal * neg_bce).sum() / num_pos
            else:
                loss_neg = obj_logits.sum() * 0.0
        else:  # "loop_geo" (default)
            c_edge = self._compute_dfl_edge_sharpness(pred_dist)
            c_stab = (
                bbox_iou(pred_bboxes_first_px.detach().float(), pred_bboxes_px.detach().float(), xywh=False)
                .squeeze(-1)
                .clamp(0.0, 1.0)
            )
            c_geo = torch.sqrt((c_edge * c_stab).clamp_min(1e-8))
            soft_w = (1.0 - c_geo).clamp(0.0, 1.0).pow(self.neg_gamma)

            if far_bg_mask.any():
                neg_bce = self.bce(obj_logits[far_bg_mask].float(), torch.zeros_like(obj_logits[far_bg_mask].float()))
                focal = obj_probs[far_bg_mask].detach().float()
                loss_neg = self.alpha_bg * (soft_w[far_bg_mask] * focal * neg_bce).sum() / num_pos
            else:
                loss_neg = obj_logits.sum() * 0.0

            # Tiny uniform-entropy regularizer on confident low-obj background DFL logits
            # to prevent spurious background DFL spikes in early training.
            if self.use_dfl and self.dfl_bg_reg > 0.0:
                conf_bg = far_bg_mask & (obj_probs.detach() < 0.1)
                if conf_bg.any():
                    bg_logits = pred_dist[conf_bg].float().view(-1, 4, self.reg_max)
                    log_p = F.log_softmax(bg_logits, dim=-1)
                    # KL(Uniform || p) up to constant = -mean(log_p)
                    dfl_reg = self.dfl_bg_reg * (-log_p.mean() - math.log(self.reg_max)).clamp_min(0.0)

        return loss_pos + loss_neg, c_geo, dfl_reg

    def _compute_prototype_uniformity_loss(self, prototypes: torch.Tensor, mode: str) -> torch.Tensor:
        """Compute hypersphere uniformity loss ``L_proto`` for Mode A learnable prototypes."""
        if mode != "visual" or prototypes.shape[0] <= 1:
            return prototypes.sum() * 0.0
        w = F.normalize(prototypes.float(), dim=-1)
        sim = torch.matmul(w, w.t())
        nc = sim.shape[0]
        eye_mask = ~torch.eye(nc, dtype=torch.bool, device=sim.device)
        off_diag = sim[eye_mask]
        return F.relu(off_diag - self.m_proto).pow(2).mean()

    def set_ontology_dag(self, dag_json_path: str, total_classes: int | None = None, cos_ignore_thr: float | None = None) -> None:
        """Attach a ``HierarchicalOntologyMask`` loaded from a DAG JSON file (for OpenGround-v3)."""
        import json

        from ultralytics.utils.hierarchical_ontology import HierarchicalOntologyMask

        with open(dag_json_path, "r", encoding="utf-8") as f:
            blob = json.load(f)
        nc_dag = int(total_classes if total_classes is not None else blob.get("total_nc", self.nc))
        raw_parents = blob.get("parents", {})
        parents = {int(k): [int(p) for p in v] for k, v in raw_parents.items()}
        if cos_ignore_thr is not None:
            self.sem_neg_ignore_thr = float(cos_ignore_thr)
        self.ontology_dag_mask = HierarchicalOntologyMask(
            num_classes=nc_dag,
            parents=parents,
            max_ancestor_hops=3,
            max_descendant_hops=2,
        )

    @torch.no_grad()
    def _build_sem_conflict_matrix(self, prototypes: torch.Tensor) -> torch.Tensor | None:
        """Build ``[M, M]`` float mask of near-synonym pairs (cos > thr) unioned with optional DAG ancestry."""
        thr = float(self.sem_neg_ignore_thr)
        has_cos = 0.0 < thr < 1.0 and prototypes.ndim == 2 and prototypes.shape[0] > 1
        has_dag = self.ontology_dag_mask is not None and prototypes.ndim == 2 and prototypes.shape[0] > 1
        if not has_cos and not has_dag:
            return None
        if has_dag and self.ontology_dag_mask.num_classes == int(prototypes.shape[0]):
            conflict = self.ontology_dag_mask.build_conflict_matrix(
                device=prototypes.device,
                prototypes=prototypes if has_cos else None,
                sem_neg_ignore_thr=thr if has_cos else 0.0,
            )
            conflict.fill_diagonal_(False)
            return conflict if bool(conflict.any().item()) else None
        w = F.normalize(prototypes.detach().float(), dim=-1)
        conflict = torch.matmul(w, w.t()) > thr
        conflict.fill_diagonal_(False)
        if not bool(conflict.any().item()):
            return None
        return conflict.to(dtype=torch.float32)

    @torch.no_grad()
    def _compute_sem_neg_keep_mask(
        self,
        eff_targets: torch.Tensor,
        sem_conflict: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, int]:
        """Return `[B, N, M]` binary keep mask zeroing negative BCE on classes with cos > thr to an anchor's positive class."""
        if sem_conflict is None:
            return None, 0
        pos_cls_mask = eff_targets > 0.0
        pos_anchor = pos_cls_mask.any(dim=-1)  # [B, N]
        if not bool(pos_anchor.any().item()):
            return None, 0
        pos_f = pos_cls_mask[pos_anchor].to(dtype=sem_conflict.dtype)  # [P, M]
        ignore_p = (torch.matmul(pos_f, sem_conflict) > 0.0) & (~pos_cls_mask[pos_anchor])
        ignored = int(ignore_p.sum().item())
        if ignored == 0:
            return None, 0
        keep = torch.ones_like(eff_targets, dtype=torch.float32)
        keep[pos_anchor] = (~ignore_p).to(dtype=torch.float32)
        return keep, ignored

    def forward(self, preds: dict[str, Any], batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute total training loss and detached 6-component log vector.

        Args:
            preds (dict): Training output dictionary from ``OpenCodaHead``.
            batch (dict): Ultralytics batch dict containing ``batch_idx``, ``cls``, ``bboxes``.

        Returns:
            (tuple[torch.Tensor, torch.Tensor]): ``(total_loss * batch_size, loss_items)``
                where ``loss_items`` has shape ``[6]`` for ``(box, cls, obj, mono, open, proto)``.
        """
        steps_pred: list[dict[str, torch.Tensor]] = preds["steps"]
        k_steps = len(steps_pred)
        tau = preds["tau"]
        prototypes = preds["prototypes"]
        mode = preds.get("mode", "visual")

        last_feats = steps_pred[-1]["feats"]
        bs = last_feats[0].shape[0]
        dtype = last_feats[0].dtype
        device = last_feats[0].device
        self.device = device

        anchor_points, stride_tensor = make_anchors(last_feats, self.stride.to(device), 0.5)
        imgsz = torch.tensor(last_feats[0].shape[2:], device=device, dtype=dtype) * self.stride[0].to(device)
        scale_tensor = imgsz[[1, 0, 1, 0]]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1).to(device)
        targets = self._preprocess_targets(targets, bs, scale_tensor=scale_tensor)
        gt_labels, gt_bboxes = targets.split((1, 4), 2)  # [B, M, 1], [B, M, 4]
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        # Optional OpenGround-v3 per-GT soft confidence weights [B, M] aligned with gt_labels / gt_bboxes.
        gt_soft_w: torch.Tensor | None = None
        if self.use_soft_label_weights and "soft_weights" in batch and batch["soft_weights"] is not None:
            raw_sw = batch["soft_weights"].to(device=device, dtype=torch.float32).view(-1)
            raw_bi = batch["batch_idx"].to(device=device, dtype=torch.long).view(-1)
            max_m = int(gt_labels.shape[1])
            if max_m > 0 and raw_sw.numel() == raw_bi.numel():
                gt_soft_w = torch.ones((bs, max_m), device=device, dtype=torch.float32)
                for b_i in range(bs):
                    sw_i = raw_sw[raw_bi == b_i][:max_m]
                    if sw_i.numel() > 0:
                        gt_soft_w[b_i, : sw_i.numel()] = sw_i.clamp(0.0, 1.0)

        # Dynamic Batch Vocabulary remapping (when OpenCodaHead.set_active_classes() is active)
        active_ids = batch.get("active_class_ids", None)
        if active_ids is not None:
            active_ids = active_ids.to(device=device, dtype=torch.long)
            self.assigner.num_classes = int(active_ids.numel())
            self.o2o_assigner.num_classes = int(active_ids.numel())
            if gt_labels.numel() > 0:
                local_cls = torch.searchsorted(active_ids, gt_labels.long().clamp_min(0))
                local_cls = local_cls.clamp(0, max(int(active_ids.numel()) - 1, 0)).to(gt_labels.dtype)
                gt_labels = torch.where(mask_gt.bool(), local_cls, torch.zeros_like(gt_labels))
        else:
            self.assigner.num_classes = self.nc
            self.o2o_assigner.num_classes = self.nc

        # Increasing Deep Supervision / Cascade weights: w1=0.20, w2=0.80 for K=2 (prevents step-1 shortcut collapse)
        if self.cascade_power > 0.0 and k_steps >= 2:
            raw_w = [float(t + 1) ** float(self.cascade_power) for t in range(k_steps)]
            denom = sum(raw_w)
            step_weights = [w / denom for w in raw_w]
        elif k_steps == 2:
            step_weights = [0.20, 0.80]
        else:
            denom = float(k_steps * (k_steps + 1) // 2)
            step_weights = [(t + 1) / denom for t in range(k_steps)]

        # Pre-decode boxes for every step so step-1 boxes are available for loop_geo consistency.
        decoded_grid = []
        decoded_px = []
        pred_dists = []
        for s_pred in steps_pred:
            pd = s_pred["box_dist"].permute(0, 2, 1).contiguous()  # [B, N, 4*R]
            pb_grid = self._decode_boxes(anchor_points, pd)  # [B, N, 4]
            pred_dists.append(pd)
            decoded_grid.append(pb_grid)
            decoded_px.append(pb_grid * stride_tensor)

        # Compute final-step TAL assignment first to serve as the unified mask for L_mono & L_open.
        last_sim = steps_pred[-1]["sim"]  # [B, N, Nc]
        _, target_bboxes_last, target_scores_last, fg_mask_last, target_gt_idx_last = self.assigner(
            last_sim.detach().sigmoid(),
            decoded_px[-1].detach().type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        box_gain = getattr(self.hyp, "box", 7.5) if self.hyp is not None else 7.5
        cls_gain = getattr(self.hyp, "cls", 0.5) if self.hyp is not None else 0.5
        dfl_gain = getattr(self.hyp, "dfl", 1.5) if self.hyp is not None else 1.5
        if self.use_progloss:
            # Progressive Loss Balancing (YOLOE-26 style): emphasize semantic alignment early, sharpen box/DFL late
            prog = max(0.0, min(1.0, float(self.epoch_progress)))
            box_gain *= 0.85 + 0.40 * prog
            dfl_gain *= 0.85 + 0.40 * prog
            cls_gain *= 1.15 - 0.30 * prog

        total_box = torch.zeros(1, device=device, dtype=torch.float32)
        total_cls = torch.zeros(1, device=device, dtype=torch.float32)
        total_obj = torch.zeros(1, device=device, dtype=torch.float32)

        per_step_cls_elem: list[torch.Tensor] = []
        per_step_box_elem: list[torch.Tensor] = []
        last_max_gt_iou = self._compute_max_gt_iou(decoded_px[-1], gt_bboxes, mask_gt)
        last_c_geo = None

        e_first = compute_free_energy(steps_pred[0].get("cos_logits", steps_pred[0]["sim"]), tau)
        e_last = compute_free_energy(steps_pred[-1].get("cos_logits", steps_pred[-1]["sim"]), tau)

        # Slow-thinking missing-label protection (Scheme 3): Stage-1 Cls Negative Exemption & Stage-2 Pseudo-Positives
        cls_neg_weight: torch.Tensor | None = None
        pseudo_pos_mask = torch.zeros_like(fg_mask_last)
        pseudo_pos_targets: torch.Tensor | None = None
        cls_exempt_count = 0
        pseudo_pos_count = 0

        if self.cls_neg_exempt or (self.pseudo_pos_enabled and self.epoch_progress >= self.pseudo_pos_start_ratio):
            with torch.no_grad():
                ema_k3 = batch.get("ema_k3")
                if isinstance(ema_k3, dict) and "obj" in ema_k3:
                    slow_obj = ema_k3["obj"].to(device=device, dtype=torch.float32)
                    slow_box_iou = ema_k3["box_iou_1_k"].to(device=device, dtype=torch.float32)
                    slow_drift = ema_k3["drift"].to(device=device, dtype=torch.float32)
                    slow_de = ema_k3["delta_E"].to(device=device, dtype=torch.float32)
                    ema_sim = ema_k3.get("sim")
                    slow_sim = (
                        ema_sim.to(device=device, dtype=torch.float32)
                        if (ema_sim is not None and ema_sim.shape == last_sim.shape)
                        else last_sim.detach().float()
                    )
                else:
                    slow_obj = steps_pred[-1]["obj"].detach().float()
                    slow_box_iou = (
                        bbox_iou(decoded_px[0].detach().float(), decoded_px[-1].detach().float(), xywh=False)
                        .squeeze(-1)
                        .clamp(0.0, 1.0)
                        if k_steps >= 2
                        else self._compute_dfl_edge_sharpness(pred_dists[-1])
                    )
                    cos_1_k = (
                        (steps_pred[-1]["emb"].detach().float() * steps_pred[0]["emb"].detach().float())
                        .sum(dim=-1)
                        .clamp(-1.0, 1.0)
                    )
                    slow_drift = 1.0 - cos_1_k
                    slow_de = (e_first.detach() - e_last.detach()) if k_steps >= 2 else torch.zeros_like(slow_obj)
                    slow_sim = last_sim.detach().float()

                unmatched_far = (~fg_mask_last) & (last_max_gt_iou < 0.1)

                # Stage 1 (Zero FP Risk): exempt confident low-drift unmatched objects from negative BCE suppression
                if self.cls_neg_exempt:
                    c_edge_last = self._compute_dfl_edge_sharpness(pred_dists[-1])
                    s_geo_slow = torch.sqrt((c_edge_last * slow_box_iou).clamp_min(1e-8))
                    exempt_cand = unmatched_far & (slow_obj > 0.35) & (slow_drift < 0.35)
                    cls_exempt_count = int(exempt_cand.sum().item())
                    s_exempt = torch.where(
                        exempt_cand, (slow_obj * s_geo_slow).clamp(0.0, 0.98), torch.zeros_like(slow_obj)
                    )
                    cls_neg_weight = (1.0 - s_exempt).pow(self.neg_gamma).unsqueeze(-1)  # [B, N, 1]

                # Stage 2 (Final 20% Epochs): dynamic per-class quantile high-confidence pseudo-positive promotion
                if self.pseudo_pos_enabled and self.epoch_progress >= self.pseudo_pos_start_ratio:
                    nc_act = slow_sim.shape[-1]
                    req_nc = (
                        max(self.nc, int(active_ids.max().item()) + 1)
                        if (active_ids is not None and active_ids.numel() > 0)
                        else max(self.nc, nc_act)
                    )
                    if self.ema_cls_conf.numel() < req_nc:
                        new_buf = torch.full((req_nc,), 0.60, device=device, dtype=torch.float32)
                        new_buf[: self.ema_cls_conf.numel()] = self.ema_cls_conf
                        self.ema_cls_conf = new_buf

                    slow_probs = torch.sigmoid(slow_sim)  # [B, N, Nc_act]
                    if fg_mask_last.any():
                        pos_cls_local = target_scores_last[fg_mask_last].argmax(dim=-1)
                        pos_probs = slow_probs[fg_mask_last].gather(1, pos_cls_local.unsqueeze(-1)).squeeze(-1)
                        pos_cls_global = active_ids[pos_cls_local] if active_ids is not None else pos_cls_local
                        for cid_g in pos_cls_global.unique():
                            c_mask = pos_cls_global == cid_g
                            c_med = float(torch.quantile(pos_probs[c_mask], 0.50).item())
                            updated = 0.98 * float(self.ema_cls_conf[cid_g].item()) + 0.02 * c_med
                            self.ema_cls_conf[cid_g] = min(max(updated, 0.45), 0.88)

                    cls_thresh = (
                        self.ema_cls_conf[active_ids] if active_ids is not None else self.ema_cls_conf[:nc_act]
                    )  # [Nc_act]
                    top_p, top_c = slow_probs.max(dim=-1)  # [B, N]
                    dyn_thr = cls_thresh[top_c]
                    energy_ok = (slow_de > 0.0) if k_steps >= 2 else (e_last.detach() < self.m_out)
                    promo_cand = (
                        unmatched_far & (slow_obj > 0.60) & (slow_box_iou > 0.85) & energy_ok & (top_p >= dyn_thr)
                    )
                    if promo_cand.any() and self.max_pseudo_pos_per_img > 0:
                        rank_score = torch.where(promo_cand, top_p * slow_obj, torch.full_like(top_p, -1.0))
                        k_p = min(self.max_pseudo_pos_per_img, rank_score.shape[1])
                        p_vals, p_idx = torch.topk(rank_score, k=k_p, dim=1)
                        valid_top = p_vals > 0.0
                        cap_p = torch.zeros_like(promo_cand)
                        cap_p.scatter_(1, p_idx, valid_top)
                        pseudo_pos_mask = promo_cand & cap_p
                        pseudo_pos_count = int(pseudo_pos_mask.sum().item())
                        if pseudo_pos_count > 0:
                            pseudo_pos_targets = torch.zeros_like(target_scores_last)
                            soft_val = (0.5 * top_p[pseudo_pos_mask]).to(dtype=pseudo_pos_targets.dtype)
                            pseudo_pos_targets[pseudo_pos_mask, top_c[pseudo_pos_mask]] = soft_val

        # Semantic-Aware Negative Masking: shield near-synonym classes (cos > sem_neg_ignore_thr) from negative BCE
        sem_conflict = self._build_sem_conflict_matrix(prototypes)
        sem_neg_ignored_count = 0
        sem_keep_last_fg: torch.Tensor | None = None
        if sem_conflict is not None and fg_mask_last.any():
            with torch.no_grad():
                last_pos_fg = target_scores_last[fg_mask_last] > 0.0
                ignore_last_fg = (torch.matmul(last_pos_fg.to(dtype=sem_conflict.dtype), sem_conflict) > 0.0) & (
                    ~last_pos_fg
                )
                if bool(ignore_last_fg.any().item()):
                    sem_keep_last_fg = (~ignore_last_fg).to(dtype=torch.float32)

        for t, s_pred in enumerate(steps_pred):
            wt = step_weights[t]
            sim_t = s_pred["sim"]
            obj_logits_t = s_pred["obj_logits"]
            obj_t = s_pred["obj"]
            geo_feat_t = s_pred["geo_feat"]
            pd_t = pred_dists[t]
            pb_grid_t = decoded_grid[t]
            pb_px_t = decoded_px[t]

            if t == k_steps - 1:
                target_bboxes_t = target_bboxes_last
                target_scores_t = target_scores_last
                fg_mask_t = fg_mask_last
                target_gt_idx_t = target_gt_idx_last
                max_gt_iou_t = last_max_gt_iou
            else:
                _, target_bboxes_t, target_scores_t, fg_mask_t, target_gt_idx_t = self.assigner(
                    sim_t.detach().sigmoid(),
                    pb_px_t.detach().type(gt_bboxes.dtype),
                    anchor_points * stride_tensor,
                    gt_labels,
                    gt_bboxes,
                    mask_gt,
                )
                max_gt_iou_t = self._compute_max_gt_iou(pb_px_t, gt_bboxes, mask_gt)

            # Optional OpenGround-v3 per-anchor soft pseudo-label weighting (1.0 on bg & human GT, <1.0 on pseudo).
            soft_weight_t: torch.Tensor | None = None
            if gt_soft_w is not None and fg_mask_t.any():
                idx_clamped = target_gt_idx_t.long().clamp(0, max(int(gt_soft_w.shape[1]) - 1, 0))
                gathered_sw = torch.gather(gt_soft_w, dim=1, index=idx_clamped)  # [B, N]
                soft_weight_t = torch.where(fg_mask_t, gathered_sw, torch.ones_like(gathered_sw)).unsqueeze(-1)

            # Optional STAL small-target progressive boost (upweights < 32x32 px GT anchors in cls & box loss
            # via per-anchor loss weights while keeping BCE probability targets strictly within [0, 1]).
            stal_weight_t: torch.Tensor | None = None
            if self.stal_small_boost > 0.0 and fg_mask_t.any():
                wh_t = (target_bboxes_t[..., 2:4] - target_bboxes_t[..., 0:2]).clamp_min(0.0)
                area_t = wh_t[..., 0] * wh_t[..., 1]  # [B, N] in pixel^2
                small_w = 1.0 + self.stal_small_boost * ((1024.0 - area_t) / 1024.0).clamp(0.0, 1.0)
                stal_weight_t = torch.where(fg_mask_t, small_w, torch.ones_like(small_w)).unsqueeze(-1)  # [B, N, 1]

            eff_targets_t = (
                torch.maximum(target_scores_t, pseudo_pos_targets)
                if pseudo_pos_targets is not None
                else target_scores_t
            ).clamp(0.0, 1.0)
            target_scores_sum = max(eff_targets_t.sum(), 1.0)
            sem_keep_t, sem_ign_t = self._compute_sem_neg_keep_mask(eff_targets_t, sem_conflict)
            sem_neg_ignored_count += sem_ign_t
            bce_raw = self.bce(sim_t.float(), eff_targets_t.float())
            if self.hard_neg_focal_gamma > 0.0:
                neg_prob = torch.sigmoid(sim_t.detach().float()).clamp(1e-4, 1.0)
                neg_mod = torch.where(
                    eff_targets_t > 0.0,
                    torch.ones_like(neg_prob),
                    neg_prob.pow(float(self.hard_neg_focal_gamma)),
                )
                bce_raw = bce_raw * neg_mod
            if sem_keep_t is not None:
                bce_raw = bce_raw * sem_keep_t
            if stal_weight_t is not None:
                bce_raw = bce_raw * stal_weight_t
            if soft_weight_t is not None:
                bce_raw = bce_raw * soft_weight_t
            if cls_neg_weight is not None:
                keep_full = (fg_mask_t | pseudo_pos_mask).unsqueeze(-1)
                w_cls = torch.where(keep_full, torch.ones_like(cls_neg_weight), cls_neg_weight)
                cls_loss_t = (bce_raw * w_cls).sum() / target_scores_sum
            else:
                cls_loss_t = bce_raw.sum() / target_scores_sum

            if fg_mask_t.sum():
                box_scores_t = target_scores_t * stal_weight_t if stal_weight_t is not None else target_scores_t
                if soft_weight_t is not None:
                    box_scores_t = box_scores_t * soft_weight_t
                l_iou, l_dfl = self.bbox_loss(
                    pd_t,
                    pb_grid_t,
                    anchor_points,
                    target_bboxes_t / stride_tensor,
                    box_scores_t,
                    max(box_scores_t.sum(), 1.0),
                    fg_mask_t,
                    imgsz,
                    stride_tensor,
                )
            else:
                l_iou = pd_t.sum() * 0.0
                l_dfl = pd_t.sum() * 0.0

            loss_obj_t, c_geo_t, dfl_reg_t = self._compute_agnostic_obj_loss(
                obj_logits=obj_logits_t,
                obj_probs=obj_t,
                pred_dist=pd_t,
                pred_bboxes_px=pb_px_t,
                pred_bboxes_first_px=decoded_px[0],
                target_bboxes_px=target_bboxes_t,
                fg_mask=fg_mask_t,
                max_gt_iou=max_gt_iou_t,
                geo_feat=geo_feat_t,
            )

            total_box = total_box + wt * (box_gain * l_iou.float() + dfl_gain * l_dfl.float() + dfl_reg_t)
            total_cls = total_cls + wt * (cls_gain * cls_loss_t)

            # Optional NMS-Free One-to-One (topk=1) auxiliary supervision on final loop step.
            if self.use_nms_free and self.lambda_o2o > 0.0 and t == k_steps - 1:
                o2o_sim = s_pred.get("o2o_sim", sim_t)
                o2o_pd = s_pred.get("o2o_box_dist", pd_t)
                o2o_pb_grid = pb_grid_t if o2o_pd is pd_t else self._decode_boxes(anchor_points, o2o_pd)
                o2o_pb_px = pb_px_t if o2o_pd is pd_t else (o2o_pb_grid * stride_tensor)
                _, o2o_tb, o2o_ts, o2o_fg, _ = self.o2o_assigner(
                    o2o_sim.detach().sigmoid(),
                    o2o_pb_px.detach().type(gt_bboxes.dtype),
                    anchor_points * stride_tensor,
                    gt_labels,
                    gt_bboxes,
                    mask_gt,
                )
                o2o_denom = max(o2o_ts.sum(), 1.0)
                o2o_cls = self.bce(o2o_sim.float(), o2o_ts.float()).sum() / o2o_denom
                if o2o_fg.sum():
                    o2o_iou, o2o_dfl = self.bbox_loss(
                        o2o_pd,
                        o2o_pb_grid,
                        anchor_points,
                        o2o_tb / stride_tensor,
                        o2o_ts,
                        o2o_denom,
                        o2o_fg,
                        imgsz,
                        stride_tensor,
                    )
                    total_box = total_box + float(self.lambda_o2o) * (
                        box_gain * o2o_iou.float() + dfl_gain * o2o_dfl.float()
                    )
                total_cls = total_cls + float(self.lambda_o2o) * (cls_gain * o2o_cls)
            total_obj = total_obj + wt * loss_obj_t

            # Per-anchor losses evaluated on the unified final-step positive mask for L_mono.
            if fg_mask_last.any():
                cls_bce_fg = self.bce(sim_t[fg_mask_last].float(), target_scores_last[fg_mask_last].float())
                if sem_keep_last_fg is not None:
                    cls_elem = (cls_bce_fg * sem_keep_last_fg).sum(dim=-1) / sem_keep_last_fg.sum(dim=-1).clamp_min(1.0)
                else:
                    cls_elem = cls_bce_fg.mean(dim=-1)
                box_elem = (
                    1.0
                    - bbox_iou(
                        pb_px_t[fg_mask_last].float(), target_bboxes_last[fg_mask_last].float(), xywh=False, CIoU=True
                    ).squeeze(-1)
                )
                per_step_cls_elem.append(cls_elem)
                per_step_box_elem.append(box_elem)

            if t == k_steps - 1:
                last_c_geo = c_geo_t

        # 2. Anti-collapse Monotonic Refinement Loss L_mono (t >= 2) + Known Energy Contraction L_contract
        loss_mono = torch.zeros(1, device=device, dtype=torch.float32)

        if k_steps >= 2 and self.lambda_mono > 0.0 and len(per_step_cls_elem) == k_steps:
            for t in range(1, k_steps):
                m_cls = F.relu(per_step_cls_elem[t] - per_step_cls_elem[t - 1].detach() + self.delta_cls).mean()
                m_box = F.relu(per_step_box_elem[t] - per_step_box_elem[t - 1].detach() + self.delta_box).mean()
                loss_mono = loss_mono + (m_cls + m_box)
            loss_mono = loss_mono / float(k_steps - 1)
            # Symmetric Known Energy Contraction: enforces E^(K) < sg(E^(1)) - delta_e on GT Known positives
            if self.eta_contract > 0.0 and fg_mask_last.any():
                l_contract = F.relu(e_last[fg_mask_last] - e_first[fg_mask_last].detach() + self.delta_e_contract).mean()
                loss_mono = loss_mono + self.eta_contract * l_contract

        # 2a. Ultra-v9 DEQ Contraction Regularization (zero extra forward pass):
        #     Bounds ||V_t - V_{t-1}|| / (||V_{t-1} - V_{t-2}|| + eps) <= deq_rho for t >= 2
        #     to prevent K=3/K=4 loop-depth extrapolation drift blowup.
        if k_steps >= 3 and self.lambda_deq > 0.0:
            deq_terms = []
            for t in range(2, k_steps):
                v_t = steps_pred[t]["emb"].float()
                v_m1 = steps_pred[t - 1]["emb"].float()
                v_m2 = steps_pred[t - 2]["emb"].float()
                if fg_mask_last.any():
                    d_curr = (v_t[fg_mask_last] - v_m1[fg_mask_last]).norm(dim=-1)
                    d_prev = (v_m1[fg_mask_last] - v_m2[fg_mask_last]).detach().norm(dim=-1)
                else:
                    d_curr = (v_t - v_m1).norm(dim=-1)
                    d_prev = (v_m1 - v_m2).detach().norm(dim=-1)
                ratio = d_curr / (d_prev + float(self.deq_eps))
                deq_terms.append(F.relu(ratio - float(self.deq_rho)).pow(2).mean())
            if deq_terms:
                l_deq = sum(deq_terms) / float(len(deq_terms))
                loss_mono = loss_mono + float(self.lambda_deq) * l_deq

        # 2b. Dynamics-Safe Cross-Step Self-Distillation (CS-SD, Scheme 3):
        #     Temperature-softened Top-M Logit KL teaches fast-thinking t=1 without collapsing drift D_i -> 0.
        if k_steps >= 2 and self.lambda_distill > 0.0:
            obj_w = steps_pred[-1]["obj"].detach().float()
            drift_det = 1.0 - (
                steps_pred[-1]["emb"].detach().float() * steps_pred[0]["emb"].detach().float()
            ).sum(dim=-1).clamp(-1.0, 1.0)
            if self.distill_mode == "low_drift_cos":
                fg_distill = (obj_w > 0.35) & (drift_det < 0.25)
                if fg_distill.any():
                    v1 = steps_pred[0]["emb"][fg_distill].float()
                    vk = steps_pred[-1]["emb"][fg_distill].detach().float()
                    w_d = obj_w[fg_distill]
                    l_distill = ((1.0 - (v1 * vk).sum(dim=-1).clamp(-1.0, 1.0)) * w_d).sum() / w_d.sum().clamp_min(1.0)
                    loss_mono = loss_mono + self.lambda_distill * l_distill
            else:  # "logit_kl" (default: preserves step drift D_i and energy drop delta_E on hard examples)
                fg_distill = fg_mask_last | ((obj_w > 0.45) & (drift_det < 0.35))
                if fg_distill.any():
                    s_last_d = steps_pred[-1].get("cos_logits", steps_pred[-1]["sim"])[fg_distill].detach().float()
                    s_first_d = steps_pred[0].get("cos_logits", steps_pred[0]["sim"])[fg_distill].float()
                    m_top = min(16, s_last_d.shape[-1])
                    top_s_k, top_idx_k = torch.topk(s_last_d, k=m_top, dim=-1)
                    top_s_1 = torch.gather(s_first_d, dim=-1, index=top_idx_k)
                    td = max(float(self.distill_temp), 0.5)
                    p_k = F.softmax(top_s_k / td, dim=-1)
                    log_p_1 = F.log_softmax(top_s_1 / td, dim=-1)
                    kl_anc = F.kl_div(log_p_1, p_k, reduction="none").sum(dim=-1) * (td * td)
                    w_d = torch.where(fg_mask_last[fg_distill], torch.ones_like(obj_w[fg_distill]), obj_w[fg_distill])
                    l_distill = (kl_anc * w_d).sum() / w_d.sum().clamp_min(1.0)
                    loss_mono = loss_mono + self.lambda_distill * l_distill

        # 3. Open-Set Anti-Collapse & Step-Wise Anti-Assimilation Loss L_open (post-warmup)
        loss_open = torch.zeros(1, device=device, dtype=torch.float32)
        pseudo_unk_count = 0

        if self.lambda_open > 0.0 and self.epoch_progress >= self.warmup_ratio:
            if mode == "visual" and fg_mask_last.any():
                l_in = F.relu(e_last[fg_mask_last] - self.m_in).pow(2).mean()
            else:
                l_in = e_last.sum() * 0.0

            obj_last_det = steps_pred[-1]["obj"].detach()
            iou_cap = 0.05 if self.unk_max_cos_thr > 0.0 else 0.1
            geo_min = 0.45 if self.unk_max_cos_thr > 0.0 else 0.35
            unk_mask = (obj_last_det > self.theta_obj) & (last_max_gt_iou < iou_cap) & (~fg_mask_last)
            if self.obj_neg_mode == "loop_geo" and last_c_geo is not None:
                unk_mask = unk_mask & (last_c_geo > geo_min)
            if self.unk_max_cos_thr > 0.0:
                cos_last_det = steps_pred[-1].get("cos_logits", steps_pred[-1]["sim"]).detach().float()
                max_cos_last = (cos_last_det / tau.detach().float().clamp_min(1.0)).max(dim=-1).values
                unk_mask = unk_mask & (max_cos_last < float(self.unk_max_cos_thr))

            # Cap mined pseudo-unknowns to top-K per image by objectness to prevent background flood
            if self.max_pseudo_unk_per_img > 0 and unk_mask.any():
                masked_scores = torch.where(unk_mask, obj_last_det, torch.full_like(obj_last_det, -1.0))
                k_cap = min(self.max_pseudo_unk_per_img, masked_scores.shape[1])
                top_idx = torch.topk(masked_scores, k=k_cap, dim=1).indices
                capped_mask = torch.zeros_like(unk_mask)
                capped_mask.scatter_(1, top_idx, True)
                unk_mask = unk_mask & capped_mask

            pseudo_unk_count = int(unk_mask.sum().item())
            if pseudo_unk_count > 0:
                l_out = (
                    F.relu(self.m_out - e_last[unk_mask]).pow(2).mean()
                    if mode == "visual"
                    else e_last.sum() * 0.0
                )
                l_anti_assim = (
                    self.eta * F.relu(e_first[unk_mask] - e_last[unk_mask]).mean() if k_steps >= 2 else e_last.sum() * 0.0
                )
                loss_open = l_in + l_out + l_anti_assim
            else:
                loss_open = l_in

        # 4. Prototype Hypersphere Uniformity Loss L_proto (Mode A only)
        loss_proto = self._compute_prototype_uniformity_loss(prototypes, mode)

        total_loss = (
            total_box.reshape(())
            + total_cls.reshape(())
            + total_obj.reshape(())
            + self.lambda_mono * loss_mono.reshape(())
            + self.lambda_open * loss_open.reshape(())
            + self.lambda_proto * loss_proto.reshape(())
        )
        loss_items = torch.stack(
            [x.reshape(()) for x in (total_box, total_cls, total_obj, loss_mono, loss_open, loss_proto)]
        ).detach()

        # Diagnostics for monitoring collapse (drift D_bar) and Agnostic Obj health
        with torch.no_grad():
            cos_sim = (steps_pred[-1]["emb"].float() * steps_pred[0]["emb"].float()).sum(dim=-1).clamp(-1.0, 1.0)
            mean_drift = float((1.0 - cos_sim).mean().item())
            known_obj = float(steps_pred[-1]["obj"][fg_mask_last].mean().item()) if fg_mask_last.any() else 0.0
            bg_mask = (~fg_mask_last) & (last_max_gt_iou < 0.1)
            bg_obj = float(steps_pred[-1]["obj"][bg_mask].mean().item()) if bg_mask.any() else 0.0
            self.last_diagnostics = {
                "mean_drift": mean_drift,
                "known_obj": known_obj,
                "bg_obj": bg_obj,
                "pseudo_unk_count": float(pseudo_unk_count),
                "cls_exempt_count": float(cls_exempt_count),
                "pseudo_pos_count": float(pseudo_pos_count),
                "sem_neg_ignored": float(sem_neg_ignored_count),
                "tau": float(tau.detach().item()),
            }

        return total_loss * bs, loss_items
