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

from ultralytics.nn.modules.head_open import OpenCodaHead, compute_loop_uncertainty, compute_normalized_entropy
from ultralytics.nn.modules.loop import SharedConvStepPrivateBN, SharedLoopBlock
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils import LOGGER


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

    def forward(self, h1_p3: torch.Tensor, h1_p4: torch.Tensor, h1_p5: torch.Tensor) -> torch.Tensor:
        """Decode ``xywh`` boxes directly from ``H_1``."""
        h1 = [h1_p3, h1_p4, h1_p5]
        box = self.head.forward_box(h1)
        return self.head.decode_boxes(box["box_dist"], h1)


class LoopStage2Wrapper(nn.Module):
    """Static Engine 2: ``Loop(t=2, fused) + Coda_Full + UncertaintyReader``."""

    def __init__(self, model: LoopDetectionModel) -> None:
        """Build static Stage 2 wrapper with step-1 Conv+BN fusion."""
        super().__init__()
        loop_block = model.get_loop_block()
        assert loop_block is not None
        self.loop_step1 = clone_and_fuse_loop_for_step(loop_block, step=1)
        self.head = copy.deepcopy(model.model[-1]).eval()
        assert isinstance(self.head, OpenCodaHead)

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
        h2 = self.loop_step1.forward_step(h1, f0, step=1)

        sem_obj_2 = self.head.forward_sem_obj(h2)
        box_2 = self.head.forward_box(h2)
        dbox = self.head.decode_boxes(box_2["box_dist"], h2)
        cls_probs = torch.sigmoid(sem_obj_2["sim"]).transpose(1, 2)
        preds = torch.cat([dbox, cls_probs], dim=1)

        unc = compute_loop_uncertainty(
            emb_first=emb_1,
            sim_first=sim_1,
            obj_first=obj_1,
            emb_last=sem_obj_2["emb"],
            sim_last=sem_obj_2["cos_logits"],
            obj_last=sem_obj_2["obj"],
            tau=self.head.tau,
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
        )
        torch.onnx.export(
            s1_box,
            (s1_out[3], s1_out[4], s1_out[5]),
            str(p_box),
            opset_version=self.opset,
            input_names=["h1_p3", "h1_p4", "h1_p5"],
            output_names=["dbox_1"],
        )
        torch.onnx.export(
            s2,
            s1_out[:9],
            str(p_s2),
            opset_version=self.opset,
            input_names=["f0_p3", "f0_p4", "f0_p5", "h1_p3", "h1_p4", "h1_p5", "emb_1", "sim_1", "obj_1"],
            output_names=["preds", "dbox", "emb_2", "sim_2", "obj_2", "U_unk", "U_fn", "delta_E", "drift"],
        )
        LOGGER.info(f"Exported dual static ONNX graphs to {out_path}")
        return {"stage1": p_s1, "stage1_exit_box": p_box, "stage2": p_s2}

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
