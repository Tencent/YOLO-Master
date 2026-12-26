# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations

import os
import contextlib
import pickle
import re
import threading
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn

from ultralytics.nn.autobackend import check_class_names
from ultralytics.nn.mixture_registry import (
    MIXTURE_BASE_MODULES,
    adapt_mixture_args,
    finalize_mixture_module,
    get_mixture_module,
)
from ultralytics.nn.mixture_loss import build_composite_criterion, compose_native_result
from ultralytics.nn.modules import (
    AIFI,
    C1,
    C2,
    C2PSA,
    C3,
    C3TR,
    ELAN1,
    OBB,
    OBB26,
    OpenCodaHead,
    PSA,
    MobileCLIP2Backbone,
    RADIOPreludeBackbone,
    SharedLoopBlock,
    UnsharedLoopBlock,
    SPP,
    SPPELAN,
    SPPF,
    A2C2f,
    AConv,
    ADown,
    Bottleneck,
    BottleneckCSP,
    C2f,
    C2fAttn,
    C2fCIB,
    C2fPSA,
    C3Ghost,
    C3k2,
    C3k2MoE,
    C3k2TSMoE,
    C3x,
    CBFuse,
    CBLinear,
    Classify,
    Concat,
    Conv,
    Conv2,
    ConvTranspose,
    Detect,
    DWConv,
    DWConvTranspose2d,
    Focus,
    GhostBottleneck,
    GhostConv,
    HGBlock,
    HGStem,
    ImagePoolingAttn,
    Index,
    MultiTaskHead,
    SharedExpertMoE,
    LRPCHead,
    Pose,
    Pose26,
    RepC3,
    RepConv,
    RepNCSPELAN4,
    RepVGGDW,
    ResNetLayer,
    RTDETRDecoder,
    SCDown,
    Segment,
    Segment26,
    SemanticSegment,
    TorchVision,
    WorldDetect,
    YOLOEDetect,
    YOLOESegment,
    YOLOESegment26,
    TextConditionedMoT,
    v10Detect,
)
from ultralytics.utils import (
    DEFAULT_CFG_DICT,
    LOGGER,
    SAFE_LOAD,
    SETTINGS,
    WINDOWS,
    YAML,
    IterableSimpleNamespace,
    colorstr,
    emojis,
)
from ultralytics.utils.checks import REMOTE_FILE_PREFIXES, check_file, check_requirements, check_suffix, check_yaml
from ultralytics.utils.loss import (
    E2ELoss,
    PoseLoss26,
    SemanticSegmentationLoss,
    v8ClassificationLoss,
    v8DetectionLoss,
    v8OBBLoss,
    v8PoseLoss,
    v8SegmentationLoss,
)
from ultralytics.utils.ops import make_divisible
from ultralytics.utils.patches import torch_load
from ultralytics.utils.plotting import feature_visualization
from ultralytics.utils.torch_utils import (
    fuse_conv_and_bn,
    fuse_deconv_and_bn,
    initialize_weights,
    intersect_dicts,
    model_info,
    scale_img,
    smart_inference_mode,
    time_sync,
)


class BaseModel(torch.nn.Module):
    """Base class for all YOLO models in the Ultralytics family.

    This class provides common functionality for YOLO models including forward pass handling, model fusion, information
    display, and weight loading capabilities.

    Attributes:
        model (torch.nn.Sequential): The neural network model.
        save (list): List of layer indices to save outputs from.
        stride (torch.Tensor): Model stride values.

    Methods:
        forward: Perform forward pass for training or inference.
        predict: Perform inference on input tensor.
        fuse: Fuse Conv/BatchNorm layers and reparameterize for optimization.
        info: Print model information.
        load: Load weights into the model.
        loss: Compute loss for training.

    Examples:
        Create a BaseModel instance
        >>> model = BaseModel()
        >>> model.info()  # Display model information
    """

    def forward(self, x, *args, **kwargs):
        """Perform forward pass of the model for either training or inference.

        If x is a dict, calculates and returns the loss for training. Otherwise, returns predictions for inference.

        Args:
            x (torch.Tensor | dict): Input tensor for inference, or dict with image tensor and labels for training.
            *args (Any): Variable length argument list.
            **kwargs (Any): Arbitrary keyword arguments.

        Returns:
            (torch.Tensor): Loss if x is a dict (training), or network predictions (inference).
        """
        txt = getattr(self, "txt_feats", None)
        if txt is not None:
            from ultralytics.nn.modules.moe.text_semantic import set_route_context

            set_route_context(txt)
        if isinstance(x, dict):  # for cases of training and validating while training.
            return self.loss(x, *args, **kwargs)
        return self.predict(x, *args, **kwargs)

    def predict(self, x, profile=False, visualize=False, augment=False, embed=None):
        """Perform a forward pass through the network.

        Args:
            x (torch.Tensor): The input tensor to the model.
            profile (bool): Print the computation time of each layer if True.
            visualize (bool): Save the feature maps of the model if True.
            augment (bool): Augment image during prediction.
            embed (list, optional): A list of layer indices to return embeddings from.

        Returns:
            (torch.Tensor): The last output of the model.
        """
        if augment:
            return self._predict_augment(x)
        return self._predict_once(x, profile, visualize, embed)

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        """Perform a forward pass through the network.

        Args:
            x (torch.Tensor): The input tensor to the model.
            profile (bool): Print the computation time of each layer if True.
            visualize (bool): Save the feature maps of the model if True.
            embed (list, optional): A list of layer indices to return embeddings from.

        Returns:
            (torch.Tensor): The last output of the model.
        """
        y, dt, embeddings = [], [], []  # outputs
        if self.training:
            from ultralytics.nn.modules.moe._common import MOE_LOSS_REGISTRY, _MOE_LOSS_REGISTRY_LOCK
            from ultralytics.nn.modules.routing_protocol import reset_routing_runtime_state

            with _MOE_LOSS_REGISTRY_LOCK:
                MOE_LOSS_REGISTRY.clear()
            reset_routing_runtime_state(self)
        use_gc = getattr(self, "use_gradient_checkpointing", False) and self.training
        embed = frozenset(embed) if embed else {-1}
        max_idx = max(embed)
        for m in self.model:
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = self._apply_checkpointing(m, x) if use_gc else m(x)
            y.append(x if m.i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if m.i in embed:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def _apply_checkpointing(self, module, inputs):
        """Checkpoint dense modules while preserving routed aux-loss graph ownership."""
        values = inputs if isinstance(inputs, list) else [inputs]
        if not any(isinstance(value, torch.Tensor) and value.requires_grad for value in values):
            return module(inputs)
        if self._has_moe_aux_registry_module(module):
            return module(inputs)
        if not any(True for _ in module.parameters()):
            return module(inputs)
        if isinstance(inputs, list):

            def wrapper(*args):
                output = module(list(args))
                return tuple(output) if isinstance(output, list) else output

            output = torch.utils.checkpoint.checkpoint(wrapper, *inputs, use_reentrant=False)
            return list(output) if isinstance(output, tuple) else output
        return torch.utils.checkpoint.checkpoint(module, inputs, use_reentrant=False)

    @staticmethod
    def _has_moe_aux_registry_module(module):
        """Return whether a module may publish routed auxiliary losses."""
        for child in module.modules():
            if getattr(child, "num_experts", 0) <= 0:
                continue
            path = child.__class__.__module__
            if path.startswith(("ultralytics.nn.modules.moe", "ultralytics.nn.peft.molora")):
                return True
            if getattr(child, "publishes_aux_loss", False):
                return True
        return False

    def _predict_augment(self, x):
        """Perform augmentations on input image x and return augmented inference."""
        LOGGER.warning(
            f"{self.__class__.__name__} does not support 'augment=True' prediction. "
            f"Reverting to single-scale prediction."
        )
        return self._predict_once(x)

    def _profile_one_layer(self, m, x, dt):
        """Profile the computation time and FLOPs of a single layer of the model on a given input.

        Args:
            m (torch.nn.Module): The layer to be profiled.
            x (torch.Tensor): The input data to the layer.
            dt (list): A list to store the computation time of the layer.
        """
        try:
            import thop
        except ImportError:
            thop = None  # conda support without 'ultralytics-thop' installed

        c = m == self.model[-1] and isinstance(x, list)  # is final layer list, copy input as inplace fix
        flops = thop.profile(m, inputs=[x.copy() if c else x], verbose=False)[0] / 1e9 * 2 if thop else 0  # GFLOPs
        t = time_sync()
        for _ in range(10):
            m(x.copy() if c else x)
        dt.append((time_sync() - t) * 100)
        if m == self.model[0]:
            LOGGER.info(f"{'time (ms)':>10s} {'GFLOPs':>10s} {'params':>10s}  module")
        LOGGER.info(f"{dt[-1]:10.2f} {flops:10.2f} {m.np:10.0f}  {m.type}")
        if c:
            LOGGER.info(f"{sum(dt):10.2f} {'-':>10s} {'-':>10s}  Total")

    def fuse(self, verbose=True):
        """Fuse Conv/ConvTranspose and BatchNorm layers, and reparameterize RepConv/RepVGGDW for improved efficiency.

        Args:
            verbose (bool): Whether to print model information after fusion.

        Returns:
            (torch.nn.Module): The fused model is returned.
        """
        if not self.is_fused():
            for m in self.model.modules():
                if isinstance(m, (Conv, Conv2, DWConv)) and hasattr(m, "bn"):
                    if isinstance(m, Conv2):
                        m.fuse_convs()
                    fuse_adapter = getattr(m.conv, "fuse_batchnorm", None)
                    if callable(fuse_adapter):
                        fuse_adapter(m.bn)
                    else:
                        m.conv = fuse_conv_and_bn(m.conv, m.bn)  # update conv
                    delattr(m, "bn")  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, ConvTranspose) and hasattr(m, "bn"):
                    m.conv_transpose = fuse_deconv_and_bn(m.conv_transpose, m.bn)
                    delattr(m, "bn")  # remove batchnorm
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, RepConv):
                    m.fuse_convs()
                    m.forward = m.forward_fuse  # update forward
                if isinstance(m, RepVGGDW):
                    m.fuse()
                    m.forward = m.forward_fuse
                if isinstance(m, Detect) and getattr(m, "end2end", False):
                    m.fuse()  # remove one2many head
            self.info(verbose=verbose)

        return self

    def is_fused(self, thresh=10):
        """Check if the model has less than a certain threshold of normalization layers.

        Args:
            thresh (int, optional): The threshold number of normalization layers.

        Returns:
            (bool): True if the number of normalization layers in the model is less than the threshold, False otherwise.
        """
        bn = tuple(v for k, v in torch.nn.__dict__.items() if "Norm" in k)  # normalization layers, i.e. BatchNorm2d()
        return sum(isinstance(v, bn) for v in self.modules()) < thresh  # True if < 'thresh' BatchNorm layers in model

    def info(self, detailed=False, verbose=True, imgsz=640):
        """Print model information.

        Args:
            detailed (bool): If True, prints out detailed information about the model.
            verbose (bool): If True, prints out the model information.
            imgsz (int): The size of the image used for computing model information.
        """
        return model_info(self, detailed=detailed, verbose=verbose, imgsz=imgsz)

    def _apply(self, fn):
        """Apply a function to all tensors in the model, including Detect head attributes like stride and anchors.

        Args:
            fn (function): The function to apply to the model.

        Returns:
            (BaseModel): An updated BaseModel object.
        """
        self = super()._apply(fn)
        m = self.model[-1]  # Detect()
        if isinstance(
            m, Detect
        ):  # includes all Detect subclasses like Segment, Pose, OBB, WorldDetect, YOLOEDetect, YOLOESegment
            m.stride = fn(m.stride)
            m.anchors = fn(m.anchors)
            m.strides = fn(m.strides)
        return self

    def load(self, weights, verbose=True):
        """Load weights into the model.

        Args:
            weights (dict | torch.nn.Module): The pre-trained weights to be loaded.
            verbose (bool, optional): Whether to log the transfer progress.
        """
        model = weights["model"] if isinstance(weights, dict) else weights  # torchvision models are not dicts
        csd = model.float().state_dict()  # checkpoint state_dict as FP32

        # Remap classification head rows by class-name when nc differs (e.g. Obj365 -> COCO fine-tune)
        cls_remapped = self._remap_cls_by_names(csd, model, verbose=verbose)

        updated_csd = intersect_dicts(csd, self.state_dict())  # intersect
        self.load_state_dict(updated_csd, strict=False)  # load
        len_updated_csd = len(updated_csd) + cls_remapped
        first_conv = "model.0.conv.weight"  # hard-coded to yolo models for now
        # mostly used to boost multi-channel training
        state_dict = self.state_dict()
        if first_conv not in updated_csd and first_conv in state_dict:
            c1, c2, h, w = state_dict[first_conv].shape
            cc1, cc2, ch, cw = csd[first_conv].shape
            if ch == h and cw == w:
                c1, c2 = min(c1, cc1), min(c2, cc2)
                state_dict[first_conv][:c1, :c2] = csd[first_conv][:c1, :c2]
                len_updated_csd += 1
        if verbose:
            LOGGER.info(f"Transferred {len_updated_csd}/{len(self.model.state_dict())} items from pretrained weights")

    def _remap_cls_by_names(self, csd, src_model, verbose=True):
        """Remap pretrained classification head rows to current class order by name.

        Copies rows from pretrained cls layers into the current model's state_dict where the destination class name
        matches a source class name (case-insensitive, whitespace-stripped). Useful when fine-tuning across datasets
        with overlapping classes, whether the class counts differ (e.g. Objects365 -> COCO) or match but the class
        order differs. Mutates the destination tensors in-place via state_dict references; matched cls tensors are
        removed from `csd` so the subsequent intersect_dicts skips them.

        Args:
            csd (dict): Pretrained checkpoint state_dict (will be mutated).
            src_model (torch.nn.Module): Pretrained module, used to read `.names` and `.nc`.
            verbose (bool): Log mapping summary.

        Returns:
            (int): Number of cls tensors remapped (counted toward "Transferred" log line).
        """
        src_names = getattr(src_model, "names", None)
        tgt_names = getattr(self, "names", None)
        if not (isinstance(src_names, dict) and isinstance(tgt_names, dict)):
            return 0
        src_nc, tgt_nc = len(src_names), len(tgt_names)

        aliases = {
            "aeroplane": "airplane",
            "motorbike": "motorcycle",
            "sofa": "couch",
            "tvmonitor": "tv",
            "diningtable": "dining table",
            "pottedplant": "potted plant",
        }

        def _norm(s):
            name = " ".join(str(s).strip().lower().replace("_", " ").replace("-", " ").split())
            return aliases.get(name, name)

        # Skip default placeholder names {0:"0", 1:"1", ...} (also catches empty dicts) — nothing to match on
        if any(all(str(k) == str(v) for k, v in n.items()) for n in (src_names, tgt_names)):
            return 0

        src_lookup = {_norm(v): k for k, v in src_names.items()}
        idx = torch.tensor([src_lookup.get(_norm(tgt_names.get(k)), -1) for k in range(tgt_nc)], dtype=torch.long)
        n_match = int((idx >= 0).sum())
        # Skip if nothing matches, or class names already share order and count (intersect_dicts copies directly)
        if n_match == 0 or (src_nc == tgt_nc and torch.equal(idx, torch.arange(tgt_nc))):
            return 0

        valid = idx >= 0
        state_dict = self.state_dict()
        # Exact class-logit conv weight/bias keys from the detection head(s) — restricting to these avoids
        # class-ordering tensors that merely share the nc dimension (backbone blocks, box/mask/pose branches).
        cls_keys = {
            f"{name}.{attr}.{i}.{len(seq) - 1}.{p}"
            for name, m in self.named_modules()
            if isinstance(m, Detect)
            for attr in ("cv3", "one2one_cv3")
            for i, seq in enumerate(getattr(m, attr, ()))
            if getattr(seq[-1], "out_channels", None) == tgt_nc
            for p in ("weight", "bias")
        }
        remapped = 0
        for k in cls_keys & csd.keys():
            v_src, v_tgt = csd[k], state_dict[k]
            if v_src.shape[1:] != v_tgt.shape[1:]:  # cls-conv weight input width (c3) differs across nc; copy bias only
                continue
            v_tgt[valid] = v_src[idx[valid]].to(v_tgt.dtype)
            csd.pop(k)  # prevent intersect_dicts from copying these rows in the wrong (source) order
            remapped += 1
        if verbose and remapped:
            LOGGER.info(f"Remapped {n_match}/{tgt_nc} cls head rows from pretrained weights by class name")
        return remapped

    def loss(self, batch, preds=None):
        """Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Predictions.
        """
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()

        if preds is None:
            preds = self.forward(batch["img"])
        return self.criterion(preds, batch)

    def init_criterion(self):
        """Initialize the loss criterion for the BaseModel."""
        raise NotImplementedError("compute_loss() needs to be implemented by task heads")


def _initialize_yolo_model(model, cfg, ch, nc, verbose):
    """Initialize common YOLO model attributes from a YAML config."""
    model.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)  # cfg dict
    if model.yaml["backbone"][0][2] == "Silence":
        LOGGER.warning(
            "YOLOv9 `Silence` module is deprecated in favor of torch.nn.Identity. "
            "Please delete local *.pt file and re-download the latest model checkpoint."
        )
        model.yaml["backbone"][0][2] = "nn.Identity"

    model.yaml["channels"] = ch  # save channels
    if nc and nc != model.yaml["nc"]:
        LOGGER.info(f"Overriding model.yaml nc={model.yaml['nc']} with nc={nc}")
        model.yaml["nc"] = nc  # override YAML value
    model.model, model.save = parse_model(deepcopy(model.yaml), ch=ch, verbose=verbose)  # model, savelist
    model.names = {i: f"{i}" for i in range(model.yaml["nc"])}  # default names dict
    model.inplace = model.yaml.get("inplace", True)


class DetectionModel(BaseModel):
    """YOLO detection model.

    This class implements the YOLO detection architecture, handling model initialization, forward pass, augmented
    inference, and loss computation for object detection tasks.

    Attributes:
        yaml (dict): Model configuration dictionary.
        model (torch.nn.Sequential): The neural network model.
        save (list): List of layer indices to save outputs from.
        names (dict): Class names dictionary.
        inplace (bool): Whether to use inplace operations.
        end2end (bool): Whether the model uses end-to-end detection.
        stride (torch.Tensor): Model stride values.

    Methods:
        __init__: Initialize the YOLO detection model.
        _predict_augment: Perform augmented inference.
        _descale_pred: De-scale predictions following augmented inference.
        _clip_augmented: Clip YOLO augmented inference tails.
        init_criterion: Initialize the loss criterion.

    Examples:
        Initialize a detection model
        >>> model = DetectionModel("yolo26n.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolo26n.yaml", ch=3, nc=None, verbose=True):
        """Initialize the YOLO detection model with the given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__()
        _initialize_yolo_model(self, cfg, ch, nc, verbose)

        # Build strides
        m = self.model[-1]  # Detect()
        if isinstance(m, Detect):  # includes all Detect subclasses like Segment, Pose, OBB, YOLOEDetect, YOLOESegment
            s = 256  # 2x min stride
            m.inplace = self.inplace

            def _forward(x):
                """Perform a forward pass through the model, handling different Detect subclass types accordingly."""
                output = self.forward(x)
                if self.end2end:
                    output = output["one2many"]
                return output["feats"]

            self.model.eval()  # Avoid changing batch statistics until training begins
            m.training = True  # Setting it to True to properly return strides
            m.stride = torch.tensor([s / x.shape[-2] for x in _forward(torch.zeros(1, ch, s, s))])  # forward
            try:
                from ultralytics.nn.modules.routing_protocol import reset_routing_runtime_state

                reset_routing_runtime_state(self)
            except Exception:  # noqa: BLE001, S110 - Preserve best-effort cleanup for external routing implementations.
                pass
            self.stride = m.stride
            self.model.train()  # Set model back to training(default) mode
            m.bias_init()  # only run once
        else:
            self.stride = torch.Tensor([32])  # default stride, e.g., RTDETR

        # Init weights, biases
        initialize_weights(self)
        if verbose:
            self.info()
            LOGGER.info("")

    @property
    def end2end(self):
        """Return whether the model uses end-to-end NMS-free detection."""
        return getattr(self.model[-1], "end2end", False)

    @end2end.setter
    def end2end(self, value):
        """Override the end-to-end detection mode."""
        self.set_head_attr(end2end=value)

    def set_head_attr(self, **kwargs):
        """Set attributes of the model head (last layer).

        Args:
            **kwargs (Any): Arbitrary keyword arguments representing attributes to set.
        """
        head = self.model[-1]
        for k, v in kwargs.items():
            if not hasattr(head, k):
                LOGGER.warning(f"Head has no attribute '{k}'.")
                continue
            setattr(head, k, v)

    def _predict_augment(self, x):
        """Perform augmentations on input image x and return augmented inference and train outputs.

        Args:
            x (torch.Tensor): Input image tensor.

        Returns:
            (tuple[torch.Tensor, None]): Augmented inference output and None for train output.
        """
        if getattr(self, "end2end", False) or self.__class__.__name__ != "DetectionModel":
            LOGGER.warning("Model does not support 'augment=True', reverting to single-scale prediction.")
            return self._predict_once(x)
        img_size = x.shape[-2:]  # height, width
        s = [1, 0.83, 0.67]  # scales
        f = [None, 3, None]  # flips (2-ud, 3-lr)
        y = []  # outputs
        for si, fi in zip(s, f):
            xi = scale_img(x.flip(fi) if fi else x, si, gs=int(self.stride.max()))
            yi = super().predict(xi)[0]  # forward
            yi = self._descale_pred(yi, fi, si, img_size)
            y.append(yi)
        y = self._clip_augmented(y)  # clip augmented tails
        return torch.cat(y, -1), None  # augmented inference, train

    @staticmethod
    def _descale_pred(p, flips, scale, img_size, dim=1):
        """De-scale predictions following augmented inference (inverse operation).

        Args:
            p (torch.Tensor): Predictions tensor.
            flips (int | None): Flip type (None=none, 2=ud, 3=lr).
            scale (float): Scale factor.
            img_size (tuple): Original image size (height, width).
            dim (int): Dimension to split at.

        Returns:
            (torch.Tensor): De-scaled predictions.
        """
        p[:, :4] /= scale  # de-scale
        x, y, wh, cls = p.split((1, 1, 2, p.shape[dim] - 4), dim)
        if flips == 2:
            y = img_size[0] - y  # de-flip ud
        elif flips == 3:
            x = img_size[1] - x  # de-flip lr
        return torch.cat((x, y, wh, cls), dim)

    def _clip_augmented(self, y):
        """Clip YOLO augmented inference tails.

        Args:
            y (list[torch.Tensor]): List of detection tensors.

        Returns:
            (list[torch.Tensor]): Clipped detection tensors.
        """
        nl = self.model[-1].nl  # number of detection layers (P3-P5)
        g = sum(4**x for x in range(nl))  # grid points
        e = 1  # exclude layer count
        i = (y[0].shape[-1] // g) * sum(4**x for x in range(e))  # indices
        y[0] = y[0][..., :-i]  # large
        i = (y[-1].shape[-1] // g) * sum(4 ** (nl - 1 - x) for x in range(e))  # indices
        y[-1] = y[-1][..., i:]  # small
        return y

    def init_criterion(self):
        """Initialize the loss criterion for the DetectionModel."""
        native = E2ELoss(self) if getattr(self, "end2end", False) else v8DetectionLoss(self)
        return build_composite_criterion(self, native)


class LoopDetectionModel(DetectionModel):
    """YOLO-Master-Loop weight-shared single-frame recurrent open-set detection model.

    Extends :class:`DetectionModel` non-invasively to support:
    - ``SharedLoopBlock`` + ``OpenCodaHead`` stride inference and bias initialization;
    - ``OpenLoopLoss`` criterion with configurable ``obj_neg_mode`` (``loop_geo`` / ``ema_soft`` / ``bce``);
    - Test-time compute scaling via :meth:`set_loop_steps`;
    - Trainer epoch warmup injection via :meth:`set_epoch_progress`.
    """

    def __init__(
        self,
        cfg="ultralytics/cfg/models/loop/yolo_master_loop_s.yaml",
        ch=3,
        nc=None,
        verbose=True,
        obj_neg_mode: str = "loop_geo",
    ):
        """Initialize LoopDetectionModel and compute pyramid strides for OpenCodaHead."""
        self._obj_neg_mode = obj_neg_mode
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=False)
        m = self.model[-1]
        if isinstance(m, OpenCodaHead):
            s = 256
            self.model.eval()
            m.training = True
            with torch.no_grad():
                out = self.forward(torch.zeros(1, ch, s, s))
            m.stride = torch.tensor([s / x.shape[-2] for x in out["feats"]])
            self.stride = m.stride
            self.model.train()
            m.bias_init()
        if verbose:
            self.info()
            LOGGER.info("")

    def get_loop_block(self) -> SharedLoopBlock | UnsharedLoopBlock | None:
        """Return the ``SharedLoopBlock`` or ``UnsharedLoopBlock`` module if present in ``self.model``."""
        for m in self.model:
            if isinstance(m, (SharedLoopBlock, UnsharedLoopBlock)):
                return m
        return None

    def set_loop_steps(self, num_steps: int) -> None:
        """Override the number of recurrent refinement steps ``K`` (for test-time scaling)."""
        loop_block = self.get_loop_block()
        if loop_block is not None:
            loop_block.num_steps = max(1, int(num_steps))

    def set_epoch_progress(self, epoch: int, epochs: int) -> None:
        """Propagate normalized epoch progress to ``OpenLoopLoss`` for warmup gating."""
        crit = getattr(self, "criterion", None)
        if crit is not None and hasattr(crit, "set_epoch_progress"):
            crit.set_epoch_progress(epoch, epochs)

    def init_criterion(self):
        """Initialize ``OpenLoopLoss`` criterion for YOLO-Master-Loop."""
        from ultralytics.utils.loss_open_loop import OpenLoopLoss

        return OpenLoopLoss(self, obj_neg_mode=self._obj_neg_mode)

    @staticmethod
    def _build_feedback_maps(
        sem_obj: dict[str, torch.Tensor],
        feats: list[torch.Tensor],
        tau: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Reshape stop-gradient ``[O^(t-1), E^(t-1)]`` into per-scale ``[B, 2, H_l, W_l]`` maps."""
        from ultralytics.nn.modules.head_open import compute_free_energy

        o_prev = sem_obj["obj"].detach().float()  # [B, N]
        e_prev = compute_free_energy(sem_obj["cos_logits"].detach(), tau.detach())  # [B, N]
        # Standardize free energy per image so feedback scale stays invariant across vocabulary sizes Nc
        e_norm = (e_prev - e_prev.mean(dim=-1, keepdim=True)) / e_prev.std(dim=-1, keepdim=True).clamp_min(1e-4)
        bs = o_prev.shape[0]
        fb_maps: list[torch.Tensor] = []
        offset = 0
        for f in feats:
            h_l, w_l = f.shape[-2], f.shape[-1]
            n_l = h_l * w_l
            o_l = o_prev[:, offset : offset + n_l].view(bs, 1, h_l, w_l)
            e_l = e_norm[:, offset : offset + n_l].view(bs, 1, h_l, w_l)
            fb_maps.append(torch.cat([o_l, e_l], dim=1))
            offset += n_l
        return fb_maps

    def _build_sem_feedback_maps(
        self,
        sem_obj: dict[str, torch.Tensor],
        feats: list[torch.Tensor],
        protos: torch.Tensor,
        tau: torch.Tensor | float = 16.0,
        text_proj: nn.Module | None = None,
        top_k: int = 4,
    ) -> list[torch.Tensor]:
        """Delegate V3-SemFB low-rank folded + manifold-gated semantic residual construction to ``SharedLoopBlock``."""
        loop_block = self.get_loop_block()
        if loop_block is None or not hasattr(loop_block, "build_sem_feedback_maps"):
            raise RuntimeError("LoopDetectionModel does not contain a V3-SemFB SharedLoopBlock.")
        return loop_block.build_sem_feedback_maps(
            sem_obj=sem_obj,
            feats=feats,
            protos=protos,
            tau=tau,
            text_proj=text_proj,
            top_k=top_k,
        )

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        """Run forward pass, using closed-loop predictive-coding feedback when enabled on V2/V3."""
        loop_block = self.get_loop_block()
        head = self.model[-1]
        if (
            profile
            or visualize
            or embed is not None
            or loop_block is None
            or not getattr(loop_block, "use_feedback", False)
            or not isinstance(head, OpenCodaHead)
        ):
            return super()._predict_once(x, profile=profile, visualize=visualize, embed=embed)

        use_sem_fb = getattr(loop_block, "fb_sem_convs", None) is not None
        y: list = []
        for m in self.model:
            if m is loop_block:
                raw_feats = [x if j == -1 else y[j] for j in m.f] if isinstance(m.f, list) else x
                f0 = loop_block.prepare_anchors(raw_feats)
                h_curr = f0
                step_pyramids: list[list[torch.Tensor]] = []
                precomputed_sem_obj: list[dict[str, torch.Tensor] | None] = []
                fb_maps: list[torch.Tensor] | None = None
                sem_fb_maps: list[torch.Tensor] | None = None
                prev_top_idx: torch.Tensor | None = None
                reuse_topk = bool(getattr(loop_block, "reuse_sem_topk_idx", False))
                reuse_thresh = getattr(loop_block, "sem_fb_m_out", None) if reuse_topk else None
                k_steps = int(loop_block.num_steps)
                for step in range(k_steps):
                    h_curr = loop_block.forward_step(h_curr, f0, step=step, feedback=fb_maps, sem_feedback=sem_fb_maps)
                    step_pyramids.append(h_curr)
                    if step < k_steps - 1:
                        sem_obj_t = head.forward_sem_obj(h_curr)
                        precomputed_sem_obj.append(sem_obj_t)
                        cal_tau = getattr(head, "_calibrated_eff_tau", None)
                        eff_tau = cal_tau if cal_tau is not None else head.tau
                        fb_maps = self._build_feedback_maps(sem_obj_t, h_curr, eff_tau)
                        if use_sem_fb:
                            cal_w = getattr(head, "_calibrated_proto_weight", None)
                            fb_protos = (
                                torch.nn.functional.normalize(cal_w.float(), dim=-1)
                                if (cal_w is not None and not head.training)
                                else head.get_normalized_prototypes()
                            )
                            if reuse_topk:
                                sem_fb_maps, prev_top_idx = loop_block.build_sem_feedback_maps(
                                    sem_obj=sem_obj_t,
                                    feats=h_curr,
                                    protos=fb_protos,
                                    tau=eff_tau,
                                    text_proj=head.text_proj,
                                    prev_top_idx=prev_top_idx,
                                    reuse_energy_thresh=reuse_thresh,
                                    return_top_idx=True,
                                )
                            else:
                                sem_fb_maps = loop_block.build_sem_feedback_maps(
                                    sem_obj=sem_obj_t,
                                    feats=h_curr,
                                    protos=fb_protos,
                                    tau=eff_tau,
                                    text_proj=head.text_proj,
                                )
                    else:
                        precomputed_sem_obj.append(None)
                x = {"steps": step_pyramids, "f0": f0, "precomputed_sem_obj": precomputed_sem_obj}
            else:
                if m.f != -1:
                    x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
                x = m(x)
            y.append(x if m.i in self.save else None)
        return x

    def attach_vl_loop(
        self,
        text_dim: int = 512,
        num_heads: int = 4,
        rec_dim: int = 128,
        use_obj_prior: bool = True,
    ):
        """Attach a pluggable Mode C ``VLLoopModule`` for real-time Recurrent-REC.

        Mode A (Open-Set) and Mode B (Open-Vocab) forward paths (``model(x)``) do not touch
        ``self.vl_loop`` and therefore incur zero extra latency or precision change.
        """
        from ultralytics.nn.modules.vl_loop import VLLoopModule

        loop_block = self.get_loop_block()
        head = self.model[-1]
        if loop_block is None or not isinstance(head, OpenCodaHead):
            raise RuntimeError("attach_vl_loop requires a SharedLoopBlock/UnsharedLoopBlock and OpenCodaHead.")

        ref_param = next(loop_block.parameters())
        vl_mod = VLLoopModule(
            channels=int(loop_block.channels),
            text_dim=int(text_dim),
            num_heads=int(num_heads),
            max_steps=int(getattr(loop_block, "max_steps", 3)),
            num_levels=int(head.nl),
            rec_dim=int(rec_dim),
            use_obj_prior=bool(use_obj_prior),
        ).to(device=ref_param.device, dtype=ref_param.dtype)
        self.vl_loop = vl_mod
        return vl_mod

    def freeze_ovd_base_for_rec(self, unfreeze_box_head: bool = False) -> tuple[int, int]:
        """Freeze the Zero-Shot OVD base (``self.model``) and enable gradients only on Mode C ``self.vl_loop``.

        Args:
            unfreeze_box_head (bool): If True, also unfreeze ``OpenCodaHead.cv_box`` for box adaptation.

        Returns:
            (tuple[int, int]): ``(trainable_param_count, frozen_param_count)``.
        """
        vl_mod = getattr(self, "vl_loop", None)
        if vl_mod is None:
            raise RuntimeError("Call attach_vl_loop(...) before freeze_ovd_base_for_rec().")

        for p in self.model.parameters():
            p.requires_grad = False
        if unfreeze_box_head:
            head = self.model[-1]
            if isinstance(head, OpenCodaHead):
                for p in head.cv_box.parameters():
                    p.requires_grad = True
        for p in vl_mod.parameters():
            p.requires_grad = True

        # Keep frozen OVD BatchNorm statistics completely intact
        self.model.eval()
        vl_mod.train()

        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return n_train, n_frozen

    def forward_rec(
        self,
        x: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor | None = None,
        text_pooled: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> dict[str, object]:
        """Execute Mode C Recurrent Referring Expression Comprehension (VL-Loop).

        Runs the frozen OVD Prelude once, then interleaves ``SharedLoopBlock`` recurrent
        refinement with ``VLLoopAdapter`` bidirectional Vision<->Language cross-attention
        (with explicit 2D spatial coordinates and closed-loop referring feedback) over
        ``K`` steps.

        Args:
            x (torch.Tensor): Input image batch ``[B, 3, H, W]``.
            text_tokens (torch.Tensor): Token-level referring embeddings ``[B, L, text_dim]``.
            text_mask (torch.Tensor | None): Valid token mask ``[B, L]`` (``True`` = valid).
            text_pooled (torch.Tensor | None): Optional global pooled phrase embedding ``[B, text_dim]``.
            num_steps (int | None): Optional step count override (defaults to ``loop_block.num_steps``).

        Returns:
            (dict[str, object]): Per-step REC predictions, ``exist_logit``, ``exist_prob``,
                ``rec_drift``, plus decoded ``dbox`` and ``rec_prob`` in eval mode.
        """
        vl_mod = getattr(self, "vl_loop", None)
        if vl_mod is None:
            raise RuntimeError("Mode C forward_rec requires attach_vl_loop(...) first.")
        loop_block = self.get_loop_block()
        head = self.model[-1]
        if loop_block is None or not isinstance(head, OpenCodaHead):
            raise RuntimeError("forward_rec requires SharedLoopBlock/UnsharedLoopBlock and OpenCodaHead.")

        # 1. Run Prelude up to loop_block (no_grad when Prelude is frozen for speed/VRAM savings)
        prelude_modules = []
        loop_idx = -1
        for idx, m in enumerate(self.model):
            if m is loop_block:
                loop_idx = idx
                break
            prelude_modules.append(m)
        if loop_idx < 0:
            raise RuntimeError("Could not locate loop_block inside self.model.")

        prelude_frozen = not any(p.requires_grad for m in prelude_modules for p in m.parameters())
        y: list = []
        feat_x = x
        if prelude_frozen:
            with torch.no_grad():
                for m in prelude_modules:
                    if m.f != -1:
                        feat_x = y[m.f] if isinstance(m.f, int) else [feat_x if j == -1 else y[j] for j in m.f]
                    feat_x = m(feat_x)
                    y.append(feat_x if m.i in self.save else None)
                raw_feats = [feat_x if j == -1 else y[j] for j in loop_block.f] if isinstance(loop_block.f, list) else feat_x
                f0 = loop_block.prepare_anchors(raw_feats)
        else:
            for m in prelude_modules:
                if m.f != -1:
                    feat_x = y[m.f] if isinstance(m.f, int) else [feat_x if j == -1 else y[j] for j in m.f]
                feat_x = m(feat_x)
                y.append(feat_x if m.i in self.save else None)
            raw_feats = [feat_x if j == -1 else y[j] for j in loop_block.f] if isinstance(loop_block.f, list) else feat_x
            f0 = loop_block.prepare_anchors(raw_feats)

        # 2. Contextualize token-level referring text sequence
        t_mem, t_global, mask = vl_mod.adapter.encode_text_memory(
            text_tokens=text_tokens,
            text_mask=text_mask,
            text_pooled=text_pooled,
        )

        # 3. Recurrent Vision-Language Loop (Visual Chain-of-Thought)
        k_steps = int(loop_block.num_steps if num_steps is None else max(1, int(num_steps)))
        use_v2_fb = bool(getattr(loop_block, "use_feedback", False))
        use_sem_fb = bool(use_v2_fb and getattr(loop_block, "fb_sem_convs", None) is not None)
        is_rec_train = bool(vl_mod.training)

        h_curr = f0
        fb_maps: list[torch.Tensor] | None = None
        sem_fb_maps: list[torch.Tensor] | None = None
        rec_fb_maps: list[torch.Tensor] | None = None
        steps_pred: list[dict[str, torch.Tensor]] = []

        for step in range(k_steps):
            if isinstance(loop_block, SharedLoopBlock):
                h_loop = loop_block.forward_step(h_curr, f0, step=step, feedback=fb_maps, sem_feedback=sem_fb_maps)
            else:
                step_idx = min(step, len(loop_block.step_blocks) - 1)
                h_loop = loop_block.step_blocks[step_idx].forward_step(h_curr, f0, step=0)

            h_vl, t_mem, t_global = vl_mod.adapter.step_fuse(
                feats=h_loop,
                t_mem=t_mem,
                text_mask=mask,
                step=step,
                rec_feedback=rec_fb_maps,
                text_pooled=text_pooled,
            )

            # Frozen OVD objectness/semantics provide foreground prior and V2/V3 feedback
            sem_obj_t = head.forward_sem_obj(h_vl)
            rec_t = vl_mod.readout.forward_step(h_vl, t_global, obj_logits=sem_obj_t["obj_logits"])
            need_box = is_rec_train or (step == k_steps - 1)
            box_dist = head.forward_box(h_vl, f0=f0)["box_dist"] if need_box else None

            step_entry: dict[str, object] = {
                "feats": h_vl,
                "rec_logits": rec_t["rec_logits"],
                "rec_prob": rec_t["rec_prob"],
                "rec_emb": rec_t["rec_emb"],
                "query_emb": rec_t["query_emb"],
                "obj_logits": sem_obj_t["obj_logits"],
                "obj": sem_obj_t["obj"],
            }
            if box_dist is not None:
                step_entry["box_dist"] = box_dist
            steps_pred.append(step_entry)

            if step < k_steps - 1:
                rec_fb_maps = vl_mod.adapter.build_rec_feedback_maps(rec_t["rec_logits"], sem_obj_t["obj"], h_vl)
                if use_v2_fb:
                    cal_tau = getattr(head, "_calibrated_eff_tau", None)
                    eff_tau = cal_tau if cal_tau is not None else head.tau
                    fb_maps = self._build_feedback_maps(sem_obj_t, h_vl, eff_tau)
                    if use_sem_fb:
                        fb_protos = head.get_normalized_prototypes()
                        sem_fb_maps = loop_block.build_sem_feedback_maps(
                            sem_obj=sem_obj_t,
                            feats=h_vl,
                            protos=fb_protos,
                            tau=eff_tau,
                            text_proj=head.text_proj,
                        )
            h_curr = h_vl

        first_step = steps_pred[0]
        last_step = steps_pred[-1]
        exist_logit = vl_mod.readout.forward_existence(
            rec_logits_last=last_step["rec_logits"],
            rec_emb_last=last_step["rec_emb"],
            query_emb=last_step["query_emb"],
            rec_logits_first=first_step["rec_logits"] if k_steps >= 2 else None,
            obj_last=last_step["obj"],
        )
        exist_prob = torch.sigmoid(exist_logit.float()).to(dtype=exist_logit.dtype)
        rec_drift = (last_step["rec_prob"].float() - first_step["rec_prob"].float()).abs()

        out: dict[str, object] = {
            "mode": "rec",
            "feats": last_step["feats"],
            "f0": f0,
            "steps": steps_pred,
            "rec_logits": last_step["rec_logits"],
            "rec_prob": last_step["rec_prob"],
            "rec_logits_first": first_step["rec_logits"],
            "rec_drift": rec_drift,
            "exist_logit": exist_logit,
            "exist_prob": exist_prob,
            "t_global": t_global,
            "tau_rec": vl_mod.readout.tau,
        }
        if not is_rec_train:
            out["dbox"] = head.decode_boxes(last_step["box_dist"], last_step["feats"])
        return out


class OBBModel(DetectionModel):
    """YOLO Oriented Bounding Box (OBB) model.

    This class extends DetectionModel to handle oriented bounding box detection tasks, providing specialized loss
    computation for rotated object detection.

    Methods:
        __init__: Initialize YOLO OBB model.
        init_criterion: Initialize the loss criterion for OBB detection.

    Examples:
        Initialize an OBB model
        >>> model = OBBModel("yolo26n-obb.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolo26n-obb.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLO OBB model with given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the model."""
        native = E2ELoss(self, v8OBBLoss) if getattr(self, "end2end", False) else v8OBBLoss(self)
        return build_composite_criterion(self, native)


class SegmentationModel(DetectionModel):
    """YOLO segmentation model.

    This class extends DetectionModel to handle instance segmentation tasks, providing specialized loss computation for
    pixel-level object detection and segmentation.

    Methods:
        __init__: Initialize YOLO segmentation model.
        init_criterion: Initialize the loss criterion for segmentation.

    Examples:
        Initialize a segmentation model
        >>> model = SegmentationModel("yolo26n-seg.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolo26n-seg.yaml", ch=3, nc=None, verbose=True):
        """Initialize Ultralytics YOLO segmentation model with given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the SegmentationModel."""
        native = E2ELoss(self, v8SegmentationLoss) if getattr(self, "end2end", False) else v8SegmentationLoss(self)
        return build_composite_criterion(self, native)


class SemanticSegmentationModel(BaseModel):
    """YOLO semantic segmentation model.

    This class implements a semantic segmentation model that produces per-pixel class predictions. Unlike
    SegmentationModel (instance segmentation), this does not produce bounding boxes.

    Methods:
        __init__: Initialize the semantic segmentation model.
        init_criterion: Initialize the loss criterion for semantic segmentation.

    Examples:
        Initialize a semantic segmentation model
        >>> model = SemanticSegmentationModel("yolo26n-sem.yaml", ch=3, nc=19)
    """

    def __init__(self, cfg="yolo26n-sem.yaml", ch=3, nc=None, verbose=True):
        """Initialize the YOLO semantic segmentation model.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__()
        _initialize_yolo_model(self, cfg, ch, nc, verbose)

        # Build strides: track smallest spatial size across all layers to find the deepest
        # backbone stride (e.g. P5/32). Head input alone is insufficient: the FPN upsamples
        # P5 away before the head, but the encoder still requires inputs aligned to that
        # deepest stride or FPN concats fail on rounding mismatches.
        m = self.model[-1]
        if isinstance(m, SemanticSegment):
            s = 256
            self.model.eval()
            m.training = True  # get training output (stride-4)
            min_h = [s]

            def _record(_m, _inp, out, _h=min_h):
                if isinstance(out, torch.Tensor) and out.ndim == 4:
                    _h[0] = min(_h[0], out.shape[-2])

            hooks = [layer.register_forward_hook(_record) for layer in self.model]
            try:
                self.forward(torch.zeros(1, ch, s, s))
            finally:
                for h in hooks:
                    h.remove()
            m.stride = torch.tensor([s / min_h[0]], dtype=torch.float32)  # e.g., 256/8 = 32
            self.stride = m.stride
            self.model.train()
        else:
            self.stride = torch.Tensor([32])

        initialize_weights(self)
        if verbose:
            self.info()
            LOGGER.info("")

    def init_criterion(self):
        """Initialize the loss criterion for semantic segmentation."""
        return build_composite_criterion(self, SemanticSegmentationLoss(self))

    def _apply(self, fn):
        """Apply a function to all tensors in the model."""
        self = super()._apply(fn)
        m = self.model[-1]
        if isinstance(m, SemanticSegment):
            m.stride = fn(m.stride)
        return self


class PoseModel(DetectionModel):
    """YOLO pose model.

    This class extends DetectionModel to handle human pose estimation tasks, providing specialized loss computation for
    keypoint detection and pose estimation.

    Attributes:
        kpt_shape (tuple): Shape of keypoints data (num_keypoints, num_dimensions).

    Methods:
        __init__: Initialize YOLO pose model.
        init_criterion: Initialize the loss criterion for pose estimation.

    Examples:
        Initialize a pose model
        >>> model = PoseModel("yolo26n-pose.yaml", ch=3, nc=1, data_kpt_shape=(17, 3))
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolo26n-pose.yaml", ch=3, nc=None, data_kpt_shape=(None, None), verbose=True):
        """Initialize Ultralytics YOLO Pose model.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            data_kpt_shape (tuple): Shape of keypoints data.
            verbose (bool): Whether to display model information.
        """
        if not isinstance(cfg, dict):
            cfg = yaml_model_load(cfg)  # load model YAML
        if any(data_kpt_shape) and list(data_kpt_shape) != list(cfg["kpt_shape"]):
            LOGGER.info(f"Overriding model.yaml kpt_shape={cfg['kpt_shape']} with kpt_shape={data_kpt_shape}")
            cfg["kpt_shape"] = data_kpt_shape
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def init_criterion(self):
        """Initialize the loss criterion for the PoseModel."""
        loss = PoseLoss26 if self.end2end or isinstance(self.model[-1], Pose26) else v8PoseLoss
        native = E2ELoss(self, loss) if self.end2end else loss(self)
        return build_composite_criterion(self, native)


class MultiTaskModel(DetectionModel):
    """YOLO Multi-Task Vision Model.

    Simultaneously supports detection, segmentation, pose estimation,
    classification, depth estimation, and oriented bounding box detection
    in a single unified real-time architecture.

    MOT-inspired design:
    - MoT blocks in neck: token-level expert routing for adaptive features
    - TaskRouter: routes tokens to task-specific heads (ByteTracker-style)
    - Cross-task association: shared features across task branches

    Attributes:
        active_tasks (set[str]): Set of active task names.
        task_weights (dict[str, float]): Per-task loss weighting.

    Methods:
        __init__: Initialize the multi-task model.
        init_criterion: Initialize the combined multi-task loss.
        has_task: Check if a task is active.

    Examples:
        >>> model = MultiTaskModel("yolo26-master-mt-n.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor)  # returns (det, task_outputs)
    """

    def __init__(self, cfg="yolo26-master-mt-n.yaml", ch=3, nc=None, verbose=True):
        """Initialize the multi-task model.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Display model information.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        # Extract task config from YAML
        cfg_dict = self.yaml if isinstance(self.yaml, dict) else yaml_model_load(self.yaml)
        self.active_tasks = set(cfg_dict.get("tasks", ["detect", "segment", "pose"]))
        # Default training args (normally set by Model wrapper; needed for loss init)
        if not hasattr(self, "args"):
            from ultralytics.utils import IterableSimpleNamespace

            self.args = IterableSimpleNamespace(**DEFAULT_CFG_DICT)
        # Default task weights (can be overridden)
        self.task_weights = {
            "detect": 1.0,
            "segment": 0.5,
            "pose": 1.0,
            "classify": 0.3,
            "depth": 0.3,
            "normal": 0.3,
            "semantic": 0.5,
            "obb": 0.5,
        }

    def has_task(self, task: str) -> bool:
        """Check if a task is active in this model."""
        return task in self.active_tasks

    def init_criterion(self):
        """Initialize the combined multi-task loss criterion."""
        from ultralytics.utils.loss import MultiTaskLoss

        return build_composite_criterion(self, MultiTaskLoss(self))


class ClassificationModel(BaseModel):
    """YOLO classification model.

    This class implements the YOLO classification architecture for image classification tasks, providing model
    initialization, configuration, and output reshaping capabilities.

    Attributes:
        yaml (dict): Model configuration dictionary.
        model (torch.nn.Sequential): The neural network model.
        stride (torch.Tensor): Model stride values.
        names (dict): Class names dictionary.

    Methods:
        __init__: Initialize ClassificationModel.
        _from_yaml: Set model configurations and define architecture.
        reshape_outputs: Update model to specified class count.
        init_criterion: Initialize the loss criterion.

    Examples:
        Initialize a classification model
        >>> model = ClassificationModel("yolo26n-cls.yaml", ch=3, nc=1000)
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolo26n-cls.yaml", ch=3, nc=None, verbose=True):
        """Initialize ClassificationModel with YAML, channels, number of classes, verbose flag.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__()
        self._from_yaml(cfg, ch, nc, verbose)

    def _from_yaml(self, cfg, ch, nc, verbose):
        """Set Ultralytics YOLO model configurations and define the model architecture.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        self.yaml = cfg if isinstance(cfg, dict) else yaml_model_load(cfg)  # cfg dict

        # Define model
        ch = self.yaml["channels"] = self.yaml.get("channels", ch)  # input channels
        if nc and nc != self.yaml["nc"]:
            LOGGER.info(f"Overriding model.yaml nc={self.yaml['nc']} with nc={nc}")
            self.yaml["nc"] = nc  # override YAML value
        elif not nc and not self.yaml.get("nc", None):
            raise ValueError("nc not specified. Must specify nc in model.yaml or function arguments.")
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=ch, verbose=verbose)  # model, savelist
        self.stride = torch.Tensor([1])  # no stride constraints
        self.names = {i: f"{i}" for i in range(self.yaml["nc"])}  # default names dict
        self.info()

    @staticmethod
    def reshape_outputs(model, nc):
        """Update a TorchVision classification model to class count 'nc' if required.

        Args:
            model (torch.nn.Module): Model to update.
            nc (int): New number of classes.
        """
        name, m = list((model.model if hasattr(model, "model") else model).named_children())[-1]  # last module
        if isinstance(m, Classify):  # YOLO Classify() head
            if m.linear.out_features != nc:
                m.linear = torch.nn.Linear(m.linear.in_features, nc)
        elif isinstance(m, torch.nn.Linear):  # ResNet, EfficientNet
            if m.out_features != nc:
                setattr(model, name, torch.nn.Linear(m.in_features, nc))
        elif isinstance(m, torch.nn.Sequential):
            types = [type(x) for x in m]
            if torch.nn.Linear in types:
                i = len(types) - 1 - types[::-1].index(torch.nn.Linear)  # last torch.nn.Linear index
                if m[i].out_features != nc:
                    m[i] = torch.nn.Linear(m[i].in_features, nc)
            elif torch.nn.Conv2d in types:
                i = len(types) - 1 - types[::-1].index(torch.nn.Conv2d)  # last torch.nn.Conv2d index
                if m[i].out_channels != nc:
                    m[i] = torch.nn.Conv2d(
                        m[i].in_channels, nc, m[i].kernel_size, m[i].stride, bias=m[i].bias is not None
                    )

    def init_criterion(self):
        """Initialize the loss criterion for the ClassificationModel."""
        return build_composite_criterion(self, v8ClassificationLoss())


class RTDETRDetectionModel(DetectionModel):
    """RTDETR (Real-time DEtection and Tracking using Transformers) Detection Model class.

    This class is responsible for constructing the RTDETR architecture, defining loss functions, and facilitating both
    the training and inference processes. RTDETR is an object detection and tracking model that extends from the
    DetectionModel base class.

    Attributes:
        nc (int): Number of classes for detection.
        criterion (RTDETRDetectionLoss): Loss function for training.

    Methods:
        __init__: Initialize the RTDETRDetectionModel.
        init_criterion: Initialize the loss criterion.
        loss: Compute loss for training.
        predict: Perform forward pass through the model.

    Examples:
        Initialize an RTDETR model
        >>> model = RTDETRDetectionModel("rtdetr-l.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="rtdetr-l.yaml", ch=3, nc=None, verbose=True):
        """Initialize the RTDETRDetectionModel.

        Args:
            cfg (str | dict): Configuration file name or path.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Print additional information during initialization.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def _apply(self, fn):
        """Apply a function to all tensors in the model, including decoder anchors and valid mask.

        Args:
            fn (function): The function to apply to the model.

        Returns:
            (RTDETRDetectionModel): An updated RTDETRDetectionModel object.
        """
        self = super()._apply(fn)
        m = self.model[-1]
        m.anchors = fn(m.anchors)
        m.valid_mask = fn(m.valid_mask)
        return self

    def init_criterion(self):
        """Initialize the loss criterion for the RTDETRDetectionModel."""
        from ultralytics.models.utils.loss import RTDETRDetectionLoss

        return RTDETRDetectionLoss(nc=self.nc, use_vfl=True)

    def loss(self, batch, preds=None):
        """Compute the loss for the given batch of data.

        Args:
            batch (dict): Dictionary containing image and label data.
            preds (tuple, optional): Precomputed model predictions.

        Returns:
            (torch.Tensor): Total loss value.
            (torch.Tensor): Main three losses in a tensor.
        """
        if not hasattr(self, "criterion"):
            self.criterion = self.init_criterion()

        img = batch["img"]
        # NOTE: preprocess gt_bbox and gt_labels to list.
        bs = img.shape[0]
        batch_idx = batch["batch_idx"]
        gt_groups = [(batch_idx == i).sum().item() for i in range(bs)]
        targets = {
            "cls": batch["cls"].to(img.device, dtype=torch.long).view(-1),
            "bboxes": batch["bboxes"].to(device=img.device),
            "batch_idx": batch_idx.to(img.device, dtype=torch.long).view(-1),
            "gt_groups": gt_groups,
        }

        if preds is None:
            preds = self.predict(img, batch=targets)
        dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta = preds if self.training else preds[1]
        if dn_meta is None:
            dn_bboxes, dn_scores = None, None
        else:
            dn_bboxes, dec_bboxes = torch.split(dec_bboxes, dn_meta["dn_num_split"], dim=2)
            dn_scores, dec_scores = torch.split(dec_scores, dn_meta["dn_num_split"], dim=2)

        dec_bboxes = torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes])  # (7, bs, 300, 4)
        dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores])

        loss = self.criterion(
            (dec_bboxes, dec_scores), targets, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta
        )
        # NOTE: There are like 12 losses in RTDETR, backward with all losses but only show the main three losses.
        native_loss = sum(loss.values())
        native_items = torch.as_tensor(
            [loss[k].detach() for k in ["loss_giou", "loss_class", "loss_bbox"]], device=img.device
        )
        return compose_native_result(self, native_loss, native_items)

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False, embed=None):
        """Perform a forward pass through the model.

        Args:
            x (torch.Tensor): The input tensor.
            profile (bool): If True, profile the computation time for each layer.
            visualize (bool): If True, save feature maps for visualization.
            batch (dict, optional): Ground truth data for evaluation.
            augment (bool): If True, perform data augmentation during inference.
            embed (list, optional): A list of layer indices to return embeddings from.

        Returns:
            (torch.Tensor): Model's output tensor.
        """
        y, dt, embeddings = [], [], []  # outputs
        embed = frozenset(embed) if embed else {-1}
        max_idx = max(embed)
        for m in self.model[:-1]:  # except the head part
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)  # run
            y.append(x if m.i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if m.i in embed:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        head = self.model[-1]
        x = head([y[j] for j in head.f], batch)  # head inference
        return x


class WorldModel(DetectionModel):
    """YOLOv8 World Model.

    This class implements the YOLOv8 World model for open-vocabulary object detection, supporting text-based class
    specification and CLIP model integration for zero-shot detection capabilities.

    Attributes:
        txt_feats (torch.Tensor): Text feature embeddings for classes.
        clip_model (torch.nn.Module): CLIP model for text encoding.

    Methods:
        __init__: Initialize YOLOv8 world model.
        set_classes: Set classes for offline inference.
        get_text_pe: Get text positional embeddings.
        predict: Perform forward pass with text features.
        loss: Compute loss with text features.

    Examples:
        Initialize a world model
        >>> model = WorldModel("yolov8s-world.yaml", ch=3, nc=80)
        >>> model.set_classes(["person", "car", "bicycle"])
        >>> results = model.predict(image_tensor)
    """

    def __init__(self, cfg="yolov8s-world.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOv8 world model with given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        self.txt_feats = torch.randn(1, nc or 80, 512)  # features placeholder
        self.clip_model = None  # CLIP model placeholder
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def set_classes(self, text, batch=80, cache_clip_model=True):
        """Set classes in advance so that model could do offline-inference without clip model.

        Args:
            text (list[str]): List of class names.
            batch (int): Batch size for processing text tokens.
            cache_clip_model (bool): Whether to cache the CLIP model.
        """
        self.txt_feats = self.get_text_pe(text, batch=batch, cache_clip_model=cache_clip_model)
        self.model[-1].nc = len(text)

    def get_text_pe(self, text, batch=80, cache_clip_model=True):
        """Get text positional embeddings using the CLIP model.

        Args:
            text (list[str]): List of class names.
            batch (int): Batch size for processing text tokens.
            cache_clip_model (bool): Whether to cache the CLIP model.

        Returns:
            (torch.Tensor): Text positional embeddings.
        """
        from ultralytics.nn.text_model import build_text_model

        device = next(self.model.parameters()).device
        if not getattr(self, "clip_model", None) and cache_clip_model:
            # For backwards compatibility of models lacking clip_model attribute
            self.clip_model = build_text_model("clip:ViT-B/32", device=device)
        model = self.clip_model if cache_clip_model else build_text_model("clip:ViT-B/32", device=device)
        text_token = model.tokenize(text)
        txt_feats = [model.encode_text(token).detach() for token in text_token.split(batch)]
        txt_feats = txt_feats[0] if len(txt_feats) == 1 else torch.cat(txt_feats, dim=0)
        return txt_feats.reshape(-1, len(text), txt_feats.shape[-1])

    def predict(self, x, profile=False, visualize=False, txt_feats=None, augment=False, embed=None):
        """Perform a forward pass through the model.

        Args:
            x (torch.Tensor): The input tensor.
            profile (bool): If True, profile the computation time for each layer.
            visualize (bool): If True, save feature maps for visualization.
            txt_feats (torch.Tensor, optional): The text features, use it if it's given.
            augment (bool): If True, perform data augmentation during inference.
            embed (list, optional): A list of layer indices to return embeddings from.

        Returns:
            (torch.Tensor): Model's output tensor.
        """
        txt_feats = (self.txt_feats if txt_feats is None else txt_feats).to(device=x.device, dtype=x.dtype)
        if txt_feats.shape[0] != x.shape[0] or self.model[-1].export:
            txt_feats = txt_feats.expand(x.shape[0], -1, -1)
        ori_txt_feats = txt_feats.clone()
        y, dt, embeddings = [], [], []  # outputs
        embed = frozenset(embed) if embed else {-1}
        max_idx = max(embed)
        for m in self.model:  # except the head part
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            if isinstance(m, C2fAttn):
                x = m(x, txt_feats)
            elif isinstance(m, WorldDetect):
                x = m(x, ori_txt_feats)
            elif isinstance(m, ImagePoolingAttn):
                txt_feats = m(x, txt_feats)
            else:
                x = m(x)  # run

            y.append(x if m.i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if m.i in embed:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def loss(self, batch, preds=None):
        """Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Predictions.
        """
        if not hasattr(self, "criterion"):
            self.criterion = self.init_criterion()

        if preds is None:
            preds = self.forward(batch["img"], txt_feats=batch["txt_feats"])
        return self.criterion(preds, batch)


class _P1TextRouterCriterion:
    """Compose a native YOLOE loss with one raw, single-consumption MoT aux term."""

    def __init__(self, model, native_criterion):
        self.model = model
        self.native_criterion = native_criterion

    @property
    def updates(self) -> int:
        return int(getattr(self.native_criterion, "updates", 0))

    @updates.setter
    def updates(self, value: int) -> None:
        setattr(self.native_criterion, "updates", int(value))

    def __getattr__(self, name):
        if name in {"model", "native_criterion"}:
            raise AttributeError(name)
        return getattr(self.native_criterion, name)

    def __call__(self, preds, batch):
        native_loss, native_items = self.native_criterion(preds, batch)
        from ultralytics.nn.modules.routing_protocol import collect_aux_loss

        aux = collect_aux_loss(
            self.model,
            device=native_loss.device,
            include_kinds=("mot",),
            return_value_scalars=False,
        )
        self.model._last_mixture_aux_loss = aux.detach()
        if native_loss.ndim == 0:
            total = native_loss + aux
        else:
            flat = native_loss.reshape(-1)
            total = torch.cat((flat[:1] + aux, flat[1:])).reshape_as(native_loss)
        if isinstance(native_items, torch.Tensor):
            items = torch.cat((native_items.reshape(-1), aux.detach().reshape(1)))
        elif isinstance(native_items, (list, tuple)):
            values = [*native_items, aux.detach()]
            items = type(native_items)(values) if isinstance(native_items, tuple) else values
        else:
            items = native_items
        return total, items

    def update(self) -> None:
        update = getattr(self.native_criterion, "update", None)
        if callable(update):
            update()


class YOLOEModel(DetectionModel):
    """YOLOE detection model.

    This class implements the YOLOE architecture for efficient object detection with text and visual prompts, supporting
    both prompt-based and prompt-free inference modes.

    Attributes:
        pe (torch.Tensor): Prompt embeddings for classes.
        clip_model (torch.nn.Module): CLIP model for text encoding.

    Methods:
        __init__: Initialize YOLOE model.
        get_text_pe: Get text positional embeddings.
        get_visual_pe: Get visual embeddings.
        set_vocab: Set vocabulary for prompt-free model.
        get_vocab: Get fused vocabulary layer.
        set_classes: Set classes for offline inference.
        get_cls_pe: Get class positional embeddings.
        predict: Perform forward pass with prompts.
        loss: Compute loss with prompts.

    Examples:
        Initialize a YOLOE model
        >>> model = YOLOEModel("yoloe-v8s.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor, tpe=text_embeddings)
    """

    def __init__(self, cfg="yoloe-v8s.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOE model with given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self.text_model = self.yaml.get("text_model", "mobileclip:blt")
        # P1's adapter is intentionally created only after the released
        # checkpoint has loaded.  Keeping it outside ``self.model`` preserves
        # every YOLOE ModuleList index and released state-dict key.
        self._p5_text_router: TextConditionedMoT | None = None
        self._p5_text_router_enabled = False
        self._p1_core_frozen = False
        self._p1_core_parameter_states = None
        self._p1_core_training = None

    @property
    def p5_text_router_enabled(self) -> bool:
        """Whether the explicit P5 text-conditioned runtime adapter is active."""

        return bool(
            getattr(self, "_p5_text_router_enabled", False) and getattr(self, "_p5_text_router", None) is not None
        )

    @property
    def p5_text_router(self) -> TextConditionedMoT | None:
        """Return the optional P5 adapter without changing its enabled state."""

        return getattr(self, "_p5_text_router", None)

    def train(self, mode: bool = True):
        """Set adapter mode while keeping the released OVD core frozen and eval-only."""

        super().train(mode)
        if getattr(self, "_p1_core_frozen", False):
            self.model.eval()
            if isinstance(getattr(self, "clip_model", None), nn.Module):
                self.clip_model.eval()
            if self._p5_text_router is not None:
                self._p5_text_router.train(mode)
        return self

    def _freeze_p1_core(self) -> None:
        """Freeze the released YOLOE core and keep its stateful layers in eval mode."""

        if not self._p1_core_frozen:
            modules = [self.model]
            if isinstance(getattr(self, "clip_model", None), nn.Module):
                modules.append(self.clip_model)
            self._p1_core_parameter_states = [
                (parameter, parameter.requires_grad) for module in modules for parameter in module.parameters()
            ]
            self._p1_core_training = self.model.training
        self.model.requires_grad_(False)
        self.model.eval()
        if isinstance(getattr(self, "clip_model", None), nn.Module):
            self.clip_model.requires_grad_(False)
            self.clip_model.eval()
        self._p1_core_frozen = True

    def p5_text_router_parameters(self):
        """Return only enabled adapter parameters for an optimizer parameter group."""

        if not self.p5_text_router_enabled:
            return ()
        return tuple(parameter for parameter in self._p5_text_router.parameters() if parameter.requires_grad)

    def _p5_channels(self) -> int:
        """Infer the last detector feature width without changing the model graph."""

        head = self.model[-1]
        if not isinstance(head, YOLOEDetect) or not head.cv2:
            raise TypeError("P5 text router requires an unfused YOLOEDetect head")
        first_conv = head.cv2[-1][0]
        channels = getattr(getattr(first_conv, "conv", None), "in_channels", None)
        if channels is None:
            raise RuntimeError("unable to infer YOLOEDetect P5 feature channels")
        return int(channels)

    def enable_p5_text_router(
        self,
        *,
        text_dim: int = 512,
        hidden_dim: int = 64,
        balance_loss_coeff: float = 0.01,
    ) -> TextConditionedMoT:
        """Enable a two-expert P5 adapter after loading a released checkpoint.

        The adapter is registered as an additive model attribute rather than a
        YAML layer.  This keeps the released ``self.model`` indices and keys
        unchanged while making the new parameters visible to optimizers and
        checkpoints once explicitly enabled.
        """

        head = self.model[-1]
        if not isinstance(head, YOLOEDetect):
            raise TypeError("P5 text router requires a YOLOEDetect head")
        if head.is_fused or not hasattr(head, "reprta") or isinstance(head.reprta, nn.Identity):
            raise RuntimeError("P5 text router requires the released YOLOEDetect head to remain unfused")

        channels = self._p5_channels()
        adapter = self._p5_text_router
        if adapter is None:
            adapter = TextConditionedMoT(
                channels,
                channels,
                text_dim=text_dim,
                hidden_dim=hidden_dim,
                balance_loss_coeff=balance_loss_coeff,
            )
            parameter = next(self.parameters())
            self._p5_text_router = adapter.to(device=parameter.device, dtype=parameter.dtype)
        elif (
            adapter.text_dim != int(text_dim)
            or adapter.hidden_dim != int(hidden_dim)
            or adapter.balance_loss_coeff != float(balance_loss_coeff)
        ):
            raise ValueError("existing P5 text router configuration does not match the requested configuration")

        self._p5_text_router_enabled = True
        self._freeze_p1_core()
        self._p5_text_router.train(self.training)
        # A criterion built while the adapter was disabled has no routed
        # collector.  Rebuild it lazily on the first enabled loss call.
        if hasattr(self, "criterion"):
            self.criterion = None
        return adapter

    def disable_p5_text_router(self) -> None:
        """Disable the adapter while retaining its additive checkpoint state."""

        self._p5_text_router_enabled = False
        if self._p1_core_frozen:
            for parameter, requires_grad in self._p1_core_parameter_states or ():
                parameter.requires_grad_(requires_grad)
            if self._p1_core_training is not None:
                self.model.train(self._p1_core_training)
            self._p1_core_frozen = False
            self._p1_core_parameter_states = None
            self._p1_core_training = None
        if hasattr(self, "criterion"):
            self.criterion = None

    def _apply_p5_text_router(self, features, router_condition):
        """Apply the optional adapter to only the P5 tensor before YOLOEDetect."""

        if not self.p5_text_router_enabled:
            return features
        if not isinstance(features, list) or len(features) < 1:
            raise ValueError("YOLOE P5 text router expects the detector feature list")
        features[-1] = self._p5_text_router(features[-1], condition=router_condition)
        return features

    def load(self, weights, verbose=True):
        """Load weights and preserve released segmentation checkpoint execution semantics when fully shared."""
        source = weights["model"] if isinstance(weights, dict) else weights
        super().load(weights, verbose=verbose)
        migrated = self._migrate_released_segmentation_execution_semantics(source)
        if verbose and migrated:
            LOGGER.info(f"Migrated released YOLOE segmentation execution semantics: {', '.join(migrated)}")

    def init_criterion(self):
        """Build the native loss, using raw single-consumption aux when P1 is enabled."""

        if not self.p5_text_router_enabled:
            return super().init_criterion()
        native = E2ELoss(self) if getattr(self, "end2end", False) else v8DetectionLoss(self)
        return _P1TextRouterCriterion(self, native)

    def _migrate_released_segmentation_execution_semantics(self, source):
        """Migrate non-state SPPF activation metadata for fully shared released segmentation sources only."""
        if isinstance(self, YOLOESegModel) or not isinstance(source, YOLOESegModel):
            return ()

        migrated = []
        for index, (source_layer, target_layer) in enumerate(zip(source.model, self.model)):
            if type(source_layer) is not SPPF or type(target_layer) is not SPPF:
                continue
            if type(source_layer.cv1) is not type(target_layer.cv1):
                continue
            source_state, target_state = source_layer.state_dict(), target_layer.state_dict()
            if source_state.keys() != target_state.keys() or any(
                source_value.shape != target_state[name].shape or not torch.equal(source_value, target_state[name])
                for name, source_value in source_state.items()
            ):
                continue
            if not isinstance(source_layer.cv1.act, nn.SiLU) or not isinstance(target_layer.cv1.act, nn.Identity):
                continue
            target_layer.cv1.act = deepcopy(source_layer.cv1.act)
            migrated.append(f"model.{index}.cv1.act")
        return tuple(migrated)

    @smart_inference_mode()
    def get_text_pe(self, text, batch=80, cache_clip_model=False, without_reprta=False):
        """Get text positional embeddings using the CLIP model.

        Args:
            text (list[str]): List of class names.
            batch (int): Batch size for processing text tokens.
            cache_clip_model (bool): Whether to cache the CLIP model.
            without_reprta (bool): Whether to return text embeddings without reprta module processing.

        Returns:
            (torch.Tensor): Text positional embeddings.
        """
        from ultralytics.nn.text_model import build_text_model

        device = next(self.model.parameters()).device
        if not getattr(self, "clip_model", None) and cache_clip_model:
            # For backwards compatibility of models lacking clip_model attribute
            self.clip_model = build_text_model(getattr(self, "text_model", "mobileclip:blt"), device=device)

        model = (
            self.clip_model
            if cache_clip_model
            else build_text_model(getattr(self, "text_model", "mobileclip:blt"), device=device)
        )
        if getattr(self, "_p1_core_frozen", False):
            model.eval()
            model.requires_grad_(False)
        text_token = model.tokenize(text)
        txt_feats = [model.encode_text(token).detach() for token in text_token.split(batch)]
        txt_feats = txt_feats[0] if len(txt_feats) == 1 else torch.cat(txt_feats, dim=0)
        txt_feats = txt_feats.reshape(-1, len(text), txt_feats.shape[-1])
        if without_reprta:
            return txt_feats

        head = self.model[-1]
        assert isinstance(head, YOLOEDetect)
        return head.get_tpe(txt_feats)  # run auxiliary text head

    @smart_inference_mode()
    def get_visual_pe(self, img, visual):
        """Get visual positional embeddings.

        Args:
            img (torch.Tensor): Input image tensor.
            visual (torch.Tensor): Visual features.

        Returns:
            (torch.Tensor): Visual positional embeddings.
        """
        return self(img, vpe=visual, return_vpe=True)

    def set_vocab(self, vocab, names):
        """Set vocabulary for the prompt-free model.

        Args:
            vocab (nn.ModuleList): List of vocabulary items.
            names (list[str]): List of class names.
        """
        assert not self.training
        head = self.model[-1]
        assert isinstance(head, YOLOEDetect)

        # Cache anchors for head
        device = next(self.parameters()).device
        self(torch.zeros(1, 3, self.args["imgsz"], self.args["imgsz"], device=device))  # warmup

        cv3 = getattr(head, "one2one_cv3", head.cv3)
        cv2 = getattr(head, "one2one_cv2", head.cv2)

        # re-parameterization for prompt-free model
        self.model[-1].lrpc = nn.ModuleList(
            LRPCHead(cls, pf[-1], loc[-1], enabled=i != 2) for i, (cls, pf, loc) in enumerate(zip(vocab, cv3, cv2))
        )
        for loc_head, cls_head in zip(head.cv2, head.cv3):
            assert isinstance(loc_head, nn.Sequential)
            assert isinstance(cls_head, nn.Sequential)
            del loc_head[-1]
            del cls_head[-1]
        self.model[-1].nc = len(names)
        self.names = check_class_names(names)

    def get_vocab(self, names):
        """Get fused vocabulary layer from the model.

        Args:
            names (list[str]): List of class names.

        Returns:
            (nn.ModuleList): List of vocabulary modules.
        """
        assert not self.training
        head = self.model[-1]
        assert isinstance(head, YOLOEDetect)
        assert not head.is_fused

        tpe = self.get_text_pe(names)
        self.set_classes(names, tpe)
        device = next(self.model.parameters()).device
        head.fuse(self.pe.to(device))  # fuse prompt embeddings to classify head

        cv3 = getattr(head, "one2one_cv3", head.cv3)
        vocab = nn.ModuleList()
        for cls_head in cv3:
            assert isinstance(cls_head, nn.Sequential)
            vocab.append(cls_head[-1])
        return vocab

    def set_classes(self, names, embeddings):
        """Set classes in advance so that model could do offline-inference without clip model.

        Args:
            names (list[str]): List of class names.
            embeddings (torch.Tensor): Embeddings tensor.
        """
        assert not hasattr(self.model[-1], "lrpc"), (
            "Prompt-free model does not support setting classes. Please try with Text/Visual prompt models."
        )
        assert embeddings.ndim == 3
        self.pe = embeddings
        self.model[-1].nc = len(names)
        self.names = check_class_names(names)
        # Publish class text embeddings to TSMoE's semantic router. BaseModel.forward
        # only forwards `self.txt_feats` into set_route_context(); YOLOEModel used to
        # leave it unset, so the router ran vision-only in both train and eval.
        # Opt-in env keeps every legacy checkpoint's behaviour byte-for-byte intact.
        if os.environ.get("YOLO_TSMOE_ROUTE_CONTEXT", "") == "1":
            self.txt_feats = embeddings

    def get_cls_pe(self, tpe, vpe):
        """Get class positional embeddings.

        Args:
            tpe (torch.Tensor | None): Text positional embeddings.
            vpe (torch.Tensor | None): Visual positional embeddings.

        Returns:
            (torch.Tensor): Class positional embeddings.
        """
        all_pe = []
        if tpe is not None:
            assert tpe.ndim == 3
            all_pe.append(tpe)
        if vpe is not None:
            assert vpe.ndim == 3
            all_pe.append(vpe)
        if not all_pe:
            all_pe.append(getattr(self, "pe", torch.zeros(1, 80, 512)))
        return torch.cat(all_pe, dim=1)

    def predict(
        self,
        x,
        profile=False,
        visualize=False,
        tpe=None,
        augment=False,
        embed=None,
        vpe=None,
        return_vpe=False,
        router_condition=None,
    ):
        """Perform a forward pass through the model.

        Args:
            x (torch.Tensor): The input tensor.
            profile (bool): If True, profile the computation time for each layer.
            visualize (bool): If True, save feature maps for visualization.
            tpe (torch.Tensor, optional): Text positional embeddings.
            augment (bool): If True, perform data augmentation during inference.
            embed (list, optional): A list of layer indices to return embeddings from.
            vpe (torch.Tensor, optional): Visual positional embeddings.
            return_vpe (bool): If True, return visual positional embeddings.
            router_condition (torch.Tensor, optional): Detached prompt-derived condition for the P5 adapter.

        Returns:
            (torch.Tensor): Model's output tensor.
        """
        if self.training:
            from ultralytics.nn.modules.moe._common import MOE_LOSS_REGISTRY, _MOE_LOSS_REGISTRY_LOCK
            from ultralytics.nn.modules.routing_protocol import reset_routing_runtime_state

            with _MOE_LOSS_REGISTRY_LOCK:
                MOE_LOSS_REGISTRY.clear()
            reset_routing_runtime_state(self)

        y, dt, embeddings = [], [], []  # outputs
        b = x.shape[0]
        embed = frozenset(embed) if embed else {-1}
        max_idx = max(embed)
        for m in self.model:  # except the head part
            if m.f != -1:  # if not from previous layer
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]  # from earlier layers
            if profile:
                self._profile_one_layer(m, x, dt)
            if isinstance(m, YOLOEDetect):
                vpe = m.get_vpe(x, vpe) if vpe is not None else None
                if return_vpe:
                    assert vpe is not None
                    assert not self.training
                    return vpe
                x = self._apply_p5_text_router(x, router_condition)
                cls_pe = self.get_cls_pe(m.get_tpe(tpe), vpe).to(device=x[0].device, dtype=x[0].dtype)
                if cls_pe.shape[0] != b or m.export:
                    cls_pe = cls_pe.expand(b, -1, -1)
                x.append(cls_pe)  # adding cls embedding
            x = m(x)  # run

            y.append(x if m.i in self.save else None)  # save output
            if visualize:
                feature_visualization(x, m.type, m.i, save_dir=visualize)
            if m.i in embed:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))  # flatten
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def loss(self, batch, preds=None):
        """Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Predictions.
        """
        if getattr(self, "criterion", None) is None:
            from ultralytics.utils.loss import TVPDetectLoss

            visual_prompt = batch.get("visuals", None) is not None  # TODO
            if self.p5_text_router_enabled:
                if visual_prompt:
                    native = E2ELoss(self, TVPDetectLoss) if getattr(self, "end2end", False) else TVPDetectLoss(self)
                else:
                    native = E2ELoss(self) if getattr(self, "end2end", False) else v8DetectionLoss(self)
                self.criterion = _P1TextRouterCriterion(self, native)
            else:
                self.criterion = (
                    build_composite_criterion(
                        self,
                        E2ELoss(self, TVPDetectLoss) if getattr(self, "end2end", False) else TVPDetectLoss(self),
                    )
                    if visual_prompt
                    else self.init_criterion()
                )
        if preds is None:
            preds = self.forward(
                batch["img"],
                tpe=None if "visuals" in batch else batch.get("txt_feats", None),
                vpe=batch.get("visuals", None),
                router_condition=batch.get("router_condition", None),
            )
        from ultralytics.nn.modules.routing_protocol import clear_aux_records

        try:
            return self.criterion(preds, batch)
        finally:
            # A YOLOE override bypasses BaseModel._predict_once, so clear the
            # canonical record after the criterion consumes this forward.  The
            # next training forward will pre-clear again before publishing.
            clear_aux_records()


class YOLOESegModel(YOLOEModel, SegmentationModel):
    """YOLOE segmentation model.

    This class extends YOLOEModel to handle instance segmentation tasks with text and visual prompts, providing
    specialized loss computation for pixel-level object detection and segmentation.

    Methods:
        __init__: Initialize YOLOE segmentation model.
        loss: Compute loss with prompts for segmentation.

    Examples:
        Initialize a YOLOE segmentation model
        >>> model = YOLOESegModel("yoloe-v8s-seg.yaml", ch=3, nc=80)
        >>> results = model.predict(image_tensor, tpe=text_embeddings)
    """

    def __init__(self, cfg="yoloe-v8s-seg.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOE segmentation model with given config and parameters.

        Args:
            cfg (str | dict): Model configuration file path or dictionary.
            ch (int): Number of input channels.
            nc (int, optional): Number of classes.
            verbose (bool): Whether to display model information.
        """
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)

    def loss(self, batch, preds=None):
        """Compute loss.

        Args:
            batch (dict): Batch to compute loss on.
            preds (torch.Tensor | list[torch.Tensor], optional): Predictions.
        """
        if not hasattr(self, "criterion"):
            from ultralytics.utils.loss import TVPSegmentLoss

            visual_prompt = batch.get("visuals", None) is not None  # TODO
            self.criterion = (
                build_composite_criterion(
                    self,
                    E2ELoss(self, TVPSegmentLoss) if getattr(self, "end2end", False) else TVPSegmentLoss(self),
                )
                if visual_prompt
                else self.init_criterion()
            )

        return super().loss(batch, preds)


class Ensemble(torch.nn.ModuleList):
    """Ensemble of models.

    This class allows combining multiple YOLO models into an ensemble for improved performance through model averaging
    or other ensemble techniques.

    Methods:
        __init__: Initialize an ensemble of models.
        forward: Generate predictions from all models in the ensemble.

    Examples:
        Create an ensemble of models
        >>> ensemble = Ensemble()
        >>> ensemble.append(model1)
        >>> ensemble.append(model2)
        >>> results = ensemble(image_tensor)
    """

    def __init__(self):
        """Initialize an ensemble of models."""
        super().__init__()

    def forward(self, x, augment=False, profile=False, visualize=False):
        """Run ensemble forward pass and concatenate predictions from all models.

        Args:
            x (torch.Tensor): Input tensor.
            augment (bool): Whether to augment the input.
            profile (bool): Whether to profile the model.
            visualize (bool): Whether to visualize the features.

        Returns:
            (torch.Tensor): Concatenated predictions from all models.
            (None): Always None for ensemble inference.
        """
        y = [module(x, augment, profile, visualize)[0] for module in self]
        # y = torch.stack(y).max(0)[0]  # max ensemble
        # y = torch.stack(y).mean(0)  # mean ensemble
        y = torch.cat(y, 2)  # nms ensemble, y shape(B, HW, C*num_models)
        return y, None  # inference, train output


# Functions ------------------------------------------------------------------------------------------------------------


@contextlib.contextmanager
def temporary_modules(modules=None, attributes=None):
    """Context manager for temporarily adding or modifying modules in Python's module cache (`sys.modules`).

    This function can be used to change the module paths during runtime. It's useful when refactoring code, where you've
    moved a module from one location to another, but you still want to support the old import paths for backwards
    compatibility.

    Args:
        modules (dict, optional): A dictionary mapping old module paths to new module paths.
        attributes (dict, optional): A dictionary mapping old module attributes to new module attributes.

    Examples:
        >>> with temporary_modules({"old.module": "new.module"}, {"old.module.attribute": "new.module.attribute"}):
        >>> import old.module  # this will now import new.module
        >>> from old.module import attribute  # this will now import new.module.attribute

    Notes:
        The changes are only in effect inside the context manager and are undone once the context manager exits.
        Be aware that directly manipulating `sys.modules` can lead to unpredictable results, especially in larger
        applications or libraries. Use this function with caution.
    """
    if modules is None:
        modules = {}
    if attributes is None:
        attributes = {}
    import sys
    from importlib import import_module

    try:
        # Set attributes in sys.modules under their old name
        for old, new in attributes.items():
            old_module, old_attr = old.rsplit(".", 1)
            new_module, new_attr = new.rsplit(".", 1)
            setattr(import_module(old_module), old_attr, getattr(import_module(new_module), new_attr))

        # Set modules in sys.modules under their old name
        for old, new in modules.items():
            sys.modules[old] = import_module(new)

        yield
    finally:
        # Remove the temporary module paths
        for old in modules:
            if old in sys.modules:
                del sys.modules[old]


class _SafeLoad:
    """Opt-in restricted checkpoint loading: reconstruct only known model classes (`weights_only=True` plus an
    allow-list) and build models without `eval()`.

    Enabled per-process by the `ULTRALYTICS_SAFE_LOAD` env flag, or per-call by `torch_safe_load(..., safe_only=True)`.
    Default loading (flag off) is unchanged.
    """

    # Restricted loading reconstructs allow-listed classes via the torch.serialization.safe_globals context manager,
    # added in torch 2.5. On older torch it is unavailable, so restricted loading degrades to a standard load there.
    SUPPORTED = hasattr(torch.serialization, "safe_globals")
    _globals = None  # cached allow-list, built once
    _local = threading.local()  # per-thread flag set while a weights_only load is in progress

    @classmethod
    def restricted(cls):
        """Whether model construction should use the no-eval, known-layer path (env flag or an in-progress load)."""
        return cls.SUPPORTED and (SAFE_LOAD or getattr(cls._local, "active", False))

    @classmethod
    @contextlib.contextmanager
    def loading(cls):
        """Load with `weights_only=True`: scope the allow-list to this load and mark the thread restricted, so a
        checkpoint that reaches model construction (parse_model) also uses the no-eval, known-layer path.
        """
        if cls._globals is None:
            cls._globals = cls._build()
        cls._local.active = True
        try:
            with torch.serialization.safe_globals(cls._globals):
                yield
        finally:
            cls._local.active = False

    @staticmethod
    def activation(act):
        """Resolve a model-yaml `activation` spec to a `torch.nn` module instance without `eval()`.

        Accepts only the documented `[torch.]nn.<Class>(literal args)` shape (e.g. `nn.SiLU()`,
        `torch.nn.LeakyReLU(0.1)`) with literal arguments, and rejects anything else.
        """
        import ast

        try:
            call = ast.parse(act.strip(), mode="eval").body
            assert isinstance(call, ast.Call)
            attrs = []
            node = call.func
            while isinstance(node, ast.Attribute):  # unwind e.g. torch.nn.SiLU -> ["SiLU","nn","torch"]
                attrs.append(node.attr)
                node = node.value
            assert isinstance(node, ast.Name)
            attrs.append(node.id)  # e.g. ["SiLU", "nn"] or ["SiLU", "nn", "torch"]
            assert attrs[1:] in (["nn"], ["nn", "torch"]), "activation must be a torch.nn class"
            klass = getattr(nn, attrs[0])
            assert isinstance(klass, type) and issubclass(klass, nn.Module)
            args = [ast.literal_eval(a) for a in call.args]
            kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
            return klass(*args, **kwargs)
        except Exception as e:
            raise TypeError(
                emojis(f"ERROR ❌️ unsupported activation '{act}' blocked during restricted model load.")
            ) from e

    @classmethod
    def _build(cls):
        """Auto-discover `nn.Module` subclasses across `torch.nn` and the ultralytics model families, registered under
        every namespace path they are reachable from (covering re-exports such as `block.RealNVP` as
        `head.RealNVP`), plus torchvision transforms and legacy aliases.

        Returns:
            (list): Items for `torch.serialization.safe_globals` — classes and `(obj, "module.Name")` aliases.
        """
        import enum
        import importlib
        import inspect
        import pathlib
        import pkgutil

        import torch.nn.modules as torch_nn

        import ultralytics.nn.modules as ul_nn
        import ultralytics.nn.tasks as ul_tasks

        allow = []

        def _scan(pkg):
            mods = [pkg]
            if hasattr(pkg, "__path__"):  # package: include all submodules
                for info in pkgutil.iter_modules(pkg.__path__, f"{pkg.__name__}."):
                    try:
                        mods.append(importlib.import_module(info.name))
                    except Exception:  # optional/oddball submodule — skip
                        continue
            for mod in mods:
                for name, klass in inspect.getmembers(mod, inspect.isclass):
                    if issubclass(klass, nn.Module):
                        # Register under the path the class is reachable from — matches how a checkpoint pickled it.
                        allow.append((klass, f"{mod.__name__}.{name}"))

        _scan(torch_nn)  # PyTorch nn modules
        _scan(ul_nn)  # ultralytics block/conv/head/transformer
        _scan(ul_tasks)  # ultralytics task models

        # Non-nn.Module data globals in official checkpoints, incl. the pre-8.0.44 `ultralytics.yolo.utils` path.
        allow.append(IterableSimpleNamespace)
        allow.append((IterableSimpleNamespace, "ultralytics.yolo.utils.IterableSimpleNamespace"))

        # Classification preprocessing transforms.
        try:
            import torchvision.transforms.transforms as tvt
            from torchvision.transforms.functional import InterpolationMode

            allow += [tvt.Compose, tvt.Normalize, tvt.Resize, tvt.CenterCrop, tvt.ToTensor, InterpolationMode]
        except ImportError:
            pass

        # Legacy/cross-platform aliases (pickled paths with no current class namespace), mirroring temporary_modules().
        from ultralytics.utils.loss import E2EDetectLoss

        def _getattr(obj, name):  # ckpts pickle `Detect.forward` and `InterpolationMode.BILINEAR` via getattr
            if isinstance(obj, type) and not name.startswith("__") and issubclass(obj, (nn.Module, enum.Enum)):
                return getattr(obj, name)
            raise pickle.UnpicklingError(f"unsafe getattr({obj!r}, {name!r}) blocked during restricted model load")

        allow += [
            (nn.Identity, "ultralytics.nn.modules.block.Silence"),  # YOLOv9e
            (DetectionModel, "ultralytics.nn.tasks.YOLOv10DetectionModel"),  # YOLOv10
            (E2EDetectLoss, "ultralytics.utils.loss.v10DetectLoss"),  # YOLOv10
            (_getattr, "builtins.getattr"),  # non-det YOLOv8, YOLO11 ckpts (restrict to nn.Module attrs)
        ]
        if WINDOWS:
            allow += [
                pathlib.WindowsPath,
                (pathlib.WindowsPath, "pathlib.WindowsPath"),
                (pathlib.WindowsPath, "pathlib.PosixPath"),
                (pathlib.WindowsPath, f"{pathlib.PosixPath.__module__}.{pathlib.PosixPath.__qualname__}"),
            ]
        else:
            allow += [
                pathlib.PosixPath,
                (pathlib.PosixPath, "pathlib.PosixPath"),
                (pathlib.PosixPath, "pathlib.WindowsPath"),
                (pathlib.PosixPath, f"{pathlib.WindowsPath.__module__}.{pathlib.WindowsPath.__qualname__}"),
            ]
        return allow


def torch_safe_load(weight, safe_only=None):
    """Attempt to load a PyTorch model with the torch.load() function. If a ModuleNotFoundError is raised, it catches
    the error, logs a warning message, and attempts to install the missing module via the check_requirements()
    function. After installation, the function again attempts to load the model using torch.load().

    Args:
        weight (str | Path): The file path of the PyTorch model.
        safe_only (bool, optional): Load with `torch.load(weights_only=True)`, reconstructing only the known
            Ultralytics/torch model classes on the allow-list. Defaults to the `ULTRALYTICS_SAFE_LOAD` environment
            variable (off), so standard usage is unchanged; set the env to opt in.

    Returns:
        (dict): The loaded model checkpoint.
        (str): The loaded filename.

    Examples:
        >>> from ultralytics.nn.tasks import torch_safe_load
        >>> ckpt, file = torch_safe_load("path/to/best.pt", safe_only=True)
    """
    from ultralytics.utils.downloads import GITHUB_ASSETS_NAMES, attempt_download_asset

    if safe_only is None:
        safe_only = SAFE_LOAD
    if safe_only and not _SafeLoad.SUPPORTED:
        safe_only = False
    check_suffix(file=weight, suffix=".pt")
    file = attempt_download_asset(weight)  # search online if missing locally

    def _load():
        with temporary_modules(
            modules={
                "ultralytics.yolo.utils": "ultralytics.utils",
                "ultralytics.yolo.v8": "ultralytics.models.yolo",
                "ultralytics.yolo.data": "ultralytics.data",
            },
            attributes={
                "ultralytics.nn.modules.block.Silence": "torch.nn.Identity",  # YOLOv9e
                "ultralytics.nn.tasks.YOLOv10DetectionModel": "ultralytics.nn.tasks.DetectionModel",  # YOLOv10
                "ultralytics.utils.loss.v10DetectLoss": "ultralytics.utils.loss.E2EDetectLoss",  # YOLOv10
                # resolve cross-platform pathlib pickle incompatibility
                **(
                    {"pathlib.PosixPath": "pathlib.WindowsPath"}
                    if WINDOWS
                    else {"pathlib.WindowsPath": "pathlib.PosixPath"}
                ),
            },
        ):
            if safe_only:
                with _SafeLoad.loading():  # weights_only load scoped to the known-class allow-list
                    return torch_load(file, map_location="cpu", weights_only=True)
            return torch_load(file, map_location="cpu")

    try:
        ckpt = _load()

    except RuntimeError as e:
        # Recover only a corrupt cached official asset requested by bare name; never touch user-supplied paths.
        name = Path(str(weight)).name
        if "PytorchStreamReader" not in str(e) or str(weight) != name or name not in GITHUB_ASSETS_NAMES:
            raise
        LOGGER.warning(f"Corrupt cache {file}, re-downloading {weight}...")
        Path(file).unlink(missing_ok=True)
        file = attempt_download_asset(weight)
        ckpt = _load()

    except ModuleNotFoundError as e:  # e.name is missing module name
        if e.name in {"models", "models.yolo", "models.common", "models.experimental"}:
            raise TypeError(
                emojis(
                    f"ERROR ❌️ {weight} appears to be an Ultralytics YOLOv5 model originally trained "
                    f"with https://github.com/ultralytics/yolov5. This model is NOT forwards compatible with "
                    f"YOLOv8 at https://github.com/ultralytics/ultralytics."
                    f"\nRecommend fixes are to train a new model using the latest 'ultralytics' package or to "
                    f"run a command with an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
                )
            ) from e
        elif e.name == "numpy._core":
            raise ModuleNotFoundError(
                emojis(
                    f"ERROR ❌️ {weight} requires numpy>=1.26.1, however numpy=={__import__('numpy').__version__} is installed."
                )
            ) from e
        elif e.name and e.name.startswith("ultralytics."):
            raise ModuleNotFoundError(
                emojis(
                    f"ERROR ❌️ {weight} requires missing Ultralytics module '{e.name}'. "
                    "Train a new model using the latest 'ultralytics' package or run a command with an official "
                    "Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
                )
            ) from e
        if safe_only:
            # Under weights_only loading, do not auto-install a module named by the checkpoint or fall back to a
            # weights_only=False reload.
            raise
        LOGGER.warning(
            f"{weight} appears to require '{e.name}', which is not in Ultralytics requirements."
            f"\nAutoInstall will run now for '{e.name}' but this feature will be removed in the future."
            f"\nRecommend fixes are to train a new model using the latest 'ultralytics' package or to "
            f"run a command with an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
        )
        check_requirements(e.name)  # install missing module
        ckpt = torch_load(file, map_location="cpu")

    except pickle.UnpicklingError as e:
        # weights_only=True encountered a global outside the allow-list. The default (weights_only=False) path can also
        # raise this for a corrupt or legacy file, so re-raise verbatim there to preserve existing behavior.
        if not safe_only:
            raise
        raise TypeError(
            emojis(
                f"ERROR ❌️ {weight} references types outside the supported Ultralytics checkpoint format. "
                f"Use an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
            )
        ) from e

    if not isinstance(ckpt, dict):
        # File is likely a YOLO instance saved with i.e. torch.save(model, "saved_model.pt")
        LOGGER.warning(
            f"The file '{weight}' appears to be improperly saved or formatted. "
            f"For optimal results, use model.save('filename.pt') to correctly save YOLO models."
        )
        ckpt = {"model": ckpt.model}

    return ckpt, file


def load_checkpoint(weight, device=None, inplace=True, fuse=False):
    """Load single model weights.

    Args:
        weight (str | Path): Model weight path.
        device (torch.device, optional): Device to load model to.
        inplace (bool): Whether to do inplace operations.
        fuse (bool): Whether to fuse model.

    Returns:
        (torch.nn.Module): Loaded model.
        (dict): Model checkpoint dictionary.
    """
    if str(weight).lower().startswith(REMOTE_FILE_PREFIXES):
        weight = check_file(weight, download_dir=SETTINGS["weights_dir"])
    ckpt, weight = torch_safe_load(weight)  # load ckpt
    args = {**DEFAULT_CFG_DICT, **(ckpt.get("train_args", {}))}  # combine model and default args, preferring model args
    candidate = ckpt.get("ema") or ckpt.get("model")
    if not isinstance(candidate, torch.nn.Module):
        raise TypeError(
            emojis(
                f"ERROR ❌️ {weight} references types outside the supported Ultralytics checkpoint format. "
                f"Use an official Ultralytics model, i.e. 'yolo predict model=yolo26n.pt'"
            )
        )
    model = candidate.float()  # FP32 model

    # Model compatibility updates
    model.args = args  # attach args to model
    model.pt_path = str(weight)  # attach *.pt file path to model as string (avoids WindowsPath pickle issues)
    model.task = getattr(model, "task", guess_model_task(model))
    if not hasattr(model, "stride"):
        model.stride = torch.tensor([32.0])

    model = (model.fuse() if fuse and hasattr(model, "fuse") else model).eval().to(device)  # model in eval mode

    # Module updates
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = inplace
        elif isinstance(m, torch.nn.Upsample) and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None  # torch 1.11.0 compatibility

    # Return model and ckpt
    return model, ckpt


def parse_model(d, ch, verbose=True):
    """Parse a YOLO model.yaml dictionary into a PyTorch model.

    Args:
        d (dict): Model dictionary.
        ch (int): Input channels.
        verbose (bool): Whether to print model details.

    Returns:
        (torch.nn.Sequential): PyTorch model.
        (list): Sorted list of layer indices whose outputs need to be saved.
    """
    import ast

    # Scope named shared-expert pools to this model build.
    SharedExpertMoE.reset_shared_pools()

    # Args
    legacy = True  # backward compatibility for v3/v5/v8/v9 models
    max_channels = float("inf")
    nc, act, scales, end2end = (d.get(x) for x in ("nc", "activation", "scales", "end2end"))
    reg_max = d.get("reg_max", 16)
    depth, width, kpt_shape = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
    scale = d.get("scale")
    if scales:
        if not scale:
            scale = next(iter(scales.keys()))
            LOGGER.warning(f"no model scale passed. Assuming scale='{scale}'.")
        depth, width, max_channels = scales[scale]

    restricted = _SafeLoad.restricted()
    if act:
        # redefine default activation, i.e. Conv.default_act = torch.nn.SiLU(). Under restricted loading, resolve the
        # spec without eval() (see _SafeLoad.activation).
        Conv.default_act = _SafeLoad.activation(act) if restricted else eval(act)
        if verbose:
            LOGGER.info(f"{colorstr('activation:')} {act}")  # print

    if verbose:
        LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")
    ch = [ch]
    layers, save, c2 = [], [], ch[-1]  # layers, savelist, ch out
    base_modules = frozenset(
        {
            Classify,
            Conv,
            ConvTranspose,
            GhostConv,
            Bottleneck,
            GhostBottleneck,
            SPP,
            SPPF,
            C2fPSA,
            C2PSA,
            DWConv,
            Focus,
            BottleneckCSP,
            C1,
            C2,
            C2f,
            C3k2,
            C3k2MoE,
            C3k2TSMoE,
            RepNCSPELAN4,
            ELAN1,
            ADown,
            AConv,
            SPPELAN,
            C2fAttn,
            C3,
            C3TR,
            C3Ghost,
            torch.nn.ConvTranspose2d,
            DWConvTranspose2d,
            C3x,
            RepC3,
            PSA,
            SCDown,
            C2fCIB,
            A2C2f,
        }
    )
    repeat_modules = frozenset(  # modules with 'repeat' arguments
        {
            BottleneckCSP,
            C1,
            C2,
            C2f,
            C3k2,
            C3k2MoE,
            C3k2TSMoE,
            C2fAttn,
            C3,
            C3TR,
            C3Ghost,
            C3x,
            RepC3,
            C2fPSA,
            C2fCIB,
            C2PSA,
            A2C2f,
        }
    )
    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):  # from, number, module, args
        m = (
            getattr(torch.nn, m[3:])
            if m.startswith("nn.")
            else getattr(__import__("torchvision").ops, m[16:])
            if m.startswith("torchvision.ops.")
            else globals()[m]
            if m in globals()
            else get_mixture_module(m)
        )  # get module
        if restricted and not (isinstance(m, type) and issubclass(m, torch.nn.Module)):
            # Under restricted loading, only known model layers may be named here.
            raise TypeError(emojis(f"ERROR ❌️ module '{m}' is not a permitted model layer under restricted loading."))
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    args[j] = locals()[a] if a in locals() else ast.literal_eval(a)
        yaml_args = deepcopy(args)
        n = n_ = max(round(n * depth), 1) if n > 1 else n  # depth gain
        if m in base_modules:
            c1, c2 = ch[f], args[0]
            if c2 != nc:  # if c2 != nc (e.g., Classify() output)
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            if m is C2fAttn:  # set 1) embed channels and 2) num heads
                args[1] = make_divisible(min(args[1], max_channels // 2) * width, 8)
                args[2] = int(max(round(min(args[2], max_channels // 2 // 32)) * width, 1) if args[2] > 1 else args[2])

            args = [c1, c2, *args[1:]]
            if m in repeat_modules:
                args.insert(2, n)  # number of repeats
                n = 1
            if m in {C3k2, C3k2MoE, C3k2TSMoE}:  # for M/L/X sizes
                legacy = False
                if scale in "mlx":
                    args[3] = True
            if m is A2C2f:
                legacy = False
                if scale in "lx":  # for L/X sizes
                    args.extend((True, 1.2))
            if m is C2fCIB:
                legacy = False
        elif m in MIXTURE_BASE_MODULES:
            args, c2, n, mixture_legacy_false = adapt_mixture_args(
                m,
                f,
                ch,
                args,
                n,
                nc=nc,
                width=width,
                max_channels=max_channels,
            )
            if mixture_legacy_false:
                legacy = False
        elif m is AIFI:
            args = [ch[f], *args]
        elif m in frozenset({HGStem, HGBlock}):
            c1, cm, c2 = ch[f], args[0], args[1]
            args = [c1, cm, c2, *args[2:]]
            if m is HGBlock:
                args.insert(4, n)  # number of repeats
                n = 1
        elif m is ResNetLayer:
            c2 = args[1] if args[3] else args[1] * 4
        elif m is torch.nn.BatchNorm2d:
            args = [ch[f]]
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m in frozenset(
            {
                Detect,
                WorldDetect,
                YOLOEDetect,
                Segment,
                Segment26,
                YOLOESegment,
                YOLOESegment26,
                Pose,
                Pose26,
                OBB,
                OBB26,
                MultiTaskHead,
            }
        ):
            if m is MultiTaskHead:
                # MultiTaskHead(nc, ch, tasks, nm, npr, kpt_shape, depth_bins, semantic_nc, reg_max, end2end, use_task_router)
                args = [
                    args[0],  # nc
                    [ch[x] for x in f],  # ch (feature map channels)
                    d.get("tasks", ["detect"]),  # tasks
                    d.get("nm", 32),  # nm
                    d.get("npr", 256),  # npr
                    d.get("kpt_shape", [17, 3]),  # kpt_shape
                    d.get("depth_bins", 80),  # depth_bins
                    d.get("semantic_nc", 0),  # semantic_nc
                    reg_max,  # reg_max
                    end2end,  # end2end
                    d.get("use_task_router", True),  # use_task_router
                ]
                m.legacy = False
            else:
                args.extend([reg_max, end2end, [ch[x] for x in f]])
                if m is Segment or m is YOLOESegment or m is Segment26 or m is YOLOESegment26:
                    args[2] = make_divisible(min(args[2], max_channels) * width, 8)
                if m in {
                    Detect,
                    YOLOEDetect,
                    Segment,
                    Segment26,
                    YOLOESegment,
                    YOLOESegment26,
                    Pose,
                    Pose26,
                    OBB,
                    OBB26,
                }:
                    m.legacy = legacy
        elif m is SemanticSegment:
            args.append([ch[x] for x in f])  # nc, ch tuple
        elif m in (MobileCLIP2Backbone, RADIOPreludeBackbone):
            c2 = [int(args[1])] * 3
        elif m in (SharedLoopBlock, UnsharedLoopBlock):
            in_ch = [ch[x] for x in f] if isinstance(f, list) else ch[f]
            c2 = [int(args[0])] * len(in_ch)
            args.append(in_ch)
        elif m is OpenCodaHead:
            in_ch = [ch[x] for x in f] if isinstance(f, list) else ch[f]
            if isinstance(in_ch, int):
                in_ch = [in_ch]
            args.append(in_ch)
            c2 = in_ch
        elif m is v10Detect:
            args.append([ch[x] for x in f])
        elif m is ImagePoolingAttn:
            args.insert(1, [ch[x] for x in f])  # channels as second arg
        elif m is RTDETRDecoder:  # special case, channels arg must be passed in index 1
            args.insert(1, [ch[x] for x in f])
        elif m is CBLinear:
            c2 = args[0]
            c1 = ch[f]
            args = [c1, c2, *args[1:]]
        elif m is CBFuse:
            c2 = ch[f[-1]]
        elif m in frozenset({TorchVision, Index}):
            c2 = args[0]
            c1 = ch[f]
            args = [*args[1:]]
        else:
            c2 = ch[f]

        m_ = torch.nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)  # module
        finalize_mixture_module(m_, m, yaml_args, d)
        t = str(m)[8:-2].replace("__main__.", "")  # module type
        m_.np = sum(x.numel() for x in m_.parameters())  # number params
        m_.i, m_.f, m_.type = i, f, t  # attach index, 'from' index, type
        if verbose:
            LOGGER.info(f"{i:>3}{f!s:>20}{n_:>3}{m_.np:10.0f}  {t:<45}{args!s:<30}")  # print
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)  # append to savelist
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    model = torch.nn.Sequential(*layers)
    SharedExpertMoE.reset_shared_pools()
    return model, sorted(save)


def yaml_model_load(path):
    """Load a YOLO model from a YAML file.

    Args:
        path (str | Path): Path to the YAML file.

    Returns:
        (dict): Model dictionary.
    """
    path = Path(path)
    # Test matrices may pass a cached absolute path for a repository YAML
    # (for example ``~/.ultralytics/weights/yolo26-master-mt-n.yaml``).
    # Resolve that basename against the source tree before applying the
    # scale-unification rule below; YAML configs are repository assets, not
    # downloadable model weights.
    if path.is_absolute() and not path.exists():
        local_path = check_yaml(path.name, hard=False)
        if local_path:
            path = Path(local_path)
    if path.stem in (f"yolov{d}{x}6" for x in "nsmlx" for d in (5, 8)):
        new_stem = re.sub(r"(\d+)([nslmx])6(.+)?$", r"\1\2-p6\3", path.stem)
        LOGGER.warning(f"Ultralytics YOLO P6 models now use -p6 suffix. Renaming {path.stem} to {new_stem}.")
        path = path.with_name(new_stem + path.suffix)

    unified_path = re.sub(r"(\d+)([nslmx])(.+)?$", r"\1\3", str(path))  # i.e. yolov8x.yaml -> yolov8.yaml
    yaml_file = check_yaml(unified_path, hard=False) or check_yaml(path)
    d = YAML.load(yaml_file)  # model dict
    d["scale"] = guess_model_scale(path)
    d["yaml_file"] = str(path)
    return d


def guess_model_scale(model_path):
    """Extract the size character n, s, m, l, or x of the model's scale from the model path.

    Args:
        model_path (str | Path): The path to the YOLO model's YAML file.

    Returns:
        (str): The size character of the model's scale (n, s, m, l, or x), or empty string if not found.
    """
    try:
        return re.search(r"yolo(e-)?[v]?\d+([nslmx])", Path(model_path).stem).group(2)
    except AttributeError:
        return ""


def guess_model_task(model):
    """Guess the task of a PyTorch model from its architecture or configuration.

    Args:
        model (torch.nn.Module | dict | str | Path): PyTorch model, model configuration dict, or model file path.

    Returns:
        (str): Task of the model ('detect', 'segment', 'classify', 'pose', 'obb', 'semantic').
    """

    def cfg2task(cfg):
        """Guess from YAML dictionary."""
        m = cfg["head"][-1][-2].lower()  # output module name
        if m in {"classify", "classifier", "cls", "fc"}:
            return "classify"
        if "detect" in m:
            return "detect"
        if "semanticsegment" in m:
            return "semantic"
        if "segment" in m:
            return "segment"
        if "pose" in m:
            return "pose"
        if "obb" in m:
            return "obb"
        if "multitask" in m:
            return "multitask"

    # Guess from model cfg
    if isinstance(model, dict):
        with contextlib.suppress(Exception):
            return cfg2task(model)
    # Guess from PyTorch model
    if isinstance(model, torch.nn.Module):  # PyTorch model
        for x in "model.args", "model.model.args", "model.model.model.args":
            with contextlib.suppress(Exception):
                return eval(x)["task"]  # nosec B307: safe eval of known attribute paths
        for x in "model.yaml", "model.model.yaml", "model.model.model.yaml":
            with contextlib.suppress(Exception):
                return cfg2task(eval(x))  # nosec B307: safe eval of known attribute paths
        for m in model.modules():
            if isinstance(m, SemanticSegment):
                return "semantic"
            elif isinstance(m, (Segment, YOLOESegment)):
                return "segment"
            elif isinstance(m, Classify):
                return "classify"
            elif isinstance(m, Pose):
                return "pose"
            elif isinstance(m, OBB):
                return "obb"
            elif isinstance(m, (Detect, WorldDetect, YOLOEDetect, v10Detect)):
                return "detect"

    # Guess from model filename
    if isinstance(model, (str, Path)):
        model = Path(model)
        if "-sem" in model.stem or "semantic" in model.parts:
            return "semantic"
        elif "-seg" in model.stem or "segment" in model.parts:
            return "segment"
        elif "-cls" in model.stem or "classify" in model.parts:
            return "classify"
        elif "-pose" in model.stem or "pose" in model.parts:
            return "pose"
        elif "-obb" in model.stem or "obb" in model.parts:
            return "obb"
        elif "detect" in model.parts:
            return "detect"

    # Unable to determine task from model
    LOGGER.warning(
        "Unable to automatically guess model task, assuming 'task=detect'. "
        "Explicitly define task for your model, i.e. 'task=detect', 'segment', 'classify', 'pose', 'obb' or 'semantic'."
    )
    return "detect"  # assume detect
