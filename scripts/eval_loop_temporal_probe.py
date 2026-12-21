#!/usr/bin/env python3
"""Zero-training Temporal-Loop (T-Loop) streaming probe for YOLO-Master-Loop.

Evaluates a frozen Mode A/B ``LoopDetectionModel`` checkpoint on either:
  1. A real video file (``.mp4`` / ``.avi`` / ``.mov``) via ``--video``, OR
  2. A directory of ordered frames via ``--frames-dir``, OR
  3. A synthetic jitter/pan sequence built from a single image via ``--image`` (smoke test).

Compares **Static K=2** vs **T-Loop adaptive K (with motion-gated state & scene-cut reset)**
and reports ``mean_jitter_px``, ``flicker_rate``, ``avg_k``, and ``num_scene_cuts``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.ops

from ultralytics.nn.modules.t_loop import TemporalLoopAdapter, TemporalState, compute_box_jitter
from ultralytics.nn.tasks import LoopDetectionModel
from ultralytics.utils.ops import xywh2xyxy


def _letterbox_bgr(img: np.ndarray, imgsz: int) -> torch.Tensor:
    h, w = img.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().unsqueeze(0).float() / 255.0


def _load_frames(
    video: Path | None, frames_dir: Path | None, image: Path | None, max_frames: int
) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    if video is not None:
        cap = cv2.VideoCapture(str(video))
        while len(frames) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
    elif frames_dir is not None:
        paths = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for p in paths[:max_frames]:
            fr = cv2.imread(str(p))
            if fr is not None:
                frames.append(fr)
    elif image is not None:
        base = cv2.imread(str(image))
        if base is None:
            raise FileNotFoundError(f"Could not read image: {image}")
        h, w = base.shape[:2]
        for t in range(max_frames):
            dx = int(round(4.0 * np.sin(t * 0.4)))
            dy = int(round(2.0 * np.cos(t * 0.3)))
            mat = np.float32([[1, 0, dx], [0, 1, dy]])
            frames.append(cv2.warpAffine(base, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101))
    else:
        raise ValueError("Provide one of --video, --frames-dir, or --image.")
    return frames


@torch.no_grad()
def _extract_boxes(out: dict, score_thr: float = 0.25, iou_thr: float = 0.60) -> tuple[torch.Tensor, torch.Tensor]:
    boxes = xywh2xyxy(out["dbox"].float().transpose(1, 2))[0]  # [N, 4]
    obj = out["obj_last"].float()[0]  # [N]
    probs = torch.sigmoid(out["sim_last"].float()[0])  # [N, Nc]
    cls_score, cls_idx = probs.max(dim=-1)
    scores = obj.clamp_min(1e-6).sqrt() * cls_score
    mask = scores >= score_thr
    if not mask.any():
        return boxes.new_zeros((0, 4)), scores.new_zeros((0,))
    sel_b, sel_s, sel_c = boxes[mask], scores[mask], cls_idx[mask]
    keep = torchvision.ops.batched_nms(sel_b, sel_s, sel_c, iou_thr)[:300]
    return sel_b[keep], sel_s[keep]


def main() -> None:
    """CLI entrypoint for zero-training T-Loop temporal stability probe."""
    parser = argparse.ArgumentParser(description="Zero-training Temporal-Loop probe.")
    parser.add_argument("--cfg", type=str, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--text-prototypes", type=Path, required=True)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--score-thr", type=float, default=0.25)
    parser.add_argument("--max-alpha", type=float, default=0.55)
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    proto_blob = torch.load(args.text_prototypes, map_location="cpu", weights_only=False)
    text_emb = proto_blob["embeddings"].float()

    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = ckpt.get("ema") or ckpt.get("model") or ckpt
    sd = {k: v for k, v in sd.items() if not k.startswith("criterion.")}
    proto_key = next(k for k in sd if k.endswith(".prototypes"))
    src_nc = int(sd[proto_key].shape[0])

    model = LoopDetectionModel(args.cfg, nc=src_nc, verbose=False)
    model.load_state_dict(sd, strict=False)
    model.model[-1].set_text_prototypes(text_emb)
    model.to(device).eval()

    frames = _load_frames(args.video, args.frames_dir, args.image, args.max_frames)
    if len(frames) < 2:
        raise RuntimeError(f"Need at least 2 frames, got {len(frames)}.")

    # 1. Baseline: independent per-frame K=2
    base_boxes, base_scores = [], []
    t0 = time.time()
    model.set_loop_steps(2)
    with torch.no_grad():
        for fr in frames:
            inp = _letterbox_bgr(fr, args.imgsz).to(device)
            out = model(inp)
            b, s = _extract_boxes(out, score_thr=args.score_thr)
            base_boxes.append(b)
            base_scores.append(s)
    base_elapsed = time.time() - t0
    base_metrics = compute_box_jitter(base_boxes, base_scores, score_thr=args.score_thr)

    # 2. Temporal-Loop adaptive K (using backbone feature motion score + scene-cut reset)
    backbone = model.model[0]
    channels = [int(c) for c in model.model[1].channels_list] if hasattr(model.model[1], "channels_list") else [256, 512, 1024]
    adapter = TemporalLoopAdapter(channels_list=channels, max_alpha=args.max_alpha).to(device).eval()
    state = TemporalState()

    tloop_boxes, tloop_scores, k_list = [], [], []
    t1 = time.time()
    with torch.no_grad():
        for fr in frames:
            inp = _letterbox_bgr(fr, args.imgsz).to(device)
            f0 = backbone(inp)
            motion = adapter.compute_motion_score(f0, state.pyramids)
            is_cut = state.pyramids is not None and motion >= adapter.scene_cut_thr
            if is_cut:
                state.reset()
            rec_k = adapter.recommend_loop_steps(motion, is_scene_cut=is_cut)
            k_list.append(rec_k)
            model.set_loop_steps(rec_k)
            out = model(inp)
            b, s = _extract_boxes(out, score_thr=args.score_thr)
            tloop_boxes.append(b)
            tloop_scores.append(s)
            adapter.update_state(state, f0)
    tloop_elapsed = time.time() - t1
    tloop_metrics = compute_box_jitter(tloop_boxes, tloop_scores, score_thr=args.score_thr)

    result = {
        "num_frames": len(frames),
        "baseline_k2": {
            **base_metrics,
            "avg_k": 2.0,
            "elapsed_s": round(base_elapsed, 3),
            "fps": round(len(frames) / max(base_elapsed, 1e-6), 2),
        },
        "t_loop_adaptive_k": {
            **tloop_metrics,
            "avg_k": round(float(sum(k_list) / len(k_list)), 3),
            "num_scene_cuts": state.num_resets,
            "elapsed_s": round(tloop_elapsed, 3),
            "fps": round(len(frames) / max(tloop_elapsed, 1e-6), 2),
        },
    }
    print(json.dumps(result, indent=2))
    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
