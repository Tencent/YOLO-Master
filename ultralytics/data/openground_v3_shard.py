"""OpenGround-v3 sharded dataset & soft-weight label prototype.

Replaces millions of loose image/label files + Ultralytics ``labels.cache`` scans with
sequential tar shards (JPEG bytes + 6-column soft-weighted labels ``cls cx cy w h weight``)
and a compact manifest index (Parquet when ``pyarrow`` is installed, else JSONL).

Zero ``os.stat()`` loops and zero ``labels.cache`` rebuilds at training startup.
"""

from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np


def parse_soft_label_lines(text: str, default_weight: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse 5-column or 6-column YOLO label text into ``(cls, bboxes_xywh, soft_weights)``.

    Args:
        text (str): Label file contents. Each non-empty line is either
            ``cls cx cy w h`` (5 cols, assigned ``default_weight``) or
            ``cls cx cy w h weight`` (6 cols, soft confidence weight in ``(0, 1]``).
        default_weight (float): Weight assigned to legacy 5-column human/hard labels.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]:
            - ``cls``: ``[M]`` ``int64`` class indices.
            - ``bboxes``: ``[M, 4]`` ``float32`` normalized ``cx, cy, w, h`` clipped to ``[0, 1]``.
            - ``weights``: ``[M]`` ``float32`` soft weights clipped to ``[0, 1]``.
    """
    cls_rows: list[int] = []
    box_rows: list[list[float]] = []
    wt_rows: list[float] = []

    for raw in text.splitlines():
        parts = raw.split()
        if len(parts) not in (5, 6):
            continue
        c = int(float(parts[0]))
        cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        if w <= 0.0 or h <= 0.0:
            continue
        wt = float(parts[5]) if len(parts) == 6 else float(default_weight)
        wt = max(0.0, min(1.0, wt))
        if wt <= 0.0:
            continue
        cls_rows.append(c)
        box_rows.append([max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy)), min(1.0, w), min(1.0, h)])
        wt_rows.append(wt)

    if not cls_rows:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    return (
        np.asarray(cls_rows, dtype=np.int64),
        np.asarray(box_rows, dtype=np.float32),
        np.asarray(wt_rows, dtype=np.float32),
    )


def format_soft_label_lines(cls: np.ndarray, bboxes: np.ndarray, weights: np.ndarray | None = None) -> str:
    """Serialize ``(cls, bboxes_xywh, soft_weights)`` back to 6-column YOLO label text."""
    n = int(len(cls))
    if n == 0:
        return ""
    wts = np.ones((n,), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
    lines = []
    for i in range(n):
        x, y, w, h = bboxes[i]
        lines.append(f"{int(cls[i])} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {float(wts[i]):.4f}")
    return "\n".join(lines) + "\n"


def compute_soft_pseudo_weight(
    obj_score: float,
    obj_drop_thr: float = 0.10,
    obj_full_thr: float = 0.35,
    min_weight: float = 0.20,
    max_weight: float = 0.85,
) -> float:
    """Map detector objectness score to a continuous soft pseudo-label weight.

    Recovers medium-confidence rare/small objects in ``[obj_drop_thr, obj_full_thr]``
    that hard-thresholding (e.g., ``obj_min=0.18``) previously dropped completely.
    """
    if obj_score < obj_drop_thr:
        return 0.0
    if obj_score >= obj_full_thr:
        return float(max_weight)
    frac = (float(obj_score) - float(obj_drop_thr)) / max(float(obj_full_thr) - float(obj_drop_thr), 1e-6)
    return float(min_weight + frac * (max_weight - min_weight))


@dataclass
class ShardSample:
    """Single sample decoded from an OpenGround-v3 tar shard."""

    key: str
    img_bytes: bytes
    img_ext: str
    cls: np.ndarray
    bboxes: np.ndarray
    weights: np.ndarray
    meta: dict[str, Any]


def write_tar_shard(shard_path: Path, samples: list[tuple[str, bytes, str, str, dict[str, Any] | None]]) -> dict[str, Any]:
    """Write a sequence of ``(key, img_bytes, img_ext, label_txt, meta)`` tuples to a tar shard.

    Returns a compact summary dict suitable for a shard manifest index.
    """
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    n_boxes = 0
    with tarfile.open(shard_path, "w") as tf:
        for key, img_bytes, img_ext, label_txt, meta in samples:
            ext = img_ext.lstrip(".") or "jpg"
            im_info = tarfile.TarInfo(name=f"{key}.{ext}")
            im_info.size = len(img_bytes)
            tf.addfile(im_info, io.BytesIO(img_bytes))

            lbl_bytes = label_txt.encode("utf-8")
            lb_info = tarfile.TarInfo(name=f"{key}.txt")
            lb_info.size = len(lbl_bytes)
            tf.addfile(lb_info, io.BytesIO(lbl_bytes))
            if label_txt.strip():
                n_boxes += sum(1 for ln in label_txt.splitlines() if ln.strip())

            if meta is not None:
                m_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
                m_info = tarfile.TarInfo(name=f"{key}.json")
                m_info.size = len(m_bytes)
                tf.addfile(m_info, io.BytesIO(m_bytes))

    return {
        "shard": str(shard_path),
        "num_samples": len(samples),
        "num_boxes": n_boxes,
        "bytes": int(shard_path.stat().st_size),
    }


def iter_tar_shard(shard_path: Path, default_weight: float = 1.0) -> Iterator[ShardSample]:
    """Stream ``ShardSample`` items sequentially from an OpenGround-v3 tar shard."""
    cur_key: str | None = None
    cur_img: bytes = b""
    cur_ext: str = "jpg"
    cur_lbl: str = ""
    cur_meta: dict[str, Any] = {}

    def _emit() -> ShardSample:
        assert cur_key is not None
        cls, bboxes, weights = parse_soft_label_lines(cur_lbl, default_weight=default_weight)
        return ShardSample(
            key=cur_key,
            img_bytes=cur_img,
            img_ext=cur_ext,
            cls=cls,
            bboxes=bboxes,
            weights=weights,
            meta=cur_meta,
        )

    with tarfile.open(shard_path, "r") as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name
            if "." not in name:
                continue
            key, ext = name.rsplit(".", 1)
            if cur_key is not None and key != cur_key:
                yield _emit()
                cur_img, cur_ext, cur_lbl, cur_meta = b"", "jpg", "", {}
            cur_key = key
            fobj = tf.extractfile(member)
            data = fobj.read() if fobj is not None else b""
            ext_l = ext.lower()
            if ext_l == "txt":
                cur_lbl = data.decode("utf-8", errors="ignore")
            elif ext_l == "json":
                try:
                    cur_meta = json.loads(data.decode("utf-8"))
                except json.JSONDecodeError:
                    cur_meta = {}
            else:
                cur_img = data
                cur_ext = ext_l

    if cur_key is not None:
        yield _emit()


def save_shard_manifest(manifest_path: Path, entries: list[dict[str, Any]]) -> Path:
    """Save shard manifest as Parquet when ``pyarrow`` is available and path ends in ``.parquet``, else JSONL."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.suffix.lower() == ".parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pa.Table.from_pylist(entries)
            pq.write_table(table, str(manifest_path))
            return manifest_path
        except ImportError:
            manifest_path = manifest_path.with_suffix(".jsonl")

    with manifest_path.open("w", encoding="utf-8") as f:
        for row in entries:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest_path


def load_shard_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """Load shard manifest entries from Parquet or JSONL."""
    if manifest_path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(str(manifest_path)).to_pylist()
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _letterbox_decode(
    img_bytes: bytes,
    imgsz: int,
    bboxes: np.ndarray,
    hflip_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Decode JPEG/PNG bytes, letterbox-resize to ``imgsz x imgsz``, and remap normalized ``cx,cy,w,h``."""
    import cv2

    buf = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    h0, w0 = img.shape[:2]
    if h0 <= 0 or w0 <= 0:
        return None

    r = float(imgsz) / max(float(h0), float(w0))
    new_w = max(1, int(round(w0 * r)))
    new_h = max(1, int(round(h0 * r)))
    if (new_w, new_h) != (w0, h0):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_x = (imgsz - new_w) // 2
    pad_y = (imgsz - new_h) // 2
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = img

    boxes_out = bboxes.copy().astype(np.float32) if len(bboxes) else np.zeros((0, 4), dtype=np.float32)
    if len(boxes_out):
        scale_x = float(new_w) / float(imgsz)
        scale_y = float(new_h) / float(imgsz)
        off_x = float(pad_x) / float(imgsz)
        off_y = float(pad_y) / float(imgsz)
        boxes_out[:, 0] = boxes_out[:, 0] * scale_x + off_x
        boxes_out[:, 1] = boxes_out[:, 1] * scale_y + off_y
        boxes_out[:, 2] = boxes_out[:, 2] * scale_x
        boxes_out[:, 3] = boxes_out[:, 3] * scale_y
        np.clip(boxes_out, 0.0, 1.0, out=boxes_out)

    if hflip_prob > 0.0 and (rng.random() if rng is not None else np.random.random()) < hflip_prob:
        canvas = np.ascontiguousarray(canvas[:, ::-1, :])
        if len(boxes_out):
            boxes_out[:, 0] = 1.0 - boxes_out[:, 0]

    # BGR -> RGB, HWC -> CHW (uint8 to minimize worker IPC bandwidth)
    rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
    return rgb, boxes_out


def openground_v3_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate ``OpenGroundV3ShardDataset`` samples into the Ultralytics/OpenLoopLoss batch dict."""
    import torch

    imgs = torch.stack([torch.from_numpy(item["img"]) for item in batch], dim=0)
    batch_idx_list = []
    cls_list = []
    box_list = []
    wt_list = []
    for i, item in enumerate(batch):
        n = int(len(item["cls"]))
        if n == 0:
            continue
        batch_idx_list.append(torch.full((n,), float(i), dtype=torch.float32))
        cls_list.append(torch.from_numpy(item["cls"]).float().view(n, 1))
        box_list.append(torch.from_numpy(item["bboxes"]).float())
        wt_list.append(torch.from_numpy(item["weights"]).float())

    if batch_idx_list:
        batch_idx = torch.cat(batch_idx_list, dim=0)
        cls_t = torch.cat(cls_list, dim=0)
        bboxes_t = torch.cat(box_list, dim=0)
        weights_t = torch.cat(wt_list, dim=0)
    else:
        batch_idx = torch.zeros((0,), dtype=torch.float32)
        cls_t = torch.zeros((0, 1), dtype=torch.float32)
        bboxes_t = torch.zeros((0, 4), dtype=torch.float32)
        weights_t = torch.zeros((0,), dtype=torch.float32)

    return {
        "img": imgs,
        "batch_idx": batch_idx,
        "cls": cls_t,
        "bboxes": bboxes_t,
        "soft_weights": weights_t,
        "im_file": [item["key"] for item in batch],
    }


def build_openground_v3_dataloader(
    manifest_path: str | Path,
    *,
    batch: int,
    imgsz: int = 640,
    workers: int = 8,
    rank: int = 0,
    world_size: int = 1,
    hflip_prob: float = 0.5,
    shuffle_buffer: int = 256,
    default_weight: float = 1.0,
    seed: int = 42,
):
    """Build a DDP- and worker-sharded ``DataLoader`` streaming OpenGround-v3 tar shards."""
    import torch
    from torch.utils.data import DataLoader, IterableDataset, get_worker_info

    entries = load_shard_manifest(Path(manifest_path))
    shard_paths = [str(e["shard"]) for e in entries if e.get("shard")]
    total_samples = sum(int(e.get("num_samples", 0)) for e in entries)

    class _ShardIterable(IterableDataset):
        def __init__(self) -> None:
            super().__init__()
            self.epoch = 0
            self.total_samples = total_samples
            self.num_shards = len(shard_paths)

        def set_epoch(self, epoch: int) -> None:
            self.epoch = int(epoch)

        def __len__(self) -> int:
            return max(1, self.total_samples // max(1, int(world_size)))

        def __iter__(self) -> Iterator[dict[str, Any]]:
            wi = get_worker_info()
            w_id = wi.id if wi is not None else 0
            w_num = wi.num_workers if wi is not None else 1
            global_id = int(rank) * w_num + w_id
            global_num = max(1, int(world_size) * w_num)

            rng = np.random.default_rng(int(seed) + self.epoch * 1009 + global_id)
            perm = np.random.default_rng(int(seed) + self.epoch * 7919).permutation(len(shard_paths))
            my_shards = [shard_paths[int(idx)] for pos, idx in enumerate(perm) if pos % global_num == global_id]

            buf: list[dict[str, Any]] = []
            for sp in my_shards:
                p = Path(sp)
                if not p.exists():
                    continue
                for sample in iter_tar_shard(p, default_weight=default_weight):
                    dec = _letterbox_decode(sample.img_bytes, imgsz=imgsz, bboxes=sample.bboxes, hflip_prob=hflip_prob, rng=rng)
                    if dec is None:
                        continue
                    img_chw, boxes_lb = dec
                    item = {
                        "key": sample.key,
                        "img": img_chw,
                        "cls": sample.cls,
                        "bboxes": boxes_lb,
                        "weights": sample.weights,
                    }
                    if shuffle_buffer > 1:
                        buf.append(item)
                        if len(buf) >= shuffle_buffer:
                            j = int(rng.integers(0, len(buf)))
                            yield buf.pop(j)
                    else:
                        yield item
            rng.shuffle(buf)
            yield from buf

    ds = _ShardIterable()
    loader = DataLoader(
        ds,
        batch_size=int(batch),
        num_workers=int(workers),
        pin_memory=torch.cuda.is_available(),
        collate_fn=openground_v3_collate_fn,
        drop_last=True,
        persistent_workers=(int(workers) > 0),
    )
    return ds, loader
