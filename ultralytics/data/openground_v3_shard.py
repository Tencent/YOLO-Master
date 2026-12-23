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
