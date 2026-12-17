#!/usr/bin/env bash
# Launch 8-GPU Parallel OpenGround-1.7M Extraction (Florence-2-large, use_cache=True) + MobileCLIP2-B 18K Super-Ontology Snap
# Generates our clean, ontology-controlled open-world pseudo-grounding dataset on 1,743,042 local OpenImages images.
#
# Usage:
#   bash scripts/loop_experiments/run_florence2_cap2m_8gpu.sh [MAX_IMAGES=0] [SNAP_THR=0.88]
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY_LF="${PY_LF:-/comp_robot/home/xu.lin/envs/lf/bin/python}"
PY_YOLO="${PY_YOLO:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
MAX_IMAGES="${1:-0}"
SNAP_THR="${2:-0.88}"
NUM_SHARDS="${NUM_SHARDS:-8}"
SHARD_OFFSET="${SHARD_OFFSET:-0}"
BATCH_SIZE="${BATCH_SIZE:-24}"
IMG_LIST="${IMG_LIST:-/comp_robot/home/xu.lin/datasets/openground_1m7/openimages_all_1m7.txt}"
RAW_DIR="${RAW_DIR:-/comp_robot/home/xu.lin/datasets/openground_1m7/raw_florence2}"
OUT_DIR="${OUT_DIR:-/comp_robot/home/xu.lin/datasets/openground_1m7}"
LOG_DIR="$OUT_DIR/logs"

cd "$REPO"
export PYTHONPATH="$REPO"
export HF_HUB_OFFLINE=1
mkdir -p "$RAW_DIR" "$LOG_DIR"

echo "[$(date)] Stage A (OpenGround-1.7M): Launching 8-GPU Florence-2-large extraction (shards ${SHARD_OFFSET}..$((SHARD_OFFSET+7)) of ${NUM_SHARDS}, batch=${BATCH_SIZE}, max_images=${MAX_IMAGES})..."
for gpu in 0 1 2 3 4 5 6 7; do
  sid=$((SHARD_OFFSET + gpu))
  CUDA_VISIBLE_DEVICES="$gpu" "$PY_LF" -u scripts/pseudo_label_florence2_cap2m.py \
    --stage extract \
    --img-list "$IMG_LIST" \
    --num-shards "$NUM_SHARDS" \
    --shard-id "$sid" \
    --batch-size "$BATCH_SIZE" \
    --max-new-tokens 192 \
    --workers 4 \
    --max-images "$MAX_IMAGES" \
    --raw-dir "$RAW_DIR" \
    --device cuda:0 \
    > "$LOG_DIR/extract_shard_${sid}.log" 2>&1 &
done
wait
echo "[$(date)] Stage A DONE! All 8 shards finished."

echo "[$(date)] Stage B (OpenGround-1.7M): Snapping raw Florence-2 regions onto 18,126-class Golden Super-Ontology (cos >= ${SNAP_THR})..."
CUDA_VISIBLE_DEVICES=0 "$PY_YOLO" -u scripts/pseudo_label_florence2_cap2m.py \
  --stage snap \
  --raw-dir "$RAW_DIR" \
  --out-dir "$OUT_DIR" \
  --snap-thr "$SNAP_THR" \
  --workers 32 \
  --device cuda:0 \
  > "$LOG_DIR/snap.log" 2>&1
echo "[$(date)] Stage B DONE! Summary:"
tail -n 10 "$LOG_DIR/snap.log"
