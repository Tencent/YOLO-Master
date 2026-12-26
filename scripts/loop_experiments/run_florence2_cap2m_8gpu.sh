#!/usr/bin/env bash
# Launch 8-GPU OpenGround-2.3M Engine:
#   Stage A: 8-GPU Florence-2-large (<DENSE_REGION_CAPTION> + <OD>, use_cache=True 5.7x speedup) on 2.34M local images
#   Stage B: MobileCLIP2-B 18,126-class Super-Ontology Snap + Full 1.67M OpenImages & 600K O365 Human GT Fusion
#   Stage C: 8-GPU Closed-Loop Self-Verification & WBF Box Refinement via Ultra-v4 E16 (optional when VERIFY_WEIGHTS set)
#
# Usage:
#   bash scripts/loop_experiments/run_florence2_cap2m_8gpu.sh [MAX_IMAGES=0] [SNAP_THR=0.88] [VERIFY_WEIGHTS=""]
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY_LF="${PY_LF:-/comp_robot/home/xu.lin/envs/lf/bin/python}"
PY_YOLO="${PY_YOLO:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
MAX_IMAGES="${1:-0}"
SNAP_THR="${2:-0.88}"
VERIFY_WEIGHTS="${3:-${VERIFY_WEIGHTS:-}}"
NUM_SHARDS="${NUM_SHARDS:-8}"
SHARD_OFFSET="${SHARD_OFFSET:-0}"
BATCH_SIZE="${BATCH_SIZE:-24}"
IMG_LIST="${IMG_LIST:-/comp_robot/home/xu.lin/datasets/openground_2m3/openground_2m3_images.txt}"
RAW_DIR="${RAW_DIR:-/comp_robot/home/xu.lin/datasets/openground_2m3/raw_florence2}"
OUT_DIR="${OUT_DIR:-/comp_robot/home/xu.lin/datasets/openground_2m3}"
LOG_DIR="$OUT_DIR/logs"

cd "$REPO"
export PYTHONPATH="$REPO"
export HF_HOME="${HF_HOME:-/comp_robot/home/xu.lin/ckpts/hf_cache}"
export HF_HUB_OFFLINE=1
mkdir -p "$RAW_DIR" "$LOG_DIR"

echo "[$(date)] Stage A (OpenGround-2.3M): 8-GPU Florence-2-large (<DENSE_REGION_CAPTION> + <OD>, batch=${BATCH_SIZE}, max_images=${MAX_IMAGES})..."
for gpu in 0 1 2 3 4 5 6 7; do
  sid=$((SHARD_OFFSET + gpu))
  CUDA_VISIBLE_DEVICES="$gpu" "$PY_LF" -u scripts/pseudo_label_florence2_cap2m.py \
    --stage extract \
    --img-list "$IMG_LIST" \
    --num-shards "$NUM_SHARDS" \
    --shard-id "$sid" \
    --batch-size "$BATCH_SIZE" \
    --max-new-tokens 192 \
    --also-od \
    --workers 4 \
    --max-images "$MAX_IMAGES" \
    --raw-dir "$RAW_DIR" \
    --device cuda:0 \
    > "$LOG_DIR/extract_shard_${sid}.log" 2>&1 &
done
wait
echo "[$(date)] Stage A DONE! All 8 shards finished."

echo "[$(date)] Stage B (OpenGround-2.3M): 18,126-class Super-Ontology Snap (cos >= ${SNAP_THR}) + Full 1.67M OI & 600K O365 Human GT Fusion..."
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

if [ -n "$VERIFY_WEIGHTS" ] && [ -f "$VERIFY_WEIGHTS" ]; then
  echo "[$(date)] Stage C (OpenGround-2.3M): 8-GPU Closed-Loop Self-Verification & WBF Refinement via ${VERIFY_WEIGHTS}..."
  for gpu in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES="$gpu" "$PY_YOLO" -u scripts/verify_openground_closed_loop.py \
      --meta-jsonl "$OUT_DIR/stage_b_meta/records.jsonl" \
      --weights "$VERIFY_WEIGHTS" \
      --num-shards 8 \
      --shard-id "$gpu" \
      --batch 48 \
      --workers 6 \
      --device cuda:0 \
      > "$LOG_DIR/verify_shard_${gpu}.log" 2>&1 &
  done
  wait
  echo "[$(date)] Stage C DONE! Closed-Loop Verification Summary:"
  grep "DONE]" "$LOG_DIR"/verify_shard_*.log || true
fi
