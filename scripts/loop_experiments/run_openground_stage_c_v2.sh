#!/usr/bin/env bash
# OpenGround-v2 Stage C v2: 8-GPU Closed-Loop Self-Verification & Sub-pixel WBF Refinement
# powered by Ultra-v8 E06 (bidirectional 768-d, +10%+ stronger than v6 E08) with:
#   - fp16 autocast + always-FP32 box decoding (fixes bf16 2-4px WBF quantization)
#   - imgsz=800 for sharper small-object recall (rescuing long-tail pseudo-boxes)
#   - wbf_alpha=0.70 (higher trust on Ultra-v8 box regression)
#   - non-destructive --out-label-dir (keeps OpenGround-2.3M v1 untouched)
#
# Usage:
#   bash scripts/loop_experiments/run_openground_stage_c_v2.sh <ULTRA_V8_CKPT> [OUT_DIR]
set -euo pipefail

VERIFY_CKPT="${1:?Provide Ultra-v8 checkpoint path (e.g. runs/loop_ov/.../epoch_006.pt)}"
OUT_DIR="${2:-/comp_robot/home/xu.lin/datasets/openground_2m3_v2}"
SRC_META="${SRC_META:-/comp_robot/home/xu.lin/datasets/openground_2m3/stage_b_meta/records.jsonl}"
CFG="${CFG:-ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v8_s4_768d.yaml}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
LOG_DIR="${OUT_DIR}/logs"
LBL_DIR="${OUT_DIR}/labels"

mkdir -p "$LOG_DIR" "$LBL_DIR"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

echo "=== OpenGround-v2 Stage C v2 (8xA100, Ultra-v8 FP32-box WBF) ==="
echo "  Verifier  : ${VERIFY_CKPT}"
echo "  CFG       : ${CFG}"
echo "  Src Meta  : ${SRC_META}"
echo "  Out Labels: ${LBL_DIR}"

for gpu in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u scripts/verify_openground_closed_loop.py \
    --cfg "$CFG" \
    --meta-jsonl "$SRC_META" \
    --weights "$VERIFY_CKPT" \
    --out-label-dir "$LBL_DIR" \
    --amp-dtype fp16 \
    --imgsz "${IMGSZ:-800}" \
    --wbf-alpha "${WBF_ALPHA:-0.70}" \
    --obj-min "${OBJ_MIN:-0.18}" \
    --obj-strong "${OBJ_STRONG:-0.32}" \
    --num-shards 8 \
    --shard-id "$gpu" \
    --batch "${BATCH:-32}" \
    --workers "${WORKERS:-6}" \
    --device cuda:0 \
    > "$LOG_DIR/verify_v2_shard_${gpu}.log" 2>&1 &
done
wait

echo "[Stage C v2 DONE] Per-shard summary:"
grep "DONE]" "$LOG_DIR"/verify_v2_shard_*.log || true
