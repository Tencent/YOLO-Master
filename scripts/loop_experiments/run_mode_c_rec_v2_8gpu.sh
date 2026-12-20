#!/usr/bin/env bash
# Launch 8-GPU Mode C (VL-Loop v2 Geometry-Aware Object-Query Recurrent-REC)
# on top of a frozen Ultra-v6/v7/v8 OVD base using the fixed bidirectional
# MobileCLIP2-S4 text encoder (commit 761bf21c, no_causal_mask=True).
#
# Usage:
#   bash scripts/loop_experiments/run_mode_c_rec_v2_8gpu.sh <OVD_BASE_CKPT> [SAVE_DIR]
#
# Example (on Ultra-v7 E01 or v6 E10):
#   CFG=ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v7_sota.yaml \
#   bash scripts/loop_experiments/run_mode_c_rec_v2_8gpu.sh \
#     runs/loop_ov/v7_fastvit_u_s4_openground2m7_unfrozen_6e/epoch_001.pt \
#     runs/loop_rec/v7e01_vl_loop_v2_bidir_12e
set -euo pipefail

BASE_CKPT="${1:?Provide frozen OVD flagship checkpoint path (e.g. Ultra-v7/v8/v6 epoch_*.pt)}"
SAVE_DIR="${2:-runs/loop_rec/ultra_vl_loop_v2_bidir_12e}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
REC_ROOT="${REC_ROOT:-/comp_robot/home/xu.lin/datasets/rec_mode_c}"
TEXT_CKPT="${TEXT_CKPT:-/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S4/mobileclip2_s4.pt}"
CFG="${CFG:-ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v7_sota.yaml}"
NPROC="${NPROC:-8}"
PORT="${PORT:-29631}"
BATCH="${BATCH:-24}"
EPOCHS="${EPOCHS:-12}"

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

echo "=== Mode C VL-Loop v2 (Bidirectional MobileCLIP2-S4, Frozen OVD Base) ==="
echo "  OVD Base  : ${BASE_CKPT}"
echo "  CFG       : ${CFG}"
echo "  Text Enc  : ${TEXT_CKPT} (no_causal_mask=True)"
echo "  REC Root  : ${REC_ROOT}"
echo "  Save Dir  : ${SAVE_DIR}"
echo "  NPROC     : ${NPROC} | BATCH=${BATCH}/gpu | EPOCHS=${EPOCHS}"

"$PY" -m torch.distributed.run --nproc_per_node="${NPROC}" --master_port="${PORT}" \
  scripts/train_loop_rec_v2.py \
  --cfg "$CFG" \
  --weights "$BASE_CKPT" \
  --text-ckpt "$TEXT_CKPT" \
  --train-manifest "${REC_ROOT}/manifests/rec_joint_train.jsonl" \
  --val-manifest "${REC_ROOT}/manifests/rec_joint_val.jsonl" \
  --top-q "${TOP_Q:-64}" \
  --hidden-dim "${HIDDEN_DIM:-256}" \
  --num-heads "${NUM_HEADS:-8}" \
  --steps "${STEPS:-3}" \
  --eval-mode "${EVAL_MODE:-single}" \
  --imgsz "${IMGSZ:-640}" \
  --batch "${BATCH}" \
  --epochs "${EPOCHS}" \
  --lr "${LR:-3e-4}" \
  --neg-expr-prob 0.15 \
  --hflip-prob 0.35 \
  --workers "${WORKERS:-4}" \
  --save-dir "$SAVE_DIR"
