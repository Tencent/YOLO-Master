#!/usr/bin/env bash
# Launch 8-GPU Mode C (VL-Loop Recurrent-REC) training on top of a frozen Ultra-v6/v7 OVD base.
#
# Usage:
#   bash scripts/loop_experiments/run_mode_c_rec_8gpu.sh <OVD_BASE_CKPT> [SAVE_DIR]
#
# Example (after Ultra-v6/v7 completes):
#   bash scripts/loop_experiments/run_mode_c_rec_8gpu.sh \
#     runs/loop_ov/v6_fastvit_u_s4_super18k_v3det_ego_from_v4e08_10e/epoch_010.pt \
#     runs/loop_rec/v6_vl_loop_rec_12e
set -euo pipefail

BASE_CKPT="${1:?Provide frozen OVD flagship checkpoint path (e.g. Ultra-v6/v7 epoch_010.pt)}"
SAVE_DIR="${2:-runs/loop_rec/ultra_vl_loop_rec_12e}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
REC_ROOT="${REC_ROOT:-/comp_robot/home/xu.lin/datasets/rec_mode_c}"
TEXT_CKPT="${TEXT_CKPT:-/comp_robot/home/xu.lin/ckpts/MobileCLIP2-S4/mobileclip2_s4.pt}"
CFG="${CFG:-ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v3_semfb.yaml}"

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

echo "=== Mode C VL-Loop Recurrent-REC (8xA100, Frozen OVD Base) ==="
echo "  OVD Base  : ${BASE_CKPT}"
echo "  Text Enc  : ${TEXT_CKPT}"
echo "  REC Root  : ${REC_ROOT}"
echo "  Save Dir  : ${SAVE_DIR}"

"$PY" -m torch.distributed.run --nproc_per_node=8 --master_port=29621 \
  scripts/train_loop_rec.py \
  --cfg "$CFG" \
  --weights "$BASE_CKPT" \
  --text-ckpt "$TEXT_CKPT" \
  --train-manifest "${REC_ROOT}/manifests/rec_joint_train.jsonl" \
  --val-manifest "${REC_ROOT}/manifests/rec_joint_val.jsonl" \
  --eval-mode multi \
  --imgsz 640 \
  --batch 16 \
  --epochs 12 \
  --lr 3e-4 \
  --steps 2 \
  --num-heads 4 \
  --rec-dim 128 \
  --neg-expr-prob 0.15 \
  --hflip-prob 0.35 \
  --workers "${WORKERS:-4}" \
  --save-dir "$SAVE_DIR"
