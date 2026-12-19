#!/usr/bin/env bash
# Phase 3B: Large-320 (41.0M, MobileCLIP2-S2, C=320) on 1:1 GoldG + All 6 SOTA Levers + Ultra RDD Distillation
# Usage:
#   bash scripts/loop_experiments/run_phase3_l320_rdd.sh [TEACHER_ULTRA_CKPT]
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
DATA_YAML="${DATA_YAML:-/comp_robot/home/xu.lin/datasets/o365_goldg_joint/o365_goldg_balanced.yaml}"
PROTO_PT="${PROTO_PT:-/comp_robot/home/xu.lin/datasets/clip_prototypes/o365_goldg_joint_mclip2b.pt}"
TEACHER_CKPT="${1:-$REPO/runs/loop_ov/v3_fastvit_u_s4_goldg_balanced_12e/epoch_012.pt}"
NPROC="${NPROC:-8}"
PORT="${PORT:-29692}"

cd "$REPO"
export PYTHONPATH="$REPO"
SAVE_DIR="${SAVE_DIR:-runs/loop_ov/v3_fastvit_l320_s2_goldg_balanced_rdd_15e}"
mkdir -p "$SAVE_DIR"

"$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$PORT" \
  scripts/train_loop_probe.py \
  --cfg ultralytics/cfg/models/loop/yolo_master_loop_fastvit_l320_v3_semfb.yaml \
  --data "$DATA_YAML" \
  --text-prototypes "$PROTO_PT" \
  --teacher-cfg ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v3_semfb.yaml \
  --teacher-weights "$TEACHER_CKPT" --teacher-distill-weight 0.5 \
  --obj-neg-mode loop_geo \
  --dynamic-vocab 160 --dynamic-vocab-core 365 --hard-neg-ratio 0.35 \
  --stal-small-boost 1.0 --use-progloss --multi-scale --lambda-distill 0.2 \
  --num-steps 2 --p-step3 0.15 --use-ema \
  --epochs 15 --close-mosaic 4 --batch 160 --workers 8 \
  --lr0 4e-4 --backbone-lr-scale 0.1 --reprta-lr-scale 0.1 --weight-decay 5e-4 \
  --text-jitter 0.03 --tau-max 15.0 \
  --eval-interval 5 --log-steps 300 --amp-dtype bf16 \
  --save-dir "$SAVE_DIR"
