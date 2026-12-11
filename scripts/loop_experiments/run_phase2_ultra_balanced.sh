#!/usr/bin/env bash
# Phase 2A: Ultra (119.6M, MobileCLIP2-S4, C=384) on 1:1 Balanced O365v1+GoldG + All 6 SOTA Levers
# Usage:
#   bash scripts/loop_experiments/run_phase2_ultra_balanced.sh [OPTIONAL_WARMSTART_CKPT]
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
DATA_YAML="${DATA_YAML:-/comp_robot/home/xu.lin/datasets/o365_goldg_joint/o365_goldg_balanced.yaml}"
PROTO_PT="${PROTO_PT:-/comp_robot/home/xu.lin/datasets/clip_prototypes/o365_goldg_joint_mclip2b.pt}"
NPROC="${NPROC:-8}"
PORT="${PORT:-29693}"
WARMSTART="${1:-}"

cd "$REPO"
export PYTHONPATH="$REPO"
SAVE_DIR="${SAVE_DIR:-runs/loop_ov/v3_fastvit_u_s4_goldg_balanced_12e}"
mkdir -p "$SAVE_DIR"

EXTRA_ARGS=()
if [ -n "$WARMSTART" ]; then
  EXTRA_ARGS+=(--weights "$WARMSTART" --epochs 12 --close-mosaic 3 --lr0 2.5e-4 --eval-interval 4)
else
  EXTRA_ARGS+=(--epochs 15 --close-mosaic 4 --lr0 3.0e-4 --eval-interval 5)
fi

"$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$PORT" \
  scripts/train_loop_probe.py \
  --cfg ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v3_semfb.yaml \
  --data "$DATA_YAML" \
  --text-prototypes "$PROTO_PT" \
  --obj-neg-mode loop_geo \
  --dynamic-vocab 160 --dynamic-vocab-core 365 --hard-neg-ratio 0.35 \
  --stal-small-boost 1.0 --use-progloss --multi-scale --lambda-distill 0.2 \
  --num-steps 2 --p-step3 0.15 --use-ema \
  --batch 96 --workers 8 \
  --backbone-lr-scale 0.2 --reprta-lr-scale 0.1 --weight-decay 5e-4 \
  --log-steps 300 --amp-dtype bf16 \
  "${EXTRA_ARGS[@]}" \
  --save-dir "$SAVE_DIR"
