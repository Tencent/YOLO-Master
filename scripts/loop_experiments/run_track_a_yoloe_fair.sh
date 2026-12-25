#!/usr/bin/env bash
set -euo pipefail

# Track A — Strictly Fair Academic Track (Data-Matched vs YOLOE: O365 + GoldG ONLY)
# NO OpenGround, NO Super18K, NO DINOv3 dense KD, NO top-down RDD distillation.
# Goal: Cleanly isolate YOLOOP architecture gain (K=1 vs K=2/3/4 + V3-SemFB) across Nano..XLarge.
#
# Usage:
#   TIER=nano|small|medium|large|xlarge [K_STEPS=2] [NMS_FREE=0] bash scripts/loop_experiments/run_track_a_yoloe_fair.sh

TIER="${TIER:-small}"
K_STEPS="${K_STEPS:-2}"
NMS_FREE="${NMS_FREE:-0}"
LAMBDA_O2O="${LAMBDA_O2O:-0.5}"
NPROC="${NPROC:-8}"
PORT="${PORT:-29771}"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
DATA_YAML="${DATA_YAML:-/comp_robot/home/xu.lin/datasets/o365_goldg_joint/o365_goldg_balanced.yaml}"
PROTO_PT="${PROTO_PT:-/comp_robot/home/xu.lin/datasets/clip_prototypes/o365_goldg_joint_mclip2b.pt}"

case "$TIER" in
  nano)
    CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_n_v3_semfb.yaml"
    BATCH="${BATCH:-256}"; EPOCHS="${EPOCHS:-20}"; CLOSE_MOSAIC="${CLOSE_MOSAIC:-5}"
    LR0="${LR0:-5e-4}"; BB_LR="${BB_LR:-0.25}"
    ;;
  small)
    CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_v3_semfb.yaml"
    BATCH="${BATCH:-256}"; EPOCHS="${EPOCHS:-15}"; CLOSE_MOSAIC="${CLOSE_MOSAIC:-4}"
    LR0="${LR0:-4e-4}"; BB_LR="${BB_LR:-0.1}"
    ;;
  medium)
    CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_m_v3_semfb.yaml"
    BATCH="${BATCH:-192}"; EPOCHS="${EPOCHS:-15}"; CLOSE_MOSAIC="${CLOSE_MOSAIC:-4}"
    LR0="${LR0:-4e-4}"; BB_LR="${BB_LR:-0.1}"
    ;;
  large)
    CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_l320_v3_semfb.yaml"
    BATCH="${BATCH:-160}"; EPOCHS="${EPOCHS:-15}"; CLOSE_MOSAIC="${CLOSE_MOSAIC:-4}"
    LR0="${LR0:-4e-4}"; BB_LR="${BB_LR:-0.1}"
    ;;
  xlarge)
    CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_x_v3_semfb.yaml"
    BATCH="${BATCH:-128}"; EPOCHS="${EPOCHS:-12}"; CLOSE_MOSAIC="${CLOSE_MOSAIC:-3}"
    LR0="${LR0:-3e-4}"; BB_LR="${BB_LR:-0.08}"
    ;;
  *)
    echo "Unknown TIER='$TIER' (expected: nano|small|medium|large|xlarge)" >&2
    exit 1
    ;;
esac

EXTRA_FLAGS=()
TAG="k${K_STEPS}"
if [[ "$NMS_FREE" == "1" ]]; then
  EXTRA_FLAGS+=(--nms-free --lambda-o2o "$LAMBDA_O2O")
  TAG="${TAG}_nmsfree"
fi
if [[ "$K_STEPS" -ge 2 ]]; then
  EXTRA_FLAGS+=(--p-step3 "${P_STEP3:-0.15}")
fi

SAVE_DIR="${SAVE_DIR:-runs/track_a_yoloe_fair/loop_${TIER}_${TAG}_o365goldg_${EPOCHS}e}"
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
mkdir -p "$SAVE_DIR"

echo "[Track A Fair] TIER=$TIER K=$K_STEPS batch=$BATCH epochs=$EPOCHS nms_free=$NMS_FREE -> $SAVE_DIR"
"$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$PORT" \
  scripts/train_loop_probe.py \
  --cfg "$CFG" \
  --data "$DATA_YAML" \
  --text-prototypes "$PROTO_PT" \
  --obj-neg-mode loop_geo \
  --dynamic-vocab 160 --dynamic-vocab-core 365 --hard-neg-ratio 0.35 \
  --stal-small-boost 1.0 --use-progloss --multi-scale --lambda-distill 0.2 \
  --num-steps "$K_STEPS" --use-ema \
  --epochs "$EPOCHS" --close-mosaic "$CLOSE_MOSAIC" --batch "$BATCH" --workers 8 \
  --lr0 "$LR0" --backbone-lr-scale "$BB_LR" --reprta-lr-scale 0.1 --weight-decay 5e-4 \
  --text-jitter 0.03 --tau-max 15.0 \
  --eval-interval 5 --log-steps 300 --amp-dtype bf16 \
  "${EXTRA_FLAGS[@]}" \
  --save-dir "$SAVE_DIR" 2>&1 | tee "$SAVE_DIR/train.log"
