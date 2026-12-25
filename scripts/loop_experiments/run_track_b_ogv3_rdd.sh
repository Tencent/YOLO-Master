#!/usr/bin/env bash
set -euo pipefail

# Track B — Flagship Data-Scaling + RDD Distillation Track (OpenGround-v3 + Super50K DAG)
# Distills from Ultra-v10 or Hyper-RADIOv4 (both 768-d MobileCLIP2-S4 hypersphere) down to X/L/M/S/N.
#
# NOTE: Student YAML MUST use 768-d text space to match Ultra-v10 / Hyper-RADIOv4 prototypes
#       when enabling --teacher-weights (pass STUDENT_CFG explicitly when ready).
#       Also ensure train_loop_probe.py enables v10 teacher attributes (p5_broadcast/use_step_gates/
#       high_step_alpha/res_clamp) before loading Ultra-v10 / Hyper-RADIOv4 checkpoints as teacher.
#
# Usage:
#   TIER=xlarge|large|medium|small|nano TEACHER=ultra_v10|hyper \
#     STUDENT_CFG=<768d-yaml> TEACHER_CKPT=<ckpt> bash scripts/loop_experiments/run_track_b_ogv3_rdd.sh

TIER="${TIER:-large}"
TEACHER="${TEACHER:-ultra_v10}"
TEACHER_CKPT="${TEACHER_CKPT:-}"
STUDENT_CFG="${STUDENT_CFG:-}"
NMS_FREE="${NMS_FREE:-0}"
LAMBDA_O2O="${LAMBDA_O2O:-0.5}"
NPROC="${NPROC:-8}"
PORT="${PORT:-29781}"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
SHARD_MANIFEST="${SHARD_MANIFEST:-/comp_robot/home/xu.lin/datasets/openground_v3_soft_shards/manifest.jsonl}"
PROTO_50K="${PROTO_50K:-/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_50k_mclip2s4_768d.pt}"
DAG_50K="${DAG_50K:-/comp_robot/home/xu.lin/datasets/super_ontology_50k/super_ontology_50k_dag.json}"
DATA_YAML="${DATA_YAML:-/comp_robot/home/xu.lin/datasets/super18k_openground_2m7_v2/super18k_openground_v2_18k.yaml}"

case "$TEACHER" in
  ultra_v10)
    TEACHER_CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v10_s4_768d.yaml"
    ;;
  hyper)
    TEACHER_CFG="ultralytics/cfg/models/loop/yolo_master_loop_hyper_radio_v4.yaml"
    ;;
  *)
    echo "Unknown TEACHER='$TEACHER' (expected: ultra_v10|hyper)" >&2
    exit 1
    ;;
esac

if [[ -z "$STUDENT_CFG" ]]; then
  case "$TIER" in
    nano)   STUDENT_CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_n_v10_768d.yaml" ;;
    small)  STUDENT_CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_s_v10_768d.yaml" ;;
    medium) STUDENT_CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_m_v10_768d.yaml" ;;
    large)  STUDENT_CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_l320_v10_768d.yaml" ;;
    xlarge) STUDENT_CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_x_v10_768d.yaml" ;;
    *) echo "Unknown TIER='$TIER' (expected: nano|small|medium|large|xlarge)" >&2; exit 1 ;;
  esac
fi
if [[ -z "$TEACHER_CKPT" ]]; then
  echo "Usage: TIER=... TEACHER=ultra_v10|hyper TEACHER_CKPT=<path.pt> [STUDENT_CFG=<768d.yaml>] $0" >&2
  exit 1
fi

case "$TIER" in
  nano)   BATCH="${BATCH:-192}"; EPOCHS="${EPOCHS:-8}";  LR0="${LR0:-4e-4}"; BB_LR="${BB_LR:-0.20}" ;;
  small)  BATCH="${BATCH:-160}"; EPOCHS="${EPOCHS:-6}";  LR0="${LR0:-3e-4}"; BB_LR="${BB_LR:-0.10}" ;;
  medium) BATCH="${BATCH:-128}"; EPOCHS="${EPOCHS:-6}";  LR0="${LR0:-3e-4}"; BB_LR="${BB_LR:-0.10}" ;;
  large)  BATCH="${BATCH:-96}";  EPOCHS="${EPOCHS:-6}";  LR0="${LR0:-2.5e-4}"; BB_LR="${BB_LR:-0.08}" ;;
  xlarge) BATCH="${BATCH:-80}";  EPOCHS="${EPOCHS:-6}";  LR0="${LR0:-2e-4}"; BB_LR="${BB_LR:-0.06}" ;;
  *) echo "Unknown TIER='$TIER'" >&2; exit 1 ;;
esac

EXTRA_FLAGS=()
TAG="from_${TEACHER}"
if [[ "$NMS_FREE" == "1" ]]; then
  EXTRA_FLAGS+=(--nms-free --lambda-o2o "$LAMBDA_O2O")
  TAG="${TAG}_nmsfree"
fi

SAVE_DIR="${SAVE_DIR:-runs/track_b_ogv3_rdd/loop_${TIER}_${TAG}_ogv3_${EPOCHS}e}"
cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
mkdir -p "$SAVE_DIR"

echo "[Track B RDD] TIER=$TIER TEACHER=$TEACHER batch=$BATCH epochs=$EPOCHS nms_free=$NMS_FREE -> $SAVE_DIR"
"$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$PORT" \
  scripts/train_loop_probe.py \
  --cfg "$STUDENT_CFG" \
  --data "$DATA_YAML" \
  --shard-manifest "$SHARD_MANIFEST" \
  --text-prototypes "$PROTO_50K" \
  --ontology-dag "$DAG_50K" \
  --use-soft-label-weights \
  --teacher-cfg "$TEACHER_CFG" \
  --teacher-weights "$TEACHER_CKPT" \
  --teacher-distill-weight "${TEACHER_WEIGHT:-0.5}" \
  --obj-neg-mode loop_geo \
  --dynamic-vocab 160 --dynamic-vocab-core 365 \
  --hard-neg-ratio 0.35 --hard-neg-min-cos 0.55 --hard-neg-max-cos 0.80 \
  --rare-neg-ratio 0.35 --rare-neg-power 0.5 --sem-neg-ignore-thr 0.82 \
  --stal-small-boost 1.0 --use-progloss --multi-scale --lambda-distill 0.2 \
  --text-jitter 0.03 --tau-max 20.0 \
  --num-steps 2 --p-step3 0.20 --p-step4 0.15 --k-curriculum \
  --p5-broadcast --use-step-gates --reuse-sem-topk-idx \
  --high-step-alpha-init 0.0 --res-clamp 50.0 \
  --lambda-deq 0.15 --deq-rho 0.70 --cascade-power 1.5 \
  --use-ema --imgsz 640 --batch "$BATCH" --workers 8 \
  --epochs "$EPOCHS" --close-mosaic 1 --eval-interval 1 --save-steps 5000 \
  --lr0 "$LR0" --backbone-lr-scale "$BB_LR" --reprta-lr-scale 0.15 --weight-decay 5e-4 \
  --log-steps 300 --amp-dtype bf16 \
  "${EXTRA_FLAGS[@]}" \
  --save-dir "$SAVE_DIR" 2>&1 | tee "$SAVE_DIR/train.log"
