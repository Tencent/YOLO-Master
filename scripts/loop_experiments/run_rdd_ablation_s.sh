#!/usr/bin/env bash
# Table D: Unified 5-mode Trajectory RDD Distillation Ablation (Small student)
# Usage:
#   MODE=no_kd|feat_kd|final_kd|traj_rdd|full_rdd|all \
#   TEACHER_CKPT=/path/to/teacher.pt \
#   bash scripts/loop_experiments/run_rdd_ablation_s.sh
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-python}"
DATA_YAML="${DATA_YAML:-/comp_robot/home/xu.lin/datasets/o365_goldg_joint/o365_goldg_balanced.yaml}"
PROTO_PT="${PROTO_PT:-/comp_robot/home/xu.lin/datasets/clip_prototypes/o365_goldg_joint_mclip2b.pt}"
STUDENT_CFG="${STUDENT_CFG:-ultralytics/cfg/models/loop/yolo_master_loop_fastvit_s_v10_768d.yaml}"
TEACHER_CFG="${TEACHER_CFG:-ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v3_semfb.yaml}"
TEACHER_CKPT="${TEACHER_CKPT:-}"
DISTILL_W="${DISTILL_W:-0.5}"
MODE="${MODE:-full_rdd}"
EPOCHS="${EPOCHS:-12}"
CLOSE_MOSAIC="${CLOSE_MOSAIC:-3}"
BATCH="${BATCH:-160}"
NPROC="${NPROC:-8}"
BASE_PORT="${PORT:-29730}"

cd "$REPO"
export PYTHONPATH="$REPO"

run_one() {
  local m="$1"
  local port="$2"
  local extra=()

  case "$m" in
    no_kd)
      extra+=(--teacher-distill-weight 0.0)
      ;;
    feat_kd)
      extra+=(--teacher-cfg "$TEACHER_CFG" --teacher-weights "$TEACHER_CKPT" --teacher-distill-weight "$DISTILL_W" --rdd-mode feat)
      ;;
    final_kd)
      extra+=(--teacher-cfg "$TEACHER_CFG" --teacher-weights "$TEACHER_CKPT" --teacher-distill-weight "$DISTILL_W" --rdd-mode final)
      ;;
    traj_rdd)
      extra+=(--teacher-cfg "$TEACHER_CFG" --teacher-weights "$TEACHER_CKPT" --teacher-distill-weight "$DISTILL_W" --rdd-mode traj)
      ;;
    full_rdd)
      extra+=(--teacher-cfg "$TEACHER_CFG" --teacher-weights "$TEACHER_CKPT" --teacher-distill-weight "$DISTILL_W" --rdd-mode full)
      ;;
    *)
      echo "Unknown MODE='$m' (expected no_kd|feat_kd|final_kd|traj_rdd|full_rdd|all)" >&2
      exit 1
      ;;
  esac

  if [[ "$m" != "no_kd" && -z "$TEACHER_CKPT" ]]; then
    echo "TEACHER_CKPT is required for MODE=$m" >&2
    exit 1
  fi

  local save_dir="${SAVE_ROOT:-runs/loop_ov/table_d_rdd_s}/$m"
  mkdir -p "$save_dir"
  echo "[Table D RDD Ablation] MODE=$m EPOCHS=$EPOCHS BATCH=$BATCH -> $save_dir"
  "$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$port" \
    scripts/train_loop_probe.py \
    --cfg "$STUDENT_CFG" \
    --data "$DATA_YAML" \
    --text-prototypes "$PROTO_PT" \
    --obj-neg-mode loop_geo \
    --dynamic-vocab 160 --dynamic-vocab-core 365 --hard-neg-ratio 0.35 \
    --stal-small-boost 1.0 --use-progloss --multi-scale --lambda-distill 0.2 \
    --p5-broadcast --use-step-gates --reuse-sem-topk-idx --high-step-alpha-init 0.0 --res-clamp 50.0 \
    --num-steps 2 --p-step3 0.20 --p-step4 0.15 --k-curriculum --use-ema \
    --epochs "$EPOCHS" --close-mosaic "$CLOSE_MOSAIC" --batch "$BATCH" --workers 8 \
    --lr0 4e-4 --backbone-lr-scale 0.1 --reprta-lr-scale 0.1 --weight-decay 5e-4 \
    --text-jitter 0.03 --tau-max 15.0 \
    --eval-interval 2 --log-steps 300 --amp-dtype bf16 \
    "${extra[@]}" \
    --save-dir "$save_dir" 2>&1 | tee "$save_dir/train.log"
}

if [[ "$MODE" == "all" ]]; then
  idx=0
  for m in no_kd feat_kd final_kd traj_rdd full_rdd; do
    run_one "$m" "$((BASE_PORT + idx))"
    idx=$((idx + 1))
  done
else
  run_one "$MODE" "$BASE_PORT"
fi
