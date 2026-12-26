#!/usr/bin/env bash
set -euo pipefail

# Table B — SharedLoopBlock Leave-One-Out Module Ablation (Small tier, O365 + GoldG ONLY)
# Isolates every internal structural decision inside SharedLoopBlock at minimal GPU cost.
#
# Usage:
#   MODE=full|shared_bn|no_f0|no_film|no_fb|no_semfb|no_step_gates|no_p5_bcast|no_hi_alpha|no_res_clamp|unshared|no_reprta|box_shortcut|nms_free|all \
#     [EPOCHS=6] [BATCH=256] bash scripts/loop_experiments/run_loop_module_ablation_s.sh

MODE="${MODE:-full}"
EPOCHS="${EPOCHS:-6}"
CLOSE_MOSAIC="${CLOSE_MOSAIC:-2}"
BATCH="${BATCH:-128}"
NPROC="${NPROC:-8}"
BASE_PORT="${BASE_PORT:-29810}"

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
DATA_YAML="${DATA_YAML:-/comp_robot/home/xu.lin/datasets/o365_goldg_joint/o365_goldg_balanced.yaml}"
PROTO_PT="${PROTO_PT:-/comp_robot/home/xu.lin/datasets/clip_prototypes/o365_goldg_joint_mclip2b.pt}"

CFG_FULL="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_v3_semfb.yaml"
CFG_NO_FB="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_s_ablate_no_fb.yaml"
CFG_NO_SEMFB="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_s_ablate_no_semfb.yaml"
CFG_UNSHARED="ultralytics/cfg/models/loop/yolo_master_loop_b2_unshared.yaml"
CFG_NO_REPRTA="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_s_ablate_no_reprta.yaml"
CFG_BOX_SC="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_s_ablate_box_shortcut.yaml"

cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

run_one() {
  local m="$1"
  local port="$2"
  local cfg="$CFG_FULL"
  local extra=(--p5-broadcast --use-step-gates --reuse-sem-topk-idx --high-step-alpha-init 0.0 --res-clamp 50.0)

  case "$m" in
    full)          ;;
    shared_bn)     extra+=(--shared-bn) ;;
    no_f0)         extra+=(--disable-f0) ;;
    no_film)       extra+=(--disable-film) ;;
    no_fb)         cfg="$CFG_NO_FB" ;;
    no_semfb)      cfg="$CFG_NO_SEMFB" ;;
    no_step_gates) extra=(--p5-broadcast --reuse-sem-topk-idx --high-step-alpha-init 0.0 --res-clamp 50.0) ;;
    no_p5_bcast)   extra=(--use-step-gates --reuse-sem-topk-idx --high-step-alpha-init 0.0 --res-clamp 50.0) ;;
    no_hi_alpha)   extra=(--p5-broadcast --use-step-gates --reuse-sem-topk-idx --res-clamp 50.0) ;;
    no_res_clamp)  extra=(--p5-broadcast --use-step-gates --reuse-sem-topk-idx --high-step-alpha-init 0.0 --res-clamp 0.0) ;;
    unshared)      cfg="$CFG_UNSHARED"; extra=() ;;
    no_reprta)     cfg="$CFG_NO_REPRTA" ;;
    box_shortcut)  cfg="$CFG_BOX_SC" ;;
    nms_free)      extra+=(--nms-free --lambda-o2o "${LAMBDA_O2O:-0.5}") ;;
    *)
      echo "Unknown MODE='$m'" >&2
      exit 1
      ;;
  esac

  local save_dir="runs/ablation_table_b/s_${m}_o365goldg_${EPOCHS}e"
  mkdir -p "$save_dir"
  echo "[Table B Ablation] MODE=$m CFG=$cfg EPOCHS=$EPOCHS BATCH=$BATCH -> $save_dir"
  "$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$port" \
    scripts/train_loop_probe.py \
    --cfg "$cfg" \
    --data "$DATA_YAML" \
    --text-prototypes "$PROTO_PT" \
    --obj-neg-mode loop_geo \
    --dynamic-vocab 160 --dynamic-vocab-core 365 --hard-neg-ratio 0.35 \
    --stal-small-boost 1.0 --use-progloss --multi-scale --lambda-distill 0.2 \
    --num-steps 2 --p-step3 0.20 --p-step4 0.15 --k-curriculum --use-ema \
    --epochs "$EPOCHS" --close-mosaic "$CLOSE_MOSAIC" --batch "$BATCH" --workers 8 \
    --lr0 4e-4 --backbone-lr-scale 0.1 --reprta-lr-scale 0.1 --weight-decay 5e-4 \
    --text-jitter 0.03 --tau-max 15.0 \
    --eval-interval 2 --log-steps 300 --amp-dtype bf16 \
    "${extra[@]}" \
    --save-dir "$save_dir" 2>&1 | tee "$save_dir/train.log"
}

if [[ "$MODE" == "all" ]]; then
  i=0
  for m in full shared_bn no_f0 no_film no_fb no_semfb no_step_gates no_p5_bcast no_hi_alpha no_res_clamp unshared no_reprta box_shortcut nms_free; do
    run_one "$m" "$((BASE_PORT + i))"
    i=$((i + 1))
  done
else
  run_one "$MODE" "$BASE_PORT"
fi
