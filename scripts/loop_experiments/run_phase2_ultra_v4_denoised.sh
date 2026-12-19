#!/usr/bin/env bash
# Phase 2B (Flagship Ultra-v4): MobileCLIP2-S4 (119.6M) on Denoised 3x O365v1+GoldG
# Combines:
#   - 3x CLIP-clustered denoised GoldG (~9K-11K clean noun-phrase classes, zero overfitting)
#   - semantic_only MoLoRA (unfreezes P2/P3 & spatial convs; locks Stage 3-4 CLIP hypersphere)
#   - Fixed STAL (clamped BCE target <= 1.0) + --lambda-open 0.0 (no rare-object repulsion)
#   - --text-jitter 0.03 + --tau-max 15.0 (prevents prototype memorization & calibration collapse)
#
# Usage:
#   bash scripts/loop_experiments/run_phase2_ultra_v4_denoised.sh [OPTIONAL_WARMSTART_CKPT]
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
DATA_YAML="${DATA_YAML:-/comp_robot/home/xu.lin/datasets/o365_goldg_denoised_3x/o365_goldg_denoised_3x.yaml}"
PROTO_PT="${PROTO_PT:-/comp_robot/home/xu.lin/datasets/clip_prototypes/o365_goldg_denoised_3x_mclip2b.pt}"
NPROC="${NPROC:-8}"
PORT="${PORT:-29695}"
WARMSTART="${1:-}"

cd "$REPO"
export PYTHONPATH="$REPO"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME="${HF_HOME:-/comp_robot/home/xu.lin/ckpts/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

SAVE_DIR="${SAVE_DIR:-runs/loop_ov/v4_fastvit_u_s4_denoised3x_semmolora_16e}"
mkdir -p "$SAVE_DIR"

EXTRA_ARGS=()
if [ -n "$WARMSTART" ]; then
  EXTRA_ARGS+=(--weights "$WARMSTART" --epochs 12 --close-mosaic 3 --lr0 1.8e-4 --eval-interval 2)
else
  EXTRA_ARGS+=(--epochs 16 --close-mosaic 4 --lr0 2.5e-4 --eval-interval 2)
fi

"$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$PORT" \
  scripts/train_loop_probe.py \
  --cfg ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v3_semfb.yaml \
  --data "$DATA_YAML" \
  --text-prototypes "$PROTO_PT" \
  --obj-neg-mode loop_geo \
  --dynamic-vocab 160 --dynamic-vocab-core 365 --hard-neg-ratio 0.35 --hard-neg-min-cos 0.55 --hard-neg-max-cos 0.80 --rare-neg-ratio 0.35 --rare-neg-power 0.5 --sem-neg-ignore-thr 0.82 \
  --stal-small-boost 1.0 --use-progloss --multi-scale --lambda-distill 0.2 --lambda-open 0.0 \
  --backbone-molora --molora-mode semantic_only --molora-rank 8 --molora-experts 4 --molora-top-k 2 --molora-router linear \
  --text-jitter 0.03 --tau-max 15.0 \
  --num-steps 2 --p-step3 0.15 --use-ema \
  --batch 64 --workers 8 \
  --backbone-lr-scale 0.15 --reprta-lr-scale 0.1 --weight-decay 5e-4 \
  --log-steps 300 --amp-dtype bf16 \
  "${EXTRA_ARGS[@]}" \
  --save-dir "$SAVE_DIR"
