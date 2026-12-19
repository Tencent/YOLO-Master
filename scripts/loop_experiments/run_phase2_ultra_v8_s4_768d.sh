#!/usr/bin/env bash
# Queue #2B Ultimate Ceiling Push Ultra-v8 (Native 768-d MobileCLIP2-S4 Text Alignment):
#   - Warm-starts 100% of Backbone + SharedLoopBlock + Box/Obj/Sem weights from Ultra-v7 (or merged Ultra-v6),
#     and re-aligns ONLY text_proj (384->768) + V3-SemFB (768->384) + RepRTA (768->768) directly to
#     Apple MobileCLIP2-S4's OWN native 768-d DataCompDR-1B text hypersphere!
#   - Dataset: Super18K + Stage-C-Refined OpenGround-2.3M (~2.7M unique imgs, 18,126 Super-Ontology)
#   - Unified Mode B + Mode A safe anti-assimilation (--lambda-open 0.05 --unk-max-cos-thr 0.25)
#
# Usage:
#   bash scripts/loop_experiments/run_phase2_ultra_v8_s4_768d.sh <ULTRA_V7_OR_V6_CKPT>
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
CFG="${CFG:-ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v8_s4_768d.yaml}"
DATA_YAML="${DATA_YAML:-/comp_robot/home/xu.lin/datasets/super18k_openground_2m7/super18k_openground_18k.yaml}"
PROTO_PT="${PROTO_PT:-/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_20k_mclip2s4_768d.pt}"
DINO_TEACHER="${DINO_TEACHER:-/comp_robot/home/xu.lin/ckpts/dinov3-vitl16-pretrain-lvd1689m}"
DINO_WEIGHT="${DINO_WEIGHT:-0.25}"
WARMSTART="${1:?Provide Ultra-v7 (or Ultra-v6) checkpoint path}"
NPROC="${NPROC:-8}"
PORT="${PORT:-29721}"
EPOCHS="${EPOCHS:-6}"
SAVE_DIR="${SAVE_DIR:-runs/loop_ov/v8_fastvit_u_s4_768d_openground2m7_6e}"

cd "$REPO"
export PYTHONPATH="$REPO"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME="${HF_HOME:-/comp_robot/home/xu.lin/ckpts/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
mkdir -p "$SAVE_DIR"

echo "[$(date)] [Ultra-v8 768-d] Launching ${EPOCHS}e native MobileCLIP2-S4 768-d training from ${WARMSTART} -> ${SAVE_DIR}..."
"$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$PORT" \
  scripts/train_loop_probe.py \
  --cfg "$CFG" \
  --weights "$WARMSTART" \
  --data "$DATA_YAML" \
  --text-prototypes "$PROTO_PT" \
  --obj-neg-mode loop_geo \
  --dynamic-vocab 160 --dynamic-vocab-core 365 \
  --hard-neg-ratio 0.35 --hard-neg-min-cos 0.55 --hard-neg-max-cos 0.80 \
  --rare-neg-ratio 0.35 --rare-neg-power 0.5 --sem-neg-ignore-thr 0.82 \
  --stal-small-boost 1.0 --use-progloss --multi-scale --lambda-distill 0.2 \
  --lambda-open 0.05 --unk-theta-obj 0.60 --unk-max-cos-thr 0.25 \
  --dense-teacher "$DINO_TEACHER" --dense-teacher-weight "$DINO_WEIGHT" --dense-teacher-size 512 \
  --text-jitter 0.03 --tau-max 20.0 \
  --num-steps 2 --p-step3 0.15 --use-ema \
  --imgsz 640 --batch 64 --workers 8 \
  --epochs "$EPOCHS" --close-mosaic 2 --eval-interval 1 --save-steps 5000 \
  --lr0 1.5e-4 --backbone-lr-scale 0.04 --reprta-lr-scale 0.15 --weight-decay 5e-4 \
  --log-steps 300 --amp-dtype bf16 \
  --save-dir "$SAVE_DIR"
