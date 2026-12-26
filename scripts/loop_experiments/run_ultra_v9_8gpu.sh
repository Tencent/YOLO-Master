#!/usr/bin/env bash
# Ultra-v9 (8xA100): Contractive Recurrent Dynamics + OpenGround-v2
# Warm-starts from Soup v8 (0.50*E04 + 0.50*E05: 49.70% ZS-COCO 640px / 45.84% LVIS 800px)
# and enables all 4 backward-compatible Ultra-v9 upgrades from commit 70ead257:
#   1. Per-scale damping on t>=2:  --scale-damp 0.25,0.65,1.0  (preserves P3 small-object sharpness)
#   2. Zero-init P5 broadcast:     --p5-broadcast              (global context into P3/P4 for t>=2)
#   3. DEQ contraction reg:        --lambda-deq 0.15 --deq-rho 0.70 (prevents K=4 drift rebound)
#   4. K={1,2,3,4} curriculum:     --p-step3 0.20 --p-step4 0.15 --k-curriculum --cascade-power 1.5
#
# Usage:
#   bash scripts/loop_experiments/run_ultra_v9_8gpu.sh [INIT_CKPT] [DATA_YAML] [SAVE_DIR]
set -euo pipefail

INIT_CKPT="${1:-runs/loop_ov/v8_fastvit_u_s4_768d_bidir_dinov3_openground2m7_6e/eval_soup_e04_50_e05_50/soup_v8_e04_50_e05_50.pt}"
DATA_YAML="${2:-/comp_robot/home/xu.lin/datasets/super18k_openground_2m7_v2/super18k_openground_v2_18k.yaml}"
SAVE_DIR="${3:-runs/loop_ov/v9_fastvit_u_s4_768d_contract_opengroundv2_6e}"

CFG="${CFG:-ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v8_s4_768d.yaml}"
TEXT_PROTO="${TEXT_PROTO:-/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_20k_mclip2s4_768d.pt}"
DINO_TEACHER="${DINO_TEACHER:-/comp_robot/home/xu.lin/ckpts/dinov3-vitl16-pretrain-lvd1689m}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
PORT="${MASTER_PORT:-29731}"

mkdir -p "$SAVE_DIR"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

echo "=== Ultra-v9 (8xA100, Contractive Loop + OpenGround-v2) ==="
echo "  Init Ckpt : ${INIT_CKPT}"
echo "  Data YAML : ${DATA_YAML}"
echo "  Save Dir  : ${SAVE_DIR}"
echo "  Protos    : ${TEXT_PROTO}"

"$PY" -m torch.distributed.run --nproc_per_node=8 --master_port="$PORT" \
  scripts/train_loop_probe.py \
  --cfg "$CFG" \
  --weights "$INIT_CKPT" \
  --data "$DATA_YAML" \
  --text-prototypes "$TEXT_PROTO" \
  --obj-neg-mode loop_geo \
  --dynamic-vocab "${DYNAMIC_VOCAB:-160}" \
  --dynamic-vocab-core "${DYNAMIC_VOCAB_CORE:-365}" \
  --hard-neg-ratio 0.35 \
  --hard-neg-min-cos 0.55 \
  --hard-neg-max-cos 0.80 \
  --rare-neg-ratio 0.35 \
  --rare-neg-power 0.5 \
  --sem-neg-ignore-thr 0.82 \
  --stal-small-boost 1.0 \
  --use-progloss \
  --multi-scale \
  --lambda-distill 0.2 \
  --lambda-open 0.05 \
  --unk-theta-obj 0.60 \
  --unk-max-cos-thr 0.25 \
  --dense-teacher "$DINO_TEACHER" \
  --dense-teacher-weight "${DENSE_TEACHER_WEIGHT:-0.25}" \
  --dense-teacher-size 512 \
  --text-jitter 0.03 \
  --tau-max 20.0 \
  --num-steps 2 \
  --p-step3 "${P_STEP3:-0.20}" \
  --p-step4 "${P_STEP4:-0.15}" \
  --k-curriculum \
  --scale-damp "${SCALE_DAMP:-0.25,0.65,1.0}" \
  --p5-broadcast \
  --lambda-deq "${LAMBDA_DEQ:-0.15}" \
  --deq-rho "${DEQ_RHO:-0.70}" \
  --cascade-power "${CASCADE_POWER:-1.5}" \
  --use-ema \
  --imgsz "${IMGSZ:-640}" \
  --batch "${BATCH:-64}" \
  --workers "${WORKERS:-8}" \
  --epochs "${EPOCHS:-6}" \
  --close-mosaic "${CLOSE_MOSAIC:-1}" \
  --eval-interval 1 \
  --save-steps 5000 \
  --lr0 "${LR0:-1.0e-4}" \
  --backbone-lr-scale "${BACKBONE_LR_SCALE:-0.04}" \
  --reprta-lr-scale "${REPRTA_LR_SCALE:-0.15}" \
  --weight-decay 5e-4 \
  --log-steps 300 \
  --amp-dtype bf16 \
  --save-dir "$SAVE_DIR"
