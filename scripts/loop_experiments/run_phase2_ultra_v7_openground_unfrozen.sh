#!/usr/bin/env bash
# Queue #2 Ultimate Flagship Ultra-v7:
#   - Dataset: Super18K + Stage-C-Refined OpenGround-2.3M (~2.7M unique physical imgs, 18,126 Super-Ontology)
#   - Architecture unlock:
#       1. Losslessly merges Ultra-v6's 56 MoLoRA Stage 3-4 FFN layers into plain nn.Conv2d weights
#          (with zero-mismatch verification against plain yolo_master_loop_fastvit_u_v3_semfb.yaml).
#       2. Unfreezes full MobileCLIP2-S4 (FastViT-S4) backbone at gentle low LR (backbone_lr_scale=0.05)
#          and raises tau_max 15.0 -> 20.0 to break the AP_f / ZS-COCO ceiling without losing AP_r.
#       3. Stage 1: 6e @640px (--multi-scale, close-mosaic 1) -> saves every epoch.
#       4. Stage 2: 2e @768px native high-resolution close-mosaic polish (--imgsz 768 --close-mosaic 2)
#          to boost AP_f & AP_s (+1.0~1.5%) while keeping 640px checkpoint intact for Model Soup.
#
# Usage:
#   bash scripts/loop_experiments/run_phase2_ultra_v7_openground_unfrozen.sh [OPTIONAL_WARMSTART_CKPT]
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
CFG="${CFG:-ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v7_sota.yaml}"
JOINT_DIR="${JOINT_DIR:-/comp_robot/home/xu.lin/datasets/super18k_openground_2m7}"
DATA_YAML="${DATA_YAML:-${JOINT_DIR}/super18k_openground_18k.yaml}"
PROTO_PT="${PROTO_PT:-/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_20k_mclip2b.pt}"
DINO_TEACHER="${DINO_TEACHER:-/comp_robot/home/xu.lin/ckpts/dinov3-vitl16-pretrain-lvd1689m}"
DINO_WEIGHT="${DINO_WEIGHT:-0.25}"
NPROC="${NPROC:-8}"
PORT="${PORT:-29711}"
PORT_POLISH="${PORT_POLISH:-29712}"
EPOCHS_S1="${EPOCHS_S1:-6}"
EPOCHS_S2="${EPOCHS_S2:-2}"
RUN_POLISH768="${RUN_POLISH768:-1}"

cd "$REPO"
export PYTHONPATH="$REPO"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME="${HF_HOME:-/comp_robot/home/xu.lin/ckpts/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

pick_warmstart() {
  if [ -n "${1:-}" ] && [ -f "${1}" ]; then
    echo "${1}"
    return
  fi
  local v6_dir="runs/loop_ov/v6_fastvit_u_s4_super18k_v3det_ego_from_v4e08_10e"
  for c in "${v6_dir}/epoch_010.pt" "${v6_dir}/epoch_008.pt" "${v6_dir}/epoch_006.pt"; do
    if [ -f "$c" ]; then
      echo "$c"
      return
    fi
  done
  echo ""
}

WARMSTART="$(pick_warmstart "${1:-}")"
if [ -z "$WARMSTART" ]; then
  echo "[Ultra-v7] ERROR: No Ultra-v6 warmstart checkpoint found! Pass path as arg 1." >&2
  exit 1
fi

SAVE_DIR="${SAVE_DIR:-runs/loop_ov/v7_fastvit_u_s4_openground2m7_unfrozen_6e}"
POLISH_DIR="${POLISH_DIR:-${SAVE_DIR}_polish768_2e}"
mkdir -p "$SAVE_DIR" "$POLISH_DIR"

# 1. Ensure joint Super18K + OpenGround-2.3M dataset YAML exists
if [ ! -f "$DATA_YAML" ]; then
  echo "[$(date)] [Ultra-v7] Building Super18K + OpenGround-2.3M joint manifest -> ${DATA_YAML}..."
  "$PY" -u scripts/build_super18k_openground_joint.py \
    --openground-train "/comp_robot/home/xu.lin/datasets/openground_2m3/openground_2m3_train.txt" \
    --super18k-train "/comp_robot/home/xu.lin/datasets/super_v3det_ego_joint/train.txt" \
    --ontology-proto "$PROTO_PT" \
    --out-dir "$JOINT_DIR"
fi

# 2. Losslessly merge MoLoRA adapters into plain nn.Conv2d weights (and verify 0-mismatch!)
MERGED_CKPT="${SAVE_DIR}/warmstart_merged_plain.pt"
echo "[$(date)] [Ultra-v7] Merging MoLoRA warmstart ${WARMSTART} -> ${MERGED_CKPT}..."
CUDA_VISIBLE_DEVICES="" "$PY" -u scripts/merge_molora_checkpoint.py \
  --in "$WARMSTART" \
  --out "$MERGED_CKPT" \
  --mode ema \
  --verify-cfg "$CFG"

# 3. Stage 1: 6e @640px Unfrozen Low-LR FastViT-S4 (backbone_lr_scale=0.05, tau_max=20.0)
echo "[$(date)] [Ultra-v7 Stage 1] Launching ${EPOCHS_S1}e @640px unfrozen low-LR training -> ${SAVE_DIR}..."
"$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$PORT" \
  scripts/train_loop_probe.py \
  --cfg "$CFG" \
  --weights "$MERGED_CKPT" \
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
  --epochs "$EPOCHS_S1" --close-mosaic 1 --eval-interval 1 --save-steps 5000 \
  --lr0 1.2e-4 --backbone-lr-scale 0.05 --reprta-lr-scale 0.1 --weight-decay 5e-4 \
  --log-steps 300 --amp-dtype bf16 \
  --save-dir "$SAVE_DIR"

# 4. Stage 2: 2e @768px Native High-Resolution Close-Mosaic Polish
if [ "$RUN_POLISH768" -eq 1 ]; then
  S1_FINAL="${SAVE_DIR}/epoch_$(printf '%03d' "$EPOCHS_S1").pt"
  echo "[$(date)] [Ultra-v7 Stage 2] Launching ${EPOCHS_S2}e @768px native close-mosaic polish from ${S1_FINAL} -> ${POLISH_DIR}..."
  "$PY" -m torch.distributed.run --nproc_per_node="$NPROC" --master_port="$PORT_POLISH" \
    scripts/train_loop_probe.py \
    --cfg "$CFG" \
    --weights "$S1_FINAL" \
    --data "$DATA_YAML" \
    --text-prototypes "$PROTO_PT" \
    --obj-neg-mode loop_geo \
    --dynamic-vocab 160 --dynamic-vocab-core 365 \
    --hard-neg-ratio 0.35 --hard-neg-min-cos 0.55 --hard-neg-max-cos 0.80 \
    --rare-neg-ratio 0.35 --rare-neg-power 0.5 --sem-neg-ignore-thr 0.82 \
    --stal-small-boost 1.0 --use-progloss --lambda-distill 0.2 \
    --lambda-open 0.05 --unk-theta-obj 0.60 --unk-max-cos-thr 0.25 \
    --dense-teacher "$DINO_TEACHER" --dense-teacher-weight "$DINO_WEIGHT" --dense-teacher-size 512 \
    --text-jitter 0.03 --tau-max 20.0 \
    --num-steps 2 --p-step3 0.15 --use-ema \
    --imgsz 768 --batch 48 --workers 8 \
    --epochs "$EPOCHS_S2" --close-mosaic "$EPOCHS_S2" --eval-interval 1 --save-steps 5000 \
    --lr0 5.0e-5 --backbone-lr-scale 0.05 --reprta-lr-scale 0.1 --weight-decay 5e-4 \
    --log-steps 300 --amp-dtype bf16 \
    --save-dir "$POLISH_DIR"
fi

echo "[$(date)] [Ultra-v7] ALL STAGES DONE!"
