#!/usr/bin/env bash
# Automated EE2 Zero-Idle Relay Queue after Hyper-RADIOv4 (PID 217309) finishes.
# Strictly isolated from active EE1 Ultra-v10: uses .staging_f192ea35 via PYTHONPATH for Table B.
set -euo pipefail

REPO="/vepfs_comp_robot/comp_robot/home/xu.lin/codes/YOLO-Master-Loop"
STAGING="/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.staging_f192ea35"
PY="/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python"
HYPER_PID="${HYPER_PID:-217309}"
HYPER_EVAL_PID="${HYPER_EVAL_PID:-236135}"

HYPER_DIR="runs/loop_ov/hyper_radiov4_c512_768d_opengroundv3_super50k_3e"
HYPER_CFG="ultralytics/cfg/models/loop/yolo_master_loop_hyper_radio_v4.yaml"
V10_DIR="runs/loop_ov/v10_fastvit_u_s4_768d_opengroundv3_super50k_6e"
V10_CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v10_s4_768d.yaml"
EV="runs/loop_ov/v10_fastvit_u_s4_768d_opengroundv3_super50k_6e/eval_e001/eval_loop_zeroshot_v10.py"

LVIS_VAL="/comp_robot/home/xu.lin/public_data/lvis/lvis_v1_val.json"
COCO_VAL="/comp_robot/home/xu.lin/public_data/coco2017/annotations/instances_val2017.json"
IMG_DIR="/comp_robot/home/xu.lin/datasets/coco2017_unified"
COCO_PROTO="/comp_robot/home/xu.lin/datasets/clip_prototypes/coco_mclip2s4_768d.pt"
LVIS_PROTO="/comp_robot/home/xu.lin/datasets/clip_prototypes/lvis_mclip2s4_768d_syn.pt"

cd "$REPO"
echo "[EE2-RELAY] STARTED $(date) | waiting on HYPER_PID=$HYPER_PID HYPER_EVAL_PID=$HYPER_EVAL_PID"

while kill -0 "$HYPER_PID" 2>/dev/null || kill -0 "$HYPER_EVAL_PID" 2>/dev/null; do
  sleep 120
done
echo "[EE2-RELAY] Hyper-RADIOv4 exited cleanly at $(date). Waiting 15s for GPU memory flush..."
sleep 15

# =====================================================================
# STAGE 1: 8-GPU Parallel Final Eval (Hyper E003/E002 + Ultra-v10 E003)
# Includes OFFICIAL LVIS v1 full val (19,809 imgs, NO --lvis-minival)!
# =====================================================================
eval_ckpt_8gpu() {
  local tag="$1"
  local cfg="$2"
  local ckpt="$3"
  local out="$4"
  if [[ ! -f "$ckpt" ]]; then
    echo "[EE2-RELAY] SKIP $tag (missing $ckpt)"
    return 0
  fi
  mkdir -p "$out"
  echo "[EE2-RELAY] STAGE 1 EVAL $tag START $(date)"
  export PYTHONPATH="$REPO:${PYTHONPATH:-}"
  for k in 1 2 3 4; do
    gpu=$((k - 1))
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u "$EV" \
      --cfg "$cfg" --weights "$ckpt" --text-prototypes "$COCO_PROTO" \
      --ann-json "$COCO_VAL" --img-dir "$IMG_DIR" --dataset coco \
      --p5-broadcast --amp-dtype bf16 --max-nms 30000 --num-steps "$k" --imgsz 640 --batch 16 --workers 4 \
      --save-json "$out/${tag}_coco_k${k}_bf16.json" > "$out/${tag}_coco_k${k}_bf16.log" 2>&1 &
  done
  CUDA_VISIBLE_DEVICES=4 "$PY" -u "$EV" \
    --cfg "$cfg" --weights "$ckpt" --text-prototypes "$LVIS_PROTO" \
    --ann-json "$LVIS_VAL" --img-dir "$IMG_DIR" --dataset lvis --lvis-minival --fixed-ap \
    --p5-broadcast --score-mode obj_sqrt_cls --amp-dtype fp16 --max-nms 30000 --num-steps 2 --imgsz 640 --batch 16 --workers 4 \
    --save-json "$out/${tag}_lvis_minival_640.json" > "$out/${tag}_lvis_minival_640.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=5 "$PY" -u "$EV" \
    --cfg "$cfg" --weights "$ckpt" --text-prototypes "$LVIS_PROTO" \
    --ann-json "$LVIS_VAL" --img-dir "$IMG_DIR" --dataset lvis --lvis-minival --fixed-ap \
    --p5-broadcast --score-mode obj_sqrt_cls --amp-dtype fp16 --max-nms 30000 --num-steps 2 --imgsz 800 --batch 16 --workers 4 \
    --save-json "$out/${tag}_lvis_minival_800.json" > "$out/${tag}_lvis_minival_800.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=6 "$PY" -u "$EV" \
    --cfg "$cfg" --weights "$ckpt" --text-prototypes "$LVIS_PROTO" \
    --ann-json "$LVIS_VAL" --img-dir "$IMG_DIR" --dataset lvis --fixed-ap \
    --p5-broadcast --score-mode obj_sqrt_cls --amp-dtype fp16 --max-nms 30000 --num-steps 2 --imgsz 640 --batch 16 --workers 4 \
    --save-json "$out/${tag}_lvis_fullval_640.json" > "$out/${tag}_lvis_fullval_640.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=7 "$PY" -u "$EV" \
    --cfg "$cfg" --weights "$ckpt" --text-prototypes "$LVIS_PROTO" \
    --ann-json "$LVIS_VAL" --img-dir "$IMG_DIR" --dataset lvis --fixed-ap \
    --p5-broadcast --score-mode obj_sqrt_cls --amp-dtype fp16 --max-nms 30000 --num-steps 2 --imgsz 800 --batch 16 --workers 4 \
    --save-json "$out/${tag}_lvis_fullval_800.json" > "$out/${tag}_lvis_fullval_800.log" 2>&1 &
  wait
  echo "[EE2-RELAY] STAGE 1 EVAL $tag DONE $(date)"
}

eval_ckpt_8gpu "hyper_e003" "$HYPER_CFG" "$HYPER_DIR/epoch_003.pt" "$HYPER_DIR/eval_e003"
eval_ckpt_8gpu "hyper_e002" "$HYPER_CFG" "$HYPER_DIR/epoch_002.pt" "$HYPER_DIR/eval_e002"
eval_ckpt_8gpu "v10_e003" "$V10_CFG" "$V10_DIR/epoch_003.pt" "$V10_DIR/eval_e003"

# =====================================================================
# STAGE 2 (P0): Track A Fair Academic Track (O365 + GoldG ONLY)
# =====================================================================
echo "[EE2-RELAY] STAGE 2 TRACK A START $(date)"
export REPO="$REPO"
export PY="$PY"
for spec in "small 2 29771" "small 1 29772" "large 2 29773" "large 1 29774"; do
  read -r tier k port <<< "$spec"
  echo "[EE2-RELAY] Track A TIER=$tier K=$k START $(date)"
  TIER="$tier" K_STEPS="$k" PORT="$port" bash scripts/loop_experiments/run_track_a_yoloe_fair.sh
  echo "[EE2-RELAY] Track A TIER=$tier K=$k DONE $(date)"
done

# =====================================================================
# STAGE 3 (P1): Table B SharedLoopBlock + OpenCodaHead 14-Mode Ablation
# Safely installs staged f192ea35 loop.py + train_loop_probe.py into $REPO
# (Track A runs ~20-30h, so EE1 Ultra-v10 will have already completed; we check anyway).
# =====================================================================
echo "[EE2-RELAY] STAGE 3 TABLE B START $(date)"
if [[ -f "$STAGING/ultralytics/nn/modules/loop.py" && -f "$STAGING/scripts/train_loop_probe.py" ]]; then
  echo "[EE2-RELAY] Installing staged f192ea35 loop.py + train_loop_probe.py into $REPO"
  cp "$STAGING/ultralytics/nn/modules/loop.py" "$REPO/ultralytics/nn/modules/loop.py"
  cp "$STAGING/scripts/train_loop_probe.py" "$REPO/scripts/train_loop_probe.py"
  for spec in \
    "full 29810" "unshared 29811" "shared_bn 29812" "no_f0 29813" \
    "no_film 29814" "no_fb 29815" "no_semfb 29816" "no_step_gates 29817" \
    "no_p5_bcast 29818" "no_hi_alpha 29819" "no_res_clamp 29820" \
    "no_reprta 29821" "box_shortcut 29822" "nms_free 29823"; do
    read -r m port <<< "$spec"
    echo "[EE2-RELAY] Table B MODE=$m START $(date)"
    MODE="$m" BASE_PORT="$port" EPOCHS=6 BATCH=128 \
      bash "$REPO/scripts/loop_experiments/run_loop_module_ablation_s.sh"
    echo "[EE2-RELAY] Table B MODE=$m DONE $(date)"
  done
else
  echo "[EE2-RELAY] WARNING: staging dir missing, skipping Table B"
fi

echo "[EE2-RELAY] ALL RELAY STAGES COMPLETE at $(date)!"
