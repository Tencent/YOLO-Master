#!/usr/bin/env bash
# Automated EE1 Zero-Idle Relay Queue after Ultra-v10 (PID 148455) finishes.
# Stage 1: 8-GPU parallel eval of Ultra-v10 epoch_006 (incl. OFFICIAL LVIS v1 full val 19,809!)
# Stage 2: Safely install staged f192ea35 loop.py + train_loop_probe.py (after EE1 exits!)
# Stage 3: Table D 5-mode Trajectory RDD Ablation (768-d matched Ultra-v10 teacher -> Small)
# Stage 4: Track B Top-Down RDD Cascade (X -> L -> M -> S -> N)
set -euo pipefail

REPO="/vepfs_comp_robot/comp_robot/home/xu.lin/codes/YOLO-Master-Loop"
STAGING="/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.staging_f192ea35"
PY="/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python"
V10_PID="${V10_PID:-148455}"

V10_DIR="runs/loop_ov/v10_fastvit_u_s4_768d_opengroundv3_super50k_6e"
V10_CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v10_s4_768d.yaml"
EV="runs/loop_ov/v10_fastvit_u_s4_768d_opengroundv3_super50k_6e/eval_e001/eval_loop_zeroshot_v10.py"

DATA_OGV3="/comp_robot/home/xu.lin/datasets/super18k_openground_2m7_v2/super18k_openground_v2_18k.yaml"
PROTO_768="/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_50k_mclip2s4_768d.pt"
LVIS_VAL="/comp_robot/home/xu.lin/public_data/lvis/lvis_v1_val.json"
COCO_VAL="/comp_robot/home/xu.lin/public_data/coco2017/annotations/instances_val2017.json"
IMG_DIR="/comp_robot/home/xu.lin/datasets/coco2017_unified"
COCO_PROTO="/comp_robot/home/xu.lin/datasets/clip_prototypes/coco_mclip2s4_768d.pt"
LVIS_PROTO="/comp_robot/home/xu.lin/datasets/clip_prototypes/lvis_mclip2s4_768d_syn.pt"

cd "$REPO"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
echo "[EE1-RELAY] STARTED $(date) | waiting on V10_PID=$V10_PID"

while kill -0 "$V10_PID" 2>/dev/null; do
  sleep 120
done
echo "[EE1-RELAY] Ultra-v10 exited cleanly at $(date). Waiting 15s for GPU flush..."
sleep 15

# Pick best available final Ultra-v10 checkpoint
TEACHER_CKPT=""
for c in epoch_006.pt epoch_005.pt epoch_004.pt epoch_003.pt; do
  if [[ -f "$V10_DIR/$c" ]]; then
    TEACHER_CKPT="$V10_DIR/$c"
    break
  fi
done
if [[ -z "$TEACHER_CKPT" ]]; then
  echo "[EE1-RELAY] ERROR: No Ultra-v10 checkpoint found in $V10_DIR" >&2
  exit 1
fi
TAG="$(basename "$TEACHER_CKPT" .pt)"
echo "[EE1-RELAY] Selected TEACHER_CKPT=$TEACHER_CKPT ($TAG)"

# =====================================================================
# STAGE 1: 8-GPU Parallel Final Eval (incl. OFFICIAL LVIS v1 full val!)
# =====================================================================
OUT="$V10_DIR/eval_${TAG}_final"
mkdir -p "$OUT"
echo "[EE1-RELAY] STAGE 1 EVAL $TAG START $(date)"
for k in 1 2 3 4; do
  gpu=$((k - 1))
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u "$EV" \
    --cfg "$V10_CFG" --weights "$TEACHER_CKPT" --text-prototypes "$COCO_PROTO" \
    --ann-json "$COCO_VAL" --img-dir "$IMG_DIR" --dataset coco \
    --p5-broadcast --amp-dtype fp16 --max-nms 30000 --num-steps "$k" --imgsz 640 --batch 16 --workers 4 \
    --save-json "$OUT/v10_${TAG}_coco_k${k}_fp16.json" > "$OUT/v10_${TAG}_coco_k${k}_fp16.log" 2>&1 &
done
CUDA_VISIBLE_DEVICES=4 "$PY" -u "$EV" \
  --cfg "$V10_CFG" --weights "$TEACHER_CKPT" --text-prototypes "$LVIS_PROTO" \
  --ann-json "$LVIS_VAL" --img-dir "$IMG_DIR" --dataset lvis --lvis-minival --fixed-ap \
  --p5-broadcast --score-mode obj_sqrt_cls --amp-dtype fp16 --max-nms 30000 --num-steps 2 --imgsz 640 --batch 16 --workers 4 \
  --save-json "$OUT/v10_${TAG}_lvis_minival_640.json" > "$OUT/v10_${TAG}_lvis_minival_640.log" 2>&1 &
CUDA_VISIBLE_DEVICES=5 "$PY" -u "$EV" \
  --cfg "$V10_CFG" --weights "$TEACHER_CKPT" --text-prototypes "$LVIS_PROTO" \
  --ann-json "$LVIS_VAL" --img-dir "$IMG_DIR" --dataset lvis --lvis-minival --fixed-ap \
  --p5-broadcast --score-mode obj_sqrt_cls --amp-dtype fp16 --max-nms 30000 --num-steps 2 --imgsz 800 --batch 16 --workers 4 \
  --save-json "$OUT/v10_${TAG}_lvis_minival_800.json" > "$OUT/v10_${TAG}_lvis_minival_800.log" 2>&1 &
CUDA_VISIBLE_DEVICES=6 "$PY" -u "$EV" \
  --cfg "$V10_CFG" --weights "$TEACHER_CKPT" --text-prototypes "$LVIS_PROTO" \
  --ann-json "$LVIS_VAL" --img-dir "$IMG_DIR" --dataset lvis --fixed-ap \
  --p5-broadcast --score-mode obj_sqrt_cls --amp-dtype fp16 --max-nms 30000 --num-steps 2 --imgsz 640 --batch 16 --workers 4 \
  --save-json "$OUT/v10_${TAG}_lvis_fullval_640.json" > "$OUT/v10_${TAG}_lvis_fullval_640.log" 2>&1 &
CUDA_VISIBLE_DEVICES=7 "$PY" -u "$EV" \
  --cfg "$V10_CFG" --weights "$TEACHER_CKPT" --text-prototypes "$LVIS_PROTO" \
  --ann-json "$LVIS_VAL" --img-dir "$IMG_DIR" --dataset lvis --fixed-ap \
  --p5-broadcast --score-mode obj_sqrt_cls --amp-dtype fp16 --max-nms 30000 --num-steps 2 --imgsz 800 --batch 16 --workers 4 \
  --save-json "$OUT/v10_${TAG}_lvis_fullval_800.json" > "$OUT/v10_${TAG}_lvis_fullval_800.log" 2>&1 &
wait
echo "[EE1-RELAY] STAGE 1 EVAL $TAG DONE $(date)"

# =====================================================================
# STAGE 2: Install staged f192ea35 (loop.py + train_loop_probe.py)
# =====================================================================
if [[ -f "$STAGING/ultralytics/nn/modules/loop.py" && -f "$STAGING/scripts/train_loop_probe.py" ]]; then
  echo "[EE1-RELAY] Installing staged f192ea35 into $REPO"
  cp "$STAGING/ultralytics/nn/modules/loop.py" "$REPO/ultralytics/nn/modules/loop.py"
  cp "$STAGING/scripts/train_loop_probe.py" "$REPO/scripts/train_loop_probe.py"
fi

# =====================================================================
# STAGE 3 (P0): Table D 5-Mode Trajectory RDD Ablation (768-d matched!)
# =====================================================================
echo "[EE1-RELAY] STAGE 3 TABLE D RDD ABLATION START $(date)"
PY="$PY" REPO="$REPO" \
  DATA_YAML="$DATA_OGV3" \
  PROTO_PT="$PROTO_768" \
  STUDENT_CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_s_v10_768d.yaml" \
  TEACHER_CFG="$V10_CFG" \
  TEACHER_CKPT="$TEACHER_CKPT" \
  MODE=all EPOCHS=3 CLOSE_MOSAIC=1 BATCH=96 \
  SAVE_ROOT="runs/loop_ov/table_d_rdd_s_768d" \
  bash scripts/loop_experiments/run_rdd_ablation_s.sh
echo "[EE1-RELAY] STAGE 3 TABLE D RDD ABLATION DONE $(date)"

# =====================================================================
# STAGE 4 (P0): Track B Top-Down RDD Cascade (X -> L -> M -> S -> N)
# =====================================================================
echo "[EE1-RELAY] STAGE 4 TRACK B CASCADE START $(date)"
if [[ -f "scripts/loop_experiments/run_track_b_ogv3_rdd.sh" ]]; then
  tidx=0
  for tier in xlarge large medium small nano; do
    echo "[EE1-RELAY] Track B TIER=$tier START $(date)"
    TIER="$tier" TEACHER=ultra_v10 TEACHER_CKPT="$TEACHER_CKPT" PORT="$((29781 + tidx))" \
      bash scripts/loop_experiments/run_track_b_ogv3_rdd.sh
    echo "[EE1-RELAY] Track B TIER=$tier DONE $(date)"
    tidx=$((tidx + 1))
  done
else
  echo "[EE1-RELAY] WARNING: run_track_b_ogv3_rdd.sh missing, skipping Stage 4"
fi

echo "[EE1-RELAY] ALL RELAY STAGES COMPLETE at $(date)!"
