#!/usr/bin/env bash
# Unified 5-Way Parallel Benchmark Evaluator for ANY YOLO-Master-Loop Tier (n / s / m / l / l320 / x / u)
# Evaluates:
#   GPU 0: Zero-Shot COCO val2017 (K=2)
#   GPU 1: Zero-Shot LVIS minival Fixed AP (K=1 Syn, --score-mode cls)
#   GPU 2: Zero-Shot LVIS minival Fixed AP (K=2 Syn, --score-mode cls)
#   GPU 3: Zero-Shot LVIS minival Fixed AP (K=3 Syn, --score-mode cls)
#   GPU 4: Zero-Training Visual + Hybrid Prompt LVIS minival Fixed AP (K=2, 3-shot)
#
# Usage:
#   bash scripts/loop_experiments/eval_all_benchmarks.sh <tier: n|s|m|l|l320|x|u> <ckpt.pt> <out_dir>
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <tier: n|s|m|l|l320|x|u> <ckpt.pt> <out_dir>"
  exit 1
fi

TIER="$1"
CKPT="$2"
OUT="$3"

case "$TIER" in
  n)    CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_n_v3_semfb.yaml" ;;
  s)    CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_v3_semfb.yaml" ;;
  m)    CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_m_s1_v3_semfb.yaml" ;;
  l)    CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_m_v3_semfb.yaml" ;;
  l320) CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_l320_v3_semfb.yaml" ;;
  x)    CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_x_v3_semfb.yaml" ;;
  u)    CFG="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v3_semfb.yaml" ;;
  *) echo "Unknown tier: $TIER (expected: n|s|m|l|l320|x|u)"; exit 1 ;;
esac

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
PROTO_COCO="${PROTO_COCO:-/comp_robot/home/xu.lin/datasets/clip_prototypes/coco_mclip2b.pt}"
PROTO_LVIS="${PROTO_LVIS:-/comp_robot/home/xu.lin/datasets/clip_prototypes/lvis_mclip2b_syn.pt}"
COCO_JSON="${COCO_JSON:-/comp_robot/home/xu.lin/public_data/coco2017/annotations/instances_val2017.json}"
COCO_IMG="${COCO_IMG:-/comp_robot/home/xu.lin/datasets/coco2017_unified/val2017}"
LVIS_JSON="${LVIS_JSON:-/comp_robot/home/xu.lin/public_data/lvis/lvis_v1_val.json}"
LVIS_IMG="${LVIS_IMG:-/comp_robot/home/xu.lin/datasets/coco2017_unified}"

cd "$REPO"
export PYTHONPATH="$REPO"
mkdir -p "$OUT"

echo "[$(date)] Launching 5-way parallel eval for tier=$TIER ckpt=$CKPT -> $OUT"
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/eval_loop_zeroshot.py --cfg "$CFG" --weights "$CKPT" --text-prototypes "$PROTO_COCO" --ann-json "$COCO_JSON" --img-dir "$COCO_IMG" --dataset coco --num-steps 2 --score-mode obj_cls --batch 32 --workers 8 > "$OUT/coco_k2.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 "$PY" scripts/eval_loop_zeroshot.py --cfg "$CFG" --weights "$CKPT" --text-prototypes "$PROTO_LVIS" --ann-json "$LVIS_JSON" --img-dir "$LVIS_IMG" --dataset lvis --lvis-minival --fixed-ap --num-steps 1 --score-mode cls --batch 32 --workers 8 > "$OUT/lvis_syn_cls_k1.log" 2>&1 &
CUDA_VISIBLE_DEVICES=2 "$PY" scripts/eval_loop_zeroshot.py --cfg "$CFG" --weights "$CKPT" --text-prototypes "$PROTO_LVIS" --ann-json "$LVIS_JSON" --img-dir "$LVIS_IMG" --dataset lvis --lvis-minival --fixed-ap --num-steps 2 --score-mode cls --batch 32 --workers 8 > "$OUT/lvis_syn_cls_k2.log" 2>&1 &
CUDA_VISIBLE_DEVICES=3 "$PY" scripts/eval_loop_zeroshot.py --cfg "$CFG" --weights "$CKPT" --text-prototypes "$PROTO_LVIS" --ann-json "$LVIS_JSON" --img-dir "$LVIS_IMG" --dataset lvis --lvis-minival --fixed-ap --num-steps 3 --score-mode cls --batch 32 --workers 8 > "$OUT/lvis_syn_cls_k3.log" 2>&1 &
CUDA_VISIBLE_DEVICES=4 "$PY" scripts/eval_loop_visual_prompt.py --cfg "$CFG" --weights "$CKPT" --text-prototypes "$PROTO_LVIS" --num-steps 2 --shots-per-cat 3 --lambda-bg 0.3 --tau-vis 10.0 --bias-vis -6.5 --alpha-hybrid 0.75 --batch 32 --workers 8 > "$OUT/visual_hybrid_k2.log" 2>&1 &
wait

echo "[$(date)] All 5 benchmarks finished! Summary:"
for f in "$OUT"/*.log; do
  echo "=== $(basename "$f") ==="
  grep -E '"(AP|AP50|AP75|AP_r|AP_c|AP_f|fps|mode)"' "$f" | tail -n 12 || true
done
