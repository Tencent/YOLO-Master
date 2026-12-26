#!/usr/bin/env bash
set -euo pipefail

# Hyper-tier (C-RADIOv4-SO400M Prelude + C=512 Loop + 768-d V3-SemFB) 8xA100 launcher.
# Combines:
#   - RADIOPreludeBackbone (last 4 timm blocks + norm unfrozen: ~60.96M + 4.35M adapter)
#   - DINOv3-ViTL16 dense KD (CKA=0.0542 dense complementarity verified on COCO val)
#   - OpenGround-v3 sequential tar shards + 6-col two-tier soft weights + Super50K DAG
#   - Ultra-v10 loop stability: use_step_gates + reuse_sem_topk_idx + res_clamp=50.0 + p5_broadcast
#   - Optional NMS-Free toggle: NMS_FREE=1 bash scripts/loop_experiments/run_hyper_radio_v4_8gpu.sh

SAVE_DIR="${1:-runs/loop_ov/hyper_radiov4_c512_768d_opengroundv3_super50k_3e}"
SHARD_MANIFEST="/comp_robot/home/xu.lin/datasets/openground_v3_soft_shards/manifest.jsonl"
PROTO_50K="/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_50k_mclip2s4_768d.pt"
DAG_50K="/comp_robot/home/xu.lin/datasets/super_ontology_50k/super_ontology_50k_dag.json"
YAML_HYPER="ultralytics/cfg/models/loop/yolo_master_loop_hyper_radio_v4.yaml"
DATA_YAML="/comp_robot/home/xu.lin/datasets/super18k_openground_2m7_v2/super18k_openground_v2_18k.yaml"
PY="${PY:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
PORT="${PORT:-29761}"
EPOCHS="${EPOCHS:-3}"
BATCH="${BATCH:-32}"

EXTRA_FLAGS=()
if [[ "${NMS_FREE:-0}" == "1" ]]; then
  EXTRA_FLAGS+=(--nms-free --lambda-o2o "${LAMBDA_O2O:-0.5}")
fi

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
mkdir -p "$SAVE_DIR"

echo "[Hyper-RADIOv4] Launching 8xA100 -> $SAVE_DIR (epochs=$EPOCHS, batch=$BATCH, nms_free=${NMS_FREE:-0})"
"$PY" -m torch.distributed.run --nproc_per_node=8 --master_port="$PORT" scripts/train_loop_probe.py \
  --cfg "$YAML_HYPER" \
  --data "$DATA_YAML" \
  --shard-manifest "$SHARD_MANIFEST" \
  --text-prototypes "$PROTO_50K" \
  --ontology-dag "$DAG_50K" \
  --use-soft-label-weights \
  --obj-neg-mode loop_geo \
  --dynamic-vocab 160 \
  --dynamic-vocab-core 365 \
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
  --dense-teacher /comp_robot/home/xu.lin/ckpts/dinov3-vitl16-pretrain-lvd1689m \
  --dense-teacher-weight 0.30 \
  --dense-teacher-size 512 \
  --text-jitter 0.03 \
  --tau-max 20.0 \
  --num-steps 2 \
  --p-step3 0.20 \
  --p-step4 0.15 \
  --k-curriculum \
  --p5-broadcast \
  --use-step-gates \
  --reuse-sem-topk-idx \
  --high-step-alpha-init 0.0 \
  --res-clamp 50.0 \
  --lambda-deq 0.15 \
  --deq-rho 0.70 \
  --cascade-power 1.5 \
  --use-ema \
  --imgsz 640 \
  --batch "$BATCH" \
  --workers 8 \
  --epochs "$EPOCHS" \
  --close-mosaic 1 \
  --eval-interval 1 \
  --save-steps 5000 \
  --lr0 1.2e-4 \
  --backbone-lr-scale 0.05 \
  --reprta-lr-scale 0.15 \
  --weight-decay 5e-4 \
  --log-steps 300 \
  --amp-dtype bf16 \
  "${EXTRA_FLAGS[@]}" \
  --save-dir "$SAVE_DIR" 2>&1 | tee "$SAVE_DIR/train.log"
