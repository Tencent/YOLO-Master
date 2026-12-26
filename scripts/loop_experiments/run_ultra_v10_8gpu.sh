#!/usr/bin/env bash
set -euo pipefail

# Ultra-v10 8xA100 launcher:
#   - max_steps=4 independent Step-Private BN/FiLM slots (no K=3/4 collision)
#   - high_step_alpha_init=0.0 (exact K=4 == K=3 == K=2 monotonic start)
#   - res_clamp=50.0 (FP32 residual accumulation -> zero FP16 NaN)
#   - use_step_gates (foreground open, background damped) + reuse_sem_topk_idx
#   - OpenGround-v3 sequential tar shards + 6-col two-tier soft weights + Super50K DAG

WEIGHTS="${1:-runs/loop_ov/v8_fastvit_u_s4_768d_bidir_dinov3_openground2m7_6e/eval_soup_e04_50_e05_50/soup_v8_e04_50_e05_50.pt}"
SAVE_DIR="${2:-runs/loop_ov/v10_fastvit_u_s4_768d_opengroundv3_super50k_6e}"
SHARD_MANIFEST="/comp_robot/home/xu.lin/datasets/openground_v3_soft_shards/manifest.jsonl"
PROTO_50K="/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_50k_mclip2s4_768d.pt"
DAG_50K="/comp_robot/home/xu.lin/datasets/super_ontology_50k/super_ontology_50k_dag.json"
YAML_V10="ultralytics/cfg/models/loop/yolo_master_loop_fastvit_u_v10_s4_768d.yaml"
DATA_YAML="/comp_robot/home/xu.lin/datasets/super18k_openground_2m7_v2/super18k_openground_v2_18k.yaml"

PY="/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
mkdir -p "$SAVE_DIR"

echo "[Ultra-v10] Launching 8xA100 -> $SAVE_DIR (warm-start: $WEIGHTS)"
"$PY" -m torch.distributed.run --nproc_per_node=8 --master_port=29741 scripts/train_loop_probe.py \
  --cfg "$YAML_V10" \
  --weights "$WEIGHTS" \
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
  --dense-teacher-weight 0.25 \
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
  --batch 64 \
  --workers 8 \
  --epochs 6 \
  --close-mosaic 1 \
  --eval-interval 1 \
  --save-steps 5000 \
  --lr0 1.0e-4 \
  --backbone-lr-scale 0.04 \
  --reprta-lr-scale 0.15 \
  --weight-decay 5e-4 \
  --log-steps 300 \
  --amp-dtype bf16 \
  --save-dir "$SAVE_DIR" 2>&1 | tee "$SAVE_DIR/train.log"
