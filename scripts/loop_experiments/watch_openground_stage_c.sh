#!/usr/bin/env bash
# Queue #1 Unattended Watcher:
#   1. Polls until OpenGround-2.3M Stage A + Stage B (Snap) finish cleanly.
#   2. Picks the best available Ultra-v6 verifier checkpoint (E10 > E08 > E06 > v4 E16).
#   3. Launches 8-GPU Stage C Closed-Loop Self-Verification & WBF Box Refinement.
#   4. Builds the zero-duplicate Super18K + OpenGround-2.3M joint dataset YAML (~2.7M imgs)
#      so Ultra-v7 can start immediately.
#
# Usage:
#   nohup bash scripts/loop_experiments/watch_openground_stage_c.sh [OPTIONAL_VERIFY_WEIGHTS] \
#     > /comp_robot/home/xu.lin/datasets/openground_2m3/logs/watch_stage_c.log 2>&1 < /dev/null &
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY_YOLO="${PY_YOLO:-/vepfs_comp_robot/comp_robot/home/xu.lin/codes/.artifacts/yolo_master_coco_venv/bin/python}"
OUT_DIR="${OUT_DIR:-/comp_robot/home/xu.lin/datasets/openground_2m3}"
JOINT_DIR="${JOINT_DIR:-/comp_robot/home/xu.lin/datasets/super18k_openground_2m7}"
LOG_DIR="$OUT_DIR/logs"
POLL_SECONDS="${POLL_SECONDS:-120}"
USER_VERIFY_WEIGHTS="${1:-${VERIFY_WEIGHTS:-}}"

cd "$REPO"
export PYTHONPATH="$REPO"
mkdir -p "$LOG_DIR"

echo "[$(date)] [Watch Stage C] Started. Waiting for OpenGround-2.3M Stage B completion..."

while true; do
  snap_done=0
  if [ -f "$LOG_DIR/snap.log" ] && grep -q "OpenGround-2.3M Snap DONE" "$LOG_DIR/snap.log"; then
    snap_done=1
  fi
  extract_or_snap_alive=0
  if pgrep -f "pseudo_label_florence2_cap2m.py" >/dev/null 2>&1; then
    extract_or_snap_alive=1
  fi

  if [ "$snap_done" -eq 1 ] && [ "$extract_or_snap_alive" -eq 0 ] && [ -s "$OUT_DIR/stage_b_meta/records.jsonl" ]; then
    echo "[$(date)] [Watch Stage C] Stage B confirmed DONE and no extract/snap process running!"
    break
  fi
  echo "[$(date)] [Watch Stage C] Still waiting (snap_done=${snap_done}, alive=${extract_or_snap_alive}). Sleeping ${POLL_SECONDS}s..."
  sleep "$POLL_SECONDS"
done

# Select best available Ultra-v6 verifier checkpoint (ensure file is not currently being written)
pick_verifier() {
  if [ -n "$USER_VERIFY_WEIGHTS" ] && [ -f "$USER_VERIFY_WEIGHTS" ]; then
    echo "$USER_VERIFY_WEIGHTS"
    return
  fi
  local v6_dir="runs/loop_ov/v6_fastvit_u_s4_super18k_v3det_ego_from_v4e08_10e"
  local candidates=(
    "${v6_dir}/epoch_010.pt"
    "${v6_dir}/epoch_008.pt"
    "${v6_dir}/epoch_006.pt"
    "runs/loop_ov/v4_fastvit_u_s4_denoised3x_semmolora_16e/epoch_016.pt"
  )
  for c in "${candidates[@]}"; do
    if [ -f "$c" ]; then
      local sz
      sz=$(stat -c%s "$c" 2>/dev/null || stat -f%z "$c" 2>/dev/null || echo 0)
      if [ "$sz" -gt 100000000 ]; then
        echo "$c"
        return
      fi
    fi
  done
  echo ""
}

VERIFY_CKPT="$(pick_verifier)"
if [ -z "$VERIFY_CKPT" ]; then
  echo "[$(date)] [Watch Stage C] ERROR: No valid Ultra verifier checkpoint found!" >&2
  exit 1
fi
echo "[$(date)] [Watch Stage C] Selected verifier checkpoint: ${VERIFY_CKPT}"

# Wait briefly if Mode C REC is still finishing on GPUs (optional safety; max 30 min)
for _ in $(seq 1 30); do
  if ! pgrep -f "train_loop_rec.py" >/dev/null 2>&1; then
    break
  fi
  echo "[$(date)] [Watch Stage C] Mode C REC still running; waiting 60s before launching 8-GPU Stage C..."
  sleep 60
done

echo "[$(date)] [Watch Stage C] Launching 8-GPU Stage C Closed-Loop Self-Verification & WBF Refinement..."
for gpu in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES="$gpu" "$PY_YOLO" -u scripts/verify_openground_closed_loop.py \
    --meta-jsonl "$OUT_DIR/stage_b_meta/records.jsonl" \
    --weights "$VERIFY_CKPT" \
    --num-shards 8 \
    --shard-id "$gpu" \
    --batch 48 \
    --workers 6 \
    --device cuda:0 \
    > "$LOG_DIR/verify_shard_${gpu}.log" 2>&1 &
done
wait

echo "[$(date)] [Watch Stage C] Stage C DONE! Per-shard summary:"
grep "DONE]" "$LOG_DIR"/verify_shard_*.log || true

echo "[$(date)] [Watch Stage C] Building Super18K + OpenGround-2.3M joint manifest -> ${JOINT_DIR}..."
"$PY_YOLO" -u scripts/build_super18k_openground_joint.py \
  --openground-train "$OUT_DIR/openground_2m3_train.txt" \
  --super18k-train "/comp_robot/home/xu.lin/datasets/super_v3det_ego_joint/train.txt" \
  --ontology-proto "/comp_robot/home/xu.lin/datasets/clip_prototypes/super_ontology_20k_mclip2b.pt" \
  --out-dir "$JOINT_DIR" \
  > "$LOG_DIR/build_joint_2m7.log" 2>&1
cat "$LOG_DIR/build_joint_2m7.log"

echo "[$(date)] [Watch Stage C] ALL DONE! Ready to launch Ultra-v7."

if [ "${AUTO_LAUNCH_V7:-0}" -eq 1 ]; then
  echo "[$(date)] [Watch Stage C] AUTO_LAUNCH_V7=1 enabled! Checking for any active train_loop_probe.py..."
  for _ in $(seq 1 60); do
    if ! pgrep -f "train_loop_probe.py" >/dev/null 2>&1; then
      break
    fi
    echo "[$(date)] [Watch Stage C] Another train_loop_probe.py is still finishing; waiting 60s..."
    sleep 60
  done
  V7_WARMSTART="$(pick_verifier)"
  echo "[$(date)] [Watch Stage C] Auto-launching Ultra-v7 from warmstart=${V7_WARMSTART}..."
  bash "$REPO/scripts/loop_experiments/run_phase2_ultra_v7_openground_unfrozen.sh" "$V7_WARMSTART" \
    > "$REPO/runs/loop_ov/ultra_v7_autolaunch.log" 2>&1
  echo "[$(date)] [Watch Stage C] Ultra-v7 run finished!"
fi
