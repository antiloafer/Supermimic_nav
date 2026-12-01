#!/bin/bash
# V1 Omnidirectional Agile Walking 2-GPU Training Launcher (3-DoF unlocked waist mode_machine=5 + waist_coupling).
#
# Warm-starts HybridPolicy (1395-D obs, 692-D goal) + 170-D WorldModel via exact Layer-0 surgery from
# logs/lafan1_paper_2gpu/ckpt_latest.pt and runs the full 55,000-iteration 4-stage curriculum with NO max-hours cap.
#
# Usage (from repository root):
#   bash scripts/train/train_omni_walk_v1.sh [extra sm-train flags...]
#   NPROC=1 RUN_NAME=omni_walk_v1_1gpu bash scripts/train/train_omni_walk_v1.sh

set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1

NPROC=${NPROC:-2}
RUN_NAME=${RUN_NAME:-omni_walk_v1_2gpu}
WARMSTART_CKPT=${WARMSTART_CKPT:-logs/lafan1_paper_2gpu/ckpt_latest.pt}
LIBRARY=${LIBRARY:-data/library/loco_v1_compact.pt}
DEPLOY_TABLE=${DEPLOY_TABLE:-deploy_artifacts/loco_v1_deploy_table.npz}
TOTAL_ITERS=${TOTAL_ITERS:-55000}

if [ ! -f "$LIBRARY" ]; then
  echo "[train_omni_walk_v1] Building omnidirectional locomotion library -> $LIBRARY"
  prep_args=(--lafan-npz-dir data/npz/lafan1 --out-lib "$LIBRARY" --out-deploy "$DEPLOY_TABLE")
  if [ -n "${BONES_RAW_DIR:-}" ] && [ -d "${BONES_RAW_DIR}" ]; then
    prep_args+=(--bones-raw-dir "$BONES_RAW_DIR")
  elif [ -d "data/raw/bones_seed/g1" ]; then
    prep_args+=(--bones-raw-dir "data/raw/bones_seed/g1")
  fi
  uv run python scripts/data/prepare_omni_loco_v1.py "${prep_args[@]}"
fi

args=(
  --omni-walk
  --run-name "$RUN_NAME"
  --data.library "$LIBRARY"
  --env.num-envs "${NUM_ENVS:-4096}"
  --policy-trainer.batch-size "${POLICY_BATCH:-2048}"
  --schedule.total-iterations "$TOTAL_ITERS"
  --schedule.checkpoint-interval "${CKPT_INTERVAL:-4000}"
  --schedule.log-interval 50
)

if [ -n "${RESUME_CKPT:-}" ]; then
  args+=(--resume "$RESUME_CKPT")
else
  [ -f "$WARMSTART_CKPT" ] || { echo "missing WARMSTART_CKPT: $WARMSTART_CKPT" >&2; exit 1; }
  args+=(--warmstart-ckpt "$WARMSTART_CKPT")
fi

# Intentionally NO default --schedule.max-hours cap so the full 55k 4-stage curriculum completes uninterrupted.
if [ -n "${MAX_HOURS:-}" ]; then
  args+=(--schedule.max-hours "$MAX_HOURS")
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p logs
if [ "$NPROC" -gt 1 ]; then
  exec uv run torchrun --nproc_per_node="$NPROC" -m supermimic.scripts.train "${args[@]}" "$@"
else
  exec uv run sm-train "${args[@]}" "$@"
fi
