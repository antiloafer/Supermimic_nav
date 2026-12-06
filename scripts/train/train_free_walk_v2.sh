#!/bin/bash
# Omni-Walk V2 (`free_walk`) 2-GPU Training Launcher (3-DoF unlocked waist + waist_coupling,
# pure 3D raw velocity commands, lower-body AMP annealing, and dual-impulse push curriculum).
#
# Warm-starts ONLY the 170-D WorldModel via exact 133->170 Layer-0 surgery from
# logs/lafan1_paper_2gpu/ckpt_latest.pt (Policy & Critic initialize from scratch) and runs the
# full 60,000-iteration continuous cosine curriculum with NO default max-hours cap.
#
# Usage (from repository root):
#   RUN_NAME=free_walk_v2_alternate_2gpu bash scripts/train/train_free_walk_v2.sh [extra sm-train flags...]
#   NPROC=1 RUN_NAME=free_walk_v2_1gpu bash scripts/train/train_free_walk_v2.sh

set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1

NPROC=${NPROC:-2}
RUN_NAME=${RUN_NAME:-free_walk_v2_alternate_2gpu}
WARMSTART_WM_CKPT=${WARMSTART_WM_CKPT:-logs/lafan1_paper_2gpu/ckpt_latest.pt}
AMP_LIBRARY=${AMP_LIBRARY:-data/library/amp_loco_v2.pt}
TOTAL_ITERS=${TOTAL_ITERS:-60000}

if [ ! -f "$AMP_LIBRARY" ]; then
  echo "[train_free_walk_v2] Building lower-body AMP dataset -> $AMP_LIBRARY"
  uv run python scripts/data/prepare_amp_loco.py --out "$AMP_LIBRARY"
fi

args=(
  --free-walk
  --run-name "$RUN_NAME"
  --amp.amp-library "$AMP_LIBRARY"
  --env.num-envs "${NUM_ENVS:-4096}"
  --policy-trainer.batch-size "${POLICY_BATCH:-2048}"
  --schedule.total-iterations "$TOTAL_ITERS"
  --schedule.checkpoint-interval "${CKPT_INTERVAL:-4000}"
  --schedule.log-interval 50
)

if [ -n "${RESUME_CKPT:-}" ]; then
  args+=(--resume "$RESUME_CKPT")
else
  [ -f "$WARMSTART_WM_CKPT" ] || { echo "missing WARMSTART_WM_CKPT: $WARMSTART_WM_CKPT" >&2; exit 1; }
  args+=(--warmstart-wm-ckpt "$WARMSTART_WM_CKPT")
fi

# Intentionally NO default --schedule.max-hours cap so the full 60k curriculum completes uninterrupted.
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
