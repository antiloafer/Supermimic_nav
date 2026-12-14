#!/bin/bash
# Run the full Gen2 stability validation. Resume to 60000 only after the gate passes.
set -euo pipefail
cd "$(dirname "$0")/../.."

export RUN_NAME="${RUN_NAME:-footstep_walk_gen2_stable_2gpu}"
export CKPT_INTERVAL=500 TOTAL_ITERS=60000 HORIZON=36 NPROC=2
run="logs/$RUN_NAME"
baseline="logs/footstep_walk_gen2_2gpu"
if [[ -e "$run/ckpt_latest.pt" || -d "$run/tb" ]]; then
    echo "Choose a fresh RUN_NAME to keep the validation interval separate from $run" >&2
    exit 1
fi
mkdir -p "$run"
export RESUME_CKPT="$baseline/ckpt_0008000.pt"
bash scripts/train/train_footstep_walk.sh --schedule.stop-at-iteration 16000
uv run python scripts/train/gate_footstep_stability.py "$run" --baseline "$baseline"
export RESUME_CKPT="$run/ckpt_0016000.pt"
exec bash scripts/train/train_footstep_walk.sh
