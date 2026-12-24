#!/bin/bash
# One-click 1 kHz Sim2Sim evaluation for the Ego-Vision Footstep Planner
# on the 30x30 m dense random cylinder forest with randomized goal heading
# (`ego_random_forest`, 180 s timeout).
#
# Defaults:
#   - Policy         : footstep_walk_gen2_stable_60k
#   - Landability    : logs/landability_gen2_stable_nopw/landability_np.npz
#   - Teacher        : logs/ego_teacher_v7_vel12_p2_antihes/teacher.npz (12-ch schema=5 + Option B CPA mainline, or positional arg)
#   - Ego Planner    : thin (EgoPathFootstepPlanner, enable_cpa_guard=True, soft/hard gate; set EGO_PLANNER=legacy for HybridFootstepPlanner A/B)
#   - Physics / DR   : RealG1 waist-coupling + uniform_8mm + mu in [0.50, 1.20] + ego-sensor-dr + all-trial DR
#   - Dorsal Foot IMU: OFF by default (set DORSAL_IMU=1 to enable)
#   - Trials/Workers : TRIALS=8, WORKERS=8, DURATION_S=180
#   - Video Recording: OFF by default (set RECORD_DIR=... to save trial 0 .mp4 + .json)
#
# Usage:
#   bash scripts/deploy/eval_ego_footstep.sh
#   EGO_PLANNER=legacy bash scripts/deploy/eval_ego_footstep.sh
#   bash scripts/deploy/eval_ego_footstep.sh logs/ego_teacher_v7_vel12_p2_antihes/teacher.npz
#   DORSAL_IMU=1 TRIALS=8 WORKERS=8 bash scripts/deploy/eval_ego_footstep.sh
#   RECORD_DIR=logs/videos_ego_forest TRIALS=1 bash scripts/deploy/eval_ego_footstep.sh

set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1

CKPT=${CKPT:-footstep_walk_gen2_stable_60k}
LANDABILITY_NPZ=${LANDABILITY_NPZ:-logs/landability_gen2_stable_nopw/landability_np.npz}
DEFAULT_TEACHER="logs/ego_teacher_v7_vel12_p2_antihes/teacher.npz"
DEFAULT_TEACHER_FALLBACK="logs/ego_teacher_v7_vel12_p2_antihes/teacher_best.npz"

if [ $# -ge 1 ] && [[ "$1" != -* ]]; then
  if [ -d "$1" ]; then
    if [ -f "$1/teacher_best.npz" ]; then
      TEACHER_NPZ="$1/teacher_best.npz"
    else
      TEACHER_NPZ="$1/teacher.npz"
    fi
  else
    TEACHER_NPZ="$1"
  fi
  shift
elif [ -z "${TEACHER_NPZ:-}" ]; then
  if [ -f "$DEFAULT_TEACHER" ]; then
    TEACHER_NPZ="$DEFAULT_TEACHER"
  else
    TEACHER_NPZ="$DEFAULT_TEACHER_FALLBACK"
  fi
fi

TRIALS=${TRIALS:-8}
WORKERS=${WORKERS:-8}
SEED=${SEED:-0}
DURATION_S=${DURATION_S:-180}
DORSAL_IMU=${DORSAL_IMU:-0}
EGO_PLANNER=${EGO_PLANNER:-thin}
RECORD_DIR=${RECORD_DIR:-}
OUT_JSON=${OUT_JSON:-$(dirname "$TEACHER_NPZ")/sim2sim_ego_forest.json}

[ -f "deploy_artifacts/$CKPT/policy.onnx" ] || { echo "[eval_ego_footstep] missing deploy_artifacts/$CKPT/policy.onnx" >&2; exit 1; }
[ -f "deploy_artifacts/$CKPT/deploy_config.json" ] || { echo "[eval_ego_footstep] missing deploy_artifacts/$CKPT/deploy_config.json" >&2; exit 1; }
[ -f "$LANDABILITY_NPZ" ] || { echo "[eval_ego_footstep] missing LANDABILITY_NPZ: $LANDABILITY_NPZ" >&2; exit 1; }
[ -f "$TEACHER_NPZ" ] || { echo "[eval_ego_footstep] missing TEACHER_NPZ: $TEACHER_NPZ" >&2; exit 1; }

dorsal_flag="--no-footstep-dorsal-imu"
if [ "$DORSAL_IMU" = "1" ] || [ "${DORSAL_IMU,,}" = "true" ]; then
  dorsal_flag="--footstep-dorsal-imu"
fi

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

cmd=(
  uv run python scripts/deploy/sim2sim.py
  --cmd footstep
  --ckpt "$CKPT"
  --footstep-planner hybrid
  --ego-planner "$EGO_PLANNER"
  --ego-teacher-npz "$TEACHER_NPZ"
  --footstep-landability-npz "$LANDABILITY_NPZ"
  --footstep-ego-suite
  --footstep-path-duration "$DURATION_S"
  --footstep-trials "$TRIALS"
  --footstep-seed "$SEED"
  --workers "$WORKERS"
  "$dorsal_flag"
  --footstep-out-json "$OUT_JSON"
)

if [ -n "$RECORD_DIR" ]; then
  cmd+=(--record-dir "$RECORD_DIR")
fi

if [ $# -gt 0 ]; then
  cmd+=("$@")
fi

echo "[eval_ego_footstep] ckpt=$CKPT ego_planner=$EGO_PLANNER teacher=$TEACHER_NPZ trials=$TRIALS workers=$WORKERS duration=${DURATION_S}s dorsal_imu=$DORSAL_IMU out=$OUT_JSON"
exec env -u MUJOCO_GL "${cmd[@]}"
