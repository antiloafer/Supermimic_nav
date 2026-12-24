#!/bin/bash
# Phase 2 Ego-Vision Footstep Teacher (`EgoFootstepSamplerNet`, K=6 + CNN + GRU) Formal Training Launcher.
#
# Hardware-tuned defaults for 128-core CPU + Dual RTX 4090 (2 x 24 GB, torchrun DDP).
# Runs the full 3-stage pipeline in order:
#   1. `collect` : Multiprocess A* demonstrations on unified SE(2) scenes + ~15% intra-step events -> demonstrations.npz
#   2. `bc`      : Teacher-Forced BPTT + Cosine LR + periodic val best checkpoint                                  -> stage1.pt, stage1_best.pt, stage1_last.pt
#   3. `rl`      : Dual-GPU DDP (`torchrun`) Full-GPU vectorized mjlab rollout + Density Curriculum +
#                  Async Layout Prefetch + Batched Recurrent PPO + Asymmetric Critic + KL-to-BC +
#                  GPU Landability + ONNX/NumPy export                                                             -> stage2.pt, stage2_best.pt, teacher{,_best}.{onnx,npz}
#
# Usage (from repository root):
#   bash scripts/train/train_ego_footstep_teacher.sh
#   RL_BATCH=1024 bash scripts/train/train_ego_footstep_teacher.sh
#   NUM_GPUS=1 RL_BATCH=512 bash scripts/train/train_ego_footstep_teacher.sh
#   SKIP_COLLECT=1 SKIP_BC=1 OUT_DIR=logs/ego_teacher_v3_unified RESUME_CKPT=logs/ego_teacher_v3_unified/stage2_latest.pt bash scripts/train/train_ego_footstep_teacher.sh

set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1

OUT_DIR=${OUT_DIR:-logs/ego_teacher_v6_multiframe}
DEVICE=${DEVICE:-cuda}
NUM_GPUS=${NUM_GPUS:-2}
SEED=${SEED:-19}
OBS_DIM=${OBS_DIM:-40}

# Stage 1 (collect): multiprocess CPU A* with geodesic guides and intent-only references.
COLLECT_WORKERS=${COLLECT_WORKERS:-64}
SEQUENCES=${SEQUENCES:-2000}
MIN_STEPS=${MIN_STEPS:-12}
MAX_STEPS=${MAX_STEPS:-32}
DATASET=${DATASET:-$OUT_DIR/demonstrations.npz}
SKIP_COLLECT=${SKIP_COLLECT:-0}

# Stage 2 (bc): cosine LR schedule + periodic validation best selection + xi augmentation.
BC_UPDATES=${BC_UPDATES:-4000}
BC_BATCH=${BC_BATCH:-64}
BC_LR=${BC_LR:-8e-4}
BC_MIN_LR_RATIO=${BC_MIN_LR_RATIO:-0.05}
BC_EVAL_EVERY=${BC_EVAL_EVERY:-150}
BC_OBS_NOISE_STD=${BC_OBS_NOISE_STD:-0.0}
BC_XI_NOISE_STD=${BC_XI_NOISE_STD:-0.05}
BC_XI_DROPOUT_PROB=${BC_XI_DROPOUT_PROB:-0.15}
STAGE1_CKPT=${STAGE1_CKPT:-$OUT_DIR/stage1.pt}
SKIP_BC=${SKIP_BC:-0}

# Stage 3 (rl + export): dual-GPU DDP full-GPU vectorized rollout, density curriculum, & recurrent PPO.
POLICY_CKPT=${POLICY_CKPT:-logs/footstep_walk_gen2_stable_2gpu/ckpt_0060000.pt}
LANDABILITY_CKPT=${LANDABILITY_CKPT:-logs/landability_gen2_stable_nopw/landability_ckpt.pt}
DEPLOY_CONFIG=${DEPLOY_CONFIG:-deploy_artifacts/footstep_walk_gen2_stable_60k/deploy_config.json}
RL_STEPS=${RL_STEPS:-32}
RL_BATCH=${RL_BATCH:-512}
RL_UPDATES=${RL_UPDATES:-400}
RL_EPOCHS=${RL_EPOCHS:-4}
RL_NUM_MINIBATCHES=${RL_NUM_MINIBATCHES:-8}
RL_LR=${RL_LR:-3e-5}
RL_LR_CRITIC=${RL_LR_CRITIC:-1e-4}
RL_LR_SCHEDULE=${RL_LR_SCHEDULE:-cosine}
RL_MIN_LR_RATIO=${RL_MIN_LR_RATIO:-0.13}
RL_W_KL_BC=${RL_W_KL_BC:-0.015}
RL_KL_BC_TARGET=${RL_KL_BC_TARGET:-0.40}
RL_TERMINAL_KL_BOOST=${RL_TERMINAL_KL_BOOST:-6.0}
RL_TERMINAL_KL_RADIUS_M=${RL_TERMINAL_KL_RADIUS_M:-0.75}
RL_ENT_COEF_DISCRETE=${RL_ENT_COEF_DISCRETE:-0.005}
RL_ENT_COEF_CONTINUOUS=${RL_ENT_COEF_CONTINUOUS:-0.001}
RL_TARGET_KL=${RL_TARGET_KL:-0.05}
RL_W_WM=${RL_W_WM:-0.0}
RL_W_LANDABILITY=${RL_W_LANDABILITY:-0.10}
RL_W_CLEARANCE=${RL_W_CLEARANCE:-1.65}
RL_W_CONTACT=${RL_W_CONTACT:-1.0}
RL_W_FALL=${RL_W_FALL:-4.5}
RL_W_CLR_PHYS_BODY=${RL_W_CLR_PHYS_BODY:-2.0}
RL_W_CLR_PHYS_LEG=${RL_W_CLR_PHYS_LEG:-3.5}
RL_CLR_PHYS_LEG_THRESH_M=${RL_CLR_PHYS_LEG_THRESH_M:-0.12}
RL_PLAN_FOOT_BUFFER_M=${RL_PLAN_FOOT_BUFFER_M:-0.04}
RL_PLAN_FRONT_EMPHASIS=${RL_PLAN_FRONT_EMPHASIS:-1}
RL_PLAN_RATE_NORMALIZE=${RL_PLAN_RATE_NORMALIZE:-1}
RL_PROGRESS_SPEED_CAP_MPS=${RL_PROGRESS_SPEED_CAP_MPS:-0.58}
RL_USE_HWM_PROGRESS=${RL_USE_HWM_PROGRESS:-1}
RL_W_HESITATION=${RL_W_HESITATION:-0.80}
RL_HESITATION_SPEED_THRESH_MPS=${RL_HESITATION_SPEED_THRESH_MPS:-0.14}
RL_W_STALL_WINDOW=${RL_W_STALL_WINDOW:-0.50}
RL_STALL_WINDOW_S=${RL_STALL_WINDOW_S:-2.0}
RL_W_NEAR_OBS_STRIDE=${RL_W_NEAR_OBS_STRIDE:-0.80}
RL_W_CROSSOVER_MARGIN=${RL_W_CROSSOVER_MARGIN:-1.5}
RL_CROSSOVER_MARGIN_THRESH_M=${RL_CROSSOVER_MARGIN_THRESH_M:-0.165}
RL_CPA_MIDSTEP_TRIGGER=${RL_CPA_MIDSTEP_TRIGGER:-0}
RL_CPA_SIGMA_V=${RL_CPA_SIGMA_V:-0.04}
RL_CPA_SPEED_THRESH_MPS=${RL_CPA_SPEED_THRESH_MPS:-0.10}
RL_VEL_NOISE_STD=${RL_VEL_NOISE_STD:-0.05}
RL_VEL_DROP_PROB=${RL_VEL_DROP_PROB:-0.18}
RL_VEL_WARMSTART_NPZ=${RL_VEL_WARMSTART_NPZ:-}
RL_LOW_FRAC=${RL_LOW_FRAC:-0.38}
RL_DYN_FRAC=${RL_DYN_FRAC:-0.22}
RL_CORRIDOR_DYN_PROB_START=${RL_CORRIDOR_DYN_PROB_START:-0.25}
RL_CORRIDOR_DYN_PROB=${RL_CORRIDOR_DYN_PROB:-0.60}
RL_PATH_LOW_PILLAR_PROB_START=${RL_PATH_LOW_PILLAR_PROB_START:-0.0}
RL_PATH_LOW_PILLAR_PROB=${RL_PATH_LOW_PILLAR_PROB:-0.40}
RL_ACTOR_WARMUP_UPDATES=${RL_ACTOR_WARMUP_UPDATES:-0}
RL_SAVE_EVERY=${RL_SAVE_EVERY:-25}
RL_DENSITY_START_MIN=${RL_DENSITY_START_MIN:-0.08}
RL_DENSITY_START_MAX=${RL_DENSITY_START_MAX:-0.30}
RL_DENSITY_END_MIN=${RL_DENSITY_END_MIN:-0.15}
RL_DENSITY_END_MAX=${RL_DENSITY_END_MAX:-0.42}
RL_CURRICULUM_WARMUP_FRAC=${RL_CURRICULUM_WARMUP_FRAC:-0.0}
RL_CURRICULUM_RAMP_FRAC=${RL_CURRICULUM_RAMP_FRAC:-0.45}
RL_SENSOR_DR=${RL_SENSOR_DR:-1}
RL_PHYSICS_DR=${RL_PHYSICS_DR:-1}
RL_TENSORBOARD=${RL_TENSORBOARD:-0}
RL_SYNC_DEBUG=${RL_SYNC_DEBUG:-0}
RESUME_CKPT=${RESUME_CKPT:-}
FINETUNE_FROM=${FINETUNE_FROM:-}
SKIP_RL=${SKIP_RL:-0}

OVERWRITE=${OVERWRITE:-0}

# Detect available CUDA GPUs and clamp NUM_GPUS safely if fewer physical GPUs are visible.
detect_available_gpus() {
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    local count=0
    local IFS=','
    for dev in $CUDA_VISIBLE_DEVICES; do
      if [ -n "$dev" ]; then
        count=$((count + 1))
      fi
    done
    echo "$count"
    return
  fi
  if [ -d /proc/driver/nvidia/gpus ]; then
    find /proc/driver/nvidia/gpus -mindepth 1 -maxdepth 1 2>/dev/null | wc -l
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L 2>/dev/null | wc -l
    return
  fi
  echo 0
}

# Pre-flight validation
[ -f "$POLICY_CKPT" ] || { echo "[train_ego_teacher] missing POLICY_CKPT: $POLICY_CKPT" >&2; exit 1; }
[ -f "$LANDABILITY_CKPT" ] || { echo "[train_ego_teacher] missing LANDABILITY_CKPT: $LANDABILITY_CKPT" >&2; exit 1; }
[ -f "$DEPLOY_CONFIG" ] || { echo "[train_ego_teacher] missing DEPLOY_CONFIG: $DEPLOY_CONFIG" >&2; exit 1; }
if [ -n "$RESUME_CKPT" ]; then
  [ -f "$RESUME_CKPT" ] || { echo "[train_ego_teacher] missing RESUME_CKPT: $RESUME_CKPT" >&2; exit 1; }
fi
if [ -n "$FINETUNE_FROM" ]; then
  [ -f "$FINETUNE_FROM" ] || { echo "[train_ego_teacher] missing FINETUNE_FROM: $FINETUNE_FROM" >&2; exit 1; }
fi

if [ "$NUM_GPUS" -lt 1 ]; then
  echo "[train_ego_teacher] NUM_GPUS must be >= 1, got $NUM_GPUS" >&2
  exit 1
fi
if [[ "$DEVICE" == cuda* ]] && [ "$NUM_GPUS" -gt 1 ]; then
  AVAIL_GPUS=$(detect_available_gpus)
  if [ "$AVAIL_GPUS" -gt 0 ] && [ "$NUM_GPUS" -gt "$AVAIL_GPUS" ]; then
    echo "[train_ego_teacher] WARNING: NUM_GPUS=$NUM_GPUS exceeds detected CUDA GPUs ($AVAIL_GPUS); clamping NUM_GPUS=$AVAIL_GPUS" >&2
    NUM_GPUS="$AVAIL_GPUS"
  fi
elif [[ "$DEVICE" != cuda* ]] && [ "$NUM_GPUS" -gt 1 ]; then
  echo "[train_ego_teacher] WARNING: DEVICE=$DEVICE is non-CUDA; clamping NUM_GPUS=1" >&2
  NUM_GPUS=1
fi

if [ "$SEQUENCES" -lt 4 ]; then
  echo "[train_ego_teacher] SEQUENCES must be >= 4, got $SEQUENCES" >&2
  exit 1
fi
if [ "$COLLECT_WORKERS" -lt 1 ]; then
  echo "[train_ego_teacher] COLLECT_WORKERS must be >= 1, got $COLLECT_WORKERS" >&2
  exit 1
fi
if [ "$MIN_STEPS" -lt 8 ] || [ "$MAX_STEPS" -gt 32 ] || [ "$MIN_STEPS" -gt "$MAX_STEPS" ]; then
  echo "[train_ego_teacher] MIN_STEPS/MAX_STEPS must satisfy 8 <= MIN_STEPS <= MAX_STEPS <= 32" >&2
  exit 1
fi
if [ "$RL_STEPS" -lt 4 ] || [ "$RL_STEPS" -gt 32 ]; then
  echo "[train_ego_teacher] RL_STEPS must be in [4, 32], got $RL_STEPS" >&2
  exit 1
fi
if [ $((RL_BATCH % NUM_GPUS)) -ne 0 ]; then
  echo "[train_ego_teacher] RL_BATCH ($RL_BATCH) must be divisible by NUM_GPUS ($NUM_GPUS)" >&2
  exit 1
fi

if [ "$OVERWRITE" != "1" ]; then
  if [ "$SKIP_COLLECT" != "1" ] && [ -e "$DATASET" ]; then
    echo "[train_ego_teacher] $DATASET already exists (set OVERWRITE=1 or SKIP_COLLECT=1)" >&2
    exit 1
  fi
  if [ "$SKIP_BC" != "1" ] && [ -e "$STAGE1_CKPT" ]; then
    echo "[train_ego_teacher] $STAGE1_CKPT already exists (set OVERWRITE=1 or SKIP_BC=1)" >&2
    exit 1
  fi
  if [ "$SKIP_RL" != "1" ] && [ -z "$RESUME_CKPT" ] && [ -e "$OUT_DIR/stage2.pt" ]; then
    echo "[train_ego_teacher] $OUT_DIR/stage2.pt already exists (set OVERWRITE=1, SKIP_RL=1, or RESUME_CKPT=...)" >&2
    exit 1
  fi
fi

mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/train.log"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/supermimic-ego-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/supermimic-mpl}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/supermimic-triton-cache}"
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TRITON_CACHE_DIR"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$LOG_FILE"
}

run_py() {
  env -u MUJOCO_GL uv run python "$@" 2>&1 | tee -a "$LOG_FILE"
}

run_torchrun() {
  if [ -n "${MASTER_ADDR:-}" ] || [ -n "${MASTER_PORT:-}" ] || ! getent hosts "$(hostname)" >/dev/null 2>&1; then
    env -u MUJOCO_GL uv run torchrun \
      --nproc_per_node "$NUM_GPUS" \
      --master_addr "${MASTER_ADDR:-127.0.0.1}" \
      --master_port "${MASTER_PORT:-29500}" \
      "$@" 2>&1 | tee -a "$LOG_FILE"
  else
    env -u MUJOCO_GL uv run torchrun --standalone --nproc_per_node "$NUM_GPUS" "$@" 2>&1 | tee -a "$LOG_FILE"
  fi
}

log "=== Phase 2 Ego-Vision Teacher Formal Training (Dual-GPU DDP Ready) ==="
log "OUT_DIR=$OUT_DIR DEVICE=$DEVICE NUM_GPUS=$NUM_GPUS SEED=$SEED OBS_DIM=$OBS_DIM"
log "POLICY_CKPT=$POLICY_CKPT LANDABILITY_CKPT=$LANDABILITY_CKPT"

if [ "$SKIP_COLLECT" != "1" ]; then
  log "[Stage 1/3] Collecting demonstrations (sequences=$SEQUENCES, workers=$COLLECT_WORKERS, steps=${MIN_STEPS}..${MAX_STEPS})..."
  run_py scripts/train/train_ego_footstep_teacher.py collect \
    --out "$OUT_DIR" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --sequences "$SEQUENCES" \
    --obs-dim "$OBS_DIM" \
    --min-steps "$MIN_STEPS" \
    --max-steps "$MAX_STEPS" \
    --workers "$COLLECT_WORKERS"
else
  if [ "$SKIP_BC" != "1" ]; then
    [ -f "$DATASET" ] || { echo "[train_ego_teacher] SKIP_COLLECT=1 but missing DATASET: $DATASET" >&2; exit 1; }
  fi
  log "[Stage 1/3] Skipping collect; reusing DATASET=$DATASET"
fi

if [ "$SKIP_BC" != "1" ]; then
  log "[Stage 2/3] Training Stage 1 BC (updates=$BC_UPDATES, batch=$BC_BATCH, lr=$BC_LR, min_lr_ratio=$BC_MIN_LR_RATIO, eval_every=$BC_EVAL_EVERY)..."
  run_py scripts/train/train_ego_footstep_teacher.py bc \
    --out "$OUT_DIR" \
    --device "$DEVICE" \
    --seed "$SEED" \
    --dataset "$DATASET" \
    --updates "$BC_UPDATES" \
    --batch "$BC_BATCH" \
    --lr "$BC_LR" \
    --min-lr-ratio "$BC_MIN_LR_RATIO" \
    --eval-every "$BC_EVAL_EVERY" \
    --obs-noise-std "$BC_OBS_NOISE_STD" \
    --xi-noise-std "$BC_XI_NOISE_STD" \
    --xi-dropout-prob "$BC_XI_DROPOUT_PROB"
else
  if [ -z "$RESUME_CKPT" ] && [ -z "$FINETUNE_FROM" ]; then
    [ -f "$STAGE1_CKPT" ] || { echo "[train_ego_teacher] SKIP_BC=1 but missing STAGE1_CKPT: $STAGE1_CKPT" >&2; exit 1; }
  fi
  log "[Stage 2/3] Skipping bc; reusing STAGE1_CKPT=$STAGE1_CKPT"
fi

if [ "$SKIP_RL" != "1" ]; then
  dr_flag="--sensor-dr"
  if [ "$RL_SENSOR_DR" = "0" ] || [ "${RL_SENSOR_DR,,}" = "false" ]; then
    dr_flag="--no-sensor-dr"
  fi
  phys_dr_flag="--physics-dr"
  if [ "$RL_PHYSICS_DR" = "0" ] || [ "${RL_PHYSICS_DR,,}" = "false" ]; then
    phys_dr_flag="--no-physics-dr"
  fi
  tb_flag="--no-tensorboard"
  if [ "$RL_TENSORBOARD" = "1" ] || [ "${RL_TENSORBOARD,,}" = "true" ]; then
    tb_flag="--tensorboard"
  fi
  sync_flag="--no-sync-debug"
  if [ "$RL_SYNC_DEBUG" = "1" ] || [ "${RL_SYNC_DEBUG,,}" = "true" ]; then
    sync_flag="--sync-debug"
  fi
  front_emp_flag="--no-plan-front-emphasis"
  if [ "$RL_PLAN_FRONT_EMPHASIS" = "1" ] || [ "${RL_PLAN_FRONT_EMPHASIS,,}" = "true" ]; then
    front_emp_flag="--plan-front-emphasis"
  fi
  rate_norm_flag="--no-plan-rate-normalize"
  if [ "$RL_PLAN_RATE_NORMALIZE" = "1" ] || [ "${RL_PLAN_RATE_NORMALIZE,,}" = "true" ]; then
    rate_norm_flag="--plan-rate-normalize"
  fi
  hwm_flag="--no-use-hwm-progress"
  if [ "$RL_USE_HWM_PROGRESS" = "1" ] || [ "${RL_USE_HWM_PROGRESS,,}" = "true" ]; then
    hwm_flag="--use-hwm-progress"
  fi
  cpa_trig_flag="--no-cpa-midstep-trigger"
  if [ "$RL_CPA_MIDSTEP_TRIGGER" = "1" ] || [ "${RL_CPA_MIDSTEP_TRIGGER,,}" = "true" ]; then
    cpa_trig_flag="--cpa-midstep-trigger"
  fi

  rl_args=(
    --out "$OUT_DIR"
    --device "$DEVICE"
    --seed "$SEED"
    --policy "$POLICY_CKPT"
    --landability "$LANDABILITY_CKPT"
    --deploy-config "$DEPLOY_CONFIG"
    --steps "$RL_STEPS"
    --batch "$RL_BATCH"
    --updates "$RL_UPDATES"
    --epochs "$RL_EPOCHS"
    --num-minibatches "$RL_NUM_MINIBATCHES"
    --lr "$RL_LR"
    --lr-critic "$RL_LR_CRITIC"
    --lr-schedule "$RL_LR_SCHEDULE"
    --min-lr-ratio "$RL_MIN_LR_RATIO"
    --actor-warmup-updates "$RL_ACTOR_WARMUP_UPDATES"
    --w-kl-bc "$RL_W_KL_BC"
    --kl-bc-target "$RL_KL_BC_TARGET"
    --terminal-kl-boost "$RL_TERMINAL_KL_BOOST"
    --terminal-kl-radius-m "$RL_TERMINAL_KL_RADIUS_M"
    --ent-coef-discrete "$RL_ENT_COEF_DISCRETE"
    --ent-coef-continuous "$RL_ENT_COEF_CONTINUOUS"
    --target-kl "$RL_TARGET_KL"
    --w-wm "$RL_W_WM"
    --w-landability "$RL_W_LANDABILITY"
    --w-clearance "$RL_W_CLEARANCE"
    --w-contact "$RL_W_CONTACT"
    --w-fall "$RL_W_FALL"
    --w-clr-phys-body "$RL_W_CLR_PHYS_BODY"
    --w-clr-phys-leg "$RL_W_CLR_PHYS_LEG"
    --clr-phys-leg-thresh-m "$RL_CLR_PHYS_LEG_THRESH_M"
    --plan-foot-buffer-m "$RL_PLAN_FOOT_BUFFER_M"
    "$front_emp_flag"
    "$rate_norm_flag"
    --progress-speed-cap-mps "$RL_PROGRESS_SPEED_CAP_MPS"
    "$hwm_flag"
    --w-hesitation "$RL_W_HESITATION"
    --hesitation-speed-thresh-mps "$RL_HESITATION_SPEED_THRESH_MPS"
    --w-stall-window "$RL_W_STALL_WINDOW"
    --stall-window-s "$RL_STALL_WINDOW_S"
    --w-near-obs-stride "$RL_W_NEAR_OBS_STRIDE"
    --w-crossover-margin "$RL_W_CROSSOVER_MARGIN"
    --crossover-margin-thresh-m "$RL_CROSSOVER_MARGIN_THRESH_M"
    "$cpa_trig_flag"
    --cpa-sigma-v "$RL_CPA_SIGMA_V"
    --cpa-speed-thresh-mps "$RL_CPA_SPEED_THRESH_MPS"
    --vel-noise-std "$RL_VEL_NOISE_STD"
    --vel-drop-prob "$RL_VEL_DROP_PROB"
    --low-frac "$RL_LOW_FRAC"
    --dyn-frac "$RL_DYN_FRAC"
    --corridor-dyn-prob-start "$RL_CORRIDOR_DYN_PROB_START"
    --corridor-dyn-prob "$RL_CORRIDOR_DYN_PROB"
    --path-low-pillar-prob-start "$RL_PATH_LOW_PILLAR_PROB_START"
    --path-low-pillar-prob "$RL_PATH_LOW_PILLAR_PROB"
    --save-every "$RL_SAVE_EVERY"
    --density-start-min "$RL_DENSITY_START_MIN"
    --density-start-max "$RL_DENSITY_START_MAX"
    --density-end-min "$RL_DENSITY_END_MIN"
    --density-end-max "$RL_DENSITY_END_MAX"
    --curriculum-warmup-frac "$RL_CURRICULUM_WARMUP_FRAC"
    --curriculum-ramp-frac "$RL_CURRICULUM_RAMP_FRAC"
    "$dr_flag"
    "$phys_dr_flag"
    "$tb_flag"
    "$sync_flag"
    --export
  )
  if [ -n "$RL_VEL_WARMSTART_NPZ" ]; then
    [ -f "$RL_VEL_WARMSTART_NPZ" ] || { echo "[train_ego_teacher] missing RL_VEL_WARMSTART_NPZ: $RL_VEL_WARMSTART_NPZ" >&2; exit 1; }
    rl_args+=(--vel-warmstart-npz "$RL_VEL_WARMSTART_NPZ")
  fi
  if [ -n "$RESUME_CKPT" ]; then
    rl_args+=(--resume "$RESUME_CKPT")
    if [ -f "$STAGE1_CKPT" ]; then
      rl_args+=(--checkpoint "$STAGE1_CKPT")
    fi
  elif [ -n "$FINETUNE_FROM" ]; then
    rl_args+=(--finetune-from "$FINETUNE_FROM")
  else
    rl_args+=(--checkpoint "$STAGE1_CKPT")
  fi

  local_batch=$((RL_BATCH / NUM_GPUS))
  log "[Stage 3/3] Training Stage 2 Full-GPU Recurrent PPO (gpus=$NUM_GPUS, global_batch=$RL_BATCH [${NUM_GPUS}x${local_batch}], updates=$RL_UPDATES, steps=$RL_STEPS, epochs=$RL_EPOCHS, mb=$RL_NUM_MINIBATCHES, lr=$RL_LR/$RL_LR_CRITIC, w_kl_bc=$RL_W_KL_BC, kl_target=$RL_KL_BC_TARGET, density=${RL_DENSITY_START_MIN}..${RL_DENSITY_START_MAX}->${RL_DENSITY_END_MIN}..${RL_DENSITY_END_MAX}, ramp=$RL_CURRICULUM_RAMP_FRAC, $dr_flag, $phys_dr_flag, resume=${RESUME_CKPT:-none}, finetune=${FINETUNE_FROM:-none})..."
  if [ "$NUM_GPUS" -gt 1 ] && [[ "$DEVICE" == cuda* ]]; then
    run_torchrun scripts/train/train_ego_footstep_teacher.py rl "${rl_args[@]}"
  else
    run_py scripts/train/train_ego_footstep_teacher.py rl "${rl_args[@]}"
  fi
else
  log "[Stage 3/3] Skipping rl; reusing artifacts under $OUT_DIR"
fi

log "=== Done. Artifacts saved under $OUT_DIR ==="
