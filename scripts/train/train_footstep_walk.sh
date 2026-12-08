#!/bin/bash
# Discrete 17-D Footstep-Walk (`footstep_walk`) v3 Training Launcher for Unitree G1 29-DoF.
#
# Defaults (v3 — see docs/FOOTSTEP_WALK_AUDIT.md §7):
#   - Tier-A WM-only warm-start from `e11c_0220000` (`downloads/e11c_0220000/ckpt_e11c_0220000.pt`,
#     133-D -> 170-D surgery with compensated mu_L/mu_R xi_scale ratio; freshly initialized Policy & Twin Critic;
#     `phase1_end=0.25`, Phase-3 ramp finishes at `ramp_end=0.72` leaving 28% cooldown).
#   - AMP OFF by default (`AMP_LIBRARY=""` -> `--amp.amp-library None`, skips `amp_trainer` entirely).
#   - External push adaptation OFF by default (`ENABLE_PUSH=0` -> `--footstep-curriculum.no-enable-push`).
#
# Optional toggles:
#   - Enable external push adaptation (capturable dv_xy <= 0.45 m/s + synchronous DCM replanning):
#       ENABLE_PUSH=1 bash scripts/train/train_footstep_walk.sh
#   - Enable optional lower-body AMP (e.g. v4 experiment):
#       AMP_LIBRARY=data/library/amp_loco_v2.pt bash scripts/train/train_footstep_walk.sh
#   - Opt into Tier-B full inheritance from a `free_walk_v2` checkpoint (default Phase-1 0.15):
#       WARMSTART_FREE_CKPT=logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt bash scripts/train/train_footstep_walk.sh
#   - Resume a run (preserves saved `phase1_end`, `enable_push`, `amp.amp_library`, and `warmstart_*` metadata
#     from `config.json` / ckpt unless `PHASE1_END`, `ENABLE_PUSH`, or `AMP_LIBRARY` is explicitly set in env):
#       RUN_NAME=footstep_walk_v3_2gpu RESUME_CKPT=logs/footstep_walk_v3_2gpu/ckpt_latest.pt bash scripts/train/train_footstep_walk.sh
#
# Usage (from repository root):
#   bash scripts/train/train_footstep_walk.sh [extra sm-train flags...]
#   NPROC=1 RUN_NAME=footstep_walk_v3_1gpu bash scripts/train/train_footstep_walk.sh

set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1

NPROC=${NPROC:-2}
RUN_NAME=${RUN_NAME:-footstep_walk_v3_2gpu}
WARMSTART_FREE_CKPT=${WARMSTART_FREE_CKPT:-}

_warmstart_wm_explicit=0
if [ "${WARMSTART_WM_CKPT+x}" = "x" ]; then
  _warmstart_wm_explicit=1
fi
if [ "$_warmstart_wm_explicit" -eq 0 ]; then
  if [ -f "downloads/e11c_0220000/ckpt_e11c_0220000.pt" ]; then
    WARMSTART_WM_CKPT="downloads/e11c_0220000/ckpt_e11c_0220000.pt"
  elif [ -f "deploy_artifacts/e11c_0220000/ckpt_e11c_0220000.pt" ]; then
    WARMSTART_WM_CKPT="deploy_artifacts/e11c_0220000/ckpt_e11c_0220000.pt"
  else
    WARMSTART_WM_CKPT="downloads/e11c_0220000/ckpt_e11c_0220000.pt"
  fi
fi

_amp_library_explicit=0
if [ "${AMP_LIBRARY+x}" = "x" ]; then
  _amp_library_explicit=1
fi
AMP_LIBRARY=${AMP_LIBRARY:-}
TOTAL_ITERS=${TOTAL_ITERS:-60000}
HORIZON=${HORIZON:-36}

_enable_push_explicit=0
if [ "${ENABLE_PUSH+x}" = "x" ]; then
  _enable_push_explicit=1
fi
ENABLE_PUSH=${ENABLE_PUSH:-0}

args=(
  --footstep-walk
  --run-name "$RUN_NAME"
  --env.num-envs "${NUM_ENVS:-4096}"
  --policy-trainer.horizon "$HORIZON"
  --policy-trainer.batch-size "${POLICY_BATCH:-2048}"
  --schedule.total-iterations "$TOTAL_ITERS"
  --schedule.checkpoint-interval "${CKPT_INTERVAL:-4000}"
  --schedule.log-interval 50
)

_append_amp_args() {
  if [ -n "$AMP_LIBRARY" ] && [ "${AMP_LIBRARY,,}" != "none" ]; then
    if [ ! -f "$AMP_LIBRARY" ]; then
      echo "[train_footstep_walk] Building lower-body AMP dataset -> $AMP_LIBRARY"
      uv run python scripts/data/prepare_amp_loco.py --out "$AMP_LIBRARY"
    fi
    args+=(--amp.amp-library "$AMP_LIBRARY")
  else
    args+=(--amp.amp-library None)
  fi
}

if [ -n "${RESUME_CKPT:-}" ]; then
  if [ "$_amp_library_explicit" -eq 1 ]; then
    _append_amp_args
  fi
  args+=(--resume "$RESUME_CKPT")
  if [ -n "${PHASE1_END:-}" ]; then
    args+=(--footstep-curriculum.phase1-end "$PHASE1_END")
  fi
  if [ "$_enable_push_explicit" -eq 1 ]; then
    if [ "$ENABLE_PUSH" = "1" ] || [ "${ENABLE_PUSH,,}" = "true" ]; then
      args+=(--footstep-curriculum.enable-push)
    else
      args+=(--footstep-curriculum.no-enable-push)
    fi
  fi
else
  _append_amp_args
  if [ "$ENABLE_PUSH" = "1" ] || [ "${ENABLE_PUSH,,}" = "true" ]; then
    args+=(--footstep-curriculum.enable-push)
  else
    args+=(--footstep-curriculum.no-enable-push)
  fi
  if [ -n "$WARMSTART_FREE_CKPT" ]; then
    [ -f "$WARMSTART_FREE_CKPT" ] || { echo "missing WARMSTART_FREE_CKPT: $WARMSTART_FREE_CKPT" >&2; exit 1; }
    args+=(
      --warmstart-free-ckpt "$WARMSTART_FREE_CKPT"
      --footstep-curriculum.phase1-end "${PHASE1_END:-0.15}"
    )
  elif [ "$_warmstart_wm_explicit" -eq 1 ] && [ -n "$WARMSTART_WM_CKPT" ]; then
    [ -f "$WARMSTART_WM_CKPT" ] || { echo "missing WARMSTART_WM_CKPT: $WARMSTART_WM_CKPT" >&2; exit 1; }
    args+=(--warmstart-wm-ckpt "$WARMSTART_WM_CKPT")
    if [ -n "${PHASE1_END:-}" ]; then
      args+=(--footstep-curriculum.phase1-end "$PHASE1_END")
    fi
  elif [ -n "$WARMSTART_WM_CKPT" ] && [ -f "$WARMSTART_WM_CKPT" ]; then
    args+=(--warmstart-wm-ckpt "$WARMSTART_WM_CKPT")
    if [ -n "${PHASE1_END:-}" ]; then
      args+=(--footstep-curriculum.phase1-end "$PHASE1_END")
    fi
  else
    echo "[train_footstep_walk] WARN: neither WARMSTART_FREE_CKPT nor $WARMSTART_WM_CKPT found; training from scratch" >&2
    if [ -n "${PHASE1_END:-}" ]; then
      args+=(--footstep-curriculum.phase1-end "$PHASE1_END")
    fi
  fi
fi

if [ -n "${MAX_HOURS:-}" ]; then
  args+=(--schedule.max-hours "$MAX_HOURS")
fi

# Zero-reboot 2-tier NVML driver/library mismatch auto-recovery:
# 1. Probe `dlopen("libnvidia-ml.so.1")->nvmlInit_v2() == 0` in the default linker environment.
# 2. Tier 1 (Zero-penalty NCCL + expandable_segments:True): if NVML fails due to user-space/kernel mismatch
#    and `/usr/local/lib/nvidia-smi-compat/<kernel_ver>/libnvidia-ml.so.1` exists, prepend it to
#    `LD_LIBRARY_PATH` and re-probe.
# 3. Tier 2 (Universal fallback): if NVML still fails, fall back to `expandable_segments:False` + Gloo.
_probe_nvml() {
  uv run python -c "import ctypes, sys
try:
    rc = ctypes.CDLL('libnvidia-ml.so.1').nvmlInit_v2()
except OSError:
    sys.exit(0)
sys.exit(0 if rc == 0 else 1)" >/dev/null 2>&1
}

nvml_ok=1
if ! _probe_nvml; then
  nvml_ok=0
  if [ -r /sys/module/nvidia/version ]; then
    kver="$(tr -d '[:space:]' < /sys/module/nvidia/version)"
    compat_dir="/usr/local/lib/nvidia-smi-compat/${kver}"
    if [ -n "$kver" ] && [ -f "${compat_dir}/libnvidia-ml.so.1" ]; then
      orig_ld="${LD_LIBRARY_PATH:-}"
      export LD_LIBRARY_PATH="${compat_dir}${orig_ld:+:$orig_ld}"
      if _probe_nvml; then
        nvml_ok=1
        echo "[train_footstep_walk] INFO: Using compat NVML ${compat_dir} (kernel ${kver}) — full NCCL + expandable_segments enabled without reboot." >&2
      elif [ -n "$orig_ld" ]; then
        export LD_LIBRARY_PATH="$orig_ld"
      else
        unset LD_LIBRARY_PATH
      fi
    fi
  fi
fi

if [ "$nvml_ok" -eq 0 ]; then
  echo "[train_footstep_walk] WARN: NVML unavailable/version mismatch (nvmlInit_v2 != 0) — enabling no-reboot fallback (expandable_segments:False + Gloo)" >&2
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False,max_split_size_mb:256}"
  if [ "$NPROC" -gt 1 ]; then
    export SM_DIST_BACKEND="${SM_DIST_BACKEND:-gloo}"
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
  fi
else
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
fi

mkdir -p logs
if [ "$NPROC" -gt 1 ]; then
  exec uv run torchrun \
    --nproc_per_node="$NPROC" \
    --master_addr="${MASTER_ADDR:-127.0.0.1}" \
    --master_port="${MASTER_PORT:-29500}" \
    -m supermimic.scripts.train "${args[@]}" "$@"
else
  exec uv run sm-train "${args[@]}" "$@"
fi
