#!/bin/bash
# Discrete 17-D Footstep-Walk (`footstep_walk`) Training Launcher for Unitree G1 29-DoF.
#
# Default: Tier B full inheritance (`--warmstart-free-ckpt`) from `free_walk_v2`:
#   - Auto-detects `logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt` (fallback `logs/free_walk_v2_2gpu/ckpt_latest.pt`)
#   - Copies HistoryAdapter + aux_contact_head + Decoder hidden/output layers + 170-D WorldModel + AMPDiscriminator,
#     with exact Layer-0 surgery (zeroing `0:17`, copying `3:1414 -> 17:1428` for step-0 standing/balance parity)
#   - Uses shortened Phase 1 (`--footstep-curriculum.phase1-end 0.15`: 0~9k steps at 60k total, Phase 2 = 9k~36k,
#     Phase 3 = 36k~60k)
#
# Opt back into Tier A (WM-only warm-start from base mimic ckpt) by setting `WARMSTART_FREE_CKPT=""`:
#   WARMSTART_FREE_CKPT="" WARMSTART_WM_CKPT=logs/lafan1_paper_2gpu/ckpt_latest.pt bash scripts/train/train_footstep_walk.sh
#
# Usage (from repository root):
#   RUN_NAME=footstep_walk_v1_2gpu bash scripts/train/train_footstep_walk.sh [extra sm-train flags...]
#   NPROC=1 RUN_NAME=footstep_walk_v1_1gpu bash scripts/train/train_footstep_walk.sh

set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1

NPROC=${NPROC:-2}
RUN_NAME=${RUN_NAME:-footstep_walk_v1_2gpu}
WARMSTART_WM_CKPT=${WARMSTART_WM_CKPT:-logs/lafan1_paper_2gpu/ckpt_latest.pt}
AMP_LIBRARY=${AMP_LIBRARY:-data/library/amp_loco_v2.pt}
TOTAL_ITERS=${TOTAL_ITERS:-60000}
HORIZON=${HORIZON:-36}

# Auto-detect Tier B `free_walk_v2` checkpoint unless WARMSTART_FREE_CKPT was explicitly set (including "")
if [ "${WARMSTART_FREE_CKPT+x}" != "x" ]; then
  if [ -f "logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt" ]; then
    WARMSTART_FREE_CKPT="logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt"
  elif [ -f "logs/free_walk_v2_2gpu/ckpt_latest.pt" ]; then
    WARMSTART_FREE_CKPT="logs/free_walk_v2_2gpu/ckpt_latest.pt"
  else
    WARMSTART_FREE_CKPT=""
  fi
fi

if [ ! -f "$AMP_LIBRARY" ]; then
  echo "[train_footstep_walk] Building lower-body AMP dataset -> $AMP_LIBRARY"
  uv run python scripts/data/prepare_amp_loco.py --out "$AMP_LIBRARY"
fi

args=(
  --footstep-walk
  --run-name "$RUN_NAME"
  --amp.amp-library "$AMP_LIBRARY"
  --env.num-envs "${NUM_ENVS:-4096}"
  --policy-trainer.horizon "$HORIZON"
  --policy-trainer.batch-size "${POLICY_BATCH:-2048}"
  --schedule.total-iterations "$TOTAL_ITERS"
  --schedule.checkpoint-interval "${CKPT_INTERVAL:-4000}"
  --schedule.log-interval 50
)

if [ -n "${RESUME_CKPT:-}" ]; then
  args+=(--resume "$RESUME_CKPT")
elif [ -n "$WARMSTART_FREE_CKPT" ]; then
  [ -f "$WARMSTART_FREE_CKPT" ] || { echo "missing WARMSTART_FREE_CKPT: $WARMSTART_FREE_CKPT" >&2; exit 1; }
  args+=(
    --warmstart-free-ckpt "$WARMSTART_FREE_CKPT"
    --footstep-curriculum.phase1-end "${PHASE1_END:-0.15}"
  )
elif [ -f "$WARMSTART_WM_CKPT" ]; then
  args+=(--warmstart-wm-ckpt "$WARMSTART_WM_CKPT")
  if [ -n "${PHASE1_END:-}" ]; then
    args+=(--footstep-curriculum.phase1-end "$PHASE1_END")
  fi
else
  echo "[train_footstep_walk] WARN: neither WARMSTART_FREE_CKPT nor $WARMSTART_WM_CKPT found; training from scratch" >&2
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
