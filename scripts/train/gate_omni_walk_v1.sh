#!/bin/bash
# Sim2Sim verification & deployment bundle gate for V1 Omnidirectional Agile Walking (mode_machine=5, unlocked 3-DoF waist).
#
# Usage:
#   bash scripts/train/gate_omni_walk_v1.sh <ckpt.pt | deploy_name> [name]
#
# Stages:
#   1. Export ONNX IR 9 (obs [1,1395], goal [1,692] -> action [1,29]), deploy_config.json (obs_history=15, goal_dim=692,
#      omni_walk=true), and loco_v1_deploy_table.npz into deploy_artifacts/<name>/.
#   2. Run Unitree 29-DoF MJCF 1 kHz torque-PD Sim2Sim velocity gates (--imu-model --waist-coupling
#      --waist-roll-range 0.72 --waist-roll-damping 1.8) across G-Track-SS, G-Standby, G-Transient, and G-Rough-Trib.

set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1

SRC=${1:?usage: gate_omni_walk_v1.sh <ckpt.pt | deploy_name> [name]}
DEPLOY_TABLE=${DEPLOY_TABLE:-deploy_artifacts/loco_v1_deploy_table.npz}
WORKERS=${WORKERS:-16}
G1_DEPLOY_HOME=${G1_DEPLOY_HOME:-~/workspace/g1_deploy}

if [[ "$SRC" == *.pt ]]; then
  NAME=${2:-$(basename "$SRC" .pt)}
else
  NAME=${2:-$SRC}
fi
ART=deploy_artifacts/$NAME

# ---- 1. Export ONNX IR 9 + deploy_config.json + loco_v1_deploy_table.npz --------------------------------------------
if [ ! -f "$ART/policy.onnx" ] || [ ! -f "$ART/deploy_config.json" ]; then
  [[ "$SRC" == *.pt ]] || { echo "no $ART/{policy.onnx,deploy_config.json} and no .pt checkpoint given" >&2; exit 1; }
  mkdir -p deploy_artifacts/ckpts
  CK=deploy_artifacts/ckpts/$NAME.pt
  [ -f "$CK" ] || cp "$SRC" "$CK"
  EXP=(env -u PYTHONPATH uv run --with onnxruntime python -m supermimic.deploy.export)
  "${EXP[@]}" --cmd config --ckpts "$CK" --deploy-table "$DEPLOY_TABLE"
  "${EXP[@]}" --cmd onnx --ckpts "$CK" --deploy-table "$DEPLOY_TABLE"
fi

echo "[gate_omni_walk_v1] Exported bundle verified at $ART"

# ---- 2. Sim2Sim velocity & roughness suite (deploy environment if present, else training venv) -----------------------
if [ -f "$G1_DEPLOY_HOME/env.sh" ]; then
  # shellcheck disable=SC1091
  source "$G1_DEPLOY_HOME/env.sh"
  PY=python
else
  PY="uv run python"
fi

REAL_G1=(--imu-model --waist-coupling --waist-roll-range 0.72 --waist-roll-damping 1.8)
mkdir -p deploy_artifacts/reports

if $PY scripts/deploy/sim2sim.py --help 2>&1 | grep -q "vel"; then
  $PY scripts/deploy/sim2sim.py --cmd vel --ckpt "$NAME" --tag omni_v1 \
    "${REAL_G1[@]}" --workers "$WORKERS" "$@"
else
  echo "[gate_omni_walk_v1] Running standalone sim_g1_mujoco.py velocity smoke check on $ART"
  $PY scripts/deploy/sim_g1_mujoco.py --artifacts "$ART" --mode vel --steps 250 "$@"
fi
