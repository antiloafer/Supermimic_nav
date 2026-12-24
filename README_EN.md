# SuperMimic-Nav (`footstep-main`)

[中文](README.md) | English

A **discrete footstep walking and ego-vision path-conditioned footstep planning framework (Footstep Walker + Footstep Planner) for the Unitree G1 (29-DoF) humanoid**, built on the [SuperMimic](https://arxiv.org/abs/2610.28480) differentiable world model codebase.

> **Safety warning**: The real-robot code sends low-level commands (`rt/lowcmd`) directly to the Unitree G1's joint motors. A mistake in the model, parameters, network, or operation can make the robot fall, break, or injure people. **Always run with a hoist/gantry and one operator holding the remote controller, ready to press `L2+B` to enter damping mode (soft emergency stop).** Read [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) in full before going on hardware. Provided "as is" under the MIT License; use at your own risk.

> **Branch & archive note**: The `footstep-main` branch focuses on the **Footstep Walker + Footstep Planner** mainline (plus a minimal **Clip Mimic** baseline and `133 -> 170` WM warm-start from `e11c_0220000`). Historical parallel tracks (`Omni-Walk V1`, `Free-Walk V2`, custom dances / `tools/video2motion`, and the legacy `K=4` sampler training stack) remain archived on `main` and tag `archive/full-history-20261217`.

## Contents

- [1. Overview](#1-overview)
- [2. Architecture & Supported Modes](#2-architecture--supported-modes)
- [3. End-to-End Workflow (Training → Export → Sim2Sim → Sim2Real)](#3-end-to-end-workflow-training--export--sim2sim--sim2real)
- [4. Project Structure](#4-project-structure)
- [5. Troubleshooting](#5-troubleshooting)
- [6. Upstream Citation, License, and Notices](#6-upstream-citation-license-and-notices)

---

## 1. Overview

Running on `mjlab` / `MuJoCo Warp` with a differentiable world model and imagination BPTT, this repository builds an end-to-end discrete footstep navigation stack for the Unitree G1 29-DoF humanoid:

1. **Footstep Walker (17-D `g_step` low-level controller)**: Velocity-free discrete two-step footstep target `g_step (17-D)` expressed in the gravity-leveled stance frame `F_stance` paired with 15-frame proprioceptive history (`1395-D`), exported as **ONNX IR 9** with zero `torch` / `mjlab` runtime dependency.
2. **Footstep Planner（Ego-Vision primary planner + analytical / hybrid baselines）**:
   - **Primary deployment track (`--ego-planner thin`)**: Pure-NumPy flat neural planner `EgoPathFootstepPlanner` + `EgoFootstepSamplerNet` (`K=6`, `~297.8k` deploy params / `363,870` total incl. training-only `blind_occ`, `12-ch` BEV + external 10 Hz `ExternalDynamicCPATracker` & continuous-time CPA guard, touchdown-lazy pure-physics `DualESDF` with `5 cm` clearance margin, pure-neural terminal footstep alignment, frozen `LandabilityHead` ranking, and LIPM capture fuse), strictly zero `torch` / `mjlab` / `mujoco` / `scipy`. Current default locks `v7_vel12_p2_antihes` (`EGO_WEIGHT_SCHEMA = 5`). See [docs/EGO_VISION_PATH_PLANNER_DESIGN.md](docs/EGO_VISION_PATH_PLANNER_DESIGN.md).
   - **Offline demo & A/B baselines**: Retains pure analytical Anytime spatiotemporal A* / DCM-DCBF-QP / terminal stance (`spatiotemporal_astar.py`, `dcm_dcbf_qp.py`, `terminal_stance.py`) and `HybridFootstepPlanner` (`--ego-planner legacy` / `--footstep-planner astar|hybrid`) for `collect`-stage offline A* demonstrations and A/B comparisons. See [docs/FOOTSTEP_PLANNER.md](docs/FOOTSTEP_PLANNER.md).
3. **Onboard estimation & studio visualization**:
   - Dual-mode `StanceStateEstimator` (Mode A sensorless 500 Hz momentum GRF; Mode B optional 1 kHz dorsal-foot 6-axis IMU ZUPT / ground-tilt leveling / stance yaw-slip integration) + C++ `g1_bridge` v2 64-slot lock-free ring buffer.
   - Architectural Studio visualization and pure-NumPy world-model holographic imagination preview (`footstep_vis.py`, `footstep_wm_np.py`, `export_world_model.py`, `render_footstep_studio.py`, `render_imagination.py`).

---

## 2. Architecture & Supported Modes

| Mode | Flag / Launcher | ONNX I/O (50 Hz) | Core Design | Design Doc | Status |
|---|---|---|---|---|---|
| **Footstep-Walk + Ego-Vision Planner** (`v3.1 → v7` mainline) | `--footstep-walk`<br>`train_footstep_walk.sh`<br>`train_ego_footstep_teacher.sh` | Walker: `obs [1, 1395]` + `goal [1, 17]` → `[1, 29]` (IR 9)<br>Planner: pure-NumPy `.npz` (`EGO_WEIGHT_SCHEMA = 5`, `12-ch`) | 170-D world model + 17-D `g_step` + frozen `LandabilityHead` + `EgoPathFootstepPlanner` (`K=6`, CPA guard on by default) + dual-mode `StanceStateEstimator` | [Ego-Vision v3.1→v7](docs/EGO_VISION_PATH_PLANNER_DESIGN.md)<br>[Footstep Baseline](docs/FOOTSTEP_PLANNER.md) | Train / export / 1 kHz Sim2Sim (`path_suite`, `ego_suite`, Studio render) wired; `g1_runner_bridge --mode footstep` pending separate task (see [Touchdown TODO](docs/SIM2REAL_TOUCHDOWN_TODO.md)) |
| **Clip Mimic** (minimal baseline) | default `sm-train` | `obs [1, 930]` (10 frames)<br>`goal [1, 680]` → `[1, 29]` | 133-D world model + 10-frame reference tracking; serves as `133 -> 170` WM warm-start source and `--mode clip` real-robot baseline | [docs/METHOD.md](docs/METHOD.md)<br>[docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) | Train / export / Sim2Sim / real `--mode clip` intact |

> Single-step proprioceptive observation is **93-D**: `joint_pos (29) + joint_vel (29) + base_ang_vel (3) + projected_gravity (3) + actions (29)`.

---

## 3. End-to-End Workflow (Training → Export → Sim2Sim → Sim2Real)

```text
[1] Low-level Footstep Walker training (mjlab / MuJoCo Warp, GPU)
    e11c_0220000 (133-D WM) --(133->170 surgery warm-start)--> train_footstep_walk.sh (8-class gait bout + optional ENABLE_PUSH / AMP)
      └──► logs/<run>/ckpt_XXXXXXX.pt
      └──► supermimic.deploy.export (config / onnx IR 9) + scripts/deploy/export_world_model.py (world_model.npz)

[2] Frozen LandabilityHead & Ego-Vision planner training (GPU, zero mjlab dependency)
    scripts/train/train_landability.py pipeline ──► landability_np.npz
    scripts/train/train_ego_footstep_teacher.sh (Stage 1/3 collect -> Stage 2/3 bc -> Stage 3/3 rl)
      └──► teacher.npz (EGO_WEIGHT_SCHEMA = 5, 12-ch BEV + 2-ch confirmed dynamic velocity)

[3] 1 kHz CPU MuJoCo Sim2Sim & Studio rendering (zero torch / mjlab dependency)
    scripts/deploy/sim2sim.py --cmd footstep (--footstep-path-suite | --footstep-ego-suite | --ego-planner thin|legacy)
    scripts/deploy/eval_ego_footstep.sh  /  scripts/render_footstep_studio.py  /  scripts/render_imagination.py

[4] C++ DDS bridge & G1 hardware deployment (PC2 Orin NX / Ubuntu deploy PC)
    scripts/deploy/bridge/build.sh (g1_bridge v2, 500 Hz lowcmd, optional --foot-imu-port 1 kHz dorsal IMU 64-slot ring)
    scripts/deploy/bridge/g1_runner_bridge.py (--mode clip available; --mode footstep planned)
```

### Environment setup

- **Training environment (GPU server)**: Linux + NVIDIA GPU (driver **≥ 580**, `pytorch-cu130` index), Python `3.12`, [uv](https://docs.astral.sh/uv/).
  ```bash
  git clone https://github.com/antiloafer/Supermimic_nav.git
  cd Supermimic_nav
  git checkout footstep-main
  uv sync --group dev
  ```
- **Deploy / Sim2Sim environment (no `torch` or `mjlab`)**: Python 3.8+ (x86 3.10 recommended, PC2 ships with 3.8), `numpy`, `onnxruntime` (`scipy` only for legacy QP/A* baseline), `unitree_sdk2py` + CycloneDDS (0.10.5), C++ [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2); Sim2Sim also needs `mujoco` and [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco). Configure `$G1_DEPLOY_HOME/env.sh` per [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md):
  ```bash
  export G1_DEPLOY_HOME=${G1_DEPLOY_HOME:-~/workspace/g1_deploy}
  source "$G1_DEPLOY_HOME/env.sh"
  # export G1_UNITREE_XML=/path/to/unitree_mujoco/unitree_robots/g1/scene_29dof.xml
  ```

### Data preparation (optional)

Datasets are **not distributed** with this repository and are only required for Clip Mimic baseline training or optional lower-body AMP:

```bash
# 1. Download and convert LAFAN1 (30 fps CSV -> 50 Hz mjlab npz)
uv run hf download lvhaidong/LAFAN1_Retargeting_Dataset --repo-type dataset --local-dir data/raw/lafan1
uv run python scripts/data/csv_to_npz_batch.py \
  --input-dir data/raw/lafan1/g1 --output-dir data/npz/lafan1 --input-fps 30 --workers 16

# 2. (Optional) Lower-body AMP expert library (disabled by default unless AMP_LIBRARY is set)
uv run python scripts/data/prepare_amp_loco.py \
  --lafan-npz-dir data/npz/lafan1 --out data/library/amp_loco_v2.pt
```

### Training

```bash
# A. Low-level Footstep Walker (WM-only warm-start from e11c_0220000, 8-class gait bout, 60k iters)
RUN_NAME=footstep_walk_v3_2gpu bash scripts/train/train_footstep_walk.sh
# Optional env vars:
#   ENABLE_PUSH=1                                                        # enable push-recovery curriculum
#   AMP_LIBRARY=data/library/amp_loco_v2.pt                              # enable optional lower-body AMP
#   WARMSTART_WM_CKPT=deploy_artifacts/e13i_0291000/ckpt_e13i_0291000.pt # override WM warm-start ckpt
#   RESUME_CKPT=logs/<run>/ckpt_latest.pt                                # resume training

# B. Train frozen LandabilityHead from Walker checkpoint (pipeline chains collect -> train -> export)
uv run python scripts/train/train_landability.py pipeline \
  --policy-ckpt logs/<run>/ckpt_latest.pt --out-dir logs/landability

# C. Train Ego-Vision planner (3 stages: collect -> bc -> rl)
#    Note: launcher currently defaults OUT_DIR=logs/ego_teacher_v6_multiframe, RL_CPA_MIDSTEP_TRIGGER=0, RL_VEL_DROP_PROB=0.18
#    See docs/EGO_VISION_PATH_PLANNER_DESIGN.md §10.2 for exact v7_vel12_p2_antihes overrides
bash scripts/train/train_ego_footstep_teacher.sh

# D. (Optional) Minimal Clip Mimic baseline
uv run torchrun --nproc_per_node=2 -m supermimic.scripts.train \
  --run-name lafan1_paper_2gpu --data.npz-dir data/npz/lafan1 \
  --env.num-envs 4096 --policy-trainer.batch-size 2048
```

> Stability verification: `bash scripts/train/validate_footstep_stability.sh` runs staged multi-GPU validation (`--schedule.stop-at-iteration`) and saves first-anomaly diagnostics to `logs/<run>/diagnostics/`.

### Export, Sim2Sim & Studio visualization

```bash
# 1. Export Walker bundle (ONNX IR 9 + deploy_config.json) and pure-NumPy world model
EXP="env -u PYTHONPATH uv run --with onnxruntime python -m supermimic.deploy.export"
$EXP --cmd freeze --ckpts logs/<run>/ckpt_XXXXXXX.pt
$EXP --cmd config --ckpts logs/<run>/ckpt_XXXXXXX.pt
$EXP --cmd onnx   --ckpts logs/<run>/ckpt_XXXXXXX.pt   # add --allow-reference-fallback offline w/o ort
uv run python scripts/deploy/export_world_model.py \
  --ckpt logs/<run>/ckpt_XXXXXXX.pt --out deploy_artifacts/<deploy_name>/world_model.npz

# 2. 1 kHz torque-PD Sim2Sim: default footstep profiles / SE(2) path suite / 30x30 m random forest
python scripts/deploy/sim2sim.py --cmd footstep --ckpt <deploy_name> --tag fs_eval \
  --footstep-feedback estimator --workers 4 --record-dir deploy_artifacts/reports/videos

python scripts/deploy/sim2sim.py --cmd footstep --ckpt <deploy_name> --tag ego_forest \
  --footstep-planner hybrid --footstep-ego-suite --ego-teacher-npz <teacher.npz> --ego-planner thin \
  --workers 4 --record-dir deploy_artifacts/reports/videos

# Default wrapper (loads logs/ego_teacher_v7_vel12_p2_antihes/teacher.npz + footstep_walk_gen2_stable_60k):
bash scripts/deploy/eval_ego_footstep.sh

# 3. Studio offline rerender & world-model imagination visualization
MUJOCO_GL=egl uv run --with imageio --with imageio-ffmpeg python scripts/render_footstep_studio.py --help
MUJOCO_GL=egl uv run --with imageio --with imageio-ffmpeg python scripts/render_imagination.py \
  --ckpt logs/<run>/ckpt_latest.pt --mode compare --reanchor-steps 36 --seconds 8 --tag fs_h36
```

### Regression tests

```bash
# Pure-CPU planner / estimator / closed-loop deploy isolation tests (zero GPU)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest \
  tests/test_ego_path_planner.py \
  tests/test_ego_planner_stability.py \
  tests/test_local_planner.py \
  tests/test_stance_estimator.py \
  tests/test_footstep_deploy_e2e.py \
  tests/test_footstep_kinematics_and_sampler_np.py \
  tests/test_nav_path_utils.py -q

# Full test suite (includes GPU training & headless EGL render tests)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl uv run pytest tests -q
```

### C++ DDS bridge & real-robot deployment

Full safety procedures, state machine, and thermal protection are documented in [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md):

```bash
# 1. Build & self-test C++ DDS bridge (v2 64-slot dorsal-foot IMU ring buffer via --foot-imu-port <PORT>)
bash scripts/deploy/bridge/build.sh /path/to/unitree_sdk2
python scripts/deploy/bridge/test_bridge.py                                 # domain 2 / lo
CKPT=<deploy_name> bash scripts/deploy/bridge/run_sim_e2e_bridge.sh auto    # domain 1 / lo sim E2E

# 2. Read-only check before every robot session
python scripts/deploy/bridge/ro_bridge_check.py --iface <nic> --secs 10

# 3. Staged rollout (air -> feet -> slack -> ground; --mode clip active, --mode footstep planned)
python scripts/deploy/bridge/g1_runner_bridge.py --iface <nic> --domain 0 --stage air \
  --artifacts deploy_artifacts/<deploy_name> --clip deploy_artifacts/clips/<clip>.npz --log-dir deploy_logs/real
```

### Documentation index

| Document | Topic |
|---|---|
| [docs/EGO_VISION_PATH_PLANNER_DESIGN.md](docs/EGO_VISION_PATH_PLANNER_DESIGN.md) | **Primary planner (ZH)**: Ego-Vision flat neural planner (v3.1 lineage → v7 `schema=5` `12-ch` + Option B CPA), pure-neural terminal footstep alignment, 5 cm `DualESDF` |
| [docs/FOOTSTEP_PLANNER.md](docs/FOOTSTEP_PLANNER.md) | 17-D `g_step` contract, A* / DCM-DCBF-QP baselines, `StanceStateEstimator`, and foot-IMU v2 ring buffer protocol (ZH) |
| [docs/SIM2REAL_TOUCHDOWN_TODO.md](docs/SIM2REAL_TOUCHDOWN_TODO.md) | Touchdown-perception enhancement TODO for real-robot `--mode footstep` (250/500 Hz leg-state ring, friction compensation, early-TD window) (ZH) |
| [docs/METHOD.md](docs/METHOD.md) | Base SuperMimic differentiable world model & BPTT implementation details |
| [docs/SIM2SIM.md](docs/SIM2SIM.md) | Bundle export, Sim2Sim gates, and real-G1 hardware modeling options |
| [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) | G1 real-robot manual: C++ bridge, safety checks, state machine, thermal guards, troubleshooting |
| [docs/REFERENCES.md](docs/REFERENCES.md) | Complete BibTeX entries |
| [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md) | Third-party software, robot asset, and dataset notices |

---

## 4. Project Structure

```text
Supermimic_nav/
├── README.md / README_EN.md
├── LICENSE / LICENSES/
├── pyproject.toml / uv.lock
├── docs/
│   ├── EGO_VISION_PATH_PLANNER_DESIGN.md  # Primary Ego-Vision planner design (v3.1 → v7 schema=5)
│   ├── FOOTSTEP_PLANNER.md                # 17-D g_step, A*/QP baseline, foot-IMU v2 protocol
│   ├── SIM2REAL_TOUCHDOWN_TODO.md         # Real-robot touchdown enhancement TODO
│   └── METHOD.md / SIM2SIM.md / DEPLOY_G1.md / REFERENCES.md
├── src/supermimic/
│   ├── config.py / _legacy_qp.py          # _legacy_qp holds SciPy SLSQP fallback for dcm_dcbf_qp
│   ├── data/                              # motion_convert, omni_mirror (used by prepare_amp_loco), recorder, replay_buffer, step_outcome_buffer, landability_collect_mix
│   ├── envs/                              # tracking_env_cfg, footstep_sampler, ego_clutter_generator, ego_grid_torch, ego_training_sensors, rough_tribology, actions, imu_model, lock_waist, sim_context, state_io, mdp/
│   ├── kinematics/                        # g1_fk, rotations, ego_sensor_geometry
│   ├── world_model/                       # world_model, dynamics, state_spec, wm_trainer, heads, landability, landability_trainer
│   ├── policy/                            # nets, ego_footstep_net (K=6, ~297.8k deploy / 363.9k total), footstep_kinematics_torch, amp
│   ├── imagination/                       # rollout, compiled, objective, policy_trainer, footstep_wm_backend
│   ├── training/                          # loop, schedule, stability, deploy_export, distributed, ego_imitation, ego_physical_rollout, ego_ppo
│   ├── eval/benchmark.py
│   ├── planner/                           # Zero-torch/scipy onboard footstep planner (ego_path_planner, ego_cpa_guard, ego_occ_flow, ego_grid, ego_esdf, ego_sampler_np, landability_np, hybrid_planner, footstep_sampler_np, path_label_adapter, spatiotemporal_astar, dcm_dcbf_qp, terminal_stance, types, path_utils)
│   ├── deploy/                            # core, stance_estimator, export, imu_model, waist_coupling, waist_roll
│   └── scripts/train.py
├── scripts/
│   ├── data/                              # csv_to_npz_batch, build_library, prepare_amp_loco
│   ├── train/                             # train_footstep_walk.sh, train_ego_footstep_teacher.{py,sh}, train_landability.py, validate_footstep_stability.sh, gate_footstep_stability.py
│   ├── deploy/                            # sim2sim.py, sim2sim_ref.py, eval_ego_footstep.sh, sim_sensors.py, sim_g1_mujoco.py, g1_common.py, footstep_vis.py, footstep_wm_np.py, export_world_model.py, bridge/
│   └── eval_benchmark.py / eval_push.py / diag_drift.py / play.py / render_video.py / render_imagination.py / render_footstep_studio.py / bench_*.py / tb_tail.py
└── tests/

# Runtime directories (ignored by .gitignore, not distributed in Git):
#   data/  logs/  deploy_artifacts/  deploy_logs/  downloads/
```

---

## 5. Troubleshooting

| Issue | Resolution |
|---|---|
| Multi-GPU NVML mismatch (driver updated without reboot) | `scripts/train/train_footstep_walk.sh` auto-recovers in two tiers: checks `/usr/local/lib/nvidia-smi-compat/<kernel_ver>/libnvidia-ml.so.1` first, then falls back to `expandable_segments:False` + `SM_DIST_BACKEND=gloo` (`GLOO_SOCKET_IFNAME=lo`). |
| `sim2sim.py` cannot find `scene_29dof.xml` | Searches `$G1_DEPLOY_HOME/unitree_mujoco/...` then `deploy_artifacts/unitree_mujoco/...`; override via `export G1_UNITREE_XML=/path/to/scene_29dof.xml`. |
| Offline ONNX export lacks `onnxruntime` | Run via `uv run --with onnxruntime` or pass `--allow-reference-fallback` to `supermimic.deploy.export --cmd onnx`. |
| Headless rendering OpenGL / GLFW abort | Set `MUJOCO_GL=egl` for `render_video.py`, `render_imagination.py`, `render_footstep_studio.py`, and `sim2sim.py --record-dir`; interactive `scripts/play.py` falls back to `viser`. |
| `ro_bridge_check.py` reports non-zero foreign `rt/lowcmd` | Unitree's built-in controller is active; switch G1 into Debug mode per [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md). |

---

## 6. Upstream Citation, License, and Notices

### Lineage

| Layer | Project / Paper | Author(s) | License | What it provides |
|---|---|---|---|---|
| **Method paper** | [SuperMimic (arXiv:2610.28480)](https://arxiv.org/abs/2610.28480) | Qiayuan Liao et al. (CoRL 2026) | Paper © authors | Differentiable world model + BPTT method (**no official code**) |
| **1st-tier upstream** | [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced) | Yuxi Liu | MIT | World model, BPTT actor-critic, reset sampler, training loop & benchmark on `mjlab` |
| **Direct fork base** | [NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real) (`v1.1`, `f8f60d7`) | Hongyu Ding (NJU R&L Group Embodied Lab) | MIT | `DeployCore`, `sim2sim.py`, C++ `g1_bridge`, G1 runner |
| **This repository** | [antiloafer/Supermimic_nav](https://github.com/antiloafer/Supermimic_nav) | antiloafer | MIT | `footstep_walk`, `EgoPathFootstepPlanner` (v3.1 → v7 `schema=5` + CPA guard), `planner`, `LandabilityHead`, `stance_estimator`, `g1_bridge` v2 foot-IMU ring, Studio visualization |

### BibTeX

Please cite the original paper first, along with the first-tier upstream reproduction and direct base repository (full entries in [docs/REFERENCES.md](docs/REFERENCES.md)):

```bibtex
@inproceedings{liao2026supermimic,
  title         = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author        = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  booktitle     = {Conference on Robot Learning (CoRL)},
  year          = {2026},
  eprint        = {2610.28480},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2610.28480}
}

@misc{liu2026supermimicreproduced,
  title        = {SuperMimic-Reproduced: Reproduction of SuperMimic (arXiv:2610.28480) on mjlab/MuJoCo Warp},
  author       = {Liu, Yuxi},
  year         = {2026},
  howpublished = {\url{https://github.com/CuboiLeo/SuperMimic-Reproduced}},
  note         = {GitHub repository, MIT License}
}

@misc{ding2026supermimicreprosim2real,
  title        = {SuperMimic-Repro-Sim2Real: Unofficial SuperMimic Reproduction and Sim2Real Deployment on Unitree G1},
  author       = {Ding, Hongyu and {NJU R\&L Group Embodied Lab}},
  year         = {2026},
  howpublished = {\url{https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real}},
  note         = {GitHub repository, v1.1 (commit f8f60d7), MIT License}
}
```

### License & Third-Party Notices

- **MIT License**: see [LICENSE](LICENSE), preserving `Copyright (c) 2026 Yuxi Liu` and `Copyright (c) 2026 Hongyu Ding` alongside `Copyright (c) 2026 antiloafer`.
- **Included snippet**: `Crc32Core` in `scripts/deploy/bridge/g1_bridge.cpp` (`unitree_sdk2`, BSD-3-Clause; [LICENSES/unitree_sdk2-BSD-3-Clause.txt](LICENSES/unitree_sdk2-BSD-3-Clause.txt)).
- **External dependencies & datasets** (not redistributed; see [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md)): `mjlab`, `MuJoCo`, `MuJoCo Warp` (Apache-2.0); `PyTorch`, `unitree_sdk2`, `unitree_mujoco` (BSD-3-Clause); `Eclipse Cyclone DDS` (EPL-2.0 OR EDL-1.0); `ONNX Runtime` (MIT); LAFAN1 (CC BY-NC-ND 4.0); BONES-SEED (gated Hugging Face terms).
- Unofficial derivative work, not affiliated with or endorsed by the SuperMimic authors, NJU R&L Group Embodied Lab, CuboiLeo, or Unitree Robotics. `"Unitree"` and `"G1"` are trademarks of Unitree Robotics. Provided **"AS IS"** without warranty of any kind.
