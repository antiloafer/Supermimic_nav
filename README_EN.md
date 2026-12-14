# SuperMimic-Nav

[中文](README.md) | English

An **omnidirectional locomotion and discrete footstep planning framework for the Unitree G1 (29-DoF) humanoid**, built on the [SuperMimic](https://arxiv.org/abs/2610.28480) differentiable world model codebase.

> **Safety warning**: The real-robot code sends low-level commands (`rt/lowcmd`) directly to the Unitree G1's joint motors. A mistake in the model, parameters, network, or operation can make the robot fall, break, or injure people. **Always run with a hoist/gantry and one operator holding the remote controller, ready to press `L2+B` to enter damping mode (soft emergency stop).** Read [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) in full before going on hardware. Provided "as is" under the MIT License; use at your own risk.

## Contents

- [1. Overview](#1-overview)
- [2. Showcase and Results](#2-showcase-and-results)
- [3. Full Pipeline (Training → Sim2Sim → Sim2Real)](#3-full-pipeline-training--sim2sim--sim2real)
- [4. Project Structure](#4-project-structure)
- [5. Roadmap](#5-roadmap)
- [6. Troubleshooting](#6-troubleshooting)
- [7. Upstream Citation, License, and Disclaimers](#7-upstream-citation-license-and-disclaimers)

---

## 1. Overview

Running on `mjlab` / `MuJoCo Warp` with a single differentiable world model and imagination BPTT, this repository extends offline reference motion tracking on the Unitree G1 29-DoF humanoid toward **agile omnidirectional walking** and **discrete footstep planning for navigation-to-manipulation**, covering the end-to-end `Training → ONNX → CPU MuJoCo Sim2Sim → G1 PC2 (Orin NX) Sim2Real` stack.

> **Upstream attribution**: This repository forks [NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real) (`v1.1`, commit `f8f60d7`, MIT), whose training stack builds on [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced) (MIT), an unofficial reproduction of [SuperMimic](https://arxiv.org/abs/2610.28480) (CoRL 2026). The original upstream READMEs are archived at [docs/SUPERMIMIC_README_EN.md](docs/SUPERMIMIC_README_EN.md) and [docs/SUPERMIMIC_README.md](docs/SUPERMIMIC_README.md). Full BibTeX, license, and third-party notices are in [Section 7](#7-upstream-citation-license-and-disclaimers).

### Supported Control Modes

| Mode | Flag / Launcher | ONNX I/O (50 Hz) | Core Design | Design Doc | Status |
|---|---|---|---|---|---|
| **Clip Mimic** (base tracker) | default / `train_lean35kfs_e24.sh` | `obs [1, 930]` (10 frames)<br>`goal [1, 680]` → `[1, 29]` | 133-D world model + 10-frame future reference tracking | [docs/METHOD.md](docs/METHOD.md) | Verified Sim2Real upstream |
| **Omni-Walk V1** | `--omni-walk`<br>`train_omni_walk_v1.sh` | `obs [1, 1395]` (15 frames)<br>`goal [1, 692]` → `[1, 29]` (IR 9) | 170-D world model + `HybridPolicy` + motion synthesizer + rough-flat tribology DR | [docs/LOCOMOTION.md](docs/LOCOMOTION.md) | Train / export / Sim2Sim / real `--mode vel` integrated |
| **Free-Walk V2** | `--free-walk`<br>`train_free_walk_v2.sh` | `obs [1, 1395]` (15 frames)<br>`goal [1, 3]` → `[1, 29]` (IR 9) | Synthesizer-free raw 3D velocity `(vx*, vy*, wz*)` + 36-D lower-body AMP + dual-impulse push curriculum | [docs/LOCOMOTION.md](docs/LOCOMOTION.md) | Train / export / Sim2Sim integrated; real runner pending |
| **Footstep-Walk** (discrete gait planner) | `--footstep-walk`<br>`train_footstep_walk.sh` | `obs [1, 1395]` (15 frames)<br>`goal [1, 17]` → `[1, 29]` (IR 9) | Velocity-free 17-D `g_step` + pure-NumPy/SciPy local planner (A* / DCM-DCBF-QP / terminal stance) + dual-mode stance estimator | [docs/FOOTSTEP_PLANNER.md](docs/FOOTSTEP_PLANNER.md) | **WIP**: train / export / planner / estimator / CPU E2E tests ready; `sim2sim.py` & runner CLI pending |

> Single-step proprioceptive observation is **93-D**: `joint_pos (29) + joint_vel (29) + base_ang_vel (3) + projected_gravity (3) + actions (29)`.

---

## 2. Showcase and Results

> Local simulation/Sim2Sim results below are separated from the upstream `clip`-mode real-robot baseline. No real-robot demo is published yet for the new locomotion and footstep-planning modes; demo GIFs can be added under `docs/assets/` once rendered/recorded.

### Local Simulation & Sim2Sim Results

| Mode / Checkpoint | Protocol & Environment | Scale | Survival / Pass | Key Metrics |
|---|---|---:|---:|---|
| `clip` baseline (`lafan1_paper_2gpu`) | LAFAN1 training-env benchmark (paper setup, no `anchor-obs`) | 40 clips | 35/40 (5 failed) | Mean norm return **`0.578`** (`tilt_mean = 7.78°`) |
| **Omni-Walk V1** (`omni_walk_v1_93k`) | Unitree 29-DoF MJCF 1 kHz Sim2Sim, `flat` / `none`, IMU + waist coupling `(1.4, 0.95)` + roll `±0.7` | 144 trials (9×16) | **100%** (0 fall / 0 abort) | Lin vel RMSE `0.0352 m/s` (p95 `0.0555`), yaw RMSE `0.0615 rad/s`, max tilt `8.17°` (max `13.07°`) |
| **Omni-Walk V1** (`omni_walk_v1_93k`) | Same as above, `uniform_8mm` roughness + `split_025_120` friction boundary | 144 trials (9×16) | **100%** (0 fall / 0 abort) | Lin vel RMSE `0.0476 m/s` (p95 `0.0722`), yaw RMSE `0.0871 rad/s`, max tilt `8.15°` (max `12.78°`) |
| **Free-Walk V2** (`ckpt_0060000`) | Unitree 29-DoF MJCF 1 kHz Sim2Sim, `flat` / `none` nominal smoke | 9 trials (9×1) | **100%** (0 fall / 0 abort) | Lin vel RMSE `0.0642 m/s`, yaw RMSE `0.1028 rad/s`, max tilt `6.29°` (max `7.15°`), max elbow `1.07 rad` (no hyperext) |
| **Footstep-Walk** (`footstep_walk_v1_2gpu`) | 17-D `g_step` discrete footstep policy (Tier B warm-start) | — | Training in progress | 1 kHz Sim2Sim & push benchmarks pending completion |

- Details in [docs/LOCOMOTION.md](docs/LOCOMOTION.md); local JSON reports and rendered `.mp4` videos live in git-ignored `deploy_artifacts/reports/` and `logs/videos/`.

### Upstream Base Reference (`clip` mode)

The direct base `SuperMimic-Repro-Sim2Real` (`v1.0` / `v1.1`) reported `0.93` on BONES-SEED (~130k clips, 46 failed) and completed a ~46 s 4-dance sequence (`e13i_0291000`) and a ~22 s spin-and-landing dance (`e24_0355000`) on a real G1. See archived demos and write-ups in [docs/SUPERMIMIC_README_EN.md](docs/SUPERMIMIC_README_EN.md) and [docs/REAL_ROBOT_LEAN35KFS.md](docs/REAL_ROBOT_LEAN35KFS.md).

---

## 3. Full Pipeline (Training → Sim2Sim → Sim2Real)

```text
Raw motions (LAFAN1 / BONES-SEED / custom CSV / monocular video)
  │  csv_to_npz_batch.py / prepare_omni_loco_v1.py / prepare_amp_loco.py
  ▼
Training data (data/npz/*.npz, data/library/*.pt)
  │  sm-train / torchrun (train_omni_walk_v1.sh | train_free_walk_v2.sh | train_footstep_walk.sh)
  ▼
Checkpoints logs/<run>/ckpt_XXXXXXX.pt ──► Training-env eval (eval_benchmark / eval_push / play / render_*)
  │  python -m supermimic.deploy.export (--cmd freeze, config, clips, onnx, mjcf)
  ▼
Deploy bundle deploy_artifacts/<name>/{policy.onnx, deploy_config.json} (+ clips/*.npz / loco_v1_deploy_table.npz)
  │  CPU MuJoCo + onnxruntime (shared supermimic.deploy.core.DeployCore, zero torch)
  ▼
Sim2Sim gates (sim2sim.py: g1/g2/g3/standby/vel | gate_*.sh | CPU planner E2E tests)
  │  Copy bundle to deploy PC or G1 PC2 (Orin NX), build C++ g1_bridge
  ▼
DDS sim E2E (run_sim_e2e_bridge.sh, domain 1/lo) ──► Read-only check (ro_bridge_check.py)
  │  g1_bridge (C++ unitree_sdk2, 500 Hz lowcmd, shm + watchdog, optional --foot-imu-port)
  │  ▲ POSIX shm / unix socket ▼
  ▼  g1_runner_bridge.py (Python state machine, 50 Hz policy, safety & thermal guards)
Unitree G1 staged rollout (--stage air -> feet -> slack -> ground, domain 0)
```

### Environment setup

- **Training environment (GPU server)**: Linux + NVIDIA GPU (driver **≥ 580**, `pytorch-cu130` index), Python `3.12`, [uv](https://docs.astral.sh/uv/).
  ```bash
  git clone https://github.com/antiloafer/Supermimic_nav.git
  cd Supermimic_nav
  uv sync --group dev
  uv run pytest tests -q          # some tests require a GPU or converted datasets
  ```
- **Deploy / Sim2Sim environment (no `torch` or `mjlab`)**: Python 3.8+ (x86 3.10 recommended, PC2 ships with 3.8), `numpy`, `scipy` (for `planner`), `onnxruntime`, `unitree_sdk2py` + CycloneDDS (0.10.5), C++ [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2); Sim2Sim and DDS E2E also need `mujoco` and [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco). Create `$G1_DEPLOY_HOME/env.sh` per [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md):
  ```bash
  export G1_DEPLOY_HOME=${G1_DEPLOY_HOME:-~/workspace/g1_deploy}
  source "$G1_DEPLOY_HOME/env.sh"   # activates venv, sets CYCLONEDDS_HOME, unsets PYTHONPATH
  # Optional MJCF override (defaults to $G1_DEPLOY_HOME/unitree_mujoco, then deploy_artifacts/unitree_mujoco):
  # export G1_UNITREE_XML=/path/to/unitree_mujoco/unitree_robots/g1/scene_29dof.xml
  ```

### Data preparation

Datasets are **not distributed** with this repository; download them under their own licenses:

```bash
# 1. Minimal example: download and convert LAFAN1 (30 fps CSV -> 50 Hz mjlab npz)
uv run hf download lvhaidong/LAFAN1_Retargeting_Dataset --repo-type dataset --local-dir data/raw/lafan1
uv run python scripts/data/csv_to_npz_batch.py \
  --input-dir data/raw/lafan1/g1 --output-dir data/npz/lafan1 --input-fps 30 --workers 16

# 2. (Optional) Omni-Walk V1 library + CPU lookup table (auto-built by train_omni_walk_v1.sh if missing)
uv run python scripts/data/prepare_omni_loco_v1.py \
  --lafan-npz-dir data/npz/lafan1 \
  --out-lib data/library/loco_v1_compact.pt \
  --out-deploy deploy_artifacts/loco_v1_deploy_table.npz

# 3. (Optional) Free-Walk V2 / Footstep-Walk lower-body AMP expert library (auto-built if missing)
uv run python scripts/data/prepare_amp_loco.py \
  --lafan-npz-dir data/npz/lafan1 --out data/library/amp_loco_v2.pt
```

> Add `--bones-raw-dir data/raw/bones_seed/g1` to steps 2–3 if BONES-SEED raw CSVs are present. See [docs/METHOD.md](docs/METHOD.md#data-and-filtering), [docs/CUSTOM_MOTIONS.md](docs/CUSTOM_MOTIONS.md), and [docs/VIDEO_TO_MOTION.md](docs/VIDEO_TO_MOTION.md).

### Training

Checkpoints are written to `logs/<run>/ckpt_XXXXXXX.pt` (`ckpt_latest.pt`). Inspect curves via `uv run tensorboard --logdir logs` and all flags via `uv run sm-train --help`.

```bash
# A. Base clip tracker (2-GPU example producing default warm-start logs/lafan1_paper_2gpu/ckpt_latest.pt)
uv run torchrun --nproc_per_node=2 -m supermimic.scripts.train \
  --run-name lafan1_paper_2gpu --data.npz-dir data/npz/lafan1 \
  --env.num-envs 4096 --policy-trainer.batch-size 2048

# B. Omni-Walk V1 (warm-starts HybridPolicy + 170-D WM, 55k iters; set NPROC=1 for single GPU)
WARMSTART_CKPT=logs/lafan1_paper_2gpu/ckpt_latest.pt \
  bash scripts/train/train_omni_walk_v1.sh

# C. Free-Walk V2 (WM-only warm-start + lower-body AMP + dual impulse, 60k iters)
RUN_NAME=free_walk_v2_alternate_2gpu \
WARMSTART_WM_CKPT=logs/lafan1_paper_2gpu/ckpt_latest.pt \
  bash scripts/train/train_free_walk_v2.sh

# D. Footstep-Walk (WIP; default Tier B full inheritance from free_walk_v2, horizon=36, 60k iters)
RUN_NAME=footstep_walk_v1_2gpu bash scripts/train/train_footstep_walk.sh
# Tier A (WM-only warm-start): WARMSTART_FREE_CKPT="" WARMSTART_WM_CKPT=... bash scripts/train/train_footstep_walk.sh
```

> Resume any script by setting `RESUME_CKPT=logs/<run>/ckpt_latest.pt`.

Footstep Walk enables finite checks, soft action limits in imagination and survival-based truncation by default. Append `--stability.no-imag-action-soft-clamp`, `--stability.no-imag-truncate` or `--stability.no-enabled` for ablations. Explicit flags override saved settings. Older checkpoints inherit the defaults. Inspect the first failure per rank under `logs/<run>/diagnostics/` and the TensorBoard groups `health/` and `replay/`.

`--schedule.stop-at-iteration 16000` ends the run without changing the learning rate or curriculum schedule. Run `bash scripts/train/validate_footstep_stability.sh` to validate the original Gen2 iteration 8000 checkpoint on two GPUs. The script writes `validation.json` and resumes from iteration 16000 to 60000 only if the thresholds pass and no failures were recorded.

### Evaluation and visualization

```bash
# Clip Mimic benchmark over all clips
uv run python scripts/eval_benchmark.py --ckpt logs/lafan1_paper_2gpu/ckpt_latest.pt --npz-dir data/npz/lafan1
# Push-recovery eval (auto-detects legacy / omni_walk / free_walk)
uv run python scripts/eval_push.py --ckpt logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt
# Interactive viewer (falls back to viser browser at http://localhost:8080 when headless)
uv run python scripts/play.py --ckpt <ckpt.pt> --clips dance1_subject1
# Headless EGL mp4 rendering (solid = policy, translucent blue = reference)
MUJOCO_GL=egl uv run --with imageio --with imageio-ffmpeg python scripts/render_video.py \
  --ckpt <ckpt.pt> --clips dance1_subject1 --seconds 30 --tag demo
# Headless EGL world-model imagination rollout (mode: compare | pure; legacy / omni_walk / free_walk)
MUJOCO_GL=egl uv run --with imageio --with imageio-ffmpeg python scripts/render_imagination.py \
  --ckpt <ckpt.pt> --mode compare --reanchor-steps 32 --seconds 8 --tag wm_h32
# Global root drift diagnostic
uv run python scripts/diag_drift.py --ckpt <ckpt.pt> --npz-dir data/npz/lafan1
```

### Export and Sim2Sim

```bash
# 1. Export bundle (training env; auto-detects clip / omni_walk / free_walk / footstep_walk; IR 9 for loco modes)
EXP="env -u PYTHONPATH uv run --with onnxruntime python -m supermimic.deploy.export"
$EXP --cmd freeze --ckpts logs/<run>/ckpt_XXXXXXX.pt
$EXP --cmd config --ckpts logs/<run>/ckpt_XXXXXXX.pt
$EXP --cmd onnx   --ckpts logs/<run>/ckpt_XXXXXXX.pt   # add --allow-reference-fallback if offline w/o onnxruntime
# Clip Mimic also needs: --cmd clips --npz-dir data/npz/<dir> --clip-names <clip> and --cmd mjcf

# 2. [Clip Mimic] G2 / G3 / standby gates (deploy env, see docs/SIM2SIM.md)
python scripts/deploy/sim2sim.py --cmd g2,g3,report \
  --clips combo_c4_full_vc_b15f20 --tag combo --ckpt e13i_0291000 --workers 16

# 3. [Omni-Walk V1] Export + 1 kHz velocity gate helper
bash scripts/train/gate_omni_walk_v1.sh logs/omni_walk_v1_2gpu/ckpt_latest.pt omni_walk_v1

# 4. [Omni-Walk V1 / Free-Walk V2] Manual velocity / roughness / split-mu Sim2Sim (+ optional mp4)
python scripts/deploy/sim2sim.py --cmd vel --ckpt <deploy_name> --tag vel_eval \
  --imu-model --waist-coupling --waist-roll-range 0.72 --waist-roll-damping 1.8 \
  --roughness uniform_8mm --friction-patches split_025_120 \
  --workers 16 --record-dir deploy_artifacts/reports/videos

# 5. [Footstep-Walk + Planner] Pure-CPU closed-loop & ONNX parity tests (zero GPU; sim2sim.py CLI pending)
uv run pytest tests/test_local_planner.py tests/test_stance_estimator.py tests/test_footstep_deploy_e2e.py -q
```

### Real-robot deployment (Sim2Real)

Run the C++ bridge runner (`g1_runner_bridge.py`) on the local console of G1's onboard **PC2 (Orin NX, aarch64)** or an Ethernet-attached `192.168.123.x` Ubuntu PC (see [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md)):

```bash
# 1. Build & self-test C++ DDS bridge (optional --foot-imu-port <PORT> for 1 kHz dorsal-foot IMU UDP)
bash scripts/deploy/bridge/build.sh /path/to/unitree_sdk2
python scripts/deploy/bridge/test_bridge.py                                 # domain 2 / lo
CKPT=<deploy_name> bash scripts/deploy/bridge/run_sim_e2e_bridge.sh auto    # domain 1 / lo DDS sim E2E

# 2. Read-only check before every robot session (confirm 0 foreign rt/lowcmd publishers & verify mode_machine)
python scripts/deploy/bridge/ro_bridge_check.py --iface <nic> --secs 10     # typically eth0 on PC2

# 3. Staged rollout: air -> feet -> slack -> ground
# Clip Mimic:
python scripts/deploy/bridge/g1_runner_bridge.py --iface <nic> --domain 0 --stage air \
  --artifacts deploy_artifacts/<deploy_name> --clip deploy_artifacts/clips/<clip>.npz --log-dir deploy_logs/real

# Omni-Walk V1 joystick mode (Free-Walk V2 & Footstep-Walk runner integration pending):
python scripts/deploy/bridge/g1_runner_bridge.py --iface <nic> --domain 0 --stage air --mode vel \
  --artifacts deploy_artifacts/<omni_deploy_name> \
  --vel-table deploy_artifacts/<omni_deploy_name>/loco_v1_deploy_table.npz --log-dir deploy_logs/real
```

**Remote state machine**: `L2+up` (`PASSIVE → INTERP → HOLD`, hoist carrying; press twice in `STANDBY_*` to exit) → `R1+A` (`HOLD → STANDBY_PRE`) → `R1+X` (`STANDBY_PRE → POLICY`, gated by 3 s stability & thermal forecast) | `R1+Y` (`--mode vel` only, ramp velocity to zero) | **`L2+B` (any state → `DAMP` `kp=0, kd=3`, restart required to leave)**.

### Pretrained models and documentation

- Upstream `clip`-mode checkpoints (`e11c_0220000`, `e13i_0291000`, `e24_0355000`) are hosted on [upstream GitHub Releases](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases) (subject to BONES-SEED data terms; usage in [docs/SUPERMIMIC_README_EN.md](docs/SUPERMIMIC_README_EN.md#pretrained-models)).

| Document | Topic |
|---|---|
| [docs/LOCOMOTION.md](docs/LOCOMOTION.md) | **[New, ZH]** Omni-Walk V1 & Free-Walk V2 (AMP) architecture, curriculum, rewards, and Sim2Sim summary |
| [docs/FOOTSTEP_PLANNER.md](docs/FOOTSTEP_PLANNER.md) | **[New, ZH]** 17-D `g_step` contract, A* / DCM-DCBF-QP planner, `StanceStateEstimator`, and foot-IMU UDP wire format |
| [docs/METHOD.md](docs/METHOD.md) | Base SuperMimic implementation, paper differences, and BONES-SEED filtering |
| [docs/SIM2SIM.md](docs/SIM2SIM.md) | Bundle export, Sim2Sim gates, perturbation grids, and pass criteria |
| [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) | G1 real-robot manual: setup, safety checks, state machine, thermal guards, troubleshooting |
| [docs/CUSTOM_MOTIONS.md](docs/CUSTOM_MOTIONS.md) | Custom dance motions: prep, training, and deployment |
| [docs/VIDEO_TO_MOTION.md](docs/VIDEO_TO_MOTION.md) | Monocular video-to-motion extraction (non-commercial license notes) |
| [docs/REAL_ROBOT_LEAN35KFS.md](docs/REAL_ROBOT_LEAN35KFS.md) | Upstream `v1.1` spin-and-landing dance (`e24_0355000`) notes |
| [docs/SUPERMIMIC_README_EN.md](docs/SUPERMIMIC_README_EN.md) | **[Archived]** Original upstream English README (ZH: [docs/SUPERMIMIC_README.md](docs/SUPERMIMIC_README.md)) |
| [docs/REFERENCES.md](docs/REFERENCES.md) | Complete BibTeX entries |
| [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md) | Third-party software, robot asset, and dataset notices |

---

## 4. Project Structure

`[New]` indicates additions in this repository; `[Extended]` marks upstream modules extended for locomotion/footstep planning.

```text
Supermimic_nav/                            # Repo root (may be named SuperMimic-Repro-Sim2Real/ locally)
├── README.md / README_EN.md               # Chinese / English main READMEs
├── LICENSE                                # MIT License (Yuxi Liu, Hongyu Ding, antiloafer)
├── LICENSES/                              # Third-party notices & unitree_sdk2 BSD-3-Clause
├── pyproject.toml / uv.lock               # uv dependencies & `sm-train` entry point
├── docs/
│   ├── LOCOMOTION.md                      # [New] V1 / V2 locomotion design doc
│   ├── FOOTSTEP_PLANNER.md                # [New] Discrete footstep planner & foot-IMU protocol
│   ├── SUPERMIMIC_README.md / _EN.md      # [Archived] Original upstream READMEs
│   ├── METHOD.md / SIM2SIM.md / DEPLOY_G1.md / CUSTOM_MOTIONS.md / VIDEO_TO_MOTION.md
│   ├── REAL_ROBOT_LEAN35KFS.md / REFERENCES.md
│   └── assets/                            # Upstream real-robot demo GIFs
├── src/supermimic/
│   ├── config.py                          # [Extended] TrainConfig (clip / omni_walk / free_walk / footstep_walk)
│   ├── data/                              # motion_convert, omni_mirror [New], vel_command_filter [New], vel_synthesizer [New], recorder & replay_buffer [Extended]
│   ├── envs/                              # tracking_env_cfg [Extended], footstep_sampler [New], rough_tribology [New], mdp/{vel_commands,free_vel_commands} [New], rewards [Extended]
│   ├── kinematics/                        # g1_fk.py (PyTorch FK) / rotations.py
│   ├── world_model/                       # 133-D & 170-D dynamics, state_spec, wm_trainer, heads [Extended]
│   ├── policy/                            # nets.py [Extended] (Hybrid/FreeWalk/FootstepWalk), amp.py [New] (36-D lower-body AMP)
│   ├── imagination/ / training/ / eval/   # [Extended] BPTT rollout, curricula, warm-start, benchmark
│   ├── planner/                           # [New] Pure-NumPy/SciPy onboard local footstep planner (zero torch)
│   │   ├── types.py                       # 17-D g_step codec, frame transforms, mid-swing lock
│   │   ├── spatiotemporal_astar.py        # 10–20 Hz Anytime spatiotemporal A*
│   │   ├── dcm_dcbf_qp.py                 # 4-step DCM-Footstep QP + DCBF + Capture-Stop fallback
│   │   └── terminal_stance.py             # Manipulation dual-foot stance & FAST-LIO2/D435i HybridGoalAnchor
│   ├── deploy/                            # core.py [Extended], stance_estimator.py [New], export.py [Extended], imu_model / waist_*
│   └── scripts/train.py                   # `sm-train` CLI
├── scripts/
│   ├── data/                              # csv_to_npz_batch, filter_bones_seed, build_library, prepare_omni_loco_v1 [New], prepare_amp_loco [New]
│   ├── train/                             # train_omni_walk_v1, gate_omni_walk_v1, train_free_walk_v2, train_footstep_walk [New], *_lean35kfs*
│   ├── deploy/                            # sim2sim.py [Extended], sim_g1_mujoco, realstate_gate, g1_runner, bridge/ [Extended]
│   └── eval_*.py / diag_drift.py / play.py / render_*.py / bench_*.py / pull_and_eval.sh / tb_tail.py
├── motions/                               # Upstream retargeted custom dance CSVs
├── tools/video2motion/                    # Monocular video -> G1 glue scripts (external GVHMR/GMR)
└── tests/                                 # pytest unit & integration tests

# Git-ignored runtime directories (not distributed):
#   data/  logs/  deploy_artifacts/  deploy_logs/
```

---

## 5. Roadmap

- [x] **Base reproduction**: 2-GPU LAFAN1 training and `SuperMimic-Repro-Sim2Real` (`v1.1`) verification
- [x] **Omni-Walk V1**: 170-D world model, `HybridPolicy`, motion synthesizer, rough-flat tribology DR, 144-trial Sim2Sim (100% survival on flat & rough/split-mu), and `g1_runner_bridge --mode vel`
- [x] **Free-Walk V2**: Raw 3D velocity commands, 36-D lower-body AMP, dual-impulse push curriculum, ONNX IR 9 export, and `sim2sim.py --cmd vel`
- [x] **Discrete footstep core**: 17-D `g_step` sampler, pure-NumPy/SciPy `supermimic.planner`, dual-mode `StanceStateEstimator`, `FootstepGoalSource`, `g1_bridge --foot-imu-port`, and CPU E2E tests
- [ ] **Free-Walk V2 full gate & runner**: Complete 16-trial DR + rough/split-mu + real-G1 hardware Sim2Sim suite and wire `FreeVelGoalSource` into `g1_runner_bridge.py`
- [ ] **Footstep-Walk training & Sim2Sim**: Finish 60k-iteration training and add a `footstep` gate command in `sim2sim.py`
- [ ] **Footstep-Walk real-robot loop**: Integrate `FootstepGoalSource` + `HierarchicalFootstepPlanner` into `g1_runner_bridge.py` and test Mode A (sensorless) & Mode B (1 kHz dorsal-foot IMU UDP)
- [ ] **Perception-to-manipulation handoff**: Connect `FAST-LIO2` odometry and D435i visual anchoring on the real G1

---

## 6. Troubleshooting

| Issue | Resolution |
|---|---|
| Multi-GPU NVML user-space/kernel mismatch (no reboot) | `scripts/train/train_footstep_walk.sh` auto-recovers in two tiers: checks `/usr/local/lib/nvidia-smi-compat/<kernel_ver>/libnvidia-ml.so.1` first (keeps NCCL + `expandable_segments:True`), then falls back to `expandable_segments:False` + `SM_DIST_BACKEND=gloo` (`GLOO_SOCKET_IFNAME=lo`). Set these manually for other scripts if needed. |
| `sim2sim.py` cannot find `scene_29dof.xml` | Searches `$G1_DEPLOY_HOME/unitree_mujoco/...` then `deploy_artifacts/unitree_mujoco/...`; override explicitly with `export G1_UNITREE_XML=/path/to/scene_29dof.xml`. |
| Offline ONNX export lacks `onnxruntime` | Run via `uv run --with onnxruntime`, set `SM_ORT_OVERLAY=<dir>`, or pass `--allow-reference-fallback` to `supermimic.deploy.export --cmd onnx`. |
| Older `onnxruntime` on PC2 rejects ONNX IR version | `omni_walk`, `free_walk`, `footstep_walk`, and upstream `v1.1` export **ONNX IR 9** by default. For upstream `v1.0` releases (`e13i_0291000`), copy `policy_ir9.onnx` over `policy.onnx`. |
| `ro_bridge_check.py` reports non-zero foreign `rt/lowcmd` | Unitree's built-in controller is still active; switch G1 into Debug mode per [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md). |
| Runner rejects `mode_machine` | `5` = unlocked 3-DoF waist (default); `6` = waist-locked (`g1_29dof_lock_waist_rev_1_0`), which requires `--lock-waist`. |
| Headless rendering / replay | `scripts/play.py` falls back to `viser` (`http://localhost:8080`); set `MUJOCO_GL=egl` when rendering `.mp4` videos. |

---

## 7. Upstream Citation, License, and Disclaimers

### Lineage

| Layer | Project / Paper | Author(s) | License | What it provides |
|---|---|---|---|---|
| **Method paper** | [SuperMimic (arXiv:2610.28480)](https://arxiv.org/abs/2610.28480) | Qiayuan Liao et al. (CoRL 2026) | Paper © authors | Differentiable world model + BPTT method (**no official code**) |
| **1st-tier upstream** | [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced) | Yuxi Liu | MIT | World model, BPTT actor-critic, reset sampler, training loop & benchmark on `mjlab` |
| **Direct fork base** | [NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real) (`v1.1`, `f8f60d7`) | Hongyu Ding (NJU R&L Group Embodied Lab) | MIT | BONES-SEED pipeline, custom dances, `tools/video2motion/`, `DeployCore`, `sim2sim.py`, C++ `g1_bridge`, G1 runner |
| **This repository** | [antiloafer/Supermimic_nav](https://github.com/antiloafer/Supermimic_nav) | antiloafer | MIT | `omni_walk` V1, `free_walk` V2 (AMP), `footstep_walk`, `planner`, `stance_estimator`, `g1_bridge` foot-IMU slot |

### BibTeX

Please cite the original paper first, along with the first-tier upstream reproduction and direct base repository (all other entries are in [docs/REFERENCES.md](docs/REFERENCES.md)):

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

### License and Third-Party Notices

- **MIT License**: see [LICENSE](LICENSE), preserving `Copyright (c) 2026 Yuxi Liu` and `Copyright (c) 2026 Hongyu Ding` alongside `Copyright (c) 2026 antiloafer`.
- **Included snippets**: `Crc32Core` in `scripts/deploy/bridge/g1_bridge.cpp` (`unitree_sdk2`, BSD-3-Clause; [LICENSES/unitree_sdk2-BSD-3-Clause.txt](LICENSES/unitree_sdk2-BSD-3-Clause.txt)); `SONIC_KEYWORDS` in `scripts/data/filter_bones_seed.py` (`NVlabs/GR00T-WholeBodyControl`, Apache-2.0).
- **External dependencies & datasets** (not redistributed; full table in [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md)):
  - `mjlab`, `MuJoCo`, `MuJoCo Warp`, `warp-lang` (Apache-2.0; scenes exported by `export --cmd mjcf` remain under upstream/Unitree terms);
  - `PyTorch`, `unitree_sdk2`, `unitree_sdk2_python`, `unitree_mujoco` (BSD-3-Clause); `Eclipse Cyclone DDS` (EPL-2.0 OR EDL-1.0); `ONNX Runtime`, `GMR` (MIT);
  - **LAFAN1** (**CC BY-NC-ND 4.0**, non-commercial, no derivatives); **BONES-SEED** (gated Hugging Face terms, also apply to checkpoints trained on it); **GVHMR / SMPL-X** (**non-commercial research only**; YOLOv8 weights AGPL-3.0).

### Disclaimers and Acknowledgements

- Unofficial derivative work, not affiliated with or endorsed by the SuperMimic paper authors, NJU R&L Group Embodied Lab, CuboiLeo, or Unitree Robotics. `"Unitree"` and `"G1"` are trademarks of Unitree Robotics. Provided **"AS IS"** without warranty of any kind.
- Thanks to [SuperMimic](https://arxiv.org/abs/2610.28480), [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced), [NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real), [mjlab](https://github.com/mujocolab/mjlab), [BeyondMimic](https://arxiv.org/abs/2508.08241), [MuJoCo](https://github.com/google-deepmind/mujoco) / [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) / [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), [GVHMR](https://github.com/zju3dv/GVHMR) / [GMR](https://github.com/YanjieZe/GMR) / [SMPL-X](https://smpl-x.is.tue.mpg.de/), [LAFAN1](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset), and [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed).
