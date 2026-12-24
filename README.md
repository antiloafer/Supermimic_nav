# SuperMimic-Nav (`footstep-main`)

中文 | [English](README_EN.md)

基于 [SuperMimic](https://arxiv.org/abs/2610.28480) 可微世界模型基座二次开发的 **Unitree G1（29-DoF）人形机器人离散落脚点步态控制与纯视觉路径规划框架（Footstep Walker + Footstep Planner）**。

> **安全警告**：本仓库的真机部署代码会直接向 Unitree G1 关节电机发送底层控制指令（`rt/lowcmd`）。模型、参数、网络或操作失误均可能导致机器人摔倒、硬件损坏或人身伤害。**任何上机测试都必须在吊架/保护绳防护下进行，并由专人手持遥控器随时准备按下 `L2+B` 触发阻尼软急停。** 上机前请完整阅读 [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md)。本项目按 MIT 协议"原样"提供，使用风险自负。

> **分支与历史归档说明**：当前 `footstep-main` 分支聚焦 **Footstep Walker + Footstep Planner** 主线（同时保留最小 **Clip Mimic** 基线与 `e11c_0220000` 世界模型热启动路径）。历史并行支线（Omni-Walk V1、Free-Walk V2、舞蹈定制与 `tools/video2motion`、旧 K=4 采样器训练栈）已完整归档于 `main` 分支及标签 `archive/full-history-20261217`。

## 目录

- [1. 项目简介](#1-项目简介)
- [2. 核心架构与支持模式](#2-核心架构与支持模式)
- [3. 全流程（Training → Export → Sim2Sim → Sim2Real）](#3-全流程training--export--sim2sim--sim2real)
- [4. 项目结构](#4-项目结构)
- [5. 常见问题](#5-常见问题)
- [6. 基座引用、许可证与声明](#6-基座引用许可证与声明)

---

## 1. 项目简介

本项目在 `mjlab` / `MuJoCo Warp` 平台上利用可微世界模型与想象 rollout BPTT，面向 Unitree G1 29-DoF 人形机器人构建端到端离散步态导航控制栈：

1. **Footstep Walker（17-D `g_step` 底层步态策略）**：无任何连续机体速度变量，以重力调平支撑脚系 `F_stance` 下的两步落脚点目标 `g_step (17-D)` 与 15 帧本体历史（`1395-D`）驱动 29-DoF 全身控制，导出为 **ONNX IR 9**（零 `torch` / `mjlab` 依赖）。
2. **Footstep Planner（Ego-Vision 主部署规划器 + 解析/混合对照基线）**：
   - **主路径（`--ego-planner thin`）**：纯 NumPy 无分层单轨纯神经规划器 `EgoPathFootstepPlanner` + `EgoFootstepSamplerNet`（`K=6`、`~297.8k` 部署参数 / `363,870` 总参数（含训练专属 `blind_occ`）、`12-ch` BEV + 外置 10 Hz `ExternalDynamicCPATracker` 与连续时间 CPA 护栏、触地懒拉取纯物理 `DualESDF` `5 cm` 静/动态余量、纯神经末两步落脚点对齐、冻结 `LandabilityHead` 选模与 LIPM 捕获兜底），零 `torch` / `mjlab` / `mujoco` / `scipy` 依赖，当前默认锁定 `v7_vel12_p2_antihes`（`EGO_WEIGHT_SCHEMA = 5`），详见 [docs/EGO_VISION_PATH_PLANNER_DESIGN.md](docs/EGO_VISION_PATH_PLANNER_DESIGN.md)。
   - **离线示范与 A/B 对照基线**：保留纯解析 Anytime 时空 A* / DCM-DCBF-QP / 末端站姿（`spatiotemporal_astar.py`、`dcm_dcbf_qp.py`、`terminal_stance.py`）与 `HybridFootstepPlanner`（`--ego-planner legacy` / `--footstep-planner astar|hybrid`），支撑 `collect` 阶段离线 A* 示范采集与定量对照评测，详见 [docs/FOOTSTEP_PLANNER.md](docs/FOOTSTEP_PLANNER.md)。
3. **机载状态估计与可视化工具链**：
   - 双模支撑脚估计器 `StanceStateEstimator`（Mode A：500 Hz 广义动量 GRF 无外设回退；Mode B：可选 1 kHz 双足背 6 轴 IMU ZUPT / 地面倾角调平 / 支撑脚偏航打滑积分）+ C++ `g1_bridge` v2 64 槽无锁环形缓冲；
   - Studio 高保真可视化与纯 NumPy 世界模型导出的全息想象预览（`footstep_vis.py`、`footstep_wm_np.py`、`export_world_model.py`、`render_footstep_studio.py`、`render_imagination.py`）。

---

## 2. 核心架构与支持模式

| 模式 | 开关 / 启动脚本 | ONNX 输入 → 输出（50 Hz） | 核心设计 | 详细文档 | 当前状态 |
|---|---|---|---|---|---|
| **Footstep-Walk + Ego-Vision Planner**（`v3.1 → v7` 主线） | `--footstep-walk`<br>`train_footstep_walk.sh`<br>`train_ego_footstep_teacher.sh` | Walker: `obs [1, 1395]` + `goal [1, 17]` → `[1, 29]` (IR 9)<br>Planner: 纯 NumPy `.npz` (`EGO_WEIGHT_SCHEMA = 5`, `12-ch`) | 170-D 可微世界模型 + 17-D `g_step` + 冻结 `LandabilityHead` + `EgoPathFootstepPlanner` (`K=6`, CPA 护栏默认开启) + 双模 `StanceStateEstimator` | [Ego-Vision v3.1→v7](docs/EGO_VISION_PATH_PLANNER_DESIGN.md)<br>[Footstep 基线](docs/FOOTSTEP_PLANNER.md) | 训练 / 导出 / 1 kHz Sim2Sim（`path_suite` / `ego_suite` / Studio 渲染）已打通；真机 `g1_runner_bridge --mode footstep` 待独立接入（见 [触地感知 TODO](docs/SIM2REAL_TOUCHDOWN_TODO.md)） |
| **Clip Mimic**（最小基座） | 默认 `sm-train` | `obs [1, 930]` (10 帧)<br>`goal [1, 680]` → `[1, 29]` | 133-D 世界模型 + 10 帧参考动作跟踪；作为 `133 -> 170` WM 热启动源与真机 `--mode clip` 基线 | [docs/METHOD.md](docs/METHOD.md)<br>[docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) | 训练 / 导出 / Sim2Sim / 真机 `--mode clip` 完整保留 |

> 单步本体观测固定为 **93-D**：`joint_pos (29) + joint_vel (29) + base_ang_vel (3) + projected_gravity (3) + actions (29)`。

---

## 3. 全流程（Training → Export → Sim2Sim → Sim2Real）

```text
[1] 底层 Footstep Walker 训练（mjlab / MuJoCo Warp, GPU）
    e11c_0220000 (133-D WM) --(133->170 手术热启动)--> train_footstep_walk.sh (8-class gait bout + 可选 ENABLE_PUSH / AMP)
      └──► logs/<run>/ckpt_XXXXXXX.pt
      └──► supermimic.deploy.export (config / onnx IR 9) + scripts/deploy/export_world_model.py (world_model.npz)

[2] 冻结 LandabilityHead 与 Ego-Vision 规划器训练（GPU, 零 mjlab 依赖）
    scripts/train/train_landability.py pipeline ──► landability_np.npz
    scripts/train/train_ego_footstep_teacher.sh (Stage 1/3 collect -> Stage 2/3 bc -> Stage 3/3 rl)
      └──► teacher.npz (EGO_WEIGHT_SCHEMA = 5, 12-ch BEV + 2-ch 确认动态速度场)

[3] 1 kHz CPU MuJoCo Sim2Sim 与 Studio 可视化（零 torch / mjlab 依赖）
    scripts/deploy/sim2sim.py --cmd footstep (--footstep-path-suite | --footstep-ego-suite | --ego-planner thin|legacy)
    scripts/deploy/eval_ego_footstep.sh  /  scripts/render_footstep_studio.py  /  scripts/render_imagination.py

[4] C++ DDS 桥接与 G1 真机部署（PC2 Orin NX / Ubuntu 部署机）
    scripts/deploy/bridge/build.sh (g1_bridge v2, 500 Hz lowcmd, 可选 --foot-imu-port 1 kHz 足背 IMU 64 槽环缓冲)
    scripts/deploy/bridge/g1_runner_bridge.py (--mode clip 当前可用；--mode footstep 独立接入中)
```

### 环境准备

- **训练环境（GPU 服务器）**：Linux + NVIDIA GPU（驱动 **≥ 580**，CUDA 13.0 wheel 源 `pytorch-cu130`）、Python `3.12` + [uv](https://docs.astral.sh/uv/)。
  ```bash
  git clone https://github.com/antiloafer/Supermimic_nav.git
  cd Supermimic_nav
  git checkout footstep-main
  uv sync --group dev
  ```
- **部署 / Sim2Sim 环境（无 `torch` / `mjlab` 依赖）**：Python 3.8+（x86 推荐 3.10，PC2 默认 3.8）、`numpy`、`onnxruntime`（运行旧 A*/QP 基线时需 `scipy`）、`unitree_sdk2py` + CycloneDDS（0.10.5）、C++ [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2)；Sim2Sim 另需 `mujoco` 与 [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)。按 [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) 配置 `$G1_DEPLOY_HOME/env.sh`：
  ```bash
  export G1_DEPLOY_HOME=${G1_DEPLOY_HOME:-~/workspace/g1_deploy}
  source "$G1_DEPLOY_HOME/env.sh"
  # export G1_UNITREE_XML=/path/to/unitree_mujoco/unitree_robots/g1/scene_29dof.xml
  ```

### 数据准备（可选）

数据集**不随仓库分发**，仅在训练 Clip Mimic 基线或显式开启可选下肢 AMP 时需要：

```bash
# 1. 下载并转换 LAFAN1（30 fps CSV -> 50 Hz mjlab npz）
uv run hf download lvhaidong/LAFAN1_Retargeting_Dataset --repo-type dataset --local-dir data/raw/lafan1
uv run python scripts/data/csv_to_npz_batch.py \
  --input-dir data/raw/lafan1/g1 --output-dir data/npz/lafan1 --input-fps 30 --workers 16

# 2. （可选）构建 Footstep-Walk 下肢 AMP 专家库（默认关闭，仅设置 AMP_LIBRARY 时需要）
uv run python scripts/data/prepare_amp_loco.py \
  --lafan-npz-dir data/npz/lafan1 --out data/library/amp_loco_v2.pt
```

### 策略与规划器训练

```bash
# A. 底层 Footstep Walker（默认仅 WM 热启动自 e11c_0220000，8-class gait bout，60k 迭代）
RUN_NAME=footstep_walk_v3_2gpu bash scripts/train/train_footstep_walk.sh
# 可选环境变量：
#   ENABLE_PUSH=1                                                        # 开启抗推课程
#   AMP_LIBRARY=data/library/amp_loco_v2.pt                              # 可选开启下肢 AMP
#   WARMSTART_WM_CKPT=deploy_artifacts/e13i_0291000/ckpt_e13i_0291000.pt # 指定热启动 WM 基座
#   RESUME_CKPT=logs/<run>/ckpt_latest.pt                                # 断点续训

# B. 训练冻结 LandabilityHead（基于 Walker checkpoint；pipeline 串联 collect -> train -> export）
uv run python scripts/train/train_landability.py pipeline \
  --policy-ckpt logs/<run>/ckpt_latest.pt --out-dir logs/landability

# C. 训练 Ego-Vision 规划器（3 阶段：collect -> bc -> rl）
#    注：脚本当前默认 OUT_DIR=logs/ego_teacher_v6_multiframe、RL_CPA_MIDSTEP_TRIGGER=0、RL_VEL_DROP_PROB=0.18
#    v7_vel12_p2_antihes 完整复现参数见 docs/EGO_VISION_PATH_PLANNER_DESIGN.md §10.2
bash scripts/train/train_ego_footstep_teacher.sh

# D. （可选）Clip Mimic 最小基线训练
uv run torchrun --nproc_per_node=2 -m supermimic.scripts.train \
  --run-name lafan1_paper_2gpu --data.npz-dir data/npz/lafan1 \
  --env.num-envs 4096 --policy-trainer.batch-size 2048
```

> 稳定性诊断与验证：`bash scripts/train/validate_footstep_stability.sh` 支持双卡阶段门控验证（`--schedule.stop-at-iteration`），首次异常现场保存至 `logs/<run>/diagnostics/`。

### 导出、Sim2Sim 门控与 Studio 可视化

```bash
# 1. 导出 Walker 部署包（ONNX IR 9 + deploy_config.json）与纯 NumPy 世界模型（供全息想象渲染）
EXP="env -u PYTHONPATH uv run --with onnxruntime python -m supermimic.deploy.export"
$EXP --cmd freeze --ckpts logs/<run>/ckpt_XXXXXXX.pt
$EXP --cmd config --ckpts logs/<run>/ckpt_XXXXXXX.pt
$EXP --cmd onnx   --ckpts logs/<run>/ckpt_XXXXXXX.pt   # 离线无 onnxruntime 时加 --allow-reference-fallback
uv run python scripts/deploy/export_world_model.py \
  --ckpt logs/<run>/ckpt_XXXXXXX.pt --out deploy_artifacts/<deploy_name>/world_model.npz

# 2. 1 kHz torque-PD Sim2Sim：基础步态 / SE(2) 路径套件 / 30x30 m 随机密林 Ego-Vision 基准
python scripts/deploy/sim2sim.py --cmd footstep --ckpt <deploy_name> --tag fs_eval \
  --footstep-feedback estimator --workers 4 --record-dir deploy_artifacts/reports/videos

python scripts/deploy/sim2sim.py --cmd footstep --ckpt <deploy_name> --tag ego_forest \
  --footstep-planner hybrid --footstep-ego-suite --ego-teacher-npz <teacher.npz> --ego-planner thin \
  --workers 4 --record-dir deploy_artifacts/reports/videos

# 快捷验收封装脚本（默认加载 logs/ego_teacher_v7_vel12_p2_antihes/teacher.npz + footstep_walk_gen2_stable_60k）：
bash scripts/deploy/eval_ego_footstep.sh

# 3. 离线高速重渲染 Studio 视觉效果 / 世界模型想象 rollout
MUJOCO_GL=egl uv run --with imageio --with imageio-ffmpeg python scripts/render_footstep_studio.py --help
MUJOCO_GL=egl uv run --with imageio --with imageio-ffmpeg python scripts/render_imagination.py \
  --ckpt logs/<run>/ckpt_latest.pt --mode compare --reanchor-steps 36 --seconds 8 --tag fs_h36

# 4. Clip Mimic 最小基线评测与 G2/G3 门控
uv run python scripts/eval_benchmark.py --ckpt logs/lafan1_paper_2gpu/ckpt_latest.pt --npz-dir data/npz/lafan1
python scripts/deploy/sim2sim.py --cmd g2,g3,report --ckpt <clip_deploy_name> --workers 8
```

### 回归测试

```bash
# 纯 CPU 核心规划器 / 估计器 / 闭环部署隔离测试（零 GPU）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest \
  tests/test_ego_path_planner.py \
  tests/test_ego_planner_stability.py \
  tests/test_local_planner.py \
  tests/test_stance_estimator.py \
  tests/test_footstep_deploy_e2e.py \
  tests/test_footstep_kinematics_and_sampler_np.py \
  tests/test_nav_path_utils.py -q

# 全套测试（含 GPU 训练/渲染测试，建议设置 MUJOCO_GL=egl）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl uv run pytest tests -q
```

### C++ DDS 桥接与真机部署（Sim2Real）

完整操作、安全门控、状态机与温控说明见 [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md)：

```bash
# 1. 编译并自测 C++ DDS 桥接（含 v2 64 槽足背 IMU 环形缓冲，可选 --foot-imu-port <PORT>）
bash scripts/deploy/bridge/build.sh /path/to/unitree_sdk2
python scripts/deploy/bridge/test_bridge.py                                 # domain 2 / lo
CKPT=<deploy_name> bash scripts/deploy/bridge/run_sim_e2e_bridge.sh auto    # domain 1 / lo 仿真 E2E

# 2. 上机前只读检查（确认其他 rt/lowcmd 发布者为 0，核对 mode_machine）
python scripts/deploy/bridge/ro_bridge_check.py --iface <nic> --secs 10

# 3. 分阶段上机（air -> feet -> slack -> ground；当前提供 --mode clip，--mode footstep 后续独立接入）
python scripts/deploy/bridge/g1_runner_bridge.py --iface <nic> --domain 0 --stage air \
  --artifacts deploy_artifacts/<deploy_name> --clip deploy_artifacts/clips/<clip>.npz --log-dir deploy_logs/real
```

### 文档索引

| 文档 | 说明 |
|---|---|
| [docs/EGO_VISION_PATH_PLANNER_DESIGN.md](docs/EGO_VISION_PATH_PLANNER_DESIGN.md) | **主规划器设计**：Ego-Vision 无分层纯神经路径规划器（v3.1 设计脉络 → v7 `schema=5` `12-ch` + Option B CPA 主线）、纯神经终态双脚对齐与 5 cm `DualESDF` 净空 |
| [docs/FOOTSTEP_PLANNER.md](docs/FOOTSTEP_PLANNER.md) | 17-D `g_step` 契约、A* / DCM-DCBF-QP 对照基线、`StanceStateEstimator` 与足背 IMU v2 环形缓冲协议 |
| [docs/SIM2REAL_TOUCHDOWN_TODO.md](docs/SIM2REAL_TOUCHDOWN_TODO.md) | 真机 `--mode footstep` 接入前触地感知增强待办（250/500 Hz 腿部状态环、摩擦扣除、早触地窗口） |
| [docs/METHOD.md](docs/METHOD.md) | SuperMimic 可微世界模型与 BPTT 基座实现细节 |
| [docs/SIM2SIM.md](docs/SIM2SIM.md) | 部署包导出、Sim2Sim 门控与真实 G1 硬件模型选项 |
| [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) | G1 真机操作手册：C++ 桥接、安全检查、状态机、温控与排障 |
| [docs/REFERENCES.md](docs/REFERENCES.md) | 全部引用文献 BibTeX |
| [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md) | 第三方软件、资产与数据集许可明细 |

---

## 4. 项目结构

```text
Supermimic_nav/
├── README.md / README_EN.md               # 中 / 英文主说明文档
├── LICENSE                                # MIT 许可证
├── LICENSES/                              # 第三方声明与 unitree_sdk2 BSD-3-Clause 全文
├── pyproject.toml / uv.lock               # uv 依赖与 `sm-train` 入口
├── docs/
│   ├── EGO_VISION_PATH_PLANNER_DESIGN.md  # Ego-Vision 主规划器设计（v3.1 → v7 schema=5）
│   ├── FOOTSTEP_PLANNER.md                # 17-D g_step、A*/QP 基线与足背 IMU v2 协议
│   ├── SIM2REAL_TOUCHDOWN_TODO.md         # 真机触地感知（Mode A/B）增强待办
│   ├── METHOD.md / SIM2SIM.md / DEPLOY_G1.md / REFERENCES.md
├── src/supermimic/
│   ├── config.py                          # TrainConfig（footstep_walk + clip mimic）
│   ├── _legacy_qp.py                      # 历史解析 QP 的 SciPy SLSQP 惰性回退
│   ├── data/                              # motion_convert / omni_mirror（prepare_amp_loco 复用） / recorder / replay_buffer / step_outcome_buffer / landability_collect_mix
│   ├── envs/
│   │   ├── tracking_env_cfg.py            # mjlab 环境配置
│   │   ├── footstep_sampler.py            # 8-class gait bout 采样器与 17-D g_step 投影
│   │   ├── ego_clutter_generator.py       # 静/动障碍物随机森林与 SE(2) 场景采样
│   │   ├── ego_grid_torch.py              # PyTorch 版局部 12-ch BEV 网格与 DualESDF
│   │   ├── ego_training_sensors.py        # 训练期头部 D435i / Mid-360 退化传感器仿真
│   │   ├── rough_tribology.py             # 微粗糙平地与 condim=6 空间摩擦场
│   │   ├── actions.py / imu_model.py / lock_waist.py / sim_context.py / state_io.py
│   │   └── mdp/                           # commands / events / motion_library / observations / rewards / terminations
│   ├── kinematics/                        # g1_fk.py / rotations.py / ego_sensor_geometry.py
│   ├── world_model/                       # world_model / dynamics / state_spec / wm_trainer / heads / landability / landability_trainer
│   ├── policy/
│   │   ├── nets.py                        # Policy / FootstepWalkPolicy / Critic / WM 133->170 热启动
│   │   ├── ego_footstep_net.py            # EgoFootstepSamplerNet (K=6, ~297.8k 部署 / 363.9k 总参数)
│   │   ├── footstep_kinematics_torch.py   # 零 mjlab 依赖的 PyTorch 步态运动学原语
│   │   └── amp.py                         # 可选 36-D 下肢 AMP 判别器
│   ├── imagination/                       # rollout / compiled / objective / policy_trainer / footstep_wm_backend
│   ├── training/                          # loop / schedule / stability / deploy_export / distributed / ego_imitation / ego_physical_rollout / ego_ppo
│   ├── eval/benchmark.py                  # Clip Mimic 评测与 checkpoint 加载
│   ├── planner/                           # 纯 NumPy 机载步态规划器（零 torch / mjlab / mujoco / scipy）
│   │   ├── types.py                       # 单一事实源：G1 几何常量、17-D g_step 编解码与摆动目标锁
│   │   ├── ego_path_planner.py            # 主部署规划器：EgoPathFootstepPlanner (schema=5)
│   │   ├── ego_cpa_guard.py               # 外置 10 Hz 动态追踪与连续时间 CPA 护栏
│   │   ├── ego_occ_flow.py                # 可选多帧占据时序前瞻（enable_occ_flow 默认关闭）
│   │   ├── ego_grid.py / ego_esdf.py / ego_sampler_np.py / path_utils.py
│   │   ├── landability_np.py              # 纯 NumPy LandabilityHead 推理
│   │   ├── hybrid_planner.py / footstep_sampler_np.py / path_label_adapter.py  # legacy 对照基线
│   │   └── spatiotemporal_astar.py / dcm_dcbf_qp.py / terminal_stance.py       # 解析 A*/QP/末端站姿
│   ├── deploy/                            # core / stance_estimator / export / imu_model / waist_coupling / waist_roll
│   └── scripts/train.py                   # `sm-train` 入口
├── scripts/
│   ├── data/                              # csv_to_npz_batch / build_library / prepare_amp_loco
│   ├── train/                             # train_footstep_walk.sh / train_ego_footstep_teacher.{py,sh} / train_landability.py / validate_footstep_stability.sh / gate_footstep_stability.py
│   ├── deploy/                            # sim2sim.py / sim2sim_ref.py / eval_ego_footstep.sh / sim_sensors.py / sim_g1_mujoco.py / g1_common.py / footstep_vis.py / footstep_wm_np.py / export_world_model.py / bridge/
│   └── eval_benchmark.py / eval_push.py / diag_drift.py / play.py / render_video.py / render_imagination.py / render_footstep_studio.py / bench_*.py / tb_tail.py
└── tests/                                 # pytest 单元、集成与零重依赖隔离测试

# 运行期目录（.gitignore 忽略，不随 Git 分发）：
#   data/  logs/  deploy_artifacts/  deploy_logs/  downloads/
```

---

## 5. 常见问题

| 现象 / 场景 | 原因与解决方法 |
|---|---|
| 多卡训练报错 NVML 版本不匹配（驱动更新后未重启） | `scripts/train/train_footstep_walk.sh` 已内置两级免重启恢复：先探测 `/usr/local/lib/nvidia-smi-compat/<kernel_ver>/libnvidia-ml.so.1`（保留 NCCL），否则自动降级为 `expandable_segments:False` + `SM_DIST_BACKEND=gloo`（`GLOO_SOCKET_IFNAME=lo`）。 |
| `sim2sim.py` 找不到 `scene_29dof.xml` | 默认依次查找 `$G1_DEPLOY_HOME/unitree_mujoco/unitree_robots/g1/scene_29dof.xml` 与 `deploy_artifacts/unitree_mujoco/unitree_robots/g1/scene_29dof.xml`；也可直接 `export G1_UNITREE_XML=/path/to/scene_29dof.xml`。 |
| 离线环境导出 ONNX 提示缺少 `onnxruntime` | 使用 `uv run --with onnxruntime ...`，或追加 `--allow-reference-fallback`（改用 `onnx.reference.ReferenceEvaluator` 做对齐校验）。 |
| 无显示器服务器渲染视频报 OpenGL / GLFW 错误 | 设置 `MUJOCO_GL=egl`（用于 `render_video.py`、`render_imagination.py`、`render_footstep_studio.py` 与 `sim2sim.py --record-dir`）；交互式回放 `scripts/play.py` 自动回退 `viser`。 |
| `ro_bridge_check.py` 检测到其他 `rt/lowcmd` 发布者（非 0） | 机器人仍处于宇树内置运控模式（AI mode），runner 会拒绝启动。请先按 [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) 切入 Debug 模式后重试。 |

---

## 6. 基座引用、许可证与声明

### 6.1 上游血缘

| 层级 | 项目 / 论文 | 作者 / 团队 | 许可证 | 本仓库继承内容 |
|---|---|---|---|---|
| **方法论文** | [SuperMimic (arXiv:2610.28480)](https://arxiv.org/abs/2610.28480) | Qiayuan Liao 等（CoRL 2026） | 论文版权归原作者 | 可微世界模型 + 想象 rollout BPTT 方法（**不含论文官方代码**） |
| **一级上游复现** | [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced) | Yuxi Liu | MIT | `mjlab` / MuJoCo Warp 世界模型、BPTT actor-critic、重置采样器、训练循环与 benchmark |
| **直接基座仓库** | [NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real)（`v1.1`, commit `f8f60d7`） | Hongyu Ding（NJU R&L Group Embodied Lab） | MIT | `DeployCore`、`sim2sim.py`、C++ `g1_bridge` 与 G1 真机部署栈 |
| **本仓库（二次开发）** | [antiloafer/Supermimic_nav](https://github.com/antiloafer/Supermimic_nav) | antiloafer | MIT | `footstep_walk`、`EgoPathFootstepPlanner`（v3.1 → v7 `schema=5` + CPA 护栏）、`planner`、`LandabilityHead`、`stance_estimator`、`g1_bridge` v2 足背 IMU 环形缓冲与 Studio 可视化 |

### 6.2 BibTeX 引用

如果本仓库对你的研究或工程有所帮助，请**首先引用原论文**，并同时引用**一级上游复现**与**直接基座仓库**（全部依赖 BibTeX 见 [docs/REFERENCES.md](docs/REFERENCES.md)）：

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

### 6.3 许可证与第三方声明

- **仓库代码许可**：沿用 **MIT 许可证**，见 [LICENSE](LICENSE)（完整保留 `Copyright (c) 2026 Yuxi Liu` 与 `Copyright (c) 2026 Hongyu Ding`，并追加 `Copyright (c) 2026 antiloafer`）。
- **仓库内包含的第三方代码片段**：`scripts/deploy/bridge/g1_bridge.cpp` 中 `Crc32Core` 来自 `unitree_sdk2`（**BSD-3-Clause**，见 [LICENSES/unitree_sdk2-BSD-3-Clause.txt](LICENSES/unitree_sdk2-BSD-3-Clause.txt)）。
- **外部依赖与数据集**（均不随仓库分发，完整清单见 [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md)）：`mjlab` / `MuJoCo` / `MuJoCo Warp`（Apache-2.0）、`PyTorch` / `unitree_sdk2` / `unitree_mujoco`（BSD-3-Clause）、`Eclipse Cyclone DDS`（EPL-2.0 OR EDL-1.0）、`ONNX Runtime`（MIT）、LAFAN1（CC BY-NC-ND 4.0）、BONES-SEED（Hugging Face gated terms）。
- 本项目为非官方二次开发项目，与 SuperMimic 论文作者、NJU R&L Group Embodied Lab、CuboiLeo 及 Unitree Robotics 均无隶属或官方背书关系。`"Unitree"` 与 `"G1"` 为杭州宇树科技有限公司的注册商标。
