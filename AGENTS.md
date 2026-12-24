# AGENTS.md — SuperMimic-Nav (`footstep-main`) 协作开发指南

本文件面向在本仓库工作的 AI Coding Agent 与协作者，明确当前分支策略、主线开发内容、不可违背的架构红线以及常用开发/验证命令。

---

## 1. Git 分支与仓库规范

### 1.1 分支拓扑

| 分支 / 标签 / 远端 | 当前定位 | 操作规则 |
|---|---|---|
| **`footstep-main`**（跟踪 `origin/footstep-main`） | **当前唯一主开发分支** | 所有日常开发、Bug 修复、实验迭代均在本分支（或从本分支切出的短期特性分支）进行。成熟后计划通过 `git archive` 导出为独立新仓库。 |
| **`main`**（`3519401`） | **完整历史冻结归档分支** | 保留拆分前的全量历史支线。**禁止直接向 `main` 提交新开发内容**。 |
| **`archive/full-history-20261217`** | **不可变历史归档标签** | 指向 `main`（`3519401`）。如需查阅已删旧代码，使用 `git show archive/full-history-20261217:<path>` 只读查看，**禁止移动或删除该标签**。 |
| `origin` (`antiloafer/Supermimic_nav`) | 个人工作远端 | **未经用户明确要求，禁止执行 `git push` 或改写远端历史**。 |
| `upstream` (`NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real`) | 上游基座远端 | 仅作只读参考与 MIT 许可溯源，禁止推送。 |

### 1.2 本地未跟踪资产保护

以下目录已被 `.gitignore` 忽略，存放真实数据集、训练权重、导出部署包与日志，**严禁删除、清空或强行纳入 Git**：
- `data/`、`logs/`、`deploy_artifacts/`、`deploy_logs/`、`downloads/`

---

## 2. 项目定位与主线开发内容

本项目基于 [SuperMimic](https://arxiv.org/abs/2610.28480) 可微世界模型与想象 rollout BPTT 基座，面向 **Unitree G1（29-DoF）** 构建端到端 **Footstep Walker + Footstep Planner** 离散步态控制与纯视觉导航框架，打通 `GPU 训练 (mjlab / MuJoCo Warp) → ONNX / 纯 NumPy 导出 → 1 kHz CPU MuJoCo Sim2Sim → C++ DDS 桥接 Sim2Real` 全链路。

### 2.1 当前主线五大模块

1. **底层 Footstep Walker（17-D `g_step` 策略 + 170-D 可微世界模型）**
   - **设计核心**：无任何连续机体速度变量；以重力调平支撑脚系 `F_stance` 下的两步离散落脚点指令 `g_step (17-D)` + 15 帧本体历史（`1395-D`，单帧 `93-D`）驱动 29-DoF 关节目标，导出为 **ONNX IR 9**。
   - **关键代码**：
     - 采样器与环境：`src/supermimic/envs/footstep_sampler.py`（8-class gait bout 采样、闭环队列、`build_sampler_obs_state_torch`）、`src/supermimic/envs/tracking_env_cfg.py`、`src/supermimic/envs/rough_tribology.py`、`src/supermimic/envs/mdp/{rewards,terminations,observations,events}.py`
     - 网络与世界模型：`src/supermimic/policy/nets.py`（`FootstepWalkPolicy`、`Critic`、从 `e11c_0220000` 执行 `133 -> 170` WM Layer-0 手术热启动）、`src/supermimic/policy/amp.py`（可选 36-D 下肢 AMP）、`src/supermimic/world_model/{world_model,dynamics,state_spec,wm_trainer,heads,landability,landability_trainer}.py`
     - 想象与训练循环：`src/supermimic/imagination/{rollout,compiled,objective,policy_trainer,footstep_wm_backend}.py`、`src/supermimic/training/{loop,schedule,stability,deploy_export,distributed}.py`
   - **入口脚本**：`scripts/train/train_footstep_walk.sh`（默认仅 WM 热启动，可选 `ENABLE_PUSH=1`、`AMP_LIBRARY=...`）、`scripts/train/validate_footstep_stability.sh`、`scripts/train/train_landability.py`。

2. **主部署规划器：Ego-Vision（`v3.1 → v7`，`EgoPathFootstepPlanner` + `EgoFootstepSamplerNet` `K=6`）**
   - **权威文档**：[docs/EGO_VISION_PATH_PLANNER_DESIGN.md](docs/EGO_VISION_PATH_PLANNER_DESIGN.md)（修改规划器或训练管线前必读；第 10 节为当前 `schema=5` 主线）。
   - **部署推理侧（纯 NumPy）**：`src/supermimic/planner/{ego_path_planner.py, ego_cpa_guard.py, ego_occ_flow.py, ego_grid.py, ego_esdf.py, ego_sampler_np.py, path_utils.py, landability_np.py, types.py}`（其中 `ego_occ_flow.py` 默认关闭，`enable_occ_flow = False`）。
   - **核心设计**：
     - 无分层纯神经单轨规划器，锁定 `local_ref_path (12, 5)`、`EGO_WEIGHT_SCHEMA = 5`（`12-ch = 10-ch 纯物理多帧 BEV + 2-ch 确认动态速度场`、`EGO_VEL_NORM_MPS = 1.20`、零静态挖洞）、`EgoFootstepSamplerNet`（`K=6, EGO_RAW_DIM=166`，`obs_dim=40` 时部署参数 **`297,822` / `~297.8k`**，总参数 `363,870` 含训练专属 `blind_occ` `66,048`）；
     - 主线默认启用外置 10 Hz `ExternalDynamicCPATracker` + 连续时间 CPA 护栏（`EgoPathPlannerCfg.enable_cpa_guard = True`, `dyn_intrusion_soft_hard_gate = True`），`eval_ego_footstep.sh` 默认加载 `logs/ego_teacher_v7_vel12_p2_antihes/teacher.npz`；
     - 真 `O(1)` `HOLD_STEP` 前置短路（设计目标 `< 0.05 ms`；实测 `s0_t0` 中位 `0.02 ms` / 均值 `0.08 ms`）+ 触地拍懒拉取 `DualESDF`（静态/动态余量统一 `0.05 m`）+ 冻结 `LandabilityHead` 选模 + 解析安全护栏（`esdf_horizon_steps = 4`，`_guard()` 推离前 2 步 `steps[:2]`）+ 极端低可行率 LIPM 捕获保险丝；
     - **纯神经终态双脚落点对齐**：终态目标唯一定义为 `(p_L*, p_R*, ψ*)`（单脚容差 `0.06 m / 6°`），包含最后两步在内 100% 由神经网络输出，**彻底废除解析 `closing_snap` 覆写与中点圆距离阈值**。
   - **训练管线（GPU，3 阶段：`Stage 1/3 collect` → `Stage 2/3 bc` → `Stage 3/3 rl`）**：
     - `src/supermimic/policy/{ego_footstep_net.py, footstep_kinematics_torch.py}`
     - `src/supermimic/envs/{ego_clutter_generator.py, ego_grid_torch.py, ego_training_sensors.py}`、`src/supermimic/kinematics/ego_sensor_geometry.py`
     - `src/supermimic/training/{ego_imitation.py, ego_physical_rollout.py, ego_ppo.py}`
     - 入口：`scripts/train/train_ego_footstep_teacher.{sh,py}`（注意当前脚本默认 `OUT_DIR=logs/ego_teacher_v6_multiframe`、`RL_CPA_MIDSTEP_TRIGGER=0`、`RL_VEL_DROP_PROB=0.18`，`v7` 复现覆写见设计文档 §10.2）；1 kHz 密林验收：`scripts/deploy/eval_ego_footstep.sh`（30×30 m `ego_random_forest`）。

3. **离线示范与 A/B 对照规划基线（解析 A*/QP + Legacy Hybrid 外壳）**
   - **权威文档**：[docs/FOOTSTEP_PLANNER.md](docs/FOOTSTEP_PLANNER.md)。
   - **关键代码**：`src/supermimic/planner/{spatiotemporal_astar.py, dcm_dcbf_qp.py, terminal_stance.py, hybrid_planner.py, footstep_sampler_np.py, path_label_adapter.py}`、`src/supermimic/_legacy_qp.py`。
   - **定位**：用于 `collect` 阶段离线 A* 示范采集（`ego_imitation.py`）、`path_suite` 评测以及 `--ego-planner legacy` / `--footstep-planner astar|hybrid` A/B 性能对照；不再作为主部署演进方向。

4. **机载状态估计、1 kHz Sim2Sim 门控与 Studio 可视化**
   - **部署运行时**：`src/supermimic/deploy/{core.py, stance_estimator.py, export.py, imu_model.py, waist_coupling.py, waist_roll.py}`。
     - `StanceStateEstimator` 支持 **Mode A**（无外设 500 Hz 广义动量 GRF）与 **Mode B**（可选 1 kHz 双足背 6 轴 IMU ZUPT / 地面倾角调平 / 支撑脚偏航打滑积分 `dpsi_slip`）。
     - `FootstepGoalSource` 统一管理步中收缩可达盒（`phi <= 0.65`）、`phi > 0.70` 硬件级冻结、打滑反向补偿与晚触地保护。
   - **Sim2Sim 与渲染**：`scripts/deploy/{sim2sim.py, sim_sensors.py, footstep_vis.py, footstep_wm_np.py, export_world_model.py}`、`scripts/{render_footstep_studio.py, render_imagination.py}`。

5. **C++ DDS 桥接与 G1 真机部署栈（Sim2Real）**
   - **权威文档**：[docs/DEPLOY_G1.md](docs/DEPLOY_G1.md)。
   - **关键代码**：`scripts/deploy/bridge/{g1_bridge.cpp, g1_bridge_client.cpp, g1_bridge_shm.h, g1_bridge_io.py, g1_runner_bridge.py, ro_bridge_check.py, run_sim_e2e_bridge.sh, test_bridge.py, build.sh}`、`scripts/deploy/{g1_common.py, sim_g1_mujoco.py}`。
   - `g1_bridge` 共享内存协议已升级至 **`G1B_VERSION = 2`**，支持每脚 **64 槽无锁环形缓冲**接收 1 kHz 足背 IMU UDP（`--foot-imu-port`）。
   - **已知待办（独立任务）**：`g1_runner_bridge.py` 目前提供 `--mode clip`；将 `FootstepGoalSource` + `EgoPathFootstepPlanner` + `g1_bridge` v2 足背 IMU 接入为 `--mode footstep` 为下一阶段核心开发项。

### 2.2 保留的最小基线与已移除边界

- **保留的最小 Clip Mimic 基线与共用辅助**：`sm-train` 默认配置、`scripts/eval_benchmark.py`、`scripts/play.py`、`scripts/render_video.py`、`scripts/data/{csv_to_npz_batch.py, build_library.py}`、`src/supermimic/data/omni_mirror.py`（仍被 `scripts/data/prepare_amp_loco.py` 复用）、`scripts/deploy/sim2sim.py` Clip 门控与 `sim2sim_ref.py`、`g1_runner_bridge.py --mode clip`。用于维持上游 `133 -> 170` WM 热启动能力与回归验证。
- **已在 `footstep-main` 移除（请勿重新引入）**：
  - `Omni-Walk V1`（`--omni-walk`、速度合成器、`--cmd vel`、`--mode vel`）
  - `Free-Walk V2`（`--free-walk`、`WARMSTART_FREE_CKPT`）
  - `gen2_mixed_cmd` 与 `envs/path_generator.py`
  - 旧 A2 `K=4` 采样器训练与打标栈（`gen_footstep_path_labels.py`、`train_footstep_sampler_{bc,rl}.py`、`sampler_rl_trainer.py`、`footstep_planner_net.py`）
  - 舞蹈特化脚本、`motions/`、`tools/video2motion/`、纯 Python 旧 runner（`g1_runner.py`、`check_robot.py`、`run_sim_e2e.sh`）

---

## 3. 不可违背的架构不变量与工程红线

修改代码时必须严格遵守以下约束：

1. **几何与运动学单一事实源**
   - 所有 G1 步态几何、足底偏移与运动学边界常量统一定义在 `src/supermimic/planner/types.py`（如 `SOLE_CENTER_OFFSET`、`G1_NOMINAL_STANCE_WIDTH = 0.24`、`G1_MIN_ANTI_CROSSOVER_Y = 0.15`、`G1_V_SWING_MAX = 1.10`、`G1_ELLIPSOID_LIMIT = 1.35` 等），训练、规划、估计三端共享，禁止私自复制常量。

2. **零重依赖机载隔离**
   - `src/supermimic/planner/*` 与 `src/supermimic/deploy/{core,stance_estimator}.py`：**严禁导入 `torch`、`mjlab`、`mujoco`**，且 `src/supermimic/planner/*` 同样**严禁导入 `scipy`**（旧 `dcm_dcbf_qp.py` 仅惰性调用 `src/supermimic/_legacy_qp.py` 中的 `scipy.optimize.minimize` 退化 SLSQP 回退）。
   - `scripts/deploy/sim2sim.py`：**严禁导入 `torch`、`mjlab`**。
   - `src/supermimic/policy/footstep_kinematics_torch.py` 与 `src/supermimic/imagination/footstep_wm_backend.py`：**顶层严禁导入 `mjlab`、`mujoco`**（保证 Ego-Vision 规划器训练脚本轻量启动）。

3. **既有 Checkpoint 兼容性字段（勿误删）**
   - `WorldModelCfg`、`StateSpecCfg`、`SimContext`、`ReplayBuffer`、`ReplayRecorder` 中的 **`omni_walk`** 标志用于兼容已有 170-D WorldModel 与 41-D `SimContext` checkpoint 格式，**严禁删改**。
   - `AnalyticHeads.free_walk_termination_features` 与 `EnvCfg.free_push_*` 仍被 `footstep_walk` 复用，**严禁删除**。

4. **Ego-Vision（`schema=5`）训练-部署同构红线**
   - 保持 `EGO_WEIGHT_SCHEMA = 5`（`12-ch`：`0..9` 纯物理多帧 BEV、`10..11` 外置确认动障速度槽 `clip(v/1.20, -1, 1)`、`convs.0` 末通道为 `path_heat`）与 6 输入顺序不变；
   - 部署端（`ego_path_planner.py`）与 RL 训练端（`ego_physical_rollout.py`）均**严禁回流解析 `closing_snap` 覆写最后两步**，且共享 `(0.06 m, 6°)` 纯落脚点 `is_stop` / `MODE_DS_STOP` 门控；
   - `5 cm` 安全余量（`DualESDF.margin = 0.05`）、摆动足弧 `0.50 / 0.75` 弦净空、步中 `v_swing_max` / `0.14 m` 收缩盒（部署 `_guard()` 为 `0.05 < phi <= 0.65`，步中重规划上限 `0.60` ESDF / `0.55` 动态 soft / `0.62` 动态 hard；RL 侧无 `0.05` 下界且上限 `0.60 / 0.62`）须保持同构约束；
   - `collect` 阶段示范采集（`ego_imitation.py`）严禁混入 `used_capture_stop = True` 的半路伪停步标签；
   - `collect_physics_gpu` 热循环严禁调用 `.item()` / `.cpu()` 触发 CUDA 隐式同步（需通过 `torch.cuda.set_sync_debug_mode("error")` 验证）。

5. **真机与硬件安全红线**
   - `scripts/deploy/sim_g1_mujoco.py` 严禁在 DDS `domain 0` 运行；
   - 严禁削弱 `g1_bridge` 看门狗、`L2+B` 阻尼软急停、`mode_machine` 校验、外部 `rt/lowcmd` 发布者检测及温升保护逻辑。

---

## 4. 开发、代码检查与测试规范

### 4.1 环境与代码风格

- 训练环境：Linux + Python `3.12` + `uv`（依赖见 [pyproject.toml](pyproject.toml)）；本机配备双卡 RTX 4090。
- 代码检查：`ruff`（`line-length = 100`，`target-version = "py312"`）。任何代码提交前须确保：
  ```bash
  uv run ruff check src scripts tests
  ```

### 4.2 Pytest 运行约定与踩坑提示

- **线程控制**：运行 `pytest` 或 `sim2sim.py` 时务必前缀 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`，防止 BLAS/OpenMP 线程风暴拖慢多进程仿真。
- **无头渲染**：涉及 EGL 视频渲染的测试（如 `tests/test_render_imagination.py`、`tests/test_footstep_eval_cli.py`）需设置 `MUJOCO_GL=egl`（不设时部分测试在无 `DISPLAY` 环境下可能触发 GLFW `SIGABRT`）。
- **`torch.compile` 沙盒注意事项**：在受限容器/沙盒中运行全量测试时，Inductor 子进程编译池可能导致 `test_imagination.py::test_training_smoke` 挂起；可加 `TORCH_COMPILE_DISABLE=1` 跑通全量，随后不带该变量单独验证 `tests/test_footstep_walk.py::test_roi2_rollout_compile_auto_cpu_zero_recompile_fresh_rng_and_fallback`。

### 4.3 常用分级验证命令

```bash
# 1. 快速纯 CPU 规划器 / 估计器 / 部署闭环回归（修改 planner / deploy 时优先跑）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run pytest \
  tests/test_ego_path_planner.py \
  tests/test_ego_planner_stability.py \
  tests/test_local_planner.py \
  tests/test_stance_estimator.py \
  tests/test_footstep_deploy_e2e.py \
  tests/test_footstep_kinematics_and_sampler_np.py \
  tests/test_nav_path_utils.py -q

# 2. 零重依赖隔离快速校验（修改 planner / deploy / sim2sim / extracted torch primitives 后必跑）
uv run python -c '
import importlib.util, subprocess, sys
for label, code in [
    ("planner+deploy", "import sys; [sys.modules.__setitem__(m, None) for m in (\"torch\",\"mjlab\",\"mujoco\")]; import supermimic.planner.ego_path_planner, supermimic.deploy.core, supermimic.deploy.stance_estimator"),
    ("sim2sim", "import importlib.util, sys; [sys.modules.__setitem__(m, None) for m in (\"torch\",\"mjlab\")]; s=importlib.util.spec_from_file_location(\"s\",\"scripts/deploy/sim2sim.py\"); m=importlib.util.module_from_spec(s); sys.modules[\"s\"]=m; s.loader.exec_module(m)"),
    ("torch_primitives", "import sys; [sys.modules.__setitem__(m, None) for m in (\"mjlab\",\"mujoco\")]; import supermimic.policy.footstep_kinematics_torch, supermimic.imagination.footstep_wm_backend"),
]:
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"{label} failed:\n{r.stderr}"
    print("OK:", label)
'

# 3. 1 kHz Sim2Sim 1-trial 快速冒烟（需本地已有 deploy_artifacts/footstep_walk_* 部署包）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/deploy/sim2sim.py \
  --cmd footstep --ckpt footstep_walk_v3_60k --footstep-profiles fwd \
  --footstep-duration 3.0 --footstep-trials 1 --workers 1 --footstep-out-json /tmp/smoke_footstep.json

# 4. 全仓库测试（约 412 用例；test_ego_teacher_gpu / test_ego_teacher_phase2 / test_hybrid_footstep_planner 耗时较长）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl uv run pytest tests -q
```

---

## 5. 文档与代码阅读入口

| 当你要修改…… | 优先阅读 |
|---|---|
| 仓库整体流程与入口命令 | [README.md](README.md) / [README_EN.md](README_EN.md) |
| Ego-Vision 规划器（v3.1 → v7 `schema=5`）、感知栅格、ESDF、3 阶段 `collect/bc/rl` 训练与 `ego_random_forest` 验收 | [docs/EGO_VISION_PATH_PLANNER_DESIGN.md](docs/EGO_VISION_PATH_PLANNER_DESIGN.md) |
| 17-D `g_step` 协议、运动学常量、A*/QP 基线、`StanceStateEstimator`、足背 IMU v2 协议 | [docs/FOOTSTEP_PLANNER.md](docs/FOOTSTEP_PLANNER.md) |
| 真机 `--mode footstep` 触地感知增强待办（250/500 Hz 腿部状态环、摩擦扣除、早触地窗口） | [docs/SIM2REAL_TOUCHDOWN_TODO.md](docs/SIM2REAL_TOUCHDOWN_TODO.md) |
| Sim2Sim 门控机制、真实 G1 硬件非理想建模选项 | [docs/SIM2SIM.md](docs/SIM2SIM.md) |
| C++ `g1_bridge`、`g1_runner_bridge.py`、安全状态机与上机流程 | [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) |
| SuperMimic 可微世界模型与 Clip Mimic 基座原理 | [docs/METHOD.md](docs/METHOD.md) |
