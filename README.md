# SuperMimic-Nav

中文 | [English](README_EN.md)

基于 [SuperMimic](https://arxiv.org/abs/2610.28480) 可微世界模型基座二次开发的 **Unitree G1（29-DoF）人形机器人全向行走与离散步态规划框架**。

> **安全警告**：本仓库的真机部署代码会直接向 Unitree G1 关节电机发送底层控制指令（`rt/lowcmd`）。模型、参数、网络或操作失误均可能导致机器人摔倒、硬件损坏或人身伤害。**任何上机测试都必须在吊架/保护绳防护下进行，并由专人手持遥控器随时准备按下 `L2+B` 触发阻尼软急停。** 上机前请完整阅读 [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md)。本项目按 MIT 协议"原样"提供，使用风险自负。

## 目录

- [1. 项目简介](#1-项目简介)
- [2. 效果展示与基准结果](#2-效果展示与基准结果)
- [3. 复现部署与全流程（Training → Sim2Sim → Sim2Real）](#3-复现部署与全流程training--sim2sim--sim2real)
- [4. 项目结构](#4-项目结构)
- [5. 开发路线图](#5-开发路线图)
- [6. 常见问题](#6-常见问题)
- [7. 基座引用、许可证与声明](#7-基座引用许可证与声明)

---

## 1. 项目简介

本项目在 `mjlab` / `MuJoCo Warp` 平台上利用单个可微世界模型与想象 rollout BPTT，面向 Unitree G1 29-DoF 人形机器人，将离线参考动作跟踪逐步扩展为**全向敏捷行走**与**面向导航/操作的离散落脚点步态规划算法**，并打通 `Training → ONNX → CPU MuJoCo Sim2Sim → G1 PC2 (Orin NX) Sim2Real` 全链路。

> **上游基座说明**：本仓库 fork 自 [NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real)（`v1.1`, commit `f8f60d7`, MIT），其训练算法基于 [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced)（MIT）对论文 [SuperMimic](https://arxiv.org/abs/2610.28480)（CoRL 2026）的非官方复现。原基座 README 已完整归档至 [docs/SUPERMIMIC_README.md](docs/SUPERMIMIC_README.md) 与 [docs/SUPERMIMIC_README_EN.md](docs/SUPERMIMIC_README_EN.md)；完整 BibTeX、许可证与合规声明见 [第 7 节](#7-基座引用许可证与声明)。

### 支持的四种控制模式

| 模式 | 开关 / 启动脚本 | ONNX 输入 → 输出（50 Hz） | 核心设计 | 详细文档 | 当前状态 |
|---|---|---|---|---|---|
| **Clip Mimic**（基座动作跟踪） | 默认 / `train_lean35kfs_e24.sh` | `obs [1, 930]` (10 帧)<br>`goal [1, 680]` → `[1, 29]` | 133-D 世界模型 + 10 帧未来参考动作跟踪 | [docs/METHOD.md](docs/METHOD.md) | 上游 Sim2Real 已验证 |
| **Omni-Walk V1**（全向行走 V1） | `--omni-walk`<br>`train_omni_walk_v1.sh` | `obs [1, 1395]` (15 帧)<br>`goal [1, 692]` → `[1, 29]`（IR 9） | 170-D 世界模型 + `HybridPolicy` + 动作合成器 + 粗糙平地接触摩擦随机化 | [docs/LOCOMOTION.md](docs/LOCOMOTION.md) | 训练 / 导出 / Sim2Sim / 真机 `--mode vel` 已集成 |
| **Free-Walk V2**（全向行走 V2） | `--free-walk`<br>`train_free_walk_v2.sh` | `obs [1, 1395]` (15 帧)<br>`goal [1, 3]` → `[1, 29]`（IR 9） | 去除动作合成器，纯 3D 速度指令 `(vx*, vy*, wz*)` + 36-D 下肢 AMP + 双脉冲抗推课程 | [docs/LOCOMOTION.md](docs/LOCOMOTION.md) | 训练 / 导出 / Sim2Sim 已集成；真机 runner 待接入 |
| **Footstep-Walk**（离散步态规划） | `--footstep-walk`<br>`train_footstep_walk.sh` | `obs [1, 1395]` (15 帧)<br>`goal [1, 17]` → `[1, 29]`（IR 9） | 无机体速度变量的 17-D `g_step` + 纯 NumPy/SciPy 分层规划器（A* / DCM-DCBF-QP / 末端站姿）+ 双模支撑脚估计器 | [docs/FOOTSTEP_PLANNER.md](docs/FOOTSTEP_PLANNER.md) / [训练设计](docs/FOOTSTEP_PLANNER_TRAINING_DESIGN.md) | **开发中**：训练/导出/规划器/估计器、`sim2sim.py --cmd footstep` 与 `render_imagination.py` 已集成（82 用例全通过）；真机 runner 待接入 |

> 单步本体观测固定为 **93-D**：`joint_pos (29) + joint_vel (29) + base_ang_vel (3) + projected_gravity (3) + actions (29)`。

---

## 2. 效果展示与基准结果

> 下表严格区分**本仓库本地仿真/Sim2Sim 实测结果**与**上游基座实机/基准结果**。新增行走与步态规划模式尚未发布真机演示；待实机/渲染 GIF 就绪后可放于 `docs/assets/` 并在此展示。

### 2.1 本仓库本地仿真与 Sim2Sim 结果

| 模式 / Checkpoint | 评测协议与环境 | 样本规模 | 存活 / 成功 | 关键指标 |
|---|---|---:|---:|---|
| `clip` 基座复现 (`lafan1_paper_2gpu`) | LAFAN1 训练环境 benchmark（严格论文设置，无 `anchor-obs`） | 40 clips | 35/40（5 failed） | 平均归一化得分 **`0.578`**（`tilt_mean = 7.78°`） |
| **Omni-Walk V1** (`omni_walk_v1_93k`) | Unitree 29-DoF MJCF 1 kHz Sim2Sim，`flat` / `none`，开启 IMU + 腰部耦合 `(1.4, 0.95)` + roll `±0.7` | 144 trials (9×16) | **100%**（0 fall / 0 abort） | 线速度 RMSE `0.0352 m/s`（p95 `0.0555`），偏航 RMSE `0.0615 rad/s`，最大倾角 `8.17°`（max `13.07°`） |
| **Omni-Walk V1** (`omni_walk_v1_93k`) | 同上，`uniform_8mm` 微粗糙 + `split_025_120` 对抗分界摩擦 | 144 trials (9×16) | **100%**（0 fall / 0 abort） | 线速度 RMSE `0.0476 m/s`（p95 `0.0722`），偏航 RMSE `0.0871 rad/s`，最大倾角 `8.15°`（max `12.78°`） |
| **Free-Walk V2** (`ckpt_0060000`) | Unitree 29-DoF MJCF 1 kHz Sim2Sim，`flat` / `none` 标称冒烟 | 9 trials (9×1) | **100%**（0 fall / 0 abort） | 线速度 RMSE `0.0642 m/s`，偏航 RMSE `0.1028 rad/s`，最大倾角 `6.29°`（max `7.15°`），最大肘角 `1.07 rad`（无过伸） |
| **Footstep-Walk** (`footstep_walk_v3_2gpu`) | 17-D `g_step` 离散落脚点策略（默认 Tier-A `e11c_0220000` 仅 WM 热启动） | — | 待训练 | 待训练完成后补充 1 kHz Sim2Sim（`--cmd footstep`）与抗推定量报告 |

- 各 profile 拆解与说明见 [docs/LOCOMOTION.md](docs/LOCOMOTION.md#4-本地-sim2sim-评测记录)；上述 JSON 报告及本地渲染 `.mp4` 位于 `.gitignore` 忽略的 `deploy_artifacts/reports/` 与 `logs/videos/`。
- **演示视频/GIF 占位**：建议后续从 `logs/videos/` 中截取 `omni_walk_v1`、`free_walk_v2` 及 `footstep_walk` 闭环避障视频转换为 GIF 嵌入此处。

### 2.2 上游基座参考成绩（`clip` 模式）

直接基座 `SuperMimic-Repro-Sim2Real`（`v1.0` / `v1.1`）在 BONES-SEED（~13 万片段）达到 `0.93`（46 失败），并在 Unitree G1 真机完整运行 46 秒《闪身步》连舞（`e13i_0291000`）与 22 秒转体单脚落地舞蹈（`e24_0355000`）。完整真机 GIF 与记录见归档文档 [docs/SUPERMIMIC_README.md](docs/SUPERMIMIC_README.md) 与 [docs/REAL_ROBOT_LEAN35KFS.md](docs/REAL_ROBOT_LEAN35KFS.md)。

---

## 3. 复现部署与全流程（Training → Sim2Sim → Sim2Real）

```text
原始动作数据 (LAFAN1 / BONES-SEED / 自定义 CSV / 视频)
  │  csv_to_npz_batch.py / prepare_omni_loco_v1.py / prepare_amp_loco.py
  ▼
训练数据包 (data/npz/*.npz, data/library/*.pt)
  │  sm-train / torchrun (train_omni_walk_v1.sh | train_free_walk_v2.sh | train_footstep_walk.sh)
  ▼
训练权重 logs/<run>/ckpt_XXXXXXX.pt ──► 训练环境评测 (eval_benchmark / eval_push / play / render_*)
  │  python -m supermimic.deploy.export (--cmd freeze, config, clips, onnx, mjcf)
  ▼
部署包 deploy_artifacts/<name>/{policy.onnx, deploy_config.json} (+ clips/*.npz / loco_v1_deploy_table.npz)
  │  CPU MuJoCo + onnxruntime（共用 supermimic.deploy.core.DeployCore，零 torch 依赖）
  ▼
Sim2Sim 门控 (sim2sim.py: g1/g2/g3/standby/vel/footstep | gate_*.sh | 步态闭环单测)
  │  拷贝部署包至部署 PC 或 G1 机载 PC2 (Orin NX)，编译 C++ g1_bridge
  ▼
DDS 仿真 E2E (run_sim_e2e_bridge.sh, domain 1/lo) ──► 只读检查 (ro_bridge_check.py)
  │  g1_bridge (C++ unitree_sdk2, 500 Hz lowcmd, shm + 看门狗, 可选 --foot-imu-port)
  │  ▲ POSIX shm / unix socket ▼
  ▼  g1_runner_bridge.py (Python 状态机, 50 Hz 策略, 安全/温控保护)
Unitree G1 真机分阶段上机 (--stage air -> feet -> slack -> ground, domain 0)
```

### 环境准备

- **训练环境（GPU 服务器）**：Linux + NVIDIA GPU（驱动 **≥ 580**，CUDA 13.0 wheel 源 `pytorch-cu130`）、Python `3.12` + [uv](https://docs.astral.sh/uv/)。
  ```bash
  git clone https://github.com/antiloafer/Supermimic_nav.git
  cd Supermimic_nav
  uv sync --group dev
  uv run pytest tests -q          # 部分测试需要 GPU 或已转换数据集
  ```
- **部署 / Sim2Sim 环境（无 `torch` / `mjlab` 依赖）**：Python 3.8+（x86 推荐 3.10，PC2 默认 3.8）、`numpy`、`scipy`（运行 `planner` 时需要）、`onnxruntime`、`unitree_sdk2py` + CycloneDDS（0.10.5）、C++ [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2)；Sim2Sim 与 DDS E2E 另需 `mujoco` 与 [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)。按 [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) 在 `G1_DEPLOY_HOME`（默认 `~/workspace/g1_deploy`）编写 `env.sh`：
  ```bash
  export G1_DEPLOY_HOME=${G1_DEPLOY_HOME:-~/workspace/g1_deploy}
  source "$G1_DEPLOY_HOME/env.sh"   # 激活 venv、设置 CYCLONEDDS_HOME、unset PYTHONPATH
  # 如需自定义官方 MJCF 路径（默认依次查找 $G1_DEPLOY_HOME/unitree_mujoco 与 deploy_artifacts/unitree_mujoco）：
  # export G1_UNITREE_XML=/path/to/unitree_mujoco/unitree_robots/g1/scene_29dof.xml
  ```

### 数据准备

数据集**不随仓库分发**，请自行下载并遵守对应许可证：

```bash
# 1. 下载并转换最小示例 LAFAN1（30 fps CSV -> 50 Hz mjlab npz）
uv run hf download lvhaidong/LAFAN1_Retargeting_Dataset --repo-type dataset --local-dir data/raw/lafan1
uv run python scripts/data/csv_to_npz_batch.py \
  --input-dir data/raw/lafan1/g1 --output-dir data/npz/lafan1 --input-fps 30 --workers 16

# 2. （可选）构建 Omni-Walk V1 动作库与 CPU 查表（train_omni_walk_v1.sh 缺失时会自动执行）
uv run python scripts/data/prepare_omni_loco_v1.py \
  --lafan-npz-dir data/npz/lafan1 \
  --out-lib data/library/loco_v1_compact.pt \
  --out-deploy deploy_artifacts/loco_v1_deploy_table.npz

# 3. （可选）构建 Free-Walk V2 下肢 AMP 专家库（Footstep-Walk 默认关闭 AMP，仅在显式设置 AMP_LIBRARY 时需要）
uv run python scripts/data/prepare_amp_loco.py \
  --lafan-npz-dir data/npz/lafan1 --out data/library/amp_loco_v2.pt
```

> 若已下载 BONES-SEED 原始 CSV，可在步骤 2/3 追加 `--bones-raw-dir data/raw/bones_seed/g1`。完整 BONES-SEED 筛选打包见 [docs/METHOD.md](docs/METHOD.md#data-and-filtering)；自定义舞蹈与视频提动作见 [docs/CUSTOM_MOTIONS.md](docs/CUSTOM_MOTIONS.md) 与 [docs/VIDEO_TO_MOTION.md](docs/VIDEO_TO_MOTION.md)。

### 策略训练

存档保存至 `logs/<run>/ckpt_XXXXXXX.pt`（与 `ckpt_latest.pt`），使用 `uv run tensorboard --logdir logs` 查看曲线，`uv run sm-train --help` 查看全部选项。

```bash
# A. 基座动作跟踪（双卡示例，产出默认热启动权重 logs/lafan1_paper_2gpu/ckpt_latest.pt）
uv run torchrun --nproc_per_node=2 -m supermimic.scripts.train \
  --run-name lafan1_paper_2gpu --data.npz-dir data/npz/lafan1 \
  --env.num-envs 4096 --policy-trainer.batch-size 2048

# B. Omni-Walk V1（热启动 HybridPolicy + 170-D WM，55k 迭代；单卡设 NPROC=1）
WARMSTART_CKPT=logs/lafan1_paper_2gpu/ckpt_latest.pt \
  bash scripts/train/train_omni_walk_v1.sh

# C. Free-Walk V2（仅热启动 170-D WM + 下肢 AMP + 双脉冲抗推，60k 迭代）
RUN_NAME=free_walk_v2_alternate_2gpu \
WARMSTART_WM_CKPT=logs/lafan1_paper_2gpu/ckpt_latest.pt \
  bash scripts/train/train_free_walk_v2.sh

# D. Footstep-Walk v3（默认 Tier-A 仅 WM 热启动自 e11c_0220000，自动探测 downloads/ 或 deploy_artifacts/；
#    AMP 与推力默认关闭，horizon=36，phase1_end=0.25，ramp_end=0.72，60k 迭代）
RUN_NAME=footstep_walk_v3_2gpu bash scripts/train/train_footstep_walk.sh
# 可选环境变量：
#   ENABLE_PUSH=1                                                           # 开启外部推力适应课程
#   WARMSTART_WM_CKPT=deploy_artifacts/e13i_0291000/ckpt_e13i_0291000.pt    # Tier-A 改用 e13i_0291000 基座
#   WARMSTART_FREE_CKPT=logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt     # Tier-B 全量继承 free_walk_v2（默认 phase1_end=0.15）
#   AMP_LIBRARY=data/library/amp_loco_v2.pt                                 # 可选开启下肢 AMP
```

> 断点续训统一传入 `RESUME_CKPT=logs/<run>/ckpt_latest.pt`。算法与课程细节见 [docs/LOCOMOTION.md](docs/LOCOMOTION.md) 与 [docs/FOOTSTEP_PLANNER.md](docs/FOOTSTEP_PLANNER.md)。

Footstep-Walk 训练默认启用数值检查、想象动作软限幅和低存活概率轨迹截断。可在训练脚本后添加 `--stability.no-imag-action-soft-clamp`、`--stability.no-imag-truncate` 或 `--stability.no-enabled` 做消融。显式命令行参数优先于断点保存的配置。旧断点使用默认保护。首次异常的各卡现场保存在 `logs/<run>/diagnostics/`，请同时检查 TensorBoard 的 `health/` 和 `replay/`。

`--schedule.stop-at-iteration 16000` 只设置本次运行的结束轮次，学习率和课程仍按总轮次计算。运行 `bash scripts/train/validate_footstep_stability.sh` 可从原 Gen2 第 8000 轮断点启动双卡验证，生成 `validation.json`。仅在指标达标且没有异常记录时，脚本才会从第 16000 轮断点继续训练至第 60000 轮。

### 评测与可视化

```bash
# Clip Mimic 全集基准评测
uv run python scripts/eval_benchmark.py --ckpt logs/lafan1_paper_2gpu/ckpt_latest.pt --npz-dir data/npz/lafan1
# 抗推恢复评测（自动识别 legacy / omni_walk / free_walk）
uv run python scripts/eval_push.py --ckpt logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt
# 交互式回放（无显示器时自动回退浏览器 viser: http://localhost:8080）
uv run python scripts/play.py --ckpt <ckpt.pt> --clips dance1_subject1
# 无头 EGL 渲染策略 vs 参考视频
MUJOCO_GL=egl uv run --with imageio --with imageio-ffmpeg python scripts/render_video.py \
  --ckpt <ckpt.pt> --clips dance1_subject1 --seconds 30 --tag demo
# 无头 EGL 渲染世界模型想象 rollout（mode: compare | pure；支持 legacy / omni_walk / free_walk / footstep_walk；footstep_walk 建议 --reanchor-steps 36）
MUJOCO_GL=egl uv run --with imageio --with imageio-ffmpeg python scripts/render_imagination.py \
  --ckpt <ckpt.pt> --mode compare --reanchor-steps 32 --seconds 8 --tag wm_h32
# 根位姿漂移诊断
uv run python scripts/diag_drift.py --ckpt <ckpt.pt> --npz-dir data/npz/lafan1
```

### 模型导出与 Sim2Sim 验证

```bash
# 1. 导出部署包（训练环境；自动识别 clip / omni_walk / free_walk / footstep_walk，后三者默认 ONNX IR 9）
EXP="env -u PYTHONPATH uv run --with onnxruntime python -m supermimic.deploy.export"
$EXP --cmd freeze --ckpts logs/<run>/ckpt_XXXXXXX.pt
$EXP --cmd config --ckpts logs/<run>/ckpt_XXXXXXX.pt
$EXP --cmd onnx   --ckpts logs/<run>/ckpt_XXXXXXX.pt   # 离线无 onnxruntime 时加 --allow-reference-fallback
# Clip Mimic 另需：$EXP --cmd clips --npz-dir data/npz/<dir> --clip-names <clip> 与 $EXP --cmd mjcf

# 2. [Clip Mimic] G2 / G3 / standby 门控（部署环境，详见 docs/SIM2SIM.md）
python scripts/deploy/sim2sim.py --cmd g2,g3,report \
  --clips combo_c4_full_vc_b15f20 --tag combo --ckpt e13i_0291000 --workers 16

# 3. [Omni-Walk V1] 一键导出 + 1 kHz 速度门控
bash scripts/train/gate_omni_walk_v1.sh logs/omni_walk_v1_2gpu/ckpt_latest.pt omni_walk_v1

# 4. [Omni-Walk V1 / Free-Walk V2] 手动速度/粗糙地形/分界摩擦 Sim2Sim（可选录制 mp4）
python scripts/deploy/sim2sim.py --cmd vel --ckpt <deploy_name> --tag vel_eval \
  --imu-model --waist-coupling --waist-roll-range 0.72 --waist-roll-damping 1.8 \
  --roughness uniform_8mm --friction-patches split_025_120 \
  --workers 16 --record-dir deploy_artifacts/reports/videos

# 5. [Footstep-Walk + Planner] 1 kHz Sim2Sim 门控（10 个默认 profile；可选 --footstep-dorsal-imu 开启 Mode B，--record-dir 录 mp4）
python scripts/deploy/sim2sim.py --cmd footstep --ckpt <deploy_name> --tag fs_eval \
  --footstep-feedback estimator --workers 4 --record-dir deploy_artifacts/reports/videos

# 6. [Footstep-Walk + Planner] 完整 6 文件回归与隔离单测（共 82 用例全通过，未设 MUJOCO_GL 时自动启用 EGL；
#    纯 CPU 子集：test_local_planner.py + test_stance_estimator.py + test_footstep_deploy_e2e.py）
uv run pytest \
  tests/test_footstep_walk.py \
  tests/test_local_planner.py \
  tests/test_footstep_deploy_e2e.py \
  tests/test_stance_estimator.py \
  tests/test_footstep_eval_cli.py \
  tests/test_footstep_v3_integration.py -q
```

### 真机部署（Sim2Real）

推荐在 G1 机载 **PC2（Orin NX, aarch64）** 或网线直连 `192.168.123.x` 的 Ubuntu 部署机**本地控制台**使用 C++ 桥接版 `g1_runner_bridge.py`（避免纯 Python DDS 占满 GIL；完整手册见 [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md)）：

```bash
# 1. 编译与自测 C++ DDS 桥接（可选 --foot-imu-port <PORT> 接收 1 kHz 双足背 IMU UDP，协议见 docs/FOOTSTEP_PLANNER.md）
bash scripts/deploy/bridge/build.sh /path/to/unitree_sdk2
python scripts/deploy/bridge/test_bridge.py                                 # domain 2 / lo
CKPT=<deploy_name> bash scripts/deploy/bridge/run_sim_e2e_bridge.sh auto    # domain 1 / lo 仿真 E2E

# 2. 上机前只读检查（每次必做！确认 Debug 模式下其他 rt/lowcmd 发布者为 0，核对 mode_machine）
python scripts/deploy/bridge/ro_bridge_check.py --iface <nic> --secs 10     # PC2 通常为 eth0

# 3. 分阶段上机：严格按 air -> feet -> slack -> ground 递增
# Clip Mimic 模式：
python scripts/deploy/bridge/g1_runner_bridge.py --iface <nic> --domain 0 --stage air \
  --artifacts deploy_artifacts/<deploy_name> --clip deploy_artifacts/clips/<clip>.npz --log-dir deploy_logs/real

# Omni-Walk V1 速度遥控模式（Free-Walk V2 与 Footstep-Walk 的 runner 入口尚在接入中）：
python scripts/deploy/bridge/g1_runner_bridge.py --iface <nic> --domain 0 --stage air --mode vel \
  --artifacts deploy_artifacts/<omni_deploy_name> \
  --vel-table deploy_artifacts/<omni_deploy_name>/loco_v1_deploy_table.npz --log-dir deploy_logs/real
```

**遥控器核心状态机**：`L2+up`（`PASSIVE → INTERP → HOLD`，需吊架承重；`STANDBY_*` 中连按两次退出）→ `R1+A`（`HOLD → STANDBY_PRE` 策略站立）→ `R1+X`（`STANDBY_PRE → POLICY`，通过 3 s 稳定与温升预测检查）| `R1+Y`（仅 `--mode vel`，平滑减速至站立）| **`L2+B`（任意状态 → `DAMP` 阻尼软急停 `kp=0, kd=3`，需重启退出）**。

### 预训练模型与文档索引

- 上游 `clip` 预训练模型（`e11c_0220000`、`e13i_0291000`、`e24_0355000`）可从 [上游 GitHub Releases](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases) 下载（用法见 [docs/SUPERMIMIC_README.md](docs/SUPERMIMIC_README.md#预训练模型)，受 BONES-SEED 数据条款约束）。

| 文档 | 说明 |
|---|---|
| [docs/LOCOMOTION.md](docs/LOCOMOTION.md) | **[新增]** Omni-Walk V1 与 Free-Walk V2（AMP）架构、课程、奖励与 Sim2Sim 详情 |
| [docs/FOOTSTEP_PLANNER.md](docs/FOOTSTEP_PLANNER.md) | **[新增]** 17-D `g_step` 协议、A* / DCM-DCBF-QP 规划器、`StanceStateEstimator` 与足背 IMU v2 环形缓冲协议 |
| [docs/FOOTSTEP_PLANNER_TRAINING_DESIGN.md](docs/FOOTSTEP_PLANNER_TRAINING_DESIGN.md) | **[新增]** 落脚点规划与采样器训练改造设计文档（Spec v1.1）：基线审计、Tier-A 热启动路线与 M0–M4 里程碑 |
| [docs/METHOD.md](docs/METHOD.md) | 基座 SuperMimic 实现细节、论文差异与 BONES-SEED 数据筛选 |
| [docs/SIM2SIM.md](docs/SIM2SIM.md) | 模型导出、Sim2Sim 门控定义、扰动网格与通过标准 |
| [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) | G1 真机操作手册：环境、安全检查、状态机、温控与排障 |
| [docs/CUSTOM_MOTIONS.md](docs/CUSTOM_MOTIONS.md) | 自定义舞蹈动作准备、训练与部署 |
| [docs/VIDEO_TO_MOTION.md](docs/VIDEO_TO_MOTION.md) | 单目视频提取 G1 动作（含非商业许可说明） |
| [docs/REAL_ROBOT_LEAN35KFS.md](docs/REAL_ROBOT_LEAN35KFS.md) | 上游 `v1.1` 转体跳跃舞蹈（`e24_0355000`）真机调试记录 |
| [docs/SUPERMIMIC_README.md](docs/SUPERMIMIC_README.md) | **[归档]** 原直接基座中文 README（英文见 [docs/SUPERMIMIC_README_EN.md](docs/SUPERMIMIC_README_EN.md)） |
| [docs/REFERENCES.md](docs/REFERENCES.md) | 全部引用文献 BibTeX |
| [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md) | 第三方软件、资产与数据集许可明细 |

---

## 4. 项目结构

标注 **`[新增]`** 为本仓库新增模块，**`[扩展]`** 为在基座代码上扩展的模块，其余继承自上游基座。

```text
Supermimic_nav/                            # 仓库根目录（本地沿用上游目录名时为 SuperMimic-Repro-Sim2Real/）
├── README.md / README_EN.md               # 中 / 英文主说明文档
├── LICENSE                                # MIT 许可证（保留 Yuxi Liu、Hongyu Ding 并追加 antiloafer）
├── LICENSES/                              # 第三方声明与 unitree_sdk2 BSD-3-Clause 全文
├── pyproject.toml / uv.lock               # uv 依赖与 `sm-train` 入口
├── docs/                                  # 技术文档与上游 README 归档
│   ├── LOCOMOTION.md                      # [新增] V1 / V2 全向行走设计文档
│   ├── FOOTSTEP_PLANNER.md                # [新增] 离散步态规划器与足背 IMU v2 协议文档
│   ├── FOOTSTEP_PLANNER_TRAINING_DESIGN.md # [新增] 落脚点采样器训练改造设计文档（v1.1）
│   ├── SUPERMIMIC_README.md               # [归档] 原基座中文 README
│   ├── SUPERMIMIC_README_EN.md            # [归档] 原基座英文 README
│   ├── METHOD.md / SIM2SIM.md / DEPLOY_G1.md / CUSTOM_MOTIONS.md / VIDEO_TO_MOTION.md
│   ├── REAL_ROBOT_LEAN35KFS.md / REFERENCES.md
│   └── assets/                            # 上游真机演示 GIF
├── src/supermimic/                        # 核心 Python 包
│   ├── config.py                          # [扩展] TrainConfig（clip / omni_walk / free_walk / footstep_walk）
│   ├── data/
│   │   ├── motion_convert.py              # CSV -> 50 Hz mjlab npz（CPU MuJoCo FK）
│   │   ├── omni_mirror.py                 # [新增] 矢状面精确左右镜像
│   │   ├── vel_command_filter.py          # [新增] 速度可行域 Pi_F、Schmitt 站立锁与二阶滤波
│   │   ├── vel_synthesizer.py             # [新增] 相位锁定动作合成器（Torch / NumPy）
│   │   └── recorder.py / replay_buffer.py # [扩展] 流式记录与带 push mask 的回放缓冲
│   ├── envs/
│   │   ├── tracking_env_cfg.py            # [扩展] mjlab 环境配置
│   │   ├── footstep_sampler.py            # [新增] 离散 2 步落脚点采样器与 17-D g_step 投影
│   │   ├── rough_tribology.py             # [新增] 微粗糙平地与 condim=6 空间摩擦场
│   │   ├── actions.py / state_io.py / sim_context.py / imu_model.py / lock_waist.py
│   │   └── mdp/
│   │       ├── vel_commands.py            # [新增] V1 313-bin 自适应速度采样器
│   │       ├── free_vel_commands.py       # [新增] V2 纯 3D 原始速度采样器
│   │       ├── rewards.py                 # [扩展] 跟踪 / 全向速度 / 落脚点奖励
│   │       └── commands.py / events.py / motion_library.py / observations.py / terminations.py
│   ├── kinematics/                        # g1_fk.py（PyTorch FK） / rotations.py
│   ├── world_model/                       # world_model.py / dynamics.py / state_spec.py / wm_trainer.py / heads.py [扩展]
│   ├── policy/
│   │   ├── nets.py                        # [扩展] Policy / HybridPolicy / FreeWalkPolicy / FootstepWalkPolicy / Critic
│   │   └── amp.py                         # [新增] 36-D 下肢 AMP 判别器与特征提取
│   ├── imagination/                       # rollout.py / compiled.py / objective.py / policy_trainer.py [扩展]
│   ├── training/                          # loop.py / schedule.py / distributed.py [扩展]
│   ├── eval/benchmark.py                  # [扩展] 评测与 checkpoint 加载
│   ├── planner/                           # [新增] 纯 NumPy/SciPy 机载局部步态规划器（零 torch）
│   │   ├── types.py                       # 17-D g_step 编解码、坐标变换与摆动目标锁
│   │   ├── spatiotemporal_astar.py        # 10–20 Hz Anytime 时空 A*
│   │   ├── dcm_dcbf_qp.py                 # 4 步 DCM-Footstep 凸 QP + DCBF + Capture-Stop 兜底
│   │   └── terminal_stance.py             # 操作末端双脚站姿与 FAST-LIO2/D435i 混合锚点
│   ├── deploy/                            # 部署核心（core / stance_estimator 纯 NumPy，零 torch）
│   │   ├── core.py                        # [扩展] DeployCore + Clip / OmniVel / FreeVel / FootstepGoalSource
│   │   ├── stance_estimator.py            # [新增] 纯 NumPy FK、500 Hz 动量 GRF 与 1 kHz 足背 IMU 估计
│   │   ├── export.py                      # [扩展] 部署包与 ONNX（IR 9）导出及对齐校验
│   │   └── imu_model.py / waist_coupling.py / waist_roll.py
│   └── scripts/train.py                   # `sm-train` 入口
├── scripts/
│   ├── data/                              # csv_to_npz_batch / filter_bones_seed / build_library / prepare_omni_loco_v1 [新增] / prepare_amp_loco [新增]
│   ├── train/                             # train_omni_walk_v1 / gate_omni_walk_v1 / train_free_walk_v2 / train_footstep_walk [新增] / *_lean35kfs*
│   ├── deploy/                            # sim2sim.py [扩展] / sim2sim_ref / sim_g1_mujoco / realstate_gate / g1_runner / bridge/ [扩展]
│   └── eval_*.py / diag_drift.py / play.py / render_*.py / bench_*.py / pull_and_eval.sh / tb_tail.py
├── motions/                               # 上游自定义重定向舞蹈 CSV 与重置点
├── tools/video2motion/                    # 单目视频 -> G1 动作胶水脚本（调用外部 GVHMR/GMR）
└── tests/                                 # pytest 单元与集成测试

# 以下运行期目录已加入 .gitignore，不随 Git 分发：
#   data/              原始数据集、转换后 npz 与打包库 (.pt)
#   logs/              训练 checkpoint、TensorBoard 日志与渲染视频
#   deploy_artifacts/  导出的 ONNX 部署包、查表、门控报告与本地 unitree_mujoco
#   deploy_logs/       DDS 仿真 E2E 与真机运行日志
```

---

## 5. 开发路线图

- [x] **基座复现**：完成 LAFAN1 双卡训练与 `SuperMimic-Repro-Sim2Real`（`v1.1`）基座验证
- [x] **Omni-Walk V1**：170-D 世界模型、`HybridPolicy`、动作合成器、粗糙平地接触摩擦建模、144-trial Sim2Sim（平地 & 粗糙/分界摩擦均 100% 存活）及 `g1_runner_bridge --mode vel` 集成
- [x] **Free-Walk V2**：纯 3D 速度指令、36-D 下肢 AMP 判别器、双脉冲抗推课程、ONNX IR 9 导出与 `sim2sim.py --cmd vel` 集成
- [x] **离散步态规划核心组件与 Sim2Sim CLI**：17-D `g_step` 采样器、纯 NumPy/SciPy `supermimic.planner`（A* / DCM-DCBF-QP / 末端站姿）、双模 `StanceStateEstimator`、`FootstepGoalSource`、`g1_bridge` v2 64 槽足背 IMU 环形缓冲、`sim2sim.py --cmd footstep`、`render_imagination.py` 离散落脚点渲染及 6 文件 82 项回归单测
- [ ] **Free-Walk V2 完整验证与上机接入**：补齐 16-trial DR + 粗糙/分界摩擦 + 真实硬件选项 Sim2Sim 门控，并在 `g1_runner_bridge.py` 中接入 `FreeVelGoalSource`
- [ ] **Footstep-Walk 训练与 Sim2Sim 门控报告**：完成 v3（默认 Tier-A `e11c_0220000`）60k 迭代训练，补充 `sim2sim.py --cmd footstep` 1 kHz 定量门控与抗推报告
- [ ] **Footstep-Walk 真机闭环**：将 `FootstepGoalSource` + `HierarchicalFootstepPlanner` 接入 `g1_runner_bridge.py`，完成 Mode A（无外设）与 Mode B（1 kHz 双足背 IMU UDP）真机分阶段测试
- [ ] **感知-规划-操作联调**：对接 `FAST-LIO2` 里程计与 D435i 近距视觉锚点，在真实 G1 上验证导航到操作终端双脚站姿切换

---

## 6. 常见问题

| 现象 / 场景 | 原因与解决方法 |
|---|---|
| 多卡训练报错 NVML 版本不匹配（驱动更新后未重启） | `scripts/train/train_footstep_walk.sh` 已内置两级免重启恢复：先探测 `/usr/local/lib/nvidia-smi-compat/<kernel_ver>/libnvidia-ml.so.1`（保留 NCCL + `expandable_segments:True`），否则自动降级为 `expandable_segments:False` + `SM_DIST_BACKEND=gloo`（`GLOO_SOCKET_IFNAME=lo`）。其他脚本可按需手动设置上述环境变量。 |
| `sim2sim.py` 找不到 `scene_29dof.xml` | 默认依次查找 `$G1_DEPLOY_HOME/unitree_mujoco/unitree_robots/g1/scene_29dof.xml` 与 `deploy_artifacts/unitree_mujoco/unitree_robots/g1/scene_29dof.xml`；也可直接 `export G1_UNITREE_XML=/path/to/scene_29dof.xml`。 |
| 离线训练环境导出 ONNX 提示缺少 `onnxruntime` | 使用 `uv run --with onnxruntime ...`，或设置 `SM_ORT_OVERLAY=<dir>`，或在 `supermimic.deploy.export --cmd onnx` 后追加 `--allow-reference-fallback`（改用 `onnx.reference.ReferenceEvaluator` 做数值对齐校验）。 |
| PC2 上加载上游旧版 `policy.onnx` 报 IR 版本过高 | PC2 自带 `onnxruntime` 较旧。本仓库 `omni_walk` / `free_walk` / `footstep_walk` 及上游 `v1.1` 已默认导出 **ONNX IR 9**；使用上游 `v1.0` Release（如 `e13i_0291000`）时请将包内 `policy_ir9.onnx` 复制覆盖为 `policy.onnx`。 |
| `ro_bridge_check.py` 检测到其他 `rt/lowcmd` 发布者（非 0） | 机器人仍处于宇树内置运控模式（AI mode），runner 会拒绝启动。请先按 [docs/DEPLOY_G1.md](docs/DEPLOY_G1.md) 切入 Debug 模式后重试。 |
| runner 拒绝启动并报 `mode_machine` 不匹配 | `mode_machine = 5` 为 3-DoF 腰部解锁机型（默认）；`mode_machine = 6` 为腰部锁定机型（`g1_29dof_lock_waist_rev_1_0`），必须显式传 `--lock-waist`。 |
| 无显示器服务器运行可视化 / 渲染视频 | `scripts/play.py` 会自动回退为浏览器 `viser`（`http://localhost:8080`）；渲染 `.mp4` 时设置 `MUJOCO_GL=egl`（`render_video.py`、`render_imagination.py` 及 `sim2sim.py --record-dir`）。 |

---

## 7. 基座引用、许可证与声明

### 7.1 上游血缘

| 层级 | 项目 / 论文 | 作者 / 团队 | 许可证 | 本仓库继承内容 |
|---|---|---|---|---|
| **方法论文** | [SuperMimic (arXiv:2610.28480)](https://arxiv.org/abs/2610.28480) | Qiayuan Liao 等（CoRL 2026） | 论文版权归原作者 | 可微世界模型 + 想象 rollout BPTT 方法（**不含论文官方代码**） |
| **一级上游复现** | [CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced) | Yuxi Liu | MIT | `mjlab` / MuJoCo Warp 世界模型、BPTT actor-critic、重置采样器、训练循环与 benchmark |
| **直接基座仓库** | [NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real)（`v1.1`, commit `f8f60d7`） | Hongyu Ding（NJU R&L Group Embodied Lab） | MIT | BONES-SEED 流水线、自定义舞蹈、`tools/video2motion/`、`DeployCore`、`sim2sim.py`、C++ `g1_bridge` 与 G1 真机部署栈 |
| **本仓库（二次开发）** | [antiloafer/Supermimic_nav](https://github.com/antiloafer/Supermimic_nav) | antiloafer | MIT | `omni_walk` V1、`free_walk` V2（AMP）、`footstep_walk`、`planner`、`stance_estimator`、`g1_bridge` 足背 IMU 通道 |

### 7.2 BibTeX 引用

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

### 7.3 许可证与第三方合规声明

- **仓库代码许可**：沿用 **MIT 许可证**，见 [LICENSE](LICENSE)（完整保留 `Copyright (c) 2026 Yuxi Liu` 与 `Copyright (c) 2026 Hongyu Ding`，并追加 `Copyright (c) 2026 antiloafer`；二次分发须保留全部版权声明与许可全文）。
- **仓库内包含的第三方代码片段**：
  - `scripts/deploy/bridge/g1_bridge.cpp` 中 `Crc32Core` 来自 `unitree_sdk2`（**BSD-3-Clause**，见 [LICENSES/unitree_sdk2-BSD-3-Clause.txt](LICENSES/unitree_sdk2-BSD-3-Clause.txt)）；
  - `scripts/data/filter_bones_seed.py` 中 `SONIC_KEYWORDS` 来自 `NVlabs/GR00T-WholeBodyControl`（**Apache-2.0**）。
- **外部依赖、资产与数据集（均不随仓库分发，完整清单见 [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md)）**：

| 类别 | 项目 / 数据集 | 上游许可证 / 条款 | 特别提示 |
|---|---|---|---|
| 仿真与物理 | `mjlab`, `MuJoCo`, `MuJoCo Warp`, `warp-lang` | Apache-2.0 | `export --cmd mjcf` 导出的 G1 场景文件受上游/Unitree 协议约束，**不得**按 MIT 再分发 |
| 深度学习与推理 | `PyTorch` / `ONNX Runtime` / `NumPy` / `SciPy` | BSD-3-Clause / MIT | `scipy` 亦用于 `planner` 的 SLSQP 兜底求解 |
| Unitree 工具链 | `unitree_sdk2`, `unitree_sdk2_python`, `unitree_mujoco` | BSD-3-Clause | 需自行克隆/安装；仓库不含 G1 模型网格 |
| DDS 通信 | Eclipse Cyclone DDS | EPL-2.0 OR EDL-1.0 | 随 Unitree SDK 安装 |
| 动作数据集 | **LAFAN1**（`lvhaidong/LAFAN1_Retargeting_Dataset`） | **CC BY-NC-ND 4.0** | **仅限非商业、禁止演绎**，需自行下载并遵守原协议 |
| 动作数据集 | **BONES-SEED**（`bones-studio/seed`, gated） | Hugging Face 条款 | 需同意条款后下载；基于其训练的预训练权重同样受约束 |
| 视频提动作 | `GVHMR` / `SMPL-X` / `YOLOv8` | **非商业研究许可** / AGPL-3.0 | 胶水代码为 MIT，但运行流程及 SMPL-X 中间结果受非商业条款约束；`GMR` 为 MIT |

### 7.4 非官方、商标与免责声明

- 本项目为**非官方二次开发项目**，与 SuperMimic 论文作者、NJU R&L Group Embodied Lab、CuboiLeo 及 Unitree Robotics 均无隶属或官方背书关系。
- `"Unitree"` 与 `"G1"` 为杭州宇树科技有限公司（Unitree Robotics）的注册商标。
- 本软件依据 MIT 协议按 **"AS IS"（原样）** 提供，不附带任何明示或暗示的担保；作者及贡献者不对仿真、部署或真机运行造成的任何直接或间接损失承担责任。

### 7.5 致谢

感谢 [SuperMimic](https://arxiv.org/abs/2610.28480)、[CuboiLeo/SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced)、[NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real)、[mjlab](https://github.com/mujocolab/mjlab)、[BeyondMimic](https://arxiv.org/abs/2508.08241)、[MuJoCo](https://github.com/google-deepmind/mujoco) / [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)、[unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) / [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)、[GVHMR](https://github.com/zju3dv/GVHMR) / [GMR](https://github.com/YanjieZe/GMR) / [SMPL-X](https://smpl-x.is.tue.mpg.de/)、[LAFAN1](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) 与 [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed)。
