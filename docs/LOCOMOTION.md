# 全向行走控制设计（Omni-Walk V1 & Free-Walk V2）

> 中文概览见 [README.md](../README.md)。English overview: [README_EN.md](../README_EN.md)。基座动作跟踪方法见 [METHOD.md](METHOD.md)。

本文档记录在 SuperMimic 基座之上扩展的两代速度控制模式：

- **Omni-Walk V1（`--omni-walk`）**：基于 170-D 可微世界模型、`HybridPolicy` 与相位锁定动作合成器 `VelocityMotionSynthesizer` 的全向敏捷行走（692-D 目标向量）。
- **Free-Walk V2（`--free-walk`）**：去除动作合成器与步态相位时钟，改用纯 3D 原始速度指令 `(vx*, vy*, wz*)` + 36-D 下肢 AMP 风格判别器 + 双脉冲抗推课程的无参考全向行走。

二者与 `footstep_walk` 共享 15 帧本体观测历史（`93 × 15 = 1395`）、41-D 特权仿真上下文 `SimContext`、170-D 世界模型及粗糙平地接触摩擦建模，且在 `TrainConfig` 中三者互斥（详见 [src/supermimic/config.py](../src/supermimic/config.py)）。

---

## 1. 共享底层：170-D 世界模型与粗糙平地物理

### 1.1 世界模型输入扩展（133-D → 170-D）

基座 Clip Mimic 的世界模型输入为 `133-D = canonical_state (71) + a_exec (29) + xi (33)`。行走模式（`world_model.omni_walk = True`）将其扩展为 **170-D**：

| 组成 | 维度 | 说明 |
|---|---|---|
| `canonical_state` | 71 | 航向不变状态：`root_z (1) + rot6d (6) + v_h (3) + w_b (3) + q (29) + dq (29)` |
| `a_exec_t` | 29 | 当前控制步实际执行动作 |
| `a_exec_{t-1}` | 29 | 上一控制步实际执行动作（显式建模执行延迟动力学） |
| `xi`（`OMNI_XI_DIM`） | 41 | `[mu_slide_L, mu_slide_R, mu_torsion_L, mu_torsion_R, solref_tc, roughness_amp, kp_scale, delay_norm, encoder_bias(29), torso_com(3), torso_mass_add(1)]` |

输出仍为 70-D 状态增量 `delta = [dv_h(3), dw_b(3), dqd(29), dp_h(3), dth_b(3), dq(29)]`（`dt = 0.02 s`，显式常速先验积分，末层零初始化）。

> `xi` 仅提供给世界模型与特权 Critic，Actor（ONNX 策略）**永远不可见**。

### 1.2 粗糙平地与接触摩擦建模（`src/supermimic/envs/rough_tribology.py`）

- **6D 椭圆摩擦锥**：将全部 14 个足端碰撞胶囊（`left/right_foot[1-7]_collision`）升级为 `condim = 6`、`mjCONE_ELLIPTIC`、`impratio = 5.0`，激活滑动、扭转（spin）与滚动摩擦。
- **空间变化摩擦场（`SpatialFootTribology`）**：每回合随机采样三类地面，并在每个控制步按左右脚实时坐标独立写入摩擦系数：
  - 50% 均匀地面：`mu_slide ~ U[0.20, 1.35]`；
  - 30% 二维网格地砖：砖块边长 `L ~ U[0.5, 1.8] m`；
  - 20% 对抗性分界（split-mu）：`~1.20` 与 `~0.22` 半平面交界（覆盖左右脚异摩擦与跨步打滑）；
  - 扭转摩擦 `mu_torsion = r_eff * mu_slide`（`r_eff in [0.015, 0.038] m`），滚动摩擦 `[5e-5, 6e-4] m`。
- **接触阻抗随机化**：`geom_solref`（`timeconst in [0.010, 0.035] s`、`dampratio in [0.65, 1.35]`）与 `geom_solimp`。
- **微地形粗糙度（`±2 mm` ~ `±8 mm`）**：20% 光滑平面、35% 均匀随机微粗糙（`±8 mm`）、25% Perlin 起伏（`±8 mm`）、20% 离散砖缝/门槛唇边（`2–7 mm`），重置时增加 `+9 mm` 离地裕度，并叠加每胶囊独立 Z 偏移（`±2.5 mm`）与法向姿态扰动（`±0.025 rad`）。

### 1.3 预设硬件域随机化（`apply_omni_walk_preset` / `apply_free_walk_preset`）

未启用 `--env.lock-waist`（`mode_machine = 5`）时，自动开启真机腰部与传感器建模：

- 腰部平行连杆耦合：`|roll| + 1.4 |pitch| <= 0.95`
- 腰部 roll 范围：`±0.72 rad`，阻尼 DR `(0.0, 3.6) Nm·s/rad`，静摩擦 DR `(0.0, 2.0) Nm`
- PD 刚度缩放：`kp_scale in [0.85, 1.15]`；躯干附加质量：`[0.0, 1.8] kg`
- 动作延迟：`dr_action_delay_substeps = 4`；IMU 陀螺饱和概率：`0.75`（`±500°/s` = `8.727 rad/s`）
- 预设安全惩罚：`tilt_hinge = -20.0`（拐点 `0.21 rad` ≈ `12°`）、`joint_torque = -0.02`、`joint_vel_hinge = -0.05`（阈值 `12.0 rad/s`）

---

## 2. Omni-Walk V1（`--omni-walk`）

### 2.1 可行速度包络 `Pi_F` 与因果滤波（`src/supermimic/data/vel_command_filter.py`）

为在不依赖特权摩擦观测的情况下保证 `mu_min = 0.25` 地面上的被动库仑摩擦可行性，原始指令 `(vx_raw, vy_raw, wz_raw)` 经单次幂等投影 `Pi_F`：

- **盒约束**：`vx in [-0.80, +1.40] m/s`，`vy in [-0.60, +0.60] m/s`，`wz in [-1.60, +1.60] rad/s`
- **非对称平面椭圆**：`(vx / vx_max(sign(vx)))^2 + (vy / 0.60)^2 <= 1.0`
- **支撑扭转上限**：`|vy| / 0.60 + 0.35 * |wz| / 1.60 <= 1.15`
- **向心加速度上限**：`sqrt(vx^2 + vy^2) * |wz| <= 1.20 m/s^2`

配合切向加速度上限 `||dv*_xy||_2 <= 1.50 m/s^2`，合成水平加速度 `sqrt(1.50^2 + 1.20^2) = 1.9209 m/s^2 < 0.25 × 9.81 = 2.4525 m/s^2`（保留 >21% 裕度）。

- **Schmitt 站立锁滞回**：连续 10 步（`0.20 s`）满足 `|vx|<0.06, |vy|<0.05, |wz|<0.10` 进入站立锁；任一轴超 `0.10 / 0.08 / 0.16` 退出。
- **12-D 因果指令特征 `c_cmd`**（`CMD_SCALE = (1,1,2, 1,1,2, 2,2,4, 1,1,1)`）：
  `[v*_t (3), v*_{t+5} (3), dv*_t (3), sin(phi_t), cos(phi_t), m_walk_t]`，其中 `v*_{t+5}` 保持 `c_raw` 不变前推 5 步（`0.10 s`），无未来信息泄漏。

### 2.2 相位锁定动作合成器（`src/supermimic/data/vel_synthesizer.py`）

`scripts/data/prepare_omni_loco_v1.py` 从 LAFAN1（及可选 BONES-SEED）切分平地行走/站立片段，补齐 `KNEES_BENT_KEYFRAME` 对称站姿与 MuJoCo 阻尼最小二乘 IK 回退片段，经精确矢状面镜像（`src/supermimic/data/omni_mirror.py`，`y -> -y`）保证 `p(vy, wz) == p(-vy, -wz)`，并构建 `(vx=12, vy=7, wz=7, phase=8, K=8)` 稠密查找表：

- `data/library/loco_v1_compact.pt`（GPU 训练与 `H = 32` 想象 rollout）
- `deploy_artifacts/loco_v1_deploy_table.npz`（CPU `DeployCore` `< 0.15 ms` O(1) 查表）
- 切换采用 12 帧（`0.24 s`）航向不变局部余弦淡入淡出，最小驻留 15 帧（`0.30 s`），叠加残差根速度 warp（`WARP_DV_MAX = 0.35 m/s`、`WARP_DWZ_MAX = 0.60 rad/s`）。

### 2.3 网络、热启动与训练流程

- **网络（`HybridPolicy`）**：`obs [1, 1395]`（15 帧）+ `goal [1, 692]`（`10 × 68` 合成参考 + `12-D c_cmd`）→ `action [1, 29]`；内置 `HistoryAdapter`（`(512, 256) → 16-D`）与 6-D 特权 `xi` 辅助预测头（不导出至 ONNX）。`Critic` 隐藏层 `(512, 256)`，`err_dim = 8`，`xi_dim = 41`。
- **热启动**：`--warmstart-ckpt` 从基座 mimic checkpoint 对 `HybridPolicy` 与 170-D 世界模型执行 Layer-0 surgery。
- **采样与课程**：313 个可行速度体素自适应难例挖掘（`src/supermimic/envs/mdp/vel_commands.py`），默认 4 阶段 55,000 迭代（切换点 `20k / 30k / 40k`）。
- **核心附加奖励默认权重（`TrackingRewardCfg`）**：`w_omni_lin_vel = 1.0`、`w_omni_ang_vel = 1.0`、`w_omni_vel_win = -2.5`、`w_omni_upright = 1.0`、`w_omni_slip = -0.5`、`w_omni_clear = -12.0`、`w_omni_stand = -0.8`、`w_action_acc = -0.05`、`w_yaw_err_hinge = -0.15`（`thr = 0.60`）、`w_gyro_sat_hinge = -0.10`（`thr = 7.5`）。
- **启动与门控**：
  ```bash
  bash scripts/train/train_omni_walk_v1.sh
  bash scripts/train/gate_omni_walk_v1.sh logs/omni_walk_v1_2gpu/ckpt_latest.pt omni_walk_v1
  ```

---

## 3. Free-Walk V2（`--free-walk`）

### 3.1 设计变更：去除动作合成器

V2 用极简的 `FreeVelocityCommand`（`src/supermimic/envs/mdp/free_vel_commands.py`）取代 V1 的 313-bin 采样器、`Pi_F` 投影、二阶滤波、Schmitt 站立锁、相位时钟与 680-D 合成参考，策略直接接收 **3-D 原始速度指令** `(vx*, vy*, wz*)`（`FREE_CMD_SCALE = (1.0, 1.0, 2.0)`），通过成对采样 `(vx, +vy, +wz)` / `(vx, -vy, -wz)` 维持左右对称性。

### 3.2 36-D 下肢 AMP 判别器（`src/supermimic/policy/amp.py`）

- 特征严格限定于**下肢关节（`0..11`）与骨盆/踝节律**，**完全排除腰部（`12..14`）与双臂（`15..28`）**，避免将参考动作中的上身姿态偏置注入行走策略：
  ```text
  phi(s) [36-D] = [
    q_legs - q0_legs (12),
    dq_legs / 5.0    (12),
    root_z           (1),
    v_h              (3),
    w_b / 2.0        (3),
    proj_grav        (3),
    ankle_z [L, R]   (2)
  ]
  ```
- 判别器为带谱归一化（`spectral_norm`）的 MLP（`(512, 256)`），输入连续转移对 `[phi_t, phi_{t+1}] (72-D)`，默认 `lr = 1e-4`、`gp_weight = 10.0`、`batch_size = 2048`、`batches_per_update = 4`。
- 专家库由 `scripts/data/prepare_amp_loco.py` 构建至 `data/library/amp_loco_v2.pt`（fp16 转移对，严格平地直立门控：`pelvis_z in [0.68, 0.83] m`、`tilt < 12°`、`max(|dq_legs|) < 12 rad/s`、`min_frames >= 100`，并做矢状面镜像）。

### 3.3 连续余弦课程与双脉冲抗推（`FreeWalkCurriculumCfg`）

默认总计 **60,000 迭代**，仅从基座 checkpoint 热启动 170-D 世界模型（`--warmstart-wm-ckpt`），Policy/Critic 从零初始化；训练同时在仿真环境与想象 rollout 中注入水平/角速度脉冲扰动（默认上限 `dv_xy = 1.2 m/s`、`dw = (1.2, 1.2, 1.5) rad/s`，replay buffer 带 push mask 避免污染世界模型单步预测）：

| 阶段（进度 `u`） | `w_amp` | `cmd_scale` | `agile_prob` | `push_scale` | `imag_push_prob` | `mu_slide` 范围 |
|---|---|---|---|---|---|---|
| Phase 1 (`0.00 → 0.25`) | `1.00` | `0.50 → 0.75` | `0.00` | `0.00` | `0.00` | `[0.35, 1.25]` |
| Phase 2 (`0.25 → 0.55`) | `1.00 → 0.20` | `0.75 → 1.00` | `0.00 → 0.15` | `0.00 → 0.35` | `0.00 → 0.12` | `[0.25, 1.35]` |
| Phase 3 (`0.55 → 1.00`) | `0.20` | `1.00` | `0.15` | `0.35 → 1.00` | `0.12 → 0.35` | `[0.20, 1.35]` |

- **核心默认奖励权重（`TrackingRewardCfg`）**：`w_free_lin_vel = 1.0`、`w_free_ang_vel = 1.0`、`w_free_vel_win = -2.0`、`w_free_stand = -1.0`、`w_world_upright = 1.0`、`w_torso_ang_vel_xy = -0.35`、`w_waist_posture = -0.8`、`w_elbow_hyperext = -8.0`（`elbow_cap_rad = 1.30`）、`w_arm_posture = -0.6`、`w_free_slip = -0.6`、`w_free_clear = -12.0`、`w_free_flight = -2.0`、`w_free_alternate_support = -0.5`（`lag = 15` 步）、`w_base_z_vel = -0.5`、`w_leg_sym_reg = -0.15`。
- **启动**：
  ```bash
  RUN_NAME=free_walk_v2_alternate_2gpu bash scripts/train/train_free_walk_v2.sh
  ```

---

## 4. 本地 Sim2Sim 评测记录

> 以下均为 Unitree 官方 29-DoF MJCF 1 kHz 扭矩 PD **仿真（Sim2Sim）结果**，报告文件位于 `.gitignore` 忽略的 `deploy_artifacts/reports/`。9 个评测 profile 为：`standby`、`fwd`、`bwd`、`side_L`、`side_R`、`turn_L`、`turn_R`、`compound`（各 `8.0 s`）及编排 `sequence`（`26.5 s`）。

### 4.1 汇总对比

| 模型 | 地形 / 摩擦 | 真实硬件选项 | Trials | 存活率 | 无中止率 | 线速度 RMSE (mean / p95) | 偏航角速度 RMSE (mean / p95) | 最大倾角 (mean / max) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `omni_walk_v1_93k` (V1) | `flat` / `none` | IMU + waist coupling `(1.4, 0.95)` + roll `±0.7` | 144 (9×16) | 100% | 100% | `0.0352 / 0.0555 m/s` | `0.0615 / 0.1127 rad/s` | `8.17° / 13.07°` |
| `omni_walk_v1_93k` (V1) | `uniform_8mm` / `split_025_120` | 同上 | 144 (9×16) | 100% | 100% | `0.0476 / 0.0722 m/s` | `0.0871 / 0.1465 rad/s` | `8.15° / 12.78°` |
| `ckpt_0060000` (V2 `free_walk`) | `flat` / `none` | 标称（未开 IMU/waist 选项） | 9 (9×1) | 100% | 100% | `0.0642 / 0.1436 m/s` | `0.1028 / 0.1561 rad/s` | `6.29° / 7.15°` |

> V2 `ckpt_0060000` 报告中肘关节最大角度 `1.07 rad`（无 `> 1.57 rad` 过伸），躯干横滚/俯仰角速度 RMS 均值 `0.2269 rad/s`；目前仅为 `1 trial/profile` 标称平地冒烟结果，尚待补充 16-trial DR + 粗糙/split-mu + 真实硬件选项全量门控。

### 4.2 部署状态差异

- `export.py` 与 `sim2sim.py --cmd vel` 同时支持 V1（`OmniVelGoalSource`）与 V2（`FreeVelGoalSource`）。
- `scripts/deploy/bridge/g1_runner_bridge.py --mode vel` 当前仅实例化 `OmniVelGoalSource`（V1）；V2 的真机 runner 入口尚未接入。
