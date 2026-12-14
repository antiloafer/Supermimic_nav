# Ego-centric 视觉避障与落脚点规划 v2 设计文档（Ego-Vision Footstep-Planner v2 Spec）

> 现有 v1.1 采样器与分层规划器改造基线见 [FOOTSTEP_PLANNER_TRAINING_DESIGN.md](FOOTSTEP_PLANNER_TRAINING_DESIGN.md)。离散落脚点跟踪接口与 `17-D g_step` 契约见 [FOOTSTEP_PLANNER.md](FOOTSTEP_PLANNER.md)。世界模型与方法细节见 [METHOD.md](METHOD.md)。实机部署参考见 [DEPLOY_G1.md](DEPLOY_G1.md)。

> **文档状态**：**v2.4（Phase 1 已完成代码落地、深度审计加固、`335/335` 自动化测试与 1 kHz RealG1 `sim2sim` 实测验收 · 可直接进入 Phase 2 实施）**。面向 **Unitree G1（PC2 Orin NX + 头部 Livox Mid-360 + 头部 RealSense D435i）** 的**局部自我中心（Ego-centric）视觉行走与复杂多障碍避障**演进路线。在**零改动复用 v1.1 已验证底层控制资产**（`footstep_walk_v3_60k` `17-D g_step` 策略、`170-D WorldModel`、`LandabilityHead_0`）的前提下，分 **Phase 1（换脚主规划止抖、无 ID 轨迹连续性去犹豫、BEV 聚类感知闭环与 `sim2sim.py` 多障碍物理/Raycast 评测场 · `[已验收]`）→ Phase 2（纯圆柱密度/构型课程 + 局部 2.5D 栅格 + GRU + `K = 6` Teacher 端到端规划器）→ Phase 3（纯深度/双传感器 Student 盲区记忆蒸馏）** 三阶段落地。
>
> **Phase 1 实测验收摘要（2026-12-11，详见 §6.1）**：`uv run ruff check` `0` 错误；既有 15 个套件 `321` 用例 + 新增 `tests/test_ego_planner_stability.py` `14` 用例共 **`335/335` 100% 通过（`0` 跳过，零重依赖子进程隔离全过）**；RealG1（`uniform_8mm + split_025_120 + waist-coupling + dorsal-imu`）1 kHz 闭环中，`path_obs_static` 完成率由 **`25.0% (1/4)` 提升至 `100.0% (4/4)`**（零反复翻边）、`path_obs_dynamic` 保持 **`100.0% (4/4)`** 零回归，步内 `target_u1_w > 2 cm` 跳变率由 **`27.35%` 降至 `1.19%`**（纯 `HOLD_STEP` 帧 `0.00%`），局部 `u_2 > 5 cm` 跳变率由 **`45.58%` 降至 `0.79%`（相对下降 `98.27%`）**；`ego_suite` 全 5 场景 20 回合 RealG1 双传感器闭环 **`20/20 (100%)` 存活且全 5 场景（含动态横穿人群场 `ego_dynamic_crowd`）达成 `0` 真实物理接触碰撞**（较单传感器 `d435`/`mid360` 的 `3`/`4` 次物理碰撞实现 **`-100%` 碰撞清零**）。

<details>
<summary><b>v2.2 → v2.4 修订记录（Audit & Final Alignment Changelog）</b></summary>

1. **物理与控制契约修正（v2.3）**：`xi_exp(phi)` 改为在固定触地系 `F_stance_td` 内围绕承诺 CoP `r_cop0_commit` 正向传播（并抑制 `phi >= 0.95` 晚触地触发、补全 `CLOSING_SNAP`/`CAPTURE_STOP` `xi_td1`）；补齐 Phase 1 `ego_intent` 虚拟 `2.25 m` 局部 `SE2Path` 桥接与 `FootstepGoalSource` Standby 旁路；锁定 `HYBRID_TIER_HOLD_STEP` 优先级（绕过 `MidSwingTargetLock` 收缩与 `_try_closing_snap`）、窄门净空滞回与 `DCMFootstepQP` `0.5 * w * ||p - p_prev||^2` 加权/零化规则；以 `step_triggered_hold: bool = False` 保持旧 `12.5 Hz` 单测 100% 兼容。
2. **传感器、坐标与栅格闭环修正（v2.3）**：`G1HeadSensorMountCfg` 默认切换为 G1 EDU 真实**倒装 Mid-360**（`roll = π`，`el_eff ∈ [-52°, +7°]`）；补全 `g1_29dof.xml` 与 `mjlab/g1.xml` `torso_link` `1.0 cm` Z 偏移、`head_link` 为 `<geom>`、外旋 XYZ `rpy` 约定、专用 `group=4`（含 `sim2sim.py:4397` `opt.geomgroup[4] = 1` 视频可见性）与 12 参 `mj_multiRay(..., normal=None, ...)` + `flg_static=True`；新增高度带门控 3D ray-clearing、局部地平面补偿与距离相关 `z_ground_clear(r)`、传感/距离自适应非负 log-odds（`L ∈ [0.0, +4.0]`，`occ = tanh(L/2)`）、步内固定 `F_stance_td` + 换脚单次滚动 + `vis_conf < 0.15` 过期清零；修正有界聚类 `F_stance_td → odom` 坐标变换、递归 PCA / 空间分块（`r_split_max <= 0.20 m` + 墙面内缩偏置）、`10 Hz` 1-to-1 速度跟踪（切分墙段禁用速度）与前向走廊威胁排序（`M_qp = 12–16` / `M_sampler = 6`）。
3. **高度阈值与 Phase 2/3 契约统一（v2.3）**：锁定 `G1_LOW_OBS_HEIGHT_MAX = 0.20 m`（零破坏对齐 v1.1 全部 5 处代码；BEV 按 `0.22 m` 切分、`occ_low`-only 聚类输出 `height = 0.18 m`、低矮训练柱 `h ∈ [0.12, 0.19] m`）；Phase 2 `DCM-ESDF QP` 锁定 `N = 4` 优化视野 + 双 ESDF（`esdf_low_union` / `esdf_body`）+ 动态聚类 `DynamicObstacleTube` 混合约束；补全 `step_delta` 步中 `[0, 0, 0]` / DS 语义、ONNX 双输出 `(raw_output [B,166], h_next [B,128])`、`LandabilityHead_0` 输入与推力未校准提示、Stage 2 `mjlab` 物理外层 `T = 8–12` 步展开、Student `(2×48×64)` / `(2×72)` / `occ_blind_hat (2×32×32)` 与 `GridEncoder` `1×1` 瓶颈参数核算。
4. **代码库接线与终版补齐（v2.3–v2.4）**：补齐 `stance_estimator.py`、`g1_common.py`（粗糙度 `half_xy` 拓宽与 `StepFrictionPatcher` 跳过 `ego_obs_*`）、`sim2sim.py` 4 处集成钩子与 §1/§3/§6 数值口径；v2.4 新增：① Phase 2 `EgoFootstepSamplerNet` 显式输入 **`prev_plan_shifted (B, 28)`**（训练期 `15–20%` dropout，对齐下游实际选中/修正轨迹，总参 `~270k`）；② `ego_suite` 报告显式纳入 **`contacts_per_m`（单位距离碰撞率）、`forward_efficiency`（前进效率）与 `hesitation_time_frac`（停滞/犹豫时间占比）** 及可选 `--ego-long`（`20 m / 60 s`）耐久模式；③ 补注 `LOCAL_GOAL` 末端可沿用 `HybridGoalAnchor` 视觉伺服、`Gen 2+` 可评估 `g_step` 增补 `T_2`。

</details>

---

## 1. 背景与 v1.1 基线暴露的四类核心问题

v1.1（Pre-M0 与 M0–M4）已完成 `footstep_walk_v3_60k` 控制器、`LandabilityHead_0`（`AUROC = 0.9759, ECE = 0.0043`，静态无推力域）、`Sampler_1 v2`（`K = 4, M_mode = 3`）及纯 NumPy `HybridFootstepPlanner` 1 kHz `sim2sim` 闭环验证。但结合 RealG1（`uniform_8mm + split_025_120 + waist-coupling + dorsal-imu`）诊断录像与轨迹日志（`deploy_artifacts/reports/videos_m4_diag/footstep__footstep_walk_v3_60k__path_obs_{static,dynamic}.json`），当前范式存在 **4 个结构性瓶颈**：

| # | 问题类别 | v1.1 实测证据与代码根因 | v2 解决思路 |
|---|---|---|---|
| **1** | **无外接里程计导致全局位置漂移** | `StanceStateEstimator`（`deploy/stance_estimator.py:1355-1385`）为纯本体腿式航位推算，无法观测支撑脚线性 XY 打滑；低摩擦面单步最大滑移 `stance_slip_xy_max_m = 6.40–6.79 cm`（RMS `1.47–1.91 cm`）会累积为永久世界坐标偏移——底层局部落脚误差均值仅 `td_xy_err_mean_m = 1.29–1.35 cm`（最大 `3.74–4.36 cm`），但世界系落脚误差均值已放大至 `world_td_xy_err_mean_m = 2.55–4.67 cm`、峰值达 **`world_td_xy_err_max_m = 8.73–10.29 cm`**。现有 `HybridGoalAnchor` 仅挂在点目标抓取模式，未服务路径跟随。 | **任务范式去全局化**：转向 **Ego-centric 局部规划**，全部感知与落脚决策在当前支撑脚系 `F_stance` 内闭环；仅需 **`tau_mem = 1.5 s`**（约 `3–4` 步 1/e 衰减常数，`< 0.15` 置信度自动驱逐）短时局部步移 `(dp_step, dpsi_step)` 维持脚下盲区记忆，摆脱对全局不漂移 SLAM/LIO 的强依赖。 |
| **2** | **路径发散（对称障碍前举棋不定）** | `path_obs_static`（RealG1）中障碍正挡 `(1.15, 0.0)`，机器人 `t = 0.76–10.9 s` 连续经历“左转 `+26.4°` → 倒退右转 `-30.9°` → 续右偏至 `-38.7°` → 硬扳回左 `+31.8°`”，最终 `16 s` 超时未完赛（RealG1 完成率由 `75%` 跌至 `25%`）。根因：① 无状态前馈网络 + `bilateral_cf_bif = 55.3%`；② `_rank_sampler_modes` 同侧加分仅 `+0.30`、Stage-4 A\* 仅 `+0.25`；③ `hybrid_planner.py:1267-1272` `set_obstacles()` 无条件清零 `_prev_bypass_side`（被 `core.py:2015, 2140, 2160 → hybrid_planner.py:2757` 频繁调用）；④ Stage 2 RL 为单步 bandit，无闭环犹豫惩罚。 | Phase 1 立即修复全部 `set_obstacles()` 清零链路，采用 **无 `obs_id` 强轨迹连续性代价 + 中点横向趋势惯性**；Phase 2 引入 **GRU 时序记忆 + 多步闭环 RL（`T = 8–12` 步）**，从网络与训练目标层面根除犹豫。 |
| **3** | **前瞻步数偏少且规划“会飘”** | ① `g_step` 仅传 2 步，规划器内部 `K = 4` 步（位移 `~0.8–1.1 m`）短于单障有效绕行直径（`1.12 m`），且 `sim2sim.py:4835` 可视化中 `steps[2:4]` 透明度仅 `0.20` 近乎不可见；② `path_obs_static` `350` 个同一步内帧中，规划目标 `target_u1_w`（`compensate_u1_slip` 前）单帧跳 `> 2 cm` 达 **`96/350 (27.4%)`**、`> 5 cm` 达 **`43` 次**（最大 `15.20 cm / 25.95°`；经滑移补偿后的局部 `g_step` `u_1` 最大跳 `14.28 cm / 25.39°`），`g_step` 局部 `u_2`（相对 `u_1`）跳 `> 5 cm` 达 **`160/350 (45.7%)`**、`> 10 cm` 达 **`90` 次**（最大 `67.24 cm`）。根因：步内 `12.5 Hz` 无条件全重规划 + `DCMFootstepQP` 无相对上一拍平滑正则 + 50 Hz `cached_qp` 经 `exp(omega_0 * t_rem)` 放大 `xi_dcm` 估计噪点。 | ① Phase 1 改为 **换脚主规划（`phi == 0`）+ 步中静默锁与事件触发重规划 + QP 时序平滑项**，并清晰绘制全部规划步；<br>② Phase 2 将规划器前瞻扩至 **`K = 6` 步**（约 `1.8–2.4 m / 2.5 s`），匹配传感器有效量程与完整绕障视距。 |
| **4** | **障碍物过于简单、任务时长过短** | `sim2sim.py` 当前仅 `2` 个路径场景（`path_obs_static` / `path_obs_dynamic`）各含 **`1` 个单圆柱装饰障碍**（`r = 0.18 m`，无 MuJoCo 物理碰撞、无视觉遮挡；另旧 `planner_obstacle` 含 `1` 个 `r = 0.20 m` 圆柱），路径总长仅 `1.65–2.80 m`（`12–16 s`）；训练数据中仅 slot 0 阻塞路径，其余槽位被推至 `1.45–2.65 m` 远；训练回合仅 `10 s`。 | 训练期统一收敛为 **纯圆柱原语 + 密度/构型课程**（稀疏绕桩、双柱窄门、高密泊松柱林、密排柱列、低矮短柱与动静混合，`20–30 s`），GPU 零分支向量化生成；评测期 `sim2sim.py` 用 `MjSpec` 注入 **4 个不同密度/构型圆柱物理场 + 1 个真墙/箱体聚类泛化专项场（`12–14 m / 36–42 s`）** 与双传感器 `mj_multiRay`。 |

---

## 2. 架构不变量与总体数据流

### 2.1 四条核心架构不变量

在完整保留 v1.1 三条不变量的基础上，新增 v2 核心不变量 #4：

1. **`170-D DynamicsMLP` 保持任务无关与平地动力学兼容**：本轮聚焦 **平地（含 `rough_flat ±8 mm`）+ 2D/3D 障碍物避障**（`dz = 0`），不改动 `world_model/dynamics.py`、`FootContactHead` 或 `e11c_0220000` 热启动契约。
2. **`17-D g_step` 与 `FootstepWalkPolicy` 零破坏复用**：Phase 1–2 底层 50 Hz 全身策略（`footstep_walk_v3_60k`）及其 `17-D g_step` / ONNX IR ≤ 9 导出契约保持零改动；所有规划、记忆与视觉感知演进均封装在规划层与传感器前端。*（远期 `Gen 2+` 备注：若后续重训底层策略，可单独评估仅在 `g_step` 增补下一步周期 `T_2` [`17-D → 18-D`] 以传递步频节奏，不引入 `u_3..u_6` 避免底层过拟合远端规划。）*
3. **机载部署包严格零重依赖隔离**：`supermimic.planner`（含 `hybrid_planner.py`、栅格/ESDF 工具、NumPy/ONNX 推理）与 `supermimic.deploy` 保持**零导入 `torch` / `mjlab` / `mujoco`**（BEV EDT 采用纯 NumPy 实现，不强依赖 `scipy`）；`sim2sim.py` 保持零导入 `torch` / `mjlab`。
4. **全程局部自我中心闭环（v2 新增）**：规划器与视觉编码器所有输入/输出均定义在当前重力调平支撑脚系 `F_stance`（步内固定于触地系 `F_stance_td`）内，**不依赖全局世界坐标地图或全局 SLAM**；跨步视觉记忆仅依赖 `StanceStateEstimator` 提供的单步相对位移 `(last_step_delta_xy, last_step_delta_yaw)`。

### 2.2 系统总体架构

#### (a) 部署期 / `sim2sim` 闭环架构（Phase 2 目标架构；Phase 1 路径见下方说明）

```text
+------------------------------------------+    +----------------------------------------+
| 头部 Mid-360 (倒装 360°×[-52°,+7°])       |    | 头部 D435i (87°×58°, [0.30, 3.50] m)   |
|  10 Hz 球面点云 ([0.15, 5.00] m, 全周)    |    |  30 Hz 前视稠密点云 (近距/低矮障碍)     |
+--------------------+---------------------+    +-------------------+--------------------+
                     \                                              /
                      v   (旋转 +dpsi_slip 写入 F_stance_td + 换脚单次滚动)   v
          +------------------------------------------------------------------+
          | LocalEgoGridBuilder (纯 NumPy, < 0.35 ms)                         |
          |  输出 4×64×64 局部 2.5D 栅格 (x∈[-1.00,+3.48], y∈[-2.24,+2.24] m) |
          |  [occ_low, occ_body, esdf_norm, vis_conf] + 双裸米制 ESDF        |
          +--------------------------------+---------------------------------+
                                           |
[自我中心意图 ego_intent (10-D)] ----------+------> [EgoFootstepSamplerNet (CNN + GRU)]
  · VEL_HEADING: (v_x, v_y, w_z)           |         · 输入: local_grid + obs_state(34/40) + ego_intent
  · LOCAL_GOAL:  (dx, dy, cos/sin dpsi)    |                 + step_delta(3) + prev_plan_shifted(28) + h_{t-1}
[StanceStateEstimator + Leg State] --------+         · 节拍: 换脚主规划 (phi==0) + 事件触发
  · 局部速度/DCM + 单步步移 + (q_legs,dq_legs)       · 输出: K=6 步链式落脚序列 (M_mode=3) + h_t
                                           v
                  +-------------------------------------------------+
                  | 纯轨迹连续性排序 + LandabilityHead_0 (u_1..u_2)  |
                  |  + 远端 u_3..u_6 ESDF/运动学评分                 |
                  +------------------------+------------------------+
                                           v
                  +-------------------------------------------------+
                  | DCM-ESDF Convex QP (N=4, 双 ESDF + 动态 Tube    |
                  |  + 0.5*w_prev 时序平滑)                         |
                  |  + 事件触发 HOLD_STEP / MidSwingTargetLock      |
                  |  + 失败回退: 局部 A* / 2步 Capture-Stop         |
                  +------------------------+------------------------+
                                           v
                              [17-D g_step] (契约零改动)
                                           v
                     [FootstepWalkPolicy (ONNX IR<=9, 50 Hz)]
```

> **Phase 1 接线说明（零重训直接闭环）**：Phase 1 不引入 `EgoFootstepSamplerNet` 或 `DCM-ESDF QP`，而是将 `LocalEgoGridBuilder` 输出路由至 **`extract_bounded_obstacle_tubes()`（有界半径切分 + 10 Hz 1-to-1 质心速度估计）→ `F_stance_td` 转 `odom` → 前向走廊威胁排序（`M_qp = 12–16` 给 QP/A\*，前 `M_sampler = 6` 给现有 v1.1 `Sampler_1 v2 (K=4)`）→ `LandabilityHead_0` → `DCM-DCBF QP (w_prev)`**，并通过 Phase 1 `ego_intent` 虚拟 `2.25 m` 局部 `SE2Path` 桥接器直接驱动现有 `HybridFootstepPlanner`。

#### (b) 训练期两阶段 Teacher-Student 与多步闭环 RL 流程

```text
Stage A (Phase 2 — Teacher: 局部栅格 + GRU, 零图像渲染, GPU 极速训练)
  [纯圆柱原语 + 密度/构型课程: 稀疏绕桩/双柱窄门/高密泊松林/密排柱墙/低矮柱/动静柱, 20–30 s]
       │
       ├──> GPU 解析射线-圆柱遮挡光栅化 (O(N_rays·N_max), N_max=40) -> 4×64×64 local_grid
       │        (叠加 3.5 节外参/空洞/丢点/延迟 DR)
       ├──> Step 1: 时序一致多障碍示范 (8–16 步序列, 逐拍 WTA + Teacher-Forced BPTT + 辅助盲区监督)
       └──> Step 2: 多步闭环 RL (T = 8–12 步 / ~3.5–5.5 s 外层 rollout 在向量化 mjlab 物理中运行)
              · 冻结 Policy_0 闭环推演状态与 local_grid
              · 冻结 170-D WM_0 (H=36, 0.72 s) + target_critic + LandabilityHead_0 逐拍评估/塑形近端 u_1..u_2
              · 奖励: 沿意图净前进 - 犹豫/航向震荡 - 双 ESDF 碰撞 - 不可落地风险

Stage B (Phase 3 — Student: 可选纯 D435i 或精简射线输入, 零显式建图 DAgger 蒸馏)
  冻结 Teacher -> MuJoCo/Warp 真实双传感器 Raycast (N_max=40 mocap 障碍体) + 深度退化 DR
       └──> Student (Depth-CNN (2×48×64) + Mid360极坐标 (2×72) + GRU)
              · 主头: 模仿 Teacher 的 K=6 步落脚分布
              · 辅助头: 重建脚下盲区局部占据图 occ_blind_hat (2×32×32 @ Δ=0.07 m)
```

---

## 3. 自我中心任务接口、双传感器仿真与局部栅格契约

### 3.1 自我中心意图输入契约 `ego_intent`（`10-D float32`）

为同时支持“纯自我中心自主巡航/遥控避障”与“短程局部视觉目标趋近”，规划器统一接收定义在当前支撑脚系 `F_stance`（步内 `F_stance_td`）下的紧凑意图向量 `ego_intent (10,)`（可与 v1.1 的 `SE2Path` 路径跟随模式无缝共存）：

| 切片 | 字段 | 维度 | 语义、范围与边界回退规则 |
|---|---|---:|---|
| `[0:2]` | `intent_mode` | `2` | one-hot：`[1, 0]` = 速度/方向巡航（`VEL_HEADING`）；`[0, 1]` = 局部相对目标停驻（`LOCAL_GOAL`） |
| `[2:5]` | `cmd_vel` | `3` | `[v_x_des, v_y_des, w_z_des]`（`F_stance` 系；合法范围 `v_x_des ∈ [-0.30, +0.80] m/s`，`v_y_des ∈ [-0.30, +0.30] m/s`，`w_z_des ∈ [-0.80, +0.80] rad/s`；如直行巡航 `[0.55, 0.0, 0.0]`） |
| `[5:9]` | `local_goal` | `4` | `[dx_g, dy_g, cos(dpsi_g), sin(dpsi_g)]`：<br>· `LOCAL_GOAL`：局部目标相对位姿，距离截断 `<= 4.0 m`；<br>· `VEL_HEADING`（`||v_xy|| >= 0.05 m/s`）：沿期望前进方向 `2.5 m` 处的虚拟引导点（朝向与 `atan2(v_y_des, v_x_des) + clip(w_z_des * 1.0, -pi/3, pi/3)` 对齐）；<br>· `VEL_HEADING` **原地转向**（`||v_xy|| < 0.05 m/s` 且 `|w_z_des| >= 0.05 rad/s`）：设 `dx_g = 0.0, dy_g = 0.0, dpsi_g = clip(w_z_des * 1.5, -pi/2, +pi/2)`；<br>· 零指令空闲（`||v_xy|| < 0.05` 且 `|w_z_des| < 0.05`）：设 `[0, 0, 1, 0]`，在 `DS-stop` 时保持待机、在摆动中按 `stop_req = 1.0` 安全收步。 |
| `[9:10]` | `stop_req` | `1` | 外部主动停驻请求（`0.0` 行进 / `1.0` 尽快安全收步至 `DS-stop`） |

#### Phase 1 `ego_intent` → `HybridFootstepPlanner` / `FootstepGoalSource` 桥接契约

由于 v1.1 `FootstepGoalSource`（`deploy/core.py:1864-1896`）在 `not _has_finite_goal and not _has_active_path() and not _scripted_queue` 时会永久锁死在 Standby `MODE_DS_STOP`，且 `HybridFootstepPlanner.plan_step()`（`hybrid_planner.py:2488, 2818, 3164, 3394`）在 `self._path is None` 时会将 `at_terminal=True` 并关闭双侧 A\* 绕障种子与 `prefer_bypass_over_stop`，Phase 1 必须明确以下桥接逻辑：

1. **`FootstepGoalSource` & `DeployCore` 接口扩展（`deploy/core.py`）**：
   - 新增 `set_ego_velocity_intent(ego_intent: np.ndarray | None)` 与 `_has_ego_intent() -> bool`（当 `_ego_intent is not None` 且未处于“已在 `MODE_DS_STOP` 下的纯零指令空闲”时返回 `True`——若在摆动中收到零指令空闲，先保持 `_has_ego_intent() == True` 并等价置位 `stop_req = 1.0` 经规划器安全收步触地，严禁在 `core.py:1864` 凌空跳入 Standby `MODE_DS_STOP`）；
   - 在 `core.py:1864-1869` Standby 门禁与 `_choose_initial_swing_mode()`（`core.py:2017`）中纳入 `_has_ego_intent()`，使纯自我中心模式可从 `DS-stop` 正常起步；
   - 在 `DeployCore.step()`（`core.py:2527-2578`）新增可选 `ego_intent` 与局部障碍/栅格刷新钩子，支持外部调度器或 `sim2sim.py` 逐拍传入 `ego_intent`；
   - 当 `stop_req >= 0.5` 时，不立即中断摆动腿，而是通过规划器触发安全收步（见 4.2 节）并在触地后进入 `MODE_DS_STOP`。
2. **滚动 `2.25 m` 虚拟局部 `SE2Path` 合成（`planner/hybrid_planner.py`）**：
   - 当规划器收到 `ego_intent` 且无外部全局 `SE2Path` 时，每次规划拍在固定触地系 `F_stance_td`（再映射至当前规划 odom 系）下沿 `cmd_vel` / `local_goal` 方向合成一条长度 `2.25 m` 的滚动虚拟 `SE2Path`（`VEL_HEADING` 下若 `|w_z_des| > 0.05` 按恒定曲率弧线采样，否则沿前进方向直线采样；原地转向时构造原地旋转局部航向目标）；
   - **`VEL_HEADING` 模式**：强制 `is_terminal = False`，禁用 `at_terminal`、`_try_closing_snap` 与终点对接逻辑（除非 `stop_req >= 0.5`），保持 `prefer_bypass_over_stop = True` 并为 Stage-4 A\* 提供双侧绕障种子；
   - **`LOCAL_GOAL` 模式**：将虚拟路径终点锚定在 `[dx_g, dy_g, dpsi_g]`，仅当距目标 `< 0.45 m` 时开启终点对接与 `closing_snap`；*（视觉目标精准停驻扩展备注：后续需要走近特定视觉物体精确停驻/操作时，可直接沿用并扩展 `planner/terminal_stance.py` 中现有的 `HybridGoalAnchor` 近距 `<= 1.5 m` 视觉伺服与 `<= 0.35 m` 近足盲区 FK 递推逻辑，无缝对接 `LOCAL_GOAL` 模式。）*
3. **向后兼容**：保留旧 `set_path(se2_path)` 与 `set_goal()` 完整分支，既有 `path_suite` 零回归。

### 3.2 Unitree G1 头部双传感器安装外参与视界规格（单一事实源）

经核查仓库 `deploy_artifacts/unitree_mujoco/unitree_robots/g1/g1_29dof.xml`（`L201, 209, 213`）与 `mjlab` `unitree_g1/xmls/g1.xml`（`L174, 178, 187`）：
- **`head_link` 是挂在 `torso_link` 刚体上的 `<geom>`，而非 `<body>`**（两套 XML 中 `mj_name2id(m, mjOBJ_BODY, "head_link") == -1`，无颈部自由度）；
- **两套 XML 存在 `1.0 cm` `torso_link` 原点 Z 偏移**：`g1_29dof.xml` 中 `pelvis → waist_roll_link (z=0.035) → torso_link (z=0.019)` 合计 `z = 0.054 m`（`head_link` geom 位于 `z = -0.054`）；`mjlab/g1.xml` 中 `pelvis → waist_roll_link (z=0.044) → torso_link (z=0.000)` 合计 `z = 0.044 m`（`head_link` geom 位于 `z = -0.044`）。
- **外参旋转约定**：`G1HeadSensorMountCfg` 统一采用**右手系（`+X` 前 / `+Y` 左 / `+Z` 上；传感器局部系同约定，`+X` 为前视光轴/雷达零度方位）外旋 XYZ（等价内旋 ZYX）欧拉角 `rpy = (roll, pitch, yaw)`**，即 $R_{\text{torso}\leftarrow\text{sensor}} = R_z(\text{yaw}) R_y(\text{pitch}) R_x(\text{roll})$（其中 `+pitch` 为低头下倾），并自动按 XML 补偿该 `1.0 cm` Z 偏移（或通过 `MjSpec` `<site>` 锚定在一致的 pelvis 相对高度）。

下表为**全文档唯一传感器规格基准**（Unitree G1 EDU 标称参考值，**上真机前须按实机 URDF/标定 TF 覆盖**）：

| 传感器 | 父刚体 | 标称外参 `(pos [m], rpy [rad])`（相对 `g1_29dof.xml` `torso_link`；`mjlab/g1.xml` `z + 0.010 m`） | 视场角（FOV） | 有效量程 | 采样率、延迟与射线分辨率 |
|---|---|---|---|---|---|
| **RealSense D435i**（前视深度） | `torso_link` | `pos = (0.058, 0.018, 0.420)`<br>`rpy = (0.0, +0.831 [47.6° 下倾], 0.0)` | 水平 `87°` × 垂直 `58°` | **`[0.30, 3.50] m`**（低精度尾段至 `4.5 m`） | `30 Hz`（每 1–2 个 50 Hz 控步），延迟 **`20–60 ms`**；<br>`sim2sim` CPU 默认 `48×36`（`W×H = 1,728` 射线，可选轻量 `32×24`）；Phase 3 Student 深度输入 `64×48`（`W×H` → 张量 `(2×48×64)` `C×H×W`） |
| **Livox Mid-360**（全周雷达，**默认倒装**） | `torso_link` | `pos = (0.000, 0.000, 0.406)`<br>**默认倒装 (`mid360_inverted=True`)**：`rpy = (π, +0.040 [2.3° 前倾], 0.0)`<br>*（消融选项 `mid360_inverted=False` 正装：`rpy = (0.0, +0.040, 0.0)`）* | 水平 **`360°`** × 有效垂直 **`[-52°, +7°]`**（前向 `[-54.3°, +4.7°]`，后向 `[-49.7°, +9.3°]`，距脚全周约 `0.98 m`、前向约 `0.90 m` 起覆盖地面与低矮障）<br>*（正装消融为 `[-7°, +52°]`，仅作对比）* | **`[0.15, 5.00] m`**（规划截断；硬件量程 `> 40 m`） | `10 Hz`（每 5 个 50 Hz 控步），积分延迟 **`40–100 ms`**；<br>`sim2sim` CPU 默认 `12 线 × 90 方位角 = 1,080` 射线（可选高密 `16×120 = 1,920` 或 Mid-360 真实非重复玫瑰花型 `(az, el)` 方向表） |

> **为什么 Mid-360 必须默认倒装？** `g1_29dof.xml` 站立姿态下 `pelvis ≈ 0.79 m`、`torso_link ≈ 0.85 m`（`+0.054 m`），雷达离地约 `1.25 m`。若正装（`[-7°, +52°]` + `2.3°` 前倾），最低射线 `-9.3°` 在 `1 m / 2 m / 3.5 m` 处高度仍为 `1.09 m / 0.92 m / 0.68 m`，会 100% 漏检全部 `occ_low`（`<= 0.20 m`）与 `< 0.68 m` 箱体；采用 Unitree G1 EDU 真实倒装（`roll = π`，有效 `[-52°, +7°]`）后，全周约 `0.98 m`（前向 `~0.90 m`）以外的低矮障、短墙与全身障均可稳定覆盖，仅 `< 0.98 m` 脚下近场交给 D435i 与短时滚动盲区记忆接力！

**Geom Group 与自遮挡隔离规则（MuJoCo 3.16.0 & `mjlab` 实测约束）**：
- `mujoco.mj_multiRay` 与 `mujoco_warp.rays` **均不按 `contype`/`conaffinity` 过滤**，仅支持 **`geomgroup`、`flg_static` 与单个 `bodyexclude`**。
- 在 `g1_29dof.xml` 中，全部 `37` 个机器人碰撞 geom（骨盆、腿、臂、腕、躯干）与 `floor` 同在 **`group=0`**（`36` 个视觉网格在 `group=1`），实测 `bodyexclude = torso_link` 下 D435i 射线在自然站立姿态仍会命中 `left/right_wrist_yaw_link`；在 `mjlab/g1.xml` 中视觉为 `group=2`（`35`）、碰撞为 `group=3`（`33`），且 `RayCastSensorCfg.include_geom_groups` 默认为 `(0, 1, 2)`（命中视觉网格而跳过 `group=3` 碰撞体）。
- **统一隔离方案**：
  1. 在 `sim2sim.py` 与 `mjlab` 中，通过 `MjSpec`（`inject_obstacles_into_spec` 与 `g1_common.py:439`）将**全部注入障碍物（`ego_obs_*`）与地面（`floor`、`sm_rough_geom_*`）统一分配至专用 `group = 4`**（同时保持 `contype=1, conaffinity=1` 参与真实物理碰撞）；因 MuJoCo 3.16.0 中 `mujoco.MjvOption().geomgroup` 默认 `[1, 1, 1, 0, 0, 0]`（默认隐藏 `group 3–5`），**`sim2sim.py:4397`（及使用 MuJoCo 渲染的 `mjlab` 视图）必须显式设置 `opt.geomgroup[4] = 1`**，确保 `group = 4` 的地面与障碍物在 `.mp4` 录像中正常可见；
  2. 调用 MuJoCo 3.16.0 **12 参数签名**：
     `mujoco.mj_multiRay(m, d, pnt, vec, geomgroup, flg_static=True, bodyexclude=torso_link_id, geomid=geomid, dist=dist, normal=None, nray=nray, cutoff=cutoff)`（必须 `flg_static=True` 才能命中 `worldbody` 静态障碍与地面）；
  3. 消融开关 `include_robot_arms`：
     - `include_robot_arms = False`（默认干净几何基线）：`geomgroup = np.array([0, 0, 0, 0, 1, 0], dtype=np.uint8)`（`mjlab` 显式设 `include_geom_groups=(4,)`），仅扫地面与障碍，彻底消除摆臂/手腕误遮挡；
     - `include_robot_arms = True`（自遮挡消融）：`g1_29dof.xml` 设 `geomgroup = [1, 0, 0, 0, 1, 0]`、`mjlab` 设 `include_geom_groups=(3, 4)`，并强制 `bodyexclude = torso_link_id` 剔除头壳与躯干。

### 3.3 统一局部 2.5D BEV 栅格契约 `local_grid`（`4 × 64 × 64 float32`）

**核心设计决策**：将 Mid-360 与 D435i 点云在**几何层而非像素层**融合进以固定触地支撑脚系 `F_stance_td` 为原点的固定尺寸局部栅格（纯 NumPy 维护，机载耗时 `< 0.35 ms`，不含 Phase 1 有界聚类 `< 0.35 ms`）：

- **物理覆盖与数组索引约定**：
  - 纵向 **`x ∈ [-1.00, +3.48] m`**（总长 `4.48 m`，`Nx = 64` 格，分辨率 **`Δ = 0.07 m/cell`**）；
  - 横向 **`y ∈ [-2.24, +2.24] m`**（总宽 `4.48 m`，`Ny = 64` 格，分辨率 **`Δ = 0.07 m/cell`**）；
  - 内存布局 `(C=4, Nx=64, Ny=64)`：`ix = floor((x - (-1.00)) / 0.07) ∈ [0, 63]` 对应 `+X` 前向，`iy = floor((y - (-2.24)) / 0.07) ∈ [0, 63]` 对应 `+Y` 左侧；格心坐标 `(x_c, y_c) = (-1.00 + (ix + 0.5)Δ, -2.24 + (iy + 0.5)Δ)`。
- **统一低矮/全身高度阈值与距离相关地面滤波**：
  - 在 `planner/types.py` 锁定全局唯一常量 **`G1_LOW_OBS_HEIGHT_MAX = 0.20 m`**（与 v1.1 `dcm_dcbf_qp.py:324,745,971`、`hybrid_planner.py:570,613`、`spatiotemporal_astar.py:489,828`、`sim2sim.py:4766` 中的 `obs.height > 0.20` 100% 一致，零回归）；
  - 为防止 §3.5 传感器外参 DR（`roll/pitch ±2.5°`、`pos ±2 cm`）与 `rough_flat ±8 mm` 将远处平地抬升为假障碍（未补偿时 `3 m` 处平地可高达 `3.0·sin(2.5°)+0.028 = 0.159 m`），每帧先对近场（`r <= 2.5 m`）低点候选执行轻量地平面倾角补偿（trimmed-LS / 3-点 RANSAC，当有效地面点 `>= 15` 时将残余倾角压至 `< 0.6°`），随后应用距离相关地面清零阈值：
    $$z_{\text{ground\_clear}}(r) = 0.045 + 0.015 \cdot r \quad (\text{m})$$
    （`r = 1.0 m → 0.060 m`，`r = 2.0 m → 0.075 m`，`r = 3.48 m → 0.097 m`，全程安全低于 `0.12 m` 最小低矮障高度且高于残余倾角与 `±8 mm` 粗糙起伏）；
  - **BEV 双层高度切分（留 `2 cm` 传感器测距缓冲）**：
    - `occ_low`：`z ∈ [z_ground_clear(r), 0.22] m`；
    - `occ_body`：`z ∈ (0.22, 1.55] m`。
- **传感/距离自适应点云过滤与 log-odds 写入**：
  - 内部维护非负占据证据状态 $L_{\text{low}}, L_{\text{body}} \in [0.0, +4.0]$（下界截断于 `0.0`，避免空闲走廊被射线清空至负饱和后拖慢动态障碍进入时的确认延迟；“已观测空闲”与“未观测阴影”由 `vis_conf` 通道严格区分），对外占据通道映射为 $\text{occ} = \tanh(L/2) \in [0, 1]$，使得 $L = 0 \Leftrightarrow \text{occ} = 0$，且二值占据门限 **`occ > 0.50` 严格等价于 `L > ln(3) ≈ 1.10`**；
  - 针对 `12×90` Mid-360（`1.5 m` 处水平间距 `0.105 m > Δ`）与 `48×36`/`32×24` D435i（`> 1.5 m` 处每格常仅命中 `1` 条射线），**放弃全局固定 `>= 2` 点/格门限**，改为：
    - 近场 D435i（`r <= 1.2 m`）：单帧同格 `>= 2` 点立即叠加 `L_hit = +1.50`（`occ = 0.64 > 0.50`，即使对刚闯入空闲走廊的动态障碍也可 1 帧确认），单点仅加 `+0.75`（`occ = 0.36 <= 0.50`，须 2 帧累计越过 `L_occ = 1.10`，滤除双目飞点）；
    - 远场 D435i（`r > 1.2 m`）：接受 `>= 1` 点/格（`L_hit = +0.75`，2 帧累计确认防斑点噪声）；
    - Mid-360（全量程）：接受 `>= 1` 点/格（`L_hit = +1.20`，`occ = 0.54 > 0.50`，ToF 飞点极低，1 帧 `10 Hz` 即确认，辅以孤立单格可选防噪）。
- **4 个通道定义与双裸米制 ESDF**：
  - **Ch 0 (`occ_low ∈ [0, 1]`)**：`tanh(L_low / 2)`，决定脚底 `G1_FOOT_COLLISION_RADIUS = 0.10 m` 能否落足；
  - **Ch 1 (`occ_body ∈ [0, 1]`)**：`tanh(L_body / 2)`，决定躯干 `G1_UPPER_BODY_RADIUS = 0.32 m` 包络能否通过；
  - **Ch 2 (`esdf_norm ∈ [-0.5, 1.0]`)**：基于 `occ_low | occ_body`（二值阈值 `> 0.5`）计算的截断 2D 欧氏有符号距离场 `clip(esdf_low_union_m / 1.0, -0.5, 1.0)`；
  - **Ch 3 (`vis_conf ∈ [0, 1]`)**：观测置信度（`1.0` = 本帧被射线扫到确认空闲或占据；`(0.15, 1.0)` = 滚入盲区的衰减历史记忆；`0.0` = 从未被扫到的遮挡阴影或已过期驱逐区）；
  - **EDT 后端与退化边界**：`LocalEgoGridBuilder` 采用**纯 NumPy 两趟 1D 抛物线精确 EDT（Felzenszwalb–Huttenlocher，`< 0.15 ms` on `64×64`，零 `scipy` 依赖）**，同时向外暴露两张未归一化米制 ESDF **`(esdf_low_union_m, esdf_body_m)`** 供 Phase 2 `DCM-ESDF QP` 使用。退化规则：全空栅格 → `esdf_norm = +1.0`（`+1.0 m`）；全占栅格 → `esdf_norm = -0.5`（`-0.5 m`）；未观测阴影（`vis_conf == 0`）在 ESDF 中视为自由空间（由 `vis_conf` 通道向网络传递不确定性，不伪造假墙）。

### 3.4 步内固定 `F_stance_td` + 换脚单次滚动与高度带门控 3D Ray-Clearing

1. **步内不重采样，仅在换脚瞬间滚动一次（杜绝模糊与 `dpsi_slip` 双重计数）**：
   - 在整个单支撑摆动步内，`LocalEgoGridBuilder` 始终**钉死在触地支撑脚系 `F_stance_td`**；每帧到达的实时传感点云仅先绕 `+dpsi_slip` 旋转对齐到 `F_stance_td` 后直接写入（避免 50 Hz 逐拍双线性重采样把尖锐障碍糊成一团，也避免与 `stance_estimator.py:1363` 将 `dpsi_slip` 并入 `eff_yaw_old` 发生双重旋转）；
   - 仅当 `StanceEstimate.stance_switched == True`（换脚事件）时，读取 `StanceEstimate` 新增暴露的精确单步相对变换 `(last_step_delta_xy, last_step_delta_yaw)`（含该步累计 `dpsi_slip` 与新旧支撑脚转换），对 `(L_low, L_body, vis_conf)` 执行**单次**刚体反向采样（优先最近邻/保守最大池化以保留障碍边缘锐度；越界区域统一填 `L = 0, occ = 0, vis_conf = 0`）。
2. **高度带门控 3D Ray-Clearing（防止高处射线抹除低矮障碍）**：
   - 沿每条 3D 射线从传感器原点到命中点（或截断距离）做 2D DDA 栅格遍历时，计算射线穿过每个途经栅格 `(ix, iy)` 时的实际高度 `z_ray(ix, iy)`：
     - 仅当 `z_ray(ix, iy) ∈ [z_ground_clear(r), 0.22] m`（或射线命中该格地面）时，才对 `L_low` 执行空闲减分 `L_free = -0.45`；
     - 仅当 `z_ray(ix, iy) ∈ (0.22, 1.55] m` 时，才对 `L_body` 执行空闲减分 `L_free = -0.45`；
   - 如此 Mid-360 在 `z ≈ 1.0 m` 的水平射线永远不会抹除 D435i 探测到的 `occ_low` 低矮障碍，同时仍能及时清空已移走的动态障碍残影。
3. **短时盲区记忆衰减与过期驱逐**：
   - 每步按时间常数 **`tau_mem = 1.5 s`**（约 `3–4` 步 1/e 衰减常数）衰减未刷新格的置信度：`vis_conf *= exp(-dt / tau_mem)`；
   - **显式过期清零（Stale-Cell Eviction）**：由于单纯缩减正 log-odds 永远无法跌破占据阈值或清零，规定一旦 **`vis_conf < 0.15`**（约 `2.8 s` 未复测），立即强制置零 **`L_low = 0.0, L_body = 0.0, occ = 0.0, vis_conf = 0.0`**，确保过期盲区残影与旧本体漂移误差彻底清空、永不累积。

### 3.5 Sim2Real 传感器退化域随机化（DR）模型

为弥合仿真射线与真机光学/雷达噪声之间的最后 5–10% 鸿沟，在仿真射线输出转为局部栅格或深度图前，统一叠加轻量退化 DR（GPU/NumPy 向量运算，`< 0.1 ms`）：

| 退化项 | 适用传感器 | 仿真 DR 参数范围 | 对应真机现象 |
|---|---|---|---|
| **安装外参误差** | D435i & Mid-360 | `roll/pitch ±2.5°`，`yaw ±1.5°`，`pos ±2 cm`（每回合固定偏置 + 每帧 `±0.3°` 冲击微振） | 支架加工/装调误差与落地结构震动 |
| **测距噪声** | D435i / Mid-360 | D435i：`sigma(d) = 0.005 + 0.008 * d^2` m；Mid-360：`sigma = 0.02 m` | 双目视差平方误差与 ToF 随机噪声 |
| **深度空洞 & 飞点** | D435i | `5–15%` 随机斑块置无效（`valid_mask = 0`）+ 深度梯度跳变边缘 `20%` 概率叠加 `±0.15 m` 飞点 | 黑物体、反光地板、强光与边缘视差遮挡 |
| **稀疏丢点 & 细柱穿透** | Mid-360 | `5–15%` 随机射线置无效；半径 `< 0.04 m` 细柱附加 `15%` 漏检 | 非重复扫描稀疏性、玻璃与细桌腿 |
| **异步帧率与延迟** | D435i & Mid-360 | D435i `30 Hz` + **`20–60 ms`** 延迟缓冲；Mid-360 `10 Hz` + **`40–100 ms`** 延迟缓冲 | USB/以太网传输、点云积分与运动畸变 |

---

## 4. Phase 1 详细设计：无 ID 轨迹连续性去犹豫、换脚主规划止抖与 `sim2sim.py` 多障碍物理/Raycast 升级

> **Phase 1 目标**：**无需重新训练任何神经网络**，仅通过规划器控制律重构 + `sim2sim.py` 物理与传感器评测基础设施升级，立即解决当前视频里最扎眼的 **“对称障碍举棋不定”**、**“落脚点肉眼乱飘”** 与 **“单圆柱短任务过简单”** 三大痛点，为 Phase 2/3 建立可靠基准。

### 4.1 路径防发散：无 ID 轨迹连续性代价与中点横向趋势惯性（`[已锁定]`）

为与无障碍物 ID 的纯视觉 BEV 聚类场景（4.3 节）严格对齐，Phase 1 **不采用依赖 `obs_id` 的显式锁**，而以**纯几何轨迹连续性机制**根治对称障碍前的反复翻边：

1. **修复全部 `set_obstacles()` 清零链路与 `_prev_bypass_side` 残留点**：
   - 改造 `HybridFootstepPlanner.set_obstacles()`（`hybrid_planner.py:1267-1272`）：每帧接收新障碍物列表时，**严禁清空 `_prev_committed_steps`（上一拍已承诺轨迹）、`_prev_lateral_trend` 与 `_last_replan_time`**（仅在 `reset()` 时清空）；仅刷新障碍物列表并置脏标记供事件检测使用；
   - 核查并协同更新**全部 3 处调用入口**：`deploy/core.py:2015-2016`（DS-stop 起步）、`deploy/core.py:2140-2141`（闭环主循环）与 `deploy/core.py:2160 → hybrid_planner.py:2757-2758`（`plan_step(obstacles=...)`）；
   - 将 `_prev_bypass_side` 全部读写点（`hybrid_planner.py:1267-1272, 2217-2295, 2582-2590, 3386-3390, 3635-3638, 3708-3713`）统一替换为下方无 ID 轨迹连续性机制。
2. **脚奇偶对齐的轨迹 L2 连续性代价 + 中点横向绕行趋势惯性**：
   - 规划器持久维护上一拍已承诺步序 `prev_steps`（含每步 `foot ∈ {L, R}` 标签）：
     - **换脚拍（`is_new_step == True`）**：将 `prev_steps` 前移 1 步得到 `P_prev_shifted = prev_steps[1:]`（对齐新摆动脚）；
     - **步中事件重规划拍（`is_new_step == False`）**：**不前移**，`P_prev_shifted = prev_steps[0:]`（保持与当前摆动脚一致）；
     - 计算代价前校验 `L = min(len(p_m), len(P_prev_shifted))` 且每步 `foot` 奇偶一致；当 `P_prev_shifted` 为空（首拍或 `reset()` 后）时，设 `C_cont = 0.0, trend_sign = 0`。
   - 在 `_rank_sampler_modes`（`hybrid_planner.py:2217-2295`）、`_build_astar_seeds`（`hybrid_planner.py:2582-2590`）以及 **Stage-4 A\* 双侧候选终选**（`hybrid_planner.py:3635-3638, 3708-3713`）中叠加两项纯几何连续性信号：
     1. **轨迹 L2 连续性代价**：
        $$C_{\text{cont}}(m) = w_{\text{traj\_cont}} \cdot \frac{1}{L}\sum_{k=0}^{L-1} \gamma_{\text{cont}}^k \| p_{m,k} - p_k^{\text{prev,shifted}} \|_2 \quad (w_{\text{traj\_cont}} = 2.2,\; \gamma_{\text{cont}} = 0.85)$$
     2. **基于步序中点的横向绕行趋势一致性加分（消除左右脚 `±0.12 m` 交替偏置）**：
        - 直接对原始落脚点取均值会受支撑脚偏置（直行时 `y ≈ ±0.16 m`）干扰而每步翻转符号；因此定义**连续步序中点** $m_k = \tfrac{1}{2}(p_{k-1} + p_k)$（$p_{-1} = p_{\text{stance},0}$），以当前双脚中点 $m_0 = \tfrac{1}{2}(p_L + p_R)$ 为原点，将 `P_prev_shifted` 的中点序列投影到意图前进轴法向上，计算加权横向偏置 `lat_disp(P_prev_shifted)`；
        - 当存在前方阻塞障碍且 `|lat_disp(P_prev_shifted)| >= 0.10 m` 时，提取 `trend_sign = sign(lat_disp)`，对**同侧且满足前进/有效位移门限（`prog > 0.10 m` 或 `disp >= 0.16 m`）**的候选模态与 Stage-4 A\* 双侧绕障分支给予高优先级加成 **`+1.20`**（取代原 `+0.30` / `+0.25`）。一旦同侧被动态障碍彻底封死，更高安全层级（`clear_tier` / `safe_tier`）会自动切至另一侧可行模态，无需死板计数解锁。

### 4.2 换脚主规划 + 步中静默锁 + 事件触发重规划 + QP 时序平滑（`[已锁定]`）

将现行“步内每 `0.08 s` 无条件重跑 Sampler + 每 `0.02 s` 拿实时带噪 DCM 重解 `cached_qp`”改造为**换脚主规划 + 步中静默锁 + 事件触发**的零抖动节律：

1. **向后兼容配置开关与第 7 层级枚举**：
   - 在 `HybridPlannerCfg` 新增 **`step_triggered_hold: bool = False`**（默认 `False` 以 100% 兼容既有 `12.5 Hz` 节拍单测 `tests/test_hybrid_footstep_planner.py:1131-1143`）；v2 Ego-Vision 模式与 `ego_suite` 默认开启 `step_triggered_hold = True`，`path_suite` 通过 `--footstep-event-hold` 命令行参数做 A/B 对比；
   - 新增第 7 层级 **`HYBRID_TIER_HOLD_STEP = "hold_step"`**，同步更新 `HYBRID_FALLBACK_TIERS`、`scripts/deploy/sim2sim.py:3210-3217`（`FOOTSTEP_PLANNER_TIERS`）、`hybrid_planner.py:992-1000`（`tier_rates` 包含全部 7 项，`replan_tier_rates` 保持 4 个重规划层级）以及 `tests/test_hybrid_footstep_planner.py:547-554` 集合断言。
2. **换脚主规划与正向 `xi_exp(phi)` 承诺缓存（修复 CoP 偏置与边界退化）**：
   - 仅在新步起点（`is_new_step == True`，即 `phi == 0` / 触地换脚 / 退出 `DS-stop`）运行完整管线，一次性承诺 `u_1*..u_K*`；
   - **修复 CoP 反推偏置**：因 `_predict_xi_td1_for_qp()` 围绕有限脚底 CoP `r_cop`（`±7.5×3.5 cm`）传播且 `_solve_qp_with_cop_retry()` 会叠加 step-1 未来 CoP 偏移 `-alpha_cop_1 * dr1`，不能用点足 `p_0` 从 `xi_traj[0]` 反推 `xi_exp(phi)`。正确做法：每次承诺计划时，在固定触地系 `F_stance_td` 中缓存 **`(xi_commit, r_cop0_commit, phi_commit, T_1_commit, committed_clr)`**（其中 `r_cop0_commit` 取 step-1 CoP 重试前的当前支撑脚 CoP），后续步中沿 **正向 3D-LIPM** 评估期望 DCM：
     $$\xi_{\text{exp}}(\phi) = r_{\text{cop},0}^{\text{commit}} + e^{\omega_0 (\phi - \phi_{\text{commit}}) T_1^{\text{commit}}}(\xi_{\text{commit}} - r_{\text{cop},0}^{\text{commit}})$$
     （在承诺拍 `phi = phi_commit` 误差严格为 `0.000 m`，在 `phi = 1.0` 与 `_predict_xi_td1_for_qp` 严格一致）；
   - 同步补正 `_try_closing_snap`（按 `r_cop0_commit` 真实传播计算 `xi_td1` 而非直接回填 `xi`）与 `CAPTURE_STOP`（统一采用实际 `t_cur_step` 而非硬编码 `0.32 s`）。
3. **步中静默锁（`HYBRID_TIER_HOLD_STEP`）优先级与 3 类异常事件触发器**：
   - `plan_step()` 严格执行以下优先级顺序：
     `① at_terminal / DS-stop` → `② is_new_step（主规划）` → `③ 事件触发器检测` → `④ HYBRID_TIER_HOLD_STEP（步中静默锁）` → `⑤ 仅重规划拍进入 _try_closing_snap / Sampler / A* / QP`；
   - **静默锁行为**：命中 `HYBRID_TIER_HOLD_STEP` 时跳过 Sampler、LandabilityHead、`cached_qp`、`_try_closing_snap` 以及 **`MidSwingTargetLock` 收缩裁剪**（`types.py:1003` 在摆动脚略滞后时会把未改变的 `u_1` 缩入 `v_swing_max*(1-phi)*T_1` 导致隐性漂移；`HOLD_STEP` 直接复用已承诺的 `u_1*..u_K*`，仅刷新 `phi`、`T_rem = (1 - phi) * T_1` 与 `_last_phi`，规划器侧步内抖动严格 `0.000 m`，单帧耗时 `< 0.03 ms`；`core.py` 仍照常对输出 `g_step` 执行 `compensate_u1_slip` 与防交叉腿限幅）；同时在 `HOLD_STEP` 期间**不启动新的 `async_astar` 任务**，若先前在途任务返回则直接丢弃/取消直至下次重规划拍；
   - **3 类事件触发器（Event Triggers）**：非紧急事件重规划受 `replan_period_s = 0.08 s` 最小间隔节流（仅节流连续步中事件重规划）；**硬入侵（`clearance < 0.0`）、`stop_req` 翻转与 `force_replan = True` 立即触发，不受 `0.08 s` 冷却延迟**：
     1. **DCM 越死区（推力 / 严重滑移）**：当 **`phi < 0.95`**（显式抑制 `phi >= 0.95` 晚触地等待期触发，防止 `core.py:1956` 冻结 `phi = 0.98` 达 `0.12 s` 引发假阳性）且 `||xi_dcm - xi_exp(phi)||_2 > dcm_replan_deadband_m`（默认 **`0.08 m`**）时触发；
     2. **新现 / 移动障碍入侵净空（带窄门滞回）**：基于**未加 pad 的原始 `self._obstacles`** 检查已承诺步序（`phi <= 0.65` 查 `u_1..u_min(3, K)`；`phi > 0.65` 因 `u_1` 已锁仅查 `u_2..u_min(3, K)`）的双包络最小净空 `clearance`，仅当 **`clearance < min(0.04, committed_clr - 0.02)`** 或 **`clearance < 0.0`** 时触发（彻底消除 `0.90 m` 窄门内合法净空 `0.02–0.04 m` 导致的 `0.08 s` 高频抖动）；
     3. **外部意图突变**：`stop_req` 翻转、期望前进方向突变 `> 25°`、`|Δw_z_des| > 0.35 rad/s`、`||Δv_xy_des||_2 > 0.25 m/s` 或显式 `force_replan = True`。其中 **`stop_req` 在步中触发时严禁凌空切 `DS-stop`**，而是触发事件重规划生成安全收步落脚点（`phi <= 0.65` 时允许 `u_1` 一步收步，`phi > 0.65` 时锁 `u_1` 并在 `u_2` 收步），待触地后再进入 `MODE_DS_STOP`；
   - **相位锁定语义不变**：`phi <= 0.65` 事件重规划允许经 `MidSwingTargetLock` + QP `w_prev` 平滑调整 `u_1..u_K`；`phi > 0.65` 事件重规划严格零漂移冻结 `u_1`（`locked_step1` 等式约束），仅重解 `u_2..u_K`。
4. **QP 目标函数上一拍平滑锚定项（`planner/dcm_dcbf_qp.py`）**：
   - `DCMFootstepQP.solve()` 新增可选参数 `prev_steps_xy: np.ndarray | None = None`（允许任意长度 `L <= N`，如换脚平移后的 `L = N - 1`）、可选布尔掩码 `prev_steps_mask: np.ndarray | None = None`，以及权重 `w_prev_step_0 = 6.0`、`w_prev_step_rest = 2.5`（默认 `prev_steps_xy = None` 保持 100% 向后兼容）；
   - 严格沿用 `dcm_dcbf_qp.py:83, 570-578` 的 `0.5 z^T H z + g^T z`（`H += w`）二次型约定：
     $$J_{\text{smooth}} = \frac{1}{2} \sum_{k \in \mathcal{M}} w_{\text{prev}, k} \| p_k - p_k^{\text{prev}} \|_2^2$$
   - **安全豁免规则**：当 `locked_step1` 等式约束生效时自动跳过 `k = 0`；当本次重规划由**障碍入侵（Trigger #2）、绕行换边（`||p_ref - p_prev||_2 > 0.35 m`）或意图突变（Trigger #3）**引起时，**显式置零/关闭 `w_prev`（传 `prev_steps_xy = None`）**，防止平滑项把 QP 解重新拉回碰撞区或旧绕行侧！

### 4.3 `sim2sim.py` 完整感知闭环：多障碍真实碰撞体 + `mj_multiRay` + BEV 有界聚类（`[已锁定]`）

1. **真实物理碰撞体注入（基于 `mujoco.MjSpec`，零改原 XML）**：
   - 封装 `inject_obstacles_into_spec(spec, scene_obstacles)`：
     - **命名、分组与粗糙地板防悬空**：全部注入障碍 geom 统一命名 **`ego_obs_*`**、分配专用射线组 **`group = 4`**（`contype = 1, conaffinity = 1`），静态障碍底部**下嵌入地面至 `z_base = -0.02 m`**（总高同步 `+0.02 m` 保持顶面标称高度 `h` 不变），防止 `±8 mm` 粗糙高度场低谷在 `0.18 m` 低矮箱/柱下方露缝；
     - **动态障碍（移动圆柱/箱体）**：注入 `mocap = "true"` 的 kinematic body（不占用机器人 `qpos/qvel` 自由度），在 1 kHz 仿真循环里每步更新 `rob.d.mocap_pos` / `mocap_quat`；
     - **`g1_common.py` 与 `sim2sim.py` 关键集成钩子**：
       1. **粗糙度地形拓宽与射线分组（`scripts/deploy/g1_common.py:412, 439-446`）**：`apply_mjcf_roughness_and_condim6()` 将硬编码 `half_xy = 4.0` 参数化为 `(center_xy, half_x, half_y)`（默认 `(0, 0), 4.0, 4.0` 零回归；`ego_suite` 按 `~0.05 m/cell` 精度配置 `(7.0, 0.0), 9.0, 8.0` 覆盖 `x ∈ [-2, +16] m, y ∈ [-8, +8] m` 含 L/S 折线全程），并配合 `inject_obstacles_into_spec` 将 `floor` 与 `sm_rough_geom_*` 均分配至 `group = 4`；
       2. **摩擦补丁白名单（`g1_common.py:480-486` & `sim2sim.py:696-697`）**：`StepFrictionPatcher.__init__` 与 `unitree_model()` 全局摩擦覆盖必须跳过 `ego_obs_*` geom，避免把静态障碍物摩擦误改成 `0.01`；
       3. **视频渲染 `group = 4` 可见性与 `mocap` 同步（`sim2sim.py:4397, 4819-4821`）**：在 `sim2sim.py:4397` 显式设置 **`opt.geomgroup[4] = 1`**（覆盖 `MjvOption` 默认 `[1, 1, 1, 0, 0, 0]` 使 `group = 4` 地面与 `ego_obs_*` 可渲染），并同步拷贝 `d_vis.mocap_pos[:] = rob.d.mocap_pos` 与 `d_vis.mocap_quat[:] = rob.d.mocap_quat`，防止动态障碍在 `.mp4` 录像里冻结在原点；
       4. **`MjSpec` 强制路径、缓存键与编译-FK 顺序（`sim2sim.py:214-216, 665-686, 4057-4075, 4174`）**：存在 `ego_obstacles` 时强制走 `MjSpec` 路径并将障碍配置哈希并入 `unitree_base` `@lru_cache` 键；静态障碍位姿按确定性初始偏航 `yaw0 = 0.0 if dr["nominal"] else dr["init_yaw_rad"]`（骨盆原点 `(0, 0)`）编译前锚定，或统一挂为 `mocap` 体在 FK 后精准就位；
       5. **多进程批测与完赛指标（`sim2sim.py:4917-4936, 5510-5525`）**：将 `--ego-sensor`、`--vis-raycast`、`--footstep-event-hold` 与 `ego_suite` 写入 `ProcessPoolExecutor` `job` 字典，并新增走廊弧长完赛判据 `ego_completed`（与 `se2_path` 判据 `path_completed` 并列）。
   - **真实物理碰撞统计**：逐帧扫描 `rob.d.contact[:rob.d.ncon]`，严格过滤**仅保留 `(机器人非 ego_obs geom, ego_obs_* geom)` 接触对**（排除地面与自碰撞）；通过 `mujoco.mj_contactForce(m, d, i, f6)` 提取法向力 `f_n = f6[0]` 与冲量 `f_n * dt_sim`，统计总接触步数（`f_n > 1.0 N`）、**去抖独立碰撞事件数**（相邻事件间隔 `>= 50 ms`）与峰值法向冲量（`N·s`）。
2. **双传感器 `mj_multiRay` + 纯 NumPy `LocalEgoGridBuilder` + 有界半径连通域聚类（`planner/ego_grid.py`，零重依赖）**：
   - **传感仿真（`scripts/deploy/sim_sensors.py`）**：按 3.2 节单一事实源挂接于 `torso_link`（自动补偿 `1.0 cm` XML 偏移、`group = 4`、`flg_static = True`、`normal = None`、`bodyexclude = torso_link_id`），支持 `--ego-sensor none|d435|mid360|both` 与 `--mid360-upright` 消融开关；
   - **有界半径连通域聚类（Bounded-Radius BEV Clustering）→ 局部/odom `DynamicObstacleTube`（纯 NumPy，目标 `< 0.35 ms`）**：
     1. 对 `occ_low > 0.5 | occ_body > 0.5` 做快速 8-连通域标记；
     2. **递归 PCA 二分 / 固定空间分块与墙面防膨胀**：
        - 若单个紧凑连通域外接半径 `<= 0.32 m` 且非狭长墙段（长短轴比 `< 1.8`），直接输出 1 个圆（中心 = 质心，半径 = 外接半径 + `0.5 * Δ`）；
        - 若超过阈值（粘连密柱、长墙、大箱体或 L/S 拐角），采用**递归 PCA 二分或固定网格子块切分**至每段外接半径 **`<= r_split_max = 0.20 m`**（输出圆 `r ∈ [0.08, 0.20] m`，标记 `is_split_segment = True`）；对探测为单面可见的墙/箱表层子块，将圆心沿机器人视线方向**向墙体内侧偏置 `max(0, r - 0.5 * Δ)`**，杜绝 `0.35 m` 表面圆向走廊内侧虚胖堵死 `1.8 m` 走廊或拐角；
        - **高度赋值（严格对齐 `G1_LOW_OBS_HEIGHT_MAX = 0.20 m`）**：子块内仅命中 `occ_low`（无 `occ_body`）输出 **`height = 0.18 m`**（严格 `< 0.20 m` 触发脚部 `0.10 m` 包络）；命中 `occ_body` 输出 **`height = 1.70 m`**（触发躯干 `0.32 m` 包络）；
     3. **固定 `10 Hz` 1-to-1 质心速度估计（消除 30 Hz 抖动与静态墙蠕动）**：
        - 速度跟踪器以固定 **`10 Hz`**（`dt_track >= 0.10 s`，对齐至 `F_stance_td`）运行，采用 **1-to-1 贪心/匈牙利匹配**（门控 `dist < 0.25 m` 且 `|dr| < 0.08 m`），指数平滑 `alpha = 0.35`；
        - 须连续匹配 **`>= 2` 帧**且 `||v|| > 0.08 m/s` 才标为动态障碍（速度上限截断 `||v|| <= 1.2 m/s`，`sigma_v = 0.06`），否则视为静态（`v = 0, sigma_v = 0.02`）；
        - **切分墙/箱子段（`is_split_segment == True`）强制禁用速度估计**（`v = 0, sigma_v = 0.02`），杜绝视野推进时切分点沿静态墙面“漂移”产生幽灵速度；
     4. **坐标变换与前向走廊威胁排序（消除双变换与截断盲区）**：
        - **显式坐标系转换**：聚类输出位于 `F_stance_td`；新增 **`planner.set_local_obstacles(local_tubes, p_td, psi_td, t_now)`**（或在喂入 `set_obstacles()` 前由调用方按 `(p_td, psi_td)` 将圆心与速度精确变换至规划器固定触地 odom 系并置 `t0 = t_now`），彻底避免 `encode_obstacles_local_np` 二次变换 bug；
        - **双预算前向威胁排序**：按前向走廊（`x ∈ [-0.30, +3.48] m`，`|y - y_corridor(x)| <= 1.2 m`）的纵向紧迫度与横向入侵度排序（大幅降权 `x < -0.30 m` 身后障碍），向 `HybridFootstepPlanner`（QP & Stage-4 A\*）输送前 **`M_qp = 12–16`** 个威胁障碍，并向 v1.1 `Sampler` 的 `encode_obstacles_local_np` 输送排名前 **`M_sampler = 6`** 个最紧迫前向障碍（取代原各向同性距离截断）。
3. **新增 5 个长程多障碍 Ego-centric 评测 Profile（`ego_suite`，常规 `12–14 m / 36–42 s`，支持 `--ego-long` 扩至 `20 m / 60 s`）**：
   - **`ego_suite` 逐拍 `ego_intent` 生成与完赛判据（无全局地图依赖）**：评测器仅向规划器提供**局部走廊罗盘航向** `psi_des`（直道恒为 `0`，`ego_wall_box_gen` 按当前所处折线段给出对应段罗盘方向，零障碍坐标泄露），每拍合成 `VEL_HEADING` 意图 `v_x_des = 0.55 m/s, v_y_des = 0.0, w_z_des = clip(1.2 * wrap(psi_des - psi_stance), -0.6, +0.6)`，使机器人绕过立柱后无需全局坐标即可自然回正走廊方向。**完赛判据 `ego_completed`**：沿走廊中心线累积弧长 `s >= L_target`（常规 `12.0 m` 或 `14.0 m`；启用 `--ego-long` 耐久压力模式时扩至 **`20.0 m / 60 s`**，并同步将 `g1_common.py` 粗糙度块扩至 `center_xy = (10.0, 0.0), half_x = 12.0, half_y = 8.0` 覆盖 `x ∈ [-2, +22] m`）、全程未出走廊横向边界、无摔倒、无交叉腿且真实物理接触碰撞为 `0`。
   - **`ego_suite` 过程与效率诊断指标（写入 JSON 报告与汇总表）**：除 `ego_completed`、落地误差、倾角与物理接触统计外，显式计算并汇报 3 项长程过程指标：
     1. **单位距离碰撞率（`contacts_per_m` / `collision_events_per_10m`）**：去抖独立物理接触事件数除以实际走廊前向行进弧长 `max(s_actual, 0.1)`；
     2. **前进效率（`forward_efficiency`）**：走廊有效前进均速 `s_actual / t_active` 与期望巡航速度 `v_des` 之比（直接度量缩步与过度绕路）；
     3. **停滞/犹豫时间占比（`hesitation_time_frac`）**：非主动 `stop_req` 期间，走廊前向投影速度 `< 0.08 m/s` 或相邻两步航向出现反向来回扭转（`Δpsi` 变号且 `|Δpsi| > 15°`）的累计时长占总行进时长之比（直接量化障碍前犹豫磨蹭）。

| Profile 名称 | 几何原语 | 行进距离 & 时长 | 障碍物配置（真实物理碰撞体，`ego_obs_*`, `group=4`） | 核心考核能力 |
|---|---|---|---|---|
| `ego_slalom_pillars` | 纯圆柱 | `12.0 m` / `36 s` | 稀疏交错立柱 `5` 根（`r ∈ [0.18, 0.25] m`，横向 `0.0, ±0.45 m` 交替） | 连续对称/非对称绕柱、无 ID 轨迹连续性防犹豫、绕后回正 |
| `ego_narrow_gates` | 纯圆柱 | `12.0 m` / `36 s` | `3` 组错位双柱窄门（净宽 `1.05 → 0.95 → 0.90 m`，机身包络 `0.64 m`） | 精准通道对中、防擦肩、窄门滞回不震荡 |
| `ego_dense_cylinders` | 纯圆柱 | `14.0 m` / `42 s` | 高密度泊松柱林 + 密排柱列边界 + `2` 根低矮短柱（`h = 0.18 m`，`r ∈ [0.15, 0.26] m`，通道净宽 `>= 0.88 m`） | 高密度密柱粘连切分、高低圆柱区分、脚下盲区记忆 |
| `ego_dynamic_crowd` | 纯圆柱 | `12.0 m` / `40 s` | `2` 根静态立柱 + `3` 根 `mocap` 动态圆柱（相向对冲、斜穿、变速急停） | `10 Hz` 1-to-1 质心速度估计、动态让行与步中事件触发避险 |
| `ego_wall_box_gen` | **真墙/箱体（泛化专项）** | `14.0 m` / `42 s` | L/S 型短墙围合段（宽 `1.8 m`）+ 多个长方体箱体 + 拐角后隐藏障碍 + `1` 个低矮台阶箱（`h = 0.18 m`） | **专门验证纯圆柱分布策略 + 有界切分/墙面内缩聚类对真实非圆形墙体/箱体与拐角遮挡阴影的泛化能力** |

4. **全步 + 射线点云 + 右上角 BEV 画中画可视化（`sim2sim.py`）**：
   - **完整落脚序列**：清晰渲染 `u_1..u_K` 全部落脚框（渐变透明度 `0.85 → 0.60 → 0.45 → 0.35 → ...` + 步序连线），并标注步态模式与 `HOLD_STEP` / `EVENT_REPLAN` 状态；
   - **3D 射线视界可视化**：`--vis-raycast` 在 3D 渲染场景叠加 Mid-360（青绿色）与 D435i（品红色）命中点云及聚类圆包络；
   - **右上角 BEV 画中画（PiP, `160×160`）**：每帧合成展示 `occ_low`（黄）、`occ_body`（红）、`vis_conf` 盲区/遮挡阴影（灰黑渐变）、聚类障碍圆（白圈）、当前双脚与 `u_1..u_K` 规划轨迹，一眼对比 `--ego-sensor d435` vs `mid360` vs `both`（及 `--mid360-upright`）的视野差异。

---

## 5. Phase 2 & Phase 3 详细设计：端到端视觉落脚点规划器（Teacher & Student）

### 5.1 Phase 2：Teacher 网络结构（`EgoFootstepSamplerNet`，局部栅格 + GRU + `K = 6`）

- **输入与输出张量契约（全部机载可观测、零特权）**：
  - **输入（6 路）**：
    1. `local_grid`: `(B, 4, 64, 64)` —— 3.3 节局部 2.5D 占据/ESDF/可见性栅格；
    2. `obs_state`: `(B, 34)` 或 `(B, 40)` —— 复用 v1.1 锁定布局（`+ optional xi_hat[0:6]`）；注：下游 `LandabilityHead_0` 仍额外接收 `q_legs (12), dq_legs (12)` 评估近端 `(u_1, u_2)` 可落地性；
    3. `ego_intent`: `(B, 10)` —— 3.1 节自我中心意图；
    4. `step_delta`: `(B, 3)` —— 相对上一网络推理拍的局部参考系变换 `[dx, dy, dpsi]`（**新 `F_stance_td` 在旧 `F_stance_td` 中的位姿**）：
       - 换脚主规划拍：填入 `StanceEstimate` 的 `(last_step_delta_xy, last_step_delta_yaw)`；
       - **步中事件重规划拍**：填入 **`[0.0, 0.0, 0.0]`**（因 3.4 节步内 `local_grid` 始终钉死在 `F_stance_td` 未旋转，且整步 `dpsi_slip` 会在换脚时一次性并入 `last_step_delta_yaw`，步中填零可避免重复传入 `dp_step` 或双重计数 `dpsi_slip`）；
       - **退出 `DS-stop` 首拍**：`R_swing`（支撑脚仍为左脚 `F_L`）填 `[0, 0, 0]`，`L_swing`（支撑脚切换为右脚 `F_R`）填 `p_R_in_L`；
    5. **`prev_plan_shifted`: `(B, 28)`** —— 上一拍经下游 `LandabilityHead + DCM-QP`（或 A\* 回退）**实际选中并执行的剩余步序**（前 `4` 步链式相对步序 `4 × [dx_k, dy_k, cos dpsi_k, sin dpsi_k, T_k, stop_k] = 24-D` + 逐步有效掩码 `prev_step_valid ∈ {0, 1}^4`，换脚时前移 1 步对齐新摆动脚、步中事件重规划不前移、首拍/重置置零）：显式告知网络下游安全层最终落实了哪一绕行侧，弥补纯 `h_prev` 不感知 QP/A\* 干预的盲区；**训练期施加 `15–20%` 整向量 modality dropout 与微噪（`xy ±0.02 m, yaw ±0.05 rad`）**防止过度依赖或突发障拒变；
    6. `h_prev`: `(B, 128)` —— GRU 隐状态。
  - **ONNX 导出双输出（IR `<= 9`，动态 batch `B`）**：6 路输入显式导出 **`(raw_output [B, 166], h_next [B, 128])`**，确保无状态 ONNX Runtime / 纯 NumPy 确定性推理。**隐状态生命周期**：`reset()` 时清零 `h_prev` 与 `prev_plan_shifted`；短暂 `DS-stop` 让行期间**保留** `h_prev`；`HOLD_STEP` 静默锁帧**不调用网络、不更新 `h_prev`**。
- **编码器与主干（参数核算精确至 `~270k`，保障 Orin NX `< 1.8 ms`）**：
  - `GridEncoder`（**`~98k`**）：4 层步长卷积（`4 -> 16 -> 32 -> 48 -> 64`, `k=3, s=2` + SiLU，`~46.8k` 参数，输出 `4×4×64`）→ 拼接 `2-D` 归一化空间坐标通道（`4×4×66`）→ **`1×1` 瓶颈卷积（`66 -> 24`，`~1.6k`）** → 展平 `384-D` 经 `Linear(384 -> 128)`（`~49.3k`）得 `128-D` 空间特征；
  - `StateIntentEncoder`（**`~9.4k`**）：MLP `(obs_dim + 10 + 3 + 28, 默认 81) -> 64 -> 64`；
  - `TemporalCore`（**`~124k`**）：单层 `GRUCell(192, 128)`（与 `prev_plan_shifted` 协同携带绕障侧向连续记忆与短时盲区记忆，无需显式 `obs_id` 锁）；
  - `OutputHead`（**`~38k`**）：MLP `128 -> 128 -> 166`，并行输出 `M_mode = 3` × **`K = 6` 步**链式相对步序（`3 + 3*6*4*2 + 3*6 + 1 = 166-D`，`footstep_sampler_np.py:165-170` 已原生支持）。
  - **v1.1 `K = 4` 零破坏兼容**：保留 `planner/__init__.py:260` 与 `policy/footstep_planner_net.py:120-121` 中 v1.1 `SAMPLER_HORIZON_STEPS == 4` / `Plan4Step` 断言不变；Phase 2 通过参数化 `horizon_steps = 6`（`PlanKStep`）与独立模块 `policy/ego_footstep_net.py` / `planner/ego_sampler_np.py` 实现，并复用全部 `planner/types.py` 边界投影、`0.02 s` tick 量化、单调 `stop_flag_k` 与 `phi > 0.65` 零漂移硬锁。
  - **时延分项预算（单线程 CPU / Orin NX 总计 `< 3.0 ms`）**：`LocalEgoGridBuilder`（含双 EDT）`< 0.35 ms` + 动态子聚类 `< 0.10 ms` + `EgoFootstepSamplerNet` `< 1.75 ms` + `LandabilityHead_0` `< 0.25 ms` + `DCM-ESDF QP (N=4)` `< 0.50 ms` = **`~2.95 ms < 3.0 ms`**（换脚主规划 `~2–3 Hz` 下 CPU 占空比 `< 1%`）。
- **QP 避障约束泛化：锁定 `N = 4` + 双 ESDF + 混合动态 `DynamicObstacleTube`**：
  - **锁定优化视野 `N = 4`**：`DCM-ESDF QP` 仅优化 `u_1..u_4`（避免 `N = 6` 时后向缩放因子 $s_5 = e^{-3.6 \times 2.35} \approx 2.1 \times 10^{-4}$ 导致终端捕获约束病态），而 Sampler 输出的远端 `u_5..u_6` 用于模态排序、走廊连续性与拐角前瞻引导；
  - **双 ESDF 分离双包络**：足部落脚点 $p_k$ 查 **`esdf_low_union_m`**（基于 `occ_low | occ_body`，施加 `r_foot = 0.10 m + margin` 半空间约束），躯干连线中点 $0.5(p_{k-1} + p_k)$ 查 **`esdf_body_m`**（仅基于 `occ_body`，施加 `r_body = 0.32 m + margin` 半空间约束），保证低矮障（`<= 0.20 m`）只约束落脚、不误拦躯干；
  - **动态障碍混合管线**：速度跟踪确认运动（`||v|| > 0.08 m/s`）的聚类格从静态 ESDF 掩码中剔除，改以时间外推的 **`DynamicObstacleTube`**（$c(t_k) = c_0 + v(t_k - t_0)$）加入 QP DCBF 约束，消除静态快照对 `0.70 m/s` 动障 `2.5 s` 视野的盲区；
  - **梯度病态保护**：每条 ESDF 线性化半空间 $n_k^T (p_k - q_k) + d(q_k) \ge r_{\text{env}} + \text{margin}$ 仅在 **`d(q_k) < 0.90 m` 且 `||∇d(q_k)||_2 > 1e-4`** 时激活，屏蔽截断平坦区（`esdf_norm == 1.0`）与脊线零梯度退化。
- **训练场景统一收敛：纯圆柱原语 + 密度/构型课程（`src/supermimic/envs/ego_clutter_generator.py`，`[已锁定]`）**：
  - 全部训练障碍统一为圆柱原语 `(cx, cy, r, h, vx, vy)`，单环境场域 **`16 m × 8 m`**、上限 **`N_max = 40` 根/环境**（未启用槽位停放于场外 `z = -10 m`），硬保证出生区清空 `>= 1.2 m`、目标区清空 `>= 1.0 m`、任意合法通道净宽 `>= 0.88 m`；
  - **Stage A Teacher 光栅化**直接在 GPU 上对 `(cx, cy, r, h)` 张量执行解析射线-圆柱遮挡与高度带可见性计算（零 MJCF 重建、4096 并行环境极速运行）；自定义 `Mid360LidarPatternCfg` 置于 **`src/supermimic/envs/`** 下，通过 `generate_rays(mj_model, device)` 鸭子类型对接 `mjlab` `RayCastSensorCfg`（**不修改 site-packages `mjlab`**）；
  - 密度课程 `density ∈ [0.05, 0.45]` 根/m² + 5 类圆柱构型：
    1. `sparse_slalom`（稀疏对称/交错绕柱，`r ∈ [0.16, 0.30] m`）；
    2. `narrow_gates`（双柱/多柱窄门组合，门洞净宽 `0.90–1.20 m`）；
    3. `dense_poisson_forest`（中高密度泊松柱林，含邻近柱粘连场景）；
    4. `pillar_wall_corridor`（`3–6` 根中心距 `0.35–0.48 m` 密排柱列，在 `7 cm` BEV 栅格中与单侧墙体/L 型拐角同分布）；
    5. `mixed_height_dynamic`（低矮短柱 **`h ∈ [0.12, 0.19] m`** 严格低于 `G1_LOW_OBS_HEIGHT_MAX = 0.20 m` + 全身动态圆柱 `v ∈ [0.15, 0.70] m/s`，在 `20–30 s` 回合内执行带场界反射与静柱弹性避让（保持 `>= 0.15 m` 净距）的受控巡航）。
- **多步闭环 RL 训练（解决单步 bandit 缺陷）**：
  - **Stage 1（序列模仿预训练）**：在纯圆柱课程中用“局部 2D 引导走廊 + 时序一致 A\*/QP”采集连续 `8–16` 步示范序列（**刻意混入 `10–20%` 步中事件重规划拍**以使步中 `step_delta = [0, 0, 0]` 输入分布内化），采用**逐拍 WTA + Teacher-Forced 状态展开 BPTT** 训练 GRU 主干与辅助盲区监督；
  - **Stage 2（多步闭环 RL，`T = 8–12` 步 / `~3.5–5.5 s`）**：外层 `T = 8–12` 步闭环状态与 `local_grid` 推演运行在**向量化 `mjlab` 物理环境 + 冻结 `Policy_0`** 中（升级 `scripts/train/train_footstep_sampler_rl.py:2131-2134` 由单步 `(B,)` bandit 改为多步 `(T, B)` 序列采集，而非在 `170-D WM_0` 中做 `3.5–5.5 s` 长时开环想象）；每步近端 `u_1..u_2` 由冻结 `170-D WM_0 (H=36, 0.72 s) + target_critic + LandabilityHead_0` 提供短时可落地性评估与塑形，远端 `u_3..u_6` 由双 ESDF 碰撞/前进/航向防震荡解析打分。
  - **关于 `LandabilityHead_0` 的推力校准提示**：当前 v1.1 资产 `LandabilityHead_0`（`gen0b_nopw`）基于 `enable_push = False` 数据训练，在无外推力域精度极高（`AUROC = 0.9759, ECE = 0.0043`），但在大外推力样本上尚未校准（`AUROC = 0.7462, HR_FPR = 1.0 [2/2]`）；若后续开启大外推力训练/评测，需先补训 `ENABLE_PUSH=1` 版 `LandabilityHead`。

### 5.2 Phase 3：Student 蒸馏（可选去显式建图 / 纯传感器端到端）

> **工程实用提示**：若真机 G1 同时具备 Mid-360 与 D435i 并可在 Orin NX 上以 `< 0.35 ms` 运行 `LocalEgoGridBuilder`，**Phase 2 Teacher 本身已完全满足真机 Ego-centric 部署需求**；仅当希望进一步**去除显式栅格维护、或退化为纯单 D435i 相机部署**时，执行 Phase 3（注：若直接蒸馏原始深度图 CNN，仅在该阶段按需混入少量平面箱体/墙面渲染，防止深度编码器过拟合圆柱弧面法线）。

- **输入契约**：
  1. **D435i 深度图 `(2 × 48 × 64)` (`C × H × W`)**：Ch 0 为归一化深度 `clip(d / 3.5, 0.0, 1.0)`（无效处填 `0.0`），Ch 1 为显式有效掩码 `valid_mask ∈ {0.0, 1.0}`（彻底消除深度空洞 `0.0` 与 `0 m` 贴脸碰撞的歧义）；
  2. **（可选）Mid-360 极坐标最小距离扇区图 `(2 × 72)`**：重力调平 `F_stance_td` 下 `360°` 每 `5°` 一扇区，Ch 0 对应 `occ_low` 高度带 `[z_ground_clear(r), 0.22] m` 最小测距，Ch 1 对应 `occ_body` 高度带 `(0.22, 1.55] m` 最小测距，统一除以 `5.0 m` 归一化，无命中/空扇区填 **`1.0`**；
  3. `obs_state` + `ego_intent` + `step_delta` + `prev_plan_shifted` + `h_prev`。
- **关键防盲区技巧——辅助盲区占据重建头 `occ_blind_hat`**：
  - 从 Student 的 GRU 隐状态 `h_t` 接出轻型反卷积解码器，输出精确形状 **`(2 × 32 × 32)`**（`[occ_low, occ_body]`，零插值精确对齐 `local_grid` 子切片 `ix ∈ [5, 37), iy ∈ [16, 48)`，物理覆盖 **`x ∈ [-0.65, +1.59] m, y ∈ [-1.12, +1.12] m`**、`2.24 × 2.24 m @ Δ = 0.07 m/cell`，完整涵盖脚下 `< 0.45 m` 盲区与近身走廊）；
  - 强迫 GRU 结合历史观测与 `step_delta` 维持盲区空间表征，推理期亦可保留该头输出近身双通道占据直接送入 `DCM-ESDF QP` 双 ESDF 作为最后一道硬安全防线。
- **训练算法**：冻结 Phase 2 Teacher，在 `mujoco_warp.rays`（`N_max = 40` mocap 障碍体 + 3.5 节完整传感器退化 DR）仿真环境中执行在线 **DAgger 蒸馏**（动作 KL/L1 损失 + `occ_blind_hat` BCE 损失）。

---

## 6. 分阶段里程碑、量化门禁与架构演进对照

| 阶段 | 核心交付 | 拟改/新增关键模块 | 量化退出门禁（Exit Gate） |
|---|---|---|---|
| **Phase 1**<br>*稳态化 + 多障碍物理与 Raycast 评测场* | ① 修复全部 `set_obstacles()` 清零链路 + 无 ID 轨迹连续性代价与中点横向趋势惯性；<br>② 换脚主规划（`step_triggered_hold` 开关）+ `HYBRID_TIER_HOLD_STEP` 静默锁 + 正向 `xi_exp(phi)` 事件触发 + QP `0.5*w_prev` 时序平滑；<br>③ `ego_intent` 虚拟 `2.25 m` 局部路径桥接 + `StanceEstimate` 步移暴露；<br>④ `sim2sim.py` & `g1_common.py` `MjSpec` 真实物理碰撞体注入、`ego_suite` 5 场景、倒装 Mid-360 + D435i `mj_multiRay` + BEV 高度带 ray-clearing & 有界切分聚类闭环与可视化 | `planner/types.py`（`G1_LOW_OBS_HEIGHT_MAX = 0.20`）<br>`planner/hybrid_planner.py`<br>`planner/dcm_dcbf_qp.py`<br>`deploy/stance_estimator.py`<br>`deploy/core.py`<br>`scripts/deploy/g1_common.py`<br>`scripts/deploy/sim2sim.py`<br>新增 `planner/ego_grid.py`<br>新增 `scripts/deploy/sim_sensors.py`<br>新增 `tests/test_ego_planner_stability.py` | ① RealG1 `path_obs_static` 完成率 **`25% → >= 90%`**、零反复翻边，且 **`path_obs_dynamic` 零回归**；<br>② 无推力正常步内：规划目标 `target_u1_w`（`compensate_u1_slip` 前）单帧跳 `> 2 cm` 率 **`27.4% → < 2%`**（纯 `HOLD_STEP` 帧严格 `0.0%`），`g_step` 局部 `u_2` 跳 `> 5 cm` 率较基线 `45.7%` 降 **`>= 80%`（`< 9.1%`）**；<br>③ `ego_suite`（4 圆柱 + 1 真墙/箱体泛化专项）物理碰撞统计（`ego_obs_*` + `mj_contactForce`）与 `mj_multiRay` + BEV 聚类闭环及 `mocap` 录像跑通；<br>④ 既有 `321` 测试全过（含 `test_hybrid_footstep_planner.py:547` 更新至 7 层级、`L1131` 零破坏通过）+ 零依赖隔离零违规 |
| **Phase 2**<br>*Teacher 局部 2.5D 栅格 + GRU + `K = 6` 规划器* | ① GPU **纯圆柱原语 + 密度/构型课程**生成器（`N_max=40`，`h_low ∈ [0.12, 0.19] m`）与 `src/supermimic/envs/` 鸭子类型 `Mid360LidarPatternCfg`；<br>② `EgoFootstepSamplerNet`（CNN+GRU+`prev_plan_shifted`, `K=6`, `~270k`）与双输出 ONNX/NumPy 导出；<br>③ `mjlab` 物理外层 `T = 8–12` 步闭环 RL 与 `DCM-ESDF QP (N=4, 双 ESDF + 动态 Tube)` 接线 | `envs/ego_clutter_generator.py`<br>`policy/ego_footstep_net.py`<br>`planner/ego_sampler_np.py`<br>`planner/dcm_dcbf_qp.py`（双 ESDF 约束）<br>`imagination/sampler_rl_trainer.py`<br>`scripts/train/train_footstep_sampler_rl.py` | ① `ego_suite`（含 `ego_wall_box_gen` 零样本泛化，Flat & RealG1）5 场景平均无碰撞完成率 **`>= 90%`**，**全部完赛回合**真实物理接触碰撞 `0`、交叉腿 `0`、`tilt > 20°` `< 0.5%`，前进效率 `forward_efficiency >= 0.70` 且犹豫占比 `hesitation_time_frac <= 0.10`；<br>② Orin NX / 单线程 CPU `Grid (<0.35 ms) + DynCluster (<0.10 ms) + Sampler (<1.75 ms) + Landability (<0.25 ms) + QP (<0.50 ms)` 总延迟 **`< 3.0 ms`**；<br>③ 叠加 3.5 节传感器退化 DR 后完成率掉幅 `< 5%` |
| **Phase 3**<br>*Student 纯深度/双传感器盲区记忆蒸馏（可选）* | ① `mujoco_warp.rays`（`N_max=40` mocap 障碍体）D435i `(2×48×64)` + Mid-360 `(2×72)` 退化渲染管线；<br>② `Depth/Lidar + GRU + occ_blind_hat (2×32×32)` Student DAgger 蒸馏与 ONNX 导出 | `policy/ego_student_net.py`<br>`scripts/train/train_ego_student_dagger.py`<br>`scripts/deploy/sim2sim.py`（端到端视觉推理闭环） | ① 仅凭原始深度/雷达输入（零显式建图）在 `ego_suite` 达到 Teacher `>= 90%` 水平；<br>② 脚下盲区障碍重建 `occ_blind_hat` IoU `>= 0.70`；<br>③ 推理延迟 `< 3.0 ms` |

### 6.1 Phase 1 实测验收记录、传感器消融与设计微调（2026-12-11）

所有 1 kHz `sim2sim.py` 验收评测均在单线程（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）、冻结 v1.1 权重（`deploy_artifacts/ckpts/footstep_walk_v3_60k.pt` + `logs/footstep_sampler_rl_m3_v2/sampler_rl_np.npz` + `logs/landability_v3_gen0b_nopw/landability_np.npz`）与 RealG1 全物理扰动配置（`--roughness uniform_8mm --friction-patches split_025_120 --waist-coupling --footstep-dorsal-imu`，每场景 `4` 个随机种子回合）下完成。

#### (1) RealG1 `path_obs_static` & `path_obs_dynamic` 稳态化与止抖门禁对比

| 指标 | v1.1 基线（12.5 Hz 重规划） | Phase 1 实测（`--footstep-event-hold`） | 门禁要求 | 结论 |
|---|---:|---:|---:|:---:|
| `path_obs_static` 完成率（4 trials） | `25.0% (1/4)` | **`100.0% (4/4)`**（`prog = 97.7%`, `term = 0.136 m / 3.4°`） | `>= 90.0%` | **PASS** |
| `path_obs_static` 对称障翻边情况 | 左右反复翻边（`mid_y ∈ [-0.208, +0.991] m`） | **单侧单调绕行、零翻边**（`mid_y ∈ [0.000, +0.771] m`） | `0` 翻边 | **PASS** |
| `path_obs_dynamic` 完成率（4 trials） | `100.0% (4/4)` | **`100.0% (4/4)`**（`prog = 100.0%`, `term = 0.100 m / 3.1°`） | 零回归（`100%`） | **PASS** |
| 步内 `target_u1_w` 单帧跳变 `> 2 cm` 率 | `27.35% (96/351)`（最大 `15.20 cm`） | **`1.19% (3/253)`**（纯 `HOLD_STEP` 帧 **`0.00%`**） | `< 2.0%` | **PASS** |
| `g_step` 局部 `u_2` 单帧跳变 `> 5 cm` 率 | `45.58% (160/351)`（最大 `67.24 cm`） | **`0.79% (2/253)`**（最大 `7.69 cm`，相对降幅 **`-98.27%`**） | 降幅 `>= 80%`（`< 9.1%`） | **PASS** |
| 交叉腿 / 障碍碰撞 / 规划中位耗时 | `0` / `0%` / `1.58 ms` | **`0` / `0%` / `0.35 ms`（p99 `6.15 ms`）** | `0` / `0%` / `< 20 ms` | **PASS** |

#### (2) RealG1 `ego_suite` 5 场景双传感器闭环基线（`--ego-sensor both --vis-raycast`，4 trials/场景）

> 注：Phase 1 零改动复用 v1.1 `K = 4`（`~0.8–1.1 m` 短视距）单障无状态 MLP 采样器，本组数据构成 Phase 2（`K = 6` + CNN + GRU Teacher）在 `12–14 m` 复杂多障碍场上的严格对照基线。

| 场景（目标里程 / 时长） | 存活率 | 净前进 `s`（进度） | 真实物理碰撞事件（`contacts_per_m`） | 峰值冲量 `N·s` | `forward_efficiency` | `hesitation_time_frac` | 规划中位 `t_plan` / 射线+栅格 `t_grid` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ego_slalom_pillars`（`12 m / 36 s`） | `4/4 (100%)` | **`7.69 m (64.1%)`** | **`0`（`0.000 /m`）** | `0.000` | **`0.391`** | `21.6%` | `0.34 ms` / `4.29 ms` |
| `ego_narrow_gates`（`12 m / 36 s`） | `4/4 (100%)` | `4.27 m (35.6%)` | **`0`（`0.000 /m`）** | `0.000` | `0.218` | `43.9%` | `0.35 ms` / `4.20 ms` |
| `ego_dense_cylinders`（`14 m / 42 s`） | `4/4 (100%)` | **`8.22 m (58.7%)`** | **`0`（`0.000 /m`）** | `0.000` | `0.358` | `22.9%` | `0.34 ms` / `4.41 ms` |
| `ego_dynamic_crowd`（`12 m / 40 s`） | `4/4 (100%)` | `7.09 m (59.0%)` | **`0`（`0.000 /m`）** | **`0.000`** | `0.324` | `31.4%` | `0.33 ms` / `4.22 ms` |
| `ego_wall_box_gen`（`14 m / 42 s`） | `4/4 (100%)` | `6.65 m (47.5%)` | **`0`（`0.000 /m`）** | `0.000` | `0.290` | `32.6%` | `0.54 ms` / `7.39 ms` |

- **单线程纯 NumPy 机载模块耗时拆解**：双通道 2-pass 1D 抛物线精确 EDT（`compute_esdf_2d_np` × 2）稀疏/常规场中位 **`~0.30 ms`**（高密 `260` 碎片压力场 `1.35 ms`），向量化有界 PCA 切分聚类 + `10 Hz` 速度跟踪常规场 **`< 0.50 ms`**（极端 `260` 噪点碎片压力场由 `92.1 ms` 压至 **`7.73 ms < 20 ms`**），`HYBRID_TIER_HOLD_STEP` 步中静默锁单拍 **`0.33–0.38 ms`**（远低于 `20 ms` 周期预算）。

#### (3) 双传感器互补消融对比（`--ego-sensor d435` vs `mid360` vs `both`，RealG1，4 trials/场景）

| 场景 | `--ego-sensor` | 存活率 | 净前进 `s`（进度） | 物理碰撞事件（`contacts_per_m` / 峰值冲量） | `forward_efficiency` | `hesitation_time_frac` | `t_grid` 中位 |
|---|---|---:|---:|---:|---:|---:|---:|
| `ego_dense_cylinders`（含 `0.18 m` 低矮短柱） | `d435`（`87°×58°`, `3.5 m`） | `4/4` | `8.93 m (63.8%)` | `0`（`0.000 /m`, `0.00 N·s`） | `0.389` | `20.0%` | `4.09 ms` |
| `ego_dense_cylinders`（含 `0.18 m` 低矮短柱） | `mid360`（倒装 `360°×[-52°,+7°]`） | `4/4` | `8.01 m (57.2%)` | `0`（`0.000 /m`, `0.00 N·s`） | `0.349` | `26.3%` | **`1.11 ms`** |
| `ego_dense_cylinders`（含 `0.18 m` 低矮短柱） | **`both`（融合）** | **`4/4`** | `8.22 m (58.7%)` | **`0`（`0.000 /m`, `0.00 N·s`）** | `0.358` | `22.9%` | `4.41 ms` |
| `ego_dynamic_crowd`（含侧向斜穿动态柱） | `d435`（侧向盲区 `> ±43.5°`） | `4/4` | `7.53 m (62.5%)`（`1/4` 完赛） | `3`（`0.096 /m`, `63.68 N·s`） | `0.345` | `29.1%` | `3.87 ms` |
| `ego_dynamic_crowd`（含侧向斜穿动态柱） | `mid360`（`360°` 近身盲区） | `4/4` | `7.59 m (62.6%)`（`1/4` 完赛） | `4`（`0.145 /m`, `56.60 N·s`） | `0.363` | `29.6%` | **`0.71 ms`** |
| `ego_dynamic_crowd`（含侧向斜穿动态柱） | **`both`（融合）** | **`4/4`** | `7.09 m (59.0%)` | **`0`（`0.000 /m`, `0.00 N·s`）** | `0.324` | `31.4%` | `4.22 ms` |

#### (4) Phase 1 落地产物路径与闭环实施微调说明

- **核心报告与诊断录像产物**（均含完整 `u_1..u_K` 步链、3D 射线点云、`d_vis.mocap` 同步及右上角 `160×160` BEV PiP）：
  - RealG1 路径复验报告：`deploy_artifacts/reports/sim2sim_footstep_v2_phase1_realg1_path.json` 及录像目录 `deploy_artifacts/reports/videos_v2_phase1_path/`；
  - `ego_suite` 双传感器全 5 场景报告：`deploy_artifacts/reports/sim2sim_footstep_v2_phase1_ego_both.json` 及录像目录 `deploy_artifacts/reports/videos_v2_phase1_ego/`；
  - `d435` / `mid360` 传感器消融报告：`deploy_artifacts/reports/sim2sim_footstep_v2_phase1_ego_d435.json`、`deploy_artifacts/reports/sim2sim_footstep_v2_phase1_ego_mid360.json` 及录像目录 `deploy_artifacts/reports/videos_v2_phase1_ablation/`。
- **实施期设计微调与深度审计加固（共 6 项，零破坏原契约）**：
  1. **动态让行/紧急停步后的防自锁豁免**：当机器人处于需持续前进区间（非近终点、非低速停驻点、无动态横穿阻挡）而上一拍 `prev_shifted_steps` 为原地等待/紧急收步（净位移 `< 0.12 m` 或 `used_capture_stop`）时，自动清空 `prev_shifted_steps` 连续性锚定，并在模态排序中将零进度/倒退模态置入低优先级 `progress_tier = 0`，彻底消除动态障驶离后被 `w_traj_cont = 2.2` 锁在原地的死锁；
  2. **2D 终点邻近门控与绕障后快速归位**：`has_near_terminal` 增加真实 2D 欧氏终点距离门控（`<= 0.68 m`），避免大横向绕障（`|y| ~ 0.65 m`）时弧长游标提前置位终点标志；同时将绕障后归位判据扩展为 2D 包络净空（`ox < -0.05` 且 `|oy| > r_env + 0.08`），并对距离 `> 0.82 m` 的 Stage-4 A\* 归位种子截断至 `0.72 m` 非停驻中间引导点且跳过被拒采样轨迹的 `w_prev` 拉回；
  3. **旧版 `HierarchicalFootstepPlanner` 紧急收步节拍兼容**：`compute_capture_stop_fallback()` 新增可选参数 `t1_duration: float | None = None`——在 `HybridFootstepPlanner` Stage 5 中显式传入当前步 `t_cur_step` 保证 `xi_td1` 传播自洽，而在 `DCMFootstepQP.solve()` 内部默认保留 `0.32 s` 快收步节拍，确保既有 `test_footstep_deploy_e2e.py` 全量零回归；
  4. **`VEL_HEADING` 虚拟路径 `1.0 s` 航向角上限截断 + `C^1` 切线延拓**：对齐 §3.1 `clip(w_z_des * 1.0, -pi/3, +pi/3)` 航向视界，防止 `2.70 m` 恒曲率外推在大角速度回正指令下卷曲成 `> 120°` 掉头弧线（使 `ego_slalom_pillars` 净前进距离由 `5.12 m` 提升至 `7.69 m`、`+50.2%`）；
  5. **全列自由空间 3D 擦除、栅格包围盒裁剪与单柱月牙防误切**：移除偶数宽度（`48×36`）D435i 图像上的扁平 `::2` 抽稀（杜绝奇数列永久盲条纹与运动圆柱彗星拖尾），改用解析 3D 栅格包围盒射线退出裁剪与预计算格心 `z_ground_clear` 查表；对 `r_circum <= r_split_max = 0.20 m` 及单侧 `0.75*Δ` 厚度正则下的单柱弧面保持紧凑单簇（`is_split_segment = False`）并对跟踪半径施加 EMA 平滑，配合已移动轨迹恒速预测匹配，使 `ego_dynamic_crowd` 双传感器融合实现 **`0` 物理碰撞**；
  6. **负初始净空下的 `50 Hz` 硬入侵冷却保护与向量化聚类防尖峰**：仅当 `committed_clr >= 0.0` 首次跌破 `0.0` 或负净空继续恶化 `> 1 cm` 时跳过 `0.08 s` 冷却（消除 `CAPTURE_STOP` 步内 `50 Hz` 无限重触发，将 `ego_suite` `capture_stop` 触发总数削减 **`73.6%`**）；同时将单格连通域快路径与 `10 Hz` 距离矩阵全向量化，使极端高噪碎片场下聚类耗时由 `92.1 ms` 降至 `7.7 ms`。

---

## 7. 已锁定的 Phase 1 决策与文件级实施蓝图

### 7.1 Phase 1 锁定决策汇总

| 编号 | 决策项 | 选定方案 | 关键工程考量 |
|---|---|---|---|
| **V2-P1** | 步中更新与止抖策略 | **换脚主规划（`step_triggered_hold: bool = False` 默认兼容旧测试，Ego-Vision/`ego_suite` 默认开启）+ `HYBRID_TIER_HOLD_STEP` 静默锁（绕过 `MidSwingTargetLock` 收缩与 `closing_snap`）+ 正向 `xi_exp(phi)` 死区（`> 0.08 m`, `phi < 0.95`）/ 滞回障碍入侵事件触发 + QP `0.5*w_prev` 平滑（碰撞/换边/意图突变时清零）** | 正常行走零步内抖动、零无效 50 Hz `cached_qp` 重解，遇推力/突发障自动解锁且不拖回碰撞区 |
| **V2-P2** | 路径防发散 / 去犹豫 | **无显式 `obs_id` 锁，纯用脚奇偶对齐的强轨迹连续性代价（`w_traj_cont = 2.2`）+ 步序中点横向趋势惯性（`+1.20`）+ 修复全部 3 处 `set_obstacles()` 清零链路** | 消除左右脚 `±0.12 m` 交替偏置，与无 ID 的 BEV 聚类障碍物天然一致，无缝衔接 Phase 2 |
| **V2-P3** | Phase 1 传感器与聚类闭环 | **默认倒装 Mid-360（`roll = π, [-52°, +7°]`）+ D435i `mj_multiRay`（`group = 4`, `flg_static = True`, 12 参）→ `LocalEgoGridBuilder (4×64×64)`（步内钉死 `F_stance_td`、换脚单次滚动、高度带 3D ray-clearing、`z_ground_clear(r)`、`vis_conf < 0.15` 驱逐）→ 递归 PCA/分块有界聚类（`r_split_max <= 0.20 m` + 墙面内缩、`height = 0.18 / 1.70 m`）+ `10 Hz` 1-to-1 速度跟踪 → `set_local_obstacles`（`M_qp = 12–16`, `M_sampler = 6`）** | 修正倒装盲区、双坐标变换、墙体虚胖堵走廊、30 Hz 速度抖动与高射擦除低障等全部闭环陷阱 |
| **V2-P4** | `sim2sim.py` 场景、物理与可视化 | **`ego_suite` 5 场景（常规 `12–14 m / 36–42 s`，支持 `--ego-long` `20 m / 60 s`；4 纯圆柱 + 1 真墙/箱体泛化专项 `ego_wall_box_gen`）+ 局部罗盘 `ego_intent` + `ego_obs_*` 碰撞与 `mj_contactForce` 统计 + `contacts_per_m / forward_efficiency / hesitation_time_frac` 过程指标 + `z_base = -0.02 m` 嵌入 + `g1_common.py` 粗糙度拓宽与摩擦白名单 + `d_vis.mocap` 视频同步 + 完整 `u_1..u_K` 与 BEV PiP** | 同步保留原有 `path_suite`（零回归），量化捕捉障碍前缩步与犹豫，并直观对比 `--ego-sensor d435|mid360|both` 及 `--mid360-upright` 消融差异 |
| **V2-P5** | 高度阈值与训练几何收敛 | **锁定 `G1_LOW_OBS_HEIGHT_MAX = 0.20 m` 零破坏对齐 v1.1（BEV `0.22 m` 切分、低障聚类 `0.18 m`、低训练柱 `0.12–0.19 m`）；训练期统一纯圆柱原语（`N_max = 40`）+ 密度/构型课程，Phase 2 QP 锁定 `N = 4` + 双 ESDF + 混合动态 Tube** | 彻底消除 `0.20/0.25/0.30 m` 高度口径冲突与 `N = 6` QP 病态，兼顾 4096 环境 GPU 极速训练与墙体泛化 |

### 7.2 Phase 1 文件级实施拆分（共 4 个核心单元）

1. **Unit 1 — `src/supermimic/planner/types.py` & `src/supermimic/planner/dcm_dcbf_qp.py`（统一高度常量 + QP 时序平滑）**：
   - `planner/types.py`：新增并导出 `G1_LOW_OBS_HEIGHT_MAX: float = 0.20`；
   - `planner/dcm_dcbf_qp.py`：`DCMFootstepQP.solve()` 新增可选 `prev_steps_xy`（支持 `L <= N`）、`prev_steps_mask`、`w_prev_step_0 = 6.0`、`w_prev_step_rest = 2.5`（遵循 `0.5 z^T H z + g^T z` 的 `H += w` 约定，`locked_step1` 生效时自动跳过 `k = 0`，默认 `None` 零回归）。
2. **Unit 2 — `src/supermimic/planner/hybrid_planner.py`、`src/supermimic/deploy/stance_estimator.py` & `src/supermimic/deploy/core.py`（换脚主规划 + 事件触发 + 无 ID 轨迹连续性 + `ego_intent` 桥接）**：
   - `stance_estimator.py`：在 `StanceEstimate`（`L1187-1215`）新增暴露 `last_step_delta_xy`、`last_step_delta_yaw` 与 `stance_switched`（在 `L1355-1385` 换脚处填充）；
   - `hybrid_planner.py`：新增 `step_triggered_hold: bool = False`、`HYBRID_TIER_HOLD_STEP = "hold_step"`（同步更新 `HYBRID_FALLBACK_TIERS` 与 `L992-1000` 诊断统计）、正向 `xi_exp(phi)` 缓存与 `phi >= 0.95` 抑制、`CLOSING_SNAP`/`CAPTURE_STOP` `xi_td1` 修正、`HOLD_STEP` 旁路 `MidSwingTargetLock`/`_try_closing_snap`/`async_astar`、窄门滞回 Trigger #2、碰撞/换边/意图突变清零 `w_prev`；修复 `set_obstacles()`（`L1267-1272, L2757-2758`）与全部 `_prev_bypass_side` 位点（`L2217-2295, 2582-2590, 3386-3390, 3635-3638, 3708-3713`）；新增 `set_local_obstacles(local_tubes, p_td, psi_td, t_now)`、前向走廊威胁排序（`M_qp = 12–16` / `M_sampler = 6`）及 `ego_intent` 滚动 `2.25 m` 虚拟 `SE2Path` 桥接；
   - `core.py`：核查 `L2015-2016, 2140-2141, 2160` 障碍更新链路，在 `FootstepGoalSource`（`L1864-1896`）与 `DeployCore.step()`（`L2527-2578`）新增 `set_ego_velocity_intent()` / `_has_ego_intent()` 旁路 Standby、`stop_req` 安全收步与可选 ego-grid 刷新钩子。
3. **Unit 3 — `src/supermimic/planner/ego_grid.py`（纯 NumPy BEV 栅格 + 盲区滚动 + 双 EDT + 有界半径聚类）**：
   - 实现 `LocalEgoGridCfg` / `LocalEgoGridBuilder`（`4×64×64 @ Δ = 0.07 m`，步内钉死 `F_stance_td` + 换脚单次滚动、局部地平面倾角补偿 + `z_ground_clear(r)`、传感/距离自适应 log-odds、高度带门控 3D ray-clearing、`vis_conf < 0.15` 驱逐、纯 NumPy 2-pass 1D 抛物线双 EDT）与 `extract_bounded_obstacle_tubes()`（递归 PCA / 空间分块 `r_split_max <= 0.20 m` + 墙面内缩、`height = 0.18 / 1.70 m`、`10 Hz` 1-to-1 速度跟踪且切分墙段禁用速度）；严格零 `torch`/`mjlab`/`mujoco`/`scipy` 依赖并由 `planner/__init__.py` 导出。
4. **Unit 4 — `scripts/deploy/sim_sensors.py`、`scripts/deploy/g1_common.py`、`scripts/deploy/sim2sim.py` & `tests/test_ego_planner_stability.py`**：
   - `sim_sensors.py`：实现 `G1HeadSensorMountCfg`（默认倒装 Mid-360、外旋 XYZ `rpy`、自动 `1.0 cm` XML 偏移补偿）、12 参 `mj_multiRay(..., group=4, flg_static=True, normal=None, bodyexclude=torso_link_id)` 双传感器仿真器与 `MjSpec` 静态（`z_base = -0.02 m`）/ `mocap` 多障碍注入器（`ego_obs_*` 与 `floor` 均归入 `group = 4`）；
   - `g1_common.py`：拓宽 `apply_mjcf_roughness_and_condim6()` `half_xy` 覆盖 `14+ m` 场景并将 `sm_rough_geom_*` 归入 `group = 4`（`L439-446`），更新 `StepFrictionPatcher`（`L480-486`）跳过 `ego_obs_*`；
   - `sim2sim.py`：更新 `FOOTSTEP_PLANNER_TIERS`（`L3210-3217`）、`unitree_model` 摩擦白名单（`L696-697`）、`MjSpec` 强制路径与 `unitree_base` 缓存键（`L214-216, 665-686`）、编译-FK 对齐（`L4057-4075, 4174`）、`opt.geomgroup[4] = 1` 渲染可见性（`L4397`）与 `d_vis.mocap_pos/quat` 视频拷贝（`L4819-4821`）、`ProcessPoolExecutor` `job` 字典与 `ego_completed` 指标（`L4917-4936, 5510-5525`）；接入 `ego_suite` 5 场景（含 `--ego-long` `20 m / 60 s`）、`contacts_per_m / forward_efficiency / hesitation_time_frac` 过程指标、`--ego-sensor`、`--mid360-upright`、`--footstep-event-hold`、`--vis-raycast`、`ego_obs_*` + `mj_contactForce` 碰撞统计、全步 `u_1..u_K` 与 BEV PiP；
   - `tests/test_hybrid_footstep_planner.py`（仅更新 `L547-554` 7 层级集合断言，保持 `L1131-1143` 零改动通过）& 新增 `tests/test_ego_planner_stability.py`：覆盖零依赖隔离、正向 `xi_exp(phi)` 零偏置、步内 `HOLD_STEP` `0.000 m` 零抖动（含摆动滞后不触发 `MidSwingTargetLock` 收缩）、对称障无翻边与中点趋势无左右交替偏置、高度带 3D ray-clearing、墙体有界内缩切分聚类、`F_stance_td → odom` 无双变换、`10 Hz` 1-to-1 速度跟踪（静墙速度为 0）、`ego_intent` 起步与安全 `stop_req`、以及 `sim2sim` 物理碰撞与射线闭环烟测。
