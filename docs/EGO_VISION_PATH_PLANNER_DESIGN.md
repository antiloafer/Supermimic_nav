# 纯视觉 + 无速度参考轨迹规划器设计文档（Ego-Vision Path-Conditioned Footstep Planner v3.1 纯神经终态落脚点对齐版）

> 离散落脚点与机载局部规划器基线见 [FOOTSTEP_PLANNER.md](FOOTSTEP_PLANNER.md)。

> **文档状态**：**第 0–8 节保留 v3.1 架构设计脉络（单轨无分层、纯神经终态双脚对齐、`5 cm` 净空；原 `EGO_WEIGHT_SCHEMA = 2` / `4-ch` 历史细节已标出并修正失实处），第 9 节为已取代的 `schema=3` 历史对照锚点，第 10 节为当前 `footstep-main` 唯一生效的主线实现（`EGO_WEIGHT_SCHEMA = 5`, `12-ch` BEV + 外置 10 Hz `ExternalDynamicCPATracker` / Option B CPA 护栏，`logs/ego_teacher_v7_vel12_p2_antihes/teacher.npz`）。** 底层仍严格保持 `17-D g_step`、`FootstepWalkPolicy` 与 v1.1 `FootstepSamplerNet (K=4)` 100% 向后兼容。

---

## 核心设计决策（`D1–D7`）

| 编号 | 决策项 | 锁定极简统一方案 | 解决的根因与收益 |
|---|---|---|---|
| **D1** | **极简无分层纯神经单轨规划器** | 部署主路径采用独立纯 NumPy `EgoPathFootstepPlanner`（当前 **778 行**）：真 `O(1)` `HOLD_STEP` 前置短路 + 触地拍懒感知 + 单一评分选模（含位置与偏航连续性）+ **`5 cm` 静态 `DualESDF`/动态排斥解析护栏**（`esdf_horizon_steps = 4`，`_guard()` 推离前 2 步 `steps[:2]`）+ 极低可行率 LIPM 捕获保险丝；**零 QP、零步态 A\*、零 `dcm_deadband`、零解析 `closing_snap` 改脚（含最后两步全程纯神经输出）**。`HybridFootstepPlanner` 仅冻结保留给 v1.1、`path_suite` 与 `--ego-planner legacy` 对照基线 | 消除 5,619 行旧外壳延迟爆炸，根除解析 `closing_snap` 盲踩相对步宽导致的 `10–12 cm` 终态锁死偏差与 `1 cm` 极薄静态余量导致的贴柱擦碰 |
| **D2** | **唯一几何张量与终态双脚主目标** | 外部契约锁定 `local_ref_path (12, 5) = [x, y, cos_psi, sin_psi, is_terminal]`（`F_stance_td` 下 `3.0 m` 广义弧长前瞻），网络维持 6 输入原顺序；权重契约由 v3.1 `schema=2`（`4-ch`）演进至当前 **`EGO_WEIGHT_SCHEMA = 5`（`12-ch`）**（详见 §10）。任何带 `is_terminal = 1.0` 的 `SE2Path` 末点 `(p_end, ψ_end)` 唯一映射为标称终态落脚点对 `(p_L*, p_R*, ψ*)`（间距 `w = 0.24 m`）；主动停步与 Watchdog 超时替换为锚定当前双脚中点位姿的 2 点终端 `SE2Path` | 保持网络接口零改动的同时，把终点从模糊的“骨盆/中点圆”精确锚定到左右足底物理落点 |
| **D3** | **无中点距离阈值的纯落脚点门控** | **彻底废除 `terminal_dist_tol_m` 中点圆门限与 `_capture(..., closing=True)`**。训练与部署共享同一套纯落脚点门控：① 仅在支撑脚已位于 `p_s*` 内且神经网络输出的第一步 `(p_1, ψ_1)` 也落入摆动脚目标 `p_w*` 内（每脚 `<= 0.06 m / 6°`）时允许 `u_1.is_stop = True`（否则强制置 `False` 防半路早产停步）；② 仅当左右足底实测同时落入 `(p_L*, p_R*, ψ*)` 且双足稳态可捕获时锁入 `MODE_DS_STOP` | 彻底消灭在 `0.15–0.30 m` 错位一个脚宽处反复触发 `0.40 s` 驻留、原地踏步到超时的死循环 |
| **D4** | **紧凑单层网络（`~297.8k` 部署 / `363.9k` 总）+ 加速感知** | 保持 `EgoFootstepSamplerNet`（`PathHeatmapSplat` + 4 层 CNN + `Linear(60,64)` + `GRUCell(256,128)`，`K=6`、`EGO_RAW_DIM=166`；`obs_dim=40` 时部署参数 **`297,822`**，训练总参数 **`363,870`** 含 `blind_occ` `66,048`；v3.1 `schema=2` 旧版约 `296.7k`）。搭配方位角折叠 2.5D 射线清理 + 外置 10 Hz `ExternalDynamicCPATracker` + 触地懒拉取纯物理 `DualESDF(margin = 0.05 m)` + NCHW 单样本快速前向 | `HOLD_STEP` 设计 `< 0.05 ms`（§10.2 `s0_t0` 实测中位 `0.02 ms` / 均值 `0.08 ms`），`main_plan_ms` 实测 `2.93 ms`（中位 `2.82 ms`） |
| **D5** | **无脏停步示范 + 链式终态落脚点 BC** | 基于单一 `sample_unified_se2_scenario` 采样无先验 `intent_path` 与静/动圆柱（平衡覆盖 `0.5–3.5 m` 全向/大转角精确上靶与 `3.5–10.5 m` 密林绕障，确保 `32` 步预算内高比例抵达真终点）；Stage 1 **严禁混入半路 `used_capture_stop` 伪停步样本**，统一 `stop_req` 锚点与 `0.24 m` 初态脚距，并在 BC 损失中加入 **`K=6` 链式展开终态双脚对齐损失** | 根除旧数据集中 `34%–56%` 停步标签偏离 `(p_L*, p_R*) > 10 cm` 的脏监督与多步串联旋转误差累积 |
| **D6** | **全链路训练-部署落脚点同构 + 足底上靶 RL** | ① RL rollout 删除解析 `close` 覆写，与部署共享纯神经末两步与落脚点门控；② RL `_plan_dual_envelope_penalty_torch` 补齐 **`0.50/0.75` 摆动足弦净空 + `5 cm` 静态/动态余量**；③ RL `mid_step_trigger`（`0 < phi < 0.65`）补齐空中摆动脚 `v_swing_max` / `0.14 m` 收缩盒；④ 删掉骨盆悬停温床 `r_goal_approach` 与 `0.22 m` 骨盆终判，切换为**双脚足底势能推进 $\Delta\Psi_{\text{feet}}$ + 规划步序上靶奖 `r_terminal_plan` + 双脚精确落位大奖 `r_goal_bonus`** | 消除低矮柱扫腿导致的部署期 3 模态全碰、步中瞬移跳靶与骨盆错位停步舒适区 |
| **D7** | **单一纯圆柱随机森林单阶段 `sim2sim` 验收** | `ego_random_forest`（`30 × 30 m`，`180` 静柱 + `30` 动柱，`180 s` 超时，RealG1 + `uniform_8mm` + 全回合 DR + 头部传感器退化，脚背 IMU 默认关闭）单阶段端到端评估：喂单一直连带末段随机 `goal_yaw` 的 `SE2Path`，换脚刚体对齐 `odom` 时保持规划器内部自管游标与收步锁不被外部骨盆游标覆写 | 直接验证纯视觉单层神经规划器在长程随机密林中的大裕度绕障、纯神经末两步精准上靶与稳态停驻 |

---

## 1. 架构不变量（五条不可违背）

1. **零重依赖机载隔离**：`src/supermimic/planner/`（`ego_path_planner.py`、`ego_cpa_guard.py`、`ego_occ_flow.py`、`ego_grid.py`、`ego_sampler_np.py`、`ego_esdf.py`、`path_utils.py`）与 `src/supermimic/deploy/` 严格零导入 `torch` / `mjlab` / `mujoco` / `scipy`（旧 `dcm_dcbf_qp.py` 仅惰性调用 `src/supermimic/_legacy_qp.py` 中的 `scipy.optimize.minimize` 退化回退，不被 `ego_path_planner.py` 引用）；`scripts/deploy/sim2sim.py` 严格零导入 `torch` / `mjlab`。
2. **底层控制与冻结头零破坏**：继续输出标准 `17-D g_step` 给 `FootstepWalkPolicy`；冻结复用 `DynamicsMLP (170-D)` 与 `LandabilityHead_0 (71 -> 8)`。
3. **全程 `F_stance_td` 自我中心共注册**：`local_grid (当前 12×64×64；v3.1 为 4×64×64)`、`local_ref_path (12×5)`、`obs_state` 均表达在排除步内偏航滑移 `dpsi_slip` 的锁定触地支撑脚系 `F_stance_td`。
4. **单轨统一、无分层、纯神经收步**：`EgoPathFootstepPlanner` 内部不引入 2D A\* 路径规划层、不引入点足 DCM-QP、不按任务类型分叉逻辑、**不引入解析 `closing_snap` 覆写最后两步落脚点**。
5. **v1.1 与 A/B 向后兼容**：`HybridFootstepPlanner` 完整保留给 v1.1 `FootstepSamplerNet (K=4)`、`path_suite` 与 `--ego-planner legacy` 对照基线，不破坏任何既有 v1.1 行为。

---

## 2. 统一数据流与坐标系边界

```text
  上游输入（零速度指令，统一收敛到单一 SE2Path -> 终态目标脚位对 (p_L*, p_R*, ψ*)）:
  ├─ [有图全局] SE2Path（换脚以全局定位刚体对齐到 odom，保持内部 s_cursor）──┐
  ├─ [无图轨迹] (M, 2|3), t_obs (F_base) ──► 环缓冲对齐转 SE2Path ───────────┼─► [EgoPathFootstepPlanner._path]
  ├─ [VLM 单点] (xy[, yaw]), t_obs ───────► 2 点局部轨迹转 SE2Path ──────────┘         │
  └─ [主动停步 / Watchdog 超时] ──────────► 锚定当前中点位姿 2 点终端 SE2Path ─────────┘
                                                                                       │
    [StanceStateEstimator] (50 Hz 降采样 1.5 s 环缓冲)                  [HOLD_STEP O(1) 前置短路 <0.05 ms]
            │                                                                          │ (仅触地拍 / DS启动 / 动态硬侵入)
            ▼ (dp_step, dpsi_step, switched)                                           ▼
    [LocalEgoGridBuilder]                                         [resample_ref_path_5d_np -> (12, 5)]
     ├─ 50 Hz 方位角折叠 2.5D 射线清理                                                  │
     ├─ 外置 10 Hz ExternalDynamicCPATracker (|v|>=0.10 m/s)                            ▼
     └─ 触地拍懒拉取 local_grid (12×64×64) + 纯物理 DualESDF(0.05m) ─► [NumpyEgoFootstepSampler (~297.8k, K=6)]
                                                                                       │ (M=3 × K=6，含纯神经最后两步)
                                                                                       ▼
                                                      [运动学/摆速裁剪 + LandabilityHead (B=3) + 含偏航连续性的统一选模]
                                                                                       │
                                                                                       ▼
                                                      [全模态不清 -> 5cm 余量 4 步解析 ESDF/动态推离; 全低可行 -> LIPM 捕获步]
                                                                                       │
                                                                                       ▼
                                                       [纯落脚点 (p_L*, p_R*, ψ*) is_stop 门控 & 双足到位 MODE_DS_STOP 验收]
```

> **定位坐标系边界**：有图全局模式使用全局定位位姿将 `SE2Path` 刚体对齐到 `odom`（换脚调用 `set_path(..., s_cursor=None, reset_state=False)` 仅更新刚体变换后的路径与 `(p_L*, p_R*, ψ*)`，**严禁用骨盆外部游标覆写规划器自管 `_path_s_cursor`**）；无图局部模式零全局 SLAM 依赖，在 `t_obs -> t_now`（`<= 1.5 s`）短窗内用 `StanceStateEstimator` 环缓冲做刚体对齐。

---

## 3. 锁定契约：`local_ref_path`、终态目标双脚对与薄路径入口

### 3.1 `local_ref_path (12, 5)`、终态落脚点对 `(p_L*, p_R*, ψ*)` 与权重契约

锁定常量：`EGO_PATH_NUM_WAYPOINTS = 12`、`EGO_PATH_WAYPOINT_DIM = 5`、`EGO_PATH_LOOKAHEAD_M = 3.0`、`EGO_PATH_HEATMAP_SIGMA_M = 0.12`、`EGO_HORIZON = 6`、`EGO_HIDDEN_DIM = 128`、`EGO_RAW_DIM = 166`、`EGO_GRID_CHANNELS = 12`、`EGO_VEL_NORM_MPS = 1.20`、`EGO_WEIGHT_SCHEMA = 5`（当前 `load_npz` 拒绝 `version != 5` 的 `.npz`；v3.1 设计初期曾为 `schema=2`）。

- **`local_ref_path` 采样语义**：在当前 `F_stance_td` 下沿 `SE2Path` 广义弧长 `compute_se2_progress_np(..., stationary_yaw_scale=0.5)` 等距采样 `[s_cursor, s_cursor + 3.0] m`，输出 `(12, 5) float32`：`[x_i, y_i, cos(psi_i), sin(psi_i), is_terminal_i]`。
  - **游标投影一致性**：训练端（Stage 1 `ego_imitation.py`、Stage 2 `ego_physical_rollout.py`）与部署端（`ego_path_planner.py`）统一使用双脚中点位姿 `(0.5 * (p_L + p_R), mid_yaw)` 与相同的 `cursor_search_ahead_m = 1.80 m` 单调推进 `s_cursor`（纯原地转向零长弦使用 `weight = 0.25` 推进航向弧长；平移段按弦投影避免到达末点 XY 后因未转完航向将 `wp[0]` 拉回身后）。
  - **终点与主动停步统一编码**：余长 `< 3.0 m` 时尾部重复末点并置 `is_terminal = 1.0`；主动停步或 Watchdog 超时（默认 `2.0 s`）直接将当前路径替换为锚定当前双脚中点/朝向的 2 点终端 `SE2Path`。
- **标称终态落脚点对 `(p_L*, p_R*, ψ*)`（唯一终点几何事实源）**：
  对任意 `is_terminal = True` 的 `SE2Path`，设末点为 `(p_end, ψ_end) = (path.xy[-1], path.psi[-1])`，左向法向量 $\hat{n}(\psi_{\text{end}}) = (-\sin\psi_{\text{end}},\, \cos\psi_{\text{end}})$，标称脚距 $w = \text{G1\_NOMINAL\_STANCE\_WIDTH} = 0.24\text{ m}$：
  $$p_L^* = p_{\text{end}} + \frac{w}{2}\,\hat{n}(\psi_{\text{end}}),\qquad p_R^* = p_{\text{end}} - \frac{w}{2}\,\hat{n}(\psi_{\text{end}}),\qquad \psi_L^* = \psi_R^* = \psi_{\text{end}}$$
  在 `F_stance_td` 下，`local_ref_path[-1, :4]` 已完整包含 `(p_end, cos ψ_end, sin ψ_end)`，网络无需增加任何新输入即可唯一解析出当前摆动脚与支撑脚各自的终态目标槽位。
- **DS-Stop 双行启动变换**：`shift_ref_path_np` / `shift_ref_path_torch` 与 `shift_ego_grid` 同步将 Row 1 从左脚系 `F_L` 变换到右脚系 `F_R`。

### 3.2 `StanceStateEstimator` 环缓冲与 `path_utils.py` 薄辅助函数

- `StanceStateEstimator`（`src/supermimic/deploy/stance_estimator.py`）：50 Hz 门控降采样入队（容量 `128`、缓冲跨度 `2.56 s`，`pose_ring_max_age_s = 1.5 s` 会拒绝超龄查询），记录 `(t_s, base_pos_odom[2], base_yaw_odom)`，通过 `lookup_base_pose(t_obs)` 做 SE(2) 插值。
- `path_utils.py` 保留薄路径构造/重采样函数；`EgoPathFootstepPlanner.set_path(path, *, s_cursor=None, reset_state=True, terminal_stance_width=G1_NOMINAL_STANCE_WIDTH, is_terminal=True)` 在 `reset_state=False` 且 `s_cursor=None` 时保留现有单调 `_path_s_cursor`，并同步缓存新路径对应的 `_terminal_pair = (p_L*, p_R*, ψ*)`。此外提供 `set_local_trajectory(..., stop_req=False, timeout_s=2.0)` 与 `set_local_subgoal(..., stop_on_arrival=True, timeout_s=2.0)` 封装。

---

## 4. 无分层纯神经规划器（`EgoPathFootstepPlanner`）与 `5 cm` 净空管线

### 4.1 `EgoFootstepSamplerNet`（`obs_dim=40` 时部署参数 `297,822` / `~297.8k`，含训练专属 `blind_occ` 共 `363,870`，6 输入顺序锁定）

| 索引 | 名称 | 形状 | 说明 |
|---|---|---|---|
| 0 | `local_grid` | `(B, 12, 64, 64)` | 当前 `schema=5`：`[occ_low, occ_body, esdf_norm, vis_conf, scan_{low,body}_{t0,t1,t2}, vx_norm, vy_norm]`（v3.1 `schema=2` 曾为 4 通道） |
| 1 | `obs_state` | `(B, 34)` 或 `(B, 40)` | 机载可观测状态（可选尾接 `xi_hat[0:6]`） |
| 2 | `local_ref_path` | `(B, 12, 5)` | `F_stance_td` 下 `[x, y, cos_psi, sin_psi, is_terminal]` |
| 3 | `step_delta` | `(B, 3)` | 换脚步移 `[dx, dy, dpsi]`；步中重规划填 `0` |
| 4 | `prev_plan_shifted` | `(B, 28)` | 上一拍实际执行的前 4 步链式相对步序 + 掩码 |
| 5 | `h_prev` | `(B, 128)` | GRU 隐状态 |
| 输出 | `raw_output`, `h_next` | `(B, 166)`, `(B, 128)` | `M=3 × K=6` 候选步 + `first_swing_logit` |

### 4.2 `EgoPathFootstepPlanner` 极简设计（`src/supermimic/planner/ego_path_planner.py`，当前 `778` 行）

1. **真正 `O(1)` 的 `HOLD_STEP` 前置短路（设计目标 `< 0.05 ms`；实测 `s0_t0` 中位 `0.02 ms` / 均值 `0.08 ms`）**：
   - 若 Watchdog 超时（`t_now > _path_expire_t`），立即将 `self._path` 置为锚定当前双脚中点位姿的 2 点终端路径并标记 `_path_dirty = True`；
   - 若 `_stop_committed` 为 `True` 且无新目标路径跳变，无条件走 `HOLD_STEP` 直至触地进 `MODE_DS_STOP`；
   - 当前实现包含 **4** 条步中重规划触发路径（另加 `force_replan`）：
     1. `"path_jump"`：`_path_dirty` 为真时执行一次路径跳变检查（末点终停翻转、前 6 点平均位移 `> 0.35 m` 或偏航跳变 `> 25°`），未跳变则清 `_path_dirty`；
     2. `"dyn_intrusion"`：动态障碍非空时检查前 2 步是否侵入移动柱（默认 `dyn_intrusion_soft_hard_gate = True`：soft `phi < 0.55, max = 1`，hard `phi < 0.62, max = 2`，恶化滞回 **`dyn_intrusion_hyst_m = 0.05 m`**，硬触发要求 `gap_0 < -0.05` 或相对已提交 CPA 裕度恶化 `> 0.10 m`）；旧单层默认 `dyn_intrusion_phi_max = 0.58`；
     3. `"occ_intrusion"`：周期 `mid_replan_period_s = 0.10 s`、`phi <= min(0.65, mid_replan_phi_max=0.60)`、`mid_replan_max_per_step = 2`、切换滞回 `mid_replan_hysteresis = 0.15`；
     4. `"occ_flow_intrusion"`：可选多帧占据流前瞻（`ego_occ_flow.py`，默认 **`enable_occ_flow = False`**）。
2. **触地拍主推理 + `5 cm` 全高度净空 + 含偏航连续性的统一选模**：
   - 懒拉取 `(local_grid, DualESDF(*get_static_dual_esdf_m(), margin=cfg.obs_safety_margin_m))` → `NumpyEgoFootstepSampler` → 单样本运动学裁剪（anti-crossover `>= 0.15 m`、椭球可达域、`T_1 ∈ [0.30, 0.55] s`、`phi > 0.65` 严锁 `u_1`；当 `0.05 < phi <= 0.65` 步中重规划时同步按空中实时摆动脚 `p_swing` 与剩余时间 `(1 - phi) * T_1` 施加 `v_swing_max = 1.10 m/s` 及 `G1_RETARGET_PERT_CAP = 0.14 m` 收缩盒）→ 批量 `NumpyLandabilityHead (B=3)`；
   - **`5 cm` 统一全高度净空（`DualESDF.margin = 0.05 m`、`obs_safety_margin_m = 0.05 m`）**：
     - 静态查 `DualESDF` 前 **`4`** 步（`esdf_horizon_steps = 4`）的 4 个包络点：落脚点 `foot_m`（`0.10 + 0.05 = 0.15 m`）、躯干中点 `body_m`（`0.32 + 0.05 = 0.37 m`）、摆动足弧 `0.50` 与 `0.75` 分位弦点 `foot_m`（`0.08 + 0.05 = 0.13 m`）；
     - 动态查近场前 2 步对移动柱（当前阈值 `dyn_speed_thresh_mps = 0.10 m/s`）同半径 + `0.05 m` 余量的双高度/摆动弦净空（启用 `enable_cpa_guard = True` 时叠加连续时间 CPA 净空检查）；
   - **统一单一评分**（`cont(m)` 同时计入前 4 步落脚点 XY 位置与脚尖偏航跳变 $\text{cont}(m) = \frac{1}{N}\sum_{k=0}^{N-1} 0.85^k (\|p_k - p_k^{\text{prev}}\|_{xy} + 0.25\,|\operatorname{wrap}(\psi_k - \psi_k^{\text{prev}})|)$）：
     $$\text{score}(m) = \log \pi(m) + w_{\text{land}}\, p_{\text{feas}}(m) + w_{\text{clr}}^+\, \min(\text{clr}_m, 0.20) - w_{\text{clr}}^-\, \max(-\text{clr}_m, 0) - w_{\text{cont}}\, \text{cont}(m)$$
3. **极薄解析安全护栏**：
   - 所选模态 `clr_m < 0.0`：对未锁定的 `u_1` 与 `u_2` 做解析投影梯度推离（`esdf_push_iters = 4`，基于 `5 cm` 余量的 `DualESDF` 足/躯/摆动弧梯度 + 近场动态柱排斥，单步 `<= 0.06 m`，每步回夹运动学与空中摆速合法域），若仍 `< 0` 执行 `O(1)` 局部前/侧向鞍点逃逸试探；
   - 极端跌倒保险丝：仅当全 3 模态 `p_feasible < min(0.35, p_feasible_floor)` 时，生成纯 NumPy **2 步** LIPM 捕获链（捕获步 + `(0, w)` 站立步；连续 2 次起按 `0.75` 衰减 `cap_xi_m`，连续 3 次置 `steps[1].is_stop = True`），并同样经过 `_guard` 避障投影，防止连续捕获步踩入柱边。
4. **纯神经终态末两步与无距离阈值的纯落脚点门控（彻底废除 `closing_snap` 与 `terminal_dist_tol_m`）**：
   - **禁止任何解析并脚覆写**：删除 `_capture(..., closing=True)` 收步路径（`_TIERS` 字典仅保留 `"closing_snap": 0` 兼容评测 JSON 字段）；包含倒数第二步和最后一步并脚在内的全部收官落脚点 **100% 由 `EgoFootstepSamplerNet` 直接输出**。
   - **门控常量**：单脚落位位置容差 `foot_stop_tol_m = 0.06 m`（`6 cm`），单脚落位朝向容差 `foot_stop_yaw_tol_rad = radians(6.0)`（`6°`）。
   - **① 双脚到位 `MODE_DS_STOP` 验收门控**：
     当 `self._path_is_terminal` 为真且路径游标已进入末段前瞻窗（`s_end - cursor <= 3.0 m`，仅用于闭合环路起终点消歧，非距离阈值），在 `mode == MODE_DS_STOP` 或触地初拍（`phi <= 0.08`）直接检验**左右实测足底 `(p_L, ψ_L)` 与 `(p_R, ψ_R)` 是否同时落入各自目标落脚点 `(p_L*, p_R*, ψ*)`**：
     $$\|p_L - p_L^*\|_{xy} \le 0.06\text{ m},\quad \|p_R - p_R^*\|_{xy} \le 0.06\text{ m},\quad |\operatorname{wrap}(\psi_L - \psi^*)| \le 6^\circ,\quad |\operatorname{wrap}(\psi_R - \psi^*)| \le 6^\circ$$
     且满足双足紧凑稳态（`settled`：非 `landed_stop` 时还要求 `|dx| <= G1_DS_MAX_STAGGER_X + 0.06` 且 `0.13 <= -dy <= 0.38`，并满足 `||v_com|| <= 0.36 m/s`）。满足即置 `_in_ds_stop = True`、`_stop_committed = True`，输出规范 `MODE_DS_STOP`。
   - **② 神经网络输出步序上的 `is_stop` 落脚点门控**：
     设当前支撑脚为 `s`、摆动脚为 `w = 1 - s`，选定神经模态（经运动学裁剪与必要安全护栏后）的前两步世界/里程计系落点为 `(p_1, ψ_1)` 与 `(p_2, ψ_2)`：
     - **第一步收步门控（`u_1.is_stop`）**：当且仅当处于终停末段前瞻窗（`local_ref_path[-1, 4] > 0.5`）、**当前支撑脚 `s` 已在 `(p_s*, ψ*)` 容差（`0.06 m / 6°`）内**、且**神经网络输出的 `(p_1, ψ_1)` 也落在摆动脚目标 `(p_w*, ψ*)` 容差（`0.06 m / 6°`）内**时，置 `u_1.is_stop = True`、`u_1.ds_duration = ds_dwell_stop_s (0.40 s)` 并置 `_stop_committed = True`；**凡未同时满足上述双脚上靶条件，一律强制置 `u_1.is_stop = False`、`u_1.ds_duration = 0.05 s`**（彻底阻止机器人在离目标脚位还差一个步宽或未转到位时提前触发 `0.40 s` 停步驻留）。
     - **第二步前瞻收步门控（`u_2.is_stop`，决定 `17-D g_step[16] = stop_flag_2`）**：当 `u_1.is_stop` 为真，或神经网络输出的两步 `(p_1, ψ_1)` 与 `(p_2, ψ_2)` 同时分别落在 `(p_w*, ψ*)` 与 `(p_s*, ψ*)` 容差（`0.06 m / 6°`）内时置 `u_2.is_stop = True`，否则置 `False`。
   - **③ 换脚刚体对齐状态保持**：`set_path(..., reset_state=False)` 更新路径与 `(p_L*, p_R*, ψ*)` 时，以当前实测双脚（或已锁定收步目标脚）相对新 `(p_L*, p_R*, ψ*)` 的对齐状态判定是否保留 `_stop_committed` / `_in_ds_stop`，严禁因旧 `_last_pose` 与新对齐坐标的微差误清已锁定的收步态。

---

## 5. 统一无分支、落脚点对齐训练管线

### 5.1 兼顾密林脱困与高频终态上靶的场景生成器（`src/supermimic/envs/ego_clutter_generator.py`）

保持单一纯圆柱场景生成器 `sample_unified_se2_scenario(seed, density)`（`N_CYLINDERS = 40`；模块默认 `low_frac=0.30, dyn_frac=0.16, corridor_dyn_prob=0.35, path_low_pillar_prob=0.0`，`ego_imitation.py` 覆写为 `0.38/0.26/0.50/0.30`，`train_ego_footstep_teacher.sh` RL 默认 `0.38/0.22/0.25->0.60/0.0->0.40`；随机动柱速 `[0.15, 0.65] m/s`、走廊动柱速 `[0.20, 0.58] m/s`，预计算 `0.20 m` 栅格 2D 避障测地场 $\Phi_{\text{geo}}(x, y)$）：

- **意图路径长度与全角度终态分布优化**：在保持单一连续生成器的前提下，合理分配短中程精确上靶场景（`0.0–3.5 m`：原地大角转向、侧移倒脚、倒退、短距绕柱进站）与中长程绕障场景（`3.5–10.5 m`：弧线、S 弯、折角、正面多柱凹兜/鞍点集群 + 末段 `1.0–1.5 m` 平滑过渡到全范围随机 `goal_yaw ∈ [-π, π)`），提高 `is_terminal = True` 占比（`>= 80%`），确保在 **`32` 步**预算内绝大部分终停场景都有充足步数完整走完“绕障 → 多步大角转身/侧向倒脚 → 纯神经末两步精准踩上 `(p_L*, p_R*, ψ*)`”。

### 5.2 Stage 1 无污染示范采集 & 链式终态落脚点 BC（`src/supermimic/training/ego_imitation.py`）

1. **`collect` 示范洁净度与落脚点对齐**：
   - 初态双脚严格按标称脚距 `G1_NOMINAL_STANCE_WIDTH = 0.24 m`（`±0.12 m`）对称放置；游标投影统一使用双脚中点 `(0.5 * (feet[0, :2] + feet[1, :2]), mid_yaw)` 与 `search_ahead_m = 1.80 m`；
   - **彻底剔除伪停步脏标签**：若离线引导规划器在未到位前触发 `plan.used_capture_stop == True`，或序列结束于 `is_stop = True` 但末端双脚偏离对应 `(p_L*, p_R*, ψ*)` 超过 `0.03 m / 3°`，直接丢弃并重采该次尝试，**严禁将半路应急捕获步作为 `is_stop = 1` 真值写入数据集**；
   - **`stop_req` 锚点严格合一**：步中/步初注入主动停步事件时，`plan_at` 与 `record` 必须共享**完全同一条** `stop_path = terminal_pose_path(p_mid_xy, mid_yaw)`；
   - **完整终态收敛采样**：对 `is_terminal = True` 的场景，默认跑满 `max_steps`（`32` 步）直至引导规划器精确踩上 `(p_L*, p_R*, ψ*)` 收敛停步，消除半路随机截断导致的终态样本饥饿。
2. **`bc` 校准 WTA + 链式终态双脚全局对齐损失**：
   - 在保留原有 6 步局部相对 `[dx_k, dy_k, dpsi_k, T_k, stop_k]` WTA 损失、`dyaw` 累积损失、`blind_occ` 重建与 `prev_plan_shifted` dropout 的基础上，对最优模态解码出的 6 步相对位移在 `F_stance_td` 下做可微 SE(2) 链式展开 `(p_pred_0..5, ψ_pred_0..5)`，与真值链式展开 `(p_gt_0..5, ψ_gt_0..5)` 计算全局足底位置/朝向 Smooth-L1 损失，并对 `stop_k = 1` 对应的终态落地双脚赋予额外权重（直接压制 6 步串联后的末端 `(p_L*, p_R*, ψ*)` 漂移）。

### 5.3 Stage 2 全 GPU 零同步落脚点同构 Recurrent PPO（`ego_physical_rollout.py`, `ego_ppo.py`）

1. **训练-部署 100% 物理与门控同构**：
   - **纯神经末两步（零解析 `close` 注入）**：彻底删除 `ego_physical_rollout.py` 中 `close = switched_mask & terminal` 的解析并脚覆写；RL rollout 中执行的每一步（含最后两步）100% 来自 `EgoFootstepSamplerNet` 输出；
   - **同构落脚点 `is_stop` 与 `MODE_DS_STOP` 门控**：预计算每个环境的终态目标脚位 `(p_L*, p_R*, ψ*)`；`queue_stop[:, 0]`（触地进 `MODE_DS_STOP`）与 `queue_stop[:, 1]`（写入 `g_step[16]`）严格采用与 `EgoPathFootstepPlanner` 相同的 `(0.06 m, 6°)` 双脚目标槽位门控；`goal_reached` 判据同步锁定为 `is_terminal & (mode == MODE_DS_STOP)` 且实测左右足底同时满足 `||p_L - p_L*|| <= 0.06 m`、`||p_R - p_R*|| <= 0.06 m`、`|ψ_{L,R} - ψ*| <= 6°`；
   - **补齐决策期 `5 cm` 全高度 + 摆动足弦净空惩罚（修复低矮柱扫腿漏项）**：`_plan_dual_envelope_penalty_torch` 同时评估 `u_1..u_6` 的落脚点 `p_foot`、躯干中点 `p_body` 以及**摆动足 `0.50 / 0.75` 分位弦点**（`k=0` 从实时摆动脚 `p_swing` 插值，`k>=1` 从 `q_{k-1}` 插值），对精确动态柱与 `DualESDF` 统一采用 **`0.05 m` 安全余量**（与部署 `_envelope` 100% 对齐）；
   - **补齐步中改脚空中摆速收缩盒**：当 `mid_step_trigger` 触发时（ESDF 触发 `0 < phi <= 0.60`，CPA 触发 `phi < 0.55` soft / `0.62` hard，RL 侧无部署 `_guard()` 的 `0.05` 下界），对解码后的 `u_1` 额外施加从实时摆动脚 `p_swing` 出发的 `v_swing_max * dt_rem` 与 `G1_RETARGET_PERT_CAP = 0.14 m` 收缩裁剪（再回夹支撑脚可达域），消除训练期空中瞬移改靶。
   - *(实现备注)*：`ego_physical_rollout.py:1189`（`_plan_dual_envelope_penalty_torch`）当前仍硬编码动态阈值 `0.08**2`，其余模块已统一为 `0.10 m/s`。
2. **以落脚点为主目标的无悬停 RL 奖励**：
   - **巡航测地势场 → 近终点双脚足底势能平滑衔接**：
     设双脚足底到终态目标脚位的精确势能为
     $$\Psi_{\text{feet}}(p_L, \psi_L, p_R, \psi_R) = \frac{1}{2}\Big(\|p_L - p_L^*\|_{xy} + \|p_R - p_R^*\|_{xy}\Big) + 0.25\,\Big(|\operatorname{wrap}(\psi_L - \psi^*)| + |\operatorname{wrap}(\psi_R - \psi^*)|\Big)$$
     当距终点 `> 1.5 m` 时采用宏观 2D 避障测地势能 $\Phi_{\text{geo}}$ 引导绕障；进入 `<= 1.5 m` 终端区后平滑过渡到 $\Psi_{\text{feet}}$，每拍推进奖默认启用 HWM 势能进度（`use_hwm_progress = True`，记 `best_potential - next_potential` 并带近目标回退惩罚），`speed_cap_mps` 在函数签名默认 `0.75`、在 `train_ego_footstep_teacher.{py,sh}` 默认 **`0.58`**。**彻底删除按拍白给正分的骨盆驻留奖 `r_goal_approach`**——在错位位置原地踏步时 $\Delta\Psi_{\text{feet}} \le 0$，不仅零推进分还会持续吃 `r_hesitation` 停滞罚分，只有迈出倒脚/转向步让足底更贴近 `(p_L*, p_R*, ψ*)` 才能拿正奖；
   - **决策期规划步序终态上靶奖（`r_terminal_plan`）**：
     当 `is_terminal` 且终点进入 `local_ref_path`（`local_ref_path[:, -1, 4] > 0.5`）时，在规划出的 6 步序列（含 `k=0` 与当前支撑脚构成的相邻双脚对 `(q_{k-1}, q_k)`）中按单调 HWM `best_scores` 增量评估与对应左右终态脚位 `(p_L*, p_R*, ψ*)` 的双脚配对误差（`0.5 * xy + 0.25 * yaw`）：
     - 给予平滑且峰值尖锐的上靶成形奖（以 $\exp(-6.0\, e_{\text{pair}})$ 为基线并向前步加权），直接向网络连续均值头提供毫米/厘米级上靶梯度；
     - 对网络原始采样动作 `act_stops[:, k]` 施加对齐监督：未落入 `(0.06 m, 6°)` 却输出 `> 0.5` 给予早产轻罚（`0.05`），精准落入且输出 `> 0.5` 给予确认奖励（`0.20`）；
   - **双脚精确落位终态大奖（`r_goal_bonus`）**：
     仅在双脚实测均落入 `(p_L*, p_R*, ψ*)`（`<= 0.06 m / 6°`）并锁入 `MODE_DS_STOP` 时一次性发放，奖励含精确残差项与早到剩余步折算（`collect_physics_gpu` 传入 `remaining_steps` 时叠加 `+ 4.0 * exp(-35.0 * worst) + step_credit * remaining_steps`）：
     $$r_{\text{goal\_bonus}} = \Big(3.0 + 3.0 \cdot \max\!\big(0,\; 1 - e_{\max} / 0.06\big) + 4.0\,e^{-35\,e_{\max}} + c_{\text{step}}\,N_{\text{rem}}\Big) \cdot \mathbb{I}[\text{goal\_reached}]$$
   - 保留 `r_clr_phys`（`.sh` 默认 `body=2.0, leg=3.5, thresh=0.12 m`）、`r_contact`、`r_fall`（`4.5`）、`w_hesitation`（`0.80`）、`w_stall_window`（`0.50`）、`w_near_obs_stride`（`0.80`）、`w_crossover_margin`（`1.5`）、`plan_foot_buffer_m=0.04`、`plan_front_emphasis=True`、`plan_rate_normalize=True`、`r_yaw_osc`、`r_track`、`r_landability`、`r_kinematic_overshoot` 与 `KL-to-BC`（`ego_ppo.py` 默认 `kl_bc_target = 0.45, w_kl_bc = 0.015`，`train_ego_footstep_teacher.{py,sh}` 覆盖默认 `kl_bc_target = 0.40`，另支持 `terminal_kl_boost = 6.0, terminal_kl_radius_m = 0.75`）。

---

## 6. 实施阶段与交付物（`R0–R3`）

| 阶段 | 状态与核心任务 | 涉及文件 | 验收标准 |
|---|---|---|---|
| **Phase R0–R2-A**<br>*极简单轨底座与无分支管线* | 已完成初版单轨 `EgoPathFootstepPlanner`（`744` 行）、Phase R1 加速感知与单一测地场训练底座，已跑通首轮双卡 450 updates 验证并暴露终态错位悬停与 `1 cm` 擦碰根因 | `src/supermimic/planner/*`<br>`src/supermimic/envs/*`<br>`src/supermimic/training/*` | 单核 `main_plan_ms = 2.68 ms < 2.8 ms`、`HOLD_STEP = 0.027 ms < 0.05 ms`、`ruff` 0 错误 |
| **Phase R3-A**<br>*全链路落脚点对齐与 `5 cm` 净空代码落地* | ① `ego_esdf.py` & `ego_path_planner.py`：`DualESDF` 与静态/动态安全余量统一升至 `0.05 m`；删除 `_capture(..., closing=True)` 与 `terminal_dist_tol_m`，落地纯神经末两步 + `(p_L*, p_R*, ψ*)` 落脚点门控 + 选模 `yaw` 连续性 + `set_path(..., s_cursor=None)` 状态保持；<br>② `sim2sim.py`：换脚刚体对齐 `odom` 时不覆写规划器内部游标；<br>③ `ego_clutter_generator.py` & `ego_imitation.py`：提升 32 步内终态到达占比，剔除 `used_capture_stop` 脏停步标签，统一 `stop_req` 锚点与 `0.24 m` 初态脚距，新增 BC 链式终态双脚全局损失；<br>④ `ego_physical_rollout.py`：删除解析 `close`，对齐纯神经末两步与双脚落位门控，补齐 `_plan_dual_envelope_penalty_torch` 摆动足弦 + `0.05 m` 余量，补齐步中改脚空中摆速收缩盒，切换 $\Delta\Psi_{\text{feet}}$ + `r_terminal_plan` + `r_goal_bonus` | `src/supermimic/planner/ego_esdf.py`<br>`src/supermimic/planner/ego_path_planner.py`<br>`src/supermimic/planner/path_utils.py`<br>`src/supermimic/envs/ego_clutter_generator.py`<br>`src/supermimic/training/ego_imitation.py`<br>`src/supermimic/training/ego_physical_rollout.py`<br>`scripts/train/train_ego_footstep_teacher.{py,sh}`<br>`scripts/deploy/sim2sim.py`<br>`tests/test_ego_path_planner.py`<br>`tests/test_ego_teacher_phase2.py`<br>`tests/test_ego_teacher_gpu.py` | ① `ego_path_planner.py <= 750` 行、零解析 `closing_snap` 改脚、零重依赖；<br>② Stage 1 采集中 `stop` 样本对 `(p_L*, p_R*, ψ*)` 误差 `< 3 cm / 3°` 达 100%；<br>③ CUDA `set_sync_debug_mode("error")` 零同步通过；<br>④ 更新并全量跑通 CPU/GPU 单测 + `ruff check` 0 错误 |
| **Phase R3-B**<br>*正式重采/重训与 §7 门禁验收* | 双卡 RTX 4090 重新运行洁净 Stage 1 `collect` → `bc` → Stage 2 `rl`（`RL_STEPS=32`），导出 `teacher_best.npz`，在 `ego_random_forest`（`SEED=0,1` × 8 回合）验收终态双脚落点精度与零碰撞门禁 | `logs/ego_teacher_v3_footstep_aligned/` | 通过 **§7 量化退出门禁** |

---

## 7. 单一纯圆柱随机森林 `sim2sim.py` 验证基准（`D7`）

训练脚本 `scripts/train/train_ego_footstep_teacher.sh` 保持 3 阶段（`collect` → `bc` → `rl` + 导出），评测入口为 `scripts/deploy/eval_ego_footstep.sh`（默认 `EGO_PLANNER=thin`、`TRIALS=8`、`WORKERS=8`）：

- **单一长程随机圆柱森林 `ego_random_forest`（`180 s` 超时上限，单阶段端到端）**：
  - **场地与单段 SE(2) 路径**：`30 × 30 m` 森林（`x ∈ [-2, 28] m, y ∈ [-15, 15] m`），起点 `(0, 0)`、终点 `(26, 0)`，按 `(seed, trial)` 随机采样终点朝向 `goal_yaw ∈ [-π, π)`（对应唯一终态双脚目标 `(p_L*, p_R*, goal_yaw)`）。全程仅提供一条起点到终点的直连 `SE2Path`（末段 `1.2 m` 平滑过渡到 `goal_yaw`、`is_terminal = True`）；换脚时以全局定位位姿刚体对齐到里程计系 `odom`（不外部覆写规划器内部游标）。
  - **高密度随机静态 + 动态圆柱**：`180` 根静态柱（最小净距 `>= 0.85 m`，起终点留安全区）+ `30` 根动态柱（速度 `[0.20, 0.55] m/s`）；半径 `r ∈ [0.08, 0.30] m`，高度 `30%` 低矮柱 `[0.12, 0.20] m` + `70%` 中高柱 `[0.30, 1.80] m`。
- **RealG1 + 模拟干扰（`--footstep-ego-suite` 默认开启）**：
  - Unitree G1 29-DoF MJCF + `waist-coupling` + `uniform_8mm` 粗糙地面 + 头部双传感器退化 `ego-sensor-dr` + 全回合摩擦/延迟/增益/附加质量 DR；脚背 IMU 默认关闭（`DORSAL_IMU=0`）。
- **量化退出门禁**：`180 s` 内纯靠神经网络落脚点收敛至终点 `(p_L*, p_R*, goal_yaw)` 并稳态锁入 `MODE_DS_STOP`（双脚落位误差 `<= 0.06 m / 6°`，自然远优于外部 `<= 0.50 m / <= 15°` 基准门限），全程无出界、`0` 跌倒、`0` 安全中止、`0` 交叉腿、`0` 物理接触碰撞；单核主规划延迟 `< 2.8 ms`、`HOLD_STEP < 0.05 ms`；全量单测 `100% PASSED` & `ruff check` `0` 错误。

---

## 8. 关键工程防坑清单

1. **权重 Schema 与旧版拦截**：当前主线为 `EGO_WEIGHT_SCHEMA = 5`（`12-ch` BEV），ONNX 元数据写入 `"contract": "local_ref_path_12x5"`、`"obs_dim"`、`"horizon": "6"`、`"schema": "5"`；`load_npz` 遇 `version != 5` 立即报错（PyTorch `load_state_dict_warmstart` 支持从 `schema=2/3/4/5` 手术热启动）。
2. **500 Hz 降采样与滑移系隔离**：`StanceStateEstimator` 环缓冲按 `>= 0.02 s` 降采样写入；有图全局模式换脚刚体对齐到 `odom` 时严禁传入骨盆投影游标覆写规划器内部 `_path_s_cursor`，也严禁用旧 `_last_pose` 误清已锁定的 `_stop_committed`。
3. **严禁解析收步回流与早产 `is_stop`**：部署端与 RL 训练端严禁使用 `_capture(..., closing=True)` 或解析并脚替换最后两步落脚点；凡当前支撑脚未在 `p_s*` 内或网络输出 `u_1` 未落在 `p_w*` 内，必须强制屏蔽 `u_1.is_stop = False`，绝不允许半路进入 `0.40 s` 停步驻留或提前切入 `MODE_DS_STOP`。
4. **Stage 1 严禁混入 `used_capture_stop` 伪停步**：离线示范采集中触发应急捕获步的序列必须丢弃重采，确保数据集中所有 `is_stop = 1` 的末端双脚 100% 精确对齐 `(p_L*, p_R*, ψ*)`。
5. **`PathHeatmapSplat` 严禁预裁剪**：栅格外航点由连续线段解析距离自然衰减，外接包围盒切片加速必须保证扩边 `>= 5σ`（误差 `< 1e-5`）。
6. **`5 cm` 全高度 + 摆动足弦净空训练-部署严格一致**：部署期 `DualESDF(margin=0.05)` / `_envelope` 与训练期 `_plan_dual_envelope_penalty_torch` 必须同步覆盖高柱躯干（`0.32 + 0.05 m`）、低矮柱落脚点（`0.10 + 0.05 m`）与摆动足弧 `0.50/0.75` 分位弦点（`0.08 + 0.05 m`）。
7. **步中改脚空中摆速盒同构与 GPU 零同步**：`0 < phi < 0.65` 步中动态重规划在 RL 与部署端均须施加相对实时 `p_swing` 的 `v_swing_max` / `0.14 m` 收缩盒；`collect_physics_gpu` 热循环严禁 `.item()` / `.cpu()`。

---

## 9. 历史对照基线（已由 §10 取代：`P1-Opt1` + `v5_p2b_r2 u60`，`EGO_WEIGHT_SCHEMA = 3`）

> **历史归档说明**：本节已被第 10 节（`EGO_WEIGHT_SCHEMA = 5`、`12-ch`）取代。其中记录的 `P1-Opt1` 旧标志（`scan_bridge_1cell_gaps`、`vel_frontier_gate`、`vacated_blind_cone_guard`、`blind_coast_enable`、`enable_dynamic_evade` / `_evade_dynamic`、`RL_P1_DYN_TRIGGER`）已在 `schema=5` 重构中移除，下方复现命令仅作历史记录保留，不可直接用于当前代码。

在 v3.1 基础上，主线已演进至 **6 通道速度感知 BEV 栅格**（`[occ_low, occ_body, esdf_norm, vis_conf, vx_norm, vy_norm]`、`EGO_WEIGHT_SCHEMA = 3`）并完成 **P0–P2-B 闭环加固**。当前 `footstep-main` 唯一锁定的主部署组合为：

- **底层策略与冻结头**：`deploy_artifacts/footstep_walk_gen2_stable_60k` + `logs/landability_gen2_stable_nopw/landability_np.npz`
- **规划器权重（锁定默认）**：`logs/ego_teacher_v5_p2b_r2/teacher.npz`（`u60`，`EGO_WEIGHT_SCHEMA = 3`，`sha256: 7e7cb74526a40a6407fd4a8caa5bea77fab39952ecd4a7dc6501563a48e79602`；`scripts/deploy/eval_ego_footstep.sh` 默认加载）
- **感知与规划器锁定默认（`P1-Opt1`）**：
  - `LocalEgoGridCfg`（`src/supermimic/planner/ego_grid.py`）：`scan_bridge_1cell_gaps = True`（仅低矮层且不桥接/邻接高柱格 `lowbr`）、`vel_frontier_gate = True`（前沿扩张 + 近场 `< 0.55 m` 缩水防静止柱误升格 `stat_fp`）、`vacated_blind_cone_guard = True`（屏蔽落入倒置 Mid-360 `-52°` 与 D435i 未观测盲锥的 `vacated` 静态擦除）、`blind_coast_enable = False`（P2-A 短时盲锥外推保持 opt-in 关闭）；
  - `EgoPathPlannerCfg`（`src/supermimic/planner/ego_path_planner.py`，`<= 1000` 行）：`dyn_intrusion` 双层分级重规划（常规轻侵入 `phi < 0.55, max = 1, hyst = 0.05 m`；深度穿透 `gap < -0.05 m` 或剧烈恶化 `drop > 0.10 m` 逃生口 `phi < 0.62, max = 2`）、`enable_dynamic_evade = False`（保留收敛版 `_evade_dynamic` 作为可配置项，默认关闭）。

### 9.1 `ego_random_forest` 1 kHz Sim2Sim 实测对照（32 局 `S0–S3` & 48 局 `S0–S5`）

| 组合 | 评测范围 | 存活 / 收敛 | `zcol` (0 碰) | `comp` (严苛全绿) | `ev` | `fr` (`med_fr`) | `peak_imp >100 (>200)` | `eff` / `hes` | `blk` / `di` | 典型耗时 `main / grid / hold` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `u450 Base`（无 P1） | `S0–S3` (32) | 25/32 (78.1%) / 24 | 13 | 12 | 70 | 11982 (31.5) | 2 (0) | 0.629 / 9.2% | 31.0% / 9.8% | 4.22 / 0.81 ms / 47.6 µs |
| `u450 P1-Opt1` | `S0–S3` (32) | 27/32 (84.4%) / 27 | 11 | 9 | 94 | 16703 (270.0) | 10 (1) | 0.638 / 8.8% | 26.9% / 7.7% | 3.43 / 0.73 ms / 31.5 µs\* |
| `u334 P1-Opt1` | `S0–S3` (32) | 28/32 (87.5%) / 28 | 13 | 8 | 97 | 24954 (155.5) | 8 (4) | 0.552 / 11.8% | 25.3% / 7.2% | 3.60 / 0.78 ms / 34.2 µs\* |
| **`v5_p2b_r2 u60`（锁定）** | **`S0–S3` (32)** | **30/32 (93.8%) / 30** | **13** | 6 | **87** | **14450 (14.5)** | **5 (2)** | 0.605 / **8.1%** | **23.7%** / 7.6% | **3.57 / 0.78 ms / 34.6 µs** |
| `u450 P1-Opt1` | `S0–S5` (48) | 41/48 (85.4%) / 40 | 15 | 12 | 126 | 24483 (297.0) | 13 (3) | 0.644 / 9.0% | 27.7% / 8.2% | — |
| `u334 P1-Opt1` | `S0–S5` (48) | 42/48 (87.5%) / 42 | 16 | 11 | 135 | 32071 (215.5) | 10 (4) | 0.553 / 11.7% | 25.1% / 7.0% | — |
| **`v5_p2b_r2 u60`（锁定）** | **`S0–S5` (48)** | **43/48 (89.6%) / 43** | **21** | 8 | **121** | **22398 (14.5)** | **10 (3)** | 0.611 / **7.9%** | **22.9%** / 7.3% | **3.60 / 0.79 ms / 34.6 µs** |

\*注：基线行耗时取无竞争负载下的 `S4–S5` 均值；`v5_p2b_r2 u60` 与基线网络结构完全一致。

### 9.2 关键训练工程经验与复现命令

- **反大跨步 Reward Hacking**：在 P2-B RL 微调中提高每决策步规划净空罚分 `w_clearance` 时，必须同步开启 `RL_PLAN_RATE_NORMALIZE=1`（按步时与步距对规划罚分做速率归一化）、适度限制推进速率上限 `RL_PROGRESS_SPEED_CAP_MPS=0.58` 并施加近障跨步惩罚 `RL_W_NEAR_OBS_STRIDE=0.80`，否则 PPO 会通过拉大步幅、减少决策次数来规避每步罚分并引发高滑移硬撞。
- **`v5_p2b_r2` 双卡 DDP 复现入口**（`60 updates / 31.86M env steps / ~57 min`）：
  ```bash
  SKIP_COLLECT=1 SKIP_BC=1 OUT_DIR=logs/ego_teacher_v5_p2b_r2 \
    FINETUNE_FROM=logs/ego_teacher_v4_vel6ch/stage2_best.pt \
    NUM_GPUS=2 RL_BATCH=512 RL_UPDATES=60 SEED=202 RL_ACTOR_WARMUP_UPDATES=5 \
    RL_LR=1e-5 RL_LR_CRITIC=1e-4 RL_W_KL_BC=0.03 RL_KL_BC_TARGET=0.15 \
    RL_W_CLEARANCE=1.65 RL_W_CONTACT=1.0 RL_W_FALL=5.0 \
    RL_W_CLR_PHYS_BODY=2.0 RL_W_CLR_PHYS_LEG=3.5 RL_CLR_PHYS_LEG_THRESH_M=0.12 \
    RL_PLAN_FOOT_BUFFER_M=0.04 RL_PLAN_FRONT_EMPHASIS=1 RL_PLAN_RATE_NORMALIZE=1 \
    RL_PROGRESS_SPEED_CAP_MPS=0.58 RL_W_NEAR_OBS_STRIDE=0.80 RL_P1_DYN_TRIGGER=1 \
    RL_LOW_FRAC=0.40 RL_DYN_FRAC=0.24 RL_CORRIDOR_DYN_PROB=0.65 RL_PATH_LOW_PILLAR_PROB=0.45 \
    RL_DENSITY_START_MIN=0.15 RL_DENSITY_START_MAX=0.42 RL_CURRICULUM_RAMP_FRAC=0.0 \
    bash scripts/train/train_ego_footstep_teacher.sh
  ```
- **后续迭代观察点**：当前锁定组合已将 `zcol` 推高至 `21/48 (43.8%)`、`med_fr` 压降至 `14.5`，残余 `comp` 差距（`8/48`）主要来自激进侧绕时的 `crossover_violation`（脚距瞬时略低于 `0.15 m` 软阈值），可在后续微调中针对性收紧防交叉步惩罚进一步改善。

---

## 10. 当前主线锁定基线：路线 2（`12-ch` 纯物理多帧 BEV + 2-ch 确认动态速度场 + Option B CPA，`EGO_WEIGHT_SCHEMA = 5`）

> 本节取代第 9 节成为当前 `footstep-main` 默认部署主线（第 9 节 `v5_p2b_r2` 保留作历史对照锚点）。

### 10.1 架构与锁定默认

- **感知契约（`EGO_WEIGHT_SCHEMA = 5`, `EGO_GRID_CHANNELS = 12`, `EGO_VEL_NORM_MPS = 1.20`）**：
  - `ch[0..9]`：纯物理多帧 BEV 标量层（`occ_low, occ_body, esdf_norm, vis_conf, scan_{low,body}_{t0,t1,t2}`），`DualESDF` 严格纯物理（零动态挖洞、`margin = 0.05 m`）；
  - `ch[10..11]`：`vx_norm, vy_norm = clip(v_td / 1.20, -1, 1)`，由外置 10 Hz `ExternalDynamicCPATracker` + `CPAGridPerceptionProvider`（[ego_cpa_guard.py](file:///home/genghaoyang/devel/SuperMimic-Repro-Sim2Real/src/supermimic/planner/ego_cpa_guard.py)）仅对 confirmed 动柱在 `vis_conf > 0` 格外部注入；训练端在 `ego_imitation.py` 与 `ego_physical_rollout.py` 使用 `rasterize_dynamic_vel_channels_torch` 同构生成——其中 `ego_imitation.py` 未传入噪声/丢管率（默认 `0.0 / 0.0`），`ego_physical_rollout.py` 与 `train_ego_footstep_teacher.{py,sh}` 默认 `vel_noise_std = 0.05`、**`vel_drop_prob = 0.18`**（仅 `v7` 实验显式覆写为 `0.22`）；
  - `convs.0` 输入为 `13` 通道：`[local_grid (0..11), path_heat (12)]`，`EgoFootstepSamplerNet`（`obs_dim = 40`）部署参数 `297,822`（`~297.8k`），总参数 `363,870`（含训练专属 `blind_occ` `66,048`），`load_state_dict_warmstart` 支持从 `schema=2/3/4/5` 手术扩展并将旧 `path_heat` 正确移位至通道 `12`。
- **规划器与权重默认**：
  - `EgoPathPlannerCfg`（[ego_path_planner.py](file:///home/genghaoyang/devel/SuperMimic-Repro-Sim2Real/src/supermimic/planner/ego_path_planner.py)，`778` 行）：`enable_cpa_guard = True`、`dyn_intrusion_soft_hard_gate = True`、`enable_occ_flow = False`（可选多帧占据时序前瞻模块 [ego_occ_flow.py](file:///home/genghaoyang/devel/SuperMimic-Repro-Sim2Real/src/supermimic/planner/ego_occ_flow.py)）；
  - 环境变量覆盖：`sim2sim.py` 同时支持 `SM_EGO_PLANNER_CFG_JSON` 与 `SM_EGO_GRID_CFG_JSON`；
  - `scripts/deploy/eval_ego_footstep.sh` 默认加载 **`logs/ego_teacher_v7_vel12_p2_antihes/teacher.npz`**（`sha256: 5ada4a601b993b809bfa27f8ba14e510ecfb24cbe7674be4234552478f7923a4`，`ir_version=8`，`onnx_max_abs_error=5.72e-6`，`numpy_max_abs_error=4.77e-6`）；
  - **训练脚本默认提醒**：`scripts/train/train_ego_footstep_teacher.sh` 当前仍默认 `OUT_DIR=logs/ego_teacher_v6_multiframe`、`RL_CPA_MIDSTEP_TRIGGER=0`、`RL_VEL_DROP_PROB=0.18`、`RL_W_CROSSOVER_MARGIN=1.5`，复现 `v7` 时须按下方命令显式覆写。

### 10.2 `ego_random_forest` 48 局 `S0–S5` 实测对照（`180 s`, `DORSAL_IMU=0`, `enable_cpa_guard=True`）

| 配置 | `surv` | `conv` | `zcol` | `ecomp` | `hit6`（双脚≤6cm/6°） | `esc` | `ev` | `i100(i200)` | `eff` | `hes` | `prog` | `xov(v)` | `cs/tot` | `pyaw` | `mid_xy/yaw` | `foot_max xy(max)/yaw(max)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `v5_p2b_r2` (6-ch 主线旧锚点) | 43/48 | 43/43 | 21 | 8 | — | 0 | 121 | 10(3) | **0.611** | **7.9%** | 95.7% | 64(29) | 193/8412 | **10.5°** | **0.024m**/1.77° | — |
| `v7s_last_shT` (12-ch 从头 400u) | **45/48** | 39/45 | **28** | **22** | 39/48 | 0 | 84 | 8(4) | 0.522 | 18.8% | 92.9% | **36(17)** | 174/10295 | 19.5° | 0.028m/1.67° | **0.033(0.058)**/1.99°(5.19°) |
| **`v7p2_last_shT`（新默认）** | **45/48** | **44/45** | **26** | **19** | **44/48 (收敛局 44/44)** | **0** | **78** | **7(4)** | **0.605** | **10.7%** | **95.8%** | 44(19) | **142/8428** | 19.3° | 0.028m/**1.20°** | 0.034(0.060)/**1.51°(4.08°)** |

- **无争用单进程 `s0_t0` 耗时**：`main_plan_ms = 2.93 ms (med 2.82 ms, p95 3.62 ms)`、`sampler_ms = 0.79 ms`、`landability_ms = 0.14 ms`、`ego_grid_ms = 0.55 ms`、`hold_step_ms = 0.08 ms (med 0.02 ms)`。
- **晋升门控**：5 项必过全部通过（`surv=45/48>=44`, `conv=44/45>=42`, `hes=10.7%<=12.0%`, `zcol=26/48>=22`, `esc=0`）；副指标 `eff=0.605>=0.57`, `imp>200=4<=5`, `t_main=2.93ms<=3.6ms` 通过，`xov=44`（软线 `<=40`，仍较 `v5` 的 `64` 降 `-31%`）与 `pyaw=19.3°`（软线 `<=13°`，但终点 `mid_yaw=1.20°` 优于 `v5` 的 `1.77°`）记录为后续优化观测项。
- **`v7_vel12_p2_antihes` 训练复现链**（与 `logs/ego_teacher_v7_vel12_p2_antihes/rl.json` 一致）：先由 `v7_vel12_scratch` 从头完成 3 阶段（`2000` 序列 `collect` → `stage1_best.pt@1950` → 400u 双卡 RL），再以 `FINETUNE_FROM=logs/ego_teacher_v7_vel12_scratch/stage2.pt` 执行 60u 去犹豫微调（`SEED=109, RL_ACTOR_WARMUP_UPDATES=5, RL_MIN_LR_RATIO=0.2, RL_SAVE_EVERY=10, RL_USE_HWM_PROGRESS=1, RL_W_HESITATION=0.80, RL_W_STALL_WINDOW=0.50, RL_W_CLR_PHYS_LEG=2.0, RL_W_CLR_PHYS_BODY=1.2, RL_W_CLEARANCE=1.40, RL_W_CROSSOVER_MARGIN=0.0, RL_LR=1.5e-5, RL_W_KL_BC=0.008, RL_KL_BC_TARGET=0.35, RL_CPA_MIDSTEP_TRIGGER=1, RL_VEL_DROP_PROB=0.22, RL_DYN_FRAC=0.26, RL_CORRIDOR_DYN_PROB_START=0.65, RL_CORRIDOR_DYN_PROB=0.65, RL_PATH_LOW_PILLAR_PROB_START=0.45, RL_PATH_LOW_PILLAR_PROB=0.45, RL_DENSITY_START_MIN=0.15, RL_DENSITY_START_MAX=0.42, RL_CURRICULUM_RAMP_FRAC=0.0`）。
- **新增支撑模块（未单列节）**：`src/supermimic/planner/ego_cpa_guard.py`（外置 10 Hz `ExternalDynamicCPATracker`、连续时间 `cpa_step0_and_plan_clearance_m`、软/硬门控与 `CPAGridPerceptionProvider`）与可选 `src/supermimic/planner/ego_occ_flow.py`（多帧占据时序前瞻，`enable_occ_flow = False`）。
- **Sim2Sim 到点精度指标**：[sim2sim.py](file:///home/genghaoyang/devel/SuperMimic-Repro-Sim2Real/scripts/deploy/sim2sim.py) 已新增 `terminal_foot_xy_max_m`、`terminal_foot_yaw_max_deg`、`goal_pair_hit_6cm_6deg` 及仅统计存活收敛局的 `goal_acc` / `OVERALL` 输出。
