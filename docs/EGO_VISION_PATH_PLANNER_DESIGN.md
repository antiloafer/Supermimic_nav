# 纯视觉 + 无速度参考轨迹规划器设计文档（Ego-Vision Path-Conditioned Footstep Planner v3.0 极简无分层统一版）

> 离散落脚点与机载局部规划器基线见 [FOOTSTEP_PLANNER.md](FOOTSTEP_PLANNER.md)。v1.1 采样器架构见 [FOOTSTEP_PLANNER_TRAINING_DESIGN.md](FOOTSTEP_PLANNER_TRAINING_DESIGN.md)。

> **文档状态**：**v3.0（极简无分层统一架构定稿版）**。本文档将 Ego-Vision Footstep Planner 彻底收敛为**单一无分层纯神经规划器（`EgoPathFootstepPlanner`）+ 单一统一训练/奖励/评测范式**：取消部署期老式 LIPM/QP/A* 外壳、取消训练期 `50/50` 精准/粗直连双分支、取消 `75/25` 前向/全向特判标志（`is_omni` / `is_stationary`）、取消评测期外部两阶段切换，以一套统一的 SE(2) 几何意图路径与自由空间避障测地势场同时覆盖高精度轨迹跟踪、全向机动与 BEV 尺度局部最优脱困，同时保持 `17-D g_step`、`FootstepWalkPolicy`、`EGO_WEIGHT_SCHEMA = 2` 及 v1.1 `FootstepSamplerNet (K=4)` 100% 向后兼容。

---

## 核心设计决策（`D1–D7`）

| 编号 | 决策项 | 锁定极简统一方案 | 解决的根因与收益 |
|---|---|---|---|
| **D1** | **极简无分层单轨规划器** | 部署主路径采用独立纯 NumPy `EgoPathFootstepPlanner`（目标 **`~500–700` 行**，合并冗余快慢双份 helper）：真 `O(1)` `HOLD_STEP` 前置短路 + 触地拍懒感知 + 单一评分选模 + 4 步解析 ESDF/动态排斥护栏 + 极低可行率 LIPM 捕获保险丝；**零 QP、零步态 A\*、零 `dcm_deadband`、零静态圆管**。`HybridFootstepPlanner` 仅冻结保留给 v1.1 `FootstepSamplerNet`、`path_suite` 与 `--ego-planner legacy` A/B 基线 | 消除 5,619 行点足 LIPM 外壳导致的步幅缩水（-39%）、尾延迟爆炸（P95 30 ms）与粗糙地形 `dcm_deadband` 误报（10× 跳变） |
| **D2** | **唯一几何张量与单一意图语义** | 外部契约锁定 `local_ref_path (12, 5) = [x, y, cos_psi, sin_psi, is_terminal]`（`F_stance_td` 下 `3.0 m` 广义弧长前瞻），网络维持 6 输入原顺序与 `EGO_WEIGHT_SCHEMA = 2`。`local_ref_path` 永远只有**一种语义**——上游期望 SE(2) 几何意图线（不区分“有图精准 / 无图粗线”）：无障即精准贴线、遇障即看 BEV 自主绕行；主动停步与 Watchdog 超时直接替换成锚定当前位姿的 2 点终端 `SE2Path`（全置 `is_terminal = 1.0`） | 彻底消除规划器内部 `_stop_req` / `_path_is_stationary` 多标志状态机与“有图/无图模式分叉” |
| **D3** | **万物皆单一 `SE2Path`** | 上游全局路径、无图扩散/VLA 局部轨迹（`set_local_trajectory`）与 VLM 子目标（`set_local_subgoal`）仅经外层薄坐标对齐（`path_utils.py` + `StanceStateEstimator` 环缓冲）统一转为一条 `SE2Path`。所有平移、弧线、侧移、倒退、原地转向与终点朝向对准均由同一条带解耦 `psi` 的 `SE2Path`（`stationary_yaw_scale = 0.5`）一气呵成完成 | 彻底取消 `ego_random_forest` 的外部两阶段硬切换（`rf_turn_phase_active`）及规划器内对应的解锁特判 |
| **D4** | **紧凑单层网络（`~296.7k`）+ Phase R1 加速感知** | 保持 `EgoFootstepSamplerNet`（`PathHeatmapSplat` + 4 层 CNN + `Linear(60,64)` + `GRUCell(256,128)`，`K=6`、`EGO_RAW_DIM=166`，不盲目拉长 `K` 到 16 避免 PPO 维度灾难与链式漂移，不加 2D A\* 分层）。搭配 Phase R1 加速：`ego_grid` 方位角折叠 2.5D 射线清理 + 10 Hz 轻量动态前景追踪 + 触地懒拉取 Union-Min 3-ESDF、`ego_sampler_np` 包围盒切片热图 + NCHW 缓存 GEMM + 单样本快速解码 | 单核实测已打穿门禁：`main_plan_ms = 2.56 ms < 2.8 ms`、`HOLD_STEP = 0.016 ms < 0.05 ms` |
| **D5** | **单一统一场景与零分支意图线（废除 `50/50` 与 `75/25`）** | **彻底废除 `build_decoupled_ref_path_*`、`use_coarse`、`50/50` 精准/粗线双分支，以及全链路 `is_omni` / `is_stationary` / `family == "omni_*"` 特判**。统一为单一 SE(2) 几何意图 + 随机圆柱障碍生成器：先生成纯几何 SE(2) 意图路径（连续覆盖直线、弧线、S 弯、拐角、侧移、倒退、原地转、终点朝向对齐），再在场地中叠加静/动圆柱（含 30% 低矮柱与拦路多柱凹兜/鞍点集群，仅校验起点到终点 2D 连通性） | 彻底堵死训练期 `p_anchor = path_safe(s+3m)` 剧透方向、per-step 50/50 闪现供 GRU 抄答案、以及大绕行离线热图 OOD 三大漏洞 |
| **D6** | **统一避障测地势场 RL 奖励 + 训练/部署同构** | 废除绑定单一预计算 `path_safe` 的 `e_lat^2` 追踪奖励，改为**统一自由空间 2D 避障测地距离场 $\Phi_{\text{geo}}(x,y)$ 推进奖** + **终点 SE(2) 朝向/停驻收敛** + **全高度物理净空惩罚（高柱 `body_clr` + 低矮柱 `foot_clr` + 摆动足弧净空 `swing_arc_clr`）**；RL 回合默认上限提高至 **`32` 步**，让策略有更多机会在回合内绕出凹兜并重回意图线；RL rollout 彻底删除 `dcm_trig` 与 `at_goal_now` 外部覆写，与 `EgoPathFootstepPlanner` 完全同构 | 无障段自然等价于贴线推进，遇凹兜/对称鞍点时所有可行通道等价给奖、消除左右梯度冲突；解决低矮柱扫腿与训练/部署漂移 |
| **D7** | **单一纯圆柱随机森林单阶段 `sim2sim` 验收** | `ego_random_forest`（`30 × 30 m`，`180` 静柱 + `30` 动柱，无长墙/折板/实心块，`180 s` 超时，RealG1 + `uniform_8mm` + 全回合 DR + 头部传感器退化，脚背 IMU 默认关闭）改为**单阶段端到端评估**：直接喂一条从 `(0,0)` 到 `(26,0)` 且末段过渡到随机 `goal_yaw` 的单一 `SE2Path`，保留 `--ego-planner {thin,legacy}` 同条件 A/B 开关 | 评测与单轨架构完全对齐，直接验证纯视觉单层规划器在长程随机密林中的绕障、脱困、对准朝向与停驻能力 |

---

## 1. 架构不变量（五条不可违背）

1. **零重依赖机载隔离**：`src/supermimic/planner/`（`ego_path_planner.py`、`ego_grid.py`、`ego_sampler_np.py`、`ego_esdf.py`、`path_utils.py`）与 `src/supermimic/deploy/` 严格零导入 `torch` / `mjlab` / `mujoco` / `scipy`（仅旧 `dcm_dcbf_qp.py` 保留原有退化回退且不被 `ego_path_planner.py` 引用）；`scripts/deploy/sim2sim.py` 严格零导入 `torch` / `mjlab`。
2. **底层控制与冻结头零破坏**：继续输出标准 `17-D g_step` 给 `FootstepWalkPolicy`；冻结复用 `DynamicsMLP (170-D)` 与 `LandabilityHead_0 (71 -> 8)`。
3. **全程 `F_stance_td` 自我中心共注册**：`local_grid (4×64×64)`、`local_ref_path (12×5)`、`obs_state` 均表达在排除步内偏航滑移 `dpsi_slip` 的锁定触地支撑脚系 `F_stance_td`。
4. **单轨统一与无分层**：`EgoPathFootstepPlanner` 内部不引入 2D A\* 路径规划层、不引入点足 DCM-QP、不按任务类型（前向/全向/原地转/有图/无图）分叉逻辑。
5. **v1.1 与 A/B 向后兼容**：`HybridFootstepPlanner` 完整保留给 v1.1 `FootstepSamplerNet (K=4)`、`path_suite` 与 `--ego-planner legacy` 对照基线，不破坏任何既有 v1.1 行为。

---

## 2. 统一数据流与坐标系边界

```text
  上游输入（零速度指令，统一收敛到单一 SE2Path）:
  ├─ [有图全局] SE2Path（地图/全局定位位姿对齐到 odom）──────────────────┐
  ├─ [无图轨迹] (M, 2|3), t_obs (F_base) ──► 环缓冲对齐转 SE2Path ────────┼─► [EgoPathFootstepPlanner._path]
  ├─ [VLM 单点] (xy[, yaw]), t_obs ───────► 2 点局部轨迹转 SE2Path ───────┘         │
  └─ [主动停步 / Watchdog 超时] ──────────► 锚定当前位姿 2 点终端 SE2Path ──────────┘
                                                                                    │
    [StanceStateEstimator] (50 Hz 降采样 1.5 s 环缓冲)               [HOLD_STEP O(1) 前置短路 <0.05 ms]
            │                                                                       │ (仅触地拍 / DS启动 / 动态硬侵入)
            ▼ (dp_step, dpsi_step, switched)                                        ▼
    [LocalEgoGridBuilder]                                      [resample_ref_path_5d_np -> (12, 5)]
     ├─ 50 Hz 方位角折叠 2.5D 射线清理                                               │
     ├─ 10 Hz 轻量动态前景追踪 (|v|>0.08 m/s)                                        ▼
     └─ 触地拍懒拉取 local_grid (4×64×64) + Union-Min DualESDF ──► [NumpyEgoFootstepSampler (~296.7k, K=6)]
                                                                                    │ (M=3 × K=6)
                                                                                    ▼
                                                  [运动学裁剪 + LandabilityHead (B=3) + 统一评分选模]
                                                                                    │
                                                                                    ▼
                                                  [全模态不清 -> 4 步解析 ESDF/动态排斥推离; 全低可行 -> LIPM 捕获步]
                                                                                    │
                                                                                    ▼
                                                                   [原子 1-2 步收步锁 -> 17-D g_step (50 Hz)]
```

> **定位坐标系边界**：有图全局模式使用全局定位位姿将 `SE2Path` 刚体对齐到 `odom`；无图局部模式零全局 SLAM 依赖，在 `t_obs -> t_now`（`<= 1.5 s`）短窗内用 `StanceStateEstimator` 环缓冲做刚体对齐（必须使用排除 `dpsi_slip` 的锁定触地系 `(p_td, psi_td)`）。

---

## 3. 锁定契约：`local_ref_path`、位姿环缓冲与薄路径入口

### 3.1 `local_ref_path (12, 5)` 与权重契约（`src/supermimic/planner/ego_sampler_np.py`）

锁定常量：`EGO_PATH_NUM_WAYPOINTS = 12`、`EGO_PATH_WAYPOINT_DIM = 5`、`EGO_PATH_LOOKAHEAD_M = 3.0`、`EGO_PATH_HEATMAP_SIGMA_M = 0.12`、`EGO_HORIZON = 6`、`EGO_HIDDEN_DIM = 128`、`EGO_RAW_DIM = 166`、`EGO_WEIGHT_SCHEMA = 2`（加载 `schema != 2` 的 `.npz` 立即报错）。

- **语义**：在当前 `F_stance_td` 下沿 `SE2Path` 广义弧长 `compute_se2_progress_np(..., stationary_yaw_scale=0.5)` 等距采样 `[s_cursor, s_cursor + 3.0] m`，输出 `(12, 5) float32`：`[x_i, y_i, cos(psi_i), sin(psi_i), is_terminal_i]`。
  - **2D / SE(2) 统一**：仅提供 `(x, y)` 时按弦长切线补全 `psi`（段长 `< 0.05 m` 沿用前一有效航向）；提供 SE(2) 航向时严格保留解耦 `psi_i`（天然支持侧移、倒退、原地转及终点任意 `goal_yaw` 对准）。
  - **终点与主动停步统一编码**：余长 `< 3.0 m` 时尾部重复末点并置 `is_terminal = 1.0`；主动停步或 Watchdog 超时（默认 `2.0 s`）直接将当前路径替换为锚定当前双脚中点/朝向的 2 点终端 `SE2Path`，采样结果自然是全部 12 点锚定当前位姿且 `[:, 4] = 1.0`。
- **DS-Stop 双行启动变换**：`shift_ref_path_np` / `shift_ref_path_torch` 与 `shift_ego_grid` 同步将 Row 1 从左脚系 `F_L` 变换到右脚系 `F_R`。

### 3.2 `StanceStateEstimator` 环缓冲与 `path_utils.py` 薄辅助函数

- `StanceStateEstimator`（`src/supermimic/deploy/stance_estimator.py`）：50 Hz 门控降采样入队（容量 `128`、覆盖 `>= 2.5 s`），记录 `(t_s, base_pos_odom[2], base_yaw_odom)`，通过 `lookup_base_pose(t_obs)` 做 SE(2) 插值。
- `path_utils.py` 保留 2 个薄函数：`local_trajectory_to_se2_path_np` 与 `resample_ref_path_5d_np`；`FootstepGoalSource` / `EgoPathFootstepPlanner` 对外兼容 `set_path`、`set_local_trajectory`、`set_local_subgoal`，但内部全部收敛为唯一 `self._path: SE2Path` + 可选 `_path_expire_t`（超时自动调用锚定当前位姿的停步路径替换）。

---

## 4. 无分层极简规划器（`EgoPathFootstepPlanner`）与 Phase R1 加速管线

### 4.1 `EgoFootstepSamplerNet`（`~296.7k` 部署参数，6 输入顺序锁定）

| 索引 | 名称 | 形状 | 说明 |
|---|---|---|---|
| 0 | `local_grid` | `(B, 4, 64, 64)` | `[occ_low, occ_body, esdf_norm, vis_conf]` |
| 1 | `obs_state` | `(B, 34)` 或 `(B, 40)` | 机载可观测状态（可选尾接 `xi_hat[0:6]`） |
| 2 | `local_ref_path` | `(B, 12, 5)` | `F_stance_td` 下 `[x, y, cos_psi, sin_psi, is_terminal]` |
| 3 | `step_delta` | `(B, 3)` | 换脚步移 `[dx, dy, dpsi]`；步中重规划填 `0` |
| 4 | `prev_plan_shifted` | `(B, 28)` | 上一拍实际执行的前 4 步链式相对步序 + 掩码 |
| 5 | `h_prev` | `(B, 128)` | GRU 隐状态 |
| 输出 | `raw_output`, `h_next` | `(B, 166)`, `(B, 128)` | `M=3 × K=6` 候选步 + `first_swing_logit` |

- 内部无参数 `PathHeatmapSplat`（11 段线段高斯核 $\sigma_{\text{heat}} = 0.12\text{ m}$，**严禁渲染前硬裁剪栅格外航点**）生成第 5 通道拼入 `GridEncoder (5 -> 16 -> 32 -> 48 -> 64 -> CoordConv 66->24 -> 128)`，`PathEncoder: Linear(60, 64) + SiLU`，`StateEncoder: 71 -> 64 -> 64`，`GRUCell(256, 128)` + `OutputHead`。

### 4.2 `EgoPathFootstepPlanner` 极简设计（`src/supermimic/planner/ego_path_planner.py`，目标 `~500–700` 行）

> **代码瘦身硬要求**：禁止在同一文件内维护两套重复的快/慢路径 helper（如 `_esdf_clearance_fast` 与 `_multi_fast`、`_project_cursor_fast` 与 `_list`、`_resample_ref_5d_fast` 与 `_list`、`_dual_envelope_tubes_packed` 与 `_clearance`），必须合并为**唯一一套**简洁、零多余分配的纯 NumPy/标量实现，同时保持单核延迟 `< 2.8 ms` / `< 0.05 ms`。

1. **真正 `O(1)` 的 `HOLD_STEP` 前置短路（`< 0.05 ms`）**：
   - 在路径投影、特征构建、拉取 ESDF 之前执行；
   - 若 Watchdog 超时（`t_now > _path_expire_t`），立即将 `self._path` 置为锚定当前位姿的 2 点终端路径并标记 `_path_dirty = True`；
   - 若 `_stop_committed` 为 `True` 且无新非终停路径到达，无条件走 `HOLD_STEP` 直达 `MODE_DS_STOP`；
   - 仅保留 2 个步中重规划条件（**彻底无 `dcm_deadband`、无静态圆管侵入**）：
     1. `_path_dirty` 为真时执行一次路径跳变检查（末点终停翻转、前 6 点平均位移 `> 0.35 m` 或偏航跳变 `> 25°`），未跳变则清 `_path_dirty`；
     2. 动态障碍非空且 `phi < 0.65` 时，`O(N_dyn)` 检查前 2 步是否硬侵入移动柱（`clr_dyn < 0.0`，带 `0.08 s` 冷却与 `0.03 m` 恶化滞回）。
2. **触地拍主推理 + 单一统一选模**：
   - 懒拉取 `(local_grid, DualESDF(margin=0.01))` → `NumpyEgoFootstepSampler` → 单样本运动学裁剪（anti-crossover `>= 0.15 m`、椭球可达域、`T_1 ∈ [0.30, 0.55] s`、`phi > 0.65` 严锁 `u_1`）→ 批量 `NumpyLandabilityHead (B=3)`；
   - **全高度净空**：静态统一查 `DualESDF` 前 3 步（落脚点 `foot_m` + 躯干中点 `body_m` + 摆动足弧 `0.50/0.75` 分位点 `foot_m` 防止低矮柱扫腿）；动态仅查近场前 2 步（`~0.9 s`）对移动柱（`|v| > 0.08 m/s`）的双包络净空；
   - **统一单一评分**（前向、弯道、原地转、侧移、倒退一视同仁，无 `nonprogress` / `disp_m < 0.14` 否决）：
     $$\text{score}(m) = \log \pi(m) + w_{\text{land}}\, p_{\text{feas}}(m) + w_{\text{clr}}^+\, \min(\text{clr}_m, 0.15) - w_{\text{clr}}^-\, \max(-\text{clr}_m, 0) - w_{\text{cont}}\, \text{cont}_{L2}(m)$$
3. **极薄解析安全护栏与统一终端收步**：
   - 全 3 模态 `clr_m < 0.0`：对最优模态未锁定的 `u_1` 与 `u_2` 做 4 步解析投影梯度推离（`DualESDF` 足/躯/摆动弧梯度 + 近场动态柱径向排斥，单步 `<= 0.06 m`，每步回夹运动学合法域），若仍 `< 0` 执行 `O(1)` 局部前/侧向鞍点逃逸试探，**绝不退回原地死等**；
   - 极端跌倒保险丝：仅当全 3 模态 `p_feasible < 0.35` 时，按纯 NumPy 1 步 LIPM 捕获点 `xi_td1`（完整运动学边界、`T_1 = 0.34 s`）生成稳态捕获步；
   - **统一 SE(2) 终停判定**（不再区分 `is_stationary` 与平移路径）：对任何带终停标记的 `SE2Path`，统一判定 `s_end - s_cursor <= 0.12 m`、距末点 `dist_xy <= 0.12 m` 且末点航向误差 `|yaw_err| <= 8°`（原地转向时 `dist_xy == 0` 自然退化为航向误差判定），满足后生成 1–2 步对称安全收步链并置 `_stop_committed = True`，锁定直达 `MODE_DS_STOP`。

### 4.3 Phase R1 感知与采样器无损加速

- **`ego_grid.py` & `sim_sensors.py`**：
  - `azimuth_fold_clearing`（`LocalEgoGridCfg` 默认 `False` 保 `ego_grid_torch.py` 数值等价与 `legacy` 真实基线；`thin` 模式下 `update_ego_grid(..., dynamic_only=True)` 自动开启）：按方位角扇区 + 低/高两高度带折叠清理射线（D435i `48×36` 单次 `~0.45–0.50 ms`），地面拟合下采样 `<= 256` 点；
  - `extract_dynamic_obstacle_tubes(t_now)`：严格 10 Hz 节拍（非 10 Hz 帧 `O(1)` 返回缓存并随 `roll_on_stance_switch` 刚体变换），直接跳过大/细长连通域不做 PCA 劈分，仅跟踪紧凑前景并输出 `|v| > 0.08 m/s` 移动柱；
  - **Union-Min 3-ESDF + epoch 缓存**：`get_local_grid()` 一次分解计算并预填 `_static_esdf_cache`，触地懒拉取 `get_static_dual_esdf_m()` 直接命中缓存（总计 `~0.19 ms`）。
- **`ego_sampler_np.py`**：
  - `splat_ref_path_heatmap_np` 跳过零长/合并共线段 + `5σ` 外接包围盒切片（误差 `< 1e-5`，耗时 `0.05–0.15 ms`）；
  - `NumpyEgoFootstepSampler` 预缓存 C 连续转置权重 + 单样本 NCHW 前向（误差 `< 1e-6`，`forward_raw ~0.70 ms`）+ 单样本快速 `decode_ego_output`（`~0.10 ms`）。

---

## 5. 统一无分支训练管线（彻底取消 `50/50`、`75/25` 与 `is_omni` / `is_stationary`）

### 5.1 单一 SE(2) 几何意图 + 随机圆柱障碍生成器（`src/supermimic/envs/ego_clutter_generator.py`）

彻底删除 `LAYOUTS (6)` + `OMNI_LAYOUTS (3)` 的 9 套割裂硬编码分支、`_generate_omni_scene`、`walled_box_corridor` 与返回的 `is_omni` / `is_stationary` 标志，统一为**单一纯圆柱场景生成器 `sample_unified_se2_scenario(seed, density)`**（场地 `FIELD_MIN = (-3.0, -4.5)`, `FIELD_MAX = (16.0, 4.5)`，`N_CYLINDERS = 40`，仅使用圆柱原语，含 `30%` 低矮柱 `h ∈ [0.12, 0.20] m`、`70%` 中高柱 `h ∈ [0.30, 1.80] m` 与部分动态柱 `v ∈ [0.15, 0.65] m/s`）：

1. **先生成纯几何 SE(2) 意图路径 `intent_path`（零先验避障）**：
   - 在连续分布中采样起点位姿 `(p0, psi0)`、目标位移向量（覆盖长程直行/弧线/S 弯/大折角 `3.5–13.5 m`、短程侧移 `0.5–1.8 m`、短程倒退 `0.6–1.8 m` 与原地大角转向 `0 m, ±[45°, 165°]`）及独立终点目标朝向 `psi_goal`（末段 `1.0–1.5 m` 平滑过渡到 `psi_goal`，或在原地转时沿 `stationary_yaw_scale = 0.5` 均匀展开），统一标记 `is_terminal`（长程随机有/无终停，短程/原地转含终停）。
2. **再叠加随机圆柱 + 局部最优脱困集群（仅校验 2D 连通性）**：
   - 在场地内按 `density` 随机撒静/动圆柱（保持起终点安全区与最小净距 `>= 0.85 m`）；
   - 对长程平移意图线，以连续密度自然包含两类典型几何：无障/稀疏空旷段（要求精准贴线）与**意图线上正面多柱拦路 / 浅 U 型圆柱凹兜 / 对称双柱鞍点**（宽通道偏向单侧 `1.0–2.0 m`，强制单层策略学会提前大绕行脱困再切回意图线）。
3. **预计算 2D 自由空间避障测地距离场 $\Phi_{\text{geo}}(x, y)$（供 RL 统一进度奖励与 Stage 1 示范用）**：
   - 在 `0.20 m` 栅格上以所有静态圆柱膨胀 `r + 0.44 m` 为障碍，以意图路径末段/终点为 `0` 势源跑一次 2D Dijkstra/BFS，得到整张场地每个自由格点到终点的无碰撞最短绕行距离 $\Phi_{\text{geo}}(x, y)$（同时顺带完成起终点连通性校验；对原地转向，距离场退化为 `0.5 * |wrap(psi - psi_goal)|`）。

### 5.2 统一参考线输入（彻底删除 `build_decoupled_ref_path_*`）

- 无论 Stage 1 BC 还是 Stage 2 RL，喂给网络的 `local_ref_path (12, 5)` **永远直接从 `intent_path` 经唯一函数 `resample_ref_path_5d_np` / `slice_ref_path_5d_torch` 切片得到**（仅叠加轻微一致的位姿/前瞻随机化模拟异步延迟，不再区分 `use_coarse`、`is_omni` 或 `is_stationary`）；
- **核心收益**：
  1. 彻底堵死 `p_anchor = path_safe(s+3m)` 的方向剧透与每步 50/50 闪现供 GRU 抄答案；
  2. 当机器人为了绕开凹兜偏出 `1.2–1.8 m` 时，网络看到的正是真实偏移在侧边的平行意图线热图，消除部署期离线 OOD；
  3. 同一套代码同时覆盖“精准无障曲线”、“全向 SE(2)”与“盲直线大绕行脱困”。

### 5.3 Stage 1 `collect` & `bc`（`src/supermimic/training/ego_imitation.py`）

- **`collect`**：对 `sample_unified_se2_scenario` 生成的场景，离线示范收集器利用 $\Phi_{\text{geo}}$ 导出的一条无碰撞引导线驱动离线步态规划器产出安全脱困步序 `steps_gt`（默认采样 `12–32` 步，允许到达终点后提前结束），但**存入数据集喂给网络的 `local_ref_path` 始终是未避障的 `intent_path` 切片**；删除所有 `if is_omni` / `if is_stationary` / `if family == ...` 速度与 DCM 特判，改由 `intent_path` 局部切线与朝向统一推导。
- **`bc`**：彻底删除 `use_calibrated=False` 旧分支，仅保留唯一一套校准复合 WTA 损失 + `blind_occ` 重建 + `prev_plan_shifted` dropout。BC 按掩码展开完整决策序列，32 步之外的步中重规划记录也参与训练，仅跳过批次末尾的全空填充。

### 5.4 Stage 2 全 GPU 零同步 Recurrent PPO（`ego_grid_torch.py`, `ego_ppo.py`, `ego_physical_rollout.py`, `train_ego_footstep_teacher.{py,sh}`）

1. **训练-部署完全同构**：
   - 删除 `ego_physical_rollout.py` 中的 `use_coarse` 采样、`dcm_trig` 步中重规划及 `at_goal_now` 外部覆写；重规划触发与 `EgoPathFootstepPlanner` 严格一致（仅 DS 启动、触地换脚、动态近场硬侵入）；
   - 每个环境的 RL 回合默认最多 **`RL_STEPS = 32` 次触地**（早期为 14 步，R2-A 最初为 24 步）。延长回合为绕出 2–3 m 圆柱凹兜、重回意图线和终停留出更多时间。到达终点并停稳或跌倒时提前结束。双支撑等待和步中重规划会增加决策次数，默认 32 步时每个环境预留 65 个决策位置。
   - `EGO_PRIV_STATE_DIM` 维持 **`32`** 不变：`[5]` 为归一化剩余测地势场距离 $\Phi_{\text{geo}}(p) / \max(\Phi_{\text{geo}}(p_0), 10^{-3})$，`[6:8]` 为 `F_stance` 下测地距离场负梯度单位方向 $-\nabla \Phi_{\text{geo}} / \|\nabla \Phi_{\text{geo}}\|$（原地转向时指向目标航向），其余不变。
2. **统一无分支 RL 奖励（一套公式覆盖精准贴线、全向 SE(2) 与盲绕行脱困）**：
   - **统一广义 SE(2) 测地推进奖**（替代单路径 `delta_s_safe` 与 `e_lat^2` 打架）：定义广义到终点势能
     $$\Psi(p, \psi) = \Phi_{\text{geo}}(p) + 0.5\, \big|\operatorname{wrap}(\psi - \psi_{\text{goal}})\big| \cdot \mathbb{I}[\text{近终点或纯转向}]$$
     （或沿 `intent_path` 自由空间测地势场与终点朝向的平滑合成），每拍正推进奖：
     $$r_{\text{progress}, t} = 4.5 \cdot \min\!\Big(\max(\Psi_{t-1} - \Psi_t,\; 0),\; 0.75\cdot \Delta t\Big)\cdot \mathbb{I}[\neg \text{env\_done}] \cdot \text{active}$$
     - 意图线无障时，下降 $\Phi_{\text{geo}}$ 天然等价于沿 `intent_path` 直线/弧线前进；
     - 意图线撞上圆柱凹兜或对称双柱鞍点时，左绕与右绕只要都能绕出就等价获得正 $\Delta \Phi_{\text{geo}}$，绝不把动作拉向障碍正中；
   - **温和净空门控航向对齐**（无单路径 `e_lat^2` 绑架）：仅在远离障碍（$g_{\text{clr}} \to 1$）且靠近意图线时温和约束航向对齐 `intent_path`（确保侧移/倒退/弯道保住解耦朝向精度，但不阻止大绕行）；
   - **全高度物理净空惩罚（修复低矮柱扫腿漏项）**：同时惩罚高柱躯干净空 `body_clr`、双脚落地净空 `foot_clr` 与**摆动足弧净空 `swing_arc_clr`**：
     $$r_{\text{clr\_phys}, t} = -\Delta t \cdot \Big(\max(0.12 - \text{body\_clr},\, 0) + 1.5\cdot \max(0.08 - \min(\text{foot\_clr},\, \text{swing\_arc\_clr}),\, 0)\Big) \cdot \text{active}$$
   - **直接复用现有项**：`r_contact`、`r_fall`、`r_yaw_osc`、`r_goal`（统一用 SE(2) 终点距离 `dist_xy < 0.22 m` 且 `|yaw_err| < 15°` 且 `MODE_DS_STOP` 判定）、统一停滞惩罚（基于 $\Delta \Psi$ 而非 `is_stationary` 特判）、`r_clearance_plan`、`r_landability`、`r_kinematic_overshoot` 与轻量 `KL-to-BC`（Phase R2 续训下调至 `RL_W_KL_BC = 0.01–0.02` 避免锁死在旧 BC 分布）。

---

## 6. 实施阶段与交付物（`R0–R2`）

| 阶段 | 状态与核心任务 | 涉及文件 | 验收标准 |
|---|---|---|---|
| **Phase R0 + R1**<br>*极简规划器、A/B 开关与加速感知* | 已完成初版并打穿延迟门禁（`2.56 ms` / `0.016 ms`）；**待执行去分支与瘦身清理**：合并 `ego_path_planner.py` 重复快慢 helper 至 `~500–700` 行，消除内部 `_stop_req` / `_path_is_stationary` 多标志分支 | `src/supermimic/planner/ego_path_planner.py`<br>`src/supermimic/planner/ego_grid.py`<br>`src/supermimic/planner/ego_sampler_np.py`<br>`src/supermimic/deploy/core.py`<br>`scripts/deploy/sim_sensors.py`<br>`scripts/deploy/sim2sim.py`<br>`scripts/deploy/eval_ego_footstep.sh`<br>`tests/test_ego_path_planner.py` | ① `ego_path_planner.py <= 750` 行、零重依赖；<br>② 单核 `main_plan_ms < 2.8 ms`、`HOLD_STEP < 0.05 ms`；<br>③ 64+ 单测 100% PASSED、`ruff` 0 错误、v1.1 零回归 |
| **Phase R2-A**<br>*取消全链路多模式分支与单阶段评测* | ① 取消 `ego_random_forest` 两阶段切换（`rf_turn_phase_active`），改为单一带末段 `goal_yaw` 的 `SE2Path`；<br>② `ego_clutter_generator.py` 重构为单一 `sample_unified_se2_scenario` + 2D 避障测地距离场 $\Phi_{\text{geo}}$；<br>③ `ego_imitation.py` & `ego_grid_torch.py` 删除 `build_decoupled_ref_path_*`、`use_coarse`、`is_omni`/`is_stationary` 与 `use_calibrated=False`；<br>④ `ego_physical_rollout.py` 删除 `dcm_trig` / `at_goal_now`，切换测地势场奖励 + 全高度净空 + `RL_STEPS=32` | `src/supermimic/envs/ego_clutter_generator.py`<br>`src/supermimic/envs/ego_grid_torch.py`<br>`src/supermimic/training/ego_imitation.py`<br>`src/supermimic/training/ego_physical_rollout.py`<br>`scripts/train/train_ego_footstep_teacher.{py,sh}`<br>`scripts/deploy/sim2sim.py`<br>`tests/test_ego_teacher_phase2.py`<br>`tests/test_ego_teacher_gpu.py`<br>`tests/test_ego_planner_stability.py` | ① 全仓零 `use_coarse` / `build_decoupled_ref_path` / `is_omni` 残留分支；<br>② CUDA `set_sync_debug_mode("error")` 零同步通过；<br>③ CPU/GPU `collect + bc + rl + export` 端到端烟测全过 |
| **Phase R2-B**<br>*正式统一训练与 §7 门禁验收* | 双卡 RTX 4090 运行统一管线重采/续训（`collect` @ `MIN_STEPS=12`、`MAX_STEPS=32` → `bc` → `rl` @ `RL_STEPS=32`），导出 `teacher_best.npz`，在单阶段纯圆柱 `ego_random_forest`（`SEED=0,1` × 8 回合）跑 `thin` vs `legacy` 同条件 A/B 对比 | `logs/ego_teacher_v3_unified/` | 通过 **§7 量化退出门禁**，全量单测 100% PASSED，`ruff check` 0 错误 |

---

## 7. 单一纯圆柱随机森林 `sim2sim.py` 验证基准（`D7`）

训练脚本 `scripts/train/train_ego_footstep_teacher.sh` 保持 3 阶段（`collect` → `bc` → `rl` + 导出），评测入口为 `scripts/deploy/eval_ego_footstep.sh`（默认 `EGO_PLANNER=thin`、`TRIALS=8`、`WORKERS=8`，调用 `scripts/deploy/sim2sim.py --cmd footstep --footstep-planner hybrid --ego-planner "$EGO_PLANNER" --footstep-ego-suite`）：

- **单一长程随机圆柱森林 `ego_random_forest`（`180 s` 超时上限，单阶段端到端）**：
  - **场地与单段 SE(2) 路径**：`30 × 30 m` 森林（`x ∈ [-2, 28] m, y ∈ [-15, 15] m`），起点 `(0, 0)`、终点 `(26, 0)`，按 `(seed, trial)` 随机采样终点朝向 `goal_yaw ∈ [-π, π)`。全程仅向规划器提供**一条**起点到终点的直连 `SE2Path`（行进段 `yaw = 0`、末段 `1.2 m` 平滑过渡到 `goal_yaw`、`is_terminal = True`），不提供离线 A\* 绕障参考线，也**不再进行外部两阶段切换**；换脚时以全局定位位姿刚体对齐到里程计系 `odom`。
  - **高密度随机静态 + 动态圆柱**：每个 `(seed, trial)` 生成独立可通行场景，包含 `180` 根静态柱（最小净距 `>= 0.85 m`，起终点留安全区）与 `30` 根动态柱（`linear_patrol` / `stop_and_go`，速度 `[0.20, 0.55] m/s`）；圆柱半径 `r ∈ [0.08, 0.30] m`，高度分层随机（`30%` 低矮柱 `[0.12, 0.20] m` + `70%` 中高柱 `[0.30, 1.80] m`），经静态柱栅格 BFS 连通性校验。
- **RealG1 + 模拟干扰（`--footstep-ego-suite` 默认开启）**：
  - Unitree G1 29-DoF MJCF + `waist-coupling` + `uniform_8mm` 粗糙地面（`condim=6`、`rough_bounds=((13.0, 0.0), 16.0, 16.0)`）+ 头部双传感器退化 `ego-sensor-dr`；
  - 关闭空间摩擦块（`friction_patches = "none"`），全回合（含 `trial 0`）启用随机化：地面摩擦 `μ ∈ [0.50, 1.20]`、控制延迟 `{0, 5, 10, 15, 20} ms`、`kp_scale ∈ [0.85, 1.15]`、躯干附加质量 `[0.0, 1.8] kg`、初始姿态/关节扰动；
  - **脚背 IMU 开关**：`--footstep-dorsal-imu` / `--no-footstep-dorsal-imu`（脚本 `DORSAL_IMU=0|1`），**默认关闭**。
- **量化退出门禁**：`180 s` 内到达终点 `(26, 0)` 附近 `<= 0.50 m`、朝向误差 `<= 15°` 且稳态停驻（`MODE_DS_STOP`），全程无出界、`0` 跌倒、`0` 安全中止、`0` 交叉腿、`0` 物理接触碰撞；单核主规划延迟 `< 2.8 ms`、`HOLD_STEP < 0.05 ms`；全量单测 `100% PASSED` & `ruff check` `0` 错误。

---

## 8. 关键工程防坑清单

1. **权重 Schema 与旧版拦截**：`EGO_WEIGHT_SCHEMA = 2`，ONNX 元数据写入 `"contract": "local_ref_path_12x5"`；`load_npz` 遇 `schema != 2` 立即报错。
2. **500 Hz 降采样与滑移系隔离**：`StanceStateEstimator` 环缓冲必须按 `>= 0.02 s` 降采样写入；轨迹对齐必须用未含 `dpsi_slip` 的锁定触地系 `(p_td, psi_td)`，严禁混用 wall-clock 与 sim-clock。
3. **禁止方向剧透与多模式分支回流**：训练期喂给网络的 `local_ref_path` 严禁从全局 A\* 绕障路径采样 `p_anchor`，严禁按 step 随机切换参考线模式，严禁在规划器或训练循环中重新引入 `is_omni` / `is_stationary` / `use_coarse` 业务分支。
4. **`PathHeatmapSplat` 严禁预裁剪**：栅格外航点由连续线段解析距离自然衰减，裁剪会扭曲方向斜率；外接包围盒切片加速必须保证扩边 `>= 5σ`（误差 `< 1e-5`）。
5. **全高度净空与低矮柱防护**：训练期 `r_clr_phys` 与部署期 `DualESDF` 评估必须同时覆盖高柱躯干、低矮柱落脚点与摆动足弧（`0.50/0.75` 分位点），否则 `30%` 低矮柱极易扫腿绊倒。
6. **GPU 零同步与有图/无图隔离**：`collect_physics_gpu` 热循环严禁 `.item()` / `.cpu()`（测地距离场 $\Phi_{\text{geo}}$ 在 CPU `LayoutPrefetcher` 预计算后随场景张量异步传 GPU，查表纯张量双线性插值零同步）；有图全局模式严禁用漂移的腿式里程计直接查世界系路径。
