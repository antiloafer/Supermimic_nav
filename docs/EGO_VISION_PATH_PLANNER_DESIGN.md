# 纯视觉 + 无速度参考轨迹规划器改造设计文档（Ego-Vision Path-Conditioned Footstep Planner v2-Path 极简版）

> 离散落脚点与机载局部规划器基线见 [FOOTSTEP_PLANNER.md](FOOTSTEP_PLANNER.md)。v1.1 采样器架构见 [FOOTSTEP_PLANNER_TRAINING_DESIGN.md](FOOTSTEP_PLANNER_TRAINING_DESIGN.md)。v2 自我中心视觉基线见 [EGO_VISION_FOOTSTEP_PLANNER_V2_DESIGN.md](EGO_VISION_FOOTSTEP_PLANNER_V2_DESIGN.md)。CPU 烟测基线见 [EGO_VISION_PHASE2_SMOKE.md](EGO_VISION_PHASE2_SMOKE.md)。

> **文档状态**：**v2.0（极简定稿版 · 已完成代码冲突核查 · 待分里程碑实施）**。本文档将 Phase 2 Ego-Vision Teacher 从 `10-D ego_intent` 就地重构为**纯视觉 2.5D BEV + 无速度纯几何局部路径 `local_ref_path (12, 5)`**，原生统一支持有图全局 `SE2Path`、无图扩散/VLA 局部轨迹（NavDP / NoMaD / ViNT / InternVLA-N1 / iPlanner）及 VLM 单点子目标（PixNav），同时保持底层 `17-D g_step`、`FootstepWalkPolicy` 与 v1.1 `FootstepSamplerNet (K=4)` 100% 兼容。

---

## 核心设计决策（`D1–D7`）

| 编号 | 决策项 | 锁定极简方案 | 核心收益与冲突消除 |
|---|---|---|---|
| **D1** | **就地重构 + 彻底清理** | 直接就地重构 Phase 2 Teacher 管线，**彻底删除 `ego_intent` 旁路**（含 `hybrid_planner._synthesize_ego_virtual_path`、`deploy/core.set_ego_velocity_intent`、`ego_ppo.py` 遗留 `Decision/RolloutTeacher/ppo_update`），同步迁移对应单测；**完整保留 v1.1 `FootstepSamplerNet (K=4)`** | 零兼容壳子、零重复代码，消除“彻底废除”与“保留兼容测试”的矛盾 |
| **D2** | **唯一几何张量契约（6 输入不改序）** | 外部契约仅 `local_ref_path (12, 5) = [x, y, cos_psi, sin_psi, is_terminal]`（`F_stance_td` 下 **`3.0 m`** 等弧长前瞻）。**取消独立 `stop_req (1,)` 输入**——主动停步编码为**全部 12 点锚定当前位姿且全置 `is_terminal = 1.0`**；网络保持 **6 个输入**且**不改位置顺序**：`("local_grid", "obs_state", "local_ref_path", "step_delta", "prev_plan_shifted", "h_prev")`，原地替换 `ego_intent` | 消除 `stop_req` 与 `is_terminal` 双语义同步负担，现有 `INPUTS[:-1]` / 位置传参全线对齐 |
| **D3** | **万物皆 `SE2Path`（无独立 Adapter 大类）** | 取消 `NavPathAdapter` 类与 `shadow_se2_path`。`HybridFootstepPlanner` 内部仅保留唯一状态 `self._path: SE2Path` + 超时戳 `_path_expire_t` + `_stop_req`；在 `planner/path_utils.py` 增 **2 个薄纯 NumPy 辅助函数**，无图轨迹与 VLM 单点（2 点轨迹）经 `StanceStateEstimator` 位姿环缓冲转换后统一调 `set_path(..., reset_state=False)` | 天然沿里程计自动消费前段、天然供 Stage-4 A* 回退、天然复用 `set_path`，省去双轨同步；外参由上游转入 `F_base` |
| **D4** | **极简空间+线性网络（`~296.7k`）** | 外部保持 `local_grid (4, 64, 64)` + `local_ref_path (12, 5)`；内部用无参数 `PathHeatmapSplat`（11 段线段高斯核 `sigma=0.12 m`）渲染第 5 通道拼入 `GridEncoder (5×64×64 -> 128-D)`，配合单层 `PathEncoder: Flatten(60) -> Linear(60, 64) + SiLU` + `StateEncoder -> GRUCell(256, 128)`（`EGO_WEIGHT_SCHEMA = 2`） | CNN 直接像素级看见路径穿障，单层线性保住转向/停驻精度且零手写 NumPy `Conv1d`，仅比原网络多 `+28.0k`（`+10.4%`） |
| **D5** | **75/25 场景 + 50/50 解耦参考线** | `75%` 前向多障（6 布局 + 曲/S/急弯）+ `25%` 实用全向 SE(2)（原地转 `~10%`、侧移 `~8%`、倒退 `~7%`）；扩展 `ego_clutter_generator` 场地支持后向与侧后障碍，并抽稀 `path_safe <= 32` 节点。训练期采用固定 **`50%` 精准 `path_safe`（前向叠连续平移/偏航/截断扰动，等价 `100–400 ms` 延迟；全向保精度）+ `50%` 粗直连穿障线** | 取消 3 档离散采样、取消 `RL_REF_*` 第二套课程、取消 GPU 8 帧延迟缓冲，防止“只跟线不看图”的同时大幅简化代码 |
| **D6** | **极简无速度 RL 奖励 + 保持 `32-D` Critic** | 删除 `speed_t`、`r_vel_track`、`r_corridor_lat` 与世界 `+X` 偏航奖；仅重写 `r_progress`（沿 `path_safe` 广义 SE(2) 推进，软饱和 `v_sat = 0.75 m/s`）与 `r_track`（连续全向净空门控 $g_{\text{clr}}$ 乘 $e_{\text{lat}}^2, e_\psi^2$）；其余安全/触地偏航/停驻/KL 全部复用现有实现；`EGO_PRIV_STATE_DIM` 维持 **`32`** | 保留已验证的物理塑形与平衡常数，彻底解除世界 `+X` 与速度绑定，消除低矮柱漏门控漏洞 |
| **D7** | **单一随机森林 `sim2sim` 验收** | 废除旧三栖套件，仅保留单一 `30 × 30 m` 长程随机障碍森林 `ego_random_forest`（`180 s` 超时、仅喂起点到终点直线 `SE2Path`，默认加载 RealG1 + 模拟干扰，脚背 IMU 默认关闭） | 贴合纯视觉长程绕障实测，零多余评测分支 |

---

## 1. 改造动机与五条架构不变量

### 1.1 现行 `10-D ego_intent` 的三处结构矛盾

1. **有损速度压缩与训练自相矛盾**（`src/supermimic/training/ego_imitation.py:179-188`）：已用 `corridor_path()` 算得无碰撞 `path`，却被迫经 `vel_heading_cmd()` 压缩为单拍 `(spd_val, wz_val)`，丢失弯道曲率、S 弯拐点与航向-切线解耦几何。
2. **隐式速度与世界 `+X` 硬编码**（`src/supermimic/training/ego_physical_rollout.py:749-755, 2281-2308`）：`LOCAL_GOAL` 传入非零 `vx` 且未全清 `wz_raw`，向纯目标停驻泄漏世界 `+X` 回正信号；`r_corridor_lat` / `r_heading_align` 硬编码世界 `+X` 走廊。
3. **全局路径与视觉 Teacher 互斥**（`src/supermimic/planner/hybrid_planner.py:1333-1334, 1544-1545, 4044`）：`set_path()` 与 `set_ego_intent()` 互相清空，`teacher_active` 仅绑定 `_ego_intent`，导致视觉 Teacher 既不能走全局 `SE2Path`，也不能接无图局部轨迹。

### 1.2 五条不可违背的架构不变量

1. **`DynamicsMLP (170-D)` 与 `LandabilityHead_0 (71 -> 8)` 冻结复用**：不改动世界模型与落脚稳定性头契约。
2. **底层 `17-D g_step` 与 `FootstepWalkPolicy` 零破坏复用**：规划层继续经 `DCM-ESDF QP (N=4)` / `A*` / `Capture-Stop` 输出标准 `17-D g_step`。
3. **机载零重依赖隔离**（与现状一致）：`ego_sampler_np.py`、`ego_grid.py`、`path_utils.py` 与 `supermimic.deploy` 严格零导入 `torch` / `mjlab` / `mujoco` / `scipy`；`supermimic.planner` 全包严格零导入 `torch` / `mjlab` / `mujoco` / `scipy.ndimage`（保留 `dcm_dcbf_qp.py` 原有的 `scipy.optimize.minimize` 退化回退）；`sim2sim.py` 零导入 `torch` / `mjlab`。
4. **全程 `F_stance_td` 自我中心共注册**：`local_grid (4×64×64)`、`local_ref_path (12×5)`、`obs_state` 全在当前锁定触地支撑脚系 `F_stance_td`（排除步内偏航滑移 `dpsi_slip`）中表达。
5. **全链路无速度指令 & v1.1 向后兼容**：彻底废除 `ego_intent`；v1.1 `FootstepSamplerNet (K=4)` 与 `path_suite` 100% 不受影响。

---

## 2. 统一数据流与坐标系边界

```text
  上游输入（零速度指令，统一收敛到 SE2Path）:
  ├─ [有图全局] SE2Path (世界/地图系，配合全局定位位姿查表) ──────────────┐
  ├─ [无图轨迹] (M, 2|3), t_obs (F_base) ──► 位姿环缓冲转里程计 SE2Path ────┼─► [HybridFootstepPlanner._path]
  └─ [VLM 单点] (xy[, yaw]), t_obs ───────► 2 点局部轨迹转里程计 SE2Path ───┘         │
                                                                                      ▼
    [StanceStateEstimator] (50 Hz 降采样 1.5 s 环缓冲)              [resample_ref_path_5d_np] -> local_ref_path (12, 5)
            │                                                                         │
            ▼ (dp_step, dpsi_step, switched)                                          ▼
    [LocalEgoGridBuilder] -> local_grid (4×64×64) + 双 ESDF ──────► [EgoFootstepSamplerNet (~296.7k, 6 输入)]
                                                                                      │
                                                                                      ▼ (M=3 × K=6)
                                                [运动学投影 + 双 ESDF/path_safe 评分 + LandabilityHead (B=3)]
                                                                                      │
                                                                                      ▼
                                                [DCM-ESDF QP (N=4) -> _reconnect_teacher_tail -> A* / Capture-Stop]
                                                                                      │
                                                                                      ▼
                                                   [HYBRID_TIER_HOLD_STEP 步中静默锁] ──► [17-D g_step (50 Hz)]
```

> **定位坐标系边界（必须严格隔离）**：
> - **有图全局模式**：全局 `SE2Path` 由地图/全局定位位姿驱动（防止 `12–14 m` 长程下腿式里程计累计漂移 `0.5–1.5 m` 导致与路径错位）。
> - **无图局部模式**：零全局 SLAM 依赖——`set_local_trajectory` / `set_local_subgoal` 全程锚定在连续腿式+足背 IMU 局部里程计系 `odom` 中；仅在 `t_obs -> t_now`（`<= 1.5 s`）短窗口内使用 `StanceStateEstimator` 环缓冲做厘米级刚体对齐。

---

## 3. 锁定契约：`local_ref_path`、位姿环缓冲与薄路径入口

### 3.1 `local_ref_path (12, 5)` 张量规范（`src/supermimic/planner/ego_sampler_np.py`）

锁定常量：`EGO_PATH_NUM_WAYPOINTS = 12`、`EGO_PATH_WAYPOINT_DIM = 5`、`EGO_PATH_LOOKAHEAD_M = 3.0`、`EGO_HORIZON = 6`、`EGO_HIDDEN_DIM = 128`、`EGO_RAW_DIM = 166`、`EGO_WEIGHT_SCHEMA = 2`（加载旧版 `schema=1` `.npz` 立即报错拒绝）。

- **语义**：在当前锁定触地支撑脚系 `F_stance_td` 下，等弧长采样 `[0, 3.0] m` 得 `(12, 5) float32` 行向量 `[x_i, y_i, cos(psi_i), sin(psi_i), is_terminal_i]`。
  - **2D / SE(2) 兼容**：仅有 `(x, y)` 时由弦长差分算切线航向（段长 `< 0.05 m` 沿用前一有效航向防抖动）；SE(2) 路径严格保留解耦航向 `psi_i`（支持侧移/倒走），`(cos_psi, sin_psi)` 单位归一化。
  - **终点与停步统一编码**：到达终点余长 `< 3.0 m` 时，尾部重复末点并置 `is_terminal = 1.0`；**主动停步请求（`stop_req=True` 或上游超时）时，全部 12 点均锚定为当前期望停驻位置/朝向（非空时取当前双脚中点/航向）且 `[:, 4] = 1.0`**——以此取代独立 `stop_req (1,)` 张量输入。
  - **原地转向参数化**：直接复用 `path_utils.compute_se2_progress_np(..., stationary_yaw_scale=0.5)`（`0.5 m/rad`），使 12 点航向沿转向角均匀展开至 `is_terminal = 1.0`。
- **DS-Stop 双行启动变换 `shift_ref_path_np` / `shift_ref_path_torch`**：对行向量左脚系航点 `ref_L (..., 12, 5)` 与 `delta = [dx, dy, dpsi]`（`left_to_right`），设 $R = \begin{bmatrix} \cos\psi & -\sin\psi \\ \sin\psi & \cos\psi \end{bmatrix}$：
  $$p_R = (p_L - [dx, dy]) R, \quad (\cos\psi_R, \sin\psi_R) = (\cos\psi_L, \sin\psi_L) R$$
  `is_terminal` 列保持不变。

### 3.2 `StanceStateEstimator` 降采样 `1.5 s` 位姿环缓冲（`src/supermimic/deploy/stance_estimator.py`）

针对现状 `update()` 支持 **500 Hz** 调用且缺少骨盆位姿与滑移区分的问题，做三项精确对齐：

1. **50 Hz 时间门控降采样入队**：固定容量 `pose_ring_capacity = 128`，仅当 `t_now - t_last_ring >= 0.02 - 1e-4`（或 `stance_switched`）时写入环形缓冲（保证 500 Hz 与 50 Hz 下均稳定覆盖 **`~2.56 s >= 1.5 s`** 历史）。
2. **新增基座里程计字段**：在 `StanceEstimate` 与环缓冲记录中新增 `base_pos_odom (2,)` 与 `base_yaw_odom`（直接复用 `update()` 中已算好的 `rp_t`、骨盆局部位置与 `self.stance_pos_odom` / 活体 `psi_st_live`，零额外 FK 开销）。每条缓冲记录存储 `(t_s, base_pos_odom[2], base_yaw_odom)`。
3. **显式区分锁定触地系与活体滑移**：`lookup_base_pose(t_obs: float) -> tuple[np.ndarray, float, bool]` 在缓冲中二分查找做 SE(2) 线性/最短弧插值；超出 `[t_oldest - 0.05, t_now + 0.10]` 或 `t_now - t_obs > 1.5 s` 时返回 `ok = False`。对齐上游轨迹时**必须使用排除 `dpsi_slip` 的锁定触地系位姿 `(p_td, psi_td)`**（即 `self.stance_pos_odom, self.stance_yaw_odom`，而非含滑移的 `est.stance_yaw_odom`）：
   $$p_{\text{odom}} = p_{\text{base}}(t_{\text{obs}}) + R_z(\psi_{\text{base}}(t_{\text{obs}}))\, p_{\text{loc}}, \quad \psi_{\text{odom}} = \text{wrap}(\psi_{\text{base}}(t_{\text{obs}}) + \psi_{\text{loc}})$$

### 3.3 `path_utils.py` 薄辅助函数与统一三入口

在 `src/supermimic/planner/path_utils.py` 新增 2 个纯 NumPy 函数（不另建 `nav_adapter.py`）：
- **`local_trajectory_to_se2_path_np(waypoints, base_pos_odom, base_yaw_odom, *, fallback_yaw=None)`**：接收 `(M, 2)` 或 `(M, 3)` 的 `F_base(t_obs)` 局部航点（由调用方先完成相机/躯干外参变换），补全 2D 切线航向（段长 `< 0.05 m` 继承上一航向）并变换为连续里程计系 `SE2Path`（`v_ref` 内部占位填 `0.0`，绝不传给网络）。
- **`resample_ref_path_5d_np(path: SE2Path | None, p_td_xy, psi_td, *, s_cursor=0.0, lookahead_m=3.0, stop_req=False, p_mid_xy=None, mid_yaw=None)`**：复用 `resample_path_local_np` 核心切片逻辑输出 `(12, 5) float32`；当 `stop_req=True` 或 `path is None` 时全部 12 行置为当前中点停驻位姿且 `[:, 4] = 1.0`。

`HybridFootstepPlanner` 与 `FootstepGoalSource` 统一暴露三入口（均内部转为 `self._path: SE2Path`）：
1. **`set_path(path, ...)`**：有图全局 `SE2Path`，`_path_expire_t = None`，`_stop_req = False`。
2. **`set_local_trajectory(waypoints, *, t_obs, is_terminal=False, stop_req=False, timeout_s=2.0)`**：查 `estimator.lookup_base_pose(t_obs)` 转为里程计 `SE2Path` 后调 `set_path(..., reset_state=False)`（平滑重映射 `s_cursor` 不复位步态记忆与 `h`），刷新 `_path_expire_t = t_now + timeout_s`。两帧上游间隔（`1–5 Hz`）内机器人前进自动推进 `s_cursor` 消耗前段，不原地追旧点。
3. **`set_local_subgoal(xy, *, yaw=None, t_obs, stop_on_arrival=True, timeout_s=2.0)`**：裁剪距离 `<= 4.0 m`，若 `yaw=None` 则指向目标（`< 0.45 m` 保持当前航向），构造从当前基座到子目标的 2 点局部轨迹，直接复用 `set_local_trajectory(..., is_terminal=stop_on_arrival)`（近场避障全交由视觉 Teacher + `DCM-ESDF QP`）。
4. **Watchdog**：当存在 `_path_expire_t` 且 `t_now > _path_expire_t`（默认 `2.0 s`）时，自动置 `_stop_req = True`，触发安全 1–2 步收步进 `MODE_DS_STOP`（绝不凌空切停）。

---

## 4. 极简网络架构与运行期全量接线

### 4.1 `EgoFootstepSamplerNet` 空间+线性融合网络（`~296.7k` 部署参数）

更新 `src/supermimic/policy/ego_footstep_net.py` 与 `src/supermimic/planner/ego_sampler_np.py`（`opset=17`, `ir_version <= 9`, 动态 `batch` 轴）：

| 索引 & 方向 | 名称 | 形状 | 说明（保持原 6 输入顺序不变） |
|---|---|---|---|
| 输入 0 | `local_grid` | `(B, 4, 64, 64)` | `[occ_low, occ_body, esdf_norm, vis_conf]` |
| 输入 1 | `obs_state` | `(B, 34)` 或 `(B, 40)` | 机载可观测状态（可选尾接 `xi_hat[0:6]`） |
| 输入 2 | `local_ref_path` | `(B, 12, 5)` | `F_stance_td` 下 `[x, y, cos_psi, sin_psi, is_terminal]`（原地替换 `ego_intent`） |
| 输入 3 | `step_delta` | `(B, 3)` | 换脚步移 `[dx, dy, dpsi]`；步中重规划填 `0` |
| 输入 4 | `prev_plan_shifted` | `(B, 28)` | 上一拍实际选中执行的前 4 步链式相对步序 + 掩码 |
| 输入 5 | `h_prev` | `(B, 128)` | GRU 隐状态 |
| 输出 0–1 | `raw_output`, `h_next` | `(B, 166)`, `(B, 128)` | `M=3 × K=6` 候选步 + `first_swing_logit`，结构不变 |

- **内部第 5 通道 `PathHeatmapSplat`（无参数，PyTorch / ONNX / NumPy 逐算子等价）**：
  常量格心 `cell_xy (1, 64, 64, 2)` 覆盖 `[-1.00, +3.48] × [-2.24, +2.24] m`。将 `local_ref_path[..., :2]` 视为 11 条线段 $(A_k, B_k)$，$v_k = B_k - A_k$，$L_k^2 = \|v_k\|_2^2 + 10^{-8}$：
  $$\alpha_{ij,k} = \operatorname{clip}\!\left(\frac{(q_{ij} - A_k) \cdot v_k}{L_k^2},\; 0,\; 1\right),\quad \text{path\_heat}(i,j) = \exp\!\left(-\frac{\min_{0 \le k < 11}\|(q_{ij} - A_k) - \alpha_{ij,k} v_k\|_2^2}{2 \sigma_{\text{heat}}^2}\right)$$
  取 $\sigma_{\text{heat}} = 0.12\text{ m}$，拼接成 `(B, 5, 64, 64)` 送入 2D-CNN。纯广播加减乘+裁剪+`min`+`exp`，NumPy 实测 `< 0.08 ms`。**严禁在渲染前硬裁剪栅格外航点**，避免扭曲穿障斜率。
- **精确参数表（`obs_dim = 40`）**：
  - `GridEncoder`（**`97,848`**）：`5 -> 16 -> 32 -> 48 -> 64`（`k=3, s=2, p=1` + SiLU）→ CoordConv `66 -> 24`（`1×1`）→ `Linear(384, 128)`；
  - `PathEncoder`（**`3,904`**）：`local_ref_path.reshape(B, 60) -> Linear(60, 64) + SiLU`（极简单层，免手写 NumPy `Conv1d`）；
  - `StateEncoder`（**`8,768`** @ `40-D`，`8,384` @ `34-D`）：`cat(obs_state, step_delta, prev_plan_shifted)`（`71-D` @ `40-D`）→ `Linear(71, 64) + SiLU -> Linear(64, 64) + SiLU`；
  - `GRUCell(256, 128)`（**`148,224`**）+ `OutputHead`（**`37,926`**）：部署权重总计 **`296,670`（`~296.7k`，较原 `268,686` 仅增 `+10.4%`）**；训练专用 `blind_occ`（`66,048`）导出剥离。
- **机载实时性**：纯 NumPy 采样器 `< 1.70 ms` + `LocalEgoGridBuilder` `< 0.35 ms` + `LandabilityHead (B=3)` `< 0.12 ms` + `DCMFootstepQP (N=4)` `< 0.50 ms` ≈ **`2.7–2.8 ms`**（`HOLD_STEP` `< 0.05 ms`）。

### 4.2 `HybridFootstepPlanner` 与 `FootstepGoalSource` 全量接线改造（修复全部核查冲突）

1. **彻底删净 `ego_intent` 与双轨状态**：删除 `_ego_intent`、`_committed_ego_intent`、`_synthesize_ego_virtual_path`（`:1552-1672`）、`_check_intent_jump_trigger`（`:1703-1729`）及 `FootstepGoalSource.set_ego_velocity_intent`。
2. **修复全部 Teacher / ESDF 门控**：
   - `teacher_active`（`:4044`）、`choose_initial_swing_mode`（`:2365, 2384`）及 DS-stop 启动（`:3758, 3777`）统一改为 `self.teacher is not None and self._path is not None and not force_astar`；
   - **关键修复**：`_solve_qp_with_cop_retry`（`:3160`）原写死 `esdf = self._teacher_esdf if self._ego_intent is not None else None`，改为 `esdf = self._teacher_esdf if self.teacher is not None else None`，确保有图/无图模式均启用静态双 ESDF 约束；
   - `_rank_obstacles_by_corridor_threat`（`:1388`）直接按 `self._path` / `path_wp` 切线方向排序，不再读 `_ego_intent`。
3. **修复全向“原地转向”被误杀 Bug**：原代码靠 `has_near_low_v = np.any(path_wp[:4, 4] <= 0.05)`（`:4471`）关闭 `prefer_bypass_over_stop`；去 `v_ref` 后 `_coerce_se2_path` 默认填 `0.50`，导致所有原地转向因 `disp_m < 0.14 m` 被 `_rank_sampler_modes`（`:2985-2990`）与非推进拦截（`:4732-4761`）全部否决。改造后显式判定 `is_stationary_turn`（`self._path.is_stationary` 或近 `1.5 m` 局部航点位移 `< 0.15 m` 且偏航变化 `> 0.15 rad`），期间关闭 `prefer_bypass_over_stop` 与平移动作非推进否决。
4. **统一停驻与 `closing_snap` 判定**：将 `:3667, :4092, :4290, :4782` 统一至 `self._stop_req` 与 `self._path` 末端标记（仅当 `self._stop_req` 或近 `1.5 m` 内存在 `is_terminal > 0.5` 且距末点 `< 0.45 m` 时允许 `closing_snap` 与停驻；步中置 `stop_req` 仍走安全 1–2 步收步，绝不凌空切 `DS-stop`）。
5. **事件触发 Trigger #3 升级为 `_check_path_jump_trigger()`**：相对上一承诺拍已对齐的 `local_ref_path`，若 `stop_req` 翻转、近 `1.5 m` `is_terminal` 翻转、或前 6 个航点平均位置偏移 `> 0.35 m` / 平均偏航跳变 `> 25°`，触发步中重规划并清零 QP `w_prev`。
6. **DS-Stop 双行启动**：`_teacher_startup`（`:2231`）对 Row 1 同步调用 `shift_ego_grid` 与 `shift_ref_path_np`。

---

## 5. 训练管线改造：场景分布、`50/50` 解耦参考线与无速度 PPO

### 5.1 轨迹族、场地扩展与 `path_safe` 抽稀（`src/supermimic/envs/ego_clutter_generator.py`）

保持纯圆柱原语（`N_max = 40`、净宽 `>= 0.88 m`、低矮柱 `h ∈ [0.12, 0.19] m < 0.20 m`）：
- **轨迹配比**：**`75%` 前向多障碍穿行与停驻**（覆盖 6 类现有布局，并按需拉大 `corridor_path` 目标横向偏置及 `_walled_box_corridor` 弯折角以涵盖弧线/S 弯/折角急弯 + 终端停驻）+ **`25%` 实用全向 SE(2) 专项**（原地转向 `~10%`、`±[45°, 150°]`；短程侧移 `~8%`、`0.5–1.5 m`；短程倒退 `~7%`、`0.6–1.6 m`）。
- **两项必改场地修复**：
  1. 将 `FIELD_MIN` 从 `(0.0, -4.0)` 扩展至 **`(-3.0, -4.5)`**，确保 `-X` 倒退 `1.6 m`（`x = -0.6`）不触发 `corridor_path` 负索引越界；全向专项在出生区 `>= 1.2 m` 外配置稀疏侧/后方高低圆柱，匹配倒装 Mid-360 360° 避障；
  2. `cylinder_layout()` 与 `LayoutPrefetcher` 同步输出抽稀重采样至 **`<= 32` 节点**的 `path_safe`（避免 `0.20 m` 栅格路径 68–95 节点撑爆 GPU 32 节点定长表）。

### 5.2 极简 `50/50` 解耦参考线构造（BC 与 RL 同步）

> **标签解耦铁律**：BC 示范真值 `steps_gt` 与 RL 奖励/进度始终锚定真实无碰撞 `path_safe`；仅喂给网络的 `local_ref_path` 按下表构造（无需 `ref_tier` 标志、无需 GPU 8 帧历史环缓冲、无需额外课程）：

- **`50%` 精准 `path_safe`（含轻度连续扰动）**：全向专项严格保持精准无扰动 `path_safe`；前向路径以连续概率叠轻微平移偏移 `±0.20 m`、偏航抖动 `±12°` 与随机前瞻截断 `[1.8, 3.0] m`（几何上直接等价于 `100–400 ms` 异步延迟与漂移）。
- **`50%` 粗直连穿障线**：忽略中间障碍，从当前位姿直连前方 `3.0 m` 处 `path_safe` 锚点并切线补全航向，**刻意穿过路径上的低矮柱、高柱与动态柱**，逼迫网络结合第 5 通道热图与占据栅格主动绕障。

### 5.3 Stage 1 `collect` & `bc`（`src/supermimic/training/ego_imitation.py`）

- **`collect`**：删除 `vel_heading_cmd`；直接用 `path_safe`（仅在内部构造带名义巡航速度的 `SE2Path` 供离线 A* 启发式使用，不进入数据集与网络）驱动 `HybridFootstepPlanner(use_sampler=False, astar_horizon_steps=6)` 采集 `8–16` 步序列（含 `~15%` 步中重规划拍与 `~15%` 末段停步编码拍），写入 `local_ref_path (12, 5)` 替代 `ego_intent`。
- **`bc`**：保持已验证有效的校准复合 WTA 损失、`blind_occ` 重建与 `prev_plan_shifted` dropout；仅增轻度航点微扰（非全向/非终端航点坐标 `±0.015 m`、偏航 `±0.03 rad`）。

### 5.4 Stage 2 全 GPU 零同步 Recurrent PPO（`ego_grid_torch.py`, `ego_ppo.py`, `ego_physical_rollout.py`, `train_ego_footstep_teacher.{py,sh}`）

1. **网络前向与快路径对齐**：
   - `ego_grid_torch.py` 用 `shift_ref_path_torch` 替换 `shift_ego_intent_torch`，并新增向量化 GPU `path_safe` 游标与 `[s_cursor, s_cursor + 3.0 m]` 切片器（含全向 `50/50` 穿障构造）。
   - `ego_ppo.py`：在 `EgoRolloutBatch`、`forward_ego_step_torch`、**`_encode_ego_features`（`type(actor) is EgoFootstepSamplerNet` 快路径）** 与 `_rollout_recurrent_sequence` 中用 `local_ref_path` 原地替换 `ego_intent`；删除 legacy `Decision/RolloutTeacher/ppo_update`（`:1318-1479`）。
   - **`EGO_PRIV_STATE_DIM` 维持 `32` 不变**：仅将 `[5]` 改为沿 `path_safe` 的归一化剩余进展 `s_rem / max(s_total, 1e-3)`，`[6:8]` 改为 `F_stance` 下指向 `path_safe` 前方 `1.5 m` 安全点的单位方位 `(cos, sin)`，其余 `[0:5]` 与 `[8:32]`（最近 4 根圆柱）不变。
2. **极简无速度 RL 奖励（只改 2 项，其余 100% 复用）**：
   彻底删除 `speed_t`、`r_vel_track`、`r_corridor_lat`、世界 `+X` `r_heading_align`（及速度课程相关 CLI 参数与 `speed_target_mean` 指标）；只保留密度课程，任务奖励仅更新以下 2 项：
   - **沿 `path_safe` 的广义 SE(2) 推进奖**（含原地转向 `0.5*|Δψ|`，物理安全软饱和 `v_sat = 0.75 m/s`）：
     $$r_{\text{progress}, t} = 4.5 \cdot \min\!\big(\max(\Delta s_{\text{safe}, t}, 0),\; 0.75 \cdot \Delta t\big) \cdot \mathbb{I}[\neg \text{env\_done}] \cdot \text{active}$$
   - **连续全向净空门控轨迹贴合**：同时取低矮柱足部净空 `foot_clr` 与高柱躯干净空 `body_clr`（修复原代码只看高柱导致绕行低矮柱时 `g_clr = 1.0` 受罚的漏洞）：
     $$g_{\text{clr}} = \operatorname{clip}\!\left(\frac{\min(\text{foot\_clr},\; \text{body\_clr})}{0.25},\; 0.2,\; 1.0\right), \quad r_{\text{track}, t} = -\Delta t \cdot g_{\text{clr}} \cdot (1.2\, e_{\text{lat}}^2 + 0.8\, e_\psi^2)$$
   - **直接复用现有项**：现有触地拍偏航震荡惩罚 `r_yaw_osc`（`ego_physical_rollout.py:1501-1515`）、现有终端到达/停驻奖励 `r_goal`（`:2312-2322`，推广至所有含终端路径，停驻完成额外一次性奖励）、现行停滞惩罚（对原地转向/近终点免罚）、`r_clearance_phys`、`r_contact`、`r_fall`、`r_clearance_plan`、`r_landability`、`r_kinematic_overshoot` 与 `KL-to-BC`。

---

## 6. 分阶段实施里程碑（`M-Path-0` ~ `M-Path-4`）

| 里程碑 | 核心改造与交付物 | 涉及文件 | 验收标准 |
|---|---|---|---|
| **`M-Path-0`**<br>*契约、环缓冲与薄接口* | ① `ego_sampler_np.py` 锁定 `EGO_PATH_*`、`EGO_WEIGHT_SCHEMA=2`、`shift_ref_path_np`；<br>② `stance_estimator.py` 补 `base_pos/yaw_odom` 与 50 Hz 降采样 `1.5 s` 位姿环缓冲；<br>③ `path_utils.py` 增 `local_trajectory_to_se2_path_np` 与 `resample_ref_path_5d_np` | `src/supermimic/planner/ego_sampler_np.py`<br>`src/supermimic/planner/path_utils.py`<br>`src/supermimic/planner/__init__.py`<br>`src/supermimic/deploy/stance_estimator.py`<br>`tests/test_nav_path_utils.py` *(新增)* | ① AST 零重依赖隔离通过；<br>② 50/500 Hz 下 `1.5 s` 回溯插值误差 `< 1e-4 m`，2D/SE(2)/原地转/停步编码全过 |
| **`M-Path-1`**<br>*网络、接线与清遗留* | ① `ego_footstep_net.py` & `ego_sampler_np.py` 实现 `PathHeatmapSplat` + `Linear(60,64)` + `GRUCell(256,128)` 与 schema v2 ONNX/NPZ 导出；<br>② `hybrid_planner.py` 与 `deploy/core.py` 删净 `ego_intent` 旁路，接入统一 `SE2Path` 三入口、QP `DualESDF`、原地转向免误杀、`_check_path_jump_trigger` 与 Watchdog | `src/supermimic/policy/ego_footstep_net.py`<br>`src/supermimic/planner/ego_sampler_np.py`<br>`src/supermimic/planner/hybrid_planner.py`<br>`src/supermimic/deploy/core.py`<br>`tests/test_ego_teacher_phase2.py`<br>`tests/test_ego_planner_stability.py` | ① PyTorch / ONNX (`ir<=9`) / NumPy 3 步循环误差 `< 1e-5`；<br>② 原地转向不触发 `nonprogress`、Watchdog `>2 s` 安全进 `DS-stop`；<br>③ v1.1 `path_suite` 零回归 |
| **`M-Path-2`**<br>*全向场景与 Stage 1* | ① `ego_clutter_generator.py` 扩展 `FIELD_MIN=(-3.0,-4.5)`、75/25 场景与 `<=32` 节点 `path_safe`；<br>② `ego_imitation.py` 删除 `vel_heading_cmd`，实现 `50/50` 参考线构造与 `collect+bc` | `src/supermimic/envs/ego_clutter_generator.py`<br>`src/supermimic/training/ego_imitation.py`<br>`tests/test_ego_teacher_phase2.py` | ① 倒退/侧移/原地转合法无越界；<br>② CPU 1-step `collect+bc` 烟测无 NaN、梯度流经 `PathHeatmapSplat` 与 `PathEncoder` |
| **`M-Path-3`**<br>*无速度全 GPU PPO* | ① `ego_grid_torch.py` 实现 `shift_ref_path_torch` 与 GPU 路径切片器；<br>② `ego_ppo.py` 更新 `_encode_ego_features` 等快慢路径，删 legacy API，`priv_dim` 保持 `32`；<br>③ `ego_physical_rollout.py` & `train_ego_footstep_teacher.{py,sh}` 落地无速度 2 项任务奖励并清理全部 `--speed-*` 参数 | `src/supermimic/envs/ego_grid_torch.py`<br>`src/supermimic/training/ego_ppo.py`<br>`src/supermimic/training/ego_physical_rollout.py`<br>`scripts/train/train_ego_footstep_teacher.{py,sh}`<br>`tests/test_ego_teacher_gpu.py` | ① CUDA `set_sync_debug_mode("error")` 严格零同步；<br>② `D_KL(actor||ref)==0`；<br>③ CPU/GPU `collect+bc+rl+export` 端到端烟测全过 |
| **`M-Path-4`**<br>*长程随机森林 `sim2sim` 与正式训练* | ① `sim2sim.py` 清理旧三栖套件，落地单一 `30 × 30 m` `ego_random_forest`（`180 s`、RealG1 + 模拟干扰默认开启、脚背 IMU 默认关闭），`train_ego_footstep_teacher.sh` 恢复为 3 阶段并新增 `scripts/deploy/eval_ego_footstep.sh`；<br>② 双卡 RTX 4090 正式训练（`2000` 序列 → `4000` upd BC → `450` upd RL）与 1 kHz 门禁验收 | `scripts/deploy/sim2sim.py`<br>`scripts/deploy/eval_ego_footstep.sh`<br>`scripts/train/train_ego_footstep_teacher.sh`<br>`tests/test_ego_planner_stability.py` | 通过 **§7 量化退出门禁**，全仓库测试 100% PASSED，`ruff check` 0 错误 |

---

## 7. 单一长程随机森林 `sim2sim.py` 验证基准（`D7`）

训练脚本 `scripts/train/train_ego_footstep_teacher.sh` 仅保留 3 个训练阶段（`collect` → `bc` → `rl` + 导出），`sim2sim` 评测解耦为独立一键入口 `scripts/deploy/eval_ego_footstep.sh`（默认 `8` 回合 / `8` workers，调用 `scripts/deploy/sim2sim.py --cmd footstep --footstep-planner hybrid --footstep-ego-suite`）：

- **单一长程随机森林场景 `ego_random_forest`（`180 s` 超时上限）**：
  - **场地、两阶段直线行进与随机终点朝向**：`30 × 30 m` 森林（`x ∈ [-2, 28] m, y ∈ [-15, 15] m`），起点 `(0, 0)`、终点 `(26, 0)`，并按 `(seed, trial)` 随机采样终点目标朝向 `goal_yaw ∈ [-π, π)`。行进阶段规划器仅接收起点指向终点的直线 `SE2Path`（`v_ref = 0`、`yaw = 0`、`is_terminal = True`），不提供离线 A* 绕障参考线；换脚时以全局定位位姿刚体对齐到里程计系 `odom`。抵达终点 `<= 0.50 m` 后切换至原地转向 `SE2Path`（`stationary_yaw_scale = 0.5`）对准 `goal_yaw` 并稳定收步停驻。
  - **高密度随机静态+动态圆柱**：每个 `(seed, trial)` 生成独立可通行场景，包含 `180` 根静态柱（最小净距 `>= 0.85 m`，起终点留安全区）与 `30` 根动态柱（`linear_patrol` / `stop_and_go`，速度 `[0.20, 0.55] m/s`）；圆柱半径 `r ∈ [0.08, 0.30] m`，高度分层随机（`30%` 低矮柱 `[0.12, 0.20] m` + `70%` 中高柱 `[0.30, 1.80] m`），经静态柱栅格 BFS 连通性校验。
- **RealG1 + 模拟干扰（`--footstep-ego-suite` 自动默认开启）**：
  - Unitree G1 29-DoF MJCF + `waist-coupling` + `uniform_8mm` 粗糙地面（`condim=6`、`rough_bounds=((13.0, 0.0), 16.0, 16.0)`）+ 头部双传感器退化 `ego-sensor-dr`；
  - 关闭空间摩擦块（`friction_patches = "none"`），全回合（含 `trial 0`）启用随机化：地面摩擦 `μ ∈ [0.50, 1.20]`、控制延迟 `{0, 5, 10, 15, 20} ms`、`kp_scale ∈ [0.85, 1.15]`、躯干附加质量 `[0.0, 1.8] kg`、初始姿态/关节扰动；
  - **脚背 IMU 开关**：提供 `--footstep-dorsal-imu` / `--no-footstep-dorsal-imu`（及脚本环境变量 `DORSAL_IMU=0|1`），**默认关闭**。
- **完赛与安全性判据**：`180 s` 内到达终点 `(26, 0)` 附近 `<= 0.50 m`、朝向误差 `<= 15°` 且稳态停驻（中途遇动态柱停步避让及终点朝向未对准均不提前结束回合），全程无出界、`0` 跌倒、`0` 安全中止、`0` 交叉腿、`0` 物理接触碰撞；主规划全链单核延迟 `< 2.8 ms`（`HOLD_STEP < 0.05 ms`），全量单测 `100% PASSED` & `ruff check` `0` 错误。

---

## 8. 关键工程防坑清单

1. **权重 Schema 与旧版拦截**：`EGO_WEIGHT_SCHEMA = 2`，ONNX 元数据写入 `"contract": "local_ref_path_12x5"`；`load_npz` 遇 `schema != 2` 立刻报错。
2. **500 Hz 降采样与滑移系隔离**：`StanceStateEstimator` 环缓冲必须按 `>= 0.02 s` 降采样写入否则 500 Hz 下 128 槽仅覆盖 `0.256 s`；轨迹对齐必须用未含 `dpsi_slip` 的锁定触地系 `(p_td, psi_td)`，且 `t_obs` 与 `t_now` 严禁混用 wall-clock 与 sim-clock。
3. **原地转向免误杀 & QP ESDF 门控**：不可再靠 `v_ref <= 0.05` 判断原地转向，必须显式判断路径几何 `is_stationary_turn`；同时必须移除 QP 对 `_ego_intent` 的 ESDF 启用门控（`hybrid_planner.py:3160`）。
4. **`PathHeatmapSplat` 严禁预裁剪**：栅格外航点由连续线段解析距离自然衰减，裁剪会扭曲方向斜率。
5. **`ego_ppo` 快路径与零同步**：`ego_ppo.py` 的 `_encode_ego_features` 与 `_rollout_recurrent_sequence` 必须同步切换到 `local_ref_path`；`collect_physics_gpu` 热循环严禁 `.item()` / `.cpu()`。
6. **有图/无图定位源隔离**：`sim2sim.py` 与实机桥接在有图全局路径模式下必须用全局定位位姿查路径，禁止把长期漂移的腿式里程计直接当作世界系位姿。
