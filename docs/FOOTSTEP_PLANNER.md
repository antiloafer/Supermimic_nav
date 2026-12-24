# 离散步态规划与落脚点跟踪设计（Footstep-Walk & Local Planner）

> 中文概览见 [README.md](../README.md)。English overview: [README_EN.md](../README_EN.md)。Ego-Vision v3.1 主部署规划器设计见 [EGO_VISION_PATH_PLANNER_DESIGN.md](EGO_VISION_PATH_PLANNER_DESIGN.md)。

> **状态提示**：本子系统为 `footstep-main` 主线基线文档。策略训练脚本（默认仅 WM 热启动自 `e11c_0220000`）、ONNX IR 9 导出、纯 NumPy 机载规划器（主路径 `EgoPathFootstepPlanner` + 对照基线 `HierarchicalFootstepPlanner` / `HybridFootstepPlanner`）、双模支撑脚估计器、`FootstepGoalSource`、`g1_bridge` v2 可选足背 IMU 64 槽环形缓冲通道、`scripts/deploy/sim2sim.py --cmd footstep`（内部 `footstep_gate` 1 kHz torque-PD 评测）、`scripts/render_imagination.py` 离散落脚点想象渲染及 Studio 可视化均已集成；`scripts/deploy/bridge/g1_runner_bridge.py` 真机 `--mode footstep` 接入将作为独立任务推进（详见 [SIM2REAL_TOUCHDOWN_TODO.md](SIM2REAL_TOUCHDOWN_TODO.md)）。

---

## 1. 锁定几何常量与坐标系契约

以纯 NumPy 模块 `src/supermimic/planner/types.py` 为**单一事实源**（所有 `G1_*` 常量与 `clamp_*` 辅助函数亦由 `supermimic.planner` 重新导出），训练端（`src/supermimic/envs/footstep_sampler.py` 直接导入）、规划端（`src/supermimic/planner/`）与部署估计端（`src/supermimic/deploy/stance_estimator.py`）严格共享以下常量（PyTorch FK 与纯 NumPy FK 对齐误差 `< 1e-12` float64 / `< 1e-6` float32）：

| 常量 | 数值 / 定义 | 说明 |
|---|---|---|
| `SOLE_OFFSETS` | heel `(-0.04, 0, -0.035)`<br>center `(+0.04, 0, -0.035)`<br>toe `(+0.12, 0, -0.035)` m | `ankle_roll_link` 局部系下的 3 个标准足底关键点 |
| `SOLE_CENTER_OFFSET` | `(0.04, 0.0, -0.035)` m | 标准支撑脚原点 |
| `SOLE_RECT_CORNERS_LOCAL` | `x in [-0.08, +0.08]`，`y in [-0.035, +0.035]` m | 相对 `SOLE_CENTER_OFFSET` 的足底支撑矩形（定义于 `terminal_stance.py`，由 `supermimic.planner` 重新导出） |
| `STAND_PELVIS_Z` / `G1_COM_HEIGHT` | `0.757 m` | 3D-LIPM 标称质心高度（`G1_COM_HEIGHT` 在 `types.py`；`STAND_PELVIS_Z` 在 `stance_estimator.py`） |
| `G1_OMEGA_0` | `sqrt(9.81 / 0.757) ≈ 3.5999 rad/s`（`3.59986790`） | 3D-LIPM 自然频率 |
| `G1_NOMINAL_STANCE_WIDTH` / `NOMINAL_STANCE_WIDTH` | `0.24 m` | 标称双脚横向间距（`NOMINAL_STANCE_WIDTH` 为 `footstep_sampler.py` 别名） |
| 航向角 `psi` | `atan2(2*(w*z + x*y), 1 - 2*(y^2 + z^2))` | 单位四元数 `q_wxyz = (w, x, y, z)` |
| 支撑脚航向系 `F_stance` | 原点 = 实时支撑足底中心 `p_stance_sole`<br>`+Z = (0, 0, 1)`，`+X = (cos(psi_stance), sin(psi_stance), 0)` | 重力调平的局部坐标系 |

---

## 2. 17-D 离散落脚点指令 `g_step`

`g_step` **不含任何连续机体速度变量**，直接描述当前一步与下一步的离散落脚几何与时间进度：

| 切片 | 名称 | 维度 | 归一化除数 `FOOTSTEP_CMD_SCALE` | 语义说明 |
|---|---|---:|---|---|
| `[0:3]` | `e_mode` | 3 | `(1.0, 1.0, 1.0)` | `[1,0,0]` 左摆（右脚为 `F_stance`）；`[0,1,0]` 右摆（左脚为 `F_stance`）；`[0,0,1]` `DS-stop`（双支撑停驻，左脚为 `F_stance`） |
| `[3:8]` | `u_1` | 5 | `(0.5, 0.5, 0.25, 1.0, 1.0)` | `F_stance` 中的第一步目标 `[dx1, dy1, dz1, cos(dpsi1), sin(dpsi1)]`（`DS-stop` 时为右足底在 `F_L` 中的目标） |
| `[8:11]` | `timing` | 3 | `(1.0, 1.0, 0.5)` | `[sin(pi * phi), cos(pi * phi), T_rem]`，`phi in [0, 1]`，`T_rem = (1 - phi) * T_1`（`DS-stop` 时 `phi = 1.0, T_rem = 0.0`） |
| `[11:17]` | `u_2` | 6 | `(0.5, 0.5, 0.25, 1.0, 1.0, 1.0)` | `F_{u1}` 中的第二步前瞻目标 `[dx2, dy2, dz2, cos(dpsi2), sin(dpsi2), stop_flag_2]`（`DS-stop` 时为 `[0.0, +0.24, 0.0, 1.0, 0.0, 1.0]`） |

训练与规划统一边界（单一事实源 `src/supermimic/planner/types.py`，由 `src/supermimic/envs/footstep_sampler.py` 直接导入共享）：
- `dx ∈ [-0.22, +0.38] m`（`G1_MAX_DX_BWD = 0.22`、`G1_MAX_DX_FWD = 0.38`）；
- `|dy| ∈ [0.15, 0.36] m`（`G1_MIN_LATERAL_Y = G1_MIN_ANTI_CROSSOVER_Y = 0.15`、`G1_MAX_LATERAL_Y = 0.36`），并在落脚系 `F_land` 下同步满足反向防交叉 `>= 0.15 m`；
- 非对称转向 `sign_y * dpsi ∈ [-0.22, +0.45] rad`（`G1_MAX_DPSI_INWARD = 0.22`、`G1_MAX_DPSI_OUTWARD = 0.45`，其中 `sign_y = +1` 左摆 / `-1` 右摆）；
- 耦合可达椭球 `<= 1.35`（`G1_ELLIPSOID_LIMIT = 1.35`）；
- 摆动速度上限 `G1_V_SWING_MAX = 1.10 m/s`（训练端别名 `V_SWING_MAX`）、单步周期 `T_k ∈ [0.30, 0.55] s`（`G1_STEP_T_MIN` / `G1_STEP_T_MAX`）、途中重目标扰动上限 `G1_RETARGET_PERT_CAP = 0.14 m`、`G1_RETARGET_PHI_MAX = 0.65`（`RETARGET_PHI_MAX`）、`G1_FREEZE_PHI_LOCK = 0.70`（`FREEZE_PHI_LOCK`）、终态双足错步 `G1_DS_MAX_STAGGER_X = 0.08 m`。
- 规划/部署侧投影函数 `clamp_u1_local_np` / `clamp_g_step_u1_bounds_np` 与训练侧无分支 `_project_rel_step_feasible` 一致执行支撑系框限、非对称偏航、落脚系反向防交叉与椭球收缩。

---

## 3. 纯 NumPy 机载分层局部规划器（`src/supermimic/planner/`）

整个 `supermimic.planner` 包**零 PyTorch / mjlab / MuJoCo / SciPy 导入**（仅使用 Python 标准库与 `numpy`），可直接部署在 G1 机载 PC2（Orin NX）；仅旧 `dcm_dcbf_qp.py` 在退化约束锥时惰性调用 `src/supermimic/_legacy_qp.py` 中的 `scipy.optimize.minimize(method="SLSQP")`（缺 SciPy 时返回 `None`）：

### 3.1 Anytime 时空 A*（`spatiotemporal_astar.py`）

- 运行目标频率：**10–20 Hz**，默认单次搜索预算 **`time_budget_ms = 0.85 ms`**（`horizon_steps = 5`，`min_expansions = 4`，`max_expansions = 220`），支持在 `HierarchicalFootstepPlanner` 中启用可选双缓冲后台线程 `async_astar`（默认 `False`）。
- 离散时间基元（`DEFAULT_PRIMITIVES`）：**106 个**零 OOD 向量化基元（由原 `0.14 m` 反向界下的 108 个基元在双向防交叉统一收紧至 `0.15 m` 后自动过滤得到）；摆动时长 `T_k ∈ {0.32, 0.42, 0.52} s`，双支撑停顿 `T_DS ∈ {0.05, 0.40} s`，无需引入连续速度指令即可表达加速、巡航、侧向绕行与停等让行。
- 双向防交叉腿与运动学检查（`check_step_kinematics`）：直接复用 `planner/types.py` 统一常量（`dx ∈ [-0.22, +0.38] m`、`|dy| ∈ [0.15, 0.36] m`、非对称 `sign_y * dpsi ∈ [-0.22, +0.45] rad`、耦合可达椭球 `<= 1.35`、`V_SWING_MAX = 1.10 m/s`），在支撑脚 `F_stance` 与落脚点 `F_land` 两个航向系下同时要求 `>= 0.15 m` 侧向净空（含 `1e-6` 边界容差）。
- 1–2 步 3D-LIPM / DCM 可捕获性剪枝（`propagate_and_check_dcm_capture`）：含**精确有向双足底凸包 DS 驻留 DCM 传播**（`_oriented_ds_dwell_dcm`），拒绝在 `Conv(Sole_s, Sole_l)` 外不可捕获发散的双支撑驻留。
- 双包络时空动态避障（`check_dual_envelope_collision`）：同时检查足端/摆动弦地面包络与 `0.32 m` 半径上身圆柱包络。

### 3.2 4 步 DCM-Footstep 凸 QP + DCBF（`dcm_dcbf_qp.py`）

- 固定 `T_k` 与双支撑驻留 `T_DS` 的精确落地 3D-LIPM DCM 递推（`k = 1..N-1`，0 基索引；`xi_td[0] = xi_td1` 为 `p_1` 落地时刻 DCM，`xi_td[N-1]` 为 `p_N` 落地时刻 DCM）：
  `xi_td[k] = p[k-1] + exp(omega_0 * (T[k] + T_DS[k-1])) * (xi_td[k-1] - p[k-1])`
  并采用**后向归一化仿射映射**（`_build_dcm_matrices`，缩放因子 `s_m = exp(-omega_0 * sum_{j=0}^{m-1} (T_{j+1} + T_DS_j)) <= 1.0`，矩阵元素满足 `|entry| <= 1.0`）消除指数增长带来的 Hessian 病态；末端双支撑捕获约束 `xi_td_N ∈ Conv(p_{N-1}, p_N)`（精确中点等式 + 松弛双足多边形回退），运动学半空间对齐前向 `y_min = 0.151 m` 与落脚系 `F_land` 反向防交叉 **`rev_lim = -0.151 m`**。
- 线性化离散时间控制障碍函数（DCBF）动态避障约束：
  `h_{k+1}(p_{k+1}) >= (1 - gamma) * h_k(p_k)` 且 `h_k(p_k) >= 0`。
- 求解器：零空间等式消元 + 纯 NumPy Goldfarb-Idnani 对偶有效集凸 QP（8 变量下核心求解约 `0.05–0.25 ms`、`DCMFootstepQP` 封装 `< 2 ms`），退化约束锥自动惰性回退 `src/supermimic/_legacy_qp.py` 中的 `scipy.optimize.minimize(method="SLSQP")`。
- **紧急兜底（`compute_capture_stop_fallback`）**：QP 不可行时立即生成 2 步 Capture-Stop（`u_1 = free_space_proj(xi_td1)`，`u_2 = DS-stop`）。
- **顶层封装**：`HierarchicalFootstepPlanner`（`astar_period_s = 0.08 s`，可选 `async_astar = False`）串联 `HybridGoalAnchor` + `SpatiotemporalFootstepAStar` + `DCMFootstepQP` + `MidSwingTargetLock`，含收步吸附 `closing_snap_steps`（门控 **`zmp_td >= 0.0`**，确保落地 DCM 位于有向双足底凸包 `Conv(Sole_L, Sole_R)` 内），输出标准 17-D `g_step`。

### 3.3 操作末端站姿与混合目标锚点（`terminal_stance.py`）

- `compute_manipulation_terminal_stance`：在 G1 逆可达集内求解最优错步双脚终态 `(p_L*, psi_L*, p_R*, psi_R*)`（默认错步限幅 **`stagger_x ∈ [0.06, 0.08] m`**，`G1_DS_MAX_STAGGER_X = 0.08 m`，双向防交叉继承 `G1_MIN_ANTI_CROSSOVER_Y = 0.15 m`），联合校验：
  - 8 顶点双足 ZMP 支撑多边形裕度（`dual_foot_zmp_margin`）；
  - 腰部菱形耦合包络 `|roll| + 1.4 |pitch| <= 0.95`（盒限 `±0.52 rad`）；
  - 非对称髋滚转限位：左 `[-0.5236, +2.9671] rad`，右 `[-2.9671, +0.5236] rad`。
- `HybridGoalAnchor`：距目标 `<= 1.5 m` 时从 `FAST-LIO2` 局部里程计平滑切换至 D435i 自我中心视觉锚点；相对**原始视觉锁定点**执行自适应离群门控（`outlier_gate_m = 0.65 m` + `drift_gate_per_m = 0.08 * unobserved_travel_m`，避免 LIO 漂移导致合法视觉帧被拒识），并在近足盲区外支持 **3 帧一致视觉重定位**（`reloc_confirm_frames = 3`，`reloc_cluster_tol_m = 0.20 m`）；进入 `0.35 m` / `0.30 s` 近足盲区后冻结视觉更新，改由支撑脚 FK 递推。

---

## 4. 双模支撑脚估计器（`src/supermimic/deploy/stance_estimator.py`）

同样零 `torch` / `mjlab` / `mujoco` 依赖，内置精确 30-body G1 运动学与惯量模型（`g1_leg_fk_np` / `g1_full_fk_np` 及**单遍标量 FK** `_fast_single_fk_30`）及自动降级机制：

- **Mode A（零外设自动回退）**：500 Hz 广义动量 / `tau_est`（及可选 PD 残差）外力矩观测器 → 正则化最小二乘垂直 GRF `F_z`（`q_knee < 0.15 rad` 时自动加强 Tikhonov 阻尼 `jacobian_reg_sing` 至 **`5e-4`**，原 `0.06` 会致直膝 GRF 塌缩）→ 与足底 FK 高度/速度、骨盆 IMU 冲击做 **`dt` 缩放对数几率贝叶斯滤波**（`log_odds_decay_ref = 0.88` @ `log_odds_ref_dt = 0.02 s`）。
- **Mode B（1 kHz 双足背 6 轴 MEMS IMU 融合）**：支持严格单调时钟 `t_now` 透传（默认 `time.monotonic()`，仿真中可传仿真钟 `rob.d.time`），当 `foot_imu` 数据满足 `0.0 <= now_s - last_t_rx <= foot_imu_timeout_s (0.025 s)` 时自动激活，融合高通冲击包络（`hp_cutoff_hz = 25.0 Hz`）、ZUPT（`||gyro|| < 0.15 rad/s` 且 `|||acc|| - g| < 0.8 m/s^2`）、载荷门控（`F_z > 45.0 N`，拒识摆动期蹭地与 0 N 吊架悬空）、足背地面倾角调平 `R_tilt_foot` 与实时支撑脚偏航打滑积分 `dpsi_slip(t)`。
- **里程计高度与强制换脚**：采用对称泄漏高度更新 `z_odom`（`z_odom_leak = 0.85`、`z_odom_max_dev = 0.5 m`），并提供 `force_stance_foot` 接口供晚触地超时强制切脚。
- **内部 DCM 估计**：输出 `xi_hat = p_CoM_xy + v_CoM_xy / omega_0`（仅供规划器使用，不作为速度指令暴露给底层策略）。

关键默认参数（`StanceEstimatorCfg`）：`jacobian_reg_sing = 5e-4`、`contact_prob_on = 0.65`、`contact_prob_off = 0.35`、`momentum_ko = 60.0`、`impact_decay_tau = 0.035 s`、`com_vel_fusion_bw = 25.0`、`log_odds_decay_ref = 0.88`、`z_odom_leak = 0.85`。

### `FootstepGoalSource` 摆动保护（`src/supermimic/deploy/core.py`）

- 支持 `phi <= 0.65`（`G1_RETARGET_PHI_MAX`）内的收缩可达盒在线重规划（`v_swing_max = 1.10 m/s`、`max_retarget_pert = 0.14 m`、`T_1` 锁定）；
- 实时执行足背 IMU 偏航打滑反向补偿 `u_1 <- R_z(-dpsi_slip) u_1`：脚本队列模式在 `phi <= 0.70`、规划器模式在 `phi <= 0.65`（或初始锁定时）**始终**调用 `clamp_g_step_u1_bounds_np`（即使 `dpsi_slip == 0`）；规划器模式在 `0.65 < phi <= 0.70` 仅当 `|dpsi_slip| > 0` 时重投影，否则复用已锁定的 `_u1_hard_lock`；
- **`phi > 0.70`（`G1_FREEZE_PHI_LOCK`）硬件级严格冻结 `u_1`**，防止触地前目标跳变引发失稳；
- **晚触地等待与规范 DS 驻留**：触地载荷未确认前保持晚摆 **`phi = 0.98`**（而非 OOD `phi = 1.0`）且不提前置位 `_ds_dwell_active`，超时（`max_late_touchdown_s = 0.12 s`）调用 `force_stance_foot`；双支撑驻留对 **`T_DS >= 0.15 s`**（`ds_dwell_min_s`）输出规范 **`MODE_DS_STOP`**（`phi = 1.0, T_rem = 0.0`），对 `< 0.15 s` 的微驻留（如 `0.05 s`）在规划器与脚本队列模式下均直接跳过；
- **同 tick 换脚视觉帧对齐**：发生同 tick 支撑脚切换时，按 `pre_psi_td + pre_dpsi_slip` 将 `vis_obj_rel_stance` 从换脚前实时支撑系重投影至新落地系，消除近足盲区边界的过期视觉跳变。

---

## 5. C++ `g1_bridge` 可选足背 IMU UDP 报文协议

在 `scripts/deploy/bridge/g1_bridge.cpp` 中通过 `--foot-imu-port <PORT>` 开启（默认 `0` 关闭，完全向后兼容）。小端序固定 **56 字节**（8 字节对齐，定义于 [scripts/deploy/bridge/g1_bridge_shm.h](../scripts/deploy/bridge/g1_bridge_shm.h)）：

```c
typedef struct {
  uint32_t magic;         // G1B_FOOT_IMU_MAGIC = 0x47314649u ("G1FI")
  uint8_t  foot_id;       // 0 = 左足背, 1 = 右足背
  uint8_t  valid;         // 1 = 健康, 0 = 故障/无效
  uint16_t flags;         // 保留 (0)
  uint64_t seq;           // 发送端递增序号
  uint64_t timestamp_ns;  // 传感器时间戳 [ns]（为 0 时桥接自动填 CLOCK_MONOTONIC）
  float    gyro[3];       // 角速度 [rad/s]（ankle_roll_link 系, IEEE-754 float32）
  float    acc[3];        // 比力加速度 [m/s^2]（ankle_roll_link 系, IEEE-754 float32）
  uint32_t crc32;         // 可选 CRC32（0 = 跳过校验；否则为前 12 个 uint32 的 Crc32Core）
  uint32_t _pad;
} G1BFootImuPkt;          // sizeof == 56 bytes
```

共享内存协议已升级至 **`G1B_VERSION = 2u`**：`g1_bridge` 非阻塞读取（每次 `ppoll` 唤醒循环上限 `G1B_FOOT_IMU_MAX_PKTS_PER_TICK = 64` 包防阻塞），拒绝倒退/重复 `seq` 及严格倒退的非零 `timestamp_ns`（`seq` 推进时允许相同时间戳及 `0`；拒收计入 **`foot_imu_rx_ooo`** 与 `foot_imu_rx_bad`）；丢弃 `valid == 1` 且含非有限值的报文，对显式 `valid == 0` 故障报文将 NaN/Inf 数值字段清洗为 `0.0`（保留 `valid = 0`、`seq` 与 `timestamp_ns`）。在保留每脚独立单槽 seqlock（`foot_imu_seq[2]` / `foot_imu[2]`）与旧 2 计数器（`foot_imu_rx_ok` / `foot_imu_rx_bad`）的同时，新增每脚 **64 槽无锁环形缓冲**（**`G1B_FOOT_IMU_RING = 64`**，`foot_imu_ring_head[2]` / `foot_imu_ring[2][64]`，覆盖 64 ms @ 1 kHz，避免 50 Hz Python 读者丢帧）：

- **C 客户端（`scripts/deploy/bridge/g1_bridge_client.cpp`）**：新增 `g1b_foot_imu_ring_capacity`、`g1b_read_foot_imu_ring`、`g1b_foot_imu_counts_v2`（保留全部旧单槽/双计数器符号）。
- **Python 封装（`scripts/deploy/bridge/g1_bridge_io.py`）**：新增 `FOOT_IMU_RING = 64`、`Bridge.has_foot_imu_ring`、`Bridge.read_foot_imu_ring(foot, cur, out)`、`Bridge.foot_imu_counts_v2()`（对旧版 v1 `.so` 优雅降级：读取 ring 抛 `RuntimeError`，计数返回 `rx_ooo = 0`）。
- **重编提示**：由于 `G1B_VERSION` 升至 `2u`，在目标机/部署机上机前须重新执行 `bash scripts/deploy/bridge/build.sh /path/to/unitree_sdk2` 重编 `g1_bridge` 与 `libg1bridge_client.so`。

---

## 6. 策略训练、热启动与课程（`scripts/train/train_footstep_walk.sh`）

- **策略、Critic 与世界模型**：
  - `FootstepWalkPolicy`（`obs [1, 1395]` + `goal [1, 17]` → `action [1, 29]`，导出为 **ONNX IR 9**，无 `aux_contact_head` 泄漏）。
  - 特权 **213-D Twin LayerNorm `Critic`**（`71 + 17 + 41 + 84`，隐藏层 `(1024, 512, 256)`），输入 **`84-D e_step_priv`**（原 `12-D`；含 3 点 `amax` `c_soft` 与力臂搬运足底速度）与 `41-D xi`；采用每 minibatch EMA `target_critic`（`tau = 0.01`）与 `Smooth-L1`（`beta = 1.0`）损失。
  - 170-D `WorldModel` 保持任务无关：训练窗口升级至 **`k = 12`**（`0.24 s`，`AdamW wd = 1e-4`，双参数组 `backbone` / `heads` + 兼容旧 1 组 ckpt `--resume` 迁移）、`soft_clamp_vel`、可微 FK 足端损失（`w = 2.0`）、**梯度截断（`.detach()`）的 `FootContactHead`**（`75 -> 64 -> 64 -> 2`，`w = 0.5`，由原生 `mjSENS_CONTACT` 写入的 `env._sm_foot_contacts` 监督）；**解耦 `term_base` 终止头**（`TerminationHead` 仅以可观测 `root_height | root_tilt` 监督，`tilt_threshold = 0.36`，热启动保留 `term_head.scale`）+ 想象期解析终止（`footstep_td_miss` 与 `undesirable_body_contact`，经 `combine_termination_logits` 无抵消合并）。
  - 想象 rollout horizon 默认 **`36`**（`0.72 s`），默认启用**闭环预测足底 SE(2) 重锚定**（`ImagStep.step_footstep_closed_loop`）。
- **相关步态段采样器**：`90%` 相关步态段（**8 类 gait bout**，持续 `4–12` 步）+ `10%` i.i.d. `BOUT_MIXED_RANDOM` + **`enforce_step_feasibility`**（`dv <= 0.75 m/s`、DCM/摆动速自适应拉长 `t_dur ∈ [0.30, 0.55] s`、双向 `0.15 m` 防交叉与 `1.35` 椭球裁剪）。
- **热启动与默认配置（`RUN_NAME=footstep_walk_v3_2gpu`）**：
  - **仅 WM 热启动（默认，`--warmstart-wm-ckpt`）**：从通用 BONES-SEED mimic 基座 **`e11c_0220000`** 启动（自动依次探测 `downloads/e11c_0220000/ckpt_e11c_0220000.pt` 与 `deploy_artifacts/e11c_0220000/ckpt_e11c_0220000.pt`；执行 `133 -> 170` Layer-0 手术并补偿摩擦缩放 `0.5 * (0.50 / 0.45)`；新初始化 `FootstepWalkPolicy` 与 Twin `Critic`；显式指定但路径缺失时快速失败）。默认 **`AMP` 关闭**（`AMP_LIBRARY=""`，`apply_footstep_walk_preset` 将 `amp.amp_library` 置 `None`；注：独立 `AMPCfg` 字段默认值仍保留旧路径 `data/library/amp_loco_v2.pt` 供 `--resume` 兜底）、**外部推力关闭**（`ENABLE_PUSH=0`）、**`phase1_end = 0.25`**、`phase2_end = 0.60`、**`ramp_end = 0.72`**（保留 28% 冷却期）。可选 `WARMSTART_WM_CKPT=deploy_artifacts/e13i_0291000/ckpt_e13i_0291000.pt` 做基座消融。
- **余弦课程默认值（`FootstepCurriculumCfg`）**：`step_scale: 0.45 → 0.75 → 1.0`、`retarget_prob: 0.0 → 0.18 → 0.25`、`mu_slide: [0.35, 1.25] → [0.25, 1.35] → [0.20, 1.35]`；仅在 `ENABLE_PUSH=1` 时开启 `push_scale: 0.0 → 0.35 → 0.85`、`imag_push_prob: 0.0 → 0.12 → 0.30`（默认 `0.0`；角推力上限 `footstep_push_dw_max = (0.45, 0.45, 0.60) rad/s`）；仅在显式设置 `AMP_LIBRARY=...` 时启用 `w_amp: 0.20 → 0.15`。
- **奖励与终止**：
  - **23 项默认奖励**（`lock_waist=True` 且 `w_locked_action != 0` 时额外注册条件项 **`locked_action_l2`** 为第 24 项；`imag_reward_min = -0.25`、`max_step_reward = 0.18`）；核心默认权重（`TrackingRewardCfg`）：`w_footstep_xy = 1.5`、`w_footstep_zyaw = 1.5`、`w_footstep_stance = 1.0`、`w_footstep_clear = -250.0`、`w_footstep_touchdown = -2.5`、`w_footstep_slip = -0.8`、`w_footstep_ds_stand = -1.2`、`w_footstep_flight = -2.0`、`w_footstep_pelvis_yaw = -0.35`、`w_footstep_leg_posture = -0.15`。
  - **6 项终止**：`time_out`、`clip_end`、`root_height`（`0.25 m`）、**`root_tilt = 0.36`**（`50.2°`）、**`footstep_td_miss = 0.30 m`**、**`undesirable_body_contact = 0.12 m`**（7 个躯干/膝/肘/腕刚体）。

### Sim2Sim 评测、想象渲染与回归测试（6 文件 84 用例）

```bash
# 1. 1 kHz torque-PD Sim2Sim 离散落脚点门控（10 个默认 profile；可选 --footstep-dorsal-imu 开启 Mode B）
python scripts/deploy/sim2sim.py --cmd footstep --ckpt <deploy_name> --tag fs_eval \
  --footstep-feedback estimator --workers 4 --record-dir deploy_artifacts/reports/videos

# 2. 世界模型想象 rollout 无头 EGL 渲染（mode: compare | pure；训练默认视野 H = 36）
MUJOCO_GL=egl uv run --with imageio --with imageio-ffmpeg python scripts/render_imagination.py \
  --ckpt logs/footstep_walk_v3_2gpu/ckpt_latest.pt --mode compare --reanchor-steps 36 --seconds 8 --tag fs_h36

# 3. 完整 6 文件 Footstep 回归与隔离测试套件（共 84 个收集用例；未设 MUJOCO_GL 时自动启用 EGL）
uv run pytest \
  tests/test_footstep_walk.py \
  tests/test_local_planner.py \
  tests/test_footstep_deploy_e2e.py \
  tests/test_stance_estimator.py \
  tests/test_footstep_eval_cli.py \
  tests/test_footstep_v3_integration.py -q
```

> 仅需零 GPU 纯 CPU 规划器/估计器/闭环验证时，可单独运行 `tests/test_local_planner.py`（15）、`tests/test_stance_estimator.py`（19）与 `tests/test_footstep_deploy_e2e.py`（6）。全套 6 文件共 **84** 用例（`23 + 15 + 6 + 19 + 5 + 16`），覆盖：① 屏蔽 `torch`/`mjlab`/`mujoco`（`sim2sim.py` 屏蔽 `torch`/`mjlab`）子进程隔离验证；② PyTorch vs NumPy FK、`g_step` 与统一边界投影对齐；③ ONNX IR ≤ 9 导出与逐步动作对齐（`< 1e-5`）、`phi > 0.70` 冻结、晚摆 `phi = 0.98` 与 `T_DS >= 0.15 s` 规范 `MODE_DS_STOP`；④ `g1_bridge` v2 64 槽足背 IMU 环形缓冲与 v1 `.so` 降级；⑤ 含偏航打滑、`3°` 坡度、摆动蹭地冲击、动态横穿障碍物与 `<= 1.5 m` D435i 切换的闭环仿真；⑥ `sim2sim.py --cmd footstep` 与 `render_imagination.py` 端到端 CLI 及 v3 世界模型/训练集成回归。
