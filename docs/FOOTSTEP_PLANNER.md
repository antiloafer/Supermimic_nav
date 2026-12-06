# 离散步态规划与落脚点跟踪设计（Footstep-Walk & Local Planner）

> 中文概览见 [README.md](../README.md)。English overview: [README_EN.md](../README_EN.md)。全向速度控制设计见 [LOCOMOTION.md](LOCOMOTION.md)。

> **状态提示**：本子系统当前处于**研发与训练阶段**。策略训练脚本、ONNX IR 9 导出、纯 NumPy/SciPy 机载规划器、双模支撑脚估计器、`FootstepGoalSource`、`g1_bridge` 可选足背 IMU 通道及 CPU 闭环单元测试均已实现；`sim2sim.py` 与 `g1_runner_bridge.py` 的 CLI 集成尚待完成。

---

## 1. 锁定几何常量与坐标系契约

训练端（`src/supermimic/envs/footstep_sampler.py`）、规划端（`src/supermimic/planner/types.py`）与部署估计端（`src/supermimic/deploy/stance_estimator.py`）严格共享以下常量（PyTorch FK 与纯 NumPy FK 对齐误差 `< 1e-12` float64 / `< 1e-6` float32）：

| 常量 | 数值 / 定义 | 说明 |
|---|---|---|
| `SOLE_OFFSETS` | heel `(-0.04, 0, -0.035)`<br>center `(+0.04, 0, -0.035)`<br>toe `(+0.12, 0, -0.035)` m | `ankle_roll_link` 局部系下的 3 个标准足底关键点 |
| `SOLE_CENTER_OFFSET` | `(0.04, 0.0, -0.035)` m | 标准支撑脚原点 |
| `SOLE_RECT_CORNERS_LOCAL` | `x in [-0.08, +0.08]`，`y in [-0.035, +0.035]` m | 相对 `SOLE_CENTER_OFFSET` 的足底支撑矩形 |
| `STAND_PELVIS_Z` / `G1_COM_HEIGHT` | `0.757 m` | 3D-LIPM 标称质心高度 |
| `G1_OMEGA_0` | `sqrt(9.81 / 0.757) ≈ 3.6001 rad/s` | 3D-LIPM 自然频率 |
| `NOMINAL_STANCE_WIDTH` | `0.24 m` | 标称双脚横向间距 |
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

训练期默认采样边界（`footstep_sampler.py`）：`dx in [-0.22, +0.38] m`，`MIN_LATERAL_CLEARANCE = 0.15 m`，`MAX_LATERAL_REACH = 0.36 m`，`|dpsi| <= 0.45 rad`，单步周期 `T_1 in [0.30, 0.55] s`。

---

## 3. 纯 NumPy/SciPy 机载分层局部规划器（`src/supermimic/planner/`）

整个 `supermimic.planner` 包**零 PyTorch / mjlab / MuJoCo 依赖**（仅使用 Python 标准库、`numpy` 与 `scipy.optimize.minimize`），可直接部署在 G1 机载 PC2（Orin NX）：

### 3.1 Anytime 时空 A*（`spatiotemporal_astar.py`）

- 运行目标频率：**10–20 Hz**。
- 离散时间基元：摆动时长 `T_k in {0.32, 0.42, 0.52} s`，双支撑停顿 `T_DS in {0.05, 0.40} s`，无需引入连续速度指令即可表达加速、巡航、侧向绕行与停等让行。
- 双向防交叉腿与运动学检查（`check_step_kinematics`）：在支撑脚与落脚点两个航向系下同时要求 `y_L_in_R > 0.14 m`、`y_R_in_L < -0.14 m`，默认界 `max_dx_fwd = 0.42 m`、`max_dx_bwd = 0.22 m`、`max_dy_outward = 0.38 m`、`max_dpsi = 0.48 rad`。
- 1–2 步 3D-LIPM / DCM 可捕获性剪枝（`propagate_and_check_dcm_capture`）。
- 双包络时空动态避障（`check_dual_envelope_collision`）：同时检查足端/摆动弦地面包络与 `0.32 m` 半径上身圆柱包络。

### 3.2 4 步 DCM-Footstep 凸 QP + DCBF（`dcm_dcbf_qp.py`）

- 固定 `T_k` 线性 3D-LIPM DCM 递推（`k = 1..4`）：
  `xi_k = p_k + exp(omega_0 * T_k) * (xi_{k-1} - p_k)`
  末端双支撑捕获约束：`xi_N in Conv(p_{N-1}, p_N)`。
- 线性化离散时间控制障碍函数（DCBF）动态避障约束：
  `h_{k+1}(p_{k+1}) >= (1 - gamma) * h_k(p_k)` 且 `h_k(p_k) >= 0`。
- 求解器：零空间等式消元 + 纯 NumPy Goldfarb-Idnani 对偶有效集凸 QP（8 变量下设计耗时 `< 1 ms`），退化约束锥自动回退 `scipy.optimize.minimize(method="SLSQP")`。
- **紧急兜底（`compute_capture_stop_fallback`）**：QP 不可行时立即生成 2 步 Capture-Stop（`u_1 = free_space_proj(xi_0)`，`u_2 = DS-stop`）。
- **顶层封装**：`HierarchicalFootstepPlanner` 串联 `HybridGoalAnchor` + `SpatiotemporalFootstepAStar` + `DCMFootstepQP` + `MidSwingTargetLock`，输出标准 17-D `g_step`。

### 3.3 操作末端站姿与混合目标锚点（`terminal_stance.py`）

- `compute_manipulation_terminal_stance`：在 G1 逆可达集内求解最优错步双脚终态 `(p_L*, psi_L*, p_R*, psi_R*)`，联合校验：
  - 8 顶点双足 ZMP 支撑多边形裕度（`dual_foot_zmp_margin`）；
  - 腰部菱形耦合包络 `|roll| + 1.4 |pitch| <= 0.95`（盒限 `±0.52 rad`）；
  - 非对称髋滚转限位：左 `[-0.5236, +2.9671] rad`，右 `[-2.9671, +0.5236] rad`。
- `HybridGoalAnchor`：距目标 `<= 1.5 m` 时从 `FAST-LIO2` 局部里程计平滑切换至 D435i 自我中心视觉锚点；进入 `0.35 m` / `0.30 s` 近足盲区后冻结视觉更新，改由支撑脚 FK 递推。

---

## 4. 双模支撑脚估计器（`src/supermimic/deploy/stance_estimator.py`）

同样零 `torch` / `mjlab` / `mujoco` 依赖，内置精确 30-body G1 运动学与惯量模型（`g1_leg_fk_np` / `g1_full_fk_np`）及自动降级机制：

- **Mode A（零外设自动回退）**：500 Hz 广义动量 / `tau_est`（及可选 PD 残差）外力矩观测器 → 正则化最小二乘垂直 GRF `F_z`（`q_knee < 0.15 rad` 时自动加强 Tikhonov 阻尼至 `0.06`）→ 与足底 FK 高度/速度、骨盆 IMU 冲击做对数几率贝叶斯滤波。
- **Mode B（1 kHz 双足背 6 轴 MEMS IMU 融合）**：当 `foot_imu` 数据在 `foot_imu_timeout_s = 0.025 s` 内有效时自动激活，融合高通冲击包络（`hp_cutoff_hz = 25.0 Hz`）、ZUPT（`||gyro|| < 0.15 rad/s` 且 `|||acc|| - g| < 0.8 m/s^2`）、载荷门控（`F_z > 45.0 N`，拒识摆动期蹭地与 0 N 吊架悬空）、足背地面倾角调平 `R_tilt_foot` 与实时支撑脚偏航打滑积分 `dpsi_slip(t)`。
- **内部 DCM 估计**：输出 `xi_hat = p_CoM_xy + v_CoM_xy / omega_0`（仅供规划器使用，不作为速度指令暴露给底层策略）。

关键默认参数（`StanceEstimatorCfg`）：`contact_prob_on = 0.65`、`contact_prob_off = 0.35`、`momentum_ko = 60.0`、`impact_decay_tau = 0.035 s`、`com_vel_fusion_bw = 25.0`。

### `FootstepGoalSource` 摆动保护（`src/supermimic/deploy/core.py`）

- 支持 `phi <= 0.65`（`phi_retarget_max`）内的收缩可达盒在线重规划；
- 实时执行足背 IMU 偏航打滑反向补偿：`u_1 <- R_z(-dpsi_slip) u_1`；
- **`phi > 0.70`（`phi_freeze_hard`）硬件级严格冻结 `u_1`**，防止触地前目标跳变引发失稳。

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

`g1_bridge` 非阻塞读取后，通过每脚独立的 seqlock（`foot_imu_seq[2]`）写入 POSIX 共享内存 `G1BShm.foot_imu[2]`，并维护 `foot_imu_rx_ok` / `foot_imu_rx_bad` 计数；Python 端经 `g1_bridge_io.py` + `libg1bridge_client.so` 无锁读取。

---

## 6. 策略训练、热启动与课程（`scripts/train/train_footstep_walk.sh`）

- **网络与接口**：`FootstepWalkPolicy`（`obs [1, 1395]` + `goal [1, 17]` → `action [1, 29]`，导出为 **ONNX IR 9**，无 `aux_contact_head` 泄漏）；特权 `Critic` 隐藏层 `(512, 256)`，输入 12-D 落脚/DCM 残差 `e_step_priv` 与 41-D `xi`。想象 rollout horizon 默认从 `32` 延长至 **`36`**（`0.72 s`）。
- **两档热启动**：
  - **Tier B（默认，`--warmstart-free-ckpt`）**：自动检测 `logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt`（回退 `logs/free_walk_v2_2gpu/ckpt_latest.pt`），完整继承 `HistoryAdapter` + `aux_contact_head` + `Decoder` 隐藏/输出层 + 170-D `WorldModel` + `AMPDiscriminator`，执行精确 Layer-0 surgery（清零 `0:17`，拷贝 `3:1414 -> 17:1428` 保证第 0 步站立平衡等价），并将 `phase1_end` 缩短至 **`0.15`**（60k 总步数下 Phase 1 = `0~9k`、Phase 2 = `9k~36k`、Phase 3 = `36k~60k`）。
  - **Tier A（`WARMSTART_FREE_CKPT=""`）**：仅用 `--warmstart-wm-ckpt` 热启动 170-D 世界模型，默认 `phase1_end = 0.25`。
- **余弦课程默认值（`FootstepCurriculumCfg`）**：`w_amp: 0.80 → 0.15`、`step_scale: 0.45 → 0.75 → 1.0`、`retarget_prob: 0.0 → 0.18 → 0.25`、`push_scale: 0.0 → 0.35 → 0.85`、`imag_push_prob: 0.0 → 0.12 → 0.30`、`mu_slide: [0.35, 1.25] → [0.25, 1.35] → [0.20, 1.35]`。
- **核心默认奖励权重（`TrackingRewardCfg`）**：`w_footstep_xy = 1.0`、`w_footstep_zyaw = 1.0`、`w_footstep_stance = 1.0`、`w_footstep_clear = -12.0`、`w_footstep_touchdown = -2.5`、`w_footstep_slip = -0.8`、`w_footstep_ds_stand = -1.2`。

### CPU 闭环与对齐验证（零 GPU）

```bash
uv run pytest \
  tests/test_local_planner.py \
  tests/test_stance_estimator.py \
  tests/test_footstep_deploy_e2e.py -q
```

`tests/test_footstep_deploy_e2e.py` 覆盖：① 屏蔽 `torch`/`mjlab`/`mujoco` 子进程隔离验证；② PyTorch vs NumPy FK 与 `g_step` 精度对齐（`< 1e-5`）；③ ONNX IR ≤ 9 导出与逐步动作对齐（`< 1e-5`）、`phi > 0.70` 冻结与安全守卫；④ 含偏航打滑、`3°` 坡度、摆动蹭地冲击、动态横穿障碍物与 `<= 1.5 m` D435i 切换的闭环仿真。
