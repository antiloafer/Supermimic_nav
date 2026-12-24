# Sim2Real 阶段待办：真机触地感知（Mode A/B）增强方案

> **任务状态**：`[TODO / Sim2Real 阶段必做]`  
> **建议落地点**：随 `scripts/deploy/bridge/g1_runner_bridge.py --mode footstep`（接入 `FootstepGoalSource` + `EgoPathFootstepPlanner`）同步落地，并作为真机吊架 `air` → `ground` 实测前的前置标定项。  
> **关联文档**：[FOOTSTEP_PLANNER.md](FOOTSTEP_PLANNER.md)、[DEPLOY_G1.md](DEPLOY_G1.md)、[EGO_VISION_PATH_PLANNER_DESIGN.md](EGO_VISION_PATH_PLANNER_DESIGN.md)

---

## 1. 任务背景与当前真机瓶颈

当前离散步态换脚检测在 `FootstepGoalSource`（`src/supermimic/deploy/core.py`）与 `StanceStateEstimator`（`src/supermimic/deploy/stance_estimator.py`）中采用“**步态相位时钟 `phi` + 物理触地承重估计双确认**”，已具备摆动中段防误触（`phi < 1.0` 不开放切换）与晚触地超时兜底（`max_late_touchdown_s = 0.12 s` 触发 `force_stance_foot`）。

但在真实 Unitree G1 硬件部署（Mode A 无足背 IMU 默认路径）下，直接沿用仿真默认参数存在以下四项 Sim2Real 风险：

1. **50 Hz vs 500 Hz 采样频率落差**：`g1_bridge` 共享内存的 `G1BRingEntry` 目前仅记录 `idx, t, tick, mode_machine, keys`（不含高频腿部 `q/dq/tau` 与 IMU），且 `g1_runner_bridge.py` 当前仅提供 `--mode clip`；runner 以 50 Hz（`dt = 0.02 s`）读取 `G1BSnap` 并经 `DeployCore.step()` → `FootstepGoalSource.step_goal()` → `update_estimator()` 调用一次 `StanceStateEstimator.update()`。刚性足底着地冲击尖峰持续通常仅 `5–15 ms`，50 Hz 抽样易漏检 `pelvis_impact`，且会使 `momentum_ko = 60.0` 的广义动量观测器引入明显相位滞后。
2. **真机电机力矩 `tau_est` 摩擦偏置**：`tau_est` 由相电流换算而来，叠加了减速器库仑/粘性摩擦及踝关节并联连杆阻力，而 `_estimate_grf_from_fk` 使用对角近似惯量 `_LEG_EFF_INERTIA_12_T`。摆动腿高速制动时可能产生虚假 `F_z` 脉冲并突破默认的 `LOAD_GATE_FZ_MIN = 45.0 N`。
3. **缺少早触地（Early Touchdown）提前切步窗口**：当前逻辑必须等 `phi >= 1.0` 才开放切换；在微不平地面或提前落脚场景下（如 `phi = 0.80` 已踩实），剩余时间内会出现短暂的双脚内力对抗。
4. **Mode A 无法感知支撑脚偏航打滑**：无足背 IMU 时 `dpsi_slip` 恒为 `0`，光滑地面大角转身发生搓地打滑后，会直接影响换脚瞬间计算的 `last_step_delta_yaw` 与局部 BEV 栅格同步滚动精度。

为在不引入多线程 GIL 竞争与额外硬件的前提下将 Mode A 可靠性提升至工程上限，Sim2Real 阶段需完成以下**两套互补方案**。

---

## 2. 方案一：提高触地估计频率（50 Hz → 250 / 500 Hz）

核心原则：**C++ 侧无锁攒环，Python 侧保持 50 Hz 单线程批量消费**（严禁在 Python 中开启 500 Hz 线程与策略循环争抢 GIL）。`FootstepGoalSource` 已预留 `update_estimator()` 与 `_estimator_updated_this_tick` 钩子，可直接复用。

### 方案 1A（推荐标准版）：C++ 32 槽腿部状态小环 + Python 50 Hz 批量喂入

* **涉及文件**：
  * `scripts/deploy/bridge/g1_bridge_shm.h`
  * `scripts/deploy/bridge/g1_bridge.cpp`
  * `scripts/deploy/bridge/g1_bridge_client.cpp`
  * `scripts/deploy/bridge/g1_bridge_io.py`
  * `scripts/deploy/bridge/g1_runner_bridge.py`（`--mode footstep`）
  * `src/supermimic/deploy/core.py`
* **具体设计**：
  1. 在 `G1BShm` 中新增 **32 槽腿部状态无锁环形缓冲**（写法直接对齐现有 `G1BFootImuRingEntry` 与 `idx` 原子发布协议）：仅保存触地估计所需字段（`idx` + `t_rx` + 双腿 12 自由度 `q[12], dq[12], tau[12]` + 骨盆 `quat[4], gyro[3], acc[3]`）；若按 `G1BSnap`/`G1BFootImu` 统一使用 `double`，单槽 `384 B`、单环约 `12 KB`（若改用 `float32` 则约 `6.25 KB`），覆盖 `64 ms @ 500 Hz`（大于 3 倍 50 Hz 控制周期）。
  2. `g1_bridge.cpp` 在 `rt/lowstate` 回调中写入该环；`g1_bridge_client.cpp` 与 `g1_bridge_io.py` 暴露只读批量 drain 接口（同步注意 `G1B_VERSION` 与布局对齐校验）。
  3. `g1_runner_bridge.py --mode footstep` 仍以 50 Hz（`20 ms` 周期）运行：每拍先从腿部状态环批量 drain 本周期到达的样本，按 **250 Hz（2 抽 1，约 5 条/拍，`dt = 0.004 s`）** 或 **500 Hz（约 10 条/拍，`dt = 0.002 s`）** 顺序调用 `FootstepGoalSource.update_estimator()`，最后再执行 `DeployCore.step()`（自动命中 `_estimator_updated_this_tick` 跳过重复更新）。
* **算力预算**：`StanceStateEstimator.update()` 单遍标量 FK `_fast_single_fk_30` 单次耗时 `< 0.15 ms`，按 250 Hz（5 次/拍）总开销约 `0.7 ms / 20 ms`，完全满足机载 Orin NX 实时预算。

### 方案 1B（极简 15 行 C++ 备选，不改环缓冲）

* **适用情况**：若初期验证希望保持 `G1BShm` 仅新增极少标量字段而不新增环形缓冲结构体。
* **具体设计**：
  1. 在 `g1_bridge.cpp` 的高频 `rt/lowstate` 回调中维护两项滑动状态并写入 `G1BSnap`：
     * **20 ms 窗内骨盆高通冲击峰值 `acc_hp_peak`**（每次 Python 消费或按控制拍窗口复位）；
     * **500 Hz 一阶低通滤波后的腿部关节力矩 `tau_lpf[12]`**。
  2. Python 侧保持 50 Hz 单次读取，至少可避免 `5–15 ms` 刚性着地冲击尖峰被降采样漏掉，并抑制单帧电流尖刺。

---

## 3. 方案二：零硬件成本的算法侧改进（配合高频采样）

仅提高采样频率可消除滞后与漏检，但无法消除 `tau_est` 摩擦偏置及 `phi < 1.0` 死等造成的顶脚问题，需同步落地以下两项小改动。

### 子项 2.1：一阶关节摩擦偏置扣除（防真机空摆误判）

* **涉及文件**：`src/supermimic/deploy/stance_estimator.py`（`StanceEstimatorCfg`、`_estimate_grf_from_fk`）
* **具体设计**：
  1. 在 `StanceEstimatorCfg` 中新增可配置的腿部库仑/粘性摩擦参数（默认全 `0.0`，保证既有 Sim2Sim 与离线单元测试 **100% 向后兼容**）。
  2. 在 `_estimate_grf_from_fk` 计算外力矩残差 `tau_ext` 前，扣除一阶关节摩擦估计：
     ```python
     tau_eff = tau_leg - c_fric * tanh(dq_leg / 0.1) - b_damp * dq_leg
     ```
  3. **真机标定流程**：
     * 在吊架 `stage air` 阶段录制完整空摆腿 `rt/lowstate` 日志；
     * 离线回放 `StanceStateEstimator` 并对空摆段残差做线性回归拟合 `(c_fric, b_damp)`；
     * 依据标定后的空摆残余 `F_z` 峰值，复核并调整 `load_gate_fz`（从仿真默认 `45.0 N` 提高至空摆虚假峰值的 ~`1.5` 倍，真机通常落在 `65–90 N` 区间）。

### 子项 2.2：末段强承重早触地放行窗口（防微不平地面顶脚）

* **涉及文件**：`src/supermimic/deploy/core.py`（`FootstepGoalSource` 相位推进与 `_pending_next_mode` 逻辑）
* **具体设计**：
  1. 在 `phi < 0.75`（涵盖摆动中段及 `phi > 0.70` 目标硬锁刚触发阶段）内，**维持现有严格锁定**，绝不因摆动蹭地误切步。
  2. 当且仅当 **`phi >= 0.75`**（已进入落脚末段）时，若当前摆动脚连续 `>= 2` 拍同时满足：
     * `est.contact_state[swing_foot] == True`
     * `est.fz_est[swing_foot] > early_td_fz_min`（强承重门限，建议默认 `120.0 N` 且可配置）
     则允许提前置 `_pending_next_mode` 顺滑进入下一步切换，避免提前着地后的双脚硬顶。

---

## 4. Sim2Real 落地检查清单与硬件安全红线

### 落地任务清单

- [ ] **C++ 桥接与共享内存升级**（方案 1A 或 1B）：更新 `g1_bridge_shm.h` / `g1_bridge.cpp` / `g1_bridge_client.cpp` / `g1_bridge_io.py`，在 `scripts/deploy/bridge/build.sh` 编译通过后运行 `python scripts/deploy/bridge/test_bridge.py`（domain 2 / `lo`）及结构体偏移/大小一致性自检。
- [ ] **算法增强与零重依赖校验**：在 `src/supermimic/deploy/stance_estimator.py` 与 `src/supermimic/deploy/core.py` 落地子项 2.1 与 2.2（保持 `StanceEstimatorCfg` 默认系数向后兼容）；补齐单元测试并跑通 `tests/test_stance_estimator.py`、`tests/test_footstep_deploy_e2e.py` 及零 `torch`/`mjlab`/`mujoco` 隔离导入校验。
- [ ] **`--mode footstep` 真机 Runner 接入**：在 `scripts/deploy/bridge/g1_runner_bridge.py` 实现 `--mode footstep`，接入 50 Hz 批量高频 `update_estimator()` 消费循环、`FootstepGoalSource` 与 `EgoPathFootstepPlanner`。
- [ ] **吊架空摆标定（`stage air`）**：按 [DEPLOY_G1.md](DEPLOY_G1.md) 流程完成 `ro_bridge_check.py` 只读检查后，在吊架保护下录制空摆日志，拟合 `(c_fric, b_damp)` 与核定实机 `load_gate_fz`。
- [ ] **轻着地 / 踏步复核（`stage feet` / `slack` / `ground`）**：验证 250/500 Hz 估计算法在实机 `tau_est` 下的换脚相位与 `last_step_delta_xy/yaw` 稳定性，无误切步与明显相位滞后。
- [ ] **可选 Mode B 升级（光滑地面 / 长程纯视觉导航）**：若地面较滑且大角转向引起 `dpsi_slip` 累积、导致局部栅格滚动漂移，直接启用 `g1_bridge` v2 已内置的 `--foot-imu-port` 接入双足背 1 kHz 6 轴 IMU 切换至 Mode B。

### 不可违背的工程与安全红线

1. **硬件安全机制零削弱**：严禁改动或削弱 `g1_bridge` 看门狗、`L2+B` 阻尼软急停、`mode_machine` 校验、外部 `rt/lowcmd` 发布者检测及电机温升保护逻辑。
2. **Sim2Sim 仿真域隔离**：`scripts/deploy/sim_g1_mujoco.py` 严禁在 DDS `domain 0` 运行。
3. **机载零重依赖**：`src/supermimic/deploy/{core,stance_estimator}.py` 与 `src/supermimic/planner/*` 严禁导入 `torch`、`mjlab`、`mujoco`。
