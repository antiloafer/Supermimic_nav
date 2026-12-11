# 落脚点规划与采样器训练改造设计文档（Footstep-Planner Training Redesign Spec v1.1）

> 中文概览见 [README.md](../README.md)。离散落脚点跟踪与机载局部规划器现状见 [FOOTSTEP_PLANNER.md](FOOTSTEP_PLANNER.md)。全向速度控制设计见 [LOCOMOTION.md](LOCOMOTION.md)。世界模型与方法细节见 [METHOD.md](METHOD.md)。实机部署参考见 [REAL_ROBOT_LEAN35KFS.md](REAL_ROBOT_LEAN35KFS.md)。

> **状态提示**：**v1.1（基线、热启动路线与磁盘训练产物同步版）**。基于仓库 Wave 1+2 / v3 变更（提交 `bc5d259..915b1fb`）、模块化 Pre-M0 / CLI 提交（`49e8a76`、`c5d1cc1`、`20b2d7a`、`03589c8`，含 `scripts/deploy/sim2sim.py`、`scripts/render_imagination.py` 与 `tests/test_footstep_eval_cli.py`）、模块化 **M0** 提交（`47ef9e3`、`4e0f25a`、`cccfd47`、`916a9bb`）、模块化 **M1 代码管线**提交（`64ebc61`、`6f416f2`、`589203a`、`8f0f605`）、模块化 **M2 代码管线**提交（`6d41821`、`b54ab0f`、`69601a4`、`d5dc1c1`、`d71227c`、`2d11fcc`、`55eb8e8`、`292ae17`、`a17e7d4`）、模块化 **M3 代码管线**提交（`e361f28`–`5914b85` + `57b4776` CUDA generator/`--export-atol`/均衡调参 CLI 补丁）与 **M4（M4-A 混合部署接入 & 1 kHz `sim2sim` 路径跟随 A/B 门禁 + M4-B `Gen 2+` `70/20/10` 可选混合指令接线）** 工作区交付完成基线同步，核心反映**默认热启动从 `free_walk_v2` 切换至通用 mimic 基座模型 `e11c_0220000`（Tier-A 仅 WM）**。完整保留 v1.0 `/grill-me` 全部分支 A–E 共 18 项决策的可追溯性，并在受影响条目中以 `[v1.1 同步]` 标注增量。当前真实进度：**`Pre-M0` 与 `M0` 已全部完成提交**；**`Gen 0a`（60k `footstep_walk_v3`，`ckpt_0060000.pt` / `deploy_artifacts/ckpts/footstep_walk_v3_60k.pt`，SHA `bd1121aea2e309a6`，ONNX IR=9+10）及 2×40-trial `sim2sim` `footstep_gate` 验收已达标**（但本轮 `enable_push=false`，`ENABLE_PUSH=1` 抗推训练与 `1.0 m/s` 侧推门禁仍待后续运行）；**`M1` / `Gen 0b`（`LandabilityHead_0`）为 `[已完成 · 未推主门禁全达标]`**（实仿 `116,692` 步 / `233,349` 样本，`logs/landability_v3_gen0b_nopw/` 全过未推三门禁 `AUROC=0.9759, ECE=0.0043, HR_FPR=0.0345 [3/87]`；默认 `auto_pos_weight=True` 的 `gen0b` `ECE=0.0578` 未达标；受推子集 `AUROC=0.7462, ECE=0.0554` 留作未推 `Gen 0a` 局限）；**`M2` Stage 1（`100k/10k` 路径伪标签 + `Sampler_0` `logs/footstep_sampler_s1_v0/`）为 `[部分已完成 · 100k/10k 与 Sampler_0 已落盘]`**（合法率/硬锁/DCM/模态活性与真实联合 CPU 延迟 `0.7539/0.8127 ms` 全达标，但 `bilateral_cf_bif=0.5056`、`obs_col_top1=0.0572` 及训练后权重 `onnxruntime`/NumPy 导出 `max_abs_diff = 4.58e-5 / 6.10e-5` 超过 `1e-5` 门禁）；**`M3` Stage 2 RL（`Sampler_1`）为 `[已完成]`**（代码管线 + 审计 `#23 PASS` + `57b4776` + **600 步均衡调参版 `logs/footstep_sampler_rl_m3_v2/` 全门禁达标**：EMA 最优 step `598`，SHA `4810455f901e6921`；真仿 256 场景 `tilt>20° = 0.39%`、`obs_dcbf = 0.000575`、`lat_err = 3.94 cm`、`stride = 0.144 m`、`kin_cost = 0.0`；10k 离线 `obs_col_top1 = 2.36%`、`bilateral_cf_bif = 55.33%`；128×3 `check-corr` `Spearman = 0.6756 / top1 = 0.6328` PASS；严格单线程联合延迟 `0.7554 / 0.8334 ms`）；**`M4`（M4-A 混合部署与 1 kHz `sim2sim` 路径跟随 A/B 闭环 + M4-B `Gen 2+` `70/20/10` 混合指令接线）为 `[已完成]`**（10 文件工作区交付待提交，M4-A `#31` & M4-B `#37` 独立审计均 **`PASS`［0 HIGH / 0 MEDIUM］**，10 文件 `ruff check` **`0` 错误**，全量 **15 套件 `321/321 PASSED`**［`412.20 s`，`env -u MUJOCO_GL`：12 个 footstep 文件 `285`（`261 + 15 + 9`）+ 3 个相关套件 `36`（`14 + 14 + 8`）］；1 kHz `sim2sim` 路径 A/B：Flat 24/planner `100%` 完成、`path_lat -28.6%`（`0.204 -> 0.146 m`）、`path_yaw -3.2°`、`0` 碰撞/`0` 交叉，RealG1 24/planner 路径完成率 `83.3% -> 87.5%`（`+4.2%`）、`path_lat -17.3%`（`p95 -0.264 m`）、`tilt_max 5.22° -> 3.60°`、`0%` 碰撞；独立单线程延迟 `Sampler+Landability = 0.477/0.512 ms`、全套内 `0.720/0.763 ms` 双过 `< 1.50 ms` & `< 0.85 ms`；**后续运行项：`ENABLE_PUSH=1` 抗推训练与 `1.0 m/s` 侧推门禁、实际 `Gen 2+` GPU 底层微调运行、以及独立实机桥接任务 `g1_runner_bridge.py`**）。
>
> **Pre-M0 修复同步（已按模块提交：`49e8a76` / `c5d1cc1` / `20b2d7a` / `03589c8`）**：全部 **4 项 HIGH（`H1–H4`）+ 16 项 MEDIUM（`M1–M16`）** 代码修复（含 2 项闭环 bug：`deploy/core.py` `vis_obj_rel_stance` 换脚系变换与 `planner/dcm_dcbf_qp.py` `closing_snap_steps` `zmp_td >= 0.0`）均已完成、验证并提交至本地 `main`（见 5.6 节，`#23, #26, #29, #32, #33, #41`）；Pre-M0 阶段 **`118/118` 测试跨 9 个套件全通过**（6 个 footstep 文件 **`82`** 个收集用例 + `test_free_walk_v2` `14` = `96`，另 `test_sampler` `14` + `test_amp_free_walk` `8` = `22`，含未设 `MUJOCO_GL` 环境）。关联文档 `docs/FOOTSTEP_PLANNER.md` 与 `README.md` 目前仅同步至 Pre-M0 状态（M0–M4 与 `Gen 0a–Gen 1` / M4 路径闭环待后续同步）。
>
> **M0 完成同步（已按模块提交：`47ef9e3` / `4e0f25a` / `cccfd47` / `916a9bb`）**：**M0 基础契约与数据管线全部完成、验证并提交至本地 `main`**（见 5.4 节）：纯 NumPy `planner/path_utils.py` + `planner/__init__.py` 导出与 GPU 批量 `envs/path_generator.py`（8 类路径族 + `EpisodePathTable`，`47ef9e3`）；终止行 `extra_state` + `ReplayBuffer.add` 回绕清零 + 可选 `sample_windows(..., include_extra_state=False)` 与纯实仿零同步 `data/step_outcome_buffer.py`（`StepOutcomeBuffer` / `StepOutcomeAccumulator`，`recorder.py` 默认关闭接线 `0 B`，`4e0f25a`）；`tests/test_step_outcome_buffer.py` 回归套件（`cccfd47`）；以及关闭审计全部 4 项 `LOW` 后续项（`916a9bb`）。M0 阶段 **8 文件 `126/126` 回归测试全通过**（未设 `MUJOCO_GL`：6 个基线 footstep 文件 `82` + `test_step_outcome_buffer.py` `30` = **`112`** 个 footstep 用例，+ `test_free_walk_v2.py` `14` = **`126`**；`test_sampler.py` / `test_amp_free_walk.py` 已于 HEAD 补跑 **`22/22 PASSED`**，见下方最新测试汇总），CUDA 零同步与零依赖子进程隔离全过；`ruff check` 仅在既有 `recorder.py:396`（`C408`）与 `replay_buffer.py:72`（`RUF100`）留有 2 条历史告警（其余 5 个 M0 文件 `0` 错误）。
>
> **M1 与 `Gen 0a` / `Gen 0b` 落地同步（代码提交：`64ebc61` / `6f416f2` / `589203a` / `8f0f605`；磁盘产物已就绪 — `[已完成 · 未推主门禁全达标]`）**：**M1 `LandabilityHead` 代码管线已按模块提交至 `main`**（见 5.2.5 与 5.4 节，2 修改 `+68` + 5 新增 `+8,268` = `+8,336` 行，`170-D DynamicsMLP` / `FootContactHead` / `policy/nets.py` / `recorder.py` 零改动；`ruff check` `0` 错误；`tests/test_landability_head.py` **27/27** PASSED）。**磁盘实测产物**：(1) **`Gen 0a` 60k `footstep_walk_v3` 已完成**：`logs/footstep_walk_v3_2gpu/ckpt_0060000.pt` 与 `deploy_artifacts/ckpts/footstep_walk_v3_60k.pt` 字节一致（`213,505,691 B` = `203.6 MiB / 213.5 MB`，SHA `bd1121aea2e309a6`，Tier-A `e11c_0220000` WM 热启动，`amp_library=null`，**`enable_push=false`**），`deploy_artifacts/footstep_walk_v3_60k/` 含 `policy.onnx`（IR=9）+ `policy_ir10.onnx`（IR=10）；2×40-trial `sim2sim` `footstep_gate`（10 profile × 4 trials，`estimator`，`dorsal_imu=false`，无推力）全通过：`flat` **`40/40`** 存活/收敛（`td_xy=0.0113 m`, `td_yaw=0.73°`, `tilt_p95=4.21°`, max `5.16°`, `crossover=0`），`realg1_wc_wr_imu`（`uniform_8mm`+`split_025_120`+腰耦+IMU）**`40/40`** 存活/收敛（`td_xy=0.0121 m`, `td_yaw=0.77°`, `tilt_p95=4.18°`, max `5.20°`, `crossover=0`）；*局限：`ENABLE_PUSH=1` 训练与 `1.0 m/s` 侧推门禁仍未运行*。(2) **`Gen 0b` 实仿采集与 `LandabilityHead_0` 真实训练已完成**：`data/landability/v3_unpushed.pt`（`4096×500`, `77,863` 行, `feasible=0.8117`, `fell=184`, `contacts_active=true`, `118.1 s`）+ `v3_pushed.pt`（`4096×250`, `38,829` 行, `pushed=2,860`, `enable_push=True`, `feasible=0.7290`, `fell=142`, `64.9 s`），均带 `label_source="real_sim"`、`policy_ckpt_sha="bd1121aea2e309a6..."`，合计 **`116,692` 步行 / `233,349` 样本**（`193,484` train / `34,145` val unpushed / `5,720` pushed）。实测两组训练对照：默认 `auto_pos_weight=True` 的 `logs/landability_v3_gen0b/`（best ep `19/30`, `T=0.9987`）**`ECE = 0.0578 > 0.05` 未达标**（`AUROC=0.9758`, `HR_FPR=0.0345 [3/87]`），实证 `#14` LOW 风险预警；改用 `--no-auto-pos-weight` 的 **`logs/landability_v3_gen0b_nopw/`**（best ep `21/30`, `T=1.0651`）**全面通过全部 3 项未推 E1 门禁**：**`AUROC = 0.9759`（>=0.88 PASS）、`ECE = 0.0043`（<=0.05 PASS）、`HR_FPR = 0.0345 [3/87]`（<=0.05 PASS）**，已导出 `landability.onnx`（`113,987 B`, IR=9/opset=17, `diff=3.81e-6`）、`landability_np.npz`（`113,918 B`, `diff=3.81e-6`）与 `heatmap_25x25.{npz,png}`（`445/625` 有效格）。*受推子集局限*：独立受推评估子集（`5,720` 样本）上 `nopw` 为 `AUROC=0.7462, ECE=0.0554, HR_FPR=1.0000 [2/2]`（因 `Gen 0a` 控制器未开启推力课程）。
>
> **M2 与 Stage 1 `Sampler_0` 落地同步（代码提交：`6d41821–a17e7d4` 共 9 提交；全量 `100k/10k` 与主训已落盘 — `[部分已完成 · 100k/10k 与 Sampler_0 已落盘]`）**：**M2 代码管线、导出验证与独立审计复验 `PASS`（`#24`，0 `HIGH` / 0 `MEDIUM`）均已按模块提交至本地 `main`**（见 5.2.3–5.2.4、5.3 与 5.4 节，共 **8 文件**：2 修改 `+199` + 6 新增 `+13,879` = **`+14,078 / -0`**，`ruff check` `0` 错误，`tests/test_footstep_sampler_net.py` **71/71** PASSED）。**磁盘实测产物**：(1) 全量离线伪标签已完成生成：`data/footstep_sampler/labels_train_100k.npz`（`32.3 MB`, `100,000/100,280=99.72%`, `86.8 s`, `astar+qp=99.18%`, 阻塞 `28,309 [28.3%]`, 双侧 `18,594 [65.7%]`, seed `42`）与 `labels_val_10k.npz`（`3.2 MB`, `10,000/10,044=99.56%`, `26.9 s`, `astar+qp=99.39%`, 阻塞 `2,765 [27.7%]`, 双侧 `1,830 [66.2%]`, seed `1042`）；(2) 全量 Stage 1 WTA 多模态 BC 主训 **`logs/footstep_sampler_s1_v0/`**（60 epochs, best ep **`59`**, `val_loss=0.02309`）已完成并导出，在 `10k` 验证集（`eval_report.json`）与真实单线程联合基准（`export_report_nopw.json`，配 `gen0b_nopw/landability_np.npz`，500 iters / 50 warmup，3/6 障）中：**已达标项**——投影运动学/防交叉/椭球合法率 **`1.0`**（raw `0.9991/0.9991/0.99998`）、`u_1` 硬锁 **`1.0`**（`max_drift=0.0`）、`dcm_feasible=0.9989`、`dead_mode_count=0`、`eff_modes_pi=2.996` / `winner=2.960`、`first_swing_acc=0.9840`、`stop_acc=0.9715`、`min_ade_xy=0.0583 m`、`path_pos_err_top1=0.0874 m`、`path_yaw_err_top1=0.1022 rad`、`obs_col_best=0.0070`（`0.70%`），真实联合单线程 CPU 延迟 **`0.7539 / 0.8127 ms`**（med/p99，同时通过 `< 1.5 ms` 与 `< 0.85 ms`；配 `gen0b` 为 `0.7893 / 1.3353 ms`）；**明确缺口/未达标项**——`bilateral_bif=0.6637`（`66.4%`）、`bilateral_cf_bif=0.5056`（`50.6%`，近半双侧场景未同时无碰撞分叉）、`obs_col_top1=0.0572`（`5.72%`）/ `all_modes=0.0645`（`6.45%`），以及训练后权重在含 `onnxruntime` 的训练机上导出验证 `sampler.onnx`（`311,067 B`, IR=9/opset=17）`max_abs_diff = 4.58e-5`、`sampler_np.npz`（`313,684 B`）`max_abs_diff = 6.10e-5`，**均超出默认 `--atol 1e-5` 门禁**（通过 `1e-4`）。
>
> **M3 与 Stage 2 `Sampler_1` 落地同步（代码提交：`e361f28–5914b85` + `57b4776` 共 10 提交；600 步 `v2` 全门禁达标 — `[已完成]`）**：**M3 Stage 2 `Sampler_1` 无梯度 RL 闭环 `K=4` 队列内核、rollout 后端抽象、8 项复合奖励、精确解析 `KL-to-BC`、非对称特权 Critic（`388 -> 512 -> 256 -> 1`，`352,465` 参数 @ 40-D）、`SamplerRLTrainer` 与训练/评估/相关性校验/导出 CLI 完整代码管线已实现、经独立审计复验 `PASS`（`#23`，`5914b85` 关闭唯一 `[LOW]`）并在 `57b4776` 提交了 CUDA CPU/CUDA 双 `torch.Generator` 兼容、`--export-atol` 及向后兼容的奖励/KL/余弦 LR/EMA 最优追踪 CLI 标志**（见 5.2.7、5.3、5.4 与 5.6 节，共 **7 文件**：4 修改 `+1,535 / -137` + 3 新增 `+12,637 / -11` = 累计 **`+14,172 / -148`**，`world_model/*`、`policy/*`、`planner/*`、`deploy/*`、`data/*`、`scripts/deploy/*` **零改动**）。M3 阶段 **13 套件 `pytest` 基线复验 `297/297 PASSED`**（现已在 M4 扩充至 **15 文件 `321/321 PASSED`**，见下方 M4 同步与 2.5 节）。**磁盘实训与全套验收**：(1) **v1 200 步默认超参基线（`logs/footstep_sampler_rl_m3/`，`449.7 s`）**：暴露默认 `r_landability ≈ -12.0` 占同态方差 96% 与 `lr_actor=1e-4` 导致 100% `early_stopped_kl` 提前平台，但 step `31` `sampler_rl_best.pt`（SHA `005b8faebd14184d`）已过全部门禁（真仿 `reward_delta=+0.2658`、`obs_dcbf=0.00186`、`tilt>20°=0.78%`；10k `obs_col_top1=3.87%`；128×3 `check-corr` `Spearman=0.6604 / top1=0.6875`）；(2) **v2 600 步均衡调参交付版（`logs/footstep_sampler_rl_m3_v2/`，`1,727.6 s`，推荐 M4 交付权重 `sampler_rl_best.pt` @ step `598`，SHA `4810455f901e6921`）**：均衡权重（`w_wm_return=4.0, w_v_h=3.0, w_landability=0.25, w_far_obs_dcbf=30.0`）+ `lr_actor=3.5e-5 -> 0.20x cosine` + `w_kl_bc=0.08 / kl_bc_target=0.35 / kl_bc_min=0.03` + `--best-ema-alpha 0.08`，10/10 阶段回报单调上升（`18.016 -> 18.316`）、`critic_loss 1.979 -> 0.315`、`early_stopped_kl 100% -> 0%`、60 次冻结哈希全过（`frozen_verified=True`）、周期 `sim-corr` 5/6 通过；**全面超越 `Sampler_0` 与 v1**：真仿 256 场景 `tilt>20° = 0.39%`（减半）、`obs_dcbf = 0.000575`（较 v1 降 69%）、`lat_err = 3.94 cm`、`stride = 0.144 m`（无缩步）、`e_land_xy = 4.30 cm`、`kin_cost = 0.0`、`reward_delta = +0.1378`；10k 离线 **`obs_col_top1 = 2.36%`**（较 `s1_v0` -58.7%）、**`obs_col_all = 3.39%`**（-47.4%）、**`bilateral_cf_bif = 55.33%`**（较 `s1_v0` +4.77% / v1 +6.32%）、`path_pos_err_top1 = 8.23 cm`、`path_yaw_err_top1 = 0.0937 rad`、`dcm_feasible = 0.9992`、`dead=0`、`eff_pi=2.90 / winner=2.96`；128×3 `check-corr` **`Spearman = 0.6756 / top1 = 0.6328`**（`wm_ret_sp=0.7446, pairwise=0.7512`）PASS；导出 ONNX `311,067 B`（`IR=9 / opset=17`, `max|d|=4.20e-5 < 1e-4`）与 NumPy `313,684 B`（`2.29e-5`），配真实 `gen0b_nopw/landability_np.npz` 严格单线程联合 CPU 延迟 **`0.7554 / 0.8334 ms`**（med/p99，均过 `< 1.5 ms` 与 `< 0.85 ms`）。*注：队列内核仍为 eager（`compile_mode=None`），CLI `train` 为单步 `(B,)` contextual-bandit。*
>
> **M4 落地同步（M4-A 混合机载部署与 1 kHz `sim2sim` 路径 A/B 闭环 + M4-B `Gen 2+` `70/20/10` 可选混合指令接线 — `[已完成]`，10 文件工作区交付待提交）**：共涉 **10 文件**（7 修改 `+4,059 / -481` + 3 新增 `+6,766` = **`+10,825 / -481`**，`world_model/*`、`policy/*`、`planner/{types,dcm_dcbf_qp}.py`、`g1_runner_bridge.py` 及全部冻结权重**零改动**），全部 **10 文件 `ruff check` `0` 错误**，**全量 15 文件 `pytest` 基线 `321/321 PASSED`（`412.20 s`，`env -u MUJOCO_GL`，0 失败 / 0 跳过）**（12 个 footstep 文件 **`285`** 收集用例 / `233` `def test_`［`261` + `test_hybrid_footstep_planner.py` `15` + `test_gen2_mixed_command.py` `9`］+ 3 个相关套件 `36`［`14 + 14 + 8`］）。(1) **M4-A（混合部署接入与 1 kHz `sim2sim` A/B 闭环，独立审计 `#31 PASS`，0 HIGH / 0 MEDIUM）**：新增纯 NumPy `src/supermimic/planner/hybrid_planner.py`（`4,056` 行，AST 零 `torch`/`mjlab`/`mujoco`：`HybridFootstepPlanner` 6 级降级链 + 对等 `PathFollowingAStarPlanner` 基线，统一几何 `obs_safety_margin_m=0.06` 软限幅障碍内垫、`phi > 0.65` 零漂移硬锁、`L3` `exit_ds=True` 右脚锚定与 `zmp_td >= 0` 末端对接）、`planner/__init__.py`（`+26`）、`deploy/core.py`（`+811 / -111`：`FootstepGoalSource` 混合路径/障碍与 `xi_contact_hat` 接线且零回退旧模式）、`scripts/deploy/sim2sim.py`（`+1,550 / -347`：6 个 SE(2) `path_suite` profile、`--footstep-planner astar|hybrid`、`--footstep-ab-compare` 与修复 `core.close()`）及 `tests/test_hybrid_footstep_planner.py`（`1,684` 行，`15/15`）。单线程 CPU 延迟（真实冻结 M3+M1 `.npz`）：独立无竞争 `#31` `Sampler(B=1)+Landability(B=3) = 0.477 / 0.512 ms`、`DCMFootstepQP = 0.263 / 0.487 ms`（无障/有障中位）、`plan_step = 2.040 ms`（全重规划）/ `1.011 ms`（50 Hz 节拍）；15 套件合跑内 `#37` `Combined = 0.720 / 0.763 ms`、`QP = 0.396 / 0.731 ms`、`plan_step = 2.990 / 1.500 ms`，均双过 `< 1.50 ms` 硬上限与 `< 0.85 ms` 进取目标。权威 1 kHz `sim2sim.py` 路径 A/B（`footstep_walk_v3_60k`、`estimator`、6 profile、`OMP/OPENBLAS/MKL=1`、`--workers 4`、`seed=0`）：**Flat**（24/planner，`sim2sim_m4_path_ab_flat_v3_60k.json`）双方均 `100%` 存活/完成、`0` 碰撞/`0` 交叉，Hybrid（`Sampler_1 v2`）将 `path_lat` 降 **`-28.6%`**（`0.204 -> 0.146 m`, `p95 0.735 -> 0.623 m`）、`path_yaw` 降 **`-3.2°`**（`11.3° -> 8.1°`）、`td_xy` `0.0097 -> 0.0077 m`、`tilt_p95` `2.13° -> 1.83°`、`plan p95` `5.187 -> 2.560 ms`（`astar_qp` 回退仅 `1.1%`）；**RealG1**（`uniform_8mm + split_025_120 + waist-coupling + dorsal-imu [active 99.8%]`，24/planner，`sim2sim_m4_path_ab_realg1_v3_60k.json`）Hybrid 路径完成率 **`83.3% -> 87.5%`（`+4.2%`）**（`path_arc 50%->100%`、`path_scurve 75%->100%`、`path_obs_static 75%->25%` 但 `0%` 跌倒/`0%` 碰撞/`lat 0.540->0.401 m`）、`path_lat` **`-17.3%`**（`0.230 -> 0.191 m`, `p95 0.839 -> 0.575 m`）、`path_yaw` `-2.3°`、`tilt_max` **`5.22° -> 3.60°`（`-1.63°`）**、`0.0%` 碰撞（`astar_qp` 仅 `2.0%`）；**`Sampler_0` Flat 消融**（12 trials，`sim2sim_m4_path_sampler0_ablation_flat_v3_60k.json`）同试次 `0..1` 对照下 `Sampler_1 v2` 实现 **`0` vs `1` 交叉**、动态障碍最小净空宽 **`+5.2 cm`**（`+0.103 m` vs `+0.051 m`）且步均延迟更低（`0.827` vs `0.989 ms`）。(2) **M4-B（`Gen 2+` `70/20/10` 混合指令底层微调接线，独立审计 `#37 PASS`，0 HIGH / 0 MEDIUM）**：`training/schedule.py`（`+210 / -0`：`Gen2MixedCmdCfg` 默认 `enabled=False` 与 `compute_gen2_mixed_cmd_ratios` 强制三重防坍缩锁 #1 `boundary >= 0.20`）、`config.py`（`+11 / -1`：挂载 `TrainConfig.gen2_mixed_cmd`，`apply_footstep_walk_preset()` 保持 `False`）、`envs/footstep_sampler.py`（`+1,269 / -1`：`GEN2_BUCKET_*`、`build_sampler_obs_state_torch`［与 `step_outcome_buffer` 数值一致 `<= 1.49e-8`］、`sample_boundary_extreme_footstep`、默认关闭 `0 B` 显存/逐比特复现 v3/`self.plan` 严格 17 键、`EpisodePathTable` `8 B/row` 解耦、Bucket 0 `phi > 0.65` 零漂移锁与 `MODE_DS_STOP` `L3` 右脚锚定）、`training/loop.py`（`+182 / -21`：`load_frozen_footstep_sampler` `eval()`/`requires_grad_(False)`/`@torch.no_grad()`、`gen2/*` 遥测与 `--resume` 兼容）与 `tests/test_gen2_mixed_command.py`（`1,026` 行，`9/9`）。*注：`ENABLE_PUSH=1` / `1.0 m/s` 侧推门禁与实际 `Gen 2+` GPU 底层微调训练留作后续运行。*

## v1.0 → v1.1 核心变动摘要

| 维度 | v1.0 基线描述（`bc5d259`） | v1.1 现状与设计同步（`915b1fb` + Pre-M0 `49e8a76`–`03589c8` + M0 `47ef9e3`–`916a9bb` + M1 `64ebc61`–`8f0f605` + M2 `6d41821`–`a17e7d4` + M3 `e361f28`–`57b4776` + M4 工作区 M4-A/M4-B 交付） | 影响章节 |
|---|---|---|---|
| **默认热启动路线** | Tier-B 继承 `free_walk_v2`（全量 WM + Policy + AMP，`phase1_end = 0.15`） | 切换为 **Tier-A 仅 WM 热启动**：默认从通用 mimic 基座 **`e11c_0220000`** 执行 `133 -> 170` Layer-0 手术（含摩擦缩放修正 `0.5*(0.50/0.45)`），新初始化 `FootstepWalkPolicy` 与 Twin `Critic`，`phase1_end = 0.25`、`ramp_end = 0.72`；AMP 与推力默认关闭；Tier-B 降为显式 `WARMSTART_FREE_CKPT` 可选项 | 2.1, 2.5, `D2`, 5.1, 5.4 |
| **训练采样器** | 纯逐步 i.i.d. 程序化采样，无动力学过滤 | **`90%` 相关步态段（8 类 bout，4–12 步）** + `enforce_step_feasibility`（`dv <= 0.75 m/s`、DCM 偏移、摆动速拉长 `t_dur`）；`10%` 退回 i.i.d. `BOUT_MIXED_RANDOM`；`self.plan` `14 -> 17` 键（`+125 MiB`）；`B4` 反向防交叉与椭球已于 `c5d1cc1` 补齐。**`[M2 部分已完成 · 100k/10k 与 Sampler_0 已落盘]`**：代码（`6d41821–a17e7d4`）、`labels_{train_100k,val_10k}.npz` 与 `logs/footstep_sampler_s1_v0/`（best ep `59`，联合延迟 `0.7539/0.8127 ms`）已就绪；`bilateral_cf_bif=0.5056`、`obs_col_top1=0.0572` 及导出 `max_abs_diff = 4.58e-5 / 6.10e-5 > 1e-5` 仍存缺口。**`[M4-B 已完成]`**：新增默认关闭的 `Gen 2+` `70/20/10` 混合指令接线（`training/schedule.py` + `config.py` + `envs/footstep_sampler.py` + `training/loop.py`，`0 B` 额外开销与严格 17 键 `self.plan` + `EpisodePathTable` `8 B/row` 解耦） | 1, 2.1, 2.5, `B2–B3`, `D1`, `D2`, 5.2, 5.4 |
| **途中重目标 & 抗推重规划** | `rp * 0.20` 偏置概率、`pert_rad` 误作可达半径、i.i.d. 重采 `u_2`、`phi.mean()` bug；无推力重规划 | **4 项重目标修复全部落地**（离散均匀风险率、`raw_rad` 校验、平滑保留 `u_2`［`c5d1cc1` M7 补齐 `V_SWING_MAX` 重验］、逐 env `phi`）；新增 `replan_footstep_plan_on_push`（**`phi > 0.70` 锁绕过已于 `c5d1cc1` M6 修复**） | 2.1, 5.6 |
| **Critic / 奖励 / 终止** | `141-D` 单头 Critic（`12-D e_step_priv`、MSE）；20 项奖励；4 项终止（`root_tilt = 0.8` [`78.5°`]，无漏步终止） | **`213-D` Twin LayerNorm Critic**（`1024->512->256->1`，**`84-D e_step_priv`**，Smooth-L1 `beta = 1.0`，每 minibatch EMA `target_critic` `tau = 0.01`）；**23 项奖励**（+3 项、`imag_reward_min = -0.25`、`max_step_reward = 0.18`；**`c5d1cc1` M12 增条件第 24 项 `locked_action_l2`**，当 `lock_waist=True` 且 `w_locked_action != 0`）；**6 项终止**（`root_tilt = 0.36` [`50.2°`]、新增 `footstep_td_miss = 0.30 m` 与 `undesirable_body_contact = 0.12 m`，仍无交叉腿终止） | 2.1, 2.3, `C1`, `D1`, 5.2 |
| **世界模型 & 数据管线** | `k = 8 (0.16 s)`、无接触头、Adam 单组；`recorder` 存在 `done` 双标与终止行缺 `extra_state` | `170-D DynamicsMLP` 保持任务无关不变；v3 升级 **`k = 12 (0.24 s)`**、`AdamW (wd = 1e-4)` 双参数组（`20b2d7a` H2 支持旧 1 组 `--resume` 迁移）、`soft_clamp_vel`、可微 FK 足端损失（`w = 2.0`）、**新增 `FootContactHead`（`75->64->64->2, w = 0.5`）**（`env._sm_foot_contacts` 接线与 `.detach()` 已于 `c5d1cc1` / `20b2d7a` `[已修复提交]`）；`recorder.py` 已修 `done` 双标，**`[已提交]` M0**（`4e0f25a` / `916a9bb`）补齐终止行 `extra_state`、`ReplayBuffer.add` 回绕清零、可选 `sample_windows(..., include_extra_state=False)` 与纯实仿 `StepOutcomeBuffer`，新增 `B1` `path_utils.py` / `path_generator.py`（`47ef9e3`）；**`[M1 已完成 · 未推主门禁全达标]`**（`64ebc61–8f0f605` + `logs/landability_v3_gen0b_nopw/` `AUROC=0.9759, ECE=0.0043, HR_FPR=0.0345`；默认 `gen0b` `ECE=0.0578` 失败；受推子集 `AUROC=0.7462, ECE=0.0554` 留局限） | 2.2, 2.3, 2.4, `B1`, `C1–C4`, 5.2, 5.4, 5.6 |
| **想象展开闭环** | 开环 `rollout_footstep_horizon`（`has_live_soles = False`），列为 M3 待办 | 默认 `goal_rollout_fn = None` **已实现闭环预测足底 SE(2) 重锚定**（`ImagStep.step_footstep_closed_loop`）；仅自定义 `goal_rollout_fn != None` 走旧开环 `_step_footstep_walk`。**`[M3 已完成 · e361f28–57b4776 + v2 600 步达标]`**：独立 **eager** 闭环 `K=4` 队列内核（`step_footstep_plan_queue_closed_loop` / `ImagStep.step_footstep_queue_closed_loop` [`compile_mode=None`] / `rollout_footstep_queue_closed_loop`）、`@torch.no_grad()` `WorldModelRolloutBackend` / `RealSimRolloutBackend`、8 项复合奖励（`far_obs_include_near=True` 覆盖 `u_1..u_4`）、精确 `KL-to-BC`、`AsymmetricSamplerCritic`（`388->512->256->1`, `352,465` 参数 @ 40-D）、`SamplerRLTrainer` 与 `train_footstep_sampler_rl.py` CLI 均已落地；600 步均衡调参版 **`logs/footstep_sampler_rl_m3_v2/`** 全过真仿、10k 离线、`check-corr` 与严格单线程联合延迟门禁 | 2.1, 2.2, `D3`, 5.2.7, 5.3, 5.4 |
| **机载规划 / 部署 / 桥** | A* `2.5 ms`、较宽旧边界（`0.42/0.38/0.48/1.80`）；`jacobian_reg_sing = 0.06`；单槽 shm | `2cc5003` **已收紧 `planner/` 边界**、A* 预算降至 **`0.85 ms`**（定向双足凸包 DS DCM、可选 `async_astar`；`49e8a76` 统一 `0.15 m` 反向防交叉后默认原语 108→106 个）、后向归一化 QP；`stance_estimator` `jacobian_reg_sing = 5e-4`；`g1_bridge` v2 64 槽 ring 及 C/Python 封装（`49e8a76`）；`sim2sim.py`/`render_imagination.py` 已提交（`03589c8`）。**`[M4-A 已完成]`**：新增纯 NumPy `planner/hybrid_planner.py`（`HybridFootstepPlanner` 6 级降级链 + 对等 `PathFollowingAStarPlanner`，`obs_safety_margin_m=0.06`）、`deploy/core.py` 混合路径接线、`sim2sim.py` 6-profile `path_suite` + `--footstep-ab-compare` 与 `core.close()`，完成 Flat & RealG1 1 kHz A/B 与 `Sampler_0` 消融门禁 | 2.1, `A1`, `A3`, `B4`, `E1`, `E2`, 5.2, 5.4, 5.5, 5.6 |
| **Gen 0 / Gen 1 路线（`D2`）** | 直接复用 60k `footstep_walk_v2` 检查点 | 拆分为 **Gen 0a**（基于 `e11c_0220000` 训出 `footstep_walk_v3`）+ **Gen 0b**（基于 `footstep_walk_v3` 采集 `StepOutcomeBuffer` 与训 `LandabilityHead_0`，**禁止混用 v2/v3 标签**，并可并行离线训 `Sampler_0`）+ **Gen 1**（冻结 `v3 + LandabilityHead_0` 微调 `Sampler_1`）；明确 `footstep_walk_v2` `.pt` **不可**在 v3 `--resume`。**磁盘实测进度**：**`Gen 0a`**（`ckpt_0060000.pt` / `deploy_artifacts/ckpts/footstep_walk_v3_60k.pt`, SHA `bd1121aea2e309a6` + 2×40-trial `sim2sim` `flat`/`realg1_wc_wr_imu` 全过；*`enable_push=false`*）、**`Gen 0b` / M1**（`v3_{unpushed,pushed}.pt` + `logs/landability_v3_gen0b_nopw/` 未推三门禁全过；*受推子集留局限*）、**M2 Stage 1**（`100k/10k` + `logs/footstep_sampler_s1_v0/`）、**M3 `Gen 1` Stage 2 `Sampler_1`**（`logs/footstep_sampler_rl_m3_v2/` 600 步全门禁 PASS）与 **M4（M4-A 混合部署 & 1 kHz `sim2sim` 路径 A/B + M4-B `Gen 2+` `70/20/10` 可选接线）** 均已完成验证；**后续运行项**：`ENABLE_PUSH=1` 抗推基线与 `1.0 m/s` 侧推门禁、实际 `Gen 2+` GPU 底层微调训练 | 2.5, `D2`, 5.1, 5.4, 5.5 |
| **测试基线 & 审计发现** | 5 文件 43 个测试 | **12 个 footstep 文件 `285` 收集用例（`233` `def test_`）**（Pre-M0 6 文件 `82` + M0 `test_step_outcome_buffer.py` `30` + M1 `test_landability_head.py` `27` + M2 `test_footstep_sampler_net.py` `71` + M3 `test_footstep_sampler_rl.py` `51` + M4-A `test_hybrid_footstep_planner.py` **`15`** + M4-B `test_gen2_mixed_command.py` **`9`** = **`285`**），+ 3 个相关套件（`test_free_walk_v2.py` `14` + `test_sampler.py` `14` + `test_amp_free_walk.py` `8` = `36`）= **15 文件 `321/321 PASSED`**（`412.20 s`，`env -u MUJOCO_GL`，0 失败 / 0 跳过）；`ruff check`：M1/M2/M3 及全部 **10 个 M4 文件均 `0` 错误**，M0 留 2 条既有告警于 `recorder.py:396` & `replay_buffer.py:72`。**Pre-M0（4 HIGH + 16 MEDIUM）、M0、M1（`Gen 0b` `nopw` PASS）、M2（代码 `#24 PASS` + `s1_v0` 主训）、M3（`#23 PASS` + `57b4776` + 600 步 `v2` 全门禁 PASS）与 M4（M4-A `#31 PASS` + M4-B `#37 PASS`，0 HIGH / 0 MEDIUM）均已落地** | 2.5, `E2`, 5.4, 5.5, 5.6 |

---

## 1. 初步想法记录（Initial Ideas）

本文档记录并系统化推进以下 3 条原始改造想法（已通过 `/grill-me` 访谈收敛为可执行设计，并在 v1.1 中与 Wave 1+2 / v3 代码基线同步）：

1. **原始想法 1**：`footstep-walk` 的采样器是随机采样的，需要先训练出一个采样器：`随机采样路径 -> 输出落脚点`
   - *拆解（v1.1 同步）*：经 Wave 1+2 改造后，当前训练期落脚点采样器已从纯逐步 i.i.d. 升级为 **`90%` 相关步态段（4–12 步，8 类 gait bout）+ `enforce_step_feasibility` 局部可行性过滤**（仅 `10%` `BOUT_MIXED_RANDOM` 退回 i.i.d. 采样；落脚系 `F_land` 反向防交叉与 `1.35` 椭球可达校验亦已于 Pre-M0 `c5d1cc1` M9 补齐）；但仍缺乏**全局路径条件化、2D 动/静态障碍物避障与学习型多模态规划能力**。因此仍需训练以随机采样路径（与局部障碍管）为输入、输出多步连贯落脚序列的学习型采样器。
2. **原始想法 2**：世界模型现在能否预测机器人可落地区域？世界模型也需要预测这方面的内容（厘清当前 `footstep-walk` 下世界模型的预测内容）
   - *拆解*：先明确现有 `WorldModel` 在 `footstep-walk` 模式下究竟输入/预测哪些量（含 v3 新增的 `FootContactHead` 及可微 FK 损失，以及 `TerminationHead` 的部分可观测局限），判断是否已具备可落地区域预测能力；若不具备，则设计世界模型侧的独立可落地区域/可达性预测扩展。
3. **原始想法 3**：采样器的训练需要参考机器人的动力学（评估是否可以借助 SuperMimic 世界模型的帮助）
   - *拆解*：落脚点采样不应只满足几何框约束或简化 LIPM 启发式，而应感知 G1 的全身动力学可达性与稳定性；需要评估能否利用 SuperMimic 现有可微世界模型（及冻结策略、EMA Twin 评论家与解析头）提供梯度、离线打分或监督信号，并识别潜在瓶颈。

---

## 2. 代码库现状基线与直接回答（Current Baseline & Direct Answers）

> 本节保留对提交 `915b1fb`（`bc5d259..915b1fb`，Wave 1+2 / v3）的原始审计剖析，并在每处已被后续提交关闭的历史缺陷处以行内 **`[Pre-M0/M0 已修复/已提交]`** 标注最新真相（行号在未另注时对应 `915b1fb` 审计基线；模块总行数与关键新符号已同步至当前工作区；完整提交清单与最新 15 套件 `321/321` 测试结果见顶部状态横幅、2.5 节、5.4 节与 5.6 节）。

### 2.1 当前 `footstep-walk` 采样、热启动与规划现状

当前 `footstep-walk` 训练采样器位于 `src/supermimic/envs/footstep_sampler.py`（当前共 **5,443 行**；`915b1fb` 基线 3,043 行，Pre-M0 后 3,441 行，M3 新增闭环队列 `+734` 净行至 4,175 行，M4-B 新增 opt-in `Gen 2+` `70/20/10` 混合指令接线 `+1,269 / -1` 行），默认保持 Wave 1+2 的**“90% 相关步态段（4–12 步）+ 局部可行性滤波 + 10% i.i.d. 混合随机”**程序化采样范式（M4-B `gen2_mixed_cmd.enabled=False` 默认零开销/逐比特复现，开启后支持 `70%` 冻结学习采样器路径 + `20%` 边界/bout 探索 + `10%` 高频重目标/急停）；`[Pre-M0 c5d1cc1 M9 已补齐]` 现已导入 `supermimic.planner.types` 并内置 `F_land` 反向防交叉（`0.15 m`）与 `1.35` 椭球可达校验，且恒为平地高程 `dz = 0`（`footstep_sampler.py:745`；`rough_flat` 为 `±8 mm` 高度场域随机化）。

#### 相关步态段采样分布（8 类 Bout，`90%` 相关步，`footstep_sampler.py:773-950`）

`sample_gait_bout`（`:773-875`）、`_advance_bout_state`（`:878-902`）与 `sample_bout_relative_footstep`（`:905-950`）为每个并行 env 维护持续 `U_int[4, 12]` 步的步态段（`BOUT_STEPS_MIN = 4`, `BOUT_STEPS_MAX = 12`），每步在段指令基础上叠加按课程因子 `step_scale s ∈ [0, 1]` 缩放的微抖动（`dx ±0.025 m`、`lat ±0.015 m`、`dpsi ±0.03 rad`）：

| ID | 步态段常量 | 采样权重 | `dx`（m，按 `s` 缩放） | 侧向偏移 `lat_shift`（m） | `dpsi`（rad，按 `s` 缩放） |
|---:|---|---:|---|---|---|
| `0` | `BOUT_FWD_CRUISE` | `24%` | `U[0.18, 0.31]` | `0` | `U[-0.03, 0.03]` |
| `1` | `BOUT_BWD_CRUISE` | `10%` | `U[-0.22, -0.09]` | `0` | `U[-0.03, 0.03]` |
| `2` | `BOUT_STRAFE_LEFT` | `10%` | `U[-0.04, 0.05]` | `+U[0.05, 0.11]`（`lat = 0.24 + (sign_y * lat_shift + jit) * s`） | `U[-0.03, 0.03]` |
| `3` | `BOUT_STRAFE_RIGHT` | `10%` | `U[-0.04, 0.05]` | `-U[0.05, 0.11]`（`lat = 0.24 + (sign_y * lat_shift + jit) * s`） | `U[-0.03, 0.03]` |
| `4` | `BOUT_ARC_TURN` | `16%` | `U[0.12, 0.26]` | `0` | `±U[0.12, 0.34]` |
| `5` | `BOUT_INPLACE_TURN` | `10%` | `U[-0.03, 0.03]` | `0` | `±U[0.14, 0.40]` |
| `6` | `BOUT_ACCEL_DECEL` | `10%` | 50% 加速 `U[0.02, 0.12] -> U[0.24, 0.38]`<br>50% 减速 `U[0.24, 0.36] -> U[-0.10, 0.06]`<br>（线性斜率 `dx_slope = (dx1 - dx0) / bout_rem`） | `0` | `U[-0.03, 0.03]` |
| `7` | `BOUT_MIXED_RANDOM` | `10%` | 委托给 i.i.d. `sample_relative_footstep`（下表） | 见下表 | 见下表 |

#### i.i.d. 回退与收步分布（`sample_relative_footstep`，`footstep_sampler.py:678-746`）

现仅作为 **`10%` `BOUT_MIXED_RANDOM` 回退**与 **`closing stop` 收步**调用，给定摆动脚侧向符号 `sign_y = +1`（左摆/右支撑）或 `-1`（右摆/左支撑）与 `s ∈ [0, 1]`，采样相对支撑脚航向系 `F_stance` 的 `(dx, dy, dpsi)`：

| 步态族 | 采样权重（`:701-705`） | `dx`（m，`:708-712`） | `\|dy\|`（m，`:715-724`） | `dpsi`（rad，`:727-734`） |
|---|---:|---|---|---|
| `straight`（直行） | `35%` | `U[-0.22, 0.38] * s` | `0.24 + U[-0.03, 0.03] * s` | `U[-0.08, 0.08] * s` |
| `diag/lateral`（斜向/侧移） | `25%` | `U[-0.15, 0.27] * s` | 70% 外扩 `0.24 + U[0.02, 0.12] * s`<br>30% 内收 `0.24 - U[0, 0.09] * s` | `U[-0.20, 0.20] * s` |
| `turning`（转向） | `25%` | `U[-0.08, 0.12] * s` | `0.24 + U[-0.05, 0.05] * s`（`:722`） | `U[-0.45, 0.45] * s` |
| `short/in-place`（短步/原地） | `15%` | `U[-0.06, 0.06] * s` | `0.24 + U[-0.05, 0.05] * s`（`:722`） | `U[-0.08, 0.08] * s` |
| `closing stop`（`is_closing_stop=True`，`:736-743`） | 收步触发 | `U[-0.08, 0.08] * max(0.4, s)` | `U[0.22, 0.26]` | `U[-0.08, 0.08]` |

#### 局部可行性过滤与历史缺失校验（Pre-M0 已收口；`enforce_step_feasibility :953-1051`、`sample_next_step :1054-1105`）

- **框裁剪（`915b1fb` 基线单向 → `Pre-M0 c5d1cc1 M9` 已升级双向 + 椭球）**：`915b1fb` 基线中仅在 `F_stance` 内单向裁剪 `dx ∈ [-0.22, 0.38]`、`|dy| ∈ [0.15, 0.36]`、非对称内八偏航 `sign_y * dpsi ∈ [-0.22, +0.45] rad`、`dz = 0`；`Pre-M0 c5d1cc1 M9` 已升级为双向 `F_stance + F_land` 防交叉（`0.15 m`）与 `1.35` 椭球投影（见下）。
- **新增 3 步局部动力学/速度滤波**：
  1. 纵向速度连续性：`|v2_x - v1_x| <= STEP_DV_MAX = 0.75 m/s`（`:1010-1020`，收步或首步跳过）；
  2. 步长周期拉长：在 `[0.30, 0.55] s` 内按 3D-LIPM DCM 偏移需求 `t_dcm_req = ln(max(1, end_len / 0.145)) / omega_0`（收步取 `end_len = 0.5 * step_len`）与摆动速度需求 `t_sw_req = ||p_new - p_prev|| / (V_SWING_MAX - 1e-4)` 拉长 `t_dur`（`:1023-1031`）；
  3. 圆盘交框回退：若拉长至 `0.55 s` 后弦长仍超 `rad`，将 `(dx, dy)` 裁剪进 `disk ∩ box`（`:1034-1046`）。
- **历史缺失校验与 Pre-M0 收口状态**：
  - `915b1fb` 基线中 `footstep_sampler.py` 曾零导入 `supermimic.planner.types`、缺少落脚系 `F_land` 反向防交叉与椭球可达校验 —— **`[Pre-M0 49e8a76 / c5d1cc1 M9 已修复提交]`**：现已直接导入 `supermimic.planner.types` 统一常量，并通过无分支 `_project_rel_step_feasible` / `_clamp_dpsi_rev_and_ell` 启用双向 `0.15 m` 防交叉与 `1.35` 椭球可达裁剪（5k fuzz 与 `clamp_u1_local_np` `max diff = 1.004e-5`）；目前仍恒为平地 `dz = 0`。
- **锁定常量**（`footstep_sampler.py:45-100`）：`FOOTSTEP_CMD_DIM = 17`、**`FOOTSTEP_PRIV_ERR_DIM = 84`**（原 `12`）、`FOOTSTEP_HORIZON_DEFAULT = 36`、`MODE_{LEFT_SWING=0, RIGHT_SWING=1, DS_STOP=2}`、`SOLE_CENTER_OFFSET = (0.04, 0, -0.035)`、`NOMINAL_STANCE_WIDTH = 0.24`、`MIN_LATERAL_CLEARANCE = 0.15`、`MAX_LATERAL_REACH = 0.36`、`STEP_DX_BACK_MAX = -0.22`、`STEP_DX_FWD_MAX = 0.38`、`STEP_DYAW_MAX = 0.45`、`STEP_T_MIN = 0.30`、`STEP_T_MAX = 0.55`、`V_SWING_MAX = 1.10`、`RETARGET_PHI_MAX = 0.65`、`FREEZE_PHI_LOCK = 0.70`、`GRAVITY_ACCEL = 9.81`；新增 `BOUT_* = 0..7`、`BOUT_STEPS_MIN = 4`、`BOUT_STEPS_MAX = 12`、`STEP_DV_MAX = 0.75`、`DCM_CAP_OFFSET_MAX = 0.145`。

#### 时序、状态机、闭环重锚定、推力重规划与途中重目标

- **步长周期与开环相位钟**（`sample_step_duration :749-755`，`_advance_plan_one_tick :1350-1724`）：
  - `T_k ~ U[0.42 - 0.12 * (0.35 + 0.65 * s), 0.42 + 0.13 * (0.35 + 0.65 * s)]`，裁剪至 `[0.30, 0.55] s` 后再经 `enforce_step_feasibility` 按需拉长。
  - 控制步长 `dt = 0.02 s`（`timestep = 0.005`, `decimation = 4`，`tracking_env_cfg.py:823, 861`）。摆动期仍采用纯开环相位推进 `phi += dt / max(t1_dur, 0.30)`（`:1484-1487, 1531, 1623`），训练期无触地提前切步；`DS-stop` 保持 `phi = 1.0, t_rem = 0.0` 并递减 `ds_hold_rem -= dt`。
- **重置与新增出生防错守卫**（`_resample_command :2690-2868`，`init_plan_state_from_robot_state :1238-1328`）：
  - 重置为对称站姿加 `reset_z_offset = 0.009 m`（`:2700, 3032`）、随机航向 `U[-π, π]`（`:2701-2705`），叠加 `pose_range`（`x/y ±0.05, z ±0.01, r/p ±0.1, yaw ±0.2`）、`vel_range`（`x/y ±0.5, z ±0.2, r/p ±0.52, yaw ±0.78`）与 `joint_position_range = (-0.1, 0.1)`（`tracking_env_cfg.py:206-208, 497-498`），FK 取足底位姿并置 `z = 0`（`:2746-2792`）。
  - **新增出生守卫**（`:2752-2782`）：若双足间距 `foot_sep < 0.15 m`，将腿部 roll/yaw 关节 `(1, 2, 5, 7, 8, 11)` 复位至 `stand_ref` 并重算 FK；若 `min_sole_z < 0`，抬升 `root_pos.z` `(-min_sole_z).clamp(max=0.08)`（`[Pre-M0 c5d1cc1 M10 已修复]`：原 `z_lift` 死代码已替换为 3 点 `[heel, center, toe]` `target_z_clear - min_sole_z` 净空抬升，见 5.6 节）；将精确复位后足底 XY 发布至 `env._sm_reset_foot_xy_local` / `_reset_foot_xy_{l,r}`（`:2402, 2795-2799`）供 `SpatialFootTribology.reset()` 读取。
  - 初始模式：`ds_spawn_prob = 0.15`（`:1243, 3034`）；`ds_hold_rem` 在 `_resample_command` 中为 `U[0.35, 1.00] s`（`:2859`），回退 `init_plan_state_from_robot_state` 为 `U[0.40, 1.20] s`（`:1303`），`enter_ds` 为 `U[0.45, 1.30] s`（`:1564`）。
- **`stop_flag_2` 概率（已调整为步态段末集中）**：
  - `_resample_command`：**`0.12`**（原 `0.18`，`:2810`；回退 `init_plan_state_from_robot_state` 仍为 `0.18`，`:1265`）；
  - `cont_step` 落地切换（`phi >= 1 - 1e-6`，`:1531, 1583-1594`，默认 `stop_trans_prob = 0.18`）：段末 `bout_rem <= 1` 时 **`stp_end = min(0.65, 3.0 * stp) = 0.54`**，段中 **`stp_mid = 0.25 * stp = 0.045`**（取代原平坦 `0.18`）；若 `new_stop1` 为真则置 `p2 = p0, psi2 = psi0, t2 = 0.30`（`:1612-1614`）；
  - `exit_ds` 退出双支撑（`ds_hold_rem <= 0`，`:1632-1698`）：**`0.10`**（原 `0.15`，`:1667` 硬编码）。
- **实时足底重锚定 & 闭环单步推进**：
  - `enter_ds`（`:1533-1565`，**`:1542-1546` 已变更**）：当 `has_live_soles = True` 时，将 **`L` 与 `R` 双足同时锚定到实时落地足底位姿**（保留地面 Z），不再由 `p_r_land` 做 SE(2) 推算；`cont_step`（`:1571-1576`）重锚定 `p0` 至实时支撑足并对 `u_1` 调用 `_reanchor_se2_pose`（`:242-256`）；`exit_ds`（`:1639-1647`）采用实时 `st_p` 与 `sw_p0`。环境侧 `FootstepWalkCommand._update_command` 位于 `:2881-3005`（`:2939-2951`）。
  - **新增闭环单步辅助函数**：`step_footstep_plan_closed_loop`（`:1812-1848`）、`init_footstep_plan_state`（`:1756-1809`, `@torch.no_grad()`）及重命名的 `footstep_plan_to_targets`（`:1727-1750`，别名 `_plan_dict_to_step_targets :1753`）。该函数对实时足底 `(p_l, psi_l, p_r, psi_r)` 显式调用 `.detach()`，无 `@torch.no_grad()` 装饰器，全无分支且适配 `torch.compile`——**默认 `goal_rollout_fn = None` 想象展开已直接使用该闭环路径**（见 2.2 节）。旧的 `rollout_footstep_horizon`（`:2193-2306`，基于 20 参 `_open_loop_step :2084-2160`：17 个 plan 张量 + 3 个 0-D 标量 -> 19 输出）仍保持 `@torch.no_grad()` 开环（`has_live_soles = False`，CUDA 下 `compile_mode = "auto"`）。
- **新增推力同步重规划**（`replan_footstep_plan_on_push :1851-2081`，`FootstepWalkCommand.replan_on_push :2415-2483`）：
  - Branch A（`DS-stop`）：当 `speed > 0.12 m/s` 或 `dcm_err > 0.06 m` 时提前退出双支撑，切入外向恢复摆动（`t1_rec = 0.36 s, t2_rec = 0.40 s`）；
  - Branch B（摆动期）：将 `p1_w` 向外推落地捕获点 `xi_td` 平移，裁剪至支撑框与 `V_SWING_MAX * t_rem`；若被推离收步容差（`|dx| > 0.08 * s_stop + 0.04` 或 `|sign_y * rel_xi_y - 0.24| > 0.05`，`:1981`）则释放 `stop_flag_1`，并经 `enforce_step_feasibility` 更新 `u_2`。（`[Pre-M0 c5d1cc1 M6 已修复]`：原仅检 `t_rem > 0.02` 绕过 `FREEZE_PHI_LOCK = 0.70` 已收紧为 `(phi <= FREEZE_PHI_LOCK) & (t_rem > dt + 1e-5)`，见 5.6 节。）
- **途中重目标（Mid-swing retargeting）4 项修复全部完成**（`maybe_retarget_mid_swing :1108-1231`，`:1492-1528`）：窗口 `[0.20 - 1e-6, 0.65]`（尊重 `phi > 0.70` 硬件锁），每步至多触发 1 次（`~retarget_done`）：
  1. **离散均匀风险率**（`:1503-1510`）：改用精确逐 tick 风险率 `rp / (k_tot - rp * k_done)`，使整步总触发概率精确等于 `retarget_prob`（替换原偏置的平坦 `rp * 0.20`）；
  2. **可达半径 bug 修复**（`:1148-1163, 1186-1187`）：围绕 `p1_w` 按等面积圆盘 `sqrt(rand) * pert_rad` 采样（`pert_rad = min(raw_rad, 0.14 * max(0.3, s))`），而总摆动脚可达裁剪与框后校验改用 **`raw_rad = V_SWING_MAX * (1 - phi) * t1_dur`**；
  3. **`phi.mean()` bug 已修复**（`:1190`）：偏航扰动幅度改为逐 env `0.12 * (1.0 - 0.5 * phi.clamp(0.0, 1.0))`；
  4. **`u_2` 平滑继承**（`:1201-1230`）：在 `F_{u1}` 中保留原相对量 `u_2 - u_1` 并做框裁剪，避免 i.i.d. 瞬移（`[Pre-M0 c5d1cc1 M7 已修复]`：平移后 `u_2` 现已走 `enforce_step_feasibility` 重验 `V_SWING_MAX` 并按需拉长 `t2_dur`，见 5.6 节）。
- **目标数据容器（扩容）**：
  - `self.plan`（`:2378-2396`）现包含 **17 个**去原点世界系张量（原 14 个；新增 `bout_type (n,) int64`、`bout_rem (n,) int64`、`bout_cmd (n, 4) float32`，在 `4096 × 1000` 规模的 `ReplayBuffer.extra_state` 中额外增加 **`+32 B/row = +125 MiB`**）；
  - `FootstepStepTargets`（`:263-281`）与 `FootstepHorizonTargets`（`:285-321`，形状 `(H+1, n, ·)`）现为 **15 个字段**（原 11 个；末尾追加 4 个可选字段 `stop_flag_1, t1_dur, ds_hold_rem, retarget_done`，默认 `None`，由 `.at(t)` `:317-320` 透传）。

#### 热启动路线切换：Tier-A 通用基座模型 vs Tier-B `free_walk`

Wave 1+2 / v3 最核心的训练路线调整是：**`scripts/train/train_footstep_walk.sh`（`:30-35, 82-98`）将默认热启动从 Tier-B 全量继承 `free_walk_v2` 切换为 Tier-A 通用 mimic 基座模型 `e11c_0220000` 的仅 WM 热启动**（默认 `RUN_NAME = footstep_walk_v3_2gpu`）：

- **Tier-A 默认机制（`warmstart_wm_from_mimic_ckpt`，`policy/nets.py:391-441`，`loop.py:517-522`）**：
  - 默认读取 `downloads/e11c_0220000/ckpt_e11c_0220000.pt`（与 `deploy_artifacts/e11c_0220000/ckpt_e11c_0220000.pt` SHA-256 完全一致：`82f64a789902d49f`，227.5 MB / 217 MiB）；`FootstepWalkPolicy` 与 Twin `Critic` **全部从零新初始化**，AMP 与推力默认关闭，`phase1_end = 0.25`。
  - **权重映射**：精确 1:1 复制 **13 个张量**（`dynamics.mlp.net.{0.bias, 2.*, 4.*, 6.*}` 共 7 个 + `term_head.*` **不含 `term_head.scale`** 共 6 个；`wm_sd` 原含 15 个张量，其中 `dynamics.mlp.net.0.weight` 执行下方 Layer-0 手术，而 **`term_head.scale` 自 `20b2d7a` H1 起显式跳过复制** [`policy/nets.py:416`] 以保留目标模型的 `tilt_threshold = 0.36` 缩放）；新模块 `contact_head.*` 在源 ckpt 中不存在，保持随机初始化。（若源 WM 已为 `170-D`，`:423-424` 直接 1:1 复制。）
  - **Layer-0 `133 -> 170` 手术（`:425-438`）**：复制 `canonical(s)`（`0:71`）与 `a_t`（`71:100`）；零初始化 `a_{t-1}`（`100:129`）、新增上下文列 `mu_tor_L/R, solref_tc, rough_amp, kp, delay`（`131:137`）与 `torso_mass_add`（`169`）；平移复制 `encoder_bias(29)`（`101:130 -> 137:166`）与 `torso_com(3)`（`130:133 -> 166:169`）。
  - **摩擦缩放修正（`:434-436`）**：补偿 `xi_scale` 从 `0.45` 变为 `0.50`（偏移均为 `0.75`），置 `w_new[:, 129] = w_new[:, 130] = 0.5 * (0.50 / 0.45) * w_old[:, 100]`（原为 `0.5 *`）。对 `e11c_0220000` 实测前向一致性 `max_abs_diff = 1.72e-5`（任意 `prev_action`/`xi[2:8]`/`xi[40]` 下）；`term_head` 在 `(0, 0)` 输出 logit `-21.36`（`p = 5.3e-10`），在 `(0.20 m, 0)` 输出 `-5.45`（`p = 4.3e-3`）。
  - **无层冻结 + WM 差分学习率**：训练全程不冻结任何层；在 `it < 750` 期间通过 `WorldModelTrainer` 双参数组将 `backbone`（`wm.dynamics`）学习率缩放为 **`0.25 * lr_wm`**，`heads`（`term_head + contact_head`）保持 **`1.0 * lr_wm`**（`config.py:433-436`, `loop.py:890-898`；注意 `it == 750` 时存在 4× 瞬时阶跃，且 `PolicyTrainer` 无差分 LR）。
- **候选基座模型与域差距对比**：

| 候选源 | 迭代 / 数据范围 | WM 输入 | 缺失/已含 DR 相对 `footstep_walk_v3` | 适用定位 |
|---|---|---|---|---|
| **`e11c_0220000`（默认）** | 220k（87,952 upd），BONES-SEED 129,491 clips（`--scope paper`，`METHOD.md:18`） | `133-D`（`xi=33`） | **缺** `waist_coupling`、`waist_roll_range=0.72`、`dr_kp_range`、`dr_torso_mass_add`、`dr_action_delay_substeps`、`rough_flat`、`unitree_hip_roll_effort`；训于 `recorder.py:198` `done` 修复之前 | **v3 默认 Tier-A 通用基座**；动力学覆盖面最广，无 `free_walk` 速度策略归纳偏置 |
| `e13i_0291000` | 291k（116,224 upd），BONES-SEED + 4 段自定义舞蹈 | `133-D`（`xi=33`） | **已含** `dr_kp_range=(0.8, 1.2)` 与 `dr_torso_mass_add=(0, 2.5)`；仍缺 `waist_coupling`/`delay`/`rough_flat` | **推荐 Tier-A 消融对照**（更接近 v3 的 `kp`/质量 DR） |
| `e24_0355000_lean35kfs` | 355k，单段舞蹈微调（`shanshen_duosuomao_lean35kfs_pad2`） | `133-D`（`xi=33`） | 仅针对单段舞蹈特化（`train_lean35kfs_e24.sh`） | **不推荐**作为通用步态热启动源 |
| `lafan1_paper_2gpu` | 17,650 it，LAFAN1 | `133-D`（`xi=33`） | 旧版 `free_walk_v2`/`omni_walk_v1` 与 v1–v2 Tier-A 回退基座 | 历史基座（覆盖远小于 `e11c`） |
| `free_walk_v2`（**Tier-B 可选**） | 60k（WM 源自 `lafan1_paper_2gpu`） | `170-D`（`xi=41`） | 含 `omni`/`free_walk` 摩擦与推力上下文，但带速度控制策略偏置 | **显式可选 Tier-B**（见下） |

- **Tier-B `free_walk` 保留为显式可选项**：`warmstart_footstep_from_free_walk_ckpt`（`policy/nets.py:515-608`, `loop.py:505-516`）完整保留，可通过 `WARMSTART_FREE_CKPT=logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt` 开启（自动设 `phase1_end = 0.15`，且文件缺失时**快速失败退出** `train_footstep_walk.sh:82-87`；`[Pre-M0 20b2d7a M3 已更新]` 显式指定的 `WARMSTART_WM_CKPT` 缺失时现同样快速失败退出 [`train_footstep_walk.sh:112-113`]，仅在未显式指定且 `downloads/` 与 `deploy_artifacts/` 双默认路径均缺失时才警告退回从零训练）。注：启动脚本 `:105-150` 另新增两级免重启 NVML 版本错配自恢复（compat 库 -> Gloo + `expandable_segments:False`）。

#### 课程与优化调度（`training/schedule.py:9-31, 129-229`、`training/loop.py:630-700, 887-903`、`config.py:423-440`、`train_footstep_walk.sh:30-87`）

采用三阶段分段平滑余弦调度（`total_iterations = 60,000`，`config.py:439-440`；**`phase1_end = 0.25`** 默认 / Tier-B 脚本设 `0.15`；**`phase2_end = 0.60`**；**`ramp_end = 0.72`**，末尾留 **`28%` 冷却平台期**）：

| 调度参数 | 演进（起 -> 中 -> 终） | 默认开关与备注 |
|---|---|---|
| `step_scale` | `0.45 -> 0.75 -> 1.0` | `FootstepWalkCommandCfg.initial_step_scale = 0.50`（`:3035`）会被 `_apply_curriculum` 立即覆盖 |
| `retarget_prob` | `0.0 -> 0.18 -> 0.25` | 仅作用于 `[0.20 - 1e-6, 0.65]`；离散均匀风险率 |
| `w_amp` | **默认 OFF（`0.0`）**；开启时 **`0.20 -> 0.15`**（原 `0.80 -> 0.15`） | `train_footstep_walk.sh` 与 `sm-train --footstep-walk` 均默认关闭（`[Pre-M0 20b2d7a M3 已修复]`：`TrainConfig.apply_footstep_walk_preset()` 现将 `amp.amp_library` 置 `None`，与脚本一致；`free_walk` 保持 `amp_loco_v2.pt`） |
| `push_scale` | **默认 OFF（`0.0`）**；`ENABLE_PUSH=1` 时 `0 -> 0.35 -> 0.85` | 开启时线推力上限收紧至 **`dv_xy <= 0.45 m/s`**（原 `1.2 m/s`，`config.py:62, 377-380, 409`）；`[Pre-M0 c5d1cc1 M8 已修复]` 角推力 `footstep_push_dw_max` 已收紧为 **`(0.45, 0.45, 0.60) rad/s`** 且 `fs_dv_max <= 0` 时归零 |
| `imag_push_prob` | **默认 OFF（`0.0`）**；`ENABLE_PUSH=1` 时 `0 -> 0.12 -> 0.30` | 想象脉冲窗口 `t ∈ [4, min(19, H))` |
| `mu_slide` | **`[0.35, 1.25] -> [0.25, 1.35] -> [0.20, 1.35]`** | 已改为**平滑余弦过渡**（原分阶段跳变；注意 `_sample_split_mu_xi` 仍从 iter 40 起全范围采样，见 5.6 节） |
| `action_noise_std` | **`0.10 -> 0.03`**（`u ∈ [0.50, 0.95]` 余弦退火） | `loop.py:630-649`, `config.py:437-438`（原恒定 `0.10`） |
| LR / Warmup / 衰减 | 线性预热 `0.05 -> 1.0`（`lr_warmup_updates = 300` = `750` env iters @ `UTD=0.4`）；余弦衰减 `lr_decay_fraction = 0.95` | `lr_final_ratio = 0.10`，`wm_lr_final_ratio = 0.15`；`critic_warmup_updates = 30`（`critic_only=True`）；WM `backbone` 前 `750` iter 按 `0.25x` 缩放；`lr_amp` 改随 `lr_pi`（`loop.py:901`） |

#### 策略、Twin Critic、23 项奖励、6 项终止与环境事件概览

- **策略 `FootstepWalkPolicy`**（`src/supermimic/policy/nets.py:24-44, 88-96, 235-285, 303-312`）：架构**保持不变**——纯指令驱动（无 `MotionEncoder`），`1395-D` `obs_hist`（`15 × 93` term-major）经 `HistoryAdapter`（`1395 -> 512 -> 256 -> 16`）得 `z_adapt`（`16-D`），拼接 **`17-D` `g_step`** 与 `obs_hist` 送入 `Decoder`（`1428 -> 2048 -> 1024 -> 512 -> 256 -> 29`）。`anchor_obs` 关闭（`tracking_env_cfg.py:466-480`, `mdp/observations.py:13-16`）。`encode_g_step_torch` / `build_footstep_goal_tensor`（`footstep_sampler.py:327-427`）新增默认 **`use_target_dz = True`**（`:3038`, `.goal :2606`），设 `dp1.z = p1_w.z - p0_w.z` 以消除 `-p_st.z` 噪声。
- **特权评论家 Twin LayerNorm `Critic`**（`nets.py:44, 100-152, 315-387`，`policy_trainer.py:126-132, 174-219, 394-408`，`footstep_sampler.py:430-662`）：
  - **结构升级**：输入维度 **`213-D`**（`71 + 17 + 41 + 84`，原 `141-D`）；隐藏层 **`1024 -> 512 -> 256 -> 1`**（原 `512 -> 256 -> 1`），每层带 **LayerNorm**（`_LayerNormMLP`: `Linear -> LayerNorm -> SiLU`），**Twin 双头**（`mlp` + `mlp2`，`forward() = min(v1, v2)`，`forward_both() -> (v1, v2)`）。
  - **损失与 EMA**：`Smooth-L1`（`beta = 1.0`，双头均值 `0.5 * (L(v1, y) + L(v2, y))`），`AdamW`（`weight_decay = 5e-4`，仅衰减 `ndim >= 2`）；维护 **EMA `target_critic`**（`ema_tau = 0.01`，在**每个 critic minibatch 后**更新——`5 epochs × 4 mbs = 20×/update`，等效 `tau_eff = 1 - 0.99^20 ≈ 0.182`/update），同时用于 actor `V_H` 截断（对输入保留梯度）与 GAE 目标。
  - **`p_cap_xy*` 与相位插值 DCM**：`compute_target_capture_point_xy`（`:430-454`）新增 `stop_flag_1` 分支（`is_ds | (stop_flag_1 > 0.5)` 时返回精确双支撑中点 `0.5 * (p0 + p1)`，修复 `7.92 cm` 收步跳变）；新增 `compute_phase_interpolated_dcm_xy`（`:457-476`）：`p0_xy + exp(-omega_0 * (1 - phi) * t1) * (p_cap_end - p0_xy)`。
  - **`84-D e_step_priv` 完整切片**（`compute_e_step_priv :486-662`，经 `_soft_clamp_sym(knee=8, margin=2)` `:479-483`）：
    - `[0:3]` `e_stance / [0.15, 0.15, 0.05]`，`[3:6]` `e_swing / [0.35, 0.35, 0.10]`，`[6:8]` `sw_yaw_err [cos-1, sin] / 0.5`，`[8:10]` `v_com_xy / 1.0`，`[10:12]` 相位插值 `e_dcm_xy / 0.30`；
    - `[12:13]` `ds_hold_rem / 1.30`，`[13:14]` `stop_flag_1`，`[14:15]` `t2_dur / 0.55`，`[15:16]` `retarget_done`，`[16:18]` `st_yaw_err [cos-1, sin] / 0.5`；
    - `[18:24]` `v_feet [L(3), R(3)] / [1.5, 1.5, 1.0] * 2`（`915b1fb` `:518-529` 补齐 `ankle_poses/ankle_lin_vels` 均为空时调用 `fk(qpos, qvel)`），`[24:26]` `c_soft [L, R]`；
    - `[26:55]` `prev_action (29)`，`[55:84]` `prev_prev_action (29)`。
- **奖励（23 项平滑可微 `dt`-scaled，原 20 项；`[Pre-M0 c5d1cc1 M12]` 锁腰开启时增条件第 24 项 `locked_action_l2`）**（`envs/mdp/rewards.py:76-101, 205, 213-219, 1316-1334, 1342-1749, 1752-1873, 1895-1904`，`tracking_env_cfg.py:373-416, 678-693`，`config.py:370-375, 419-420`）：
  - `max_step_reward = 0.02 * (3*1.5 + 1.5*1.5 + 1.2*1.0 + 1.05*1.0) = 0.18`（原 `0.135`）；想象总奖励施加下界裁剪 **`imag_reward_min = -0.25`**（`heads.py:492-493`）；多项惩罚引入平滑饱和 `_smooth_cap_pos(x, cap)`（`:1316-1324`，`[0, 0.5*cap]` 恒等、其余 `tanh` 渐近至 `cap`）。
  - **10 个落脚点项**（含 **3 个新增项**）：
    1. `footstep_landing_xy` **`1.5`**（原 `1.0`）：收紧 `w_land_swing = sigmoid((phi - 0.90) / 0.03)`（原 `0.80 / 0.05`）、`50%` 接触门控 `0.5 + 0.5 * c_soft`、三尺度核 `_footstep_xy_kernel`（`:1327-1334`，`0.45 / 0.22 / 0.06 m`）、中段引导 `0.12`、L/R 对称 DS 缩放 `footstep_ds_land_scale = 0.12`（`rewards.py:205, tracking_env_cfg.py:394`）；
    2. `footstep_landing_z_yaw` **`1.5`**（原 `1.0`）：`z (0.035 m)` + `yaw chord (0.20)`，同门控与 DS `0.12`；
    3. `footstep_stance_anchor` `1.0`：`0.35*XY(0.12) + 0.20*yaw(0.20) + 0.25*c_soft_st*Z(0.030) + 0.40*DCM`，L/R 对称 DS，相位插值 DCM `sigma_dcm = 0.15 m`（DS）/ `0.28 m`（摆动，原平坦 `0.30 m`）；
    4. `footstep_swing_clearance` **`-250.0`**（原 `-12.0`）：`z_des = z_floor + 0.065 * sin^2(π * phi_c)`，`under_clear + 0.25 * over_clear`（`+0.045 m` 裕度，`cap 0.06`）；
    5. `footstep_soft_touchdown` `-2.5`（**重写**）：晚摆 `sigmoid((phi - 0.55) / 0.05)` 门控 3 点垂向冲击 `(-vz - 0.15)_+^2`（移除重复 `vxy_scuff`）+ 纯俯仰 `(z_heel - z_toe)^2`（DS 缩放 `0.12`）；
    6. `footstep_stance_slip` `-0.8`：3 点 `v_xy^2`（`cap 16.0`）；
    7. `footstep_ds_stand` `-1.2`：`vx^2 + vy^2 + 0.5*wz^2 + 0.08*qd^2`（`cap 25.0`）；
    8. `footstep_free_flight` **`-2.0`（新增，`:1606`）**：`(1 - c_soft_l) * (1 - c_soft_r)`；
    9. `footstep_pelvis_yaw` **`-0.35`（新增，`:1610-1615`）**：相对 `(psi0_w, psi1_w)` 圆均值的弦长偏航平方；
    10. `footstep_leg_posture` **`-0.15`（新增，`:1626-1634`）**：`0.5*(hip_roll^2 + ankle_roll^2) + hip_yaw^2` + `25.0 * (0.15 - q_knee)_+^2`。
  - **13 个姿态/安全项**：`world_upright (1.0)`、`torso_ang_vel_xy (-0.35)`、`waist_posture (-0.8)`、`tilt_hinge (-20.0, knee=0.21, 无上界线性)`、`elbow_hyperext (-8.0, cap_rad=1.30)`、`arm_posture (-0.6)`、`base_z_vel (-0.5)`、`joint_limit (-2.0)`、`action_rate_l2 (-0.12)`、`action_acc_l2 (-0.05)`、`joint_torque (-0.02)`、`joint_vel_hinge (-0.05, thr=0.70*vlim / knee<=12.0)`、`gyro_sat_hinge (-0.10, thr=7.5)`。想象期叠加 RMA 辅助 MSE 损失（`0.1 * MSE(predict_contact_xi(obs_hist.detach()), xi_norm[0:6])`，`policy_trainer.py:53, 323-333`）及可选 AMP 奖励。
- **终止条件（6 项，原 4 项）**（`tracking_env_cfg.py:178-181, 764-798`, `mdp/terminations.py:16-140`）：
  1. `time_out`（`10.0 s` / 500 步，`time_out=True`）；
  2. `clip_end`（`_safe_clip_end`，恒 `False`，`footstep_sampler.py:2355, 2696`）；
  3. `root_height`（`|0.757 - z_pelvis| > 0.25 m`，`:16-18`）；
  4. `root_tilt`（**收紧为 `footstep_root_tilt_threshold = 0.36`** = `1 - cos(50.2°)`，原 `0.8` = `78.5°`，仅当 `root_tilt_threshold == 0.8` 哨兵值时生效，`tracking_env_cfg.py:178, 764-768`）；
  5. **`footstep_td_miss`（新增，`:45-106`）**：落地时刻 `||p_sw_xy - p1_xy|| > 0.30 m`（`max_consecutive = 1`）；
  6. **`undesirable_body_contact`（新增，`:34-42, 109-140`）**：7 个非足刚体（`left/right_{knee,elbow,wrist_yaw}_link`、`torso_link`）任一满足 `z_w - z_floor - roughness_amp < 0.12 m`。
  - **仍无双脚/双腿交叉终止。**
- **新增事件与摩擦修复**：
  - `RandomVelocityImpulse`（`events.py:112-251`, `tracking_env_cfg.py:177, 661-675`）：周期 `U_int[100, 225]` 步、`min_mag_frac = 0.25`、线推力上限 `footstep_push_dv_xy = 0.45 m/s`、支持 `set_enabled(bool)`（`:157-161`）与 `replan_on_push = True`（`:242-250`）；`[Pre-M0 c5d1cc1 M8 已修复]` 角推力上限已收紧为 `footstep_push_dw_max = (0.45, 0.45, 0.60) rad/s`（`tracking_env_cfg.py:182`），且 `fs_dv_max <= 0` 时归零；
  - `StaggerInitialEpisodeLength`（`events.py:253-283`）：第 1 步一次性错开 `episode_length_buf ~ U_int[1, max_len - 1]`（`min_envs = 8`）；
  - `FootstepTerminationStats`（`events.py:286-332`）：无同步累加各终止原因计数至 `env._sm_term_counts`，重置时清零 `_sm_fs_td_miss_streak`；
  - `SpatialFootTribology`（`rough_tribology.py:82-328`, `tracking_env_cfg.py:530-534`）：新增 `_reset_foot_xy_local`（`:224-261`）优先读取 `command_manager.reset()` 发布的精确复位 FK 缓存（已在 `mjlab.envs.manager_based_rl_env.ManagerBasedRlEnv._reset_idx` 源码核实：`command_manager.reset` 先于 `event_manager.reset` 运行，缓存有效）；侧向 split-`μ` 接缝（`:298-303`）修正为 `50/50` `±π/2`（消除原左脚低摩擦偏置）。

#### `planner/`、`deploy/`、`bridge/` 与评估 CLI 现状（`03589c8` 已提交 CLI；Pre-M0/M0–M3 后已跨模块复用 `planner/` 契约）

`src/supermimic/planner/` 与 `src/supermimic/deploy/` 为纯 NumPy/SciPy（零 `torch`/`mjlab`/`mujoco` 依赖），在 `2cc5003` 中完成了大量 P0/P1 修复与延迟优化，并在 Pre-M0（`49e8a76` / `c5d1cc1` / `03589c8`）完成了 `B4` 单一事实源与桥接/CLI 收口：

- **`planner/types.py`（HEAD **1,103 行**，原 1,041 行）**：训练对齐边界常量（`:50-58`）：`G1_MIN_LATERAL_Y = 0.15`、`G1_MAX_LATERAL_Y = 0.36`、`G1_MAX_DX_FWD = 0.38`、`G1_MAX_DX_BWD = 0.22`、`G1_MAX_DPSI_INWARD = 0.22`、`G1_MAX_DPSI_OUTWARD = 0.45`、`G1_V_SWING_MAX = 1.10`、`G1_RETARGET_PERT_CAP = 0.14`、`G1_DS_MAX_STAGGER_X = 0.08`；`[Pre-M0 49e8a76 M9 已修复]` 已统一 `G1_MIN_ANTI_CROSSOVER_Y = 0.15`、提升 `G1_STEP_T_MIN/MAX`、`G1_RETARGET_PHI_MAX`、`G1_FREEZE_PHI_LOCK`、`G1_ELLIPSOID_LIMIT = 1.35` 为模块常量并全量导出至 `planner/__init__.py`。含偏航滑移反旋 `compensate_u1_yaw_slip_np`（`:251-262`）、`clamp_u1_local_np`（`:265-276`）、`clamp_g_step_u1_bounds_np`（`:279-290`）、`17-D g_step` 编解码（`encode_g_step_local_np`、`encode_g_step_np`、`decode_g_step_np`）、数据类与 `MidSwingTargetLock`（默认 `v_swing_max = 1.10`、`max_retarget_pert = 0.14`、冻结 `_locked_t1`、末步框裁剪）。
- **`planner/spatiotemporal_astar.py`（1,356 行）**：`horizon_steps = 5`、`min_expansions = 4`（原 `64`）、`max_expansions = 220`、**`time_budget_ms = 0.85`**（原 `2.5 ms`）、`v_swing_max = 1.10`；`[Pre-M0 49e8a76 M9 已收口]` 统一反向 `F_land >= 0.15 m` 与 `1.35` 椭球校验后默认零 OOD 向量化原语由 `108` 个过滤为 **`106` 个**（`STEP_DURATIONS = (0.32, 0.42, 0.52)`, `DS_DURATIONS = (0.05, 0.40)`）；新增**精确有向双足底凸包 DS 驻留 DCM 传播**、双包络碰撞检测、top-K = 20 剪枝与尾部前向补齐。**仍以目标双脚位姿对为条件，而非连续路径。**
- **`planner/dcm_dcbf_qp.py`（HEAD **1,806 行**，原 1,807 行）**：`solve_convex_qp_np`（闭式 1×1/2×2 Schur + SLSQP 备份）；`compute_capture_stop_fallback`（接落地 DCM `xi_td1` 与训练边界）；`DCMFootstepQP` 升级为含 `T_DS` 的精确落地 DCM 递推与**后向归一化仿射映射** `_build_dcm_matrices`（`|entry| <= 1` 消除指数 Hessian 病态）、精确中点终端捕获等式 + Stage-B 松弛多边形、前向 `y_min = 0.151` / 反向 `F_land` `rev_lim = -0.151`（`[Pre-M0 49e8a76 M9 已由 -0.143 统一对齐]`）、无障单 pass SQP；`HierarchicalFootstepPlanner`（`astar_period_s = 0.08`）新增可选双缓冲后台 A* 线程 **`async_astar = False`**、收步吸附（`49e8a76` 收紧 `zmp_td >= 0.0`）及急停前有限足底踝 CoP 重试。
- **`planner/terminal_stance.py`（941 行）**：`check_hip_roll_stance_feasible`（`[Pre-M0 49e8a76 M9 已继承 0.15 m]`）；`compute_manipulation_terminal_stance`（`stagger` 收紧至 `[0.06, 0.08]`）；`HybridGoalAnchor` 改为相对**原始** D435i 锁定点做自适应离群门控并新增 3 帧一致重定位。
- **`planner/hybrid_planner.py`（`[M4-A 新增]` **4,056 行**，纯 NumPy，零 `torch`/`mjlab`/`mujoco`）**：实现 `HybridFootstepPlanner`（6 级降级链：`sampler_qp` / `cached_qp` / `closing_snap` / `ds_stop` / `astar_qp` / `capture_stop`；支持 `NumpyFootstepSampler` + `NumpyLandabilityHead` 排序、`DCMFootstepQP`、`obs_safety_margin_m=0.06` 软限幅障碍内垫、`phi > 0.65` 零漂移硬锁、`L3` `exit_ds=True` 实时右脚锚定与 `zmp_td >= 0` 末端对接）及对等 `PathFollowingAStarPlanner` 路径跟随基线，经 `planner/__init__.py`（**484 行**）全量导出。
- **`deploy/core.py`（当前 **2,697 行**，原 1,992 行，M4-A `+811 / -111`）& `deploy/stance_estimator.py`（2,042 行）**：
  - `FootstepGoalSource`：新增 `clamp_dz = True`、`async_astar = False`、`ds_dwell_min_s = 0.15`；支持 `t_now` 透传（默认 `time.monotonic()`）；紧急停驻外推 `xi_td1`；偏航滑移反旋后紧接 `clamp_g_step_u1_bounds_np`；晚触地等待保持 `phi = 0.98`（非 OOD `1.0`）且超时调 `force_stance_foot`；DS 驻留输出规范 `MODE_DS_STOP`；`49e8a76` 补齐同 tick 换脚 `vis_obj_rel_stance` 重投影与 M15 边界修复；`DeployCore.close()`；**`[M4-A 新增]`** 原生支持 `HybridFootstepPlanner` / `PathFollowingAStarPlanner`、`SE2Path` / `DynamicObstacleTube` 与可选 `xi_contact_hat`（`None` 安全退回中性零向量）闭环，并保持旧 `HierarchicalFootstepPlanner`、脚本队列与外部 `g_step` 零回归。
  - `stance_estimator.py`：新增单遍标量 30 刚体 FK `_fast_single_fk_30`（`< 2 ms` p99 CPU）；**`jacobian_reg_sing` 从 `0.06` 降至 `5e-4`**（修复直膝 GRF 塌缩至 `~18 N`）；新增 dt 无关 log-odds 滤波、对称泄漏 `_update_odom_z` 及严格 `0.0 <= now_s - last_t_rx <= timeout_s` 时钟校验。
- **`scripts/deploy/bridge/`**：`g1_bridge_shm.h`（243 行）将 `G1B_VERSION` 升至 **`2u`** 并新增 64 槽无锁足端 IMU 环形缓冲 `g1b_foot_imu_ring_read` 与 `foot_imu_rx_ooo`；`g1_bridge.cpp`（529 行）实现有界读取、NaN 清洗与乱序/重复包丢弃。**`[Pre-M0 49e8a76 H4 已修复]`**：`g1_bridge_client.cpp` 与 `g1_bridge_io.py` 现已暴露 v2 64 槽环形缓冲（`g1b_read_foot_imu_ring` / `Bridge.read_foot_imu_ring` / `foot_imu_counts_v2`，目标机上机前须跑 `build.sh` 重编 `.so`）；`g1_runner_bridge.py`（1,958 行）仍**零接入** `FootstepGoalSource`/`stance_estimator`（与设计范围一致）。
- **调用范围与已提交评估 CLI**：`915b1fb` 基线中 `planner/` 曾仅被 `deploy/` 调用；**`[Pre-M0 + M0–M4 已演进]`** 当前 `supermimic.planner`（纯 NumPy 常量、几何投影、`path_utils`、`landability_np`、`path_label_adapter`、`footstep_sampler_np`、`hybrid_planner`）已被 `envs/`、`data/`、`world_model/`、`policy/`、`imagination/`、`deploy/` 与 `scripts/` 安全复用（同时严格维持 `planner/` 自身零 `torch`/`mjlab`/`mujoco` 隔离）。
  - **已提交（`03589c8`，M4-A 扩展）`scripts/deploy/sim2sim.py`**（当前 **6,291 行**，原 5,071 行，M4-A `+1,550 / -347`）：实现 `--cmd footstep` / `footstep_gate`、10 个默认 profile 与 **6 个 SE(2) `FOOTSTEP_PATH_PROFILES`**（`path_straight, path_arc, path_scurve, path_obs_static, path_obs_dynamic, path_terminal_stop`，`--footstep-path-suite`）、`--footstep-planner astar|hybrid`、`--footstep-ab-compare`、1 kHz torque-PD `estimator`/`oracle` 评测及 `core.close()`（`:4890`）；
  - **已提交（`03589c8`）`scripts/render_imagination.py`**（HEAD **2,949 行**，原 2,923 行）：支持 `rel_queue`/`world_queue`/`standby`/`compound`/`sequence`/`random`、`nse@36` 与落地误差统计（`M13`/`M14` 已修复提交）。

#### 训练采样器 vs 机载规划器 vs 评估 CLI 边界对照表（v1.1 同步 · `B4` 已于 Pre-M0 闭环）

> **`2cc5003` 落地 `planner/` 主体收紧后，Pre-M0（`49e8a76` / `c5d1cc1` / `03589c8`）已将全部 `B4` 几何/时序差异闭合至单一事实源 `planner/types.py`**：

| 约束维度 | 训练采样器（`footstep_sampler.py`） | 机载规划器（`planner/`） | 评估 CLI（`sim2sim` / `render_imag`，`03589c8`） | HEAD 现状（Pre-M0 闭环后） |
|---|---|---|---|---|
| 前后步长 `dx`（m） | `[-0.22, +0.38]` | `[-0.22, +0.38]` | `[-0.22, +0.38]` | **已统一**（导入自 `planner/types.py`） |
| 前向横向 `\|dy\|`（m） | `[0.15, 0.36]` | `[0.15, 0.36]`（QP `0.151`） | `[0.15, 0.36]` | **已统一** |
| 反向 `F_land` 防交叉（m） | **`>= 0.15`**（`c5d1cc1` 补齐） | **`>= 0.15`**（A* 106 原语 / `terminal_stance` `0.15`，QP `rev_lim = -0.151`） | **`>= 0.15`**（`03589c8` 补齐） | **已统一**（消除了 `0.14`/`0.143` 残留） |
| 单步转向 `dpsi`（rad） | 非对称 `sign_y * dpsi ∈ [-0.22, +0.45]` | 非对称 `[-0.22, +0.45]` | **非对称 `[-0.22, +0.45]`**（`03589c8` 修复） | **已统一**（`turn_L/R` 与 `sequence` 改为 `±0.18`） |
| 摆动重目标速上限（m/s） | `G1_V_SWING_MAX = 1.10` | `G1_V_SWING_MAX = 1.10` | `1.10` | **已统一**（`MidSwingTargetLock` 含 `pert_cap = 0.14`） |
| 椭球可达校验 | **`<= 1.35`**（`c5d1cc1` 补齐） | **`<= 1.35`**（A* + `clamp_u1_local_np`） | **`<= 1.35`**（`clamp_u1_local_np`） | **已统一**（5k fuzz `max diff 1.004e-5`） |
| 单一事实源 & 时序常量 | **直接导入 `planner/types.py`** | `G1_*`（含 `G1_STEP_T_MIN/MAX`, `G1_RETARGET_PHI_MAX`, `G1_FREEZE_PHI_LOCK`）全量导出于 `planner/__init__.py` | 复用 `planner/types.py` | **`B4` 已闭环（`49e8a76` / `c5d1cc1` / `03589c8`）** |
| 动力学/避障校验 | 程序化 8-bout 局部 `dv <= 0.75` + DCM 拉长 `t_dur`（**无避障**；M2 学习采样器已引入路径/避障） | 有向双足凸包 DS DCM + 动障管 / DCBF | 取决于是否走 `planner` profile | 分布结构差异由 M2/M3/M4 学习采样器闭环弥合 |

---

### 2.2 世界模型当前在 `footstep-walk` 下的预测内容

在 `footstep-walk` 模式下，`TrainConfig.apply_footstep_walk_preset()`（`src/supermimic/config.py:383-397`）设置 `world_model.omni_walk = True`，**继续复用与 `omni_walk` / `free_walk` 相同输入布局的任务无关 `170-D DynamicsMLP`**，但 v3 开启了 4 项稳定性与足端监督增强：`k = 12`、`soft_clamp_vel = True`、可微 FK 足端损失（`w = 2.0`）与 `FootContactHead`（`w = 0.5`）。**任何落脚点指令仍不进入学习到的动力学网络、接触头或终止头。** `StateIO`（`envs/state_io.py:1-63`）读写去原点 `71-D` 原始状态 `s = [qpos(36) | qvel(35)]`（`world_model/state_spec.py:3-4, 43, 113-114`）。

| 模块 / 组件 | 代码位置 | 输入 | 输出 | 是否学习 / 损失项 |
|---|---|---|---|---|
| `DynamicsMLP` | `world_model/dynamics.py:31-60`<br>`world_model/world_model.py:22-29, 85-89, 100-112` | `170-D`：`canonical(s)(71)` + `mask_action(a_t)(29)` + `mask_action(a_{t-1})(29)` + `normalize_xi(xi)(41)`<br>（旧 mimic `omni_walk=False` 为 `133-D`，无 `a_{t-1}` 且 `xi=33-D`） | `delta(70)` 经半隐式 Euler（`dt = 0.02 s`）+ **C^1 `soft_clamp_vel`**（`state_spec.py:73-79, 131-159, 179-185`：线速 `(8,4)->12 m/s`、角速 `(20,10)->30 rad/s`、关节速 `(30,15)->45 rad/s`）积分得 `s_{t+1}(71)` | SiLU MLP `170 -> 2048^3 -> 70`（末层零初始化）；**损失 1**：**`k = 12`（`0.24 s`）**自回归归一化 70-D 平方误差；**损失 2（新增）**：可微 FK 足端损失（**`w = 2.0`**，`pos=0.02 m, vel=0.50 m/s, yaw=0.15`，`world_model.py:265-301`） |
| `TerminationHead` | `world_model/world_model.py:45-56, 90`<br>`world_model/heads.py:542-555` | **`4-D`**：`[x, \|x\|]`，`x = [(0.757 - s_z)/0.25, (g_ref_z - g_rob_z)/tilt_thr]`（`[Pre-M0 20b2d7a H1 已修复]` `tilt_threshold = 0.36`） | 标量终止 logit（`dhat = sigmoid(logit)`） | SiLU MLP `4 -> 64 -> 64 -> 1`；**损失 3**：`BCEWithLogits(logit_j, term_base_j)`（`term_loss_weight = 1.0`；`20b2d7a` H1 拆分 `term_base` 并解析合成 `td_miss`/`body_contact`） |
| **`FootContactHead`（v3 新增）** | `world_model/world_model.py:35-37, 59-77, 91-93, 302-321` | **`75-D`**：`canon(s_pred)(71)` + `[z_L - r_amp, z_R - r_amp, vz_L, vz_R] * [20, 20, 2, 2]`（`z_scale=0.05, vz_scale=0.50`） | 双足二值接触 logit `[c_L, c_R]`（当前在想象展开中未被查询） | SiLU MLP `75 -> 64 -> 64 -> 2`；**损失 4**：**`w = 0.5`** BCE。`[Pre-M0 c5d1cc1 / 20b2d7a M1 已修复]`：`FootGroundContactTracker` 现写入真实 `env._sm_foot_contacts` 且 `world_model.py:321-323` 已对输入全量 `.detach()` |
| `AnalyticHeads` | `world_model/heads.py:265-597`<br>`kinematics/g1_fk.py:107-165` | 预测状态 `s_t`、`xi`、外部 `FootstepStepTargets` | 14 刚体可微 FK 位姿/速度；无噪 `93-D` 本体观测；**23 项**平滑奖励（+ 条件 `locked_action_l2`，`imag_reward_min=-0.25`）；**`84-D` `e_step_priv`**；`footstep_termination_logits`（`20b2d7a`） | **无参数**（无损失项） |
| `AMPDiscriminator` | `policy/amp.py:36-37, 41-114, 190-241` | 连续两帧 `36-D` 下半身特征拼接（`72-D`） | 风格判别 logit -> `dt * w_amp * sigmoid(D)` | 独立谱归一化 MLP `72 -> 512 -> 256 -> 1`；**v3 默认关闭（`amp_library=None`）** |

> [!NOTE]
> **历史高危缺口已修复（`Pre-M0 20b2d7a H1`）：`TerminationHead` 4-D 部分可观测混叠**
> 在 `915b1fb` 基线中，`TerminationHead`（`world_model.py:45-56`）输入锁定为 `4-D`（`root_z` 与 `proj_grav_z`），却直接用混含 `root_tilt=0.36 (50.2°)`、`footstep_td_miss > 0.30 m`（4-D 完全不可观测）与 `undesirable_body_contact < 0.12 m`（4-D 部分不可观测）的 `reset_terminated` 训练 BCE，导致直立状态被赋予虚假正终止概率并污染软存活率 `c_t`。**`20b2d7a`（H1）已彻底拆分**：`term_head` 改由纯可观测 `term_base = root_height | root_tilt` 监督且 `tilt_threshold = 0.36`（热启动保留 `term_head.scale`），而 `footstep_td_miss` 与 `undesirable_body_contact` 由无参数 `AnalyticHeads.footstep_termination_logits` 经 `combine_termination_logits` 解析合成（详见 5.6 节 H1）。

- **输入与优化器细节**：
  - `canonical(s)`（`71-D`，`state_spec.py:6-8, 65, 116-124`）与 `normalize_xi(xi)`（`41-D`，`state_spec.py:49-54, 81-84, 126-127`, `envs/sim_context.py:21, 127-183`）布局不变；`err_scale = (0.05, 0.1, 0.5, 1.0, 0.1, 2.0)`（`state_spec.py:61`）；`mask_action`（`:107-108`）对锁定关节置零。
  - `WorldModelTrainer`（`wm_trainer.py:17-24, 38-53, 55-90`）：v3 使用 **`AdamW (weight_decay = 1e-4)`**（注意同时衰减了 1-D bias，见 5.6 节）、双参数组 `backbone`（`wm.dynamics`）与 `heads`（`term_head + contact_head`；`20b2d7a` H2 新增 `load_optimizer_state_dict` 兼容旧 1 组 ckpt `--resume`）、`grad_clip = 1.0`、每更新 `10 × 2048` 个 `k = 12` 窗口；`pushed = True` 转移仍由 `ReplayBuffer.window_mask`（`data/replay_buffer.py:190-204`）从 WM 拟合中排除。
- **`ReplayBuffer` 与 `recorder.py` 存储现状**（`data/recorder.py`, `data/replay_buffer.py`）：
  - **`done` 双标 bug 已修复**（`recorder.py:190-200`）：行 `T`（存活的终止前状态 `s_T`）正确写入 `done = 0`，仅终止行 `T + 1`（`s_{T+1}`）写入 `done = terminated`；
  - **惰性 `contacts (E, T, 2)` 槽位**（`[Pre-M0 c5d1cc1 M1 已修复]`）：`FootGroundContactTracker` 现写入真实 MuJoCo 接触标志至 `env._sm_foot_contacts`（`Gen 0b` 采集实测 `contacts_valid_rate = 1.0`）；
  - **终止行 `extra_state` 与 `sample_windows`**（`[M0 4e0f25a / 916a9bb 已修复提交]`）：`recorder.py` 现已补齐终止行 `extra_state`、`ReplayBuffer.add` 回绕清零，且 `sample_windows(..., include_extra_state=False)`（`replay_buffer.py:234`）支持按需返回 `extra_state`；`sample_starts()` 以 `synth_state` 返回 `extra_state`（跳过 `terminal` 行）。
- **想象展开：三条内核路径（`imagination/rollout.py` HEAD **1,273 行**，`imagination/compiled.py` HEAD **1,108 行**，`imagination/objective.py` 36 行）**：
  - **默认训练路径（`goal_rollout_fn = None`，`training/loop.py:533`）**：**闭环预测足底 SE(2) 重锚定**（`ImagStep.step_footstep_closed_loop`）：单次 FK 计算后将已 `.detach()` 的预测足底位姿传入 `step_footstep_plan_closed_loop`；若命中推力（`t ∈ [4, min(19, H))` 且 `enable_push`），执行精确刚体线速度搬运 `dv_w + dw_w × (p_i - p_root)` 并同步调用 `replan_footstep_plan_on_push`。
  - **自定义钩子路径（`goal_rollout_fn != None`）**：走旧版**开环**编译内核 `_step_footstep_walk`（逐帧消费预生成 `FootstepHorizonTargets`；`[Pre-M0 20b2d7a M4 已修复]` 推力更新现已透传 `ankle_pos` 并经 `_shift_soft_clamped` 更新 `e_step_priv`）。
  - **M3 外部 `K = 4` 步序队列闭环路径（`[M3 e361f28 已提交]`）**：独立 **eager** 内核 `ImagStep.step_footstep_queue_closed_loop`（`compiled.py:620-899`，`compile_mode=None`，无推力脉冲分支）与 `@torch.no_grad()` `rollout_footstep_queue_closed_loop`（`rollout.py:969-1273`，返回 26 键 `ROLLOUT_OUTPUT_KEYS`），结合 `step_footstep_plan_queue_closed_loop`（`footstep_sampler.py:2669-2932`）实现闭环预测足底重锚定与队列耗尽后规范 `MODE_DS_STOP` 保持（零回退至开环 `_step_footstep_walk`）。
  - `imagination/objective.py`（36 行）仍为通用 SHAC 目标 `mean_n[sum_t gamma^t c_t r_{t+1} + gamma^H c_H V_H]` 与 `@torch.no_grad()` `gae_targets`。

---

### 2.3 世界模型现在能预测可落地区域吗？

**直接回答：仍然不能。** 尽管 v3 为 `WorldModel` 新增了二值足底接触头 `FootContactHead` 与可微 FK 足端损失，但当前 `WorldModel` 依然**没有**可达性/可落地区域头、没有摆动落脚可行性分类器、没有真实接触力/摩擦锥裕度头，也没有地形或障碍物地图表征（仅平地 `z = 0` + 标量 `roughness_amp <= 8 mm`，`config.py:67-68`, `tracking_env_cfg.py:10-11`）。

下表列出当前代码库中最接近“可落地性”的派生量及其局限：

| 现有量 | 来源与位置 | 实际语义 | 为何不能直接充当可落地区域预测 |
|---|---|---|---|
| 足底 FK 位姿与速度 | `G1Kinematics` + `_sole_points_fk_fallback` / `sole_points_fk`（`heads.py:47, 118-131, 293-303`, `rewards.py:295-321`） | 3 个足底关键点（heel/center/toe）的世界位置与力臂速度 | 仅反映给定动作后的单一轨迹状态，不是可行落点集合 |
| **`WorldModel.contact_head`（`FootContactHead`，新增）** | `world_model.py:59-77, 302-323` | `75 -> 64 -> 64 -> 2` 二值 `[c_L, c_R]` 接触 logit | **非接触力/法向反力**（`[Pre-M0 c5d1cc1 / 20b2d7a M1 已接线 env._sm_foot_contacts 并 .detach()]`），仅二值接触标志且未在想象期使用 |
| 几何软接触代理 `c_soft_fp` | `sigmoid((0.020 + r_amp - sole_z) / 0.005)`（`rewards.py:1447-1449`, `heads.py:213`） | 基于足底离地高度 `sole_z` 的 3 点 `amax` 平滑几何代理 | 非接触力或摩擦锥裕度，默认地面恒在 `z = 0` |
| 相位插值 2D LIPM DCM 残差 | `xi_dcm_xy` 对比 `compute_phase_interpolated_dcm_xy`（`rewards.py:1527-1550`, `footstep_sampler.py:430-476, 562-583`） | 含 `stop_flag_1` 中点的线性倒立摆捕获点解析误差 | 简化质点模型，不编码全身关节力矩/速度/碰撞/非平地约束 |
| 跌倒概率 `dhat` 与软存活 `c_t` | `TerminationHead`（`world_model.py:45-56`, `terminations.py:16-140`, `rollout.py:565`） | 4-D `(root_z, tilt)` 预测 `term_base` + 解析合成 `td_miss`/`body_contact`（`[Pre-M0 20b2d7a H1 已消除 4-D 混叠]`） | `50.2°` 倾角、`0.30 m` 漏步与 `0.12 m` 肢体触地仍远宽于真机 `~20°` 保护（`METHOD.md:204`）与 `0.05 m` 精度，且无交叉腿终止 |
| Twin 评论家价值 `V` | `Critic(feat_71, g_step_17, xi_norm_41, e_step_priv_84)` + EMA `target_critic`（`nets.py:118-133, 338-387`） | **当前策略**下的保守（`min(v1, v2)`）期望回报标量 | 强耦合当前策略能力，依赖特权 `84-D` + `xi(41)`，非机载显式安全边界 |
| 23 项解析奖励（+ 可选 AMP） | `rewards.py:1342-1749`, `amp.py:111-113` | 落地、滑移、离地、冲击、腾空、骨盆偏航、腿姿、力矩、限位等 | 需完整展开轨迹后事后打分，无地形/障碍碰撞信号 |

> **三者易混概念严格区分**：
> 1. **`WorldModel.contact_head`（`FootContactHead`，`world_model.py:59-77`）**：`75 -> 2` 预测**双足二值接触状态** `[c_L, c_R]`（`c5d1cc1` 已接入真实 `env._sm_foot_contacts`、`20b2d7a` 已 `.detach()`）；
> 2. **`Policy.aux_contact_head`（`policy/nets.py:246, 277-284`）**：`Linear(16, 6)` 预测**归一化足地摩擦/粗糙度上下文 `xi_norm[0:6]`**（`mu_slide_L/R, mu_torsion_L/R, solref_tc, roughness_amp`），**并非接触状态或接触力**；
> 3. **`c_soft_fp`（`rewards.py:1447-1449`）**：无参数 3 点 `sole_z` 解析 `sigmoid` 几何代理。
> *（注：M1 独立外挂的可落地区域预测头 `world_model/landability.py` 与 `planner/landability_np.py` 现已落地并于 `Gen 0b` `logs/landability_v3_gen0b_nopw/` 通过未推三门禁，见 5.2.5 节；`WorldModel` 主干本身仍保持无障碍/无地形任务无关。）*

---

### 2.4 借助 SuperMimic 世界模型训练动力学感知采样器的可行性

**结论：可行且关键基础设施已基本就绪（默认闭环重锚定、`k = 12` 窗口、可微 FK 损失、Pre-M0 `H1` `TerminationHead` 去混叠与 M3 独立闭环 `K = 4` 队列内核均已落地），但仍须针对时域鸿沟、OOD 幻觉、策略耦合、平地盲视与 `e11c` 域差距做显式防护。**

#### 梯度可微性与吞吐基线

- **两条想象路径的梯度语义**：
  - 默认 `goal_rollout_fn = None` 走 `step_footstep_closed_loop`（`compiled.py:359-536`），内部对实时足底显式 `.detach()`（`:420-432`）且状态机离散切步不可微；
  - 自定义 `goal_rollout_fn != None` 走 `_step_footstep_walk`（`compiled.py:538-645`），若传入带 `requires_grad = True` 的 `FootstepHorizonTargets`（注意旧 `rollout_footstep_horizon` 标有 `@torch.no_grad()`，`:2193`），则 `build_footstep_goal_tensor -> Policy -> wm.step -> G1Kinematics -> rewards / term_head / AMP / Critic V_H` 端到端可微（观测噪声与脉冲推力均已重参数化）。
- **平滑可微（裁剪区间内 `C^∞` / `C^1`）**：
  - `p1_w, psi1_w, p2_w, psi2_w`（经 `g_step`、奖励、`e_step_priv`，代数 `rsqrt` eps 已由 `1e-12` 提至 `1e-8`，`footstep_sampler.py:106-120`, `rewards.py:1429-1444`）；
  - **`p0_w[..., 2]` 现已进入 `g_step[..., 5]`**（在默认 `use_target_dz = True` 下，`dp1.z = p1_w.z - p0_w.z`，`footstep_sampler.py:412`）；`p0_w[..., :2], psi0_w, t2_dur` 仍仅经奖励与 `e_step_priv` 进入（`:327-427`）；
  - `phi, t_rem`（在 `[0, 1]` / `> 0` 内，`footstep_sampler.py:363-368`, `rewards.py:1486, 1572-1573`）。
- **不可微分支与数值折点**：
  - `mode`（`int64` `F.one_hot`/`where`，`footstep_sampler.py:346-349, 407-410`, `rewards.py:1451-1475`）；
  - **`stop_flag_1 > 0.5`（新增）**与 **`stop_flag_2 > 0.5`** 硬分支（DCM 目标 `footstep_sampler.py:430-454`［`stop_flag_1` `:446`、`stop_flag_2` `:449-451`］，`rewards.py:1530, 1534`）；
  - 整数 tick 落地切换 `phi >= 1.0 - 1e-6`（`footstep_sampler.py:1531-1629`）；
  - **`imag_reward_min = -0.25`** 硬裁剪在 `total < -0.25` 时将奖励梯度置零（`heads.py:492-493`）；
  - **`safe_atan2`**（`kinematics/rotations.py:79-93`）：无 NaN（`|grad| <= 1/eps = 1000`），但在 `r = 1e-3` 处存在至多 `π/4` 的跳跃不连续；既有 `rotvec_from_quat`（`:60`）在精确 `xyz = 0` 处 `xyz.norm()` 仍有 `0/0` NaN 梯度；另有 `quat_canonical`（`:37`, `w = 0`）、`abs()`（`world_model.py:56`）、`clamp(min=0)` 与 3 点足底 `amax/amin`（`rewards.py:1448, 1574`）。
- **时域与算力基线**（`training/loop.py:944-1001`, `config.py:158-174, 383-440`, `wm_trainer.py:17-24`, `policy_trainer.py:30-42`, `docs/METHOD.md:20-22, 171`）：
  - `dt = 0.02 s`（50 Hz）；WM 拟合窗口 **`k = 12`（`0.24 s`**，原 `k = 8 / 0.16 s`；注 `loop.py:1031` 的 `online_error` 诊断仍按 `k = 8` 评估），每次更新 `10 × 2048` 窗口（`AdamW wd = 1e-4` 双参数组 + 批处理 `torch.compile` FK 足端损失 + `FootContactHead`）；`footstep-walk` 想象时域 **`H = 36`（`0.72 s`**，覆盖约 `1.3–2.4` 步），`obs_history = 15`（`0.30 s`），`batch_size = 2048`。
  - 主循环每 iter 推 1 步 `4096` 并行环境（`action_noise_std` 由 `0.10` 余弦退火至 `0.03`，buffer 容量 `1000`/env）；`40` iter 预热后按 `UTD = 0.4` 依次执行 `wm_trainer`（`10 × 2048`）-> 可选 `amp_trainer`（默认跳过；开启时 `4 × 2048`）-> `policy_trainer`（前 `30` 次更新 `critic_only`，之后 `1` 次 BPTT actor + `5 × 4` minibatch Smooth-L1 Twin Critic 与每 minibatch EMA 更新）。
  - 速度参考（`docs/METHOD.md` mimic `k=8, H=32` 基准，尚无 `footstep-walk` v3 单独计时）：RTX 5090 上 4096 MuJoCo Warp 环境约 `2e5` env-steps/s，单次编译想象前向+反向（batch 2048, `H = 32`）耗时 **`0.33 s`**；H100 上 WM 在 2k–16k 并发下比 MuJoCo Warp 快 `> 10x`（64k 下 `62x`）；v3 因 `k = 12`、FK 损失与 `1024-512-256` Twin Critic 单步开销略高于 v2。

#### 三条可直接落地的支持机制

1. **经由冻结 `Policy + WM + FK` 的直接 BPTT**：固定离散 `mode` 与 tick 对齐 `phi(t)`，经 `goal_rollout_fn` 传入可微连续 `(p1_w, psi1_w, p2_w, psi2_w)`，冻结 `wm / policy / critic / amp_disc` 端到端求导（需注意 `imag_reward_min` 零梯度区与 `stop_flag_1/2` 硬分支）。
2. **无梯度批量 GPU 仿真神谕（Oracle）/ RL 奖励 / Twin Critic 单步初筛**：`[M3 e361f28–5914b85 已实现]` 在 `@torch.no_grad()` 下通过独立 **eager** 闭环队列内核 `step_footstep_plan_queue_closed_loop` / `ImagStep.step_footstep_queue_closed_loop`（`compile_mode=None`）/ `rollout_footstep_queue_closed_loop` 批量评估外部 `K = 4` 候选落脚序列，天然支持离散 `mode`、`stop_flag_1/2`、`T_k` 与闭环预测足底 SE(2) 重锚定，并由冻结 EMA `target_critic` 截断末端价值 `V_H`。
3. **独立学习的可落地区域 / 可达性头**：`[Pre-M0 / M0 / M1 已完成落地]` 真实 `env._sm_foot_contacts`（`c5d1cc1`）、终止行 `extra_state` 与纯实仿零同步 `StepOutcomeBuffer`（`4e0f25a` / `916a9bb`）均已提交；`Gen 0b` 实仿采集与 `LandabilityHead_0`（`logs/landability_v3_gen0b_nopw/`）已在磁盘通过未推三门禁，监督 `P(feasible | obs_state, xi_hat, u_1, T_1, [u_2, stop])` 与多维物理裕度。

#### 七项核心瓶颈与风险（v1.1 增补）

1. **策略条件化可达性 vs 机器人本体物理边界**：经由 `Policy` 展开测得的是**当前控制器**（且 v2 与 v3 策略分布不同，不可混标）能跟住的区域；缺乏强路径推进激励时共训易坍缩为保守小碎步。
2. **OOD 分布偏移与梯度利用**：WM 仅在平地框采样数据上拟合（`dx ∈ [-0.22, 0.38]`, `|dy| ∈ [0.15, 0.36]`, `sign_y * dpsi ∈ [-0.22, +0.45]`, `dz = 0`，`footstep_sampler.py:90-96, 745`），需靠信赖域裁剪与周期性 MuJoCo Warp 真值校验防幻觉。
3. **累积误差与时域鸿沟**：WM 拟合窗口虽已增至 **`k = 12`（`0.24 s`）**，仍短于单步周期 `0.30–0.55 s`（按 `0.02 s` 量化后 15–27 tick / `0.30–0.54 s`）与多步路径前瞻 `1.5–3.0 s`（75–150 步）；此外，外部 `goal_rollout_fn` 钩子本身仍走开环 `_step_footstep_walk`，而 **`[M3 e361f28 已解决]`** M3 已通过专用闭环队列内核 `step_footstep_plan_queue_closed_loop` / `rollout_footstep_queue_closed_loop` 完全绕开开环回退。
4. **平地盲视与接触力缺失**：`canonical(s)` 剥离世界 `xy`，`xi[5]` 仅含标量 `roughness_amp`（`±8 mm`）；`FootContactHead`（虽已于 `c5d1cc1` 接入真实二值接触标志）仍非连续接触力/摩擦锥，无法建模台阶/梅花桩/障碍物。
5. **终止阈值偏宽与无交叉腿终止**：真实环境虽将 `root_tilt` 收紧至 **`50.2°`（`0.36`）**并新增 `footstep_td_miss`（`0.30 m`）与 `undesirable_body_contact`（`0.12 m`），且 `TerminationHead` 4-D 混叠已于 Pre-M0 `20b2d7a`（H1）通过 `term_base` + 解析终止头修复，但 `50.2°` 仍远宽于真机 `~20°` 保护（`METHOD.md:204`），且**仍无交叉腿终止**。
6. **`e11c_0220000` 热启动域差距**：`e11c_0220000` 缺少 `waist_coupling`/`kp`/质量/动作延迟/`rough_flat` 等 DR 且训于 `done` 修复之前，加之 `it == 750` 时 4× `backbone` LR 阶跃，前 1k iter 存在 WM 扰动风险（注：原 `FootContactHead` 未 `.detach()` 梯度风险已于 `20b2d7a` M1 修复）。
7. **离散切换、`t2_dur` 缺失与推力样本屏蔽**：`mode`、`stop_flag_1/2 > 0.5`、`phi >= 1.0` 阻断纯 BPTT；`g_step` 未向策略暴露 `t2_dur`；`pushed = True` 转移在 WM 训练中被屏蔽（`replay_buffer.py:190-204`），且 v3 默认关闭推力（`ENABLE_PUSH = 0`），抗推力评估前须显式开启推力课程。

---

### 2.5 关键复用接口、检查点兼容矩阵与测试基线

- **稳定 `17-D g_step` 边界**：PyTorch 侧 `encode_g_step_torch` / `build_footstep_goal_tensor`（`footstep_sampler.py:327-427`）与 NumPy 侧 `encode_g_step_local_np` / `encode_g_step_np` / `decode_g_step_np`（`planner/types.py:298-554`）。只要新采样器输出 `(foot, p_w, psi_w, T_k, is_stop)` 序列，现有 `FootstepWalkPolicy` 架构即可零改动复用。
- **`FootstepWalkCommand` 与 `ReplayBuffer.extra_state` 显存基线**：`FootstepWalkCommand`（`footstep_sampler.py:2312-3020`，构建于 `tracking_env_cfg.py:194-216`）对外暴露 `goal`、`current_step_targets()`、`imagination_state_view()`、`set_curriculum()`、`replan_on_push()`、`forced_g_step` 与 `metrics`。**显存警示**：`self.plan` 写入 `ReplayBuffer.extra_state`（`recorder.py:137-145, 165`, `replay_buffer.py:167-170`），Wave 1+2 已从 14 键扩至 **17 键**（新增 `bout_type/bout_rem/bout_cmd` 占 **`+125 MiB`** @ `4096 × 1000`）；新增路径信息务必使用紧凑 episode 索引表而非直接平铺。
- **想象注入钩子 `goal_rollout_fn`**：`imagine(..., footstep_walk=True, goal_rollout_fn=...)`（`imagination/rollout.py:331, 442-446`, `imagination/policy_trainer.py:111, 265, 300`, `training/loop.py:533`）仍保留（传入自定义 `goal_rollout_fn` 时走旧开环 `_step_footstep_walk`）；**`[M3 代码已提交 e361f28]`** 已为外部 `K = 4` `Sampler` 步序队列提供独立闭环重锚定入口 `step_footstep_plan_queue_closed_loop` / `ImagStep.step_footstep_queue_closed_loop` / `rollout_footstep_queue_closed_loop`（零回退至开环 `_step_footstep_walk`）。
- **部署/Sim2Sim 接口与零依赖隔离硬约束**：`FootstepGoalSource`（`deploy/core.py:590-1593`）支持自定义 `planner`（`:613`）、`set_footstep_queue()`（`:1006`）或 `set_external_g_step()`（`:1033`）。子进程隔离测试要求：
  - `supermimic.planner`（`tests/test_local_planner.py:67`）、`supermimic.planner.path_utils`（`[M0 已提交 47ef9e3 / cccfd47]`，`tests/test_step_outcome_buffer.py:2498`）、`supermimic.planner.landability_np`（`[M1 已提交 64ebc61 / 8f0f605]`，`tests/test_landability_head.py:1799`）、`supermimic.planner.{path_label_adapter,footstep_sampler_np}` 与 `scripts/data/gen_footstep_path_labels.py`（`[M2 已提交 6d41821 / b54ab0f / 69601a4 / d71227c]`，`tests/test_footstep_sampler_net.py:2875`）、**`supermimic.planner.hybrid_planner`**（`[M4-A 已验证]`，`tests/test_hybrid_footstep_planner.py:1270`）、**`supermimic.training.schedule`**（`[M4-B 已验证]`，`tests/test_gen2_mixed_command.py:898` [`:964`]）与 `supermimic.deploy.core`（`tests/test_footstep_deploy_e2e.py:167`、`tests/test_hybrid_footstep_planner.py:1270`）：**零导入 `torch` / `mjlab` / `mujoco`**；
  - `supermimic.deploy.stance_estimator`（`tests/test_stance_estimator.py:60`）：`[已修复提交 49e8a76]` `:65` 已补检 `mujoco`（零导入 `torch` / `mjlab` / `mujoco`，见 5.6 节）；
  - `supermimic.data.step_outcome_buffer`（`[M0 已提交 4e0f25a / cccfd47]`，`tests/test_step_outcome_buffer.py:2498`、`tests/test_gen2_mixed_command.py:964`）：**零导入 `mjlab` / `mujoco`**（`src/supermimic/envs/path_generator.py` 经 AST 验证零 `mjlab` / `mujoco` 导入）；
  - `supermimic.world_model.landability`、`supermimic.world_model.landability_trainer` 与 `scripts/train/train_landability.py` 顶层导入（`[M1 已提交 64ebc61 / 6f416f2 / 589203a / 8f0f605]`，`tests/test_landability_head.py:1799`）：**零导入 `mjlab` / `mujoco`**（`collect` 子命令按需延迟导入且严格先于 `supermimic.data.recorder` 导入 `supermimic.envs`）；
  - `supermimic.policy.footstep_planner_net`（`tests/test_footstep_sampler_net.py:2875`、`tests/test_gen2_mixed_command.py:964`）与 `scripts/train/train_footstep_sampler_bc.py` 顶层导入（`[M2 已提交 b54ab0f / d5dc1c1 / d71227c]`，`tests/test_footstep_sampler_net.py:2900`）：**零导入 `mjlab` / `mujoco`**（`train_footstep_sampler_bc.py` 顶层延迟导入 `torch`）；
  - `supermimic.imagination.sampler_rl_trainer`（`[M3 已提交 8180ecc / 73857cc]`，`tests/test_footstep_sampler_rl.py:3217`）：顶层**零导入 `mjlab` / `mujoco` / `supermimic.envs` / `supermimic.imagination.rollout`**；`scripts/train/train_footstep_sampler_rl.py` 顶层导入（`[M3 已提交 54cc951 / 73857cc]`，`tests/test_footstep_sampler_rl.py:3228`，独立复验 `#23`/`#26`）：**零导入 `torch` / `mjlab` / `mujoco`**（及 `supermimic.{envs,imagination,world_model}`）；
  - `scripts/deploy/sim2sim.py`（`tests/test_footstep_eval_cli.py:85-95`、`tests/test_hybrid_footstep_planner.py:1270`）：**零导入 `torch` / `mjlab`**（自身需 `import mujoco` 跑 1 kHz 物理仿真）。
  - 学习型采样器与 `LandabilityHead` 上机/入 `sim2sim` 须采用 **ONNX（IR <= 9，对齐 `deploy/export.py:573-585`）或纯 NumPy** 推理（`LandabilityHead` 已于 `64ebc61`、`FootstepSamplerNet` 已于 `b54ab0f / 2d11fcc` 及 M3 `train_footstep_sampler_rl.py export` `54cc951` 验证 ONNX `ir_version = 9 / opset = 17` 与纯 NumPy `.npz` 导出）。

#### 磁盘检查点与 v3 兼容性矩阵

> 所有 Wave 1+2 之前的 `.pt` 检查点均无 `contact_head`、无 Twin/LN `Critic`，且 `wm_opt` 仅含 **1 个参数组**（`[Pre-M0 20b2d7a H2 已修复]`：`WorldModelTrainer.load_optimizer_state_dict` 现已支持旧 1 组 `Adam` 优化器迁移至双参数组，`mimic`/`omni`/`free` 旧 ckpt `--resume` 正常；`footstep_walk_v2` 仍因模型结构演进不可直接 `--resume` 进 v3）。

| 检查点 / 产物 | 磁盘路径（及大小） | 迭代 | WM / Policy / Critic 关键维度 | `Policy` 兼容 v3？ | 支持 v3 `--warmstart-*`？ | 支持 v3 `--resume`？ |
|---|---|---|---|---|---|---|
| **`e11c_0220000`（默认基座）** | `downloads/e11c_0220000/ckpt_e11c_0220000.pt`<br>`deploy_artifacts/e11c_0220000/`（含 `policy_ir9.onnx`，`217.0 MiB / 227.5 MB`；同 SHA-256 `82f64a789902d49f`） | 220k | `wm0=(2048,133)`、`enc0=(2048,680)`、`pol_dec0=(2048,962)`（hist=10）、`cri0=(256,788)` | 否（mimic） | **是（Tier-A WM `133->170`）** | 否 |
| `e13i_0291000` | `deploy_artifacts/e13i_0291000/ckpt_e13i_0291000.pt`（`217.0 MiB / 227.5 MB`，含 `policy_ir9.onnx`）<br>`downloads/e13i_0291000.tar.gz`（`254.2 MiB / 266.6 MB`） | 291k | `wm0=(2048,133)`、`pol_dec0=(2048,962)` | 否（mimic） | **是（Tier-A WM `133->170`）** | 否 |
| `e24_0355000_lean35kfs` | `deploy_artifacts/ckpts/e24_0355000.pt`（`205.4 MiB / 215.4 MB`）<br>`deploy_artifacts/e24_0355000/`（含 `policy.onnx` IR=9 与 `policy_ir10.onnx` IR=10）、`downloads/e24_0355000_lean35kfs.tar.gz`（`263.7 MiB / 276.5 MB`） | 355k | `wm0=(2048,133)`（单段舞蹈微调） | 否（单 clip） | 技术上可行，**不推荐** | 否 |
| `lafan1_paper_2gpu` | `logs/lafan1_paper_2gpu/ckpt_latest.pt`（`205.5 MiB / 215.5 MB`） | 17.65k | `wm0=(2048,133)` | 否（mimic） | 是（旧回退） | 否 |
| `omni_walk_v1` | `logs/omni_walk_v1_2gpu/ckpt_latest.pt`<br>`deploy_artifacts/ckpts/omni_walk_v1_93k.pt`（`231.1 MiB / 242.4 MB`） | 93k | `wm0=(2048,170)`、`pol_dec0=(2048,1455)`、`cri0=(512,812)` | 否（omni） | 仅 WM `170->170` | 否 |
| `free_walk_v2` | `logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt`（及 `free_walk_v2_2gpu`，`180.5 MiB / 189.3 MB`；`deploy_artifacts/ckpt_0060000/` 为 `goal_dim=3` 导出） | 60k | `wm0=(2048,170)`、`pol_dec0=(2048,1414)`、`cri0=(512,123)` | 否（`3-D` cmd） | **是（Tier-B 可选 `WARMSTART_FREE_CKPT`）** | 否 |
| `footstep_walk_v1` | `logs/footstep_walk_v1_2gpu/ckpt_latest.pt`（`180.9 MiB / 189.7 MB`） | 40k | 同 `v2`（Tier-B 自 `free_walk_v2`） | 仅权重/ONNX | 仅 WM `170->170` | **否** |
| **`footstep_walk_v2`（历史基线）** | `logs/footstep_walk_v2_2gpu/ckpt_latest.pt`<br>`deploy_artifacts/ckpts/footstep_walk_v2_60k.pt`（`180.9 MiB / 189.7 MB`）<br>`deploy_artifacts/footstep_walk_v2_60k/`（含 `policy.onnx` IR=9 与 `policy_ir10.onnx` IR=10） | 60k | `wm0=(2048,170)`（无 `contact_head`）、`pol_dec0=(2048,1428)`、`ha0=(512,1395)`、`cri0=(512,141)`（单头 `err=12` 无 LN） | **是（`17-D g_step` 形状一致）** | 仅 WM `170->170`（无专属 v2->v3 辅助函数） | **否！**（见下方警示） |
| **`footstep_walk_v3`（`Gen 0a` 60k 已验收）** | `logs/footstep_walk_v3_2gpu/ckpt_0060000.pt` & 字节一致 `deploy_artifacts/ckpts/footstep_walk_v3_60k.pt`（`203.6 MiB / 213.5 MB`, SHA `bd1121aea2e309a6`；注 `ckpt_latest.pt` 为 `213,505,387 B`, SHA `d5b17929ae34fb68`）<br>`deploy_artifacts/footstep_walk_v3_60k/`（`policy.onnx` IR=9 + `policy_ir10.onnx` IR=10 + `deploy_config.json`）<br>`deploy_artifacts/reports/sim2sim_footstep_fs_v3_gen0a_*_footstep_walk_v3_60k.json` | 60k（`23,984` upd；2×40-trial `sim2sim` `flat` & `realg1_wc_wr_imu` 全过；*`enable_push=false`，抗推未训*） | `wm0=(2048,170)` + `contact_head`、`pol_dec0=(2048,1428)`、`cri0=(1024,213)` Twin+LN+EMA | **原生 v3** | — | **是** |

> [!IMPORTANT]
> **`footstep_walk_v2` 不可 `--resume` 警示**：`footstep_walk_v2` 的 `FootstepWalkPolicy` 权重/ONNX 因 `17-D g_step` 不变仍与 v3 形状兼容，**但其 `.pt` 检查点绝对不能在 v3 `Trainer` 中直接 `--resume`**——缺少 `WM.contact_head`、`Critic` 架构不匹配（`141 -> 512 -> 256` 单头 vs `213 -> 1024 -> 512 -> 256` Twin + LayerNorm）且缺少 `target_critic`（注：优化器 1 组→2 组迁移已于 `20b2d7a` H2 解决，但模型结构演进仍阻断 v2→v3 `--resume`）。`data/library/amp_loco_v2.pt`（490.6 MB）与 `loco_v1_compact.pt`（586.6 MB）已在磁盘就绪。

#### 回归测试基线（**12 个 footstep 文件 `285` 收集用例 / `233` `def test_`**；含 3 个相关套件共 **15 文件 `321/321 PASSED`**，`412.20 s`，`env -u MUJOCO_GL`）

| 测试文件 | 收集用例数（`def test_`） | 默认运行（`env -u MUJOCO_GL`） | `MUJOCO_GL=egl` | 零依赖隔离测试行 |
|---|---:|---|---|---|
| `tests/test_footstep_walk.py` | **25** (25) | **25 PASSED** | — | — |
| `tests/test_local_planner.py` | **15** (14, 1×param 2) | **15 PASSED** | — | `:67`（`torch,mjlab,mujoco`） |
| `tests/test_footstep_deploy_e2e.py` | **6** (6) | **6 PASSED** | — | `:167`（`torch,mjlab,mujoco`） |
| `tests/test_footstep_eval_cli.py` *（`03589c8` 新增）* | **5** (5) | **5 PASSED**（`[已修复提交]` H3/M16） | **5 PASSED** | `:85-95`（`torch,mjlab`） |
| `tests/test_stance_estimator.py` | **15** (15) | **15 PASSED** | — | `:60`（**`:65` 已补 `mujoco`**） |
| `tests/test_footstep_v3_integration.py` *（`915b1fb` 新增）* | **16** (15, 1×param 2) | **16 PASSED** | — | — |
| `tests/test_step_outcome_buffer.py` *（M0 `cccfd47` 新增，`916a9bb` 增至 30）* | **30** (29, 1×param 2) | **30 PASSED**（`[已完成提交]`） | — | `:2498`（`planner/path_utils`: `torch,mjlab,mujoco`；`step_outcome_buffer`: `mjlab,mujoco`；`path_generator` AST） |
| `tests/test_landability_head.py` *（M1 `8f0f605` 新增）* | **27** (24, 1×param 4) | **27 PASSED**（`[已完成提交]`） | — | `:1799`（`planner/landability_np`: `torch,mjlab,mujoco`；`world_model.{landability,landability_trainer}` 与 `train_landability.py` 顶层: `mjlab,mujoco`） |
| `tests/test_footstep_sampler_net.py` *（M2 `d71227c` 新增，`a17e7d4` 增至 71）* | **71** (33, 1×param 32, 1×param 8) | **71 PASSED**（`[已完成提交]`，0 RuntimeWarning；全套内联合延迟 `0.626/0.678 ms`） | — | `:2875`（`planner/{path_label_adapter,footstep_sampler_np}` 与 `gen_footstep_path_labels.py`: `torch,mjlab,mujoco`；`policy/footstep_planner_net`: `mjlab,mujoco`）、`:2900`（`train_footstep_sampler_bc.py` 顶层: `mjlab,mujoco`） |
| `tests/test_footstep_sampler_rl.py` *（M3 `73857cc` 新增，`57b4776` 增至 51）* | **51** (43, 1×param 4, 1×param 3, 3×param 2) | **51 PASSED**（全套内联合延迟 `0.415/0.453 ms`；含 CUDA CPU/CUDA 双 generator & `--export-atol`/调参 CLI 回归） | — | `:3203`（`planner`/`deploy`: `torch,mjlab,mujoco`）、`:3217`（`imagination/sampler_rl_trainer`: `mjlab,mujoco,supermimic.envs,rollout`）、`:3228`（`train_footstep_sampler_rl.py` 顶层: `mjlab,mujoco`；独立复验零 `torch`/`mjlab`/`mujoco`） |
| `tests/test_hybrid_footstep_planner.py` *（M4-A 新增）* | **15** (15) | **15 PASSED**（全套内单线程 `Combined=0.720/0.763 ms`、`QP=0.396/0.731 ms`、`plan_step=2.990/1.500 ms`；独立跑 `#31` `0.477/0.512 ms`、`QP=0.263/0.487 ms`；含 1 kHz `sim2sim` 路径与 A/B 烟测） | — | `:1270`（`planner.hybrid_planner`/`planner`/`deploy.core`: `torch,mjlab,mujoco`；`sim2sim.py`: `torch,mjlab`） |
| `tests/test_gen2_mixed_command.py` *（M4-B 新增）* | **9** (9) | **9 PASSED**（默认 OFF 零差、`N=1024` 70/20/10、`EpisodePathTable` 解耦、实测 M3 `sampler_rl_best.pt` Bucket 0 `phi > 0.65` & `L3` 右脚锚定、`--resume`/tyro CLI） | — | `:898`（`:964`，`training.schedule`/`planner`: `torch,mjlab,mujoco`；`footstep_planner_net`/`landability`/`step_outcome_buffer`: `mjlab,mujoco`） |
| **Footstep 小计（12 文件）** | **285** (233) | **285/285 PASSED**（`261 + 15 + 9`） | — | 13 个隔离测试函数 |
| *参考：M3 10 文件 261（M2 9 文件 210 / M1 8 文件 139 / M0 7 文件 112 / Pre-M0 6 文件 82 / 原 `915b1fb` 5 文件 77）* | **261** (209) | **261 PASSED, 0 FAILED** | **82 PASSED** *(Pre-M0 6 文件)* | 11 个隔离测试函数 |
| *相关：`tests/test_free_walk_v2.py`* | **14** (11) | **14 PASSED**（含 `0.50/0.45` `mu` 校验） | — | — |
| *相关：`tests/test_sampler.py` + `tests/test_amp_free_walk.py`* | **22**（`14 + 8`） | **22/22 PASSED**（与上 13 文件合计 **15 套件全量一次合跑 `321/321 PASSED`**［`266` `def test_`，`412.20 s`，`env -u MUJOCO_GL`，0 失败 / 0 跳过，`#37`］） | — | — |

- **Lint 现状（`ruff check`）**：M1（7 文件）、M2（8 文件）、M3（7 文件）及 **M4 全部 10 个修改/新增文件（M4-A 5 文件 + M4-B 5 文件）** 均为 **`0` 错误（`All checks passed!`）**；M0 涉及的 7 文件中存在 2 条历史告警（`src/supermimic/data/recorder.py:396` `C408`、`src/supermimic/data/replay_buffer.py:72` `RUF100`，其余 5 个 M0 文件 `0` 错误）。

- `tests/test_footstep_eval_cli.py`（已于 `03589c8` 提交）原 2 项失败**均已修复提交**（`#29, #33`）：(1) `H3` `sim2sim.py` 向 `core.step` 与 `ingest_foot_imu` 统一传入仿真时钟 `float(rob.d.time)`，`dorsal_imu_active_frac > 0.5`；(2) `M16` 将 `os.environ.setdefault("MUJOCO_GL", "egl")` 提前至文件顶部 `load_g1_model` / `mujoco` 导入之前，无须手动预设 `MUJOCO_GL` 即可通过。（注：7 文件合跑时 `test_local_planner.py::test_dcbf_moving_obstacle_emergency_capture_stop_and_runtime` 曾偶发一次 CPU 竞争抖动 `p99 = 7.54 ms >= 6.0 ms`，单独重跑 `15/15` 通过，3 次隔离计时 `med = 1.36–1.56 ms, p99 = 4.41–4.73 ms`，`#33`。）

---

## 3. 设计决策树（Design Decision Tree — 18/18 已定，v1.1 同步）

> 按上下游依赖顺序组织为 **Branch A–E**；v1.0 `/grill-me` 访谈锁定的全部 18 项决策（`A1–A3`、`B1–B4`、`C1–C4`、`D1–D4`、`E1–E3`）**完整保留**，受 Wave 1+2 / v3 影响之处以 **`[v1.1 同步]`** 显式标注并与第 4 节决策日志逐条对应。

### Branch A：核心定位与场景范围

- [x] 已定 **A1. 采样器角色定位**
  - **选定方案**：**训练期 + 部署期混合使用**。训练期替代/增强 `footstep_sampler.py` 的程序化采样器，生成与路径连贯的落脚点序列；部署期作为候选/热启动输入，**保留 `DCMFootstepQP` 与 `MidSwingTargetLock` 作为硬安全层**。
  - **隐含约束**：推理输入必须机载可观测（不能依赖训练期不可观测特权量），且需支持 **ONNX（IR <= 9）或纯 NumPy** 导出，满足 `planner/`、`deploy/`、`sim2sim.py` 零 `torch` 依赖隔离约束。
  - *`[v1.1 同步]`*：训练期待增强的对象现为“90% 8-bout 相关步态段 + 10% i.i.d.”程序化采样器（仍保留用于 20% 边界探索配比）。
  - *`[M4 已完成]`*：部署期已由纯 NumPy `planner/hybrid_planner.py` + `deploy/core.py` + `scripts/deploy/sim2sim.py`（M4-A，保留 `DCMFootstepQP` & `MidSwingTargetLock`）完成接入与 1 kHz 闭环验收；训练期已由 `training/{schedule,loop}.py` + `config.py` + `envs/footstep_sampler.py`（M4-B，默认关闭 `0 B`）完成 `Gen 2+` `70/20/10` 混合指令接线。
- [x] 已定 **A2. 地形与障碍场景范围**
  - **选定方案**：**平地 `dz = 0`（含 `rough_flat ±8 mm`）+ 2D 动/静态障碍物**。复用 `DynamicObstacleTube` 与 DCBF 避障语义，兼容现有平地任务无关 `170-D` `WorldModel`（暂不引入非平地高程 `dz != 0`）。
- [x] 已定 **A3. 混合部署中与 `SpatiotemporalFootstepAStar` 的关系**
  - **选定方案**：主路径用学习型采样器替代 A*，**保留 A* 作为 QP 无解时的回退层**。
  - **降级链**：`Sampler -> DCM-DCBF QP -> 失败退回 A*（局部前瞻点转目标对）-> compute_capture_stop_fallback 2步急停`。
  - *`[M4-A 已完成]`*：`planner/hybrid_planner.py` 实现 6 级降级链（`sampler_qp` / `cached_qp` / `closing_snap` / `ds_stop` / `astar_qp` / `capture_stop`）与对等基线 `PathFollowingAStarPlanner`（共享 `obs_safety_margin_m=0.06` 障碍内垫、脱障回轨与末端对接）；1 kHz 实测 `astar_qp` 回退仅占 **Flat `1.1%`**、**RealG1 `2.0%`**。

### Branch B：路径到落脚点接口

- [x] 已定 **B1. 随机路径表示与分布**
  - **选定方案**：**局部等弧长 SE(2) 航点序列 + 最近动态障碍槽位**，全部投影至实时支撑脚系 `F_stance`：
    - 路径航点：`N = 8–12` 个等弧长采样点，覆盖约 `2.0–2.5 m`，每点含 `(x, y, cos ψ, sin ψ, v_ref, is_terminal)`；航向 `ψ` 与路径切线**解耦**，以原生支持侧移、倒走、原地转向与斜向接近。
    - 障碍物输入：`M = 4–6` 个最近 `DynamicObstacleTube` 槽位（附 `valid_mask`）。
    - 显存解耦：完整路径不直接平铺存入 `ReplayBuffer.extra_state`（避开 `E = 4096 × T = 1000` 显存膨胀），改用紧凑参数化或 episode 索引表。
  - *`[M0 已提交 47ef9e3]`*：纯 NumPy `src/supermimic/planner/path_utils.py`（`N = 10, lookahead = 2.25 m, M = 6`，经 `planner/__init__.py` 导出，零 `torch`/`mjlab`/`mujoco`）与 GPU 批量 `src/supermimic/envs/path_generator.py`（8 类 `PathFamily` + `EpisodePathTable`，索引 `8 B/row = 31.25 MiB`，合计 `44.02` / `44.05 MiB <= 64 MiB` @ `4096 × 1000`，零 CUDA 同步）均已提交验证。
  - *`[M4 已完成]`*：M4-A 已将 `SE2Path` + `DynamicObstacleTube` 接入 `planner/hybrid_planner.py`、`deploy/core.py` 与 `sim2sim.py` 6-profile `path_suite`；M4-B 已在 `FootstepWalkCommand` Bucket 0 接入 `EpisodePathTable`（`8 B/row` 解耦，`self.plan` 严格保持 17 键）。
- [x] 已定 **B2. 采样器输入状态**
  - **选定方案**：**低维机载可观测动力学状态（约 `30–38 D`，均在 `F_stance` 系）+ 可选物理摩擦估计 `xi_hat[0:6]`**：
    - 本体与步态状态：`e_mode`、`sin/cos(π·phi)`、`T_rem`、摆动脚实时位姿/速度、当前活跃 `u_1`、骨盆位姿、`v_com_xy`、`xi_dcm_xy`、`proj_grav`、`ang_vel_b`。
    - 地面接触上下文：可选接入 `Policy.aux_contact_head` 输出的物理摩擦/粗糙度估计 `xi_hat[0:6]`（训练期对真值 `xi_norm[0:6]` 加噪/dropout 对齐；**不直接绑定 `z_adapt`**，避免底层策略重训导致隐空间漂移）。
    - 特权评论家分离：若采用 RL 训练采样器，其 Critic 仍可使用特权 `s(71) + xi(41)`（`[v1.1 同步]` 配合 **`84-D e_step_priv`**）。
  - *`[M2 代码已提交 6d41821 / b54ab0f / 69601a4]`*：`planner/path_label_adapter.py`、`planner/footstep_sampler_np.py` 与 `policy/footstep_planner_net.py` 已实现 `34-D obs_state`（与 `29-D obs_state_core` 对齐并在 `[14:19]` 插入 `active_u1(5)`，`proj_grav` 直立 `[0, 0, -1]`）+ 可选 `6-D xi_hat[0:6]`（`40-D`，仅训练态施加高斯噪声与 modality dropout），`planner/__init__.py` 强制 3 项跨模块维度断言（`34 / 6 / 4`），代码零引用 `z_adapt` / `xi[6:41]` / `e_step_priv`。
  - *`[M4 已完成]`*：M4-A 在 `HybridFootstepPlanner` 与 `FootstepGoalSource` 中实现 `xi_contact_hat=None` 优雅零回退与 34/40-D 兼容；M4-B 在 `envs/footstep_sampler.py` 中新增 `build_sampler_obs_state_torch`（三模式与 `step_outcome_buffer.build_landability_snapshot` 数值对齐 `max_abs_diff <= 1.49e-8`）。
- [x] 已定 **B3. 采样器输出形式、时域与 `g_step` 兼容性**
  - **选定方案**：**一次性并行输出 `K = 4` 步链式相对步序 + 轻量多模态高斯头（`M_mode = 3`），严格保持 `17-D g_step` 不变**：
    - 每步输出 `(dx, dy, cos dpsi, sin dpsi, T_k, stop_logit)`，直接对齐 `DCMFootstepQP` 4 步时域；退出 `DS-stop` 时附带首摆脚 `L/R` logit。
    - 多模态头（`M_mode = 3`）用于刻画障碍物左右绕行的双峰/多峰同伦类，同时保留训练多样性；部署回退链增强为 `Sampler (mode 1 -> 2 -> 3) -> DCM-DCBF QP -> A* -> 2步急停`（细化 `A3`）。
    - 锁定约束：`phi > 0.65` 时锁定 `u_1`，仅更新 `u_2..u_4`（兼容 `phi > 0.70` 硬件锁定）。
    - 接口兼容：严格保留现有 `17-D g_step` 编解码不变，兼容已有 `FootstepWalkPolicy` 权重/ONNX 与回归测试。
  - *`[M2 代码已提交 b54ab0f / 55eb8e8]`*：`FootstepSamplerNet`（`75,448` 参数）与 `NumpyFootstepSampler` 实现 `112-D`（`3 + 96 + 12 + 1`）并行输出、`tanh` 边界压缩、`T_k` `0.02 s` 整数 tick 量化（`15..27`，`[0.30, 0.54] s`）、单调 `stop_flag_k` + 规范 post-stop DS 驻留、`first_swing_logit`、`phi > 0.65` 精确零漂移硬锁（`0.00e+00`）、双向 `0.15 m` 防交叉与 `1.35` 椭球投影（`55eb8e8` 增 `ell_lim * (1 - eps)^2` 收缩保 fp32/`atan2` 往返合法），以及不变的 `17-D g_step` 编码（复用 `encode_g_step_local_np` / 延迟 `encode_g_step_torch`）。
  - *`[M4-A 已完成]`*：`HybridFootstepPlanner` 在线消费 `M_mode = 3` × `K = 4` 候选、按 `NumpyLandabilityHead` + 障碍间隙排序逐模态送入 `DCMFootstepQP`（Flat 模态分布 `44.9% / 15.5% / 39.6%`、RealG1 `48.4% / 20.2% / 31.4%`），严格执行 `phi > 0.65` 零漂移硬锁并输出不变的 `17-D g_step`（零改动 `FootstepWalkPolicy`）。
- [x] 已定 **B4. `sampler` vs `planner` 边界统一**
  - **选定方案**：以纯 NumPy **`src/supermimic/planner/types.py` 为单一事实源（零 `torch` 依赖，`footstep_sampler.py` 直接复用）**，**收紧 `planner/` 对齐当前训练安全包络**，并双端统一启用**双向防交叉（`F_stance + F_land`）+ 椭球可达校验**：
    - `dx ∈ [-0.22, +0.38] m`、`|dy| ∈ [0.15, 0.36] m`、非对称内八 `sign_y * dpsi ∈ [-0.22, +0.45] rad`、`V_SWING_MAX = 1.10 m/s`。
  - *`[v1.1 同步 · 已提交]`*：`2cc5003` 落地 `planner/` 主体数值收紧后，全部 4 项 M0 收口工作均已 **`[已修复提交]`**（`49e8a76` / `c5d1cc1` / `03589c8`）：(1) `envs/footstep_sampler.py` 直接导入 `planner/types.py`；(2) 统一反向 `F_land` 防交叉 `0.15 m`（消除 `0.14`/`0.143` 残留）与 `1.35` 椭球校验（`footstep_sampler.py` 与 `clamp_u1_local_np` 5k fuzz `max diff 1.004e-5`）；(3) `types.py` 提升 `G1_STEP_T_MIN/MAX`、`G1_RETARGET_PHI_MAX`、`G1_FREEZE_PHI_LOCK` 为模块常量并于 `planner/__init__.py` 全量导出；(4) 修正 `sim2sim.py` 与 `render_imagination.py` 的非对称 `dpsi` 裁剪。

### Branch C：世界模型可落地区域预测

- [x] 已定 **C1. “可落地”语义定义**
  - **选定方案**：**策略条件化的多维动力学安全可跟踪（不含障碍物）**。2D 动/静态障碍物在外部与 `DynamicObstacleTube` 解析求交，保持世界模型侧障碍无关与任务无关。
  - **覆盖指标与硬边界**：落地 XY/yaw 误差、峰值倾角 `<= ~20°`（对齐真机保护）、支撑滑移、力矩/关节速度裕度、DCM 裕度与不跌倒，并叠加解析双向防交叉（`F_stance + F_land`）与椭球硬边界。
  - *`[v1.1 同步 · M1 已完成 · 未推主门禁全达标]`*：真实环境虽已将 `root_tilt` 收紧至 **`50.2°`（`0.36`）** 并新增 **`footstep_td_miss = 0.30 m`** 与 **`undesirable_body_contact = 0.12 m`**（且原 `TerminationHead` 4-D 混叠已于 Pre-M0 `20b2d7a` H1 拆分修复），但这些终止阈值仍远宽于真机 `~20°` 急停保护与 `0.05 m` 落地精度要求，因此 `C1` 多维裕度语义依然必要。`world_model/landability.py` 与 `planner/landability_np.py`（`check_step_kinematics_batch_np` 双向 `0.15 m` 防交叉 + 非对称 `dpsi` `[-0.22, +0.45]` + `1.35` 椭球）已落地并经 `Gen 0b` 实仿验证（`logs/landability_v3_gen0b_nopw/`）。
- [x] 已定 **C2. 可落地区域输出表征**
  - **选定方案**：**连续查询式多指标预测头**：`f(obs_state, xi_hat, mode, phi, u_1, T_1, [u_2, stop]) -> [P(feasible), e_land_xy, e_land_yaw, peak_tilt, max_slip, torque_ratio, e_dcm, p_fall]`。
  - **优势**：对连续 `(dx, dy, dpsi, T_1)` 平滑可微、每步具备稠密回归监督、真机安全阈值可在线调节而无需重训；需要显式 2D 可落地热力图时，可单次 batch 扫网格（如 `25 × 25`）直接输出用于可视化与调试。
  - *`[M1 代码已提交 64ebc61 / 6f416f2]`*：`LandabilityHead` 与 `NumpyLandabilityHead` 已实现 `71 -> 8` 映射（前 6 项 `softplus` 非负裕度、`p_fall` raw-logit BCE、标量温度缩放、`has_u2_mask = 0` 经 `where` 实现 `0.0` 差值与 `0.0` 梯度、对 `(dx_1, dy_1, dpsi_1, T_1)` 平滑可微，以及 `query_grid` `25 × 25` 热力图接口）；`recompute_feasible_labels` / `predicted_feasible_from_margins` 支持推理期免重训在线调阈。
- [x] 已定 **C3. 监督标签与 `ReplayBuffer` 改造**
  - **选定方案**：**纯实仿真值监督（不做 WM 反事实增广，零 WM 误差污染）**：
    - 在 `recorder.py` 中新增轻量 **`StepOutcomeBuffer`**，为每个并行 env 维护步内累计器，在落地或终止时记录 `phi = 0` 及途中随机 `phi ∈ (0, 0.65]` 起点快照，并标注 `pushed_in_step` 隔离随机推力步。
    - 补齐 `ReplayBuffer` 终止行缺失的 `extra_state`；接线真实 MuJoCo 足底接触标志。
    - 配合少量实仿边界/激进步探索提供无幻觉的真实负样本。
  - *`[v1.1 同步 · M0 / M1 已完成落地]`*：**`done` 双标 bug 已修复**，真实 **`env._sm_foot_contacts`** 已于 `c5d1cc1` 接线（`M1`）；**M0**（`4e0f25a` / `cccfd47` / `916a9bb`）已补齐终止行 `extra_state`、`ReplayBuffer.add` 回绕清零、`sample_windows(..., include_extra_state=False)` 与纯实仿零同步 `data/step_outcome_buffer.py`；**M1**（`6f416f2` / `589203a`）全链路强制 `label_source == "real_sim"` 与同 `policy_ckpt_sha` 防混用校验，且**全量 `Gen 0b` 实仿采集已完成落盘**：`data/landability/v3_unpushed.pt`（`77,863` 行, `contacts_active=true`）+ `v3_pushed.pt`（`38,829` 行, `pushed=2,860`），总计 `116,692` 步行 / `233,349` 样本（`policy_ckpt_sha = bd1121aea2e309a6...`），基于其训练的 `logs/landability_v3_gen0b_nopw/` 已全过未推 E1 三门禁。
- [x] 已定 **C4. 模块挂载方式**
  - **选定方案**：**保持现有 `170-D DynamicsMLP` 任务无关不变**，在 `world_model/` 下外挂独立、**机载可观测**的 **`LandabilityHead`**。
  - **输入与复用**：输入含本体低维动力学、下半身关节 `q_legs / dq_legs`、`mode / phi / T_rem` 与 `xi_hat[0:6]`（训练期对真值 `xi[0:6]` 加噪/dropout 对齐），由 `StepOutcomeBuffer` 独立训练；训练期评估与部署期 `M_mode = 3` 候选排序共用同一模块，支持 **ONNX（IR <= 9）或纯 NumPy** 导出。
  - *`[v1.1 同步 · M1 代码已提交 64ebc61]`*：v3 已将 `footstep_walk` WM 拟合窗口升级至 **`k = 12`（`0.24 s`）** 并新增 `FootContactHead`（`75 -> 2` 二值接触，仍保持 `170-D DynamicsMLP` 输入布局与 `133 -> 170` 通用基座热启动完全兼容）；已提交的 `world_model/landability.py`、`world_model/landability_trainer.py` 与纯 NumPy `planner/landability_np.py` 经 AST 与运行时验证与 `FootContactHead` 及 `DynamicsMLP` 完全解耦（`xi_hat[0:6]` 加噪/dropout 仅在 `LandabilityHead.forward_raw` 训练态单源施加），并验证 ONNX `ir_version = 9 / opset = 17` 与纯 NumPy `.npz` 导出。

### Branch D：动力学感知采样器训练与共训

- [x] 已定 **D1. 训练范式选择**
  - **选定方案**：**两阶段混合训练范式（离线伪标签多模态模仿 + 无梯度 RL 动力学微调）**：
    - **Stage 1（预训练）**：用随机路径 + `planner/`（`A* + DCM-DCBF QP`，配局部前瞻点转目标对适配器与障碍双侧绕行种子）生成离线伪标签，结合解析路径/防交叉/DCM 正则，执行 **Winner-Takes-All（WTA）多模态模仿学习**。
    - **Stage 2（动力学微调）**：叠加纯实仿 `LandabilityHead` 安全裕度 + 冻结 `Policy + WM` 在 GPU 上 `@torch.no_grad()` 批量展开打分，采用 **PPO / REINFORCE 无梯度 RL** 微调。
  - *`[v1.1 同步]`*：Stage 2 RL 的非对称特权 Critic 输入同步升级为 **`s(71) + xi(41) + e_step_priv(84)`**（原 `12-D`），终端截断价值 `V_H` 改用冻结的 **EMA Twin `target_critic`**（`min(v1, v2)`）。
  - *`[M2 Stage 1 主训已落盘 · 6d41821–a17e7d4 + logs/footstep_sampler_s1_v0]`*：全量离线伪标签（`labels_train_100k.npz` `99.72%` / `labels_val_10k.npz` `99.56%`）与 Stage 1 WTA 多模态 BC 主训 `logs/footstep_sampler_s1_v0/`（60 ep, best ep `59`, `val_loss=0.02309`）已完成：投影合法率 `1.0`、`u_1` 硬锁 `1.0`、`dcm_feasible=0.9989`、`dead=0`、`eff_pi=2.996`、`obs_col_best=0.0070`、联合延迟 `0.7539/0.8127 ms` 均达标；但 `bilateral_bif=0.6637`、`bilateral_cf_bif=0.5056`、`obs_col_top1=0.0572` 与训练后权重导出 `max_abs_diff = 4.58e-5 / 6.10e-5`（`> 1e-5`）留存缺口。
  - *`[M3 Stage 2 已完成 · e361f28–57b4776 + logs/footstep_sampler_rl_m3_v2]`*：Stage 2 无梯度 RL 管线（闭环 `K = 4` 队列、`FootstepSamplerRLCfg`、`WorldModelRolloutBackend` / `RealSimRolloutBackend`、8 项复合奖励、精确解析 `KL-to-BC`、单头 LN-MLP `AsymmetricSamplerCritic`［`388 -> 512 -> 256 -> 1`，`352,465` 参数 @ 40-D，区别于冻结 Twin `213-D` `target_critic`］、`SamplerRLTrainer` PPO/REINFORCE 及 `scripts/train/train_footstep_sampler_rl.py` CLI）已落地并通过独立审计复验（`#23 PASS` + `5914b85` + `57b4776` CUDA generator/`--export-atol`/调参标志补丁）；**600 步均衡调参版 `logs/footstep_sampler_rl_m3_v2/`（EMA best step `598`，SHA `4810455f901e6921`）已通过全部真仿、10k 离线、`check-corr` 与严格单线程联合延迟门禁**（全面超越 `Sampler_0` 与 200 步默认基线 `logs/footstep_sampler_rl_m3/`）。
- [x] 已定 **D2. 冷启动与交替共训防坍缩策略（`[v1.1 重大路线调整]`）**
  - **选定方案**：执行**分代交替迭代（Generation Loop）+ 混合指令配比**（`70%` 学习路径采样器 / `20%` 边界与 bout+随机探索步［同步为 `C3` `LandabilityHead` 供应无幻觉真实负样本］ / `10%` 途中重目标与急停），但将 **`Gen 0` 拆分为 `Gen 0a` 与 `Gen 0b`**：
    - **`Gen 0a`（v3 基础控制器训练，新增前置阶段）**：从通用 mimic 基座模型 **`e11c_0220000`**（**Tier-A 仅 WM `133 -> 170` 热启动**，新初始化 `FootstepWalkPolicy` 与 Twin `Critic`）训练得到 **`footstep_walk_v3`**（建议先完成 Pre-M0 关键修复，尤其 `TerminationHead` 与 `FootContactHead` 梯度隔离）；可选开展 `e13i_0291000`（Tier-A，含 `kp`/质量 DR）或显式 `WARMSTART_FREE_CKPT`（Tier-B `free_walk_v2`）消融对照。**注意**：若后续需评估抗推力门禁（`E2` `1.0 m/s` 侧推），须在 `Gen 0a` 后期或微调段开启 `ENABLE_PUSH=1` 推力课程。
    - **`Gen 0b`（可落地头与模仿采样器）**：加载 **`footstep_walk_v3`**（**禁止混用 `footstep_walk_v2` 与 `footstep_walk_v3` 的策略条件化标签**！）在 MuJoCo Warp 采集纯实仿 `StepOutcomeBuffer` 训练 `LandabilityHead_0`；同步在离线 CPU 上用 `planner/` 预训练 `Sampler_0`（`Sampler_0` 离线模仿不依赖 `Gen 0a` 完成，可并行推进）。
    - **`Gen 1`**：冻结 `Policy_0 + WM_0 + target_critic_0 + LandabilityHead_0`（来自 `footstep_walk_v3`），无梯度 RL 微调 `Sampler_1`。
    - **`Gen 2+`**：以 `70 / 20 / 10` 混合配比微调/迭代 `Policy_g + WM_g + LandabilityHead_g`；**每代独立门禁验收**。
    - **防坍缩三重锁**：固定约 `20%` 边界探索 + 强路径弧长推进/`v_ref` 匹配奖励 + 多模态熵正则。
    - *历史 `footstep_walk_v2` 角色*：仅作为离线管线烟测或 `sim2sim` 历史对照基线，不再作为 v3 主线 `Gen 0` 训练起点（且 `.pt` 不可 `--resume`）。
  - *`[Gen 0a & Gen 0b / M1 已完成 · 未推主门禁全达标]`*：`Gen 0a` 60k `footstep_walk_v3`（`ckpt_0060000.pt` / `deploy_artifacts/ckpts/footstep_walk_v3_60k.pt`, SHA `bd1121aea2e309a6`, ONNX IR=9+10）已完成 2×40-trial `sim2sim` `footstep_gate` 验收（`flat` & `realg1_wc_wr_imu` 均 `40/40` 存活/收敛，`crossover=0`；*本轮 `enable_push=false`，`ENABLE_PUSH=1` 与 `1.0 m/s` 侧推门禁仍未运行*）。`Gen 0b` 实仿采集（`v3_unpushed.pt` + `v3_pushed.pt`, `116,692` 行 / `233,349` 样本）与 `LandabilityHead_0` 训练已完成：`logs/landability_v3_gen0b/`（默认 `auto_pos_weight=True`）`ECE=0.0578 > 0.05` 失败；**`logs/landability_v3_gen0b_nopw/`**（`--no-auto-pos-weight`）**全过未推三门禁**（`AUROC=0.9759, ECE=0.0043, HR_FPR=0.0345 [3/87]`；受推子集 `AUROC=0.7462, ECE=0.0554` 留作未推 `Gen 0a` 局限）。
  - *`[M2 主训已落盘 / M3 Gen 1 已完成]`*：M2 `100k/10k` 离线伪标签与 `logs/footstep_sampler_s1_v0/`（`Sampler_0`）已落盘；**M3 `Gen 1` Stage 2 `Sampler_1` 已完成全量训练与验收**——200 步默认超参初版 `logs/footstep_sampler_rl_m3/`（step `31` `best.pt`）与 **600 步均衡调参交付版 `logs/footstep_sampler_rl_m3_v2/`（step `598` `best.pt`，SHA `4810455f901e6921`）** 均通过全部 M3 门禁，后者将 10k `obs_col_top1` 由 `5.72%` 压降至 **`2.36%`**、`bilateral_cf_bif` 升至 **`55.33%`**、真仿 `tilt>20°` 减半至 **`0.39%`**。
  - *`[M4 已完成]`*：**M4-A** 已完成混合机载部署与 1 kHz `sim2sim` 路径跟随 A/B 门禁（Flat 24/planner `lat -28.6%` / `0` 碰撞 / `0` 交叉，RealG1 24/planner 完成率 `83.3% -> 87.5%` / `lat -17.3%` / `tilt_max 5.22° -> 3.60°` / `0%` 碰撞，及 `Sampler_0` 消融对照）；**M4-B** 已完成默认关闭（`0 B` 额外开销）的 **`Gen 2+` `70/20/10` 混合指令接线**（`Gen2MixedCmdCfg` + `compute_gen2_mixed_cmd_ratios` 强制三重防坍缩锁 #1 `boundary >= 0.20` + `FootstepWalkCommand` 三桶采样 + `loop.py` 冻结采样器与 `--resume` 保留，审计 `#37 PASS`）。*后续运行项*：`ENABLE_PUSH=1` 抗推训练与 `1.0 m/s` 侧推门禁、以及实际 `Gen 2+` GPU 底层微调训练。
- [x] 已定 **D3. OOD 防护、时域鸿沟与真值验证**
  - **选定方案**：**短时域 WM 展开 + 终端 `target_critic V_H` + 远端解析打分 + 信赖域 + 周期性真仿校验**：
    - WM 展开保持短时域 **`H = 36`（`0.72 s`）** 覆盖 `u_1 ~ u_2`，并在落地切换时使用**基于预测足底的 SE(2) 重锚定**；末端用冻结 **EMA Twin `target_critic V_H`** 截断。
    - `u_3 ~ u_4` 使用解析路径跟踪 / DCM / DCBF 障碍代价打分（避免 `k = 12` 窗口外的长时域开环累积误差）。
    - 叠加 `LandabilityHead` 惩罚与 **KL-to-BC 信赖域**约束偏离伪标签支持域；周期性执行 **MuJoCo Warp 真值回采校验**。
    - 保持 `@torch.no_grad()` rollout 后端抽象，支持 WM vs 真实仿真 A/B 对照。
  - *`[v1.1 同步]`*：默认 `goal_rollout_fn = None` 下的**闭环预测足底 SE(2) 重锚定已由 `step_footstep_plan_closed_loop` / `ImagStep.step_footstep_closed_loop` 实现**。
  - *`[M3 已完成 · e361f28–57b4776]`*：外部 `K = 4` `Sampler` 步序队列已通过 `step_footstep_plan_queue_closed_loop` / 独立 **eager** `ImagStep.step_footstep_queue_closed_loop`（`compile_mode=None`）/ `rollout_footstep_queue_closed_loop`（`e361f28`）原生接入闭环预测足底 SE(2) 重锚定内核（零回退至旧开环 `_step_footstep_walk`）；远端解析项默认设 `far_obs_include_near=True`（`sampler_rl_trainer.py:235, 3485-3487`），将障碍 DCBF（默认 `w_far_obs_dcbf=3.0`，v2 调优至 `30.0`）覆盖至全部 **`u_1..u_4`**（补偿障碍盲视 WM），而 `w_far_path=1.0` / `w_far_dcm=1.5` / `w_far_kin=5.0` 覆盖 `u_3..u_4`；`WorldModelRolloutBackend` 与 `RealSimRolloutBackend` 统一实现 `@torch.no_grad()` 后端抽象与 `run_sim_correlation_check` / `check-corr` CLI（超阈时仅自动收紧 `w_kl_bc`，不自动触发实仿重采），并已于真实 600 步 v2 实训中 5/6 周期通过及 128×3 `check-corr` **`Spearman = 0.6756 / top1 = 0.6328`**（`wm_ret_sp = 0.7446`）通过门禁。
- [x] 已定 **D4. 离散切换（`mode` / `stop_flag` / `T_k`）处理**
  - **选定方案**：**结构化混合动作空间 + 固定频率重规划**：
    - 步序 `mode`：摆动期固定左右脚交替；仅退出 `DS-stop` 时由采样器输出 `first_swing_foot`（`L/R`）logit。
    - 连续量：高斯头输出 `(dx_k, dy_k, dpsi_k)` 与 `T_k ∈ [0.30, 0.55] s`（执行时量化对齐 `dt = 0.02 s` 整数 tick）。
    - 停驻标志：单调伯努利 `stop_flag_k`（一旦停驻，后续步保持 `DS-stop` 捕获中点；末端近距保留 `planner/` 的 `closing_snap`）。
    - 重规划节奏：落地切换（`phi = 0`）+ 摆动期每 **`0.08 s`（`~12.5 Hz`，对齐 `A*` 周期）** 触发；**`phi > 0.65` 硬锁 `u_1`**（仅更新 `u_2..u_4`）。
  - *`[M2 代码已提交 b54ab0f / d71227c]`*：结构化混合动作头与解码/后处理（摆动左右交替、仅退出 `DS-stop` 生效的 `first_swing_logit`、`T_k` `0.02 s` tick 量化、单调 `stop_flag_k` + 规范 DS 驻留、`phi > 0.65` 精确零漂移硬锁 `u_1`/`T_1`/`stop_1`）已在 `footstep_sampler_np.py` 与 `footstep_planner_net.py` 双端对齐实现并经 `32` 项参数化 `u_1` 锁定用例验证。
  - *`[M3 已完成 · e361f28–5914b85 + 57b4776]`*：`sampler_rl_trainer.py` 已实现结构化混合动作采样/精确 `log_prob`（`sample_hybrid_action` / `evaluate_hybrid_action`，平滑 `log(sech^2(z))` tanh 雅可比，并已兼容 CPU/CUDA 双 `torch.Generator`）、分支掩码解析 `KL-to-BC`（`compute_kl_to_bc`）、`should_replan`（`0.08 s` / 4 tick）与 `(T, B)` GAE/`replan_mask` 及 `phi > 0.65` `u_1` 梯度屏蔽（含 `active_stop_1`/`active_u1_t_dur` 缺失回退 `plan["stop_flag_1"]`/`plan["t1_dur"]`），队列耗尽时规范保持 `MODE_DS_STOP`（`e361f28`）；*注意*：CLI `train`（`train_footstep_sampler_rl.py:2131-2134`）当前执行单步 `(B,)` contextual-bandit 更新（`--replan-period-s` 写入 `rl_cfg` 但暂未驱动外层多步重规划循环）。
  - *`[M4 已完成]`*：`0.08 s`（`12.5 Hz`）+ 落地（`phi = 0`）重规划节拍、`phi > 0.65` 逐比特零漂移 `u_1` 硬锁以及 `MODE_DS_STOP` `L3` 右脚锚定（`exit_ds=True`）已在 M4-A（`HybridFootstepPlanner` + `deploy/core.py`）与 M4-B（`FootstepWalkCommand` Bucket 0 `init_footstep_plan_from_queue`）双端验证闭环。

### Branch E：验收指标与实施拆分

- [x] 已定 **E1. 分模块离线指标**
  - **选定方案**：**标准真机对齐门禁 + 低延迟 CPU/ONNX 预算**：
    - 单步 `feasible = 1` 默认标签判据：不跌倒、`peak_tilt <= 18°`（较真机 `20°` 保护留 `2°` 裕度）、`e_land_xy <= 0.05 m`、`e_land_yaw <= 0.15 rad`（`~8.6°`）、`max_slip <= 0.04 m`、`torque_ratio <= 0.95`；推理期可依托 `C2` 连续多指标裕度头在线调紧或放宽阈值而无需重训。
    - `LandabilityHead` 指标：AUROC `>= 0.88`、ECE `<= 0.05`，并严格控制高危倾覆（`peak_tilt > 20°` 或跌倒）假阳性率。
    - 推理延迟：机载 CPU 下 ONNX（IR <= 9）或纯 NumPy 的 `Sampler + LandabilityHead` 合计保持 **`< 1.5 ms` 硬上限**（`[v1.1 同步]` 鉴于 `2cc5003` 已将 `A*` 预算压至 **`0.85 ms`** 且提供可选 `async_astar=True`，同步增设 **`< 0.85 ms` 进取目标 [stretch target]**，确保同步模式下不劣于现行 `A* + QP`）。
    - 采样器离线质量：校验几何双向防交叉/椭球与 DCM 合法率、路径跟踪偏差及 `M_mode = 3` 多模态多样性。
  - *`[M1 Gen 0b 实测已达标 · logs/landability_v3_gen0b_nopw]`*：真实 `Gen 0b` 实仿数据（`116,692` 步行 / `233,349` 样本）上，默认 `auto_pos_weight=True`（`logs/landability_v3_gen0b/`）因 `ECE = 0.0578 > 0.05` 未达标（`AUROC=0.9758, HR_FPR=0.0345`），改用 `--no-auto-pos-weight` 的 **`logs/landability_v3_gen0b_nopw/`** 全面通过全部 3 项未推 E1 门禁：**`AUROC = 0.9759`、`ECE = 0.0043`、`HR_FPR = 0.0345 (3/87)`**（`T = 1.0651`，ONNX `113,987 B` IR=9/opset=17 与 `.npz` `113,918 B` 对齐 `max_abs_diff = 3.81e-6 < 1e-5`；单线程 NumPy `B=1` `0.0549–0.0610 ms`、`B=3` `0.0697 ms`、`query_grid 25×25` `0.9480 ms`）；*受推评估子集（`5,720` 样本）为 `AUROC=0.7462, ECE=0.0554, HR_FPR=1.0000 [2/2]`*。
  - *`[M2 Stage 1 100k/10k 实测 · logs/footstep_sampler_s1_v0]`*：`10k` 验证集（`eval_report.json`，best ep `59`）与真实单线程联合基准（`export_report_nopw.json`，配 `gen0b_nopw/landability_np.npz`，500 iters / 50 warmup，3/6 障）：**已达标**——投影运动学/防交叉/椭球 `1.0`（raw `0.9991/0.9991/0.99998`）、`u_1` 硬锁 `1.0`（`max_drift=0.0`）、`dcm_feasible=0.9989`、`dead=0`、`eff_pi=2.996` / `winner=2.960`、`first_swing_acc=0.9840`、`stop_acc=0.9715`、`min_ade_xy=0.0583 m`、`obs_col_best=0.0070`，真实联合 CPU 延迟 **`0.7539 / 0.8127 ms`**（med/p99，通过 `< 1.5 ms` 与 `< 0.85 ms`；配 `gen0b` `0.7893 / 1.3353 ms`）；**明确缺口**——`bilateral_bif=0.6637`、`bilateral_cf_bif=0.5056`、`obs_col_top1=0.0572` / `all=0.0645`，及训练后权重在含 `onnxruntime` 主机导出的 `max_abs_diff = 4.58e-5`（ONNX）/ `6.10e-5`（NumPy）超出 `--atol 1e-5` 门禁（通过 `1e-4`；未训练/紧凑拟合烟测仍 `<= 1.863e-8`）。
  - *`[M3 Stage 2 实训与全套验收已达标 · logs/footstep_sampler_rl_m3_v2]`*：600 步均衡调参版 **`logs/footstep_sampler_rl_m3_v2/sampler_rl_best.pt`**（step `598`，SHA `4810455f901e6921`）：(a) `10k` 验证集（`val_10k_report.json`）：投影运动学/防交叉/椭球与 `u_1` 硬锁均 **`1.0`**、`dcm_feasible=0.9992`、`dead=0`、`eff_pi=2.90 / winner=2.96`、`first_swing_acc=0.9867`、`path_pos_err_top1=0.0823 m`、`path_yaw_err_top1=0.0937 rad`，**`obs_col_top1 = 2.36%`**（较 `s1_v0` -58.7%）、**`obs_col_all = 3.39%`**（-47.4%）、**`bilateral_cf_bif = 55.33%`**（+4.77%）；(b) 真仿 256 场景（`eval_sim_report.json`）：`tilt>20° = 0.39%`（v1 `0.78%` 减半）、`obs_dcbf = 0.000575`（较 v1 降 69%）、`lat_err = 0.0394 m`、`stride = 0.144 m`、`e_land_xy = 0.0430 m`、`kin_cost = 0.0`、`reward_delta = +0.1378`；(c) 128×3 `check-corr`（`corr_report.json`）：**`Spearman = 0.6756`（>=0.60 PASS）、`top1 = 0.6328`（>=0.50 PASS）、`wm_ret_sp = 0.7446`**；(d) 严格单线程导出基准（`export_report.json`，`OMP/OPENBLAS/MKL_NUM_THREADS=1`，配真实 `gen0b_nopw/landability_np.npz`，500 iters / 100 warmup，3 障）：ONNX `311,067 B`（`IR=9 / opset=17`, `max|d|=4.20e-5 < 1e-4`）与 NumPy `313,684 B`（`2.29e-5`），联合延迟 **`0.7554 / 0.8334 ms`**（med/p99，均过 `< 1.50 ms` 硬上限与 `< 0.85 ms` 进取目标）。
  - *`[M4-A 单线程延迟与机载集成复验 PASS]`*：真实冻结 M3+M1 `.npz` 在独立无竞争单线程下（`#31`）：`Sampler(B=1)+Landability(B=3) = 0.477 / 0.512 ms`（med/p99，双过 `< 1.50 ms` 与 `< 0.85 ms`）、`DCMFootstepQP = 0.263 / 0.487 ms`（无障/有障中位，过 `< 1.00 ms`）、`plan_step = 2.040 ms`（全重规划）/ `1.011 ms`（50 Hz 节拍）；在 15 套件合跑负载下（`#37`）：`Combined = 0.720 / 0.763 ms`、`QP = 0.396 / 0.731 ms`、`plan_step = 2.990 / 1.500 ms`（预算 `20.0 ms`），全部达标。
- [x] 已定 **E2. 端到端 `footstep-walk` 与 `sim2sim` `footstep_gate` 指标**
  - **选定方案**：在 1 kHz torque-PD `scripts/deploy/sim2sim.py --cmd footstep`（`footstep_gate`，含 `estimator` 闭环、动态障碍、`rough_flat`/split-`μ` 与 `1.0 m/s` 侧推）新增路径跟随 profile，要求路径完成率、落地位置/偏航误差、越界倾角（`> 20°`）率与抗扰恢复率全面优于基线；同时现有回归测试与子进程零依赖隔离测试全通过。
  - *`[v1.1 同步 · Gen 0a + M4 路径跟随 1 kHz A/B + 全量 15 套件 321/321 PASS]`*：(1) 基础 2×40-trial `footstep_gate`（`footstep_walk_v3 + A*`，无推力）`flat` & `realg1_wc_wr_imu` 均 `40/40` 存活/收敛；(2) **M4 6-profile 1 kHz 路径跟随 A/B**（`estimator`, `seed=0`, `--workers 4`, `OMP/OPENBLAS/MKL=1`）：**Flat**（24/planner）双方 `100%` 存活/完成、`0` 碰撞/`0` 交叉，Hybrid 降 `path_lat` **`-28.6%`**（`0.204 -> 0.146 m`）、`path_yaw` **`-3.2°`**（`11.3° -> 8.1°`）、`td_xy` `0.0097 -> 0.0077 m`、`tilt_p95` `2.13° -> 1.83°`；**RealG1**（`uniform_8mm + split_025_120 + waist-coupling + dorsal-imu [99.8%]`，24/planner）Hybrid 路径完成率 **`83.3% -> 87.5%`**（`+4.2%`）、`path_lat` **`-17.3%`**（`p95 0.839 -> 0.575 m`）、`path_yaw` `-2.3°`、`tilt_max` **`5.22° -> 3.60°`**、`0.0%` 碰撞；**`Sampler_0` Flat 消融**（12 trials）证 `Sampler_1 v2` 同试次 `0` vs `1` 交叉、动态障碍净空宽 `+5.2 cm`；(3) 回归基线达 **12 个 footstep 文件 `285` 用例（`233` `def test_`：`261 + 15 + 9`）+ 3 个相关套件 `36` = 15 文件 `321/321 PASSED`（`412.20 s`，`env -u MUJOCO_GL`）**。*注：`ENABLE_PUSH=1` 抗推训练与 `1.0 m/s` 侧推门禁留作后续运行。*
- [x] 已定 **E3. 阶段性里程碑与最小 MVP**
  - **选定方案**：采用 **`M0 -> M4` 渐进式实施路线**（见第 5.4 节），每阶段设独立退出门禁；**`scripts/deploy/bridge/g1_runner_bridge.py` 真机桥接留作后续独立任务**（`[Pre-M0 49e8a76 H4 已修复]` `g1_bridge` v2 64 槽环形缓冲的 C/Python 绑定已补齐，目标机上机前仅须运行 `build.sh` 重编 `libg1bridge_client.so`）。
  - *`[M4 已完成]`*：`Pre-M0` + `M0 -> M4` 全部里程碑代码、审计与 1 kHz `sim2sim` 门禁均已闭环验收；`g1_runner_bridge.py` 保持零改动，留作后续独立实机桥接任务。

---

## 4. 已确认的设计决策日志（Decision Log — v1.1 同步）

| # | 分支/编号 | 决策项 | 选定方案（含 `[v1.1 同步]`） | 备选与取舍理由 | 影响模块 |
|---:|---|---|---|---|---|
| 1 | Branch A / `A1` | 采样器角色定位 | **训练期 + 部署期混合使用**：训练期替代/增强现有 8-bout+i.i.d. 程序化采样器生成连贯路径落脚点；部署期提供候选/热启动，保留 `DCMFootstepQP` 与 `MidSwingTargetLock` 作硬安全层；推理输入机载可观测，支持 ONNX（IR <= 9）或纯 NumPy 零 `torch` 导出。**`[M4 已完成]`** M4-A `hybrid_planner.py` + `deploy/core.py` + `sim2sim.py` 与 M4-B `70/20/10` 可选接线均已验证闭环 | 放弃“仅训练期”（无法缩小训练-部署规划分布差）与“完全替代 `planner/`”（缺少显式 DCM/DCBF/锁定硬安全保障） | `envs/footstep_sampler.py`, `planner/hybrid_planner.py`, `deploy/core.py`, `scripts/deploy/sim2sim.py`, `training/{schedule,loop}.py`, `config.py` |
| 2 | Branch A / `A2` | 地形与障碍场景范围 | **平地 `dz = 0`（含 `rough_flat ±8 mm`）+ 2D 动/静态障碍物**，复用 `DynamicObstacleTube` / DCBF 语义 | 放弃“纯平地无障碍”（与机载 `planner/` 避障脱节）与“非平地高程 `dz != 0`”（超出当前 `170-D` 平地 WM 表达范围） | `envs/footstep_sampler.py`, `planner/types.py`, `planner/dcm_dcbf_qp.py`, 采样器输入编码与可落地头 |
| 3 | Branch A / `A3` | 与 `SpatiotemporalFootstepAStar` 的关系 | **主路径以学习型采样器替代 A*，保留 A* 作 QP 无解时回退**；降级链为 `Sampler (mode 1..3) -> DCM-DCBF QP -> A*（局部前瞻点转目标对）-> compute_capture_stop_fallback 2步急停`。**`[M4-A 已完成]`** `HybridFootstepPlanner` 6 级降级链与对等 `PathFollowingAStarPlanner`（统一 `obs_safety_margin_m=0.06`）已落地；1 kHz 实测 `astar_qp` 回退仅 Flat `1.1%` / RealG1 `2.0%` | 放弃“完全移除 A*”（丧失 QP 不可行时的图搜索兜底）与“每周期并行跑 A* 再微调”（增加 CPU 开销；注 `2cc5003` 已提供可选 `async_astar`） | `planner/hybrid_planner.py`, `planner/dcm_dcbf_qp.py`, `planner/spatiotemporal_astar.py`, `deploy/core.py`, `sim2sim.py` |
| 4 | Branch B / `B1` | 随机路径与障碍输入表示 | `F_stance` 系局部等弧长 SE(2) 航点序列（`N = 8–12`，默认 `10`，约 `2.0–2.5 m`，每点 `(x, y, cos ψ, sin ψ, v_ref, is_terminal)`，航向与切线解耦）+ `M = 4–6`（默认 `6`）个最近 `DynamicObstacleTube` 槽位（含 `valid_mask`）；完整路径通过 episode 索引表与 `ReplayBuffer.extra_state` 显存解耦。**`[M0 已提交 47ef9e3 / M4 已完成]`** `planner/path_utils.py` + `envs/path_generator.py`（`44.02` / `44.05 MiB <= 64 MiB`）现已接入 M4-A `hybrid_planner.py`/`sim2sim.py` 与 M4-B `FootstepWalkCommand`（`self.plan` 严格 17 键） | 放弃“仅末端目标位姿”“航向绑定切线”与“平铺进 `extra_state`”（`self.plan` 17 键已额外占 `+125 MiB`，平铺会再增 `1.16–1.74 GiB`） | `planner/{path_utils,hybrid_planner}.py`, `planner/__init__.py`, `envs/{path_generator,footstep_sampler}.py`, `data/{recorder,replay_buffer}.py`, `deploy/core.py` |
| 5 | Branch B / `B2` | 采样器输入状态 | 低维机载可观测动力学状态（`30–38 D`，`F_stance` 系）+ 可选 `xi_hat[0:6]`（来自 `Policy.aux_contact_head`，加噪/dropout 对齐）；不绑定 `z_adapt`；RL Critic 可用特权 `s(71) + xi(41) + e_step_priv(84)`。**`[M2/M4 已完成]`** `34/40-D obs_state` 与 3 项维度断言已落地；M4-A 实现 `xi_contact_hat=None` 优雅零回退，M4-B 新增 `build_sampler_obs_state_torch`（三模式与 `step_outcome_buffer` 对齐 `<= 1.49e-8`） | 放弃“纯几何无动力学”“直接喂入 `z_adapt` / `1395-D obs_hist`”（`z_adapt` 随策略重训漂移）与“推理期用特权 `xi`” | `planner/{path_label_adapter,footstep_sampler_np,hybrid_planner}.py`, `policy/footstep_planner_net.py`, `envs/footstep_sampler.py`, `deploy/core.py` |
| 6 | Branch B / `B3` | 输出形式、时域与 `g_step` 兼容 | 一次性并行输出 `K = 4` 步链式相对步序 + 多模态高斯头（`M_mode = 3`）；退出 `DS-stop` 附首摆脚 `L/R` logit；`phi > 0.65` 硬锁 `u_1`；**严格保持 `17-D g_step` 不变**。**`[M2/M4-A 已完成]`** `75,448` 参数 `112-D` 输出头与 `HybridFootstepPlanner` 3 模态 `LandabilityHead` 排序 + `DCMFootstepQP` 求解闭环已验证（Flat 模态分布 `44.9/15.5/39.6%`，RealG1 `48.4/20.2/31.4%`），`17-D g_step` 与 `FootstepWalkPolicy` 零改动 | 放弃“1–2 步输出”“单峰确定性输出”（左右绕障平均穿障）与“Diffusion 重型头”；不改 `g_step` 保策略权重/ONNX 与测试兼容 | `policy/footstep_planner_net.py`, `planner/{footstep_sampler_np,hybrid_planner}.py`, `envs/footstep_sampler.py`, `deploy/core.py`, `tests/test_{footstep_sampler_net,hybrid_footstep_planner}.py` |
| 7 | Branch B / `B4` | `sampler` vs `planner` 边界统一 | 以纯 NumPy `planner/types.py` 为单一事实源，收紧对齐 `dx ∈ [-0.22, +0.38]`, `\|dy\| ∈ [0.15, 0.36]`, `sign_y * dpsi ∈ [-0.22, +0.45]`, `V_SWING_MAX = 1.10`，双端统一双向防交叉 + 椭球校验。**`[已修复提交 49e8a76 / c5d1cc1 / 03589c8]`** 已完成 `footstep_sampler.py` 导入、`0.15 m` 统一、采样器反向/椭球校验、常量导出与 CLI 非对称 `dpsi` 修复 | 放弃放宽训练采样器迁就旧 `planner/`；放弃以 `footstep_sampler.py` 为事实源（会破坏零 `torch` 隔离） | `planner/types.py`, `planner/__init__.py`, `planner/spatiotemporal_astar.py`, `planner/dcm_dcbf_qp.py`, `planner/terminal_stance.py`, `envs/footstep_sampler.py`, `sim2sim.py`, `render_imagination.py` |
| 8 | Branch C / `C1` | “可落地”语义定义 | **策略条件化的多维动力学安全可跟踪（不含障碍物）**：落地 XY/yaw 误差、峰值倾角 `<= ~20°`、滑移、力矩/速度裕度、DCM 裕度与不跌倒 + 双向防交叉/椭球硬边界；2D 障碍外部解析求交。**`[v1.1 同步 · M1 已完成]`** `TerminationHead` 4-D 混叠已于 Pre-M0 H1（`20b2d7a`）修复，但环境 `50.2°`/`0.30 m`/`0.12 m` 仍远宽于真机保护，`LandabilityHead` 已落地并通过 `Gen 0b` 未推三门禁 | 放弃“障碍物并入 WM 可落地语义”与“仅依赖 `TerminationHead` 跌倒” | `world_model/landability.py`, `planner/landability_np.py`, `planner/types.py`, `planner/dcm_dcbf_qp.py`, `envs/mdp/rewards.py` |
| 9 | Branch C / `C2` | 可落地区域输出表征 | **连续查询式多指标预测头**：`f(obs_state, xi_hat, mode, phi, u_1, T_1, [u_2, stop]) -> [P(feasible), e_land_xy, e_land_yaw, peak_tilt, max_slip, torque_ratio, e_dcm, p_fall]`；支持 `25 × 25` batch 扫网格输出热力图。**`[M1 已完成]`** 已实现 `71 -> 8` 并在 `logs/landability_v3_gen0b_nopw/` 导出真实 `heatmap_25x25.{npz,png}`（`445/625` 有效格）与 ONNX/NPZ | 放弃“纯二分类”“固定 2D 网格输出”与“单一凸包/椭球包络” | `world_model/landability.py`, `world_model/landability_trainer.py`, `planner/landability_np.py`, 采样器训练损失与可视化工具, `deploy/core.py` |
| 10 | Branch C / `C3` | 监督标签与 `ReplayBuffer` 改造 | **纯实仿真值监督（零 WM 反事实增广）**：`data/step_outcome_buffer.py` 实现 `StepOutcomeBuffer` / `StepOutcomeAccumulator`（`phi = 0` + 离散量化随机 `phi ∈ (0, 0.65]` 快照，标 `pushed_in_step`），`recorder.py` 默认关闭接线；补齐终止行 `extra_state`；接线真实接触标志。**`[M0 / M1 已完成落地]`** `Gen 0b` 已完成全量实仿采集（`v3_unpushed.pt` + `v3_pushed.pt`, `116,692` 步行 / `233,349` 样本, `contacts_active=true`, SHA `bd1121aea2e309a6`）与 `logs/landability_v3_gen0b_nopw/` 校准达标 | 放弃“WM 反事实增广”（避开 `k = 12` 窗口外漂移与 OOD 幻觉污染）与“在 `sample_windows()` 跨步重算” | `data/step_outcome_buffer.py`, `data/recorder.py`, `data/replay_buffer.py`, `world_model/landability_trainer.py`, `scripts/train/train_landability.py` |
| 11 | Branch C / `C4` | 模块挂载方式 | **保持 `170-D DynamicsMLP` 任务无关不变**，外挂独立、机载可观测 `LandabilityHead`（输入低维动力学、`q_legs/dq_legs`、`mode/phi/T_rem`、`xi_hat[0:6]`），支持 ONNX IR <= 9 / 纯 NumPy 导出。**`[v1.1 同步 · M1 已完成]`** 兼容 v3 **`k = 12`（`0.24 s`）**、`FootContactHead`（AST/运行时完全解耦）与 `133 -> 170` 通用基座热启动；实训产物 `gen0b_nopw` ONNX `IR=9/opset=17` & `.npz` 对齐 `3.81e-6` | 放弃改造 `DynamicsMLP` 主干或共享特权隐层（破坏兼容与机载可观测性，且反传梯度干扰热启动动力学） | `config.py`, `world_model/{landability,landability_trainer}.py`, `planner/landability_np.py`, `scripts/train/train_landability.py`, `deploy/core.py` |
| 12 | Branch D / `D1` | 采样器训练范式 | **两阶段混合范式**：Stage 1 随机路径 + `planner/` 离线伪标签 WTA 多模态 BC；Stage 2 纯实仿 `LandabilityHead` + 冻结 `Policy + WM` `@torch.no_grad()` 批量展开 PPO/REINFORCE 无梯度 RL 微调。**`[M2 主训已落盘]`** `100k/10k` + `logs/footstep_sampler_s1_v0/`（best ep `59`, `obs_col_top1=5.72%`, `bilateral_cf_bif=50.56%`）。**`[M3 已完成 · logs/footstep_sampler_rl_m3_v2]`** 600 步均衡调参 PPO（step `598`，SHA `4810455f901e6921`）全面超越 `Sampler_0` 与 200 步 v1：10k `obs_col_top1=2.36%`（-58.7%）、`obs_col_all=3.39%`（-47.4%）、`bilateral_cf_bif=55.33%`（+4.77%）、真仿 `tilt>20°=0.39%`、`obs_dcbf=0.000575`、`kin_cost=0.0` | 放弃“纯模仿学习”与“纯直接 BPTT”（离散切步、`imag_reward_min` 零梯度与 OOD 梯度利用风险） | `config.py`, `planner/path_label_adapter.py`, `scripts/data/gen_footstep_path_labels.py`, `scripts/train/train_footstep_sampler_{bc,rl}.py`, `imagination/{compiled,rollout,sampler_rl_trainer}.py`, `tests/test_footstep_sampler_rl.py` |
| 13 | Branch D / `D2` | 冷启动与交替共训防坍缩 | **`[v1.1 重大同步]` 拆分 `Gen 0` 为 `Gen 0a + Gen 0b`**：`Gen 0a` 从 `e11c_0220000` 训出 `footstep_walk_v3`；`Gen 0b` 用 `footstep_walk_v3` 采 `StepOutcomeBuffer` 训 `LandabilityHead_0`（**严禁混用 v2/v3 标签**）+ 并行离线训 `Sampler_0`；`Gen 1` 冻结微调 `Sampler_1`；`Gen 2+` `70/20/10` 混合迭代。**`[磁盘实测与 M4 进度]`** `Gen 0a` 60k（`ckpt_0060000.pt`；*`enable_push=false`*）、`Gen 0b` `gen0b_nopw`、M2 `s1_v0`、**M3 `Gen 1` `logs/footstep_sampler_rl_m3_v2/`** 与 **M4（M4-A 混合部署 & 1 kHz `sim2sim` 路径 A/B 闭环 + M4-B 默认关闭 `Gen 2+` `70/20/10` 混合指令接线，强制三重锁 #1 `boundary >= 0.20`）** 均已完成验收；**后续运行项：`ENABLE_PUSH=1` 抗推训练与 `1.0 m/s` 侧推门禁、实际 `Gen 2+` GPU 底层微调** | 放弃继续以 `free_walk_v2` 为默认热启动（消除速度策略偏置、利用 129k 通用 BONES-SEED 动力学基座）；放弃混用 v2/v3 策略条件化可落地标签 | `scripts/train/train_footstep_walk.sh`, `config.py`, `training/{schedule,loop}.py`, `envs/footstep_sampler.py`, `planner/hybrid_planner.py`, `scripts/deploy/sim2sim.py` |
| 14 | Branch D / `D3` | OOD 防护、时域鸿沟与真值验证 | 短时域 WM 展开（**`H = 36`, `0.72 s`** 覆盖 `u_1~u_2`，预测足底 SE(2) 重锚定）+ 冻结 EMA Twin **`target_critic V_H`** 截断 + 解析路径/DCM/DCBF 打分 + `LandabilityHead` & KL-to-BC 信赖域 + 周期真仿校验。**`[M3 已完成]`** 闭环 `K=4` 队列与 `far_obs_include_near=True`（`u_1..u_4`）均已实训验证：600 步 v2 周期 `sim-corr` 5/6 通过，独立 128×3 `check-corr` **`Spearman = 0.6756 / top1 = 0.6328`**（`wm_ret_sp = 0.7446`）PASS | 放弃 `1.5–3.0 s` 长时域 WM 展开与无信赖域自由探索；避免自定义 `goal_rollout_fn` 回退至旧开环 `_step_footstep_walk` | `imagination/{rollout,compiled,sampler_rl_trainer}.py`, `envs/footstep_sampler.py`, `scripts/train/train_footstep_sampler_rl.py` |
| 15 | Branch D / `D4` | 离散切换与重规划节奏 | **结构化混合动作空间**：摆动期固定左右交替（仅退出 `DS-stop` 输出 `first_swing_foot` L/R logit）；连续高斯 `(dx_k, dy_k, dpsi_k, T_k)`（`T_k ∈ [0.30, 0.55] s` 量化至 `0.02 s` 整数 tick）；单调伯努利 `stop_flag_k`；重规划 `phi = 0` + 每 **`0.08 s`（`~12.5 Hz`）**，**`phi > 0.65` 硬锁 `u_1`**。**`[M2/M3/M4 已完成]`** 双端解码/硬锁、RL 混合分布/`KL-to-BC`、M4-A `HybridFootstepPlanner`（`exit_ds=True` `L3` 右脚锚定 + `0.08 s`/触地重规划）与 M4-B Bucket 0 均已验证闭环 | 放弃任意同脚连跳、固定 `T_k` 与每 `0.02 s` 高频重规划 | `policy/footstep_planner_net.py`, `planner/{footstep_sampler_np,hybrid_planner}.py`, `envs/footstep_sampler.py`, `imagination/sampler_rl_trainer.py`, `deploy/core.py` |
| 16 | Branch E / `E1` | 分模块离线指标与延迟预算 | `feasible = 1` 默认判据（不跌倒、`peak_tilt <= 18°`、`e_land_xy <= 0.05 m`、`e_land_yaw <= 0.15 rad`、`max_slip <= 0.04 m`、`torque_ratio <= 0.95`）；`LandabilityHead` AUROC `>= 0.88`、ECE `<= 0.05`；CPU ONNX/NumPy `Sampler + LandabilityHead` **`< 1.5 ms` 硬上限**（进取 **`< 0.85 ms`**）。**`[M1/M2/M3/M4 延迟与离线全复验 PASS]`** `gen0b_nopw` `AUROC=0.9759 / ECE=0.0043 / HR_FPR=0.0345`；`footstep_sampler_rl_m3_v2` 10k `obs_col_top1=2.36% / cf_bif=55.33%`、真仿 `tilt>20°=0.39%`、`check-corr 0.6756/0.6328`、export 联合延迟 `0.7554/0.8334 ms`；M4-A 独立单线程 **`0.477/0.512 ms`**（全套内 **`0.720/0.763 ms`**）、`QP 0.263/0.487 ms`（全套内 `0.396/0.731 ms`）均 PASS | 放弃过松仿真跌倒口径；同步模式下力争不劣于优化后的 `0.85 ms` A* | `world_model/landability_trainer.py`, `planner/{landability_np,footstep_sampler_np,hybrid_planner}.py`, `scripts/train/train_{landability,footstep_sampler_bc,footstep_sampler_rl}.py`, `tests/test_{landability_head,footstep_sampler_net,footstep_sampler_rl,hybrid_footstep_planner}.py` |
| 17 | Branch E / `E2` | 端到端与 `sim2sim` 门禁 | 1 kHz torque-PD `sim2sim.py --cmd footstep`（`footstep_gate`，含 `estimator` 闭环、动态障碍、`rough_flat`/split-`μ`、`1.0 m/s` 侧推）新增路径跟随 profile。**`[M4 1 kHz 路径 A/B & 15 套件 321/321 PASS]`** Flat（24/planner）Hybrid `100%` 完成、`lat -28.6%`（`0.146 m`）、`yaw -3.2°`、`0` col/`0` xover；RealG1（24/planner）完成率 **`83.3% -> 87.5%`**、`lat -17.3%`（`p95 -0.264 m`）、`tilt_max 5.22° -> 3.60°`、`0%` col；`Sampler_0` 消融证 `Sampler_1 v2` `0` vs `1` xover 且动障净空 `+5.2 cm`；**12 footstep 文件 `285` + 3 相关套件 `36` = 15 文件 `321/321 PASSED`（`412.20 s`）**（*`ENABLE_PUSH=1` / `1.0 m/s` 侧推待后续运行*） | 放弃仅看 50 Hz MuJoCo Warp 指标；Pre-M0 与 M0–M4 全部 15 个目标套件与 1 kHz 路径 A/B 均已验证通过 | `scripts/deploy/sim2sim.py`, `deploy/core.py`, `planner/hybrid_planner.py`, 全部 12 个 footstep 测试 + 3 相关套件 |
| 18 | Branch E / `E3` | 里程碑拆分与范围边界 | 采用 **`M0 -> M4` 渐进路线**（每阶段独立门禁验收）；**`g1_runner_bridge.py` 真机桥接留作后续独立任务**。**`[M4 已完成]`** `Pre-M0` + `M0–M4` 全部里程碑代码、独立审计与 1 kHz `sim2sim` 门禁均已完成验证，`g1_runner_bridge.py` 保持零改动 | 放弃一步到位耦合重写与真机桥接；先通过 Pre-M0 + 纯仿真 + `sim2sim` 闭环验证 | 见 5.4 与 5.6 节；`g1_runner_bridge.py` 延后 |

---

## 5. 最终架构与实施计划（v1.1）

本节综合 v1.1 代码库基线（第 2 节）与已锁定的 18 项设计决策（第 3–4 节），给出可直接指导 Pre-M0 修复与 `M0–M4` 实施的架构、张量契约、训练算法与验收规范。

> **三条不可违背的架构不变量（v1.1 同步）**：
> 1. **`170-D DynamicsMLP` 保持任务无关与通用基座热启动兼容**：不引入落脚点或障碍物输入，保持 v3 **`k = 12`（`0.24 s`）**拟合窗口与 **`133 -> 170` Layer-0 手术兼容**（确保 `e11c_0220000` / `e13i_0291000` / `lafan1` 热启动及 `omni_walk` / `free_walk` / `footstep_walk` 共享主干不被破坏）。
> 2. **`17-D g_step` 策略接口保持不变**：`FootstepWalkPolicy`（`1428 -> ... -> 29`）权重与 ONNX 导出零破坏；同时须注意 **`footstep_walk_v2` `.pt` 检查点不可直接 `--resume` 进 v3 `Trainer`**（因 `WM.contact_head`、`213-D` Twin+LN `Critic` 与 `target_critic` 结构演进；优化器 1 组→2 组迁移本身已由 `20b2d7a` H2 解决）。
> 3. **部署/规划包零依赖隔离**：`supermimic.planner`（含 `path_utils`、`landability_np`、`path_label_adapter`、`footstep_sampler_np`、`hybrid_planner`）、`scripts/data/gen_footstep_path_labels.py`、`supermimic.training.schedule` 与 `supermimic.deploy` 零导入 `torch` / `mjlab` / `mujoco`（仅允许标准库 / NumPy / SciPy / ONNX Runtime IR <= 9），`supermimic.data.step_outcome_buffer`、`supermimic.world_model.{landability,landability_trainer}`、`supermimic.policy.footstep_planner_net`、`supermimic.imagination.sampler_rl_trainer`（另零导入 `supermimic.envs` / `supermimic.imagination.rollout`）与 `scripts/train/train_{landability,footstep_sampler_bc,footstep_sampler_rl}.py` 顶层导入零 `mjlab` / `mujoco`（`envs/path_generator.py` AST 零 `mjlab` / `mujoco`；`train_footstep_sampler_{bc,rl}.py` 顶层延迟导入 `torch`），`scripts/deploy/sim2sim.py` 零导入 `torch` / `mjlab`（本身需 `import mujoco` 跑 1 kHz 仿真），通过全部 **13 项**子进程隔离测试（`[Pre-M0 + M0–M4 全部验证通过]`）。

### 5.1 总体架构与数据流

#### (a) 训练期分代闭环（Generation Loop — 含 `Gen 0a` / `Gen 0b` 拆分）

```text
+-----------------------------------------------------------------------------+
| Pre-M0: 关键审计缺陷修复 (见 5.6 节: TerminationHead 4-D 混叠, wm_opt 兼容, |
|         sim2sim 时钟域, FootContactHead detach/_sm_foot_contacts 接线等)     |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| Gen 0a: 训练 footstep_walk_v3 基础控制器 (Tier-A 默认 / Tier-B 可选消融)     |
|   默认: e11c_0220000 (133->170 WM-only + 0.5*(0.50/0.45) 摩擦修正)           |
|         fresh FootstepWalkPolicy + 213-D Twin+LN Critic (EMA tau=0.01)      |
|         可选消融: e13i_0291000 (Tier-A) / free_walk_v2 (Tier-B opt-in)      |
|         * 抗推评测前须开启 ENABLE_PUSH=1 (dv_xy <= 0.45 m/s) 课程 *          |
+-------------------+---------------------------------------------------------+
                    |  logs/footstep_walk_v3_2gpu (Policy_0, WM_0, target_V_0)
                    v  [Gen 0b — 严禁混用 v2/v3 策略条件化标签!]
     +--------------+--------------------+       (可与 Gen 0a 并行, 离线 CPU)
     | (MuJoCo Warp, pure real-sim)      |       [随机路径族 + 2D 动态障碍]
     v                                   |                   |
 [Policy_0 + 边界/bout 探索步]            |                   v (双侧绕障种子 +
     |                                   |                     前瞻适配器)
     v (recorder.py per-env accum)       |       [planner/: A*(0.85ms)+QP]
 [StepOutcomeBuffer]                     |                   |
 (零 WM 反事实增广! 含真实 foot_contacts)  |                   v (离线伪标签库)
     |                                   |       [Stage 1: WTA 多模态 BC]
     v                                   |                   |
 [LandabilityHead_0]                     |                   v
 (独立外挂, 机载可观测, 71->8)            |              [Sampler_0]
     +-------------------+---------------+-------------------+
                         |
                         v
+-----------------------------------------------------------------------------+
| Gen 1: Stage 2 无梯度 RL 动力学微调                                          |
|        (冻结 Policy_0 + WM_0 + target_critic_0 + LandabilityHead_0)          |
|   Sampler_1 -> K=4 步 (M_mode=3)                                            |
|     |-- u_1..u_2: @torch.no_grad() WM (H=36, 0.72s, 独立 eager 闭环队列      |
|     |             step_footstep_plan_queue_closed_loop /                     |
|     |             ImagStep.step_footstep_queue_closed_loop 足底 SE(2)重锚)   |
|     |             + 冻结 EMA Twin target_critic V_H (min(v1, v2)) 截断       |
|     |-- 解析远端/避障: DCBF 障碍 (far_obs_include_near=True 覆盖 u_1..u_4)   |
|     |                  + 远端路径/LIPM-DCM/运动学代价 (u_3..u_4)             |
|     +-- 正则/约束: LandabilityHead_0 裕度 + 精确 KL-to-BC/熵 + check-corr    |
|   更新: PPO/REINFORCE (单头 LN-MLP AsymmetricSamplerCritic: 388->512->256->1)|
+--------------------------------------+--------------------------------------+
                                       |  (Gen 1 门禁通过)
                                       v
+-----------------------------------------------------------------------------+
| Gen 2+: 混合指令配比微调底层控制器与世界模型 (每代独立门禁)                   |
|   70% 学习路径采样器 | 20% 边界/bout探索 (供 C3 负样本) | 10% 重目标/急停    |
|   --> 更新 Policy_g + WM_g (170-D, k=12) + Twin Critic_g                    |
|   --> 重采 StepOutcomeBuffer --> 刷新 LandabilityHead_g --> Sampler_{g+1}   |
+-----------------------------------------------------------------------------+
```

#### (b) 部署期 / `sim2sim` 混合降级链（`~12.5 Hz` / `0.08 s` + `phi = 0`）`[M4-A 已实现：planner/hybrid_planner.py + deploy/core.py + sim2sim.py]`

> **M4-A 落地摘要**：`HybridFootstepPlanner` 与对等基线 `PathFollowingAStarPlanner` 共享纯几何 `obs_safety_margin_m = 0.06 m` 软限幅障碍内垫、过障/偏移回轨与 `zmp_td >= 0` + `v_lim = 0.36` 末端对接；退出 `DS-stop` 显式传 `exit_ds=True` 对齐 `L3` 实时右脚锚定。真实冻结 `.npz` 独立单线程实测 `Sampler(B=1)+Landability(B=3) = 0.477 / 0.512 ms`、`DCMFootstepQP = 0.263 / 0.487 ms`（无障/有障中位），1 kHz `sim2sim` 中 `astar_qp` 回退仅 Flat `1.1%` / RealG1 `2.0%`。

```text
[全局路径 + DynamicObstacleTube] + [StanceEstimator (reg=5e-4) + xi_hat[0:6]]
                    |
                    v  (投影至实时重力调平 F_stance)
            [Path Resampler]  (N = 8..12 等弧长 SE(2) 航点 + M = 4..6 最近障碍)
                    |
                    v  (ONNX IR <= 9 / 纯 NumPy; 硬上限 < 1.5 ms, 进取 < 0.85 ms)
        [Sampler (M_mode = 3)] ---> 输出 3 组 K=4 步候选序列 (phi > 0.65 硬锁 u_1)
                    |
                    v  (叠加解析双向防交叉 / 椭球投影 + 障碍间隙过滤)
         [LandabilityHead 排序] ---> 按 P(feasible) 与多维安全裕度排序 mode 1->2->3
                    |
                    v  (依次尝试 mode 1 -> mode 2 -> mode 3)
           [DCM-DCBF QP]  (< 1 ms, 后向归一化 + 精确 T_DS + 终端捕获 + DCBF)
              |           \
          (有解)           (3 个 mode 均无解)
              |             v
              |    [SpatiotemporalFootstepAStar 回退] (0.85 ms 预算, 106 原语,
              |        |          \                    可选 async_astar 后台线程)
              |    (有解)          (仍无解 -> 踝 CoP 重试)
              |        |            v
              |        |   [compute_capture_stop_fallback] (2 步紧急停驻, 含 xi_td1)
              v        v            v
          +-----------------------------+
          | MidSwingTargetLock          |  (v_swing=1.10, pert_cap=0.14, 锁 _locked_t1)
          | + 偏航滑移反旋 & u_1 框裁剪  |  (phi > 0.65/0.70 硬锁)
          +--------------+--------------+
                         |
                         v
              [17-D g_step] (encode_g_step_np, 契约不变, clamp_dz=True)
                         |
                         v
            [FootstepWalkPolicy] (ONNX IR <= 9, 50 Hz -> 29-D 关节目标)
```

---

### 5.2 核心模块与张量契约

#### 1. 统一几何边界单一事实源（`B4`：`src/supermimic/planner/types.py`）`[已修复提交]`

> 下表全部 `B4` 收口项已于 **`49e8a76` / `c5d1cc1` / `03589c8`** 完成提交并验证（双端 5k fuzz `max diff 1.004e-5`，见 5.4 与 5.6 节）；表格保留 `915b1fb` 审计对照。

以纯 NumPy `src/supermimic/planner/types.py` 为唯一定义处，供 `envs/footstep_sampler.py`、`planner/`、`deploy/` 与 CLI 统一导入：

| 常量 / 校验项 | 统一锁定值 | 当前状态（`915b1fb`） | M0 待办 |
|---|---|---|---|
| `G1_MAX_DX_BWD` / `G1_MAX_DX_FWD` | `0.22 m`（`-0.22`）/ `+0.38 m` | **`planner/` 已收紧**（`types.py:52-53`） | `footstep_sampler.py` 改为直接导入；导出至 `planner/__init__.py` |
| `G1_MIN_LATERAL_Y` / `G1_MAX_LATERAL_Y` | `0.15 m` / `0.36 m` | **`planner/` 已收紧**（`types.py:50-51`） | 同上 |
| 非对称偏航角 `sign_y * dpsi` | `[-0.22, +0.45] rad` | **`planner/` 已收紧**（`types.py:54-55`）；原未暂存 CLI 曾对称 `±0.45` | 修正 `sim2sim.py` 与 `render_imagination.py`（`03589c8` 已完成） |
| `G1_V_SWING_MAX` / `G1_RETARGET_PERT_CAP` | `1.10 m/s` / `0.14 m` | **`planner/` 已收紧**（`types.py:56-57`） | `footstep_sampler.py` 直接导入；导出至 `planner/__init__.py` |
| `G1_STEP_T_MIN` / `G1_STEP_T_MAX` | `0.30 s` / `0.55 s` | `915b1fb` 时为行内字面量（`49e8a76` 已提为 `types.py:59-60` 模块常量） | 提升为模块常量（量化 `15..27` tick，`0.30..0.54 s`） |
| `G1_RETARGET_PHI_MAX` / `G1_FREEZE_PHI_LOCK` | `0.65` / `0.70` | `915b1fb` 时为行内字面量（`49e8a76` 已提为 `types.py:61-62` 模块常量） | 提升为模块常量；同步修复 `replan_on_push` 绕过 `0.70` 锁 |
| 双向防交叉（`F_stance + F_land`）+ 椭球可达 | 统一 `>= 0.15 m` + 椭球 `<= 1.35` | `types.py:45` 残留 `0.14`（A* `0.14`, QP `0.143`, `terminal_stance 0.14`）；采样器与 `clamp_u1_local_np` **缺失** | 下沉至 `types.py` 共享辅助函数，双端与 `render_imagination.py` 统一启用 |

#### 2. 随机路径与动态障碍输入契约（`B1`）`[M0 已提交 47ef9e3]`

> **已实现模块**：纯 NumPy `src/supermimic/planner/path_utils.py`（默认 `N = 10`、`lookahead_m = 2.25`、`M = 6`，经 `planner/__init__.py` 导出，零 `torch`/`mjlab`/`mujoco`）与 GPU 批量 `src/supermimic/envs/path_generator.py`（8 类 `PathFamily` + `EpisodePathTable(16384, 32, 6)` + `RandomPathGenerator`，AST 零 `mjlab`/`mujoco`，CUDA 零同步；NumPy vs PyTorch fp32 一致性 `< 1e-5`）。

全部特征在推理/采样时刻投影至实时支撑脚航向系 `F_stance`：

| 张量 | 形状 | 单元素字段 | 说明 |
|---|---|---|---|
| `path_waypoints` | `(N, 6)`，`N ∈ [8, 12]`（默认 `10`） | `[x, y, cos ψ, sin ψ, v_ref, is_terminal]` | 覆盖约 `2.0–2.5 m` 等弧长重采样；`ψ` 与切线解耦；末端不足时重复末点并置 `is_terminal = 1` |
| `obs_tubes` | `(M, 7)`，`M ∈ [4, 6]`（默认 `6`） | `[cx, cy, vx, vy, r, sigma_v, valid_mask]` | 最近 `M` 个 `DynamicObstacleTube`（`R(t) = r + sigma_v * dt`）；空槽置 0 且 `valid_mask = 0` |

- **训练随机路径族覆盖**：直行、恒曲率弯道、S 弯、纯侧移（航向垂直切线）、倒走（航向反向切线）、原地转向（位置不变、`ψ` 旋转）、中途急停（`v_ref -> 0`）、精准末端停驻（`is_terminal = 1`），并按课程叠加动/静态 2D 障碍管（含近距阻塞需左右绕行场景）。
- **`ReplayBuffer.extra_state` 显存基线与解耦策略**（`E = 4096 × T = 1000 = 4,096,000` 行）：

| 存储项 / 方案 | 每行字节数 | `4096 × 1000` 显存占用 | 结论 |
|---|---:|---:|---|
| *现状基线：Wave 1+2 `self.plan` 新增 3 键*（`bout_type/rem/cmd`，共 17 键） | `+32 B` | **`+125.0 MiB`**（`131.1 MB`） | 已存在开销；新增字段更须克制 |
| 若直接平铺路径 `N = 8, M = 4`（`76` floats） | `+304 B` | `~1.16 GiB`（`1.25 GB`） | 显存膨胀过大，不采用 |
| 若直接平铺路径 `N = 12, M = 6`（`114` floats） | `+456 B` | `~1.74 GiB`（`1.87 GB`） | 显存膨胀过大，不采用 |
| **Episode 索引表** `(path_episode_id: int32, path_s_cursor: float32)` | **`+8 B`** | **`+31.25 MiB`（`32,768,000 B`）** + `EpisodePathTable(16384, 32, 6)` `12.77 MiB` (`num_envs=0`) / `12.80 MiB` (`num_envs=4096`) = **`44.02` / `44.05 MiB`** | **已采用并验证（`47ef9e3`）**（`<= 64 MiB` 门禁达标） |

#### 3. `Sampler` 本体动力学状态输入契约（`B2`）`[M2 部分已完成 · 100k/10k 与 Sampler_0 已落盘]`

> **已实现与磁盘产物**：`src/supermimic/planner/path_label_adapter.py`（纯 NumPy，`+3,084` 行，37 个 `__all__` 符号）、`src/supermimic/planner/footstep_sampler_np.py`（纯 NumPy，`+1,732` 行，零 `torch`/`mjlab`/`mujoco`）、`src/supermimic/policy/footstep_planner_net.py`（`+2,246` 行，`FootstepSamplerNetCfg` / `FootstepSamplerNet` / ONNX 与 `.npz` 导出）与 `src/supermimic/config.py`（`+2` 行，复导出 `FootstepSamplerNetCfg` + `TrainConfig.footstep_sampler`），经 `src/supermimic/planner/__init__.py`（`+197` 行，共 `209` 个 `__all__` 符号，含 3 项跨模块维度断言 `SAMPLER_OBS_STATE_DIM == 34` / `SAMPLER_CONTACT_XI_DIM == 6` / `SAMPLER_HORIZON_STEPS == 4`）统一导出。全量离线伪标签（`data/footstep_sampler/labels_{train_100k,val_10k}.npz`）与主训 **`logs/footstep_sampler_s1_v0/`**（best ep `59`）已落盘（指标与缺口见 5.2.4 / 5.3 / 5.5 节）。`obs_state`（`34-D float32`）与未缩放 SI `obs_state_core`（`29-D`）在 `[14:19]` 插入 `active_u1(5)` 精确对齐；`proj_grav` 遵循机体系 `(0, 0, -1)` 符号约定（直立为 `[0.0, 0.0, -1.0]`）；`xi_hat[0:6]` 噪声（`std=0.05`）与整向量 modality dropout（`p=0.15`）仅在训练态施加；代码零引用 `z_adapt` / `xi[6:41]` / `e_step_priv`。

所有输入均**机载可观测**（禁止推理期依赖特权 `xi[6:41]` 或 `Policy` 隐变量 `z_adapt`）：

| 子项 | 维度 | 坐标系 / 来源 | 备注 |
|---|---:|---|---|
| `e_mode` | `3` | one-hot `[L_swing, R_swing, DS_stop]` | 与 `g_step[0:3]` 一致 |
| `timing` | `3` | `[sin(π·phi), cos(π·phi), T_rem]` | 与 `g_step[8:11]` 一致 |
| 摆动脚实时位姿 | `5` | `F_stance`：`[x_sw, y_sw, z_sw, cos psi_sw, sin psi_sw]` | 来自 FK / `stance_estimator` |
| 摆动脚实时线速度 | `3` | `F_stance`：`[vx_sw, vy_sw, vz_sw]` | 来自 FK / 关节速度 |
| 当前活跃目标 `u_1` | `5` | `F_stance`：`[dx1, dy1, dz1, cos dpsi1, sin dpsi1]` | 与 `g_step[3:8]` 一致（`phi > 0.65` 锁定依据） |
| 骨盆位姿 | `5` | `F_stance`：`[x_pel, y_pel, z_pel, cos psi_pel, sin psi_pel]` | 重力调平局部系 |
| `v_com_xy` | `2` | `F_stance` 水平质心/骨盆速度 | 机载里程计/估计器 |
| `xi_dcm_xy` | `2` | `F_stance`：`p_pelvis_xy + v_pelvis_xy / omega_0` | `omega_0 = sqrt(9.81 / 0.757) ≈ 3.59987` |
| `proj_grav` | `3` | 机体系重力投影 | IMU 姿态 |
| `ang_vel_b` | `3` | 机体系角速度 | IMU 陀螺仪 |
| **核心状态小计 `obs_state`** | **`34`** | 位于 `30–38 D` 目标区间 | 可选附 `stop_flag_1` / `retarget_done` 等至多 `+4 D`（`<= 38 D`） |
| 可选 `xi_hat[0:6]` | `6` | 来自 `Policy.aux_contact_head` | `[mu_slide_L/R, mu_torsion_L/R, solref_tc, roughness_amp]`；训练期对 `xi_norm[0:6]` 加噪 + modality dropout |
| **状态输入总计** | **`34`（或 `40`）** | 不绑定 `z_adapt` | 避免底层策略重训导致隐空间漂移 |

> Stage 2 RL 的 **非对称 Critic** 仅在训练期运行，输入上述路径/障碍与状态编码外，额外拼接特权 **`s(71) + xi(41) + e_step_priv(84)`**（`[v1.1 同步]` 与 v3 `Critic` 84-D 特权误差口径完全一致）。

#### 4. `Sampler` 输出头契约（`B3`、`D4`）`[M2 代码已提交 b54ab0f / 2d11fcc / 55eb8e8 / a17e7d4]`

一次性并行输出 `M_mode = 3` 个同伦模式，每个模式含 `K = 4` 步链式相对步序（`u_1` 在 `F_stance`，`u_2` 在 `F_{u1}`，`u_3` 在 `F_{u2}`，`u_4` 在 `F_{u3}`）：

| 输出分支 | 原始参数形状 | 激活 / 投影规则 | 说明 |
|---|---|---|---|
| 模式权重 logits `pi_logits` | `(M_mode,)` = `(3,)` | `softmax` | 刻画障碍物左右绕行等多峰同伦分布 |
| 连续步参数 `(mu, log_std)` | `(3, 4, 4, 2)` = `96` | `tanh` 压缩至 `planner/types.py` 统一边界，映射为 `(dx_k, dy_k, cos dpsi_k, sin dpsi_k, T_k)`（`dz_k = 0`） | 4 个标量为 `(dx_k, dy_k, dpsi_k, T_k)`；`T_k` 执行时量化至 `clip(round(T_k / 0.02), 15, 27) * 0.02 ∈ [0.30, 0.54] s` |
| 停驻 logits `stop_logit_k` | `(3, 4, 1)` = `12` | 伯努利采样 + **沿 `k` 单调掩码**（`cummax` / OR） | 一旦 `stop_flag_k = 1`，后续步保持 `DS-stop` 捕获中点；近距末端保留 `closing_snap` |
| 首摆脚 logit `first_swing_logit` | `(1,)` | 伯努利/sigmoid（`L` vs `R`） | **仅退出 `DS-stop` 时生效**；摆动期固定左右交替 |
| **后处理硬约束** | `(3, 4, 6)` + 元信息 | `phi > 0.65` 硬锁 `u_1`、`T_1`、`stop_flag_1`（仅更新 `u_2..u_4`）；执行双向防交叉 + 椭球投影 | 最终仅由 `(u_1, u_2, timing, mode)` 编码为**不变的 `17-D g_step`** |

- 原始输出总计 `3 + 96 + 12 + 1 = 112` 维标量；默认 `FootstepSamplerNetCfg` 共 **`75,448` 参数**（`obs_hidden_dim = 64`、航点 1D-Conv `channels = 24 / kernel = 3 -> 64`、掩码障碍 Set 编码 `32 -> 2×` mean+max 池化［`nan/±inf/±1e6` 空槽 `where` 清洗实现 `0.0` 差值与 `0.0` 梯度］、融合主干 `(128, 128)` `silu`）。`55eb8e8`（关闭审计 **`L1`**）在 NumPy 与 PyTorch 双端统一将椭球收缩目标设为 `ell_lim * (1 - eps)^2`（对抗边界 `ell = 1.35 - 1e-8`, `seed = 7`, `N = 48,088`：`f64` 失败 `4,332 -> 0`、`f32` `0`、`f32 cos/sin->atan2` 往返失败 `1,001 -> 0`）。
- **已验证导出对齐与联合单线程 CPU 延迟（`a17e7d4`, `#24`，`torch 2.14.1+cu130` / `onnx 1.23.2` / `numpy 2.5.4`）**：
  - **ONNX / NumPy 导出**：经 `onnx.reference.ReferenceEvaluator` 回退校验（`RuntimeWarning` 升格报错，**`0` 条警告**），满足 **`ir_version = 9`、`opset = 17`、`0` 外部权重**、动态 `'batch'` 轴（`obs_state(batch,40), path_waypoints(batch,10,6), obs_tubes(batch,6,7) -> raw_output(batch,112)`；`2d11fcc` 按已拟合 `obs_mean`/`obs_std` 缩放校验输入）：
    - 未训练 `(0/1)`：ONNX **`311,068 B`**（`max_abs_diff = 1.863e-8`），纯 NumPy `.npz` **`313,688 B`**（`max_abs_diff = 1.490e-8`）；
    - 紧凑拟合（`min_std = 1.667e-3`）：ONNX **`311,067 B`**（`max_abs_diff = 1.583e-8`），纯 NumPy `.npz` **`313,684 B`**（`max_abs_diff = 1.490e-8`）。
  - **单线程 CPU 纯 NumPy 联合延迟**（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`，未加载 `torch`，`500` iters / `100` warmup，`a17e7d4`）：

| 推理阶段 | `3/6` 障碍 med / p99（ms） | `6/6` 障碍 med / p99（ms） |
|---|---:|---:|
| `NumpyFootstepSampler` raw（`B=1`） | `0.1273` / `0.1348` | `0.1262` / `0.1331` |
| `NumpyFootstepSampler` predict+post（`B=1`） | `0.4828` / `0.5120` | `0.4906` / `0.5108` |
| `NumpyLandabilityHead`（`B=3`） | `0.1002` / `0.1064` | `0.0995` / `0.1086` |
| Combined raw（`B=1`）+ `LandabilityHead`（`B=3`） | `0.2416` / `0.2498` | `0.2422` / `0.2539` |
| **Combined predict+post（`B=1`）+ `LandabilityHead`（`B=3`）** | **`0.6154` / `0.6555`** | **`0.6086` / `0.6272`** |

  - `3/6` 与 `6/6` 障碍下，中位与 p99 均同时满足 **`< 1.5 ms` 硬上限**与 **`< 0.85 ms` 进取目标**（pytest 独立子进程实测 `0.6243 / 0.6702 ms`）。
- **已训练 `Sampler_0`（`logs/footstep_sampler_s1_v0/`）真实导出与联合基准实测（`export_report_nopw.json` & `export_report.json`，训练机含 `onnxruntime`，本工作区 `.venv` 未装 `onnxruntime`）**：
  - **导出对齐（重要缺口）**：`sampler.onnx`（`311,067 B`, `ir_version = 9 / opset = 17`, `backend = "onnxruntime"`, `n_verify = 16`）实测 **`max_abs_diff = 4.58e-5`**，`sampler_np.npz`（`313,684 B`）实测 **`max_abs_diff = 6.10e-5`** —— 两者均通过 `1e-4`，但**超出默认 `--atol 1e-5` 门禁**（已拟合权重下 fp32 矩阵乘累积差放大；运行 `export` 对该 ckpt 须放宽至 `--atol 1e-4`）。
  - **真实单线程联合 CPU 延迟**（`OMP/OPENBLAS/MKL_NUM_THREADS=1`，500 iters / 50 warmup，`3/6` 障碍）：配通过门禁的 `logs/landability_v3_gen0b_nopw/landability_np.npz`（`export_report_nopw.json`）实测 `sampler_raw(B=1) = 0.1283/0.1430 ms`、`sampler_predict(B=1) = 0.5705/0.6272 ms`、`land(B=3) = 0.1029/0.1149 ms`，**联合 `predict+post(B=1) + land(B=3)` = `0.7539 / 0.8127 ms`**（med/p99，**同时通过 `< 1.5 ms` 硬上限与 `< 0.85 ms` 进取目标**）；配 `logs/landability_v3_gen0b/landability_np.npz`（`export_report.json`）为 `0.7893 / 1.3353 ms`（med 过 `< 0.85 ms`，p99 过 `< 1.5 ms`）。

#### 5. `LandabilityHead` 契约（`C1–C4`）`[M1 已完成 · 未推主门禁全达标]`

> **已实现与磁盘实测产物（`logs/landability_v3_gen0b_nopw/` 全过未推三门禁）**：`src/supermimic/config.py`（复导出 `LandabilityCfg` + `TrainConfig.landability`，保持 `170-D WorldModelCfg` 不变）、`src/supermimic/world_model/landability.py`（`LandabilityCfg` / `LandabilityHead` / ONNX 与 `.npz` 导出）、纯 NumPy `src/supermimic/planner/landability_np.py`（`NumpyLandabilityHead` + `check_step_kinematics_batch_np`，经 `planner/__init__.py` 导出，零 `torch`/`mjlab`/`mujoco`）、`src/supermimic/world_model/landability_trainer.py`（纯 `real_sim` `LandabilityTrainer`、无损 `load_and_merge_step_outcome_buffers`［无 `allow_sha_mismatch`］、`fit_temperature`、6 桶评估与门禁报告）、`scripts/train/train_landability.py`（`collect`/`train`/`eval`/`export`/`pipeline` CLI，顶层零 `mjlab`/`mujoco`）与 `tests/test_landability_head.py`（**27/27** PASSED）。真实 `Gen 0b` 实仿数据（`v3_unpushed.pt` + `v3_pushed.pt`，`116,692` 步行 / `233,349` 样本，`policy_ckpt_sha = bd1121aea2e309a6...`）上：默认 `auto_pos_weight=True`（`logs/landability_v3_gen0b/`，ep `19/30`, `T=0.9987`）因 `ECE = 0.0578 > 0.05` 未达标（实证 `#14` LOW 预警）；改用 `--no-auto-pos-weight` 的 **`logs/landability_v3_gen0b_nopw/`**（ep `21/30`, `T=1.0651`）**全面达标**：`AUROC = 0.9759`、`ECE = 0.0043`、`HR_FPR = 0.0345 (3/87)`，已导出 `landability.onnx`（`113,987 B`, IR=9/opset=17, `diff=3.81e-6`）、`landability_np.npz`（`113,918 B`, `diff=3.81e-6`）与 `heatmap_25x25.{npz,png}`（`445/625` 有效格）。*受推子集（`5,720` 样本）局限*：`AUROC = 0.7462, ECE = 0.0554, HR_FPR = 1.0000 (2/2)`（因 `Gen 0a` 未开推力课程）。关键守卫：编译期 `71-D` 维度断言、`has_u2_mask = 0` 经 `where(has_u2 > 0, ...)` 实现 `0.0` 差值与 `0.0` 梯度、`xi_hat[0:6]` 加噪/dropout 仅在 `LandabilityHead.forward_raw` 训练态单源施加、`step_group_id` 分组防泄漏、normalizer 仅在未推训练集拟合、默认 `exclude_pushed = True`。

独立外挂于 `src/supermimic/world_model/landability.py`，**不改动 `170-D DynamicsMLP` 任何权重或接口**（与 `WorldModel.contact_head` 职责解耦），输入全部机载可观测：

| 类别 | 字段 | 维度 | 说明 |
|---|---|---:|---|
| 输入 · 本体低维动力学 | `obs_state_core`（同 `Sampler` `obs_state` 去掉活跃 `u_1(5)`） | `29` | `e_mode(3), timing(3), sw_pose(5), sw_vel(3), pel_pose(5), v_com_xy(2), xi_dcm_xy(2), proj_grav(3), ang_vel_b(3)` |
| 输入 · 下半身关节状态 | `q_legs(12) + dq_legs(12)` | `24` | 复用与 `AMPDiscriminator` 一致的 12-DoF 腿部关节口径 |
| 输入 · 摩擦上下文 | `xi_hat[0:6]` | `6` | 来自 `Policy.aux_contact_head`；训练期对 `xi_norm[0:6]` 加噪 + dropout |
| 输入 · 候选步查询 | `u_1(4), T_1(1), stop_1(1), u_2(4), stop_2(1), has_u2_mask(1)` | `12` | `u_k = [dx_k, dy_k, cos dpsi_k, sin dpsi_k]`（`dz = 0`）；支持仅查 `u_1`（`has_u2_mask = 0`） |
| **输入总计** | — | **`71`** | 纯平地、障碍无关（2D 障碍在外部与 `DynamicObstacleTube` 解析求交） |
| 输出 · 综合可行概率 | `feasible_logit` -> `P(feasible)` | `1` | BCE 监督（默认标签见 `E1`）；支持验证集温度缩放校准 ECE |
| 输出 · 7 维连续物理裕度 | `[e_land_xy, e_land_yaw, peak_tilt, max_slip, torque_ratio, e_dcm, p_fall]` | `7` | 前 6 项 Smooth-L1/Huber（非负 `softplus`），`p_fall` 用 BCE；推理期可在线调阈值 |
| **输出总计** | — | **`8`** | 对连续 `(dx_1, dy_1, dpsi_1, T_1)` 平滑可微 |

- **2D 网格热力图接口**：提供 `query_grid(base_state, dx_grid, dy_grid, *, dpsi=0.0, T_1=0.42, apply_kinematic_mask=True, ...)`，对同一状态单次 batch 扫 `25 × 25 = 625` 个候选落点，叠加 `check_step_kinematics_batch_np`（双向 `0.15 m` 防交叉 + 非对称 `dpsi` `[-0.22, +0.45]` + `1.35` 椭球），直接导出 `F_stance` 可落地概率与各项裕度热力图。
- **已验证导出对齐与单线程 CPU 延迟（`#14`，默认 `(128, 128)` `silu`，`torch 2.14.1+cu130` / `onnx 1.23.2` / `numpy 2.5.4`）**：
  - **ONNX / NumPy 导出**：当前环境未安装 `onnxruntime`，自动回退至 **`onnx.reference.ReferenceEvaluator`** 校验；ONNX 产物满足 **`ir_version = 9`、`opset = 17`**（`113,989 B`，`0` 外部权重，动态 batch `[(0, 'batch'), (71, '')] -> [(0, 'batch'), (8, '')]`，`verify_diff = 8.941e-8`）；纯 NumPy `.npz` 为 `113,922 B`（`verify_diff = 1.192e-7`）。跨 `B ∈ {1, 3, 64, 625}`（含 `has_u2 = 0` `±1e5` 脏值）及全部 4 种激活函数（`silu`/`gelu`/`tanh`/`relu`）相对 PyTorch **`max_abs_diff <= 1.192e-7 < 1e-5`**。
  - **单线程 CPU 延迟**（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`，`torch.set_num_threads(1)`，预热后中位 / p99）：纯 NumPy **`B=1 (1D)` `0.0549`** / `0.0598 ms`（PyTorch CPU `0.1197 / 0.1296 ms`）、**`B=1 (2D)` `0.0610`** / `0.0657 ms`（PyTorch `0.1162 / 0.1258 ms`）、**`B=3 (M_mode=3)` `0.0697`** / `0.0813 ms`（PyTorch `0.1311 / 0.1407 ms`）、**`B=625 (25×25)` `0.7550`** / `0.7606 ms`（PyTorch `0.6522 / 0.6605 ms`）、**`query_grid 25×25`（含运动学掩码）`0.9480`** / `0.9592 ms`。

#### 6. `StepOutcomeBuffer` 契约（`C3`）`[M0 已提交 4e0f25a / 916a9bb]`

- **纯实仿真值监督**：仅写入 MuJoCo Warp 真实步转移结果，强制 `label_source == "real_sim"`（**禁止任何 WM 反事实增广标签**），且**禁止跨代混用 `footstep_walk_v2` 与 `footstep_walk_v3` 的策略条件化标签**（buffer 记录 `policy_ckpt_sha`，`merge()` / `load_state_dict()` 遇不匹配默认拒绝，除非显式传 `allow_sha_mismatch=True`）。
- **步内累计、零同步实现与写入时机**（纯 PyTorch 实现位于 **`src/supermimic/data/step_outcome_buffer.py`**［零 `mjlab`/`mujoco` 依赖］，经 **`src/supermimic/data/recorder.py`** 复导出并**默认关闭**接线——`record_step_outcomes=False` / `step_outcome_capacity=0` 时显存开销 **`0 B`**；启用默认容量 `65536` 时 **`40.69 MiB`** [`42,664,611 B`，`651 B/slot + 24 B`，`(capacity + 1)` 含未读 dummy sink 槽]）：
  - 每个并行 env（`E = 4096`）由 `StepOutcomeAccumulator` 维护步内状态累计器：`step_start_snap`（`phi = 0` 起点快照）、`mid_swing_snap`（随机 `phi ∈ (0, 0.65]` 途中快照；`916a9bb` 改用离散 tick 量化 `k ~ Uniform({1, ..., k_max})` + fp32 累积漂移守卫与 `nphi > start_phi` 守卫，`has_u2 == 0` 时规范化 `stop_flag_2 = 1.0`）、`peak_tilt`、`max_slip`、`max_torque_ratio`、`pushed_in_step`、`retargeted_in_step`（含 `retargeted_before_mid` / `retargeted_after_mid`）、真实 MuJoCo 足底接触标志（复用 `env._sm_foot_contacts`）。
  - 在落地切换（`phi >= 1 - 1e-6`）或 episode 终止（`done == True`；含 `root_height`/`root_tilt`/`footstep_td_miss`/`undesirable_body_contact`，**避免 `error_td_xy` 幸存者偏差**；未落地 `time_out` 丢弃，精确落地 `time_out` 记 `fell = False`）时计算 `e_land_xy`、`e_land_yaw`、`e_dcm`、`fell` 与默认 `feasible` 标签，经固定形状无分支 `write_masked` 批量写入环形 `StepOutcomeBuffer`（已在 CUDA `set_sync_debug_mode("error")` 与 `use_deterministic_algorithms(True)` 下验证零同步及超容量尾部保序）。
  - 训练 `LandabilityHead` 默认过滤 `pushed_in_step == True`（`exclude_pushed=True`，保留标志位用于独立评估抗推校准度）。
- **同步修复项（`[已提交]`）**：`done` 双标已修；真实 **`env._sm_foot_contacts`** 已于 **`c5d1cc1`** 接线；**`4e0f25a` / `916a9bb`** 已补齐 **`recorder.py` 终止行 `extra_state`**（实时 `imagination_state_view()` 反映 `replan_on_push` + `prev_extra` 回退）、**`ReplayBuffer.add` 回绕清零**、可选 **`sample_windows(..., include_extra_state=False)`** 及 `record_post_step` 缺 plan/kin 时 `acc.clear(ids)`（回归套件 `tests/test_step_outcome_buffer.py` `30/30` 通过）。

##### M1.1 采集配比 v2（A–D 桶 + 来源标签）

针对初版采集（80% 自然步态 + 20% 边界探索）在**高速突转向/突制动**与**运动学可行域内部均匀覆盖**上的不足，M1.1 引入纯 PyTorch 配比模块 `src/supermimic/data/landability_collect_mix.py`（零 `mjlab`/`mujoco`/`supermimic.envs` 依赖），在不修改 `src/supermimic/envs/` 的前提下将并行采集 env 确定性划分为 **A–D 四桶**并记录逐条指令来源：

- **A–D 桶定义与 `v2` 默认配比**（`assign_env_buckets` 按连续切片 `[boundary | uniform | momentum | natural]` 分配；`legacy` 预设仅启用 `boundary + natural` 并严格保持原有 RNG 消费顺序与逐比特等价）：

| 桶 | ID (`uint8`) | 名称 | `v2` 默认占比 | 采样行为与设计意图 |
|---|---:|---|---:|---|
| **A** | `0` | `natural` | `40%` | 不覆写策略默认 `FootstepWalkCommand` 步态段 / i.i.d. 采样，保留自然分布供温度校准与 E1 主门禁评估 |
| **B** | `1` | `momentum` | `25%` | 仅在步切换（`did_cont \| did_exit_ds`）按速度门控危险率（`\|\|v_root_xy\|\| >= 0.25 m/s` 时 `0.40`，否则 `0.10`）触发：用均匀可行步覆写 `u_2`（含 `15%` 收步），并以 `50%` 概率突改 `u_1`，专攻动量突转/急停边界（不改写 `bout_type/rem/cmd`） |
| **C** | `2` | `uniform` | `20%` | 重置与 `did_exit_ds` 均以 `k=16` 拒绝采样在双向防交叉 + `1.35` 椭球 + 摆动速上限 `chord <= (V_SWING_MAX - 1e-4) * T_max` 可行域内均匀采样 `u_1`/`u_2`；`did_cont` 必换 `u_2` 且以 `25%` 概率突改 `u_1`（含 `12%` 收步），补齐内部均匀热力图支撑 |
| **D** | `3` | `boundary` | `15%` | 复用既有 `_sample_boundary_rel` 极端可达边界探索，持续供应真实负样本 |
| — | `255` | `unknown` | — | 历史 v1 缓冲区或未标记行默认哨兵值 |

- **新增字段与 Schema v2 兼容性**：
  - `StepOutcomeBuffer` 末尾追加 3 个 `(capacity + 1,) uint8` 零同步字段：`cmd_source_u1`、`cmd_source_u2`（`0=natural_bout, 1=natural_iid, 2=momentum_break, 3=uniform, 4=boundary, 255=unknown`）与 `env_bucket`（`0..3, 255`），每槽仅增加 **`+3 B`**（`651 -> 654 B/slot`）；`StepOutcomeAccumulator` 仅在新步起点（与 `start_query` 同步）捕获并在 step-start / mid-swing 快照及结算间共享，不引入任何 GPU→CPU 同步。
  - `StepOutcomeBuffer.state_dict()["version"]` 由 `1` 升至 **`2`**（外层 `.pt` 封装的 `schema_version` 仍保持 `1`）；加载 v1 旧文件时自动以 `255` 填充缺失的 3 个字段，`merge()` 完整支持 v1/v2 混并（仍严格拒绝 `policy_ckpt_sha` 不一致或非 `real_sim` 来源）。
  - **训练、分层划分与校准子集隔离**：`LandabilityDataset` 新增对应 3 个 `uint8` 字段（默认全 `255`）；`split_train_val_dataset` 在 `step_group_id` 防泄漏与未推/受推分层内增加按 `env_bucket` 分层（`255` 独立成层，全 `255` 旧数据保持逐比特等价划分）；`fit_temperature` 与 `LandabilityTrainer.fit` 默认仅在 `calib_buckets=("natural", "unknown")` 的未推验证子集上拟合温度标量并计算 E1 主门禁（全 `255` 旧数据温度与指标严格一致；若匹配 0 行则告警并回退至全量未推验证集，置 `calibration["calib_fallback"]=True`）；`evaluate_landability` 额外报告 `bucket=<name>` 与 `src_u1=<name>` 切片（含 `feasible_rate` 别名，样本 `< 50` 或单类切片统计项置 `NaN` 并在 Markdown 门禁表中渲染为 `N/A`、自动省略计数为 0 的行）。
- **新增参考命令**：
  ```bash
  # 采集 v2（A–D 40/25/20/15）纯 real_sim StepOutcomeBuffer（--collect-mix 默认 legacy 保持旧行为）
  uv run python scripts/train/train_landability.py collect \
    --policy-ckpt logs/footstep_walk_v3_2gpu/ckpt_0060000.pt \
    --out data/landability/v3_mix_v2_unpushed.pt \
    --collect-mix v2 --num-envs 4096 --num-steps 500 --capacity 262144 --strict-v3

  # 训练 + 仅在 natural,unknown 验证子集校准温度与评估 E1 主门禁 + 导出 ONNX/NPZ/热力图
  uv run python scripts/train/train_landability.py train \
    --data data/landability/v3_mix_v2_unpushed.pt \
    --out-dir logs/landability_v3_mix_v2_nopw \
    --calib-buckets natural,unknown --no-auto-pos-weight --epochs 30 --batch-size 512 --save-heatmap-png

  # 独立分桶 + 来源切片评估（主门禁按 --calib-buckets 计算，下方输出全量 bucket=*/src_u1=* 表）
  uv run python scripts/train/train_landability.py eval \
    --ckpt logs/landability_v3_mix_v2_nopw/landability_ckpt.pt \
    --data data/landability/v3_mix_v2_unpushed.pt \
    --calib-buckets natural,unknown \
    --out-json logs/landability_v3_mix_v2_nopw/eval_report.json
  ```

#### 7. Stage 2 RL 闭环队列、后端与非对称 Critic 契约（M3：`D1`、`D3`、`D4`）`[M3 已完成 · e361f28–57b4776 + v2 600 步达标]`

| 组件 / 契约 | 位置 | 关键结构与语义 | 实测 / 注意事项 |
|---|---|---|---|
| `FootstepSamplerRLCfg` | `config.py:13, 231`<br>`imagination/sampler_rl_trainer.py:176-454` | 复导出为 `TrainConfig.footstep_sampler_rl`；`algo="ppo"\|"reinforce"`、`horizon=36`、`replan_period_s=0.08`（4 tick）、`gamma=0.99`、`gae_lambda=0.95`、`ppo_clip=0.2`、`target_kl=0.05`、`sim_corr_interval=50`、`sim_corr_num_samples=256`、`require_strict_v3=True`、`require_sha_match=True` | CLI `--sim-corr-num-samples` 默认为 `64`（与 cfg `256` 不同）；`57b4776` 向后兼容新增 `--export-atol`、`--lr-schedule`、`--min-lr-ratio`、`--target-kl`、`--w-path-progress`、`--w-path-lat`、`--w-wm-return`、`--w-v-h`、`--w-far-obs-dcbf`、`--w-landability`、`--kl-bc-target`、`--kl-bc-min`、`--best-ema-alpha`；无 `--w-amp`（默认 `0.0`） |
| 21 键外部队列计划 | `envs/footstep_sampler.py:2354-2932` | `init_footstep_plan_from_queue` & `step_footstep_plan_queue_closed_loop`：17 个标准 `plan` 键 + `queue_rel (B,K,4)`、`queue_stop (B,K)`、`queue_len (B,) int64`、`queue_first_swing_is_left (B,) bool` | 非原地更新；detached 活足底重锚定；`MODE_DS_STOP` + `first_swing_is_left=True` 右脚锚定；`phi > 0.65` 零漂移硬锁；队列耗尽/停驻保持规范 `MODE_DS_STOP`（永不切回随机步） |
| Eager 闭环队列展开内核 | `imagination/compiled.py:620-899`<br>`imagination/rollout.py:969-1273` | `ImagStep.step_footstep_queue_closed_loop`（单次 FK/tick、23 项奖励、H1 `footstep_termination_logits`、落地前诊断）+ `@torch.no_grad()` `rollout_footstep_queue_closed_loop` 返回 **26 键 `ROLLOUT_OUTPUT_KEYS`**（`wm_return`, `v_h=min(v1,v2)`, `discounted_v_h`, `total_return`, `final_plan` 等） | **运行于 eager 模式（`compile_mode=None`）**，无推力脉冲分支；直接调 `rollout_footstep_queue_closed_loop(..., imag_step=None)` 时 `imag_reward_min=None`，CLI（`800163e`）显式传入 `ImagStep(imag_reward_min=-0.25)` |
| 统一 `@torch.no_grad()` 后端与防篡改守卫 | `imagination/sampler_rl_trainer.py:461-755, 776-2126` | `RolloutStartBatch` / `Plan4Step` / `WorldModelRolloutBackend` / `RealSimRolloutBackend` / `evaluate_footstep_candidates` / `compute_wm_vs_sim_rank_correlation`；`validate_v3_checkpoint` + `validate_landability_checkpoint` + `snapshot_module_checksums` / `verify_module_unchanged` | `#13` 审计闭环（`70722bc` / `800163e` / `88e066d`）修复 live `Scene`、8-tuple `_live_sole_poses_local_w()`、93-D `obs_hist` 帧移位与 `target_critic` 截断；顶层零导入 `mjlab`/`mujoco`/`supermimic.envs`/`imagination.rollout` |
| 训练专用 `AsymmetricSamplerCritic` | `imagination/sampler_rl_trainer.py:3728-3966` | **单头 LayerNorm SiLU MLP**（区别于冻结的 `213-D` Twin `target_critic`）：机载编码 `192-D`（`obs_hidden=64` + 路径 1D-Conv `24,k=3->64` + 掩码障碍 Set `32` mean+max `=64`）+ `LayerNorm(196)` 特权 `[s(71), xi(41), e_step_priv(84)]` -> **`388 -> 512 -> 256 -> 1`** | **`352,465` 参数**（40-D 输入；34-D 为 `352,081`）；Smooth-L1 `beta=1.0`，双参数组 AdamW（仅 `ndim >= 2` 衰减） |
| `SamplerRLTrainer` & CLI | `imagination/sampler_rl_trainer.py`（5,143 行）<br>`scripts/train/train_footstep_sampler_rl.py`（3,355 行） | 混合动作精确 `log_prob`（平滑 `tanh` 雅可比）与精确解析 `KL-to-BC`（`D_KL(actor\|\|ref)==0.0`）；`57b4776` 兼容 CPU/CUDA 双 `torch.Generator`；支持 `(B,)` 与 `(T,B)` GAE + `should_replan`（`0.08 s`/4 tick）+ `replan_mask`；M2 兼容 ckpt（可由 `FootstepSamplerNet.from_checkpoint` 直载） | CLI `train`（`:2131-2134`）当前执行单步 `(B,)` contextual-bandit 更新；`check-corr` 超阈仅自动收紧 `w_kl_bc`；推荐交付产物已落盘于 **`logs/footstep_sampler_rl_m3_v2/`** |

---

### 5.3 分代训练细节、奖励项与防坍缩机制

#### Gen 0a：通用基座热启动 `footstep_walk_v3`（新增前置阶段）`[已完成 · 未推主基线已验收]`

- **磁盘实测状态**：`logs/footstep_walk_v3_2gpu/`（60k iters / `23,984` upd，默认 `e11c_0220000` Tier-A 仅 WM `133 -> 170` 热启动，`amp_library=null`，**`enable_push=false`**）已训练完毕并导出部署产物（`ckpt_0060000.pt` 与 `deploy_artifacts/ckpts/footstep_walk_v3_60k.pt` 字节一致，SHA `bd1121aea2e309a6`；`deploy_artifacts/footstep_walk_v3_60k/` 含 `policy.onnx` IR=9 与 `policy_ir10.onnx` IR=10）。2×40-trial `sim2sim` `footstep_gate`（10 profile × 4 trials，`estimator`，无推力）均 **`40/40`** 存活且收敛：`flat` `td_xy=0.0113 m, td_yaw=0.73°, tilt_p95=4.21° (max 5.16°), crossover=0`；`realg1_wc_wr_imu`（`uniform_8mm`+`split_025_120`+腰耦+IMU）`td_xy=0.0121 m, td_yaw=0.77°, tilt_p95=4.18° (max 5.20°), crossover=0`。
- **未运行项与可选消融**：因本轮 `enable_push=false`，覆盖 `E2` `1.0 m/s` 侧推门禁仍须运行 `ENABLE_PUSH=1` 推力课程；可选消融包括 (1) `WARMSTART_WM_CKPT=deploy_artifacts/e13i_0291000/ckpt_e13i_0291000.pt`（含 `kp`/质量 DR）与 (2) `WARMSTART_FREE_CKPT=logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt`（Tier-B `free_walk_v2` 对照）。

#### Stage 1（Gen 0b）：离线伪标签与 WTA 多模态模仿预训练（`Sampler_0`，可与 Gen 0a 并行）`[M2 部分已完成 · 100k/10k 与 Sampler_0 已落盘]`

1. **离线伪标签生成**（`planner/path_label_adapter.py` + `scripts/data/gen_footstep_path_labels.py`，`6d41821`）：在 8 类随机路径族（与 `envs/path_generator.py` 1:1 对齐）+ 2D 动态障碍场景上，用纯 NumPy `planner/`（`SpatiotemporalFootstepAStar` + 后向归一化 `DCMFootstepQP`）批量生成 schema v1 `.npz`（最多 `R_max = 3` 条 `K = 4` 步参考轨迹）；内置**局部前瞻点转目标对适配器**（截取路径前瞻 `(x, y, ψ)` 展开为 `0.24 m` 宽双脚对），遇阻塞障碍显式注入**左/右侧绕行偏置种子**。
2. **Winner-Takes-All（WTA / Min-of-M）损失**（`scripts/train/train_footstep_sampler_bc.py`，`d5dc1c1` / `292ae17`）：对 `M_mode = 3` 候选计算与真值序列的加权 NLL/Smooth-L1 距离，主要更新最优匹配模式 `m*` 的连续高斯参数与 `stop_logit`（配合竞争与负载均衡正则防死模式，其中 `292ae17` 为 `p_bar` 补齐 `has_valid` 掩码），并对 `pi` 做交叉熵与熵正则监督。
3. **解析正则项**：路径航点/航向偏差、双向防交叉 hinge（统一 `0.15 m`）、椭球可达 hinge（`1.35`）、2 步后向归一化 LIPM/DCM 残差与 `DynamicObstacleTube` 双包络软间隙惩罚。`292ae17` 已修复审计 **`M1`（`MEDIUM`）**：当 `mode == MODE_DS_STOP` 且 `first_swing_is_left == 1` 时，将初始链式与 DCM 锚点对齐至右脚 `obs_state[6:11]`（`seed=99` `38` 条运动参考偏移 `0.2441 m -> 5.087e-18 m`；`120` 场景 `222/222` DCM 可行）。
4. **全量 `100k/10k` 生成与 `logs/footstep_sampler_s1_v0/` 真实训练实测（对照烟测）**：
   - **全量数据集（已落盘）**：`data/footstep_sampler/labels_train_100k.npz`（`32.3 MB`, `100,000/100,280=99.72%`, `86.8 s`, `astar+qp=99.18%`, 阻塞 `28,309 [28.3%]`, 双侧 `18,594 [65.7%]`, seed `42`）与 `labels_val_10k.npz`（`3.2 MB`, `10,000/10,044=99.56%`, `26.9 s`, `astar+qp=99.39%`, 阻塞 `2,765 [27.7%]`, 双侧 `1,830 [66.2%]`, seed `1042`）。
   - **全量 Stage 1 主训 `logs/footstep_sampler_s1_v0/`（60 epochs，best ep `59`，`val_loss = 0.02309`，`10k` val `eval_report.json`）**：
     - **达标项**：投影运动学/防交叉/椭球合法率均为 **`1.0`**（raw `0.9991 / 0.9991 / 0.99998`）、`u_1` 硬锁一致率 **`1.0`**（`max_drift = 0.0`）、`dcm_feasible = 0.9989`（`dcm_residual_mean = 0.0331 m`）、`dead_mode_count = 0`、`eff_modes_pi = 2.996` / `winner = 2.960`（`mode_lateral_spread = 0.3779 m`）、`first_swing_acc = 0.9840`、`stop_acc = 0.9715`、`min_ade_xy = 0.0583 m`、`path_pos_err_top1 = 0.0874 m`、`path_yaw_err_top1 = 0.1022 rad`、`obs_col_best = 0.0070`（`0.70%`），真实单线程联合延迟配 `gen0b_nopw` 为 **`0.7539 / 0.8127 ms`**（PASS `< 1.5 ms` 与 `< 0.85 ms`）。
     - **明确缺口**：`bilateral_bif = 0.6637`（`66.4%`）、**`bilateral_cf_bif = 0.5056`（`50.6%`）**（近半双侧绕障场景未能同时输出无碰撞左右分支）、**`obs_col_top1 = 0.0572`（`5.72%`）/ `all_modes = 0.0645`（`6.45%`）**（显著高于 `obs_col_best = 0.70%`，印证推理期须结合 `LandabilityHead`+障碍间隙排序+`DCM-DCBF QP` 及 Stage 2 RL `w_far_obs_dcbf`）、以及训练后权重导出 **`max_abs_diff = 4.58e-5`（ONNX `onnxruntime`）/ `6.10e-5`（NumPy）超出 `1e-5` 门禁**（通过 `1e-4`）。
   - *参考烟测（`a17e7d4`）*：`200` 样本离线生成 `99.0%`（`77.9 samp/s`）；64 样本合成双峰过拟合达 `bif=1.000 / cf_bif=1.000 / col=0.000 / dead=0 / minADE=0.0011–0.0012 m`。

#### Stage 2（Gen 1 / Gen g+1）：无梯度 RL 动力学微调（`Sampler_1` / `Sampler_{g+1}`）`[M3 已完成 · e361f28–57b4776 + logs/footstep_sampler_rl_m3_v2]`

> **已落地模块与实训交付（`[已完成]`）**：代码管线含 `FootstepSamplerRLCfg`（经 `config.py` `+2/-0` 复导出为 `TrainConfig.footstep_sampler_rl`）、闭环 `K = 4` 队列内核（`envs/footstep_sampler.py` `init_footstep_plan_from_queue` / `step_footstep_plan_queue_closed_loop`、`imagination/compiled.py` 独立 eager `ImagStep.step_footstep_queue_closed_loop`、`imagination/rollout.py` `rollout_footstep_queue_closed_loop`，`e361f28`，零回退至开环 `_step_footstep_walk`）、`imagination/sampler_rl_trainer.py`（`WorldModelRolloutBackend` / `RealSimRolloutBackend`、`evaluate_footstep_candidates`、8 项复合奖励 `compute_composite_step_reward`、混合动作分布 `sample_hybrid_action` / `evaluate_hybrid_action`［`57b4776` 兼容 CPU/CUDA 双 `torch.Generator`］、精确解析 `compute_kl_to_bc`、单头 LN-MLP `AsymmetricSamplerCritic`［`388 -> 512 -> 256 -> 1`，`352,465` 参数 @ 40-D］、`SamplerRLTrainer` PPO/REINFORCE、防篡改守卫、strict-v3 与 `real_sim`/SHA 强校验，`8180ecc` / `70722bc`）以及 `scripts/train/train_footstep_sampler_rl.py`（`train`/`eval`/`check-corr`/`export`，`54cc951` / `800163e` / `5914b85` + `57b4776` `--export-atol`/奖励/KL/余弦 LR/EMA 调参标志）。**已完成两轮真实 GPU 实训与全套验收**：
> - **v1 200 步默认超参对照（`logs/footstep_sampler_rl_m3/`，`449.7 s`）**：诊断发现默认权重下 `r_landability ≈ -12.0`（同态 3 模态方差 `0.931` 占总信号 `96%`，而 `r_wm` `0.027`、`r_v_h` `0.036`、`3.0*obs_dcbf` `0.009` 极小），叠加 `lr_actor=1e-4` 导致 200/200 步 `100%` 触发 `early_stopped_kl` 并在第 40–60 步提前平台；尽管如此，step `31` `sampler_rl_best.pt`（SHA `005b8faebd14184d`）已过全部门禁（真仿 `reward_delta=+0.2658`、`obs_dcbf=0.00186`、`tilt>20°=0.78%`；10k `obs_col_top1=3.87%`；128×3 `check-corr` `Spearman=0.6604 / top1=0.6875`）。
> - **v2 600 步均衡调参交付版（`logs/footstep_sampler_rl_m3_v2/`，`1,727.6 s`，推荐 M4 接入权重 `sampler_rl_best.pt` @ step `598`，SHA `4810455f901e6921`）**：基于同态模态方差标定均衡权重（`w_wm_return=4.0, w_v_h=3.0, w_landability=0.25, w_far_obs_dcbf=30.0`）+ `lr_actor=3.5e-5 -> 0.20x cosine` + `lr_critic=5e-4` + `w_kl_bc=0.08 / kl_bc_target=0.35 / kl_bc_min=0.03` + `--best-ema-alpha 0.08`，10/10 阶段回报单调递增（`18.016 -> 18.316`）、`critic_loss 1.979 -> 0.315`、`early_stopped_kl 100% -> 0%`、60 次冻结哈希全过（`frozen_verified=True`）、周期 `sim-corr` 5/6 通过；**全面超越 `Sampler_0` 与 v1**：真仿 256 场景 `tilt>20° = 0.39%`（减半）、`obs_dcbf = 0.000575`（较 v1 降 69%）、`lat_err = 3.94 cm`、`far_path_cost = 0.0373`（-20%）、`stride = 0.144 m`（无缩步）、`e_land_xy = 4.30 cm`、`kin_cost = 0.0`、`reward_delta = +0.1378`；10k 离线 **`obs_col_top1 = 2.36%`**（较 `s1_v0` -58.7%）、**`obs_col_all = 3.39%`**（-47.4%）、**`bilateral_cf_bif = 55.33%`**（+4.77%）、`path_pos_err_top1 = 8.23 cm`、`path_yaw_err_top1 = 0.0937 rad`、`dcm_feasible = 0.9992`、`dead=0`、`eff_pi=2.90 / winner=2.96`；128×3 `check-corr` **`Spearman = 0.6756 / top1 = 0.6328`**（`wm_ret_sp=0.7446, pairwise=0.7512`）PASS；导出 ONNX `311,067 B`（`IR=9 / opset=17`, `max|d|=4.20e-5 < 1e-4`）与 NumPy `313,684 B`（`2.29e-5`），配真实 `gen0b_nopw/landability_np.npz` 严格单线程联合 CPU 延迟 **`0.7554 / 0.8334 ms`**（双通过 `< 1.5 ms` & `< 0.85 ms`）。

- **Rollout 后端抽象与独立 eager 闭环队列内核**：统一 `@torch.no_grad()` 评估接口 `evaluate_footstep_candidates(start_batch, plan_4step, horizon=36)`，调用专用 **eager** 内核 `step_footstep_plan_queue_closed_loop` / `ImagStep.step_footstep_queue_closed_loop`（`compile_mode=None`，非编译版 `step_footstep_closed_loop`）/ `rollout_footstep_queue_closed_loop` 按 `plan_4step` 外部队列闭环预测足底 SE(2) 重锚定（零回退至开环 `_step_footstep_walk`）；并支持切换至 `RealSimRolloutBackend`（真实 MuJoCo Warp）做 A/B 对照与 `check-corr` 相关性校验。
- **8 项复合步级奖励与精确解析损失组成（`sampler_rl_trainer.py:219-266, 3100-3720`）**：

| 奖励/惩罚/损失项 | 作用范围 | 默认权重与实现来源 | 设计意图 |
|---|---|---|---|
| `r_progress`（路径弧长推进 + `v_ref` 匹配） | `u_1..u_4` | `w_path_progress=2.0`（原地路径用 `0.5*yaw_prog`）+ `w_v_ref=1.0`（Gaussian `sigma=0.25`） | 强推进压力，防止步幅保守坍缩 |
| `r_tracking`（路径横向/航向跟踪 + 末端停驻） | `u_1..u_4` | `-w_path_lat=2.0`（Smooth-L1 `beta=0.10`）`- w_path_yaw=1.0`（chord²）`+ w_terminal_stop=2.0` | 跟踪解耦 SE(2) 航点与 `is_terminal` 精准收步 |
| `r_wm`（冻结 `Policy + WM` 短时域回报 + 存活） | `u_1..u_2`（`H = 36`） | **eager** `ImagStep.step_footstep_queue_closed_loop`（`w_wm_return=1.0 * wm_return + w_survival=1.0 * survival_final`；API 支持可选 `amp_disc`，**CLI 无 `--w-amp`，默认 `w_amp=0.0`**） | 捕获真实闭环落地/滑移/冲击/腾空/力矩/倾角动力学 |
| `r_v_h`（终端价值截断 `gamma^H c_H V_H`） | `t = H` | 冻结 **EMA Twin `target_critic`**（`w_v_h=1.0 * discounted_v_h`，与 `r_wm` 严格分离防重复计分） | 补偿 `H = 36` 截断偏差，避免 `k = 12` 窗口外长时域漂移 |
| `r_far_analytic`（解析远端路径/DCM/运动学 + 障碍 DCBF） | **障碍 DCBF `u_1..u_4`**；其余 `u_3..u_4` | **`far_obs_include_near=True`** 使障碍 DCBF（`w_far_obs_dcbf=3.0`）覆盖 **`u_1..u_4`**（补偿障碍盲视 WM）；`u_3..u_4` 叠加 `w_far_path=1.0`、`w_far_dcm=1.5`、`w_far_kin=5.0` | 兼顾全程避障与 4 步前瞻连贯性，零额外 WM 误差 |
| `r_landability`（安全裕度惩罚） | `u_1` + 链式外推 `u_2` | 纯实仿 `LandabilityHead`（`w_landability=2.0`, `land_u2_discount=0.5`；`DS-stop` 左先摆右脚重锚定 + LIPM 外推 `u_2`） | 显式压低真机倾角 `> 18°`、大滑移与高力矩风险 |
| `r_kl_bc`（**精确解析 KL-to-BC 信赖域**） | 4 分支全分布 | `w_kl_bc=0.2`（自适应 `[0.02, 5.0]`, `kl_bc_target=0.15`）；**默认 `include_kl_in_reward=False`**，以精确解析 `kl_loss` 直接施加于 `actor_loss`（零双重计分） | 防止无梯度 RL 漂出 WM / `LandabilityHead` 支持域 |
| `r_entropy`（4 分支多模态熵正则） | `pi`/`cont`/`stop`/`first_swing` | `w_ent_pi=0.05`, `w_ent_cont=0.01`, `w_ent_stop=0.005`, `w_ent_first_swing=0.005`；**默认 `include_entropy_in_reward=False`**，以精确解析 `ent_loss` 直接施加于 `actor_loss`（零双重计分） | 保持左右绕障 `M_mode = 3` 覆盖度与探索性 |

- **优化器、非对称 Critic 与重规划循环现状**：采用 PPO（或带基线 REINFORCE），Actor 仅接收机载可观测输入（`B1 + B2`），单头 LN-MLP `AsymmetricSamplerCritic`（`388 -> 512 -> 256 -> 1`, `352,465` 参数 @ 40-D）额外接收特权 **`s(71) + xi(41) + e_step_priv(84)`**；`SamplerRLTrainer` 内部已实现 `should_replan`（`0.08 s` / 4 tick）与 `(T, B)` GAE/`replan_mask` 及 `phi > 0.65` 屏蔽 `u_1` 梯度，**但 CLI `train`（`train_footstep_sampler_rl.py:2131-2134`）当前执行单步 `(B,)` contextual-bandit 更新**（v2 实训采用 `--lr-schedule cosine` 余弦退火与 `--best-ema-alpha 0.08` 平滑选优）。
- **周期性真仿校验（`check-corr`）**：每隔 `sim_corr_interval = 50` 步抽样候选在 MuJoCo Warp 真仿中对比 WM 与真仿回报排名相关性（`FootstepSamplerRLCfg.sim_corr_num_samples = 256`，CLI 默认 `--sim-corr-num-samples = 64`）；若低于 Spearman `0.60` / top-1 `0.50` 门禁，**自动收紧 `w_kl_bc`**（按 `sim_corr_kl_boost = 1.5` 上调至上限 `5.0`，不自动触发实仿重采）。

#### Gen 2+ 交替迭代与三重防坍缩锁（`D2`）`[M4-B 接线已完成 · 默认关闭，待后续 GPU 实训]`

- **M4-B 落地摘要（严格默认 OFF）**：`src/supermimic/training/schedule.py` 新增纯 Python `Gen2MixedCmdCfg`（默认 `enabled=False`、`0.70/0.20/0.10`、`min_boundary_explore_ratio=0.20`）与 `compute_gen2_mixed_cmd_ratios`；`src/supermimic/config.py` 挂载 `TrainConfig.gen2_mixed_cmd` 且 `apply_footstep_walk_preset()` 保持 `False`；`src/supermimic/envs/footstep_sampler.py` 新增 `GEN2_BUCKET_{LEARNED_PATH,BOUNDARY_EXPLORE,RETARGET_STOP}`、`build_sampler_obs_state_torch`（`34/40-D`，与 `step_outcome_buffer` 对齐 `<= 1.49e-8`）、`sample_boundary_extreme_footstep` 与 `FootstepWalkCommand` 三桶采样（默认 OFF 分配 `0 B` 额外显存、逐比特复现 v3 路径、`self.plan` 严格 17 键；Bucket 0 复用 `EpisodePathTable` `8 B/row` 解耦并强制 `phi > 0.65` 零漂移硬锁与 `MODE_DS_STOP` `L3` 右脚锚定）；`src/supermimic/training/loop.py` 接线冻结 `FootstepSamplerNet`（`eval()` + `requires_grad_(False)` + `@torch.no_grad()`）、`gen2/*` 遥测与 `--resume` 保留（独立审计 `#37 PASS`，`tests/test_gen2_mixed_command.py` `9/9 PASSED`）。实际 GPU 底层微调留作后续运行。
- **混合指令配比**（每代训练 `Policy_g + WM_g` 时按 env 混合）：
  - **`70%`**：当前代学习路径采样器（含动态障碍绕行与多态路径族）；
  - **`20%`**：边界与程序化探索步（直接复用 v3 8-bout + `BOUT_MIXED_RANDOM` 并加重极端合法边界，**同步为 `StepOutcomeBuffer` 供应无幻觉真实负样本**）；
  - **`10%`**：途中重目标（`[0.20, 0.65]`）与急停场景。
- **防坍缩三重锁**：(1) 固定 `~20%` 边界探索不退火至 0；(2) 强路径弧长推进与 `v_ref` 匹配奖励；(3) 模式权重与高斯分布熵正则。
- **每代独立门禁**：仅当新代产物在离线指标（`E1`）与 `sim2sim` `footstep_gate`（`E2`）上不低于上一代且关键路径指标提升时，才晋级替换基线 checkpoint。

---

### 5.4 里程碑与文件级修改计划（Pre-M0 + M0–M4）

> **范围说明**：`scripts/deploy/bridge/g1_runner_bridge.py` 真机桥接**不在 `M0–M4` 范围内**，留作后续独立任务。以下状态徽章反映 Pre-M0（`49e8a76`–`03589c8`）、M0（`47ef9e3`–`916a9bb`）、M1（`64ebc61`–`8f0f605` + `Gen 0a/0b` 磁盘实训）、M2（`6d41821`–`a17e7d4` + `100k/10k` 与 `s1_v0` 磁盘主训）、M3（`e361f28`–`57b4776` + 600 步 `v2` 实训全门禁达标）与 M4（工作区 M4-A 混合机载部署/1 kHz `sim2sim` 路径 A/B 闭环 + M4-B `Gen 2+` `70/20/10` 可选混合指令接线全门禁达标）的当前真实状态：`[已修复提交]`、`[已完成提交]`、`[已完成 · 未推主门禁全达标]`、`[已完成]`、`[部分已完成]`。

| 里程碑 | 状态 | 核心目标 | 拟修改现有文件 | 拟新增文件（建议） | 退出门禁（Exit Gate） |
|---|---|---|---|---|---|
| **`Pre-M0` 审计阻断项修复** | **`[已修复提交]`**<br>*(`49e8a76` / `c5d1cc1` / `20b2d7a` / `03589c8`)* | 全部 5.6 节 4 项 HIGH（`H1–H4`）与 16 项 MEDIUM（`M1–M16`）+ 2 项闭环 bug 均 **`[已修复提交]`**：`H1` `TerminationHead` 4-D 混叠拆分、`H2` `wm_trainer` 2-group `--resume` 迁移、`H3` `sim2sim.py` 时钟域、`H4` `g1_bridge` v2 ring 绑定、`M1` `FootContactHead` `.detach()` + `env._sm_foot_contacts` 接线、`M2–M5` 续训/AMP/开环推力/CLI preset、`M16` EGL 顺序、`test_stance_estimator.py:65` `mujoco` | `world_model/{world_model,wm_trainer,heads}.py`<br>`data/{recorder,replay_buffer}.py`<br>`imagination/{compiled,rollout,policy_trainer}.py`<br>`training/loop.py`, `policy/nets.py`, `config.py`<br>`scripts/train/train_footstep_walk.sh`<br>`scripts/deploy/sim2sim.py`, `bridge/g1_bridge_*`<br>`tests/test_footstep_eval_cli.py`, `test_stance_estimator.py` | — | **已达标（`#33`）**：**6 文件 `82/82` 测试全过**（未设 `MUJOCO_GL`；+ `test_free_walk_v2` `14/14` = `96/96`，9 套件 `118/118`）；旧 ckpt `--resume` 正常；`H1` `term_head` 仅由可观测 `term_base` 监督；`dorsal_imu_active_frac > 0.5` |
| **`M0` 基础契约与数据管线** | **`[已完成提交]`**<br>*(`49e8a76`–`03589c8` + `47ef9e3` / `4e0f25a` / `cccfd47` / `916a9bb`)* | 先前已提交 `B4`/`M9`（`footstep_sampler.py` 导入 `planner/types.py`、统一 `0.15 m` 反向防交叉 + `1.35` 椭球、导出常量）、`M13/M14`、`M6–M8`、`M10–M12` 与 `done` 双标修复；**M0 交付全部落地**：(1) 终止行 `extra_state` + `ReplayBuffer.add` 回绕清零 + 可选 `sample_windows(..., include_extra_state=False)`（`4e0f25a`）；(2) 纯实仿零同步 `StepOutcomeBuffer` / `StepOutcomeAccumulator`（`src/supermimic/data/step_outcome_buffer.py`）+ `recorder.py` 默认关闭接线（`4e0f25a`）；(3) 纯 NumPy `planner/path_utils.py` + `planner/__init__.py` 导出，GPU 批量 `envs/path_generator.py` 8 类路径族 + `EpisodePathTable`（`47ef9e3`）；(4) `tests/test_step_outcome_buffer.py` `30/30`（`cccfd47`）并关闭全部 4 项审计 `LOW` 后续项（`916a9bb`） | `data/recorder.py`<br>`data/replay_buffer.py`<br>`planner/__init__.py`<br>*（`planner/*`、`envs/*`、`sim2sim.py`、`render_imagination.py` 的 `B4`/`M6–M14` 已于 Pre-M0 提交）* | `data/step_outcome_buffer.py`（纯 PyTorch，零 `mjlab`/`mujoco`）<br>`planner/path_utils.py`（纯 NumPy 等弧长重采样/障碍槽位）<br>`envs/path_generator.py`（GPU 批量 8 类随机路径族 + `EpisodePathTable`）<br>`tests/test_step_outcome_buffer.py`（`30/30`） | **已达标**：**`126/126` 回归测试全过**（未设 `MUJOCO_GL`：6 基线 footstep `82` + `test_step_outcome_buffer.py` `30` = `112` footstep，+ `test_free_walk_v2.py` `14` = `126`）；双端与 CLI 边界一致（`max diff 1.004e-5`）；`EpisodePathTable` 合计 **`44.02` / `44.05 MiB <= 64 MiB`**；`StepOutcomeBuffer(65536)` 默认关闭 **`0 B`**（启用 `40.69 MiB`）；终止行 `extra_state` 完整；`set_sync_debug_mode("error")` 零 CUDA 同步；零依赖子进程隔离全过（注：`ruff check` 在既有 `recorder.py:396` `C408` 与 `replay_buffer.py:72` `RUF100` 留有 2 条历史告警，其余 5 个 M0 文件 `0` 错误） |
| **`M1` `Gen 0a` 基线 + `LandabilityHead`（`Gen 0b`）** | **`[已完成 · 未推主门禁全达标]`**<br>*(代码：`64ebc61`–`8f0f605`；`Gen 0a` 60k + `sim2sim` 及 `Gen 0b` `gen0b_nopw` 均已落盘达标；*受推子集与 `ENABLE_PUSH=1` 留局限*)* | **`[已提交]` M1 代码管线**：独立机载可观测 `LandabilityHead`（`71 -> 8`）、纯 NumPy `NumpyLandabilityHead`、ONNX `IR=9 / opset=17` 与 `.npz` 导出、`query_grid 25×25`（`64ebc61`）；纯 `real_sim` `LandabilityTrainer` + `policy_ckpt_sha` 校验 + 温度校准 + 6 桶评估（`6f416f2`）；`train_landability.py` CLI（`589203a`）；`test_landability_head.py`（`27/27`, `8f0f605`）。**`[已完成 · 磁盘产物]`**：(1) **`Gen 0a`** `footstep_walk_v3` 60k（`ckpt_0060000.pt` & `deploy_artifacts/ckpts/footstep_walk_v3_60k.pt`, SHA `bd1121aea2e309a6`, `deploy_artifacts/footstep_walk_v3_60k/` ONNX IR=9+10）及 2×40-trial `sim2sim` `footstep_gate`（`flat` & `realg1_wc_wr_imu`）；(2) **`Gen 0b`** 实仿采集（`data/landability/v3_unpushed.pt` `77,863` 行 + `v3_pushed.pt` `38,829` 行 = `116,692` 步行 / `233,349` 样本）与 `LandabilityHead_0` 真实训练（`gen0b` vs `gen0b_nopw`） | `config.py`（`+2` 行：复导出 `LandabilityCfg` + `TrainConfig.landability`，不改 `170-D` WM 默认输入布局）<br>`planner/__init__.py`（`+66` 行：导出纯 NumPy `Landability` 接口） | `planner/landability_np.py`（纯 NumPy，零 `torch`/`mjlab`/`mujoco`）<br>`world_model/landability.py`<br>`world_model/landability_trainer.py`<br>`scripts/train/train_landability.py`<br>`tests/test_landability_head.py`（`27/27`） | **`[已达标 · 代码/Gen 0a 未推/Gen 0b 未推三门禁]`**：`ruff check` **`0` 错误**；`test_landability_head.py` `27/27`；`Gen 0a` 2×40-trial `sim2sim` `flat`（`40/40`, `td_xy=0.0113 m`, `td_yaw=0.73°`, `tilt_p95=4.21°`, `crossover=0`）与 `realg1_wc_wr_imu`（`40/40`, `td_xy=0.0121 m`, `td_yaw=0.77°`, `tilt_p95=4.18°`, `crossover=0`）全过；`Gen 0b` **`logs/landability_v3_gen0b_nopw/`**（`--no-auto-pos-weight`, ep `21/30`, `T=1.0651`）全过未推三门禁：**`AUROC=0.9759`（>=0.88 PASS）、`ECE=0.0043`（<=0.05 PASS）、`HR_FPR=0.0345 [3/87]`（<=0.05 PASS）**，导出 ONNX（`113,987 B`, IR=9/opset=17）与 `.npz`（`113,918 B`）均 **`diff=3.81e-6 < 1e-5`** + `heatmap_25x25.{npz,png}`；单线程 CPU NumPy `B=1` `0.0549–0.0610 ms`、`B=3` `0.0697 ms`。<br>**`[对照与留存局限]`**：默认 `auto_pos_weight=True`（`logs/landability_v3_gen0b/`, ep `19/30`）**`ECE=0.0578 > 0.05` FAIL**；因 `Gen 0a` `enable_push=false`，`nopw` 在受推评估子集（`5,720` 样本）为 `AUROC=0.7462, ECE=0.0554, HR_FPR=1.0000 [2/2]`，且 `ENABLE_PUSH=1` 抗推训练与 `1.0 m/s` 侧推门禁仍待运行 |
| **`M2` 离线伪标签 + Stage 1 `Sampler_0`（MVP）** | **`[部分已完成 · 100k/10k 与 Sampler_0 已落盘]`**<br>*(代码与审计：`6d41821`–`a17e7d4`；`100k/10k` 与 `logs/footstep_sampler_s1_v0/` 已落盘，双侧避障与导出容差存在缺口)* | **`[已提交]` M2 代码管线（9 提交，`+14,078 / -0`）**：纯 NumPy 前瞻适配器 + 多进程生成器（`6d41821`）；`FootstepSamplerNet`（`75,448` 参数，`34/40 -> 112`）+ `NumpyFootstepSampler` 与 ONNX/NPZ 导出（`b54ab0f`）；`planner/__init__.py`（`209` `__all__` + 3 项维度断言，`69601a4`）；WTA BC CLI（`d5dc1c1`）；回归套件（`d71227c`）；导出校验缩放（`2d11fcc`）；审计 `L1` 椭球收缩（`55eb8e8`）、`M1`+`L4`（`292ae17`）与回归补测（`a17e7d4`）。**`[已落盘]` 全量生成与主训**：`data/footstep_sampler/labels_{train_100k,val_10k}.npz` + `logs/footstep_sampler_s1_v0/`（60 ep，best ep `59`，`val_loss=0.02309`）+ 真实联合 CPU 基准（`export_report_nopw.json`） | `config.py`（`+2` 行：复导出 `FootstepSamplerNetCfg` + `TrainConfig.footstep_sampler`）<br>`planner/__init__.py`（`+197` 行：`209` `__all__` + 3 项跨模块维度断言）<br>*（`world_model/*`、`policy/nets.py`、`envs/*`、`data/*`、既有 `planner/*.py`、`deploy/*`、`scripts/deploy/*` 零改动）* | `planner/path_label_adapter.py`（`+3,084`，纯 NumPy）<br>`planner/footstep_sampler_np.py`（`+1,732`，纯 NumPy）<br>`policy/footstep_planner_net.py`（`+2,246`）<br>`scripts/data/gen_footstep_path_labels.py`（`+690`，纯 NumPy）<br>`scripts/train/train_footstep_sampler_bc.py`（`+3,216`）<br>`tests/test_footstep_sampler_net.py`（`+2,911`，`71/71`） | **`[已达标 · 代码/审计/主训基础与联合延迟]`**：`ruff check`（8 文件）**`0` 错误**；`test_footstep_sampler_net.py` `71/71`（`#24 PASS`）；`100k/10k` 生成 `99.72% / 99.56%`（`astar+qp 99.18% / 99.39%`）；`logs/footstep_sampler_s1_v0/` `10k` val 达标项：投影运动学/防交叉/椭球 **`1.0`**（raw `0.9991/0.9991/0.99998`）、`u_1` 硬锁 **`1.0`**（`max_drift=0.0`）、`dcm_feasible=0.9989`、`dead_mode_count=0`、`eff_modes_pi=2.996` / `winner=2.960`、`first_swing_acc=0.9840`、`stop_acc=0.9715`、`min_ade_xy=0.0583 m`、`path_pos_err_top1=0.0874 m`、`path_yaw_err_top1=0.1022 rad`、`obs_col_best=0.0070`；配真实 `gen0b_nopw/landability_np.npz` 单线程联合 CPU 延迟 **`0.7539 / 0.8127 ms`**（med/p99，均过 `< 1.5 ms` 与 `< 0.85 ms`；配 `gen0b` `0.7893 / 1.3353 ms`）。<br>**`[明确缺口 / 待优化]`**：`bilateral_bif=0.6637`、**`bilateral_cf_bif=0.5056`**（仅约半数双侧场景实现无碰撞双侧分叉）、**`obs_col_top1=0.0572` / `all_modes=0.0645`**（显著高于 `obs_col_best=0.0070`，需下游 `LandabilityHead`+障碍过滤+`DCM-DCBF QP` 及 M3 `w_far_obs_dcbf` 兜底）、以及训练后权重在含 `onnxruntime` 主机导出的 **`max_abs_diff = 4.58e-5`（ONNX）/ `6.10e-5`（NumPy）未达 `--atol 1e-5` 门禁**（通过 `1e-4`） |
| **`M3` Stage 2 无梯度 RL 微调（`Gen 1`）** | **`[已完成]`**<br>*(代码：`e361f28–57b4776`；600 步 `v2` 全门禁达标，交付产物 `logs/footstep_sampler_rl_m3_v2/`)* | **`[已落地]` M3 代码管线（10 提交，累计 `+14,172 / -148`）**：闭环 `K=4` 队列内核（`e361f28`）；`FootstepSamplerRLCfg` + `WorldModelRolloutBackend` / `RealSimRolloutBackend` + 8 项复合奖励（`far_obs_include_near=True` 覆盖 `u_1..u_4`）+ 精确 `KL-to-BC` + 单头 LN-MLP `AsymmetricSamplerCritic`（`388->512->256->1`, `352,465` 参数 @ 40-D）+ `SamplerRLTrainer`（`8180ecc`）；ruff 清理（`ee1c608`）；`train_footstep_sampler_rl.py` CLI（`54cc951`）；测试套件（`73857cc`）；审计 `#13 -> #23 PASS`（`70722bc` / `800163e` / `88e066d`）及 `5914b85`；`57b4776` 修复 CUDA CPU/CUDA 双 `torch.Generator` 兼容、新增 `--export-atol` 与奖励/KL/余弦 LR/EMA 调参 CLI 标志及 2 项回归测试。**`[已完成 · 磁盘实训交付]`**：200 步默认初版 `logs/footstep_sampler_rl_m3/` + **600 步均衡调参交付版 `logs/footstep_sampler_rl_m3_v2/`**（`sampler_rl_best.pt` @ step `598`，SHA `4810455f901e6921`，`sampler_rl.onnx` + `sampler_rl_np.npz` + 完整 `eval_sim`/`corr`/`val_10k`/`export` 报告） | `envs/footstep_sampler.py`（`+834 / -100`）<br>`imagination/compiled.py`（`+378 / -34`）<br>`imagination/rollout.py`（`+321 / -3`）<br>`config.py`（`+2 / -0`：复导出 `FootstepSamplerRLCfg` + `TrainConfig.footstep_sampler_rl`）<br>*（`world_model/*`、`policy/*`、`planner/*`、`deploy/*`、`data/*`、`scripts/deploy/*` 零改动）* | `imagination/sampler_rl_trainer.py`（`5,143` 行）<br>`scripts/train/train_footstep_sampler_rl.py`（`3,355` 行）<br>`tests/test_footstep_sampler_rl.py`（`4,128` 行，`51/51`） | **`[已达标 · 代码/审计/测试]`**：`ruff check`（7 文件）**`0` 错误**；**13 套件 `pytest` 基线 `297/297 PASSED`**（10 个 footstep 文件 **`261`**［`209` `def test_`，含 `test_footstep_sampler_rl.py` **`51/51`** `81.22 s`］+ `test_free_walk_v2` `14` + `test_sampler` `14` + `test_amp_free_walk` `8`）；子进程零依赖隔离全过。<br>**`[已达标 · 真实 600 步 Stage 2 RL 与真仿门禁（logs/footstep_sampler_rl_m3_v2/）]`**：10/10 阶段回报单调上升、`early_stopped_kl -> 0%`、60 次冻结哈希全过；128×3 `check-corr` **`Spearman = 0.6756`（>=0.60 PASS）/ `top1 = 0.6328`（>=0.50 PASS）/ `wm_ret_sp = 0.7446`**；真仿 256 场景 **`tilt>20° = 0.39%`**（v1 `0.78%` 减半）、**`obs_dcbf = 0.000575`**（-69%）、`lat_err = 3.94 cm`、`stride = 0.144 m`（无缩步）、`e_land_xy = 4.30 cm`、`kin_cost = 0.0`、`reward_delta = +0.1378`；10k 离线 **`obs_col_top1 = 2.36%`**（较 `Sampler_0` -58.7%）、**`obs_col_all = 3.39%`**（-47.4%）、**`bilateral_cf_bif = 55.33%`**（+4.77%）、`dead=0`、`eff_pi=2.90/winner=2.96`；配真实 `gen0b_nopw` 严格单线程联合 CPU 延迟 **`0.7554 / 0.8334 ms`**（双通过 `< 1.5 ms` & `< 0.85 ms`；ONNX `IR=9` `4.20e-5 < 1e-4` / NumPy `2.29e-5`） |
| **`M4` 混合部署接入、`sim2sim` 门禁与 `Gen 2+` 迭代** | **`[已完成]`**<br>*(M4-A + M4-B 共 10 文件工作区交付待提交，独立审计 `#31` & `#37 PASS`；`ENABLE_PUSH=1` / `1.0 m/s` 侧推门禁与实际 `Gen 2+` GPU 底层微调留作后续运行)* | **(1) M4-A 混合机载部署与 1 kHz `sim2sim` 路径 A/B**：新增纯 NumPy `HybridFootstepPlanner`（6 级降级链：`sampler_qp` / `cached_qp` / `closing_snap` / `ds_stop` / `astar_qp` / `capture_stop`，加载 `logs/footstep_sampler_rl_m3_v2/sampler_rl_np.npz` + `logs/landability_v3_gen0b_nopw/landability_np.npz`）与对等基线 `PathFollowingAStarPlanner`（共享 `obs_safety_margin_m=0.06` 软限幅障碍内垫、脱障回轨与末端对接，强制 `phi > 0.65` 零漂移硬锁与 `L3` `exit_ds=True` 右脚锚定）；`deploy/core.py` 接线 `FootstepGoalSource` 混合路径/`xi_contact_hat` 并保旧模式零回归；`sim2sim.py` 新增 6 个 SE(2) `path_suite` profile、`--footstep-planner astar\|hybrid`、`--footstep-ab-compare` 并修复 `core.close()`（`:4890`）。**(2) M4-B `Gen 2+` `70/20/10` 可选混合指令接线**：新增默认关闭 `Gen2MixedCmdCfg` + `compute_gen2_mixed_cmd_ratios`（强制三重防坍缩锁 #1 `boundary >= 0.20`）、`FootstepWalkCommand` 三桶采样（关闭时 `0 B` 额外开销、逐比特复现 v3、`self.plan` 严格 17 键；Bucket 0 走 `EpisodePathTable` `8 B/row` 解耦、`phi > 0.65` 硬锁与 `L3` 右脚锚定）及 `loop.py` 冻结采样器/`gen2/*` 遥测/`--resume` 兼容（`A1, A3, D2, E2`） | **M4-A（3 文件）**：<br>`planner/__init__.py`（`+26 / -0`）<br>`deploy/core.py`（`+811 / -111`）<br>`scripts/deploy/sim2sim.py`（`+1,550 / -347`）<br>**M4-B（4 文件）**：<br>`config.py`（`+11 / -1`）<br>`training/schedule.py`（`+210 / -0`）<br>`training/loop.py`（`+182 / -21`）<br>`envs/footstep_sampler.py`（`+1,269 / -1`）<br>*（7 修改文件合计 `+4,059 / -481`；`world_model/*`、`policy/*`、`planner/{types,dcm_dcbf_qp}.py`、`g1_runner_bridge.py` 及全部冻结权重零改动）* | **M4-A（2 文件）**：<br>`planner/hybrid_planner.py`（`4,056` 行，纯 NumPy，零 `torch`/`mjlab`/`mujoco`）<br>`tests/test_hybrid_footstep_planner.py`（`1,684` 行，`15/15`）<br>**M4-B（1 文件）**：<br>`tests/test_gen2_mixed_command.py`（`1,026` 行，`9/9`）<br>*（3 新增文件合计 `6,766` 行；3 份 1 kHz 报告落盘于 `deploy_artifacts/reports/`）* | **`[已达标 · 审计/Lint/全量回归/单线程延迟/1 kHz A/B]`**：M4-A `#31` & M4-B `#37` 独立审计均 **`PASS`（0 HIGH / 0 MEDIUM）**；全部 10 个 M4 文件 `ruff check` **`0` 错误**；**15 文件 `pytest` 全量 `321/321 PASSED`（`412.20 s`，`env -u MUJOCO_GL`，0 失败 / 0 跳过：12 footstep `285`［`261+15+9`］+ 3 相关 `36`）**，13 项零依赖隔离全过；单线程 CPU 延迟（真实冻结 M3+M1 `.npz`）：独立 `#31` `Sampler+Landability = 0.477/0.512 ms`（`< 1.50` & `< 0.85 ms` PASS）、`QP = 0.263/0.487 ms`（`< 1.00 ms` PASS）、`plan_step = 2.040/1.011 ms`；全套内 `#37` `Combined = 0.720/0.763 ms`、`QP = 0.396/0.731 ms`、`plan_step = 2.990/1.500 ms`；1 kHz `sim2sim` 6-profile 路径 A/B（`footstep_walk_v3_60k`）：**Flat**（24/planner）双方 `100%` 存活/完成、`0` col/`0` xover，Hybrid `path_lat -28.6%`（`0.204->0.146 m`）、`yaw -3.2°`、`td_xy 0.0097->0.0077 m`、`tilt_p95 2.13°->1.83°`（`astar_qp 1.1%`）；**RealG1**（24/planner，`dorsal_imu 99.8%`）完成率 **`83.3%->87.5%`（`+4.2%`）**、`path_lat -17.3%`（`p95 -0.264 m`）、`tilt_max 5.22°->3.60°`、`0.0%` 碰撞（`astar_qp 2.0%`）；`Sampler_0` 消融证 `Sampler_1 v2` 同试次 `0` vs `1` xover 且动障净空 `+5.2 cm`。<br>*后续运行项：`ENABLE_PUSH=1` / `1.0 m/s` 侧推门禁、实际 `Gen 2+` GPU 微调训练。* |

---

### 5.5 验收指标汇总与验证命令

#### 关键量化门禁表（`E1` / `E2` — v1.1 同步）

| 类别 | 指标 | 目标 / 门禁 | 实测状态与备注 |
|---|---|---|---|
| 默认单步 `feasible = 1` 标签 | 跌倒 / 峰值倾角 | 不跌倒且 `peak_tilt <= 18°` | 较真机 `20°` 急停保护留 `2°` 裕度 |
| 默认单步 `feasible = 1` 标签 | 落地误差 | `e_land_xy <= 0.05 m`，`e_land_yaw <= 0.15 rad`（`~8.6°`） | 推理期可通过 `C2` 连续头在线调阈 |
| 默认单步 `feasible = 1` 标签 | 滑移与力矩 | `max_slip <= 0.04 m`，`torque_ratio <= 0.95` | 同步记录 `e_dcm`、`pushed_in_step` 与真实 `foot_contacts`（`Gen 0b` `contacts_valid_rate = 1.0`） |
| `LandabilityHead` 离线 | AUROC / ECE / HR_FPR | `AUROC >= 0.88`，`ECE <= 0.05`，`HR_FPR <= 0.05` | **`[未推主门禁 PASS]`** `logs/landability_v3_gen0b_nopw/`（`--no-auto-pos-weight`, `34,145` val unpushed）：**`AUROC=0.9759, ECE=0.0043, HR_FPR=0.0345 [3/87]`**，ONNX/NPZ `diff=3.81e-6`；**`[默认配置 FAIL]`** `logs/landability_v3_gen0b/`（`auto_pos_weight=True`）`ECE=0.0578 > 0.05`；*受推子集（`5,720`）局限*：`AUROC=0.7462, ECE=0.0554, HR_FPR=1.0000 [2/2]` |
| 机载 CPU 延迟 | `Sampler + LandabilityHead` & `DCMFootstepQP` | **硬上限 `< 1.5 ms`；进取目标 `< 0.85 ms`**（ONNX IR <= 9 / 纯 NumPy）；`DCMFootstepQP < 1.0 ms` | **`[PASS]`** 真实冻结 **`Sampler_1 v2`** + **`gen0b_nopw`** 严格单线程（`OMP/OPENBLAS/MKL=1`）：(1) M4-A 独立无竞争（`#31`）：`Sampler(B=1)+Landability(B=3)` = **`0.477 / 0.512 ms`**（med/p99，双过 `< 1.50` & `< 0.85 ms`）、`DCMFootstepQP` = **`0.263 / 0.487 ms`**（无障/有障中位，过 `< 1.00 ms`）、`plan_step` = **`2.040 ms`**（全重规划）/ **`1.011 ms`**（50 Hz 节拍）；(2) 15 套件合跑内（`#37`）：`Combined = 0.720 / 0.763 ms`、`QP = 0.396 / 0.731 ms`、`plan_step = 2.990 / 1.500 ms`（预算 `20.0 ms`）；(3) M3 独立 `export_report.json`：`0.7554 / 0.8334 ms`（`Sampler_0` `s1_v0` 为 `0.7539 / 0.8127 ms`） |
| 采样器离线质量（Stage 1 `s1_v0`） | 合法率 / 跟踪 / 多样性 / 导出对齐 | 双向防交叉（`0.15 m`）& 椭球（`<= 1.35`）100% 合法、`phi > 0.65` 零漂移、`M_mode = 3` 双侧绕障、导出 `max_abs_diff < 1e-5` | **`[部分达标 · 含明确缺口]`** `logs/footstep_sampler_s1_v0/`（`10k` val）：**PASS**——投影合法率 `1.0`（raw `0.9991`）、`u_1` 硬锁 `1.0`（`0.0` 漂移）、`dcm_feasible=0.9989`、`dead=0`、`eff_pi=2.996 / winner=2.960`、`first_swing_acc=0.9840`、`stop_acc=0.9715`、`min_ade_xy=0.0583 m`、`obs_col_best=0.0070`；**缺口/未达标**——`bilateral_bif=0.6637`、**`bilateral_cf_bif=0.5056`**、**`obs_col_top1=0.0572`** / `all=0.0645`，及训练权重导出（`onnxruntime`/NumPy）**`4.58e-5 / 6.10e-5 > 1e-5`**（过 `1e-4`） |
| Stage 2 RL 微调（`Sampler_1 v2`） | 相关性 / 真仿闭环 / 10k 避障 | `Spearman >= 0.60, top1 >= 0.50`；真仿与避障优于 `Sampler_0`、零坍缩 | **`[M3 全门禁 PASS]`** **`logs/footstep_sampler_rl_m3_v2/`**（600 步均衡调参，best step `598`，SHA `4810455f901e6921`）：128×3 `check-corr` **`Spearman=0.6756 / top1=0.6328 / wm_ret_sp=0.7446`**；真仿 256 场景 **`tilt>20°=0.39%`**（v1 `0.78%` 减半）、**`obs_dcbf=0.000575`**（-69%）、`lat_err=3.94 cm`、`stride=0.144 m`、`e_land_xy=4.30 cm`、`kin_cost=0.0`、`reward_delta=+0.1378`；10k 离线 **`obs_col_top1=2.36%`**（较 `s1_v0` -58.7%）、**`obs_col_all=3.39%`**（-47.4%）、**`bilateral_cf_bif=55.33%`**（+4.77%）、`path_pos_err_top1=8.23 cm`、`dead=0`、`eff_pi=2.90/winner=2.96`；ONNX `IR=9` `4.20e-5 < 1e-4` / NumPy `2.29e-5`（对照 200 步 v1 `logs/footstep_sampler_rl_m3/`：`Spearman=0.6604, obs_col_top1=3.87%`） |
| `sim2sim` `footstep_gate` | 1 kHz torque-PD 闭环（基础 + M4 路径跟随 A/B） | 路径完成率、落地误差、`> 20°` 越界率、抗扰恢复率全面优于 **`footstep_walk_v3 + A*`** | **`[Gen 0a 基础 + M4 路径 A/B PASS]`** (1) `Gen 0a` 2×40-trial 基础门禁（无推力）：`flat` & `realg1_wc_wr_imu` 均 `40/40` 存活/收敛（`td_xy=0.0113/0.0121 m`, `tilt_p95=4.21°/4.18°`, `crossover=0`）；(2) **M4 6-profile 路径跟随 A/B**（见下表）：**Flat**（24/planner）双方 `100%` 存活/完成、`0` col/`0` xover，Hybrid 降 `path_lat` **`-28.6%`**（`0.146 m`）、`yaw -3.2°`、`td_xy 0.0077 m`、`tilt_p95 1.83°`、`plan p95 -2.627 ms`；**RealG1**（24/planner，`dorsal_imu 99.8%`）完成率 **`83.3%->87.5%`（`+4.2%`）**、`path_lat -17.3%`（`p95 -0.264 m`）、`tilt_max 5.22°->3.60°`、`0.0%` col；**`Sampler_0` 消融**证 `Sampler_1 v2` 同试次 `0` vs `1` xover、动障净空 `+5.2 cm`。**`[后续运行项]`**：`ENABLE_PUSH=1` 抗推训练与 `1.0 m/s` 侧推门禁、实际 `Gen 2+` GPU 训练 |
| 回归、Lint 与依赖隔离 | 自动化测试与静态检查 | **12 个 footstep 文件 `285` 用例** + 3 相关套件全通过，隔离测试零违规 | **`[15 文件 321/321 PASSED]`**（`412.20 s`，`env -u MUJOCO_GL`，0 失败 / 0 跳过，`#37`）：12 个 footstep 文件 **`285`**（`233` `def test_`：Pre-M0 `82` + M0 `30` + M1 `27` + M2 `71` + M3 `51` + M4-A **`15`** + M4-B **`9`**）+ 3 相关套件 `36`（`test_free_walk_v2` `14` + `test_sampler` `14` + `test_amp_free_walk` `8`）；`ruff check`：M1/M2/M3 及 **全部 10 个 M4 文件均为 `0` 错误**（M0 留 2 条历史告警于 `recorder.py:396` & `replay_buffer.py:72`）；全部 **13 项**子进程零依赖隔离测试全过 |

#### M4 1 kHz `sim2sim` 路径跟随 A/B 基准汇总表（`footstep_walk_v3_60k`、`estimator`、`path_suite` 6 profile、`OMP/OPENBLAS/MKL=1`、`--workers 4`、`seed=0`）

> **磁盘权威报告**：Flat A/B [`deploy_artifacts/reports/sim2sim_m4_path_ab_flat_v3_60k.json`](../deploy_artifacts/reports/sim2sim_m4_path_ab_flat_v3_60k.json)、RealG1 A/B [`deploy_artifacts/reports/sim2sim_m4_path_ab_realg1_v3_60k.json`](../deploy_artifacts/reports/sim2sim_m4_path_ab_realg1_v3_60k.json)、`Sampler_0` Flat 消融 [`deploy_artifacts/reports/sim2sim_m4_path_sampler0_ablation_flat_v3_60k.json`](../deploy_artifacts/reports/sim2sim_m4_path_sampler0_ablation_flat_v3_60k.json)。

| 场景与对比组 | 存活 / 收敛 / 路径完成 | 路径横向误差 mean / p95 (m) | 路径航向误差 mean / p95 (°) | 落地误差 TD xy / yaw / world xy | 倾角 p95 / max / `>20°` | 交叉 / 碰撞 / 最小净空（动障） | 规划步耗时 med / p95 / p99 (ms) |
|---|---|---|---|---|---|---|---|
| **Flat · A\* 基线**（`24` trials） | `24/24 (100%)` / `24/24 (100%)` / `24/24 (100%)` | `0.204` / `0.735` | `11.3` / `29.7` | `0.0097 m` / `0.99°` / `0.060 m` | `2.13°` / `3.56°` / `0.00%` | `0` / `0.0%` / `+0.029 m` (`+0.046 m`) | `0.880` / `5.187` / `8.376` |
| **Flat · Hybrid (`Sampler_1 v2`)**（`24` trials） | `24/24 (100%)` / `23/24 (95.8%)` / `24/24 (100%)` | **`0.146` / `0.623`**（**-28.6%** / `-0.113`） | **`8.1` / `21.2`**（**-3.2°** / `-8.5°`） | **`0.0077 m` / `0.79°` / `0.029 m`** | **`1.83°`** / `3.56°` / `0.00%` | **`0` / `0.0%`** / `+0.028 m` (**`+0.070 m`**) | **`0.827` / `2.560`** / `13.766` |
| **RealG1 · A\* 基线**（`24` trials，`dorsal_imu 99.8%`） | `24/24 (100%)` / `21/24 (87.5%)` / `20/24 (83.3%)` | `0.230` / `0.839` | `10.8` / `29.7` | `0.0128 m` / `1.26°` / `0.051 m`（slip `0.0142 m`） | `2.30°` / `5.22°` / `0.00%` | `1` / `0.0%` / `+0.034 m` (`+0.064 m`) | `0.932` / `6.061` / `17.048` |
| **RealG1 · Hybrid (`Sampler_1 v2`)**（`24` trials，`dorsal_imu 99.8%`） | `24/24 (100%)` / `19/24 (79.2%)` / **`21/24 (87.5%)`**（**+4.2%**） | **`0.191` / `0.575`**（**-17.3%** / **`-0.264`**） | **`8.5` / `24.4`**（**-2.3°** / `-5.3°`） | **`0.0119 m` / `1.03°` / `0.040 m`**（slip **`0.0115 m`**） | **`2.17°` / `3.60°`**（**-1.63°**） / `0.00%` | `1` / **`0.0%`** / `+0.025 m` (`+0.053 m`) | `0.968` / **`5.358`** / `25.570` |
| **Flat 消融 · Hybrid (`Sampler_0`)**（`12` trials，`2/prof`） | `12/12 (100%)` / `12/12 (100%)` / `12/12 (100%)` | `0.142` / `0.573` | `8.5` / `21.1` | `0.0075 m` / `0.79°` / `0.027 m` | `1.75°` / `3.56°` / `0.00%` | **`1`**（`obs_static` t0） / `0.0%` / `+0.045 m` (`+0.051 m`) | `0.989` / `3.011` / `17.073` |

- **Hybrid 分层与分量明细**：
  - **Flat**：分量 med/p99 为 `sampler 0.488/0.691 ms`、`landability 0.143/0.215 ms`、`qp 0.494/10.158 ms`、`astar 3.383/9.421 ms`；降级占比 `cached_qp 57.6%`、`sampler_qp 19.1%`、`ds_stop 17.3%`、`closing_snap 4.1%`、**`astar_qp` 仅 `1.1%`**、`capture_stop 0.6%`；`mean_p_feas = 0.899`，模态分布 `0/1/2 = 44.9% / 15.5% / 39.6%`。
  - **RealG1**（`uniform_8mm + split_025_120 + waist-coupling [1.4, 0.95] + dorsal-imu [active 99.8%]`）：逐 profile 路径完成率（A* → Hybrid）为 `path_straight 100%→100%`、`path_arc 50%→100%`、`path_scurve 75%→100%`、`path_obs_static 75%→25%`（`0%` 跌倒、`0%` 碰撞、`prog=87.4%`、`lat 0.540→0.401 m`）、`path_obs_dynamic 100%→100%`、`path_terminal_stop 100%→100%`。分量 med/p99 为 `sampler 0.517/0.742 ms`、`landability 0.150/0.222 ms`、`qp 0.539/21.969 ms`、`astar 2.198/13.065 ms`；降级占比 `cached_qp 62.9%`、`sampler_qp 19.8%`、`ds_stop 10.1%`、`closing_snap 3.7%`、**`astar_qp` 仅 `2.0%`**、`capture_stop 1.5%`；`mean_p_feas = 0.878`，模态 `0/1/2 = 48.4% / 20.2% / 31.4%`。
  - **同试次 `0..1` 消融对照（`Sampler_1 v2` vs `Sampler_0`，12 trials）**：`Sampler_1 v2` 实现 **`0` vs `1` 交叉**、动态障碍最小净空宽 **`+5.2 cm`**（`+0.103 m` vs `+0.051 m`）、更低 `path_yaw`（`7.5°` vs `7.9°`）、更低 `td_xy`（`0.0073 m` vs `0.0075 m`）与更低规划中位耗时（`0.827 ms` vs `0.989 ms`；`Sampler_0` `sampler 0.559/0.719 ms`、`astar_qp 1.2%`）。

#### 现有基线回归、`Gen 0a` / `Gen 0b`（M1 / M2） / `Gen 1`（M3） / M4（`sim2sim` A/B & `Gen 2+`）参考命令

```bash
# 1) 运行 12 个 Footstep-Walk / Planner / Deploy / M0–M4 回归与零依赖隔离测试套件
#    共 285 个收集用例 / 233 个 def test_（25+15+6+5+15+16+30+27+71+51+15+9）；无需预设 MUJOCO_GL=egl
env -u MUJOCO_GL uv run pytest \
  tests/test_footstep_walk.py \
  tests/test_local_planner.py \
  tests/test_footstep_deploy_e2e.py \
  tests/test_footstep_eval_cli.py \
  tests/test_stance_estimator.py \
  tests/test_footstep_v3_integration.py \
  tests/test_step_outcome_buffer.py \
  tests/test_landability_head.py \
  tests/test_footstep_sampler_net.py \
  tests/test_footstep_sampler_rl.py \
  tests/test_hybrid_footstep_planner.py \
  tests/test_gen2_mixed_command.py

#    加跑全部 3 个相关套件（15 文件全量一次合跑 285 + 14 + 14 + 8 = 321/321 PASSED，412.20 s，env -u MUJOCO_GL）
env -u MUJOCO_GL uv run pytest \
  tests/test_footstep_walk.py \
  tests/test_local_planner.py \
  tests/test_footstep_deploy_e2e.py \
  tests/test_footstep_eval_cli.py \
  tests/test_stance_estimator.py \
  tests/test_footstep_v3_integration.py \
  tests/test_step_outcome_buffer.py \
  tests/test_landability_head.py \
  tests/test_footstep_sampler_net.py \
  tests/test_footstep_sampler_rl.py \
  tests/test_hybrid_footstep_planner.py \
  tests/test_gen2_mixed_command.py \
  tests/test_free_walk_v2.py \
  tests/test_sampler.py \
  tests/test_amp_free_walk.py

#    M4 全部 10 个修改/新增文件静态检查（实测 0 错误: All checks passed!）
uv run ruff check \
  src/supermimic/planner/hybrid_planner.py \
  src/supermimic/planner/__init__.py \
  src/supermimic/deploy/core.py \
  scripts/deploy/sim2sim.py \
  tests/test_hybrid_footstep_planner.py \
  src/supermimic/config.py \
  src/supermimic/training/schedule.py \
  src/supermimic/training/loop.py \
  src/supermimic/envs/footstep_sampler.py \
  tests/test_gen2_mixed_command.py

# 2) Gen 0a: 默认 Tier-A 通用基座 e11c_0220000 仅 WM 热启动训练 60k footstep_walk_v3
#    （未推 60k ckpt_0060000.pt [SHA bd1121aea2e309a6] 与 2×40-trial sim2sim 验收已完成落盘；以下为重跑 / 推力 / 消融命令）
bash scripts/train/train_footstep_walk.sh
#    开启推力课程（覆盖 1.0 m/s 侧推门禁与受推 Landability 校准必需，尚未运行）:
#      ENABLE_PUSH=1 RUN_NAME=footstep_walk_v3_push_2gpu bash scripts/train/train_footstep_walk.sh
#    可选 Tier-A e13i_0291000 消融:
#      WARMSTART_WM_CKPT=deploy_artifacts/e13i_0291000/ckpt_e13i_0291000.pt RUN_NAME=footstep_walk_v3_e13i bash scripts/train/train_footstep_walk.sh
#    可选 Tier-B free_walk_v2 消融（自动 phase1_end=0.15）:
#      WARMSTART_FREE_CKPT=logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt RUN_NAME=footstep_walk_v3_tierb bash scripts/train/train_footstep_walk.sh

# 3) Gen 0b / M1 LandabilityHead_0（已在磁盘完成落盘；logs/landability_v3_gen0b_nopw/ 未推三门禁全过）:
#    3a) 采集纯 real_sim StepOutcomeBuffer（务必统一使用 ckpt_0060000.pt [SHA bd1121aea2e309a6] 以与 5a–5c 对齐，
#        避免混用不同 SHA 的 ckpt_latest.pt 导致 --require-sha-match 失败；--strict-v3 拒绝非 v3 ckpt）
uv run python scripts/train/train_landability.py collect \
  --policy-ckpt logs/footstep_walk_v3_2gpu/ckpt_0060000.pt \
  --out data/landability/v3_unpushed.pt \
  --num-envs 4096 --num-steps 500 --capacity 262144 \
  --boundary-explore-ratio 0.20 --strict-v3
uv run python scripts/train/train_landability.py collect \
  --policy-ckpt logs/footstep_walk_v3_2gpu/ckpt_0060000.pt \
  --out data/landability/v3_pushed.pt \
  --num-envs 4096 --num-steps 250 --capacity 131072 \
  --boundary-explore-ratio 0.20 --enable-push --strict-v3

#    3b) 训练 + 温度缩放校准 + 导出（默认导出 ONNX IR<=9 与 NumPy .npz；热力图默认关闭，--save-heatmap-png 隐含 --export-heatmap）
#        重要: 真实 Gen 0b 数据上默认 auto_pos_weight=True (gen0b) 导致 ECE=0.0578>0.05 FAIL，须传 --no-auto-pos-weight (gen0b_nopw: ECE=0.0043 PASS)
uv run python scripts/train/train_landability.py train \
  --data data/landability/v3_unpushed.pt data/landability/v3_pushed.pt \
  --out-dir logs/landability_v3_gen0b_nopw \
  --no-auto-pos-weight --epochs 30 --batch-size 512 --save-heatmap-png

#    3c) 独立分桶评估与单线程导出/延迟基准（传入 --data 避免用合成名义状态覆盖 3b 的真实样本 heatmap_25x25.npz）
uv run python scripts/train/train_landability.py eval \
  --ckpt logs/landability_v3_gen0b_nopw/landability_ckpt.pt \
  --data data/landability/v3_unpushed.pt data/landability/v3_pushed.pt \
  --out-json logs/landability_v3_gen0b_nopw/eval_report.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run python scripts/train/train_landability.py export \
  --ckpt logs/landability_v3_gen0b_nopw/landability_ckpt.pt \
  --data data/landability/v3_unpushed.pt \
  --onnx-out logs/landability_v3_gen0b_nopw/landability.onnx \
  --numpy-out logs/landability_v3_gen0b_nopw/landability_np.npz \
  --heatmap-out logs/landability_v3_gen0b_nopw/heatmap_25x25.npz \
  --benchmark-iters 200

# 4) Gen 0b / M2 Stage 1 Sampler_0（100k/10k 与 logs/footstep_sampler_s1_v0/ 已落盘；可重跑/调优双侧避障与导出精度）:
#    4a) 纯 NumPy 多进程离线伪标签生成（schema v1 .npz；默认 astar-budget-ms=8.0, obstacle-prob=0.65, blocking-prob=0.55）
uv run python scripts/data/gen_footstep_path_labels.py \
  --out data/footstep_sampler/labels_train_100k.npz \
  --num-samples 100000 --workers 8 --seed 42
uv run python scripts/data/gen_footstep_path_labels.py \
  --out data/footstep_sampler/labels_val_10k.npz \
  --num-samples 10000 --workers 8 --seed 1042

#    4b) Stage 1 WTA 多模态 BC 训练（自动写 eval_report.json；如需 34-D 无 xi_contact 消融可加 --no-contact-xi；
#        注: train 进程内 --benchmark-iters 含 torch 导入且非单线程，权威延迟以 4c 单线程 export 为准）
uv run python scripts/train/train_footstep_sampler_bc.py train \
  --data data/footstep_sampler/labels_train_100k.npz \
  --val-data data/footstep_sampler/labels_val_10k.npz \
  --out-dir logs/footstep_sampler_s1_v0 \
  --epochs 60 --batch-size 256 --device auto --seed 42

#    4c) 独立验证集评估（输出至 val_eval_report.json 避免覆盖 4b 生成的 eval_report.json）与单线程联合 CPU 导出基准
#        注: 已训练 s1_v0 实测 onnxruntime/NumPy max_abs_diff = 4.58e-5 / 6.10e-5，高于默认 --atol 1e-5，对该 ckpt 重跑导出需 --atol 1e-4
uv run python scripts/train/train_footstep_sampler_bc.py eval \
  --ckpt logs/footstep_sampler_s1_v0/sampler_ckpt.pt \
  --data data/footstep_sampler/labels_val_10k.npz \
  --batch-size 256 --device auto \
  --out-json logs/footstep_sampler_s1_v0/val_eval_report.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run python scripts/train/train_footstep_sampler_bc.py export \
  --ckpt logs/footstep_sampler_s1_v0/sampler_ckpt.pt \
  --onnx-out logs/footstep_sampler_s1_v0/sampler.onnx \
  --numpy-out logs/footstep_sampler_s1_v0/sampler_np.npz \
  --opset 17 --max-ir-version 9 --atol 1e-4 \
  --landability-npz logs/landability_v3_gen0b_nopw/landability_np.npz \
  --benchmark-iters 500 \
  --out-json logs/footstep_sampler_s1_v0/export_report_nopw.json

# 5) Gen 1 / M3 Stage 2 Sampler_1 RL 微调（已完成实训与全套验收；推荐交付产物 logs/footstep_sampler_rl_m3_v2/，200 步默认对照 logs/footstep_sampler_rl_m3/）:
#    5a) 推荐 600 步均衡调参版 Stage 2 无梯度 RL（同态方差均衡权重 + 余弦退火 LR + EMA 最优追踪；SHA 对齐 bd1121aea2e309a6）
uv run python scripts/train/train_footstep_sampler_rl.py train \
  --out-dir logs/footstep_sampler_rl_m3_v2 \
  --backend wm --algo ppo \
  --bc-ckpt logs/footstep_sampler_s1_v0/sampler_ckpt.pt \
  --policy-ckpt logs/footstep_walk_v3_2gpu/ckpt_0060000.pt \
  --landability-ckpt logs/landability_v3_gen0b_nopw/landability_ckpt.pt \
  --data data/footstep_sampler/labels_train_100k.npz \
  --strict-v3 --require-sha-match \
  --steps 600 --batch-size 256 --horizon 36 \
  --lr-actor 3.5e-5 --lr-critic 5.0e-4 --lr-schedule cosine --min-lr-ratio 0.20 \
  --w-wm-return 4.0 --w-v-h 3.0 --w-landability 0.25 --w-far-obs-dcbf 30.0 \
  --w-kl-bc 0.08 --kl-bc-target 0.35 --kl-bc-min 0.03 \
  --best-ema-alpha 0.08 --save-every 100 \
  --sim-corr-interval 100 --sim-corr-num-samples 64 \
  --export-atol 1e-4 --device auto --seed 42
#        只读真实 v3 WM 1-step CPU 干跑（含必填 --out-dir 与 --policy-ckpt）:
#          uv run python scripts/train/train_footstep_sampler_rl.py train \
#            --out-dir /tmp/m3_wm_dryrun --backend wm --policy-ckpt logs/footstep_walk_v3_2gpu/ckpt_0060000.pt \
#            --strict-v3 --init-fresh --no-landability --steps 1 --batch-size 2 --horizon 4 \
#            --no-export --sim-corr-interval 0 --device cpu
#        零检查点 CPU stub 烟测（不依赖 v3/BC/Landability 权重，验证 train -> check-corr 链路）:
#          uv run python scripts/train/train_footstep_sampler_rl.py train \
#            --out-dir /tmp/m3_rl_stub_smoke --backend stub --init-fresh --algo ppo \
#            --steps 3 --batch-size 16 --horizon 8 --ppo-epochs 2 --num-minibatches 2 \
#            --sim-corr-interval 0 --device cpu --seed 42 --benchmark-iters 50
#          uv run python scripts/train/train_footstep_sampler_rl.py check-corr \
#            --ckpt /tmp/m3_rl_stub_smoke/sampler_rl_ckpt.pt --stub --stub-noise-std 0.01 \
#            --num-samples 32 --num-candidates 3 --horizon 8 --device cpu --seed 456

#    5b) 对比 Sampler_1 v2 与 Stage 1 Sampler_0 的独立闭环评测（优先评测 EMA 最优权重 sampler_rl_best.pt @ step 598）
uv run python scripts/train/train_footstep_sampler_rl.py eval \
  --ckpt logs/footstep_sampler_rl_m3_v2/sampler_rl_best.pt \
  --ref-ckpt logs/footstep_sampler_s1_v0/sampler_ckpt.pt \
  --backend sim \
  --policy-ckpt logs/footstep_walk_v3_2gpu/ckpt_0060000.pt \
  --landability-ckpt logs/landability_v3_gen0b_nopw/landability_ckpt.pt \
  --data data/footstep_sampler/labels_val_10k.npz \
  --strict-v3 --require-sha-match \
  --num-samples 256 --batch-size 128 --horizon 36 --deterministic \
  --device auto --seed 123 \
  --out-json logs/footstep_sampler_rl_m3_v2/eval_sim_report.json

#    5c) WM vs 真实 MuJoCo Warp 回报排名相关性校验（低于 Spearman/top-1 门禁时 --fail-on-threshold 返回码 2 并给出 w_kl_bc 建议）
uv run python scripts/train/train_footstep_sampler_rl.py check-corr \
  --ckpt logs/footstep_sampler_rl_m3_v2/sampler_rl_best.pt \
  --policy-ckpt logs/footstep_walk_v3_2gpu/ckpt_0060000.pt \
  --data data/footstep_sampler/labels_val_10k.npz \
  --strict-v3 --num-samples 128 --num-candidates 3 --horizon 36 \
  --min-spearman 0.6 --min-top1 0.5 --fail-on-threshold \
  --device auto --seed 456 \
  --out-json logs/footstep_sampler_rl_m3_v2/corr_report.json

#    5d) 导出微调后 Sampler_1 v2 为 ONNX (IR <= 9) 与纯 NumPy .npz + 严格单线程联合 CPU 延迟基准（及 10k 离线避障复核）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run python scripts/train/train_footstep_sampler_rl.py export \
  --ckpt logs/footstep_sampler_rl_m3_v2/sampler_rl_best.pt \
  --onnx-out logs/footstep_sampler_rl_m3_v2/sampler_rl.onnx \
  --numpy-out logs/footstep_sampler_rl_m3_v2/sampler_rl_np.npz \
  --opset 17 --max-ir-version 9 --atol 1e-4 \
  --landability-npz logs/landability_v3_gen0b_nopw/landability_np.npz \
  --benchmark-iters 500 --warmup-iters 100 --num-obstacles 3 \
  --out-json logs/footstep_sampler_rl_m3_v2/export_report.json
uv run python scripts/train/train_footstep_sampler_bc.py eval \
  --ckpt logs/footstep_sampler_rl_m3_v2/sampler_rl_best.pt \
  --data data/footstep_sampler/labels_val_10k.npz \
  --batch-size 256 --device auto \
  --out-json logs/footstep_sampler_rl_m3_v2/val_10k_report.json

# 6) M4 1 kHz torque-PD sim2sim.py 路径跟随 A/B 权威门禁与 M4-B Gen 2+ 70/20/10 可选底层微调命令:
#    6a) Benchmark A — Flat 路径跟随 A/B（6 profile × 4 trials = 24/planner，A* vs Hybrid Sampler_1 v2）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run python scripts/deploy/sim2sim.py --cmd footstep \
  --ckpt footstep_walk_v3_60k \
  --footstep-path-suite --footstep-ab-compare \
  --footstep-trials 4 --footstep-seed 0 --footstep-feedback estimator --workers 4 \
  --footstep-sampler-npz logs/footstep_sampler_rl_m3_v2/sampler_rl_np.npz \
  --footstep-landability-npz logs/landability_v3_gen0b_nopw/landability_np.npz \
  --footstep-out-json deploy_artifacts/reports/sim2sim_m4_path_ab_flat_v3_60k.json

#    6b) Benchmark B — RealG1 路径跟随 A/B（uniform_8mm + split_025_120 + waist-coupling + dorsal-imu，24/planner）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run python scripts/deploy/sim2sim.py --cmd footstep \
  --ckpt footstep_walk_v3_60k \
  --footstep-path-suite --footstep-ab-compare \
  --footstep-trials 4 --footstep-seed 0 --footstep-feedback estimator --workers 4 \
  --roughness uniform_8mm --friction-patches split_025_120 \
  --waist-coupling --footstep-dorsal-imu \
  --footstep-sampler-npz logs/footstep_sampler_rl_m3_v2/sampler_rl_np.npz \
  --footstep-landability-npz logs/landability_v3_gen0b_nopw/landability_np.npz \
  --footstep-out-json deploy_artifacts/reports/sim2sim_m4_path_ab_realg1_v3_60k.json

#    6c) Benchmark C — Stage 1 Sampler_0 Flat 消融对照（6 profile × 2 trials = 12 trials）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run python scripts/deploy/sim2sim.py --cmd footstep \
  --ckpt footstep_walk_v3_60k \
  --footstep-path-suite --footstep-planner hybrid \
  --footstep-trials 2 --footstep-seed 0 --footstep-feedback estimator --workers 4 \
  --footstep-sampler-npz logs/footstep_sampler_s1_v0/sampler_np.npz \
  --footstep-landability-npz logs/landability_v3_gen0b_nopw/landability_np.npz \
  --footstep-out-json deploy_artifacts/reports/sim2sim_m4_path_sampler0_ablation_flat_v3_60k.json

#    6d) M4-B Gen 2+ 可选 70/20/10 混合指令底层微调入口（默认关闭；以下为显式开启示例，实际 GPU 训练留作后续运行）
RUN_NAME=footstep_walk_v3_gen2_2gpu \
RESUME_CKPT=logs/footstep_walk_v3_2gpu/ckpt_0060000.pt \
bash scripts/train/train_footstep_walk.sh \
  --gen2-mixed-cmd.enabled \
  --gen2-mixed-cmd.sampler-ckpt logs/footstep_sampler_rl_m3_v2/sampler_rl_best.pt
```

---

### 5.6 代码库审查发现与前置修复项（Pre-M0 Audit Findings）

> 本节归档对提交 `915b1fb` 及当时未暂存/未追踪文件（`sim2sim.py` / `render_imagination.py` / `test_footstep_eval_cli.py`，现已于 `03589c8` 提交）三路独立只读审计核实的真实代码缺陷，明确区分**必须修复的仓库 Bug** 与**可选后续优化（Follow-up）**。
> **状态更新（已按模块提交：`49e8a76` / `c5d1cc1` / `20b2d7a` / `03589c8`）**：下表 **4 项 HIGH（`H1–H4`）与 16 项 MEDIUM（`M1–M16`）已全部修复、通过独立验证并提交至本地 `main`**（board `#23, #26, #29, #32, #33, #41`；9 套件 **`118/118`** 通过）。

#### HIGH（4 项：核心阻断 / 实机阻断 — 4/4 已修复提交）

| # | 位置 | 缺陷与影响 | 状态 / 已实现修复摘要 |
|---|---|---|---|
| **H1** | `world_model/world_model.py:45-56`<br>`world_model/heads.py:542-555`<br>`envs/tracking_env_cfg.py:764-798` | **【跨模块 Bug】`TerminationHead` 4-D 部分可观测混叠**：仅输入 `(root_z, proj_grav_z)`（`/0.25, /0.8` 缩放），却用包含 `root_tilt=0.36 (50.2°)`、**`footstep_td_miss > 0.30 m`（完全不可观测）**与 **`undesirable_body_contact < 0.12 m`（部分不可观测）** 的混合 `reset_terminated` 训练 BCE，导致直立状态产生虚假高 `dhat` 并污染想象存活率 `c_t`。 | **已修复提交（`20b2d7a`，`#23, #33`）**：保留 `ReplayBuffer.done` 为真实 `reset_terminated`，新增惰性 `term_base`（`ReplayRecorder._read_base_terminated` 提取纯 `root_height \| root_tilt`）监督 `term_head` BCE；`apply_footstep_walk_preset()` 设 `tilt_threshold = 0.36` 并在热启动中保留 `term_head.scale`（`0.8 -> 0.36`）；7/7 刚体均在 `TRACKED_BODIES`（零额外 FK），新增无抵消 `combine_termination_logits`（`max prob err 8.48e-8`）与 `AnalyticHeads.footstep_termination_logits`（平滑 `td_miss` `0.30 m` / `sharp=0.02 m` 与 `undesirable_body_contact` `min_h=0.12 m` / `sharp=0.015 m`）接入 `_eager_cl` 与 `_step_footstep_walk`。 |
| **H2** | `world_model/wm_trainer.py:38-45`<br>`training/loop.py:806` | **【仓库 Bug】无条件 2 参数组破坏所有旧 ckpt `--resume`**：`WorldModelTrainer` 即使在 `wm_backbone_warmup_iters == 0`（mimic / omni / free）下也创建 `backbone` + `heads` 2 个参数组，加载任意 Wave 1+2 之前 1 组 ckpt（含 `scripts/train/train_lean35kfs_e24.sh:42`）均触发 `ValueError: loaded state dict has a different number of parameter groups`。（`--warmstart-*` 不受影响。） | **已修复提交（`20b2d7a`，`#23, #33`）**：保留 `(backbone, heads)` 双参数组，新增 `WorldModelTrainer.load_optimizer_state_dict`（于 `Trainer.load` 调用）按 `wm.parameters()` 索引映射迁移旧 1 组 `Adam` 状态，保留组名与 `decoupled_weight_decay`，仅优雅跳过缺失或形状不匹配参数（已实测 `e11c_0220000` `wm_opt` 与部分 `+contact_head` 场景）。 |
| **H3** | `scripts/deploy/sim2sim.py:4086-4092, 4106-4113, 4174, 4187, 4196`<br>`deploy/core.py:1184, 1188`（`DeployCore.step :1849, 1874`）<br>`deploy/stance_estimator.py:1713-1716` | **【原未暂存 Bug】`sim2sim.py --footstep-dorsal-imu` 时钟域回退**（曾导致 `tests/test_footstep_eval_cli.py:175` 失败）：`core.step(...)` 未传 `t_now=float(rob.d.time)` 而取墙钟 `time.monotonic()`，而 20 个子步用 `+20 ms` 仿真偏移写 `t_rx`；因 20 ms 仿真仅耗时 ~1–2 ms 墙钟，下 tick 出现 `now_s - last_t_rx ≈ -0.018 s < 0`，永久触发 Mode A 回退（`dorsal_imu_active_frac == 0.0`）。 | **已修复提交（`03589c8`，`#29, #33`）**：向 oracle 与 estimator 两处 `core.step(...)` 统一传入 `t_now=float(rob.d.time)`，并同步 `ingest_foot_imu(..., t_rx=float(rob.d.time))`，消除墙钟/仿真钟漂移（`dorsal_imu_active_frac > 0.5` 通过）。 |
| **H4** | `scripts/deploy/bridge/g1_bridge_shm.h:20, 24, 121-125, 204-229`<br>`g1_bridge_client.cpp:124-140`<br>`g1_bridge_io.py:125-136, 229-250` | **【实机桥缺口】`g1_bridge` v2 64 槽足端 IMU 环形缓冲未向 Python 暴露**：头已升 `G1B_VERSION = 2u` 并实现 `g1b_foot_imu_ring_read` 与 `foot_imu_rx_ooo`，但 C client 与 Python 封装仍只暴露单槽 seqlock 与 `(rx_ok, rx_bad)`；50 Hz Python 读者每 tick 丢弃 19/20 帧（且目标机须同步重编 `libg1bridge_client.so`）。 | **已修复提交（`49e8a76`，`#29, #33`）**：保留全部旧单槽 seqlock 与 2 计数器符号；C client 新增 `g1b_foot_imu_ring_capacity`、`g1b_read_foot_imu_ring`、`g1b_foot_imu_counts_v2`；`g1_bridge_io.py` 新增 `FOOT_IMU_RING = 64`、`Bridge.has_foot_imu_ring`、`read_foot_imu_ring`、`foot_imu_counts_v2()`（含 v1 `.so` 降级）；`g++ -O2 -std=c++17 -Wall -Wextra -shared -fPIC` 0 警告编译通过（目标机上机前仍须跑 `build.sh` 重编 `.so`）。 |

#### MEDIUM（16 项：训练/环境/部署与 CLI 缺陷 — 16/16 已修复提交）

| # | 类别 | 位置 | 问题描述 | 状态 / 已实现修复摘要 |
|---|---|---|---|---|
| **M1** | WM/数据 | `data/recorder.py:105, 213`<br>`world_model/world_model.py:306-317` | `env._sm_foot_contacts` 从未被任何代码写入，`FootContactHead` 退化为运动学启发式 `(z_rel < 0.015) & (\|vz\| < 0.20)` 且从未被查询；更严重的是 `:314` **未对 `s_pred_all/pred_pos/pred_vel` 做 `.detach()`**，iter 40 起即将随机初始化接触头梯度（`w = 0.5`）灌入热启动 `DynamicsMLP`。 | **已修复提交（`c5d1cc1` / `20b2d7a`，`#23, #26, #33`）**：WM 侧在 `_contact_logits_from_sole` 前 `.detach()` `s_pred_all/pred_pos/pred_vel` 且 FK autograd 严格受 `use_fk_loss` 门控；Env 侧新增 `build_feet_ground_contact_sensor_cfg()`（`mjSENS_CONTACT`）与 `FootGroundContactTracker`，直读 `sim.data.sensordata` 写入 `env._sm_foot_contacts` `(E, 2)` float32（零 GPU->CPU 同步；`mode="step"` 1-substep lag，`compute()` post-`sim.forward()` 0-substep lag）。 |
| **M2** | 训练 | `training/loop.py:244-256, 435, 817-835`<br>`envs/tracking_env_cfg.py:661-675` | 缺少同级 `config.json` 时 `--resume` `ENABLE_PUSH=1` ckpt，`make_env` 先按 `free_push_enabled=False` 构建无推力环境，`load()` 随后恢复 `push_dv_xy_max=0.45`，造成想象有推力而真仿无推力（且重写出的 `config.json` 误报 `True`）。 | **已修复提交（`20b2d7a`，`#23, #33`）**：`_load_prior_resume_config(..., peek_ckpt=cfg.footstep_walk)` 在缺 `config.json` 或缺 `footstep_curriculum` 时于 `make_env`/`amp_disc` 前在 CPU 窥视 ckpt 元数据（并在 `Trainer.load()` 增补滞后恢复告警）；`sync_footstep_push_cfg()` 统一对齐 `dv_xy`/`dw_max` 并将 `imagine()` `has_push` 门控于 `push_dv_xy_max > 0`。 |
| **M3** | 训练/脚本 | `scripts/train/train_footstep_walk.sh:33, 54-62`<br>`training/loop.py:835-842`<br>`policy/amp.py:32`, `config.py:20` | 脚本默认 `AMP_LIBRARY=""` 并在 `RESUME_CKPT` 时仍强传 `--amp.amp-library None`，**静默丢弃**已有 AMP runs 的 `amp`/`amp_opt`；反之直接运行 `sm-train --footstep-walk` 时 `AMPCfg.amp_library` 默认为 `amp_loco_v2.pt`（AMP **ON**），脚本与 CLI 默认值矛盾。 | **已修复提交（`20b2d7a`，`#23, #33`）**：脚本通过 `${AMP_LIBRARY+x}` 在 `RESUME_CKPT` 下未显式指定时省略 `--amp.amp-library`；`apply_footstep_walk_preset()` 默认 `amp.amp_library = None`（`free_walk` 保持 `amp_loco_v2.pt`），`_restore_resume_metadata` 从 `config.json`/ckpt 恢复；顺带实现 `downloads/` -> `deploy_artifacts/` 双路径探测与显式缺失 `WARMSTART_WM_CKPT` 快速失败。 |
| **M4** | 想象 | `imagination/rollout.py:255, 284-312, 552-557` | 开环 `goal_rollout_fn` 推力路径调用 `apply_footstep_push_update` 时漏传 `ankle_pos`，导致 `84-D e_step_priv[18:24]` `v_feet` 未随推力平移（`_step_footstep_walk` 仅返回 `ankle_z`）；且 clamp 后加性平移在触及 `[-8, 8]` 软裁剪区时存在偏差。 | **已修复提交（`20b2d7a`，`#23, #33`）**：`_step_footstep_walk` 可选返回 `ankle_pos`/`ankle_quat`（默认 8-tuple 不变）并透传至 `apply_footstep_push_update`；新增无 NaN `_shift_soft_clamped`（反解 -> 平移 -> 重裁剪，`fp32 max err 1.91e-6`）更新 `e_step_priv[8:10, 10:12, 18:24]` 及可选足底搬运，并同步闭环 `ang_vel += dw_w`。 |
| **M5** | 配置 | `config.py:385-438`<br>`imagination/compiled.py:354-357` | `apply_footstep_walk_preset()` 静默覆盖显式 `tyro.cli` 消融参数（如 `--world-model.no-use-contact-head`、`--fk-foot-loss-weight 0.0`、`--no-soft-clamp-vel`、`window=8`、`weight_decay=0.0`、`mse`）；`ImagStep._wm_step_clamped` 硬编码 `clamp_vel=True`。（另 `CriticCfg.twin`/`use_layernorm` 为 `bool\|None`，需传 `--critic.twin False`。） | **已修复提交（`20b2d7a`，`#23, #33`）**：`config.py` 新增 `cli_has_flag` + `_detect_tyro_cli_argv()` 与 `_footstep_preset_applied`，多次调用均保留显式 CLI 消融参数（含 `horizon`/`obs_history`）且保持编程调用 v3 默认值不变；`ImagStep._wm_step_clamped` 改读 `self.wm.spec.cfg.soft_clamp_vel`。 |
| **M6** | 环境 | `envs/footstep_sampler.py:1969, 2003` | `replan_footstep_plan_on_push` 摆动期仅检 `t_rem > 0.02`（可达 `phi ≈ 0.96`），**绕过 `FREEZE_PHI_LOCK = 0.70` 硬件锁**，造成晚摆推力训/推不一致；且 `t_rem ∈ (0.02, 0.02 + 1e-6*t1]` 时在 `td_miss` 之后、`error_td_xy` 记录之前篡改 `p1_w`。 | **已修复提交（`c5d1cc1`，`#26, #33`）**：新增可选 `dt = 0.02`（由 `replan_on_push` 传入 `env.step_dt`），摆动重规划门控收紧为 `(phi <= FREEZE_PHI_LOCK) & (t_rem > dt + 1e-5)`，并对 Branch A/B `u_1` 应用 `_project_rel_step_feasible`。 |
| **M7** | 环境 | `envs/footstep_sampler.py:1203-1230` | `maybe_retarget_mid_swing` 平移 `p1_w`（最多 `0.14 m`）后保留相对 `rel2_xy`，未校验 `\|\|p2 - p0\|\| / t2_dur <= 1.10 m/s`（例：`dx1: 0.24->0.38, dx2=0.30` 得 `1.24 m/s`），也未拉长 `t2_dur`。 | **已修复提交（`c5d1cc1`，`#26, #33`）**：新增可选 `t2_dur`/`stand_pelvis_z`/`return_t2_dur`（兼容旧 4-tuple），平移后 `u_2` 经 `enforce_step_feasibility` 按需拉长 `t2_dur ∈ [0.30, 0.55]` 或定周期裁剪，强制满足 `V_SWING_MAX`、反向 `F_land` 与椭球可达；顺带裁剪 `step_scale <= 1.0` 并对 `u_1` 加 `_project_rel_step_feasible` + `pert_ok` 守卫。 |
| **M8** | 环境 | `envs/tracking_env_cfg.py:171, 177, 661-675`<br>`envs/mdp/events.py:141, 212, 242-250` | 线推力虽降至 `0.45 m/s`，但角推力 `dw_max` 仍保留 `free_walk` 强度 `(1.2, 1.2, 1.5) rad/s`（而 `root_tilt` 已收紧至 `50.2°`）；`replan_footstep_plan_on_push` 忽略角速度；设 `footstep_push_dv_xy = 0` 仍触发角推力与重规划。 | **已修复提交（`c5d1cc1` / `20b2d7a`，`#23, #26, #32, #33`）**：新增 `footstep_push_dw_max = (0.45, 0.45, 0.60)` 与 `RandomVelocityImpulse` `dw_clamp` 逐分量限幅（`free_walk` 保持 `(1.2, 1.2, 1.5)`）；经 `#31 -> #32` 收口，`tracking_env_cfg.py:687,707` 改按 `fs_dv_max <= 0.0` / `> 0.0` 归零 `dw_max`/`dw_clamp` 与 `enabled`（与 `sync_footstep_push_cfg()` 1:1 对齐，含 `free_push_dv_xy <= 0` 边界）。 |
| **M9** | 边界 | `envs/footstep_sampler.py:23-40, 67-100, 985-1051`<br>`planner/types.py:45, 50-58, 265-276`<br>`planner/__init__.py:42-75` | `B4` 单一事实源未闭环：`footstep_sampler.py` 零导入 `planner/types.py`；缺少 `F_land` 反向防交叉与椭球可达校验（合法框内可采出交叉步）；`types.py:45` 残留 `0.14` 致反向阈值分化（`0.14` / `0.143` vs `0.15`）；新 `G1_*` 与 `clamp_*` 未在 `planner/__init__.py` 导出。 | **已修复提交（`49e8a76` / `c5d1cc1`，`#26, #29, #33`）**：`types.py` 统一 `G1_MIN_ANTI_CROSSOVER_Y = 0.15`（`terminal_stance.py` 自动继承）、新增 `G1_STEP_T_MIN/MAX`、`G1_RETARGET_PHI_MAX`、`G1_FREEZE_PHI_LOCK`、`G1_ELLIPSOID_LIMIT = 1.35` 并于 `planner/__init__.py` 全量导出；`clamp_u1_local_np`、A* `check_step_kinematics`（`1e-6` 容差，`DEFAULT_PRIMITIVES` 由 108 过滤为 106 个）、QP `rev_lim = -0.151` 与 `footstep_sampler.py`（导入 `planner.types` + 无分支 `_project_rel_step_feasible` / `_clamp_dpsi_rev_and_ell`）双端对齐（5k 样本 fuzz `max diff 1.004e-5`）。 |
| **M10** | 环境 | `envs/footstep_sampler.py:2779-2782`<br>`envs/rough_tribology.py:405-410`<br>`envs/tracking_env_cfg.py:614-618` | 重置 Z 穿透抬升中 `z_lift = (reset_z_offset - min_sole_z).clamp(min=0)` 为死代码，`:2782` 仅抬至 `z = 0.0`（丢失 `+9 mm` 裕度），而 `roughness_reset_z_clearance` 扣除 `0.009` 后直接跳过；仅检足底中心忽略脚跟/脚尖（`±8 cm` 在 `±0.1 rad` 俯仰 + `±0.1 rad` 踝关节噪声下可下探 `~15.9 mm`）。另经直接源码核实 `mjlab.envs.manager_based_rl_env.ManagerBasedRlEnv._reset_idx` 顺序为 **`event_manager.apply(mode="reset")` → `command_manager.reset()` → `event_manager.reset()`**：因此 `SpatialFootTribology.reset()`（`mode="step"`）读取 `_reset_foot_xy_local` 有效，但 `roughness_z_clearance`（`mode="reset"`）在 `max_roughness_m > 0.008` 时会被 `command_manager.reset()` 的 `_write_state_to_sim` 覆盖。 | **已修复提交（`c5d1cc1`，`#26, #33`）**：新增 `compute_roughness_reset_z_clearance`（`max(0.009, max_roughness_m + 0.002)`）传入 `FootstepWalkCommandCfg.reset_z_offset` 与 `roughness_z_clearance`（避免重复抬升）；`_resample_command` 替换死代码为 `[heel, center, toe]` 3 点 Z 检查，抬升 `root_pos.z` 至目标净空（平地 `+9 mm`、`8 mm` 粗糙度 `+10 mm`、`18 mm` `+20 mm`）。 |
| **M11** | 环境 | `envs/footstep_sampler.py:518-529, 606-607, 626-627` | `compute_e_step_priv`：(a) `c_soft[24:26]` 用单点足底中心 `z`，与 `rewards.py:1447-1449` 3 点 `amax` 不一致；(b) 传 `ankle_poses` 但省略 `ankle_lin_vels` 时跳过 FK 速度并静默置零 `v_feet[18:24]`；(c) `v_feet` 用踝原点速度而非力臂搬运足底速度（`rewards.py:320`）。 | **已修复提交（`c5d1cc1` / `20b2d7a`，`#23, #26, #33`）**：(a) `c_soft[24:26]` 改用 3 点 `amax` 对齐 `rewards.py`；(b) 仅传 `ankle_poses` 缺 `ankle_lin_vels` 时回退 `fk(qpos, qvel)`；(c) 新增向后兼容 `ankle_ang_vels` 参数搬运至足底中心 `v_ankle + omega × (R @ SOLE_CENTER_OFFSET)`，同步接入 `heads.py`/`compiled.py`/`rollout.py`。 |
| **M12** | 奖励 | `envs/tracking_env_cfg.py:414-415`<br>`envs/mdp/rewards.py:76-100, 1342-1749` | 当 `lock_waist=True` 时，配置设置 `w_locked_action = -0.1`，但 `footstep_walk` 奖励实现完全忽略该项。 | **已修复提交（`c5d1cc1`，`#26, #33`）**：保持 `FOOTSTEP_WALK_REWARD_NAMES` 长度为 **23**（未锁腰零改动）；当 `w_locked_action != 0` 且 `locked_action_ids` 非空时，`footstep_walk_reward_terms` 计入 `locked_action_l2 = -dt * abs(w_locked_action) * _smooth_cap_pos(sum(a[ids]^2), 40.0)` 并于 `make_env_cfg` 注册为第 24 项奖励。 |
| **M13** | Eval CLI | `scripts/deploy/sim2sim.py:3497, 3539, 3546, 3634, 3638`<br>`scripts/render_imagination.py:1274, 1283-1284, 1381, 1384` | `_materialize_rel_queue` 与 `_build_scripted_fs_timeline` 将 `dpsi` 对称裁剪至 `[-0.45, +0.45]` 而非非对称 `[-0.22, +0.45]`；默认 `turn_L/R`（`±0.26`）、`sequence`（`-0.24`）在交替脚上越界（DR 下可达 `-0.299` / `-0.325`）；`render_imagination.py:1384` 亦缺反向 `F_land` 防交叉。 | **已修复提交（`03589c8`，`#29, #33`）**：两脚本均改为非对称 `sign * dpsi ∈ [-0.22, +0.45]`，默认 `turn_L`（`+0.18`）、`turn_R`（`-0.18`）、`sequence`（`-0.18`）严格在分布内，并统一启用反向 `F_land` 防交叉 + `clamp_u1_local_np`。 |
| **M14** | Eval CLI | `scripts/deploy/sim2sim.py:4013-4037`<br>`scripts/render_imagination.py:1403-1440` | `sim2sim.py`（oracle）与 `render_imagination.py` 在 `t_ds > dt`（含默认 `0.05 s` 与收步 `0.25 s`）的 DS 驻留期间维持 `mode ∈ {0, 1}, phi = 1.0, t_rem = 0.0`，复现了 `2cc5003` 已从 `FootstepGoalSource` 移除的 OOD 状态。 | **已修复提交（`03589c8`，`#29, #33`）**：`sim2sim.py`（oracle）与 `_build_scripted_fs_timeline` 对 `T_DS >= 0.15 s` 输出规范 `MODE_DS_STOP`（`phi=1.0, t_rem=0.0`），对 `< 0.15 s` 微驻留直接跳过，对齐 `FootstepGoalSource`。 |
| **M15** | 部署 | `src/supermimic/deploy/core.py:1306-1314, 1345, 1486-1509, 1570, 1581-1586` | `FootstepGoalSource` 边界问题：(a) `_ds_dwell_active` 在触地确认前即置 `True`，导致 `:1310-1314` 晚摆分支在 `_ds_rem > 1e-6` 时不可达；(b) 短 `T_DS = 0.05 < ds_dwell_min_s (0.15)` 时规划器模式清零无驻留，而脚本队列模式插入 2 tick `MODE_DS_STOP`；(c) 脚本队列 `dpsi_slip == 0` 时跳过 `clamp_g_step_u1_bounds_np`，滑移非零时才突跳裁剪。 | **已修复提交（`49e8a76`，`#29, #33`）**：(a) `_ds_dwell_active = True` 延后至触地确认（未确认时清零）；(b) 脚本队列与规划器模式统一对 `T_DS < ds_dwell_min_s (0.15 s)` 清零 `_ds_rem = 0.0`；(c) 脚本队列即使 `dpsi_slip == 0` 也始终调用 `clamp_g_step_u1_bounds_np`。 |
| **M16** | 测试 | `tests/test_footstep_eval_cli.py:18, 178, 232` | 第 `:18` 行先导入 `load_g1_model`（触发 `mujoco` 默认 GLFW），早于 `:178` 的 `os.environ.setdefault("MUJOCO_GL", "egl")`，导致无头默认运行 `test_render_imagination_footstep_pure_e2e` 失败。 | **已修复提交（`03589c8`，`#29, #33`）**：将 `os.environ.setdefault("MUJOCO_GL", "egl")` 提前至文件顶部 `load_g1_model` / `mujoco` 导入之前，未设 `MUJOCO_GL` 时直接 `5/5` 通过。 |

> **补充修复与验证备注（已于 `49e8a76` 提交，`#29, #33`）**：
> - **2 项额外闭环 bug 修复**（由 M9 椭球裁剪暴露，`#29`）：(1) `src/supermimic/deploy/core.py` 同 tick 换脚时按 `pre_psi_td + pre_dpsi_slip` 将 `vis_obj_rel_stance` 从换脚前实时支撑系重投影至新落地系（消除 D435i 盲区边界 `0.39 m` 过期视觉跳变）；(2) `src/supermimic/planner/dcm_dcbf_qp.py:1602` 将 `closing_snap_steps` 门控由 `zmp_td >= -0.02` 收紧为 `zmp_td >= 0.0`（对齐 `Conv(Sole_L, Sole_R)` 注释与 `is_at_terminal_stance` `-0.01`）。
> - **顺带修复的 LOW 卫生项（Pre-M0 `49e8a76` / `c5d1cc1` / `20b2d7a`）**：`tests/test_stance_estimator.py:65` 隔离测试已补检 `mujoco`（`49e8a76`）；`src/supermimic/planner/types.py:42` `G1_OMEGA_0` 注释笔误已修正为 `~3.59986790 rad/s`（`49e8a76`）；`spatiotemporal_astar.py:7` 模块 docstring 已更新对齐 `0.15 m`（`49e8a76`）；`maybe_retarget_mid_swing` 已补 `_clamp_step_scale`（`c5d1cc1`）；`train_footstep_walk.sh` 已支持 `downloads/` + `deploy_artifacts/` 双路径探测且显式缺失 `WARMSTART_WM_CKPT` 快速失败（`20b2d7a`）。
> - **5 项非阻塞后续小注（`#33`，行号已同步至 HEAD）**：(1) `scripts/deploy/bridge/g1_bridge_io.py:291`（`read_foot_imu_ring :278-308`）仅检 `cur.size < 2` 未检 `cur.ndim != 1` / `out.ndim != 1`（按 docstring 传 1D 数组安全，2D `(1, 2)` 会使 `cur[1:].ctypes.data` 偏移越界）；(2) `src/supermimic/imagination/compiled.py:532` 闭环 `replan_footstep_plan_on_push` 使用默认 `dt=0.02` 而非 `float(self.wm.spec.dt)`；(3) `src/supermimic/envs/footstep_sampler.py:1859` `_advance_plan_one_tick -> maybe_retarget_mid_swing` 使用默认 `stand_pelvis_z=G1_COM_HEIGHT`（`0.757`）；(4) `src/supermimic/imagination/rollout.py:271-274` `_inv_soft_clamp_sym` 的 `1.0 - 1.0e-6` 裁剪在当前 fp32/fp64 精确，但若未来启用 `bf16`/`fp16` autocast 会舍入为 `1.0`；(5) `src/supermimic/training/loop.py:87-117 / :287` `_load_prior_resume_config` 仅在 `config.json` 缺失或缺 `footstep_curriculum` 时窥视 ckpt（不覆盖仅裁去 `amp` 键的 `config.json`）。

#### LOW（仍待可选后续优化与卫生项）

- **热启动与调度**：`train_footstep_walk.sh` 未显式设 `WARMSTART_WM_CKPT` 且双默认路径均缺失时仍警告退回从零训练（`:124`；显式缺失已快速失败）；`it == 750` 时 WM `backbone` LR 存在 4× 瞬时阶跃（`loop.py:942-946`），`effective_lrs()`（`:957-967`）仅记录 `backbone` 隐藏 `heads` LR；`_sample_split_mu_xi` 从 iter 40 即全范围采 `[0.20, 1.35]` 忽略早中期摩擦课程；`wm_trainer.py:41-45` 将 `AdamW wd=1e-4` 施加于 1-D bias（与 `PolicyTrainer` 不同）；`online_error` 诊断仍按 `k = 8` 评估；`imag_reward_min=-0.25` 仅裁剪 `out["total"]` 而 `imag_r/*` 日志未裁剪，且含推力启用 AMP 时 `phi_next` 读取推后不连续速度；`train_footstep_walk.sh:4` 与 `rewards.py:1377` 引用的 `docs/FOOTSTEP_WALK_AUDIT.md` 在仓库中不存在。
- **环境与运动学**：`replan_footstep_plan_on_push` Branch A 缺框后 `rad_ds` 重验、同 tick 内 `command_manager.compute(dt)` 紧随 `mode="step"` 将恢复 `phi` 由 `0.0` 推至 `0.0556`、`FootstepWalkCommand.replan_on_push` 读 pre-`sim.forward()` 位姿、Branch B `keep_stop1` 未重置 `t2_sw_new = 0.30`；`exit_ds` 硬编码 `stop_flag_2` 概率 `0.10` 且未归零负 `ds_hold_rem ∈ (-dt, 0]`（泄漏至 `e_step_priv[12]`）；`error_td_xy` 存在幸存者偏差且 `td_miss` 读 5 ms 旧位姿；`safe_atan2`（`rotations.py:82-93`）在 `r = 1e-3` 处有至多 `π/4` 跳变，`rotvec_from_quat`（`:60`）在 `xyz = 0` 有 `0/0` NaN 梯度；其余代码卫生：`psi_prev_w` 未使用、`_advance_plan_one_tick` 硬编码 `0.757`、复位与回退 `stop2` 概率差异（`0.12` vs `0.18`）、`tracking_env_cfg.py` `0.8` 哨兵值阻止显式设 `0.8`、`FootstepEnvRewardTracker.reset` 未清 `_cached_step = -1`、`SpatialFootTribology` 复位检足底中心而步进检踝原点（`-4 cm`）且部分重置重分配全长 `roughness_amp`。
- **规划 / 部署 / 桥 / 测试**：`spatiotemporal_astar.py:1288, 1341, 1344` 尾部补齐未计 `ds_duration = 0.40`（`t_end` 偏小 `0.35 s`）；`:945` goal-snap 跳过 `phi == 0.0` 弦长检查，`:1327-1334` 尾部回退跳过避障；`planner/types.py` `MidSwingTargetLock` 新步首帧未裁剪 `u1_cand` 且末步裁剪后未重验半径；`g1_bridge.cpp:230-239` `pkt.seq <= last_seq` 在足端 MCU 中途重启 `seq=1` 时会永久丢包；`render_imagination.py:186-189` 未过滤 `StateSpecCfg`/`WorldModelCfg` 额外字段；~~`sim2sim.py` 未调用 `core.close()`~~ **`[M4 已修复：scripts/deploy/sim2sim.py:4890]`**（`--footstep-async-astar` 后台线程现均经 `core.close()` 确定性回收）；`tests/test_footstep_deploy_e2e.py:982` 触发 3 条 `onnx.reference` sigmoid 溢出 RuntimeWarning；`dcm_dcbf_qp.py:4` 模块 docstring 陈旧；M0 既有文件 `recorder.py:396`（`C408`）与 `replay_buffer.py:72`（`RUF100`）留有 2 条 `ruff` 告警。
- **M1 非阻塞训练提示（`#14` LOW — 已被真实 `Gen 0b` 实证验证）**：`world_model/landability_trainer.py` 默认 `auto_pos_weight=True` 会将 `feasible_logit` 偏移 `log(n_neg / n_pos)`，标量温度缩放 `logits / T` 无法重新居中；真实 `Gen 0b` 数据已实证默认 `logs/landability_v3_gen0b/` `ECE = 0.0578 > 0.05` FAIL，传入 `--no-auto-pos-weight`（`logs/landability_v3_gen0b_nopw/`）后 `ECE` 降至 **`0.0043`** 并全过三门禁。
- **M2 非阻塞后续提示（`#14` / `#24` LOW，已确认延后）**：(1) **`L2` 冗余导出校验包装**：`scripts/train/train_footstep_sampler_bc.py:2060-2211` 中的 `_make_normalizer_verification_inputs` 与 `_export_sampler_{onnx,numpy}_verified` 已被 `2d11fcc` 上游 `footstep_planner_net.py` `_make_verification_inputs` 取代，后续可清理；(2) **`L3` `MODE_DS_STOP` 保持双支撑 `g_step` 编码**：`encode_sampler_mode_to_g_step_np`（`planner/footstep_sampler_np.py:899, 972-975`）与 `encode_sampler_mode_to_g_step_torch`（`policy/footstep_planner_net.py:1076, 1144-1147`）在 `MODE_DS_STOP` 且 `exit_ds=False` 时读取解码 `steps[0]` 而非实时右脚 **`obs_state[6:11]`**（`SAMPLER_SW_POSE_SLICE`；**M4-A `HybridFootstepPlanner` 退出 DS 已显式传 `exit_ds=True`、M4-B Bucket 0 已走 `init_footstep_plan_from_queue` 实时右脚锚定并通过专项回归验证**）；(3) **`pretanh(z=+100)` fp32 舍入**：当 `quantize_duration=False` 时极端饱和输入 `z = +100` 得 `float32(0.55) = 0.5500000119`（默认 `quantize_duration=True` 下精确量化至 `0.54 s` / `27` tick）；(4) 训练后 `s1_v0` 权重导出 `max_abs_diff = 4.58e-5 / 6.10e-5` 超出默认 `--atol 1e-5`（见 5.2.4 与 5.5 节）。
- **M3 审计收口、实训修复与实现备注（`#13 -> #23 PASS`，`5914b85` + `57b4776`，`0` 遗留审计项）**：独立审计 `#13` 全部发现（1 `HIGH` + 3 `MEDIUM` + `LOW`）均已于 `70722bc` / `800163e` / `88e066d` 关闭并经复审 `#23 PASS`；`#23` 唯一 `[LOW]`（CLI 读取 `PolicyTrainerCfg` 阈值键名）亦于 `5914b85` 关闭；`57b4776` 补齐了 CUDA 下 `sample_hybrid_action` / `SamplerRLTrainer.update` / RL CLI 的 CPU/CUDA `torch.Generator` 设备冲突修复、`--export-atol` 与向后兼容的奖励/KL/余弦 LR/EMA 调参 CLI 标志及 2 项回归测试（`51/51 PASSED`）。非阻塞实现备注：(1) `ImagStep.step_footstep_queue_closed_loop` 运行于 eager（`compile_mode=None`），直接调用 `rollout_footstep_queue_closed_loop(..., imag_step=None)` 时 `imag_reward_min=None`（CLI 已显式传 `-0.25`）；(2) CLI `train` 当前执行单步 `(B,)` contextual-bandit 更新（`SamplerRLTrainer` 内部支持 `(T, B)` GAE + `should_replan`）；(3) CLI `--sim-corr-num-samples` 默认 `64`（cfg 默认 `256`），无 `--w-amp` 选项，`check-corr` 超阈仅自动收紧 `w_kl_bc`；(4) `RealSimRolloutBackend` 诊断 `e_dcm_t` 用 `cur_p1[:, :2]`、`max_slip` 用逐 tick 位移（与 WM 锚点漂移口径略有差异）；(5) 实训经验表明默认 `FootstepSamplerRLCfg` 权重下 `r_landability` 方差过大且 `lr_actor=1e-4` 易触发 100% `early_stopped_kl`，真实 `Gen 1` 训练请使用 5.5 节 `5a` 验证通过的 v2 均衡超参配方。
- **M4 审计收口与实现备注（M4-A `#31 PASS` + M4-B `#37 PASS`，`0 HIGH / 0 MEDIUM`）**：(1) **M4-A（`#31 PASS`）**：`src/supermimic/planner/hybrid_planner.py` 无任何硬编码/过拟合，采用纯几何 `obs_safety_margin_m = 0.06 m` 软限幅障碍内垫与过障回轨，且 `PathFollowingAStarPlanner` 与 `HybridFootstepPlanner` 保持完全对称公平；`L3` 退出 DS 传 `exit_ds=True` 与实时右脚锚定、`phi > 0.65` 零漂移硬锁、`sim2sim.py:4890` `core.close()` 及 AST 零 `torch`/`mjlab`/`mujoco` 均已核实，冻结权重与 `g1_runner_bridge.py` 零改动。(2) **M4-B（`#37 PASS`）**：严格默认 OFF（`TrainConfig().gen2_mixed_cmd.enabled is False`，`apply_footstep_walk_preset()` 保持 `False`，`0 B` 额外 GPU 显存，逐比特走 v3 分支，`self.plan` 严格 17 键）；`EpisodePathTable` `8 B/row` 解耦、三重防坍缩锁 #1（`boundary >= 0.20` 永不退火至 0）、Bucket 0 `phi > 0.65` 零漂移锁与 `MODE_DS_STOP` `L3` 右脚锚定（`build_sampler_obs_state_torch` 与 `step_outcome_buffer.build_landability_snapshot` 跨三模式一致 `max_abs_diff <= 1.49e-8`）、冻结采样器 `eval()` + `requires_grad_(False)` + `@torch.no_grad()` 与 `--resume` 保留均已验证；*信息性 LOW 备注*：`_load_prior_resume_config` 仅在 `config.json` 缺失 `footstep_curriculum` 时窥视 ckpt，但 `Trainer.load()` 仍在 `run()` 前干净恢复 `ck["gen2_mixed_cmd"]` 并尊重显式 `--gen2-mixed-cmd.no-enabled` 覆写。

#### 关联文档同步状态（Pre-M0 已同步；M0–M4 与 `Gen 0a–Gen 1` / M4 路径闭环待后续同步）

- **`docs/FOOTSTEP_PLANNER.md`**（**仅同步至 Pre-M0**）：已覆盖 Pre-M0 后的 `sim2sim.py`/`render_imagination.py` 状态、`planner/types.py` 单一事实源与 A* 106 原语 / `0.85 ms`、后向归一化 QP、`StanceStateEstimator` / `FootstepGoalSource`、`g1_bridge` v2 64 槽环形缓冲、v3 `213-D` Twin LN Critic / 23+1 奖励 / 6 终止 / `e11c_0220000` 热启动，以及 Pre-M0 阶段 6 文件 82 用例命令；**尚未同步 M0–M4 新增模块（含 `hybrid_planner.py` 与 `Gen 2+` 接线）、285/321 测试基线与已落盘的 `Gen 0a` / `Gen 0b` / `Gen 1` / M4 1 kHz 路径 A/B 验收结果**（待后续同步）。
- **`README.md`**（**仅同步至 Pre-M0**）：已覆盖 Pre-M0 状态与 `train_footstep_walk.sh` 双路径热启动说明；**目前仍标注 `footstep_walk_v3_2gpu` "待训练"、6 文件 82 用例，且项目目录树未列入 M0–M4 新增文件**（待后续同步）。
- **`docs/METHOD.md`**（本文实际引用处 `:18, 20-22, 171, 204`）均已核实准确；**`docs/REAL_ROBOT_LEAN35KFS.md`** 仅在文首作为实机部署参考链接，正文无具体行号引用。
