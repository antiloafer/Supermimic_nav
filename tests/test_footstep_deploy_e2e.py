"""End-to-end deployment parity, ONNX export, and closed-loop dorsal-IMU simulation tests for ``footstep_walk``.

Runs 100% on CPU (``device="cpu"``) without allocating GPU memory. Covers:
  0. Pure-NumPy runtime isolation: ``supermimic.deploy.core`` + ``FootstepGoalSource`` + ``DeployCore``
     run in a subprocess with ``torch``, ``mjlab``, and ``mujoco`` blocked.
  1. Bit-exact PyTorch vs NumPy FK sole centers, heading yaw, gravity-leveled ``F_stance``, and 17-D ``g_step``
     parity (``< 1e-5``) across random 29-DoF joint states, 3D pelvis tilts, and L-swing / R-swing / ``DS-stop``.
  2. Synthetic ``footstep_walk`` checkpoint -> ``export.py`` ``deploy_config.json`` + ``policy.onnx``
     (``IR <= 9``, ``[1,1395],[1,17] -> [1,29]``, zero ``aux_contact_head`` leak) -> ``DeployCore`` +
     ``FootstepGoalSource`` step-by-step action parity ``< 1e-5`` vs PyTorch ``FootstepWalkPolicy``, plus
     ``phi > 0.70`` hardware freeze, scripted footstep queue, and tilt / yaw-rate safety guards.
  3. Closed-loop 29-DoF kinematic/DCM + 1 kHz dorsal-IMU simulation coupling ``StanceStateEstimator``
     (with physical stance yaw slip, ``3 deg`` floor tilt, and mid-swing unloaded toe-scuff shock) +
     ``HierarchicalFootstepPlanner`` (crossing dynamic obstacle + ``<= 1.5 m`` D435i handoff + blind-spot FK)
     + ``FootstepGoalSource`` -> ``DeployCore``, verifying collision-free traversal and ``DS-stop`` convergence
     at the manipulation dual-foot terminal stance.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx as onnx_lib
import pytest
import torch

from supermimic.config import TrainConfig
from supermimic.data.motion_convert import load_g1_model
from supermimic.deploy import export as deploy_export
from supermimic.deploy.core import (
    FOOTSTEP_GOAL_DIM,
    OBS_TERMS,
    OMNI_HISTORY,
    DeployConfig,
    DeployCore,
    FootstepGoalSource,
    OnnxPolicy,
    SafetyCfg,
)
from supermimic.deploy.stance_estimator import (
    DEFAULT_JOINT_POS_29,
    FOOT_LEFT,
    FOOT_RIGHT,
    G1_TOTAL_MASS,
    GRAVITY,
    MODE_DS_STOP,
    MODE_L_SWING,
    MODE_R_SWING,
    OMEGA_0,
    StanceStateEstimator,
    build_footstep_goal_np,
    compute_static_leg_torque_np,
    g1_leg_fk_np,
    g1_leg_jacobian_np,
    quat_apply_inverse_np,
    quat_from_angle_axis_np,
    quat_from_yaw_np,
    quat_inv_np,
    quat_mul_np,
    quat_normalize_np,
    tilt_rotation_from_up_np,
)
from supermimic.envs.footstep_sampler import (
    FOOTSTEP_CMD_DIM,
    FOOTSTEP_CMD_SCALE,
    FootstepStepTargets,
    build_footstep_goal_tensor,
    encode_g_step_torch,
    fk_sole_centers_and_yaw,
)
from supermimic.eval.benchmark import load_policy_from_checkpoint
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.planner import (
    DS_CANONICAL_U2,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_UPPER_BODY_RADIUS,
    DynamicObstacleTube,
    FootstepTarget,
    HierarchicalFootstepPlanner,
    compute_manipulation_terminal_stance,
    encode_g_step_local_np,
    encode_g_step_np,
    local_to_world_pose_np,
    world_to_local_pose_np,
    wrap_to_pi_np,
)
from supermimic.policy.nets import FootstepWalkPolicy

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- Helpers


def _make_dummy_deploy_config() -> DeployConfig:
    base = deploy_export._base_config_cpu(lock_waist=False)
    return DeployConfig(
        joint_names=list(base["joint_names"]),
        default_joint_pos=np.asarray(base["default_joint_pos"], dtype=np.float64),
        action_scale=np.asarray(base["action_scale"], dtype=np.float64),
        kp=np.asarray(base["kp"], dtype=np.float64),
        kd=np.asarray(base["kd"], dtype=np.float64),
        effort_limit=np.asarray(base["effort_limit"], dtype=np.float64),
        joint_lower=np.asarray(base["joint_lower"], dtype=np.float64),
        joint_upper=np.asarray(base["joint_upper"], dtype=np.float64),
        velocity_limit=np.asarray(base["velocity_limit"], dtype=np.float64),
        soft_limit_factor=float(base["soft_limit_factor"]),
        control_dt=float(base["control_dt"]),
        footstep_walk=True,
        elbow_soft_upper=1.30,
    )


def _solve_g1_dual_leg_ik_np(
    p_pelvis: np.ndarray,
    q_pelvis: np.ndarray,
    p_left_sole: np.ndarray,
    q_left_ank: np.ndarray,
    p_right_sole: np.ndarray,
    q_right_ank: np.ndarray,
    q_init_29: np.ndarray | None = None,
    n_iter: int = 10,
) -> np.ndarray:
    """Fast 6-DoF damped-least-squares IK per G1 leg -> full 29-DoF joint vector."""
    q29 = DEFAULT_JOINT_POS_29.copy() if q_init_29 is None else np.asarray(q_init_29, dtype=np.float64).copy()
    q_leg = q29[:12].copy()
    ql_des = quat_normalize_np(q_left_ank)
    qr_des = quat_normalize_np(q_right_ank)
    eye6 = np.eye(6, dtype=np.float64)

    for _ in range(n_iter):
        fk = g1_leg_fk_np(q_leg, root_pos=p_pelvis, root_quat=q_pelvis)
        j_lin_l, j_lin_r = g1_leg_jacobian_np(q_leg, root_quat=q_pelvis)

        for sl, p_cur, q_cur, p_des, q_des, j_lin in (
            (slice(0, 6), fk["left_sole_pos"], fk["left_ankle_quat"], p_left_sole, ql_des, j_lin_l),
            (slice(6, 12), fk["right_sole_pos"], fk["right_ankle_quat"], p_right_sole, qr_des, j_lin_r),
        ):
            e_pos = p_des - p_cur
            q_err = quat_mul_np(q_des, quat_inv_np(q_cur))
            if q_err[0] < 0.0:
                q_err = -q_err
            e_rot = 2.0 * q_err[1:4]
            err6 = np.concatenate([e_pos, e_rot], axis=0)
            if float(np.linalg.norm(err6)) < 1e-7:
                continue
            j_ang = fk["leg_axis_w"][sl, :].T  # (3, 6)
            j6 = np.vstack([j_lin, j_ang])      # (6, 6)
            dq_step = j6.T @ np.linalg.solve(j6 @ j6.T + 1e-4 * eye6, err6)
            q_leg[sl] = q_leg[sl] + np.clip(dq_step, -0.35, 0.35)
            q_leg[sl.start + 3] = max(0.08, float(q_leg[sl.start + 3]))  # keep positive human knee bend

    q29[:12] = q_leg
    return q29


# --------------------------------------------------------------------------- Test 0: Pure-NumPy Runtime Isolation


def test_deploy_core_zero_torch_mjlab_imports() -> None:
    """Verify ``supermimic.deploy.core`` runs in a pure-NumPy/SciPy environment with zero torch/mjlab/mujoco."""
    code = r"""
import sys
for mod in ("torch", "mjlab", "mujoco"):
    sys.modules[mod] = None

import numpy as np
from supermimic.deploy.core import DeployConfig, DeployCore, FootstepGoalSource, FOOTSTEP_GOAL_DIM, SafetyCfg

cfg = DeployConfig(
    joint_names=[f"j{i}" for i in range(29)],
    default_joint_pos=np.zeros(29),
    action_scale=np.full(29, 0.25),
    kp=np.full(29, 40.0),
    kd=np.full(29, 2.5),
    effort_limit=np.full(29, 80.0),
    joint_lower=np.full(29, -2.5),
    joint_upper=np.full(29, 2.5),
    velocity_limit=np.full(29, 30.0),
    footstep_walk=True,
)
assert cfg.obs_history == 15 and cfg.goal_dim == FOOTSTEP_GOAL_DIM == 17
src = FootstepGoalSource(cfg)
src.set_manipulation_goal(np.array([0.85, 0.0]), 0.0)
core = DeployCore(cfg, lambda o, g: np.zeros(29), src, SafetyCfg(max_tilt_err=1.0, max_vel_frac=10.0))
sr = core.step(np.zeros(29), np.zeros(29), np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
assert sr.g_step is not None and sr.g_step.shape == (17,) and sr.cmd_vel is None
assert sr.abort is None
for mod in ("torch", "mjlab", "mujoco"):
    assert sys.modules.get(mod) is None
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# --------------------------------------------------------------------------- Test 1: Bit-Exact PyTorch vs NumPy Parity


def test_pytorch_vs_numpy_fk_frame_and_g_step_parity() -> None:
    """Test 1: Verify PyTorch ``footstep_sampler`` FK & 17-D ``g_step`` match ``StanceStateEstimator`` & ``planner`` to < 1e-5."""
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)

    fk = G1Kinematics(load_g1_model(), device="cpu")
    n_batch = 128

    # Random 3D pelvis positions, random roll/pitch tilts up to +-0.30 rad + full [-pi, pi] yaw, and random 29-DoF joints
    root_pos_np = rng.uniform([-1.5, -1.5, 0.65], [1.5, 1.5, 0.85], size=(n_batch, 3))
    rolls = rng.uniform(-0.30, 0.30, size=n_batch)
    pitches = rng.uniform(-0.30, 0.30, size=n_batch)
    yaws = rng.uniform(-math.pi, math.pi, size=n_batch)
    q_roll = quat_from_angle_axis_np(rolls, np.broadcast_to([1.0, 0.0, 0.0], (n_batch, 3)))
    q_pitch = quat_from_angle_axis_np(pitches, np.broadcast_to([0.0, 1.0, 0.0], (n_batch, 3)))
    q_yaw = quat_from_yaw_np(yaws)
    root_quat_np = quat_normalize_np(quat_mul_np(q_yaw, quat_mul_np(q_pitch, q_roll)))

    q_joints_np = DEFAULT_JOINT_POS_29[None, :] + rng.uniform(-0.35, 0.35, size=(n_batch, 29))
    q_joints_np[:, 3] = np.clip(q_joints_np[:, 3], 0.12, 1.35)
    q_joints_np[:, 9] = np.clip(q_joints_np[:, 9], 0.12, 1.35)

    state_np = np.zeros((n_batch, 71), dtype=np.float32)
    state_np[:, 0:3] = root_pos_np.astype(np.float32)
    state_np[:, 3:7] = root_quat_np.astype(np.float32)
    state_np[:, 7:36] = q_joints_np.astype(np.float32)
    state_np[:, 36:71] = rng.normal(0.0, 0.25, size=(n_batch, 35)).astype(np.float32)
    state_t = torch.from_numpy(state_np)

    # 1a. Sole centers & heading yaws parity: footstep_sampler (fp32 PyTorch) vs stance_estimator (NumPy)
    p_l_t, psi_l_t, p_r_t, psi_r_t = fk_sole_centers_and_yaw(state_t, fk)
    fk_np = g1_leg_fk_np(
        state_np[:, 7:36].astype(np.float64),
        root_pos=state_np[:, 0:3].astype(np.float64),
        root_quat=state_np[:, 3:7].astype(np.float64),
    )

    assert float(np.max(np.abs(p_l_t.numpy() - fk_np["left_sole_pos"]))) < 1e-5
    assert float(np.max(np.abs(p_r_t.numpy() - fk_np["right_sole_pos"]))) < 1e-5
    dyaw_l = np.abs(wrap_to_pi_np(psi_l_t.numpy().astype(np.float64) - fk_np["left_yaw"]))
    dyaw_r = np.abs(wrap_to_pi_np(psi_r_t.numpy().astype(np.float64) - fk_np["right_yaw"]))
    assert float(np.max(dyaw_l)) < 1e-5
    assert float(np.max(dyaw_r)) < 1e-5

    # 1b. Exact 17-D g_step parity across L-swing (0), R-swing (1), and DS-stop (2)
    modes_np = np.array([i % 3 for i in range(n_batch)], dtype=np.int64)
    e_mode_np = np.eye(3, dtype=np.float64)[modes_np]
    phi_np = rng.uniform(0.0, 1.0, size=n_batch).astype(np.float32)
    t_step_np = rng.uniform(0.30, 0.55, size=n_batch).astype(np.float32)
    t_rem_np = ((1.0 - phi_np) * t_step_np).astype(np.float32)
    p1_np = (root_pos_np + rng.uniform([-0.25, -0.35, -0.78], [0.40, 0.35, -0.70], size=(n_batch, 3))).astype(np.float32)
    psi1_np = rng.uniform(-math.pi, math.pi, size=n_batch).astype(np.float32)
    p2_np = (p1_np + rng.uniform([-0.20, -0.30, -0.04], [0.38, 0.30, 0.04], size=(n_batch, 3))).astype(np.float32)
    psi2_np = rng.uniform(-math.pi, math.pi, size=n_batch).astype(np.float32)
    stop2_np = rng.choice([0.0, 1.0], size=n_batch).astype(np.float32)

    targets_t = FootstepStepTargets(
        mode=torch.from_numpy(modes_np),
        p0_w=torch.zeros(n_batch, 3, dtype=torch.float32),
        psi0_w=torch.zeros(n_batch, dtype=torch.float32),
        p1_w=torch.from_numpy(p1_np),
        psi1_w=torch.from_numpy(psi1_np),
        phi=torch.from_numpy(phi_np),
        t_rem=torch.from_numpy(t_rem_np),
        p2_w=torch.from_numpy(p2_np),
        psi2_w=torch.from_numpy(psi2_np),
        stop_flag_2=torch.from_numpy(stop2_np),
        t2_dur=torch.full((n_batch,), 0.42, dtype=torch.float32),
    )

    _gt_kwargs = (
        {"use_target_dz": False}
        if "use_target_dz" in inspect.signature(build_footstep_goal_tensor).parameters
        else {}
    )
    g_torch = build_footstep_goal_tensor(state_t, targets_t, fk, **_gt_kwargs).numpy()

    g_est_np = build_footstep_goal_np(
        state_np[:, 7:36].astype(np.float64),
        state_np[:, 0:3].astype(np.float64),
        state_np[:, 3:7].astype(np.float64),
        e_mode_np,
        p1_np.astype(np.float64),
        psi1_np.astype(np.float64),
        phi_np.astype(np.float64),
        t_step_np.astype(np.float64),
        p2_np.astype(np.float64),
        psi2_np.astype(np.float64),
        stop2_np.astype(np.float64),
    )

    right_is_stance = modes_np == MODE_L_SWING
    p_st_np = np.where(right_is_stance[:, None], fk_np["right_sole_pos"], fk_np["left_sole_pos"])
    psi_st_np = np.where(right_is_stance, fk_np["right_yaw"], fk_np["left_yaw"])
    g_planner_np = encode_g_step_np(
        modes_np,
        p_st_np,
        psi_st_np,
        p1_np.astype(np.float64),
        psi1_np.astype(np.float64),
        phi=phi_np.astype(np.float64),
        T_1=t_step_np.astype(np.float64),
        p_u2=p2_np.astype(np.float64),
        psi_u2=psi2_np.astype(np.float64),
        stop_flag_2=stop2_np.astype(np.float64),
        ds_canonical_u2=True,
    )
    g_encode_torch = encode_g_step_torch(
        torch.from_numpy(modes_np),
        torch.from_numpy(p_st_np.astype(np.float32)),
        torch.from_numpy(psi_st_np.astype(np.float32)),
        torch.from_numpy(p1_np),
        torch.from_numpy(psi1_np),
        torch.from_numpy(phi_np),
        torch.from_numpy(t_rem_np),
        torch.from_numpy(p2_np),
        torch.from_numpy(psi2_np),
        torch.from_numpy(stop2_np),
    ).numpy()

    assert g_torch.shape == (n_batch, FOOTSTEP_CMD_DIM) == (n_batch, 17)
    assert float(np.max(np.abs(g_torch - g_est_np))) < 1e-5
    assert float(np.max(np.abs(g_torch - g_planner_np))) < 1e-5
    assert float(np.max(np.abs(g_encode_torch - g_planner_np))) < 1e-5
    assert float(np.max(np.abs(g_est_np - g_planner_np))) < 1e-12

    # 1c. StanceStateEstimator.update() live relative swing-in-stance pose under 3D pelvis tilts vs PyTorch FK
    for i in range(24):
        st_foot = FOOT_RIGHT if modes_np[i] == MODE_L_SWING else FOOT_LEFT
        est = StanceStateEstimator()
        est.reset(stance_foot=st_foot)
        q_unit = state_np[i, 3:7].astype(np.float64)
        q_unit = q_unit / np.linalg.norm(q_unit)
        acc_b = quat_apply_inverse_np(q_unit, np.array([0.0, 0.0, GRAVITY]))
        mg = G1_TOTAL_MASS * GRAVITY
        f_l = np.array([0.0, 0.0, mg if st_foot == FOOT_LEFT else 0.0])
        f_r = np.array([0.0, 0.0, mg if st_foot == FOOT_RIGHT else 0.0])
        tau_eq = compute_static_leg_torque_np(state_np[i, 7:19].astype(np.float64), f_l, f_r, root_quat=q_unit)
        out_est = est.update(
            state_np[i, 7:36].astype(np.float64),
            np.zeros(29, dtype=np.float64),
            tau_est=tau_eq,
            quat_wxyz=q_unit,
            gyro_b=np.zeros(3, dtype=np.float64),
            acc_b=acc_b,
            dt=0.02,
            allow_stance_switch=False,
        )
        p_st_i = p_r_t[i].double().numpy() if st_foot == FOOT_RIGHT else p_l_t[i].double().numpy()
        psi_st_i = float(psi_r_t[i].item()) if st_foot == FOOT_RIGHT else float(psi_l_t[i].item())
        p_sw_i = p_l_t[i].double().numpy() if st_foot == FOOT_RIGHT else p_r_t[i].double().numpy()
        psi_sw_i = float(psi_l_t[i].item()) if st_foot == FOOT_RIGHT else float(psi_r_t[i].item())
        dp_ref, dpsi_ref = world_to_local_pose_np(p_sw_i, psi_sw_i, p_st_i, psi_st_i)
        assert float(np.max(np.abs(out_est.swing_pos_in_stance - dp_ref))) < 1e-5
        assert abs(float(wrap_to_pi_np(out_est.swing_yaw_in_stance - float(dpsi_ref)))) < 1e-5


# --------------------------------------------------------------------------- Test 2: ONNX Export & DeployCore Parity


def test_footstep_walk_onnx_export_and_deploy_core_parity(tmp_path: Path) -> None:
    """Test 2: Synthetic ``footstep_walk`` ckpt -> ``export.py`` ONNX (IR<=9, no aux_contact) -> ``DeployCore`` parity < 1e-5."""
    torch.manual_seed(7)
    rng = np.random.default_rng(7)

    tcfg = TrainConfig(footstep_walk=True, device="cpu")
    assert tcfg.footstep_walk is True
    assert tcfg.policy.footstep_walk is True
    assert tcfg.policy.history == 15
    assert tcfg.policy.goal_dim == 17
    assert tuple(tcfg.policy.cmd_term_scale) == FOOTSTEP_CMD_SCALE

    policy = FootstepWalkPolicy(tcfg.policy).eval()
    # Boost last decoder layer slightly so random rollouts produce large non-trivial actions (~O(1))
    with torch.no_grad():
        for p in policy.aux_contact_head.parameters():
            p.normal_(0.0, 0.5)
        policy.decoder.mlp.net[-1].weight.mul_(15.0)
        policy.decoder.mlp.net[-1].bias.normal_(0.0, 0.15)

    ckpt_path = tmp_path / "footstep_walk_synth.pt"
    torch.save(
        {
            "iteration": 120,
            "policy": policy.state_dict(),
            "config": dataclasses.asdict(tcfg),
        },
        ckpt_path,
    )

    # Verify load_policy_from_checkpoint round-trips FootstepWalkPolicy cleanly on CPU
    loaded_pol, loaded_cfg = load_policy_from_checkpoint(ckpt_path, "cpu")
    assert loaded_pol.cfg.footstep_walk is True and loaded_pol.cfg.goal_dim == 17
    assert loaded_cfg["footstep_walk"] is True

    out_dir = tmp_path / "export_bundle"
    deploy_export.config(
        ckpts=(str(ckpt_path),),
        device="cpu",
        out_root=out_dir,
        deploy_table=None,
    )
    tag = deploy_export.ckpt_tag(str(ckpt_path))
    cfg_path = out_dir / tag / "deploy_config.json"
    assert cfg_path.exists()
    raw_cfg = json.loads(cfg_path.read_text())
    assert raw_cfg["footstep_walk"] is True
    assert raw_cfg["free_walk"] is False
    assert raw_cfg["omni_walk"] is False
    assert raw_cfg["obs_history"] == 15
    assert raw_cfg["obs_dim"] == 1395
    assert raw_cfg["goal_dim"] == 17
    assert raw_cfg["elbow_soft_upper"] == pytest.approx(1.30)

    onnx_res = deploy_export.onnx(
        ckpts=(str(ckpt_path),),
        out_root=out_dir,
        deploy_table=None,
        allow_reference_fallback=True,
    )
    info = onnx_res[tag]
    onnx_path = Path(info["path"])
    assert onnx_path.exists()
    assert info["footstep_walk"] is True
    assert info["free_walk"] is False
    assert info["omni_walk"] is False
    assert info["ir_version"] <= 9
    assert info["inputs"] == [("obs", [1, 1395], 1), ("goal", [1, 17], 1)]
    assert info["outputs"] == [("action", [1, 29], 1)]
    assert info["random"]["max_abs_diff"] < 1e-5

    # Inspect raw ONNX protobuf directly: IR <= 9 and ZERO aux_contact_head leakage anywhere
    onnx_model = onnx_lib.load(str(onnx_path))
    onnx_lib.checker.check_model(onnx_model)
    assert onnx_model.ir_version <= 9
    init_names = [t.name for t in onnx_model.graph.initializer]
    node_names = [n.name for n in onnx_model.graph.node]
    assert not any("aux_contact" in name for name in init_names + node_names)

    # Step-by-step parity: DeployCore + FootstepGoalSource + OnnxPolicy vs PyTorch FootstepWalkPolicy
    dcfg = DeployConfig.load(cfg_path)
    assert dcfg.footstep_walk is True
    assert not dcfg.free_walk and not dcfg.omni_walk
    assert dcfg.obs_history == OMNI_HISTORY == 15
    assert dcfg.goal_dim == FOOTSTEP_GOAL_DIM == 17

    onnx_pol = OnnxPolicy(onnx_path, threads=1)
    src = FootstepGoalSource(dcfg, enable_mid_swing_lock=True, enable_slip_compensation=True)
    seen_obs_goal: list[tuple[np.ndarray, np.ndarray]] = []

    def wrapped_pol(o: np.ndarray, g: np.ndarray) -> np.ndarray:
        seen_obs_goal.append((o.copy(), g.copy()))
        return onnx_pol(o, g)

    nosafe = SafetyCfg(clamp_soft_limits=False, clamp_torque=False, max_tilt_err=1.2, max_vel_frac=10.0)
    core = DeployCore(dcfg, wrapped_pol, src, nosafe)
    assert core.is_footstep_mode is True
    assert core.is_vel_mode is False

    # Build a 45-step trajectory exercising L-swing, R-swing, and DS-stop with evolving joint & IMU states
    script_g_steps: list[np.ndarray] = []
    for k in range(15):
        phi = k / 15.0
        script_g_steps.append(
            encode_g_step_local_np(
                MODE_L_SWING,
                np.array([0.28, 0.24, 0.0]),
                0.12,
                phi=phi,
                T_1=0.40,
                u2_pos=np.array([0.26, -0.24, 0.0]),
                u2_yaw=-0.06,
                stop_flag_2=0.0,
            )
        )
    for k in range(15):
        phi = k / 15.0
        script_g_steps.append(
            encode_g_step_local_np(
                MODE_R_SWING,
                np.array([0.26, -0.24, 0.0]),
                -0.06,
                phi=phi,
                T_1=0.42,
                u2_pos=np.array([0.0, 0.24, 0.0]),
                u2_yaw=0.0,
                stop_flag_2=1.0,
            )
        )
    for _ in range(15):
        script_g_steps.append(
            encode_g_step_local_np(
                MODE_DS_STOP,
                np.array([0.0, -0.24, 0.0]),
                0.0,
                phi=1.0,
                T_1=0.0,
            )
        )

    hist_buf: np.ndarray | None = None
    last_act_torch = np.zeros(29, dtype=np.float64)
    max_obs_diff = 0.0
    max_goal_diff = 0.0
    max_act_diff = 0.0
    max_qt_diff = 0.0

    for t, g_in in enumerate(script_g_steps):
        q = dcfg.default_joint_pos + rng.normal(0.0, 0.08, size=29)
        dq = rng.normal(0.0, 0.4, size=29)
        gyro = rng.normal(0.0, 0.25, size=3)
        quat = quat_normalize_np(np.array([1.0, 0.03 * math.sin(0.2 * t), -0.02 * math.cos(0.15 * t), 0.1 * math.sin(0.1 * t)]))

        sr = core.step(q, dq, gyro, quat, advance=True, g_step=g_in)
        assert sr.abort is None
        assert sr.cmd_vel is None
        assert sr.g_step is not None and sr.g_step.shape == (17,)

        # Reference PyTorch observation & action
        pg = quat_apply_inverse_np(quat, np.array([0.0, 0.0, -1.0]))
        frame_93 = np.concatenate([q - dcfg.default_joint_pos, dq, gyro, pg, last_act_torch])
        hist_buf = np.repeat(frame_93[None, :], 15, axis=0) if hist_buf is None else np.concatenate([hist_buf[1:], frame_93[None, :]], axis=0)
        parts, off = [], 0
        for _, dim in OBS_TERMS:
            parts.append(hist_buf[:, off : off + dim].reshape(-1))
            off += dim
        obs_ref = np.concatenate(parts).astype(np.float32)
        g_ref = g_in.astype(np.float32)

        with torch.no_grad():
            act_torch = loaded_pol(torch.from_numpy(obs_ref[None, :]), torch.from_numpy(g_ref[None, :]))[0].double().numpy()

        qt_torch = act_torch * dcfg.action_scale + dcfg.default_joint_pos
        last_act_torch = sr.action.copy()

        obs_core, goal_core = seen_obs_goal[-1]
        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(obs_core - obs_ref))))
        max_goal_diff = max(max_goal_diff, float(np.max(np.abs(goal_core - g_ref))))
        max_act_diff = max(max_act_diff, float(np.max(np.abs(sr.action - act_torch))))
        max_qt_diff = max(max_qt_diff, float(np.max(np.abs(sr.q_target - qt_torch))))

    assert max_obs_diff < 1e-6, f"obs history parity diff={max_obs_diff}"
    assert max_goal_diff < 1e-6, f"g_step parity diff={max_goal_diff}"
    assert max_act_diff < 1e-5, f"PyTorch vs DeployCore ONNX action diff={max_act_diff}"
    assert max_qt_diff < 1e-5, f"q_target parity diff={max_qt_diff}"

    # Verify mid-swing phi > 0.70 strict hardware freeze inside FootstepGoalSource
    core.reset(0)
    q0 = dcfg.default_joint_pos.copy()
    dq0 = np.zeros(29)
    gyro0 = np.zeros(3)
    quat0 = np.array([1.0, 0.0, 0.0, 0.0])

    g_early = encode_g_step_local_np(
        MODE_L_SWING,
        np.array([0.28, 0.24, 0.0]),
        0.10,
        phi=0.35,
        T_1=0.42,
        u2_pos=np.array([0.26, -0.24, 0.0]),
        u2_yaw=0.0,
    )
    sr_early = core.step(q0, dq0, gyro0, quat0, g_step=g_early)
    locked_u1 = sr_early.g_step[3:8].copy()

    # Attempt an illegal late-swing target jump in u_1 at phi = 0.78 (> 0.70) while updating u_2!
    g_late_jump = encode_g_step_local_np(
        MODE_L_SWING,
        np.array([-0.15, 0.36, 0.04]),
        -0.40,
        phi=0.78,
        T_1=0.42,
        u2_pos=np.array([0.34, -0.26, 0.0]),
        u2_yaw=0.22,
        stop_flag_2=1.0,
    )
    sr_late = core.step(q0, dq0, gyro0, quat0, g_step=g_late_jump)
    np.testing.assert_allclose(sr_late.g_step[3:8], locked_u1, atol=1e-12)
    # Meanwhile timing [8:11] and lookahead u_2 [11:17] MUST reflect phi=0.78 and the updated u_2!
    assert sr_late.g_step[8] == pytest.approx(math.sin(math.pi * 0.78), abs=1e-6)
    np.testing.assert_allclose(sr_late.g_step[11:14], [0.34, -0.26, 0.0], atol=1e-6)
    assert sr_late.g_step[16] == pytest.approx(1.0)

    # Verify scripted footstep queue deterministic convergence to DS-stop
    src_q = FootstepGoalSource(dcfg)
    src_q.set_footstep_queue(
        [
            FootstepTarget(FOOT_RIGHT, np.array([0.22, -0.12, 0.0]), 0.0, step_duration=0.32, ds_duration=0.02),
            FootstepTarget(FOOT_LEFT, np.array([0.22, 0.12, 0.0]), 0.0, step_duration=0.32, ds_duration=0.02, is_stop=True),
        ]
    )
    core_q = DeployCore(dcfg, onnx_pol, src_q, SafetyCfg())
    reached_done = False
    for _ in range(60):
        sr_q = core_q.step(q0, dq0, gyro0, quat0, advance=True)
        assert sr_q.abort is None
        if sr_q.done:
            reached_done = True
            np.testing.assert_allclose(sr_q.g_step[:3], [0.0, 0.0, 1.0])
            np.testing.assert_allclose(sr_q.g_step[11:17], DS_CANONICAL_U2)
            break
    assert reached_done, "Scripted footstep queue did not converge to DS-stop"

    # Verify tilt guard and world-vertical yaw-rate spin-out guard
    core_guard = DeployCore(dcfg, onnx_pol, FootstepGoalSource(dcfg), SafetyCfg(max_tilt_err=0.35, max_yaw_err=3.0, max_yaw_err_s=0.20))
    q_tilted = quat_from_angle_axis_np(0.50, np.array([0.0, 1.0, 0.0]))
    sr_tilt = core_guard.step(q0, dq0, gyro0, q_tilted)
    assert sr_tilt.abort is not None and "tilt" in sr_tilt.abort.lower()

    core_guard.reset(0)
    spin_abort = None
    for _ in range(15):
        sr_spin = core_guard.step(q0, dq0, np.array([0.0, 0.0, 4.5]), quat0)
        if sr_spin.abort is not None:
            spin_abort = sr_spin.abort
            break
    assert spin_abort is not None and "yaw" in spin_abort.lower()


# --------------------------------------------------------------------------- Test 3: Closed-Loop Obstacle + Dorsal-IMU Slip E2E


def _run_closed_loop_walk_sim(
    dcfg: DeployConfig,
    onnx_pol: OnnxPolicy,
    *,
    use_dorsal_imu: bool,
    enable_slip_comp: bool,
    use_visual_reproj: bool,
    yaw_slip_per_step_rad: float = math.radians(3.2),
    floor_pitch_rad: float = math.radians(3.0),
) -> dict:
    """Closed-loop 29-DoF IK + 3D-LIPM + 1 kHz Dorsal-IMU simulation through FootstepGoalSource -> DeployCore."""
    planner = HierarchicalFootstepPlanner(pos_stop_tol=0.035, yaw_stop_tol=math.radians(4.0))
    src = FootstepGoalSource(
        dcfg,
        planner=planner,
        enable_slip_compensation=enable_slip_comp,
        enable_mid_swing_lock=True,
        initial_stance_foot=FOOT_LEFT,
        initial_stance_pos_xy=(0.0, 0.12),
        initial_stance_yaw=0.0,
    )
    core = DeployCore(
        dcfg,
        onnx_pol,
        src,
        SafetyCfg(max_tilt_err=0.45, max_vel_frac=10.0),
    )

    # True manipulation object pose vs drifted initial FAST-LIO2 estimate
    true_obj_pos = np.array([2.15, 0.12, 0.0], dtype=np.float64)
    true_obj_yaw = math.radians(6.0)
    lio_obj_pos = np.array([2.29, -0.01, 0.0], dtype=np.float64) if use_visual_reproj else true_obj_pos.copy()
    lio_obj_yaw = math.radians(13.0) if use_visual_reproj else true_obj_yaw

    true_term = compute_manipulation_terminal_stance(
        true_obj_pos[:2],
        true_obj_yaw,
        approach_pos_xy=np.array([0.0, 0.0]),
    )
    if use_visual_reproj:
        src.set_manipulation_goal(lio_obj_pos[:2], lio_obj_yaw, approach_pos_xy=np.array([0.0, 0.0]))
    else:
        src.set_terminal_stance(true_term.p_left, true_term.psi_left, true_term.p_right, true_term.psi_right)

    # Crossing dynamic pedestrian obstacle cutting across corridor at x = 0.98 m
    ped = DynamicObstacleTube(
        pos_xy=np.array([0.98, -0.60]),
        vel_xy=np.array([0.0, 0.52]),
        radius=0.20,
        sigma_v=0.03,
        t0=0.0,
        height=1.70,
    )
    src.set_obstacles([ped])

    # Ground slope rotation (3.0 deg pitch) + ankle backlash bias on encoder FK when testing Mode B tilt leveling
    q_floor_slope = quat_from_angle_axis_np(floor_pitch_rad, np.array([0.0, 1.0, 0.0]))

    def ground_z(xy: np.ndarray) -> float:
        # Plane normal R_y(theta)[0,0,1] = [sin(theta), 0, cos(theta)] -> z(x) = -tan(theta) * x
        return -math.tan(floor_pitch_rad) * float(xy[0])

    # True physical world state of G1 soles & 3D-LIPM CoM
    p_L_w = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    psi_L_w = 0.0
    p_R_w = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    psi_R_w = 0.0
    p_com_xy = np.array([0.0, 0.0], dtype=np.float64)
    v_com_xy = np.array([0.0, 0.0], dtype=np.float64)
    psi_pelvis = 0.0

    q_prev = dcfg.default_joint_pos.copy()
    swing_start_L = p_L_w.copy()
    swing_start_yaw_L = psi_L_w
    swing_start_R = p_R_w.copy()
    swing_start_yaw_R = psi_R_w
    prev_mode = MODE_DS_STOP

    dt = dcfg.control_dt  # 0.02 s (50 Hz)
    imu_substeps = 20     # 1 kHz dorsal IMU (0.001 s)
    dt_imu = dt / imu_substeps
    seq_imu = 0

    anchor_sources_seen: set[str] = set()
    saw_dorsal_active = False
    saw_slip_tracked = False
    scuff_injected = False
    u1_frozen_ref: np.ndarray | None = None
    min_foot_obs_clearance = float("inf")
    min_body_obs_clearance = float("inf")
    converged_sr = None

    for tick in range(560):
        t_now = tick * dt
        cur_mode = src.active_mode
        cur_phi = src.phi

        # Determine active physical stance & swing foot
        if cur_mode == MODE_L_SWING:
            st_foot = FOOT_RIGHT
            p_st_w, psi_st_w = p_R_w, psi_R_w
        else:
            st_foot = FOOT_LEFT
            p_st_w, psi_st_w = p_L_w, psi_L_w

        # Inject physical torsional yaw slip on stance sole during mid-stance pushoff (phi in [0.10, 0.50])
        slip_rate = 0.0
        if cur_mode in (MODE_L_SWING, MODE_R_SWING) and 0.10 <= cur_phi < 0.50 and abs(yaw_slip_per_step_rad) > 0.0:
            slip_window_s = 0.40 * max(src.current_step_dur, 0.32)
            slip_rate = yaw_slip_per_step_rad / slip_window_s  # ~0.33 rad/s > 0.15 rad/s ZUPT deadzone!
            if st_foot == FOOT_LEFT:
                psi_L_w = float(wrap_to_pi_np(psi_L_w + slip_rate * dt))
                psi_st_w = psi_L_w
            else:
                psi_R_w = float(wrap_to_pi_np(psi_R_w + slip_rate * dt))
                psi_st_w = psi_R_w

        # Solve 29-DoF G1 leg IK for current physical foot & pelvis poses on sloped floor
        psi_pelvis = float(wrap_to_pi_np(0.5 * (psi_L_w + psi_R_w)))
        p_pelvis = np.array(
            [p_com_xy[0], p_com_xy[1], 0.5 * (ground_z(p_L_w[:2]) + ground_z(p_R_w[:2])) + 0.757],
            dtype=np.float64,
        )
        q_pelvis = quat_from_yaw_np(psi_pelvis)
        q_L_true = quat_mul_np(q_floor_slope, quat_from_yaw_np(psi_L_w))
        q_R_true = quat_mul_np(q_floor_slope, quat_from_yaw_np(psi_R_w))

        p_L_3d = np.array([p_L_w[0], p_L_w[1], p_L_w[2] + ground_z(p_L_w[:2])], dtype=np.float64)
        p_R_3d = np.array([p_R_w[0], p_R_w[1], p_R_w[2] + ground_z(p_R_w[:2])], dtype=np.float64)
        q_cur = _solve_g1_dual_leg_ik_np(p_pelvis, q_pelvis, p_L_3d, q_L_true, p_R_3d, q_R_true, q_init_29=q_prev)
        dq_cur = np.clip((q_cur - q_prev) / dt, -8.0, 8.0) if tick > 0 else np.zeros(29, dtype=np.float64)
        q_prev = q_cur.copy()

        # Physical ground contact GRFs from true sole height: airborne foot = 0 N, grounded = 327 N (or 163.5 N each in DS)!
        mg = G1_TOTAL_MASS * GRAVITY
        l_grounded = p_L_w[2] <= 1e-4
        r_grounded = p_R_w[2] <= 1e-4
        if l_grounded and r_grounded:
            f_l_w, f_r_w = np.array([0.0, 0.0, 0.5 * mg]), np.array([0.0, 0.0, 0.5 * mg])
        elif l_grounded:
            f_l_w, f_r_w = np.array([0.0, 0.0, mg]), np.zeros(3)
        else:
            f_l_w, f_r_w = np.zeros(3), np.array([0.0, 0.0, mg])
        tau_eq = compute_static_leg_torque_np(q_cur[:12], f_l_w, f_r_w, root_quat=q_pelvis)

        # Simulate 1 kHz dorsal-foot 6-axis MEMS IMU stream (20 x 1 ms sub-ticks)
        if use_dorsal_imu:
            t1_swing = max(src.current_step_dur, 0.32)
            for m_sub in range(imu_substeps):
                seq_imu += 1
                sub_frac = (m_sub + 0.5) / imu_substeps
                phi_sub = min(1.0, cur_phi + sub_frac * (dt / t1_swing))
                ts_ns = int((t_now + (m_sub + 1) * dt_imu) * 1e9)
                t_rx = t_now + (m_sub + 1) * dt_imu

                # Physically consistent swing-foot pitch oscillation + swing accel (> 1.5 m/s^2 above 1g so non-ZUPT)
                sw_pitch = 0.14 * math.sin(2.0 * math.pi * phi_sub)
                sw_omega_y = (2.0 * math.pi / t1_swing) * 0.14 * math.cos(2.0 * math.pi * phi_sub)
                q_sw_pitch = quat_from_angle_axis_np(sw_pitch, np.array([0.0, 1.0, 0.0]))

                acc_rest_L = quat_apply_inverse_np(q_L_true, np.array([0.0, 0.0, GRAVITY]))
                acc_rest_R = quat_apply_inverse_np(q_R_true, np.array([0.0, 0.0, GRAVITY]))
                u_up_L = acc_rest_L / np.linalg.norm(acc_rest_L)
                u_up_R = acc_rest_R / np.linalg.norm(acc_rest_R)

                if l_grounded and r_grounded:
                    gyro_L, acc_L = u_up_L * (slip_rate if st_foot == FOOT_LEFT else 0.0), acc_rest_L
                    gyro_R, acc_R = u_up_R * (slip_rate if st_foot == FOOT_RIGHT else 0.0), acc_rest_R
                elif l_grounded:
                    gyro_L = u_up_L * slip_rate
                    acc_L = acc_rest_L
                    q_R_dyn = quat_mul_np(q_R_true, q_sw_pitch)
                    gyro_R = np.array([0.0, sw_omega_y, 0.0])
                    acc_R = quat_apply_inverse_np(q_R_dyn, np.array([0.0, 0.0, GRAVITY])) + np.array([2.5, 0.0, 2.0])
                    # Inject a sharp 24 m/s^2 mid-swing toe-scuff shock spike on unloaded Right swing foot!
                    if 0.42 <= cur_phi <= 0.46 and m_sub < 4:
                        acc_R = acc_R + np.array([-18.0, 0.0, 16.0])
                        scuff_injected = True
                else:
                    gyro_R = u_up_R * slip_rate
                    acc_R = acc_rest_R
                    q_L_dyn = quat_mul_np(q_L_true, q_sw_pitch)
                    gyro_L = np.array([0.0, sw_omega_y, 0.0])
                    acc_L = quat_apply_inverse_np(q_L_dyn, np.array([0.0, 0.0, GRAVITY])) + np.array([2.5, 0.0, 2.0])

                src.ingest_foot_imu(FOOT_LEFT, gyro_L, acc_L, dt=dt_imu, t_rx=t_rx, timestamp_ns=ts_ns, seq=seq_imu)
                src.ingest_foot_imu(FOOT_RIGHT, gyro_R, acc_R, dt=dt_imu, t_rx=t_rx, timestamp_ns=ts_ns, seq=seq_imu)

        # Ego-centric D435i visual object measurement relative to physical stance foot (with near-foot blind spot)
        vis_rel = None
        vis_valid = False
        if use_visual_reproj:
            dist_to_foothold = max(
                0.0,
                float(math.hypot(float(true_obj_pos[0] - p_st_w[0]), float(true_obj_pos[1] - p_st_w[1]))) - 0.44,
            )
            if dist_to_foothold > 0.35 and "blind_spot_fk" not in anchor_sources_seen:
                vis_rel = world_to_local_pose_np(true_obj_pos, true_obj_yaw, p_st_w, psi_st_w)
                vis_valid = True
            else:
                # Inside <= 0.35 m D435i blind spot: inject corrupted camera measurement to prove FK freeze!
                vis_rel = (np.array([-2.5, 3.0, 0.0]), -1.4)
                vis_valid = True

        gyro_pelvis = np.zeros(3, dtype=np.float64)
        acc_pelvis = quat_apply_inverse_np(q_pelvis, np.array([0.0, 0.0, GRAVITY]))

        # Step DeployCore! Pass explicit synthetic sim timestamp matching t_rx above.
        sr = core.step(
            q_cur,
            dq_cur,
            gyro_pelvis,
            q_pelvis,
            advance=True,
            tau_est=tau_eq,
            acc_b=acc_pelvis,
            vis_obj_rel_stance=vis_rel,
            vis_valid=vis_valid,
            t_now=t_now + dt,
        )
        assert sr.abort is None, f"Unexpected safety abort at tick {tick}: {sr.abort}"
        assert sr.g_step is not None and sr.g_step.shape == (17,)

        est = src.last_estimate
        assert est is not None
        if use_dorsal_imu and tick >= 2:
            assert bool(est.dorsal_imu_active.all())
            saw_dorsal_active = True
            # Verify ground-tilt horizon leveling matrix recovers the exact sloped-floor orientation of active stance foot
            q_st_true = q_L_true if est.stance_foot == FOOT_LEFT else q_R_true
            u_up_true = quat_apply_inverse_np(q_st_true, np.array([0.0, 0.0, 1.0]))
            r_expected = tilt_rotation_from_up_np(u_up_true)
            if (src.active_mode != MODE_DS_STOP and src._pending_next_mode is None and 0.15 <= src.phi <= 0.90) or src._ds_hold_steps >= 3:
                assert float(np.max(np.abs(est.r_tilt_stance - r_expected))) < 0.015
            if abs(est.dpsi_slip) > math.radians(1.0):
                saw_slip_tracked = True
            # Mid-swing unloaded toe scuff MUST NEVER flip stance_foot onto the unloaded swing foot!
            if 0.35 <= cur_phi <= 0.60 and cur_mode in (MODE_L_SWING, MODE_R_SWING):
                expected_st = FOOT_RIGHT if cur_mode == MODE_L_SWING else FOOT_LEFT
                assert est.stance_foot == expected_st

        if src.last_plan is not None:
            anchor_sources_seen.add(src.last_plan.anchor_source)

        if sr.done:
            converged_sr = sr
            break

        # Detect mode switch to capture new swing start pose & verify phi > 0.70 freeze within each step
        exec_mode = int(np.argmax(sr.g_step[:3]))
        exec_phi = float(np.clip(math.atan2(float(sr.g_step[8]), float(sr.g_step[9])) / math.pi, 0.0, 1.0))
        if exec_mode != prev_mode:
            swing_start_L, swing_start_yaw_L = p_L_w.copy(), psi_L_w
            swing_start_R, swing_start_yaw_R = p_R_w.copy(), psi_R_w
            u1_frozen_ref = None
            prev_mode = exec_mode

        if exec_mode in (MODE_L_SWING, MODE_R_SWING) and exec_phi > 0.70:
            if u1_frozen_ref is None:
                u1_frozen_ref = sr.g_step[3:8].copy()
            else:
                np.testing.assert_allclose(sr.g_step[3:8], u1_frozen_ref, atol=1e-6)

        # Check dynamic obstacle clearance on true physical robot poses
        obs_c = ped.center_at(t_now)
        min_foot_obs_clearance = min(
            min_foot_obs_clearance,
            float(np.linalg.norm(p_L_w[:2] - obs_c)) - ped.radius,
            float(np.linalg.norm(p_R_w[:2] - obs_c)) - ped.radius,
        )
        min_body_obs_clearance = min(
            min_body_obs_clearance,
            float(np.linalg.norm(p_com_xy - obs_c)) - ped.radius,
        )

        # Low-level footstep tracking execution: swing foot tracks emitted local u_1 wrt physical stance foot!
        if exec_mode in (MODE_L_SWING, MODE_R_SWING):
            u1_loc = sr.g_step[3:6]
            u1_dpsi = math.atan2(float(sr.g_step[7]), float(sr.g_step[6]))
            st_p = p_R_w if exec_mode == MODE_L_SWING else p_L_w
            st_psi = psi_R_w if exec_mode == MODE_L_SWING else psi_L_w
            target_w, target_yaw_w = local_to_world_pose_np(u1_loc, u1_dpsi, st_p, st_psi)
            target_w[2] = 0.0

            t1_est = max(src.current_step_dur, 0.32)
            phi_next = min(1.0, exec_phi + dt / t1_est)
            s_minjerk = (phi_next ** 2) * (3.0 - 2.0 * phi_next)
            z_lift = 0.065 * math.sin(math.pi * phi_next)

            if exec_mode == MODE_L_SWING:
                p_L_w = swing_start_L + s_minjerk * (target_w - swing_start_L)
                p_L_w[2] = z_lift if phi_next < 1.0 - 1e-6 else 0.0
                psi_L_w = float(wrap_to_pi_np(swing_start_yaw_L + s_minjerk * float(wrap_to_pi_np(target_yaw_w - swing_start_yaw_L))))
            else:
                p_R_w = swing_start_R + s_minjerk * (target_w - swing_start_R)
                p_R_w[2] = z_lift if phi_next < 1.0 - 1e-6 else 0.0
                psi_R_w = float(wrap_to_pi_np(swing_start_yaw_R + s_minjerk * float(wrap_to_pi_np(target_yaw_w - swing_start_yaw_R))))

            # True 3D-LIPM CoM + bounded-sole ZMP tracking controller
            xi_cur = p_com_xy + v_com_xy / OMEGA_0
            t_rem = max(dt, float(sr.g_step[10]))
            b_rem = math.exp(OMEGA_0 * t_rem)
            des_xi = 0.5 * (st_p[:2] + target_w[:2]) if sr.g_step[16] > 0.5 else target_w[:2]
            r_cop_des = (b_rem * xi_cur - des_xi) / (b_rem - 1.0) if b_rem > 1.02 else st_p[:2]
            dp_cop, _ = world_to_local_pose_np(np.array([r_cop_des[0], r_cop_des[1], 0.0]), st_psi, st_p, st_psi)
            dp_cop_clamped = np.array(
                [float(np.clip(dp_cop[0], -0.075, 0.075)), float(np.clip(dp_cop[1], -0.035, 0.035)), 0.0]
            )
            r_cop_w, _ = local_to_world_pose_np(dp_cop_clamped, 0.0, st_p, st_psi)
            acc_com = (OMEGA_0 ** 2) * (p_com_xy - r_cop_w[:2])
            v_com_xy = v_com_xy + dt * acc_com
            p_com_xy = p_com_xy + dt * v_com_xy

            if phi_next >= 1.0 - 1e-6:
                p_L_w[2] = 0.0
                p_R_w[2] = 0.0
                # Verify strict anti-crossover on every physical touchdown
                dp_lr, _ = world_to_local_pose_np(p_L_w, psi_L_w, p_R_w, psi_R_w)
                assert dp_lr[1] > G1_MIN_ANTI_CROSSOVER_Y - 0.01
                mid_xy = 0.5 * (p_L_w[:2] + p_R_w[:2])
                xi_post = p_com_xy + v_com_xy / OMEGA_0
                xi_damped = mid_xy + 0.72 * (xi_post - mid_xy)
                p_com_xy = 0.75 * p_com_xy + 0.25 * mid_xy
                v_com_xy = OMEGA_0 * (xi_damped - p_com_xy)

    ref_term = planner.terminal_stance if (use_visual_reproj and planner.terminal_stance is not None) else true_term
    err_L_pos = float(np.linalg.norm(p_L_w[:2] - ref_term.p_left[:2]))
    err_R_pos = float(np.linalg.norm(p_R_w[:2] - ref_term.p_right[:2]))
    err_L_yaw = abs(float(wrap_to_pi_np(psi_L_w - ref_term.psi_left)))
    err_R_yaw = abs(float(wrap_to_pi_np(psi_R_w - ref_term.psi_right)))
    dist_mid_to_true_obj = float(np.linalg.norm(0.5 * (p_L_w[:2] + p_R_w[:2]) - true_obj_pos[:2]))

    return {
        "converged_sr": converged_sr,
        "err_L_pos": err_L_pos,
        "err_R_pos": err_R_pos,
        "err_L_yaw_deg": math.degrees(err_L_yaw),
        "err_R_yaw_deg": math.degrees(err_R_yaw),
        "dist_mid_to_true_obj": dist_mid_to_true_obj,
        "min_foot_obs_clearance": min_foot_obs_clearance,
        "min_body_obs_clearance": min_body_obs_clearance,
        "anchor_sources_seen": anchor_sources_seen,
        "saw_dorsal_active": saw_dorsal_active,
        "saw_slip_tracked": saw_slip_tracked,
        "scuff_injected": scuff_injected,
    }


def test_closed_loop_dynamic_obstacle_dorsal_imu_slip_e2e(tmp_path: Path) -> None:
    """Test 3: Full E2E closed-loop obstacle avoidance + 1 kHz dorsal-IMU slip/tilt compensation + DS-stop convergence."""
    torch.manual_seed(99)
    tcfg = TrainConfig(footstep_walk=True, device="cpu")
    tcfg.policy.decoder_hidden = (128, 64)
    tcfg.policy.adapt_hidden = (64, 32)
    policy = FootstepWalkPolicy(tcfg.policy).eval()
    ckpt_path = tmp_path / "footstep_e2e.pt"
    torch.save({"iteration": 1, "policy": policy.state_dict(), "config": dataclasses.asdict(tcfg)}, ckpt_path)

    out_dir = tmp_path / "bundle_e2e"
    deploy_export.config(ckpts=(str(ckpt_path),), device="cpu", out_root=out_dir, deploy_table=None)
    onnx_res = deploy_export.onnx(ckpts=(str(ckpt_path),), out_root=out_dir, deploy_table=None, allow_reference_fallback=True)
    tag = deploy_export.ckpt_tag(str(ckpt_path))

    dcfg = DeployConfig.load(out_dir / tag / "deploy_config.json")
    onnx_pol = OnnxPolicy(onnx_res[tag]["path"], threads=1)

    # 1. Full Hybrid Stack: 1 kHz Dorsal IMU (slip + tilt + toe-scuff rejection) + Dynamic Obstacle + 1.5 m D435i Lock
    res_full = _run_closed_loop_walk_sim(
        dcfg,
        onnx_pol,
        use_dorsal_imu=True,
        enable_slip_comp=True,
        use_visual_reproj=True,
        yaw_slip_per_step_rad=math.radians(3.2),
        floor_pitch_rad=math.radians(3.0),
    )

    sr_final = res_full["converged_sr"]
    assert sr_final is not None and sr_final.done is True
    assert sr_final.abort is None
    np.testing.assert_allclose(sr_final.g_step[:3], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(sr_final.g_step[11:17], DS_CANONICAL_U2)

    assert res_full["saw_dorsal_active"] is True
    assert res_full["saw_slip_tracked"] is True
    assert res_full["scuff_injected"] is True

    # Verify hybrid perception handoff progression: FAST-LIO2 (>1.5 m) -> D435i visual (<=1.5 m) -> blind-spot FK (<=0.35 m)
    assert "lio" in res_full["anchor_sources_seen"]
    assert ("visual" in res_full["anchor_sources_seen"]) or ("visual_blend" in res_full["anchor_sources_seen"])
    assert "blind_spot_fk" in res_full["anchor_sources_seen"]

    # Verify collision-free dynamic obstacle traversal (both soles + 0.32 m upper-body envelope)
    assert res_full["min_foot_obs_clearance"] >= 0.08, res_full
    assert res_full["min_body_obs_clearance"] >= G1_UPPER_BODY_RADIUS - 0.03, res_full

    # Verify exact dual-foot manipulation terminal stance convergence (< 3.5 cm, < 4.0 deg) & true object standoff!
    assert 0.35 <= res_full["dist_mid_to_true_obj"] <= 0.53, res_full
    assert res_full["err_L_pos"] < 0.035, res_full
    assert res_full["err_R_pos"] < 0.035, res_full
    assert res_full["err_L_yaw_deg"] < 4.0, res_full
    assert res_full["err_R_yaw_deg"] < 4.0, res_full

    # 2. Ablation without visual re-projection: Dorsal-IMU slip compensation vs uncompensated encoder dead-reckoning!
    res_dorsal_only = _run_closed_loop_walk_sim(
        dcfg,
        onnx_pol,
        use_dorsal_imu=True,
        enable_slip_comp=True,
        use_visual_reproj=False,
        yaw_slip_per_step_rad=math.radians(3.2),
        floor_pitch_rad=math.radians(3.0),
    )
    res_no_imu = _run_closed_loop_walk_sim(
        dcfg,
        onnx_pol,
        use_dorsal_imu=False,
        enable_slip_comp=False,
        use_visual_reproj=False,
        yaw_slip_per_step_rad=math.radians(3.2),
        floor_pitch_rad=math.radians(3.0),
    )
    assert res_dorsal_only["converged_sr"] is not None
    # With 1 kHz dorsal IMU, multi-step yaw slip is directly observed & cancelled (< 4 cm, < 3.5 deg even without D435i!),
    # whereas uncompensated encoder-only dead-reckoning accumulates > 15 deg yaw drift and > 15 cm position drift!
    assert max(res_dorsal_only["err_L_pos"], res_dorsal_only["err_R_pos"]) < 0.045, res_dorsal_only
    assert max(res_dorsal_only["err_L_yaw_deg"], res_dorsal_only["err_R_yaw_deg"]) < 4.0, res_dorsal_only
    assert max(res_no_imu["err_L_pos"], res_no_imu["err_R_pos"]) > 0.12, res_no_imu
    assert max(res_no_imu["err_L_yaw_deg"], res_no_imu["err_R_yaw_deg"]) > 12.0, res_no_imu


def test_deploy_core_p0_p1_regressions() -> None:
    """Regressions: T_DS>=0.15 MODE_DS_STOP dwell, late-TD force_stance_foot, slip anti-crossing, xi_td1, clamp_dz."""
    dcfg = _make_dummy_deploy_config()
    q0 = dcfg.default_joint_pos.copy()
    dq0 = np.zeros(29)
    gyro0 = np.zeros(3)
    quat0 = np.array([1.0, 0.0, 0.0, 0.0])

    # 1. clamp_dz=True zeros g_step[5] (dz1) and g_step[13] (dz2); clamp_dz=False preserves them
    g_with_dz = encode_g_step_local_np(
        MODE_L_SWING, np.array([0.22, 0.24, 0.025]), 0.05,
        phi=0.2, T_1=0.42, u2_pos=np.array([0.20, -0.24, -0.018]), u2_yaw=0.0,
    )
    src_clamp = FootstepGoalSource(dcfg, clamp_dz=True)
    out_c = src_clamp.step_goal(g_step=g_with_dz, q=q0, dq=dq0, gyro=gyro0, quat_wxyz=quat0)
    assert out_c[5] == 0.0 and out_c[13] == 0.0

    src_noclamp = FootstepGoalSource(dcfg, clamp_dz=False)
    out_nc = src_noclamp.step_goal(g_step=g_with_dz, q=q0, dq=dq0, gyro=gyro0, quat_wxyz=quat0)
    assert out_nc[5] == pytest.approx(0.025, abs=1e-6)
    assert out_nc[13] == pytest.approx(-0.018, abs=1e-6)

    # 2. Slip compensation (+0.15 rad yaw slip on dx=0.35, dy=0.15) MUST NOT cross legs (|dy| >= 0.15 m!)
    src_slip = FootstepGoalSource(dcfg, enable_slip_compensation=True, enable_mid_swing_lock=False)
    src_slip.estimator.reset(stance_foot=FOOT_RIGHT)
    src_slip.estimator.dpsi_slip = 0.15  # legacy code rotated (0.35, 0.15) -> dy = 0.096 m!
    g_narrow = encode_g_step_local_np(MODE_L_SWING, np.array([0.35, 0.15, 0.0]), 0.0, phi=0.3, T_1=0.42)
    out_slip = src_slip.step_goal(g_step=g_narrow, q=q0, dq=dq0, gyro=gyro0, quat_wxyz=quat0)
    assert out_slip[4] >= 0.15 - 1e-6, f"Slip caused leg crossover: dy={out_slip[4]:.4f} m"
    assert -0.22 - 1e-6 <= out_slip[3] <= 0.38 + 1e-6

    # 3. Emergency capture-stop extrapolates xi_td1 (not raw xi_0!)
    src_em = FootstepGoalSource(dcfg)
    src_em.set_manipulation_goal(np.array([2.5, 0.0]), 0.0, approach_pos_xy=np.array([0.0, 0.0]))
    src_em.active_mode = MODE_R_SWING  # Left is stance at (0, +0.12)
    src_em.phi = 0.0
    src_em.current_step_dur = 0.42
    est_em = src_em.update_estimator(q0, dq0, dt=0.02, allow_stance_switch=False)
    est_em.left_sole_pos_odom = np.array([0.0, 0.12, 0.0])
    est_em.left_yaw_odom = 0.0
    est_em.right_sole_pos_odom = np.array([0.0, -0.12, 0.0])
    est_em.right_yaw_odom = 0.0
    # Modest forward DCM offset +0.08 m: raw xi_0.x = 0.08, extrapolated xi_td1.x = 0.08 * exp(3.6*0.42) = 0.363 m!
    est_em.xi_dcm_odom = np.array([0.08, 0.0])
    src_em._plan_emergency_stop_goal(est_em)
    assert src_em.planner is not None and src_em.planner._direct_goal_pair is not None
    _, _, pR_stop, _ = src_em.planner._direct_goal_pair
    assert pR_stop[0] > 0.30, f"Emergency stop used raw xi_0 instead of xi_td1: pR_stop.x={pR_stop[0]:.3f}"

    # 4. Closed-loop T_DS >= 0.15 s emits MODE_DS_STOP dwell (not discarded via _ds_rem = 0.0)
    #    AND does NOT prematurely switch estimator stance foot on tick 1 of dwell!
    class _DummyYieldPlanner:
        def __init__(self):
            from supermimic.planner.types import MidSwingTargetLock

            self._obstacles = []
            self.calls = 0
            self.target_lock = MidSwingTargetLock()

        def plan_step(self, mode, pL, psiL, pR, psiR, **kwargs):
            self.calls += 1
            st_f = FOOT_LEFT if mode == MODE_R_SWING else FOOT_RIGHT
            sw_f = 1 - st_f
            ps = pL if st_f == FOOT_LEFT else pR
            psis = psiL if st_f == FOOT_LEFT else psiR
            lat = -0.24 if sw_f == FOOT_RIGHT else 0.24
            s1 = FootstepTarget(sw_f, ps + np.array([0.10, lat, 0.0]), psis, step_duration=0.32, ds_duration=0.40)
            s2 = FootstepTarget(st_f, ps + np.array([0.20, 0.0, 0.0]), psis, step_duration=0.42, ds_duration=0.05)
            from supermimic.planner.types import FootstepPlan
            plan = FootstepPlan(
                mode=mode,
                stance_foot=FootstepTarget(st_f, ps, psis),
                steps=[s1, s2],
                phi=kwargs.get("phi", 0.0),
                t_rem=(1.0 - kwargs.get("phi", 0.0)) * 0.32,
            )
            plan.g_step = plan.to_g_step(ps, psis, ds_canonical_u2=True)
            return plan

        def reset(self):
            pass

    src_ds = FootstepGoalSource(
        dcfg,
        planner=_DummyYieldPlanner(),
        initial_stance_foot=FOOT_LEFT,
        initial_stance_pos_xy=(0.0, 0.12),
        require_contact_for_switch=False,
    )
    src_ds._has_finite_goal = True
    src_ds.active_mode = MODE_R_SWING
    src_ds.phi = 0.0
    ds_ticks = 0
    saw_next_swing = False
    for _ in range(45):
        g = src_ds.step_goal(q=q0, dq=dq0, gyro=gyro0, quat_wxyz=quat0, advance=True)
        m = int(np.argmax(g[:3]))
        phi_out = math.atan2(float(g[8]), float(g[9])) / math.pi
        if m == MODE_DS_STOP:
            ds_ticks += 1
            assert not src_ds.stop_done, "Yield dwell must not prematurely signal stop_done!"
            # Stance foot must remain FOOT_LEFT throughout the DS dwell (no premature switch on tick 1!)
            assert src_ds.estimator.stance_foot == FOOT_LEFT
        elif m == MODE_R_SWING:
            assert phi_out < 1.0 - 1e-4, f"OOD swing e_mode with phi=1.0 emitted: {phi_out}"
        elif m == MODE_L_SWING:
            saw_next_swing = True
            assert src_ds.estimator.stance_foot == FOOT_RIGHT
            break
    assert ds_ticks >= 18, f"Expected ~20 ticks (0.40 s) of MODE_DS_STOP dwell, got {ds_ticks}"
    assert saw_next_swing

    # 5. Late-touchdown timeout cleanly calls force_stance_foot and keeps estimator on req_st (no OOD phi=1.0!)
    tau_l_only = compute_static_leg_torque_np(q0[:12], np.array([0.0, 0.0, 327.0]), np.zeros(3))
    src_lt = FootstepGoalSource(
        dcfg,
        initial_stance_foot=FOOT_LEFT,
        initial_stance_pos_xy=(0.0, 0.12),
        require_contact_for_switch=True,
        max_late_touchdown_s=0.06,
    )
    src_lt.set_footstep_queue(
        [
            FootstepTarget(FOOT_RIGHT, np.array([0.20, -0.12, 0.0]), 0.0, step_duration=0.32, ds_duration=0.0),
            FootstepTarget(FOOT_LEFT, np.array([0.40, 0.12, 0.0]), 0.0, step_duration=0.32, ds_duration=0.0, is_stop=True),
        ]
    )
    switched = False
    for _ in range(30):
        g = src_lt.step_goal(q=q0, dq=dq0, gyro=gyro0, quat_wxyz=quat0, tau_est=tau_l_only, advance=True)
        m = int(np.argmax(g[:3]))
        phi_out = math.atan2(float(g[8]), float(g[9])) / math.pi
        if m == MODE_R_SWING:
            assert phi_out < 0.995, f"OOD swing phi=1.0 emitted during late-TD wait: {phi_out}"
        if m == MODE_L_SWING:
            switched = True
            # On timeout, force_stance_foot promoted FOOT_RIGHT even though tau_est on Right was 0 N!
            assert src_lt.estimator.stance_foot == FOOT_RIGHT
            assert bool(src_lt.estimator.last_estimate.contact_state[FOOT_RIGHT])
            break
    assert switched, "Late-touchdown timeout never transitioned to next swing step"


def test_m15_ds_dwell_contact_gate_short_tds_and_scripted_clamp() -> None:
    """M15: (a) late-swing prior reachable before TD contact on long T_DS, (b) short T_DS=0.05 cleared, (c) zero-slip scripted clamp."""
    dcfg = _make_dummy_deploy_config()
    q0 = dcfg.default_joint_pos.copy()
    dq0 = np.zeros(29)
    gyro0 = np.zeros(3)
    quat0 = np.array([1.0, 0.0, 0.0, 0.0])
    tau_l_only = compute_static_leg_torque_np(q0[:12], np.array([0.0, 0.0, 327.0]), np.zeros(3))
    tau_both = compute_static_leg_torque_np(q0[:12], np.array([0.0, 0.0, 163.5]), np.array([0.0, 0.0, 163.5]))

    # (a) Long T_DS=0.30 >= 0.15 with unconfirmed TD contact: _ds_dwell_active stays False and estimator
    #     receives late-swing (MODE_R_SWING, phi <= 0.98) — NOT MODE_DS_STOP — until contact confirms!
    src_a = FootstepGoalSource(
        dcfg,
        initial_stance_foot=FOOT_LEFT,
        initial_stance_pos_xy=(0.0, 0.12),
        require_contact_for_switch=True,
        max_late_touchdown_s=0.40,
    )
    src_a.set_footstep_queue(
        [
            FootstepTarget(FOOT_RIGHT, np.array([0.20, -0.12, 0.0]), 0.0, step_duration=0.30, ds_duration=0.30),
            FootstepTarget(FOOT_LEFT, np.array([0.40, 0.12, 0.0]), 0.0, step_duration=0.30, ds_duration=0.0, is_stop=True),
        ]
    )
    seen_queries: list[tuple[int, float]] = []
    orig_update = src_a.update_estimator

    def _spy_update(*args, **kwargs):
        if src_a._pending_next_mode is not None:
            seen_queries.append((int(kwargs["mode"]), float(kwargs["phi"])))
        return orig_update(*args, **kwargs)

    src_a.update_estimator = _spy_update  # type: ignore[method-assign]
    # Drive past end of 0.30 s swing (15 ticks) + 3 airborne late-TD ticks with zero load on Right foot
    for _ in range(18):
        g = src_a.step_goal(q=q0, dq=dq0, gyro=gyro0, quat_wxyz=quat0, tau_est=tau_l_only, advance=True)
    assert src_a._pending_next_mode == MODE_L_SWING
    assert src_a._ds_rem == pytest.approx(0.30)
    assert src_a._ds_dwell_active is False
    assert len(seen_queries) >= 2
    assert all(m == MODE_R_SWING and p <= 0.98 + 1e-9 for m, p in seen_queries), seen_queries
    assert int(np.argmax(g[:3])) == MODE_R_SWING

    # Now apply dual-foot load -> contact confirms -> enters MODE_DS_STOP dwell and sets _ds_dwell_active=True
    entered_ds = False
    for _ in range(20):
        g = src_a.step_goal(q=q0, dq=dq0, gyro=gyro0, quat_wxyz=quat0, tau_est=tau_both, advance=True)
        if int(np.argmax(g[:3])) == MODE_DS_STOP:
            entered_ds = True
            assert src_a._ds_dwell_active is True
            break
    assert entered_ds, "Never entered MODE_DS_STOP dwell after touchdown contact confirmed"
    # On the next dwell tick, estimator receives MODE_DS_STOP, phi=1.0
    prev_len = len(seen_queries)
    src_a.step_goal(q=q0, dq=dq0, gyro=gyro0, quat_wxyz=quat0, tau_est=tau_both, advance=True)
    assert seen_queries[prev_len] == (MODE_DS_STOP, 1.0)

    # (b) Short T_DS=0.05 < ds_dwell_min_s (0.15) in scripted-queue mode emits ZERO intermediate MODE_DS_STOP ticks
    src_b = FootstepGoalSource(
        dcfg,
        initial_stance_foot=FOOT_LEFT,
        initial_stance_pos_xy=(0.0, 0.12),
        require_contact_for_switch=False,
    )
    src_b.set_footstep_queue(
        [
            FootstepTarget(FOOT_RIGHT, np.array([0.20, -0.12, 0.0]), 0.0, step_duration=0.30, ds_duration=0.05),
            FootstepTarget(FOOT_LEFT, np.array([0.40, 0.12, 0.0]), 0.0, step_duration=0.30, ds_duration=0.05, is_stop=True),
        ]
    )
    modes_b: list[int] = []
    for _ in range(25):
        gb = src_b.step_goal(q=q0, dq=dq0, gyro=gyro0, quat_wxyz=quat0, advance=True)
        modes_b.append(int(np.argmax(gb[:3])))
        if modes_b[-1] == MODE_L_SWING:
            break
    assert MODE_L_SWING in modes_b and MODE_DS_STOP not in modes_b, modes_b

    # (c) Scripted-queue mode ALWAYS clamps OOD u1 even when dpsi_slip == 0.0
    src_c = FootstepGoalSource(
        dcfg,
        initial_stance_foot=FOOT_RIGHT,
        initial_stance_pos_xy=(0.0, -0.12),
        require_contact_for_switch=False,
    )
    src_c.estimator.dpsi_slip = 0.0
    # Left swing with OOD inward yaw -0.35 (< -0.22) and OOD dx=0.50 (> 0.38)
    src_c.set_footstep_queue(
        [
            FootstepTarget(FOOT_LEFT, np.array([0.50, 0.03, 0.0]), -0.35, step_duration=0.42, ds_duration=0.05, is_stop=True),
        ]
    )
    gc_out = src_c.step_goal(q=q0, dq=dq0, gyro=gyro0, quat_wxyz=quat0, advance=True)
    yaw_out = math.atan2(float(gc_out[7]), float(gc_out[6]))
    assert gc_out[3] <= 0.38 + 1e-6
    assert gc_out[4] >= 0.15 - 1e-6
    assert yaw_out >= -0.22 - 1e-6, f"OOD scripted inward yaw not clamped at dpsi_slip=0: {yaw_out}"

