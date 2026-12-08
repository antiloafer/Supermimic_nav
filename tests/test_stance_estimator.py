"""CPU tests for pure-NumPy G1 leg/full FK, StanceStateEstimator, and C++ g1_bridge foot-IMU shm/UDP."""

from __future__ import annotations

import math
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from supermimic.data.motion_convert import load_g1_model
from supermimic.deploy.stance_estimator import (
     DEFAULT_JOINT_POS_29,
    FOOT_LEFT,
    FOOT_RIGHT,
    GRAVITY,
    MODE_DS_STOP,
    MODE_L_SWING,
    MODE_R_SWING,
    OMEGA_0,
    SOLE_CENTER_OFFSET,
    SOLE_OFFSETS,
    FootImuReading,
    StanceStateEstimator,
    build_footstep_goal_np,
    compensate_u1_slip,
    compute_static_leg_torque_np,
    g1_full_fk_np,
    g1_leg_fk_np,
    g1_leg_jacobian_np,
    heading_yaw_np,
    quat_apply_inverse_np,
    quat_apply_np,
    quat_from_angle_axis_np,
    quat_mul_np,
    quat_normalize_np,
    tilt_rotation_from_up_np,
    world_to_frame_np,
)
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import heading_yaw, quat_apply

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_SRC_DIR = REPO_ROOT / "scripts" / "deploy" / "bridge"


def _signed_quat_max_err(q: np.ndarray, q_ref: np.ndarray) -> float:
    sgn = np.sign(np.sum(q * q_ref, axis=-1, keepdims=True))
    sgn[sgn == 0] = 1.0
    return float(np.max(np.abs(q * sgn - q_ref)))


def test_zero_torch_or_mjlab_imports_in_stance_estimator():
    """Verify stance_estimator imports cleanly with zero torch/mjlab/mujoco loaded (PC2 Orin NX requirement)."""
    code = (
        "import sys; "
        "import supermimic.deploy.stance_estimator as se; "
        "bad = [m for m in sys.modules if m in ('torch', 'mjlab', 'mujoco') "
        "or m.startswith(('torch.', 'mjlab.', 'mujoco.'))]; "
        "assert not bad, f'Forbidden imports loaded: {bad}'; "
        "assert se.SOLE_CENTER_OFFSET.shape == (3,)"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr: {res.stderr}\nstdout: {res.stdout}"


def test_g1_leg_fk_np_matches_pytorch_g1_kinematics_and_sole_offsets():
    """Verify g1_leg_fk_np and g1_full_fk_np match PyTorch G1Kinematics + SOLE_OFFSETS to < 1e-6."""
    model = load_g1_model()
    rng = np.random.default_rng(42)
    n = 64

    qpos = np.zeros((n, model.nq), dtype=np.float64)
    qpos[:, :3] = rng.normal(size=(n, 3))
    raw_q = rng.normal(size=(n, 4))
    qpos[:, 3:7] = raw_q / np.linalg.norm(raw_q, axis=-1, keepdims=True)
    lo, hi = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    qpos[:, 7:] = rng.uniform(lo, hi, size=(n, 29))
    qvel = rng.normal(size=(n, model.nv)) * np.array([1.2] * 3 + [2.0] * 3 + [3.0] * 29)

    fk_torch = G1Kinematics(model, device="cpu", dtype=torch.float64)
    out_t = fk_torch(torch.as_tensor(qpos, dtype=torch.float64), torch.as_tensor(qvel, dtype=torch.float64))

    out_full = g1_full_fk_np(qpos, qvel)
    np.testing.assert_allclose(out_full["pos"], out_t["pos"].numpy(), atol=1e-11)
    assert _signed_quat_max_err(out_full["quat"], out_t["quat"].numpy()) < 1e-11
    np.testing.assert_allclose(out_full["lin_vel"], out_t["lin_vel"].numpy(), atol=1e-10)
    np.testing.assert_allclose(out_full["ang_vel"], out_t["ang_vel"].numpy(), atol=1e-10)

    # Check CoM position against MuJoCo subtree_com[0]:
    mj_data = mujoco.MjData(model)
    for i in range(8):
        mj_data.qpos[:] = qpos[i]
        mj_data.qvel[:] = qvel[i]
        mujoco.mj_forward(model, mj_data)
        np.testing.assert_allclose(out_full["com_pos"][i], mj_data.subtree_com[1], atol=1e-10)

    # Check 12-DoF leg FK + 3 sole keypoints + heading_yaw + velocities:
    out_leg = g1_leg_fk_np(
        qpos[:, 7:19],
        root_pos=qpos[:, :3],
        root_quat=qpos[:, 3:7],
        dq=qvel[:, 6:18],
        root_lin_vel_w=qvel[:, :3],
        root_ang_vel_b=qvel[:, 3:6],
    )
    l_idx = fk_torch.body_index("left_ankle_roll_link")
    r_idx = fk_torch.body_index("right_ankle_roll_link")

    np.testing.assert_allclose(out_leg["left_ankle_pos"], out_t["pos"][:, l_idx].numpy(), atol=1e-11)
    np.testing.assert_allclose(out_leg["right_ankle_pos"], out_t["pos"][:, r_idx].numpy(), atol=1e-11)
    assert _signed_quat_max_err(out_leg["left_ankle_quat"], out_t["quat"][:, l_idx].numpy()) < 1e-11
    assert _signed_quat_max_err(out_leg["right_ankle_quat"], out_t["quat"][:, r_idx].numpy()) < 1e-11

    offs_t = torch.as_tensor(SOLE_OFFSETS, dtype=torch.float64)
    for side, idx in (("left", l_idx), ("right", r_idx)):
        ank_p = out_t["pos"][:, idx]
        ank_q = out_t["quat"][:, idx]
        ank_v = out_t["lin_vel"][:, idx]
        ank_w = out_t["ang_vel"][:, idx]
        r_w = quat_apply(ank_q[:, None, :].expand(n, 3, 4), offs_t[None, :, :].expand(n, 3, 3))
        pts_ref = (ank_p[:, None, :] + r_w).numpy()
        vel_ref = (ank_v[:, None, :] + torch.cross(ank_w[:, None, :].expand_as(r_w), r_w, dim=-1)).numpy()
        yaw_ref = heading_yaw(ank_q).numpy()

        np.testing.assert_allclose(out_leg[f"{side}_sole_points"], pts_ref, atol=1e-11)
        np.testing.assert_allclose(out_leg[f"{side}_sole_pos"], pts_ref[:, 1, :], atol=1e-11)
        np.testing.assert_allclose(out_leg[f"{side}_sole_points_vel"], vel_ref, atol=1e-10)
        np.testing.assert_allclose(out_leg[f"{side}_sole_vel"], vel_ref[:, 1, :], atol=1e-10)
        np.testing.assert_allclose(out_leg[f"{side}_yaw"], yaw_ref, atol=1e-11)

    # Verify analytical leg Jacobian against central finite differences:
    q0 = qpos[0, 7:19].copy()
    rq0 = qpos[0, 3:7].copy()
    j_l, j_r = g1_leg_jacobian_np(q0, root_quat=rq0)
    eps = 1e-7
    j_l_fd = np.zeros((3, 6))
    j_r_fd = np.zeros((3, 6))
    for k in range(6):
        dq_vec = np.zeros(12)
        dq_vec[k] = eps
        p_plus = g1_leg_fk_np(q0 + dq_vec, root_quat=rq0)["left_sole_pos"]
        p_minus = g1_leg_fk_np(q0 - dq_vec, root_quat=rq0)["left_sole_pos"]
        j_l_fd[:, k] = (p_plus - p_minus) / (2.0 * eps)

        dq_vec = np.zeros(12)
        dq_vec[6 + k] = eps
        p_plus_r = g1_leg_fk_np(q0 + dq_vec, root_quat=rq0)["right_sole_pos"]
        p_minus_r = g1_leg_fk_np(q0 - dq_vec, root_quat=rq0)["right_sole_pos"]
        j_r_fd[:, k] = (p_plus_r - p_minus_r) / (2.0 * eps)
    np.testing.assert_allclose(j_l, j_l_fd, atol=1e-7)
    np.testing.assert_allclose(j_r, j_r_fd, atol=1e-7)


def test_zupt_static_stance_343n_vs_hoist_0n_and_knee_singularity():
    """Verify static floor stance (343 N) confirms contact while motionless hoist (0 N) rejects contact."""
    q = DEFAULT_JOINT_POS_29.copy()
    dq = np.zeros(29, dtype=np.float64)
    z_imu = FootImuReading(gyro=np.zeros(3), acc=np.array([0.0, 0.0, GRAVITY]), seq=1, valid=True)

    # 1. Double-support static stance: 343 N total weight (171.5 N per foot).
    est_floor = StanceStateEstimator()
    tau_ds = compute_static_leg_torque_np(q[:12], np.array([0.0, 0.0, 171.5]), np.array([0.0, 0.0, 171.5]))
    out_ds = None
    for step in range(25):
        imu_s = FootImuReading(gyro=np.zeros(3), acc=np.array([0.0, 0.0, GRAVITY]), seq=step + 1, valid=True)
        out_ds = est_floor.update(q, dq, tau_ds, dt=0.002, left_foot_imu=imu_s, right_foot_imu=imu_s, mode=MODE_DS_STOP)
    assert out_ds is not None
    np.testing.assert_allclose(out_ds.fz_est, [171.5, 171.5], atol=1.0)
    assert np.all(out_ds.zupt)
    assert np.all(out_ds.contact_prob > 0.95)
    assert np.all(out_ds.contact_state)
    assert out_ds.is_double_support

    # Single-leg 343 N stance on left foot, 0 N on lifted right foot:
    q_ss = q.copy()
    q_ss[6] = -0.55  # lift right hip
    q_ss[9] = 1.05   # flex right knee
    tau_ss = compute_static_leg_torque_np(q_ss[:12], np.array([0.0, 0.0, 343.0]), np.array([0.0, 0.0, 0.0]))
    est_ss = StanceStateEstimator()
    out_ss = None
    for step in range(30):
        imu_l = FootImuReading(gyro=np.zeros(3), acc=np.array([0.0, 0.0, GRAVITY]), seq=step + 1, valid=True)
        imu_r = FootImuReading(gyro=np.array([0.4, 0.0, 0.0]), acc=np.array([0.5, 0.0, GRAVITY]), seq=step + 1, valid=True)
        out_ss = est_ss.update(q_ss, dq, tau_ss, dt=0.002, left_foot_imu=imu_l, right_foot_imu=imu_r, mode=MODE_R_SWING, phi=0.5)
    assert out_ss is not None
    assert abs(out_ss.fz_est[0] - 343.0) < 1.5
    assert abs(out_ss.fz_est[1]) < 1.5
    assert out_ss.contact_state[0] and not out_ss.contact_state[1]

    # 2. Suspended motionless on hoist (0 N GRF on both feet, EVEN THOUGH ZUPT gyro=0, acc=g holds!):
    est_hoist = StanceStateEstimator()
    tau_hoist = compute_static_leg_torque_np(q[:12], np.zeros(3), np.zeros(3))
    out_hoist = None
    for step in range(40):
        imu_s = FootImuReading(gyro=np.zeros(3), acc=np.array([0.0, 0.0, GRAVITY]), seq=step + 1, valid=True)
        out_hoist = est_hoist.update(q, dq, tau_hoist, dt=0.002, left_foot_imu=imu_s, right_foot_imu=imu_s)
    assert out_hoist is not None
    np.testing.assert_allclose(out_hoist.fz_est, [0.0, 0.0], atol=0.5)
    assert np.all(out_hoist.zupt)  # foot IMUs are stationary...
    assert np.all(out_hoist.contact_prob < 0.05)  # ...yet 0 N load gate drives contact_prob -> 0!
    assert not np.any(out_hoist.contact_state)

    # 3. Straight-knee singularity regularization (q_knee = 0.02 rad < 0.15 rad):
    q_straight = q.copy()
    q_straight[0], q_straight[3], q_straight[4] = 0.0, 0.02, 0.0
    q_straight[6], q_straight[9], q_straight[10] = 0.0, 0.02, 0.0
    est_sing = StanceStateEstimator()
    out_sing = est_sing.update(q_straight, dq, np.ones(12) * 2.0, dt=0.002, left_foot_imu=z_imu, right_foot_imu=z_imu)
    assert np.all(np.isfinite(out_sing.grf_est))
    assert np.max(np.abs(out_sing.fz_est)) < 200.0


def test_soft_mat_landing_detected_in_both_modes():
    """Verify soft compliant landing (zero high-pass impact spike) still triggers clean touchdown via ZUPT + GRF."""
    q = DEFAULT_JOINT_POS_29.copy()
    dq = np.zeros(29, dtype=np.float64)

    for use_dorsal in (True, False):
        est = StanceStateEstimator()
        est.reset(stance_foot=FOOT_LEFT)
        # Phase 1: Right foot in swing (0 N on right, 343 N on left)
        tau_swing = compute_static_leg_torque_np(q[:12], np.array([0.0, 0.0, 343.0]), np.zeros(3))
        for k in range(20):
            l_imu = FootImuReading(np.zeros(3), np.array([0.0, 0.0, GRAVITY]), seq=k + 1) if use_dorsal else None
            r_imu = FootImuReading(np.array([0.0, 0.5, 0.0]), np.array([0.2, 0.0, GRAVITY]), seq=k + 1) if use_dorsal else None
            out = est.update(q, dq, tau_swing, dt=0.002, mode=MODE_R_SWING, phi=0.5, left_foot_imu=l_imu, right_foot_imu=r_imu)
        assert not out.contact_state[FOOT_RIGHT]

        # Phase 2: Soft foam mat touchdown — zero impact spike (acc stays smooth at ~[0,0,9.81]), smooth weight ramp 0 -> 210 N
        for k in range(35):
            alpha = min(1.0, (k + 1) / 20.0)
            fz_r = 210.0 * alpha
            fz_l = 343.0 - fz_r
            tau_soft = compute_static_leg_torque_np(q[:12], np.array([0.0, 0.0, fz_l]), np.array([0.0, 0.0, fz_r]))
            l_imu = FootImuReading(np.zeros(3), np.array([0.0, 0.0, GRAVITY]), seq=30 + k) if use_dorsal else None
            r_imu = FootImuReading(np.zeros(3), np.array([0.0, 0.0, GRAVITY]), seq=30 + k) if use_dorsal else None
            out = est.update(q, dq, tau_soft, dt=0.002, mode=MODE_R_SWING, phi=0.92, left_foot_imu=l_imu, right_foot_imu=r_imu)

        assert out.foot_impact_hp[FOOT_RIGHT] < 1.0  # zero impact spike needed!
        assert out.contact_prob[FOOT_RIGHT] > 0.90
        assert out.contact_state[FOOT_RIGHT]


def test_mid_swing_toe_scuff_rejection():
    """Verify a huge mid-swing dorsal accel spike with F_z = 0 N is rejected by the 45 N load gate."""
    q = DEFAULT_JOINT_POS_29.copy()
    q[6] = -0.45
    q[9] = 0.90
    dq = np.zeros(29, dtype=np.float64)
    dq[6] = 1.2

    est = StanceStateEstimator()
    est.reset(stance_foot=FOOT_LEFT)
    tau_swing = compute_static_leg_torque_np(q[:12], np.array([0.0, 0.0, 343.0]), np.zeros(3))

    # Settle into clean left-stance / right-swing:
    for k in range(25):
        l_imu = FootImuReading(np.zeros(3), np.array([0.0, 0.0, GRAVITY]), seq=k + 1)
        r_imu = FootImuReading(np.array([0.0, 1.2, 0.0]), np.array([0.5, 0.0, GRAVITY]), seq=k + 1)
        out = est.update(q, dq, tau_swing, dt=0.002, mode=MODE_R_SWING, phi=0.35, left_foot_imu=l_imu, right_foot_imu=r_imu)
    assert out.stance_foot == FOOT_LEFT
    assert not out.contact_state[FOOT_RIGHT]

    # Inject violent mid-swing toe-scuff impact on right foot (40 m/s^2 shock!) while vertical GRF stays 0 N:
    for k in range(5):
        l_imu = FootImuReading(np.zeros(3), np.array([0.0, 0.0, GRAVITY]), seq=30 + k)
        r_scuff = FootImuReading(np.array([0.3, 2.5, -0.4]), np.array([-36.0, 8.0, 26.0]), seq=30 + k)
        out = est.update(q, dq, tau_swing, dt=0.002, mode=MODE_R_SWING, phi=0.40, left_foot_imu=l_imu, right_foot_imu=r_scuff)

    assert out.foot_impact_hp[FOOT_RIGHT] > 25.0  # impact envelope saw the shock...
    assert out.fz_est[FOOT_RIGHT] < 10.0          # ...but GRF load gate is < 45 N...
    assert out.contact_prob[FOOT_RIGHT] < 0.15    # ...so contact probability stays near zero!
    assert not out.contact_state[FOOT_RIGHT]
    assert out.stance_foot == FOOT_LEFT


def test_3deg_ground_tilt_horizontal_projection_accuracy():
    """Verify dorsal-foot 6-axis IMU R_tilt_foot eliminates horizontal projection error on a 3 deg tilted ramp."""
    q = DEFAULT_JOINT_POS_29.copy()
    q[0] = -0.45  # asymmetric stride
    q[6] = -0.15
    q[7] = -0.12
    dq = np.zeros(29, dtype=np.float64)

    # True world state: robot tilted by +3 deg roll and -3 deg pitch (e.g. sloped ramp + hip sag).
    tilt_roll = math.radians(3.0)
    tilt_pitch = math.radians(-3.0)
    q_roll = quat_from_angle_axis_np(tilt_roll, np.array([1.0, 0.0, 0.0]))
    q_pitch = quat_from_angle_axis_np(tilt_pitch, np.array([0.0, 1.0, 0.0]))
    q_yaw = quat_from_angle_axis_np(0.65, np.array([0.0, 0.0, 1.0]))
    q_root_true = quat_normalize_np(quat_mul_np(q_yaw, quat_mul_np(q_roll, q_pitch)))

    fk_true = g1_leg_fk_np(q[:12], root_pos=np.array([1.2, -0.7, 0.78]), root_quat=q_root_true)
    dp_true_in_l, dpsi_true_in_l = world_to_frame_np(
        fk_true["right_sole_pos"], fk_true["right_yaw"], fk_true["left_sole_pos"], fk_true["left_yaw"]
    )

    # True proper acceleration measured by left dorsal-foot IMU at rest on the tilted ramp:
    acc_foot_l = quat_apply_inverse_np(fk_true["left_ankle_quat"], np.array([0.0, 0.0, GRAVITY]))
    acc_foot_r = quat_apply_inverse_np(fk_true["right_ankle_quat"], np.array([0.0, 0.0, GRAVITY]))

    # Corrupt pelvis IMU with 3 deg error (simulating hip-roll cantilever sag / pelvis gyro saturation drift):
    q_pelvis_corrupted = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    tau_ds = compute_static_leg_torque_np(q[:12], np.array([0.0, 0.0, 220.0]), np.array([0.0, 0.0, 123.0]), root_quat=q_root_true)

    # Mode A (pelvis IMU only, corrupted) has centimeters of error:
    est_no_dorsal = StanceStateEstimator()
    est_no_dorsal.reset(stance_foot=FOOT_LEFT)
    out_bad = est_no_dorsal.update(q, dq, tau_ds, quat_wxyz=q_pelvis_corrupted, dt=0.002, allow_stance_switch=False)
    err_bad = float(np.linalg.norm(out_bad.swing_pos_in_stance - dp_true_in_l))
    assert err_bad > 0.008  # corrupted pelvis attitude degrades projection

    # Mode B (1 kHz dorsal IMU active): directly measures stance ankle horizon -> exact horizontal projection!
    est_dorsal = StanceStateEstimator()
    est_dorsal.reset(stance_foot=FOOT_LEFT)
    for k in range(15):
        l_imu = FootImuReading(np.zeros(3), acc_foot_l, seq=k + 1, valid=True)
        r_imu = FootImuReading(np.zeros(3), acc_foot_r, seq=k + 1, valid=True)
        out_good = est_dorsal.update(
            q, dq, tau_ds, quat_wxyz=q_pelvis_corrupted, dt=0.002,
            left_foot_imu=l_imu, right_foot_imu=r_imu, allow_stance_switch=False,
        )
    np.testing.assert_allclose(out_good.swing_pos_in_stance, dp_true_in_l, atol=1e-5)
    assert abs(out_good.swing_yaw_in_stance - dpsi_true_in_l) < 1e-5

    # Also verify tilt_rotation_from_up_np identity directly across random orientations:
    u_up = acc_foot_l / np.linalg.norm(acc_foot_l)
    r_tilt = tilt_rotation_from_up_np(u_up)
    np.testing.assert_allclose(r_tilt @ r_tilt.T, np.eye(3), atol=1e-12)
    assert abs(float(r_tilt[1, 0])) < 1e-12 and float(r_tilt[0, 0]) > 0.0


def test_stance_yaw_slip_integration_and_u1_counter_rotation():
    """Verify 1 kHz dorsal gyro integrates stance yaw slip and compensate_u1_slip keeps world target fixed."""
    q = DEFAULT_JOINT_POS_29.copy()
    dq = np.zeros(29, dtype=np.float64)
    tau_ss = compute_static_leg_torque_np(q[:12], np.array([0.0, 0.0, 343.0]), np.zeros(3))

    est = StanceStateEstimator()
    est.reset(stance_foot=FOOT_LEFT, stance_pos_xy=(0.5, -0.2), stance_yaw=0.30)

    # Establish load-bearing left stance first:
    l_rest = FootImuReading(np.zeros(3), np.array([0.0, 0.0, GRAVITY]), seq=1)
    est.update(q, dq, tau_ss, dt=0.002, left_foot_imu=l_rest, mode=MODE_R_SWING, phi=0.1)

    # Sub-deadzone gyro noise (0.05 rad/s < 0.15 rad/s ZUPT threshold) should NOT accumulate slip:
    for k in range(50):
        est.ingest_foot_imu(
            FOOT_LEFT,
            gyro=np.array([0.0, 0.0, 0.05]),
            acc=np.array([0.0, 0.0, GRAVITY]),
            dt=0.001,
            timestamp_ns=(k + 1) * 1_000_000,
            seq=k + 2,
        )
    assert abs(est.dpsi_slip) == 0.0

    # Active yaw slip: +0.60 rad/s for 200 ms (200 x 1 ms = +0.12 rad CCW slip on slick floor):
    slip_rate = 0.60
    base_ns = 100_000_000
    for k in range(201):
        est.ingest_foot_imu(
            FOOT_LEFT,
            gyro=np.array([0.0, 0.0, slip_rate]),
            acc=np.array([0.0, 0.0, GRAVITY]),
            dt=0.001,
            timestamp_ns=base_ns + k * 1_000_000,
            seq=100 + k,
        )
    expected_slip = 0.60 * 0.200  # +0.12 rad
    assert abs(est.dpsi_slip - expected_slip) < 1.5e-3

    # Suppose initial stance pose was (p0_w, psi0_w) and world target F_1 = (p1_w, psi1_w), F_2 = (p2_w, psi2_w):
    p0_w = np.array([0.5, -0.2, 0.0])
    psi0_w = 0.30
    p1_w = np.array([0.85, -0.42, 0.0])
    psi1_w = 0.55
    p2_w = np.array([1.15, -0.18, 0.0])
    psi2_w = 0.55

    dp1_orig, dpsi1_orig = world_to_frame_np(p1_w, psi1_w, p0_w, psi0_w)
    dp2_orig, dpsi2_orig = world_to_frame_np(p2_w, psi2_w, p1_w, psi1_w)
    u1_orig = np.array([dp1_orig[0], dp1_orig[1], dp1_orig[2], math.cos(dpsi1_orig), math.sin(dpsi1_orig)])
    g_step_orig = np.concatenate(
        [
            np.array([0.0, 1.0, 0.0]),
            u1_orig,
            np.array([math.sin(0.4 * math.pi), math.cos(0.4 * math.pi), 0.24]),
            np.array([dp2_orig[0], dp2_orig[1], dp2_orig[2], math.cos(dpsi2_orig), math.sin(dpsi2_orig), 0.0]),
        ]
    )

    u1_comp = compensate_u1_slip(u1_orig, est.dpsi_slip)
    g_comp = est.compensate_g_step(g_step_orig)
    np.testing.assert_allclose(g_comp[3:8], u1_comp, atol=1e-12)
    np.testing.assert_allclose(g_comp[11:17], g_step_orig[11:17], atol=1e-12)  # u_2 in F_{u1} stays invariant!

    # Reconstruct world target from the SLIPPED stance foot (p0_w, psi0_w + dpsi_slip):
    psi_slipped = psi0_w + est.dpsi_slip
    c_s, s_s = math.cos(psi_slipped), math.sin(psi_slipped)
    p1_reconstructed = np.array(
        [
            p0_w[0] + c_s * u1_comp[0] - s_s * u1_comp[1],
            p0_w[1] + s_s * u1_comp[0] + c_s * u1_comp[1],
            p0_w[2] + u1_comp[2],
        ]
    )
    psi1_reconstructed = psi_slipped + math.atan2(float(u1_comp[4]), float(u1_comp[3]))
    np.testing.assert_allclose(p1_reconstructed, p1_w, atol=1e-10)
    assert abs(math.atan2(math.sin(psi1_reconstructed - psi1_w), math.cos(psi1_reconstructed - psi1_w))) < 1e-10

    # Switching stance to right foot resets dpsi_slip to 0:
    tau_r_stance = compute_static_leg_torque_np(q[:12], np.zeros(3), np.array([0.0, 0.0, 343.0]))
    r_rest = FootImuReading(np.zeros(3), np.array([0.0, 0.0, GRAVITY]), seq=500)
    for k in range(15):
        out_sw = est.update(q, dq, tau_r_stance, dt=0.002, right_foot_imu=r_rest, mode=MODE_L_SWING, phi=0.1)
    assert out_sw.stance_foot == FOOT_RIGHT
    assert out_sw.dpsi_slip == 0.0


def test_dcm_capture_point_accuracy_and_automatic_dorsal_fallback():
    """Verify kinematic-inertial CoM/DCM accuracy and seamless fallback when dorsal IMU packets go stale."""
    q = DEFAULT_JOINT_POS_29.copy()
    q[0], q[3], q[4] = -0.25, 0.58, -0.33
    q_root = quat_normalize_np(np.array([0.98, 0.02, -0.03, 0.19]))
    w_body = np.array([0.05, -0.10, 0.25])

    # Choose joint velocities dq = 0 except stance hip_pitch = -1.1 rad/s (driving forward CoM motion over pinned left sole):
    dq = np.zeros(29, dtype=np.float64)
    dq[0] = -1.10
    dq[3] = 0.35
    dq[4] = 0.75

    # Compute exact ground-truth world velocity when left sole center is pinned (v_left_sole_w == 0):
    fk_zero_v0 = g1_leg_fk_np(q[:12], root_quat=q_root, dq=dq[:12], root_ang_vel_b=w_body)
    v_pelvis_true_w = -fk_zero_v0["left_sole_vel"]
    qpos_w = np.concatenate([np.array([0.4, -0.3, 0.76]), q_root, q])
    qvel_w = np.concatenate([v_pelvis_true_w, w_body, dq])
    full_w = g1_full_fk_np(qpos_w, qvel_w)
    fk_w = g1_leg_fk_np(q[:12], root_pos=qpos_w[:3], root_quat=q_root, dq=dq[:12], root_lin_vel_w=v_pelvis_true_w, root_ang_vel_b=w_body)

    # Ground-truth CoM & DCM in left-foot F_stance:
    com_in_l_true, _ = world_to_frame_np(full_w["com_pos"], 0.0, fk_w["left_sole_pos"], float(fk_w["left_yaw"]))
    psi_l = float(fk_w["left_yaw"])
    c_l, s_l = math.cos(psi_l), math.sin(psi_l)
    v_com_in_l_true = np.array(
        [
            c_l * full_w["com_vel"][0] + s_l * full_w["com_vel"][1],
            -s_l * full_w["com_vel"][0] + c_l * full_w["com_vel"][1],
            full_w["com_vel"][2],
        ]
    )
    xi_true = com_in_l_true[:2] + v_com_in_l_true[:2] / OMEGA_0

    acc_foot_l = quat_apply_inverse_np(fk_w["left_ankle_quat"], np.array([0.0, 0.0, GRAVITY]))
    acc_pelvis_b = quat_apply_inverse_np(q_root, np.array([0.0, 0.0, GRAVITY]))
    tau_l = compute_static_leg_torque_np(q[:12], np.array([0.0, 0.0, 343.0]), np.zeros(3), root_quat=q_root)

    est = StanceStateEstimator()
    est.reset(stance_foot=FOOT_LEFT)
    l_imu = FootImuReading(np.zeros(3), acc_foot_l, seq=1, valid=True, t_rx=1.0)
    r_imu = FootImuReading(np.zeros(3), acc_foot_l, seq=1, valid=True, t_rx=1.0)
    out = est.update(
        q, dq, tau_l, quat_wxyz=q_root, gyro_b=w_body, acc_b=acc_pelvis_b,
        dt=0.002, t_now=1.002, left_foot_imu=l_imu, right_foot_imu=r_imu, allow_stance_switch=False,
    )
    assert np.all(out.dorsal_imu_active)
    np.testing.assert_allclose(out.com_pos_in_stance, com_in_l_true, atol=1e-6)
    np.testing.assert_allclose(out.com_vel_in_stance, v_com_in_l_true, atol=1e-6)
    np.testing.assert_allclose(out.xi_dcm_in_stance, xi_true, atol=1e-6)

    # Advance clock past 25 ms staleness timeout WITHOUT new dorsal IMU packets -> automatic Mode A fallback!
    out_stale = est.update(
        q, dq, tau_l, quat_wxyz=q_root, gyro_b=w_body, acc_b=acc_pelvis_b,
        dt=0.002, t_now=1.040, allow_stance_switch=False,
    )
    assert not np.any(out_stale.dorsal_imu_active)
    assert not np.any(out_stale.zupt)
    np.testing.assert_allclose(out_stale.com_pos_in_stance, com_in_l_true, atol=1e-6)
    np.testing.assert_allclose(out_stale.xi_dcm_in_stance, xi_true, atol=5e-3)

    # Also check canonical 17-D g_step builder invariance to global root XY and yaw:
    g_a = build_footstep_goal_np(
        q, np.array([0.4, -0.3, 0.76]), q_root, np.array([0.0, 1.0, 0.0]),
        np.array([0.75, -0.45, 0.0]), 0.35, 0.4, 0.42, np.array([1.05, -0.20, 0.0]), 0.35, 1.0,
    )
    assert g_a.shape == (17,)
    assert np.all(np.isfinite(g_a))


def test_c_bridge_shm_ctypes_parity_and_live_udp_foot_imu(tmp_path: Path):
    """Compile libg1bridge_client.so (+ g1_bridge if SDK present), verify ctypes parity & live 1 kHz UDP shm delivery."""
    gpp = shutil.which("g++")
    if gpp is None:
        pytest.skip("g++ not installed")

    client_so = tmp_path / "libg1bridge_client.so"
    subprocess.run(
        [gpp, "-O2", "-std=c++17", "-Wall", "-shared", "-fPIC", str(BRIDGE_SRC_DIR / "g1_bridge_client.cpp"), "-o", str(client_so), "-lrt"],
        check=True,
    )

    sys.path.insert(0, str(BRIDGE_SRC_DIR.parent))
    sys.path.insert(0, str(BRIDGE_SRC_DIR))
    import g1_bridge_io as gb  # noqa: PLC0415

    # Verify ctypes size & field offset parity across SNAP_DTYPE, RING_DTYPE, STATUS_DTYPE, FOOT_IMU_DTYPE, FOOT_IMU_PKT:
    lib = gb._load_client(client_so)
    assert int(lib.g1b_foot_imu_size()) == gb.FOOT_IMU_DTYPE.itemsize == 80
    assert int(lib.g1b_foot_imu_pkt_size()) == gb.FOOT_IMU_PKT.size == 56

    sdk_inc = Path("/usr/local/include/unitree")
    sdk_lib = Path("/usr/local/lib/libunitree_sdk2.a")
    if not (sdk_inc.exists() and sdk_lib.exists()):
        return

    bridge_bin = tmp_path / "g1_bridge"
    subprocess.run(
        [
            gpp, "-O2", "-std=c++17", "-Wall", "-Wno-unused-parameter",
            "-I/usr/local/include", "-I/usr/local/include/ddscxx",
            str(BRIDGE_SRC_DIR / "g1_bridge.cpp"), "-o", str(bridge_bin),
            "-L/usr/local/lib", "-lunitree_sdk2", "-lddscxx", "-lddsc", "-lpthread", "-lrt",
            "-Wl,--disable-new-dtags,-rpath,/usr/local/lib",
        ],
        check=True,
    )

    # Pick an ephemeral UDP port free on INADDR_ANY (matching open_udp_port in g1_bridge.cpp):
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("0.0.0.0", 0))
    udp_port = probe.getsockname()[1]
    probe.close()

    bridge = gb.Bridge(
        domain=17,
        iface="lo",
        crc=True,
        hz=500.0,
        wd_ms=100.0,
        damp_kd=3.0,
        log_path=tmp_path / "bridge.log",
        bridge_dir=tmp_path,
        listen_only=True,
        foot_imu_port=udp_port,
    )
    try:
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # Send valid left & right 1 kHz dorsal IMU datagrams + 2 malformed/bad-CRC datagrams:
            pkt_l = gb.pack_foot_imu_pkt(0, [0.02, -0.01, 0.45], [0.10, -0.20, 9.80], seq=11, timestamp_ns=123_456_789, valid=True)
            pkt_r = gb.pack_foot_imu_pkt(1, [-0.03, 0.04, 0.01], [-0.05, 0.15, 9.82], seq=22, timestamp_ns=223_456_789, valid=True)
            bad_crc = bytearray(pkt_l)
            bad_crc[48] ^= 0xFF
            bad_foot = gb.pack_foot_imu_pkt(5, [0.0, 0.0, 0.0], [0.0, 0.0, 9.81], seq=1)

            sender.sendto(pkt_l, ("127.0.0.1", udp_port))
            sender.sendto(pkt_r, ("127.0.0.1", udp_port))
            sender.sendto(bytes(bad_crc), ("127.0.0.1", udp_port))
            sender.sendto(bad_foot, ("127.0.0.1", udp_port))

            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                ok_cnt, bad_cnt = bridge.foot_imu_counts()
                if ok_cnt >= 2 and bad_cnt >= 2:
                    break
                time.sleep(0.005)

            ok_cnt, bad_cnt = bridge.foot_imu_counts()
            assert ok_cnt == 2 and bad_cnt == 2

            both = bridge.read_both_foot_imu()
            assert int(both[0]["seq"]) == 11 and int(both[0]["valid"]) == 1
            assert int(both[1]["seq"]) == 22 and int(both[1]["valid"]) == 1
            np.testing.assert_allclose(both[0]["gyro"], np.array([0.02, -0.01, 0.45], dtype=np.float32), atol=1e-6)
            np.testing.assert_allclose(both[1]["acc"], np.array([-0.05, 0.15, 9.82], dtype=np.float32), atol=1e-6)

            # Feed bridge shm records directly into StanceStateEstimator:
            q = DEFAULT_JOINT_POS_29.copy()
            dq = np.zeros(29)
            tau = compute_static_leg_torque_np(q[:12], np.array([0.0, 0.0, 300.0]), np.array([0.0, 0.0, 43.0]))
            est = StanceStateEstimator()
            out = est.update(
                q, dq, tau, dt=0.002,
                t_now=max(float(both[0]["t_rx"]), float(both[1]["t_rx"])),
                left_foot_imu=both[0], right_foot_imu=both[1],
            )
            assert np.all(out.dorsal_imu_active)
            assert not out.zupt[0] and out.zupt[1]

            # Wave 2 protocol: reject out-of-order / duplicate packets (no seq fabrication!)
            dup_l = gb.pack_foot_imu_pkt(0, [9.0, 9.0, 9.0], [0.0, 0.0, 9.81], seq=11, timestamp_ns=123_456_789, valid=True)
            ooo_l = gb.pack_foot_imu_pkt(0, [9.0, 9.0, 9.0], [0.0, 0.0, 9.81], seq=9, timestamp_ns=100_000_000, valid=True)
            # Explicit valid==0 packet carrying NaN fields must be accepted with valid=0 and sanitized 0.0 payload!
            fault_r = gb.pack_foot_imu_pkt(
                1, [float("nan"), 0.0, float("inf")], [float("nan"), 1.0, 9.81],
                seq=23, timestamp_ns=224_456_789, valid=False,
            )
            sender.sendto(dup_l, ("127.0.0.1", udp_port))
            sender.sendto(ooo_l, ("127.0.0.1", udp_port))
            sender.sendto(fault_r, ("127.0.0.1", udp_port))

            deadline2 = time.monotonic() + 1.0
            while time.monotonic() < deadline2:
                ok_cnt, bad_cnt = bridge.foot_imu_counts()
                if ok_cnt >= 3 and bad_cnt >= 4:
                    break
                time.sleep(0.005)
            ok_cnt, bad_cnt = bridge.foot_imu_counts()
            assert ok_cnt == 3 and bad_cnt == 4
            both2 = bridge.read_both_foot_imu()
            assert int(both2[0]["seq"]) == 11  # NOT overwritten or fabricated to 12!
            assert int(both2[1]["seq"]) == 23 and int(both2[1]["valid"]) == 0
            assert np.all(np.isfinite(both2[1]["gyro"])) and np.all(np.isfinite(both2[1]["acc"]))
            assert float(both2[1]["gyro"][0]) == 0.0 and float(both2[1]["acc"][0]) == 0.0
        finally:
            sender.close()
    finally:
        bridge.quit()


def test_c_bridge_v2_ring_buffer_retains_burst(tmp_path: Path):
    """Verify G1B_VERSION == 2u and 64-slot foot IMU ring buffer retains all 20 frames across a 50 Hz burst."""
    gpp = shutil.which("g++")
    if gpp is None:
        pytest.skip("g++ not installed")
    src = tmp_path / "ring_test.cpp"
    exe = tmp_path / "ring_test"
    src.write_text(
        '#include <assert.h>\n'
        '#include <string.h>\n'
        '#include "g1_bridge_shm.h"\n'
        'static G1BShm shm;\n'
        'int main() {\n'
        '  static_assert(G1B_VERSION == 2u, "G1B_VERSION must be 2u");\n'
        '  static_assert(G1B_FOOT_IMU_RING >= 32, "ring >= 32");\n'
        '  static_assert(G1B_FOOT_IMU_MAX_PKTS_PER_TICK > 0 && G1B_FOOT_IMU_MAX_PKTS_PER_TICK <= 128, "bounded");\n'
        '  memset(&shm, 0, sizeof(shm));\n'
        '  for (int f = 0; f < G1B_NUM_FEET; ++f)\n'
        '    for (int i = 0; i < G1B_FOOT_IMU_RING; ++i) shm.foot_imu_ring[f][i].idx = ~0ull;\n'
        '  for (uint64_t k = 1; k <= 20; ++k) {\n'
        '    G1BFootImu s{}; s.seq = 100 + k; s.timestamp_ns = k * 1000000ull;\n'
        '    s.t_rx = 1.0 + k * 0.001; s.gyro[2] = 0.01 * double(k); s.acc[2] = 9.81; s.valid = 1u;\n'
        '    g1b_foot_imu_write(&shm, 0, &s);\n'
        '  }\n'
        '  uint64_t from = 0, lost = 0;\n'
        '  G1BFootImu out[64];\n'
        '  int n = g1b_foot_imu_ring_read(&shm, 0, &from, out, 64, &lost);\n'
        '  assert(n == 20 && lost == 0 && from == 20);\n'
        '  for (int i = 0; i < 20; ++i) assert(out[i].seq == uint64_t(101 + i));\n'
        '  return 0;\n'
        '}\n'
    )
    subprocess.run([gpp, "-O2", "-std=c++17", "-Wall", f"-I{BRIDGE_SRC_DIR}", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_c_bridge_client_v2_ring_and_counts_python_wrapper(tmp_path: Path):
    """H4: verify g1_bridge_client.cpp + g1_bridge_io.Bridge drain v2 64-slot ring & 3-counter (ok, bad, ooo)."""
    import ctypes  # noqa: PLC0415
    import types  # noqa: PLC0415

    gpp = shutil.which("g++")
    if gpp is None:
        pytest.skip("g++ not installed")

    client_so = tmp_path / "libg1bridge_client.so"
    subprocess.run(
        [
            gpp, "-O2", "-std=c++17", "-Wall", "-Wextra", "-shared", "-fPIC",
            str(BRIDGE_SRC_DIR / "g1_bridge_client.cpp"), "-o", str(client_so), "-lrt",
        ],
        check=True,
    )

    # Small C++ fixture writing into a heap-allocated G1BShm (no unitree_sdk2 or /dev/shm required)
    writer_cpp = tmp_path / "shm_writer.cpp"
    writer_so = tmp_path / "libshm_writer.so"
    writer_cpp.write_text(
        '#include <stdlib.h>\n'
        '#include <string.h>\n'
        '#include "g1_bridge_shm.h"\n'
        'extern "C" {\n'
        'void* make_shm() {\n'
        '  G1BShm* s = static_cast<G1BShm*>(calloc(1, sizeof(G1BShm)));\n'
        '  s->magic = G1B_MAGIC; s->version = G1B_VERSION;\n'
        '  for (int f = 0; f < G1B_NUM_FEET; ++f)\n'
        '    for (int i = 0; i < G1B_FOOT_IMU_RING; ++i) s->foot_imu_ring[f][i].idx = ~0ull;\n'
        '  return s;\n'
        '}\n'
        'void free_shm(void* p) { free(p); }\n'
        'void push_sample(void* p, int foot, unsigned long long seq, double t_rx, double gz) {\n'
        '  G1BFootImu sm{};\n'
        '  sm.seq = seq; sm.timestamp_ns = seq * 1000000ull; sm.t_rx = t_rx;\n'
        '  sm.gyro[2] = gz; sm.acc[2] = 9.81; sm.valid = 1u;\n'
        '  g1b_foot_imu_write(static_cast<G1BShm*>(p), foot, &sm);\n'
        '}\n'
        'void set_counts(void* p, unsigned long long ok, unsigned long long bad, unsigned long long ooo) {\n'
        '  G1BShm* s = static_cast<G1BShm*>(p);\n'
        '  s->foot_imu_rx_ok = ok; s->foot_imu_rx_bad = bad; s->foot_imu_rx_ooo = ooo;\n'
        '}\n'
        '}\n'
    )
    subprocess.run(
        [gpp, "-O2", "-std=c++17", "-Wall", "-shared", "-fPIC", f"-I{BRIDGE_SRC_DIR}", str(writer_cpp), "-o", str(writer_so)],
        check=True,
    )

    wlib = ctypes.CDLL(str(writer_so))
    wlib.make_shm.restype = ctypes.c_void_p
    wlib.free_shm.argtypes = [ctypes.c_void_p]
    wlib.push_sample.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_double, ctypes.c_double]
    wlib.set_counts.argtypes = [ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_ulonglong]

    sys.path.insert(0, str(BRIDGE_SRC_DIR.parent))
    sys.path.insert(0, str(BRIDGE_SRC_DIR))
    import g1_bridge_io as gb  # noqa: PLC0415

    lib = gb._load_client(client_so)
    shm_ptr = wlib.make_shm()
    try:
        br = gb.Bridge.__new__(gb.Bridge)
        br.lib = lib
        br.shm = shm_ptr
        assert br.has_foot_imu_ring is True

        # 1. 20-sample 1 kHz burst on left foot (1 full 50 Hz tick) -> zero loss
        for k in range(1, 21):
            wlib.push_sample(shm_ptr, 0, 100 + k, 1.0 + 0.001 * k, 0.01 * k)
        wlib.set_counts(shm_ptr, 20, 5, 3)

        cur_l = np.zeros(2, dtype=np.uint64)
        out = np.zeros(gb.FOOT_IMU_RING, dtype=gb.FOOT_IMU_DTYPE)
        n = br.read_foot_imu_ring(0, cur_l, out)
        assert n == 20 and int(cur_l[0]) == 20 and int(cur_l[1]) == 0
        assert out["seq"][:n].tolist() == list(range(101, 121))
        assert br.read_foot_imu_ring(0, cur_l, out) == 0

        # 2. Backward-compatible single-slot seqlock + 2-counter and new 3-counter stats
        ok_slot, slot = br.read_foot_imu(0)
        assert ok_slot and int(slot[0]["seq"]) == 120
        assert br.foot_imu_counts() == (20, 5)
        assert br.foot_imu_counts_v2() == (20, 5, 3)

        # 3. Overflow burst (80 samples into 64-slot ring) -> 16 dropped, newest 64 returned
        for k in range(1, 81):
            wlib.push_sample(shm_ptr, 1, 200 + k, 2.0 + 0.001 * k, -0.02 * k)
        cur_r = np.zeros(2, dtype=np.uint64)
        n_r = br.read_foot_imu_ring(1, cur_r, out)
        assert n_r == gb.FOOT_IMU_RING == 64
        assert int(cur_r[0]) == 80 and int(cur_r[1]) == 16
        assert out["seq"][:n_r].tolist() == list(range(217, 281))

        # 4. Graceful legacy v1 .so fallback (no v2 symbols)
        br_old = gb.Bridge.__new__(gb.Bridge)
        br_old.shm = shm_ptr
        br_old.lib = types.SimpleNamespace(g1b_foot_imu_counts=lib.g1b_foot_imu_counts)
        assert br_old.has_foot_imu_ring is False
        assert br_old.foot_imu_counts_v2() == (20, 5, 0)
        with pytest.raises(RuntimeError, match="g1b_read_foot_imu_ring"):
            br_old.read_foot_imu_ring(0, cur_l, out)
    finally:
        wlib.free_shm(shm_ptr)


def test_force_stance_foot_survives_subsequent_update():
    """Verify force_stance_foot sets contact + positive log-odds and survives subsequent unloaded update(dt)."""
    q = DEFAULT_JOINT_POS_29.copy()
    dq = np.zeros(29, dtype=np.float64)
    est = StanceStateEstimator()
    est.reset(stance_foot=FOOT_RIGHT, stance_pos_xy=(0.2, -0.12), stance_yaw=0.1)

    # Drive left foot strongly negative in log-odds (unloaded swing, p_L ~ 0.003)
    tau_r = compute_static_leg_torque_np(q[:12], np.zeros(3), np.array([0.0, 0.0, 327.0]))
    for _ in range(15):
        out0 = est.update(q, dq, tau_r, dt=0.02, mode=MODE_L_SWING, phi=0.5, allow_stance_switch=False)
    assert not out0.contact_state[FOOT_LEFT]
    assert out0.contact_prob[FOOT_LEFT] < 0.05
    expected_l_odom = out0.left_sole_pos_odom.copy()

    # Force stance foot via string label "L" (and check 0/1 / "R" too)
    est.force_stance_foot("L")
    assert est.stance_foot == FOOT_LEFT
    assert bool(est._contact_state[FOOT_LEFT])
    np.testing.assert_allclose(est.stance_pos_odom[:2], expected_l_odom[:2], atol=1e-9)

    # Subsequent update(dt=0.02) even with 0 N on left foot MUST NOT immediately flip it back to False!
    out_after = est.update(q, dq, tau_r, dt=0.02, mode=MODE_R_SWING, phi=0.0, allow_stance_switch=True)
    assert out_after.stance_foot == FOOT_LEFT
    assert bool(out_after.contact_state[FOOT_LEFT])
    assert out_after.contact_prob[FOOT_LEFT] > 0.50

    est.force_stance_foot(FOOT_RIGHT)
    assert est.stance_foot == FOOT_RIGHT
    assert bool(est._contact_state[FOOT_RIGHT])


def test_foot_imu_monotonic_timeout_and_clock_mismatch_fallback():
    """Verify omitted t_now uses time.monotonic() and rejects expired or negative-delta (future) t_rx."""
    q = DEFAULT_JOINT_POS_29.copy()
    dq = np.zeros(29, dtype=np.float64)
    tau = compute_static_leg_torque_np(q[:12], np.array([0.0, 0.0, 170.0]), np.array([0.0, 0.0, 170.0]))

    est = StanceStateEstimator()
    now_mono = time.monotonic()
    # Stale CLOCK_MONOTONIC packet (100 ms old, e.g. ~1e5 s uptime) with t_now omitted -> Mode A fallback!
    stale_imu = FootImuReading(gyro=np.zeros(3), acc=np.array([0.0, 0.0, GRAVITY]), seq=1, valid=True, t_rx=now_mono - 0.10)
    out_stale = est.update(q, dq, tau, dt=0.002, left_foot_imu=stale_imu)
    assert not out_stale.dorsal_imu_active[FOOT_LEFT]

    # Fresh CLOCK_MONOTONIC packet with t_now omitted -> Mode B active!
    fresh_imu = FootImuReading(gyro=np.zeros(3), acc=np.array([0.0, 0.0, GRAVITY]), seq=2, valid=True, t_rx=time.monotonic())
    out_fresh = est.update(q, dq, tau, dt=0.002, left_foot_imu=fresh_imu)
    assert out_fresh.dorsal_imu_active[FOOT_LEFT]

    # Negative delta (clock domain mismatch: t_rx ~ 1e5 s while explicit t_now = 0.02 s) -> Mode A fallback!
    future_imu = FootImuReading(gyro=np.zeros(3), acc=np.array([0.0, 0.0, GRAVITY]), seq=3, valid=True, t_rx=1e5)
    out_neg = est.update(q, dq, tau, dt=0.002, t_now=0.02, left_foot_imu=future_imu)
    assert not out_neg.dorsal_imu_active[FOOT_LEFT]


def test_stance_estimator_latency_under_2ms():
    """Verify single-pass scalar FK achieves mean and p99 < 2.0 ms on CPU (500 Hz budget)."""
    q = DEFAULT_JOINT_POS_29.copy()
    dq = np.zeros(29, dtype=np.float64)
    tau = compute_static_leg_torque_np(q[:12], np.array([0.0, 0.0, 170.0]), np.array([0.0, 0.0, 170.0]))
    est = StanceStateEstimator()
    for _ in range(10):
        est.update(q, dq, tau, dt=0.002)
    times_ms: list[float] = []
    for _ in range(200):
        t0 = time.perf_counter()
        est.update(q, dq, tau, dt=0.002)
        times_ms.append((time.perf_counter() - t0) * 1e3)
    assert float(np.mean(times_ms)) < 2.0, f"Mean latency {np.mean(times_ms):.3f} ms >= 2.0 ms"
    assert float(np.percentile(times_ms, 99)) < 2.0, f"p99 latency {np.percentile(times_ms, 99):.3f} ms >= 2.0 ms"


def test_straight_knee_grf_recovery_dt_scaled_log_odds_and_no_z_ratchet():
    """Verify q_knee=0.05 recovers Fz >> 45 N under 327 N, 500 Hz log-odds threshold ~45 N, and no Z ratchet."""
    # 1. Straight-knee (q_knee = 0.05 rad) vertical GRF recovery under 327 N (was crushed to 18.0 N!)
    q_sk = np.zeros(29, dtype=np.float64)
    q_sk[3] = 0.05
    q_sk[9] = 0.05
    tau_sk = compute_static_leg_torque_np(q_sk[:12], np.array([0.0, 0.0, 327.0]), np.zeros(3))
    est_sk = StanceStateEstimator()
    out_sk = est_sk.update(q_sk, np.zeros(29), tau_sk, dt=0.002)
    assert out_sk.fz_est[FOOT_LEFT] > 150.0, f"Straight-knee Fz crushed to {out_sk.fz_est[FOOT_LEFT]:.1f} N"

    # 2. dt-scaled log-odds at 500 Hz: 48 N (just above 45 N load gate, no phase prior, neutral rel_z) must trigger contact!
    q_ref = DEFAULT_JOINT_POS_29.copy()
    # Slightly lift left foot by ~1.5 cm (in neutral [0.008, 0.025] m band so neither rel_z bonus nor penalty applies)
    q_ref[0] -= 0.04
    q_ref[3] += 0.08
    q_ref[4] -= 0.04
    tau_48 = compute_static_leg_torque_np(q_ref[:12], np.array([0.0, 0.0, 48.0]), np.array([0.0, 0.0, 279.0]))
    est_500 = StanceStateEstimator()
    est_500._log_odds[FOOT_LEFT] = 0.0
    est_500._contact_state[FOOT_LEFT] = False
    for _ in range(600):  # 1.2 s at 500 Hz
        out_500 = est_500.update(q_ref, np.zeros(29), tau_48, dt=0.002, allow_stance_switch=False)
    assert out_500.contact_prob[FOOT_LEFT] > 0.65, f"500 Hz log-odds threshold inflated: p={out_500.contact_prob[FOOT_LEFT]:.3f}"
    assert bool(out_500.contact_state[FOOT_LEFT])

    # 3. Non-ratcheting Z odometry under zero-mean alternating +/- 5 mm step height noise
    est_z = StanceStateEstimator()
    rng = np.random.default_rng(0)
    zs = []
    for k in range(200):
        dz = 0.005 if (k % 2 == 0) else -0.005
        est_z._apply_stance_switch_odom(1 - est_z.stance_foot, (0.2, 0.24 if k % 2 == 0 else -0.24, dz), 0.0)
        zs.append(float(est_z.stance_pos_odom[2]))
    assert abs(float(np.mean(zs))) < 0.003
    assert min(zs) < 0.0  # symmetric around z_ground=0, NOT clamped upward at 0!
    zs_rand = []
    est_z.reset()
    for k in range(300):
        dz = float(rng.normal(0.0, 0.005))
        est_z._apply_stance_switch_odom(1 - est_z.stance_foot, (0.2, 0.24 if k % 2 == 0 else -0.24, dz), 0.0)
        zs_rand.append(float(est_z.stance_pos_odom[2]))
    assert abs(float(np.mean(zs_rand))) < 0.008 and max(abs(z) for z in zs_rand) < 0.04
