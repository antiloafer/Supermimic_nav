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
    """Verify stance_estimator imports cleanly with zero torch/mjlab loaded (PC2 Orin NX requirement)."""
    code = (
        "import sys; "
        "import supermimic.deploy.stance_estimator as se; "
        "bad = [m for m in sys.modules if m == 'torch' or m.startswith('torch.') or m == 'mjlab' or m.startswith('mjlab.')]; "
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

    # Pick an ephemeral localhost UDP port:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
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
            out = est.update(q, dq, tau, dt=0.002, t_now=float(both[0]["t_rx"]), left_foot_imu=both[0], right_foot_imu=both[1])
            assert np.all(out.dorsal_imu_active)
            assert not out.zupt[0] and out.zupt[1]
        finally:
            sender.close()
    finally:
        bridge.quit()
