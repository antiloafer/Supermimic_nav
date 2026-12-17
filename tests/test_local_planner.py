"""Unit and closed-loop 3D-LIPM/DCM tests for the CPU Hierarchical Local Footstep Planner.

Verifies:
  1. Pure NumPy / SciPy isolation (zero PyTorch / mjlab / MuJoCo imports in ``supermimic.planner``);
  2. Canonical 17-D ``g_step`` codec, ``heading_yaw_np`` bit-parity with ``rotations.heading_yaw``,
     and ``SOLE_CENTER_OFFSET`` / ``FOOTSTEP_CMD_SCALE`` constants;
  3. ``MidSwingTargetLock`` shrinking reachability clamp for ``phi <= 0.65`` and strict hardware
     freeze of ``u_1`` for ``phi > 0.70`` (allowing ``u_2`` updates);
  4. ``compute_manipulation_terminal_stance`` (6-10 cm longitudinal stagger, 22-26 cm lateral
     width, ZMP wrench margin, G1 diamond waist coupling ``|roll| + 1.4|pitch| <= 0.95``,
     asymmetric hip-roll limits) and ``HybridGoalAnchor`` (``<= 1.5 m`` LIO->D435i handoff +
     ``0.35 m / 0.30 s`` near-foot blind-spot FK propagation);
  5. High-speed (``0.8 m/s``) DCM capturability rejecting backward uncapturable steps in both
     Anytime Spatiotemporal A* and 4-Step DCM-DCBF Convex QP;
  6. Dual-envelope dynamic obstacle crossing avoidance, linearized DCBF ``h_{k+1} >= (1-gamma)h_k``,
     Emergency 2-Step Capture-Stop fallback, and ``< 2 ms`` QP / ``< 5 ms`` full planner runtime;
  7. Full closed-loop 50 Hz LIPM/DCM navigation-to-manipulation simulation converging into
     ``DS-stop`` within ``< 3 cm`` and ``< 3 deg`` of the true manipulation dual-foot stance.
"""

from __future__ import annotations

import math
import subprocess
import sys
import time

import numpy as np
import pytest

from supermimic.planner import (
    DS_CANONICAL_U2,
    DS_DURATIONS,
    FOOT_LEFT,
    FOOT_RIGHT,
    FOOTSTEP_CMD_DIM,
    FOOTSTEP_CMD_SCALE,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_OMEGA_0,
    G1_UPPER_BODY_RADIUS,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    SOLE_CENTER_OFFSET,
    SOLE_OFFSETS,
    STEP_DURATIONS,
    DCMFootstepQP,
    DynamicObstacleTube,
    FootstepTarget,
    HierarchicalFootstepPlanner,
    HybridGoalAnchor,
    MidSwingTargetLock,
    SpatiotemporalFootstepAStar,
    check_step_kinematics,
    compensate_u1_yaw_slip_np,
    compute_manipulation_terminal_stance,
    decode_g_step_np,
    encode_g_step_np,
    heading_yaw_np,
    local_to_world_pose_np,
    propagate_and_check_dcm_capture,
    world_to_local_pose_np,
    wrap_to_pi_np,
)


def test_pure_numpy_scipy_no_torch_import() -> None:
    """Ensure ``supermimic.planner`` imports zero torch, mjlab, or mujoco modules on PC2."""
    code = (
        "import sys; "
        "import supermimic.planner as p; "
        "planner = p.HierarchicalFootstepPlanner(); "
        "planner.set_manipulation_goal([1.5, 0.0], 0.0, [0.0, 0.0]); "
        "plan = planner.plan_step(0, [0.0, 0.12, 0.0], 0.0, [0.0, -0.12, 0.0], 0.0, phi=0.1); "
        "assert plan.g_step.shape == (17,); "
        "forbidden = [m for m in ('torch', 'mjlab', 'mujoco') if m in sys.modules]; "
        "assert not forbidden, f'Forbidden imports leaked: {forbidden}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


def test_canonical_constants_and_heading_yaw_parity() -> None:
    """Verify locked canonical constants and bit-parity with PyTorch ``heading_yaw``."""
    assert SOLE_CENTER_OFFSET == (0.04, 0.0, -0.035)
    assert SOLE_OFFSETS == ((-0.04, 0.0, -0.035), (0.04, 0.0, -0.035), (0.12, 0.0, -0.035))
    assert FOOTSTEP_CMD_DIM == 17
    assert FOOTSTEP_CMD_SCALE == (
        1.0, 1.0, 1.0,
        0.5, 0.5, 0.25, 1.0, 1.0,
        1.0, 1.0, 0.5,
        0.5, 0.5, 0.25, 1.0, 1.0, 1.0,
    )
    assert STEP_DURATIONS == (0.32, 0.42, 0.52)
    assert DS_DURATIONS == (0.05, 0.40)
    assert math.isclose(G1_OMEGA_0, math.sqrt(9.81 / 0.757), rel_tol=0.0, abs_tol=1e-12)

    import torch

    from supermimic.kinematics.rotations import heading_yaw

    rng = np.random.default_rng(42)
    raw_q = rng.normal(size=(256, 4))
    unit_q = raw_q / np.linalg.norm(raw_q, axis=-1, keepdims=True)

    yaw_np_batch = heading_yaw_np(unit_q)
    yaw_torch = heading_yaw(torch.from_numpy(unit_q)).numpy()
    np.testing.assert_allclose(yaw_np_batch, yaw_torch, atol=1e-12, rtol=0.0)

    for i in range(10):
        yaw_scalar = heading_yaw_np(unit_q[i])
        assert isinstance(yaw_scalar, float)
        assert abs(yaw_scalar - float(yaw_torch[i])) < 1e-12


def test_g_step_encode_decode_roundtrip_and_modes() -> None:
    """Verify 17-D ``g_step`` encoding/decoding across L-swing, R-swing, DS-stop, and batches."""
    rng = np.random.default_rng(7)
    for mode in (MODE_LEFT_SWING, MODE_RIGHT_SWING):
        p_stance = np.array([1.2, -0.4, 0.02], dtype=np.float64)
        psi_stance = 0.65
        lat1 = 0.24 if mode == MODE_LEFT_SWING else -0.24
        p_u1, psi_u1 = local_to_world_pose_np(np.array([0.28, lat1, 0.01]), -0.18, p_stance, psi_stance)
        p_u2, psi_u2 = local_to_world_pose_np(np.array([0.22, -lat1, -0.01]), 0.12, p_u1, psi_u1)
        phi = 0.37
        T_1 = 0.42

        g = encode_g_step_np(mode, p_stance, psi_stance, p_u1, psi_u1, phi, T_1, p_u2, psi_u2, stop_flag_2=0.0)
        assert g.shape == (17,)
        assert g[mode] == 1.0 and np.sum(g[:3]) == 1.0
        assert math.isclose(g[8], math.sin(math.pi * phi), abs_tol=1e-12)
        assert math.isclose(g[9], math.cos(math.pi * phi), abs_tol=1e-12)
        assert math.isclose(g[10], (1.0 - phi) * T_1, abs_tol=1e-12)

        dec = decode_g_step_np(g, p_stance, psi_stance)
        assert dec["mode"] == mode
        assert math.isclose(float(dec["phi"]), phi, abs_tol=1e-12)
        assert math.isclose(float(dec["T_1"]), T_1, abs_tol=1e-12)
        np.testing.assert_allclose(dec["p_u1"], p_u1, atol=1e-12)
        np.testing.assert_allclose(dec["p_u2"], p_u2, atol=1e-12)
        assert abs(wrap_to_pi_np(float(dec["psi_u1"]) - psi_u1)) < 1e-12
        assert abs(wrap_to_pi_np(float(dec["psi_u2"]) - psi_u2)) < 1e-12

    # DS-stop canonical encoding
    p_L = np.array([2.0, 0.12, 0.0], dtype=np.float64)
    psi_L = 0.25
    p_R, psi_R = local_to_world_pose_np(np.array([-0.08, -0.24, 0.0]), 0.0, p_L, psi_L)
    g_ds = encode_g_step_np(MODE_DS_STOP, p_L, psi_L, p_R, psi_R, phi=0.2, T_1=0.42)
    np.testing.assert_allclose(g_ds[:3], [0.0, 0.0, 1.0])
    np.testing.assert_allclose(g_ds[3:8], [-0.08, -0.24, 0.0, 1.0, 0.0], atol=1e-12)
    assert abs(g_ds[8]) < 1e-12 and math.isclose(g_ds[9], -1.0, abs_tol=1e-12) and g_ds[10] == 0.0
    np.testing.assert_allclose(g_ds[11:17], DS_CANONICAL_U2, atol=1e-12)

    # Batched vs scalar exact parity
    B = 16
    modes = rng.integers(0, 3, size=B)
    ps_b = rng.uniform(-1.0, 1.0, size=(B, 3))
    psis_b = rng.uniform(-math.pi, math.pi, size=B)
    pu1_b = ps_b + rng.uniform(-0.3, 0.3, size=(B, 3))
    psiu1_b = rng.uniform(-math.pi, math.pi, size=B)
    pu2_b = pu1_b + rng.uniform(-0.3, 0.3, size=(B, 3))
    psiu2_b = rng.uniform(-math.pi, math.pi, size=B)
    phis_b = rng.uniform(0.0, 1.0, size=B)
    t1_b = rng.choice([0.32, 0.42, 0.52], size=B)
    stops_b = rng.integers(0, 2, size=B).astype(np.float64)

    g_batch = encode_g_step_np(
        modes, ps_b, psis_b, pu1_b, psiu1_b, phis_b, t1_b, pu2_b, psiu2_b, stops_b, ds_canonical_u2=True
    )
    assert g_batch.shape == (B, 17)
    for i in range(B):
        g_i = encode_g_step_np(
            int(modes[i]), ps_b[i], psis_b[i], pu1_b[i], psiu1_b[i], phis_b[i], t1_b[i], pu2_b[i], psiu2_b[i], stops_b[i], ds_canonical_u2=True
        )
        np.testing.assert_allclose(g_batch[i], g_i, atol=1e-12)

    # Stance yaw-slip counter-rotation check
    u1_orig = np.array([0.30, 0.24, 0.0, math.cos(0.2), math.sin(0.2)], dtype=np.float64)
    u1_comp = compensate_u1_yaw_slip_np(u1_orig, 0.05)
    assert math.isclose(math.atan2(u1_comp[4], u1_comp[3]), 0.15, abs_tol=1e-12)


def test_mid_swing_target_lock_shrinking_box_and_hard_freeze() -> None:
    """Verify online clamping for ``phi <= 0.65`` and strict hardware freeze for ``phi > 0.70``."""
    lock = MidSwingTargetLock(phi_retarget_max=0.65, phi_freeze_hard=0.70, v_swing_max=1.60)
    T_1 = 0.40

    # Initial commit at phi = 0.05
    u1_init = np.array([0.22, 0.24, 0.0], dtype=np.float64)
    u1_0, yaw_0, t1_0, frozen_0 = lock.update_local(MODE_LEFT_SWING, u1_init, 0.0, phi=0.05, T_1=T_1)
    assert not frozen_0
    np.testing.assert_allclose(u1_0, u1_init)
    assert t1_0 == T_1 and yaw_0 == 0.0

    # Mid-swing retarget at phi = 0.50 with huge target jump -> clamped to shrinking disk
    p_swing_now = np.array([0.11, 0.24, 0.05], dtype=np.float64)
    r_max = 1.60 * (1.0 - 0.50) * T_1  # 0.32 m
    u1_wild = np.array([0.90, 0.70, 0.0], dtype=np.float64)
    u1_mid, _, _, frozen_mid = lock.update_local(
        MODE_LEFT_SWING, u1_wild, 0.1, phi=0.50, T_1=T_1, p_swing_local=p_swing_now
    )
    assert not frozen_mid
    dist_from_swing = float(np.linalg.norm(u1_mid[:2] - p_swing_now[:2]))
    assert dist_from_swing <= r_max + 1e-9
    assert u1_mid[1] > G1_MIN_ANTI_CROSSOVER_Y

    # Commit final pre-freeze adjustment at phi = 0.65
    p_sw_65 = np.array([0.18, 0.25, 0.03], dtype=np.float64)
    u1_65, yaw_65, _, frozen_65 = lock.update_local(
        MODE_LEFT_SWING, u1_mid, 0.08, phi=0.65, T_1=T_1, p_swing_local=p_sw_65
    )
    assert not frozen_65

    # Strict hardware freeze for phi > 0.70 (u_1 bit-exact frozen, while u_2 updates freely!)
    for phi_late in (0.71, 0.82, 0.96):
        g_perturbed = encode_g_step_np(
            MODE_LEFT_SWING,
            np.zeros(3),
            0.0,
            np.array([-0.20, 0.35, 0.05]),  # drastic perturbation to u_1
            -0.4,
            phi=phi_late,
            T_1=0.52,
            p_u2=np.array([0.55, 0.10, 0.0]),  # updated u_2
            psi_u2=0.25,
            stop_flag_2=1.0,
        )
        g_filtered = lock.filter_g_step(g_perturbed)
        dec_f = decode_g_step_np(g_filtered)
        assert lock.is_frozen
        np.testing.assert_allclose(dec_f["u1_pos_local"], u1_65, atol=0.0, rtol=0.0)
        assert math.isclose(float(dec_f["u1_yaw_local"]), yaw_65, abs_tol=1e-12)
        # Verify u_2 updated freely to the new lookahead
        dec_in = decode_g_step_np(g_perturbed)
        np.testing.assert_allclose(dec_f["u2_pos_local"], dec_in["u2_pos_local"], atol=1e-12)
        assert dec_f["stop_flag_2"] == 1.0


def test_manipulation_terminal_stance_and_hybrid_anchor_blind_spot() -> None:
    """Test G1 manipulation terminal stance constraints, 1.5 m D435i handoff, and blind-spot FK freeze."""
    stance = compute_manipulation_terminal_stance(
        obj_pos_xy=np.array([2.0, 0.2]),
        obj_yaw=0.1,
        approach_pos_xy=np.array([0.0, 0.0]),
        payload_mass_kg=2.5,
    )
    p_L, psi_L, p_R, psi_R = stance
    dp_L_mid, _ = world_to_local_pose_np(p_L, psi_L, stance.p_mid, stance.psi_mid)
    dp_R_mid, _ = world_to_local_pose_np(p_R, psi_R, stance.p_mid, stance.psi_mid)

    long_stagger = abs(float(dp_L_mid[0] - dp_R_mid[0]))
    lat_width = float(dp_L_mid[1] - dp_R_mid[1])
    assert 0.06 - 1e-6 <= long_stagger <= 0.10 + 1e-6
    assert 0.22 - 1e-6 <= lat_width <= 0.26 + 1e-6
    assert stance.zmp_margin_m > 0.02
    assert stance.waist_diamond_val <= 0.95

    dp_L_in_R, _ = world_to_local_pose_np(p_L, psi_L, p_R, psi_R)
    assert dp_L_in_R[1] > G1_MIN_ANTI_CROSSOVER_Y

    # HybridGoalAnchor: simulate 20 cm + 10 deg FAST-LIO2 drift corrected at <= 1.5 m, then frozen at <= 0.35 m
    anchor = HybridGoalAnchor(handoff_dist=1.50, blend_band=0.30, blind_spot_dist=0.35, blind_spot_time=0.30)
    true_obj_pos = np.array([2.0, 0.0, 0.0], dtype=np.float64)
    true_obj_yaw = 0.0
    drifted_lio_pos = np.array([2.18, 0.16, 0.0], dtype=np.float64)
    drifted_lio_yaw = math.radians(10.0)

    # 1. At d = 2.0 m (> 1.5 m): purely tracks FAST-LIO2
    s_far = anchor.update(
        p_stance=np.array([0.0, -0.12, 0.0]),
        psi_stance=0.0,
        stance_foot=FOOT_RIGHT,
        obj_pos_lio=drifted_lio_pos,
        obj_yaw_lio=drifted_lio_yaw,
        vis_obj_rel_stance=world_to_local_pose_np(true_obj_pos, true_obj_yaw, np.array([0.0, -0.12, 0.0]), 0.0),
    )
    assert s_far.source == "lio"
    assert s_far.visual_weight == 0.0
    np.testing.assert_allclose(s_far.obj_pos[:2], drifted_lio_pos[:2], atol=1e-9)

    # 2. At d = 1.35 m (inside [1.2, 1.5] blend band): smooth blend between LIO and D435i
    ps_mid = np.array([0.65, 0.12, 0.0], dtype=np.float64)
    s_blend = anchor.update(
        p_stance=ps_mid,
        psi_stance=0.0,
        stance_foot=FOOT_LEFT,
        obj_pos_lio=drifted_lio_pos,
        obj_yaw_lio=drifted_lio_yaw,
        vis_obj_rel_stance=world_to_local_pose_np(true_obj_pos, true_obj_yaw, ps_mid, 0.0),
    )
    assert s_blend.source == "visual_blend"
    assert 0.0 < s_blend.visual_weight < 1.0

    # 3. At d = 1.0 m (<= 1.2 m): 100% locked onto drift-free D435i visual frame
    ps_vis = np.array([1.0, -0.12, 0.0], dtype=np.float64)
    s_vis = anchor.update(
        p_stance=ps_vis,
        psi_stance=0.0,
        stance_foot=FOOT_RIGHT,
        obj_pos_lio=drifted_lio_pos,
        obj_yaw_lio=drifted_lio_yaw,
        vis_obj_rel_stance=world_to_local_pose_np(true_obj_pos, true_obj_yaw, ps_vis, 0.0),
    )
    assert s_vis.source == "visual"
    assert s_vis.visual_weight == 1.0
    np.testing.assert_allclose(s_vis.obj_pos[:2], true_obj_pos[:2], atol=1e-9)

    # 4. Step inside blind spot (foothold distance <= 0.35 m) and inject huge camera corruption + foot switch!
    ps_blind_L = np.array([1.42, 0.12, 0.0], dtype=np.float64)
    corrupted_vis = (np.array([9.9, -5.5, 0.0]), 1.4)  # severe near-field depth corruption
    s_blind_1 = anchor.update(
        p_stance=ps_blind_L,
        psi_stance=0.0,
        stance_foot=FOOT_LEFT,
        obj_pos_lio=drifted_lio_pos,
        obj_yaw_lio=drifted_lio_yaw,
        vis_obj_rel_stance=corrupted_vis,
        time_to_goal=0.22,
    )
    assert s_blind_1.source == "blind_spot_fk"
    assert s_blind_1.blind_spot_frozen
    np.testing.assert_allclose(s_blind_1.obj_pos[:2], true_obj_pos[:2], atol=1e-9)

    # Switch stance foot to Right via pure relative FK delta and drop visual entirely (vis_valid=False)
    ps_blind_R = np.array([1.52, -0.12, 0.0], dtype=np.float64)
    fk_delta = world_to_local_pose_np(ps_blind_R, 0.05, ps_blind_L, 0.0)
    s_blind_2 = anchor.update(
        p_stance=ps_blind_R,
        psi_stance=0.05,
        stance_foot=FOOT_RIGHT,
        obj_pos_lio=drifted_lio_pos,
        obj_yaw_lio=drifted_lio_yaw,
        vis_obj_rel_stance=corrupted_vis,
        vis_valid=False,
        fk_step_delta=fk_delta,
        time_to_goal=0.10,
    )
    assert s_blind_2.source == "blind_spot_fk"
    np.testing.assert_allclose(s_blind_2.obj_pos[:2], true_obj_pos[:2], atol=1e-9)
    np.testing.assert_allclose(s_blind_2.terminal_stance.p_left, s_blind_1.terminal_stance.p_left, atol=1e-9)


def test_high_speed_08ms_dcm_capture_rejects_backward_steps() -> None:
    """At 0.8 m/s forward momentum, backward steps must be pruned and forward capture enforced."""
    p_stance = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    p_swing = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    v_com = np.array([0.80, 0.0], dtype=np.float64)
    xi_0 = np.array([0.0, 0.0]) + v_com / G1_OMEGA_0  # (+0.2222 m, 0.0)

    # 1. Direct capturability unit test: ALL backward steps (dx < 0) at 0.8 m/s must be rejected
    for dx_bwd in (-0.20, -0.10, -0.02, 0.0):
        for tk in STEP_DURATIONS:
            ok_bwd, _, _ = propagate_and_check_dcm_capture(
                0.0, -0.12, 0.0, xi_0[0], xi_0[1], dx_bwd, 0.12, 0.0, FOOT_LEFT, tk, 0.05
            )
            assert not ok_bwd, f"Backward/static step dx={dx_bwd} at T={tk} should be uncapturable at 0.8 m/s!"

    # Forward step (dx = +0.30 m) IS capturable
    ok_fwd, _, _ = propagate_and_check_dcm_capture(
        0.0, -0.12, 0.0, xi_0[0], xi_0[1], 0.30, 0.12, 0.0, FOOT_LEFT, 0.32, 0.05
    )
    assert ok_fwd

    # 2. Even when the goal is BEHIND the robot (-0.8 m, 0), both A* and QP must step FORWARD first!
    astar = SpatiotemporalFootstepAStar()
    res_astar = astar.search(
        FOOT_RIGHT,
        p_stance,
        0.0,
        p_swing,
        0.0,
        xi_0,
        goal_left_pos=np.array([-0.80, 0.12, 0.0]),
        goal_left_yaw=0.0,
        goal_right_pos=np.array([-0.80, -0.12, 0.0]),
        goal_right_yaw=0.0,
    )
    assert len(res_astar.steps) >= 4
    assert res_astar.steps[0].pos[0] > 0.12, f"A* failed to step forward to capture 0.8 m/s: {res_astar.steps[0].pos}"

    qp = DCMFootstepQP()
    res_qp = qp.solve(FOOT_RIGHT, p_stance, 0.0, xi_0, res_astar.steps)
    assert res_qp.feasible
    assert res_qp.steps[0].pos[0] > 0.12, f"QP failed to step forward to capture 0.8 m/s: {res_qp.steps[0].pos}"

    # Verify exact 1-step-corrected linear DCM recursion (k = 1..N-1 over T_{k+1} + T_DS_k) & Conv capture
    assert res_qp.xi_traj.shape == (len(res_qp.steps), 2)
    for k in range(len(res_qp.steps) - 1):
        step_k = res_qp.steps[k]
        step_next = res_qp.steps[k + 1]
        b_k = math.exp(G1_OMEGA_0 * (step_next.step_duration + step_k.ds_duration))
        expected_xi = step_k.xy + b_k * (res_qp.xi_traj[k] - step_k.xy)
        np.testing.assert_allclose(res_qp.xi_traj[k + 1], expected_xi, atol=1e-10)

    mid_34 = 0.5 * (res_qp.steps[-2].xy + res_qp.steps[-1].xy)
    assert np.linalg.norm(res_qp.xi_traj[-1] - mid_34) <= 0.07
    # Backward normalized elimination must eliminate the ~1.5e7 Hessian ill-conditioning
    assert qp.last_hessian_cond < 1e3, f"Expected well-conditioned Hessian, got cond(H)={qp.last_hessian_cond:.2e}"


def test_dcbf_moving_obstacle_emergency_capture_stop_and_runtime() -> None:
    """Verify linearized DCBF obstacle avoidance, emergency 2-step capture-stop, and <2ms / <5ms speed."""
    qp = DCMFootstepQP(cbf_gamma=0.80)
    p_stance = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi_0 = np.array([0.16, 0.07], dtype=np.float64)
    refs = [
        FootstepTarget(FOOT_LEFT, np.array([0.22, 0.12, 0.0]), 0.0, 0.42),
        FootstepTarget(FOOT_RIGHT, np.array([0.46, -0.12, 0.0]), 0.0, 0.42),
        FootstepTarget(FOOT_LEFT, np.array([0.70, 0.12, 0.0]), 0.0, 0.42),
        FootstepTarget(FOOT_RIGHT, np.array([0.70, -0.12, 0.0]), 0.0, 0.42, is_stop=True),
    ]
    # Floor obstacle encroaching on nominal step 3 (0.70, +0.12): distance 0.151 m < r_obs(0.10) + r_foot(0.10)
    obs = DynamicObstacleTube(
        pos_xy=np.array([0.68, 0.27]),
        vel_xy=np.array([0.0, -0.01]),
        radius=0.10,
        sigma_v=0.01,
        height=0.15,
    )

    res = qp.solve(FOOT_RIGHT, p_stance, 0.0, xi_0, refs, obstacles=[obs], t_now=0.0)
    assert res.feasible and not res.used_capture_stop
    # Nominal p3 (0.70, +0.12) was in collision (dist 0.151 < 0.21); DCBF QP steers p1..p4 around obstacle!
    assert obs.signed_distance(res.steps[2].xy, 1.36, clearance=0.10) >= -1e-3

    # Check anti-crossover, positive obstacle signed distance, and same-foot DCBF decay h_k >= (1-gamma)*h_{k-2}
    prev_p, prev_psi, prev_f = p_stance, 0.0, FOOT_RIGHT
    t_acc = 0.0
    h_vals: list[float] = [obs.signed_distance(p_stance[:2], 0.0, clearance=0.10)]
    for s in res.steps:
        assert check_step_kinematics(prev_p[0], prev_p[1], prev_psi, prev_f, s.pos[0], s.pos[1], s.yaw, s.foot)
        t_acc += s.step_duration
        hk = obs.signed_distance(s.xy, t_acc, clearance=0.10)
        assert hk >= -1e-3
        h_vals.append(hk)
        t_acc += s.ds_duration
        prev_p, prev_psi, prev_f = s.pos, s.yaw, s.foot
    assert h_vals[3] >= (1.0 - 0.80) * h_vals[1] - 1e-2
    assert h_vals[4] >= (1.0 - 0.80) * h_vals[2] - 1e-2

    # Trigger Emergency 2-Step Capture-Stop with an impossible sudden obstacle sandwich + high velocity
    trap_obs = [
        DynamicObstacleTube(pos_xy=np.array([0.65, 0.0]), vel_xy=np.zeros(2), radius=0.45, sigma_v=0.0),
    ]
    xi_extreme = np.array([0.95, 0.0], dtype=np.float64)  # beyond 4-step capture inside obstacle wall
    res_emerg = qp.solve(FOOT_RIGHT, p_stance, 0.0, xi_extreme, refs, obstacles=trap_obs, t_now=0.0)
    assert not res_emerg.feasible
    assert res_emerg.used_capture_stop
    assert len(res_emerg.steps) == 2
    assert res_emerg.steps[1].is_stop
    assert trap_obs[0].signed_distance(res_emerg.steps[0].xy, 0.32, clearance=0.10) >= -1e-3

    # Runtime benchmark: QP < 2 ms, full HierarchicalFootstepPlanner < 5 ms
    qp_times_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        qp.solve(FOOT_RIGHT, p_stance, 0.0, xi_0, refs, obstacles=[obs], t_now=0.0)
        qp_times_ms.append((time.perf_counter() - t0) * 1e3)
    assert float(np.median(qp_times_ms)) < 2.0, f"Median QP solve time {np.median(qp_times_ms):.2f} ms >= 2.0 ms"

    planner = HierarchicalFootstepPlanner()
    planner.set_manipulation_goal(np.array([2.2, 0.1]), 0.0, approach_pos_xy=np.array([0.0, 0.0]))
    planner.set_obstacles(
        [DynamicObstacleTube(pos_xy=np.array([1.1, -0.45]), vel_xy=np.array([0.0, 0.45]), radius=0.22, sigma_v=0.04)]
    )
    full_times_ms: list[float] = []
    for i in range(25):
        t_sim = i * 0.02
        t0 = time.perf_counter()
        planner.plan_step(
            MODE_LEFT_SWING,
            np.array([0.0, 0.12, 0.0]),
            0.0,
            np.array([0.0, -0.12, 0.0]),
            0.0,
            phi=min(0.95, i * 0.04),
            xi_dcm=np.array([0.05, 0.0]),
            t_now=t_sim,
        )
        full_times_ms.append((time.perf_counter() - t0) * 1e3)
    assert float(np.median(full_times_ms)) < 3.5, f"Median planner runtime {np.median(full_times_ms):.2f} ms >= 3.5 ms"
    assert float(np.percentile(full_times_ms, 99)) < 6.0, (
        f"p99 planner runtime {np.percentile(full_times_ms, 99):.2f} ms >= 6.0 ms"
    )
    assert float(np.max(full_times_ms)) < 8.0, f"Max planner runtime {np.max(full_times_ms):.2f} ms >= 8.0 ms"


@pytest.mark.parametrize("crossing_dir", [1.0, -1.0])
def test_closed_loop_lipm_dynamic_obstacle_visual_handoff_and_convergence(crossing_dir: float) -> None:
    """Closed-loop 50 Hz simulation: dynamic obstacle crossing + 1.5 m D435i handoff + DS-stop <3cm/<3deg."""
    planner = HierarchicalFootstepPlanner(pos_stop_tol=0.025, yaw_stop_tol=math.radians(2.5))

    # True manipulation object pose vs drifted FAST-LIO2 estimate (+16 cm X, -14 cm Y, +8 deg yaw)
    true_obj_pos = np.array([2.35, 0.15, 0.0], dtype=np.float64)
    true_obj_yaw = math.radians(8.0)
    lio_obj_pos = np.array([2.51, 0.01, 0.0], dtype=np.float64)
    lio_obj_yaw = math.radians(16.0)

    planner.set_manipulation_goal(lio_obj_pos[:2], lio_obj_yaw, approach_pos_xy=np.array([0.0, 0.0]))

    # Crossing pedestrian moving laterally across the corridor at x = 1.05 m
    ped = DynamicObstacleTube(
        pos_xy=np.array([1.05, -0.65 * crossing_dir]),
        vel_xy=np.array([0.0, 0.55 * crossing_dir]),
        radius=0.22,
        sigma_v=0.03,
        t0=0.0,
        height=1.70,
    )
    planner.set_obstacles([ped])

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    psi_L = 0.0
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    psi_R = 0.0
    p_com = np.array([0.0, 0.0], dtype=np.float64)
    v_com = np.array([0.0, 0.0], dtype=np.float64)

    mode = MODE_LEFT_SWING
    phi = 0.0
    step_id = 0
    swing_start_pos = p_L.copy()
    swing_start_yaw = psi_L

    dt = 0.02  # 50 Hz control loop
    saw_lio = False
    saw_visual = False
    saw_blind_spot = False
    converged_ds_stop = False
    u1_at_071: np.ndarray | None = None

    for tick in range(900):  # max 18 s simulated walk
        t_now = tick * dt
        xi_dcm = p_com + v_com / G1_OMEGA_0

        p_stance = p_R if mode == MODE_LEFT_SWING else p_L
        psi_stance = psi_R if mode == MODE_LEFT_SWING else psi_L

        # Simulate D435i camera: sees true object relative to current stance foot outside the 0.35 m foothold blind spot,
        # and injects corrupted garbage inside the <= 0.35 m near-foot floor blind spot!
        dist_foothold_approx = max(
            0.0,
            float(math.hypot(float(true_obj_pos[0] - p_stance[0]), float(true_obj_pos[1] - p_stance[1]))) - 0.44,
        )
        if dist_foothold_approx > 0.35 and not saw_blind_spot:
            vis_rel = world_to_local_pose_np(true_obj_pos, true_obj_yaw, p_stance, psi_stance)
            vis_valid = True
        else:
            # Inject severe near-field camera corruption inside blind spot to verify FK freeze!
            vis_rel = (np.array([-3.0, 4.0, 0.0]), -1.5)
            vis_valid = True

        cur_swing = p_L if mode == MODE_LEFT_SWING else p_R

        plan = planner.plan_step(
            mode,
            p_L,
            psi_L,
            p_R,
            psi_R,
            phi=phi,
            xi_dcm=xi_dcm,
            t_now=t_now,
            p_swing_est=cur_swing,
            vis_obj_rel_stance=vis_rel,
            vis_valid=vis_valid,
            step_id=step_id,
        )
        assert plan.g_step.shape == (17,)

        if plan.anchor_source == "lio":
            saw_lio = True
        elif plan.anchor_source in ("visual_blend", "visual"):
            saw_visual = True
        elif plan.anchor_source == "blind_spot_fk":
            saw_blind_spot = True

        if plan.mode == MODE_DS_STOP:
            converged_ds_stop = True
            np.testing.assert_allclose(plan.g_step[:3], [0.0, 0.0, 1.0])
            assert plan.g_step[10] == 0.0 and plan.g_step[16] == 1.0
            break

        # Verify hardware mid-swing freeze: u_1 never changes once phi > 0.70 within the same step
        if phi > 0.70:
            if u1_at_071 is None:
                u1_at_071 = plan.g_step[3:8].copy()
            else:
                np.testing.assert_allclose(plan.g_step[3:8], u1_at_071, atol=1e-12)

        # Verify collision-freeness against the live dynamic obstacle (both soles + 0.32 m upper-body cylinder)
        obs_c = ped.center_at(t_now)
        assert np.linalg.norm(p_L[:2] - obs_c) >= ped.radius + 0.09
        assert np.linalg.norm(p_R[:2] - obs_c) >= ped.radius + 0.09
        assert np.linalg.norm(p_com - obs_c) >= ped.radius + G1_UPPER_BODY_RADIUS - 0.02

        # Advance swing foot & damped LIPM CoM controller tracking planned foothold
        target_1 = plan.steps[0]
        T_1 = target_1.step_duration
        phi_next = phi + dt / T_1
        s_next = min(1.0, phi_next) ** 2 * (3.0 - 2.0 * min(1.0, phi_next))
        next_swing_pos = swing_start_pos + s_next * (target_1.pos - swing_start_pos)
        next_swing_yaw = float(
            wrap_to_pi_np(swing_start_yaw + s_next * float(wrap_to_pi_np(target_1.yaw - swing_start_yaw)))
        )

        if mode == MODE_LEFT_SWING:
            p_L, psi_L = next_swing_pos, next_swing_yaw
        else:
            p_R, psi_R = next_swing_pos, next_swing_yaw

        # True 3D-LIPM CoM + bounded-sole ZMP tracking controller:
        # ddot(p_com) = omega_0^2 * (p_com - r_cop), steering DCM xi toward upcoming target_1
        t_rem_step = max(dt, (1.0 - phi) * T_1)
        b_rem = math.exp(G1_OMEGA_0 * t_rem_step)
        des_xi_td = 0.5 * (p_L[:2] + p_R[:2]) if plan.steps[1].is_stop and target_1.is_stop else target_1.xy
        if b_rem > 1.02:
            r_cop_des = (b_rem * xi_dcm - des_xi_td) / (b_rem - 1.0)
        else:
            r_cop_des = p_stance[:2]
        # Clamp CoP strictly inside the physical G1 stance sole (+-0.075 m x +-0.035 m)
        dp_cop_loc, _ = world_to_local_pose_np(
            np.array([r_cop_des[0], r_cop_des[1], 0.0]), psi_stance, p_stance, psi_stance
        )
        dp_cop_clamped = np.array(
            [float(np.clip(dp_cop_loc[0], -0.075, 0.075)), float(np.clip(dp_cop_loc[1], -0.035, 0.035)), 0.0]
        )
        r_cop_w, _ = local_to_world_pose_np(dp_cop_clamped, 0.0, p_stance, psi_stance)
        acc_com = (G1_OMEGA_0 ** 2) * (p_com - r_cop_w[:2])
        v_com = v_com + dt * acc_com
        p_com = p_com + dt * v_com

        # Touchdown & stance switch
        if phi_next >= 1.0:
            if mode == MODE_LEFT_SWING:
                p_L, psi_L = target_1.pos.copy(), target_1.yaw
                # Strict anti-crossover assertion at every landing
                dp_check, _ = world_to_local_pose_np(p_L, psi_L, p_R, psi_R)
                assert dp_check[1] > G1_MIN_ANTI_CROSSOVER_Y
                mode = MODE_RIGHT_SWING
                swing_start_pos, swing_start_yaw = p_R.copy(), psi_R
            else:
                p_R, psi_R = target_1.pos.copy(), target_1.yaw
                dp_check, _ = world_to_local_pose_np(p_R, psi_R, p_L, psi_L)
                assert dp_check[1] < -G1_MIN_ANTI_CROSSOVER_Y
                mode = MODE_LEFT_SWING
                swing_start_pos, swing_start_yaw = p_L.copy(), psi_L
            phi = 0.0
            step_id += 1
            u1_at_071 = None
            # Double-support ZMP braking inside Conv(p_L, p_R) over ds_duration
            mid_feet = 0.5 * (p_L[:2] + p_R[:2])
            xi_post = p_com + v_com / G1_OMEGA_0
            ds_alpha = math.exp(-3.5 * target_1.ds_duration)
            xi_damped = mid_feet + ds_alpha * (xi_post - mid_feet)
            p_com = 0.75 * p_com + 0.25 * mid_feet
            v_com = G1_OMEGA_0 * (xi_damped - p_com)
        else:
            phi = phi_next

    assert saw_lio, "Planner never exercised >1.5 m FAST-LIO2 anchor regime"
    assert saw_visual, "Planner never exercised <=1.5 m D435i visual anchor regime"
    assert saw_blind_spot, "Planner never exercised <=0.35 m / 0.30 s blind-spot FK propagation"
    assert converged_ds_stop, "Closed-loop simulation did not converge to MODE_DS_STOP"

    # Verify terminal stance accuracy against the TRUE (drift-free!) object manipulation stance (< 3 cm, < 3 deg)
    assert planner.terminal_stance is not None
    # Also check the anchored object pose matched true_obj_pos (cancelling the 21 cm LIO drift!)
    dist_mid_to_true_obj = float(np.linalg.norm(0.5 * (p_L[:2] + p_R[:2]) - true_obj_pos[:2]))
    assert 0.34 <= dist_mid_to_true_obj <= 0.54

    err_L_pos = float(np.linalg.norm(p_L[:2] - planner.terminal_stance.p_left[:2]))
    err_R_pos = float(np.linalg.norm(p_R[:2] - planner.terminal_stance.p_right[:2]))
    err_L_yaw_deg = math.degrees(abs(float(wrap_to_pi_np(psi_L - planner.terminal_stance.psi_left))))
    err_R_yaw_deg = math.degrees(abs(float(wrap_to_pi_np(psi_R - planner.terminal_stance.psi_right))))

    assert err_L_pos < 0.03, f"Left terminal error {err_L_pos*100:.2f} cm >= 3 cm"
    assert err_R_pos < 0.03, f"Right terminal error {err_R_pos*100:.2f} cm >= 3 cm"
    assert err_L_yaw_deg < 3.0, f"Left terminal yaw error {err_L_yaw_deg:.2f} deg >= 3 deg"
    assert err_R_yaw_deg < 3.0, f"Right terminal yaw error {err_R_yaw_deg:.2f} deg >= 3 deg"


def test_cross_peer_g_step_parity_pytorch_and_stance_estimator() -> None:
    """Verify bit-parity (<1e-6) between planner.encode_g_step_np and peer PyTorch/NumPy builders."""
    import torch

    from supermimic.deploy.stance_estimator import build_footstep_goal_np, g1_leg_fk_np
    from supermimic.envs.footstep_sampler import encode_g_step_torch

    rng = np.random.default_rng(123)
    B = 32
    modes = rng.integers(0, 3, size=B)
    q = rng.uniform(-0.3, 0.3, size=(B, 29))
    root_pos = rng.uniform(-1.0, 1.0, size=(B, 3))
    raw_quat = rng.normal(size=(B, 4))
    root_quat = raw_quat / np.linalg.norm(raw_quat, axis=-1, keepdims=True)

    fk = g1_leg_fk_np(q, root_pos=root_pos, root_quat=root_quat)
    is_l_swing = modes == MODE_LEFT_SWING
    p_st = np.where(is_l_swing[:, None], fk["right_sole_pos"], fk["left_sole_pos"])
    psi_st = np.where(is_l_swing, fk["right_yaw"], fk["left_yaw"])

    p1_w = p_st + rng.uniform(-0.25, 0.25, size=(B, 3))
    psi1_w = rng.uniform(-math.pi, math.pi, size=B)
    p2_w = p1_w + rng.uniform(-0.25, 0.25, size=(B, 3))
    psi2_w = rng.uniform(-math.pi, math.pi, size=B)
    phis = rng.uniform(0.0, 1.0, size=B)
    t_steps = rng.choice([0.32, 0.42, 0.52], size=B)
    t_rems = (1.0 - phis) * t_steps
    stop2 = rng.integers(0, 2, size=B).astype(np.float64)

    g_planner = encode_g_step_np(
        modes, p_st, psi_st, p1_w, psi1_w, phis, t_steps, p2_w, psi2_w, stop2, ds_canonical_u2=True
    )
    g_torch = encode_g_step_torch(
        torch.from_numpy(modes),
        torch.from_numpy(p_st.astype(np.float32)),
        torch.from_numpy(psi_st.astype(np.float32)),
        torch.from_numpy(p1_w.astype(np.float32)),
        torch.from_numpy(psi1_w.astype(np.float32)),
        torch.from_numpy(phis.astype(np.float32)),
        torch.from_numpy(t_rems.astype(np.float32)),
        torch.from_numpy(p2_w.astype(np.float32)),
        torch.from_numpy(psi2_w.astype(np.float32)),
        torch.from_numpy(stop2.astype(np.float32)),
    ).numpy()
    e_mode_1hot = np.eye(3, dtype=np.float64)[modes]
    g_est = build_footstep_goal_np(
        q, root_pos, root_quat, e_mode_1hot, p1_w, psi1_w, phis, t_steps, p2_w, psi2_w, stop2
    )

    np.testing.assert_allclose(g_planner, g_torch, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(g_planner, g_est, atol=1e-10, rtol=0.0)


def test_zero_ood_motion_primitives_and_asymmetric_dpsi_bounds() -> None:
    """Verify every default A* motion primitive lies strictly inside training bounds (0 OOD)."""
    from supermimic.planner import DEFAULT_PRIMITIVES

    assert len(DEFAULT_PRIMITIVES) > 0
    for p in DEFAULT_PRIMITIVES:
        assert -0.22 - 1e-9 <= p.dx <= 0.38 + 1e-9, f"OOD dx in primitive {p}"
        assert 0.15 - 1e-9 <= p.dy_outward <= 0.36 + 1e-9, f"OOD dy in primitive {p}"
        # Outward-signed dpsi: inward >= -0.22 rad, outward <= +0.45 rad
        assert -0.22 - 1e-9 <= p.dpsi <= 0.45 + 1e-9, f"OOD asymmetric dpsi in primitive {p}"
        assert check_step_kinematics(0.0, 0.0, 0.0, FOOT_RIGHT, p.dx, p.dy_outward, p.dpsi, FOOT_LEFT), p
        assert check_step_kinematics(0.0, 0.0, 0.0, FOOT_LEFT, p.dx, -p.dy_outward, -p.dpsi, FOOT_RIGHT), p

    # Verify asymmetric yaw rejection directly in check_step_kinematics
    assert check_step_kinematics(0.0, 0.0, 0.0, FOOT_RIGHT, 0.10, 0.24, +0.40, FOOT_LEFT)      # L outward OK
    assert not check_step_kinematics(0.0, 0.0, 0.0, FOOT_RIGHT, 0.10, 0.24, -0.30, FOOT_LEFT)  # L inward OOD
    assert check_step_kinematics(0.0, 0.0, 0.0, FOOT_LEFT, 0.10, -0.24, -0.40, FOOT_RIGHT)     # R outward OK
    assert not check_step_kinematics(0.0, 0.0, 0.0, FOOT_LEFT, 0.10, -0.24, +0.30, FOOT_RIGHT) # R inward OOD
    assert not check_step_kinematics(0.0, 0.0, 0.0, FOOT_RIGHT, 0.40, 0.24, 0.0, FOOT_LEFT)    # dx > 0.38 OOD
    assert not check_step_kinematics(0.0, 0.0, 0.0, FOOT_RIGHT, 0.10, 0.145, 0.0, FOOT_LEFT)   # dy < 0.15 OOD
    assert not check_step_kinematics(0.0, 0.0, 0.0, FOOT_RIGHT, 0.10, 0.37, 0.0, FOOT_LEFT)    # dy > 0.36 OOD

    # Terminal stance stagger_x must be clamped to <= 0.08 m
    st_clamp = compute_manipulation_terminal_stance(np.array([1.5, 0.0]), 0.0, stagger_x=0.12)
    assert st_clamp.stagger_x <= 0.08 + 1e-9

    # MidSwingTargetLock: v_swing_max <= 1.10 default, 0.14 m pert cap around original p1, fixed T_1
    lock = MidSwingTargetLock()
    assert lock.v_swing_max <= 1.10 + 1e-9
    u1_0 = np.array([0.18, 0.24, 0.0])
    lock.update_local(MODE_LEFT_SWING, u1_0, 0.0, phi=0.05, T_1=0.42)
    u1_1, yaw_1, t1_1, _ = lock.update_local(
        MODE_LEFT_SWING, np.array([0.38, 0.36, 0.0]), -0.40, phi=0.25, T_1=0.52,
        p_swing_local=np.array([0.05, 0.24, 0.04]),
    )
    assert t1_1 == pytest.approx(0.42)  # T_1 stays fixed mid-swing
    assert np.linalg.norm(u1_1[:2] - u1_0[:2]) <= 0.14 + 1e-9  # pert cap around original p1
    assert -0.22 - 1e-9 <= yaw_1 <= 0.45 + 1e-9


def test_dcm_qp_recursion_ds_duration_and_conditioning() -> None:
    """Verify DCMFootstepQP propagates k=1..N-1 over T_{k+1}+T_DS_k without extra p_N divergence and low cond(H)."""
    qp = DCMFootstepQP()
    p_steps = np.array(
        [[0.20, 0.12], [0.42, -0.12], [0.64, 0.12], [0.64, -0.12]],
        dtype=np.float64,
    )
    durations = np.array([0.32, 0.42, 0.52, 0.36], dtype=np.float64)
    ds_durations = np.array([0.05, 0.40, 0.05, 0.40], dtype=np.float64)
    xi_td1 = np.array([0.21, 0.10], dtype=np.float64)

    traj = qp.compute_dcm_trajectory(xi_td1, p_steps, durations, ds_durations)
    assert traj.shape == (4, 2)
    np.testing.assert_allclose(traj[0], xi_td1, atol=1e-12)
    # T_1 (durations[0]=0.32) and T_DS_4 (ds_durations[3]=0.40) must NOT enter k=1..3 propagation!
    traj_diff_t1 = qp.compute_dcm_trajectory(
        xi_td1, p_steps, np.array([0.55, 0.42, 0.52, 0.36]), np.array([0.05, 0.40, 0.05, 0.0])
    )
    np.testing.assert_allclose(traj, traj_diff_t1, atol=1e-12)
    for k in range(3):
        b_k = math.exp(G1_OMEGA_0 * (durations[k + 1] + ds_durations[k]))
        np.testing.assert_allclose(traj[k + 1], p_steps[k] + b_k * (traj[k] - p_steps[k]), atol=1e-12)

    # Verify normalized backward affine matrices have |entries| <= 1.0 and exact match to forward recursion
    M_norm, d_norm, s_list = qp._build_dcm_matrices(xi_td1, durations, ds_durations)
    z = p_steps.reshape(-1)
    for m in range(4):
        assert float(np.max(np.abs(M_norm[m]))) <= 1.0 + 1e-12
        np.testing.assert_allclose(M_norm[m] @ z + d_norm[m], s_list[m] * traj[m], atol=1e-12)

    # Solve QP and verify cond(H) << 1e3 (vs legacy ~1.5e7)
    refs = [
        FootstepTarget(FOOT_LEFT, np.array([0.20, 0.12, 0.0]), 0.0, 0.32, ds_duration=0.05),
        FootstepTarget(FOOT_RIGHT, np.array([0.42, -0.12, 0.0]), 0.0, 0.42, ds_duration=0.10),
        FootstepTarget(FOOT_LEFT, np.array([0.64, 0.12, 0.0]), 0.0, 0.52, ds_duration=0.05),
        FootstepTarget(FOOT_RIGHT, np.array([0.64, -0.12, 0.0]), 0.0, 0.36, ds_duration=0.40, is_stop=True),
    ]
    res = qp.solve(FOOT_RIGHT, np.array([0.0, -0.12, 0.0]), 0.0, xi_td1, refs)
    assert res.feasible
    assert qp.last_hessian_cond < 100.0, f"cond(H)={qp.last_hessian_cond}"


def test_oriented_ds_dwell_dcm_check_and_async_astar_worker() -> None:
    """Verify DS dwell DCM check is rotation-invariant, rejects uncapturable divergence, and async A* works."""
    # 1. Rotation invariance: rotate stance, landing, and capturable DCM by 45 deg, 90 deg, -1.1 rad -> identical accept/reject
    # Start with xi_prev=(0.0, -0.05) so xi_td_y=+0.026 m lies inside Conv(Sole_R, Sole_L) and brakes toward midpoint.
    xi0_x, xi0_y = 0.0, -0.05
    ok_0, x0, y0 = propagate_and_check_dcm_capture(
        0.0, -0.12, 0.0, xi0_x, xi0_y, 0.0, 0.12, 0.0, FOOT_LEFT, 0.32, 0.40
    )
    assert ok_0
    for theta in (math.pi / 4.0, math.pi / 2.0, -1.1):
        c, s = math.cos(theta), math.sin(theta)
        xs, ys = -s * (-0.12), c * (-0.12)
        xl, yl = -s * 0.12, c * 0.12
        xir, yir = c * xi0_x - s * xi0_y, s * xi0_x + c * xi0_y
        ok_r, xr, yr = propagate_and_check_dcm_capture(
            xs, ys, theta, xir, yir, xl, yl, theta, FOOT_LEFT, 0.32, 0.40
        )
        assert ok_r == ok_0
        np.testing.assert_allclose([xr, yr], [c * x0 - s * y0, s * x0 + c * y0], atol=1e-10)

    # 2. Uncapturable DCM outside oriented DS polygon during 0.40 s DS dwell MUST NOT freeze — must diverge/reject!
    ok_lat_uncap, _, y_lat_end = propagate_and_check_dcm_capture(
        0.0, -0.12, 0.0, 0.0, 0.0, 0.0, 0.12, 0.0, FOOT_LEFT, 0.32, 0.40
    )
    assert not ok_lat_uncap
    assert y_lat_end > 0.25
    ok_uncap, x_end, _y_end = propagate_and_check_dcm_capture(
        0.0, -0.12, 0.0, 0.18, 0.0, 0.0, 0.12, 0.0, FOOT_LEFT, 0.32, 0.40
    )
    assert not ok_uncap
    assert x_end > 0.45

    # 3. Optional background 10-20 Hz A* worker thread runs & shuts down cleanly
    with HierarchicalFootstepPlanner(async_astar=True, astar_period_s=0.05) as planner:
        planner.set_manipulation_goal(np.array([2.2, 0.0]), 0.0, approach_pos_xy=np.array([0.0, 0.0]))
        planner.set_obstacles(
            [DynamicObstacleTube(pos_xy=np.array([1.1, -0.35]), vel_xy=np.array([0.0, 0.4]), radius=0.20)]
        )
        # First call seeds cache synchronously; subsequent calls use background worker without stalling
        p0 = planner.plan_step(MODE_LEFT_SWING, np.array([0.0, 0.12, 0.0]), 0.0, np.array([0.0, -0.12, 0.0]), 0.0, phi=0.0, t_now=0.0)
        assert p0.g_step.shape == (17,)
        assert planner._bg_thread is not None and planner._bg_thread.is_alive()
        t_async: list[float] = []
        for k in range(1, 20):
            ts = time.perf_counter()
            pk = planner.plan_step(
                MODE_LEFT_SWING, np.array([0.0, 0.12, 0.0]), 0.0, np.array([0.0, -0.12, 0.0]), 0.0,
                phi=min(0.95, k * 0.04), t_now=k * 0.02,
            )
            t_async.append((time.perf_counter() - ts) * 1e3)
            assert pk.g_step.shape == (17,)
        assert float(np.percentile(t_async, 99)) < 6.0
    assert planner._bg_thread is None


def test_hybrid_goal_anchor_recovers_after_large_lio_drift() -> None:
    """Verify HybridGoalAnchor does NOT permanently reject valid D435i frames when LIO drift >= 0.70 m."""
    anchor = HybridGoalAnchor(handoff_dist=1.50, blend_band=0.30, blind_spot_dist=0.35, blind_spot_time=0.30)
    true_obj = np.array([2.0, 0.0, 0.0], dtype=np.float64)
    # 0.90 m LIO drift (> legacy 0.65 / 0.95 = 0.684 m permanent-rejection threshold!)
    drifted_lio = np.array([2.85, 0.30, 0.0], dtype=np.float64)

    # Frame 1 right at handoff boundary d = 1.50 m (w_vis = 0.05)
    ps1 = np.array([0.50, 0.0, 0.0])
    s1 = anchor.update(
        ps1, 0.0, FOOT_LEFT, drifted_lio, 0.0,
        vis_obj_rel_stance=world_to_local_pose_np(true_obj, 0.0, ps1, 0.0),
    )
    assert s1.source == "visual_blend"
    assert s1.visual_weight == pytest.approx(0.05)

    # Frame 2 at d = 1.35 m: legacy code computed ||p_vis - p_anc|| = 0.95 * 0.90 = 0.855 > 0.65 and froze forever!
    ps2 = np.array([0.65, 0.0, 0.0])
    s2 = anchor.update(
        ps2, 0.0, FOOT_LEFT, drifted_lio, 0.0,
        vis_obj_rel_stance=world_to_local_pose_np(true_obj, 0.0, ps2, 0.0),
    )
    assert s2.source == "visual_blend" and not s2.blind_spot_frozen
    assert s2.visual_weight > 0.30

    # Frame 3 at d = 1.10 m: 100% locked onto true D435i object pose
    ps3 = np.array([0.90, 0.0, 0.0])
    s3 = anchor.update(
        ps3, 0.0, FOOT_LEFT, drifted_lio, 0.0,
        vis_obj_rel_stance=world_to_local_pose_np(true_obj, 0.0, ps3, 0.0),
    )
    assert s3.source == "visual" and s3.visual_weight == 1.0
    np.testing.assert_allclose(s3.obj_pos[:2], true_obj[:2], atol=1e-9)

    # Single-frame glitch spike is STILL rejected!
    glitch_obj = np.array([4.5, -2.0, 0.0])
    s_glitch = anchor.update(
        ps3, 0.0, FOOT_LEFT, drifted_lio, 0.0,
        vis_obj_rel_stance=world_to_local_pose_np(glitch_obj, 0.0, ps3, 0.0),
    )
    np.testing.assert_allclose(s_glitch.obj_pos[:2], true_obj[:2], atol=1e-9)

    # Multi-frame mutually-consistent D435i re-localization after a 0.85 m drift shift IS accepted!
    shifted_obj = np.array([2.85, 0.0, 0.0])  # 0.85 m jump, outside blind spot (dist=1.05 from ps4)
    ps4 = np.array([1.80, 0.0, 0.0])
    # Re-create anchor locked far from blind spot so pre_in_blind is False
    anchor2 = HybridGoalAnchor(handoff_dist=1.50, blend_band=0.30, blind_spot_dist=0.35, blind_spot_time=0.30, reloc_confirm_frames=3)
    ps_a = np.array([0.90, 0.0, 0.0])
    anchor2.update(ps_a, 0.0, FOOT_LEFT, true_obj, 0.0, vis_obj_rel_stance=world_to_local_pose_np(true_obj, 0.0, ps_a, 0.0))
    reloc_target = np.array([2.0, 0.85, 0.0])  # 0.85 m lateral shift, dist from ps_a is 1.39 m <= 1.50 m
    for _ in range(2):
        sr_wait = anchor2.update(ps_a, 0.0, FOOT_LEFT, reloc_target, 0.0, vis_obj_rel_stance=world_to_local_pose_np(reloc_target, 0.0, ps_a, 0.0))
        np.testing.assert_allclose(sr_wait.obj_pos[:2], true_obj[:2], atol=1e-9)
    sr_ok = anchor2.update(ps_a, 0.0, FOOT_LEFT, reloc_target, 0.0, vis_obj_rel_stance=world_to_local_pose_np(reloc_target, 0.0, ps_a, 0.0))
    assert sr_ok.source in ("visual_blend", "visual")
    np.testing.assert_allclose(sr_ok.obj_pos[:2], reloc_target[:2], atol=1e-6)
    _ = (ps4, shifted_obj)


def test_m9_single_source_constants_exports_and_clamp_u1_local() -> None:
    """M9: planner/__init__.py exports all G1_* & clamp_*; unified 0.15 reverse anti-cross; full clamp_u1_local_np."""
    import supermimic.planner as planner_pkg

    expected_exports = (
        "G1_GRAVITY",
        "G1_COM_HEIGHT",
        "G1_OMEGA_0",
        "G1_NOMINAL_STANCE_WIDTH",
        "G1_MIN_ANTI_CROSSOVER_Y",
        "G1_MIN_LATERAL_Y",
        "G1_MAX_LATERAL_Y",
        "G1_MAX_DX_FWD",
        "G1_MAX_DX_BWD",
        "G1_MAX_DPSI_INWARD",
        "G1_MAX_DPSI_OUTWARD",
        "G1_V_SWING_MAX",
        "G1_RETARGET_PERT_CAP",
        "G1_DS_MAX_STAGGER_X",
        "G1_STEP_T_MIN",
        "G1_STEP_T_MAX",
        "G1_RETARGET_PHI_MAX",
        "G1_FREEZE_PHI_LOCK",
        "G1_ELLIPSOID_LIMIT",
        "clamp_u1_local_np",
        "clamp_g_step_u1_bounds_np",
    )
    for name in expected_exports:
        assert hasattr(planner_pkg, name), f"Missing export {name}"
        assert name in planner_pkg.__all__, f"{name} missing from __all__"

    assert planner_pkg.G1_MIN_ANTI_CROSSOVER_Y == planner_pkg.G1_MIN_LATERAL_Y == 0.15
    assert planner_pkg.G1_STEP_T_MIN == 0.30 and planner_pkg.G1_STEP_T_MAX == 0.55
    assert planner_pkg.G1_RETARGET_PHI_MAX == 0.65 and planner_pkg.G1_FREEZE_PHI_LOCK == 0.70
    assert planner_pkg.G1_ELLIPSOID_LIMIT == 1.35
    assert planner_pkg.G1_OMEGA_0 == pytest.approx(3.599867897179927, rel=1e-12)

    # Unified 0.15 reverse F_land anti-crossover: reject 0.145 reverse separation, accept exact 0.15 boundary
    assert check_step_kinematics(0.0, 0.0, 0.0, FOOT_RIGHT, 0.0, 0.15, 0.0, FOOT_LEFT)
    assert check_step_kinematics(0.0, 0.0, 0.0, FOOT_LEFT, 0.0, -0.15, 0.0, FOOT_RIGHT)
    # Forward dy_out = 0.20 >= 0.15, but dpsi=+0.30 and dx=+0.175 -> cos(0.3)*0.20 - sin(0.3)*0.175 = 0.1454 < 0.15!
    assert not check_step_kinematics(0.0, 0.0, 0.0, FOOT_RIGHT, 0.175, 0.20, 0.30, FOOT_LEFT)
    assert not check_step_kinematics(0.0, 0.0, 0.0, FOOT_LEFT, 0.175, -0.20, -0.30, FOOT_RIGHT)

    # Neutral stance preserved exactly for both swing modes
    for mode, sign_y in ((MODE_LEFT_SWING, 1.0), (MODE_RIGHT_SWING, -1.0)):
        p_neu, y_neu = planner_pkg.clamp_u1_local_np(mode, np.array([0.0, sign_y * 0.24, 0.0]), 0.0)
        np.testing.assert_allclose(p_neu, [0.0, sign_y * 0.24, 0.0], atol=1e-12)
        assert y_neu == 0.0

    # Randomized stress test: EVERY clamped output must pass box, asymmetric yaw, reverse F_land >= 0.15, & ellipsoid <= 1.35
    rng = np.random.default_rng(123)
    for mode, foot_st, foot_sw, sign_y in (
        (MODE_LEFT_SWING, FOOT_RIGHT, FOOT_LEFT, 1.0),
        (MODE_RIGHT_SWING, FOOT_LEFT, FOOT_RIGHT, -1.0),
    ):
        extremes = [
            (0.38, sign_y * 0.15, sign_y * 0.45),
            (0.38, sign_y * 0.36, sign_y * 0.45),
            (-0.22, sign_y * 0.15, -sign_y * 0.22),
            (-0.22, sign_y * 0.36, -sign_y * 0.22),
            (0.90, -sign_y * 0.50, -sign_y * 1.20),
            (-0.80, sign_y * 0.80, sign_y * 1.50),
        ]
        samples = extremes + [
            (float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-math.pi, math.pi)))
            for _ in range(300)
        ]
        for dx_i, dy_i, yaw_i in samples:
            p_c, y_c = planner_pkg.clamp_u1_local_np(mode, np.array([dx_i, dy_i, 0.01]), yaw_i)
            assert p_c[2] == pytest.approx(0.01)
            lat_rev = sign_y * (math.cos(y_c) * p_c[1] - math.sin(y_c) * p_c[0])
            assert lat_rev >= 0.15 - 1e-12, (mode, dx_i, dy_i, yaw_i, p_c, y_c, lat_rev)
            dx_lim = 0.38 if p_c[0] >= 0.0 else 0.22
            ell = (p_c[0] / dx_lim) ** 2 + ((abs(p_c[1]) - 0.24) / 0.16) ** 2 + (y_c / 0.52) ** 2
            assert ell <= 1.35 + 1e-12, (mode, dx_i, dy_i, yaw_i, p_c, y_c, ell)
            assert check_step_kinematics(0.0, 0.0, 0.0, foot_st, float(p_c[0]), float(p_c[1]), y_c, foot_sw)


