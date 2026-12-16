"""Comprehensive Phase 1 Unit, Stability, Raycast/BEV & 1 kHz Sim2Sim Tests.

Covers ``docs/EGO_VISION_FOOTSTEP_PLANNER_V2_DESIGN.md`` (v2.4) §§3, 4, 6, 7.2 (Units 1-4):
  1. Zero heavy-dependency subprocess isolation (``planner``, ``ego_grid`` [incl. zero ``scipy``],
     ``deploy``, ``sim_sensors``, ``sim2sim``).
  2. Unified ``G1_LOW_OBS_HEIGHT_MAX == 0.20`` & ``DCMFootstepQP`` ``0.5 * w_prev * ||p - p_prev||^2``
     temporal smoothing, ``locked_step1`` k=0 skip, and safety zeroing on intrusion / side-switch / intent-jump.
  3. ``StanceEstimate`` single-step odom delta ``(last_step_delta_xy, last_step_delta_yaw, stance_switched)``
     with dorsal-IMU yaw-slip composition.
  4. Forward 3D-LIPM ``xi_exp(phi)`` around ``r_cop0_commit`` in ``F_stance_td`` (``0.000 m`` bias at
     ``phi_commit``, exact ``_predict_xi_td1_for_qp`` match at ``phi=1.0``, ``phi >= 0.95`` suppression),
     ``CLOSING_SNAP`` & ``CAPTURE_STOP`` ``xi_td1`` / ``t_cur_step`` alignment.
  5. Touchdown-triggered planning + ``HYBRID_TIER_HOLD_STEP`` intra-step silence lock (``0.000 m`` drift
     even with lagging swing foot bypassing ``MidSwingTargetLock`` shrinking clip, ``_try_closing_snap``,
     and ``async_astar``) + narrow-gate clearance hysteresis.
  6. ID-free foot-parity-aligned trajectory L2 continuity + step-midpoint lateral trend inertia (zero
     ``set_obstacles()`` clearing regression, zero symmetric-obstacle oscillation, zero straight-walk L/R bias).
  7. ``LocalEgoGridBuilder`` (``4x64x64 @ 0.07 m``): exact pure-NumPy 2-pass 1D parabolic dual ESDF,
     near-field ground-tilt compensation, height-band-gated 3D ray-clearing, single stance-switch roll,
     ``vis_conf < 0.15`` stale eviction, recursive PCA wall splitting (``<= 0.20 m`` + inward offset),
     ``height in {0.18, 1.70}``, and ``10 Hz`` 1-to-1 velocity tracking (``v = 0`` on split wall segments).
  8. ``set_local_obstacles`` ``F_stance_td -> odom`` zero double-transform, forward corridor threat ranking,
     ``set_local_trajectory`` / ``set_local_subgoal`` ``FootstepGoalSource`` Standby wakeup, watchdog timeout,
     and safe mid-swing ``stop_req`` capture-stop.
  9. ``sim_sensors.py`` + ``g1_common.py`` + ``sim2sim.py`` physical ``ego_obs_*`` ``group=4`` raycast,
     inverted Mid-360 low-obstacle visibility, ``mj_contactForce`` collision counter, BEV PiP, and 1 kHz smoke test.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

import supermimic.planner as planner_pkg
from supermimic.deploy.core import DeployConfig, DeployCore, FootstepGoalSource
from supermimic.deploy.stance_estimator import StanceStateEstimator
from supermimic.planner import (
    EGO_GRID_NX,
    EGO_GRID_NY,
    EGO_GRID_RES_M,
    FOOT_LEFT,
    FOOT_RIGHT,
    G1_LOW_OBS_HEIGHT_MAX,
    G1_OMEGA_0,
    HYBRID_FALLBACK_TIERS,
    HYBRID_TIER_HOLD_STEP,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    DCMFootstepQP,
    DynamicObstacleTube,
    FootstepTarget,
    HybridFootstepPlanner,
    HybridPlannerCfg,
    LocalEgoGridBuilder,
    LocalEgoGridCfg,
    PathFollowingAStarPlanner,
    SE2Path,
    compute_capture_stop_fallback,
    compute_esdf_2d_np,
    edt_2d_np,
    encode_obstacles_local_np,
    extract_bounded_obstacle_tubes,
    wrap_to_pi_np,
)
from supermimic.planner.ego_esdf import DualESDF
from supermimic.planner.footstep_sampler_np import physical_to_pretanh_np
from supermimic.planner.hybrid_planner import _predict_xi_td1_for_qp

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DEPLOY = REPO_ROOT / "scripts" / "deploy"
if str(SCRIPTS_DEPLOY) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DEPLOY))

import g1_common as gc
import sim_sensors as ss

SAMPLER_M3_NPZ = REPO_ROOT / "logs" / "footstep_sampler_rl_m3_v2" / "sampler_rl_np.npz"
LANDABILITY_NPZ = REPO_ROOT / "logs" / "landability_v3_gen0b_nopw" / "landability_np.npz"
UNITREE_SCENE_XML = REPO_ROOT / "deploy_artifacts" / "unitree_mujoco" / "unitree_robots" / "g1" / "scene_29dof.xml"
WALK_V3_BUNDLE = REPO_ROOT / "deploy_artifacts" / "footstep_walk_v3_60k" / "deploy_config.json"


def _make_straight_path(length_m: float = 3.0, v_ref: float = 0.55) -> SE2Path:
    xs = np.linspace(0.0, length_m, 31, dtype=np.float64)
    xy = np.stack([xs, np.zeros_like(xs)], axis=1)
    psi = np.zeros_like(xs)
    v = np.full_like(xs, v_ref)
    v[-1] = 0.0
    return SE2Path(xy=xy, psi=psi, v_ref=v)


# ---------------------------------------------------------------------------
# 1. Strict Subprocess Zero-Dependency Isolation (§2.1 #3 & §7.2)
# ---------------------------------------------------------------------------


def test_phase1_zero_heavy_dependency_isolation_subprocess() -> None:
    """Verify planner/ego_grid/deploy import zero torch/mjlab/mujoco/scipy.ndimage, ego_grid zero scipy, and sim_sensors/sim2sim zero torch/mjlab."""
    code_onboard = """
import sys
# Block scipy.ndimage explicitly so onboard stack never uses scipy EDT
sys.modules["scipy.ndimage"] = None

import supermimic.planner
import supermimic.planner.ego_grid as eg
import supermimic.planner.hybrid_planner
import supermimic.deploy
import supermimic.deploy.core
import supermimic.deploy.stance_estimator

b = eg.LocalEgoGridBuilder()
g = b.get_local_grid()
assert g.shape == (4, 64, 64)

forbidden = ("torch", "mjlab", "mujoco", "scipy.ndimage")
leaked = [
    m for m, mod in sys.modules.items()
    if mod is not None and any(m == f or m.startswith(f + ".") for f in forbidden)
]
assert not leaked, f"Forbidden heavy modules imported in onboard packages: {leaked}"
"""
    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    p1 = subprocess.run(
        [sys.executable, "-c", code_onboard],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, f"Onboard isolation failed:\nSTDOUT:\n{p1.stdout}\nSTDERR:\n{p1.stderr}"

    # Also verify ego_grid.py itself runs with 100% zero scipy (even scipy.optimize blocked)!
    ego_grid_path = REPO_ROOT / "src" / "supermimic" / "planner" / "ego_grid.py"
    types_path = REPO_ROOT / "src" / "supermimic" / "planner" / "types.py"
    code_ego_zero_scipy = f"""
import importlib.util
import sys
import types

sys.modules["scipy"] = None
sys.modules["scipy.ndimage"] = None

# Load supermimic.planner.types and supermimic.planner.ego_grid without triggering planner/__init__.py
sm_pkg = types.ModuleType("supermimic")
pl_pkg = types.ModuleType("supermimic.planner")
sys.modules["supermimic"] = sm_pkg
sys.modules["supermimic.planner"] = pl_pkg

spec_t = importlib.util.spec_from_file_location("supermimic.planner.types", {str(types_path)!r})
mod_t = importlib.util.module_from_spec(spec_t)
sys.modules["supermimic.planner.types"] = mod_t
spec_t.loader.exec_module(mod_t)

spec_e = importlib.util.spec_from_file_location("supermimic.planner.ego_grid", {str(ego_grid_path)!r})
mod_e = importlib.util.module_from_spec(spec_e)
sys.modules["supermimic.planner.ego_grid"] = mod_e
spec_e.loader.exec_module(mod_e)

b = mod_e.LocalEgoGridBuilder()
assert b.get_local_grid().shape == (4, 64, 64)
"""
    p_ego = subprocess.run(
        [sys.executable, "-c", code_ego_zero_scipy],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ego.returncode == 0, f"ego_grid zero-scipy failed:\nSTDOUT:\n{p_ego.stdout}\nSTDERR:\n{p_ego.stderr}"

    code_sim = f"""
import sys
sys.path.insert(0, {str(SCRIPTS_DEPLOY)!r})
import sim_sensors
import sim2sim

forbidden = ("torch", "mjlab")
leaked = [m for m in sys.modules if any(m == f or m.startswith(f + ".") for f in forbidden)]
assert not leaked, f"Forbidden training modules imported in sim_sensors/sim2sim: {{leaked}}"
"""
    p2 = subprocess.run(
        [sys.executable, "-c", code_sim],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, f"Sim2Sim isolation failed:\nSTDOUT:\n{p2.stdout}\nSTDERR:\n{p2.stderr}"


# ---------------------------------------------------------------------------
# 2. Unit 1: Height Constant & DCMFootstepQP Temporal Smoothing + Exemptions
# ---------------------------------------------------------------------------


def test_unit1_low_height_constant_and_qp_prev_step_smoothing() -> None:
    assert G1_LOW_OBS_HEIGHT_MAX == 0.20
    assert planner_pkg.G1_LOW_OBS_HEIGHT_MAX == 0.20
    assert HYBRID_TIER_HOLD_STEP in HYBRID_FALLBACK_TIERS

    qp = DCMFootstepQP()
    ps = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.16, 0.02], dtype=np.float64)
    refs = [
        FootstepTarget(foot=FOOT_LEFT, pos=np.array([0.24, 0.12, 0.0]), yaw=0.0, step_duration=0.42, ds_duration=0.05),
        FootstepTarget(foot=FOOT_RIGHT, pos=np.array([0.48, -0.12, 0.0]), yaw=0.0, step_duration=0.42, ds_duration=0.05),
        FootstepTarget(foot=FOOT_LEFT, pos=np.array([0.72, 0.12, 0.0]), yaw=0.0, step_duration=0.42, ds_duration=0.05),
        FootstepTarget(foot=FOOT_RIGHT, pos=np.array([0.96, -0.12, 0.0]), yaw=0.0, step_duration=0.42, ds_duration=0.05, is_stop=False),
    ]

    res_base = qp.solve(FOOT_RIGHT, ps, 0.0, xi, refs)
    assert res_base.feasible and not res_base.used_capture_stop
    h_base = qp._last_H.copy()

    # Shifted L = 3 <= N = 4 previous plan displaced forward (+0.05 m) & laterally (+0.05 m)
    prev_xy = np.array(
        [
            [res_base.steps[0].pos[0] + 0.05, res_base.steps[0].pos[1] + 0.05],
            [res_base.steps[1].pos[0] + 0.05, res_base.steps[1].pos[1] + 0.05],
            [res_base.steps[2].pos[0] + 0.05, res_base.steps[2].pos[1] + 0.05],
        ],
        dtype=np.float64,
    )
    res_smooth = qp.solve(
        FOOT_RIGHT,
        ps,
        0.0,
        xi,
        refs,
        prev_steps_xy=prev_xy,
        w_prev_step_0=6.0,
        w_prev_step_rest=2.5,
    )
    assert res_smooth.feasible and not res_smooth.used_capture_stop
    h_smooth = qp._last_H.copy()

    # Verify exact 0.5 * z^T H z + g^T z diagonal convention (H += w, NOT 2*w)
    np.testing.assert_allclose(h_smooth[0, 0] - h_base[0, 0], 6.0, atol=1e-9)
    np.testing.assert_allclose(h_smooth[2, 2] - h_base[2, 2], 2.5, atol=1e-9)
    np.testing.assert_allclose(h_smooth[4, 4] - h_base[4, 4], 2.5, atol=1e-9)
    np.testing.assert_allclose(h_smooth[6, 6] - h_base[6, 6], 0.0, atol=1e-9)
    w_vec = np.array([6.0, 2.5, 2.5], dtype=np.float64)
    base_xy_3 = np.array([s.pos[:2] for s in res_base.steps[:3]], dtype=np.float64)
    smooth_xy_3 = np.array([s.pos[:2] for s in res_smooth.steps[:3]], dtype=np.float64)
    dist_base = float(np.sum(w_vec * np.sum((base_xy_3 - prev_xy) ** 2, axis=1)))
    dist_smooth = float(np.sum(w_vec * np.sum((smooth_xy_3 - prev_xy) ** 2, axis=1)))
    assert dist_smooth < dist_base - 1e-3

    # Also verify prev_steps_mask selective anchoring on k=0 alone (pulls step 0 directly toward prev_xy[0])
    res_mask0 = qp.solve(
        FOOT_RIGHT,
        ps,
        0.0,
        xi,
        refs,
        prev_steps_xy=prev_xy,
        prev_steps_mask=np.array([True, False, False]),
        w_prev_step_0=6.0,
        w_prev_step_rest=2.5,
    )
    assert res_mask0.feasible and not res_mask0.used_capture_stop
    np.testing.assert_allclose(qp._last_H[0, 0] - h_base[0, 0], 6.0, atol=1e-9)
    np.testing.assert_allclose(qp._last_H[2, 2] - h_base[2, 2], 0.0, atol=1e-9)
    assert np.linalg.norm(res_mask0.steps[0].pos[:2] - prev_xy[0]) < (
        np.linalg.norm(res_base.steps[0].pos[:2] - prev_xy[0]) - 5e-4
    )

    # Verify automatic k=0 skip when locked_step1 is active (phi > 0.65)
    locked_s1 = FootstepTarget(
        foot=FOOT_LEFT,
        pos=res_base.steps[0].pos.copy(),
        yaw=0.0,
        step_duration=0.42,
        ds_duration=0.05,
    )
    res_locked = qp.solve(
        FOOT_RIGHT,
        ps,
        0.0,
        xi,
        refs,
        phi=0.72,
        locked_step1=locked_s1,
        prev_steps_xy=prev_xy,
        w_prev_step_0=6.0,
        w_prev_step_rest=2.5,
    )
    assert res_locked.feasible
    np.testing.assert_allclose(res_locked.steps[0].pos[:2], locked_s1.pos[:2], atol=1e-7)
    np.testing.assert_allclose(qp._last_H[0, 0], h_base[0, 0], atol=1e-9)
    np.testing.assert_allclose(qp._last_H[2, 2] - h_base[2, 2], 2.5, atol=1e-9)


# ---------------------------------------------------------------------------
# 3. Unit 2: StanceEstimate Step Delta, Forward xi_exp(phi), HOLD_STEP & Continuity
# ---------------------------------------------------------------------------


def test_stance_estimator_exposes_exact_step_delta_with_yaw_slip() -> None:
    est_mod = StanceStateEstimator()
    est_mod.reset(stance_foot=FOOT_LEFT, stance_pos_xy=(0.0, 0.12), stance_yaw=0.0)
    q0 = np.zeros(29, dtype=np.float64)
    dq0 = np.zeros(29, dtype=np.float64)
    quat0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    gyro0 = np.zeros(3, dtype=np.float64)
    acc0 = np.array([0.0, 0.0, 9.81], dtype=np.float64)
    tau_l = np.zeros(12, dtype=np.float64)

    e0 = est_mod.update(q0, dq0, tau_l, quat0, gyro0, acc0, dt=0.02, t_now=0.02, mode=MODE_RIGHT_SWING, phi=0.2)
    assert e0.stance_switched is False

    # Inject accumulated +0.10 rad torsional yaw slip on old stance foot before switching to Right foot
    est_mod.dpsi_slip = 0.10
    dp_live = e0.swing_pos_in_stance.copy()
    dpsi_live = float(e0.swing_yaw_in_stance)
    est_mod.force_stance_foot(FOOT_RIGHT)
    e1 = est_mod.update(q0, dq0, tau_l, quat0, gyro0, acc0, dt=0.02, t_now=0.04, mode=MODE_LEFT_SWING, phi=0.0)
    assert e1.stance_switched is True

    c_s, s_s = math.cos(0.10), math.sin(0.10)
    exp_dx = c_s * float(dp_live[0]) - s_s * float(dp_live[1])
    exp_dy = s_s * float(dp_live[0]) + c_s * float(dp_live[1])
    exp_dyaw = float(wrap_to_pi_np(0.10 + dpsi_live))
    np.testing.assert_allclose(e1.last_step_delta_xy, [exp_dx, exp_dy], atol=1e-7)
    np.testing.assert_allclose(e1.last_step_delta_yaw, exp_dyaw, atol=1e-7)

    # Next mid-step tick clears stance_switched back to False
    e2 = est_mod.update(q0, dq0, tau_l, quat0, gyro0, acc0, dt=0.02, t_now=0.06, mode=MODE_LEFT_SWING, phi=0.1)
    assert e2.stance_switched is False


def test_forward_xi_exp_zero_cop_bias_and_late_touchdown_suppression() -> None:
    planner = HybridFootstepPlanner.from_npz(
        SAMPLER_M3_NPZ,
        LANDABILITY_NPZ,
        cfg=HybridPlannerCfg(step_triggered_hold=True, dcm_replan_deadband_m=0.08),
    )
    planner.set_path(_make_straight_path(length_m=3.0))

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    # Off-center capturable DCM so _predict_xi_td1_for_qp activates non-zero r_cop0_commit!
    xi_0 = np.array([0.08, -0.03], dtype=np.float64)

    p0 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_0, t_now=0.0, step_id=1)
    assert p0.diagnostics.replanned is True
    assert float(np.linalg.norm(planner._r_cop0_commit_local)) > 1e-3

    # 1. Exact 0.000 m error at phi == phi_commit
    xi_at_0 = planner.evaluate_expected_dcm_world(p_R, 0.0, phi=0.0)
    assert xi_at_0 is not None
    np.testing.assert_allclose(xi_at_0, xi_0, atol=1e-12)

    # 2. Exact agreement with _predict_xi_td1_for_qp at phi == 1.0
    xi_at_1 = planner.evaluate_expected_dcm_world(p_R, 0.0, phi=1.0)
    xi_td_pred, _, _, _, r_cop_chk = _predict_xi_td1_for_qp(
        p_R,
        0.0,
        xi_0,
        planner._committed_steps,
        phi=0.0,
        locked_step1=None,
        t_cur_step=p0.steps[0].step_duration,
        n_steps=planner.qp.n_steps,
        omega_0=G1_OMEGA_0,
    )
    np.testing.assert_allclose(r_cop_chk, planner._r_cop0_commit_local, atol=1e-6)
    np.testing.assert_allclose(xi_at_1, xi_td_pred, atol=1e-6)

    # 3. Late-touchdown wait suppression (phi >= 0.95): even a 0.25 m DCM perturbation MUST NOT trigger replan!
    xi_exp_97 = planner.evaluate_expected_dcm_world(p_R, 0.0, phi=0.97)
    assert xi_exp_97 is not None
    p_late = planner.plan_step(
        MODE_LEFT_SWING,
        p_L,
        0.0,
        p_R,
        0.0,
        phi=0.97,
        xi_dcm=xi_exp_97 + np.array([0.25, 0.0]),
        t_now=0.40,
        step_id=1,
    )
    assert p_late.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP
    assert p_late.diagnostics.replanned is False

    # 4. Mid-step push > 0.08 m (phi = 0.40 < 0.95, t >= 0.08 s) MUST trigger event replan!
    xi_exp_40 = planner.evaluate_expected_dcm_world(p_R, 0.0, phi=0.40)
    assert xi_exp_40 is not None
    p_push = planner.plan_step(
        MODE_LEFT_SWING,
        p_L,
        0.0,
        p_R,
        0.0,
        phi=0.40,
        xi_dcm=xi_exp_40 + np.array([0.0, 0.14]),
        t_now=0.16,
        step_id=1,
    )
    assert p_push.diagnostics.replanned is True
    assert p_push.diagnostics.fallback_tier != HYBRID_TIER_HOLD_STEP

    # 5. Verify compute_capture_stop_fallback honors actual t1_duration instead of hardcoded 0.32 s
    fb_steps, _ = compute_capture_stop_fallback(FOOT_RIGHT, p_R, 0.0, xi_0, t1_duration=0.44)
    assert abs(fb_steps[0].step_duration - 0.44) < 1e-9


def test_hold_step_zero_jitter_bypasses_shrinking_clip_closing_snap_and_hysteresis() -> None:
    # Short path so stance foot is already near closing_snap zone, plus async_astar enabled on A* baseline
    planner = HybridFootstepPlanner.from_npz(
        SAMPLER_M3_NPZ,
        LANDABILITY_NPZ,
        cfg=HybridPlannerCfg(step_triggered_hold=True, replan_period_s=0.08),
    )
    planner.set_path(_make_straight_path(length_m=2.6))

    # Narrow 0.90 m gate at x = 0.30 m giving small positive legal clearance (~0.025-0.035 m)
    gate_obs = [
        DynamicObstacleTube(pos_xy=np.array([0.30, 0.65]), vel_xy=np.zeros(2), radius=0.20, height=1.70),
        DynamicObstacleTube(pos_xy=np.array([0.30, -0.65]), vel_xy=np.zeros(2), radius=0.20, height=1.70),
    ]
    planner.set_obstacles(gate_obs)

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi_0 = np.array([0.07, 0.0], dtype=np.float64)

    p0 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_0, t_now=0.0, step_id=1)
    assert p0.diagnostics.replanned is True
    u1_ref = p0.steps[0].pos.copy()
    g_u1_ref = p0.g_step[3:8].copy()
    g_u2_ref = p0.g_step[11:16].copy()

    # Walk through 18 intra-step ticks (0.02..0.36 s, phi=0.05..0.90) with a SEVERELY lagging swing foot p_swing_est
    # that would normally trigger MidSwingTargetLock shrinking-disk clipping!
    lagging_swing = np.array([-0.15, 0.12, 0.02], dtype=np.float64)
    for k in range(1, 19):
        t_k = 0.02 * k
        phi_k = min(0.92, 0.05 * k)
        xi_k = planner.evaluate_expected_dcm_world(p_R, 0.0, phi=phi_k)
        assert xi_k is not None
        pk = planner.plan_step(
            MODE_LEFT_SWING,
            p_L,
            0.0,
            p_R,
            0.0,
            phi=phi_k,
            xi_dcm=xi_k,
            p_swing_est=lagging_swing,
            t_now=t_k,
            step_id=1,
        )
        assert pk.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP
        assert pk.diagnostics.replanned is False
        # Strictly 0.000 m intra-step jump on u_1 and u_2!
        np.testing.assert_allclose(pk.steps[0].pos, u1_ref, atol=0.0)
        np.testing.assert_allclose(pk.g_step[3:8], g_u1_ref, atol=0.0)
        np.testing.assert_allclose(pk.g_step[11:16], g_u2_ref, atol=0.0)

    assert planner.get_diagnostics()["sampler_calls"] == 1
    assert planner.get_diagnostics()["tier_counts"][HYBRID_TIER_HOLD_STEP] == 18

    # Sudden hard obstacle intrusion (< 0.0 clearance) immediately breaks HOLD_STEP even within < 0.08 s cooldown!
    intruder = DynamicObstacleTube(
        pos_xy=u1_ref[:2].copy(),
        vel_xy=np.zeros(2),
        radius=0.18,
        height=1.70,
    )
    planner.set_obstacles(gate_obs + [intruder])
    xi_int = planner.evaluate_expected_dcm_world(p_R, 0.0, phi=0.45)
    assert xi_int is not None
    p_int = planner.plan_step(
        MODE_LEFT_SWING,
        p_L,
        0.0,
        p_R,
        0.0,
        phi=0.45,
        xi_dcm=xi_int,
        t_now=0.03,  # < 0.08 s since t=0.0!
        step_id=1,
    )
    assert p_int.diagnostics.replanned is True
    assert p_int.diagnostics.fallback_tier != HYBRID_TIER_HOLD_STEP

    # Also verify async_astar suppression during HOLD_STEP
    with PathFollowingAStarPlanner(
        async_astar=True,
        cfg=HybridPlannerCfg(step_triggered_hold=True, async_astar=True),
    ) as astar_pl:
        astar_pl.set_path(_make_straight_path(length_m=2.4))
        a0 = astar_pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_0, t_now=0.0, step_id=1)
        assert a0.diagnostics.replanned is True
        xi_a1 = astar_pl.evaluate_expected_dcm_world(p_R, 0.0, phi=0.25)
        assert xi_a1 is not None
        a1 = astar_pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.25, xi_dcm=xi_a1, t_now=0.10, step_id=1)
        assert a1.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP
        assert astar_pl._bg_req is None and astar_pl._bg_result is None


def test_symmetric_obstacle_id_free_continuity_and_zero_straight_midpoint_bias() -> None:
    planner = HybridFootstepPlanner.from_npz(
        SAMPLER_M3_NPZ,
        LANDABILITY_NPZ,
        cfg=HybridPlannerCfg(step_triggered_hold=True),
    )
    planner.set_path(_make_straight_path(length_m=3.2))

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)

    # 1. Straight obstacle-free alternating walking MUST have near-zero midpoint lateral bias (< 0.10 m)
    cur_L, cur_R = p_L.copy(), p_R.copy()
    mode = MODE_LEFT_SWING
    for step_i in range(1, 5):
        mid = 0.5 * (cur_L[:2] + cur_R[:2])
        pl = planner.plan_step(mode, cur_L, 0.0, cur_R, 0.0, phi=0.0, xi_dcm=mid + np.array([0.08, 0.0]), t_now=0.42 * step_i, step_id=step_i)
        ps_xy = cur_R[:2] if mode == MODE_LEFT_SWING else cur_L[:2]
        lat_d = planner._compute_midpoint_lateral_disp(
            [float(s.pos[0]) for s in pl.steps],
            [float(s.pos[1]) for s in pl.steps],
            ps_xy,
            mid,
            (0.0, 1.0),
        )
        assert abs(lat_d) < 0.09, f"Unexpected alternating-foot lateral bias {lat_d:.4f} m on straight walk"
        assert planner._prev_lateral_trend == 0.0
        if mode == MODE_LEFT_SWING:
            cur_L = pl.steps[0].pos.copy()
            mode = MODE_RIGHT_SWING
        else:
            cur_R = pl.steps[0].pos.copy()
            mode = MODE_LEFT_SWING

    # 2. Centered symmetric obstacle at (1.15, 0.0) with repeated per-tick set_obstacles() (new objects, obs_id=0):
    #    must commit to ONE bypass side and never flip-flop across 6 consecutive steps!
    planner.reset(keep_path=True)
    cur_L, cur_R = p_L.copy(), p_R.copy()
    mode = MODE_LEFT_SWING
    chosen_sides: list[float] = []
    for step_i in range(1, 7):
        # Re-create fresh obstacle instance with random/zero obs_id every step to prove zero obs_id reliance
        fresh_obs = [
            DynamicObstacleTube(
                pos_xy=np.array([1.15, 0.0]),
                vel_xy=np.zeros(2),
                radius=0.18,
                height=1.70,
                obs_id=step_i * 17,
            )
        ]
        planner.set_obstacles(fresh_obs)
        assert len(planner._prev_committed_steps) == (0 if step_i == 1 else len(planner._committed_steps))

        mid = 0.5 * (cur_L[:2] + cur_R[:2])
        if mid[0] > 1.05:
            break
        pl = planner.plan_step(
            mode,
            cur_L,
            0.0,
            cur_R,
            0.0,
            phi=0.0,
            xi_dcm=mid + np.array([0.06, 0.0]),
            t_now=0.42 * step_i,
            step_id=step_i,
        )
        end_mid_y = 0.5 * (pl.steps[-2].pos[1] + pl.steps[-1].pos[1]) if len(pl.steps) >= 2 else pl.steps[-1].pos[1]
        if abs(end_mid_y) > 0.08:
            chosen_sides.append(1.0 if end_mid_y > 0.0 else -1.0)
        if mode == MODE_LEFT_SWING:
            cur_L = pl.steps[0].pos.copy()
            mode = MODE_RIGHT_SWING
        else:
            cur_R = pl.steps[0].pos.copy()
            mode = MODE_LEFT_SWING

    assert len(chosen_sides) >= 3
    assert all(s == chosen_sides[0] for s in chosen_sides), f"Bilateral side flip-flop detected: {chosen_sides}"


# ---------------------------------------------------------------------------
# 4. Unit 3: LocalEgoGridBuilder, Dual Parabolic EDT, 3D Ray-Clearing & PCA Wall Clustering
# ---------------------------------------------------------------------------


def test_pure_numpy_parabolic_edt_and_esdf_exactness() -> None:
    rng = np.random.default_rng(2026)
    for _ in range(10):
        occ = rng.random((EGO_GRID_NX, EGO_GRID_NY)) < 0.12
        vis = np.ones((EGO_GRID_NX, EGO_GRID_NY), dtype=np.float32)
        d_fast = edt_2d_np(~occ, EGO_GRID_RES_M)

        pts = np.argwhere(occ)
        assert pts.shape[0] > 0
        gx, gy = np.meshgrid(
            np.arange(EGO_GRID_NX, dtype=np.float64),
            np.arange(EGO_GRID_NY, dtype=np.float64),
            indexing="ij",
        )
        diff_x = gx[:, :, None] - pts[None, None, :, 0]
        diff_y = gy[:, :, None] - pts[None, None, :, 1]
        d_exact = (np.sqrt(np.min(diff_x * diff_x + diff_y * diff_y, axis=2)) * EGO_GRID_RES_M).astype(np.float32)
        np.testing.assert_allclose(d_fast, d_exact, atol=1e-5)

        esdf_m = compute_esdf_2d_np(occ, vis, res_m=EGO_GRID_RES_M)
        assert bool(np.all(esdf_m[~occ] > 0.0))
        assert bool(np.all(esdf_m[occ] < 0.0))

    # Sparse cylinders at the grid edge and deeper-than-four-cell interiors.
    for width in (1, 4, 9, 13):
        occ = np.zeros((64, 64), dtype=bool)
        occ[:width, :width] = True
        occ[27:31, 23:26] = True
        expected = edt_2d_np(~occ, EGO_GRID_RES_M) - edt_2d_np(occ, EGO_GRID_RES_M)
        np.testing.assert_allclose(compute_esdf_2d_np(occ), expected, atol=1e-6)

    # Degenerate boundary rules (§3.3): empty -> +1.0 m, full -> -0.5 m, unobserved shadow (vis==0) -> free space
    empty_occ = np.zeros((64, 64), dtype=bool)
    full_occ = np.ones((64, 64), dtype=bool)
    vis_ones = np.ones((64, 64), dtype=np.float32)
    vis_zeros = np.zeros((64, 64), dtype=np.float32)
    np.testing.assert_allclose(compute_esdf_2d_np(empty_occ, vis_ones), 1.0, atol=1e-6)
    np.testing.assert_allclose(compute_esdf_2d_np(full_occ, vis_ones), -0.5, atol=1e-6)
    np.testing.assert_allclose(compute_esdf_2d_np(full_occ, vis_zeros), 1.0, atol=1e-6)


def test_ego_grid_ground_tilt_comp_height_band_clearing_roll_and_eviction() -> None:
    builder = LocalEgoGridBuilder()

    # 1. Tilted ground plane (+2.4 deg sensor pitch error up to 3.2 m): must NOT trigger false occ_low!
    pitch_err = math.radians(2.4)
    xs_g = np.linspace(0.5, 3.1, 24, dtype=np.float32)
    ys_g = np.linspace(-1.2, 1.2, 16, dtype=np.float32)
    xx, yy = np.meshgrid(xs_g, ys_g, indexing="ij")
    zz = np.tan(pitch_err) * xx
    ground_pts = np.stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)], axis=1)
    origin_d435 = np.array([0.05, 0.0, 1.24], dtype=np.float32)
    builder.integrate_scan(
        origin_d435,
        ground_pts,
        np.ones(ground_pts.shape[0], dtype=bool),
        sensor="d435",
    )
    grid0 = builder.get_local_grid()
    assert float(np.max(grid0[0])) == 0.0, "Tilted flat ground falsely triggered occ_low!"
    assert float(np.max(grid0[1])) == 0.0

    # 2. Insert a low obstacle (z = 0.16 m <= 0.22 m) AND a body obstacle ghost (z = 0.95 m) at (1.40, 0.0)
    low_hits = np.array([[1.40, 0.00, 0.15], [1.41, 0.01, 0.17], [1.39, -0.01, 0.16]], dtype=np.float32)
    # Two frames for > 1.2 m D435i (+0.75 * 2 = +1.50 > 1.10 -> occ > 0.50)
    builder.integrate_scan(origin_d435, low_hits, np.ones(3, dtype=bool), sensor="d435")
    builder.integrate_scan(origin_d435, low_hits, np.ones(3, dtype=bool), sensor="d435")

    body_ghost = np.array([[1.40, 0.00, 0.95]], dtype=np.float32)
    origin_mid = np.array([0.0, 0.0, 1.22], dtype=np.float32)
    builder.integrate_scan(origin_mid, body_ghost, np.ones(1, dtype=bool), sensor="mid360")

    ix_t, iy_t = builder.xy_to_indices(np.array([1.40]), np.array([0.00]))
    ix0, iy0 = int(ix_t[0]), int(iy_t[0])
    g_before = builder.get_local_grid()
    assert g_before[0, ix0, iy0] > 0.50
    assert g_before[1, ix0, iy0] > 0.50

    # 3. Height-band-gated 3D ray-clearing: Mid-360 horizontal rays at z ~ 1.0 m passing through (1.40, 0.0)
    #    to x = 3.20 m MUST clear occ_body while strictly preserving occ_low!
    clear_ep = np.array([[3.20, 0.00, 0.92]], dtype=np.float32)
    for _ in range(4):
        builder.integrate_scan(origin_mid, clear_ep, np.zeros(1, dtype=bool), sensor="mid360")
    g_after = builder.get_local_grid()
    assert g_after[0, ix0, iy0] > 0.50, "High horizontal ray illegally erased occ_low obstacle!"
    assert g_after[1, ix0, iy0] < 0.10, "High horizontal ray failed to clear moved occ_body ghost!"

    # 4. Single-shot backward roll on stance switch (dx = +0.28 m, dy = -0.24 m, dyaw = 0.0):
    #    obstacle at (1.40, 0.00) in old stance moves to (1.12, +0.24) in new stance!
    builder.roll_on_stance_switch((0.28, -0.24), 0.0)
    ix_n, iy_n = builder.xy_to_indices(np.array([1.12]), np.array([0.24]))
    g_roll = builder.get_local_grid()
    assert float(np.max(g_roll[0, max(0, int(ix_n[0]) - 1) : int(ix_n[0]) + 2, max(0, int(iy_n[0]) - 1) : int(iy_n[0]) + 2])) > 0.50

    # 5. Stale-cell eviction when vis_conf decays below 0.15 (tau_mem = 1.5 s -> 3.0 s decay gives exp(-2) = 0.135 < 0.15)
    builder.decay_step(3.0)
    g_evict = builder.get_local_grid()
    assert float(np.max(g_evict[0])) == 0.0
    assert float(np.max(g_evict[1])) == 0.0
    assert float(np.max(g_evict[3])) == 0.0


def test_bounded_pca_wall_clustering_inward_offset_heights_and_10hz_velocity() -> None:
    builder = LocalEgoGridBuilder(LocalEgoGridCfg(r_split_max_m=0.20))
    origin = np.array([0.0, 0.0, 1.20], dtype=np.float32)

    # 1. Single-sided long side wall at y = +0.90 m, x in [0.60, 2.60] m + L-corner wall at x = 2.60 m, y in [0.10, 0.90] m
    wall_xs = np.arange(0.60, 2.61, 0.035, dtype=np.float32)
    side_wall = np.stack([wall_xs, np.full_like(wall_xs, 0.90), np.full_like(wall_xs, 0.85)], axis=1)
    corner_ys = np.arange(0.10, 0.90, 0.035, dtype=np.float32)
    corner_wall = np.stack([np.full_like(corner_ys, 2.60), corner_ys, np.full_like(corner_ys, 0.85)], axis=1)

    # 2. Low-only step box at (1.20, -0.35), z = 0.16 m
    low_box = np.array(
        [[1.18, -0.36, 0.16], [1.22, -0.34, 0.16], [1.20, -0.35, 0.15], [1.19, -0.33, 0.17]],
        dtype=np.float32,
    )
    all_pts = np.concatenate([side_wall, corner_wall, low_box], axis=0)
    builder.integrate_scan(origin, all_pts, np.ones(all_pts.shape[0], dtype=bool), sensor="mid360")

    segs = builder.extract_cluster_segments()
    split_segs = [s for s in segs if s.is_split_segment]
    assert len(split_segs) >= 6
    for s in split_segs:
        assert s.radius <= 0.20 + 1e-6, f"Split wall circle exceeded 0.20 m cap: r={s.radius}"
        assert s.height == 1.70

    # Verify inward wall offset: no side-wall circle protrudes inward past y_wall - 0.5*res (~0.865 m) into corridor!
    side_segs = [s for s in split_segs if s.center_xy[0] < 2.20 and s.center_xy[1] > 0.50]
    assert len(side_segs) >= 4
    for s in side_segs:
        corridor_inner_edge = float(s.center_xy[1]) - float(s.radius)
        assert corridor_inner_edge >= 0.83, f"Wall circle bloated into corridor: edge={corridor_inner_edge:.3f} < 0.83"

    low_segs = [s for s in segs if not s.is_body]
    assert len(low_segs) == 1
    assert abs(low_segs[0].height - 0.18) < 1e-6
    assert low_segs[0].height < G1_LOW_OBS_HEIGHT_MAX

    # 3. 10 Hz 1-to-1 velocity tracker: moving compact cylinder gets tracked, split static wall keeps v == 0!
    builder.reset()
    for step_k in range(4):
        t_k = 0.12 * step_k  # >= 0.10 s (10 Hz)
        # Clear previous frame via full radial rays + place moving cylinder at x=1.50, y = -0.40 + 0.40 * t_k (vy = +0.40 m/s)
        builder._l_low.fill(0.0)
        builder._l_body.fill(0.0)
        builder._vis_conf.fill(0.5)
        cy_dyn = -0.40 + 0.40 * t_k
        angs = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False, dtype=np.float32)
        cyl_pts = np.stack(
            [1.50 + 0.14 * np.cos(angs), cy_dyn + 0.14 * np.sin(angs), np.full_like(angs, 0.80)],
            axis=1,
        )
        pts_k = np.concatenate([side_wall, cyl_pts], axis=0)
        builder.integrate_scan(origin, pts_k, np.ones(pts_k.shape[0], dtype=bool), sensor="mid360")
        tubes_k = extract_bounded_obstacle_tubes(builder, t_now=t_k)

    # All split wall tubes must have strictly zero velocity
    wall_tubes = [tb for tb in tubes_k if tb.pos_xy[1] > 0.65]
    assert len(wall_tubes) >= 4
    for wt in wall_tubes:
        np.testing.assert_allclose(wt.vel_xy, [0.0, 0.0], atol=1e-12)

    # Dynamic compact cylinder must have positive tracked +Y velocity
    dyn_tubes = [tb for tb in tubes_k if tb.pos_xy[1] < 0.30]
    assert len(dyn_tubes) == 1
    assert 0.12 < float(dyn_tubes[0].vel_xy[1]) <= 1.20


# ---------------------------------------------------------------------------
# 5. Unit 2/3 Bridge: set_local_obstacles, Threat Ranking, Local Trajectory & Watchdog
# ---------------------------------------------------------------------------


def test_set_local_obstacles_no_double_transform_and_forward_threat_ranking() -> None:
    planner = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)

    p_td = np.array([1.35, -0.42, 0.0], dtype=np.float64)
    psi_td = 0.63
    planner.set_local_trajectory(
        np.array([[0.0, 0.0], [1.2, 0.0], [2.4, 0.0]], dtype=np.float64),
        t_obs=1.0,
        base_pos_odom=p_td[:2],
        base_yaw_odom=psi_td,
    )

    # 10 closer obstacles behind the robot (x in [-0.90, -0.45]) + 6 forward corridor threats (x in [0.75, 2.20])
    behind_tubes = [
        DynamicObstacleTube(
            pos_xy=np.array([-0.48 - 0.04 * i, 0.10 * ((i % 3) - 1)]),
            vel_xy=np.zeros(2),
            radius=0.16,
            t0=1.0,
            height=1.70,
            obs_id=100 + i,
        )
        for i in range(10)
    ]
    fwd_tubes = [
        DynamicObstacleTube(
            pos_xy=np.array([0.80 + 0.25 * i, 0.08 * ((-1) ** i)]),
            vel_xy=np.array([-0.15, 0.05]),
            radius=0.18,
            t0=1.0,
            height=1.70,
            obs_id=i,
        )
        for i in range(6)
    ]

    ranked_odom = planner.set_local_obstacles(behind_tubes + fwd_tubes, p_td, psi_td, t_now=1.0)
    assert len(ranked_odom) <= planner.cfg.max_qp_obstacles
    # Top-6 must be the 6 forward corridor threats, NOT the closer behind-robot obstacles!
    top6_ids = {ob.obs_id for ob in ranked_odom[:6]}
    assert top6_ids == {0, 1, 2, 3, 4, 5}, f"Behind-robot obstacles displaced forward threats: {top6_ids}"

    # Verify zero double-transform: encoding planner._obstacles back into F_stance_td recovers exact local coords & vel!
    enc = encode_obstacles_local_np(ranked_odom[:6], p_td[:2], psi_td, t_query=1.0, num_slots=6)
    orig_by_x = sorted(fwd_tubes, key=lambda o: float(o.pos_xy[0]))
    enc_valid = enc[enc[:, 6] > 0.5]
    enc_by_x = enc_valid[np.argsort(enc_valid[:, 0])]
    for orig_ob, enc_row in zip(orig_by_x, enc_by_x, strict=True):
        np.testing.assert_allclose(enc_row[0:2], orig_ob.pos_xy, atol=1e-5)
        np.testing.assert_allclose(enc_row[2:4], orig_ob.vel_xy, atol=1e-5)


def test_local_trajectory_ds_startup_safe_stop_and_watchdog() -> None:
    dcfg = DeployConfig.load(WALK_V3_BUNDLE)
    planner = HybridFootstepPlanner.from_npz(
        SAMPLER_M3_NPZ,
        LANDABILITY_NPZ,
        cfg=HybridPlannerCfg(step_triggered_hold=True),
    )
    src = FootstepGoalSource(dcfg, planner=planner)
    dummy_pol = lambda obs, g: np.zeros(29, dtype=np.float64)
    core = DeployCore(dcfg, dummy_pol, src)

    q0 = dcfg.default_joint_pos.copy()
    dq0 = np.zeros(29, dtype=np.float64)
    gyro0 = np.zeros(3, dtype=np.float64)
    quat0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    traj_go = np.array([[0.0, 0.0], [1.5, 0.0], [3.0, 0.0]], dtype=np.float64)

    # Populate estimator pose ring at t=0.0 in Standby
    core.step(q0, dq0, gyro0, quat0, advance=False, t_now=0.0)
    assert src.active_mode == MODE_DS_STOP

    # 1. Non-terminal set_local_trajectory wakes FootstepGoalSource out of Standby DS-stop!
    se2_go = src.set_local_trajectory(traj_go, t_obs=0.0, is_terminal=False, stop_req=False, timeout_s=2.0)
    assert se2_go is not None
    sr0 = core.step(q0, dq0, gyro0, quat0, advance=True, t_now=0.02)
    assert sr0.abort is None
    assert src.active_mode in (MODE_LEFT_SWING, MODE_RIGHT_SWING)
    assert sr0.done is False

    # Advance into mid-swing (phi ~ 0.30 <= 0.65)
    for k in range(2, 8):
        core.step(q0, dq0, gyro0, quat0, advance=True, t_now=0.02 * k)
    assert 0.20 <= src.phi <= 0.50
    swing_mode_mid = src.active_mode

    # 2. Send stop_req=True mid-swing (phi <= 0.65): MUST NOT cut to MODE_DS_STOP mid-air!
    se2_stop = src.set_local_trajectory(traj_go, t_obs=0.14, is_terminal=False, stop_req=True, timeout_s=2.0)
    assert se2_stop is not None
    sr_stop_early = core.step(q0, dq0, gyro0, quat0, advance=True, t_now=0.16)
    assert src.active_mode == swing_mode_mid, "Illegally cut to MODE_DS_STOP mid-air!"
    assert src.last_plan is not None and src.last_plan.mode == swing_mode_mid
    assert float(sr_stop_early.g_step[16]) == 1.0  # stop_flag_2 == 1.0

    # 3. Late-swing stop_req (phi > 0.65): u_1 stays strictly locked while u_2 becomes the stop step!
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    planner2 = HybridFootstepPlanner.from_npz(
        SAMPLER_M3_NPZ,
        LANDABILITY_NPZ,
        cfg=HybridPlannerCfg(step_triggered_hold=True),
    )
    planner2.set_local_trajectory(
        traj_go, t_obs=0.0, base_pos_odom=np.zeros(2), base_yaw_odom=0.0,
        is_terminal=False, stop_req=False, timeout_s=2.0,
    )
    p_start = planner2.plan_step(
        MODE_LEFT_SWING,
        p_L,
        0.0,
        p_R,
        0.0,
        phi=0.0,
        xi_dcm=np.array([0.08, -0.04]),
        t_now=0.0,
        step_id=1,
    )
    u1_committed = p_start.steps[0].pos.copy()
    planner2.set_local_trajectory(
        traj_go, t_obs=0.32, base_pos_odom=np.array([0.05, 0.0]), base_yaw_odom=0.0,
        is_terminal=False, stop_req=True, timeout_s=2.0,
    )
    p_late_stop = planner2.plan_step(
        MODE_LEFT_SWING,
        p_L,
        0.0,
        p_R,
        0.0,
        phi=0.78,
        xi_dcm=np.array([0.18, -0.01]),
        t_now=0.32,
        step_id=1,
    )
    assert p_late_stop.mode == MODE_LEFT_SWING
    np.testing.assert_allclose(p_late_stop.steps[0].pos, u1_committed, atol=1e-7)
    assert len(p_late_stop.steps) >= 2 and p_late_stop.steps[1].is_stop is True
    assert float(p_late_stop.g_step[16]) == 1.0

    # 4. Watchdog: t_now > t_obs + 2.0 s without refresh auto-stops safely into MODE_DS_STOP (never mid-air cut)
    pl_wd = HybridFootstepPlanner.from_npz(
        SAMPLER_M3_NPZ,
        LANDABILITY_NPZ,
        cfg=HybridPlannerCfg(step_triggered_hold=True),
    )
    src_wd = FootstepGoalSource(dcfg, planner=pl_wd)
    src_wd.require_contact_for_switch = False
    core_wd = DeployCore(dcfg, dummy_pol, src_wd)
    core_wd.step(q0, dq0, gyro0, quat0, advance=False, t_now=0.0)
    assert src_wd.set_local_trajectory(traj_go, t_obs=0.0, is_terminal=False, stop_req=False, timeout_s=2.0) is not None
    for k in range(1, 51):
        sr_k = core_wd.step(q0, dq0, gyro0, quat0, advance=True, t_now=0.02 * k)
        assert sr_k.abort is None
    assert src_wd.active_mode in (MODE_LEFT_SWING, MODE_RIGHT_SWING)
    assert not pl_wd._stop_req
    reached_ds_wd = False
    for k in range(51, 200):
        sr_wd = core_wd.step(q0, dq0, gyro0, quat0, advance=True, t_now=0.02 * k)
        assert sr_wd.abort is None
        if k > 102:
            assert pl_wd._stop_req is True
        if src_wd.active_mode == MODE_DS_STOP and src_wd.stop_done:
            reached_ds_wd = True
            break
    assert reached_ds_wd, "Watchdog > 2.0 s timeout failed to safely stop into MODE_DS_STOP!"


# ---------------------------------------------------------------------------
# 6. Unit 4: sim_sensors.py, g1_common.py & 1 kHz sim2sim.py Closed-Loop Smoke
# ---------------------------------------------------------------------------


def test_sim_sensors_inverted_mid360_group4_friction_contact_and_bev_pip() -> None:
    scene_obs = [
        ss.EgoSceneObstacle("low_step", "box", (1.55, 0.0), height=0.18, half_extents_xy=(0.22, 0.22)),
        ss.EgoSceneObstacle(
            "dyn_cyl",
            "cylinder",
            (2.40, -0.50),
            height=1.70,
            radius=0.18,
            is_dynamic=True,
            motion_kind="linear_patrol",
            vel_xy=(0.0, 0.35),
            patrol_period_s=8.0,
        ),
    ]
    spec = mujoco.MjSpec.from_file(str(UNITREE_SCENE_XML))
    gc.apply_mjcf_roughness_and_condim6(
        spec,
        roughness="uniform_8mm",
        enable_condim6=True,
        seed=7,
        center_xy=(7.0, 0.0),
        half_x=9.0,
        half_y=8.0,
    )
    ss.inject_obstacles_into_spec(spec, scene_obs)
    m = spec.compile()
    d = mujoco.MjData(m)

    # Verify floor, rough hfield, and ego_obs_* are all in dedicated group = 4, and friction patcher skips ego_obs_*
    patcher = gc.StepFrictionPatcher(m, mode="split_025_120")
    for gid in range(m.ngeom):
        gn = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").split("/")[-1]
        if gn == "floor" or gn.startswith(("sm_rough_geom_", "ego_obs_")):
            assert int(m.geom_group[gid]) == ss.EGO_RAYCAST_GEOM_GROUP
        if gn.startswith("ego_obs_"):
            assert gid not in patcher.floor_geoms
            assert float(m.geom_friction[gid, 0]) > 0.20

    # Place G1 upright at origin
    d.qpos[0:3] = [0.0, 0.0, 0.78]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mocap_ctrl = ss.DynamicMocapController(m, scene_obs)
    mocap_ctrl.step(d, 0.5)
    mujoco.mj_forward(m, d)

    # Compare inverted Mid-360 (default roll=pi) vs upright Mid-360 (roll=0) on the 0.18 m low box at 1.55 m!
    p_st = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    grid_inv = LocalEgoGridBuilder()
    sim_inv = ss.G1DualSensorSimulator(m, ss.G1HeadSensorMountCfg(mid360_inverted=True), sensor_mode="mid360")
    tubes_inv = sim_inv.update_ego_grid(d, grid_inv, t_now=0.0, dt=0.02, p_stance_true_w=p_st, psi_stance_true_w=0.0)
    low_detected_inv = [tb for tb in tubes_inv if tb.height <= G1_LOW_OBS_HEIGHT_MAX]
    assert len(low_detected_inv) >= 1, "Inverted Mid-360 failed to detect 0.18 m low box at 1.55 m!"

    grid_up = LocalEgoGridBuilder()
    sim_up = ss.G1DualSensorSimulator(m, ss.G1HeadSensorMountCfg(mid360_inverted=False), sensor_mode="mid360")
    tubes_up = sim_up.update_ego_grid(d, grid_up, t_now=0.0, dt=0.02, p_stance_true_w=p_st, psi_stance_true_w=0.0)
    low_detected_up = [tb for tb in tubes_up if tb.height <= G1_LOW_OBS_HEIGHT_MAX]
    assert len(low_detected_up) == 0, "Upright Mid-360 [-7,+52] deg geometrically cannot hit 0.18 m box at 1.55 m!"

    # Verify BEV 160x160 PiP compositor
    dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    out_frame = ss.render_bev_pip_onto_frame(
        dummy_frame,
        grid_inv.get_local_grid(),
        local_tubes=tubes_inv,
        p_td_odom=p_st,
        psi_td_odom=0.0,
        tier_name="hold_step",
        pip_size=160,
        margin_px=10,
    )
    assert out_frame.shape == dummy_frame.shape
    assert int(np.count_nonzero(out_frame[10:170, 640 - 170 : 640 - 10])) > 1000

    # Verify PhysicalObstacleContactTracker detects true robot-vs-ego_obs_* contact and ignores ground contact
    tracker = ss.PhysicalObstacleContactTracker(m)
    mujoco.mj_step(m, d)
    tracker.step_1khz(m, d, 0.001)
    assert tracker.collision_events == 0

    # Move dynamic mocap cylinder directly into pelvis at (0.0, 0.0) to trigger physical contact force > 1.0 N
    for idx_m in range(m.nmocap):
        d.mocap_pos[idx_m, 0] = 0.05
        d.mocap_pos[idx_m, 1] = 0.0
    for _ in range(5):
        mujoco.mj_step(m, d)
        tracker.step_1khz(m, d, 0.001)
    assert tracker.collision_events == 1
    assert tracker.contact_steps_1khz >= 1
    assert tracker.peak_normal_impulse_ns > 0.0


def test_sim2sim_ego_suite_1khz_closed_loop_smoke() -> None:
    import sim2sim

    res = sim2sim.footstep_gate(
        "footstep_walk_v3_60k",
        ego_suite=True,
        path_duration_s=3.0,
        planner="hybrid",
        trials=1,
        workers=1,
    )
    assert res["ego_suite"] is True
    assert res["profiles"] == ["ego_random_forest"]
    assert res["duration_s"] == 3.0
    assert res["dorsal_imu"] is False
    assert res["sensor_dr"] is True
    assert res["roughness"] == "uniform_8mm"
    assert res["friction_patches"] == "none"
    assert res["waist_coupling"] is not None
    assert res["survived_all"] is True
    row = res["trial_rows"][0]
    assert row["kind"] == "ego"
    assert row["fall"] is False
    assert row["n_aborts"] == 0
    assert row["dorsal_imu"] is False
    assert row["dorsal_imu_active_frac"] == 0.0
    assert row["dr"]["nominal"] is False
    assert 0.50 <= float(row["dr"]["friction"]) <= 1.20
    assert row["n_static_obstacles"] == 180
    assert row["n_dynamic_obstacles"] == 30
    assert row["goal_yaw_rad"] is not None
    assert -math.pi <= float(row["goal_yaw_rad"]) <= math.pi
    assert row["physical_collision_events"] == 0
    assert row["tier_counts"]["hold_step"] > 0

    res_imu = sim2sim.footstep_gate(
        "footstep_walk_v3_60k",
        ego_suite=True,
        path_duration_s=1.0,
        planner="hybrid",
        dorsal_imu=True,
        trials=1,
        workers=1,
    )
    assert res_imu["dorsal_imu"] is True
    assert res_imu["trial_rows"][0]["dorsal_imu_active_frac"] > 0.5


def test_sim2sim_ego_forest_generator_and_cli_contract() -> None:
    """Validate 30x30 m ego_random_forest (dense cylinders + goal_yaw), SE2 paths, CLI & scripts."""
    import sim2sim

    repo_root = Path(__file__).resolve().parents[1]
    src_text = (repo_root / "scripts" / "deploy" / "sim2sim.py").read_text(encoding="utf-8")
    for legacy_sym in ("make_ego_intent_np", "set_ego_velocity_intent", "ego_intent_step"):
        assert legacy_sym not in src_text

    # 1. Single long-range profile contract & 180 s timeout & randomized goal_yaw config
    assert sim2sim.FOOTSTEP_EGO_PROFILES == ("ego_random_forest",)
    profs, rec = sim2sim.build_footstep_profiles(ego_suite=True)
    assert list(profs.keys()) == ["ego_random_forest"]
    assert rec == ["ego_random_forest"]
    rf = profs["ego_random_forest"]
    assert rf["duration_s"] == 180.0
    assert rf["goal_xy"] == [26.0, 0.0]
    assert rf["n_static"] == 180 and rf["n_dynamic"] == 30
    assert rf["randomize_goal_yaw"] is True
    assert abs(float(rf["goal_yaw_tol_deg"]) - 15.0) < 1e-9

    # 2. Deterministic per-seed random forest obstacles + goal_yaw across multiple seeds
    seeds = (101, 202, 303, 404, 505)
    yaws = [sim2sim._fs_sample_random_forest_goal_yaw(sd, rf) for sd in seeds]
    assert yaws[0] == sim2sim._fs_sample_random_forest_goal_yaw(seeds[0], rf)
    assert len({round(y, 6) for y in yaws}) == len(seeds)
    assert all(-math.pi <= y <= math.pi for y in yaws)
    assert abs(sim2sim._fs_sample_random_forest_goal_yaw(101, {**rf, "goal_yaw_rad": 2.1}) - 2.1) < 1e-9
    assert sim2sim._fs_sample_random_forest_goal_yaw(101, {**rf, "randomize_goal_yaw": False}) == 0.0

    obs_by_seed = [sim2sim._fs_generate_random_forest_obstacles(sd, rf) for sd in seeds]
    obs_repeat = sim2sim._fs_generate_random_forest_obstacles(seeds[0], rf)
    assert [ob.to_cache_dict() for ob in obs_by_seed[0]] == [ob.to_cache_dict() for ob in obs_repeat]
    assert [ob.to_cache_dict() for ob in obs_by_seed[0]] != [ob.to_cache_dict() for ob in obs_by_seed[1]]

    for obs_list in obs_by_seed:
        assert len(obs_list) == 210
        assert all(ob.shape == "cylinder" for ob in obs_list)
        stat_a = [ob for ob in obs_list if not ob.is_dynamic]
        dyn_a = [ob for ob in obs_list if ob.is_dynamic]
        assert len(stat_a) == 180 and len(dyn_a) == 30

        for ob in obs_list:
            assert -2.0 <= ob.pos_xy[0] <= 28.0 and -15.0 <= ob.pos_xy[1] <= 15.0
            assert 0.08 <= ob.radius <= 0.30
            assert (0.12 <= ob.height <= 0.20) or (0.30 <= ob.height <= 1.80)
        assert any(ob.height <= G1_LOW_OBS_HEIGHT_MAX for ob in stat_a)
        assert any(ob.height > G1_LOW_OBS_HEIGHT_MAX for ob in stat_a)
        assert any(ob.height <= G1_LOW_OBS_HEIGHT_MAX for ob in dyn_a)
        assert any(ob.height > G1_LOW_OBS_HEIGHT_MAX for ob in dyn_a)

        for i in range(len(stat_a)):
            ox, oy = stat_a[i].pos_xy
            assert math.hypot(ox, oy) - stat_a[i].radius >= 1.80 - 1e-6
            assert math.hypot(ox - 26.0, oy) - stat_a[i].radius >= 1.30 - 1e-6
            for j in range(i + 1, len(stat_a)):
                qx, qy = stat_a[j].pos_xy
                gap = math.hypot(ox - qx, oy - qy) - stat_a[i].radius - stat_a[j].radius
                assert gap >= 0.85 - 1e-6

        stat_xy_r = np.array([[ob.pos_xy[0], ob.pos_xy[1], ob.radius] for ob in stat_a], dtype=np.float64)
        assert sim2sim._fs_check_forest_passable(
            stat_xy_r, (0.0, 0.0), (26.0, 0.0), (-2.0, 28.0), (-15.0, 15.0)
        )

        for ob in dyn_a:
            spd = math.hypot(ob.vel_xy[0], ob.vel_xy[1])
            assert 0.20 <= spd <= 0.55
            p1x = ob.pos_xy[0] + 0.5 * ob.patrol_period_s * ob.vel_xy[0]
            p1y = ob.pos_xy[1] + 0.5 * ob.patrol_period_s * ob.vel_xy[1]
            assert -2.0 <= p1x <= 28.0 and -15.0 <= p1y <= 15.0
            assert sim2sim._fs_point_to_seg_dist(0.0, 0.0, ob.pos_xy[0], ob.pos_xy[1], p1x, p1y) >= 2.20 + ob.radius - 1e-6
            assert sim2sim._fs_point_to_seg_dist(26.0, 0.0, ob.pos_xy[0], ob.pos_xy[1], p1x, p1y) >= 1.60 + ob.radius - 1e-6

    # A single path carries the entire final yaw transition.
    for goal_yaw in (-2.8, 0., 1.4):
        se2_line = sim2sim._fs_make_straight_se2_path((0.,0.),(26.,0.),end_yaw=goal_yaw)
        assert abs(se2_line.total_length-26.) < 1e-9
        assert np.allclose(se2_line.v_ref,0.)
        t = np.clip((se2_line.s-24.8)/1.2,0,1)
        np.testing.assert_allclose(se2_line.psi, goal_yaw*t*t*(3-2*t),atol=1e-9)

    se2_src = sim2sim.SE2Path(
        xy=np.array([[1.0, 2.0], [2.0, 2.0]], dtype=np.float64),
        psi=np.array([0.0, 0.0], dtype=np.float64),
        v_ref=np.zeros(2, dtype=np.float64),
    )
    aligned = sim2sim._fs_align_map_path_to_odom(
        se2_src,
        p_odom_td=np.array([0.5, -0.5]),
        psi_odom_td=0.3,
        p_st_map=np.array([1.0, 2.0]),
        psi_st_map=0.1,
        dpsi_slip=0.1,
    )
    np.testing.assert_allclose(aligned.xy[0], [0.5, -0.5], atol=1e-9)
    np.testing.assert_allclose(aligned.psi[0], 0.3, atol=1e-9)

    # Visualization odom -> world transform cancels arbitrary odom drift and preserves local stance geometry
    p_odom_td = np.array([15.5, -0.6], dtype=np.float64)
    psi_odom_td = 0.30
    p_world_td = np.array([14.0, 0.2], dtype=np.float64)
    psi_world_td = 0.05
    step_odom = np.array([15.5 + 0.30 * math.cos(0.30), -0.6 + 0.30 * math.sin(0.30), 0.02], dtype=np.float64)
    step_world, yaw_world = sim2sim._fs_odom_pose_to_world(
        step_odom, 0.40, p_odom_td, psi_odom_td, p_world_td, psi_world_td
    )
    np.testing.assert_allclose(
        step_world,
        [14.0 + 0.30 * math.cos(0.05), 0.2 + 0.30 * math.sin(0.05), 0.02],
        atol=1e-9,
    )
    assert math.isclose(yaw_world, 0.15, abs_tol=1e-9)

    # 4. CLI flags & scripts
    help_proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "deploy" / "sim2sim.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--footstep-ego-suite" in help_proc.stdout
    assert "--footstep-dorsal-imu" in help_proc.stdout
    assert "--no-footstep-dorsal-imu" in help_proc.stdout
    for removed_flag in ("--mock-mapless", "--footstep-ego-omni-suite", "--ego-long"):
        assert removed_flag not in help_proc.stdout

    train_sh = repo_root / "scripts" / "train" / "train_ego_footstep_teacher.sh"
    train_txt = train_sh.read_text(encoding="utf-8")
    for removed_tok in ("Stage 4/4", "RUN_EVAL", "--footstep-ego-suite"):
        assert removed_tok not in train_txt
    assert subprocess.run(["bash", "-n", str(train_sh)], check=False).returncode == 0

    eval_sh = repo_root / "scripts" / "deploy" / "eval_ego_footstep.sh"
    assert eval_sh.exists()
    eval_txt = eval_sh.read_text(encoding="utf-8")
    assert "DORSAL_IMU=${DORSAL_IMU:-0}" in eval_txt
    assert "TRIALS=${TRIALS:-8}" in eval_txt
    assert subprocess.run(["bash", "-n", str(eval_sh)], check=False).returncode == 0


def test_sim2sim_ego_forest_randomized_goal_yaw_turn() -> None:
    """Verify a single SE(2) intent converges to non-zero goal_yaw within <= 15 deg."""
    import sim2sim

    base_prof = sim2sim._fs_build_ego_profiles(duration_override_s=20.0)["ego_random_forest"]
    prof_turn = {
        **base_prof,
        "goal_xy": [1.2, 0.0],
        "target_s_m": 1.2,
        "corridor_xy": [[0.0, 0.0], [1.2, 0.0]],
        "arena_x_bounds": [-2.0, 4.0],
        "arena_y_bounds": [-3.0, 3.0],
        "n_static": 0,
        "n_dynamic": 0,
        "always_dr": False,
        "rough_bounds": ((1.0, 0.0), 3.0, 3.0),
        "goal_yaw_rad": math.radians(125.0),
    }

    job_m3 = {
        "ckpt": "footstep_walk_v3_60k",
        "profile": "ego_random_forest",
        "prof_spec": prof_turn,
        "trial": 0,
        "seed": 7,
        "lock": False,
        "feedback": "estimator",
        "dorsal_imu": False,
        "planner": "hybrid",
        "sampler_npz": str(SAMPLER_M3_NPZ),
        "teacher_npz": None,
        "sensor_dr": False,
        "roughness": "flat",
        "friction_patches": "none",
        "waist_coupling": None,
        "waist_coupling_disabled": True,
        "landability_npz": str(LANDABILITY_NPZ),
        "async_astar": False,
        "event_hold": True,
        "ego_sensor": "both",
        "mid360_upright": False,
        "vis_raycast": False,
        "push": None,
        "record": None,
    }
    row_m3 = sim2sim._footstep_run_trial(job_m3)
    assert row_m3["fall"] is False
    assert row_m3["n_aborts"] == 0
    assert row_m3["goal_yaw_deg"] == 125.
    assert float(row_m3["final_dist_to_goal_m"]) <= 0.50
    assert float(row_m3["final_goal_yaw_err_deg"]) <= 15.0
    assert row_m3["ds_converged"] is True
    assert row_m3["ego_completed"] is True

    teacher_best = REPO_ROOT / "logs" / "ego_teacher_v2_path_v1" / "teacher_best.npz"
    gen2_ckpt = REPO_ROOT / "deploy_artifacts" / "footstep_walk_gen2_stable_60k" / "policy.onnx"
    land_gen2 = REPO_ROOT / "logs" / "landability_gen2_stable_nopw" / "landability_np.npz"
    if teacher_best.exists() and gen2_ckpt.exists() and land_gen2.exists():
        job_teacher = {
            **job_m3,
            "ckpt": "footstep_walk_gen2_stable_60k",
            "sampler_npz": None,
            "teacher_npz": str(teacher_best),
            "landability_npz": str(land_gen2),
            "prof_spec": {**prof_turn, "goal_yaw_rad": math.radians(-145.0)},
        }
        row_t = sim2sim._footstep_run_trial(job_teacher)
        assert row_t["fall"] is False
        assert row_t["n_aborts"] == 0
        assert row_t["goal_yaw_deg"] == -145.
        assert float(row_t["final_dist_to_goal_m"]) <= 0.50
        assert float(row_t["final_goal_yaw_err_deg"]) <= 15.0
        assert row_t["ds_converged"] is True
        assert row_t["ego_completed"] is True


def test_reviewer_regression_turning_arc_crossing_tracks_local_goal_and_cooldown() -> None:
    """Regression suite for stationary-turn exemption, DualESDF QP gate, path_jump trigger, raycast tracking, subgoal convergence, and cooldown."""
    import sim2sim as s2s

    from supermimic.planner import world_to_local_pose_np
    from supermimic.planner.ego_grid import ClusterSegment

    # 1. Stationary in-place turn nonprogress exemption, QP DualESDF active gate, and _check_path_jump_trigger
    class _PivotTeacher:
        obs_dim = 40
        preferred_mode = 0

        def forward_raw(self, *inputs):
            grid = inputs[0]
            raw = np.zeros((*grid.shape[:-3], 166), dtype=np.float32)
            # Negative dx (-0.05) pivot step so translational dot(u_fwd, pair_midpoint - mid_xy) < -0.025
            raw[..., 3:75] = np.tile(physical_to_pretanh_np(np.array([-0.05, 0.24, 0.22, 0.42])), 18)
            raw[..., 147:165] = -10.0
            raw[..., 0] = 5.0
            raw[..., -1] = 1.0
            return raw, inputs[-1]

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    pl_turn = HybridFootstepPlanner(teacher=_PivotTeacher(), cfg=HybridPlannerCfg(step_triggered_hold=True))
    se2_clip = pl_turn.set_local_subgoal(
        np.array([6.0, 0.0]), t_obs=0.0, base_pos_odom=np.zeros(2), base_yaw_odom=0.0
    )
    assert se2_clip is not None and float(np.linalg.norm(se2_clip.xy[-1])) <= 4.0 + 1e-6

    se2_turn = pl_turn.set_local_subgoal(
        np.array([0.0, 0.0]), yaw=1.4, t_obs=0.0, base_pos_odom=np.zeros(2), base_yaw_odom=0.0
    )
    assert se2_turn is not None and se2_turn.is_stationary and se2_turn.total_length > 1e-4
    out_turn = pl_turn.plan_step(
        MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=np.array([0.0, -0.06]), t_now=0.0, step_id=1
    )
    assert pl_turn.teacher_trace[-1]["nonprogress_modes"] == []
    assert out_turn.mode == MODE_LEFT_SWING

    # Verify QP DualESDF is active when teacher is set alongside SE2Path (zero ego_intent dependency)
    pl_esdf = HybridFootstepPlanner(teacher=_PivotTeacher(), cfg=HybridPlannerCfg(step_triggered_hold=True))
    pl_esdf.set_path(_make_straight_path(length_m=3.0))
    occ_esdf = DualESDF(np.full((64, 64), -0.5), np.full((64, 64), -0.5))
    pl_esdf.set_teacher_perception(np.zeros((4, 64, 64), dtype=np.float32), occ_esdf)
    ref_fwd = [
        FootstepTarget(FOOT_LEFT, np.array([0.22, 0.12, 0.0]), 0.0, step_duration=0.42, ds_duration=0.04),
        FootstepTarget(FOOT_RIGHT, np.array([0.44, -0.12, 0.0]), 0.0, step_duration=0.42, ds_duration=0.04),
        FootstepTarget(FOOT_LEFT, np.array([0.66, 0.12, 0.0]), 0.0, step_duration=0.42, ds_duration=0.04),
        FootstepTarget(FOOT_RIGHT, np.array([0.88, -0.12, 0.0]), 0.0, step_duration=0.42, ds_duration=0.04),
    ]
    _, qp_esdf_ok, _ = pl_esdf._solve_qp_with_cop_retry(
        FOOT_RIGHT, p_R, 0.0, np.array([0.04, -0.04]), ref_fwd,
        t_now=0.0, phi_c=0.0, locked_step1=None, p_sw_cur=p_L, t_cur_step=0.42, is_u1_locked=False,
    )
    assert not qp_esdf_ok, "QP must enforce DualESDF when teacher is active on SE2Path!"

    # Verify Trigger #3 _check_path_jump_trigger fires on lateral shift > 0.35 m or yaw jump > 25 deg
    pl_jmp = HybridFootstepPlanner.from_npz(
        SAMPLER_M3_NPZ, LANDABILITY_NPZ, cfg=HybridPlannerCfg(step_triggered_hold=True, replan_period_s=0.08)
    )
    pl_jmp.set_local_trajectory(
        np.array([[0.0, 0.0], [1.5, 0.0], [3.0, 0.0]]), t_obs=0.0, base_pos_odom=np.zeros(2), base_yaw_odom=0.0
    )
    j0 = pl_jmp.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=np.array([0.06, -0.02]), t_now=0.0, step_id=1)
    assert j0.diagnostics.replanned is True
    pl_jmp.set_local_trajectory(
        np.array([[0.0, 0.50], [1.5, 0.50], [3.0, 0.50]]), t_obs=0.08, base_pos_odom=np.zeros(2), base_yaw_odom=0.0
    )
    ref_jmp = pl_jmp._build_local_ref_path(p_R, 0.0, 0.0, False, np.zeros(2), 0.0)
    assert pl_jmp._check_path_jump_trigger(ref_jmp, False) is True
    xi_j1 = pl_jmp.evaluate_expected_dcm_world(p_R, 0.0, phi=0.20)
    assert xi_j1 is not None
    j1 = pl_jmp.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.20, xi_dcm=xi_j1, t_now=0.08, step_id=1)
    assert j1.diagnostics.replanned is True

    # 2. Real MuJoCo dual-sensor raycast on moving cylinder (NO private _l_body.fill(0) hack!)
    obs_dyn = [
        ss.EgoSceneObstacle(
            "dyn_diag_0",
            "cylinder",
            (5.40, -1.30),
            height=1.70,
            radius=0.18,
            is_dynamic=True,
            motion_kind="linear_patrol",
            vel_xy=(-0.06, 0.34),
            patrol_period_s=15.0,
        ),
    ]
    m_dyn = s2s.unitree_model(0.0, None, False, ego_obstacles=obs_dyn)
    d_dyn = mujoco.MjData(m_dyn)
    d_dyn.qpos[0:3] = [3.80, 0.0, 0.78]
    d_dyn.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mocap_dyn = ss.DynamicMocapController(m_dyn, obs_dyn)
    gb_dyn = LocalEgoGridBuilder()
    sim_dyn = ss.G1DualSensorSimulator(m_dyn, sensor_mode="both")
    valid_vel_frames = 0
    for step_i in range(10):
        t_cur = 0.10 * step_i
        mocap_dyn.step(d_dyn, t_cur)
        mujoco.mj_forward(m_dyn, d_dyn)
        tubes_d = sim_dyn.update_ego_grid(
            d_dyn,
            gb_dyn,
            t_now=t_cur,
            dt=0.10,
            p_stance_true_w=np.array([3.80, 0.0, 0.0]),
            psi_stance_true_w=0.0,
        )
        if any(float(tb.vel_xy[1]) > 0.15 for tb in tubes_d if 3.80 + float(tb.pos_xy[0]) > 4.5):
            valid_vel_frames += 1
    assert valid_vel_frames >= 4, f"Real single-sided raycast failed to track moving cylinder ({valid_vel_frames}/10 frames)"

    # 3. Two dynamic cylinders crossing within < 0.25 m during roll_on_stance_switch (zero track-ID swap)
    gb_cross = LocalEgoGridBuilder()

    for k in range(5):
        t_k = 0.10 * k
        if k == 3:
            # Stance switch occurs right as cylinders pass within 0.16 m of each other!
            gb_cross.roll_on_stance_switch((0.20, -0.24), 0.05)
        # Compute positions in current F_stance_td frame
        y_a = -0.30 + 0.50 * t_k + (0.24 if k >= 3 else 0.0)
        y_b = +0.30 - 0.50 * t_k + (0.24 if k >= 3 else 0.0)
        x_a = 1.40 - (0.20 if k >= 3 else 0.0)
        x_b = 1.52 - (0.20 if k >= 3 else 0.0)
        if k >= 3:
            c_r, s_r = math.cos(0.05), math.sin(0.05)
            x_a, y_a = c_r * x_a + s_r * y_a, -s_r * x_a + c_r * y_a
            x_b, y_b = c_r * x_b + s_r * y_b, -s_r * x_b + c_r * y_b
        segs_c = [
            ClusterSegment(pos_xy=np.array([x_a, y_a]), radius=0.16, height=1.70, is_split_segment=False, num_cells=6),
            ClusterSegment(pos_xy=np.array([x_b, y_b]), radius=0.16, height=1.70, is_split_segment=False, num_cells=6),
        ]
        vmap = gb_cross._update_velocity_tracks_10hz(segs_c, t_k)
    assert vmap[0][0][1] > 0.25 and vmap[1][0][1] < -0.25, f"Track ID swap during crossing + stance switch: {vmap}"

    # 4. >125 stance switches stale eviction + LOCAL_GOAL convergence to MODE_DS_STOP
    gb_ev = LocalEgoGridBuilder()
    gb_ev.integrate_scan(
        np.array([0.05, 0.0, 1.2], dtype=np.float32),
        np.array([[1.2, 0.2, 0.8]], dtype=np.float32),
        np.ones(1, dtype=bool),
        sensor="mid360",
    )
    for k in range(125):
        gb_ev.roll_on_stance_switch((0.18, ((-1) ** k) * 0.24), ((-1) ** k) * 0.04)
        gb_ev.decay_step(0.40)
    assert float(np.max(gb_ev.get_local_grid()[[0, 1, 3]])) == 0.0

    pl_goal = HybridFootstepPlanner.from_npz(
        SAMPLER_M3_NPZ,
        LANDABILITY_NPZ,
        cfg=HybridPlannerCfg(step_triggered_hold=True),
    )
    cur_L, cur_R = p_L.copy(), p_R.copy()
    mode_g = MODE_LEFT_SWING
    xi_g = np.array([0.04, -0.04], dtype=np.float64)
    reached_ds = False
    for step_i in range(1, 14):
        mid_g = 0.5 * (cur_L[:2] + cur_R[:2])
        g_loc, g_yaw = world_to_local_pose_np(np.array([1.20, 0.0, 0.0]), 0.0, np.array([mid_g[0], mid_g[1], 0.0]), 0.0)
        pl_goal.set_local_subgoal(
            g_loc[:2], yaw=g_yaw, t_obs=0.4 * step_i, base_pos_odom=mid_g, base_yaw_odom=0.0, stop_on_arrival=True
        )
        out_g = pl_goal.plan_step(
            mode_g, cur_L, 0.0, cur_R, 0.0, phi=0.0, xi_dcm=xi_g, t_now=0.4 * step_i, step_id=step_i
        )
        if out_g.mode == MODE_DS_STOP:
            reached_ds = True
            break
        xi_g = out_g.xi_traj[0].copy()
        if mode_g == MODE_LEFT_SWING:
            cur_L = out_g.steps[0].pos.copy()
            mode_g = MODE_RIGHT_SWING
        else:
            cur_R = out_g.steps[0].pos.copy()
            mode_g = MODE_LEFT_SWING
    assert reached_ds, "set_local_subgoal failed to converge to MODE_DS_STOP!"

    # 5. Non-worsening negative committed_clr MUST hold within < 0.08 s cooldown (no 50 Hz thrash)
    pl_cd = HybridFootstepPlanner.from_npz(
        SAMPLER_M3_NPZ,
        LANDABILITY_NPZ,
        cfg=HybridPlannerCfg(step_triggered_hold=True, replan_period_s=0.08),
    )
    pl_cd.set_path(_make_straight_path(length_m=2.5))
    encroach_obs = [DynamicObstacleTube(pos_xy=np.array([0.10, 0.25]), vel_xy=np.zeros(2), radius=0.16, height=1.70)]
    pl_cd.set_obstacles(encroach_obs)
    c0 = pl_cd.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=np.array([0.06, -0.02]), t_now=0.0, step_id=1)
    assert c0.diagnostics.replanned is True
    assert pl_cd._committed_clr < 0.0
    xi_02 = pl_cd.evaluate_expected_dcm_world(p_R, 0.0, phi=0.05)
    assert xi_02 is not None
    c1 = pl_cd.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.05, xi_dcm=xi_02, t_now=0.02, step_id=1)
    assert c1.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP
