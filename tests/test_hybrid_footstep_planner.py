"""Unit, closed-loop, isolation, latency, and 1 kHz Sim2Sim tests for the M4-A Hybrid Footstep Planner.

Covers ``docs/FOOTSTEP_PLANNER_TRAINING_DESIGN.md`` §5.1(b), §5.2, §5.4 (M4), and §5.6 (``L3``):
  1. 5-tier hybrid fallback chain:
       - Tier 1/3 ``sampler_qp`` with real frozen M3 ``Sampler_1 v2`` + M1 ``LandabilityHead_0``;
       - Tier 2/3 mode re-ranking (obstacle clearance + ``LandabilityHead`` ``P(feasible)``) and
         sequential QP promotion (rank 0 -> rank 1 -> rank 2);
       - Tier 4 ``astar_qp`` fallback when all 3 sampler modes fail QP + fair ``PathFollowingAStarPlanner``;
       - Tier 5 ``capture_stop`` 2-step emergency stop fallback under extreme DCM perturbation;
       - Terminal stop convergence & ``closing_snap`` -> canonical ``MODE_DS_STOP``.
  2. Bilateral obstacle switching around a centered / slightly shifted blocking ``DynamicObstacleTube``
     with positive obstacle clearance, bidirectional ``>= 0.15 m`` anti-crossover, and ``<= 1.35`` ellipsoid.
  3. Critical boundary edge cases:
       - ``phi > 0.65`` (``G1_RETARGET_PHI_MAX``) strict zero-drift hard lock of ``(u_1, T_1, stop_1)``
         while ``u_2..u_4`` continue updating;
       - ``MODE_DS_STOP`` exit (``L3``): live right-foot pose anchoring from ``obs_state[6:11]`` and
         ``first_swing_logit`` selection (``L`` vs ``R``) with ``exit_ds=True``;
       - ``xi_hat[0:6]`` graceful neutral zero fallback (``xi_contact_hat=None``), explicit 6-D input,
         and 34-D / 40-D sampler compatibility;
       - ``~12.5 Hz`` (``0.08 s``) + touchdown (``phi = 0`` / stance switch) replan cadence.
  4. ``DeployCore`` + ``FootstepGoalSource`` + ``HybridFootstepPlanner`` closed-loop integration,
     diagnostics accumulation, deterministic ``core.close()`` cleanup (incl. ``async_astar=True``),
     and zero regression of legacy ``HierarchicalFootstepPlanner``, scripted queue, and external ``g_step``.
  5. Subprocess zero-dependency isolation:
       - ``supermimic.planner.hybrid_planner``, ``supermimic.planner``, ``supermimic.deploy.core``:
         zero ``torch``, ``mjlab``, ``mujoco``;
       - ``scripts/deploy/sim2sim.py`` & ``--cmd footstep --help``: zero ``torch``, ``mjlab``.
  6. Strict single-thread CPU latency gate on real frozen ``.npz`` artifacts
     (``OMP/OPENBLAS/MKL_NUM_THREADS=1``): ``Sampler + LandabilityHead < 1.5 ms`` (stretch ``< 0.85 ms``),
     ``DCMFootstepQP < 1.0 ms``, and full ``HybridFootstepPlanner.plan_step`` well within 50 Hz budget.
  7. Real 1 kHz MuJoCo ``sim2sim.py --cmd footstep`` path-following E2E smoke test in BOTH ``hybrid``
     and ``astar`` modes using ``deploy_artifacts/footstep_walk_v3_60k/``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Must select headless EGL backend BEFORE any direct or indirect MuJoCo import.
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest

import supermimic.planner as planner_pkg
from supermimic.deploy.core import (
    FOOTSTEP_GOAL_DIM,
    G1_LEG_JOINT_NAMES,
    DeployConfig,
    DeployCore,
    FootstepGoalSource,
    SafetyCfg,
)
from supermimic.planner import (
    DS_CANONICAL_U2,
    FOOT_LEFT,
    FOOT_RIGHT,
    G1_ELLIPSOID_LIMIT,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_OMEGA_0,
    G1_RETARGET_PHI_MAX,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    HYBRID_FALLBACK_TIERS,
    HYBRID_LEG_JOINT_NAMES,
    HYBRID_TIER_ASTAR_QP,
    HYBRID_TIER_CACHED_QP,
    HYBRID_TIER_CAPTURE_STOP,
    HYBRID_TIER_CLOSING_SNAP,
    HYBRID_TIER_DS_STOP,
    HYBRID_TIER_HOLD_STEP,
    HYBRID_TIER_SAMPLER_QP,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    SAMPLER_CONTACT_XI_DIM,
    SAMPLER_DEFAULT_NUM_OBS_SLOTS,
    SAMPLER_DEFAULT_NUM_WAYPOINTS,
    SAMPLER_HORIZON_STEPS,
    SAMPLER_NUM_MODES,
    SAMPLER_OBS_STATE_DIM,
    SAMPLER_SW_POSE_SLICE,
    DCMQPResult,
    DecodedSamplerOutput,
    DynamicObstacleTube,
    FootstepTarget,
    HierarchicalFootstepPlanner,
    HybridFootstepPlanner,
    HybridPlanDiagnostics,
    HybridPlannerCfg,
    NumpyLandabilityHead,
    PathFollowingAStarPlanner,
    SE2Path,
    check_step_kinematics,
    decode_sampler_output_np,
    encode_g_step_local_np,
    local_to_world_pose_np,
    physical_to_pretanh_np,
    world_to_local_pose_np,
    wrap_to_pi_np,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SIM2SIM_PATH = REPO_ROOT / "scripts" / "deploy" / "sim2sim.py"

SAMPLER_M3_NPZ = REPO_ROOT / "logs" / "footstep_sampler_rl_m3_v2" / "sampler_rl_np.npz"
SAMPLER_S1_NPZ = REPO_ROOT / "logs" / "footstep_sampler_s1_v0" / "sampler_np.npz"
LANDABILITY_NPZ = REPO_ROOT / "logs" / "landability_v3_gen0b_nopw" / "landability_np.npz"
DEPLOY_ART_DIR = REPO_ROOT / "deploy_artifacts" / "footstep_walk_v3_60k"
DEPLOY_CFG_PATH = DEPLOY_ART_DIR / "deploy_config.json"
DEPLOY_ONNX_PATH = DEPLOY_ART_DIR / "policy.onnx"


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _clean_subprocess_env(*, single_thread: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("MUJOCO_GL", None)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)
    if single_thread:
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            env[key] = "1"
    return env


def _run_isolated_python(
    code: str,
    *,
    timeout: float = 90.0,
    single_thread: bool = False,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=_clean_subprocess_env(single_thread=single_thread),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    assert proc.returncode == 0, f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc


def _make_straight_path(
    length_m: float = 2.4,
    *,
    v_ref: float = 0.55,
    y_offset: float = 0.0,
    yaw: float = 0.0,
    n_knots: int = 25,
) -> SE2Path:
    u = np.linspace(0.0, float(length_m), int(n_knots), dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    xy = np.stack([u * c - y_offset * s, u * s + y_offset * c], axis=-1)
    psi = np.full((n_knots,), float(yaw), dtype=np.float64)
    v = np.full((n_knots,), float(v_ref), dtype=np.float64)
    v[-1] = 0.0
    if n_knots >= 3:
        v[-2] = 0.5 * float(v_ref)
    return SE2Path(xy=xy, psi=psi, v_ref=v)


def _make_curved_path(
    radius: float = 2.0,
    angle_rad: float = math.pi / 3.0,
    *,
    v_ref: float = 0.50,
    n_knots: int = 25,
) -> SE2Path:
    theta = np.linspace(0.0, float(angle_rad), int(n_knots), dtype=np.float64)
    sgn = 1.0 if angle_rad >= 0.0 else -1.0
    r_abs = abs(float(radius))
    x = r_abs * np.sin(np.abs(theta))
    y = sgn * r_abs * (1.0 - np.cos(np.abs(theta)))
    xy = np.stack([x, y], axis=-1)
    v = np.full((n_knots,), float(v_ref), dtype=np.float64)
    v[-1] = 0.0
    if n_knots >= 3:
        v[-2] = 0.5 * float(v_ref)
    return SE2Path(xy=xy, psi=theta, v_ref=v)


def _assert_steps_kinematically_valid(
    stance_foot: int,
    p_stance: np.ndarray,
    psi_stance: float,
    steps: Sequence[FootstepTarget],
    *,
    tol: float = 1e-4,
) -> None:
    """Assert bidirectional >= 0.15 m anti-crossover, asymmetric yaw, and <= 1.35 ellipsoid on every step."""
    prev_p = np.asarray(p_stance, dtype=np.float64)
    prev_psi = float(psi_stance)
    prev_f = int(stance_foot)
    for idx, st in enumerate(steps):
        assert st.foot == 1 - prev_f, f"step[{idx}] did not alternate foot: prev={prev_f}, cur={st.foot}"
        assert G1_STEP_T_MIN - 1e-6 <= st.step_duration <= G1_STEP_T_MAX + 1e-6, (idx, st.step_duration)
        dp_loc, dpsi_loc = world_to_local_pose_np(st.pos, st.yaw, prev_p, prev_psi)
        sgn = 1.0 if st.foot == FOOT_LEFT else -1.0
        dx = float(dp_loc[0])
        dy_out = sgn * float(dp_loc[1])
        dpsi_out = sgn * float(dpsi_loc)
        assert -G1_MAX_DX_BWD - tol <= dx <= G1_MAX_DX_FWD + tol, (idx, dx)
        assert G1_MIN_LATERAL_Y - tol <= dy_out <= G1_MAX_LATERAL_Y + tol, (idx, dy_out)
        assert -G1_MAX_DPSI_INWARD - tol <= dpsi_out <= G1_MAX_DPSI_OUTWARD + tol, (idx, dpsi_out)
        # Bidirectional reverse F_land anti-crossover (>= 0.15 m)
        rev_p, _ = world_to_local_pose_np(prev_p, prev_psi, st.pos, st.yaw)
        rev_lat = -sgn * float(rev_p[1])
        assert rev_lat >= G1_MIN_ANTI_CROSSOVER_Y - tol, f"step[{idx}] reverse anti-crossover violated: {rev_lat:.5f} m"
        # Ellipsoid reachability <= 1.35
        dx_lim = G1_MAX_DX_FWD if dx >= 0.0 else G1_MAX_DX_BWD
        ell = (dx / dx_lim) ** 2 + ((dy_out - G1_NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (float(dpsi_loc) / 0.52) ** 2
        assert ell <= G1_ELLIPSOID_LIMIT + 1e-3, f"step[{idx}] ellipsoid violated: {ell:.5f}"
        assert check_step_kinematics(
            float(prev_p[0]),
            float(prev_p[1]),
            prev_psi,
            prev_f,
            float(st.pos[0]),
            float(st.pos[1]),
            float(st.yaw),
            st.foot,
        ), f"check_step_kinematics failed at step[{idx}]: dp={dp_loc}, dpsi={dpsi_loc}"
        prev_p = st.pos
        prev_psi = float(st.yaw)
        prev_f = int(st.foot)


def _assert_g_step_valid(g_step: np.ndarray) -> None:
    assert isinstance(g_step, np.ndarray)
    assert g_step.shape == (FOOTSTEP_GOAL_DIM,) == (17,)
    assert np.all(np.isfinite(g_step)), f"Non-finite g_step: {g_step}"
    mode_sum = float(np.sum(g_step[:3]))
    assert math.isclose(mode_sum, 1.0, abs_tol=1e-5), f"Invalid mode one-hot: {g_step[:3]}"
    assert float(g_step[10]) >= -1e-6, f"Negative t_rem: {g_step[10]}"


class _StubSampler:
    """Deterministic pure-NumPy sampler stub emitting controlled ``DecodedSamplerOutput`` via real decoder."""

    def __init__(
        self,
        mode_steps_signed: np.ndarray,
        *,
        pi_logits: Sequence[float] = (0.0, 0.0, 0.0),
        stop_logits: np.ndarray | None = None,
        first_swing_logit: float = 2.0,
        use_contact_xi: bool = True,
        num_waypoints: int = SAMPLER_DEFAULT_NUM_WAYPOINTS,
        num_obs_slots: int = SAMPLER_DEFAULT_NUM_OBS_SLOTS,
    ) -> None:
        arr = np.asarray(mode_steps_signed, dtype=np.float32)
        assert arr.shape == (SAMPLER_NUM_MODES, SAMPLER_HORIZON_STEPS, 4)
        self.mode_steps_signed = arr.copy()
        self.pi_logits = np.asarray(pi_logits, dtype=np.float32).reshape(SAMPLER_NUM_MODES)
        if stop_logits is None:
            self.stop_logits = np.full((SAMPLER_NUM_MODES, SAMPLER_HORIZON_STEPS), -6.0, dtype=np.float32)
        else:
            self.stop_logits = np.asarray(stop_logits, dtype=np.float32).reshape(
                SAMPLER_NUM_MODES, SAMPLER_HORIZON_STEPS
            )
        self.first_swing_logit = float(first_swing_logit)
        self.use_contact_xi = bool(use_contact_xi)
        self.num_modes = SAMPLER_NUM_MODES
        self.horizon_steps = SAMPLER_HORIZON_STEPS
        self.num_waypoints = int(num_waypoints)
        self.num_obs_slots = int(num_obs_slots)
        self.calls: list[dict[str, Any]] = []

    def _build_raw(self) -> np.ndarray:
        mu = physical_to_pretanh_np(self.mode_steps_signed, sign_y=None)  # (M, K, 4)
        log_std = np.full_like(mu, -3.0, dtype=np.float32)
        cont = np.stack([mu, log_std], axis=-1).reshape(-1)
        raw = np.concatenate(
            [
                self.pi_logits.reshape(-1),
                cont,
                self.stop_logits.reshape(-1),
                np.array([self.first_swing_logit], dtype=np.float32),
            ],
            axis=0,
        ).astype(np.float32)
        return raw

    def predict(
        self,
        obs_state: np.ndarray,
        path_waypoints: np.ndarray,
        obs_tubes: np.ndarray,
        *,
        xi_contact: np.ndarray | None = None,
        quantize_duration: bool = True,
        project_kinematics: bool = True,
        enforce_u1_lock: bool = True,
        phi: float | np.ndarray | None = None,
        active_t1: float | np.ndarray | None = None,
        active_stop1: float | bool | np.ndarray | None = None,
        stop_threshold: float = 0.5,
        **kwargs: Any,
    ) -> DecodedSamplerOutput:
        self.calls.append(
            {
                "obs_state": np.asarray(obs_state, dtype=np.float32).copy(),
                "path_waypoints": np.asarray(path_waypoints, dtype=np.float32).copy(),
                "obs_tubes": np.asarray(obs_tubes, dtype=np.float32).copy(),
                "xi_contact": None if xi_contact is None else np.asarray(xi_contact, dtype=np.float32).copy(),
                "phi": phi,
                "active_t1": active_t1,
                "active_stop1": active_stop1,
                "kwargs": dict(kwargs),
            }
        )
        raw = self._build_raw()
        return decode_sampler_output_np(
            raw,
            obs_state,
            sample=False,
            quantize_duration=quantize_duration,
            project_kinematics=project_kinematics,
            enforce_u1_lock=enforce_u1_lock,
            phi=phi,
            active_t1=active_t1,
            active_stop1=active_stop1,
            stop_threshold=stop_threshold,
        )


class _StubLandability:
    """Deterministic LandabilityHead stub returning controlled ``(B, 8)`` predictions."""

    def __init__(
        self,
        p_feasible: Sequence[float],
        *,
        peak_tilt_rad: Sequence[float] = (0.08, 0.08, 0.08),
        p_fall: Sequence[float] = (0.02, 0.02, 0.02),
    ) -> None:
        n = len(p_feasible)
        self.pred = np.zeros((n, 8), dtype=np.float32)
        self.pred[:, 0] = np.asarray(p_feasible, dtype=np.float32)
        self.pred[:, 1] = 0.015  # e_land_xy
        self.pred[:, 2] = 0.03   # e_land_yaw
        self.pred[:, 3] = np.asarray(peak_tilt_rad, dtype=np.float32)
        self.pred[:, 4] = 0.01   # max_slip
        self.pred[:, 5] = 0.40   # torque_ratio
        self.pred[:, 6] = 0.02   # e_dcm
        self.pred[:, 7] = np.asarray(p_fall, dtype=np.float32)
        self.calls: list[np.ndarray] = []

    def predict(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        self.calls.append(arr.copy())
        return self.pred[: arr.shape[0]].copy()


def _run_closed_loop_lipm_walk(
    planner: HybridFootstepPlanner,
    path: SE2Path,
    *,
    obstacles: list[DynamicObstacleTube] | None = None,
    max_ticks: int = 650,
    dt: float = 0.02,
    ds_canonical_u2: bool = True,
) -> dict[str, Any]:
    """Closed-loop 50 Hz 3D-LIPM simulation driving ``HybridFootstepPlanner`` along ``path``."""
    planner.set_path(path)
    if obstacles is not None:
        planner.set_obstacles(obstacles)

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    psi_L = 0.0
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    psi_R = 0.0
    p_com = np.array([0.0, 0.0], dtype=np.float64)
    v_com = np.array([0.0, 0.0], dtype=np.float64)

    mode = planner.choose_initial_swing_mode(p_L, psi_L, p_R, psi_R, xi_dcm=p_com)
    phi = 0.0
    step_id = 0
    swing_start_pos = p_L.copy() if mode == MODE_LEFT_SWING else p_R.copy()
    swing_start_yaw = psi_L if mode == MODE_LEFT_SWING else psi_R

    converged_plan = None
    tiers_seen: list[str] = []
    min_obs_clr = float("inf")

    for tick in range(max_ticks):
        t_now = tick * dt
        xi_dcm = p_com + v_com / G1_OMEGA_0
        p_stance = p_R if mode == MODE_LEFT_SWING else p_L
        psi_stance = psi_R if mode == MODE_LEFT_SWING else psi_L
        cur_swing = p_L if mode == MODE_LEFT_SWING else p_R

        plan = planner.plan_step(
            mode,
            p_L,
            psi_L,
            p_R,
            psi_R,
            phi=phi,
            xi_dcm=xi_dcm,
            com_pos_xy=p_com,
            com_vel_xy=v_com,
            t_now=t_now,
            p_swing_est=cur_swing,
            step_id=step_id,
            ds_canonical_u2=ds_canonical_u2,
        )
        _assert_g_step_valid(plan.g_step)
        diag = plan.diagnostics
        assert isinstance(diag, HybridPlanDiagnostics)
        tiers_seen.append(diag.fallback_tier)

        if obstacles:
            for obs in obstacles:
                c = obs.center_at(t_now)
                r = obs.radius_at(t_now)
                min_obs_clr = min(
                    min_obs_clr,
                    float(np.linalg.norm(p_L[:2] - c)) - r,
                    float(np.linalg.norm(p_R[:2] - c)) - r,
                )

        if plan.mode == MODE_DS_STOP:
            converged_plan = plan
            break

        target_1 = plan.steps[0]
        T_1 = float(np.clip(target_1.step_duration, G1_STEP_T_MIN, G1_STEP_T_MAX))
        phi_next = phi + dt / T_1
        s_next = min(1.0, phi_next) ** 2 * (3.0 - 2.0 * min(1.0, phi_next))
        next_sw_pos = swing_start_pos + s_next * (target_1.pos - swing_start_pos)
        next_sw_yaw = float(
            wrap_to_pi_np(swing_start_yaw + s_next * float(wrap_to_pi_np(target_1.yaw - swing_start_yaw)))
        )

        if mode == MODE_LEFT_SWING:
            p_L, psi_L = next_sw_pos, next_sw_yaw
        else:
            p_R, psi_R = next_sw_pos, next_sw_yaw

        # Bounded-sole 3D-LIPM CoP tracker
        t_rem_step = max(dt, (1.0 - phi) * T_1)
        b_rem = math.exp(G1_OMEGA_0 * t_rem_step)
        stop_soon = target_1.is_stop or (len(plan.steps) >= 2 and plan.steps[1].is_stop)
        des_xi_td = 0.5 * (p_stance[:2] + target_1.xy) if stop_soon else target_1.xy
        r_cop_des = (b_rem * xi_dcm - des_xi_td) / (b_rem - 1.0) if b_rem > 1.02 else p_stance[:2]
        dp_cop_loc, _ = world_to_local_pose_np(
            np.array([r_cop_des[0], r_cop_des[1], 0.0]), psi_stance, p_stance, psi_stance
        )
        dp_cop_cl = np.array(
            [float(np.clip(dp_cop_loc[0], -0.075, 0.075)), float(np.clip(dp_cop_loc[1], -0.035, 0.035)), 0.0]
        )
        r_cop_w, _ = local_to_world_pose_np(dp_cop_cl, 0.0, p_stance, psi_stance)
        acc_com = (G1_OMEGA_0 ** 2) * (p_com - r_cop_w[:2])
        v_com = v_com + dt * acc_com
        p_com = p_com + dt * v_com

        if phi_next >= 1.0:
            if mode == MODE_LEFT_SWING:
                p_L, psi_L = target_1.pos.copy(), target_1.yaw
                dp_chk, _ = world_to_local_pose_np(p_L, psi_L, p_R, psi_R)
                assert dp_chk[1] >= G1_MIN_ANTI_CROSSOVER_Y - 1e-3
                mode = MODE_RIGHT_SWING
                swing_start_pos, swing_start_yaw = p_R.copy(), psi_R
            else:
                p_R, psi_R = target_1.pos.copy(), target_1.yaw
                dp_chk, _ = world_to_local_pose_np(p_R, psi_R, p_L, psi_L)
                assert -dp_chk[1] >= G1_MIN_ANTI_CROSSOVER_Y - 1e-3
                mode = MODE_LEFT_SWING
                swing_start_pos, swing_start_yaw = p_L.copy(), psi_L
            phi = 0.0
            step_id += 1
            mid_feet = 0.5 * (p_L[:2] + p_R[:2])
            xi_post = p_com + v_com / G1_OMEGA_0
            ds_alpha = math.exp(-3.5 * max(target_1.ds_duration, 0.05))
            xi_damped = mid_feet + ds_alpha * (xi_post - mid_feet)
            p_com = 0.75 * p_com + 0.25 * mid_feet
            v_com = G1_OMEGA_0 * (xi_damped - p_com)
        else:
            phi = phi_next

    return {
        "converged_plan": converged_plan,
        "p_L": p_L,
        "psi_L": psi_L,
        "p_R": p_R,
        "psi_R": psi_R,
        "p_com": p_com,
        "v_com": v_com,
        "tiers_seen": tiers_seen,
        "min_obs_clr": min_obs_clr,
        "diagnostics": planner.get_diagnostics(),
    }


# ---------------------------------------------------------------------------
# 1. 5-Tier Hybrid Fallback Chain
# ---------------------------------------------------------------------------


def test_planner_exports_and_tier1_sampler_qp_real_artifacts() -> None:
    """Verify M4 public exports and Tier 1/3 ``sampler_qp`` with real frozen M3 + M1 artifacts."""
    for sym in (
        "HYBRID_FALLBACK_TIERS",
        "HYBRID_LEG_JOINT_NAMES",
        "HYBRID_TIER_ASTAR_QP",
        "HYBRID_TIER_CACHED_QP",
        "HYBRID_TIER_CAPTURE_STOP",
        "HYBRID_TIER_CLOSING_SNAP",
        "HYBRID_TIER_DS_STOP",
        "HYBRID_TIER_HOLD_STEP",
        "HYBRID_TIER_SAMPLER_QP",
        "HybridFootstepPlanner",
        "HybridPlanDiagnostics",
        "HybridPlannerCfg",
        "PathFollowingAStarPlanner",
    ):
        assert hasattr(planner_pkg, sym), f"Missing export {sym}"
        assert sym in planner_pkg.__all__, f"{sym} missing from planner.__all__"

    assert HYBRID_LEG_JOINT_NAMES == G1_LEG_JOINT_NAMES
    assert set(HYBRID_FALLBACK_TIERS) == {
        HYBRID_TIER_SAMPLER_QP,
        HYBRID_TIER_ASTAR_QP,
        HYBRID_TIER_CAPTURE_STOP,
        HYBRID_TIER_DS_STOP,
        HYBRID_TIER_CLOSING_SNAP,
        HYBRID_TIER_CACHED_QP,
        HYBRID_TIER_HOLD_STEP,
    }
    assert SAMPLER_M3_NPZ.is_file(), f"Missing frozen M3 sampler: {SAMPLER_M3_NPZ}"
    assert LANDABILITY_NPZ.is_file(), f"Missing frozen M1 landability: {LANDABILITY_NPZ}"

    planner = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    planner.set_path(_make_straight_path(length_m=2.4, v_ref=0.55))

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.08, 0.0], dtype=np.float64)
    plan = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0)

    _assert_g_step_valid(plan.g_step)
    assert plan.mode == MODE_LEFT_SWING
    assert plan.qp_feasible is True
    assert plan.used_capture_stop is False
    assert len(plan.steps) >= 2
    _assert_steps_kinematically_valid(FOOT_RIGHT, p_R, 0.0, plan.steps)

    diag = plan.diagnostics
    assert isinstance(diag, HybridPlanDiagnostics)
    assert diag.fallback_tier == HYBRID_TIER_SAMPLER_QP
    assert diag.selected_mode in (0, 1, 2)
    assert diag.p_feasible is not None and 0.0 <= diag.p_feasible <= 1.0
    assert len(diag.mode_p_feasible) == 3
    assert len(diag.mode_obs_clear) == 3
    assert diag.sampler_ms > 0.0
    assert diag.landability_ms > 0.0
    assert diag.qp_ms > 0.0
    assert diag.replanned is True

    cum = planner.get_diagnostics()
    assert cum["total_calls"] == 1
    assert cum["replan_calls"] == 1
    assert cum["sampler_calls"] == 1
    assert cum["tier_counts"][HYBRID_TIER_SAMPLER_QP] == 1
    assert sum(cum["mode_counts"]) == 1
    assert isinstance(json.dumps(cum), str)

    # Graceful landability=None ("none") ablation
    planner_noland = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, "none")
    planner_noland.set_path(_make_straight_path(length_m=2.4, v_ref=0.55))
    plan_nl = planner_noland.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0)
    _assert_g_step_valid(plan_nl.g_step)
    assert plan_nl.diagnostics.fallback_tier == HYBRID_TIER_SAMPLER_QP
    assert plan_nl.diagnostics.p_feasible is None
    assert plan_nl.diagnostics.landability_ms == 0.0


def test_tier2_mode_reranking_and_sequential_qp_promotion() -> None:
    """Exercise mode re-ranking (obstacle + LandabilityHead) and sequential QP promotion (mode 1 -> 2 -> 3)."""
    # Three kinematically valid K=4 chains (signed [dx, dy_out, dpsi_out, T_k]) for MODE_LEFT_SWING:
    #   mode 0: straight ahead along y=0 (will collide with centered obstacle at x=0.55, y=0.0)
    #   mode 1: left lateral bypass
    #   mode 2: right lateral bypass
    straight_chain = np.array(
        [
            [0.22, 0.24, 0.00, 0.42],
            [0.24, 0.24, 0.00, 0.42],
            [0.24, 0.24, 0.00, 0.42],
            [0.24, 0.24, 0.00, 0.42],
        ],
        dtype=np.float32,
    )
    left_chain = np.array(
        [
            [0.20, 0.34, 0.34, 0.42],
            [0.24, 0.17, -0.14, 0.42],
            [0.24, 0.34, 0.14, 0.42],
            [0.24, 0.18, 0.00, 0.42],
        ],
        dtype=np.float32,
    )
    right_chain = np.array(
        [
            [0.18, 0.17, -0.16, 0.42],
            [0.22, 0.34, 0.34, 0.42],
            [0.24, 0.17, -0.14, 0.42],
            [0.24, 0.34, 0.14, 0.42],
        ],
        dtype=np.float32,
    )
    mode_steps = np.stack([straight_chain, left_chain, right_chain], axis=0)
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.06, 0.0], dtype=np.float64)
    path = _make_straight_path(length_m=2.2, v_ref=0.55)

    # (A) Mode 0 has highest pi_prob, but is blocked by an obstacle -> re-ranked & mode 1 or 2 promoted!
    stub_s_obs = _StubSampler(mode_steps, pi_logits=(3.0, 0.5, 0.0))
    stub_l_eq = _StubLandability([0.90, 0.88, 0.87])
    planner_obs = HybridFootstepPlanner(sampler=stub_s_obs, landability=stub_l_eq)  # type: ignore[arg-type]
    planner_obs.set_path(path)
    obs_block = DynamicObstacleTube(pos_xy=np.array([0.96, 0.0]), vel_xy=np.zeros(2), radius=0.14, sigma_v=0.0)
    planner_obs.set_obstacles([obs_block])

    plan_obs = planner_obs.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0)
    diag_obs = plan_obs.diagnostics
    assert diag_obs.mode_obs_clear == (False, True, True)
    assert diag_obs.mode_ranking[0] != 0
    assert diag_obs.fallback_tier == HYBRID_TIER_SAMPLER_QP
    assert diag_obs.selected_mode in (1, 2)
    _assert_steps_kinematically_valid(FOOT_RIGHT, p_R, 0.0, plan_obs.steps)

    # (B) Low P(feasible) on mode 0 (despite highest pi_prob) -> LandabilityHead promotes mode 2!
    stub_s_land = _StubSampler(mode_steps, pi_logits=(2.5, 0.2, 0.0))
    stub_l_low0 = _StubLandability(
        [0.12, 0.45, 0.94],
        peak_tilt_rad=[0.42, 0.35, 0.08],
        p_fall=[0.70, 0.35, 0.02],
    )
    planner_land = HybridFootstepPlanner(sampler=stub_s_land, landability=stub_l_low0)  # type: ignore[arg-type]
    planner_land.set_path(path)
    plan_land = planner_land.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0)
    diag_land = plan_land.diagnostics
    assert diag_land.mode_ranking[0] == 2
    assert diag_land.selected_mode == 2
    assert diag_land.p_feasible == pytest.approx(0.94, abs=1e-4)
    assert diag_land.fallback_tier == HYBRID_TIER_SAMPLER_QP

    # (C) Sequential QP promotion: fail rank-0 mode (and rank-1 mode) in QP -> next ranked mode succeeds!
    for fail_first_n_modes in (1, 2):
        stub_s_qp = _StubSampler(mode_steps, pi_logits=(2.0, 1.0, 0.0))
        stub_l_qp = _StubLandability([0.92, 0.89, 0.86])
        planner_qp = HybridFootstepPlanner(sampler=stub_s_qp, landability=stub_l_qp)  # type: ignore[arg-type]
        planner_qp.set_path(path)

        orig_solve_helper = planner_qp._solve_qp_with_cop_retry
        call_idx = {"n": 0}

        def _wrapped_solve(*args: Any, _orig=orig_solve_helper, _fail_n=fail_first_n_modes, _cnt=call_idx, **kwargs: Any):
            idx = _cnt["n"]
            _cnt["n"] += 1
            if idx < _fail_n:
                dummy = DCMQPResult(
                    steps=[],
                    xi_traj=np.zeros((0, 2), dtype=np.float64),
                    feasible=False,
                    used_capture_stop=True,
                    solve_time_ms=0.05,
                )
                return dummy, False, 0.05
            return _orig(*args, **kwargs)

        planner_qp._solve_qp_with_cop_retry = _wrapped_solve  # type: ignore[method-assign]
        plan_promo = planner_qp.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0)
        diag_p = plan_promo.diagnostics
        assert call_idx["n"] == fail_first_n_modes + 1
        assert diag_p.fallback_tier == HYBRID_TIER_SAMPLER_QP
        assert diag_p.qp_feasible is True
        assert diag_p.selected_mode == diag_p.mode_ranking[fail_first_n_modes]
        _assert_g_step_valid(plan_promo.g_step)


def test_tier4_astar_qp_fallback_and_astar_baseline() -> None:
    """Exercise Stage 4 ``astar_qp`` fallback when all 3 sampler modes fail QP + fair ``PathFollowingAStarPlanner``."""
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.07, 0.0], dtype=np.float64)
    path = _make_straight_path(length_m=2.2, v_ref=0.55)

    # (A) All 3 sampler modes fail QP -> falls back to SpatiotemporalFootstepAStar via lookahead goal pair -> succeeds!
    planner = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    planner.set_path(path)
    orig_solve_helper = planner._solve_qp_with_cop_retry
    calls = {"n": 0}

    def _fail_sampler_modes_only(*args: Any, **kwargs: Any):
        idx = calls["n"]
        calls["n"] += 1
        if idx < SAMPLER_NUM_MODES:
            dummy = DCMQPResult(
                steps=[],
                xi_traj=np.zeros((0, 2), dtype=np.float64),
                feasible=False,
                used_capture_stop=True,
                solve_time_ms=0.05,
            )
            return dummy, False, 0.05
        return orig_solve_helper(*args, **kwargs)

    planner._solve_qp_with_cop_retry = _fail_sampler_modes_only  # type: ignore[method-assign]
    plan_fb = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0)
    _assert_g_step_valid(plan_fb.g_step)
    assert calls["n"] >= SAMPLER_NUM_MODES + 1
    assert plan_fb.qp_feasible is True
    assert plan_fb.used_capture_stop is False
    assert plan_fb.diagnostics.fallback_tier == HYBRID_TIER_ASTAR_QP
    assert plan_fb.diagnostics.selected_mode is None
    assert plan_fb.diagnostics.astar_ms > 0.0
    assert planner.get_diagnostics()["tier_counts"][HYBRID_TIER_ASTAR_QP] == 1
    _assert_steps_kinematically_valid(FOOT_RIGHT, p_R, 0.0, plan_fb.steps)

    # (B) Fair PathFollowingAStarPlanner baseline (use_sampler=False) on identical path + blocking obstacle
    astar_base = PathFollowingAStarPlanner()
    assert astar_base.use_sampler is False
    astar_base.set_path(path)
    obs = DynamicObstacleTube(pos_xy=np.array([0.95, 0.0]), vel_xy=np.zeros(2), radius=0.16, sigma_v=0.0)
    astar_base.set_obstacles([obs])
    plan_a = astar_base.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0)
    _assert_g_step_valid(plan_a.g_step)
    assert plan_a.diagnostics.fallback_tier == HYBRID_TIER_ASTAR_QP
    assert astar_base.get_diagnostics()["sampler_calls"] == 0
    _assert_steps_kinematically_valid(FOOT_RIGHT, p_R, 0.0, plan_a.steps)

    # (C) force_astar=True bypasses sampler on HybridFootstepPlanner
    planner2 = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    planner2.set_path(path)
    plan_fa = planner2.plan_step(
        MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, force_astar=True
    )
    assert plan_fa.diagnostics.fallback_tier == HYBRID_TIER_ASTAR_QP
    assert planner2.get_diagnostics()["sampler_calls"] == 0


def test_tier5_capture_stop_fallback_under_extreme_dcm() -> None:
    """Both sampler modes and A*+QP fail under extreme DCM perturbation -> 2-step emergency capture-stop."""
    planner = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    planner.set_path(_make_straight_path(length_m=2.4, v_ref=0.55))
    # Blocking obstacle wall + extreme uncapturable forward DCM offset (matches test_local_planner.py trap)
    trap_obs = [DynamicObstacleTube(pos_xy=np.array([0.65, 0.0]), vel_xy=np.zeros(2), radius=0.45, sigma_v=0.0)]
    planner.set_obstacles(trap_obs)

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi_extreme = np.array([1.25, 0.0], dtype=np.float64)

    plan = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_extreme, t_now=0.0)
    _assert_g_step_valid(plan.g_step)
    assert plan.diagnostics.fallback_tier == HYBRID_TIER_CAPTURE_STOP
    assert plan.used_capture_stop is True
    assert plan.qp_feasible is False
    assert len(plan.steps) == 2
    assert plan.steps[1].is_stop is True
    assert plan.g_step[16] == pytest.approx(1.0)
    assert planner.get_diagnostics()["tier_counts"][HYBRID_TIER_CAPTURE_STOP] == 1


def test_terminal_stop_convergence_and_closing_snap() -> None:
    """Verify ``closing_snap`` near terminal endpoint and full closed-loop convergence to canonical ``MODE_DS_STOP``."""
    # (A) Direct closing_snap unit check
    short_path = _make_straight_path(length_m=1.0, v_ref=0.45)
    planner_snap = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    planner_snap.set_path(short_path)
    # Left foot is already at terminal left pose (1.0, +0.12); Right foot trailing at (0.76, -0.12)
    p_L_term = np.array([1.0, 0.12, 0.0], dtype=np.float64)
    p_R_trail = np.array([0.76, -0.12, 0.0], dtype=np.float64)
    xi_slow = np.array([0.99, 0.02], dtype=np.float64)
    plan_snap = planner_snap.plan_step(
        MODE_RIGHT_SWING, p_L_term, 0.0, p_R_trail, 0.0, phi=0.0, xi_dcm=xi_slow, t_now=1.0
    )
    _assert_g_step_valid(plan_snap.g_step)
    assert plan_snap.diagnostics.fallback_tier == HYBRID_TIER_CLOSING_SNAP
    assert plan_snap.steps[0].is_stop is True
    assert float(np.linalg.norm(plan_snap.steps[0].pos[:2] - np.array([1.0, -0.12]))) < 0.03

    # (B) Full 50 Hz closed-loop LIPM/DCM rollout converging to canonical MODE_DS_STOP
    planner_cl = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    walk_path = _make_straight_path(length_m=1.25, v_ref=0.50)
    res = _run_closed_loop_lipm_walk(planner_cl, walk_path, max_ticks=650, ds_canonical_u2=True)

    conv = res["converged_plan"]
    assert conv is not None, f"Closed-loop hybrid planner did not converge to MODE_DS_STOP: {res['diagnostics']}"
    assert conv.mode == MODE_DS_STOP
    assert conv.diagnostics.fallback_tier == HYBRID_TIER_DS_STOP
    np.testing.assert_allclose(conv.g_step[:3], [0.0, 0.0, 1.0], atol=1e-12)
    assert abs(float(conv.g_step[8])) < 1e-12
    assert float(conv.g_step[9]) == pytest.approx(-1.0, abs=1e-12)
    assert float(conv.g_step[10]) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(conv.g_step[11:17], DS_CANONICAL_U2, atol=1e-12)

    assert res["diagnostics"]["tier_counts"][HYBRID_TIER_SAMPLER_QP] > 0
    mid_xy = 0.5 * (res["p_L"][:2] + res["p_R"][:2])
    pos_err = float(np.linalg.norm(mid_xy - walk_path.xy[-1]))
    assert pos_err <= planner_cl.cfg.pos_stop_tol + 0.02, f"Terminal midfoot err {pos_err:.3f} m"


# ---------------------------------------------------------------------------
# 2. Bilateral Obstacle Switching
# ---------------------------------------------------------------------------


def test_bilateral_obstacle_switching_and_kinematic_safety() -> None:
    """Centered blocking obstacle yields collision-free bypass; slight left/right shift switches bypass side."""
    path = _make_straight_path(length_m=2.4, v_ref=0.55)
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.07, 0.0], dtype=np.float64)

    def _plan_with_obs(obs_y: float) -> tuple[Any, DynamicObstacleTube, float]:
        planner = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
        planner.set_path(path)
        obs = DynamicObstacleTube(pos_xy=np.array([0.92, obs_y]), vel_xy=np.zeros(2), radius=0.18, sigma_v=0.0)
        planner.set_obstacles([obs])
        plan = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0)
        _assert_g_step_valid(plan.g_step)
        assert plan.diagnostics.fallback_tier in (HYBRID_TIER_SAMPLER_QP, HYBRID_TIER_ASTAR_QP)
        _assert_steps_kinematically_valid(FOOT_RIGHT, p_R, 0.0, plan.steps)

        # Verify positive foot-envelope obstacle clearance on every step
        t_acc = 0.0
        for st in plan.steps:
            t_acc += st.step_duration
            sd = obs.signed_distance(st.xy, t_acc, clearance=0.10)
            assert sd >= -1e-3, f"obs_y={obs_y}: step {st.xy} collided with obstacle (sd={sd:.4f})"
            t_acc += st.ds_duration

        # Compute terminal midfoot lateral offset relative to obstacle center y
        mid_end_y = 0.5 * float(plan.steps[-2].pos[1] + plan.steps[-1].pos[1])
        return plan, obs, mid_end_y

    # 1. Centered blocking obstacle (y = 0.0): picks a collision-free lateral bypass branch (left or right)
    plan_c, _, mid_c = _plan_with_obs(0.0)
    assert abs(mid_c) > 0.05 or plan_c.diagnostics.mode_obs_clear[plan_c.diagnostics.selected_mode or 0]

    # 2. Shift obstacle slightly LEFT (+0.16 m) vs slightly RIGHT (-0.16 m) -> switches bypass side cleanly!
    _, obs_left, mid_when_obs_left = _plan_with_obs(+0.16)
    _, obs_right, mid_when_obs_right = _plan_with_obs(-0.16)
    assert mid_when_obs_left < float(obs_left.pos_xy[1]) - 0.10, (
        f"Obstacle shifted left (+0.16) should bypass RIGHT, got mid_end_y={mid_when_obs_left:.3f}"
    )
    assert mid_when_obs_right > float(obs_right.pos_xy[1]) + 0.10, (
        f"Obstacle shifted right (-0.16) should bypass LEFT, got mid_end_y={mid_when_obs_right:.3f}"
    )
    assert mid_when_obs_left < mid_when_obs_right - 0.25


# ---------------------------------------------------------------------------
# 3. Critical Boundary Edge Cases
# ---------------------------------------------------------------------------


def test_phi_gt_065_strict_zero_drift_hard_lock() -> None:
    """``phi > 0.65`` strictly locks ``(u_1, T_1, stop_1)`` with ``0.0`` drift while ``u_2..u_4`` still update."""
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.06, 0.0], dtype=np.float64)

    planner = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    planner.set_path(_make_straight_path(length_m=2.4, v_ref=0.55))

    # Step commit at phi = 0.20 (unlocked)
    plan0 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.20, xi_dcm=xi, t_now=0.0, step_id=1)
    u1_locked_ref = plan0.g_step[3:8].copy()
    t1_locked_ref = float(plan0.steps[0].step_duration)
    stop1_locked_ref = bool(plan0.steps[0].is_stop)

    # Replan at phi > 0.65 under drastically diverging paths (sharp left vs sharp right)
    path_left = _make_curved_path(radius=1.5, angle_rad=+math.radians(60.0), v_ref=0.50)
    path_right = _make_curved_path(radius=1.5, angle_rad=-math.radians(60.0), v_ref=0.50)

    u2_by_dir: dict[str, np.ndarray] = {}
    u3_by_dir: dict[str, np.ndarray] = {}
    xi_td1_plan0 = plan0.xi_traj[0].copy()
    for phi_late in (0.66, 0.72, 0.85, 0.94):
        assert phi_late > G1_RETARGET_PHI_MAX
        # Physically consistent LIPM DCM at phi_late propagating into locked u_1 touchdown DCM xi_td1_plan0
        t_rem_late = (1.0 - phi_late) * t1_locked_ref
        xi_late = p_R[:2] + (xi_td1_plan0 - p_R[:2]) * math.exp(-G1_OMEGA_0 * t_rem_late)
        for tag, target_path in (("left", path_left), ("right", path_right)):
            planner.set_path(target_path, reset_state=False)
            p_late = planner.plan_step(
                MODE_LEFT_SWING,
                p_L,
                0.0,
                p_R,
                0.0,
                phi=phi_late,
                xi_dcm=xi_late,
                t_now=0.10 + phi_late * t1_locked_ref,
                step_id=1,
                force_replan=True,
            )
            _assert_g_step_valid(p_late.g_step)
            assert p_late.diagnostics.u1_locked is True
            assert p_late.mid_swing_frozen is True
            assert p_late.diagnostics.fallback_tier == HYBRID_TIER_SAMPLER_QP
            # Strict ZERO-drift on u_1, T_1, and stop_1
            max_u1_diff = float(np.max(np.abs(p_late.g_step[3:8] - u1_locked_ref)))
            assert max_u1_diff == 0.0, f"u_1 drifted at phi={phi_late} ({tag}): max_diff={max_u1_diff}"
            assert float(p_late.steps[0].step_duration) == t1_locked_ref
            assert bool(p_late.steps[0].is_stop) == stop1_locked_ref
            if phi_late == 0.72:
                u2_by_dir[tag] = p_late.g_step[11:16].copy()
                u3_by_dir[tag] = p_late.steps[2].xy.copy()

    # Verify u_2..u_4 STILL update freely during phi > 0.65 lock
    assert float(np.max(np.abs(u2_by_dir["left"] - u2_by_dir["right"]))) > 1e-2, (
        f"u_2 failed to update while u_1 was locked: left={u2_by_dir['left']}, right={u2_by_dir['right']}"
    )
    assert float(np.linalg.norm(u3_by_dir["left"] - u3_by_dir["right"])) > 0.10, (
        f"u_3 failed to diverge for left vs right path: left={u3_by_dir['left']}, right={u3_by_dir['right']}"
    )

    # Also test direct entry at phi = 0.75 with explicit active_u1_local, active_t1_dur=0.44, active_stop_1=True
    planner_direct = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    planner_direct.set_path(_make_straight_path(length_m=2.0, v_ref=0.50))
    explicit_u1 = np.array([0.14, 0.25, 0.0], dtype=np.float64)
    explicit_yaw = 0.08
    p_dir = planner_direct.plan_step(
        MODE_LEFT_SWING,
        p_L,
        0.0,
        p_R,
        0.0,
        phi=0.75,
        xi_dcm=xi,
        t_now=0.30,
        step_id=7,
        active_u1_local=explicit_u1,
        active_u1_yaw=explicit_yaw,
        active_t1_dur=0.44,
        active_stop_1=1.0,
    )
    assert p_dir.diagnostics.u1_locked is True
    expected_u1_vec = np.array([0.14, 0.25, 0.0, math.cos(explicit_yaw), math.sin(explicit_yaw)], dtype=np.float64)
    assert float(np.max(np.abs(p_dir.g_step[3:8] - expected_u1_vec))) == 0.0
    assert float(p_dir.steps[0].step_duration) == pytest.approx(0.44, abs=0.0)
    assert p_dir.steps[0].is_stop is True


def test_ds_stop_exit_l3_live_right_foot_anchor_and_first_swing_selection() -> None:
    """``L3``: verify live Right-foot anchoring from ``obs_state[6:11]``, ``exit_ds=True``, and ``first_swing_logit``."""
    # Non-nominal staggered/rotated dual-foot stance (distinct from nominal (0, -0.24, 0))
    p_L = np.array([1.05, 0.22, 0.0], dtype=np.float64)
    psi_L = 0.18
    p_R = np.array([0.95, -0.10, 0.0], dtype=np.float64)
    psi_R = 0.27
    dp_rl_true, dyaw_rl_true = world_to_local_pose_np(p_R, psi_R, p_L, psi_L)
    assert abs(float(dp_rl_true[0])) > 0.05 and abs(float(dp_rl_true[1]) - (-0.24)) > 0.05
    xi_mid = 0.5 * (p_L[:2] + p_R[:2])

    path = _make_straight_path(length_m=3.5, v_ref=0.55)

    # (A) exit_ds=False: emits canonical MODE_DS_STOP anchored at LIVE right-foot pose (NOT nominal (0, -0.24))
    planner_real = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    planner_real.set_path(path)
    plan_hold = planner_real.plan_step(
        MODE_DS_STOP, p_L, psi_L, p_R, psi_R, phi=1.0, xi_dcm=xi_mid, t_now=0.0, exit_ds=False, ds_canonical_u2=True
    )
    _assert_g_step_valid(plan_hold.g_step)
    assert plan_hold.mode == MODE_DS_STOP
    assert plan_hold.diagnostics.fallback_tier == HYBRID_TIER_DS_STOP
    np.testing.assert_allclose(plan_hold.g_step[3:6], dp_rl_true, atol=1e-6)
    assert abs(float(wrap_to_pi_np(math.atan2(float(plan_hold.g_step[7]), float(plan_hold.g_step[6])) - float(dyaw_rl_true)))) < 1e-6
    np.testing.assert_allclose(plan_hold.g_step[11:17], DS_CANONICAL_U2, atol=1e-12)

    # (B) exit_ds=True + choose_initial_swing_mode with controlled first_swing_logit (+4.0 => L, -4.0 => R)
    base_chain = np.array(
        [
            [0.20, 0.24, 0.0, 0.42],
            [0.22, 0.24, 0.0, 0.42],
            [0.22, 0.24, 0.0, 0.42],
            [0.22, 0.24, 0.0, 0.42],
        ],
        dtype=np.float32,
    )
    mode_steps = np.stack([base_chain, base_chain, base_chain], axis=0)

    for fs_logit, expected_mode, expected_st_foot, expected_st_pos, expected_st_yaw in (
        (+4.0, MODE_LEFT_SWING, FOOT_RIGHT, p_R, psi_R),
        (-4.0, MODE_RIGHT_SWING, FOOT_LEFT, p_L, psi_L),
    ):
        stub_s = _StubSampler(mode_steps, pi_logits=(1.0, 0.0, 0.0), first_swing_logit=fs_logit)
        planner_stub = HybridFootstepPlanner(sampler=stub_s, landability=None)  # type: ignore[arg-type]
        planner_stub.set_path(path)

        chosen = planner_stub.choose_initial_swing_mode(p_L, psi_L, p_R, psi_R, xi_dcm=xi_mid, t_now=0.0)
        assert chosen == expected_mode
        # Verify sampler received live Right-foot pose in obs_state[6:11] (SAMPLER_SW_POSE_SLICE)
        obs_seen = stub_s.calls[-1]["obs_state"]
        expected_sw_pose = np.array(
            [dp_rl_true[0], dp_rl_true[1], dp_rl_true[2], math.cos(float(dyaw_rl_true)), math.sin(float(dyaw_rl_true))],
            dtype=np.float32,
        )
        np.testing.assert_allclose(obs_seen[SAMPLER_SW_POSE_SLICE], expected_sw_pose, atol=1e-5)

        plan_exit = planner_stub.plan_step(
            MODE_DS_STOP, p_L, psi_L, p_R, psi_R, phi=1.0, xi_dcm=xi_mid, t_now=0.0, exit_ds=True
        )
        _assert_g_step_valid(plan_exit.g_step)
        assert plan_exit.mode == expected_mode
        assert plan_exit.phi == pytest.approx(0.0, abs=1e-12)
        assert plan_exit.stance_foot.foot == expected_st_foot
        np.testing.assert_allclose(plan_exit.stance_foot.pos, expected_st_pos, atol=1e-9)
        assert abs(float(wrap_to_pi_np(plan_exit.stance_foot.yaw - expected_st_yaw))) < 1e-9

    # (C) Real M3 sampler exit_ds=True produces a valid swing exit plan
    plan_real_exit = planner_real.plan_step(
        MODE_DS_STOP, p_L, psi_L, p_R, psi_R, phi=1.0, xi_dcm=xi_mid, t_now=0.0, exit_ds=True
    )
    _assert_g_step_valid(plan_real_exit.g_step)
    assert plan_real_exit.mode in (MODE_LEFT_SWING, MODE_RIGHT_SWING)
    assert plan_real_exit.diagnostics.fallback_tier == HYBRID_TIER_SAMPLER_QP


def test_xi_contact_hat_graceful_neutral_fallback_and_34d_40d_compat() -> None:
    """``xi_contact_hat=None`` matches neutral zeros bit-for-bit; accepts explicit 6-D; 34-D & 40-D compatible."""
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.07, 0.0], dtype=np.float64)
    path = _make_straight_path(length_m=2.4, v_ref=0.55)

    # 40-D real M3 sampler + M1 landability
    p_none = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    p_none.set_path(path)
    out_none = p_none.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, xi_contact_hat=None)

    p_zero = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    p_zero.set_path(path)
    out_zero = p_zero.plan_step(
        MODE_LEFT_SWING,
        p_L,
        0.0,
        p_R,
        0.0,
        phi=0.0,
        xi_dcm=xi,
        xi_contact_hat=np.zeros(SAMPLER_CONTACT_XI_DIM, dtype=np.float32),
    )
    assert float(np.max(np.abs(out_none.g_step - out_zero.g_step))) == 0.0

    # Explicit non-zero 6-D xi_contact_hat
    xi_explicit = np.array([0.45, -0.35, 0.25, -0.15, 0.20, -0.10], dtype=np.float32)
    p_exp = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    p_exp.set_path(path)
    out_exp = p_exp.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, xi_contact_hat=xi_explicit)
    _assert_g_step_valid(out_exp.g_step)
    assert out_exp.diagnostics.fallback_tier == HYBRID_TIER_SAMPLER_QP

    # Non-finite xi_contact_hat safely falls back to neutral zeros without crashing
    p_nan = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ)
    p_nan.set_path(path)
    out_nan = p_nan.plan_step(
        MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, xi_contact_hat=np.full(6, np.nan, dtype=np.float32)
    )
    assert float(np.max(np.abs(out_nan.g_step - out_none.g_step))) == 0.0

    # 34-D (use_contact_xi=False) NumpyFootstepSampler works with both xi_contact_hat=None and explicit 6-D!
    from supermimic.planner.footstep_sampler_np import NumpyFootstepSampler

    s40 = p_none.sampler
    assert s40 is not None
    sampler_34d = NumpyFootstepSampler(
        obs_mean=s40.obs_mean[:SAMPLER_OBS_STATE_DIM].copy(),
        obs_std=s40.obs_std[:SAMPLER_OBS_STATE_DIM].copy(),
        obs_enc_w=s40.obs_enc_w[:, :SAMPLER_OBS_STATE_DIM].copy(),
        obs_enc_b=s40.obs_enc_b.copy(),
        path_conv_w=s40.path_conv_w.copy(),
        path_conv_b=s40.path_conv_b.copy(),
        path_fc_w=s40.path_fc_w.copy(),
        path_fc_b=s40.path_fc_b.copy(),
        tube_fc1_w=s40.tube_fc1_w.copy(),
        tube_fc1_b=s40.tube_fc1_b.copy(),
        tube_fc2_w=s40.tube_fc2_w.copy(),
        tube_fc2_b=s40.tube_fc2_b.copy(),
        trunk_weights=[w.copy() for w in s40.trunk_weights],
        trunk_biases=[b.copy() for b in s40.trunk_biases],
        use_contact_xi=False,
        num_waypoints=s40.num_waypoints,
        num_obs_slots=s40.num_obs_slots,
        horizon_steps=s40.horizon_steps,
        num_modes=s40.num_modes,
        activation=s40.activation,
        log_std_min=s40.log_std_min,
        log_std_max=s40.log_std_max,
        quantize_duration_eval=s40.quantize_duration_eval,
    )
    assert sampler_34d.use_contact_xi is False
    assert sampler_34d.obs_dim == SAMPLER_OBS_STATE_DIM == 34

    p34 = HybridFootstepPlanner(sampler=sampler_34d, landability=NumpyLandabilityHead.load_npz(LANDABILITY_NPZ))
    p34.set_path(path)
    out34_a = p34.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, xi_contact_hat=None)
    out34_b = p34.plan_step(
        MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, xi_contact_hat=xi_explicit, force_replan=True
    )
    _assert_g_step_valid(out34_a.g_step)
    _assert_g_step_valid(out34_b.g_step)


def test_replan_cadence_12_5hz_and_touchdown_trigger() -> None:
    """Verify ``~12.5 Hz`` (``0.08 s``) replanning cadence without redundant mid-step calls + immediate touchdown replan."""
    planner = HybridFootstepPlanner.from_npz(
        SAMPLER_M3_NPZ,
        LANDABILITY_NPZ,
        cfg=HybridPlannerCfg(replan_period_s=0.08),
    )
    planner.set_path(_make_straight_path(length_m=2.4, v_ref=0.55))

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.06, 0.0], dtype=np.float64)

    # Tick 0 (t=0.00, phi=0.00): initial touchdown -> MUST replan (sampler_calls=1)
    p0 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.00, xi_dcm=xi, t_now=0.00, step_id=1)
    assert p0.diagnostics.replanned is True
    assert p0.diagnostics.fallback_tier == HYBRID_TIER_SAMPLER_QP
    assert planner.get_diagnostics()["sampler_calls"] == 1

    # Ticks 1..3 (t=0.02, 0.04, 0.06; < 0.08 s mid-step, same step_id): MUST NOT re-run sampler!
    for k, (t_k, phi_k) in enumerate(((0.02, 0.05), (0.04, 0.10), (0.06, 0.15)), start=1):
        pk = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=phi_k, xi_dcm=xi, t_now=t_k, step_id=1)
        assert pk.diagnostics.replanned is False, f"Unexpected replan at tick {k} (t={t_k})"
        assert pk.diagnostics.fallback_tier == HYBRID_TIER_CACHED_QP
        assert pk.diagnostics.sampler_ms == 0.0
        assert planner.get_diagnostics()["sampler_calls"] == 1

    # Tick 4 (t=0.08, >= 0.08 s): cadence elapsed -> MUST replan (sampler_calls=2)
    p4 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.20, xi_dcm=xi, t_now=0.08, step_id=1)
    assert p4.diagnostics.replanned is True
    assert p4.diagnostics.fallback_tier == HYBRID_TIER_SAMPLER_QP
    assert planner.get_diagnostics()["sampler_calls"] == 2

    # Tick 5 (t=0.10, only 0.02 s after t=0.08, BUT touchdown phi=0.0 + stance switch to MODE_RIGHT_SWING): MUST replan!
    p_L_land = p4.steps[0].pos.copy()
    psi_L_land = float(p4.steps[0].yaw)
    p5 = planner.plan_step(
        MODE_RIGHT_SWING, p_L_land, psi_L_land, p_R, 0.0, phi=0.00, xi_dcm=p_L_land[:2], t_now=0.10, step_id=2
    )
    assert p5.diagnostics.replanned is True
    assert p5.diagnostics.fallback_tier == HYBRID_TIER_SAMPLER_QP
    assert planner.get_diagnostics()["sampler_calls"] == 3


# ---------------------------------------------------------------------------
# 4. DeployCore & FootstepGoalSource Closed-Loop Integration + Legacy Zero Regression
# ---------------------------------------------------------------------------


def test_deploy_core_footstep_goal_source_hybrid_closed_loop_and_legacy_regression() -> None:
    """Closed-loop ``DeployCore`` + ``FootstepGoalSource`` + ``HybridFootstepPlanner``, ``close()``, & legacy modes."""
    assert DEPLOY_CFG_PATH.is_file(), f"Missing frozen deploy config: {DEPLOY_CFG_PATH}"
    dcfg = DeployConfig.load(DEPLOY_CFG_PATH)
    assert dcfg.footstep_walk is True
    assert tuple(dcfg.joint_names[:12]) == G1_LEG_JOINT_NAMES == HYBRID_LEG_JOINT_NAMES

    q0 = dcfg.default_joint_pos.copy()
    dq0 = np.zeros(29, dtype=np.float64)
    gyro0 = np.zeros(3, dtype=np.float64)
    quat0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def zero_pol(_o: np.ndarray, _g: np.ndarray) -> np.ndarray:
        return np.zeros(29, dtype=np.float64)

    # (A) Opt-in HybridFootstepPlanner via FootstepGoalSource kwargs + DeployCore multi-tick closed loop
    src = FootstepGoalSource(
        dcfg,
        hybrid_sampler_npz=SAMPLER_M3_NPZ,
        hybrid_landability_npz=LANDABILITY_NPZ,
        require_contact_for_switch=False,
    )
    assert isinstance(src.planner, HybridFootstepPlanner)
    src.set_path(_make_straight_path(length_m=2.0, v_ref=0.55))
    src.set_obstacles([DynamicObstacleTube(pos_xy=np.array([1.2, 0.45]), vel_xy=np.zeros(2), radius=0.16, sigma_v=0.0)])

    core = DeployCore(dcfg, zero_pol, src, SafetyCfg(max_tilt_err=0.60, max_vel_frac=10.0))
    for tick in range(55):
        t_sim = tick * dcfg.control_dt
        xi_opt = np.full(6, 0.1, dtype=np.float32) if tick % 10 == 5 else None
        sr = core.step(q0, dq0, gyro0, quat0, advance=True, t_now=t_sim, xi_contact_hat=xi_opt)
        assert sr.abort is None, f"Unexpected abort at tick {tick}: {sr.abort}"
        assert sr.g_step is not None
        _assert_g_step_valid(sr.g_step)

    diag = src.get_planner_diagnostics()
    assert diag is not None
    assert diag["total_calls"] >= 40
    assert diag["tier_counts"][HYBRID_TIER_SAMPLER_QP] > 0
    assert diag["timing_ms"]["sampler"]["count"] > 0
    core.close()

    # (B) Deterministic async_astar=True background thread cleanup via core.close() & context manager
    astar_async = PathFollowingAStarPlanner(async_astar=True)
    assert astar_async._bg_thread is not None and astar_async._bg_thread.is_alive()
    src_async = FootstepGoalSource(dcfg, planner=astar_async, require_contact_for_switch=False)
    src_async.set_path(_make_straight_path(length_m=2.0, v_ref=0.50))
    with DeployCore(dcfg, zero_pol, src_async, SafetyCfg(max_tilt_err=0.60, max_vel_frac=10.0)) as core_async:
        for tick in range(12):
            sr_a = core_async.step(q0, dq0, gyro0, quat0, advance=True, t_now=tick * dcfg.control_dt)
            assert sr_a.abort is None
            assert sr_a.g_step is not None and sr_a.g_step.shape == (17,)
    assert astar_async._bg_thread is None, "DeployCore.__exit__ / close() did not stop async A* thread!"

    hybrid_async = HybridFootstepPlanner.from_npz(SAMPLER_M3_NPZ, LANDABILITY_NPZ, async_astar=True)
    assert hybrid_async._bg_thread is not None and hybrid_async._bg_thread.is_alive()
    src_ha = FootstepGoalSource(dcfg, planner=hybrid_async, require_contact_for_switch=False)
    src_ha.set_path(_make_straight_path(length_m=2.0, v_ref=0.50))
    core_ha = DeployCore(dcfg, zero_pol, src_ha, SafetyCfg(max_tilt_err=0.60, max_vel_frac=10.0))
    sr_ha = core_ha.step(q0, dq0, gyro0, quat0, advance=True, t_now=0.0)
    assert sr_ha.abort is None and sr_ha.g_step is not None
    core_ha.close()
    assert hybrid_async._bg_thread is None, "core.close() did not stop hybrid async A* thread!"

    # (C) Zero regression of legacy HierarchicalFootstepPlanner, scripted queue, and external g_step modes
    src_hier = FootstepGoalSource(dcfg, require_contact_for_switch=False)
    src_hier.set_manipulation_goal(np.array([1.2, 0.0]), 0.0, approach_pos_xy=np.array([0.0, 0.0]))
    assert isinstance(src_hier.planner, HierarchicalFootstepPlanner)
    core_hier = DeployCore(dcfg, zero_pol, src_hier, SafetyCfg(max_tilt_err=0.60, max_vel_frac=10.0))
    for tick in range(10):
        sr_h = core_hier.step(q0, dq0, gyro0, quat0, advance=True, t_now=tick * dcfg.control_dt)
        assert sr_h.abort is None and sr_h.g_step is not None
        _assert_g_step_valid(sr_h.g_step)
    core_hier.close()

    src_q = FootstepGoalSource(dcfg, require_contact_for_switch=False)
    src_q.set_footstep_queue(
        [
            FootstepTarget(FOOT_RIGHT, np.array([0.20, -0.12, 0.0]), 0.0, step_duration=0.30, ds_duration=0.02),
            FootstepTarget(FOOT_LEFT, np.array([0.20, 0.12, 0.0]), 0.0, step_duration=0.30, ds_duration=0.02, is_stop=True),
        ]
    )
    core_q = DeployCore(dcfg, zero_pol, src_q, SafetyCfg(max_tilt_err=0.60, max_vel_frac=10.0))
    q_done = False
    for tick in range(60):
        sr_q = core_q.step(q0, dq0, gyro0, quat0, advance=True, t_now=tick * dcfg.control_dt)
        assert sr_q.abort is None
        if sr_q.done:
            q_done = True
            np.testing.assert_allclose(sr_q.g_step[:3], [0.0, 0.0, 1.0])
            break
    core_q.close()
    assert q_done, "Legacy scripted queue did not converge to DS-stop"

    # External g_step passthrough
    src_ext = FootstepGoalSource(dcfg)
    core_ext = DeployCore(dcfg, zero_pol, src_ext, SafetyCfg(max_tilt_err=0.60, max_vel_frac=10.0))
    g_ext = encode_g_step_local_np(MODE_LEFT_SWING, np.array([0.20, 0.24, 0.0]), 0.0, phi=0.2, T_1=0.42)
    sr_ext = core_ext.step(q0, dq0, gyro0, quat0, advance=True, g_step=g_ext)
    assert sr_ext.abort is None and sr_ext.g_step is not None
    np.testing.assert_allclose(sr_ext.g_step[3:6], [0.20, 0.24, 0.0], atol=1e-5)
    core_ext.close()


# ---------------------------------------------------------------------------
# 5. Subprocess Zero-Dependency Isolation
# ---------------------------------------------------------------------------


def test_subprocess_zero_dep_isolation_planner_deploy_and_sim2sim() -> None:
    """Verify zero ``torch``/``mjlab``/``mujoco`` in planner & deploy, and zero ``torch``/``mjlab`` in ``sim2sim.py``."""
    # (A) supermimic.planner.hybrid_planner + supermimic.planner + supermimic.deploy.core
    code_core = f"""
import sys
import numpy as np
import supermimic.planner.hybrid_planner as hp
import supermimic.planner as pl
import supermimic.deploy.core as dc

planner = hp.HybridFootstepPlanner.from_npz({str(SAMPLER_M3_NPZ)!r}, {str(LANDABILITY_NPZ)!r})
xy = np.stack([np.linspace(0.0, 2.0, 15), np.zeros(15)], axis=-1)
planner.set_path(pl.SE2Path(xy=xy, psi=np.zeros(15), v_ref=np.full(15, 0.5)))
plan = planner.plan_step(pl.MODE_LEFT_SWING, [0.0, 0.12, 0.0], 0.0, [0.0, -0.12, 0.0], 0.0, phi=0.0, xi_dcm=[0.06, 0.0])
assert plan.g_step.shape == (17,)
assert plan.diagnostics.fallback_tier == hp.HYBRID_TIER_SAMPLER_QP

cfg = dc.DeployConfig.load({str(DEPLOY_CFG_PATH)!r})
src = dc.FootstepGoalSource(cfg, planner=planner, require_contact_for_switch=False)
core = dc.DeployCore(cfg, lambda o, g: np.zeros(29), src, dc.SafetyCfg(max_tilt_err=1.0, max_vel_frac=10.0))
sr = core.step(cfg.default_joint_pos, np.zeros(29), np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
assert sr.g_step is not None and sr.g_step.shape == (17,)
core.close()

leaked = [m for m in ("torch", "mjlab", "mujoco") if m in sys.modules]
assert not leaked, f"Forbidden imports leaked into planner/deploy: {{leaked}}"
"""
    _run_isolated_python(code_core, timeout=60.0)

    # (B) scripts/deploy/sim2sim.py direct import: zero torch / mjlab
    code_sim2sim = f"""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, {str(SIM2SIM_PATH.parent)!r})
import sim2sim
assert "path_straight" in sim2sim.FOOTSTEP_PATH_PROFILES
assert "path_obs_static" in sim2sim.FOOTSTEP_PATH_PROFILES
leaked = [m for m in ("torch", "mjlab") if m in sys.modules]
assert not leaked, f"Forbidden imports leaked into sim2sim.py: {{leaked}}"
"""
    _run_isolated_python(code_sim2sim, timeout=60.0)

    # (C) scripts/deploy/sim2sim.py --cmd footstep --help CLI check
    proc_help = subprocess.run(
        [sys.executable, str(SIM2SIM_PATH), "--cmd", "footstep", "--help"],
        cwd=str(REPO_ROOT),
        env=_clean_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=60.0,
    )
    assert proc_help.returncode == 0, f"STDOUT:\n{proc_help.stdout}\nSTDERR:\n{proc_help.stderr}"
    for flag in (
        "--footstep-planner",
        "--footstep-path-suite",
        "--footstep-sampler-npz",
        "--footstep-landability-npz",
        "--footstep-ab-compare",
        "--footstep-out-json",
    ):
        assert flag in proc_help.stdout, f"Missing CLI flag {flag} in sim2sim.py --help"


# ---------------------------------------------------------------------------
# 6. Strict Single-Thread CPU Latency Gate (Real Frozen Artifacts)
# ---------------------------------------------------------------------------


def test_strict_single_thread_cpu_latency_gate_real_frozen_artifacts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fresh single-thread subprocess loading real frozen M3 + M1 ``.npz`` artifacts."""
    assert SAMPLER_M3_NPZ.is_file(), f"Missing frozen M3 sampler: {SAMPLER_M3_NPZ}"
    assert LANDABILITY_NPZ.is_file(), f"Missing frozen M1 landability: {LANDABILITY_NPZ}"

    code = f"""
import json, sys, time
import numpy as np
from supermimic.planner.dcm_dcbf_qp import DCMFootstepQP
from supermimic.planner.footstep_sampler_np import (
    NumpyFootstepSampler,
    benchmark_footstep_sampler_np,
)
from supermimic.planner.hybrid_planner import HybridFootstepPlanner, HybridPlannerCfg
from supermimic.planner.landability_np import NumpyLandabilityHead
from supermimic.planner.path_utils import SE2Path
from supermimic.planner.types import (
    FOOT_LEFT,
    FOOT_RIGHT,
    MODE_LEFT_SWING,
    DynamicObstacleTube,
    FootstepTarget,
)

assert "torch" not in sys.modules and "mjlab" not in sys.modules and "mujoco" not in sys.modules

sampler_np = NumpyFootstepSampler.load_npz({str(SAMPLER_M3_NPZ)!r})
land_np = NumpyLandabilityHead.load_npz({str(LANDABILITY_NPZ)!r})

# 1. Sampler (B=1) + LandabilityHead (B=3)
joint = benchmark_footstep_sampler_np(
    sampler_np,
    batch_size=1,
    warmup=60,
    iters=300,
    seed=0,
    quantize_duration=True,
    num_valid_obstacles=3,
    landability_head=land_np,
)

# 2. DCMFootstepQP (4-step: obstacle-free AND with active tall DynamicObstacleTube DCBF constraints)
qp = DCMFootstepQP(cbf_gamma=0.80)
p_st = np.array([0.0, -0.12, 0.0], dtype=np.float64)
xi_0 = np.array([0.16, 0.06], dtype=np.float64)
refs = [
    FootstepTarget(FOOT_LEFT, np.array([0.22, 0.12, 0.0]), 0.0, 0.42),
    FootstepTarget(FOOT_RIGHT, np.array([0.46, -0.12, 0.0]), 0.0, 0.42),
    FootstepTarget(FOOT_LEFT, np.array([0.70, 0.12, 0.0]), 0.0, 0.42),
    FootstepTarget(FOOT_RIGHT, np.array([0.70, -0.12, 0.0]), 0.0, 0.42, is_stop=True),
]
obs = [
    DynamicObstacleTube(
        pos_xy=np.array([1.15, 0.55]),
        vel_xy=np.array([0.0, -0.05]),
        radius=0.16,
        sigma_v=0.01,
        height=1.70,
    )
]
for _ in range(40):
    assert qp.solve(FOOT_RIGHT, p_st, 0.0, xi_0, refs, obstacles=[], t_now=0.0).feasible
    assert qp.solve(FOOT_RIGHT, p_st, 0.0, xi_0, refs, obstacles=obs, t_now=0.0).feasible

qp_no_obs_ms = []
for _ in range(250):
    t0 = time.perf_counter()
    res_q0 = qp.solve(FOOT_RIGHT, p_st, 0.0, xi_0, refs, obstacles=[], t_now=0.0)
    qp_no_obs_ms.append((time.perf_counter() - t0) * 1e3)
    assert res_q0.feasible

qp_ms = []
for _ in range(250):
    t0 = time.perf_counter()
    res_q = qp.solve(FOOT_RIGHT, p_st, 0.0, xi_0, refs, obstacles=obs, t_now=0.0)
    qp_ms.append((time.perf_counter() - t0) * 1e3)
    assert res_q.feasible

# 3. Full HybridFootstepPlanner.plan_step (both full-replan and 50 Hz 0.08 s cadence)
planner = HybridFootstepPlanner(
    sampler=sampler_np,
    landability=land_np,
    cfg=HybridPlannerCfg(replan_period_s=0.08),
)
xy = np.stack([np.linspace(0.0, 2.4, 25), np.zeros(25)], axis=-1)
v_arr = np.full(25, 0.55)
v_arr[-1] = 0.0
planner.set_path(SE2Path(xy=xy, psi=np.zeros(25), v_ref=v_arr))
planner.set_obstacles([DynamicObstacleTube(pos_xy=np.array([1.2, 0.50]), vel_xy=np.zeros(2), radius=0.16, sigma_v=0.0)])

p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
xi_p = np.array([0.07, 0.0], dtype=np.float64)
for _ in range(30):
    planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_p, t_now=0.0, force_replan=True)

full_replan_ms = []
for _ in range(150):
    t0 = time.perf_counter()
    pl_out = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_p, t_now=0.0, force_replan=True)
    full_replan_ms.append((time.perf_counter() - t0) * 1e3)
    assert pl_out.diagnostics.fallback_tier == "sampler_qp"

planner.reset(keep_path=True)
cadence_ms = []
for i in range(200):
    t_sim = i * 0.02
    phi_i = min(0.60, (i % 20) * 0.03)
    t0 = time.perf_counter()
    planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=phi_i, xi_dcm=xi_p, t_now=t_sim, step_id=1 + i // 20)
    cadence_ms.append((time.perf_counter() - t0) * 1e3)

def _stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {{"median": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "mean": float(np.mean(a))}}

print(json.dumps({{
    "sampler_predict_median_ms": float(joint["predict_median_ms"]),
    "sampler_predict_p99_ms": float(joint["predict_p99_ms"]),
    "landability_b3_median_ms": float(joint["landability_b3_median_ms"]),
    "landability_b3_p99_ms": float(joint["landability_b3_p99_ms"]),
    "combined_median_ms": float(joint["combined_median_ms"]),
    "combined_p99_ms": float(joint["combined_p99_ms"]),
    "qp_no_obs_ms": _stats(qp_no_obs_ms),
    "qp_ms": _stats(qp_ms),
    "full_replan_ms": _stats(full_replan_ms),
    "cadence_50hz_ms": _stats(cadence_ms),
}}))
"""
    proc = _run_isolated_python(code, timeout=90.0, single_thread=True)
    stats = json.loads(proc.stdout.strip().splitlines()[-1])

    comb_med = float(stats["combined_median_ms"])
    comb_p99 = float(stats["combined_p99_ms"])
    qp0_med = float(stats["qp_no_obs_ms"]["median"])
    qp0_p99 = float(stats["qp_no_obs_ms"]["p99"])
    qp_med = float(stats["qp_ms"]["median"])
    qp_p99 = float(stats["qp_ms"]["p99"])
    full_med = float(stats["full_replan_ms"]["median"])
    full_p99 = float(stats["full_replan_ms"]["p99"])
    cad_med = float(stats["cadence_50hz_ms"]["median"])
    cad_p99 = float(stats["cadence_50hz_ms"]["p99"])

    with capsys.disabled():
        stretch_tag = "PASS" if comb_med < 0.85 else "ABOVE_STRETCH"
        print(
            f"\n[M4-A single-thread CPU latency (real frozen M3+M1 .npz)]\n"
            f"  Sampler(B=1)={stats['sampler_predict_median_ms']:.4f}/{stats['sampler_predict_p99_ms']:.4f} ms | "
            f"Landability(B=3)={stats['landability_b3_median_ms']:.4f}/{stats['landability_b3_p99_ms']:.4f} ms | "
            f"Combined={comb_med:.4f}/{comb_p99:.4f} ms (hard < 1.50 ms, stretch < 0.85 ms [{stretch_tag}])\n"
            f"  DCMFootstepQP: no_obs={qp0_med:.4f}/{qp0_p99:.4f} ms | "
            f"active_dcbf={qp_med:.4f}/{qp_p99:.4f} ms (hard median < 1.00 ms)\n"
            f"  HybridFootstepPlanner.plan_step: full_replan={full_med:.4f}/{full_p99:.4f} ms | "
            f"50Hz_cadence={cad_med:.4f}/{cad_p99:.4f} ms (budget 20.0 ms)"
        )

    assert comb_med < 1.5, f"Sampler+Landability median {comb_med:.4f} ms >= 1.5 ms hard gate!"
    assert qp0_med < 1.0, f"DCMFootstepQP (no_obs) median {qp0_med:.4f} ms >= 1.0 ms hard gate!"
    assert qp_med < 1.0, f"DCMFootstepQP (active_dcbf) median {qp_med:.4f} ms >= 1.0 ms hard gate!"
    assert full_med < 5.0, f"Full HybridFootstepPlanner replan median {full_med:.4f} ms >= 5.0 ms!"
    assert cad_med < 3.0, f"50 Hz cadence HybridFootstepPlanner median {cad_med:.4f} ms >= 3.0 ms!"


# ---------------------------------------------------------------------------
# 7. 1 kHz sim2sim.py Path-Following End-to-End Smoke Test
# ---------------------------------------------------------------------------


def test_sim2sim_1khz_path_following_smoke_hybrid_and_astar(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Run real 1 kHz MuJoCo ``sim2sim.py --cmd footstep`` on ``path_straight`` in BOTH ``hybrid`` and ``astar`` modes."""
    if not DEPLOY_ONNX_PATH.is_file():
        pytest.skip(f"Frozen footstep_walk_v3_60k policy missing: {DEPLOY_ONNX_PATH}")

    env = _clean_subprocess_env(single_thread=True)
    env["MUJOCO_GL"] = "egl"

    reports: dict[str, dict[str, Any]] = {}
    for planner_mode in ("hybrid", "astar"):
        out_json = tmp_path / f"smoke_{planner_mode}.json"
        cmd = [
            sys.executable,
            str(SIM2SIM_PATH),
            "--cmd",
            "footstep",
            "--ckpt",
            "footstep_walk_v3_60k",
            "--footstep-planner",
            planner_mode,
            "--footstep-profiles",
            "path_straight",
            "--footstep-path-duration",
            "8.0",
            "--footstep-trials",
            "1",
            "--workers",
            "1",
            "--footstep-seed",
            "0",
            "--footstep-sampler-npz",
            str(SAMPLER_M3_NPZ),
            "--footstep-landability-npz",
            str(LANDABILITY_NPZ),
            "--footstep-out-json",
            str(out_json),
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=180.0,
        )
        assert proc.returncode == 0, (
            f"sim2sim ({planner_mode}) failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert out_json.is_file(), f"Expected JSON report missing: {out_json}"
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        reports[planner_mode] = rep

        # Validate top-level & per-trial JSON schema
        assert rep["footstep_walk"] is True
        assert rep["planner"] == planner_mode
        assert rep["profiles"] == ["path_straight"]
        assert rep["survived_all"] is True
        assert len(rep["rows"]) == 1 and len(rep["trial_rows"]) == 1
        assert "thread_env" in rep and rep["thread_env"].get("OMP_NUM_THREADS") == "1"

        tr = rep["trial_rows"][0]
        assert tr["profile"] == "path_straight"
        assert tr["fell"] is False and tr["fall"] is False
        assert int(tr["crossover_count"]) == 0
        assert float(tr["path_progress_frac"]) > 0.5
        assert tr["path_completed"] is True
        assert "planner_timing_ms" in tr and "tier_counts" in tr

        if planner_mode == "hybrid":
            assert int(tr["tier_counts"].get("sampler_qp", 0)) > 0, f"Hybrid never used sampler_qp: {tr['tier_counts']}"
            assert tr["mean_p_feasible"] is not None and 0.0 <= float(tr["mean_p_feasible"]) <= 1.0
        else:
            assert int(tr["tier_counts"].get("sampler_qp", 0)) == 0
            assert int(tr["tier_counts"].get("astar_qp", 0)) > 0

    with capsys.disabled():
        for mode_name in ("hybrid", "astar"):
            tr = reports[mode_name]["trial_rows"][0]
            t_step = (tr.get("planner_timing_ms") or {}).get("planner_step_ms") or {}
            print(
                f"\n[M4-A 1 kHz sim2sim path_straight ({mode_name})] "
                f"fell={tr['fell']} completed={tr['path_completed']} prog={tr['path_progress_frac']:.2f} "
                f"lat_mean={tr['path_lat_err_mean_m']:.4f}m td_xy={tr['td_xy_err_mean_m']:.4f}m "
                f"tilt_max={tr['tilt_max_deg']:.2f}deg xover={tr['crossover_count']} "
                f"tiers={tr['tier_counts']} step_med={t_step.get('med', 0.0):.3f}ms"
            )


def test_sim2sim_1khz_ab_compare_path_obs_static_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify ``--footstep-ab-compare`` 1 kHz MuJoCo obstacle-bypass E2E smoke on ``path_obs_static``."""
    if not DEPLOY_ONNX_PATH.is_file():
        pytest.skip(f"Frozen footstep_walk_v3_60k policy missing: {DEPLOY_ONNX_PATH}")

    env = _clean_subprocess_env(single_thread=True)
    env["MUJOCO_GL"] = "egl"
    out_json = tmp_path / "ab_obs_static.json"

    cmd = [
        sys.executable,
        str(SIM2SIM_PATH),
        "--cmd",
        "footstep",
        "--ckpt",
        "footstep_walk_v3_60k",
        "--footstep-ab-compare",
        "--footstep-profiles",
        "path_obs_static",
        "--footstep-trials",
        "1",
        "--workers",
        "1",
        "--footstep-seed",
        "0",
        "--footstep-sampler-npz",
        str(SAMPLER_M3_NPZ),
        "--footstep-landability-npz",
        str(LANDABILITY_NPZ),
        "--footstep-out-json",
        str(out_json),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=180.0,
    )
    assert proc.returncode == 0, (
        f"sim2sim --footstep-ab-compare failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert out_json.is_file()
    ab = json.loads(out_json.read_text(encoding="utf-8"))
    assert ab["ab_compare"] is True
    assert ab["profiles"] == ["path_obs_static"]
    assert "astar" in ab and "hybrid" in ab and "delta" in ab
    assert "overall" in ab["delta"] and "by_profile" in ab["delta"]
    assert "path_obs_static" in ab["delta"]["by_profile"]

    for mode_name in ("hybrid", "astar"):
        sub = ab[mode_name]
        assert sub["survived_all"] is True
        tr = sub["trial_rows"][0]
        assert tr["fell"] is False and tr["fall"] is False
        assert int(tr["crossover_count"]) == 0
        assert float(tr["min_obs_foot_clearance_m"]) > 0.0
        assert tr["path_completed"] is True, f"{mode_name} did not complete path_obs_static: {tr}"

    h_tr = ab["hybrid"]["trial_rows"][0]
    a_tr = ab["astar"]["trial_rows"][0]
    assert h_tr["obs_collision"] is False, f"hybrid collided on path_obs_static: {h_tr}"
    assert float(h_tr["min_obs_clearance_m"]) > 0.0
    assert int(h_tr["tier_counts"].get("sampler_qp", 0)) > 0
    assert int(a_tr["tier_counts"].get("sampler_qp", 0)) == 0
    assert int(a_tr["tier_counts"].get("astar_qp", 0)) > 0

    with capsys.disabled():
        print(
            f"\n[M4-A 1 kHz sim2sim path_obs_static A/B]\n"
            f"  hybrid: fell={h_tr['fell']} comp={h_tr['path_completed']} prog={h_tr['path_progress_frac']:.2f} "
            f"clr={h_tr['min_obs_clearance_m']:.4f}m obs_col={h_tr['obs_collision']} "
            f"xover={h_tr['crossover_count']} tiers={h_tr['tier_counts']}\n"
            f"  astar:  fell={a_tr['fell']} comp={a_tr['path_completed']} prog={a_tr['path_progress_frac']:.2f} "
            f"clr={a_tr['min_obs_clearance_m']:.4f}m obs_col={a_tr['obs_collision']} "
            f"xover={a_tr['crossover_count']} tiers={a_tr['tier_counts']}"
        )
