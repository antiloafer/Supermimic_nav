"""Pure-NumPy M4-A Hybrid Footstep Planner & Path-Following A* Baseline.

Zero ``torch``, ``mjlab``, or ``mujoco`` dependencies for Unitree G1 PC2 Orin NX
onboard deployment and 1 kHz ``sim2sim.py`` closed-loop path-following benchmarks
(``docs/FOOTSTEP_PLANNER_TRAINING_DESIGN.md`` §5.1(b), §5.2, §5.4 M4, §5.6 ``L3``).

Full 5-stage hybrid planning and safety fallback chain (``~12.5 Hz`` / ``0.08 s`` + touchdown):
  1. **Stage 1 — Multimodal Sampler** (:class:`NumpyFootstepSampler`, ``M_mode = 3, K = 4``):
     Resamples ``N = 10`` local SE(2) waypoints (``2.25 m`` lookahead) and ``M = 6`` nearest
     :class:`DynamicObstacleTube` slots in live gravity-leveled ``F_stance``, packs ``34-D``
     ``obs_state`` + optional ``6-D`` ``xi_hat[0:6]`` (graceful neutral zero prior when absent;
     supports both ``34-D`` and ``40-D`` checkpoints), enforces strict zero-drift hard lock on
     ``(u_1, T_1, stop_1)`` for ``phi > 0.65``, and handles ``MODE_DS_STOP`` live right-foot
     anchoring (``obs_state[6:11]``) + ``first_swing_logit`` exit (``L3``).
  2. **Stage 2 — Projection, Dual-Envelope Clearance & LandabilityHead Mode Ranking**:
     Verifies bidirectional ``0.15 m`` anti-crossover + ``1.35`` ellipsoid bounds, evaluates
     dual-envelope moving-obstacle clearance across ``u_1..u_4``, runs batched ``B = 3``
     :class:`NumpyLandabilityHead` inference (if loaded), and ranks modes ``1 -> 2 -> 3``.
  3. **Stage 3 — Sequential DCM-DCBF Convex QP** (:class:`DCMFootstepQP`):
     Tries ranked modes sequentially (with bounded finite-sole ankle-CoP retry and dual-envelope
     clearance verification). First feasible mode wins (``tier = "sampler_qp"``).
  4. **Stage 4 — Anytime Spatiotemporal A* Fallback** (:class:`SpatiotemporalFootstepAStar`):
     If all 3 modes fail QP (or ``use_sampler=False`` for fair A* path-following baseline),
     extracts lookahead / bilateral bypass goal pairs from ``SE2Path`` via
     ``path_label_adapter`` and runs ``0.85 ms`` A* -> ``DCMFootstepQP`` (``tier = "astar_qp"``).
  5. **Stage 5 — Emergency 2-Step Capture-Stop Fallback**:
     Falls back to :func:`compute_capture_stop_fallback` (``tier = "capture_stop"``) so every
     control tick emits a finite, kinematically valid canonical ``17-D g_step``.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self

import numpy as np

from supermimic.planner.dcm_dcbf_qp import (
    DCMFootstepQP,
    DCMQPResult,
    compute_capture_stop_fallback,
)
from supermimic.planner.footstep_sampler_np import (
    SAMPLER_CONTACT_XI_DIM,
    SAMPLER_HORIZON_STEPS,
    SAMPLER_NUM_MODES,
    SAMPLER_OBS_STATE_DIM,
    DecodedSamplerOutput,
    NumpyFootstepSampler,
    extract_landability_obs_core_np,
    project_steps_kinematics_np,
)
from supermimic.planner.landability_np import (
    LANDABILITY_INPUT_DIM,
    LANDABILITY_LEG_JOINT_DIM,
    LANDABILITY_OBS_CORE_DIM,
    NumpyLandabilityHead,
    check_step_kinematics_batch_np,
)
from supermimic.planner.path_label_adapter import (
    HOMOTOPY_LEFT,
    HOMOTOPY_RIGHT,
    LookaheadGoalPair,
    choose_ds_first_swing_is_left_np,
    detect_blocking_obstacles_np,
    expand_pose_to_foot_pair_np,
    extract_lookahead_goal_pair_np,
    generate_bypass_goal_pairs_np,
)
from supermimic.planner.path_utils import (
    DEFAULT_OBS_NUM_SLOTS,
    DEFAULT_PATH_LOOKAHEAD_M,
    DEFAULT_PATH_NUM_WAYPOINTS,
    SE2Path,
    compute_arc_length_np,
    encode_obstacles_local_np,
    project_cursor_onto_path_np,
    resample_path_local_np,
)
from supermimic.planner.spatiotemporal_astar import (
    SpatiotemporalFootstepAStar,
    check_dual_envelope_collision,
    check_step_kinematics,
)
from supermimic.planner.terminal_stance import (
    AnchorState,
    HybridGoalAnchor,
    ManipulationTerminalStance,
    compute_manipulation_terminal_stance,
    dual_foot_zmp_margin,
)
from supermimic.planner.types import (
    FOOT_LEFT,
    FOOT_RIGHT,
    G1_COM_HEIGHT,
    G1_DS_MAX_STAGGER_X,
    G1_FREEZE_PHI_LOCK,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_OMEGA_0,
    G1_RETARGET_PERT_CAP,
    G1_RETARGET_PHI_MAX,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    G1_UPPER_BODY_RADIUS,
    G1_V_SWING_MAX,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    DynamicObstacleTube,
    FootstepPlan,
    FootstepTarget,
    MidSwingTargetLock,
    clamp_u1_local_np,
    encode_g_step_local_np,
    encode_g_step_np,
    local_to_world_pose_np,
    parse_mode,
    rot2d_np,
    world_to_local_pose_np,
    wrap_to_pi_np,
)

# ---------------------------------------------------------------------------
# Locked Public Constants
# ---------------------------------------------------------------------------

HYBRID_TIER_SAMPLER_QP: str = "sampler_qp"
HYBRID_TIER_ASTAR_QP: str = "astar_qp"
HYBRID_TIER_CAPTURE_STOP: str = "capture_stop"
HYBRID_TIER_DS_STOP: str = "ds_stop"
HYBRID_TIER_CLOSING_SNAP: str = "closing_snap"
HYBRID_TIER_CACHED_QP: str = "cached_qp"

HYBRID_FALLBACK_TIERS: tuple[str, ...] = (
    HYBRID_TIER_SAMPLER_QP,
    HYBRID_TIER_ASTAR_QP,
    HYBRID_TIER_CAPTURE_STOP,
    HYBRID_TIER_DS_STOP,
    HYBRID_TIER_CLOSING_SNAP,
    HYBRID_TIER_CACHED_QP,
)

# Exact 12-leg joint order matching step_outcome_buffer.G1_LEG_JOINT_NAMES & deploy_config.json[:12].
HYBRID_LEG_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

# Nominal standing 12-DoF leg joint angles (rad) used only when standalone callers omit q_legs.
_DEFAULT_STAND_Q_LEGS_F32: np.ndarray = np.array(
    [
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    ],
    dtype=np.float32,
)
_ZERO_LEGS_F32: np.ndarray = np.zeros(LANDABILITY_LEG_JOINT_DIM, dtype=np.float32)
_ZERO_XI_F32: np.ndarray = np.zeros(SAMPLER_CONTACT_XI_DIM, dtype=np.float32)
_UPRIGHT_PROJ_GRAV_F32: np.ndarray = np.array([0.0, 0.0, -1.0], dtype=np.float32)
_ZERO_VEC3_F32: np.ndarray = np.zeros(3, dtype=np.float32)

_SOLE_COP_HALF_LEN: float = 0.075
_SOLE_COP_HALF_WID: float = 0.035


# ---------------------------------------------------------------------------
# Configuration & Per-Step Diagnostics Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class HybridPlannerCfg:
    """Configuration for :class:`HybridFootstepPlanner` and :class:`PathFollowingAStarPlanner`."""

    # Execution mode & replanning cadence
    use_sampler: bool = True
    replan_period_s: float = 0.08  # ~12.5 Hz Stage-1 replanning cadence (Decision D4)

    # Local path resampling & dynamic obstacle tube encoding (Decision B1)
    num_waypoints: int = DEFAULT_PATH_NUM_WAYPOINTS  # N = 10
    lookahead_m: float = DEFAULT_PATH_LOOKAHEAD_M  # 2.25 m
    num_obs_slots: int = DEFAULT_OBS_NUM_SLOTS  # M = 6
    obs_max_range_m: float | None = None
    cursor_search_ahead_m: float = 1.80

    # Stage 4 A* fallback / path-following A* baseline settings
    astar_lookahead_m: float = 1.10
    astar_time_budget_ms: float = 0.85
    astar_max_expansions: int = 250
    astar_horizon_steps: int = 4
    async_astar: bool = False

    # Stage 2 LandabilityHead & mode ranking weights
    landability_p_thresh: float = 0.50
    landability_max_tilt_rad: float = math.radians(18.0)
    landability_max_p_fall: float = 0.20
    rank_w_p_feasible: float = 2.0
    rank_w_pi_prob: float = 0.65
    rank_w_obs_clear: float = 1.25
    rank_w_path_err: float = 0.80
    rank_w_margin_penalty: float = 1.0

    # Safety, kinematics & DCM-DCBF QP parameters (Decision B4)
    omega_0: float = G1_OMEGA_0
    cbf_gamma: float = 0.80
    obs_safety_margin_m: float = 0.06  # lateral pelvis-sway & tracking buffer around upper-body envelope
    v_swing_max: float = G1_V_SWING_MAX
    max_retarget_pert: float = G1_RETARGET_PERT_CAP
    phi_retarget_max: float = G1_RETARGET_PHI_MAX
    phi_freeze_hard: float = G1_FREEZE_PHI_LOCK

    # Terminal convergence & closing-snap tolerances
    pos_stop_tol: float = 0.08
    yaw_stop_tol: float = math.radians(8.0)
    vel_stop_tol: float = 0.22
    dcm_stop_tol: float = 0.08
    closing_snap_dist_m: float = 0.42

    # Sampler decode & DS dwell parameters
    quantize_duration: bool = True
    stop_threshold: float = 0.5
    ds_dwell_default_s: float = 0.05
    ds_dwell_stop_s: float = 0.40
    lock_waist: bool = False


@dataclass
class HybridPlanDiagnostics:
    """Structured per-step diagnostics from :class:`HybridFootstepPlanner`."""

    fallback_tier: str
    selected_mode: int | None
    p_feasible: float | None
    mode_p_feasible: tuple[float, float, float]
    mode_obs_clear: tuple[bool, bool, bool]
    mode_ranking: tuple[int, ...] = ()
    mode_min_clearance_m: tuple[float, float, float] = (10.0, 10.0, 10.0)
    sampler_ms: float = 0.0
    landability_ms: float = 0.0
    qp_ms: float = 0.0
    astar_ms: float = 0.0
    total_ms: float = 0.0
    path_s: float = 0.0
    path_progress: float = 0.0
    path_lat_err: float = 0.0
    path_yaw_err: float = 0.0
    replanned: bool = False
    u1_locked: bool = False
    qp_feasible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "fallback_tier": self.fallback_tier,
            "selected_mode": self.selected_mode,
            "p_feasible": self.p_feasible,
            "mode_p_feasible": list(self.mode_p_feasible),
            "mode_obs_clear": list(self.mode_obs_clear),
            "mode_ranking": list(self.mode_ranking),
            "mode_min_clearance_m": list(self.mode_min_clearance_m),
            "sampler_ms": float(self.sampler_ms),
            "landability_ms": float(self.landability_ms),
            "qp_ms": float(self.qp_ms),
            "astar_ms": float(self.astar_ms),
            "total_ms": float(self.total_ms),
            "path_s": float(self.path_s),
            "path_progress": float(self.path_progress),
            "path_lat_err": float(self.path_lat_err),
            "path_yaw_err": float(self.path_yaw_err),
            "replanned": bool(self.replanned),
            "u1_locked": bool(self.u1_locked),
            "qp_feasible": bool(self.qp_feasible),
        }


# ---------------------------------------------------------------------------
# Pure-NumPy Geometry, LIPM-DCM & Landability Helpers
# ---------------------------------------------------------------------------


def _as_pos3(p: Sequence[float] | np.ndarray, default_z: float = 0.0) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64).reshape(-1)
    if arr.size == 2:
        return np.array([float(arr[0]), float(arr[1]), float(default_z)], dtype=np.float64)
    if arr.size >= 3:
        return np.array([float(arr[0]), float(arr[1]), float(arr[2])], dtype=np.float64)
    raise ValueError(f"Expected 2D or 3D position, got shape {arr.shape}.")


def _coerce_se2_path(path: SE2Path | np.ndarray) -> SE2Path:
    """Convert an :class:`SE2Path` or raw knot array into a validated :class:`SE2Path`."""
    if isinstance(path, SE2Path):
        return path
    arr = np.asarray(path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected SE2Path or 2D array (K, 2..5), got shape {arr.shape}.")
    if arr.shape[1] in (4, 5):
        return SE2Path.from_array(arr)
    if arr.shape[1] == 3:
        v_ref = np.full((arr.shape[0],), 0.50, dtype=np.float64)
        v_ref[-1] = 0.0
        return SE2Path(xy=arr[:, 0:2], psi=arr[:, 2], v_ref=v_ref)
    if arr.shape[1] == 2:
        k = arr.shape[0]
        psi = np.zeros((k,), dtype=np.float64)
        if k >= 2:
            diffs = np.diff(arr, axis=0)
            seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
            for i in range(k - 1):
                if seg_len[i] > 1e-6:
                    psi[i] = math.atan2(float(diffs[i, 1]), float(diffs[i, 0]))
                elif i > 0:
                    psi[i] = psi[i - 1]
            psi[-1] = psi[-2]
        v_ref = np.full((k,), 0.50, dtype=np.float64)
        v_ref[-1] = 0.0
        return SE2Path(xy=arr, psi=psi, v_ref=v_ref)
    raise ValueError(f"Unsupported path array column count {arr.shape[1]}; expected 2..5.")


def _eval_se2_path_at_s(path: SE2Path, s_q: float) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Evaluate ``(xy, psi, v_ref, unit_tangent)`` along ``path`` at progress ``s_q``."""
    assert path.s is not None
    s = path.s
    k = len(path)
    sc = float(np.clip(s_q, float(s[0]), float(s[-1])))
    if k == 1:
        p = float(path.psi[0])
        return (
            path.xy[0].copy(),
            p,
            float(path.v_ref[0]),
            np.array([math.cos(p), math.sin(p)], dtype=np.float64),
        )
    hi = int(np.clip(np.searchsorted(s, sc, side="right"), 1, k - 1))
    lo = hi - 1
    ds = float(s[hi] - s[lo])
    alpha = float(np.clip((sc - float(s[lo])) / ds, 0.0, 1.0)) if ds > 1e-12 else 0.0
    xy = path.xy[lo] + alpha * (path.xy[hi] - path.xy[lo])
    dp = float(wrap_to_pi_np(float(path.psi[hi] - path.psi[lo])))
    psi = float(wrap_to_pi_np(float(path.psi[lo]) + alpha * dp))
    v_ref = float(path.v_ref[lo] + alpha * (path.v_ref[hi] - path.v_ref[lo]))
    seg = path.xy[hi] - path.xy[lo]
    sn = float(math.hypot(float(seg[0]), float(seg[1])))
    if sn > 1e-6:
        tan = np.array([float(seg[0]) / sn, float(seg[1]) / sn], dtype=np.float64)
    else:
        tan = np.array([math.cos(psi), math.sin(psi)], dtype=np.float64)
    return xy, psi, v_ref, tan


def _ref_chain_xi_eq(
    refs_seq: Sequence[FootstepTarget],
    p_stance: np.ndarray,
    *,
    phi: float,
    locked_step1: FootstepTarget | None,
    n_steps: int,
    omega_0: float,
) -> tuple[float, float, float]:
    """Exact zero-CoP equilibrium touchdown DCM ``xi_eq`` for a reference step chain."""
    m_len = min(len(refs_seq), n_steps)
    if m_len == 0:
        return float(p_stance[0]), float(p_stance[1]), 0.78
    r_pts: list[tuple[float, float]] = []
    r_durs: list[float] = []
    r_ds: list[float] = []
    for j in range(m_len):
        st_j = locked_step1 if (j == 0 and locked_step1 is not None and phi > G1_RETARGET_PHI_MAX) else refs_seq[j]
        r_pts.append((float(st_j.pos[0]), float(st_j.pos[1])))
        r_durs.append(float(np.clip(st_j.step_duration, G1_STEP_T_MIN, G1_STEP_T_MAX)))
        r_ds.append(max(0.0, float(st_j.ds_duration)))
    if m_len == 1:
        return r_pts[0][0], r_pts[0][1], 0.78
    s_cur = 1.0
    s_first = 1.0
    ex_acc = 0.0
    ey_acc = 0.0
    for j in range(m_len - 1):
        s_nxt = s_cur * math.exp(-omega_0 * (r_durs[j + 1] + r_ds[j]))
        if j == 0:
            s_first = s_nxt
        wj = s_cur - s_nxt
        ex_acc += wj * r_pts[j][0]
        ey_acc += wj * r_pts[j][1]
        s_cur = s_nxt
    ex_acc += s_cur * 0.5 * (r_pts[-2][0] + r_pts[-1][0])
    ey_acc += s_cur * 0.5 * (r_pts[-2][1] + r_pts[-1][1])
    return ex_acc, ey_acc, max(1.0 - s_first, 1e-6)


def _predict_xi_td1_for_qp(
    p_stance: np.ndarray,
    psi_stance: float,
    xi_cur: np.ndarray,
    refs_seq: Sequence[FootstepTarget],
    *,
    phi: float,
    locked_step1: FootstepTarget | None,
    t_cur_step: float,
    n_steps: int,
    omega_0: float,
) -> tuple[np.ndarray, float, float, float]:
    """Propagate current DCM to step-1 touchdown with bounded sole CoP pushoff toward ``xi_eq``."""
    eq_x, eq_y, alpha_cop_1 = _ref_chain_xi_eq(
        refs_seq,
        p_stance,
        phi=phi,
        locked_step1=locked_step1,
        n_steps=n_steps,
        omega_0=omega_0,
    )
    dt_rem = max(0.0, (1.0 - float(np.clip(phi, 0.0, 1.0))) * float(t_cur_step))
    if dt_rem > 1e-3 and refs_seq:
        b_rem = math.exp(omega_0 * dt_rem)
        bm1_rem = max(b_rem - 1.0, 1e-6)
        px, py = float(p_stance[0]), float(p_stance[1])
        xi_nom_x = px + b_rem * (float(xi_cur[0]) - px)
        xi_nom_y = py + b_rem * (float(xi_cur[1]) - py)
        cp_s = math.cos(psi_stance)
        sp_s = math.sin(psi_stance)
        ex_w = (xi_nom_x - eq_x) / bm1_rem
        ey_w = (xi_nom_y - eq_y) / bm1_rem
        drx_l = min(_SOLE_COP_HALF_LEN, max(-_SOLE_COP_HALF_LEN, cp_s * ex_w + sp_s * ey_w))
        dry_l = min(_SOLE_COP_HALF_WID, max(-_SOLE_COP_HALF_WID, -sp_s * ex_w + cp_s * ey_w))
        xi_td1 = np.array(
            [
                xi_nom_x - bm1_rem * (cp_s * drx_l - sp_s * dry_l),
                xi_nom_y - bm1_rem * (sp_s * drx_l + cp_s * dry_l),
            ],
            dtype=np.float64,
        )
    else:
        xi_td1 = np.asarray(xi_cur, dtype=np.float64)[:2].copy()
    return xi_td1, eq_x, eq_y, alpha_cop_1


def _anchor_landability_obs_core_ds_exit_np(
    obs_core_l: np.ndarray,
    first_swing_is_left: bool,
    t1_dur: float,
) -> np.ndarray:
    """Re-anchor 29-D ``obs_state_core`` from ``MODE_DS_STOP`` ``F_L`` into the active exit stance frame.

    Mirrors ``sampler_rl_trainer._anchor_landability_obs_core_for_u1`` bit-for-bit:
      * Updates ``e_mode`` to ``L_swing`` or ``R_swing`` and ``timing`` to ``[0, 1, t1_dur]``.
      * When ``first_swing_is_left`` is ``True``, transforms ``sw_pose`` (Left in ``F_R``),
        ``sw_vel``, ``pel_pose``, ``v_com_xy``, and ``xi_dcm_xy`` from ``F_L`` into live
        Right stance frame ``F_R`` using ``obs_core_l[6:11]``.
    """
    core = np.array(obs_core_l, dtype=np.float32, copy=True)
    core[0] = np.float32(1.0 if first_swing_is_left else 0.0)
    core[1] = np.float32(0.0 if first_swing_is_left else 1.0)
    core[2] = np.float32(0.0)
    core[3] = np.float32(0.0)
    core[4] = np.float32(1.0)
    core[5] = np.float32(float(np.clip(t1_dur, G1_STEP_T_MIN, G1_STEP_T_MAX)))

    if not first_swing_is_left:
        return core

    rx = float(core[6])
    ry = float(core[7])
    rz = float(core[8])
    cr_raw = float(core[9])
    sr_raw = float(core[10])
    rn = math.hypot(cr_raw, sr_raw)
    if rn > 1e-6:
        cr, sr = cr_raw / rn, sr_raw / rn
    else:
        cr, sr = 1.0, 0.0

    # Left foot (0, 0, 0, 1, 0) in F_R
    core[6] = np.float32(-(cr * rx + sr * ry))
    core[7] = np.float32(-(-sr * rx + cr * ry))
    core[8] = np.float32(-rz)
    core[9] = np.float32(cr)
    core[10] = np.float32(-sr)
    # Left foot velocity in F_L is 0 while planted in DS-stop
    core[11:14] = np.float32(0.0)

    # Pelvis pose in F_R
    dpx = float(core[14]) - rx
    dpy = float(core[15]) - ry
    core[14] = np.float32(cr * dpx + sr * dpy)
    core[15] = np.float32(-sr * dpx + cr * dpy)
    core[16] = np.float32(float(core[16]) - rz)
    cp, sp = float(core[17]), float(core[18])
    core[17] = np.float32(cp * cr + sp * sr)
    core[18] = np.float32(sp * cr - cp * sr)

    # v_com_xy in F_R
    vx, vy = float(core[19]), float(core[20])
    core[19] = np.float32(cr * vx + sr * vy)
    core[20] = np.float32(-sr * vx + cr * vy)

    # xi_dcm_xy in F_R
    dxx = float(core[21]) - rx
    dxy = float(core[22]) - ry
    core[21] = np.float32(cr * dxx + sr * dxy)
    core[22] = np.float32(-sr * dxx + cr * dxy)

    # proj_grav [23:26] and ang_vel_b [26:29] are body-frame (invariant)
    return core


def _timing_stats_dict(samples: list[float]) -> dict[str, float | int]:
    n = len(samples)
    if n == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "count": n,
        "mean": float(np.mean(arr)),
        "median": float(np.percentile(arr, 50.0)),
        "p95": float(np.percentile(arr, 95.0)),
        "p99": float(np.percentile(arr, 99.0)),
        "max": float(np.max(arr)),
    }


def _check_chain_xy_dual_envelope(
    xs: Sequence[float],
    ys: Sequence[float],
    durs: Sequence[float],
    ds_durs: Sequence[float],
    p_stance_x: float,
    p_stance_y: float,
    p_swing_x: float,
    p_swing_y: float,
    obstacles: list[DynamicObstacleTube],
    *,
    t_now: float,
    phi: float,
    is_u1_locked: bool,
) -> tuple[bool, float]:
    """Allocation-free scalar dual-envelope collision check across a world step chain."""
    if not obstacles:
        return True, 10.0

    prev_st_x = p_stance_x
    prev_st_y = p_stance_y
    prev_sw_x = p_swing_x
    prev_sw_y = p_swing_y
    t_acc = float(t_now)
    phi_c = float(np.clip(phi, 0.0, 1.0))

    mid0_x = 0.5 * (prev_st_x + prev_sw_x)
    mid0_y = 0.5 * (prev_st_y + prev_sw_y)
    start_encroached = False
    for ob in obstacles:
        if ob.height > 0.20:
            dt0 = max(0.0, t_now - ob.t0)
            cx0 = float(ob.pos_xy[0]) + float(ob.vel_xy[0]) * dt0
            cy0 = float(ob.pos_xy[1]) + float(ob.vel_xy[1]) * dt0
            r0 = ob.radius + ob.sigma_v * dt0 + G1_UPPER_BODY_RADIUS
            if math.hypot(mid0_x - cx0, mid0_y - cy0) <= r0:
                start_encroached = True
                break

    min_clr = 10.0
    all_clear = True
    k_len = len(xs)
    for k in range(k_len):
        tk = float(durs[k])
        if tk < G1_STEP_T_MIN:
            tk = G1_STEP_T_MIN
        elif tk > G1_STEP_T_MAX:
            tk = G1_STEP_T_MAX
        dt_sw = max(0.02, (1.0 - phi_c) * tk) if k == 0 else tk
        ds_k = max(float(ds_durs[k]), 0.0)
        lx = float(xs[k])
        ly = float(ys[k])

        ok_k, clr_k = check_dual_envelope_collision(
            prev_st_x,
            prev_st_y,
            prev_sw_x,
            prev_sw_y,
            lx,
            ly,
            t_acc,
            dt_sw,
            ds_k,
            obstacles,
        )
        if k == 0 and is_u1_locked:
            pass
        elif k == 0 and not ok_k and start_encroached:
            mid1_x = 0.5 * (prev_st_x + lx)
            mid1_y = 0.5 * (prev_st_y + ly)
            t_td = t_acc + dt_sw
            escaping = True
            for ob in obstacles:
                if ob.height > 0.20:
                    dt0 = max(0.0, t_now - ob.t0)
                    dt1 = max(0.0, t_td - ob.t0)
                    cx0 = float(ob.pos_xy[0]) + float(ob.vel_xy[0]) * dt0
                    cy0 = float(ob.pos_xy[1]) + float(ob.vel_xy[1]) * dt0
                    d0 = math.hypot(mid0_x - cx0, mid0_y - cy0) - (ob.radius + ob.sigma_v * dt0 + G1_UPPER_BODY_RADIUS)
                    cx1 = float(ob.pos_xy[0]) + float(ob.vel_xy[0]) * dt1
                    cy1 = float(ob.pos_xy[1]) + float(ob.vel_xy[1]) * dt1
                    d1 = math.hypot(mid1_x - cx1, mid1_y - cy1) - (ob.radius + ob.sigma_v * dt1 + G1_UPPER_BODY_RADIUS)
                    if d0 <= 0.0 and d1 < d0 - 1e-3:
                        escaping = False
                        break
            if not escaping:
                all_clear = False
            if clr_k < min_clr:
                min_clr = float(clr_k)
        else:
            if not ok_k:
                all_clear = False
            if clr_k < min_clr:
                min_clr = float(clr_k)

        t_acc += dt_sw + ds_k
        prev_sw_x, prev_sw_y = prev_st_x, prev_st_y
        prev_st_x, prev_st_y = lx, ly

    return all_clear, min_clr


def _check_world_steps_dual_envelope(
    steps: Sequence[FootstepTarget],
    p_stance: np.ndarray,
    p_swing_start: np.ndarray,
    obstacles: list[DynamicObstacleTube],
    *,
    t_now: float,
    phi: float,
    is_u1_locked: bool,
) -> tuple[bool, float]:
    """Check dual-envelope collision across a world-frame ``FootstepTarget`` chain."""
    if not obstacles:
        return True, 10.0
    return _check_chain_xy_dual_envelope(
        [float(s.pos[0]) for s in steps],
        [float(s.pos[1]) for s in steps],
        [float(s.step_duration) for s in steps],
        [float(s.ds_duration) for s in steps],
        float(p_stance[0]),
        float(p_stance[1]),
        float(p_swing_start[0]),
        float(p_swing_start[1]),
        obstacles,
        t_now=t_now,
        phi=phi,
        is_u1_locked=is_u1_locked,
    )


def _fast_detect_near_blocking_local(
    path_wp: np.ndarray,
    obs_tubes: np.ndarray,
    *,
    robot_radius: float = G1_UPPER_BODY_RADIUS,
    margin: float = 0.08,
) -> tuple[bool, bool, tuple[float, float] | None]:
    """Ultra-fast O(M*N) local obstacle-path proximity check for Stage-2 mode ranking (~0.015 ms).

    Returns ``(has_blocking, has_static_blocking, primary_obs_local_xy)``.
    """
    valid = obs_tubes[:, 6] > np.float32(0.5)
    if not bool(np.any(valid)):
        return False, False, None
    wp_xy = path_wp[:, 0:2]  # (N, 2)
    # Approximate arrival times along N=10 waypoints (0..2.25 m at ~0.75 m/s)
    n_wp = wp_xy.shape[0]
    best_s_idx = n_wp + 1
    best_obs_xy: tuple[float, float] | None = None
    best_is_static = False
    for j in range(obs_tubes.shape[0]):
        if obs_tubes[j, 6] <= 0.5:
            continue
        ox = float(obs_tubes[j, 0])
        oy = float(obs_tubes[j, 1])
        vx = float(obs_tubes[j, 2])
        vy = float(obs_tubes[j, 3])
        r0 = float(obs_tubes[j, 4])
        sv = float(obs_tubes[j, 5])
        is_static_j = math.hypot(vx, vy) < 0.10
        for i in range(n_wp):
            t_est = min(1.8, float(i) * 0.25)
            cx = ox + vx * t_est
            cy = oy + vy * t_est
            r_eff = r0 + sv * t_est + robot_radius + margin
            dx = float(wp_xy[i, 0]) - cx
            dy = float(wp_xy[i, 1]) - cy
            if dx * dx + dy * dy <= r_eff * r_eff:
                if i < best_s_idx:
                    best_s_idx = i
                    best_obs_xy = (cx, cy)
                    best_is_static = is_static_j
                break
    return best_obs_xy is not None, best_is_static, best_obs_xy


def _check_and_project_decoded_steps(decoded: DecodedSamplerOutput, is_u1_locked: bool) -> np.ndarray:
    """Verify ``steps_se2 (M, K, 6)`` kinematics and project any out-of-bounds non-locked steps."""
    steps = decoded.steps_se2
    if steps.ndim != 3:
        raise ValueError(f"Expected unbatched steps_se2 shape (M, K, 6), got {steps.shape}.")
    dx = steps[:, :, 0]
    dy = steps[:, :, 1]
    dpsi = np.arctan2(steps[:, :, 3], steps[:, :, 2])
    sy = np.broadcast_to(decoded.sign_y[None, :], dx.shape)
    valid = check_step_kinematics_batch_np(dx, dy, dpsi, sy)
    if is_u1_locked:
        valid[:, 0] = True
    if bool(np.all(valid)):
        return steps

    out = steps.copy()
    dx_p, dy_p, dpsi_p = project_steps_kinematics_np(dx, dy, dpsi, sy)
    fix = ~valid
    out[:, :, 0] = np.where(fix, dx_p, out[:, :, 0])
    out[:, :, 1] = np.where(fix, dy_p, out[:, :, 1])
    out[:, :, 2] = np.where(fix, np.cos(dpsi_p).astype(np.float32), out[:, :, 2])
    out[:, :, 3] = np.where(fix, np.sin(dpsi_p).astype(np.float32), out[:, :, 3])
    return out


# ---------------------------------------------------------------------------
# Hybrid Footstep Planner (5-Stage Safety Fallback Chain)
# ---------------------------------------------------------------------------


class HybridFootstepPlanner:
    """Pure-NumPy M4-A Hybrid Footstep Planner for Unitree G1 onboard & Sim2Sim control.

    Implements the full §5.1(b) hierarchy:
      ``Sampler (M_mode=3, K=4) -> Projection & Obstacle Filter -> LandabilityHead Ranking``
      ``-> DCM-DCBF QP (mode 1..3) -> SpatiotemporalFootstepAStar (0.85 ms)``
      ``-> compute_capture_stop_fallback (2-step emergency stop) -> MidSwingTargetLock -> 17-D g_step``.

    Setting ``use_sampler=False`` (or instantiating :class:`PathFollowingAStarPlanner`) runs the
    exact same ``SE2Path`` cursor, local resampler, obstacle encoder, lookahead/bypass adapter,
    ``DCMFootstepQP``, ``MidSwingTargetLock``, and diagnostics using ``SpatiotemporalFootstepAStar``
    for apples-to-apples ``astar`` vs ``hybrid`` benchmarking.
    """

    accepts_hybrid_state: bool = True

    def __init__(
        self,
        sampler: NumpyFootstepSampler | None = None,
        landability: NumpyLandabilityHead | None = None,
        cfg: HybridPlannerCfg | None = None,
        *,
        use_sampler: bool | None = None,
        async_astar: bool | None = None,
        **cfg_overrides: Any,
    ) -> None:
        base_cfg = HybridPlannerCfg() if cfg is None else replace(cfg)
        if use_sampler is not None:
            cfg_overrides["use_sampler"] = bool(use_sampler)
        if async_astar is not None:
            cfg_overrides["async_astar"] = bool(async_astar)
        if cfg_overrides:
            valid_fields = set(HybridPlannerCfg.__dataclass_fields__.keys())
            unknown = sorted(set(cfg_overrides.keys()) - valid_fields)
            if unknown:
                raise TypeError(f"Unknown HybridPlannerCfg option(s): {unknown}")
            base_cfg = replace(base_cfg, **cfg_overrides)

        self.cfg: HybridPlannerCfg = base_cfg
        self.sampler: NumpyFootstepSampler | None = sampler
        self.landability: NumpyLandabilityHead | None = landability

        # Sub-modules (all pure NumPy / SciPy)
        self.anchor = HybridGoalAnchor(lock_waist=self.cfg.lock_waist)
        self.astar = SpatiotemporalFootstepAStar(
            horizon_steps=max(4, int(self.cfg.astar_horizon_steps)),
            max_expansions=int(self.cfg.astar_max_expansions),
            time_budget_ms=float(self.cfg.astar_time_budget_ms),
            omega_0=float(self.cfg.omega_0),
        )
        self.qp = DCMFootstepQP(
            n_steps=SAMPLER_HORIZON_STEPS,
            omega_0=float(self.cfg.omega_0),
            cbf_gamma=float(self.cfg.cbf_gamma),
        )
        self.target_lock = MidSwingTargetLock(
            phi_retarget_max=float(self.cfg.phi_retarget_max),
            phi_freeze_hard=float(self.cfg.phi_freeze_hard),
            v_swing_max=float(self.cfg.v_swing_max),
            max_retarget_pert=float(self.cfg.max_retarget_pert),
        )

        # Preallocated scratch buffers (hot-path zero-alloc)
        n_modes = self.sampler.num_modes if self.sampler is not None else SAMPLER_NUM_MODES
        self._land_buf: np.ndarray = np.zeros((n_modes, LANDABILITY_INPUT_DIM), dtype=np.float32)
        self._obs40_buf: np.ndarray = np.zeros(SAMPLER_OBS_STATE_DIM + SAMPLER_CONTACT_XI_DIM, dtype=np.float32)

        # Path, goal & obstacle state (also keeps legacy HierarchicalFootstepPlanner attr names)
        self._path: SE2Path | None = None
        self._path_s_cursor: float = 0.0
        self._cursor_initialized: bool = False
        self._path_terminal_pair: tuple[np.ndarray, float, np.ndarray, float] | None = None
        self._obj_goal_lio: tuple[np.ndarray, float] | None = None
        self._terminal_stance: ManipulationTerminalStance | None = None
        self._direct_goal_pair: tuple[np.ndarray, float, np.ndarray, float] | None = None
        self._obstacles: list[DynamicObstacleTube] = []

        # Replan cache & lock state
        self._cached_ref_steps: list[FootstepTarget] = []
        self._cached_astar_steps: list[FootstepTarget] = []
        self._cached_selected_mode: int | None = None
        self._cached_p_feasible: float | None = None
        self._cached_mode_p_feasible: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._cached_mode_obs_clear: tuple[bool, bool, bool] = (True, True, True)
        self._cached_mode_ranking: tuple[int, ...] = ()
        self._cached_mode_min_clr: tuple[float, float, float] = (10.0, 10.0, 10.0)
        self._last_replan_time: float = -1e9
        self._last_astar_time: float = -1e9
        self._last_stance_foot: int | None = None
        self._last_mode: int | None = None
        self._last_step_id: int | None = None
        self._last_phi: float = 0.0
        self._in_ds_stop: bool = False
        self._prev_bypass_side: float = 0.0

        # Exact zero-drift step-1 lock state (mirrors MidSwingTargetLock + stop_1)
        self._locked_u1_local: np.ndarray | None = None
        self._locked_u1_yaw: float = 0.0
        self._locked_t1: float = 0.42
        self._locked_stop1: bool = False

        # Diagnostics & cumulative counters
        self._last_diagnostics: HybridPlanDiagnostics | None = None
        self._init_diag_counters()

        # Optional background A* worker thread (deterministic stop/close teardown)
        self._bg_lock = threading.Lock()
        self._bg_event = threading.Event()
        self._bg_stop = threading.Event()
        self._bg_req: tuple[Any, ...] | None = None
        self._bg_req_seq: int = 0
        self._bg_result: tuple[int, int, list[FootstepTarget], bool] | None = None
        self._bg_consumed_seq: int = 0
        self._bg_thread: threading.Thread | None = None
        if self.cfg.async_astar:
            self._start_astar_worker()

    @classmethod
    def from_npz(
        cls,
        sampler_npz: str | Path | None = None,
        landability_npz: str | Path | None = None,
        cfg: HybridPlannerCfg | None = None,
        **kwargs: Any,
    ) -> HybridFootstepPlanner:
        """Convenience constructor loading pure-NumPy ``.npz`` sampler and optional landability weights."""
        sampler: NumpyFootstepSampler | None = None
        if sampler_npz is not None:
            s_str = str(sampler_npz).strip()
            if s_str and s_str.lower() != "none":
                sampler = NumpyFootstepSampler.load_npz(s_str)

        landability: NumpyLandabilityHead | None = None
        if landability_npz is not None:
            l_str = str(landability_npz).strip()
            if l_str and l_str.lower() != "none":
                landability = NumpyLandabilityHead.load_npz(l_str)

        if sampler is None and "use_sampler" not in kwargs and (cfg is None or cfg.use_sampler):
            kwargs["use_sampler"] = False
        return cls(sampler=sampler, landability=landability, cfg=cfg, **kwargs)

    # ------------------------------------------------------------------ Properties

    @property
    def use_sampler(self) -> bool:
        return bool(self.cfg.use_sampler and self.sampler is not None)

    @property
    def async_astar(self) -> bool:
        return bool(self.cfg.async_astar)

    @property
    def path(self) -> SE2Path | None:
        return self._path

    @property
    def path_s_cursor(self) -> float:
        return float(self._path_s_cursor)

    @property
    def path_progress(self) -> float:
        if self._path is None:
            return 0.0
        total = self._path.total_length
        if total <= 1e-6:
            return 1.0
        return float(np.clip((self._path_s_cursor - self._path.s_start) / total, 0.0, 1.0))

    @property
    def terminal_goal_pair(self) -> tuple[np.ndarray, float, np.ndarray, float] | None:
        if self._direct_goal_pair is not None:
            return self._direct_goal_pair
        if self._terminal_stance is not None:
            ts = self._terminal_stance
            return (ts.p_left.copy(), float(ts.psi_left), ts.p_right.copy(), float(ts.psi_right))
        return self._path_terminal_pair

    @property
    def terminal_stance(self) -> ManipulationTerminalStance | None:
        return self._terminal_stance

    @property
    def in_ds_stop(self) -> bool:
        return bool(self._in_ds_stop)

    @property
    def last_diagnostics(self) -> HybridPlanDiagnostics | None:
        return self._last_diagnostics

    # ------------------------------------------------------------------ Diagnostics

    def _init_diag_counters(self) -> None:
        self._diag_total_calls: int = 0
        self._diag_replan_calls: int = 0
        self._diag_sampler_calls: int = 0
        self._diag_tier_counts: dict[str, int] = {tier: 0 for tier in HYBRID_FALLBACK_TIERS}
        self._diag_mode_counts: list[int] = [0, 0, 0]
        self._diag_p_feas_vals: list[float] = []
        self._diag_sampler_ms: list[float] = []
        self._diag_land_ms: list[float] = []
        self._diag_joint_ms: list[float] = []
        self._diag_qp_ms: list[float] = []
        self._diag_astar_ms: list[float] = []
        self._diag_total_ms: list[float] = []

    def reset_diagnostics(self) -> None:
        """Reset all cumulative diagnostic counters and timing histories."""
        self._last_diagnostics = None
        self._init_diag_counters()

    def _record_diagnostics(self, diag: HybridPlanDiagnostics) -> None:
        self._last_diagnostics = diag
        self._diag_total_calls += 1
        if diag.fallback_tier in self._diag_tier_counts:
            self._diag_tier_counts[diag.fallback_tier] += 1
        else:
            self._diag_tier_counts[diag.fallback_tier] = 1
        if diag.replanned:
            self._diag_replan_calls += 1
        if diag.sampler_ms > 0.0:
            self._diag_sampler_calls += 1
            self._diag_sampler_ms.append(diag.sampler_ms)
            self._diag_joint_ms.append(diag.sampler_ms + diag.landability_ms)
        if diag.landability_ms > 0.0:
            self._diag_land_ms.append(diag.landability_ms)
        if diag.qp_ms > 0.0:
            self._diag_qp_ms.append(diag.qp_ms)
        if diag.astar_ms > 0.0:
            self._diag_astar_ms.append(diag.astar_ms)
        self._diag_total_ms.append(diag.total_ms)
        if (
            diag.selected_mode is not None
            and 0 <= diag.selected_mode < len(self._diag_mode_counts)
            and diag.fallback_tier == HYBRID_TIER_SAMPLER_QP
        ):
            self._diag_mode_counts[diag.selected_mode] += 1
        if diag.p_feasible is not None and math.isfinite(diag.p_feasible):
            self._diag_p_feas_vals.append(float(diag.p_feasible))

    def get_diagnostics(self) -> dict[str, Any]:
        """Return JSON-serializable cumulative diagnostics, tier rates, and timing statistics."""
        tot = self._diag_total_calls
        rep = self._diag_replan_calls
        tier_rates = {k: (float(v) / tot if tot > 0 else 0.0) for k, v in self._diag_tier_counts.items()}
        replan_tiers = (
            HYBRID_TIER_SAMPLER_QP,
            HYBRID_TIER_ASTAR_QP,
            HYBRID_TIER_CAPTURE_STOP,
            HYBRID_TIER_CLOSING_SNAP,
        )
        replan_tier_rates = {
            k: (float(self._diag_tier_counts.get(k, 0)) / rep if rep > 0 else 0.0) for k in replan_tiers
        }
        mean_pf = float(np.mean(self._diag_p_feas_vals)) if self._diag_p_feas_vals else None
        min_pf = float(np.min(self._diag_p_feas_vals)) if self._diag_p_feas_vals else None
        return {
            "total_calls": tot,
            "replan_calls": rep,
            "sampler_calls": self._diag_sampler_calls,
            "tier_counts": dict(self._diag_tier_counts),
            "tier_rates": tier_rates,
            "replan_tier_rates": replan_tier_rates,
            "mode_counts": list(self._diag_mode_counts),
            "mean_p_feasible": mean_pf,
            "min_p_feasible": min_pf,
            "timing_ms": {
                "sampler": _timing_stats_dict(self._diag_sampler_ms),
                "landability": _timing_stats_dict(self._diag_land_ms),
                "sampler_plus_landability": _timing_stats_dict(self._diag_joint_ms),
                "qp": _timing_stats_dict(self._diag_qp_ms),
                "astar": _timing_stats_dict(self._diag_astar_ms),
                "total": _timing_stats_dict(self._diag_total_ms),
            },
            "path_s": self.path_s_cursor,
            "path_progress": self.path_progress,
            "last": None if self._last_diagnostics is None else self._last_diagnostics.to_dict(),
        }

    # ------------------------------------------------------------------ Background A* Worker

    def _start_astar_worker(self) -> None:
        if self._bg_thread is not None and self._bg_thread.is_alive():
            return
        self._bg_stop.clear()
        self._bg_thread = threading.Thread(
            target=self._astar_worker_loop,
            name="hybrid-footstep-astar-worker",
            daemon=True,
        )
        self._bg_thread.start()

    def _astar_worker_loop(self) -> None:
        min_period = max(0.0, min(self.cfg.replan_period_s, 0.10))
        while not self._bg_stop.is_set():
            triggered = self._bg_event.wait(timeout=0.05)
            if self._bg_stop.is_set():
                break
            if not triggered:
                continue
            with self._bg_lock:
                req = self._bg_req
                self._bg_req = None
                self._bg_event.clear()
            if req is None:
                continue
            t_run = time.perf_counter()
            (
                req_seq,
                stance_foot,
                ps,
                psis,
                psw,
                psisw,
                xi,
                seeds_snap,
                obs_copy,
                t_now,
                phi_c,
                locked_copy,
                v_sw_max,
                p_sw_cur,
            ) = req
            best_steps: list[FootstepTarget] = []
            best_is_stop = False
            for seed in seeds_snap:
                res = self.astar.search(
                    stance_foot,
                    ps,
                    psis,
                    psw,
                    psisw,
                    xi,
                    seed.p_left,
                    seed.psi_left,
                    seed.p_right,
                    seed.psi_right,
                    obstacles=obs_copy,
                    t_start=t_now,
                    phi=phi_c,
                    locked_step1=locked_copy,
                    v_swing_max=v_sw_max,
                    p_swing_cur=p_sw_cur,
                    min_steps=SAMPLER_HORIZON_STEPS,
                )
                if res.steps:
                    best_steps = res.steps
                    best_is_stop = bool(seed.is_stop_goal)
                    if res.reached_goal:
                        break
            with self._bg_lock:
                if self._bg_result is None or req_seq >= self._bg_result[0]:
                    self._bg_result = (req_seq, stance_foot, best_steps, best_is_stop)
            elapsed = time.perf_counter() - t_run
            if min_period > elapsed and not self._bg_stop.is_set():
                self._bg_stop.wait(timeout=min(min_period - elapsed, 0.02))

    def _submit_astar_async(
        self,
        stance_foot: int,
        ps: np.ndarray,
        psis: float,
        psw: np.ndarray,
        psisw: float,
        xi: np.ndarray,
        seeds: Sequence[LookaheadGoalPair],
        t_now: float,
        phi_c: float,
        locked_step1: FootstepTarget | None,
        p_sw_cur: np.ndarray,
    ) -> None:
        if self._bg_thread is None or not self._bg_thread.is_alive():
            self._start_astar_worker()
        obs_snap = [
            DynamicObstacleTube(
                pos_xy=o.pos_xy.copy(),
                vel_xy=o.vel_xy.copy(),
                radius=o.radius,
                sigma_v=o.sigma_v,
                t0=o.t0,
                height=o.height,
                obs_id=o.obs_id,
            )
            for o in self._obstacles
        ]
        locked_snap = None if locked_step1 is None else locked_step1.copy()
        seeds_snap = list(seeds)
        with self._bg_lock:
            self._bg_req_seq += 1
            self._bg_req = (
                self._bg_req_seq,
                stance_foot,
                ps.copy(),
                float(psis),
                psw.copy(),
                float(psisw),
                xi.copy(),
                seeds_snap,
                obs_snap,
                float(t_now),
                float(phi_c),
                locked_snap,
                float(self.cfg.v_swing_max),
                p_sw_cur.copy(),
            )
            self._bg_event.set()

    def _harvest_astar_async(self, stance_foot: int) -> bool:
        expected_swing = 1 - stance_foot
        with self._bg_lock:
            res = self._bg_result
            if res is None or res[0] <= self._bg_consumed_seq:
                return False
            req_seq, res_stance, steps, _ = res
            if res_stance != stance_foot or not steps or steps[0].foot != expected_swing:
                return False
            self._bg_consumed_seq = req_seq
            self._cached_astar_steps = [s.copy() for s in steps]
            self._cached_ref_steps = [s.copy() for s in steps]
            return True

    def stop(self, timeout_s: float = 1.0) -> None:
        """Stop the optional background A* worker thread deterministically."""
        self._bg_stop.set()
        self._bg_event.set()
        th = self._bg_thread
        if th is not None and th.is_alive():
            th.join(timeout=max(0.05, float(timeout_s)))
        self._bg_thread = None

    def close(self) -> None:
        """Alias for :meth:`stop` for deterministic resource teardown."""
        self.stop()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # ------------------------------------------------------------------ Lifecycle & Goal Setup

    def reset_runtime_state(self) -> None:
        """Reset per-episode runtime caches, locks, cursor, and diagnostics while keeping configured path/goals."""
        self.target_lock.reset()
        self._path_s_cursor = 0.0 if self._path is None else float(self._path.s_start)
        self._cursor_initialized = False
        self._cached_ref_steps = []
        self._cached_astar_steps = []
        self._cached_selected_mode = None
        self._cached_p_feasible = None
        self._cached_mode_p_feasible = (0.0, 0.0, 0.0)
        self._cached_mode_obs_clear = (True, True, True)
        self._cached_mode_ranking = ()
        self._cached_mode_min_clr = (10.0, 10.0, 10.0)
        self._last_replan_time = -1e9
        self._last_astar_time = -1e9
        self._last_stance_foot = None
        self._last_mode = None
        self._last_step_id = None
        self._last_phi = 0.0
        self._in_ds_stop = False
        self._prev_bypass_side = 0.0
        self._locked_u1_local = None
        self._locked_u1_yaw = 0.0
        self._locked_t1 = 0.42
        self._locked_stop1 = False
        self.reset_diagnostics()
        with self._bg_lock:
            self._bg_req = None
            self._bg_result = None
            self._bg_consumed_seq = self._bg_req_seq

    def reset(self, *, keep_path: bool = False) -> None:
        """Reset planner state. Pass ``keep_path=True`` to preserve the loaded ``SE2Path``."""
        self.anchor.reset()
        if not keep_path:
            self._path = None
            self._path_terminal_pair = None
            self._obj_goal_lio = None
            self._terminal_stance = None
            self._direct_goal_pair = None
        self.reset_runtime_state()

    def set_path(
        self,
        path: SE2Path | np.ndarray,
        *,
        s_cursor: float = 0.0,
        reset_state: bool = True,
        terminal_stance_width: float = G1_NOMINAL_STANCE_WIDTH,
    ) -> SE2Path:
        """Configure a world-frame decoupled :class:`SE2Path` reference for closed-loop following."""
        se2 = _coerce_se2_path(path)
        self._path = se2
        self._obj_goal_lio = None
        self._terminal_stance = None
        self._direct_goal_pair = None
        p_l, psi_l, p_r, psi_r = expand_pose_to_foot_pair_np(
            se2.xy[-1],
            float(se2.psi[-1]),
            stance_width=float(terminal_stance_width),
            z=0.0,
        )
        self._path_terminal_pair = (p_l, float(psi_l), p_r, float(psi_r))
        if reset_state:
            self.reset_runtime_state()
        self._path_s_cursor = float(np.clip(float(s_cursor), se2.s_start, se2.s_end))
        self._cursor_initialized = False
        self._last_replan_time = -1e9
        self._last_astar_time = -1e9
        return se2

    def clear_path(self) -> None:
        """Clear the active :class:`SE2Path` reference."""
        self._path = None
        self._path_terminal_pair = None
        self._path_s_cursor = 0.0
        self._cursor_initialized = False

    def set_obstacles(self, obstacles: Sequence[DynamicObstacleTube]) -> None:
        """Update moving/static :class:`DynamicObstacleTube` list and trigger fresh replanning."""
        self._obstacles = list(obstacles)
        self._last_replan_time = -1e9
        self._last_astar_time = -1e9
        self._prev_bypass_side = 0.0

    def set_terminal_stance(
        self,
        p_left: np.ndarray,
        psi_left: float,
        p_right: np.ndarray,
        psi_right: float,
    ) -> None:
        """Directly specify dual-foot terminal stance ``(p_L*, psi_L*, p_R*, psi_R*)``."""
        self.reset(keep_path=False)
        pL3 = _as_pos3(p_left)
        pR3 = _as_pos3(p_right)
        self._direct_goal_pair = (
            pL3,
            float(wrap_to_pi_np(psi_left)),
            pR3,
            float(wrap_to_pi_np(psi_right)),
        )

    def set_manipulation_goal(
        self,
        obj_pos_xy: np.ndarray,
        obj_yaw: float,
        approach_pos_xy: np.ndarray | None = None,
        *,
        standoff_nominal: float = 0.44,
        stagger_x: float = 0.08,
        stance_width: float = G1_NOMINAL_STANCE_WIDTH,
    ) -> ManipulationTerminalStance:
        """Configure a manipulation object goal (drop-in compatibility with ``HierarchicalFootstepPlanner``)."""
        self.reset(keep_path=False)
        p_obj_3d = _as_pos3(obj_pos_xy)
        psi_obj = float(wrap_to_pi_np(obj_yaw))
        self.anchor.standoff_nominal = float(standoff_nominal)
        self.anchor.stagger_x = float(stagger_x)
        self.anchor.stance_width = float(stance_width)
        if approach_pos_xy is not None:
            self.anchor._initial_approach_xy = np.asarray(approach_pos_xy, dtype=np.float64)[:2].copy()
        self._obj_goal_lio = (p_obj_3d, psi_obj)
        self._terminal_stance = compute_manipulation_terminal_stance(
            p_obj_3d[:2],
            psi_obj,
            approach_pos_xy=approach_pos_xy,
            standoff_nominal=standoff_nominal,
            stagger_x=stagger_x,
            stance_width=stance_width,
            lock_waist=self.anchor.lock_waist,
            obstacles=self._obstacles,
        )
        return self._terminal_stance

    # ------------------------------------------------------------------ Path Cursor & Feature Builders

    def _update_path_cursor(
        self,
        mid_xy: np.ndarray,
        mid_yaw: float,
        *,
        commit: bool = True,
    ) -> tuple[float, float, float, float]:
        """Advance monotonic cursor along ``self._path`` and return ``(s, progress, lat_err, yaw_err)``."""
        if self._path is None:
            return 0.0, 0.0, 0.0, 0.0

        path = self._path
        assert path.s is not None
        s_start = path.s_start
        s_end = path.s_end
        cur_s = float(np.clip(self._path_s_cursor, s_start, s_end))

        if path.is_stationary:
            # Stationary in-place turn: track yaw progress monotonically along virtual arc length
            if path.total_length > 1e-6:
                lo_idx = int(np.clip(np.searchsorted(path.s, cur_s, side="left"), 0, len(path) - 1))
                hi_s = min(s_end, cur_s + self.cfg.cursor_search_ahead_m)
                hi_idx = int(np.clip(np.searchsorted(path.s, hi_s, side="right"), lo_idx + 1, len(path)))
                psi_slice = path.psi[lo_idx:hi_idx]
                yaw_errs = np.abs(np.asarray(wrap_to_pi_np(psi_slice - mid_yaw), dtype=np.float64))
                best_rel = int(np.argmin(yaw_errs))
                s_new = max(cur_s, float(path.s[lo_idx + best_rel]))
            else:
                s_new = s_end
            lat_err = float(math.hypot(float(mid_xy[0] - path.xy[0, 0]), float(mid_xy[1] - path.xy[0, 1])))
        else:
            s_lo = cur_s if self._cursor_initialized else s_start
            s_hi = min(s_end, cur_s + self.cfg.cursor_search_ahead_m)
            s_proj, lat_err, _ = project_cursor_onto_path_np(
                mid_xy,
                path.xy,
                path_s=path.s,
                s_min=s_lo,
                s_max=max(s_lo, s_hi),
            )
            s_new = max(cur_s, s_proj) if self._cursor_initialized else s_proj

        if commit:
            self._path_s_cursor = float(np.clip(s_new, s_start, s_end))
            self._cursor_initialized = True

        _, p_psi, _, _ = _eval_se2_path_at_s(path, s_new)
        yaw_err = abs(float(wrap_to_pi_np(mid_yaw - p_psi)))
        prog = float(np.clip((s_new - s_start) / max(path.total_length, 1e-6), 0.0, 1.0)) if path.total_length > 1e-6 else 1.0
        return float(s_new), prog, float(lat_err), float(yaw_err)

    def _build_local_path_and_obs(
        self,
        ps: np.ndarray,
        psis: float,
        s_cursor: float,
        t_now: float,
        obstacles: Sequence[DynamicObstacleTube],
        goal_L: tuple[np.ndarray, float],
        goal_R: tuple[np.ndarray, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build ``path_waypoints (N, 6)`` and ``obs_tubes (M, 7)`` fp32 in ``F_stance``."""
        n_wp = self.sampler.num_waypoints if self.sampler is not None else int(self.cfg.num_waypoints)
        n_obs = self.sampler.num_obs_slots if self.sampler is not None else int(self.cfg.num_obs_slots)
        if self._path is not None:
            path_wp = resample_path_local_np(
                self._path.xy,
                self._path.psi,
                self._path.v_ref,
                ps[:2],
                psis,
                s_cursor=s_cursor,
                num_waypoints=n_wp,
                lookahead_m=float(self.cfg.lookahead_m),
                path_s=self._path.s,
                dtype=np.float32,
            )
        else:
            # Synthesize straight SE(2) segment toward dual-foot terminal midpoint when no SE2Path set
            mid_g = 0.5 * (goal_L[0][:2] + goal_R[0][:2])
            yaw_g = float(wrap_to_pi_np(goal_L[1] + 0.5 * wrap_to_pi_np(goal_R[1] - goal_L[1])))
            u = np.linspace(0.0, 1.0, 8, dtype=np.float64)
            xy = ps[:2][None, :] + u[:, None] * (mid_g - ps[:2])[None, :]
            dp = float(wrap_to_pi_np(yaw_g - psis))
            psi_arr = np.asarray(wrap_to_pi_np(psis + u * dp), dtype=np.float64)
            dist = float(math.hypot(float(mid_g[0] - ps[0]), float(mid_g[1] - ps[1])))
            v_arr = np.full((8,), 0.45 if dist > 0.25 else 0.0, dtype=np.float64)
            v_arr[-1] = 0.0
            s_arr = compute_arc_length_np(xy)
            path_wp = resample_path_local_np(
                xy,
                psi_arr,
                v_arr,
                ps[:2],
                psis,
                s_cursor=0.0,
                num_waypoints=n_wp,
                lookahead_m=float(self.cfg.lookahead_m),
                path_s=s_arr,
                dtype=np.float32,
            )

        obs_tubes = encode_obstacles_local_np(
            obstacles,
            ps[:2],
            psis,
            t_query=float(t_now),
            num_slots=n_obs,
            max_range_m=self.cfg.obs_max_range_m,
            dtype=np.float32,
        )
        return path_wp, obs_tubes

    def _build_obs_state_34(
        self,
        mode: int,
        phi: float,
        t1_dur: float,
        ps: np.ndarray,
        psis: float,
        p_sw_w: np.ndarray,
        psi_sw_w: float,
        xi_w: np.ndarray,
        *,
        com_pos_xy: np.ndarray | None = None,
        com_vel_xy: np.ndarray | None = None,
        pelvis_pos_local: np.ndarray | None = None,
        pelvis_yaw_local: float | None = None,
        v_com_local: np.ndarray | None = None,
        swing_vel_local: np.ndarray | None = None,
        proj_grav_b: np.ndarray | None = None,
        ang_vel_b: np.ndarray | None = None,
        active_u1_local: np.ndarray | None = None,
        active_u1_yaw: float | None = None,
    ) -> np.ndarray:
        """Assemble the locked ``34-D`` ``obs_state`` float32 vector in ``F_stance``."""
        obs = np.zeros(SAMPLER_OBS_STATE_DIM, dtype=np.float32)
        obs[mode] = np.float32(1.0)

        if mode == MODE_DS_STOP:
            phi_eff = 1.0
            t_rem = 0.0
        else:
            phi_eff = float(np.clip(phi, 0.0, 1.0))
            t_rem = (1.0 - phi_eff) * max(G1_STEP_T_MIN, float(t1_dur))
        obs[3] = np.float32(math.sin(math.pi * phi_eff))
        obs[4] = np.float32(math.cos(math.pi * phi_eff))
        obs[5] = np.float32(t_rem)

        # Swing foot (or Right foot in MODE_DS_STOP) in F_stance -> obs[6:11]
        sw_pos_l, sw_yaw_l = world_to_local_pose_np(p_sw_w, psi_sw_w, ps, psis)
        obs[6] = np.float32(sw_pos_l[0])
        obs[7] = np.float32(sw_pos_l[1])
        obs[8] = np.float32(sw_pos_l[2])
        obs[9] = np.float32(math.cos(float(sw_yaw_l)))
        obs[10] = np.float32(math.sin(float(sw_yaw_l)))

        if swing_vel_local is not None:
            sv = np.asarray(swing_vel_local, dtype=np.float32).reshape(-1)
            obs[11:14] = sv[:3] if sv.size >= 3 else np.pad(sv, (0, 3 - sv.size))

        # Active u_1 in F_stance -> obs[14:19]
        if mode == MODE_DS_STOP:
            # Design doc §5.6 L3 / path_label_adapter:2851: store live R-in-L pose in sw_pose & active_u1
            obs[14:19] = obs[6:11]
        elif active_u1_local is not None:
            au = np.asarray(active_u1_local, dtype=np.float64).reshape(-1)
            if au.size == 5:
                obs[14] = np.float32(au[0])
                obs[15] = np.float32(au[1])
                obs[16] = np.float32(au[2])
                if active_u1_yaw is not None:
                    obs[17] = np.float32(math.cos(float(active_u1_yaw)))
                    obs[18] = np.float32(math.sin(float(active_u1_yaw)))
                else:
                    obs[17] = np.float32(au[3])
                    obs[18] = np.float32(au[4])
            elif au.size in (2, 3):
                obs[14] = np.float32(au[0])
                obs[15] = np.float32(au[1])
                obs[16] = np.float32(au[2] if au.size == 3 else 0.0)
                yaw_u = 0.0 if active_u1_yaw is None else float(active_u1_yaw)
                obs[17] = np.float32(math.cos(yaw_u))
                obs[18] = np.float32(math.sin(yaw_u))
            else:
                raise ValueError(f"Expected active_u1_local len 2, 3, or 5, got shape {au.shape}.")
        elif self._locked_u1_local is not None and self._last_mode == mode:
            obs[14] = np.float32(self._locked_u1_local[0])
            obs[15] = np.float32(self._locked_u1_local[1])
            obs[16] = np.float32(self._locked_u1_local[2])
            obs[17] = np.float32(math.cos(self._locked_u1_yaw))
            obs[18] = np.float32(math.sin(self._locked_u1_yaw))
        else:
            lat = G1_NOMINAL_STANCE_WIDTH if mode == MODE_LEFT_SWING else -G1_NOMINAL_STANCE_WIDTH
            obs[14] = np.float32(0.0)
            obs[15] = np.float32(lat)
            obs[16] = np.float32(0.0)
            obs[17] = np.float32(1.0)
            obs[18] = np.float32(0.0)

        # Pelvis pose in F_stance -> obs[19:24]
        c_st = math.cos(psis)
        s_st = math.sin(psis)
        if pelvis_pos_local is not None:
            pp = np.asarray(pelvis_pos_local, dtype=np.float64).reshape(-1)
            pel_x = float(pp[0])
            pel_y = float(pp[1])
            pel_z = float(pp[2]) if pp.size >= 3 else G1_COM_HEIGHT
        elif com_pos_xy is not None:
            cp_arr = np.asarray(com_pos_xy, dtype=np.float64).reshape(-1)
            dx_c = float(cp_arr[0]) - float(ps[0])
            dy_c = float(cp_arr[1]) - float(ps[1])
            pel_x = c_st * dx_c + s_st * dy_c
            pel_y = -s_st * dx_c + c_st * dy_c
            pel_z = G1_COM_HEIGHT
        else:
            pel_x = 0.5 * float(sw_pos_l[0])
            pel_y = 0.5 * float(sw_pos_l[1])
            pel_z = G1_COM_HEIGHT

        pel_yaw = 0.5 * float(sw_yaw_l) if pelvis_yaw_local is None else float(wrap_to_pi_np(pelvis_yaw_local))
        obs[19] = np.float32(pel_x)
        obs[20] = np.float32(pel_y)
        obs[21] = np.float32(pel_z)
        obs[22] = np.float32(math.cos(pel_yaw))
        obs[23] = np.float32(math.sin(pel_yaw))

        # xi_dcm in F_stance -> obs[26:28]
        dxi_x = float(xi_w[0]) - float(ps[0])
        dxi_y = float(xi_w[1]) - float(ps[1])
        xi_lx = c_st * dxi_x + s_st * dxi_y
        xi_ly = -s_st * dxi_x + c_st * dxi_y
        obs[26] = np.float32(xi_lx)
        obs[27] = np.float32(xi_ly)

        # v_com_xy in F_stance -> obs[24:26]
        if v_com_local is not None:
            vc = np.asarray(v_com_local, dtype=np.float64).reshape(-1)
            obs[24] = np.float32(vc[0])
            obs[25] = np.float32(vc[1])
        elif com_vel_xy is not None:
            cv = np.asarray(com_vel_xy, dtype=np.float64).reshape(-1)
            obs[24] = np.float32(c_st * float(cv[0]) + s_st * float(cv[1]))
            obs[25] = np.float32(-s_st * float(cv[0]) + c_st * float(cv[1]))
        else:
            # Physically consistent LIPM relation v_com = omega_0 * (xi_dcm - p_pelvis)
            obs[24] = np.float32(self.cfg.omega_0 * (xi_lx - pel_x))
            obs[25] = np.float32(self.cfg.omega_0 * (xi_ly - pel_y))

        # Body-frame projected gravity [28:31] (upright = [0, 0, -1]) and gyro [31:34]
        if proj_grav_b is not None:
            pg = np.asarray(proj_grav_b, dtype=np.float32).reshape(-1)
            obs[28:31] = pg[:3] if pg.size >= 3 else _UPRIGHT_PROJ_GRAV_F32
        else:
            obs[28:31] = _UPRIGHT_PROJ_GRAV_F32

        if ang_vel_b is not None:
            av = np.asarray(ang_vel_b, dtype=np.float32).reshape(-1)
            obs[31:34] = av[:3] if av.size >= 3 else _ZERO_VEC3_F32
        else:
            obs[31:34] = _ZERO_VEC3_F32

        return obs

    @staticmethod
    def _sanitize_xi_contact(xi_contact_hat: np.ndarray | None) -> np.ndarray:
        if xi_contact_hat is None:
            return _ZERO_XI_F32
        arr = np.asarray(xi_contact_hat, dtype=np.float32).reshape(-1)
        if arr.size != SAMPLER_CONTACT_XI_DIM or not np.all(np.isfinite(arr)):
            return _ZERO_XI_F32
        return arr

    # ------------------------------------------------------------------ DS-Stop Initial Swing Mode (L3)

    def choose_initial_swing_mode(
        self,
        p_left: np.ndarray,
        psi_left: float,
        p_right: np.ndarray,
        psi_right: float,
        *,
        xi_dcm: np.ndarray | None = None,
        com_pos_xy: np.ndarray | None = None,
        com_vel_xy: np.ndarray | None = None,
        t_now: float = 0.0,
        obstacles: Sequence[DynamicObstacleTube] | None = None,
        pelvis_pos_local: np.ndarray | None = None,
        pelvis_yaw_local: float | None = None,
        v_com_local: np.ndarray | None = None,
        swing_vel_local: np.ndarray | None = None,
        proj_grav_b: np.ndarray | None = None,
        ang_vel_b: np.ndarray | None = None,
        xi_contact_hat: np.ndarray | None = None,
    ) -> int:
        """Choose first swing mode (``MODE_LEFT_SWING`` or ``MODE_RIGHT_SWING``) when exiting ``MODE_DS_STOP``.

        Uses live Right-foot pose in ``F_L`` (``obs_state[6:11]``) and sampler ``first_swing_logit``
        when ``use_sampler=True``, falling back cleanly to :func:`choose_ds_first_swing_is_left_np`.
        """
        pL3 = _as_pos3(p_left)
        pR3 = _as_pos3(p_right)
        psiL = float(wrap_to_pi_np(psi_left))
        psiR = float(wrap_to_pi_np(psi_right))
        obs_list = self._obstacles if obstacles is None else list(obstacles)

        if xi_dcm is not None:
            xi = np.asarray(xi_dcm, dtype=np.float64)[:2]
        elif com_pos_xy is not None and com_vel_xy is not None:
            xi = np.asarray(com_pos_xy, dtype=np.float64)[:2] + np.asarray(com_vel_xy, dtype=np.float64)[:2] / self.cfg.omega_0
        else:
            xi = 0.5 * (pL3[:2] + pR3[:2])

        mid_xy = 0.5 * (pL3[:2] + pR3[:2])
        mid_yaw = float(wrap_to_pi_np(psiL + 0.5 * wrap_to_pi_np(psiR - psiL)))
        s_cur, _, _, _ = self._update_path_cursor(mid_xy, mid_yaw, commit=False)
        goal_pair = self.terminal_goal_pair
        goal_L = (goal_pair[0], goal_pair[1]) if goal_pair is not None else (pL3, psiL)
        goal_R = (goal_pair[2], goal_pair[3]) if goal_pair is not None else (pR3, psiR)

        path_wp, obs_tubes = self._build_local_path_and_obs(pL3, psiL, s_cur, t_now, obs_list, goal_L, goal_R)

        if self.use_sampler and self.sampler is not None:
            obs34 = self._build_obs_state_34(
                MODE_DS_STOP,
                1.0,
                0.0,
                pL3,
                psiL,
                pR3,
                psiR,
                xi,
                com_pos_xy=com_pos_xy,
                com_vel_xy=com_vel_xy,
                pelvis_pos_local=pelvis_pos_local,
                pelvis_yaw_local=pelvis_yaw_local,
                v_com_local=v_com_local,
                swing_vel_local=swing_vel_local,
                proj_grav_b=proj_grav_b,
                ang_vel_b=ang_vel_b,
            )
            xi_c = self._sanitize_xi_contact(xi_contact_hat) if self.sampler.use_contact_xi else None
            decoded = self.sampler.predict(
                obs34,
                path_wp,
                obs_tubes,
                xi_contact=xi_c,
                quantize_duration=self.cfg.quantize_duration,
                project_kinematics=True,
                enforce_u1_lock=False,
                stop_threshold=self.cfg.stop_threshold,
            )
            return MODE_LEFT_SWING if bool(decoded.first_swing_is_left) else MODE_RIGHT_SWING

        # Path / geometric fallback when sampler is disabled
        p_r_in_l, _ = world_to_local_pose_np(pR3, psiR, pL3, psiL)
        if self._path is not None or goal_pair is not None:
            go_left = choose_ds_first_swing_is_left_np(path_wp.astype(np.float64), p_right_in_left=p_r_in_l) >= 0.5
            return MODE_LEFT_SWING if go_left else MODE_RIGHT_SWING
        return MODE_RIGHT_SWING

    # ------------------------------------------------------------------ Terminal & Closing-Snap Logic

    def _is_at_terminal_goal(
        self,
        pL3: np.ndarray,
        psiL: float,
        pR3: np.ndarray,
        psiR: float,
        xi: np.ndarray,
        goal_L: tuple[np.ndarray, float],
        goal_R: tuple[np.ndarray, float],
        *,
        v_com_mag: float | None = None,
    ) -> bool:
        """Check whether the robot has safely arrived at its terminal pose with capturable DCM."""
        if self._path is not None and self._direct_goal_pair is None and self._obj_goal_lio is None:
            rem_s = float(self._path.s_end - self._path_s_cursor)
            if rem_s > max(0.14, 1.8 * self.cfg.pos_stop_tol):
                return False
            end_xy = self._path.xy[-1]
            end_psi = float(self._path.psi[-1])
            mid_xy = 0.5 * (pL3[:2] + pR3[:2])
            mid_yaw = float(wrap_to_pi_np(psiL + 0.5 * wrap_to_pi_np(psiR - psiL)))
            if math.hypot(float(mid_xy[0] - end_xy[0]), float(mid_xy[1] - end_xy[1])) > self.cfg.pos_stop_tol:
                return False
            if abs(float(wrap_to_pi_np(mid_yaw - end_psi))) > self.cfg.yaw_stop_tol:
                return False
            # Require compact dual-foot stance (no wide mid-stride split)
            dp_rl, _ = world_to_local_pose_np(pR3, psiR, pL3, psiL)
            if abs(float(dp_rl[0])) > G1_DS_MAX_STAGGER_X + 0.06:
                return False
            if -float(dp_rl[1]) < G1_MIN_LATERAL_Y - 0.02 or -float(dp_rl[1]) > G1_MAX_LATERAL_Y + 0.02:
                return False
            zmp_margin = dual_foot_zmp_margin(pL3[:2], psiL, pR3[:2], psiR, xi)
            dcm_mid = math.hypot(float(xi[0] - mid_xy[0]), float(xi[1] - mid_xy[1]))
            if v_com_mag is not None:
                # When DCM is strictly inside the dual-foot support polygon (zmp_margin >= 0),
                # single-support lateral sway up to ~0.36 m/s is already capturable in DS-stop.
                v_lim = max(self.cfg.vel_stop_tol, 0.36) if zmp_margin >= 0.0 else self.cfg.vel_stop_tol
                if v_com_mag > v_lim:
                    return False
            return zmp_margin >= -0.02 or dcm_mid <= self.cfg.dcm_stop_tol

        # Direct dual-foot goal / manipulation terminal stance
        eL = math.hypot(float(pL3[0] - goal_L[0][0]), float(pL3[1] - goal_L[0][1]))
        if eL > self.cfg.pos_stop_tol:
            return False
        eR = math.hypot(float(pR3[0] - goal_R[0][0]), float(pR3[1] - goal_R[0][1]))
        if eR > self.cfg.pos_stop_tol:
            return False
        if abs(float(wrap_to_pi_np(psiL - goal_L[1]))) > self.cfg.yaw_stop_tol:
            return False
        if abs(float(wrap_to_pi_np(psiR - goal_R[1]))) > self.cfg.yaw_stop_tol:
            return False
        zmp_margin = dual_foot_zmp_margin(pL3[:2], psiL, pR3[:2], psiR, xi)
        return zmp_margin >= -0.01

    def _try_closing_snap(
        self,
        stance_foot: int,
        ps: np.ndarray,
        psis: float,
        p_sw_cur: np.ndarray,
        xi: np.ndarray,
        goal_L: tuple[np.ndarray, float],
        goal_R: tuple[np.ndarray, float],
        *,
        t_now: float,
        phi_c: float,
        is_u1_locked: bool,
        obstacles: list[DynamicObstacleTube],
    ) -> list[FootstepTarget] | None:
        """Compute exact 1-step terminal closing snap into ``DS-stop`` when stance foot is at endpoint."""
        if is_u1_locked:
            return None
        if (
            self._path is not None
            and self._direct_goal_pair is None
            and self._obj_goal_lio is None
            and float(self._path.s_end - self._path_s_cursor) > self.cfg.closing_snap_dist_m
        ):
            return None

        goal_stance = goal_L if stance_foot == FOOT_LEFT else goal_R
        goal_swing = goal_R if stance_foot == FOOT_LEFT else goal_L
        swing_foot = 1 - stance_foot
        e_stance_pos = math.hypot(float(ps[0] - goal_stance[0][0]), float(ps[1] - goal_stance[0][1]))
        e_stance_yaw = abs(float(wrap_to_pi_np(psis - goal_stance[1])))
        snap_pos_tol = max(self.cfg.pos_stop_tol, 0.06)
        snap_yaw_tol = max(self.cfg.yaw_stop_tol, math.radians(8.0))
        if e_stance_pos > snap_pos_tol or e_stance_yaw > snap_yaw_tol:
            return None

        # Candidate swing target: exact goal_swing (or mirror around path endpoint for tight midfoot centering)
        candidates: list[tuple[np.ndarray, float]] = [(goal_swing[0].copy(), float(goal_swing[1]))]
        if self._path is not None and e_stance_pos > 0.03:
            end_xy = self._path.xy[-1]
            end_psi = float(self._path.psi[-1])
            mir_xy = 2.0 * end_xy - ps[:2]
            mir_3d = np.array([float(mir_xy[0]), float(mir_xy[1]), float(ps[2])], dtype=np.float64)
            dp_m, dpsi_m = world_to_local_pose_np(mir_3d, end_psi, ps, psis)
            if abs(float(dp_m[0])) <= G1_DS_MAX_STAGGER_X and abs(float(dp_m[1])) >= G1_MIN_LATERAL_Y + 0.025:
                sw_mode = MODE_LEFT_SWING if swing_foot == FOOT_LEFT else MODE_RIGHT_SWING
                p_cl, y_cl = clamp_u1_local_np(sw_mode, dp_m, float(dpsi_m))
                pw_c, psiw_c = local_to_world_pose_np(p_cl, y_cl, ps, psis)
                candidates.insert(0, (pw_c, float(psiw_c)))

        t_candidates = (0.42, 0.36, 0.32) if phi_c <= 0.10 else (0.42,)
        for cand_pos, cand_yaw in candidates:
            if not check_step_kinematics(
                float(ps[0]),
                float(ps[1]),
                psis,
                stance_foot,
                float(cand_pos[0]),
                float(cand_pos[1]),
                cand_yaw,
                swing_foot,
            ):
                continue

            mid_pair = 0.5 * (ps[:2] + cand_pos[:2])
            for t_close in t_candidates:
                dt_rem_c = max(0.0, (1.0 - phi_c) * t_close)
                if phi_c > 0.0:
                    sw_dist = math.hypot(float(cand_pos[0] - p_sw_cur[0]), float(cand_pos[1] - p_sw_cur[1]))
                    if sw_dist > self.cfg.v_swing_max * max(dt_rem_c, 0.02) + 1e-6:
                        continue

                if dt_rem_c > 1e-3:
                    b_c = math.exp(self.cfg.omega_0 * dt_rem_c)
                    bm1_c = max(b_c - 1.0, 1e-6)
                    xi_nom_c = ps[:2] + b_c * (xi - ps[:2])
                    err_c = rot2d_np(-psis) @ ((xi_nom_c - mid_pair) / bm1_c)
                    dr_c = rot2d_np(psis) @ np.array(
                        [
                            float(np.clip(err_c[0], -_SOLE_COP_HALF_LEN, _SOLE_COP_HALF_LEN)),
                            float(np.clip(err_c[1], -_SOLE_COP_HALF_WID, _SOLE_COP_HALF_WID)),
                        ],
                        dtype=np.float64,
                    )
                    xi_td_c = xi_nom_c - bm1_c * dr_c
                else:
                    xi_td_c = xi.copy()

                if stance_foot == FOOT_LEFT:
                    zmp_td = dual_foot_zmp_margin(ps[:2], psis, cand_pos[:2], cand_yaw, xi_td_c)
                else:
                    zmp_td = dual_foot_zmp_margin(cand_pos[:2], cand_yaw, ps[:2], psis, xi_td_c)
                if zmp_td < 0.0:
                    continue

                if obstacles:
                    ok_obs, _ = check_dual_envelope_collision(
                        float(ps[0]),
                        float(ps[1]),
                        float(p_sw_cur[0]),
                        float(p_sw_cur[1]),
                        float(cand_pos[0]),
                        float(cand_pos[1]),
                        t_now,
                        max(0.02, dt_rem_c),
                        self.cfg.ds_dwell_stop_s,
                        obstacles,
                    )
                    if not ok_obs:
                        continue

                close_s1 = FootstepTarget(
                    foot=swing_foot,
                    pos=np.array([float(cand_pos[0]), float(cand_pos[1]), float(ps[2])], dtype=np.float64),
                    yaw=cand_yaw,
                    step_duration=t_close,
                    ds_duration=self.cfg.ds_dwell_stop_s,
                    is_stop=True,
                    t_start=t_now,
                    t_end=t_now + dt_rem_c + self.cfg.ds_dwell_stop_s,
                )
                close_s2 = FootstepTarget(
                    foot=stance_foot,
                    pos=ps.copy(),
                    yaw=psis,
                    step_duration=0.32,
                    ds_duration=self.cfg.ds_dwell_stop_s,
                    is_stop=True,
                    t_start=close_s1.t_end,
                    t_end=close_s1.t_end + 0.32 + self.cfg.ds_dwell_stop_s,
                )
                return [close_s1, close_s2]
        return None

    def _build_terminal_docking_refs(
        self,
        stance_foot: int,
        ps: np.ndarray,
        psis: float,
        goal_L: tuple[np.ndarray, float],
        goal_R: tuple[np.ndarray, float],
        *,
        t_now: float,
        phi_c: float,
        xi: np.ndarray,
        same_active_step: bool,
        t_cur_step: float,
    ) -> list[FootstepTarget]:
        """Build a kinematically valid 4-step docking chain converging directly onto ``(goal_L, goal_R)``."""
        cur_foot = int(stance_foot)
        cur_pos = ps.copy()
        cur_yaw = float(psis)
        ground_z = float(ps[2])
        t_acc = float(t_now)
        out: list[FootstepTarget] = []
        stop_pos_tol = max(self.cfg.pos_stop_tol, 0.06)
        stop_yaw_tol = max(self.cfg.yaw_stop_tol, math.radians(8.0))
        reached_both = False

        for k in range(SAMPLER_HORIZON_STEPS):
            nxt_foot = 1 - cur_foot
            tgt_pos, tgt_yaw = goal_L if nxt_foot == FOOT_LEFT else goal_R
            dp_raw, dpsi_raw = world_to_local_pose_np(tgt_pos, float(tgt_yaw), cur_pos, cur_yaw)
            # Keep a +2.5 cm lateral anti-crossover buffer inside docking references so
            # real-robot / MuJoCo landing jitter never grazes the 0.15 m crossover boundary.
            min_lat_dock = G1_MIN_LATERAL_Y + 0.025
            if nxt_foot == FOOT_LEFT and dp_raw[1] < min_lat_dock:
                dp_raw = dp_raw.copy()
                dp_raw[1] = min_lat_dock
            elif nxt_foot == FOOT_RIGHT and dp_raw[1] > -min_lat_dock:
                dp_raw = dp_raw.copy()
                dp_raw[1] = -min_lat_dock
            step_mode = MODE_LEFT_SWING if nxt_foot == FOOT_LEFT else MODE_RIGHT_SWING
            dp_cl, dpsi_cl = clamp_u1_local_np(step_mode, dp_raw, float(dpsi_raw))
            nxt_pos, nxt_yaw = local_to_world_pose_np(dp_cl, dpsi_cl, cur_pos, cur_yaw)
            nxt_pos[2] = ground_z

            # Determine whether the dual-foot pair (cur_pos, nxt_pos) reaches the terminal pair
            cur_goal_pos, cur_goal_yaw = goal_L if cur_foot == FOOT_LEFT else goal_R
            e_cur = math.hypot(float(cur_pos[0] - cur_goal_pos[0]), float(cur_pos[1] - cur_goal_pos[1]))
            e_nxt = math.hypot(float(nxt_pos[0] - tgt_pos[0]), float(nxt_pos[1] - tgt_pos[1]))
            y_cur = abs(float(wrap_to_pi_np(cur_yaw - float(cur_goal_yaw))))
            y_nxt = abs(float(wrap_to_pi_np(float(nxt_yaw) - float(tgt_yaw))))
            if e_cur <= stop_pos_tol and e_nxt <= stop_pos_tol and y_cur <= stop_yaw_tol and y_nxt <= stop_yaw_tol:
                reached_both = True

            if k == 0 and same_active_step:
                tk = float(np.clip(t_cur_step, G1_STEP_T_MIN, G1_STEP_T_MAX))
            elif k == 0 and phi_c <= 0.10:
                tk = self._adjust_capturable_t1(0.42, stance_foot, ps, psis, xi, phi_c)
            else:
                tk = 0.42

            is_stop_k = bool(reached_both)
            ds_k = self.cfg.ds_dwell_stop_s if is_stop_k else self.cfg.ds_dwell_default_s
            dt_sw = max(0.02, (1.0 - phi_c) * tk) if k == 0 else tk
            t_end = t_acc + dt_sw + ds_k
            out.append(
                FootstepTarget(
                    foot=nxt_foot,
                    pos=nxt_pos,
                    yaw=float(nxt_yaw),
                    step_duration=tk,
                    ds_duration=ds_k,
                    is_stop=is_stop_k,
                    t_start=t_acc,
                    t_end=t_end,
                )
            )
            cur_pos = nxt_pos
            cur_yaw = float(nxt_yaw)
            cur_foot = nxt_foot
            t_acc = t_end
        return out

    def _is_sampler_terminal_stalled(
        self,
        planned_steps: Sequence[FootstepTarget],
        pL3: np.ndarray,
        psiL: float,
        pR3: np.ndarray,
        psiR: float,
        ps: np.ndarray,
        psis: float,
        goal_L: tuple[np.ndarray, float],
        goal_R: tuple[np.ndarray, float],
    ) -> bool:
        """Detect when the sampler stops/stalls in the terminal dead zone short of ``(goal_L, goal_R)``."""
        if not planned_steps:
            return True
        end_xy = 0.5 * (goal_L[0][:2] + goal_R[0][:2])
        end_psi = float(wrap_to_pi_np(goal_L[1] + 0.5 * wrap_to_pi_np(goal_R[1] - goal_L[1])))
        mid_now = 0.5 * (pL3[:2] + pR3[:2])
        yaw_now = float(wrap_to_pi_np(psiL + 0.5 * wrap_to_pi_np(psiR - psiL)))
        err_now = math.hypot(float(mid_now[0] - end_xy[0]), float(mid_now[1] - end_xy[1]))
        yerr_now = abs(float(wrap_to_pi_np(yaw_now - end_psi)))
        need_pos = err_now > self.cfg.pos_stop_tol
        need_yaw = yerr_now > self.cfg.yaw_stop_tol
        if not (need_pos or need_yaw):
            return False

        s1 = planned_steps[0]
        mid_1 = 0.5 * (ps[:2] + s1.pos[:2])
        yaw_1 = float(wrap_to_pi_np(psis + 0.5 * wrap_to_pi_np(s1.yaw - psis)))
        err_1 = math.hypot(float(mid_1[0] - end_xy[0]), float(mid_1[1] - end_xy[1]))
        yerr_1 = abs(float(wrap_to_pi_np(yaw_1 - end_psi)))

        # Premature stop flag before actually reaching terminal tolerance
        if s1.is_stop and (err_1 > self.cfg.pos_stop_tol or yerr_1 > self.cfg.yaw_stop_tol):
            return True

        if len(planned_steps) >= 2:
            s2 = planned_steps[1]
            mid_2 = 0.5 * (s1.pos[:2] + s2.pos[:2])
            yaw_2 = float(wrap_to_pi_np(s1.yaw + 0.5 * wrap_to_pi_np(s2.yaw - s1.yaw)))
            err_2 = math.hypot(float(mid_2[0] - end_xy[0]), float(mid_2[1] - end_xy[1]))
            yerr_2 = abs(float(wrap_to_pi_np(yaw_2 - end_psi)))
            # If 2 steps already land inside terminal tolerance, no stall
            if err_2 <= self.cfg.pos_stop_tol and yerr_2 <= self.cfg.yaw_stop_tol:
                return False
            # Premature 2-step stop short of terminal tolerance
            if s2.is_stop and (err_2 > self.cfg.pos_stop_tol * 1.15 or yerr_2 > self.cfg.yaw_stop_tol * 1.15):
                return True
            if need_pos and err_1 >= err_now - 0.025 and err_2 >= err_now - 0.04:
                return True
            if not need_pos and need_yaw and yerr_1 >= yerr_now - 0.04 and yerr_2 >= yerr_now - 0.06:
                return True
        return False

    # ------------------------------------------------------------------ Stage 2 & 3 Helpers

    def _rollout_mode_scalars(
        self,
        steps_se2_m: np.ndarray,
        ps: np.ndarray,
        psis: float,
        *,
        is_u1_locked: bool,
        locked_step1: FootstepTarget | None,
        same_active_step: bool,
        t_cur_step: float,
        allow_step0_stop_dwell: bool,
    ) -> tuple[list[float], list[float], list[float], list[float], list[float], list[bool]]:
        """Fast allocation-free scalar rollout of mode ``(K, 6)`` -> ``(xs, ys, yaws, tks, ds_durs, stops)``."""
        k_len = int(steps_se2_m.shape[0])
        cx = float(ps[0])
        cy = float(ps[1])
        cyaw = float(psis)
        xs: list[float] = []
        ys: list[float] = []
        yaws: list[float] = []
        tks: list[float] = []
        ds_durs: list[float] = []
        stops: list[bool] = []
        ds_def = self.cfg.ds_dwell_default_s
        ds_stp = self.cfg.ds_dwell_stop_s
        stop_thr = self.cfg.stop_threshold

        for k in range(k_len):
            if k == 0 and is_u1_locked and locked_step1 is not None:
                nx = float(locked_step1.pos[0])
                ny = float(locked_step1.pos[1])
                nyaw = float(locked_step1.yaw)
                tk = float(locked_step1.step_duration)
                is_stp = bool(locked_step1.is_stop)
                ds_k = float(locked_step1.ds_duration)
            else:
                dx = float(steps_se2_m[k, 0])
                dy = float(steps_se2_m[k, 1])
                dpsi = math.atan2(float(steps_se2_m[k, 3]), float(steps_se2_m[k, 2]))
                tk = float(steps_se2_m[k, 4])
                if tk < G1_STEP_T_MIN:
                    tk = G1_STEP_T_MIN
                elif tk > G1_STEP_T_MAX:
                    tk = G1_STEP_T_MAX
                if k == 0 and same_active_step:
                    tk = float(np.clip(t_cur_step, G1_STEP_T_MIN, G1_STEP_T_MAX))
                c_y = math.cos(cyaw)
                s_y = math.sin(cyaw)
                nx = cx + c_y * dx - s_y * dy
                ny = cy + s_y * dx + c_y * dy
                raw_y = cyaw + dpsi
                nyaw = math.atan2(math.sin(raw_y), math.cos(raw_y))
                stop_k = float(steps_se2_m[k, 5]) >= stop_thr
                is_stp = bool(stop_k and allow_step0_stop_dwell) if k == 0 else stop_k
                ds_k = ds_stp if is_stp else ds_def

            xs.append(nx)
            ys.append(ny)
            yaws.append(nyaw)
            tks.append(tk)
            ds_durs.append(ds_k)
            stops.append(is_stp)
            cx, cy, cyaw = nx, ny, nyaw
        return xs, ys, yaws, tks, ds_durs, stops

    @staticmethod
    def _scalars_to_world_targets(
        xs: list[float],
        ys: list[float],
        yaws: list[float],
        tks: list[float],
        ds_durs: list[float],
        stops: list[bool],
        stance_foot: int,
        ground_z: float,
        t_now: float,
        phi_c: float,
    ) -> list[FootstepTarget]:
        """Materialize ``FootstepTarget`` list from rolled-out scalars (only for tried modes)."""
        cur_foot = int(stance_foot)
        t_acc = float(t_now)
        out: list[FootstepTarget] = []
        for k in range(len(xs)):
            nxt_foot = 1 - cur_foot
            dt_sw = max(0.02, (1.0 - phi_c) * tks[k]) if k == 0 else tks[k]
            t_end = t_acc + dt_sw + ds_durs[k]
            out.append(
                FootstepTarget(
                    foot=nxt_foot,
                    pos=np.array([xs[k], ys[k], ground_z], dtype=np.float64),
                    yaw=yaws[k],
                    step_duration=tks[k],
                    ds_duration=ds_durs[k],
                    is_stop=stops[k],
                    t_start=t_acc,
                    t_end=t_end,
                )
            )
            cur_foot = nxt_foot
            t_acc = t_end
        return out

    def _score_modes_landability(
        self,
        obs_core_29: np.ndarray,
        steps_se2: np.ndarray,
        *,
        is_ds_exit: bool,
        first_swing_is_left: bool,
        q_legs: np.ndarray | None,
        dq_legs: np.ndarray | None,
        xi_contact: np.ndarray,
    ) -> tuple[np.ndarray | None, float]:
        """Run single batched ``B = M_mode`` :class:`NumpyLandabilityHead` call."""
        if self.landability is None:
            return None, 0.0
        t0 = time.perf_counter()
        n_modes, k_len, _ = steps_se2.shape
        buf = self._land_buf
        if buf.shape[0] != n_modes:
            buf = np.zeros((n_modes, LANDABILITY_INPUT_DIM), dtype=np.float32)
            self._land_buf = buf

        ql = (
            _DEFAULT_STAND_Q_LEGS_F32
            if q_legs is None
            else np.asarray(q_legs, dtype=np.float32).reshape(LANDABILITY_LEG_JOINT_DIM)
        )
        dql = (
            _ZERO_LEGS_F32
            if dq_legs is None
            else np.asarray(dq_legs, dtype=np.float32).reshape(LANDABILITY_LEG_JOINT_DIM)
        )

        if is_ds_exit:
            for m in range(n_modes):
                t1_m = float(steps_se2[m, 0, 4])
                buf[m, :LANDABILITY_OBS_CORE_DIM] = _anchor_landability_obs_core_ds_exit_np(
                    obs_core_29, first_swing_is_left, t1_m
                )
        else:
            buf[:, :LANDABILITY_OBS_CORE_DIM] = obs_core_29

        buf[:, 29:41] = ql
        buf[:, 41:53] = dql
        buf[:, 53:59] = xi_contact

        # Pack query [59:71]: [u1(4), T_1, stop_1, u2(4), stop_2, has_u2]
        buf[:, 59:63] = steps_se2[:, 0, 0:4]  # dx1, dy1, cos1, sin1
        buf[:, 63] = steps_se2[:, 0, 4]      # T_1
        stop1 = steps_se2[:, 0, 5]
        buf[:, 64] = stop1
        if k_len >= 2:
            has_u2 = (stop1 < np.float32(0.5)).astype(np.float32)
            buf[:, 65:69] = steps_se2[:, 1, 0:4] * has_u2[:, None]
            buf[:, 69] = steps_se2[:, 1, 5] * has_u2 + (np.float32(1.0) - has_u2)
            buf[:, 70] = has_u2
        else:
            buf[:, 65:69] = np.float32(0.0)
            buf[:, 69] = np.float32(1.0)
            buf[:, 70] = np.float32(0.0)

        pred = self.landability.predict(buf)  # (M_mode, 8)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return pred, elapsed_ms

    @staticmethod
    def _compute_mode_path_error_xy(
        xs: Sequence[float],
        ys: Sequence[float],
        ps: np.ndarray,
        psis: float,
        path_wp: np.ndarray,
    ) -> float:
        """Fast scalar mean local midpoint distance to ``path_waypoints (N, 6)`` in ``F_stance``."""
        c_st = math.cos(psis)
        s_st = math.sin(psis)
        px0, py0 = float(ps[0]), float(ps[1])
        wp_x = path_wp[:, 0]
        wp_y = path_wp[:, 1]
        n_wp = wp_x.shape[0]

        prev_x, prev_y = 0.0, 0.0
        err_sum = 0.0
        k_len = len(xs)
        for k in range(k_len):
            dxw = xs[k] - px0
            dyw = ys[k] - py0
            lx = c_st * dxw + s_st * dyw
            ly = -s_st * dxw + c_st * dyw
            mx = 0.5 * (prev_x + lx)
            my = 0.5 * (prev_y + ly)
            best_d2 = float("inf")
            for i in range(n_wp):
                ddx = float(wp_x[i]) - mx
                ddy = float(wp_y[i]) - my
                d2 = ddx * ddx + ddy * ddy
                best_d2 = min(best_d2, d2)
            err_sum += math.sqrt(best_d2)
            prev_x, prev_y = lx, ly
        return err_sum / max(k_len, 1)

    def _rank_sampler_modes(
        self,
        mode_rollouts: list[tuple[list[float], list[float], list[float], list[float], list[float], list[bool]]],
        pi_probs: np.ndarray,
        land_pred: np.ndarray | None,
        mode_obs_clear: list[bool],
        mode_min_clr: list[float],
        ps: np.ndarray,
        psis: float,
        path_wp: np.ndarray,
        has_blocking_obs: bool,
        primary_obs_local_xy: tuple[float, float] | None,
        *,
        prefer_bypass_over_stop: bool = False,
    ) -> tuple[list[int], list[float]]:
        """Rank modes ``1 -> 2 -> 3`` prioritizing collision-free + high ``P(feasible)`` + bypass progress."""
        n_modes = len(mode_rollouts)
        cfg = self.cfg
        c_st = math.cos(psis)
        s_st = math.sin(psis)
        px0, py0 = float(ps[0]), float(ps[1])

        keys: list[tuple[int, int, int, float, int]] = []
        mode_sides: list[float] = [0.0] * n_modes
        for m in range(n_modes):
            xs_m, ys_m = mode_rollouts[m][0], mode_rollouts[m][1]
            stops_m = mode_rollouts[m][5]
            is_stop_mode = any(stops_m[:3])
            clear_tier = 1 if mode_obs_clear[m] else 0
            progress_tier = (0 if is_stop_mode else 1) if prefer_bypass_over_stop else 1
            score = cfg.rank_w_pi_prob * float(pi_probs[m])

            if land_pred is not None:
                p_feas = float(land_pred[m, 0])
                e_xy = float(land_pred[m, 1])
                tilt = float(land_pred[m, 3])
                slip = float(land_pred[m, 4])
                p_fall = float(land_pred[m, 7])
                safe_tier = int(
                    p_feas >= cfg.landability_p_thresh
                    and tilt <= cfg.landability_max_tilt_rad
                    and p_fall <= cfg.landability_max_p_fall
                )
                margin_pen = (
                    max(0.0, tilt / max(cfg.landability_max_tilt_rad, 1e-3) - 0.85)
                    + max(0.0, p_fall / max(cfg.landability_max_p_fall, 1e-3) - 0.50)
                    + 0.35 * (e_xy / 0.05)
                    + 0.25 * (slip / 0.04)
                )
                score += cfg.rank_w_p_feasible * p_feas - cfg.rank_w_margin_penalty * margin_pen
            else:
                safe_tier = 1

            if self._obstacles:
                clr_m = float(mode_min_clr[m])
                clr_val = min(clr_m, 0.35)
                score += cfg.rank_w_obs_clear * clr_val
                # Prefer modes that also clear the real-biped pelvis-sway buffer (avoid grazing 0.32 m cylinder)
                if cfg.obs_safety_margin_m > 0.0 and clr_m >= cfg.obs_safety_margin_m:
                    score += 0.45

            path_err = self._compute_mode_path_error_xy(xs_m, ys_m, ps, psis, path_wp)
            w_pe = 0.20 * cfg.rank_w_path_err if has_blocking_obs else cfg.rank_w_path_err
            score -= w_pe * path_err

            if has_blocking_obs and primary_obs_local_xy is not None and xs_m and not is_stop_mode:
                dxw = xs_m[-1] - px0
                dyw = ys_m[-1] - py0
                ly_end = -s_st * dxw + c_st * dyw
                side_val = ly_end - primary_obs_local_xy[1]
                if abs(side_val) >= 0.14:
                    mode_sides[m] = 1.0 if side_val >= 0.0 else -1.0
                    if self._prev_bypass_side != 0.0 and mode_sides[m] == self._prev_bypass_side:
                        score += 0.30

            keys.append((clear_tier, safe_tier, progress_tier, score, -m))

        ranked = sorted(range(n_modes), key=lambda idx: keys[idx], reverse=True)
        return ranked, mode_sides

    def _adjust_capturable_t1(
        self,
        t1_nom: float,
        stance_foot: int,
        ps: np.ndarray,
        psis: float,
        xi: np.ndarray,
        phi_c: float,
    ) -> float:
        """Shorten initial step duration ``T_1`` inside ``[0.30, t1_nom]`` when point-foot LIPM diverges laterally/longitudinally.

        Preserves ``t1_nom`` unchanged whenever the predicted touchdown DCM is already inside
        G1's alternating-leg capture region (all normal mid-walk steps). Only shortens ``T_1``
        at step start (``phi <= 0.10``, unlocked) — e.g. exiting symmetric DS-stop — so
        ``DCMFootstepQP`` solves on the first pass instead of hitting SLSQP/capture-stop.
        """
        t1 = float(np.clip(t1_nom, G1_STEP_T_MIN, G1_STEP_T_MAX))
        rem_frac = max(1.0 - float(np.clip(phi_c, 0.0, 1.0)), 0.10)
        c_s = math.cos(psis)
        s_s = math.sin(psis)
        dx_w = float(xi[0]) - float(ps[0])
        dy_w = float(xi[1]) - float(ps[1])
        xi_lx = c_s * dx_w + s_s * dy_w
        xi_ly = -s_s * dx_w + c_s * dy_w
        sign_y = 1.0 if (1 - stance_foot) == FOOT_LEFT else -1.0

        t1_cap = t1
        omega_rem = self.cfg.omega_0 * rem_frac
        b_cur = math.exp(omega_rem * t1)

        lat_eff = sign_y * xi_ly - _SOLE_COP_HALF_WID
        lat_max_td = 0.295
        if lat_eff > 1e-4 and (_SOLE_COP_HALF_WID + b_cur * lat_eff) > lat_max_td:
            ratio = max(1.0, (lat_max_td - _SOLE_COP_HALF_WID) / lat_eff)
            t1_cap = min(t1_cap, math.log(ratio) / omega_rem)

        fwd_eff = xi_lx - _SOLE_COP_HALF_LEN
        fwd_max_td = G1_MAX_DX_FWD - 0.04
        if fwd_eff > 1e-4 and (_SOLE_COP_HALF_LEN + b_cur * fwd_eff) > fwd_max_td:
            ratio = max(1.0, (fwd_max_td - _SOLE_COP_HALF_LEN) / fwd_eff)
            t1_cap = min(t1_cap, math.log(ratio) / omega_rem)

        bwd_eff = -xi_lx - _SOLE_COP_HALF_LEN
        bwd_max_td = G1_MAX_DX_BWD - 0.04
        if bwd_eff > 1e-4 and (_SOLE_COP_HALF_LEN + b_cur * bwd_eff) > bwd_max_td:
            ratio = max(1.0, (bwd_max_td - _SOLE_COP_HALF_LEN) / bwd_eff)
            t1_cap = min(t1_cap, math.log(ratio) / omega_rem)

        if t1_cap >= t1 - 1e-6:
            return t1
        t1_clamped = float(np.clip(t1_cap, G1_STEP_T_MIN, t1))
        if self.cfg.quantize_duration:
            ticks = max(15, min(27, math.floor(t1_clamped / 0.02 + 1e-9)))
            return float(ticks * 0.02)
        return t1_clamped

    def _build_padded_obstacles(self, p_mid_xy: np.ndarray, t_now: float) -> list[DynamicObstacleTube]:
        """Return obstacle list with soft-capped pelvis-sway safety buffer (avoiding double-padding ``sigma_v``)."""
        margin = float(self.cfg.obs_safety_margin_m)
        if not self._obstacles or margin <= 0.0:
            return self._obstacles
        padded: list[DynamicObstacleTube] = []
        for ob in self._obstacles:
            # Obstacles with sigma_v > 0 already inflate linearly over the 1.5-2.0 s horizon;
            # subtract existing uncertainty growth so moving obstacles are not over-inflated.
            target_pad = max(0.0, margin - 3.0 * float(ob.sigma_v))
            cur_clr = float(ob.signed_distance(p_mid_xy, t_now, clearance=G1_UPPER_BODY_RADIUS))
            pad = min(target_pad, max(0.0, cur_clr - 0.015))
            if pad > 1e-4:
                padded.append(
                    DynamicObstacleTube(
                        pos_xy=ob.pos_xy,
                        vel_xy=ob.vel_xy,
                        radius=ob.radius + pad,
                        sigma_v=ob.sigma_v,
                        t0=ob.t0,
                        height=ob.height,
                        obs_id=ob.obs_id,
                    )
                )
            else:
                padded.append(ob)
        return padded

    def _solve_qp_with_cop_retry(
        self,
        stance_foot: int,
        ps: np.ndarray,
        psis: float,
        xi: np.ndarray,
        ref_steps: Sequence[FootstepTarget],
        *,
        t_now: float,
        phi_c: float,
        locked_step1: FootstepTarget | None,
        p_sw_cur: np.ndarray,
        t_cur_step: float,
        is_u1_locked: bool,
        verify_obstacles: bool = True,
        obstacles_override: list[DynamicObstacleTube] | None = None,
    ) -> tuple[DCMQPResult, bool, float]:
        """Solve ``DCMFootstepQP`` with bounded finite-sole ankle-CoP retry and dual-envelope check."""
        t0 = time.perf_counter()
        obs_active = self._obstacles if obstacles_override is None else obstacles_override
        xi_td1, eq_x, eq_y, alpha_cop_1 = _predict_xi_td1_for_qp(
            ps,
            psis,
            xi,
            ref_steps,
            phi=phi_c,
            locked_step1=locked_step1,
            t_cur_step=t_cur_step,
            n_steps=self.qp.n_steps,
            omega_0=self.cfg.omega_0,
        )
        qp_res = self.qp.solve(
            stance_foot,
            ps,
            psis,
            xi_td1,
            list(ref_steps),
            obstacles=obs_active,
            t_now=t_now,
            phi=phi_c,
            locked_step1=locked_step1,
            v_swing_max=self.cfg.v_swing_max,
            p_swing_cur=p_sw_cur,
        )
        if qp_res.used_capture_stop and ref_steps:
            ref0 = locked_step1 if (locked_step1 is not None and is_u1_locked) else ref_steps[0]
            c1_r = math.cos(float(ref0.yaw))
            s1_r = math.sin(float(ref0.yaw))
            dx_td = float(xi_td1[0]) - eq_x
            dy_td = float(xi_td1[1]) - eq_y
            dr1_lx = min(_SOLE_COP_HALF_LEN, max(-_SOLE_COP_HALF_LEN, (c1_r * dx_td + s1_r * dy_td) / alpha_cop_1))
            dr1_ly = min(_SOLE_COP_HALF_WID, max(-_SOLE_COP_HALF_WID, (-s1_r * dx_td + c1_r * dy_td) / alpha_cop_1))
            xi_td_cop = np.array(
                [
                    float(xi_td1[0]) - alpha_cop_1 * (c1_r * dr1_lx - s1_r * dr1_ly),
                    float(xi_td1[1]) - alpha_cop_1 * (s1_r * dr1_lx + c1_r * dr1_ly),
                ],
                dtype=np.float64,
            )
            qp_retry = self.qp.solve(
                stance_foot,
                ps,
                psis,
                xi_td_cop,
                list(ref_steps),
                obstacles=obs_active,
                t_now=t_now,
                phi=phi_c,
                locked_step1=locked_step1,
                v_swing_max=self.cfg.v_swing_max,
                p_swing_cur=p_sw_cur,
            )
            if qp_retry.feasible and not qp_retry.used_capture_stop:
                qp_res = qp_retry

        valid = bool(qp_res.feasible and not qp_res.used_capture_stop)
        if valid and verify_obstacles and obs_active:
            obs_ok, _ = _check_world_steps_dual_envelope(
                qp_res.steps,
                ps,
                p_sw_cur,
                obs_active,
                t_now=t_now,
                phi=phi_c,
                is_u1_locked=is_u1_locked,
            )
            if not obs_ok:
                valid = False

        elapsed_ms = (time.perf_counter() - t0) * 1e3
        return qp_res, valid, elapsed_ms

    # ------------------------------------------------------------------ Stage 4 A* Seeds

    def _build_astar_seeds(
        self,
        path_wp: np.ndarray,
        obs_tubes: np.ndarray,
        ps: np.ndarray,
        psis: float,
        stance_foot: int,
        goal_L: tuple[np.ndarray, float],
        goal_R: tuple[np.ndarray, float],
        *,
        path_lat_err: float = 0.0,
    ) -> list[LookaheadGoalPair]:
        """Build ordered lookahead / bilateral-bypass goal-pair seeds for Stage 4 A*."""
        if self._path is None or self._direct_goal_pair is not None or self._obj_goal_lio is not None:
            mid = 0.5 * (goal_L[0][:2] + goal_R[0][:2])
            yaw = float(wrap_to_pi_np(goal_L[1] + 0.5 * wrap_to_pi_np(goal_R[1] - goal_L[1])))
            return [
                LookaheadGoalPair(
                    p_left=goal_L[0].copy(),
                    psi_left=float(goal_L[1]),
                    p_right=goal_R[0].copy(),
                    psi_right=float(goal_R[1]),
                    center_xy=mid,
                    yaw=yaw,
                    tangent_xy=np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64),
                    v_ref=0.0,
                    is_stop_goal=True,
                    is_terminal=True,
                    is_inplace_turn=False,
                    lookahead_dist_m=float(math.hypot(float(mid[0] - ps[0]), float(mid[1] - ps[1]))),
                    lateral_offset_m=0.0,
                )
            ]

        wp64 = path_wp.astype(np.float64)
        blocking = detect_blocking_obstacles_np(wp64, obs_tubes, t0=0.0)
        if not blocking:
            nom = extract_lookahead_goal_pair_np(
                wp64,
                lookahead_dist_m=float(self.cfg.astar_lookahead_m),
                origin_xy=ps[:2],
                origin_yaw=psis,
                z=float(ps[2]),
            )
            # Post-obstacle / severe-OOD-drift rejoin: once all obstacles (if any) are strictly
            # behind the torso envelope (ox_local < -(r + G1_UPPER_BODY_RADIUS)) and the robot is
            # far off-path laterally (> 0.34 m post-obstacle, or > 0.55 m severe ice slip on
            # obstacle-free curves), aim intermediate lookahead heading toward the rejoin center
            # to walk diagonally forward back onto the path instead of slow sideways strafing.
            dx_g = float(nom.center_xy[0] - ps[0])
            dy_g = float(nom.center_xy[1] - ps[1])
            dist_g = math.hypot(dx_g, dy_g)
            if self._obstacles:
                obs_clear_for_rejoin = True
                for j in range(obs_tubes.shape[0]):
                    if obs_tubes[j, 6] > 0.5:
                        r_env_j = float(obs_tubes[j, 4]) + G1_UPPER_BODY_RADIUS
                        if float(obs_tubes[j, 0]) >= -r_env_j:
                            obs_clear_for_rejoin = False
                            break
                rejoin_lat_thresh = 0.34
                rejoin_dist_thresh = 0.42
                rejoin_ang_max = math.radians(105.0)
            else:
                obs_clear_for_rejoin = True
                rejoin_lat_thresh = 0.55
                rejoin_dist_thresh = 0.50
                rejoin_ang_max = math.radians(85.0)
            if obs_clear_for_rejoin and path_lat_err > rejoin_lat_thresh and dist_g > rejoin_dist_thresh:
                bearing = math.atan2(dy_g, dx_g)
                lat_angle = float(wrap_to_pi_np(bearing - nom.yaw))
                if abs(lat_angle) > math.radians(18.0) and abs(lat_angle) < rejoin_ang_max:
                    rejoin_yaw = float(
                        wrap_to_pi_np(nom.yaw + float(np.clip(0.80 * lat_angle, -0.85, 0.85)))
                    )
                    p_l_r, psi_l_r, p_r_r, psi_r_r = expand_pose_to_foot_pair_np(
                        nom.center_xy, rejoin_yaw, z=float(ps[2])
                    )
                    nom = LookaheadGoalPair(
                        p_left=p_l_r,
                        psi_left=float(psi_l_r),
                        p_right=p_r_r,
                        psi_right=float(psi_r_r),
                        center_xy=nom.center_xy.copy(),
                        yaw=rejoin_yaw,
                        tangent_xy=nom.tangent_xy.copy(),
                        v_ref=nom.v_ref,
                        is_stop_goal=nom.is_stop_goal,
                        is_terminal=nom.is_terminal,
                        is_inplace_turn=nom.is_inplace_turn,
                        lookahead_dist_m=nom.lookahead_dist_m,
                        lateral_offset_m=nom.lateral_offset_m,
                        homotopy=nom.homotopy,
                    )
            return [nom]

        raw_seeds = generate_bypass_goal_pairs_np(
            wp64,
            obs_tubes,
            lookahead_dist_m=float(self.cfg.astar_lookahead_m),
            origin_xy=ps[:2],
            origin_yaw=psis,
            z=float(ps[2]),
            include_stop_seed=True,
            blocking_info=blocking,
        )
        # Try the wider/clearer bypass side first (respecting continuity hysteresis, or open swing side on tie)
        blk0 = blocking[0]
        if self._prev_bypass_side != 0.0:
            prefer_left = self._prev_bypass_side > 0.0
        elif abs(blk0.signed_lateral_m) > 0.04:
            prefer_left = blk0.signed_lateral_m < 0.0
        else:
            prefer_left = (1 - stance_foot) == FOOT_LEFT
        first_h = HOMOTOPY_LEFT if prefer_left else HOMOTOPY_RIGHT
        second_h = HOMOTOPY_RIGHT if prefer_left else HOMOTOPY_LEFT

        ordered: list[LookaheadGoalPair] = []
        used_idx: set[int] = set()
        for h_code in (first_h, second_h):
            for idx, s in enumerate(raw_seeds):
                if idx not in used_idx and s.homotopy == h_code:
                    ordered.append(s)
                    used_idx.add(idx)
        for idx, s in enumerate(raw_seeds):
            if idx not in used_idx:
                ordered.append(s)
                used_idx.add(idx)
        return ordered

    # ------------------------------------------------------------------ Canonical DS-Stop Helper

    def _emit_ds_stop_plan(
        self,
        pL3: np.ndarray,
        psiL: float,
        pR3: np.ndarray,
        psiR: float,
        xi: np.ndarray,
        *,
        anchor_source: str,
        ds_canonical_u2: bool,
        path_s: float,
        path_progress: float,
        path_lat_err: float,
        path_yaw_err: float,
        t0_wall: float,
    ) -> FootstepPlan:
        """Emit canonical ``MODE_DS_STOP`` plan anchored at live Right-foot pose (design doc §5.6 ``L3``)."""
        self._in_ds_stop = True
        self.target_lock.reset()
        self._locked_u1_local = None
        self._locked_stop1 = False
        self._last_mode = MODE_DS_STOP

        stance_L = FootstepTarget(
            foot=FOOT_LEFT,
            pos=pL3.copy(),
            yaw=psiL,
            step_duration=0.0,
            ds_duration=self.cfg.ds_dwell_stop_s,
            is_stop=True,
        )
        # Anchor u_1 to LIVE right foot pose (obs_state[6:11] in F_L), NOT nominal (0, -0.24)
        hold_R = FootstepTarget(
            foot=FOOT_RIGHT,
            pos=pR3.copy(),
            yaw=psiR,
            step_duration=0.0,
            ds_duration=self.cfg.ds_dwell_stop_s,
            is_stop=True,
        )
        hold_L = FootstepTarget(
            foot=FOOT_LEFT,
            pos=pL3.copy(),
            yaw=psiL,
            step_duration=0.0,
            ds_duration=self.cfg.ds_dwell_stop_s,
            is_stop=True,
        )
        g_step = encode_g_step_np(
            MODE_DS_STOP,
            pL3,
            psiL,
            pR3,
            psiR,
            phi=1.0,
            T_1=0.0,
            p_u2=None if ds_canonical_u2 else pL3,
            psi_u2=None if ds_canonical_u2 else psiL,
            stop_flag_2=1.0,
            T_rem=0.0,
            ds_canonical_u2=ds_canonical_u2,
        )
        total_ms = (time.perf_counter() - t0_wall) * 1e3
        diag = HybridPlanDiagnostics(
            fallback_tier=HYBRID_TIER_DS_STOP,
            selected_mode=None,
            p_feasible=None,
            mode_p_feasible=(0.0, 0.0, 0.0),
            mode_obs_clear=(True, True, True),
            mode_ranking=(),
            mode_min_clearance_m=(10.0, 10.0, 10.0),
            total_ms=total_ms,
            path_s=path_s,
            path_progress=path_progress,
            path_lat_err=path_lat_err,
            path_yaw_err=path_yaw_err,
            replanned=False,
            u1_locked=True,
            qp_feasible=True,
        )
        self._record_diagnostics(diag)
        plan = FootstepPlan(
            mode=MODE_DS_STOP,
            stance_foot=stance_L,
            steps=[hold_R, hold_L],
            phi=1.0,
            t_rem=0.0,
            xi_0=xi.copy(),
            xi_traj=xi[None, :].copy(),
            g_step=g_step,
            qp_feasible=True,
            used_capture_stop=False,
            mid_swing_frozen=True,
            anchor_source=anchor_source,
            solve_time_ms=total_ms,
        )
        plan.diagnostics = diag  # type: ignore[attr-defined]
        return plan

    # ------------------------------------------------------------------ Main Closed-Loop Entry Point

    def plan_step(
        self,
        mode: int | str,
        p_left: np.ndarray,
        psi_left: float,
        p_right: np.ndarray,
        psi_right: float,
        *,
        # Standard HierarchicalFootstepPlanner kwargs
        phi: float = 0.0,
        xi_dcm: np.ndarray | None = None,
        com_pos_xy: np.ndarray | None = None,
        com_vel_xy: np.ndarray | None = None,
        t_now: float = 0.0,
        p_swing_est: np.ndarray | None = None,
        vis_obj_rel_stance: tuple[np.ndarray, float] | None = None,
        vis_obj_world: tuple[np.ndarray, float] | None = None,
        vis_valid: bool | None = None,
        fk_step_delta: tuple[np.ndarray, float] | None = None,
        obstacles: list[DynamicObstacleTube] | None = None,
        step_id: int | None = None,
        force_astar: bool = False,
        ds_canonical_u2: bool = False,
        # Extended Hybrid Planner kwargs (optional with clean in-distribution defaults)
        q_legs: np.ndarray | None = None,
        dq_legs: np.ndarray | None = None,
        pelvis_pos_local: np.ndarray | None = None,
        pelvis_yaw_local: float | None = None,
        v_com_local: np.ndarray | None = None,
        swing_vel_local: np.ndarray | None = None,
        proj_grav_b: np.ndarray | None = None,
        ang_vel_b: np.ndarray | None = None,
        xi_contact_hat: np.ndarray | None = None,
        active_u1_local: np.ndarray | None = None,
        active_u1_yaw: float | None = None,
        active_stop_1: float | bool | None = None,
        active_t1_dur: float | None = None,
        exit_ds: bool = False,
        force_replan: bool = False,
    ) -> FootstepPlan:
        """Execute one hybrid planning cycle and emit :class:`FootstepPlan` + canonical ``17-D g_step``."""
        t0_wall = time.perf_counter()
        req_mode = parse_mode(mode)
        pL3 = _as_pos3(p_left)
        pR3 = _as_pos3(p_right)
        psiL = float(wrap_to_pi_np(psi_left))
        psiR = float(wrap_to_pi_np(psi_right))
        phi_c = float(np.clip(phi, 0.0, 1.0))

        if obstacles is not None:
            self._obstacles = list(obstacles)

        # Estimate world DCM capture point xi_0
        if xi_dcm is not None:
            xi = np.asarray(xi_dcm, dtype=np.float64)[:2].copy()
        elif com_pos_xy is not None and com_vel_xy is not None:
            xi = (
                np.asarray(com_pos_xy, dtype=np.float64)[:2]
                + np.asarray(com_vel_xy, dtype=np.float64)[:2] / self.cfg.omega_0
            )
        else:
            xi = 0.5 * (pL3[:2] + pR3[:2])

        # Compute horizontal velocity magnitude if available (for terminal arrival check)
        v_com_mag: float | None = None
        if v_com_local is not None:
            vc = np.asarray(v_com_local, dtype=np.float64).reshape(-1)
            v_com_mag = float(math.hypot(float(vc[0]), float(vc[1])))
        elif com_vel_xy is not None:
            cv = np.asarray(com_vel_xy, dtype=np.float64).reshape(-1)
            v_com_mag = float(math.hypot(float(cv[0]), float(cv[1])))

        # Update monotonic SE2Path cursor & path tracking metrics
        mid_xy = 0.5 * (pL3[:2] + pR3[:2])
        mid_yaw = float(wrap_to_pi_np(psiL + 0.5 * wrap_to_pi_np(psiR - psiL)))
        path_s, path_progress, path_lat_err, path_yaw_err = self._update_path_cursor(mid_xy, mid_yaw, commit=True)

        # Update optional HybridGoalAnchor (when set_manipulation_goal was used)
        anchor_source = "se2_path" if self._path is not None else "direct"
        if self._obj_goal_lio is not None:
            st_f_tmp = FOOT_RIGHT if req_mode == MODE_LEFT_SWING else FOOT_LEFT
            ps_tmp = pR3 if st_f_tmp == FOOT_RIGHT else pL3
            psis_tmp = psiR if st_f_tmp == FOOT_RIGHT else psiL
            est_dist = math.hypot(float(self._obj_goal_lio[0][0] - ps_tmp[0]), float(self._obj_goal_lio[0][1] - ps_tmp[1]))
            est_time = max(0.0, (est_dist - self.anchor.standoff_nominal) / 0.45)
            anc: AnchorState = self.anchor.update(
                ps_tmp,
                psis_tmp,
                st_f_tmp,
                self._obj_goal_lio[0],
                self._obj_goal_lio[1],
                vis_obj_rel_stance=vis_obj_rel_stance,
                vis_obj_world=vis_obj_world,
                vis_valid=vis_valid,
                fk_step_delta=fk_step_delta,
                time_to_goal=est_time,
                obstacles=self._obstacles,
                t_eval=t_now,
            )
            self._terminal_stance = anc.terminal_stance
            goal_L = (anc.terminal_stance.p_left, float(anc.terminal_stance.psi_left))
            goal_R = (anc.terminal_stance.p_right, float(anc.terminal_stance.psi_right))
            anchor_source = anc.source
        elif self._direct_goal_pair is not None:
            goal_L = (self._direct_goal_pair[0], self._direct_goal_pair[1])
            goal_R = (self._direct_goal_pair[2], self._direct_goal_pair[3])
        elif self._path_terminal_pair is not None:
            goal_L = (self._path_terminal_pair[0], self._path_terminal_pair[1])
            goal_R = (self._path_terminal_pair[2], self._path_terminal_pair[3])
        else:
            goal_L = (pL3.copy(), psiL)
            goal_R = (pR3.copy(), psiR)

        # ------------------------------------------------------------------ 0. Terminal / DS-Stop Handling (L3)
        at_terminal = self._is_at_terminal_goal(pL3, psiL, pR3, psiR, xi, goal_L, goal_R, v_com_mag=v_com_mag)
        if req_mode == MODE_DS_STOP and (not exit_ds or at_terminal):
            return self._emit_ds_stop_plan(
                pL3,
                psiL,
                pR3,
                psiR,
                xi,
                anchor_source=anchor_source,
                ds_canonical_u2=ds_canonical_u2,
                path_s=path_s,
                path_progress=path_progress,
                path_lat_err=path_lat_err,
                path_yaw_err=path_yaw_err,
                t0_wall=t0_wall,
            )
        if req_mode != MODE_DS_STOP and at_terminal and (phi_c <= 0.08 or phi_c >= 0.95):
            return self._emit_ds_stop_plan(
                pL3,
                psiL,
                pR3,
                psiR,
                xi,
                anchor_source=anchor_source,
                ds_canonical_u2=ds_canonical_u2,
                path_s=path_s,
                path_progress=path_progress,
                path_lat_err=path_lat_err,
                path_yaw_err=path_yaw_err,
                t0_wall=t0_wall,
            )

        self._in_ds_stop = False
        is_ds_exit = req_mode == MODE_DS_STOP and exit_ds

        # ------------------------------------------------------------------ 1. Resolve Active Frame & Step-1 Hard Lock
        sampler_ms = 0.0
        landability_ms = 0.0
        qp_ms = 0.0
        astar_ms = 0.0
        xi_c_f32 = self._sanitize_xi_contact(xi_contact_hat)

        ds_decoded: DecodedSamplerOutput | None = None
        ds_obs_core: np.ndarray | None = None
        ds_first_swing_is_left = False

        if is_ds_exit:
            # Build DS-stop obs in F_L with live Right foot pose in obs_state[6:11]
            path_wp_l, obs_tubes_l = self._build_local_path_and_obs(
                pL3, psiL, path_s, t_now, self._obstacles, goal_L, goal_R
            )
            if self.use_sampler and self.sampler is not None and not force_astar:
                obs34_ds = self._build_obs_state_34(
                    MODE_DS_STOP,
                    1.0,
                    0.0,
                    pL3,
                    psiL,
                    pR3,
                    psiR,
                    xi,
                    com_pos_xy=com_pos_xy,
                    com_vel_xy=com_vel_xy,
                    pelvis_pos_local=pelvis_pos_local,
                    pelvis_yaw_local=pelvis_yaw_local,
                    v_com_local=v_com_local,
                    swing_vel_local=swing_vel_local,
                    proj_grav_b=proj_grav_b,
                    ang_vel_b=ang_vel_b,
                )
                ds_obs_core = extract_landability_obs_core_np(obs34_ds)
                xi_in = xi_c_f32 if self.sampler.use_contact_xi else None
                t_s0 = time.perf_counter()
                ds_decoded = self.sampler.predict(
                    obs34_ds,
                    path_wp_l,
                    obs_tubes_l,
                    xi_contact=xi_in,
                    quantize_duration=self.cfg.quantize_duration,
                    project_kinematics=True,
                    enforce_u1_lock=False,
                    stop_threshold=self.cfg.stop_threshold,
                )
                sampler_ms += (time.perf_counter() - t_s0) * 1e3
                ds_first_swing_is_left = bool(ds_decoded.first_swing_is_left)
            else:
                p_r_in_l, _ = world_to_local_pose_np(pR3, psiR, pL3, psiL)
                ds_first_swing_is_left = (
                    choose_ds_first_swing_is_left_np(path_wp_l.astype(np.float64), p_right_in_left=p_r_in_l) >= 0.5
                )

            eff_mode = MODE_LEFT_SWING if ds_first_swing_is_left else MODE_RIGHT_SWING
            phi_eff = 0.0
        else:
            eff_mode = req_mode
            phi_eff = phi_c

        if eff_mode == MODE_LEFT_SWING:
            stance_foot = FOOT_RIGHT
            ps, psis = pR3, psiR
            psw, psisw = pL3, psiL
        else:
            stance_foot = FOOT_LEFT
            ps, psis = pL3, psiL
            psw, psisw = pR3, psiR
        expected_swing = 1 - stance_foot

        # Check step continuity & step-1 zero-drift hard lock for phi > 0.65
        same_active_step = (
            not is_ds_exit
            and self._locked_u1_local is not None
            and self._last_mode == eff_mode
            and self._last_stance_foot == stance_foot
            and (step_id is None or self._last_step_id is None or step_id == self._last_step_id)
            and phi_eff >= self._last_phi - 0.25
        )
        is_u1_locked = (not is_ds_exit) and (phi_eff > self.cfg.phi_retarget_max)

        # If caller jumps straight into phi > 0.65 with explicit active_u1_*, lock onto it with zero drift
        if is_u1_locked and not same_active_step and active_u1_local is not None:
            au = np.asarray(active_u1_local, dtype=np.float64).reshape(-1)
            if au.size == 5:
                u1_loc = np.array([float(au[0]), float(au[1]), float(au[2])], dtype=np.float64)
                u1_yaw = (
                    float(wrap_to_pi_np(active_u1_yaw))
                    if active_u1_yaw is not None
                    else math.atan2(float(au[4]), float(au[3]))
                )
            elif au.size in (2, 3):
                u1_loc = np.array([float(au[0]), float(au[1]), float(au[2]) if au.size == 3 else 0.0], dtype=np.float64)
                u1_yaw = 0.0 if active_u1_yaw is None else float(wrap_to_pi_np(active_u1_yaw))
            else:
                raise ValueError(f"Expected active_u1_local len 2, 3, or 5, got shape {au.shape}.")
            t1_init = (
                float(np.clip(float(active_t1_dur), G1_STEP_T_MIN, G1_STEP_T_MAX))
                if active_t1_dur is not None and float(active_t1_dur) > 0.0
                else 0.42
            )
            stop1_init = False if active_stop_1 is None else bool(float(active_stop_1) >= 0.5)
            self._locked_u1_local = u1_loc.copy()
            self._locked_u1_yaw = u1_yaw
            self._locked_t1 = t1_init
            self._locked_stop1 = stop1_init
            self.target_lock.update_local(eff_mode, u1_loc, u1_yaw, phi_eff, t1_init, step_id=step_id)
            same_active_step = True

        # Active step duration T_1
        if same_active_step:
            t_cur_step = self._locked_t1
        elif active_t1_dur is not None and float(active_t1_dur) > 0.0:
            t_cur_step = float(np.clip(float(active_t1_dur), G1_STEP_T_MIN, G1_STEP_T_MAX))
        elif self._cached_ref_steps and self._cached_ref_steps[0].foot == expected_swing:
            t_cur_step = float(np.clip(self._cached_ref_steps[0].step_duration, G1_STEP_T_MIN, G1_STEP_T_MAX))
        else:
            t_cur_step = 0.42

        # Reconstruct world locked_step1 when phi > 0.65
        locked_step1: FootstepTarget | None = None
        if is_u1_locked and self._locked_u1_local is not None:
            pw_lock, psiw_lock = local_to_world_pose_np(
                self._locked_u1_local,
                self._locked_u1_yaw,
                ps,
                psis,
            )
            pw_lock[2] = float(ps[2])
            locked_step1 = FootstepTarget(
                foot=expected_swing,
                pos=pw_lock,
                yaw=float(psiw_lock),
                step_duration=self._locked_t1,
                ds_duration=self.cfg.ds_dwell_stop_s if self._locked_stop1 else self.cfg.ds_dwell_default_s,
                is_stop=self._locked_stop1,
            )

        # Estimate current swing foot world position for reachability / collision checks
        if p_swing_est is not None:
            p_sw_cur = _as_pos3(p_swing_est, default_z=float(ps[2]))
        elif same_active_step and self.target_lock.locked_u1_local is not None:
            sw_loc = self.target_lock.estimate_swing_pos_local(phi_eff)
            p_sw_cur, _ = local_to_world_pose_np(sw_loc, 0.0, ps, psis)
        else:
            p_sw_cur = psw.copy()

        # ------------------------------------------------------------------ 2. Terminal Closing Snap Check
        closing_steps = self._try_closing_snap(
            stance_foot,
            ps,
            psis,
            p_sw_cur,
            xi,
            goal_L,
            goal_R,
            t_now=t_now,
            phi_c=phi_eff,
            is_u1_locked=is_u1_locked,
            obstacles=self._obstacles,
        )
        if closing_steps is not None:
            return self._finalize_swing_plan(
                eff_mode=eff_mode,
                stance_foot=stance_foot,
                ps=ps,
                psis=psis,
                psw=psw,
                p_swing_est=p_swing_est,
                xi=xi,
                phi_c=phi_eff,
                planned_steps=closing_steps,
                xi_traj=np.vstack([xi, xi]),
                qp_feasible=True,
                used_capture_stop=False,
                tier=HYBRID_TIER_CLOSING_SNAP,
                selected_mode=None,
                p_feasible=None,
                mode_p_feasible=(0.0, 0.0, 0.0),
                mode_obs_clear=(True, True, True),
                mode_ranking=(),
                mode_min_clr=(10.0, 10.0, 10.0),
                sampler_ms=sampler_ms,
                landability_ms=landability_ms,
                qp_ms=qp_ms,
                astar_ms=astar_ms,
                path_s=path_s,
                path_progress=path_progress,
                path_lat_err=path_lat_err,
                path_yaw_err=path_yaw_err,
                replanned=True,
                is_u1_locked=is_u1_locked,
                same_active_step=same_active_step,
                step_id=step_id,
                anchor_source=anchor_source,
                ds_canonical_u2=ds_canonical_u2,
                t0_wall=t0_wall,
            )

        # ------------------------------------------------------------------ 3. Replan Cadence (~12.5 Hz + Touchdown)
        if self.cfg.async_astar and not self.use_sampler and not force_astar:
            self._harvest_astar_async(stance_foot)
            if (
                self._cached_ref_steps
                and self._cached_ref_steps[0].foot != expected_swing
                and len(self._cached_ref_steps) >= 2
                and self._cached_ref_steps[1].foot == expected_swing
            ):
                self._cached_ref_steps = self._cached_ref_steps[1:]
                self._cached_astar_steps = list(self._cached_ref_steps)

        is_new_step = (
            is_ds_exit
            or self._last_stance_foot is None
            or stance_foot != self._last_stance_foot
            or self._last_mode != eff_mode
            or (step_id is not None and self._last_step_id is not None and step_id != self._last_step_id)
            or phi_eff < self._last_phi - 0.25
            or phi_eff <= 1e-6
        )
        time_due = (
            (t_now - self._last_replan_time) >= (self.cfg.replan_period_s - 1e-9)
            or t_now < self._last_replan_time - 1e-9
        )
        need_replan = (
            force_replan
            or force_astar
            or is_new_step
            or time_due
            or not self._cached_ref_steps
            or self._cached_ref_steps[0].foot != expected_swing
        )

        # Build soft-capped pelvis-sway safety-padded obstacle view for active QP/A* planning
        obs_plan = self._build_padded_obstacles(mid_xy, t_now) if self._obstacles else self._obstacles

        # Fast intermediate tick (< 0.08 s mid-step): run QP on cached horizon without re-running Sampler/A*
        if not need_replan:
            qp_refs = list(self._cached_ref_steps)
            if same_active_step and qp_refs and abs(qp_refs[0].step_duration - t_cur_step) > 1e-9:
                qp_refs = [s.copy() for s in qp_refs]
                qp_refs[0].step_duration = t_cur_step
            qp_res, qp_ok, dt_qp = self._solve_qp_with_cop_retry(
                stance_foot,
                ps,
                psis,
                xi,
                qp_refs,
                t_now=t_now,
                phi_c=phi_eff,
                locked_step1=locked_step1,
                p_sw_cur=p_sw_cur,
                t_cur_step=t_cur_step,
                is_u1_locked=is_u1_locked,
                obstacles_override=obs_plan,
            )
            qp_ms += dt_qp
            if qp_ok:
                return self._finalize_swing_plan(
                    eff_mode=eff_mode,
                    stance_foot=stance_foot,
                    ps=ps,
                    psis=psis,
                    psw=psw,
                    p_swing_est=p_swing_est,
                    xi=xi,
                    phi_c=phi_eff,
                    planned_steps=[s.copy() for s in qp_res.steps],
                    xi_traj=qp_res.xi_traj,
                    qp_feasible=True,
                    used_capture_stop=False,
                    tier=HYBRID_TIER_CACHED_QP,
                    selected_mode=self._cached_selected_mode,
                    p_feasible=self._cached_p_feasible,
                    mode_p_feasible=self._cached_mode_p_feasible,
                    mode_obs_clear=self._cached_mode_obs_clear,
                    mode_ranking=self._cached_mode_ranking,
                    mode_min_clr=self._cached_mode_min_clr,
                    sampler_ms=0.0,
                    landability_ms=0.0,
                    qp_ms=qp_ms,
                    astar_ms=0.0,
                    path_s=path_s,
                    path_progress=path_progress,
                    path_lat_err=path_lat_err,
                    path_yaw_err=path_yaw_err,
                    replanned=False,
                    is_u1_locked=is_u1_locked,
                    same_active_step=same_active_step,
                    step_id=step_id,
                    anchor_source=anchor_source,
                    ds_canonical_u2=ds_canonical_u2,
                    t0_wall=t0_wall,
                )
            # Cached QP failed (e.g. sudden perturbation/obstacle): immediately promote to full replan!
            need_replan = True

        # ------------------------------------------------------------------ 4. Full Replan: Build Local Inputs
        # Encode obs_plan (soft-capped pelvis-sway buffer) so Stage 1 Sampler, Stage 3 QP,
        # and Stage 4 A* all plan against the exact same obstacle clearance envelope.
        path_wp, obs_tubes = self._build_local_path_and_obs(
            ps, psis, path_s, t_now, obs_plan, goal_L, goal_R
        )

        # Determine whether near a stop region (terminal knot, mid-stop plateau, or blocking obstacle)
        has_near_terminal = bool(np.any(path_wp[:5, 5] > 0.5)) or (self._path is None)
        has_near_low_v = bool(np.any(path_wp[:4, 4] <= 0.05))
        if self._obstacles:
            has_blocking, has_static_blocking, primary_obs_local_xy = _fast_detect_near_blocking_local(
                path_wp, obs_tubes
            )
        else:
            has_blocking, has_static_blocking, primary_obs_local_xy = False, False, None
        prefer_bypass_over_stop = bool(has_static_blocking and not has_near_terminal and not has_near_low_v)
        allow_step0_stop_dwell = bool(has_near_terminal or has_near_low_v or (has_blocking and not has_static_blocking))

        selected_mode: int | None = None
        p_feasible_sel: float | None = None
        mode_p_feasible_t: tuple[float, float, float] = (0.0, 0.0, 0.0)
        mode_obs_clear_t: tuple[bool, bool, bool] = (True, True, True)
        mode_ranking_t: tuple[int, ...] = ()
        mode_min_clr_t: tuple[float, float, float] = (10.0, 10.0, 10.0)

        planned_steps: list[FootstepTarget] | None = None
        xi_traj_out: np.ndarray | None = None
        tier_out: str = HYBRID_TIER_CAPTURE_STOP
        qp_feasible_out = False
        used_capture_stop_out = True
        stalled_sampler_backup: tuple[list[FootstepTarget], np.ndarray, int, float | None] | None = None

        # ------------------------------------------------------------------ Stage 1-3: Sampler -> Landability -> QP
        if self.use_sampler and self.sampler is not None and not force_astar:
            if is_ds_exit and ds_decoded is not None and ds_obs_core is not None:
                decoded = ds_decoded
                obs_core_29 = ds_obs_core
            else:
                obs34 = self._build_obs_state_34(
                    eff_mode,
                    phi_eff,
                    t_cur_step,
                    ps,
                    psis,
                    p_sw_cur,
                    psisw,
                    xi,
                    com_pos_xy=com_pos_xy,
                    com_vel_xy=com_vel_xy,
                    pelvis_pos_local=pelvis_pos_local,
                    pelvis_yaw_local=pelvis_yaw_local,
                    v_com_local=v_com_local,
                    swing_vel_local=swing_vel_local,
                    proj_grav_b=proj_grav_b,
                    ang_vel_b=ang_vel_b,
                    active_u1_local=self._locked_u1_local if is_u1_locked else active_u1_local,
                    active_u1_yaw=self._locked_u1_yaw if is_u1_locked else active_u1_yaw,
                )
                obs_core_29 = extract_landability_obs_core_np(obs34)
                if self.sampler.use_contact_xi:
                    self._obs40_buf[:SAMPLER_OBS_STATE_DIM] = obs34
                    self._obs40_buf[SAMPLER_OBS_STATE_DIM:] = xi_c_f32
                    obs_in = self._obs40_buf
                else:
                    obs_in = obs34
                t_s0 = time.perf_counter()
                decoded = self.sampler.predict(
                    obs_in,
                    path_wp,
                    obs_tubes,
                    quantize_duration=self.cfg.quantize_duration,
                    project_kinematics=True,
                    enforce_u1_lock=True,
                    phi=phi_eff,
                    active_t1=self._locked_t1 if is_u1_locked else t_cur_step,
                    active_stop1=float(self._locked_stop1) if is_u1_locked else (
                        0.0 if active_stop_1 is None else float(bool(active_stop_1))
                    ),
                    stop_threshold=self.cfg.stop_threshold,
                )
                sampler_ms += (time.perf_counter() - t_s0) * 1e3

            # Stage 2a: Verify / project kinematics (skip redundant check for built-in NumpyFootstepSampler)
            if type(self.sampler) is NumpyFootstepSampler:
                steps_se2 = decoded.steps_se2
            else:
                steps_se2 = _check_and_project_decoded_steps(decoded, is_u1_locked=is_u1_locked)
            n_modes = int(steps_se2.shape[0])

            # Stage 2b: Fast scalar rollout + dual-envelope obstacle clearance across all modes
            mode_rollouts: list[tuple[list[float], list[float], list[float], list[float], list[float], list[bool]]] = []
            mode_obs_clear: list[bool] = []
            mode_min_clr: list[float] = []
            ps_x, ps_y = float(ps[0]), float(ps[1])
            sw_x, sw_y = float(p_sw_cur[0]), float(p_sw_cur[1])
            for m in range(n_modes):
                roll_m = self._rollout_mode_scalars(
                    steps_se2[m],
                    ps,
                    psis,
                    is_u1_locked=is_u1_locked,
                    locked_step1=locked_step1,
                    same_active_step=same_active_step,
                    t_cur_step=t_cur_step,
                    allow_step0_stop_dwell=allow_step0_stop_dwell,
                )
                mode_rollouts.append(roll_m)
                if self._obstacles:
                    ok_m, clr_m = _check_chain_xy_dual_envelope(
                        roll_m[0],
                        roll_m[1],
                        roll_m[3],
                        roll_m[4],
                        ps_x,
                        ps_y,
                        sw_x,
                        sw_y,
                        self._obstacles,
                        t_now=t_now,
                        phi=phi_eff,
                        is_u1_locked=is_u1_locked,
                    )
                    mode_obs_clear.append(ok_m)
                    mode_min_clr.append(clr_m)
                else:
                    mode_obs_clear.append(True)
                    mode_min_clr.append(10.0)

            # Stage 2c: Batched B = 3 NumpyLandabilityHead scoring & mode ranking 1 -> 2 -> 3
            land_pred, dt_land = self._score_modes_landability(
                obs_core_29,
                steps_se2,
                is_ds_exit=is_ds_exit,
                first_swing_is_left=ds_first_swing_is_left,
                q_legs=q_legs,
                dq_legs=dq_legs,
                xi_contact=xi_c_f32,
            )
            landability_ms += dt_land

            ranked_modes, mode_sides = self._rank_sampler_modes(
                mode_rollouts,
                decoded.pi_probs,
                land_pred,
                mode_obs_clear,
                mode_min_clr,
                ps,
                psis,
                path_wp,
                has_blocking,
                primary_obs_local_xy,
                prefer_bypass_over_stop=prefer_bypass_over_stop,
            )

            mode_ranking_t = tuple(ranked_modes)
            mode_obs_clear_t = (
                bool(mode_obs_clear[0]) if n_modes > 0 else True,
                bool(mode_obs_clear[1]) if n_modes > 1 else True,
                bool(mode_obs_clear[2]) if n_modes > 2 else True,
            )
            mode_min_clr_t = (
                float(mode_min_clr[0]) if n_modes > 0 else 10.0,
                float(mode_min_clr[1]) if n_modes > 1 else 10.0,
                float(mode_min_clr[2]) if n_modes > 2 else 10.0,
            )
            if land_pred is not None:
                mode_p_feasible_t = (
                    float(land_pred[0, 0]) if n_modes > 0 else 0.0,
                    float(land_pred[1, 0]) if n_modes > 1 else 0.0,
                    float(land_pred[2, 0]) if n_modes > 2 else 0.0,
                )

            # Stage 3: Sequential DCM-DCBF QP over ranked modes m_0, m_1, m_2 (lazy FootstepTarget materialization)
            ground_z = float(ps[2])
            for m in ranked_modes:
                rm = mode_rollouts[m]
                cand_refs = self._scalars_to_world_targets(
                    rm[0], rm[1], rm[2], rm[3], rm[4], rm[5], stance_foot, ground_z, t_now, phi_eff
                )
                t_step_m = t_cur_step if same_active_step else float(cand_refs[0].step_duration)
                if not is_u1_locked and not same_active_step and phi_eff <= 0.10:
                    t_adj = self._adjust_capturable_t1(t_step_m, stance_foot, ps, psis, xi, phi_eff)
                    if abs(t_adj - t_step_m) > 1e-6:
                        cand_refs[0].step_duration = t_adj
                        t_step_m = t_adj
                qp_res, qp_ok, dt_qp = self._solve_qp_with_cop_retry(
                    stance_foot,
                    ps,
                    psis,
                    xi,
                    cand_refs,
                    t_now=t_now,
                    phi_c=phi_eff,
                    locked_step1=locked_step1,
                    p_sw_cur=p_sw_cur,
                    t_cur_step=t_step_m,
                    is_u1_locked=is_u1_locked,
                    obstacles_override=obs_plan,
                )
                qp_ms += dt_qp
                if qp_ok:
                    pf_m = float(land_pred[m, 0]) if land_pred is not None else None
                    # Never permanently deadlock in front of a static obstacle on a stop-in-place mode,
                    # a raw-colliding DCBF-squashed mode, or a zero-progress mode when Stage-4 A* can
                    # compute a clean collision-free bypass; stash as safe backup if A* fails.
                    if prefer_bypass_over_stop and not is_u1_locked:
                        is_stop_m = any(rm[5][:3])
                        if len(qp_res.steps) >= 2:
                            m2_xy = 0.5 * (qp_res.steps[0].pos[:2] + qp_res.steps[1].pos[:2])
                        else:
                            m2_xy = 0.5 * (ps[:2] + qp_res.steps[0].pos[:2])
                        disp_m = math.hypot(float(m2_xy[0] - mid_xy[0]), float(m2_xy[1] - mid_xy[1]))
                        if is_stop_m or (not mode_obs_clear[m]) or disp_m < 0.14:
                            if stalled_sampler_backup is None:
                                stalled_sampler_backup = (
                                    [s.copy() for s in qp_res.steps],
                                    qp_res.xi_traj,
                                    int(m),
                                    pf_m,
                                )
                            continue
                    planned_steps = [s.copy() for s in qp_res.steps]
                    xi_traj_out = qp_res.xi_traj
                    tier_out = HYBRID_TIER_SAMPLER_QP
                    qp_feasible_out = True
                    used_capture_stop_out = False
                    selected_mode = int(m)
                    p_feasible_sel = pf_m
                    self._cached_ref_steps = [s.copy() for s in planned_steps]
                    if has_blocking:
                        if mode_sides[m] != 0.0:
                            self._prev_bypass_side = mode_sides[m]
                    else:
                        self._prev_bypass_side = 0.0
                    break

            in_terminal_zone = (
                self._path is None
                or float(self._path.s_end - path_s) <= max(self.cfg.closing_snap_dist_m, 0.45)
            )

            # Post-obstacle / severe-OOD-drift rejoin safeguard (mid-path only): once all obstacles
            # (if any) are strictly behind the torso envelope (ox_local < -(r + G1_UPPER_BODY_RADIUS))
            # and the robot is far off-path laterally (> 0.38 m post-obstacle, or > 0.55 m severe ice
            # slip on obstacle-free curves), if the neural sampler walks parallel instead of curving
            # back, promote to Stage-4 A* rejoin (keeping sampler as backup).
            ood_rejoin_thresh = 0.38 if self._obstacles else 0.55
            if (
                planned_steps is not None
                and self._path is not None
                and not in_terminal_zone
                and not has_blocking
                and not is_u1_locked
                and path_lat_err > ood_rejoin_thresh
                and len(planned_steps) >= 2
            ):
                all_obs_behind = True
                if self._obstacles:
                    for j in range(obs_tubes.shape[0]):
                        if obs_tubes[j, 6] > 0.5:
                            r_env_j = float(obs_tubes[j, 4]) + G1_UPPER_BODY_RADIUS
                            if float(obs_tubes[j, 0]) >= -r_env_j:
                                all_obs_behind = False
                                break
                if all_obs_behind:
                    m2_lat_xy = 0.5 * (planned_steps[0].pos[:2] + planned_steps[1].pos[:2])
                    _, lat_after_2, _ = project_cursor_onto_path_np(
                        m2_lat_xy,
                        self._path.xy,
                        path_s=self._path.s,
                        s_min=path_s,
                        s_max=min(self._path.s_end, path_s + self.cfg.cursor_search_ahead_m),
                    )
                    if lat_after_2 > path_lat_err - 0.06:
                        if stalled_sampler_backup is None and selected_mode is not None and xi_traj_out is not None:
                            stalled_sampler_backup = (planned_steps, xi_traj_out, selected_mode, p_feasible_sel)
                        planned_steps = None

            # Terminal docking dead-zone safeguard: if sampler stalls short of terminal endpoint
            # (e.g. emits stop_1=True or stops closing lateral error near s_end), dock via
            # QP-verified terminal chain (up to 0.85 m when clear of blocking obstacles),
            # falling back to Stage-4 A* if blocked or if QP cannot reduce terminal error.
            if (
                planned_steps is not None
                and in_terminal_zone
                and not is_u1_locked
                and not at_terminal
                and self._is_sampler_terminal_stalled(
                    planned_steps, pL3, psiL, pR3, psiR, ps, psis, goal_L, goal_R
                )
            ):
                end_xy_t = 0.5 * (goal_L[0][:2] + goal_R[0][:2])
                end_psi_t = float(wrap_to_pi_np(goal_L[1] + 0.5 * wrap_to_pi_np(goal_R[1] - goal_L[1])))
                err_now_t = math.hypot(float(mid_xy[0] - end_xy_t[0]), float(mid_xy[1] - end_xy_t[1]))
                yerr_now_t = abs(float(wrap_to_pi_np(mid_yaw - end_psi_t)))
                if err_now_t > 0.85 or has_blocking:
                    # Very far off-path or obstacle still blocking: let Stage-4 A* navigate first.
                    if stalled_sampler_backup is None and selected_mode is not None and xi_traj_out is not None:
                        stalled_sampler_backup = (planned_steps, xi_traj_out, selected_mode, p_feasible_sel)
                    planned_steps = None
                else:
                    dock_refs = self._build_terminal_docking_refs(
                        stance_foot,
                        ps,
                        psis,
                        goal_L,
                        goal_R,
                        t_now=t_now,
                        phi_c=phi_eff,
                        xi=xi,
                        same_active_step=same_active_step,
                        t_cur_step=t_cur_step,
                    )
                    t_step_d = t_cur_step if same_active_step else float(dock_refs[0].step_duration)
                    qp_d, qp_d_ok, dt_qp_d = self._solve_qp_with_cop_retry(
                        stance_foot,
                        ps,
                        psis,
                        xi,
                        dock_refs,
                        t_now=t_now,
                        phi_c=phi_eff,
                        locked_step1=locked_step1,
                        p_sw_cur=p_sw_cur,
                        t_cur_step=t_step_d,
                        is_u1_locked=is_u1_locked,
                        obstacles_override=obs_plan,
                    )
                    qp_ms += dt_qp_d
                    dock_improves = False
                    if qp_d_ok and qp_d.steps:
                        ds1 = qp_d.steps[0]
                        dm1 = 0.5 * (ps[:2] + ds1.pos[:2])
                        err_d1 = math.hypot(float(dm1[0] - end_xy_t[0]), float(dm1[1] - end_xy_t[1]))
                        if len(qp_d.steps) >= 2:
                            ds2 = qp_d.steps[1]
                            dm2 = 0.5 * (ds1.pos[:2] + ds2.pos[:2])
                            dy2 = float(wrap_to_pi_np(ds1.yaw + 0.5 * wrap_to_pi_np(ds2.yaw - ds1.yaw)))
                        else:
                            dm2 = dm1
                            dy2 = float(wrap_to_pi_np(psis + 0.5 * wrap_to_pi_np(ds1.yaw - psis)))
                        err_d2 = math.hypot(float(dm2[0] - end_xy_t[0]), float(dm2[1] - end_xy_t[1]))
                        yerr_d2 = abs(float(wrap_to_pi_np(dy2 - end_psi_t)))
                        dock_improves = bool(
                            err_d1 <= self.cfg.pos_stop_tol
                            or err_d2 <= self.cfg.pos_stop_tol
                            or err_d2 < err_now_t - 0.015
                            or (err_now_t <= self.cfg.pos_stop_tol and yerr_d2 < yerr_now_t - 0.02)
                        )
                    if qp_d_ok and dock_improves:
                        planned_steps = [s.copy() for s in qp_d.steps]
                        xi_traj_out = qp_d.xi_traj
                        tier_out = HYBRID_TIER_CLOSING_SNAP
                        qp_feasible_out = True
                        used_capture_stop_out = False
                        selected_mode = None
                        p_feasible_sel = None
                        self._cached_ref_steps = [s.copy() for s in planned_steps]
                    else:
                        # Docking blocked or pushed away by DCM/ice: promote to Stage-4 A* (keep sampler backup)
                        if stalled_sampler_backup is None and selected_mode is not None and xi_traj_out is not None:
                            stalled_sampler_backup = (planned_steps, xi_traj_out, selected_mode, p_feasible_sel)
                        planned_steps = None

        # ------------------------------------------------------------------ Stage 4: Spatiotemporal A* Fallback / Baseline
        if planned_steps is None:
            obs_tubes_plan = obs_tubes
            seeds = self._build_astar_seeds(
                path_wp, obs_tubes_plan, ps, psis, stance_foot, goal_L, goal_R, path_lat_err=path_lat_err
            )
            use_async_cached = (
                self.cfg.async_astar
                and not self.use_sampler
                and not force_astar
                and self._cached_astar_steps
                and self._cached_astar_steps[0].foot == expected_swing
            )
            if use_async_cached:
                self._submit_astar_async(
                    stance_foot, ps, psis, psw, psisw, xi, seeds, t_now, phi_eff, locked_step1, p_sw_cur
                )
                self._last_astar_time = t_now
                t_step_a = t_cur_step if same_active_step else float(self._cached_astar_steps[0].step_duration)
                qp_res, qp_ok, dt_qp = self._solve_qp_with_cop_retry(
                    stance_foot,
                    ps,
                    psis,
                    xi,
                    self._cached_astar_steps,
                    t_now=t_now,
                    phi_c=phi_eff,
                    locked_step1=locked_step1,
                    p_sw_cur=p_sw_cur,
                    t_cur_step=t_step_a,
                    is_u1_locked=is_u1_locked,
                    obstacles_override=obs_plan,
                )
                qp_ms += dt_qp
                if qp_ok:
                    planned_steps = [s.copy() for s in qp_res.steps]
                    self._mark_astar_stop_flags(planned_steps, seeds[0], goal_L, goal_R, is_u1_locked)
                    xi_traj_out = qp_res.xi_traj
                    tier_out = HYBRID_TIER_ASTAR_QP
                    qp_feasible_out = True
                    used_capture_stop_out = False
                    self._cached_ref_steps = [s.copy() for s in planned_steps]

            if planned_steps is None:
                # Try pelvis-sway-padded obstacles first, then seamless fallback to unpadded obstacles if tight
                obs_passes: list[list[DynamicObstacleTube]] = (
                    [obs_plan, self._obstacles] if obs_plan is not self._obstacles else [self._obstacles]
                )
                for obs_cur in obs_passes:
                    if planned_steps is not None:
                        break
                    if obs_cur is obs_plan:
                        seeds_cur = seeds
                    else:
                        obs_tubes_raw = encode_obstacles_local_np(
                            obs_cur,
                            ps[:2],
                            psis,
                            t_query=float(t_now),
                            num_slots=int(obs_tubes.shape[0]),
                            max_range_m=self.cfg.obs_max_range_m,
                            dtype=np.float32,
                        )
                        seeds_cur = self._build_astar_seeds(
                            path_wp, obs_tubes_raw, ps, psis, stance_foot, goal_L, goal_R, path_lat_err=path_lat_err
                        )
                    bypass_seeds = [s for s in seeds_cur if s.homotopy in (HOMOTOPY_LEFT, HOMOTOPY_RIGHT)]
                    other_seeds = [s for s in seeds_cur if s.homotopy not in (HOMOTOPY_LEFT, HOMOTOPY_RIGHT)]
                    cand_runs: list[tuple[float, LookaheadGoalPair, list[FootstepTarget]]] = []

                    if len(bypass_seeds) >= 2:
                        mid0_xy = 0.5 * (ps[:2] + p_sw_cur[:2])
                        for seed in bypass_seeds:
                            t_a0 = time.perf_counter()
                            astar_res = self.astar.search(
                                stance_foot,
                                ps,
                                psis,
                                psw,
                                psisw,
                                xi,
                                seed.p_left,
                                seed.psi_left,
                                seed.p_right,
                                seed.psi_right,
                                obstacles=obs_cur,
                                t_start=t_now,
                                phi=phi_eff,
                                locked_step1=locked_step1,
                                v_swing_max=self.cfg.v_swing_max,
                                p_swing_cur=p_sw_cur,
                                min_steps=SAMPLER_HORIZON_STEPS,
                            )
                            astar_ms += (time.perf_counter() - t_a0) * 1e3
                            self._last_astar_time = t_now
                            if not astar_res.steps:
                                continue
                            st_list = astar_res.steps
                            end_mid = (
                                0.5 * (st_list[-2].pos[:2] + st_list[-1].pos[:2])
                                if len(st_list) >= 2
                                else st_list[-1].pos[:2]
                            )
                            d_start = math.hypot(
                                float(mid0_xy[0] - seed.center_xy[0]), float(mid0_xy[1] - seed.center_xy[1])
                            )
                            d_end = math.hypot(
                                float(end_mid[0] - seed.center_xy[0]), float(end_mid[1] - seed.center_xy[1])
                            )
                            prog = d_start - d_end
                            disp = math.hypot(float(end_mid[0] - mid0_xy[0]), float(end_mid[1] - mid0_xy[1]))
                            sc = prog + (0.60 if astar_res.reached_goal else 0.0)
                            if disp < 0.16:
                                sc -= 0.70
                            seed_side = 1.0 if seed.homotopy == HOMOTOPY_LEFT else -1.0
                            if self._prev_bypass_side != 0.0 and seed_side == self._prev_bypass_side and prog > 0.10:
                                sc += 0.25
                            cand_runs.append((sc, seed, [s.copy() for s in st_list]))
                        cand_runs.sort(key=lambda item: item[0], reverse=True)
                        ordered_eval: list[tuple[LookaheadGoalPair, list[FootstepTarget] | None]] = [
                            (sd, st) for _, sd, st in cand_runs
                        ]
                        ordered_eval.extend((sd, None) for sd in other_seeds)
                    else:
                        ordered_eval = [(sd, None) for sd in seeds_cur]

                    for seed, precomputed_steps in ordered_eval:
                        if precomputed_steps is None:
                            t_a0 = time.perf_counter()
                            astar_res = self.astar.search(
                                stance_foot,
                                ps,
                                psis,
                                psw,
                                psisw,
                                xi,
                                seed.p_left,
                                seed.psi_left,
                                seed.p_right,
                                seed.psi_right,
                                obstacles=obs_cur,
                                t_start=t_now,
                                phi=phi_eff,
                                locked_step1=locked_step1,
                                v_swing_max=self.cfg.v_swing_max,
                                p_swing_cur=p_sw_cur,
                                min_steps=SAMPLER_HORIZON_STEPS,
                            )
                            astar_ms += (time.perf_counter() - t_a0) * 1e3
                            self._last_astar_time = t_now
                            if not astar_res.steps:
                                continue
                            astar_refs = [s.copy() for s in astar_res.steps]
                        else:
                            astar_refs = precomputed_steps
                        if same_active_step and abs(astar_refs[0].step_duration - t_cur_step) > 1e-9:
                            astar_refs[0].step_duration = t_cur_step
                        t_step_a = t_cur_step if same_active_step else float(astar_refs[0].step_duration)
                        if not is_u1_locked and not same_active_step and phi_eff <= 0.10:
                            t_adj_a = self._adjust_capturable_t1(t_step_a, stance_foot, ps, psis, xi, phi_eff)
                            if abs(t_adj_a - t_step_a) > 1e-6:
                                astar_refs[0].step_duration = t_adj_a
                                t_step_a = t_adj_a
                        qp_res, qp_ok, dt_qp = self._solve_qp_with_cop_retry(
                            stance_foot,
                            ps,
                            psis,
                            xi,
                            astar_refs,
                            t_now=t_now,
                            phi_c=phi_eff,
                            locked_step1=locked_step1,
                            p_sw_cur=p_sw_cur,
                            t_cur_step=t_step_a,
                            is_u1_locked=is_u1_locked,
                            obstacles_override=obs_cur,
                        )
                        qp_ms += dt_qp
                        if qp_ok:
                            planned_steps = [s.copy() for s in qp_res.steps]
                            self._mark_astar_stop_flags(planned_steps, seed, goal_L, goal_R, is_u1_locked)
                            xi_traj_out = qp_res.xi_traj
                            tier_out = HYBRID_TIER_ASTAR_QP
                            qp_feasible_out = True
                            used_capture_stop_out = False
                            self._cached_astar_steps = [s.copy() for s in astar_refs]
                            self._cached_ref_steps = [s.copy() for s in planned_steps]
                            if seed.homotopy == HOMOTOPY_LEFT:
                                self._prev_bypass_side = 1.0
                            elif seed.homotopy == HOMOTOPY_RIGHT:
                                self._prev_bypass_side = -1.0
                            else:
                                self._prev_bypass_side = 0.0
                            if self.cfg.async_astar and not self.use_sampler:
                                self._submit_astar_async(
                                    stance_foot,
                                    ps,
                                    psis,
                                    psw,
                                    psisw,
                                    xi,
                                    seeds_cur,
                                    t_now,
                                    phi_eff,
                                    locked_step1,
                                    p_sw_cur,
                                )
                            break

        # Use safe dead-stop sampler backup before emergency capture-stop if Stage-4 A* failed
        if planned_steps is None and stalled_sampler_backup is not None:
            bk_steps, bk_xi, bk_m, bk_pf = stalled_sampler_backup
            planned_steps = bk_steps
            xi_traj_out = bk_xi
            tier_out = HYBRID_TIER_SAMPLER_QP
            qp_feasible_out = True
            used_capture_stop_out = False
            selected_mode = bk_m
            p_feasible_sel = bk_pf
            self._cached_ref_steps = [s.copy() for s in planned_steps]

        # ------------------------------------------------------------------ Stage 5: Emergency 2-Step Capture-Stop
        if planned_steps is None:
            dt_rem_fb = max(0.0, (1.0 - phi_eff) * t_cur_step)
            xi_td1_fb = ps[:2] + math.exp(self.cfg.omega_0 * dt_rem_fb) * (xi - ps[:2])
            fb_steps, fb_xi = compute_capture_stop_fallback(
                stance_foot,
                ps,
                psis,
                xi_td1_fb,
                obstacles=self._obstacles,
                t_now=t_now,
                phi=phi_eff,
                locked_step1=locked_step1,
                v_swing_max=self.cfg.v_swing_max,
                p_swing_cur=p_sw_cur,
                omega_0=self.cfg.omega_0,
            )
            planned_steps = fb_steps
            xi_traj_out = fb_xi
            tier_out = HYBRID_TIER_CAPTURE_STOP
            qp_feasible_out = False
            used_capture_stop_out = True
            self._cached_ref_steps = []

        # Cache metadata for intermediate ticks (< 0.08 s)
        self._last_replan_time = float(t_now)
        self._cached_selected_mode = selected_mode
        self._cached_p_feasible = p_feasible_sel
        self._cached_mode_p_feasible = mode_p_feasible_t
        self._cached_mode_obs_clear = mode_obs_clear_t
        self._cached_mode_ranking = mode_ranking_t
        self._cached_mode_min_clr = mode_min_clr_t

        assert xi_traj_out is not None
        return self._finalize_swing_plan(
            eff_mode=eff_mode,
            stance_foot=stance_foot,
            ps=ps,
            psis=psis,
            psw=psw,
            p_swing_est=p_swing_est,
            xi=xi,
            phi_c=phi_eff,
            planned_steps=planned_steps,
            xi_traj=xi_traj_out,
            qp_feasible=qp_feasible_out,
            used_capture_stop=used_capture_stop_out,
            tier=tier_out,
            selected_mode=selected_mode,
            p_feasible=p_feasible_sel,
            mode_p_feasible=mode_p_feasible_t,
            mode_obs_clear=mode_obs_clear_t,
            mode_ranking=mode_ranking_t,
            mode_min_clr=mode_min_clr_t,
            sampler_ms=sampler_ms,
            landability_ms=landability_ms,
            qp_ms=qp_ms,
            astar_ms=astar_ms,
            path_s=path_s,
            path_progress=path_progress,
            path_lat_err=path_lat_err,
            path_yaw_err=path_yaw_err,
            replanned=True,
            is_u1_locked=is_u1_locked,
            same_active_step=same_active_step,
            step_id=step_id,
            anchor_source=anchor_source,
            ds_canonical_u2=ds_canonical_u2,
            t0_wall=t0_wall,
        )

    @staticmethod
    def _mark_astar_stop_flags(
        planned_steps: list[FootstepTarget],
        seed: LookaheadGoalPair,
        goal_L: tuple[np.ndarray, float],
        goal_R: tuple[np.ndarray, float],
        is_u1_locked: bool,
    ) -> None:
        """Only mark ``is_stop`` on A* steps 1/2 when actually converging onto a stop goal."""
        if len(planned_steps) < 2:
            return
        if not is_u1_locked:
            planned_steps[0].is_stop = False
        if not seed.is_stop_goal:
            planned_steps[1].is_stop = False
            return
        s1, s2 = planned_steps[0], planned_steps[1]
        cand_L = (s1.pos, s1.yaw) if s1.foot == FOOT_LEFT else (s2.pos, s2.yaw)
        cand_R = (s1.pos, s1.yaw) if s1.foot == FOOT_RIGHT else (s2.pos, s2.yaw)
        ref_L = (seed.p_left, seed.psi_left) if not seed.is_terminal else goal_L
        ref_R = (seed.p_right, seed.psi_right) if not seed.is_terminal else goal_R
        reaches_stop = (
            math.hypot(float(cand_L[0][0] - ref_L[0][0]), float(cand_L[0][1] - ref_L[0][1])) <= 0.08
            and math.hypot(float(cand_R[0][0] - ref_R[0][0]), float(cand_R[0][1] - ref_R[0][1])) <= 0.08
            and abs(float(wrap_to_pi_np(cand_L[1] - ref_L[1]))) <= 0.14
            and abs(float(wrap_to_pi_np(cand_R[1] - ref_R[1]))) <= 0.14
        )
        planned_steps[1].is_stop = bool(reaches_stop)

    def _finalize_swing_plan(
        self,
        *,
        eff_mode: int,
        stance_foot: int,
        ps: np.ndarray,
        psis: float,
        psw: np.ndarray,
        p_swing_est: np.ndarray | None,
        xi: np.ndarray,
        phi_c: float,
        planned_steps: list[FootstepTarget],
        xi_traj: np.ndarray,
        qp_feasible: bool,
        used_capture_stop: bool,
        tier: str,
        selected_mode: int | None,
        p_feasible: float | None,
        mode_p_feasible: tuple[float, float, float],
        mode_obs_clear: tuple[bool, bool, bool],
        mode_ranking: tuple[int, ...],
        mode_min_clr: tuple[float, float, float],
        sampler_ms: float,
        landability_ms: float,
        qp_ms: float,
        astar_ms: float,
        path_s: float,
        path_progress: float,
        path_lat_err: float,
        path_yaw_err: float,
        replanned: bool,
        is_u1_locked: bool,
        same_active_step: bool,
        step_id: int | None,
        anchor_source: str,
        ds_canonical_u2: bool,
        t0_wall: float,
    ) -> FootstepPlan:
        """Apply ``MidSwingTargetLock``, enforce zero-drift ``phi > 0.65`` lock, and encode ``17-D g_step``."""
        _ = ds_canonical_u2  # only applies to MODE_DS_STOP
        s1_in = planned_steps[0]

        if is_u1_locked and self._locked_u1_local is not None:
            # Strict ZERO-drift hard lock on (u_1, T_1, stop_1) for phi > 0.65; u_2..u_4 update freely!
            u1_loc = self._locked_u1_local.copy()
            u1_yaw = float(self._locked_u1_yaw)
            t1_out = float(self._locked_t1)
            stop1_out = bool(self._locked_stop1)
            # Keep target_lock internal phase synchronized without altering frozen u_1
            self.target_lock.update_local(eff_mode, u1_loc, u1_yaw, phi_c, t1_out, step_id=step_id)
            is_frozen = True
            pw1, psiw1 = local_to_world_pose_np(u1_loc, u1_yaw, ps, psis)
            pw1[2] = float(ps[2])
            s1_out = s1_in.copy()
            s1_out.pos = pw1
            s1_out.yaw = float(psiw1)
            s1_out.step_duration = t1_out
            s1_out.is_stop = stop1_out
            s1_out.ds_duration = self.cfg.ds_dwell_stop_s if stop1_out else self.cfg.ds_dwell_default_s
            planned_steps[0] = s1_out
        else:
            # Clamp step-1 candidate inside training-aligned G1 bounds on first frame too
            dp1_raw, dpsi1_raw = world_to_local_pose_np(s1_in.pos, s1_in.yaw, ps, psis)
            dp1_cl, dpsi1_cl = clamp_u1_local_np(eff_mode, dp1_raw, float(dpsi1_raw))
            p_sw_loc = None
            if p_swing_est is not None:
                p_sw_loc, _ = world_to_local_pose_np(_as_pos3(p_swing_est, default_z=float(ps[2])), psis, ps, psis)
            sw_start_loc = None
            if phi_c <= 0.05:
                sw_start_loc, _ = world_to_local_pose_np(psw, psis, ps, psis)

            u1_loc, u1_yaw, t1_out, is_frozen = self.target_lock.update_local(
                eff_mode,
                dp1_cl,
                dpsi1_cl,
                phi_c,
                s1_in.step_duration,
                p_swing_local=p_sw_loc,
                swing_start_local=sw_start_loc,
                step_id=step_id,
            )
            stop1_out = bool(s1_in.is_stop)
            self._locked_u1_local = u1_loc.copy()
            self._locked_u1_yaw = float(u1_yaw)
            self._locked_t1 = float(t1_out)
            self._locked_stop1 = stop1_out

            pw1, psiw1 = local_to_world_pose_np(u1_loc, u1_yaw, ps, psis)
            pw1[2] = float(ps[2])
            s1_out = s1_in.copy()
            s1_out.pos = pw1
            s1_out.yaw = float(psiw1)
            s1_out.step_duration = t1_out
            s1_out.is_stop = stop1_out
            planned_steps[0] = s1_out

        # Encode canonical 17-D g_step directly from exact local u_1 (zero world->local roundtrip drift!)
        t_rem = (1.0 - phi_c) * t1_out
        if len(planned_steps) >= 2:
            s2 = planned_steps[1]
            u2_loc, u2_yaw = world_to_local_pose_np(s2.pos, s2.yaw, planned_steps[0].pos, planned_steps[0].yaw)
            stop2_val = 1.0 if (stop1_out or s2.is_stop) else 0.0
            g_step = encode_g_step_local_np(
                eff_mode,
                u1_loc,
                u1_yaw,
                phi=phi_c,
                T_1=t1_out,
                u2_pos=u2_loc,
                u2_yaw=float(u2_yaw),
                stop_flag_2=stop2_val,
                T_rem=t_rem,
            )
        else:
            g_step = encode_g_step_local_np(
                eff_mode,
                u1_loc,
                u1_yaw,
                phi=phi_c,
                T_1=t1_out,
                u2_pos=None,
                stop_flag_2=1.0 if stop1_out else 0.0,
                T_rem=t_rem,
            )

        self._last_stance_foot = stance_foot
        self._last_mode = eff_mode
        self._last_step_id = step_id
        self._last_phi = phi_c

        total_ms = (time.perf_counter() - t0_wall) * 1e3
        diag = HybridPlanDiagnostics(
            fallback_tier=tier,
            selected_mode=selected_mode,
            p_feasible=p_feasible,
            mode_p_feasible=mode_p_feasible,
            mode_obs_clear=mode_obs_clear,
            mode_ranking=mode_ranking,
            mode_min_clearance_m=mode_min_clr,
            sampler_ms=sampler_ms,
            landability_ms=landability_ms,
            qp_ms=qp_ms,
            astar_ms=astar_ms,
            total_ms=total_ms,
            path_s=path_s,
            path_progress=path_progress,
            path_lat_err=path_lat_err,
            path_yaw_err=path_yaw_err,
            replanned=replanned,
            u1_locked=is_frozen,
            qp_feasible=qp_feasible,
        )
        self._record_diagnostics(diag)

        stance_target = FootstepTarget(
            foot=stance_foot,
            pos=ps.copy(),
            yaw=psis,
            step_duration=0.0,
            ds_duration=self.cfg.ds_dwell_default_s,
        )
        plan = FootstepPlan(
            mode=eff_mode,
            stance_foot=stance_target,
            steps=planned_steps,
            phi=phi_c,
            t_rem=t_rem,
            xi_0=xi.copy(),
            xi_traj=xi_traj,
            g_step=g_step,
            qp_feasible=qp_feasible,
            used_capture_stop=used_capture_stop,
            mid_swing_frozen=is_frozen,
            anchor_source=anchor_source,
            solve_time_ms=total_ms,
        )
        plan.diagnostics = diag  # type: ignore[attr-defined]
        return plan


class PathFollowingAStarPlanner(HybridFootstepPlanner):
    """Fair path-following A* baseline sharing the exact ``SE2Path`` cursor, adapter, QP, and diagnostics."""

    def __init__(
        self,
        cfg: HybridPlannerCfg | None = None,
        *,
        async_astar: bool | None = None,
        **cfg_overrides: Any,
    ) -> None:
        cfg_overrides.pop("use_sampler", None)
        super().__init__(
            sampler=None,
            landability=None,
            cfg=cfg,
            use_sampler=False,
            async_astar=async_astar,
            **cfg_overrides,
        )


__all__ = [
    "HYBRID_FALLBACK_TIERS",
    "HYBRID_LEG_JOINT_NAMES",
    "HYBRID_TIER_ASTAR_QP",
    "HYBRID_TIER_CACHED_QP",
    "HYBRID_TIER_CAPTURE_STOP",
    "HYBRID_TIER_CLOSING_SNAP",
    "HYBRID_TIER_DS_STOP",
    "HYBRID_TIER_SAMPLER_QP",
    "HybridFootstepPlanner",
    "HybridPlanDiagnostics",
    "HybridPlannerCfg",
    "PathFollowingAStarPlanner",
]
