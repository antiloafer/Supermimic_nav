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
from supermimic.planner.ego_esdf import DualESDF
from supermimic.planner.ego_grid import (
    sanitize_ego_intent_np,
)
from supermimic.planner.ego_sampler_np import (
    EGO_HIDDEN_DIM,
    EgoSampler,
    NumpyEgoFootstepSampler,
    PlanKStep,
    decode_ego_output,
    shift_ego_grid,
    shift_ego_intent,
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
    DEFAULT_YAW_PROGRESS_SCALE,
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
    G1_FOOT_COLLISION_RADIUS,
    G1_FREEZE_PHI_LOCK,
    G1_LOW_OBS_HEIGHT_MAX,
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
HYBRID_TIER_HOLD_STEP: str = "hold_step"

HYBRID_FALLBACK_TIERS: tuple[str, ...] = (
    HYBRID_TIER_SAMPLER_QP,
    HYBRID_TIER_ASTAR_QP,
    HYBRID_TIER_CAPTURE_STOP,
    HYBRID_TIER_DS_STOP,
    HYBRID_TIER_CLOSING_SNAP,
    HYBRID_TIER_CACHED_QP,
    HYBRID_TIER_HOLD_STEP,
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
    step_triggered_hold: bool = False  # Phase 1: touchdown primary plan + mid-step HOLD_STEP + event triggers
    dcm_replan_deadband_m: float = 0.08  # Phase 1: forward xi_exp(phi) deadband [m] (suppressed at phi >= 0.95)
    obs_intrusion_min_clr_m: float = 0.04  # Phase 1: narrow-gate hysteresis absolute clearance floor [m]
    obs_intrusion_hyst_m: float = 0.02  # Phase 1: narrow-gate hysteresis margin drop vs committed_clr [m]
    w_traj_cont: float = 2.2  # Phase 1: foot-parity-aligned trajectory L2 continuity cost weight
    gamma_traj_cont: float = 0.85  # Phase 1: trajectory continuity geometric discount
    w_trend_bonus: float = 1.20  # Phase 1: step-midpoint lateral bypass trend bonus
    w_prev_step_0: float = 6.0  # Phase 1: QP temporal anchor weight for step 0
    w_prev_step_rest: float = 2.5  # Phase 1: QP temporal anchor weight for steps 1..N-1
    max_qp_obstacles: int = 16  # Phase 1: forward-corridor threat budget M_qp for QP / Stage-4 A*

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
) -> tuple[np.ndarray, float, float, float, tuple[float, float]]:
    """Propagate current DCM to step-1 touchdown with bounded sole CoP pushoff toward ``xi_eq``.

    Also returns the exact step-0 sole CoP offset ``r_cop0_local = (drx_l, dry_l)`` in
    pinned touchdown stance frame ``F_stance_td`` so forward ``xi_exp(phi)`` matches
    ``xi_commit`` at ``phi_commit`` with zero bias and ``xi_td1`` at ``phi = 1.0``.
    """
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
        r_cop0_loc = (float(drx_l), float(dry_l))
    else:
        xi_td1 = np.asarray(xi_cur, dtype=np.float64)[:2].copy()
        r_cop0_loc = (0.0, 0.0)
    return xi_td1, eq_x, eq_y, alpha_cop_1, r_cop0_loc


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
        if ob.height > G1_LOW_OBS_HEIGHT_MAX:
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
                if ob.height > G1_LOW_OBS_HEIGHT_MAX:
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
        teacher: EgoSampler | None = None,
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
        self.teacher = teacher
        if teacher is not None:
            self.cfg.step_triggered_hold = True
        self._teacher_hidden = np.zeros(EGO_HIDDEN_DIM, dtype=np.float32)
        self._teacher_grid = np.zeros((4, 64, 64), dtype=np.float32)
        self._teacher_grid[2] = 1.0
        self._teacher_esdf: DualESDF | None = None
        self._teacher_start: tuple[DecodedSamplerOutput, np.ndarray, float] | None = None
        self.teacher_trace: list[dict[str, Any]] = []
        self._teacher_record: dict[str, Any] | None = None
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
        self._obstacles_dirty: bool = False

        # Phase 1: ID-free foot-parity-aligned trajectory continuity & lateral trend state (§4.1)
        self._prev_committed_steps: list[FootstepTarget] = []
        self._prev_lateral_trend: float = 0.0

        # Phase 1: Forward xi_exp(phi) commitment & HOLD_STEP cache in F_stance_td (§4.2)
        self._committed_steps: list[FootstepTarget] = []
        self._committed_xi_traj: np.ndarray | None = None
        self._committed_qp_feasible: bool = True
        self._committed_used_capture_stop: bool = False
        self._xi_commit_local: np.ndarray | None = None
        self._r_cop0_commit_local: np.ndarray = np.zeros(2, dtype=np.float64)
        self._phi_commit: float = 0.0
        self._t1_commit: float = 0.42
        self._committed_clr: float = 10.0
        self._last_qp_r_cop0_local: tuple[float, float] = (0.0, 0.0)

        # Phase 1: Ego-centric 10-D intent state (§3.1)
        self._ego_intent: np.ndarray | None = None
        self._committed_ego_intent: np.ndarray | None = None
        self._intent_stop_flipped: bool = False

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
        *,
        teacher_npz: str | Path | None = None,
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
        teacher = None if teacher_npz is None else NumpyEgoFootstepSampler.load_npz(teacher_npz)
        return cls(sampler=sampler, landability=landability, cfg=cfg, teacher=teacher, **kwargs)

    # ------------------------------------------------------------------ Properties

    @property
    def use_sampler(self) -> bool:
        return self.teacher is not None or bool(self.cfg.use_sampler and self.sampler is not None)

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
                    min_steps=max(SAMPLER_HORIZON_STEPS, int(self.cfg.astar_horizon_steps)),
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
        self._obstacles_dirty = False
        self._teacher_hidden.fill(0)
        self._teacher_grid = np.zeros((4, 64, 64), dtype=np.float32)
        self._teacher_grid[2] = 1.0
        self._teacher_esdf = None
        self._teacher_start = None
        self._teacher_record = None
        self.teacher_trace.clear()
        self._prev_committed_steps = []
        self._prev_lateral_trend = 0.0
        self._committed_steps = []
        self._committed_xi_traj = None
        self._committed_qp_feasible = True
        self._committed_used_capture_stop = False
        self._xi_commit_local = None
        self._r_cop0_commit_local = np.zeros(2, dtype=np.float64)
        self._phi_commit = 0.0
        self._t1_commit = 0.42
        self._committed_clr = 10.0
        self._last_qp_r_cop0_local = (0.0, 0.0)
        self._committed_ego_intent = None
        self._intent_stop_flipped = False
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
            self._ego_intent = None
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
        self._ego_intent = None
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
        """Clear the active :class:`SE2Path` reference and ego intent."""
        self._path = None
        self._path_terminal_pair = None
        self._ego_intent = None
        self._path_s_cursor = 0.0
        self._cursor_initialized = False

    def set_obstacles(self, obstacles: Sequence[DynamicObstacleTube]) -> None:
        """Update moving/static :class:`DynamicObstacleTube` list without clearing trajectory continuity (§4.1.1)."""
        self._obstacles = list(obstacles)
        self._obstacles_dirty = True

    def _rank_obstacles_by_corridor_threat(
        self,
        obstacles: Sequence[DynamicObstacleTube],
        ps_xy: np.ndarray,
        psis: float,
        t_now: float,
        path_wp: np.ndarray | None = None,
        *,
        max_keep: int | None = None,
    ) -> list[DynamicObstacleTube]:
        """Sort obstacles by forward-corridor urgency & lateral intrusion, down-weighting behind-robot tubes (§4.3.2(4))."""
        n_in = len(obstacles)
        if n_in <= 1:
            return list(obstacles) if max_keep is None else list(obstacles[: max(0, int(max_keep))])

        c_st = math.cos(float(psis))
        s_st = math.sin(float(psis))
        px0, py0 = float(ps_xy[0]), float(ps_xy[1])

        if path_wp is not None and path_wp.shape[0] > 0:
            wp_x = path_wp[:, 0].astype(np.float64, copy=False)
            wp_y = path_wp[:, 1].astype(np.float64, copy=False)
        elif self._ego_intent is not None:
            intent = self._ego_intent
            if float(intent[1]) > float(intent[0]):
                gx, gy = float(intent[5]), float(intent[6])
                wp_x = np.linspace(0.0, gx, 6, dtype=np.float64)
                wp_y = np.linspace(0.0, gy, 6, dtype=np.float64)
            else:
                vx_d, vy_d, wz_d = float(intent[2]), float(intent[3]), float(intent[4])
                vm = math.hypot(vx_d, vy_d)
                su = np.linspace(0.0, 2.4, 7, dtype=np.float64)
                if vm >= 0.05:
                    ux, uy = vx_d / vm, vy_d / vm
                    if abs(wz_d) > 0.05:
                        kap = float(np.clip(wz_d / max(vm, 0.25), -0.95, 0.95))
                        th_cap = min(abs(wz_d) * 1.0, math.pi / 3.0)
                        s_arc = th_cap / max(abs(kap), 1e-6)
                        su_arc = np.minimum(su, s_arc)
                        ds_tan = np.maximum(0.0, su - s_arc)
                        th = kap * su_arc
                        th_end = math.copysign(th_cap, kap)
                        dp_par = np.sin(th) / kap + ds_tan * math.cos(th_end)
                        dp_prp = (1.0 - np.cos(th)) / kap + ds_tan * math.sin(th_end)
                        wp_x = dp_par * ux - dp_prp * uy
                        wp_y = dp_par * uy + dp_prp * ux
                    else:
                        wp_x = su * ux
                        wp_y = su * uy
                else:
                    wp_x = np.zeros(2, dtype=np.float64)
                    wp_y = np.zeros(2, dtype=np.float64)
        else:
            wp_x = np.linspace(0.0, 2.4, 7, dtype=np.float64)
            wp_y = np.zeros(7, dtype=np.float64)

        n_wp = int(wp_x.shape[0])
        scored: list[tuple[int, float, int, DynamicObstacleTube]] = []
        for idx, ob in enumerate(obstacles):
            dt0 = max(0.0, float(t_now) - float(ob.t0))
            wx = float(ob.pos_xy[0]) + float(ob.vel_xy[0]) * dt0
            wy = float(ob.pos_xy[1]) + float(ob.vel_xy[1]) * dt0
            dxw = wx - px0
            dyw = wy - py0
            lx = c_st * dxw + s_st * dyw
            ly = -s_st * dxw + c_st * dyw
            lvx = c_st * float(ob.vel_xy[0]) + s_st * float(ob.vel_xy[1])
            lvy = -s_st * float(ob.vel_xy[0]) + c_st * float(ob.vel_xy[1])
            lx_p = lx + 0.5 * lvx
            ly_p = ly + 0.5 * lvy

            r_rob = G1_UPPER_BODY_RADIUS if ob.height > G1_LOW_OBS_HEIGHT_MAX else G1_FOOT_COLLISION_RADIUS
            r_env = float(ob.radius) + r_rob
            x_front = max(lx, lx_p) + float(ob.radius)
            if x_front < -0.30:
                scored.append((3, 10.0 + abs(x_front), idx, ob))
                continue

            min_d = float("inf")
            for j in range(n_wp):
                d0 = math.hypot(lx - float(wp_x[j]), ly - float(wp_y[j])) - r_env
                d1 = math.hypot(lx_p - float(wp_x[j]), ly_p - float(wp_y[j])) - r_env - 0.5 * float(ob.sigma_v)
                d_j = min(d1, d0)
                min_d = min(min_d, d_j)

            long_urg = max(0.0, min(lx, lx_p) - r_env)
            if min_d <= 0.16:
                tier = 0
                cost = long_urg + 0.85 * max(-0.30, min_d)
            elif min_d <= max(0.20, 1.20 - r_env):
                tier = 1
                cost = 0.65 * long_urg + 1.25 * min_d
            else:
                tier = 2
                cost = math.hypot(lx, ly) - r_env + 3.0
            scored.append((tier, cost, idx, ob))

        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        if max_keep is not None:
            scored = scored[: max(0, int(max_keep))]
        return [item[3] for item in scored]

    def set_local_obstacles(
        self,
        local_tubes: Sequence[DynamicObstacleTube],
        p_td: Sequence[float] | np.ndarray,
        psi_td: float,
        t_now: float = 0.0,
    ) -> list[DynamicObstacleTube]:
        """Transform ``F_stance_td`` obstacle tubes into planner odom frame and apply ``M_qp`` forward threat budget (§4.3.2(4))."""
        ptd = np.asarray(p_td, dtype=np.float64).reshape(-1)
        px, py = float(ptd[0]), float(ptd[1])
        psi = float(psi_td)
        c = math.cos(psi)
        s = math.sin(psi)
        t_f = float(t_now)

        odom_tubes: list[DynamicObstacleTube] = []
        for ob in local_tubes:
            dt_ob = max(0.0, t_f - float(ob.t0))
            lx = float(ob.pos_xy[0]) + float(ob.vel_xy[0]) * dt_ob
            ly = float(ob.pos_xy[1]) + float(ob.vel_xy[1]) * dt_ob
            lvx = float(ob.vel_xy[0])
            lvy = float(ob.vel_xy[1])
            odom_tubes.append(
                DynamicObstacleTube(
                    pos_xy=np.array([px + c * lx - s * ly, py + s * lx + c * ly], dtype=np.float64),
                    vel_xy=np.array([c * lvx - s * lvy, s * lvx + c * lvy], dtype=np.float64),
                    radius=float(ob.radius),
                    sigma_v=float(ob.sigma_v),
                    t0=t_f,
                    height=float(ob.height),
                    obs_id=int(ob.obs_id),
                )
            )

        ranked = self._rank_obstacles_by_corridor_threat(
            odom_tubes,
            np.array([px, py], dtype=np.float64),
            psi,
            t_f,
            max_keep=int(self.cfg.max_qp_obstacles),
        )
        self._obstacles = ranked
        self._obstacles_dirty = True
        return ranked

    @property
    def ego_intent(self) -> np.ndarray | None:
        return None if self._ego_intent is None else self._ego_intent.copy()

    @staticmethod
    def _is_intent_stop_or_idle(intent: np.ndarray) -> bool:
        if float(intent[9]) >= 0.5:
            return True
        is_goal = float(intent[1]) > float(intent[0])
        if not is_goal:
            v_xy = math.hypot(float(intent[2]), float(intent[3]))
            if v_xy < 0.05 and abs(float(intent[4])) < 0.05:
                return True
        return False

    def set_ego_intent(self, ego_intent: Sequence[float] | np.ndarray | None) -> np.ndarray | None:
        """Set or clear the ``10-D`` ego-centric intent vector in ``F_stance`` (§3.1)."""
        if ego_intent is None:
            if self._ego_intent is not None:
                self._intent_stop_flipped = True
            self._ego_intent = None
            return None

        clean = sanitize_ego_intent_np(ego_intent)
        prev_ref = self._committed_ego_intent if self._committed_ego_intent is not None else self._ego_intent
        if prev_ref is not None:
            if self._is_intent_stop_or_idle(clean) != self._is_intent_stop_or_idle(prev_ref):
                self._intent_stop_flipped = True
        elif self._is_intent_stop_or_idle(clean):
            self._intent_stop_flipped = True

        self._ego_intent = clean
        self._path = None
        self._path_terminal_pair = None
        self._obj_goal_lio = None
        self._terminal_stance = None
        self._direct_goal_pair = None
        return clean

    def _synthesize_ego_virtual_path(
        self,
        mid_xy: np.ndarray,
        ps: np.ndarray,
        psis: float,
    ) -> tuple[SE2Path | None, bool, bool, bool, tuple[np.ndarray, float, np.ndarray, float] | None]:
        """Synthesize rolling ``2.25 m`` virtual ``SE2Path`` from ``self._ego_intent`` (§3.1(2)).

        Returns ``(virt_path, is_vel_cruise, is_stop_req, local_goal_near, goal_pair)``.
        """
        if self._ego_intent is None or self._path is not None:
            return None, False, False, False, None

        intent = self._ego_intent
        is_local_goal = float(intent[1]) > float(intent[0])
        vx_des = float(intent[2])
        vy_des = float(intent[3])
        wz_des = float(intent[4])
        dx_g = float(intent[5])
        dy_g = float(intent[6])
        dpsi_g = math.atan2(float(intent[8]), float(intent[7]))
        stop_req = self._is_intent_stop_or_idle(intent)

        if stop_req:
            return None, False, True, False, None

        c_st = math.cos(float(psis))
        s_st = math.sin(float(psis))
        ground_z = float(ps[2])

        if is_local_goal:
            # Anchor virtual path endpoint at [dx_g, dy_g, dpsi_g] in F_stance_td -> odom
            gx_w = float(ps[0]) + c_st * dx_g - s_st * dy_g
            gy_w = float(ps[1]) + s_st * dx_g + c_st * dy_g
            gyaw_w = float(wrap_to_pi_np(float(psis) + dpsi_g))
            dist_g = math.hypot(gx_w - float(mid_xy[0]), gy_w - float(mid_xy[1]))
            near_goal = dist_g < 0.45

            n_k = 12
            u = np.linspace(0.0, 1.0, n_k, dtype=np.float64)
            xy = np.stack(
                [
                    float(mid_xy[0]) + u * (gx_w - float(mid_xy[0])),
                    float(mid_xy[1]) + u * (gy_w - float(mid_xy[1])),
                ],
                axis=1,
            )
            dp_yaw = float(wrap_to_pi_np(gyaw_w - float(psis)))
            psi_arr = np.asarray(wrap_to_pi_np(float(psis) + u * dp_yaw), dtype=np.float64)
            v_nom = float(np.clip(math.hypot(vx_des, vy_des), 0.35, 0.55)) if math.hypot(vx_des, vy_des) >= 0.05 else 0.45
            if near_goal:
                v_arr = v_nom * np.clip((1.0 - u) / 0.5, 0.0, 1.0)
                v_arr[-1] = 0.0
                s_arr = None
            else:
                # Extend virtual path slightly past 2.25 m when dist_g > 2.25, or keep non-terminal cruise speed
                if dist_g < 1e-3:
                    s_arr = u * max(abs(dp_yaw) * DEFAULT_YAW_PROGRESS_SCALE, 0.05)
                    v_arr = np.zeros(n_k, dtype=np.float64)
                else:
                    s_arr = None
                    v_arr = np.full(n_k, v_nom, dtype=np.float64)
                    if dist_g <= float(self.cfg.lookahead_m) + 0.10:
                        v_arr[-1] = 0.0
            vpath = SE2Path(xy=xy, psi=psi_arr, v_ref=v_arr, s=s_arr)
            p_l, psi_l, p_r, psi_r = expand_pose_to_foot_pair_np(
                np.array([gx_w, gy_w], dtype=np.float64), gyaw_w, z=ground_z
            )
            return vpath, False, False, near_goal, (p_l, float(psi_l), p_r, float(psi_r))

        # VEL_HEADING continuous cruise / in-place turn (strictly non-terminal: L_virt > lookahead_m = 2.25 m)
        v_xy_mag = math.hypot(vx_des, vy_des)
        n_k = 13
        u = np.linspace(0.0, 1.0, n_k, dtype=np.float64)
        l_virt = max(float(self.cfg.lookahead_m) + 0.45, 2.70)

        if v_xy_mag >= 0.05:
            su = u * l_virt
            ux_l = vx_des / v_xy_mag
            uy_l = vy_des / v_xy_mag
            ux_w = c_st * ux_l - s_st * uy_l
            uy_w = s_st * ux_l + c_st * uy_l
            nx_w = -uy_w
            ny_w = ux_w

            if abs(wz_des) > 0.05:
                kappa = float(np.clip(wz_des / max(v_xy_mag, 0.25), -0.95, 0.95))
                # Cap integrated heading turn at 1.0 s horizon clip(wz_des * 1.0, -pi/3, +pi/3) (§3.1)
                # and continue C^1-tangentially so 2.70 m virtual paths never curl into backward U-turns!
                th_cap = min(abs(wz_des) * 1.0, math.pi / 3.0)
                s_arc = th_cap / max(abs(kappa), 1e-6)
                su_arc = np.minimum(su, s_arc)
                ds_tan = np.maximum(0.0, su - s_arc)
                th = kappa * su_arc
                th_end = math.copysign(th_cap, kappa)
                d_par = np.sin(th) / kappa + ds_tan * math.cos(th_end)
                d_prp = (1.0 - np.cos(th)) / kappa + ds_tan * math.sin(th_end)
                xw = float(mid_xy[0]) + d_par * ux_w + d_prp * nx_w
                yw = float(mid_xy[1]) + d_par * uy_w + d_prp * ny_w
                psi_arr = np.asarray(wrap_to_pi_np(float(psis) + th), dtype=np.float64)
            else:
                xw = float(mid_xy[0]) + su * ux_w
                yw = float(mid_xy[1]) + su * uy_w
                psi_arr = np.full(n_k, float(psis), dtype=np.float64)
            v_arr = np.full(n_k, v_xy_mag, dtype=np.float64)
            vpath = SE2Path(xy=np.stack([xw, yw], axis=1), psi=psi_arr, v_ref=v_arr)
        else:
            # Pure in-place turn (||v_xy|| < 0.05, |w_z| >= 0.05)
            sgn_w = 1.0 if wz_des >= 0.0 else -1.0
            dpsi_tot = sgn_w * max(abs(wz_des) * 3.5, l_virt / max(DEFAULT_YAW_PROGRESS_SCALE, 0.2))
            xw = np.full(n_k, float(mid_xy[0]), dtype=np.float64)
            yw = np.full(n_k, float(mid_xy[1]), dtype=np.float64)
            psi_arr = np.asarray(wrap_to_pi_np(float(psis) + u * dpsi_tot), dtype=np.float64)
            v_arr = np.zeros(n_k, dtype=np.float64)
            s_prog = u * (abs(dpsi_tot) * DEFAULT_YAW_PROGRESS_SCALE)
            vpath = SE2Path(xy=np.stack([xw, yw], axis=1), psi=psi_arr, v_ref=v_arr, s=s_prog)

        p_l, psi_l, p_r, psi_r = expand_pose_to_foot_pair_np(
            vpath.xy[-1], float(vpath.psi[-1]), z=ground_z
        )
        return vpath, True, False, False, (p_l, float(psi_l), p_r, float(psi_r))

    def _eval_xi_exp_local(self, phi: float) -> np.ndarray | None:
        """Evaluate forward 3D-LIPM expected DCM in ``F_stance_td`` around ``r_cop0_commit`` (§4.2.2)."""
        if self._xi_commit_local is None:
            return None
        dphi = float(phi) - float(self._phi_commit)
        gain = math.exp(float(self.cfg.omega_0) * dphi * float(self._t1_commit))
        return self._r_cop0_commit_local + gain * (self._xi_commit_local - self._r_cop0_commit_local)

    def evaluate_expected_dcm_world(
        self,
        p_stance: Sequence[float] | np.ndarray,
        psi_stance: float,
        phi: float,
    ) -> np.ndarray | None:
        """Evaluate forward 3D-LIPM expected DCM ``xi_exp(phi)`` in world/odom frame (§4.2.2)."""
        xi_loc = self._eval_xi_exp_local(phi)
        if xi_loc is None:
            return None
        ps = np.asarray(p_stance, dtype=np.float64).reshape(-1)
        c = math.cos(float(psi_stance))
        s = math.sin(float(psi_stance))
        return np.array(
            [
                float(ps[0]) + c * float(xi_loc[0]) - s * float(xi_loc[1]),
                float(ps[1]) + s * float(xi_loc[0]) + c * float(xi_loc[1]),
            ],
            dtype=np.float64,
        )

    def _check_intent_jump_trigger(self) -> bool:
        """Check Trigger #3 external intent jump vs committed intent (§4.2.3)."""
        if self._ego_intent is None or self._committed_ego_intent is None:
            return False
        cur = self._ego_intent
        prev = self._committed_ego_intent
        if (float(cur[1]) > float(cur[0])) != (float(prev[1]) > float(prev[0])):
            return True
        if self._is_intent_stop_or_idle(cur) != self._is_intent_stop_or_idle(prev):
            return True
        if abs(float(cur[4]) - float(prev[4])) > 0.35:
            return True
        dv = math.hypot(float(cur[2] - prev[2]), float(cur[3] - prev[3]))
        if dv > 0.25:
            return True
        v_cur = math.hypot(float(cur[2]), float(cur[3]))
        v_prv = math.hypot(float(prev[2]), float(prev[3]))
        if v_cur >= 0.08 and v_prv >= 0.08:
            ang_c = math.atan2(float(cur[3]), float(cur[2]))
            ang_p = math.atan2(float(prev[3]), float(prev[2]))
            if abs(float(wrap_to_pi_np(ang_c - ang_p))) > math.radians(25.0):
                return True
        if float(cur[1]) > float(cur[0]):
            dg = math.hypot(float(cur[5] - prev[5]), float(cur[6] - prev[6]))
            if dg > 0.35:
                return True
        return False

    def _build_prev_shifted_steps(
        self,
        expected_swing: int,
        stance_foot: int,
        *,
        is_new_step: bool,
    ) -> list[FootstepTarget]:
        """Return foot-parity-aligned ``P_prev_shifted`` from ``self._prev_committed_steps`` (§4.1.2)."""
        if not self._prev_committed_steps:
            return []
        if is_new_step:
            if len(self._prev_committed_steps) >= 2 and self._prev_committed_steps[1].foot == expected_swing:
                raw = self._prev_committed_steps[1:]
            elif self._prev_committed_steps[0].foot == expected_swing:
                raw = self._prev_committed_steps[0:]
            else:
                return []
        else:
            raw = self._prev_committed_steps[0:]
        aligned: list[FootstepTarget] = []
        for k, st in enumerate(raw):
            req_f = expected_swing if (k % 2 == 0) else stance_foot
            if st.foot != req_f:
                break
            aligned.append(st)
        return aligned

    def _compute_traj_continuity_cost(
        self,
        xs: Sequence[float],
        ys: Sequence[float],
        prev_shifted: Sequence[FootstepTarget],
    ) -> float:
        """Compute ``C_cont = w_traj_cont * (1/L) * sum_{k=0}^{L-1} gamma^k ||p_k - p_prev_k||_2`` (§4.1.2)."""
        l_len = min(len(xs), len(prev_shifted))
        if l_len <= 0 or self.cfg.w_traj_cont <= 0.0:
            return 0.0
        gamma = float(self.cfg.gamma_traj_cont)
        g_pow = 1.0
        acc = 0.0
        for k in range(l_len):
            pk = prev_shifted[k].pos
            acc += g_pow * math.hypot(float(xs[k]) - float(pk[0]), float(ys[k]) - float(pk[1]))
            g_pow *= gamma
        return float(self.cfg.w_traj_cont) * (acc / float(l_len))

    @staticmethod
    def _extract_intent_forward_axis_world(
        ps: np.ndarray,
        psis: float,
        path_wp: np.ndarray,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Extract unit intent forward vector ``u_fwd`` and left-hand normal ``n_perp`` in world/odom."""
        c_st = math.cos(float(psis))
        s_st = math.sin(float(psis))
        if path_wp.shape[0] >= 2:
            dx_l = float(path_wp[-1, 0] - path_wp[0, 0])
            dy_l = float(path_wp[-1, 1] - path_wp[0, 1])
            dn = math.hypot(dx_l, dy_l)
            if dn > 1e-3:
                ux_l, uy_l = dx_l / dn, dy_l / dn
                ux_w = c_st * ux_l - s_st * uy_l
                uy_w = s_st * ux_l + c_st * uy_l
                return (ux_w, uy_w), (-uy_w, ux_w)
        _ = ps
        return (c_st, s_st), (-s_st, c_st)

    @staticmethod
    def _compute_midpoint_lateral_disp(
        xs: Sequence[float],
        ys: Sequence[float],
        ps_xy: np.ndarray,
        mid_cur_xy: np.ndarray,
        n_perp: tuple[float, float],
    ) -> float:
        """Weighted lateral offset of consecutive step midpoints ``m_k = 0.5*(p_{k-1}+p_k)`` wrt ``mid_cur_xy`` (§4.1.2(2))."""
        m_len = len(xs)
        if m_len == 0:
            return 0.0
        prev_x = float(ps_xy[0])
        prev_y = float(ps_xy[1])
        mcx = float(mid_cur_xy[0])
        mcy = float(mid_cur_xy[1])
        nx, ny = float(n_perp[0]), float(n_perp[1])
        w_sum = 0.0
        lat_sum = 0.0
        for k in range(m_len):
            cx = float(xs[k])
            cy = float(ys[k])
            mx = 0.5 * (prev_x + cx)
            my = 0.5 * (prev_y + cy)
            wk = float(k + 1)
            lat_sum += wk * (nx * (mx - mcx) + ny * (my - mcy))
            w_sum += wk
            prev_x, prev_y = cx, cy
        return lat_sum / max(w_sum, 1.0)

    def _resolve_lateral_trend_sign(
        self,
        prev_shifted: Sequence[FootstepTarget],
        ps: np.ndarray,
        mid_xy: np.ndarray,
        n_perp: tuple[float, float],
        *,
        has_blocking_obs: bool,
        primary_obs_world_xy: tuple[float, float] | None,
    ) -> float:
        """Compute active lateral bypass trend sign in ``{-1.0, 0.0, +1.0}`` from ``P_prev_shifted`` (§4.1.2(2))."""
        if not has_blocking_obs:
            return 0.0
        if prev_shifted:
            pxs = [float(s.pos[0]) for s in prev_shifted]
            pys = [float(s.pos[1]) for s in prev_shifted]
            lat_prev = self._compute_midpoint_lateral_disp(pxs, pys, ps[:2], mid_xy, n_perp)
            if abs(lat_prev) >= 0.10:
                return 1.0 if lat_prev > 0.0 else -1.0
            if self._prev_lateral_trend != 0.0 and primary_obs_world_xy is not None:
                end_mid_x = (
                    0.5 * (pxs[-2] + pxs[-1])
                    if len(pxs) >= 2
                    else 0.5 * (float(ps[0]) + pxs[0])
                )
                end_mid_y = (
                    0.5 * (pys[-2] + pys[-1])
                    if len(pys) >= 2
                    else 0.5 * (float(ps[1]) + pys[0])
                )
                side_obs = n_perp[0] * (end_mid_x - primary_obs_world_xy[0]) + n_perp[1] * (
                    end_mid_y - primary_obs_world_xy[1]
                )
                if abs(side_obs) >= 0.12 and (side_obs * self._prev_lateral_trend) > 0.0:
                    return float(self._prev_lateral_trend)
        return float(self._prev_lateral_trend)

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
        *,
        path_override: SE2Path | None = None,
        force_non_terminal: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build ``path_waypoints (N, 6)`` and ``obs_tubes (M, 7)`` fp32 in ``F_stance``."""
        n_wp = self.sampler.num_waypoints if self.sampler is not None else int(self.cfg.num_waypoints)
        n_obs = self.sampler.num_obs_slots if self.sampler is not None else int(self.cfg.num_obs_slots)
        active_path = self._path if path_override is None else path_override
        eff_cursor = s_cursor if path_override is None else 0.0
        if active_path is not None:
            path_wp = resample_path_local_np(
                active_path.xy,
                active_path.psi,
                active_path.v_ref,
                ps[:2],
                psis,
                s_cursor=eff_cursor,
                num_waypoints=n_wp,
                lookahead_m=float(self.cfg.lookahead_m),
                path_s=active_path.s,
                dtype=np.float32,
            )
            if force_non_terminal:
                path_wp[:, 5] = np.float32(0.0)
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

        # Dual-budget forward threat ranking (§4.3.2(4)): feed top M_sampler forward threats into Sampler slots
        if len(obstacles) > n_obs:
            obs_for_sampler: Sequence[DynamicObstacleTube] = self._rank_obstacles_by_corridor_threat(
                obstacles, ps[:2], psis, float(t_now), path_wp, max_keep=n_obs
            )
        else:
            obs_for_sampler = obstacles

        obs_tubes = encode_obstacles_local_np(
            obs_for_sampler,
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

    def set_teacher_perception(self, grid: np.ndarray, esdf: DualESDF) -> None:
        """Update from the current pinned-frame sensor grid."""
        if self.teacher is not None:
            self._teacher_grid = grid
            self._teacher_esdf = esdf

    def _teacher_observation(self, obs: np.ndarray, xi_contact: np.ndarray) -> np.ndarray:
        assert self.teacher is not None
        if self.teacher.obs_dim == SAMPLER_OBS_STATE_DIM:
            return obs
        return np.concatenate((obs, xi_contact))

    def _teacher_decode(
        self, obs: np.ndarray, delta: np.ndarray, previous: np.ndarray, **decode_kwargs: Any
    ) -> DecodedSamplerOutput:
        assert self.teacher is not None and self._ego_intent is not None
        raw, self._teacher_hidden = self.teacher.forward_raw(
            self._teacher_grid, obs, self._ego_intent, delta, previous, self._teacher_hidden
        )
        return decode_ego_output(
            raw, obs, quantize_duration=self.cfg.quantize_duration,
            stop_threshold=self.cfg.stop_threshold, **decode_kwargs,
        )

    def _teacher_startup(
        self, obs34: np.ndarray, xi_contact: np.ndarray, left_to_right: np.ndarray,
    ) -> tuple[DecodedSamplerOutput, np.ndarray, float]:
        assert self.teacher is not None and self._ego_intent is not None
        t_start = time.perf_counter()
        obs = self._teacher_observation(obs34, xi_contact)
        # Score the canonical left-stance row for foot choice. The other row sees the
        # right-stance grid and frame transform. Only the selected row advances the GRU.
        raw, hidden = self.teacher.forward_raw(
            np.stack((self._teacher_grid, shift_ego_grid(self._teacher_grid, left_to_right))),
            np.stack((obs, obs)),
            np.stack((self._ego_intent, shift_ego_intent(self._ego_intent, left_to_right))),
            np.stack((np.zeros(3, dtype=np.float32), left_to_right)),
            np.zeros((2, 28), dtype=np.float32),
            np.broadcast_to(self._teacher_hidden, (2, EGO_HIDDEN_DIM)),
        )
        left = bool(raw[0, -1] >= 0.0)
        self._teacher_hidden = hidden[int(left)].copy()
        decoded = decode_ego_output(
            raw[int(left)], obs, quantize_duration=self.cfg.quantize_duration,
            stop_threshold=self.cfg.stop_threshold, first_swing_is_left=left, enforce_u1_lock=False,
        )
        return decoded, extract_landability_obs_core_np(obs34), (time.perf_counter() - t_start) * 1e3

    def _reconnect_teacher_tail(
        self, steps: list[FootstepTarget], refs: list[FootstepTarget], *,
        stance: np.ndarray, stance_yaw: float, obstacles: Sequence[DynamicObstacleTube],
    ) -> list[FootstepTarget]:
        if len(refs) <= len(steps):
            return steps
        out = [step.copy() for step in steps]
        for k in range(len(out), min(6, len(refs))):
            last = out[-1]
            ref = refs[k]
            if last.foot == ref.foot or last.is_stop:
                break
            local, yaw = world_to_local_pose_np(ref.pos, ref.yaw, refs[k - 1].pos, refs[k - 1].yaw)
            local_clamped, yaw_clamped = clamp_u1_local_np(
                MODE_LEFT_SWING if ref.foot == FOOT_LEFT else MODE_RIGHT_SWING, local, yaw
            )
            if np.linalg.norm(local - local_clamped) > 1e-4 or abs(yaw - yaw_clamped) > 1e-4:
                break
            step = ref.copy()
            step.pos, step.yaw = local_to_world_pose_np(local, yaw, last.pos, last.yaw)
            step.t_start = last.t_end
            t_landing = step.t_start + step.step_duration
            step.t_end = t_landing + step.ds_duration
            center = 0.5 * (last.xy + step.xy)
            esdf = self._teacher_esdf
            if esdf is not None and any(
                esdf.sample(query, stance[:2], stance_yaw, body=body)[0] < esdf.radius(body)
                for body, query in ((False, step.xy), (True, center))
            ):
                break
            if any(
                obs.signed_distance(step.xy, t_landing, G1_FOOT_COLLISION_RADIUS) < 0.0
                or (obs.height > G1_LOW_OBS_HEIGHT_MAX
                    and obs.signed_distance(center, t_landing, G1_UPPER_BODY_RADIUS) < 0.0)
                for obs in obstacles
            ):
                break
            out.append(step)
        return out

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
        ego_intent: Sequence[float] | np.ndarray | None = None,
    ) -> int:
        """Choose first swing mode (``MODE_LEFT_SWING`` or ``MODE_RIGHT_SWING``) when exiting ``MODE_DS_STOP``.

        Uses live Right-foot pose in ``F_L`` (``obs_state[6:11]``) and sampler ``first_swing_logit``
        when ``use_sampler=True``, falling back cleanly to :func:`choose_ds_first_swing_is_left_np`.
        """
        if ego_intent is not None:
            self.set_ego_intent(ego_intent)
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
        virt_path, is_vel_cruise, is_stop_req, goal_near, ego_gp = self._synthesize_ego_virtual_path(mid_xy, pL3, psiL)
        if is_stop_req:
            return MODE_DS_STOP
        if self.teacher is not None and goal_near and ego_gp is not None:
            velocity = None if com_vel_xy is None else float(np.linalg.norm(com_vel_xy[:2]))
            if self._is_at_terminal_goal(
                pL3, psiL, pR3, psiR, xi, (ego_gp[0], ego_gp[1]), (ego_gp[2], ego_gp[3]),
                v_com_mag=velocity,
            ):
                return MODE_DS_STOP
        s_cur, _, _, _ = self._update_path_cursor(mid_xy, mid_yaw, commit=False)
        goal_pair = ego_gp if ego_gp is not None else self.terminal_goal_pair
        goal_L = (goal_pair[0], goal_pair[1]) if goal_pair is not None else (pL3, psiL)
        goal_R = (goal_pair[2], goal_pair[3]) if goal_pair is not None else (pR3, psiR)

        path_wp, obs_tubes = self._build_local_path_and_obs(
            pL3,
            psiL,
            s_cur,
            t_now,
            obs_list,
            goal_L,
            goal_R,
            path_override=virt_path,
            force_non_terminal=is_vel_cruise,
        )

        if (self.teacher is not None and self._ego_intent is not None) or (self.use_sampler and self.sampler is not None):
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
            if self.teacher is not None and self._ego_intent is not None:
                p_rl, yaw_rl = world_to_local_pose_np(pR3, psiR, pL3, psiL)
                self._teacher_start = self._teacher_startup(
                    obs34, self._sanitize_xi_contact(xi_contact_hat),
                    np.array((*p_rl[:2], yaw_rl), dtype=np.float32),
                )
                return MODE_LEFT_SWING if bool(self._teacher_start[0].first_swing_is_left) else MODE_RIGHT_SWING
            assert self.sampler is not None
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
        if self._path is not None or virt_path is not None or goal_pair is not None:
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
    ) -> tuple[list[FootstepTarget], np.ndarray, tuple[float, float]] | None:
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
                    dr_c_lx = float(np.clip(err_c[0], -_SOLE_COP_HALF_LEN, _SOLE_COP_HALF_LEN))
                    dr_c_ly = float(np.clip(err_c[1], -_SOLE_COP_HALF_WID, _SOLE_COP_HALF_WID))
                    dr_c = rot2d_np(psis) @ np.array([dr_c_lx, dr_c_ly], dtype=np.float64)
                    xi_td_c = xi_nom_c - bm1_c * dr_c
                    r_cop0_c = (dr_c_lx, dr_c_ly)
                else:
                    xi_td_c = xi.copy()
                    r_cop0_c = (0.0, 0.0)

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
                return [close_s1, close_s2], xi_td_c.copy(), r_cop0_c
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
        mid_xy: np.ndarray,
        path_wp: np.ndarray,
        has_blocking_obs: bool,
        primary_obs_local_xy: tuple[float, float] | None,
        *,
        prev_shifted: Sequence[FootstepTarget] = (),
        trend_sign: float = 0.0,
        u_fwd: tuple[float, float] = (1.0, 0.0),
        n_perp: tuple[float, float] = (0.0, 1.0),
        prefer_bypass_over_stop: bool = False,
    ) -> tuple[list[int], list[float]]:
        """Rank modes ``1 -> 2 -> 3`` using collision safety, ``LandabilityHead``, and ID-free trajectory continuity (§4.1.2)."""
        n_modes = len(mode_rollouts)
        cfg = self.cfg
        c_st = math.cos(psis)
        s_st = math.sin(psis)
        px0, py0 = float(ps[0]), float(ps[1])
        obs_w_xy: tuple[float, float] | None = None
        if primary_obs_local_xy is not None:
            olx, oly = float(primary_obs_local_xy[0]), float(primary_obs_local_xy[1])
            obs_w_xy = (px0 + c_st * olx - s_st * oly, py0 + s_st * olx + c_st * oly)

        keys: list[tuple[int, int, int, float, int]] = []
        mode_sides: list[float] = [0.0] * n_modes
        for m in range(n_modes):
            xs_m, ys_m = mode_rollouts[m][0], mode_rollouts[m][1]
            stops_m = mode_rollouts[m][5]
            is_stop_mode = any(stops_m[:3])
            if xs_m:
                end_mid_x = 0.5 * (xs_m[-2] + xs_m[-1]) if len(xs_m) >= 2 else 0.5 * (px0 + xs_m[0])
                end_mid_y = 0.5 * (ys_m[-2] + ys_m[-1]) if len(ys_m) >= 2 else 0.5 * (py0 + ys_m[0])
                prog_m = u_fwd[0] * (end_mid_x - float(mid_xy[0])) + u_fwd[1] * (end_mid_y - float(mid_xy[1]))
                disp_m = math.hypot(end_mid_x - float(mid_xy[0]), end_mid_y - float(mid_xy[1]))
            else:
                end_mid_x, end_mid_y, prog_m, disp_m = float(mid_xy[0]), float(mid_xy[1]), 0.0, 0.0
            clear_tier = 1 if mode_obs_clear[m] else 0
            is_stalled_mode = (
                is_stop_mode
                or disp_m < 0.14
                or (not has_blocking_obs and prog_m < 0.08)
            )
            progress_tier = (0 if is_stalled_mode else 1) if prefer_bypass_over_stop else 1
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
                if cfg.obs_safety_margin_m > 0.0 and clr_m >= cfg.obs_safety_margin_m:
                    score += 0.45

            path_err = self._compute_mode_path_error_xy(xs_m, ys_m, ps, psis, path_wp)
            w_pe = 0.20 * cfg.rank_w_path_err if has_blocking_obs else cfg.rank_w_path_err
            score -= w_pe * path_err

            # 1) Foot-parity-aligned trajectory L2 continuity cost (§4.1.2(1))
            if prev_shifted and xs_m:
                score -= self._compute_traj_continuity_cost(xs_m, ys_m, prev_shifted)

            # 2) Step-midpoint lateral bypass trend inertia bonus (+1.20, §4.1.2(2))
            if has_blocking_obs and xs_m and not is_stop_mode:
                lat_cand = self._compute_midpoint_lateral_disp(xs_m, ys_m, ps[:2], mid_xy, n_perp)

                cand_side = 0.0
                if abs(lat_cand) >= 0.08:
                    cand_side = 1.0 if lat_cand > 0.0 else -1.0
                elif obs_w_xy is not None:
                    side_val = n_perp[0] * (end_mid_x - obs_w_xy[0]) + n_perp[1] * (end_mid_y - obs_w_xy[1])
                    if abs(side_val) >= 0.14:
                        cand_side = 1.0 if side_val > 0.0 else -1.0
                mode_sides[m] = cand_side
                if (
                    trend_sign != 0.0
                    and cand_side == trend_sign
                    and (prog_m > 0.10 or disp_m >= 0.16)
                ):
                    score += cfg.w_trend_bonus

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
        prev_shifted_steps: Sequence[FootstepTarget] | None = None,
        disable_prev_smoothing: bool = False,
    ) -> tuple[DCMQPResult, bool, float]:
        """Solve ``DCMFootstepQP`` with bounded finite-sole ankle-CoP retry and dual-envelope check."""
        t0 = time.perf_counter()
        obs_active = self._obstacles if obstacles_override is None else obstacles_override
        extend_reference = self.teacher is not None or self.cfg.astar_horizon_steps == 6
        esdf = self._teacher_esdf if self._ego_intent is not None else None
        qp_obstacles = obs_active if esdf is None else [
            obs for obs in obs_active if np.linalg.norm(obs.vel_xy) > 0.08
        ]
        xi_td1, eq_x, eq_y, alpha_cop_1, r_cop0_loc = _predict_xi_td1_for_qp(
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
        self._last_qp_r_cop0_local = r_cop0_loc

        # Safety exemption (§4.2.4): zero out w_prev upon obstacle intrusion, intent jump, or side switch (> 0.35 m)
        prev_xy_arg: np.ndarray | None = None
        if not disable_prev_smoothing and prev_shifted_steps:
            l_cmp = min(len(ref_steps), len(prev_shifted_steps), self.qp.n_steps)
            if l_cmp > 0:
                side_switched = False
                for k_c in range(l_cmp):
                    if k_c == 0 and locked_step1 is not None and is_u1_locked:
                        continue
                    rk = ref_steps[k_c].pos
                    pk = prev_shifted_steps[k_c].pos
                    if math.hypot(float(rk[0] - pk[0]), float(rk[1] - pk[1])) > 0.35:
                        side_switched = True
                        break
                if not side_switched:
                    prev_xy_arg = np.array(
                        [[float(prev_shifted_steps[k_c].pos[0]), float(prev_shifted_steps[k_c].pos[1])] for k_c in range(l_cmp)],
                        dtype=np.float64,
                    )

        qp_res = self.qp.solve(
            stance_foot,
            ps,
            psis,
            xi_td1,
            list(ref_steps),
            obstacles=qp_obstacles,
            esdf=esdf,
            extend_reference=extend_reference,
            t_now=t_now,
            phi=phi_c,
            locked_step1=locked_step1,
            v_swing_max=self.cfg.v_swing_max,
            p_swing_cur=p_sw_cur,
            prev_steps_xy=prev_xy_arg,
            w_prev_step_0=self.cfg.w_prev_step_0,
            w_prev_step_rest=self.cfg.w_prev_step_rest,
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
                obstacles=qp_obstacles,
                esdf=esdf,
                extend_reference=extend_reference,
                t_now=t_now,
                phi=phi_c,
                locked_step1=locked_step1,
                v_swing_max=self.cfg.v_swing_max,
                p_swing_cur=p_sw_cur,
                prev_steps_xy=prev_xy_arg,
                w_prev_step_0=self.cfg.w_prev_step_0,
                w_prev_step_rest=self.cfg.w_prev_step_rest,
            )
            if qp_retry.feasible and not qp_retry.used_capture_stop:
                qp_res = qp_retry

        valid = bool(qp_res.feasible and not qp_res.used_capture_stop)
        if valid and verify_obstacles and qp_obstacles:
            obs_ok, _ = _check_world_steps_dual_envelope(
                qp_res.steps,
                ps,
                p_sw_cur,
                qp_obstacles,
                t_now=t_now,
                phi=phi_c,
                is_u1_locked=is_u1_locked,
            )
            if not obs_ok:
                valid = False

        if valid and extend_reference:
            qp_res.steps = self._reconnect_teacher_tail(
                qp_res.steps, list(ref_steps), stance=ps, stance_yaw=psis, obstacles=qp_obstacles,
            )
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
        active_path: SE2Path | None = None,
        trend_sign: float = 0.0,
    ) -> list[LookaheadGoalPair]:
        """Build ordered lookahead / bilateral-bypass goal-pair seeds for Stage 4 A*."""
        eff_path = self._path if active_path is None else active_path
        if eff_path is None or self._direct_goal_pair is not None or self._obj_goal_lio is not None:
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
        eff_astar_lookahead = float(self.cfg.astar_lookahead_m)
        if int(self.cfg.astar_horizon_steps) > 4:
            eff_astar_lookahead = max(
                eff_astar_lookahead,
                min(float(self.cfg.lookahead_m), 0.32 * float(self.cfg.astar_horizon_steps)),
            )
        blocking = detect_blocking_obstacles_np(wp64, obs_tubes, t0=0.0)
        if not blocking:
            nom = extract_lookahead_goal_pair_np(
                wp64,
                lookahead_dist_m=eff_astar_lookahead,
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
                        ox_j = float(obs_tubes[j, 0])
                        oy_j = float(obs_tubes[j, 1])
                        if ox_j >= -r_env_j and (ox_j >= -0.05 or abs(oy_j) <= r_env_j + 0.08):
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
                    if dist_g > 0.82:
                        scale_g = 0.72 / dist_g
                        rejoin_center = np.array(
                            [float(ps[0]) + scale_g * dx_g, float(ps[1]) + scale_g * dy_g],
                            dtype=np.float64,
                        )
                        rejoin_stop = False
                        rejoin_term = False
                        rejoin_dist = 0.72
                    else:
                        rejoin_center = nom.center_xy.copy()
                        rejoin_stop = nom.is_stop_goal
                        rejoin_term = nom.is_terminal
                        rejoin_dist = nom.lookahead_dist_m
                    p_l_r, psi_l_r, p_r_r, psi_r_r = expand_pose_to_foot_pair_np(
                        rejoin_center, rejoin_yaw, z=float(ps[2])
                    )
                    nom = LookaheadGoalPair(
                        p_left=p_l_r,
                        psi_left=float(psi_l_r),
                        p_right=p_r_r,
                        psi_right=float(psi_r_r),
                        center_xy=rejoin_center,
                        yaw=rejoin_yaw,
                        tangent_xy=nom.tangent_xy.copy(),
                        v_ref=max(float(nom.v_ref), 0.45) if not rejoin_stop else nom.v_ref,
                        is_stop_goal=rejoin_stop,
                        is_terminal=rejoin_term,
                        is_inplace_turn=nom.is_inplace_turn,
                        lookahead_dist_m=rejoin_dist,
                        lateral_offset_m=nom.lateral_offset_m,
                        homotopy=nom.homotopy,
                    )
            return [nom]

        raw_seeds = generate_bypass_goal_pairs_np(
            wp64,
            obs_tubes,
            lookahead_dist_m=eff_astar_lookahead,
            origin_xy=ps[:2],
            origin_yaw=psis,
            z=float(ps[2]),
            include_stop_seed=True,
            blocking_info=blocking,
        )
        # Try the wider/clearer bypass side first (respecting ID-free trajectory lateral trend, or open swing side on tie)
        blk0 = blocking[0]
        if trend_sign != 0.0:
            prefer_left = trend_sign > 0.0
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
        self._teacher_start = None
        self._teacher_record = None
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
        ego_intent: Sequence[float] | np.ndarray | None = None,
        exit_ds: bool = False,
        force_replan: bool = False,
        teacher_step_delta: np.ndarray | None = None,
    ) -> FootstepPlan:
        """Execute one hybrid planning cycle and emit :class:`FootstepPlan` + canonical ``17-D g_step``."""
        t0_wall = time.perf_counter()
        req_mode = parse_mode(mode)
        pL3 = _as_pos3(p_left)
        pR3 = _as_pos3(p_right)
        psiL = float(wrap_to_pi_np(psi_left))
        psiR = float(wrap_to_pi_np(psi_right))
        phi_c = float(np.clip(phi, 0.0, 1.0))

        if ego_intent is not None:
            self.set_ego_intent(ego_intent)
        if obstacles is not None:
            self.set_obstacles(obstacles)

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

        # Synthesize rolling 2.25 m virtual SE2Path when operating in ego_intent mode (§3.1(2))
        ps_ref = pR3 if req_mode == MODE_LEFT_SWING else pL3
        psis_ref = psiR if req_mode == MODE_LEFT_SWING else psiL
        (
            virt_path,
            is_ego_vel_cruise,
            is_ego_stop_req,
            local_goal_near,
            ego_goal_pair,
        ) = self._synthesize_ego_virtual_path(mid_xy, ps_ref, psis_ref)
        has_ego_mode = self._ego_intent is not None and self._path is None

        # Update optional HybridGoalAnchor (when set_manipulation_goal was used)
        anchor_source = "se2_path" if self._path is not None else ("ego_intent" if has_ego_mode else "direct")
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
        elif has_ego_mode and ego_goal_pair is not None:
            goal_L = (ego_goal_pair[0], ego_goal_pair[1])
            goal_R = (ego_goal_pair[2], ego_goal_pair[3])
        else:
            goal_L = (pL3.copy(), psiL)
            goal_R = (pR3.copy(), psiR)

        # ------------------------------------------------------------------ ① Terminal / DS-Stop Handling (L3 & §4.2.3)
        if has_ego_mode:
            if is_ego_stop_req:
                if req_mode == MODE_DS_STOP:
                    at_terminal = True
                elif phi_c <= 0.02:
                    # Only enter MODE_DS_STOP at step boundary (phi == 0 after touchdown) when stance is compact & ZMP-captured;
                    # NEVER cut to DS-stop mid-air or during late-touchdown wait (phi = 0.98).
                    dp_rl_s, _ = world_to_local_pose_np(pR3, psiR, pL3, psiL)
                    compact_ds = (
                        abs(float(dp_rl_s[0])) <= G1_DS_MAX_STAGGER_X + 0.06
                        and (G1_MIN_LATERAL_Y - 0.02) <= -float(dp_rl_s[1]) <= (G1_MAX_LATERAL_Y + 0.02)
                    )
                    zmp_ds = dual_foot_zmp_margin(pL3[:2], psiL, pR3[:2], psiR, xi)
                    dcm_ds = math.hypot(float(xi[0] - mid_xy[0]), float(xi[1] - mid_xy[1]))
                    v_ok_ds = True
                    if v_com_mag is not None:
                        v_lim_ds = max(self.cfg.vel_stop_tol, 0.36) if zmp_ds >= 0.0 else self.cfg.vel_stop_tol
                        v_ok_ds = v_com_mag <= v_lim_ds
                    at_terminal = bool(compact_ds and v_ok_ds and (zmp_ds >= -0.02 or dcm_ds <= self.cfg.dcm_stop_tol))
                else:
                    at_terminal = False
            elif is_ego_vel_cruise or not local_goal_near:
                at_terminal = False
            else:
                at_terminal = self._is_at_terminal_goal(pL3, psiL, pR3, psiR, xi, goal_L, goal_R, v_com_mag=v_com_mag)
        else:
            at_terminal = self._is_at_terminal_goal(pL3, psiL, pR3, psiR, xi, goal_L, goal_R, v_com_mag=v_com_mag)

        if req_mode == MODE_DS_STOP and (not exit_ds or at_terminal):
            self._committed_ego_intent = None if self._ego_intent is None else self._ego_intent.copy()
            self._intent_stop_flipped = False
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
        terminal_boundary = phi_c <= 0.08 or (self.teacher is None and phi_c >= 0.95)
        if req_mode != MODE_DS_STOP and at_terminal and terminal_boundary:
            self._committed_ego_intent = None if self._ego_intent is None else self._ego_intent.copy()
            self._intent_stop_flipped = False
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

        # ------------------------------------------------------------------ Resolve Active Frame & Step-1 Hard Lock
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
                pL3,
                psiL,
                path_s,
                t_now,
                self._obstacles,
                goal_L,
                goal_R,
                path_override=virt_path,
                force_non_terminal=is_ego_vel_cruise,
            )
            if ((self.teacher is not None and self._ego_intent is not None) or self.sampler is not None) and self.use_sampler and not force_astar:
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
                if self.teacher is not None and self._ego_intent is not None:
                    p_rl, yaw_rl = world_to_local_pose_np(pR3, psiR, pL3, psiL)
                    ds_decoded, ds_obs_core, sampler_ms = self._teacher_startup(
                        obs34_ds, xi_c_f32, np.array((*p_rl[:2], yaw_rl), dtype=np.float32)
                    )
                else:
                    assert self.sampler is not None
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

        # ------------------------------------------------------------------ ② Touchdown / New-Step Detection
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

        # ------------------------------------------------------------------ ③ Event Triggers & ④ HYBRID_TIER_HOLD_STEP (§4.2.3)
        replan_reason: str = "new_step" if is_new_step else "cadence"
        if (
            self.cfg.step_triggered_hold
            and not is_new_step
            and same_active_step
            and self._committed_steps
            and self._committed_steps[0].foot == expected_swing
        ):
            event_replan = False
            committed_has_stop = bool(
                self._committed_steps[0].is_stop
                or (len(self._committed_steps) >= 2 and self._committed_steps[1].is_stop)
            )
            # Urgent no-cooldown triggers: explicit force, stop_req flip, or hard obstacle penetration (< 0.0)
            if force_replan or force_astar:
                event_replan = True
                replan_reason = "force"
            elif self._intent_stop_flipped or (is_ego_stop_req and not committed_has_stop):
                event_replan = True
                replan_reason = "intent_jump"
            else:
                raw_clr = 10.0
                if self._obstacles:
                    chk_n = min(3, len(self._committed_steps))
                    _, raw_clr = _check_world_steps_dual_envelope(
                        self._committed_steps[:chk_n],
                        ps,
                        p_sw_cur,
                        self._obstacles,
                        t_now=t_now,
                        phi=phi_eff,
                        is_u1_locked=is_u1_locked,
                    )
                if raw_clr < 0.0 and (
                    float(self._committed_clr) >= 0.0 or raw_clr < float(self._committed_clr) - 0.01
                ):
                    event_replan = True
                    replan_reason = "obs_intrusion"
                elif time_due:
                    # 0.08 s-throttled intra-step event triggers (#1 DCM deadband, #2 hysteresis clearance, #3 intent jump)
                    # Trigger #2: narrow-gate hysteresis clearance < min(0.04, committed_clr - 0.02)
                    clr_thresh = min(
                        float(self.cfg.obs_intrusion_min_clr_m),
                        float(self._committed_clr) - float(self.cfg.obs_intrusion_hyst_m),
                    )
                    if self._obstacles and raw_clr < clr_thresh:
                        event_replan = True
                        replan_reason = "obs_intrusion"
                    elif self._check_intent_jump_trigger():
                        event_replan = True
                        replan_reason = "intent_jump"
                    elif phi_eff < 0.95 and self._xi_commit_local is not None:
                        # Trigger #1: forward 3D-LIPM DCM deadband in F_stance_td (suppressed for phi >= 0.95)
                        xi_exp_loc = self._eval_xi_exp_local(phi_eff)
                        if xi_exp_loc is not None:
                            c_td = math.cos(psis)
                            s_td = math.sin(psis)
                            dxi_x = float(xi[0]) - float(ps[0])
                            dxi_y = float(xi[1]) - float(ps[1])
                            xi_cur_lx = c_td * dxi_x + s_td * dxi_y
                            xi_cur_ly = -s_td * dxi_x + c_td * dxi_y
                            dcm_err = math.hypot(
                                xi_cur_lx - float(xi_exp_loc[0]),
                                xi_cur_ly - float(xi_exp_loc[1]),
                            )
                            if dcm_err > float(self.cfg.dcm_replan_deadband_m):
                                event_replan = True
                                replan_reason = "dcm_deadband"

            if not event_replan:
                # ④ HYBRID_TIER_HOLD_STEP: bypass Sampler, Landability, cached_qp, _try_closing_snap,
                # MidSwingTargetLock shrinking clip, and discard/suppress any in-flight async_astar task.
                if self.cfg.async_astar:
                    with self._bg_lock:
                        self._bg_req = None
                        self._bg_result = None
                        self._bg_consumed_seq = self._bg_req_seq
                hold_steps = [s.copy() for s in self._committed_steps]
                hold_xi = (
                    self._committed_xi_traj.copy()
                    if self._committed_xi_traj is not None
                    else np.vstack([xi, xi])
                )
                return self._finalize_swing_plan(
                    eff_mode=eff_mode,
                    stance_foot=stance_foot,
                    ps=ps,
                    psis=psis,
                    psw=psw,
                    p_swing_est=p_swing_est,
                    p_sw_cur=p_sw_cur,
                    t_now=t_now,
                    xi=xi,
                    phi_c=phi_eff,
                    planned_steps=hold_steps,
                    xi_traj=hold_xi,
                    qp_feasible=self._committed_qp_feasible,
                    used_capture_stop=self._committed_used_capture_stop,
                    tier=HYBRID_TIER_HOLD_STEP,
                    selected_mode=self._cached_selected_mode,
                    p_feasible=self._cached_p_feasible,
                    mode_p_feasible=self._cached_mode_p_feasible,
                    mode_obs_clear=self._cached_mode_obs_clear,
                    mode_ranking=self._cached_mode_ranking,
                    mode_min_clr=self._cached_mode_min_clr,
                    sampler_ms=0.0,
                    landability_ms=0.0,
                    qp_ms=0.0,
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
                    commit_plan=False,
                    bypass_target_lock=True,
                )

        # ------------------------------------------------------------------ ⑤ Replan / Legacy Cadence Pipeline
        prev_shifted_steps = self._build_prev_shifted_steps(
            expected_swing, stance_foot, is_new_step=is_new_step
        )
        disable_prev_smoothing = replan_reason in ("obs_intrusion", "intent_jump")

        teacher_active = self.teacher is not None and self._ego_intent is not None and not force_astar
        teacher_decoded: DecodedSamplerOutput | None = None
        teacher_obs_core: np.ndarray | None = None
        startup = self._teacher_start
        self._teacher_start = None
        if teacher_active:
            if ds_decoded is not None:
                teacher_decoded, teacher_obs_core = ds_decoded, ds_obs_core
            elif startup is not None:
                teacher_decoded, teacher_obs_core, startup_ms = startup
                sampler_ms += startup_ms
                ds_first_swing_is_left = bool(teacher_decoded.first_swing_is_left)
            else:
                obs34_teacher = self._build_obs_state_34(
                    eff_mode, phi_eff, t_cur_step, ps, psis, p_sw_cur, psisw, xi,
                    com_pos_xy=com_pos_xy, com_vel_xy=com_vel_xy,
                    pelvis_pos_local=pelvis_pos_local, pelvis_yaw_local=pelvis_yaw_local,
                    v_com_local=v_com_local, swing_vel_local=swing_vel_local,
                    proj_grav_b=proj_grav_b, ang_vel_b=ang_vel_b,
                    active_u1_local=self._locked_u1_local if is_u1_locked else active_u1_local,
                    active_u1_yaw=self._locked_u1_yaw if is_u1_locked else active_u1_yaw,
                )
                teacher_obs_core = extract_landability_obs_core_np(obs34_teacher)
                delta = np.zeros(3, dtype=np.float32)
                shifted = self._prev_committed_steps
                if is_new_step and self._last_stance_foot != stance_foot:
                    shifted = shifted[1:]
                    if teacher_step_delta is not None:
                        delta = np.asarray(teacher_step_delta, dtype=np.float32)
                elif self._last_mode == MODE_DS_STOP:
                    shifted = []
                history = PlanKStep(tuple(shifted[:6])).encode_history(ps, psis, expected_swing)
                t_teacher = time.perf_counter()
                teacher_decoded = self._teacher_decode(
                    self._teacher_observation(obs34_teacher, xi_c_f32), delta, history,
                    phi=phi_eff, active_t1=self._locked_t1 if is_u1_locked else t_cur_step,
                    active_stop1=float(self._locked_stop1) if is_u1_locked else float(bool(active_stop_1)),
                )
                sampler_ms += (time.perf_counter() - t_teacher) * 1e3
            self._teacher_record = {
                "step_id": step_id, "phi": phi_eff, "time_s": t_now,
                "trigger": replan_reason, "candidates": teacher_decoded.steps_se2.tolist(),
                "qp_rejected_modes": [], "nonprogress_modes": [],
            }

        # Safe mid-swing / active-step stop_req capture-stop (§3.1(1) & §4.2.3 Trigger #3):
        # Never cut to MODE_DS_STOP mid-air; allow 1-step stop on u_1 when phi <= 0.65 & ZMP-capturable,
        # otherwise lock u_1 (when phi > 0.65) or decelerate on u_1 and stop cleanly on u_2.
        if has_ego_mode and is_ego_stop_req:
            obs_plan_stop = self._build_padded_obstacles(mid_xy, t_now) if self._obstacles else self._obstacles
            lat_sw = G1_NOMINAL_STANCE_WIDTH if expected_swing == FOOT_LEFT else -G1_NOMINAL_STANCE_WIDTH
            dt_rem_s = max(0.0, (1.0 - phi_eff) * t_cur_step)
            xi_nom_s = ps[:2] + math.exp(self.cfg.omega_0 * dt_rem_s) * (xi - ps[:2])
            dxi_loc_s = rot2d_np(-psis) @ (xi_nom_s - ps[:2])
            dx_stop_1 = float(np.clip(float(dxi_loc_s[0]), -G1_DS_MAX_STAGGER_X, G1_DS_MAX_STAGGER_X))
            sw_stop_w, sw_stop_yaw = local_to_world_pose_np(
                np.array([dx_stop_1, lat_sw, 0.0], dtype=np.float64), 0.0, ps, psis
            )
            sw_stop_w[2] = float(ps[2])
            stop_goal_L = (sw_stop_w, float(sw_stop_yaw)) if expected_swing == FOOT_LEFT else (ps.copy(), psis)
            stop_goal_R = (sw_stop_w, float(sw_stop_yaw)) if expected_swing == FOOT_RIGHT else (ps.copy(), psis)

            if not is_u1_locked:
                snap_stop = self._try_closing_snap(
                    stance_foot,
                    ps,
                    psis,
                    p_sw_cur,
                    xi,
                    stop_goal_L,
                    stop_goal_R,
                    t_now=t_now,
                    phi_c=phi_eff,
                    is_u1_locked=False,
                    obstacles=self._obstacles,
                )
                if snap_stop is not None:
                    snap_steps, xi_td_s, r_cop0_s = snap_stop
                    self._last_replan_time = float(t_now)
                    return self._finalize_swing_plan(
                        eff_mode=eff_mode,
                        stance_foot=stance_foot,
                        ps=ps,
                        psis=psis,
                        psw=psw,
                        p_swing_est=p_swing_est,
                        p_sw_cur=p_sw_cur,
                        t_now=t_now,
                        xi=xi,
                        phi_c=phi_eff,
                        planned_steps=snap_steps,
                        xi_traj=np.vstack([xi_td_s, xi_td_s]),
                        qp_feasible=True,
                        used_capture_stop=False,
                        tier=HYBRID_TIER_CLOSING_SNAP,
                        selected_mode=None,
                        p_feasible=None,
                        mode_p_feasible=(0.0, 0.0, 0.0),
                        mode_obs_clear=(True, True, True),
                        mode_ranking=(),
                        mode_min_clr=(10.0, 10.0, 10.0),
                        sampler_ms=0.0,
                        landability_ms=0.0,
                        qp_ms=0.0,
                        astar_ms=0.0,
                        path_s=path_s,
                        path_progress=path_progress,
                        path_lat_err=path_lat_err,
                        path_yaw_err=path_yaw_err,
                        replanned=True,
                        is_u1_locked=False,
                        same_active_step=same_active_step,
                        step_id=step_id,
                        anchor_source=anchor_source,
                        ds_canonical_u2=ds_canonical_u2,
                        t0_wall=t0_wall,
                        r_cop0_local=r_cop0_s,
                        commit_plan=True,
                    )

            # 2-step capture-stop (locks u_1 when phi > 0.65 and stops on u_2; tries QP first, fallback second)
            fb_steps_s, fb_xi_s = compute_capture_stop_fallback(
                stance_foot,
                ps,
                psis,
                xi_nom_s,
                obstacles=self._obstacles,
                t_now=t_now,
                phi=phi_eff,
                locked_step1=locked_step1,
                v_swing_max=self.cfg.v_swing_max,
                p_swing_cur=p_sw_cur,
                omega_0=self.cfg.omega_0,
                t1_duration=t_cur_step,
            )
            qp_s, qp_s_ok, dt_qp_s = self._solve_qp_with_cop_retry(
                stance_foot,
                ps,
                psis,
                xi,
                fb_steps_s,
                t_now=t_now,
                phi_c=phi_eff,
                locked_step1=locked_step1,
                p_sw_cur=p_sw_cur,
                t_cur_step=t_cur_step,
                is_u1_locked=is_u1_locked,
                obstacles_override=obs_plan_stop,
                prev_shifted_steps=None,
                disable_prev_smoothing=True,
            )
            qp_ms += dt_qp_s
            self._last_replan_time = float(t_now)
            if qp_s_ok and len(qp_s.steps) >= 2:
                out_stop_steps = [s.copy() for s in qp_s.steps]
                if not is_u1_locked:
                    out_stop_steps[0].is_stop = False
                    out_stop_steps[0].ds_duration = self.cfg.ds_dwell_default_s
                for k_st in range(1, len(out_stop_steps)):
                    out_stop_steps[k_st].is_stop = True
                    out_stop_steps[k_st].ds_duration = self.cfg.ds_dwell_stop_s
                self._cached_ref_steps = [s.copy() for s in out_stop_steps]
                return self._finalize_swing_plan(
                    eff_mode=eff_mode,
                    stance_foot=stance_foot,
                    ps=ps,
                    psis=psis,
                    psw=psw,
                    p_swing_est=p_swing_est,
                    p_sw_cur=p_sw_cur,
                    t_now=t_now,
                    xi=xi,
                    phi_c=phi_eff,
                    planned_steps=out_stop_steps,
                    xi_traj=qp_s.xi_traj,
                    qp_feasible=True,
                    used_capture_stop=False,
                    tier=HYBRID_TIER_CLOSING_SNAP,
                    selected_mode=None,
                    p_feasible=None,
                    mode_p_feasible=(0.0, 0.0, 0.0),
                    mode_obs_clear=(True, True, True),
                    mode_ranking=(),
                    mode_min_clr=(10.0, 10.0, 10.0),
                    sampler_ms=0.0,
                    landability_ms=0.0,
                    qp_ms=qp_ms,
                    astar_ms=0.0,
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
                    r_cop0_local=self._last_qp_r_cop0_local,
                    commit_plan=True,
                )

            self._cached_ref_steps = []
            return self._finalize_swing_plan(
                eff_mode=eff_mode,
                stance_foot=stance_foot,
                ps=ps,
                psis=psis,
                psw=psw,
                p_swing_est=p_swing_est,
                p_sw_cur=p_sw_cur,
                t_now=t_now,
                xi=xi,
                phi_c=phi_eff,
                planned_steps=fb_steps_s,
                xi_traj=fb_xi_s,
                qp_feasible=False,
                used_capture_stop=True,
                tier=HYBRID_TIER_CAPTURE_STOP,
                selected_mode=None,
                p_feasible=None,
                mode_p_feasible=(0.0, 0.0, 0.0),
                mode_obs_clear=(True, True, True),
                mode_ranking=(),
                mode_min_clr=(10.0, 10.0, 10.0),
                sampler_ms=0.0,
                landability_ms=0.0,
                qp_ms=qp_ms,
                astar_ms=0.0,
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
                r_cop0_local=(0.0, 0.0),
                commit_plan=True,
            )

        # Terminal Closing Snap Check (disabled during VEL_HEADING cruise or far LOCAL_GOAL >= 0.45 m)
        allow_closing_snap = not (has_ego_mode and (is_ego_vel_cruise or not local_goal_near))
        if allow_closing_snap:
            closing_res = self._try_closing_snap(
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
            if closing_res is not None:
                closing_steps, xi_td_c, r_cop0_c = closing_res
                return self._finalize_swing_plan(
                    eff_mode=eff_mode,
                    stance_foot=stance_foot,
                    ps=ps,
                    psis=psis,
                    psw=psw,
                    p_swing_est=p_swing_est,
                    p_sw_cur=p_sw_cur,
                    t_now=t_now,
                    xi=xi,
                    phi_c=phi_eff,
                    planned_steps=closing_steps,
                    xi_traj=np.vstack([xi_td_c, xi_td_c]),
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
                    r_cop0_local=r_cop0_c,
                    commit_plan=True,
                )

        # Harvest async A* only on active replan / legacy 12.5 Hz cadence ticks (never during HOLD_STEP)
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

        if self.cfg.step_triggered_hold:
            need_replan = True
        else:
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

        # Fast intermediate tick (< 0.08 s mid-step, legacy step_triggered_hold=False mode):
        # run QP on cached horizon without re-running Sampler/A*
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
                prev_shifted_steps=prev_shifted_steps,
                disable_prev_smoothing=disable_prev_smoothing,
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
                    p_sw_cur=p_sw_cur,
                    t_now=t_now,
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
                    r_cop0_local=self._last_qp_r_cop0_local,
                    commit_plan=False,
                )
            # Cached QP failed (e.g. sudden perturbation/obstacle): immediately promote to full replan!
            need_replan = True

        # ------------------------------------------------------------------ Full Replan: Build Local Inputs
        # Encode obs_plan (soft-capped pelvis-sway buffer) so Stage 1 Sampler, Stage 3 QP,
        # and Stage 4 A* all plan against the exact same obstacle clearance envelope.
        path_wp, obs_tubes = self._build_local_path_and_obs(
            ps,
            psis,
            path_s,
            t_now,
            obs_plan,
            goal_L,
            goal_R,
            path_override=virt_path,
            force_non_terminal=is_ego_vel_cruise,
        )

        # Determine whether near a stop region (terminal knot, mid-stop plateau, or blocking obstacle)
        end_goal_xy_2d = 0.5 * (goal_L[0][:2] + goal_R[0][:2])
        dist_to_end_2d = math.hypot(
            float(mid_xy[0] - end_goal_xy_2d[0]),
            float(mid_xy[1] - end_goal_xy_2d[1]),
        )
        if has_ego_mode and (is_ego_vel_cruise or not local_goal_near):
            has_near_terminal = False
        else:
            has_near_terminal = (
                (bool(np.any(path_wp[:5, 5] > 0.5)) and dist_to_end_2d <= 0.68)
                or (self._path is None and virt_path is None)
            )
        has_near_low_v = bool(np.any(path_wp[:4, 4] <= 0.05))
        if self._obstacles:
            has_blocking, has_static_blocking, primary_obs_local_xy = _fast_detect_near_blocking_local(
                path_wp, obs_tubes
            )
        else:
            has_blocking, has_static_blocking, primary_obs_local_xy = False, False, None
        prefer_bypass_over_stop = bool(
            (has_static_blocking or not has_blocking)
            and not has_near_terminal
            and not has_near_low_v
            and not is_ego_stop_req
        )
        allow_step0_stop_dwell = bool(has_near_terminal or has_near_low_v or (has_blocking and not has_static_blocking))

        u_fwd, n_perp = self._extract_intent_forward_axis_world(ps, psis, path_wp)
        if prefer_bypass_over_stop and prev_shifted_steps:
            if len(prev_shifted_steps) >= 2:
                pm_x = 0.5 * (float(prev_shifted_steps[-2].pos[0]) + float(prev_shifted_steps[-1].pos[0]))
                pm_y = 0.5 * (float(prev_shifted_steps[-2].pos[1]) + float(prev_shifted_steps[-1].pos[1]))
            else:
                pm_x = 0.5 * (float(ps[0]) + float(prev_shifted_steps[0].pos[0]))
                pm_y = 0.5 * (float(ps[1]) + float(prev_shifted_steps[0].pos[1]))
            prev_disp = math.hypot(pm_x - float(mid_xy[0]), pm_y - float(mid_xy[1]))
            prev_prog = u_fwd[0] * (pm_x - float(mid_xy[0])) + u_fwd[1] * (pm_y - float(mid_xy[1]))
            prev_had_stop = any(s.is_stop for s in prev_shifted_steps[:2])
            if (
                self._committed_used_capture_stop
                or prev_had_stop
                or prev_disp < 0.12
                or (not has_blocking and prev_prog < 0.08)
            ):
                # Never anchor trajectory continuity or QP w_prev onto a stalled / wait-in-place / capture-stop plan!
                prev_shifted_steps = []
        primary_obs_world_xy: tuple[float, float] | None = None
        if primary_obs_local_xy is not None:
            c_st_p = math.cos(psis)
            s_st_p = math.sin(psis)
            olx_p, oly_p = float(primary_obs_local_xy[0]), float(primary_obs_local_xy[1])
            primary_obs_world_xy = (
                float(ps[0]) + c_st_p * olx_p - s_st_p * oly_p,
                float(ps[1]) + s_st_p * olx_p + c_st_p * oly_p,
            )
        trend_sign = self._resolve_lateral_trend_sign(
            prev_shifted_steps,
            ps,
            mid_xy,
            n_perp,
            has_blocking_obs=has_blocking,
            primary_obs_world_xy=primary_obs_world_xy,
        )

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
        commit_r_cop0_local: tuple[float, float] = (0.0, 0.0)
        stalled_sampler_backup: tuple[list[FootstepTarget], np.ndarray, int, float | None, tuple[float, float]] | None = None

        # ------------------------------------------------------------------ Stage 1-3: Sampler -> Landability -> QP
        if teacher_decoded is not None or (self.use_sampler and self.sampler is not None and not force_astar):
            if teacher_decoded is not None:
                assert teacher_obs_core is not None
                decoded, obs_core_29 = teacher_decoded, teacher_obs_core
            elif is_ds_exit and ds_decoded is not None and ds_obs_core is not None:
                decoded = ds_decoded
                obs_core_29 = ds_obs_core
            else:
                assert self.sampler is not None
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
            if teacher_decoded is not None or type(self.sampler) is NumpyFootstepSampler:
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
            clearance_tubes = self._obstacles
            if teacher_active and self._teacher_esdf is not None:
                clearance_tubes = [ob for ob in self._obstacles if np.linalg.norm(ob.vel_xy) > 0.08]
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
                if clearance_tubes:
                    ok_m, clr_m = _check_chain_xy_dual_envelope(
                        roll_m[0],
                        roll_m[1],
                        roll_m[3],
                        roll_m[4],
                        ps_x,
                        ps_y,
                        sw_x,
                        sw_y,
                        clearance_tubes,
                        t_now=t_now,
                        phi=phi_eff,
                        is_u1_locked=is_u1_locked,
                    )
                    mode_obs_clear.append(ok_m)
                    mode_min_clr.append(clr_m)
                else:
                    mode_obs_clear.append(True)
                    mode_min_clr.append(10.0)
                if teacher_active and self._teacher_esdf is not None:
                    clearance = self._teacher_esdf.clearance(np.column_stack(roll_m[:2]), ps[:2], psis)
                    mode_obs_clear[-1] &= clearance >= 0.0
                    mode_min_clr[-1] = min(mode_min_clr[-1], clearance)

            # Stage 2c: Batched B = 3 NumpyLandabilityHead scoring & mode ranking 1 -> 2 -> 3
            land_pred, dt_land = self._score_modes_landability(
                obs_core_29,
                steps_se2,
                is_ds_exit=is_ds_exit or (teacher_active and startup is not None),
                first_swing_is_left=ds_first_swing_is_left,
                q_legs=q_legs,
                dq_legs=dq_legs,
                xi_contact=xi_c_f32,
            )
            landability_ms += dt_land

            ranked_modes, _ = self._rank_sampler_modes(
                mode_rollouts,
                decoded.pi_probs,
                land_pred,
                mode_obs_clear,
                mode_min_clr,
                ps,
                psis,
                mid_xy,
                path_wp,
                has_blocking,
                primary_obs_local_xy,
                prev_shifted=prev_shifted_steps,
                trend_sign=trend_sign,
                u_fwd=u_fwd,
                n_perp=n_perp,
                prefer_bypass_over_stop=prefer_bypass_over_stop,
            )

            proposed_mode = getattr(self.teacher, "preferred_mode", None) if teacher_active else None
            if proposed_mode is not None:
                ranked_modes.remove(proposed_mode)
                ranked_modes.insert(0, proposed_mode)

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
                    prev_shifted_steps=prev_shifted_steps,
                    disable_prev_smoothing=disable_prev_smoothing,
                )
                qp_ms += dt_qp
                if not qp_ok and self._teacher_record is not None:
                    self._teacher_record["qp_rejected_modes"].append(m)
                if qp_ok:
                    if teacher_active and not is_u1_locked:
                        pair_midpoint = 0.5 * (qp_res.steps[0].xy + qp_res.steps[1].xy)
                        if not local_goal_near and float(np.dot(u_fwd, pair_midpoint - mid_xy)) < -0.025:
                            self._teacher_record["nonprogress_modes"].append(m)
                            continue
                        if (
                            not is_ego_vel_cruise and 0.45 <= dist_to_end_2d <= 0.95
                            and np.linalg.norm(pair_midpoint - end_goal_xy_2d) > dist_to_end_2d - 0.025
                        ):
                            # Resume geometric approach if short-range proposals only circle the target.
                            self._teacher_record["nonprogress_modes"].append(m)
                            continue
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
                        prog_m_qp = u_fwd[0] * float(m2_xy[0] - mid_xy[0]) + u_fwd[1] * float(m2_xy[1] - mid_xy[1])
                        if (
                            is_stop_m
                            or (has_static_blocking and not mode_obs_clear[m])
                            or disp_m < 0.14
                            or (not has_blocking and prog_m_qp < 0.06)
                        ):
                            if stalled_sampler_backup is None:
                                stalled_sampler_backup = (
                                    [s.copy() for s in qp_res.steps],
                                    qp_res.xi_traj,
                                    int(m),
                                    pf_m,
                                    self._last_qp_r_cop0_local,
                                )
                            continue
                    planned_steps = [s.copy() for s in qp_res.steps]
                    xi_traj_out = qp_res.xi_traj
                    tier_out = HYBRID_TIER_SAMPLER_QP
                    qp_feasible_out = True
                    used_capture_stop_out = False
                    selected_mode = int(m)
                    p_feasible_sel = pf_m
                    commit_r_cop0_local = self._last_qp_r_cop0_local
                    self._cached_ref_steps = [s.copy() for s in planned_steps]
                    break

            if has_ego_mode and (is_ego_vel_cruise or not local_goal_near):
                in_terminal_zone = False
            elif has_ego_mode and local_goal_near:
                in_terminal_zone = True
            else:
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
                            ox_j = float(obs_tubes[j, 0])
                            oy_j = float(obs_tubes[j, 1])
                            if ox_j >= -r_env_j and (ox_j >= -0.05 or abs(oy_j) <= r_env_j + 0.08):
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
                            stalled_sampler_backup = (
                                planned_steps,
                                xi_traj_out,
                                selected_mode,
                                p_feasible_sel,
                                commit_r_cop0_local,
                            )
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
                        stalled_sampler_backup = (
                            planned_steps,
                            xi_traj_out,
                            selected_mode,
                            p_feasible_sel,
                            commit_r_cop0_local,
                        )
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
                        prev_shifted_steps=None,
                        disable_prev_smoothing=True,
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
                        commit_r_cop0_local = self._last_qp_r_cop0_local
                        self._cached_ref_steps = [s.copy() for s in planned_steps]
                    else:
                        # Docking blocked or pushed away by DCM/ice: promote to Stage-4 A* (keep sampler backup)
                        if stalled_sampler_backup is None and selected_mode is not None and xi_traj_out is not None:
                            stalled_sampler_backup = (
                                planned_steps,
                                xi_traj_out,
                                selected_mode,
                                p_feasible_sel,
                                commit_r_cop0_local,
                            )
                        planned_steps = None

        # ------------------------------------------------------------------ Stage 4: Spatiotemporal A* Fallback / Baseline
        if planned_steps is None:
            astar_prev_steps = None if stalled_sampler_backup is not None else prev_shifted_steps
            obs_tubes_plan = obs_tubes
            seeds = self._build_astar_seeds(
                path_wp,
                obs_tubes_plan,
                ps,
                psis,
                stance_foot,
                goal_L,
                goal_R,
                path_lat_err=path_lat_err,
                active_path=virt_path,
                trend_sign=trend_sign,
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
                    prev_shifted_steps=astar_prev_steps,
                    disable_prev_smoothing=disable_prev_smoothing,
                )
                qp_ms += dt_qp
                if qp_ok:
                    planned_steps = [s.copy() for s in qp_res.steps]
                    self._mark_astar_stop_flags(planned_steps, seeds[0], goal_L, goal_R, is_u1_locked)
                    xi_traj_out = qp_res.xi_traj
                    tier_out = HYBRID_TIER_ASTAR_QP
                    qp_feasible_out = True
                    used_capture_stop_out = False
                    commit_r_cop0_local = self._last_qp_r_cop0_local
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
                        if len(obs_cur) > int(obs_tubes.shape[0]):
                            obs_raw_ranked = self._rank_obstacles_by_corridor_threat(
                                obs_cur,
                                ps[:2],
                                psis,
                                float(t_now),
                                path_wp,
                                max_keep=int(obs_tubes.shape[0]),
                            )
                        else:
                            obs_raw_ranked = obs_cur
                        obs_tubes_raw = encode_obstacles_local_np(
                            obs_raw_ranked,
                            ps[:2],
                            psis,
                            t_query=float(t_now),
                            num_slots=int(obs_tubes.shape[0]),
                            max_range_m=self.cfg.obs_max_range_m,
                            dtype=np.float32,
                        )
                        seeds_cur = self._build_astar_seeds(
                            path_wp,
                            obs_tubes_raw,
                            ps,
                            psis,
                            stance_foot,
                            goal_L,
                            goal_R,
                            path_lat_err=path_lat_err,
                            active_path=virt_path,
                            trend_sign=trend_sign,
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
                                min_steps=max(SAMPLER_HORIZON_STEPS, int(self.cfg.astar_horizon_steps)),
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
                            if prev_shifted_steps:
                                st_xs = [float(s.pos[0]) for s in st_list]
                                st_ys = [float(s.pos[1]) for s in st_list]
                                sc -= self._compute_traj_continuity_cost(st_xs, st_ys, prev_shifted_steps)
                            seed_side = 1.0 if seed.homotopy == HOMOTOPY_LEFT else -1.0
                            if trend_sign != 0.0 and seed_side == trend_sign and (prog > 0.10 or disp >= 0.16):
                                sc += self.cfg.w_trend_bonus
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
                                min_steps=max(SAMPLER_HORIZON_STEPS, int(self.cfg.astar_horizon_steps)),
                            )
                            astar_ms += (time.perf_counter() - t_a0) * 1e3
                            self._last_astar_time = t_now
                            if not astar_res.steps:
                                continue
                            astar_refs = [s.copy() for s in astar_res.steps]
                        else:
                            astar_refs = [s.copy() for s in precomputed_steps]
                        if not seed.is_stop_goal:
                            for k_idx, s in enumerate(astar_refs):
                                if k_idx == 0 and is_u1_locked:
                                    continue
                                if s.is_stop and s.ds_duration > self.cfg.ds_dwell_default_s:
                                    s.ds_duration = float(self.cfg.ds_dwell_default_s)
                                s.is_stop = False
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
                            prev_shifted_steps=astar_prev_steps,
                            disable_prev_smoothing=disable_prev_smoothing,
                        )
                        qp_ms += dt_qp
                        if qp_ok:
                            planned_steps = [s.copy() for s in qp_res.steps]
                            self._mark_astar_stop_flags(planned_steps, seed, goal_L, goal_R, is_u1_locked)
                            xi_traj_out = qp_res.xi_traj
                            tier_out = HYBRID_TIER_ASTAR_QP
                            qp_feasible_out = True
                            used_capture_stop_out = False
                            commit_r_cop0_local = self._last_qp_r_cop0_local
                            self._cached_astar_steps = [s.copy() for s in astar_refs]
                            self._cached_ref_steps = [s.copy() for s in planned_steps]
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
            bk_steps, bk_xi, bk_m, bk_pf, bk_rcop = stalled_sampler_backup
            planned_steps = bk_steps
            xi_traj_out = bk_xi
            tier_out = HYBRID_TIER_SAMPLER_QP
            qp_feasible_out = True
            used_capture_stop_out = False
            selected_mode = bk_m
            p_feasible_sel = bk_pf
            commit_r_cop0_local = bk_rcop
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
                t1_duration=t_cur_step,
            )
            planned_steps = fb_steps
            xi_traj_out = fb_xi
            tier_out = HYBRID_TIER_CAPTURE_STOP
            qp_feasible_out = False
            used_capture_stop_out = True
            commit_r_cop0_local = (0.0, 0.0)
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
            p_sw_cur=p_sw_cur,
            t_now=t_now,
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
            r_cop0_local=commit_r_cop0_local,
            commit_plan=True,
            has_blocking_obs=has_blocking,
            n_perp=n_perp,
            mid_xy=mid_xy,
            primary_obs_world_xy=primary_obs_world_xy,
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
            for s in planned_steps[1:]:
                s.is_stop = False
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
        p_sw_cur: np.ndarray | None = None,
        t_now: float = 0.0,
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
        r_cop0_local: tuple[float, float] = (0.0, 0.0),
        commit_plan: bool = True,
        bypass_target_lock: bool = False,
        has_blocking_obs: bool = False,
        n_perp: tuple[float, float] = (0.0, 1.0),
        mid_xy: np.ndarray | None = None,
        primary_obs_world_xy: tuple[float, float] | None = None,
    ) -> FootstepPlan:
        """Apply ``MidSwingTargetLock``, enforce zero-drift ``phi > 0.65`` / ``HOLD_STEP`` lock, and encode ``17-D g_step``."""
        _ = ds_canonical_u2  # only applies to MODE_DS_STOP
        _ = same_active_step
        s1_in = planned_steps[0]

        if bypass_target_lock and self._locked_u1_local is not None:
            # HYBRID_TIER_HOLD_STEP (§4.2.3): strictly bypass MidSwingTargetLock shrinking clip;
            # reuse exact committed u_1..u_K with 0.000 m intra-step drift and refresh only phi / T_rem.
            u1_loc = self._locked_u1_local.copy()
            u1_yaw = float(self._locked_u1_yaw)
            t1_out = float(self._locked_t1)
            stop1_out = bool(self._locked_stop1)
            self.target_lock._active_mode = eff_mode
            self.target_lock._active_step_id = step_id
            self.target_lock._last_phi = float(phi_c)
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
        elif is_u1_locked and self._locked_u1_local is not None:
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

        if commit_plan and self._teacher_record is not None:
            self._teacher_record.update(
                tier=tier, selected_mode=selected_mode, mode_ranking=list(mode_ranking),
                mode_clear=list(mode_obs_clear),
                committed=[
                    {"foot": step.foot, "position": step.pos.tolist(), "yaw": step.yaw,
                     "duration": step.step_duration, "stop": step.is_stop}
                    for step in planned_steps
                ],
            )
            self.teacher_trace.append(self._teacher_record)
            self._teacher_record = None

        # Commit plan state in pinned touchdown stance frame F_stance_td (§4.1.2 & §4.2.2)
        if commit_plan:
            self._committed_steps = [s.copy() for s in planned_steps]
            self._prev_committed_steps = [s.copy() for s in planned_steps]
            self._committed_xi_traj = xi_traj.copy()
            self._committed_qp_feasible = bool(qp_feasible)
            self._committed_used_capture_stop = bool(used_capture_stop)

            c_td = math.cos(psis)
            s_td = math.sin(psis)
            dxi_x = float(xi[0]) - float(ps[0])
            dxi_y = float(xi[1]) - float(ps[1])
            self._xi_commit_local = np.array(
                [c_td * dxi_x + s_td * dxi_y, -s_td * dxi_x + c_td * dxi_y],
                dtype=np.float64,
            )
            self._r_cop0_commit_local = np.array(
                [float(r_cop0_local[0]), float(r_cop0_local[1])],
                dtype=np.float64,
            )
            self._phi_commit = float(phi_c)
            self._t1_commit = float(t1_out)

            if self._obstacles:
                sw_chk = psw if p_sw_cur is None else p_sw_cur
                chk_n = min(3, len(planned_steps))
                _, clr_c = _check_world_steps_dual_envelope(
                    planned_steps[:chk_n],
                    ps,
                    sw_chk,
                    self._obstacles,
                    t_now=t_now,
                    phi=phi_c,
                    is_u1_locked=is_u1_locked,
                )
                self._committed_clr = float(clr_c)
            else:
                self._committed_clr = 10.0

            self._committed_ego_intent = None if self._ego_intent is None else self._ego_intent.copy()
            self._intent_stop_flipped = False
            self._obstacles_dirty = False

            if has_blocking_obs and planned_steps:
                mid_ref = 0.5 * (ps[:2] + psw[:2]) if mid_xy is None else mid_xy
                pxs = [float(s.pos[0]) for s in planned_steps]
                pys = [float(s.pos[1]) for s in planned_steps]
                lat_c = self._compute_midpoint_lateral_disp(pxs, pys, ps[:2], mid_ref, n_perp)
                if abs(lat_c) >= 0.10:
                    self._prev_lateral_trend = 1.0 if lat_c > 0.0 else -1.0
                elif primary_obs_world_xy is not None:
                    end_mx = 0.5 * (pxs[-2] + pxs[-1]) if len(pxs) >= 2 else 0.5 * (float(ps[0]) + pxs[0])
                    end_my = 0.5 * (pys[-2] + pys[-1]) if len(pys) >= 2 else 0.5 * (float(ps[1]) + pys[0])
                    side_o = n_perp[0] * (end_mx - primary_obs_world_xy[0]) + n_perp[1] * (
                        end_my - primary_obs_world_xy[1]
                    )
                    if abs(side_o) >= 0.14:
                        self._prev_lateral_trend = 1.0 if side_o > 0.0 else -1.0
            else:
                self._prev_lateral_trend = 0.0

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
    "HYBRID_TIER_HOLD_STEP",
    "HYBRID_TIER_SAMPLER_QP",
    "HybridFootstepPlanner",
    "HybridPlanDiagnostics",
    "HybridPlannerCfg",
    "PathFollowingAStarPlanner",
]
