"""Pure-NumPy SE(2) path lookahead adapter, bilateral obstacle bypass seeds, and scenario sampler.

Zero ``torch``, ``mjlab``, or ``mujoco`` dependencies for PC2 Orin NX deployment and
offline CPU multiprocessing pseudo-label generation (Stage 1 / M2, Decisions B1–B4, D1, D4).

Key capabilities:
  1. Pure-NumPy ``PathFamily`` constants aligned 1:1 with ``supermimic.envs.path_generator``
     (IDs ``0..7``, names, and default sampling weights).
  2. Lookahead target-pair adapter: expands local decoupled SE(2) ``path_waypoints`` ``(N, 6)``
     into hip-roll / anti-crossover valid dual-foot stance pairs ``(p_L, psi_L, p_R, psi_R)``,
     respecting ``is_terminal`` closing stops, ``mid_stop`` zero-speed plateaus, ``strafe``,
     ``backward``, and stationary ``inplace_turn``.
  3. Near-field obstacle blocking detector and explicit bilateral (left/right) + optional
     stop/yield bypass goal-pair seed generator.
  4. Multimodal ``SpatiotemporalFootstepAStar`` + backward-normalized ``DCMFootstepQP`` reference
     planner producing up to ``R_max = 3`` distinct ``K = 4``-step chained relative trajectories
     with 100% ``check_step_kinematics`` legality (bidirectional ``0.15 m`` anti-crossover,
     asymmetric yaw, ``1.35`` ellipsoid, float32-safe), monotone ``ref_stop``, strict
     ``phi > 0.65`` step-0 target lock, and ``DS-stop`` exit support.
  5. Offline pure-NumPy scenario sampler matching the locked ``34-D`` ``obs_state`` layout
     (spec §5.2.3 & ``landability_np.py`` / ``step_outcome_buffer.py``, upright
     ``proj_grav = [0, 0, -1]``) across all 8 path families and 4 gait phase buckets.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from supermimic.planner.dcm_dcbf_qp import DCMFootstepQP, compute_capture_stop_fallback
from supermimic.planner.path_utils import (
    DEFAULT_OBS_NUM_SLOTS,
    DEFAULT_PATH_LOOKAHEAD_M,
    DEFAULT_PATH_NUM_WAYPOINTS,
    DEFAULT_YAW_PROGRESS_SCALE,
    PATH_WAYPOINT_DIM,
    SE2Path,
    encode_obstacles_local_np,
    resample_path_local_np,
)
from supermimic.planner.spatiotemporal_astar import (
    SpatiotemporalFootstepAStar,
    check_dual_envelope_collision,
    check_step_kinematics,
)
from supermimic.planner.terminal_stance import check_hip_roll_stance_feasible
from supermimic.planner.types import (
    FOOT_LEFT,
    FOOT_RIGHT,
    G1_COM_HEIGHT,
    G1_DS_MAX_STAGGER_X,
    G1_ELLIPSOID_LIMIT,
    G1_FOOT_COLLISION_RADIUS,
    G1_FREEZE_PHI_LOCK,
    G1_GRAVITY,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_ANTI_CROSSOVER_Y,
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
    FootstepTarget,
    clamp_u1_local_np,
    local_to_world_pose_np,
    parse_mode,
    world_to_local_pose_np,
    wrap_to_pi_np,
)

# ---------------------------------------------------------------------------
# Locked Path Family, Homotopy, Phase Bucket & Schema Constants (Pure NumPy)
# ---------------------------------------------------------------------------


class PathFamily(IntEnum):
    """Canonical 8 random SE(2) path families aligned with ``supermimic.envs.path_generator``."""

    STRAIGHT = 0
    ARC = 1
    S_CURVE = 2
    STRAFE = 3
    BACKWARD = 4
    INPLACE_TURN = 5
    MID_STOP = 6
    TERMINAL_STOP = 7


PATH_STRAIGHT: int = int(PathFamily.STRAIGHT)
PATH_ARC: int = int(PathFamily.ARC)
PATH_S_CURVE: int = int(PathFamily.S_CURVE)
PATH_STRAFE: int = int(PathFamily.STRAFE)
PATH_BACKWARD: int = int(PathFamily.BACKWARD)
PATH_INPLACE_TURN: int = int(PathFamily.INPLACE_TURN)
PATH_MID_STOP: int = int(PathFamily.MID_STOP)
PATH_TERMINAL_STOP: int = int(PathFamily.TERMINAL_STOP)
NUM_PATH_FAMILIES: int = len(PathFamily)

PATH_FAMILY_NAMES: tuple[str, ...] = (
    "straight",
    "arc",
    "s_curve",
    "strafe",
    "backward",
    "inplace_turn",
    "mid_stop",
    "terminal_stop",
)

DEFAULT_PATH_FAMILY_WEIGHTS: tuple[float, ...] = (
    0.18,  # straight
    0.16,  # arc
    0.14,  # s_curve
    0.10,  # strafe
    0.10,  # backward
    0.10,  # inplace_turn
    0.10,  # mid_stop
    0.12,  # terminal_stop
)

HOMOTOPY_INVALID: int = -1
HOMOTOPY_NOMINAL: int = 0
HOMOTOPY_LEFT: int = 1
HOMOTOPY_RIGHT: int = 2
HOMOTOPY_STOP: int = 3

PHASE_BUCKET_NAMES: tuple[str, ...] = (
    "phi_zero",
    "mid_swing",
    "locked_late_swing",
    "ds_stop",
)

DEFAULT_PHASE_BUCKET_WEIGHTS: tuple[float, ...] = (
    0.30,  # phi_zero (phi == 0.0, L/R swing)
    0.35,  # mid_swing (0 < phi <= 0.65, L/R swing)
    0.20,  # locked_late_swing (0.65 < phi <= 0.98, L/R swing)
    0.15,  # ds_stop (mode == 2, phi == 1.0, T_rem == 0.0)
)

SAMPLER_LABEL_SCHEMA_VERSION: int = 1
SAMPLER_OBS_STATE_DIM: int = 34
SAMPLER_CONTACT_XI_DIM: int = 6
SAMPLER_HORIZON_STEPS: int = 4
SAMPLER_MAX_REFS: int = 3

# Exact float32 upper clamp strictly <= G1_STEP_T_MAX (0.55) when cast back to float64
_F32_STEP_T_MAX: float = float(np.nextafter(np.float32(G1_STEP_T_MAX), np.float32(0.0)))
_F32_STEP_T_MIN: float = float(np.float32(G1_STEP_T_MIN))  # 0.30000001192092896 >= 0.30
_F32_ELL_MARGIN: float = 1.0e-4
_F32_BOX_MARGIN: float = 2.0e-5
_DEFAULT_PATH_NUM_KNOTS: int = 32
_DEFAULT_OBS_HEIGHT: float = 1.70
_SOLE_COP_HALF_LEN: float = 0.075
_SOLE_COP_HALF_WID: float = 0.035
_INPLACE_MAX_GOAL_YAW_RAD: float = 1.05


def get_planner_bounds_dict() -> dict[str, float]:
    """Return canonical ``planner/types.py`` B4 bounds dictionary for dataset metadata."""
    return {
        "G1_MAX_DX_FWD": float(G1_MAX_DX_FWD),
        "G1_MAX_DX_BWD": float(G1_MAX_DX_BWD),
        "G1_MIN_LATERAL_Y": float(G1_MIN_LATERAL_Y),
        "G1_MIN_ANTI_CROSSOVER_Y": float(G1_MIN_ANTI_CROSSOVER_Y),
        "G1_MAX_LATERAL_Y": float(G1_MAX_LATERAL_Y),
        "G1_MAX_DPSI_INWARD": float(G1_MAX_DPSI_INWARD),
        "G1_MAX_DPSI_OUTWARD": float(G1_MAX_DPSI_OUTWARD),
        "G1_ELLIPSOID_LIMIT": float(G1_ELLIPSOID_LIMIT),
        "G1_V_SWING_MAX": float(G1_V_SWING_MAX),
        "G1_RETARGET_PERT_CAP": float(G1_RETARGET_PERT_CAP),
        "G1_DS_MAX_STAGGER_X": float(G1_DS_MAX_STAGGER_X),
        "G1_STEP_T_MIN": float(G1_STEP_T_MIN),
        "G1_STEP_T_MAX": float(G1_STEP_T_MAX),
        "G1_RETARGET_PHI_MAX": float(G1_RETARGET_PHI_MAX),
        "G1_FREEZE_PHI_LOCK": float(G1_FREEZE_PHI_LOCK),
        "G1_NOMINAL_STANCE_WIDTH": float(G1_NOMINAL_STANCE_WIDTH),
        "G1_UPPER_BODY_RADIUS": float(G1_UPPER_BODY_RADIUS),
        "G1_FOOT_COLLISION_RADIUS": float(G1_FOOT_COLLISION_RADIUS),
        "G1_COM_HEIGHT": float(G1_COM_HEIGHT),
        "G1_GRAVITY": float(G1_GRAVITY),
        "G1_OMEGA_0": float(G1_OMEGA_0),
    }


# ---------------------------------------------------------------------------
# Structured Return Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class LookaheadGoalPair:
    """Expanded SE(2) dual-foot lookahead goal pair with homotopy metadata."""

    p_left: np.ndarray  # (3,) float64 sole center [x, y, z]
    psi_left: float  # heading yaw [rad]
    p_right: np.ndarray  # (3,) float64 sole center [x, y, z]
    psi_right: float  # heading yaw [rad]
    center_xy: np.ndarray  # (2,) float64 midpoint [x, y]
    yaw: float  # target heading yaw [rad]
    tangent_xy: np.ndarray  # (2,) float64 unit path tangent in output frame
    v_ref: float  # reference speed at lookahead [m/s]
    is_stop_goal: bool  # True for terminal stop / mid-stop plateau / completing in-place turn
    is_terminal: bool  # True if lookahead reached path is_terminal knot
    is_inplace_turn: bool  # True for stationary rotating path
    lookahead_dist_m: float  # effective arc-length (or virtual yaw progress) distance [m]
    lateral_offset_m: float  # signed perpendicular offset applied (+left, -right) [m]
    homotopy: int = HOMOTOPY_NOMINAL
    bias_waypoint_xy: np.ndarray | None = None


@dataclass
class BlockingObstacleInfo:
    """Description of a dynamic obstacle tube obstructing the local SE(2) path ahead."""

    obs_index: int
    obstacle: DynamicObstacleTube
    s_path: float  # arc length along path_waypoints [m]
    t_hit: float  # estimated arrival time at s_path [s]
    min_clearance_m: float  # signed clearance ||p - c(t)|| - (r(t) + robot_radius) [m]
    signed_lateral_m: float  # dot(c(t_hit) - p_path(s_path), left_normal) [m]
    path_point_xy: np.ndarray  # (2,) float64
    tangent_xy: np.ndarray  # (2,) float64 unit tangent
    obs_center_at_hit: np.ndarray  # (2,) float64
    obs_radius_at_hit: float


@dataclass
class MultimodalPlanResult:
    """Multimodal ``K = 4``-step chained relative footstep pseudo-labels."""

    ref_steps: np.ndarray  # (R_max, K, 4) float32 [dx, dy, dpsi, T_k]
    ref_stop: np.ndarray  # (R_max, K) float32 monotone in {0.0, 1.0}
    ref_valid: np.ndarray  # (R_max,) uint8 in {0, 1}
    ref_homotopy: np.ndarray  # (R_max,) int8 in {-1, 0, 1, 2, 3}
    ref_weights: np.ndarray  # (R_max,) float32 non-negative, sums to 1 over valid refs
    first_swing_is_left: float  # 1.0 if step 0 swings Left, 0.0 if Right
    is_blocking_obstacle: bool
    is_bilateral: bool
    used_astar: bool
    used_qp: bool
    per_ref_used_astar: tuple[bool, ...]
    per_ref_used_qp: tuple[bool, ...]
    per_ref_signed_lateral: tuple[float, ...]
    per_ref_min_clearance: tuple[float, ...]
    blocking_obstacles: list[BlockingObstacleInfo]
    solve_time_ms: float


@dataclass
class OfflineScenario:
    """Single offline pure-NumPy scenario sample ready for label generation."""

    obs_state: np.ndarray  # (34,) float32 in reference F_stance
    xi_contact: np.ndarray  # (6,) float32 normalized in [-1, 1]
    path_waypoints: np.ndarray  # (N, 6) float32 in reference F_stance
    obs_tubes: np.ndarray  # (M, 7) float32 in reference F_stance
    obstacles: list[DynamicObstacleTube]  # valid obstacles in reference F_stance
    mode: int  # 0=L_swing, 1=R_swing, 2=DS_stop
    phi: float  # in [0, 1] (1.0 for DS_stop)
    active_t1: float  # active step duration [s]
    active_stop1: float  # 0.0 or 1.0
    active_u1_local: np.ndarray  # (5,) float32 [dx1, dy1, dz1, cos_dpsi1, sin_dpsi1]
    active_u1_yaw: float  # float32-rounded dpsi1 [rad]
    p_swing_local: np.ndarray  # (3,) float64
    psi_swing_local: float
    p_swing_start_local: np.ndarray  # (3,) float64
    xi_dcm_local: np.ndarray  # (2,) float64
    first_swing_is_left: float  # 1.0 or 0.0
    path_family: int  # 0..7
    phase_bucket: str  # one of PHASE_BUCKET_NAMES
    has_obstacles: bool
    intended_blocking: bool


# ---------------------------------------------------------------------------
# Internal Validation, Projection & Physics Helpers
# ---------------------------------------------------------------------------


def _validate_path_waypoints(path_waypoints: np.ndarray) -> np.ndarray:
    wp = np.asarray(path_waypoints, dtype=np.float64)
    if wp.ndim != 2 or wp.shape[1] != PATH_WAYPOINT_DIM or wp.shape[0] == 0:
        raise ValueError(
            f"Expected path_waypoints with shape (N, {PATH_WAYPOINT_DIM}) and N >= 1, got {wp.shape}."
        )
    return wp


def decode_obs_tubes_local_np(
    obs_tubes: Sequence[DynamicObstacleTube] | np.ndarray | None,
    *,
    t0: float = 0.0,
    default_height: float = _DEFAULT_OBS_HEIGHT,
) -> list[DynamicObstacleTube]:
    """Normalize ``(M, 7)`` / ``(M, 6)`` obstacle array or tube sequence to ``list[DynamicObstacleTube]``."""
    if obs_tubes is None:
        return []
    if isinstance(obs_tubes, np.ndarray):
        arr = np.asarray(obs_tubes, dtype=np.float64)
        if arr.size == 0:
            return []
        if arr.ndim != 2 or arr.shape[1] not in (6, 7):
            raise ValueError(
                f"Expected obs_tubes array with shape (M, 6) or (M, 7), got {arr.shape}."
            )
        out: list[DynamicObstacleTube] = []
        has_mask = arr.shape[1] == 7
        for i in range(arr.shape[0]):
            if has_mask and arr[i, 6] <= 0.5:
                continue
            out.append(
                DynamicObstacleTube(
                    pos_xy=arr[i, 0:2],
                    vel_xy=arr[i, 2:4],
                    radius=float(max(0.0, arr[i, 4])),
                    sigma_v=float(max(0.0, arr[i, 5])),
                    t0=float(t0),
                    height=float(default_height),
                    obs_id=i,
                )
            )
        return out
    items = list(obs_tubes)
    if not items:
        return []
    if isinstance(items[0], DynamicObstacleTube):
        out_list: list[DynamicObstacleTube] = []
        for i, item in enumerate(items):
            if not isinstance(item, DynamicObstacleTube):
                raise TypeError(
                    f"Mixed obs_tubes element at index {i}: expected DynamicObstacleTube, got {type(item).__name__}."
                )
            out_list.append(item)
        return out_list
    return decode_obs_tubes_local_np(
        np.asarray(items, dtype=np.float64),
        t0=t0,
        default_height=default_height,
    )


def _projected_gravity_from_rp_np(roll: float, pitch: float) -> np.ndarray:
    """Body-frame projected gravity matching ``step_outcome_buffer._projected_gravity`` (upright -> ``[0, 0, -1]``)."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    # q = q_y(pitch) * q_x(roll) in (w, x, y, z) convention
    w = cp * cr
    x = cp * sr
    y = sp * cr
    z = -sp * sr
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm > 1e-12:
        w /= norm
        x /= norm
        y /= norm
        z /= norm
    gx = 2.0 * (w * y - x * z)
    gy = -2.0 * (y * z + w * x)
    gz = 2.0 * (x * x + y * y) - 1.0
    vec = np.array([gx, gy, gz], dtype=np.float64)
    vn = float(np.linalg.norm(vec))
    return vec / vn if vn > 1e-12 else np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _step_f32_kinematics_ok(foot_stance: int, dx: float, dy: float, dpsi: float) -> bool:
    """Check ``check_step_kinematics`` strictly on float32-rounded relative step parameters."""
    dx_f = float(np.float32(dx))
    dy_f = float(np.float32(dy))
    dp_f = float(np.float32(wrap_to_pi_np(dpsi)))
    return check_step_kinematics(0.0, 0.0, 0.0, foot_stance, dx_f, dy_f, dp_f, 1 - foot_stance)


def _project_step_f32_safe(
    foot_stance: int,
    dx: float,
    dy: float,
    dpsi: float,
) -> tuple[float, float, float]:
    """Project relative step ``(dx, dy, dpsi)`` so its ``float32`` value passes ``check_step_kinematics``."""
    foot_swing = 1 - foot_stance
    mode_sw = MODE_LEFT_SWING if foot_swing == FOOT_LEFT else MODE_RIGHT_SWING
    sign_y = 1.0 if foot_swing == FOOT_LEFT else -1.0

    pos_c, yaw_c = clamp_u1_local_np(mode_sw, np.array([dx, dy, 0.0], dtype=np.float64), float(dpsi))
    dx_c = float(pos_c[0])
    dy_c = float(pos_c[1])
    dp_c = float(wrap_to_pi_np(yaw_c))

    if _step_f32_kinematics_ok(foot_stance, dx_c, dy_c, dp_c):
        return float(np.float32(dx_c)), float(np.float32(dy_c)), float(np.float32(dp_c))

    # Pull slightly inward from box/reverse/ellipsoid boundaries to survive float32 rounding
    dx_c = float(np.clip(dx_c, -G1_MAX_DX_BWD + _F32_BOX_MARGIN, G1_MAX_DX_FWD - _F32_BOX_MARGIN))
    dy_out = float(
        np.clip(sign_y * dy_c, G1_MIN_LATERAL_Y + _F32_BOX_MARGIN, G1_MAX_LATERAL_Y - _F32_BOX_MARGIN)
    )
    dp_c = sign_y * float(
        np.clip(sign_y * dp_c, -G1_MAX_DPSI_INWARD + _F32_BOX_MARGIN, G1_MAX_DPSI_OUTWARD - _F32_BOX_MARGIN)
    )
    for shrink in (0.9995, 0.995, 0.98, 0.95, 0.90, 0.75, 0.50, 0.0):
        dx_s = dx_c * shrink
        dy_s = sign_y * (G1_NOMINAL_STANCE_WIDTH + (dy_out - G1_NOMINAL_STANCE_WIDTH) * shrink)
        dp_s = dp_c * shrink
        dx_lim = G1_MAX_DX_FWD if dx_s >= 0.0 else G1_MAX_DX_BWD
        ell = (
            (dx_s / dx_lim) ** 2
            + ((abs(dy_s) - G1_NOMINAL_STANCE_WIDTH) / 0.16) ** 2
            + (dp_s / 0.52) ** 2
        )
        if ell > G1_ELLIPSOID_LIMIT - _F32_ELL_MARGIN:
            sc = math.sqrt((G1_ELLIPSOID_LIMIT - _F32_ELL_MARGIN) / ell)
            dx_s *= sc
            dy_s = sign_y * (G1_NOMINAL_STANCE_WIDTH + (abs(dy_s) - G1_NOMINAL_STANCE_WIDTH) * sc)
            dp_s *= sc
        if _step_f32_kinematics_ok(foot_stance, dx_s, dy_s, dp_s):
            return float(np.float32(dx_s)), float(np.float32(dy_s)), float(np.float32(dp_s))

    return 0.0, float(np.float32(sign_y * G1_NOMINAL_STANCE_WIDTH)), 0.0


def _clamp_step_t_f32_safe(t_k: float) -> float:
    return float(np.clip(np.float32(t_k), np.float32(_F32_STEP_T_MIN), np.float32(_F32_STEP_T_MAX)))


def _canonical_ds_step(foot_stance: int) -> tuple[float, float, float, float]:
    """Canonical post-stop DS placement ``(dx=0.0, dy=sign_y*0.24, dpsi=0.0, T=0.30)``."""
    sign_y = 1.0 if (1 - foot_stance) == FOOT_LEFT else -1.0
    return 0.0, float(np.float32(sign_y * G1_NOMINAL_STANCE_WIDTH)), 0.0, _F32_STEP_T_MIN


def _ref_chain_xi_eq(
    refs_seq: Sequence[FootstepTarget],
    p_stance: np.ndarray,
    *,
    phi: float,
    locked_step1: FootstepTarget | None,
    n_steps: int,
    omega_0: float,
) -> tuple[float, float, float]:
    """Exact zero-CoP equilibrium touchdown DCM ``xi_eq`` (mirrors ``HierarchicalFootstepPlanner``)."""
    m_len = min(len(refs_seq), n_steps)
    if m_len == 0:
        return float(p_stance[0]), float(p_stance[1]), 0.78
    r_pts: list[tuple[float, float]] = []
    r_durs: list[float] = []
    r_ds: list[float] = []
    for j_r in range(m_len):
        st_j = (
            locked_step1
            if (j_r == 0 and locked_step1 is not None and phi > G1_RETARGET_PHI_MAX)
            else refs_seq[j_r]
        )
        r_pts.append((float(st_j.pos[0]), float(st_j.pos[1])))
        r_durs.append(float(np.clip(st_j.step_duration, G1_STEP_T_MIN, G1_STEP_T_MAX)))
        r_ds.append(max(0.0, float(st_j.ds_duration)))
    if m_len == 1:
        return r_pts[0][0], r_pts[0][1], 0.78
    s_cur = 1.0
    s_first = 1.0
    ex_acc = 0.0
    ey_acc = 0.0
    for j_r in range(m_len - 1):
        s_nxt = s_cur * math.exp(-omega_0 * (r_durs[j_r + 1] + r_ds[j_r]))
        if j_r == 0:
            s_first = s_nxt
        wj = s_cur - s_nxt
        ex_acc += wj * r_pts[j_r][0]
        ey_acc += wj * r_pts[j_r][1]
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


def _chain_world_steps_to_relative(
    steps_world: Sequence[FootstepTarget],
    eff_stance_foot: int,
    p_stance: np.ndarray,
    psi_stance: float,
    horizon_steps: int,
    *,
    is_locked: bool,
    locked_rel_step0: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Convert world ``FootstepTarget`` chain into float32-safe relative ``(K, 4)`` ``[dx, dy, dpsi, T_k]``."""
    rel = np.zeros((horizon_steps, 4), dtype=np.float32)
    cur_foot = int(eff_stance_foot)
    cur_pos = np.array([float(p_stance[0]), float(p_stance[1]), 0.0], dtype=np.float64)
    cur_yaw = float(wrap_to_pi_np(psi_stance))

    for k in range(horizon_steps):
        if k == 0 and is_locked and locked_rel_step0 is not None:
            dx_f, dy_f, dp_f, tk_f = locked_rel_step0
            rel[0, 0] = np.float32(dx_f)
            rel[0, 1] = np.float32(dy_f)
            rel[0, 2] = np.float32(dp_f)
            rel[0, 3] = np.float32(tk_f)
            cur_pos, cur_yaw = local_to_world_pose_np(
                np.array([float(rel[0, 0]), float(rel[0, 1]), 0.0], dtype=np.float64),
                float(rel[0, 2]),
                cur_pos,
                cur_yaw,
            )
            cur_foot = 1 - cur_foot
            continue

        if k < len(steps_world):
            st = steps_world[k]
            dp_loc, dpsi_loc = world_to_local_pose_np(st.pos, st.yaw, cur_pos, cur_yaw)
            dx_c, dy_c, dp_c = _project_step_f32_safe(
                cur_foot, float(dp_loc[0]), float(dp_loc[1]), float(dpsi_loc)
            )
            tk_c = _clamp_step_t_f32_safe(st.step_duration)
        else:
            dx_c, dy_c, dp_c, tk_c = _canonical_ds_step(cur_foot)

        rel[k, 0] = np.float32(dx_c)
        rel[k, 1] = np.float32(dy_c)
        rel[k, 2] = np.float32(dp_c)
        rel[k, 3] = np.float32(tk_c)
        cur_pos, cur_yaw = local_to_world_pose_np(
            np.array([float(rel[k, 0]), float(rel[k, 1]), 0.0], dtype=np.float64),
            float(rel[k, 2]),
            cur_pos,
            cur_yaw,
        )
        cur_foot = 1 - cur_foot
    return rel


def _rollout_relative_steps_world(
    rel_steps: np.ndarray,
    eff_stance_foot: int,
    p_stance: np.ndarray,
    psi_stance: float,
    *,
    phi_plan: float,
    ds_durations: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray, np.ndarray]:
    """Roll out ``(K, 4)`` chained relative steps into world poses, foot IDs, and step intervals."""
    k_len = int(rel_steps.shape[0])
    pos_w = np.zeros((k_len, 2), dtype=np.float64)
    yaw_w = np.zeros((k_len,), dtype=np.float64)
    feet: list[int] = []
    t_starts = np.zeros((k_len,), dtype=np.float64)
    t_durs = np.zeros((k_len,), dtype=np.float64)

    cur_foot = int(eff_stance_foot)
    cur_pos = np.array([float(p_stance[0]), float(p_stance[1]), 0.0], dtype=np.float64)
    cur_yaw = float(wrap_to_pi_np(psi_stance))
    t_acc = 0.0
    phi_c = float(np.clip(phi_plan, 0.0, 1.0))

    for k in range(k_len):
        dx = float(rel_steps[k, 0])
        dy = float(rel_steps[k, 1])
        dp = float(rel_steps[k, 2])
        tk = float(rel_steps[k, 3])
        nxt_pos, nxt_yaw = local_to_world_pose_np(
            np.array([dx, dy, 0.0], dtype=np.float64), dp, cur_pos, cur_yaw
        )
        pos_w[k] = nxt_pos[:2]
        yaw_w[k] = float(nxt_yaw)
        nxt_foot = 1 - cur_foot
        feet.append(nxt_foot)
        eff_dt = max(0.02, (1.0 - phi_c) * tk) if (k == 0 and phi_c > 0.0) else tk
        t_starts[k] = t_acc
        t_durs[k] = eff_dt
        ds_k = 0.05 if ds_durations is None or k >= len(ds_durations) else max(0.0, float(ds_durations[k]))
        t_acc += eff_dt + ds_k
        cur_pos = nxt_pos
        cur_yaw = float(nxt_yaw)
        cur_foot = nxt_foot

    return pos_w, yaw_w, feet, t_starts, t_durs


def _verify_chain_kinematics_and_collision(
    rel_steps: np.ndarray,
    eff_stance_foot: int,
    p_stance: np.ndarray,
    psi_stance: float,
    p_swing_start: np.ndarray,
    obstacles: list[DynamicObstacleTube],
    *,
    phi_plan: float,
    is_locked: bool,
    ds_durations: Sequence[float] | None = None,
) -> tuple[bool, bool, float]:
    """Return ``(kin_ok, col_free, min_clearance)`` for a ``(K, 4)`` float32 relative step chain."""
    k_len = int(rel_steps.shape[0])
    cur_foot = int(eff_stance_foot)
    for k in range(k_len):
        dx = float(rel_steps[k, 0])
        dy = float(rel_steps[k, 1])
        dp = float(rel_steps[k, 2])
        tk = float(rel_steps[k, 3])
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dp) and math.isfinite(tk)):
            return False, False, -10.0
        if not (k == 0 and is_locked) and (tk < G1_STEP_T_MIN - 1e-6 or tk > G1_STEP_T_MAX + 1e-6):
            return False, False, -10.0
        if not check_step_kinematics(0.0, 0.0, 0.0, cur_foot, dx, dy, dp, 1 - cur_foot):
            return False, False, -10.0
        cur_foot = 1 - cur_foot

    if not obstacles:
        return True, True, 10.0

    pos_w, _, _, t_starts, t_durs = _rollout_relative_steps_world(
        rel_steps,
        eff_stance_foot,
        p_stance,
        psi_stance,
        phi_plan=phi_plan,
        ds_durations=ds_durations,
    )
    prev_st = np.asarray(p_stance, dtype=np.float64)[:2]
    prev_sw = np.asarray(p_swing_start, dtype=np.float64)[:2]
    min_clear = 10.0
    col_free = True
    for k in range(k_len):
        ds_k = 0.05 if ds_durations is None or k >= len(ds_durations) else max(0.0, float(ds_durations[k]))
        ok_k, clr_k = check_dual_envelope_collision(
            float(prev_st[0]),
            float(prev_st[1]),
            float(prev_sw[0]),
            float(prev_sw[1]),
            float(pos_w[k, 0]),
            float(pos_w[k, 1]),
            float(t_starts[k]),
            float(t_durs[k]),
            ds_k,
            obstacles,
        )
        if not (k == 0 and is_locked):
            if not ok_k:
                col_free = False
            min_clear = min(min_clear, float(clr_k))
        prev_sw = prev_st
        prev_st = pos_w[k]
    return True, col_free, min_clear


def _compute_signed_lateral_wrt_obstacle(
    pos_w: np.ndarray,
    p_stance: np.ndarray,
    p_swing: np.ndarray,
    t_starts: np.ndarray,
    t_durs: np.ndarray,
    blk: BlockingObstacleInfo,
) -> tuple[float, float]:
    """Compute ``(signed_lateral_m, min_abs_along_m)`` of body midpoint path wrt ``blk``."""
    tx, ty = float(blk.tangent_xy[0]), float(blk.tangent_xy[1])
    nx, ny = -ty, tx

    # Build body midpoint trajectory nodes (m_0 = current midpoint, m_{k+1} = 0.5*(p_k + p_{k-1}))
    k_len = int(pos_w.shape[0])
    mids = np.zeros((k_len + 1, 2), dtype=np.float64)
    times = np.zeros((k_len + 1,), dtype=np.float64)
    mids[0] = 0.5 * (np.asarray(p_stance, dtype=np.float64)[:2] + np.asarray(p_swing, dtype=np.float64)[:2])
    times[0] = 0.0
    prev = np.asarray(p_stance, dtype=np.float64)[:2]
    for k in range(k_len):
        mids[k + 1] = 0.5 * (prev + pos_w[k])
        times[k + 1] = float(t_starts[k] + t_durs[k])
        prev = pos_w[k]

    best_abs_along = float("inf")
    best_lat = 0.0
    obs = blk.obstacle
    for i in range(k_len):
        pa = mids[i]
        pb = mids[i + 1]
        ta = times[i]
        tb = times[i + 1]
        for s in (0.25, 0.50, 0.75, 1.0):
            pm = pa + s * (pb - pa)
            tm = ta + s * (tb - ta)
            c = obs.center_at(tm)
            rx = float(pm[0] - c[0])
            ry = float(pm[1] - c[1])
            along = abs(rx * tx + ry * ty)
            if along < best_abs_along:
                best_abs_along = along
                best_lat = rx * nx + ry * ny
    return float(best_lat), float(best_abs_along)


def _apply_monotone_stop_and_canonical_ds(
    rel_steps: np.ndarray,
    ref_stop: np.ndarray,
    eff_stance_foot: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce monotone ``ref_stop`` and canonical DS hold strictly after the first ``stop == 1``."""
    steps_out = np.asarray(rel_steps, dtype=np.float32).copy()
    stop_bin = (np.asarray(ref_stop, dtype=np.float32) >= 0.5).astype(np.float32)
    stop_out = np.maximum.accumulate(stop_bin).astype(np.float32)
    stop_idxs = np.flatnonzero(stop_out > 0.5)
    if stop_idxs.size > 0:
        first_stop = int(stop_idxs[0])
        k_len = int(steps_out.shape[0])
        for j in range(first_stop + 1, k_len):
            st_foot_j = (int(eff_stance_foot) + j) % 2
            dx_ds, dy_ds, dp_ds, t_ds = _canonical_ds_step(st_foot_j)
            steps_out[j, 0] = np.float32(dx_ds)
            steps_out[j, 1] = np.float32(dy_ds)
            steps_out[j, 2] = np.float32(dp_ds)
            steps_out[j, 3] = np.float32(t_ds)
            stop_out[j] = np.float32(1.0)
    return steps_out, stop_out


def _infer_semantic_stop_flags(
    rel_steps: np.ndarray,
    eff_stance_foot: int,
    p_stance: np.ndarray,
    psi_stance: float,
    seed_goal: LookaheadGoalPair,
    *,
    is_stop_homotopy: bool,
    is_locked: bool,
    active_stop1: float,
    is_ds_mode: bool,
    phi_plan: float,
) -> np.ndarray:
    """Compute monotone semantic ``stop_flag_k`` vector of shape ``(K,)``."""
    k_len = int(rel_steps.shape[0])
    stop = np.zeros((k_len,), dtype=np.float32)

    if is_locked and float(active_stop1) >= 0.5:
        stop[:] = 1.0
        return stop

    if is_stop_homotopy:
        if is_ds_mode and seed_goal.is_stop_goal:
            stop[:] = 1.0
        elif k_len >= 2:
            stop[1:] = 1.0
        elif not (is_locked and float(active_stop1) < 0.5):
            stop[:] = 1.0
        return stop

    if not seed_goal.is_stop_goal:
        return stop

    pos_w, yaw_w, feet, _, _ = _rollout_relative_steps_world(
        rel_steps, eff_stance_foot, p_stance, psi_stance, phi_plan=phi_plan
    )
    gL_xy = seed_goal.p_left[:2]
    gR_xy = seed_goal.p_right[:2]
    gL_yaw = float(seed_goal.psi_left)
    gR_yaw = float(seed_goal.psi_right)
    g_mid = seed_goal.center_xy
    g_yaw = float(seed_goal.yaw)

    prev_pos = np.asarray(p_stance, dtype=np.float64)[:2]
    prev_yaw = float(wrap_to_pi_np(psi_stance))

    pos_tol = 0.14 if not seed_goal.is_inplace_turn else 0.16
    yaw_tol = 0.16 if seed_goal.is_inplace_turn else 0.22

    for k in range(k_len):
        if k == 0 and is_locked and float(active_stop1) < 0.5:
            prev_pos = pos_w[0]
            prev_yaw = float(yaw_w[0])
            continue
        cur_p = pos_w[k]
        cur_y = float(yaw_w[k])
        cur_f = feet[k]
        mid_k = 0.5 * (prev_pos + cur_p)
        err_mid = math.hypot(float(mid_k[0] - g_mid[0]), float(mid_k[1] - g_mid[1]))
        if cur_f == FOOT_LEFT:
            err_l = math.hypot(float(cur_p[0] - gL_xy[0]), float(cur_p[1] - gL_xy[1]))
            err_r = math.hypot(float(prev_pos[0] - gR_xy[0]), float(prev_pos[1] - gR_xy[1]))
            ay_l = abs(float(wrap_to_pi_np(cur_y - gL_yaw)))
            ay_r = abs(float(wrap_to_pi_np(prev_yaw - gR_yaw)))
        else:
            err_r = math.hypot(float(cur_p[0] - gR_xy[0]), float(cur_p[1] - gR_xy[1]))
            err_l = math.hypot(float(prev_pos[0] - gL_xy[0]), float(prev_pos[1] - gL_xy[1]))
            ay_r = abs(float(wrap_to_pi_np(cur_y - gR_yaw)))
            ay_l = abs(float(wrap_to_pi_np(prev_yaw - gL_yaw)))

        # Check compact closing stance (avoid declaring stop during wide forward stride)
        stagger_x = abs(
            math.cos(prev_yaw) * float(cur_p[0] - prev_pos[0])
            + math.sin(prev_yaw) * float(cur_p[1] - prev_pos[1])
        )
        yaw_mean_err = 0.5 * (ay_l + ay_r)
        pair_close = (err_l <= pos_tol and err_r <= pos_tol) or (
            err_mid <= 0.11 and stagger_x <= 0.12
        )
        if pair_close and max(ay_l, ay_r) <= yaw_tol + 0.08 and yaw_mean_err <= yaw_tol:
            if k == 0 and abs(float(wrap_to_pi_np(cur_y - g_yaw))) > yaw_tol:
                pass
            else:
                stop[k:] = 1.0
                return stop
        prev_pos = cur_p
        prev_yaw = cur_y
    return stop


def _compute_path_tracking_cost(
    pos_w: np.ndarray,
    yaw_w: np.ndarray,
    p_stance: np.ndarray,
    path_waypoints: np.ndarray,
    seed_goal: LookaheadGoalPair,
    min_clearance: float,
    *,
    used_qp: bool,
    homotopy: int,
) -> float:
    """Compute scalar ranking cost for candidate sorting & softmax reference weights."""
    wp_xy = path_waypoints[:, 0:2]
    wp_psi = np.arctan2(path_waypoints[:, 3], path_waypoints[:, 2])
    k_len = int(pos_w.shape[0])
    prev = np.asarray(p_stance, dtype=np.float64)[:2]
    pos_err_sum = 0.0
    yaw_err_sum = 0.0
    for k in range(k_len):
        mid = 0.5 * (prev + pos_w[k])
        d_all = np.hypot(wp_xy[:, 0] - mid[0], wp_xy[:, 1] - mid[1])
        idx = int(np.argmin(d_all))
        pos_err_sum += float(d_all[idx])
        yaw_err_sum += abs(float(wrap_to_pi_np(float(yaw_w[k]) - float(wp_psi[idx]))))
        prev = pos_w[k]

    end_mid = 0.5 * (pos_w[-2] + pos_w[-1]) if k_len >= 2 else pos_w[-1]
    goal_dist = math.hypot(
        float(end_mid[0] - seed_goal.center_xy[0]),
        float(end_mid[1] - seed_goal.center_xy[1]),
    )
    prox = 2.5 * max(0.0, 0.22 - min_clearance) ** 2
    cost = 0.55 * (pos_err_sum / max(k_len, 1)) + 0.25 * (yaw_err_sum / max(k_len, 1)) + 0.45 * goal_dist + prox
    if used_qp:
        cost -= 0.12
    if homotopy == HOMOTOPY_STOP:
        cost += 0.45
    return float(cost)


# ---------------------------------------------------------------------------
# Public API 1: Lookahead Target-Pair Adapter
# ---------------------------------------------------------------------------


def expand_pose_to_foot_pair_np(
    center_xy: Sequence[float] | np.ndarray,
    yaw: float,
    stance_width: float = G1_NOMINAL_STANCE_WIDTH,
    z: float = 0.0,
    *,
    clamp_to_feasible: bool = True,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Expand an SE(2) center pose ``(center_xy, yaw)`` into a valid dual-foot stance pair.

    Returns ``(p_left_3d, psi_left, p_right_3d, psi_right)`` verified against G1 anti-crossover
    (``G1_MIN_ANTI_CROSSOVER_Y = 0.15 m``) and asymmetric hip-roll limits
    (:func:`check_hip_roll_stance_feasible`).
    """
    c = np.asarray(center_xy, dtype=np.float64).reshape(-1)
    if c.shape[0] not in (2, 3):
        raise ValueError(f"Expected center_xy with length 2 or 3, got shape {c.shape}.")
    cx, cy = float(c[0]), float(c[1])
    cz = float(z)
    psi = float(wrap_to_pi_np(float(yaw)))
    w = float(stance_width)
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cz) and math.isfinite(psi) and math.isfinite(w)):
        raise ValueError("expand_pose_to_foot_pair_np received non-finite inputs.")
    if w < 0.0:
        raise ValueError(f"stance_width must be >= 0, got {stance_width}.")

    def _make_pair(width: float) -> tuple[np.ndarray, np.ndarray]:
        hw = 0.5 * width
        sn = math.sin(psi)
        cn = math.cos(psi)
        p_l = np.array([cx - hw * sn, cy + hw * cn, cz], dtype=np.float64)
        p_r = np.array([cx + hw * sn, cy - hw * cn, cz], dtype=np.float64)
        return p_l, p_r

    def _pair_valid(width: float, p_l: np.ndarray, p_r: np.ndarray) -> bool:
        if width <= G1_MIN_ANTI_CROSSOVER_Y or width > G1_MAX_LATERAL_Y + 1e-9:
            return False
        return (
            check_hip_roll_stance_feasible(p_l[:2], psi, p_r[:2], psi)
            and check_step_kinematics(p_r[0], p_r[1], psi, FOOT_RIGHT, p_l[0], p_l[1], psi, FOOT_LEFT)
            and check_step_kinematics(p_l[0], p_l[1], psi, FOOT_LEFT, p_r[0], p_r[1], psi, FOOT_RIGHT)
        )

    p_left, p_right = _make_pair(w)
    if not _pair_valid(w, p_left, p_right):
        if not clamp_to_feasible:
            raise ValueError(
                f"stance_width={stance_width} violates G1 anti-crossover / hip-roll limits "
                f"(valid range ~({G1_MIN_ANTI_CROSSOVER_Y:.3f}, {G1_MAX_LATERAL_Y:.3f}] m)."
            )
        w_clamped = float(np.clip(w, G1_MIN_ANTI_CROSSOVER_Y + 0.002, G1_MAX_LATERAL_Y - 1e-4))
        p_left, p_right = _make_pair(w_clamped)
        if not _pair_valid(w_clamped, p_left, p_right):
            p_left, p_right = _make_pair(G1_NOMINAL_STANCE_WIDTH)

    return p_left, psi, p_right, psi


def choose_ds_first_swing_is_left_np(
    path_waypoints: np.ndarray,
    *,
    p_right_in_left: Sequence[float] | np.ndarray = (0.0, -G1_NOMINAL_STANCE_WIDTH),
    lookahead_dist_m: float = 0.85,
    rng: np.random.Generator | None = None,
) -> float:
    """Pick the natural first swing foot (``1.0`` Left, ``0.0`` Right) when exiting ``DS-stop``.

    ``path_waypoints`` is expressed in reference ``F_stance`` (Left foot frame per ``types.py:38``).
    Leftward lateral motion or CCW turn selects Left swing first (outward step); rightward motion
    or CW turn selects Right swing first; symmetric paths randomize via ``rng`` (or ``1.0``).
    """
    wp = _validate_path_waypoints(path_waypoints)
    pr = np.asarray(p_right_in_left, dtype=np.float64).reshape(-1)
    mid_y = 0.5 * float(pr[1]) if pr.size >= 2 else -0.5 * G1_NOMINAL_STANCE_WIDTH

    xy = wp[:, 0:2]
    psi = np.arctan2(wp[:, 3], wp[:, 2])
    n = wp.shape[0]
    s_xy = np.zeros((n,), dtype=np.float64)
    if n >= 2:
        dxy = np.diff(xy, axis=0)
        np.cumsum(np.hypot(dxy[:, 0], dxy[:, 1]), out=s_xy[1:])

    if s_xy[-1] < 1e-3:
        # Stationary in-place turn: use cumulative signed yaw change
        if n >= 2:
            dpsi_steps = np.asarray(wrap_to_pi_np(np.diff(psi)), dtype=np.float64)
            signed_yaw = float(np.sum(dpsi_steps[: max(1, min(n - 1, 5))]))
        else:
            signed_yaw = float(psi[0])
        if signed_yaw > 0.08:
            return 1.0
        if signed_yaw < -0.08:
            return 0.0
    else:
        s_q = min(float(lookahead_dist_m), float(s_xy[-1]))
        idx = int(np.clip(np.searchsorted(s_xy, s_q, side="left"), 0, n - 1))
        lat_rel = float(xy[idx, 1]) - mid_y
        yaw_rel = float(wrap_to_pi_np(float(psi[idx])))
        if lat_rel > 0.08 or yaw_rel > 0.12:
            return 1.0
        if lat_rel < -0.08 or yaw_rel < -0.12:
            return 0.0

    if rng is not None:
        return 1.0 if float(rng.random()) < 0.5 else 0.0
    return 1.0


def extract_lookahead_goal_pair_np(
    path_waypoints: np.ndarray,
    lookahead_dist_m: float = 1.10,
    stance_width: float = G1_NOMINAL_STANCE_WIDTH,
    lateral_offset_m: float = 0.0,
    yaw_override: float | None = None,
    origin_xy: Sequence[float] | np.ndarray = (0.0, 0.0),
    origin_yaw: float = 0.0,
    *,
    z: float = 0.0,
    homotopy: int = HOMOTOPY_NOMINAL,
    stop_speed_thresh: float = 0.03,
) -> LookaheadGoalPair:
    """Extract an SE(2) lookahead target pose from local ``(N, 6)`` ``path_waypoints`` and expand to a foot pair.

    Handles all 8 canonical path families (``straight``, ``arc``, ``s_curve``, ``strafe``,
    ``backward``, ``inplace_turn``, ``mid_stop``, ``terminal_stop``), preserving decoupled heading
    ``psi`` relative to the path tangent and respecting ``is_terminal`` closing stops.
    """
    wp = _validate_path_waypoints(path_waypoints)
    lh = max(0.0, float(lookahead_dist_m))
    lat_off = float(lateral_offset_m)
    orig = np.asarray(origin_xy, dtype=np.float64).reshape(-1)
    if orig.shape[0] not in (2, 3):
        raise ValueError(f"Expected origin_xy with length 2 or 3, got shape {orig.shape}.")
    orig_3d = np.array([float(orig[0]), float(orig[1]), float(z)], dtype=np.float64)
    orig_yaw_f = float(wrap_to_pi_np(float(origin_yaw)))

    n = wp.shape[0]
    xy = wp[:, 0:2]
    psi = np.arctan2(wp[:, 3], wp[:, 2])
    v_ref = wp[:, 4]
    is_term_arr = wp[:, 5] > 0.5

    s_xy = np.zeros((n,), dtype=np.float64)
    s_yaw = np.zeros((n,), dtype=np.float64)
    if n >= 2:
        dxy = np.diff(xy, axis=0)
        np.cumsum(np.hypot(dxy[:, 0], dxy[:, 1]), out=s_xy[1:])
        dpsi_abs = np.abs(np.asarray(wrap_to_pi_np(np.diff(psi)), dtype=np.float64))
        np.cumsum(dpsi_abs, out=s_yaw[1:])

    total_spatial = float(s_xy[-1])
    total_yaw = float(s_yaw[-1])

    is_inplace = False
    is_terminal = False
    is_stop_goal = False

    if total_spatial < 1e-3:
        center_loc = xy[0].copy()
        if total_yaw >= 1e-3:
            is_inplace = True
            # Cap single-horizon lookahead yaw so shortest-arc atan2 in A* heuristic stays unambiguous
            yaw_budget = min(lh / DEFAULT_YAW_PROGRESS_SCALE, _INPLACE_MAX_GOAL_YAW_RAD)
            target_sy = min(total_yaw, max(0.0, yaw_budget))
            if target_sy >= total_yaw - 1e-6:
                target_psi_loc = float(psi[-1])
                target_v = float(v_ref[-1])
                is_terminal = bool(is_term_arr[-1])
                is_stop_goal = is_terminal
            else:
                hi = int(np.clip(np.searchsorted(s_yaw, target_sy, side="right"), 1, n - 1))
                lo = hi - 1
                ds = float(s_yaw[hi] - s_yaw[lo])
                alpha = float(np.clip((target_sy - float(s_yaw[lo])) / ds, 0.0, 1.0)) if ds > 1e-12 else 0.0
                step_dp = float(wrap_to_pi_np(float(psi[hi] - psi[lo])))
                target_psi_loc = float(wrap_to_pi_np(float(psi[lo]) + alpha * step_dp))
                target_v = float(v_ref[lo] + alpha * (v_ref[hi] - v_ref[lo]))
                is_terminal = bool(is_term_arr[hi] and alpha >= 1.0 - 1e-6)
                is_stop_goal = False
            eff_dist = target_sy * DEFAULT_YAW_PROGRESS_SCALE
        else:
            target_psi_loc = float(psi[-1])
            target_v = float(v_ref[-1])
            is_terminal = bool(is_term_arr[-1])
            is_stop_goal = True
            eff_dist = 0.0
        tan_loc = np.array([math.cos(target_psi_loc), math.sin(target_psi_loc)], dtype=np.float64)
    else:
        s_target = min(lh, total_spatial)

        # 1. Respect terminal closing stop if within lookahead
        term_idxs = np.flatnonzero(is_term_arr)
        if term_idxs.size > 0:
            first_term = int(term_idxs[0])
            s_term = float(s_xy[first_term])
            if s_term <= s_target + 1e-6:
                s_target = s_term
                is_terminal = True
                is_stop_goal = True

        # 2. Respect mid-stop zero-speed plateau within lookahead (when not resuming immediately)
        if not is_stop_goal:
            in_lh = s_xy <= s_target + 1e-6
            low_spd = v_ref <= float(stop_speed_thresh)
            stop_cands = np.flatnonzero(in_lh & low_spd)
            if stop_cands.size > 0:
                first_low = int(stop_cands[0])
                if first_low > 0 and float(v_ref[0]) > float(stop_speed_thresh):
                    # Approaching a mid-stop plateau from cruising speed
                    s_target = float(s_xy[first_low])
                    is_stop_goal = True
                elif np.all(low_spd[in_lh]):
                    # Entire lookahead window is stopped
                    s_target = 0.0
                    is_stop_goal = True
                elif first_low == 0 and n >= 2 and float(v_ref[1]) <= float(stop_speed_thresh):
                    # Deep inside a mid-stop plateau (at least 2 consecutive zero-speed knots)
                    s_target = 0.0
                    is_stop_goal = True

        # Interpolate along cumulative spatial arc length
        hi = int(np.clip(np.searchsorted(s_xy, s_target, side="right"), 1, n - 1))
        lo = hi - 1
        ds = float(s_xy[hi] - s_xy[lo])
        if ds > 1e-12:
            alpha = float(np.clip((s_target - float(s_xy[lo])) / ds, 0.0, 1.0))
        else:
            alpha = 0.0
        center_loc = xy[lo] + alpha * (xy[hi] - xy[lo])
        step_dp = float(wrap_to_pi_np(float(psi[hi] - psi[lo])))
        target_psi_loc = float(wrap_to_pi_np(float(psi[lo]) + alpha * step_dp))
        target_v = float(v_ref[lo] + alpha * (v_ref[hi] - v_ref[lo]))
        eff_dist = float(s_target)

        # Robust unit path tangent at s_target (scan neighboring non-degenerate segment if repeated terminal knot)
        seg = xy[hi] - xy[lo]
        seg_n = float(math.hypot(float(seg[0]), float(seg[1])))
        if seg_n <= 1e-6:
            for j in range(hi, 0, -1):
                cand = xy[j] - xy[j - 1]
                cn_v = float(math.hypot(float(cand[0]), float(cand[1])))
                if cn_v > 1e-6:
                    seg, seg_n = cand, cn_v
                    break
        if seg_n <= 1e-6:
            for j in range(1, n):
                cand = xy[j] - xy[j - 1]
                cn_v = float(math.hypot(float(cand[0]), float(cand[1])))
                if cn_v > 1e-6:
                    seg, seg_n = cand, cn_v
                    break
        if seg_n > 1e-6:
            tan_loc = np.array([float(seg[0]) / seg_n, float(seg[1]) / seg_n], dtype=np.float64)
        else:
            tan_loc = np.array([math.cos(target_psi_loc), math.sin(target_psi_loc)], dtype=np.float64)

    if abs(lat_off) > 0.0:
        left_norm = np.array([-tan_loc[1], tan_loc[0]], dtype=np.float64)
        center_loc = center_loc + lat_off * left_norm

    if yaw_override is not None:
        target_psi_loc = float(wrap_to_pi_np(float(yaw_override)))

    # Transform to world frame if non-identity origin provided
    center_w3, yaw_w = local_to_world_pose_np(
        np.array([float(center_loc[0]), float(center_loc[1]), 0.0], dtype=np.float64),
        target_psi_loc,
        orig_3d,
        orig_yaw_f,
    )
    co, so = math.cos(orig_yaw_f), math.sin(orig_yaw_f)
    tan_w = np.array(
        [co * float(tan_loc[0]) - so * float(tan_loc[1]), so * float(tan_loc[0]) + co * float(tan_loc[1])],
        dtype=np.float64,
    )
    tn = float(np.linalg.norm(tan_w))
    if tn > 1e-12:
        tan_w /= tn

    p_left, psi_left, p_right, psi_right = expand_pose_to_foot_pair_np(
        center_w3[:2], float(yaw_w), stance_width=stance_width, z=z
    )
    return LookaheadGoalPair(
        p_left=p_left,
        psi_left=psi_left,
        p_right=p_right,
        psi_right=psi_right,
        center_xy=center_w3[:2].copy(),
        yaw=float(yaw_w),
        tangent_xy=tan_w,
        v_ref=float(target_v),
        is_stop_goal=bool(is_stop_goal),
        is_terminal=bool(is_terminal),
        is_inplace_turn=bool(is_inplace),
        lookahead_dist_m=float(eff_dist),
        lateral_offset_m=float(lat_off),
        homotopy=int(homotopy),
        bias_waypoint_xy=center_w3[:2].copy() if abs(lat_off) > 1e-4 else None,
    )


# ---------------------------------------------------------------------------
# Public API 2: Obstacle Blocking Detection & Bilateral Bypass Seeds
# ---------------------------------------------------------------------------


def detect_blocking_obstacles_np(
    path_waypoints: np.ndarray,
    obs_tubes: Sequence[DynamicObstacleTube] | np.ndarray | None,
    robot_radius: float = G1_UPPER_BODY_RADIUS,
    horizon_s: float = 1.8,
    *,
    max_lookahead_m: float | None = None,
    clearance_margin_m: float = 0.05,
    t0: float = 0.0,
) -> list[BlockingObstacleInfo]:
    """Detect valid ``DynamicObstacleTube`` entries obstructing the direct path ahead.

    Returns matches sorted by nearest path arc-length ``s_path`` (tie-broken by
    minimum signed clearance ascending).
    """
    wp = _validate_path_waypoints(path_waypoints)
    obstacles = decode_obs_tubes_local_np(obs_tubes, t0=t0)
    if not obstacles:
        return []

    r_rob = max(0.0, float(robot_radius))
    hor = max(0.0, float(horizon_s))
    margin = float(clearance_margin_m)

    n = wp.shape[0]
    xy = wp[:, 0:2]
    psi = np.arctan2(wp[:, 3], wp[:, 2])
    v_ref = np.maximum(0.0, wp[:, 4])

    s_xy = np.zeros((n,), dtype=np.float64)
    if n >= 2:
        dxy = np.diff(xy, axis=0)
        np.cumsum(np.hypot(dxy[:, 0], dxy[:, 1]), out=s_xy[1:])
    total_spatial = float(s_xy[-1])

    results: list[BlockingObstacleInfo] = []

    if total_spatial < 1e-3:
        p0 = xy[0]
        tan0 = np.array([math.cos(float(psi[0])), math.sin(float(psi[0]))], dtype=np.float64)
        nrm0 = np.array([-tan0[1], tan0[0]], dtype=np.float64)
        t_grid = np.linspace(0.0, hor, 9, dtype=np.float64) if hor > 0.0 else np.zeros((1,), dtype=np.float64)
        for idx, obs in enumerate(obstacles):
            best_clr = float("inf")
            best_t = 0.0
            best_c = obs.center_at(0.0)
            best_r = obs.radius_at(0.0)
            for tq in t_grid:
                cq = obs.center_at(float(tq))
                rq = obs.radius_at(float(tq))
                clr = math.hypot(float(p0[0] - cq[0]), float(p0[1] - cq[1])) - (rq + r_rob)
                if clr < best_clr:
                    best_clr = clr
                    best_t = float(tq)
                    best_c = cq
                    best_r = rq
            if best_clr <= margin:
                signed_lat = float((best_c[0] - p0[0]) * nrm0[0] + (best_c[1] - p0[1]) * nrm0[1])
                results.append(
                    BlockingObstacleInfo(
                        obs_index=idx,
                        obstacle=obs,
                        s_path=0.0,
                        t_hit=best_t,
                        min_clearance_m=float(best_clr),
                        signed_lateral_m=signed_lat,
                        path_point_xy=p0.copy(),
                        tangent_xy=tan0.copy(),
                        obs_center_at_hit=best_c.copy(),
                        obs_radius_at_hit=float(best_r),
                    )
                )
        results.sort(key=lambda b: (b.s_path, b.min_clearance_m))
        return results

    s_limit = (
        min(total_spatial, float(max_lookahead_m))
        if max_lookahead_m is not None
        else min(total_spatial, max(0.35, 1.05 * hor))
    )
    # Stop scanning past first terminal knot
    term_idxs = np.flatnonzero(wp[:, 5] > 0.5)
    if term_idxs.size > 0:
        s_limit = min(s_limit, float(s_xy[int(term_idxs[0])]))
    if s_limit < 1e-3:
        s_limit = min(total_spatial, 0.1)

    num_samples = max(12, math.ceil(s_limit / 0.07) + 1)
    s_grid = np.linspace(0.0, s_limit, num_samples, dtype=np.float64)
    hi = np.clip(np.searchsorted(s_xy, s_grid, side="right"), 1, n - 1)
    lo = hi - 1
    ds = s_xy[hi] - s_xy[lo]
    safe_ds = np.where(ds > 1e-12, ds, 1.0)
    alpha = np.where(ds > 1e-12, np.clip((s_grid - s_xy[lo]) / safe_ds, 0.0, 1.0), 0.0)
    pts = xy[lo] + alpha[:, None] * (xy[hi] - xy[lo])
    v_loc = v_ref[lo] + alpha * (v_ref[hi] - v_ref[lo])

    # Unit tangents along s_grid
    seg = xy[hi] - xy[lo]
    seg_n = np.hypot(seg[:, 0], seg[:, 1])
    tans = np.zeros_like(pts)
    valid_seg = seg_n > 1e-6
    tans[valid_seg] = seg[valid_seg] / seg_n[valid_seg, None]
    if not np.all(valid_seg):
        fallback_t = tans[int(np.flatnonzero(valid_seg)[0])] if np.any(valid_seg) else np.array([1.0, 0.0])
        tans[~valid_seg] = fallback_t

    # Effective forward arrival time profile along s_grid
    v_eff = np.maximum(0.55, v_loc)
    t_nom = np.minimum(hor, s_grid / v_eff)

    for idx, obs in enumerate(obstacles):
        best_clr = float("inf")
        best_j = -1
        best_t = 0.0
        best_c = np.zeros(2, dtype=np.float64)
        best_r = 0.0
        is_static = float(math.hypot(float(obs.vel_xy[0]), float(obs.vel_xy[1]))) < 1e-4

        for j in range(num_samples):
            pj = pts[j]
            tj = float(t_nom[j])
            t_cands = (tj,) if is_static else (max(0.0, tj - 0.30), tj, min(hor, tj + 0.30))
            for tq in t_cands:
                cq = obs.center_at(tq)
                rq = obs.radius_at(tq)
                clr = math.hypot(float(pj[0] - cq[0]), float(pj[1] - cq[1])) - (rq + r_rob)
                if clr < best_clr:
                    best_clr = clr
                    best_j = j
                    best_t = tq
                    best_c = cq
                    best_r = rq

        if best_j >= 0 and best_clr <= margin:
            pj = pts[best_j]
            tj_vec = tans[best_j]
            # Ignore obstacles that lie behind the robot start without encroaching
            if best_j == 0:
                along_0 = float((best_c[0] - pj[0]) * tj_vec[0] + (best_c[1] - pj[1]) * tj_vec[1])
                if along_0 < -0.15 and best_clr > -0.02:
                    continue
            nrm = np.array([-tj_vec[1], tj_vec[0]], dtype=np.float64)
            signed_lat = float((best_c[0] - pj[0]) * nrm[0] + (best_c[1] - pj[1]) * nrm[1])
            results.append(
                BlockingObstacleInfo(
                    obs_index=idx,
                    obstacle=obs,
                    s_path=float(s_grid[best_j]),
                    t_hit=float(best_t),
                    min_clearance_m=float(best_clr),
                    signed_lateral_m=signed_lat,
                    path_point_xy=pj.copy(),
                    tangent_xy=tj_vec.copy(),
                    obs_center_at_hit=best_c.copy(),
                    obs_radius_at_hit=float(best_r),
                )
            )

    results.sort(key=lambda b: (b.s_path, b.min_clearance_m))
    return results


def generate_bypass_goal_pairs_np(
    path_waypoints: np.ndarray,
    obs_tubes: Sequence[DynamicObstacleTube] | np.ndarray | None,
    *,
    lookahead_dist_m: float = 1.10,
    stance_width: float = G1_NOMINAL_STANCE_WIDTH,
    robot_radius: float = G1_UPPER_BODY_RADIUS,
    horizon_s: float = 1.8,
    clearance_margin_m: float = 0.16,
    origin_xy: Sequence[float] | np.ndarray = (0.0, 0.0),
    origin_yaw: float = 0.0,
    z: float = 0.0,
    include_stop_seed: bool = True,
    max_lateral_offset_m: float = 1.35,
    blocking_info: Sequence[BlockingObstacleInfo] | None = None,
) -> list[LookaheadGoalPair]:
    """Generate nominal + explicit bilateral (left/right) + optional stop/yield goal-pair seeds."""
    wp = _validate_path_waypoints(path_waypoints)
    obstacles = decode_obs_tubes_local_np(obs_tubes)
    nominal = extract_lookahead_goal_pair_np(
        wp,
        lookahead_dist_m=lookahead_dist_m,
        stance_width=stance_width,
        lateral_offset_m=0.0,
        origin_xy=origin_xy,
        origin_yaw=origin_yaw,
        z=z,
        homotopy=HOMOTOPY_NOMINAL,
    )
    seeds: list[LookaheadGoalPair] = [nominal]

    blocking = (
        list(blocking_info)
        if blocking_info is not None
        else detect_blocking_obstacles_np(
            wp, obstacles, robot_radius=robot_radius, horizon_s=horizon_s
        )
    )
    if not blocking:
        return seeds

    blk = blocking[0]
    if nominal.is_inplace_turn:
        if include_stop_seed:
            stop_pair = extract_lookahead_goal_pair_np(
                wp,
                lookahead_dist_m=0.0,
                stance_width=stance_width,
                origin_xy=origin_xy,
                origin_yaw=origin_yaw,
                z=z,
                homotopy=HOMOTOPY_STOP,
            )
            stop_pair.is_stop_goal = True
            seeds.append(stop_pair)
        return seeds

    # Effective clearance required beyond obstacle center including uncertainty growth sigma_v * t
    t_eval = max(blk.t_hit, min(horizon_s, blk.s_path / 0.65))
    r_eff = blk.obstacle.radius_at(t_eval)
    clear_req = r_eff + float(robot_radius) + float(clearance_margin_m)

    # Place bypass apex right abreast / slightly beyond blocking obstacle so A* commits around it
    s_apex = float(np.clip(blk.s_path + 0.12, 0.55, max(float(lookahead_dist_m), min(1.50, blk.s_path + 0.12))))
    apex_nom = extract_lookahead_goal_pair_np(
        wp,
        lookahead_dist_m=s_apex,
        stance_width=stance_width,
        lateral_offset_m=0.0,
        origin_xy=(0.0, 0.0),
        origin_yaw=0.0,
        z=z,
        homotopy=HOMOTOPY_NOMINAL,
    )
    theta_tan = math.atan2(float(apex_nom.tangent_xy[1]), float(apex_nom.tangent_xy[0]))
    is_forward_aligned = math.cos(float(wrap_to_pi_np(apex_nom.yaw - theta_tan))) > 0.5

    for side, homo_code in ((1.0, HOMOTOPY_LEFT), (-1.0, HOMOTOPY_RIGHT)):
        base_mag = max(0.48, side * blk.signed_lateral_m + clear_req)
        lat_off = side * min(float(max_lateral_offset_m), base_mag)

        # Gently nudge outward if a secondary obstacle sits directly at the bypass apex
        left_n = np.array([-apex_nom.tangent_xy[1], apex_nom.tangent_xy[0]], dtype=np.float64)
        for _ in range(3):
            cand_xy = apex_nom.center_xy + lat_off * left_n
            crowded = False
            for j, ob in enumerate(obstacles):
                if j == blk.obs_index:
                    continue
                if ob.signed_distance(cand_xy, t_eval, clearance=float(robot_radius) + 0.04) < 0.0:
                    crowded = True
                    break
            if not crowded:
                break
            next_mag = min(float(max_lateral_offset_m), abs(lat_off) + 0.22)
            if abs(next_mag - abs(lat_off)) < 1e-4:
                break
            lat_off = side * next_mag

        # Angle heading smoothly into the bypass corridor for forward-aligned paths;
        # keep decoupled heading intact for strafe/backward paths.
        yaw_ovr: float | None = None
        if is_forward_aligned:
            turn_mag = float(np.clip(math.atan2(abs(lat_off), max(0.45, s_apex)) * 0.72, 0.18, 0.56))
            yaw_ovr = float(wrap_to_pi_np(apex_nom.yaw + side * turn_mag))

        pair = extract_lookahead_goal_pair_np(
            wp,
            lookahead_dist_m=s_apex,
            stance_width=stance_width,
            lateral_offset_m=lat_off,
            yaw_override=yaw_ovr,
            origin_xy=origin_xy,
            origin_yaw=origin_yaw,
            z=z,
            homotopy=homo_code,
        )
        # Bypass detour past a mid-corridor obstacle continues walking unless terminal
        pair.is_stop_goal = bool(pair.is_terminal)
        seeds.append(pair)

    if include_stop_seed:
        # Place yield/stop target safely short of the blocking obstacle
        s_stop = max(0.0, blk.s_path - (blk.obs_radius_at_hit + float(robot_radius) + 0.18))
        s_stop = min(s_stop, 0.45)
        stop_pair = extract_lookahead_goal_pair_np(
            wp,
            lookahead_dist_m=s_stop,
            stance_width=stance_width,
            lateral_offset_m=0.0,
            origin_xy=origin_xy,
            origin_yaw=origin_yaw,
            z=z,
            homotopy=HOMOTOPY_STOP,
        )
        stop_pair.is_stop_goal = True
        seeds.append(stop_pair)

    return seeds


# ---------------------------------------------------------------------------
# Public API 3: Multimodal A* + Backward-Normalized DCM-DCBF QP Planner
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class _PlannedCandidate:
    rel_steps: np.ndarray  # (K, 4) float32
    ref_stop: np.ndarray  # (K,) float32
    pos_w: np.ndarray  # (K, 2) float64
    homotopy: int
    used_astar: bool
    used_qp: bool
    signed_lateral: float
    min_clearance: float
    cost: float


def _make_virtual_flank_blocker(
    blk: BlockingObstacleInfo,
    guide_side: float,
    p_stance: np.ndarray,
    p_swing: np.ndarray,
) -> DynamicObstacleTube | None:
    """Create a temporary opposite-side virtual obstacle for A* homotopy separation only."""
    tx, ty = float(blk.tangent_xy[0]), float(blk.tangent_xy[1])
    nx, ny = -ty, tx
    ob = blk.obstacle
    v_rad = 0.28
    offset = ob.radius + v_rad + 0.10
    v_pos = np.array(
        [float(ob.pos_xy[0]) - guide_side * offset * nx, float(ob.pos_xy[1]) - guide_side * offset * ny],
        dtype=np.float64,
    )
    virt = DynamicObstacleTube(
        pos_xy=v_pos,
        vel_xy=ob.vel_xy.copy(),
        radius=v_rad,
        sigma_v=ob.sigma_v,
        t0=ob.t0,
        height=_DEFAULT_OBS_HEIGHT,
        obs_id=-999,
    )
    mid0 = 0.5 * (np.asarray(p_stance, dtype=np.float64)[:2] + np.asarray(p_swing, dtype=np.float64)[:2])
    if virt.signed_distance(mid0, 0.0, clearance=G1_UPPER_BODY_RADIUS + 0.04) <= 0.0:
        return None
    if virt.signed_distance(p_stance[:2], 0.0, clearance=G1_FOOT_COLLISION_RADIUS + 0.04) <= 0.0:
        return None
    if virt.signed_distance(p_swing[:2], 0.0, clearance=G1_FOOT_COLLISION_RADIUS + 0.04) <= 0.0:
        return None
    return virt


def _solve_single_seed(
    seed: LookaheadGoalPair,
    astar: SpatiotemporalFootstepAStar,
    qp: DCMFootstepQP,
    eff_stance_foot: int,
    p_stance: np.ndarray,
    psi_stance: float,
    p_swing_cur: np.ndarray,
    psi_swing_cur: float,
    p_swing_start: np.ndarray,
    xi_dcm: np.ndarray,
    path_waypoints: np.ndarray,
    true_obstacles: list[DynamicObstacleTube],
    *,
    astar_obstacles: list[DynamicObstacleTube],
    phi_plan: float,
    is_locked: bool,
    is_ds_mode: bool,
    locked_step1: FootstepTarget | None,
    locked_rel_step0: tuple[float, float, float, float] | None,
    active_stop1: float,
    horizon_steps: int,
    primary_blk: BlockingObstacleInfo | None,
    required_side: float,
) -> _PlannedCandidate | None:
    """Run ``SpatiotemporalFootstepAStar`` + backward-normalized ``DCMFootstepQP`` on one seed."""
    astar_res = astar.search(
        eff_stance_foot,
        p_stance,
        psi_stance,
        p_swing_start,
        psi_swing_cur,
        xi_dcm,
        seed.p_left,
        seed.psi_left,
        seed.p_right,
        seed.psi_right,
        obstacles=astar_obstacles,
        t_start=0.0,
        phi=phi_plan,
        locked_step1=locked_step1,
        v_swing_max=G1_V_SWING_MAX,
        p_swing_cur=p_swing_cur,
        min_steps=horizon_steps,
    )
    if len(astar_res.steps) < horizon_steps:
        return None

    t_cur = (
        float(locked_step1.step_duration)
        if (is_locked and locked_step1 is not None)
        else float(astar_res.steps[0].step_duration)
    )
    xi_td1, eq_x, eq_y, alpha_cop_1 = _predict_xi_td1_for_qp(
        p_stance,
        psi_stance,
        xi_dcm,
        astar_res.steps,
        phi=phi_plan,
        locked_step1=locked_step1,
        t_cur_step=t_cur,
        n_steps=qp.n_steps,
        omega_0=qp.omega_0,
    )

    qp_res = qp.solve(
        eff_stance_foot,
        p_stance,
        psi_stance,
        xi_td1,
        astar_res.steps,
        obstacles=true_obstacles,
        t_now=0.0,
        phi=phi_plan,
        locked_step1=locked_step1,
        v_swing_max=G1_V_SWING_MAX,
        p_swing_cur=p_swing_cur,
    )
    # Bounded finite-sole ankle CoP retry on p_1 (mirrors HierarchicalFootstepPlanner:1726-1755)
    if qp_res.used_capture_stop and astar_res.steps:
        ref0 = locked_step1 if (is_locked and locked_step1 is not None) else astar_res.steps[0]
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
        qp_retry = qp.solve(
            eff_stance_foot,
            p_stance,
            psi_stance,
            xi_td_cop,
            astar_res.steps,
            obstacles=true_obstacles,
            t_now=0.0,
            phi=phi_plan,
            locked_step1=locked_step1,
            v_swing_max=G1_V_SWING_MAX,
            p_swing_cur=p_swing_cur,
        )
        if qp_retry.feasible and not qp_retry.used_capture_stop:
            qp_res = qp_retry

    # Prefer feasible QP refinement; fall back to pure validated A* sequence if QP was infeasible or clipped
    attempts: list[tuple[list[FootstepTarget], bool]] = []
    if qp_res.feasible and not qp_res.used_capture_stop and len(qp_res.steps) >= horizon_steps:
        attempts.append((qp_res.steps, True))
    attempts.append((astar_res.steps, False))

    for world_steps, used_qp_flag in attempts:
        rel = _chain_world_steps_to_relative(
            world_steps,
            eff_stance_foot,
            p_stance,
            psi_stance,
            horizon_steps,
            is_locked=is_locked,
            locked_rel_step0=locked_rel_step0,
        )
        ds_durs = [float(s.ds_duration) for s in world_steps[:horizon_steps]]
        stop_raw = _infer_semantic_stop_flags(
            rel,
            eff_stance_foot,
            p_stance,
            psi_stance,
            seed,
            is_stop_homotopy=(seed.homotopy == HOMOTOPY_STOP),
            is_locked=is_locked,
            active_stop1=active_stop1,
            is_ds_mode=is_ds_mode,
            phi_plan=phi_plan,
        )
        rel_final, stop_final = _apply_monotone_stop_and_canonical_ds(rel, stop_raw, eff_stance_foot)
        # Re-assert exact locked step 0 invariant
        if is_locked and locked_rel_step0 is not None:
            rel_final[0] = np.array(locked_rel_step0, dtype=np.float32)

        kin_ok, col_free, min_clr = _verify_chain_kinematics_and_collision(
            rel_final,
            eff_stance_foot,
            p_stance,
            psi_stance,
            p_swing_start,
            true_obstacles,
            phi_plan=phi_plan,
            is_locked=is_locked,
            ds_durations=ds_durs,
        )
        if not kin_ok or not col_free:
            continue

        pos_w, yaw_w, _, t_starts, t_durs = _rollout_relative_steps_world(
            rel_final,
            eff_stance_foot,
            p_stance,
            psi_stance,
            phi_plan=phi_plan,
            ds_durations=ds_durs,
        )

        signed_lat = 0.0
        if primary_blk is not None:
            signed_lat, min_abs_along = _compute_signed_lateral_wrt_obstacle(
                pos_w, p_stance, p_swing_cur, t_starts, t_durs, primary_blk
            )
            if required_side != 0.0:
                min_side_req = 0.22 if min_abs_along <= 0.45 else 0.14
                if required_side * signed_lat < min_side_req:
                    continue

        cost = _compute_path_tracking_cost(
            pos_w,
            yaw_w,
            p_stance,
            path_waypoints,
            seed,
            min_clr,
            used_qp=used_qp_flag,
            homotopy=seed.homotopy,
        )
        return _PlannedCandidate(
            rel_steps=rel_final,
            ref_stop=stop_final,
            pos_w=pos_w,
            homotopy=int(seed.homotopy),
            used_astar=True,
            used_qp=used_qp_flag,
            signed_lateral=float(signed_lat),
            min_clearance=float(min_clr),
            cost=cost,
        )
    return None


def _build_capture_stop_candidate(
    eff_stance_foot: int,
    p_stance: np.ndarray,
    psi_stance: float,
    p_swing_cur: np.ndarray,
    p_swing_start: np.ndarray,
    xi_dcm: np.ndarray,
    path_waypoints: np.ndarray,
    nominal_seed: LookaheadGoalPair,
    true_obstacles: list[DynamicObstacleTube],
    *,
    phi_plan: float,
    is_locked: bool,
    is_ds_mode: bool,
    locked_step1: FootstepTarget | None,
    locked_rel_step0: tuple[float, float, float, float] | None,
    active_t1: float,
    active_stop1: float,
    horizon_steps: int,
    primary_blk: BlockingObstacleInfo | None,
    omega_0: float = G1_OMEGA_0,
) -> _PlannedCandidate | None:
    """Build a validated 2-step capture-stop + canonical DS hold fallback candidate."""
    if is_ds_mode and not is_locked:
        # Already in double-support stop: canonical DS hold at current stance
        rel = np.zeros((horizon_steps, 4), dtype=np.float32)
        for k in range(horizon_steps):
            st_f = (int(eff_stance_foot) + k) % 2
            rel[k] = np.array(_canonical_ds_step(st_f), dtype=np.float32)
        stop_arr = np.ones((horizon_steps,), dtype=np.float32)
        ds_durs = [0.40] * horizon_steps
    else:
        t1_eff = float(active_t1) if is_locked else 0.32
        dt_rem = max(0.0, (1.0 - float(np.clip(phi_plan, 0.0, 1.0))) * t1_eff)
        xi_td1 = p_stance[:2] + math.exp(omega_0 * dt_rem) * (xi_dcm[:2] - p_stance[:2])
        fb_steps, _ = compute_capture_stop_fallback(
            eff_stance_foot,
            p_stance,
            psi_stance,
            xi_td1,
            obstacles=true_obstacles,
            t_now=0.0,
            phi=phi_plan,
            locked_step1=locked_step1,
            v_swing_max=G1_V_SWING_MAX,
            p_swing_cur=p_swing_cur,
            omega_0=omega_0,
        )
        rel = _chain_world_steps_to_relative(
            fb_steps,
            eff_stance_foot,
            p_stance,
            psi_stance,
            horizon_steps,
            is_locked=is_locked,
            locked_rel_step0=locked_rel_step0,
        )
        stop_raw = np.zeros((horizon_steps,), dtype=np.float32)
        if is_locked and float(active_stop1) >= 0.5:
            stop_raw[:] = 1.0
        elif horizon_steps >= 2:
            stop_raw[1:] = 1.0
        else:
            stop_raw[:] = 1.0
        rel, stop_arr = _apply_monotone_stop_and_canonical_ds(rel, stop_raw, eff_stance_foot)
        if is_locked and locked_rel_step0 is not None:
            rel[0] = np.array(locked_rel_step0, dtype=np.float32)
        ds_durs = [0.05] + [0.40] * (horizon_steps - 1)

    kin_ok, col_free, min_clr = _verify_chain_kinematics_and_collision(
        rel,
        eff_stance_foot,
        p_stance,
        psi_stance,
        p_swing_start,
        true_obstacles,
        phi_plan=phi_plan,
        is_locked=is_locked,
        ds_durations=ds_durs,
    )
    if not kin_ok or not col_free:
        return None

    pos_w, yaw_w, _, t_starts, t_durs = _rollout_relative_steps_world(
        rel, eff_stance_foot, p_stance, psi_stance, phi_plan=phi_plan, ds_durations=ds_durs
    )
    signed_lat = 0.0
    if primary_blk is not None:
        signed_lat, _ = _compute_signed_lateral_wrt_obstacle(
            pos_w, p_stance, p_swing_cur, t_starts, t_durs, primary_blk
        )
    cost = _compute_path_tracking_cost(
        pos_w,
        yaw_w,
        p_stance,
        path_waypoints,
        nominal_seed,
        min_clr,
        used_qp=False,
        homotopy=HOMOTOPY_STOP,
    )
    return _PlannedCandidate(
        rel_steps=rel,
        ref_stop=stop_arr,
        pos_w=pos_w,
        homotopy=HOMOTOPY_STOP,
        used_astar=False,
        used_qp=False,
        signed_lateral=float(signed_lat),
        min_clearance=float(min_clr),
        cost=cost + 0.25,
    )


def _extract_locked_u1(
    active_u1_local: np.ndarray | None,
    active_u1_yaw: float | None,
    active_t1: float,
    eff_stance_foot: int,
) -> tuple[float, float, float, float]:
    """Decode exact locked ``(dx1, dy1, dpsi1, T_1)`` in ``F_stance``."""
    if active_u1_local is None:
        dx_c, dy_c, dp_c, t_c = _canonical_ds_step(eff_stance_foot)
        return dx_c, dy_c, dp_c, float(np.float32(active_t1)) if active_t1 > 0.0 else t_c
    arr = np.asarray(active_u1_local, dtype=np.float64).reshape(-1)
    if arr.shape[0] == 5:
        dx = float(np.float32(arr[0]))
        dy = float(np.float32(arr[1]))
        dpsi = (
            float(np.float32(wrap_to_pi_np(active_u1_yaw)))
            if active_u1_yaw is not None
            else float(np.float32(math.atan2(float(np.float32(arr[4])), float(np.float32(arr[3])))))
        )
    elif arr.shape[0] in (2, 3):
        dx = float(np.float32(arr[0]))
        dy = float(np.float32(arr[1]))
        dpsi = 0.0 if active_u1_yaw is None else float(np.float32(wrap_to_pi_np(active_u1_yaw)))
    else:
        raise ValueError(f"Expected active_u1_local length 2, 3, or 5, got shape {arr.shape}.")
    return dx, dy, dpsi, float(np.float32(active_t1))


def plan_multimodal_path_references_np(
    mode: int | str,
    phi: float,
    p_swing_local: Sequence[float] | np.ndarray,
    psi_swing_local: float,
    xi_dcm_local: Sequence[float] | np.ndarray,
    path_waypoints: np.ndarray,
    obs_tubes: Sequence[DynamicObstacleTube] | np.ndarray | None = None,
    *,
    active_u1_local: np.ndarray | None = None,
    active_u1_yaw: float | None = None,
    active_t1: float = 0.42,
    active_stop1: float = 0.0,
    first_swing_is_left: float | None = None,
    p_swing_start_local: Sequence[float] | np.ndarray | None = None,
    lookahead_dist_m: float = 1.10,
    astar_time_budget_ms: float = 8.0,
    astar_max_expansions: int = 450,
    astar_horizon_steps: int = 5,
    max_refs: int = SAMPLER_MAX_REFS,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
    include_stop_ref_when_blocking: bool = True,
    dedup_mean_dist_m: float = 0.14,
    bilateral_min_sep_m: float = 0.30,
    astar: SpatiotemporalFootstepAStar | None = None,
    qp: DCMFootstepQP | None = None,
    rng: np.random.Generator | None = None,
) -> MultimodalPlanResult:
    """Plan up to ``R_max = 3`` distinct ``K = 4``-step chained relative footstep trajectories.

    All geometric inputs are expressed in reference gravity-leveled ``F_stance``:
      * ``MODE_LEFT_SWING``: Right foot at origin ``(0, 0, 0), yaw = 0``.
      * ``MODE_RIGHT_SWING``: Left foot at origin ``(0, 0, 0), yaw = 0``.
      * ``MODE_DS_STOP``: Left foot at origin ``(0, 0, 0), yaw = 0``, ``p_swing_local`` is Right foot.
        When ``first_swing_is_left == 1.0``, step 0 swings Left relative to Right stance
        (``sign_y_0 = +1``); when ``0.0``, step 0 swings Right relative to Left stance
        (``sign_y_0 = -1``).
    """
    t_wall_0 = time.perf_counter()
    m = parse_mode(mode)
    wp = _validate_path_waypoints(path_waypoints)
    true_obstacles = decode_obs_tubes_local_np(obs_tubes)
    r_max = int(max(1, max_refs))
    k_len = int(max(1, horizon_steps))

    p_sw_raw = np.asarray(p_swing_local, dtype=np.float64).reshape(-1)
    p_sw_in = np.array(
        [float(p_sw_raw[0]), float(p_sw_raw[1]), float(p_sw_raw[2]) if p_sw_raw.size >= 3 else 0.0],
        dtype=np.float64,
    )
    psi_sw_in = float(wrap_to_pi_np(float(psi_swing_local)))
    xi_in = np.asarray(xi_dcm_local, dtype=np.float64).reshape(-1)[:2].copy()

    is_ds = m == MODE_DS_STOP
    phi_c = 1.0 if is_ds else float(np.clip(float(phi), 0.0, 1.0))
    is_locked = (not is_ds) and (phi_c > G1_RETARGET_PHI_MAX)

    if m == MODE_LEFT_SWING:
        eff_stance_foot = FOOT_RIGHT
        p_st = np.zeros(3, dtype=np.float64)
        psi_st = 0.0
        p_sw_cur = p_sw_in
        psi_sw_cur = psi_sw_in
        fs_is_left = 1.0
        phi_plan = phi_c
    elif m == MODE_RIGHT_SWING:
        eff_stance_foot = FOOT_LEFT
        p_st = np.zeros(3, dtype=np.float64)
        psi_st = 0.0
        p_sw_cur = p_sw_in
        psi_sw_cur = psi_sw_in
        fs_is_left = 0.0
        phi_plan = phi_c
    else:
        fs_is_left = (
            choose_ds_first_swing_is_left_np(wp, p_right_in_left=p_sw_in, rng=rng)
            if first_swing_is_left is None
            else (1.0 if float(first_swing_is_left) >= 0.5 else 0.0)
        )
        if fs_is_left >= 0.5:
            # Left swings first -> Right becomes effective stance foot
            eff_stance_foot = FOOT_RIGHT
            p_st = np.array([p_sw_in[0], p_sw_in[1], 0.0], dtype=np.float64)
            psi_st = psi_sw_in
            p_sw_cur = np.zeros(3, dtype=np.float64)
            psi_sw_cur = 0.0
        else:
            # Right swings first -> Left remains stance foot
            eff_stance_foot = FOOT_LEFT
            p_st = np.zeros(3, dtype=np.float64)
            psi_st = 0.0
            p_sw_cur = np.array([p_sw_in[0], p_sw_in[1], 0.0], dtype=np.float64)
            psi_sw_cur = psi_sw_in
        phi_plan = 0.0

    if p_swing_start_local is not None and not is_ds:
        pss = np.asarray(p_swing_start_local, dtype=np.float64).reshape(-1)
        p_sw_start = np.array([float(pss[0]), float(pss[1]), 0.0], dtype=np.float64)
    else:
        p_sw_start = np.array([p_sw_cur[0], p_sw_cur[1], 0.0], dtype=np.float64)

    ref_steps_out = np.zeros((r_max, k_len, 4), dtype=np.float32)
    ref_stop_out = np.zeros((r_max, k_len), dtype=np.float32)
    ref_valid_out = np.zeros((r_max,), dtype=np.uint8)
    ref_homotopy_out = np.full((r_max,), HOMOTOPY_INVALID, dtype=np.int8)
    ref_weights_out = np.zeros((r_max,), dtype=np.float32)
    per_astar = [False] * r_max
    per_qp = [False] * r_max
    per_lat = [0.0] * r_max
    per_clr = [10.0] * r_max

    blocking = detect_blocking_obstacles_np(wp, true_obstacles)
    is_blocking = len(blocking) > 0
    primary_blk = blocking[0] if is_blocking else None

    locked_rel0: tuple[float, float, float, float] | None = None
    locked_step1: FootstepTarget | None = None
    active_stop1_f = 1.0 if float(active_stop1) >= 0.5 else 0.0
    if is_locked:
        locked_rel0 = _extract_locked_u1(active_u1_local, active_u1_yaw, active_t1, eff_stance_foot)
        dx1, dy1, dp1, t1_l = locked_rel0
        if not check_step_kinematics(0.0, 0.0, 0.0, eff_stance_foot, dx1, dy1, dp1, 1 - eff_stance_foot):
            # Refuse to silently mutate locked step 0; return invalid so caller sees bad locked u1
            return MultimodalPlanResult(
                ref_steps=ref_steps_out,
                ref_stop=ref_stop_out,
                ref_valid=ref_valid_out,
                ref_homotopy=ref_homotopy_out,
                ref_weights=ref_weights_out,
                first_swing_is_left=fs_is_left,
                is_blocking_obstacle=is_blocking,
                is_bilateral=False,
                used_astar=False,
                used_qp=False,
                per_ref_used_astar=tuple(per_astar),
                per_ref_used_qp=tuple(per_qp),
                per_ref_signed_lateral=tuple(per_lat),
                per_ref_min_clearance=tuple(per_clr),
                blocking_obstacles=blocking,
                solve_time_ms=(time.perf_counter() - t_wall_0) * 1e3,
            )
        locked_pos_w, locked_yaw_w = local_to_world_pose_np(
            np.array([dx1, dy1, 0.0], dtype=np.float64), dp1, p_st, psi_st
        )
        locked_step1 = FootstepTarget(
            foot=1 - eff_stance_foot,
            pos=locked_pos_w,
            yaw=float(locked_yaw_w),
            step_duration=t1_l,
            ds_duration=0.40 if active_stop1_f > 0.5 else 0.05,
            is_stop=(active_stop1_f > 0.5),
        )
        # If locked step 0 already commits to stop, subsequent steps 1..K-1 are canonical DS stop
        if active_stop1_f > 0.5:
            rel_s = np.zeros((k_len, 4), dtype=np.float32)
            rel_s[0] = np.array(locked_rel0, dtype=np.float32)
            stop_s = np.ones((k_len,), dtype=np.float32)
            rel_s, stop_s = _apply_monotone_stop_and_canonical_ds(rel_s, stop_s, eff_stance_foot)
            rel_s[0] = np.array(locked_rel0, dtype=np.float32)
            kin_ok, col_free, min_clr = _verify_chain_kinematics_and_collision(
                rel_s,
                eff_stance_foot,
                p_st,
                psi_st,
                p_sw_start,
                true_obstacles,
                phi_plan=phi_plan,
                is_locked=True,
                ds_durations=[0.40] * k_len,
            )
            if kin_ok and col_free:
                ref_steps_out[0] = rel_s
                ref_stop_out[0] = stop_s
                ref_valid_out[0] = 1
                ref_homotopy_out[0] = HOMOTOPY_STOP
                ref_weights_out[0] = np.float32(1.0)
                per_clr[0] = float(min_clr)
            return MultimodalPlanResult(
                ref_steps=ref_steps_out,
                ref_stop=ref_stop_out,
                ref_valid=ref_valid_out,
                ref_homotopy=ref_homotopy_out,
                ref_weights=ref_weights_out,
                first_swing_is_left=fs_is_left,
                is_blocking_obstacle=is_blocking,
                is_bilateral=False,
                used_astar=False,
                used_qp=False,
                per_ref_used_astar=tuple(per_astar),
                per_ref_used_qp=tuple(per_qp),
                per_ref_signed_lateral=tuple(per_lat),
                per_ref_min_clearance=tuple(per_clr),
                blocking_obstacles=blocking,
                solve_time_ms=(time.perf_counter() - t_wall_0) * 1e3,
            )

    astar_inst = (
        astar
        if astar is not None
        else SpatiotemporalFootstepAStar(
            horizon_steps=max(k_len, int(astar_horizon_steps)),
            min_expansions=4 if float(astar_time_budget_ms) <= 1.5 else 16,
            max_expansions=int(astar_max_expansions),
            time_budget_ms=float(astar_time_budget_ms),
            heuristic_weight=1.30,
        )
    )
    qp_inst = qp if qp is not None else DCMFootstepQP(n_steps=k_len)

    seeds = generate_bypass_goal_pairs_np(
        wp,
        true_obstacles,
        lookahead_dist_m=lookahead_dist_m,
        include_stop_seed=include_stop_ref_when_blocking,
        blocking_info=blocking,
    )
    nominal_seed = seeds[0]

    # When already in DS-stop at a stationary stop goal (no rotation/translation required),
    # try A*+QP first; if it stays stopped or otherwise, emit clean canonical DS hold.
    raw_candidates: list[_PlannedCandidate] = []

    for seed in seeds:
        if seed.homotopy == HOMOTOPY_LEFT:
            req_side = 1.0
        elif seed.homotopy == HOMOTOPY_RIGHT:
            req_side = -1.0
        else:
            req_side = 0.0

        cand: _PlannedCandidate | None = None
        if req_side != 0.0 and primary_blk is not None:
            # First try guided search with opposite-flank virtual blocker so A* commits strictly
            virt = _make_virtual_flank_blocker(primary_blk, req_side, p_st, p_sw_cur)
            astar_obs_guided = true_obstacles + [virt] if virt is not None else true_obstacles
            cand = _solve_single_seed(
                seed,
                astar_inst,
                qp_inst,
                eff_stance_foot,
                p_st,
                psi_st,
                p_sw_cur,
                psi_sw_cur,
                p_sw_start,
                xi_in,
                wp,
                true_obstacles,
                astar_obstacles=astar_obs_guided,
                phi_plan=phi_plan,
                is_locked=is_locked,
                is_ds_mode=is_ds,
                locked_step1=locked_step1,
                locked_rel_step0=locked_rel0,
                active_stop1=active_stop1_f,
                horizon_steps=k_len,
                primary_blk=primary_blk,
                required_side=req_side,
            )
            if cand is None and virt is not None:
                # Retry without virtual blocker (tight initial clearance)
                cand = _solve_single_seed(
                    seed,
                    astar_inst,
                    qp_inst,
                    eff_stance_foot,
                    p_st,
                    psi_st,
                    p_sw_cur,
                    psi_sw_cur,
                    p_sw_start,
                    xi_in,
                    wp,
                    true_obstacles,
                    astar_obstacles=true_obstacles,
                    phi_plan=phi_plan,
                    is_locked=is_locked,
                    is_ds_mode=is_ds,
                    locked_step1=locked_step1,
                    locked_rel_step0=locked_rel0,
                    active_stop1=active_stop1_f,
                    horizon_steps=k_len,
                    primary_blk=primary_blk,
                    required_side=req_side,
                )
            if cand is None:
                # Retry with a wider, slightly closer detour apex to clear near-field obstacle faster
                wider_lat = req_side * min(1.45, abs(seed.lateral_offset_m) + 0.24)
                closer_s = float(np.clip(primary_blk.s_path - 0.05, 0.45, 1.15))
                theta_t = math.atan2(float(seed.tangent_xy[1]), float(seed.tangent_xy[0]))
                fwd_like = math.cos(float(wrap_to_pi_np(nominal_seed.yaw - theta_t))) > 0.5
                yaw_w_ovr = (
                    float(wrap_to_pi_np(nominal_seed.yaw + req_side * 0.62)) if fwd_like else None
                )
                wider_seed = extract_lookahead_goal_pair_np(
                    wp,
                    lookahead_dist_m=closer_s,
                    lateral_offset_m=wider_lat,
                    yaw_override=yaw_w_ovr,
                    homotopy=seed.homotopy,
                )
                wider_seed.is_stop_goal = bool(wider_seed.is_terminal)
                cand = _solve_single_seed(
                    wider_seed,
                    astar_inst,
                    qp_inst,
                    eff_stance_foot,
                    p_st,
                    psi_st,
                    p_sw_cur,
                    psi_sw_cur,
                    p_sw_start,
                    xi_in,
                    wp,
                    true_obstacles,
                    astar_obstacles=astar_obs_guided,
                    phi_plan=phi_plan,
                    is_locked=is_locked,
                    is_ds_mode=is_ds,
                    locked_step1=locked_step1,
                    locked_rel_step0=locked_rel0,
                    active_stop1=active_stop1_f,
                    horizon_steps=k_len,
                    primary_blk=primary_blk,
                    required_side=req_side,
                )
        else:
            cand = _solve_single_seed(
                seed,
                astar_inst,
                qp_inst,
                eff_stance_foot,
                p_st,
                psi_st,
                p_sw_cur,
                psi_sw_cur,
                p_sw_start,
                xi_in,
                wp,
                true_obstacles,
                astar_obstacles=true_obstacles,
                phi_plan=phi_plan,
                is_locked=is_locked,
                is_ds_mode=is_ds,
                locked_step1=locked_step1,
                locked_rel_step0=locked_rel0,
                active_stop1=active_stop1_f,
                horizon_steps=k_len,
                primary_blk=primary_blk,
                required_side=0.0,
            )

        if cand is not None:
            raw_candidates.append(cand)

    # If blocking and no valid candidates yet (or stop seed wanted), try validated capture-stop fallback
    has_stop = any(c.homotopy == HOMOTOPY_STOP for c in raw_candidates)
    if (not raw_candidates) or (is_blocking and include_stop_ref_when_blocking and not has_stop):
        fb_cand = _build_capture_stop_candidate(
            eff_stance_foot,
            p_st,
            psi_st,
            p_sw_cur,
            p_sw_start,
            xi_in,
            wp,
            nominal_seed,
            true_obstacles,
            phi_plan=phi_plan,
            is_locked=is_locked,
            is_ds_mode=is_ds,
            locked_step1=locked_step1,
            locked_rel_step0=locked_rel0,
            active_t1=active_t1,
            active_stop1=active_stop1_f,
            horizon_steps=k_len,
            primary_blk=primary_blk,
            omega_0=qp_inst.omega_0,
        )
        if fb_cand is not None:
            raw_candidates.append(fb_cand)

    # Deduplicate by homotopy first (keep lowest cost per homotopy)
    best_by_homo: dict[int, _PlannedCandidate] = {}
    for cand in raw_candidates:
        prev = best_by_homo.get(cand.homotopy)
        if prev is None or cand.cost < prev.cost:
            best_by_homo[cand.homotopy] = cand

    def _is_near_duplicate(a: _PlannedCandidate, b: _PlannedCandidate) -> bool:
        mean_d = float(np.mean(np.hypot(a.pos_w[:, 0] - b.pos_w[:, 0], a.pos_w[:, 1] - b.pos_w[:, 1])))
        stop_same = bool(np.all(a.ref_stop == b.ref_stop))
        return mean_d < float(dedup_mean_dist_m) and stop_same

    # Assemble prioritized final list up to r_max
    selected: list[_PlannedCandidate] = []
    left_c = best_by_homo.get(HOMOTOPY_LEFT)
    right_c = best_by_homo.get(HOMOTOPY_RIGHT)
    is_bilateral = False

    if (
        left_c is not None
        and right_c is not None
        and left_c.signed_lateral > 0.0
        and right_c.signed_lateral < 0.0
        and (left_c.signed_lateral - right_c.signed_lateral) >= float(bilateral_min_sep_m)
    ):
        pair_lr = [left_c, right_c] if left_c.cost <= right_c.cost else [right_c, left_c]
        for c in pair_lr:
            if len(selected) < r_max:
                selected.append(c)
        is_bilateral = len(selected) >= 2 and r_max >= 2

    # Fill remaining slots with distinct remaining homotopies sorted by cost
    selected_homos = {c.homotopy for c in selected}
    remaining = sorted(
        [c for c in best_by_homo.values() if c.homotopy not in selected_homos],
        key=lambda c: c.cost,
    )
    for cand in remaining:
        if len(selected) >= r_max:
            break
        if any(_is_near_duplicate(cand, s) for s in selected):
            continue
        selected.append(cand)

    # If bilateral dropped due to r_max or separation, re-check strictly among selected
    sel_homos = {c.homotopy for c in selected}
    if HOMOTOPY_LEFT in sel_homos and HOMOTOPY_RIGHT in sel_homos:
        sl = next(c for c in selected if c.homotopy == HOMOTOPY_LEFT)
        sr = next(c for c in selected if c.homotopy == HOMOTOPY_RIGHT)
        is_bilateral = (
            sl.signed_lateral > 0.0
            and sr.signed_lateral < 0.0
            and (sl.signed_lateral - sr.signed_lateral) >= float(bilateral_min_sep_m)
        )
    else:
        is_bilateral = False

    n_sel = len(selected)
    if n_sel > 0:
        costs = np.array([c.cost for c in selected], dtype=np.float64)
        logits = -(costs - float(np.min(costs))) / 0.45
        w64 = np.exp(np.clip(logits, -40.0, 0.0))
        w64 /= float(np.sum(w64))
        w32 = np.maximum(w64.astype(np.float32), np.float32(1e-6))
        w32 /= np.float32(np.sum(w32))
        for i, cand in enumerate(selected):
            ref_steps_out[i] = cand.rel_steps
            ref_stop_out[i] = cand.ref_stop
            ref_valid_out[i] = 1
            ref_homotopy_out[i] = np.int8(cand.homotopy)
            ref_weights_out[i] = w32[i]
            per_astar[i] = bool(cand.used_astar)
            per_qp[i] = bool(cand.used_qp)
            per_lat[i] = float(cand.signed_lateral)
            per_clr[i] = float(cand.min_clearance)

    return MultimodalPlanResult(
        ref_steps=ref_steps_out,
        ref_stop=ref_stop_out,
        ref_valid=ref_valid_out,
        ref_homotopy=ref_homotopy_out,
        ref_weights=ref_weights_out,
        first_swing_is_left=float(fs_is_left),
        is_blocking_obstacle=bool(is_blocking),
        is_bilateral=bool(is_bilateral),
        used_astar=any(per_astar),
        used_qp=any(per_qp),
        per_ref_used_astar=tuple(per_astar),
        per_ref_used_qp=tuple(per_qp),
        per_ref_signed_lateral=tuple(per_lat),
        per_ref_min_clearance=tuple(per_clr),
        blocking_obstacles=blocking,
        solve_time_ms=(time.perf_counter() - t_wall_0) * 1e3,
    )


# ---------------------------------------------------------------------------
# Public API 4: Pure-NumPy Random SE(2) Path & Offline Scenario Sampler
# ---------------------------------------------------------------------------


def _sample_single_se2_path_np(
    family: int,
    rng: np.random.Generator,
    *,
    num_knots: int = _DEFAULT_PATH_NUM_KNOTS,
    difficulty: float = 1.0,
) -> tuple[SE2Path, float]:
    """Generate a single pure-NumPy ``SE2Path`` rooted at ``(0, 0), psi = 0`` + auxiliary ``s_stop``."""
    k = int(max(8, num_knots))
    u = np.linspace(0.0, 1.0, k, dtype=np.float64)
    diff = float(np.clip(difficulty, 0.0, 1.0))
    curv_scale = 0.4 + 0.6 * diff
    speed_scale = 0.55 + 0.45 * diff
    sign_main = -1.0 if float(rng.random()) < 0.5 else 1.0
    v_cruise = float(rng.uniform(0.35, 0.85)) * speed_scale
    s_aux_stop = -1.0

    if family == PATH_STRAIGHT:
        length = float(rng.uniform(3.0, 6.0))
        x = u * length
        y = np.zeros_like(u)
        psi = np.zeros_like(u)
        v_ref = np.full_like(u, v_cruise)
    elif family == PATH_ARC:
        length = float(rng.uniform(3.0, 6.0))
        kappa_mag = float(rng.uniform(0.18, 0.65)) * curv_scale
        kappa = sign_main * min(kappa_mag, (1.2 * math.pi) / max(length, 0.1))
        su = u * length
        th = kappa * su
        if abs(kappa) > 1e-4:
            x = np.sin(th) / kappa
            y = (1.0 - np.cos(th)) / kappa
        else:
            x = su
            y = np.zeros_like(u)
        psi = th
        v_ref = np.full_like(u, v_cruise)
    elif family == PATH_S_CURVE:
        length = float(rng.uniform(3.0, 6.0))
        amp = float(rng.uniform(0.35, 1.05)) * curv_scale
        phi_half = float(np.clip(2.0 * amp / max(length, 0.1), max(0.15, 0.25 * curv_scale), 1.25))
        kappa = sign_main * (2.0 * phi_half / max(length, 0.1))
        th_m = sign_main * phi_half
        x_m = math.sin(th_m) / kappa
        y_m = (1.0 - math.cos(th_m)) / kappa
        su = u * length
        first = u <= 0.5
        th1 = kappa * su
        th2 = kappa * (length - su)
        psi = np.where(first, th1, th2)
        x = np.where(first, np.sin(th1) / kappa, x_m + (math.sin(th_m) - np.sin(th2)) / kappa)
        y = np.where(first, (1.0 - np.cos(th1)) / kappa, y_m + (np.cos(th2) - math.cos(th_m)) / kappa)
        v_ref = np.full_like(u, v_cruise)
    elif family == PATH_STRAFE:
        length = float(rng.uniform(1.8, 3.8))
        v_stf = float(rng.uniform(0.18, 0.42)) * speed_scale
        x = np.zeros_like(u)
        y = sign_main * u * length
        psi = np.zeros_like(u)
        v_ref = np.full_like(u, v_stf)
    elif family == PATH_BACKWARD:
        length = float(rng.uniform(1.6, 3.5))
        v_bwd = float(rng.uniform(0.18, 0.42)) * speed_scale
        x = -u * length
        y = np.zeros_like(u)
        psi = np.zeros_like(u)
        v_ref = np.full_like(u, v_bwd)
    elif family == PATH_INPLACE_TURN:
        dpsi_mag = float(rng.uniform(0.5, math.pi))
        x = np.zeros_like(u)
        y = np.zeros_like(u)
        psi = u * (sign_main * dpsi_mag)
        v_ref = np.zeros_like(u)
        s_prog = u * (dpsi_mag * DEFAULT_YAW_PROGRESS_SCALE)
        return SE2Path(xy=np.stack([x, y], axis=1), psi=psi, v_ref=v_ref, s=s_prog), s_aux_stop
    elif family == PATH_MID_STOP:
        length = float(rng.uniform(3.0, 6.0))
        use_curve = float(rng.random()) < 0.5
        k_raw = float(rng.uniform(0.08, 0.35)) * curv_scale
        kappa = sign_main * min(k_raw, (0.75 * math.pi) / max(length, 0.1)) if use_curve else 0.0
        su = u * length
        th = kappa * su
        if abs(kappa) > 1e-4:
            x = np.sin(th) / kappa
            y = (1.0 - np.cos(th)) / kappa
        else:
            x = su
            y = np.zeros_like(u)
        psi = th
        stop_c = float(rng.uniform(0.35, 0.65))
        half_w = 0.07
        ramp_w = 0.14
        resume = 1.0 if float(rng.random()) < 0.70 else 0.0
        frac_pre = np.clip((stop_c - half_w - u) / ramp_w, 0.0, 1.0)
        gain_pre = 0.5 * (1.0 - np.cos(math.pi * frac_pre))
        frac_post = np.clip((u - (stop_c + half_w)) / ramp_w, 0.0, 1.0)
        gain_post = 0.5 * (1.0 - np.cos(math.pi * frac_post)) * resume
        in_plat = (u >= stop_c - half_w) & (u <= stop_c + half_w)
        gain = np.where(u < stop_c, gain_pre, gain_post)
        gain = np.where(in_plat, 0.0, gain)
        c_idx = int(np.clip(int(np.argmin(np.abs(u - stop_c))), 1, k - 2))
        gain[c_idx] = 0.0
        v_ref = v_cruise * gain
        s_aux_stop = stop_c * length
    elif family == PATH_TERMINAL_STOP:
        length = float(rng.uniform(1.5, 4.5))
        use_curve = float(rng.random()) < 0.5
        k_raw = float(rng.uniform(0.08, 0.35)) * curv_scale
        kappa = sign_main * min(k_raw, (0.75 * math.pi) / max(length, 0.1)) if use_curve else 0.0
        su = u * length
        th = kappa * su
        if abs(kappa) > 1e-4:
            x = np.sin(th) / kappa
            y = (1.0 - np.cos(th)) / kappa
        else:
            x = su
            y = np.zeros_like(u)
        psi = th
        decel_frac = float(rng.uniform(0.25, 0.45))
        rem = np.clip((1.0 - u) / max(decel_frac, 1e-3), 0.0, 1.0)
        v_ref = v_cruise * 0.5 * (1.0 - np.cos(math.pi * rem))
        v_ref[-1] = 0.0
        s_aux_stop = length
    else:
        raise ValueError(f"Invalid path family ID {family!r}; expected 0..{NUM_PATH_FAMILIES - 1}.")

    return SE2Path(xy=np.stack([x, y], axis=1), psi=psi, v_ref=v_ref), s_aux_stop


def _eval_path_at_s(path: SE2Path, s_q: float) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Evaluate ``(xy, psi, v_ref, unit_tangent)`` on an ``SE2Path`` at progress ``s_q``."""
    assert path.s is not None
    s = path.s
    k = len(path)
    sc = float(np.clip(s_q, float(s[0]), float(s[-1])))
    if k == 1:
        p = float(path.psi[0])
        return path.xy[0].copy(), p, float(path.v_ref[0]), np.array([math.cos(p), math.sin(p)])
    hi = int(np.clip(np.searchsorted(s, sc, side="right"), 1, k - 1))
    lo = hi - 1
    ds = float(s[hi] - s[lo])
    alpha = float(np.clip((sc - float(s[lo])) / ds, 0.0, 1.0)) if ds > 1e-12 else 0.0
    xy = path.xy[lo] + alpha * (path.xy[hi] - path.xy[lo])
    dp = float(wrap_to_pi_np(float(path.psi[hi] - path.psi[lo])))
    psi = float(wrap_to_pi_np(float(path.psi[lo]) + alpha * dp))
    v = float(path.v_ref[lo] + alpha * (path.v_ref[hi] - path.v_ref[lo]))
    seg = path.xy[hi] - path.xy[lo]
    sn = float(math.hypot(float(seg[0]), float(seg[1])))
    tan = seg / sn if sn > 1e-6 else np.array([math.cos(psi), math.sin(psi)], dtype=np.float64)
    return xy, psi, v, tan


def _sample_contact_xi_np(rng: np.random.Generator) -> np.ndarray:
    """Sample realistic normalized ``xi_contact`` ``(6,)`` float32 strictly inside ``[-1, 1]``."""
    # [mu_slide_L, mu_slide_R, mu_torsion_L, mu_torsion_R, solref_tc, roughness_amp]
    xi = np.empty((SAMPLER_CONTACT_XI_DIM,), dtype=np.float64)
    if float(rng.random()) < 0.75:
        mu_s = float(rng.uniform(-0.95, 0.95))
        xi[0] = np.clip(mu_s + float(rng.normal(0.0, 0.04)), -1.0, 1.0)
        xi[1] = np.clip(mu_s + float(rng.normal(0.0, 0.04)), -1.0, 1.0)
        mu_t = float(rng.uniform(-0.90, 0.90))
        xi[2] = np.clip(mu_t + float(rng.normal(0.0, 0.04)), -1.0, 1.0)
        xi[3] = np.clip(mu_t + float(rng.normal(0.0, 0.04)), -1.0, 1.0)
    else:
        # Split-mu surface
        xi[0] = float(rng.uniform(-1.0, 1.0))
        xi[1] = float(rng.uniform(-1.0, 1.0))
        xi[2] = float(rng.uniform(-1.0, 1.0))
        xi[3] = float(rng.uniform(-1.0, 1.0))
    xi[4] = float(rng.uniform(-0.90, 0.90))  # solref_tc
    xi[5] = float(rng.uniform(-1.0, 1.0))  # roughness_amp (0..8 mm mapped to [-1, +1])
    return np.clip(xi, -1.0, 1.0).astype(np.float32)


def sample_offline_scenario_np(
    rng: np.random.Generator,
    *,
    family: int | None = None,
    phase_bucket: str | None = None,
    family_weights: Sequence[float] = DEFAULT_PATH_FAMILY_WEIGHTS,
    phase_bucket_weights: Sequence[float] = DEFAULT_PHASE_BUCKET_WEIGHTS,
    num_waypoints: int = DEFAULT_PATH_NUM_WAYPOINTS,
    num_obs_slots: int = DEFAULT_OBS_NUM_SLOTS,
    lookahead_m: float = DEFAULT_PATH_LOOKAHEAD_M,
    obstacle_prob: float = 0.65,
    blocking_obstacle_prob: float = 0.55,
    dynamic_frac: float = 0.40,
    difficulty: float = 1.0,
) -> OfflineScenario:
    """Sample a physically consistent offline pure-NumPy scenario in reference ``F_stance``.

    Builds exact ``34-D`` ``obs_state`` matching spec §5.2.3 & ``landability_np.py`` /
    ``step_outcome_buffer.py`` (upright ``proj_grav = [0, 0, -1]``):
      * ``[0:3]``   ``e_mode`` ``[L_swing, R_swing, DS_stop]``
      * ``[3:6]``   ``timing`` ``[sin(pi * phi), cos(pi * phi), T_rem]``
      * ``[6:11]``  ``sw_pose`` ``[x_sw, y_sw, z_sw, cos_psi_sw, sin_psi_sw]``
      * ``[11:14]`` ``sw_vel`` ``[vx_sw, vy_sw, vz_sw]``
      * ``[14:19]`` ``active_u1`` ``[dx1, dy1, dz1, cos_dpsi1, sin_dpsi1]``
      * ``[19:24]`` ``pel_pose`` ``[x_pel, y_pel, z_pel, cos_psi_pel, sin_psi_pel]``
      * ``[24:26]`` ``v_com_xy`` ``[vx_com, vy_com]``
      * ``[26:28]`` ``xi_dcm_xy`` ``pel_xy + v_com_xy / G1_OMEGA_0``
      * ``[28:31]`` ``proj_grav`` ``[gx, gy, gz]`` in body frame (upright ``[0, 0, -1]``)
      * ``[31:34]`` ``ang_vel_b`` ``[wx, wy, wz]`` in body frame
    """
    if family is None:
        fw = np.asarray(family_weights, dtype=np.float64)
        if fw.shape != (NUM_PATH_FAMILIES,) or np.any(fw < 0.0) or float(np.sum(fw)) <= 0.0:
            raise ValueError(f"Invalid family_weights {family_weights!r}.")
        fw = fw / float(np.sum(fw))
        fam = int(rng.choice(NUM_PATH_FAMILIES, p=fw))
    else:
        fam = int(family)
        if not (0 <= fam < NUM_PATH_FAMILIES):
            raise ValueError(f"family must be in [0, {NUM_PATH_FAMILIES - 1}], got {family}.")

    if phase_bucket is None:
        pw = np.asarray(phase_bucket_weights, dtype=np.float64)
        if pw.shape != (len(PHASE_BUCKET_NAMES),) or np.any(pw < 0.0) or float(np.sum(pw)) <= 0.0:
            raise ValueError(f"Invalid phase_bucket_weights {phase_bucket_weights!r}.")
        pw = pw / float(np.sum(pw))
        bucket = PHASE_BUCKET_NAMES[int(rng.choice(len(PHASE_BUCKET_NAMES), p=pw))]
    else:
        bucket = str(phase_bucket)
        if bucket not in PHASE_BUCKET_NAMES:
            raise ValueError(f"Unknown phase_bucket {phase_bucket!r}; expected one of {PHASE_BUCKET_NAMES}.")

    if bucket == "phi_zero":
        mode = MODE_LEFT_SWING if float(rng.random()) < 0.5 else MODE_RIGHT_SWING
        phi = 0.0
    elif bucket == "mid_swing":
        mode = MODE_LEFT_SWING if float(rng.random()) < 0.5 else MODE_RIGHT_SWING
        phi = float(rng.uniform(0.05, G1_RETARGET_PHI_MAX))
    elif bucket == "locked_late_swing":
        mode = MODE_LEFT_SWING if float(rng.random()) < 0.5 else MODE_RIGHT_SWING
        phi = float(rng.uniform(G1_RETARGET_PHI_MAX + 0.01, 0.96))
    else:
        mode = MODE_DS_STOP
        phi = 1.0

    # Tick-aligned float32-safe step duration in [0.30, 0.54] s
    tick_count = int(rng.integers(16, 27))  # 0.32 .. 0.52 s (with occasional 0.30/0.54)
    if float(rng.random()) < 0.12:
        tick_count = 15 if float(rng.random()) < 0.5 else 27
    active_t1 = float(np.float32(0.02 * tick_count))

    path, s_aux_stop = _sample_single_se2_path_np(fam, rng, difficulty=difficulty)
    s_end = path.s_end

    # Choose realistic progress cursor s_cursor along path
    if fam == PATH_INPLACE_TURN:
        s_cursor = float(rng.uniform(0.0, 0.55 * s_end))
    elif fam == PATH_MID_STOP and s_aux_stop > 0.0:
        if float(rng.random()) < 0.65:
            s_cursor = float(np.clip(s_aux_stop - float(rng.uniform(0.0, 1.25)), 0.0, max(0.0, s_end - 0.5)))
        else:
            s_cursor = float(rng.uniform(0.0, max(0.0, s_end - 1.2)))
    elif fam == PATH_TERMINAL_STOP:
        if float(rng.random()) < 0.70:
            s_cursor = float(np.clip(s_end - float(rng.uniform(0.08, 1.40)), 0.0, s_end))
        else:
            s_cursor = float(rng.uniform(0.0, max(0.0, s_end - 1.2)))
    else:
        if float(rng.random()) < 0.12:
            s_cursor = float(np.clip(s_end - float(rng.uniform(0.25, 1.25)), 0.0, s_end))
        else:
            s_cursor = float(rng.uniform(0.0, max(0.0, s_end - 1.55)))

    c_xy, c_psi, c_v, c_tan = _eval_path_at_s(path, s_cursor)
    # Small realistic body tracking offset & heading jitter relative to path cursor
    lat_jit = float(rng.normal(0.0, 0.04)) if fam != PATH_INPLACE_TURN else float(rng.normal(0.0, 0.02))
    lat_jit = float(np.clip(lat_jit, -0.10, 0.10))
    yaw_jit = float(np.clip(float(rng.normal(0.0, 0.06)), -0.16, 0.16))
    c_nrm = np.array([-c_tan[1], c_tan[0]], dtype=np.float64)
    body_w_xy = c_xy + lat_jit * c_nrm
    body_w_psi = float(wrap_to_pi_np(c_psi + yaw_jit))

    # Place reference F_stance foot in world frame:
    #   L_swing -> Right is F_stance (offset -0.12 m along body +y)
    #   R_swing / DS_stop -> Left is F_stance (offset +0.12 m along body +y)
    st_lat_body = -0.5 * G1_NOMINAL_STANCE_WIDTH if mode == MODE_LEFT_SWING else 0.5 * G1_NOMINAL_STANCE_WIDTH
    cb, sb = math.cos(body_w_psi), math.sin(body_w_psi)
    p_st_w = body_w_xy + np.array([-sb * st_lat_body, cb * st_lat_body], dtype=np.float64)
    psi_st_w = body_w_psi

    # Resample local path_waypoints (N, 6) in reference F_stance
    path_wp = resample_path_local_np(
        path.xy,
        path.psi,
        path.v_ref,
        p_st_w,
        psi_st_w,
        s_cursor=s_cursor,
        num_waypoints=num_waypoints,
        lookahead_m=lookahead_m,
        path_s=path.s,
        dtype=np.float32,
    )

    # Sample 2D static & dynamic obstacles directly in reference F_stance
    m_slots = int(max(0, num_obs_slots))
    obs_list: list[DynamicObstacleTube] = []
    has_obs = m_slots > 0 and (float(rng.random()) < float(np.clip(obstacle_prob, 0.0, 1.0)))
    intended_blocking = False

    rem_spatial = float(s_end - s_cursor) if fam != PATH_INPLACE_TURN else 0.0
    if has_obs:
        max_active = max(1, min(m_slots, 4))
        n_obs = int(rng.integers(1, max_active + 1))

        # Place slot 0 as a near-field blocking obstacle on moving scenarios with sufficient path ahead
        can_block = (fam != PATH_INPLACE_TURN) and (rem_spatial >= 0.92) and (c_v > 0.08 or fam in (PATH_MID_STOP, PATH_TERMINAL_STOP))
        if can_block and (float(rng.random()) < float(np.clip(blocking_obstacle_prob, 0.0, 1.0))):
            d_hi = min(1.42, rem_spatial - 0.12)
            d_lo = min(0.92, d_hi)
            # Strafe/backward have smaller 4-step displacement, keep blocking slightly closer
            if fam in (PATH_STRAFE, PATH_BACKWARD):
                d_hi = min(1.08, rem_spatial - 0.10)
                d_lo = min(0.84, d_hi)
            d_blk = float(rng.uniform(d_lo, max(d_lo + 1e-4, d_hi)))
            r_blk = float(rng.uniform(0.16, 0.27))
            p_bw, _, v_bw, t_bw = _eval_path_at_s(path, s_cursor + d_blk)
            dp_b, _ = world_to_local_pose_np(p_bw, 0.0, p_st_w, psi_st_w)
            cs_w, ss_w = math.cos(psi_st_w), math.sin(psi_st_w)
            tb_loc = np.array([cs_w * t_bw[0] + ss_w * t_bw[1], -ss_w * t_bw[0] + cs_w * t_bw[1]])
            tbn = float(np.linalg.norm(tb_loc))
            if tbn > 1e-6:
                tb_loc /= tbn
            nb_loc = np.array([-tb_loc[1], tb_loc[0]])
            lat_blk = float(rng.uniform(-0.08, 0.08))
            c_hit = dp_b[:2] + lat_blk * nb_loc

            is_dyn = float(rng.random()) < float(np.clip(dynamic_frac, 0.0, 1.0)) * 0.75
            if is_dyn:
                t_hit_est = float(np.clip(d_blk / max(v_bw, 0.55), 0.7, 1.55))
                spd = float(rng.uniform(0.10, 0.30))
                ang_v = float(rng.uniform(-math.pi, math.pi))
                vel_b = np.array([spd * math.cos(ang_v), spd * math.sin(ang_v)], dtype=np.float64)
                pos_b0 = c_hit - vel_b * t_hit_est
                sig_b = float(rng.uniform(0.03, 0.07))
                # Ensure dynamic obstacle starts well clear of the robot at t = 0
                if math.hypot(float(pos_b0[0]), float(pos_b0[1])) < r_blk + 0.80:
                    vel_b = np.zeros(2, dtype=np.float64)
                    pos_b0 = c_hit.copy()
                    sig_b = 0.02
            else:
                vel_b = np.zeros(2, dtype=np.float64)
                pos_b0 = c_hit.copy()
                sig_b = 0.02

            # Enforce spawn safety clearance wrt stance & body midpoint at t=0
            body_loc_0 = np.array([0.0, -st_lat_body], dtype=np.float64)
            dist_body = math.hypot(float(pos_b0[0] - body_loc_0[0]), float(pos_b0[1] - body_loc_0[1]))
            dist_st = math.hypot(float(pos_b0[0]), float(pos_b0[1]))
            if min(dist_body, dist_st) >= r_blk + G1_UPPER_BODY_RADIUS + 0.34:
                obs_list.append(
                    DynamicObstacleTube(
                        pos_xy=pos_b0,
                        vel_xy=vel_b,
                        radius=r_blk,
                        sigma_v=sig_b,
                        t0=0.0,
                        height=_DEFAULT_OBS_HEIGHT,
                        obs_id=0,
                    )
                )
                intended_blocking = True

        # Ambient obstacles filling remaining active slots (kept clear of robot start and bypass apexes)
        while len(obs_list) < n_obs:
            oid = len(obs_list)
            r_amb = float(rng.uniform(0.18, 0.40))
            if fam == PATH_INPLACE_TURN:
                ang = float(rng.uniform(-math.pi, math.pi))
                rad = r_amb + float(rng.uniform(0.95, 2.30))
                pos_a = np.array([rad * math.cos(ang), rad * math.sin(ang)], dtype=np.float64)
            else:
                d_amb = float(rng.uniform(0.55, min(max(0.85, rem_spatial), 3.0)))
                p_aw, _, _, t_aw = _eval_path_at_s(path, min(s_end, s_cursor + d_amb))
                dp_a, _ = world_to_local_pose_np(p_aw, 0.0, p_st_w, psi_st_w)
                cs_w, ss_w = math.cos(psi_st_w), math.sin(psi_st_w)
                ta_loc = np.array([cs_w * t_aw[0] + ss_w * t_aw[1], -ss_w * t_aw[0] + cs_w * t_aw[1]])
                tan_n = float(np.linalg.norm(ta_loc))
                if tan_n > 1e-6:
                    ta_loc /= tan_n
                na_loc = np.array([-ta_loc[1], ta_loc[0]])
                s_side = -1.0 if float(rng.random()) < 0.5 else 1.0
                # Leave bilateral bypass corridors open when a blocking obstacle is already present
                lat_lo = 1.45 if intended_blocking else 0.90
                lat_hi = 2.65
                pos_a = dp_a[:2] + s_side * float(rng.uniform(lat_lo, lat_hi)) * na_loc

            min_c = r_amb + 0.90
            cd = math.hypot(float(pos_a[0]), float(pos_a[1]))
            if cd < min_c:
                pos_a = (pos_a / max(cd, 1e-6)) * (min_c + 0.05) if cd > 1e-6 else np.array([min_c + 0.05, 0.0])

            is_dyn_a = float(rng.random()) < float(np.clip(dynamic_frac, 0.0, 1.0))
            if is_dyn_a:
                spd_a = float(rng.uniform(0.12, 0.55)) * (0.4 + 0.6 * float(np.clip(difficulty, 0.0, 1.0)))
                ang_va = float(rng.uniform(-math.pi, math.pi))
                vel_a = np.array([spd_a * math.cos(ang_va), spd_a * math.sin(ang_va)], dtype=np.float64)
                sig_a = float(rng.uniform(0.05, 0.12))
                # Avoid ambient dynamic obstacle sweeping across robot at t=0.5..1.2 if already intended_blocking
                if intended_blocking and math.hypot(float(pos_a[0] + 0.9 * vel_a[0]), float(pos_a[1] + 0.9 * vel_a[1])) < r_amb + 1.05:
                    vel_a = -vel_a
            else:
                vel_a = np.zeros(2, dtype=np.float64)
                sig_a = 0.02

            obs_list.append(
                DynamicObstacleTube(
                    pos_xy=pos_a,
                    vel_xy=vel_a,
                    radius=r_amb,
                    sigma_v=sig_a,
                    t0=0.0,
                    height=_DEFAULT_OBS_HEIGHT,
                    obs_id=oid,
                )
            )

    obs_tubes = encode_obstacles_local_np(
        obs_list,
        np.zeros(2, dtype=np.float64),
        0.0,
        t_query=0.0,
        num_slots=m_slots,
        dtype=np.float32,
    )
    # Re-decode encoded slots so planner & obs_tubes tensor match bit-for-bit in float32
    obstacles_local = decode_obs_tubes_local_np(obs_tubes, t0=0.0)

    # Synthesize physically consistent 3D-LIPM / G1 dynamic state in reference F_stance
    wp64 = path_wp.astype(np.float64)
    z_pel = float(G1_COM_HEIGHT + np.clip(float(rng.normal(0.0, 0.010)), -0.025, 0.025))
    roll = float(np.clip(float(rng.normal(0.0, 0.04)), -0.14, 0.14))
    pitch = float(np.clip(float(rng.normal(0.0, 0.04)), -0.14, 0.14))
    proj_grav = _projected_gravity_from_rp_np(roll, pitch)

    if mode == MODE_DS_STOP:
        # Reference F_stance is Left foot at (0, 0, 0), yaw = 0. Right foot stored in sw_pose & active_u1.
        stagger_x = float(np.clip(float(rng.normal(0.0, 0.020)), -0.045, 0.045))
        width_y = float(np.clip(G1_NOMINAL_STANCE_WIDTH + float(rng.normal(0.0, 0.015)), 0.20, 0.28))
        psi_r = float(np.clip(float(rng.normal(0.0, 0.03)), -0.08, 0.08))
        p_sw_loc = np.array([stagger_x, -width_y, 0.0], dtype=np.float64)
        psi_sw_loc = psi_r
        p_sw_start_loc = p_sw_loc.copy()
        v_sw_loc = np.zeros(3, dtype=np.float64)

        dx1_f, dy1_f, dp1_f = float(np.float32(stagger_x)), float(np.float32(-width_y)), float(np.float32(psi_r))
        active_u1 = np.array(
            [dx1_f, dy1_f, 0.0, math.cos(dp1_f), math.sin(dp1_f)], dtype=np.float32
        )
        active_stop1 = 1.0
        fs_is_left = choose_ds_first_swing_is_left_np(wp64, p_right_in_left=p_sw_loc, rng=rng)

        # Shift pelvis/DCM mildly toward supporting foot (pre-liftoff weight shift) for smooth exit capturability
        st_xy = p_sw_loc[:2] if fs_is_left >= 0.5 else np.zeros(2, dtype=np.float64)
        sw_xy = np.zeros(2, dtype=np.float64) if fs_is_left >= 0.5 else p_sw_loc[:2]
        w_st = float(rng.uniform(0.55, 0.72))
        pel_xy = w_st * st_xy + (1.0 - w_st) * sw_xy + np.clip(rng.normal(0.0, 0.012, size=2), -0.025, 0.025)
        pel_yaw = float(wrap_to_pi_np(0.5 * psi_r + float(np.clip(rng.normal(0.0, 0.025), -0.06, 0.06))))
        v_com_xy = np.clip(rng.normal(0.0, 0.035, size=2), -0.08, 0.08)
        xi_dcm_xy = pel_xy + v_com_xy / G1_OMEGA_0
        ang_vel_b = np.clip(rng.normal(0.0, 0.05, size=3), -0.15, 0.15)
        t_rem = 0.0
        phi_eff = 1.0
    else:
        sign_y = 1.0 if mode == MODE_LEFT_SWING else -1.0
        eff_st_foot = FOOT_RIGHT if mode == MODE_LEFT_SWING else FOOT_LEFT
        fs_is_left = 1.0 if mode == MODE_LEFT_SWING else 0.0

        # Estimate natural active step target (dx1, dy1, dpsi1) aligned with local path direction
        nom_goal = extract_lookahead_goal_pair_np(wp64, lookahead_dist_m=0.55)
        if nom_goal.is_inplace_turn:
            dx_raw = float(rng.normal(0.0, 0.015))
            dy_raw = sign_y * (G1_NOMINAL_STANCE_WIDTH + float(rng.normal(0.0, 0.015)))
            dp_raw = float(np.clip(nom_goal.yaw * 0.5, -0.36, 0.36))
        elif nom_goal.is_stop_goal and nom_goal.lookahead_dist_m <= 0.18:
            dx_raw = float(np.clip(nom_goal.center_xy[0], -0.06, 0.06))
            dy_raw = sign_y * G1_NOMINAL_STANCE_WIDTH
            dp_raw = float(np.clip(nom_goal.yaw, -0.12, 0.12))
        else:
            step_v = max(0.0, c_v)
            step_disp = step_v * active_t1
            if fam == PATH_STRAFE:
                s_dir = 1.0 if float(wp64[min(3, len(wp64) - 1), 1]) > -st_lat_body else -1.0
                dx_raw = float(rng.normal(0.0, 0.02))
                dy_shift = s_dir * float(rng.uniform(0.04, 0.09))
                dy_raw = sign_y * float(np.clip(G1_NOMINAL_STANCE_WIDTH + sign_y * dy_shift, 0.16, 0.34))
                dp_raw = float(rng.normal(0.0, 0.02))
            elif fam == PATH_BACKWARD:
                dx_raw = -float(np.clip(step_disp + float(rng.normal(0.0, 0.025)), 0.06, 0.19))
                dy_raw = sign_y * (G1_NOMINAL_STANCE_WIDTH + float(rng.normal(0.0, 0.015)))
                dp_raw = float(rng.normal(0.0, 0.02))
            else:
                dx_raw = float(np.clip(step_disp + float(rng.normal(0.0, 0.03)), 0.0, 0.32))
                dy_raw = sign_y * (G1_NOMINAL_STANCE_WIDTH + float(rng.normal(0.0, 0.02)))
                dp_raw = float(np.clip(nom_goal.yaw * 0.45 + float(rng.normal(0.0, 0.03)), -0.32, 0.36))

        dx1_f, dy1_f, dp1_f = _project_step_f32_safe(eff_st_foot, dx_raw, dy_raw, dp_raw)

        # Decide active_stop1 for locked closing-stop scenarios (only when stopping cleanly near target)
        want_stop1 = (
            nom_goal.is_stop_goal
            and nom_goal.lookahead_dist_m <= 0.16
            and abs(dx1_f) <= 0.08
            and (bucket == "locked_late_swing")
            and (float(rng.random()) < 0.55)
        )
        active_stop1 = 1.0 if want_stop1 else 0.0

        # Swing start position behind stance foot (kept within 0.80 * v_swing_max * active_t1 chord)
        p_sw_start_xy = np.array(
            [-0.75 * dx1_f, sign_y * G1_NOMINAL_STANCE_WIDTH], dtype=np.float64
        )
        u1_xy = np.array([dx1_f, dy1_f], dtype=np.float64)
        chord_vec = u1_xy - p_sw_start_xy
        chord_len = float(np.linalg.norm(chord_vec))
        max_chord = 0.78 * G1_V_SWING_MAX * active_t1
        if chord_len > max_chord and chord_len > 1e-6:
            p_sw_start_xy = u1_xy - (max_chord / chord_len) * chord_vec
        psi_sw_start = float(wrap_to_pi_np(-0.4 * dp1_f))
        p_sw_start_loc = np.array([p_sw_start_xy[0], p_sw_start_xy[1], 0.0], dtype=np.float64)

        # If locked late swing and active_u1 collides with obstacle, fall back to neutral side-by-side step
        if obstacles_local and bucket == "locked_late_swing":
            rem_t_chk = max(0.02, (1.0 - phi) * active_t1)
            ok_u1, _ = check_dual_envelope_collision(
                0.0, 0.0, p_sw_start_xy[0], p_sw_start_xy[1], dx1_f, dy1_f, 0.0, rem_t_chk, 0.05, obstacles_local
            )
            if not ok_u1:
                dx1_f, dy1_f, dp1_f = _project_step_f32_safe(eff_st_foot, 0.0, sign_y * G1_NOMINAL_STANCE_WIDTH, 0.0)
                u1_xy = np.array([dx1_f, dy1_f], dtype=np.float64)

        active_u1 = np.array(
            [dx1_f, dy1_f, 0.0, math.cos(dp1_f), math.sin(dp1_f)], dtype=np.float32
        )

        # Smooth cycloid swing foot pose & velocity at phase phi
        alpha_sw = 0.5 * (1.0 - math.cos(math.pi * phi))
        dalpha_dt = 0.5 * math.pi * math.sin(math.pi * phi) / max(active_t1, G1_STEP_T_MIN)
        sw_xy = (1.0 - alpha_sw) * p_sw_start_xy + alpha_sw * u1_xy
        if 0.0 < phi <= G1_RETARGET_PHI_MAX:
            sw_xy = sw_xy + np.clip(rng.normal(0.0, 0.012, size=2), -0.025, 0.025)
            # Ensure active_u1 stays mid-swing reachable from sw_xy
            r_allow = 0.90 * G1_V_SWING_MAX * (1.0 - phi) * active_t1
            d_u1 = u1_xy - sw_xy
            n_u1 = float(np.linalg.norm(d_u1))
            if n_u1 > r_allow and n_u1 > 1e-6:
                sw_xy = u1_xy - (r_allow / n_u1) * d_u1
        z_sw = 0.065 * (math.sin(math.pi * phi) ** 2)
        p_sw_loc = np.array([sw_xy[0], sw_xy[1], z_sw], dtype=np.float64)
        psi_sw_loc = float(wrap_to_pi_np(psi_sw_start + alpha_sw * float(wrap_to_pi_np(dp1_f - psi_sw_start))))

        v_sw_xy = dalpha_dt * (u1_xy - p_sw_start_xy)
        vn_xy = float(np.linalg.norm(v_sw_xy))
        if vn_xy > G1_V_SWING_MAX and vn_xy > 1e-6:
            v_sw_xy = v_sw_xy * (G1_V_SWING_MAX / vn_xy)
        v_sw_z = 0.065 * 2.0 * math.pi * math.sin(math.pi * phi) * math.cos(math.pi * phi) / max(active_t1, G1_STEP_T_MIN)
        v_sw_loc = np.array([v_sw_xy[0], v_sw_xy[1], v_sw_z], dtype=np.float64)

        # Exact 3D-LIPM phase-interpolated DCM consistent with natural alternating gait limit cycle
        b_next = math.exp(G1_OMEGA_0 * 0.42)
        if active_stop1 > 0.5 or (nom_goal.is_stop_goal and nom_goal.lookahead_dist_m <= 0.16):
            xi_td1_eq = 0.5 * u1_xy
        else:
            # Nominal step 2 in F_{u1} -> world (F_stance)
            c1, s1 = math.cos(dp1_f), math.sin(dp1_f)
            dx2_nom = dx1_f * 0.85
            dy2_nom = -sign_y * G1_NOMINAL_STANCE_WIDTH
            p2_est = u1_xy + np.array([c1 * dx2_nom - s1 * dy2_nom, s1 * dx2_nom + c1 * dy2_nom])
            xi_td1_eq = u1_xy + (p2_est - u1_xy) / b_next
        xi_td1_jit = xi_td1_eq + np.clip(rng.normal(0.0, 0.018, size=2), -0.04, 0.04)
        rem_t = (1.0 - phi) * active_t1
        xi_dcm_xy = math.exp(-G1_OMEGA_0 * rem_t) * xi_td1_jit

        # Pelvis midpoint tracks smoothly between stance foot and swinging foot
        pel_x = (-0.18 + 0.65 * phi) * dx1_f + float(np.clip(rng.normal(0.0, 0.015), -0.035, 0.035))
        pel_y = sign_y * (0.06 + 0.055 * phi) + float(np.clip(rng.normal(0.0, 0.012), -0.025, 0.025))
        pel_xy = np.array([pel_x, pel_y], dtype=np.float64)
        pel_yaw = float(wrap_to_pi_np(0.5 * alpha_sw * dp1_f + float(np.clip(rng.normal(0.0, 0.03), -0.08, 0.08))))
        v_com_xy = G1_OMEGA_0 * (xi_dcm_xy - pel_xy)

        wz = dp1_f / max(active_t1, G1_STEP_T_MIN) + float(rng.normal(0.0, 0.10))
        ang_vel_b = np.array(
            [
                float(np.clip(rng.normal(0.0, 0.16), -0.45, 0.45)),
                float(np.clip(rng.normal(0.0, 0.16), -0.45, 0.45)),
                float(np.clip(wz, -1.2, 1.2)),
            ],
            dtype=np.float64,
        )
        t_rem = (1.0 - phi) * max(active_t1, G1_STEP_T_MIN)
        phi_eff = phi

    # Pack locked 34-D obs_state (float32) in reference F_stance
    obs_state = np.zeros((SAMPLER_OBS_STATE_DIM,), dtype=np.float32)
    obs_state[mode] = np.float32(1.0)  # [0:3] e_mode
    obs_state[3] = np.float32(math.sin(math.pi * phi_eff))  # [3:6] timing
    obs_state[4] = np.float32(math.cos(math.pi * phi_eff))
    obs_state[5] = np.float32(t_rem)
    obs_state[6:9] = p_sw_loc.astype(np.float32)  # [6:11] sw_pose
    obs_state[9] = np.float32(math.cos(psi_sw_loc))
    obs_state[10] = np.float32(math.sin(psi_sw_loc))
    obs_state[11:14] = v_sw_loc.astype(np.float32)  # [11:14] sw_vel
    obs_state[14:19] = active_u1  # [14:19] active_u1
    obs_state[19:21] = pel_xy.astype(np.float32)  # [19:24] pel_pose
    obs_state[21] = np.float32(z_pel)
    obs_state[22] = np.float32(math.cos(pel_yaw))
    obs_state[23] = np.float32(math.sin(pel_yaw))
    obs_state[24:26] = v_com_xy.astype(np.float32)  # [24:26] v_com_xy
    # Recompute float32 xi_dcm_xy directly from float32 pel_xy and v_com_xy for exact consistency
    xi_f32 = obs_state[19:21].astype(np.float64) + obs_state[24:26].astype(np.float64) / G1_OMEGA_0
    obs_state[26:28] = xi_f32.astype(np.float32)  # [26:28] xi_dcm_xy
    obs_state[28:31] = proj_grav.astype(np.float32)  # [28:31] proj_grav (upright -> [0, 0, -1])
    obs_state[31:34] = ang_vel_b.astype(np.float32)  # [31:34] ang_vel_b

    xi_contact = _sample_contact_xi_np(rng)

    return OfflineScenario(
        obs_state=obs_state,
        xi_contact=xi_contact,
        path_waypoints=path_wp,
        obs_tubes=obs_tubes,
        obstacles=obstacles_local,
        mode=int(mode),
        phi=float(np.float32(phi_eff)),
        active_t1=float(np.float32(active_t1)),
        active_stop1=float(np.float32(active_stop1)),
        active_u1_local=active_u1.copy(),
        active_u1_yaw=float(dp1_f),
        p_swing_local=p_sw_loc,
        psi_swing_local=psi_sw_loc,
        p_swing_start_local=p_sw_start_loc,
        xi_dcm_local=obs_state[26:28].astype(np.float64),
        first_swing_is_left=float(fs_is_left),
        path_family=int(fam),
        phase_bucket=bucket,
        has_obstacles=bool(len(obstacles_local) > 0),
        intended_blocking=bool(intended_blocking),
    )


__all__ = [
    "DEFAULT_PATH_FAMILY_WEIGHTS",
    "DEFAULT_PHASE_BUCKET_WEIGHTS",
    "HOMOTOPY_INVALID",
    "HOMOTOPY_LEFT",
    "HOMOTOPY_NOMINAL",
    "HOMOTOPY_RIGHT",
    "HOMOTOPY_STOP",
    "NUM_PATH_FAMILIES",
    "PATH_ARC",
    "PATH_BACKWARD",
    "PATH_FAMILY_NAMES",
    "PATH_INPLACE_TURN",
    "PATH_MID_STOP",
    "PATH_STRAFE",
    "PATH_STRAIGHT",
    "PATH_S_CURVE",
    "PATH_TERMINAL_STOP",
    "PHASE_BUCKET_NAMES",
    "SAMPLER_CONTACT_XI_DIM",
    "SAMPLER_HORIZON_STEPS",
    "SAMPLER_LABEL_SCHEMA_VERSION",
    "SAMPLER_MAX_REFS",
    "SAMPLER_OBS_STATE_DIM",
    "BlockingObstacleInfo",
    "LookaheadGoalPair",
    "MultimodalPlanResult",
    "OfflineScenario",
    "PathFamily",
    "choose_ds_first_swing_is_left_np",
    "decode_obs_tubes_local_np",
    "detect_blocking_obstacles_np",
    "expand_pose_to_foot_pair_np",
    "extract_lookahead_goal_pair_np",
    "generate_bypass_goal_pairs_np",
    "get_planner_bounds_dict",
    "plan_multimodal_path_references_np",
    "sample_offline_scenario_np",
]
