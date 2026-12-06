"""10-20 Hz Anytime Spatiotemporal A* over discrete G1 footstep & timing primitives.

Pure NumPy / Python standard-library implementation (zero PyTorch / mjlab / MuJoCo deps):
  * Discrete step durations ``T_k in {0.32, 0.42, 0.52} s`` and double-support dwell
    ``T_DS in {0.05, 0.40} s`` enabling dash, cruise, lateral detour, and wait-and-yield
    maneuvers without introducing continuous body-velocity commands;
  * Strict anti-crossover (``y_L_in_R > 0.14 m``, ``y_R_in_L < -0.14 m``) in both stance
    and landing heading frames plus G1 asymmetric hip-roll / leg reachability bounds;
  * 1-2 step 3D-LIPM / DCM capturability pruning (``omega_0 = sqrt(9.81 / 0.757)``);
  * Dual-envelope spatiotemporal moving-obstacle collision checking (ground foot + swing
    chord envelope and ``0.32 m`` upper-body cylinder envelope).
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass

import numpy as np

from supermimic.planner.types import (
    FOOT_LEFT,
    G1_FOOT_COLLISION_RADIUS,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_OMEGA_0,
    G1_UPPER_BODY_RADIUS,
    DynamicObstacleTube,
    FootstepTarget,
    parse_foot,
    wrap_to_pi_np,
)

STEP_DURATIONS: tuple[float, float, float] = (0.32, 0.42, 0.52)
DS_DURATIONS: tuple[float, float] = (0.05, 0.40)


@dataclass(frozen=True)
class StepPrimitive:
    """Relative step primitive in stance-foot heading frame (with outward lateral magnitude)."""

    dx: float
    dy_outward: float  # +dy_outward for Left swing, -dy_outward for Right swing (> 0.14 m)
    dpsi: float
    step_duration: float  # T_k in {0.32, 0.42, 0.52}
    ds_duration: float  # T_DS in {0.05, 0.40}
    effort_cost: float


@dataclass
class _SearchNode:
    """Internal spatiotemporal A* node."""

    f_cost: float
    g_cost: float
    h_cost: float
    depth: int
    foot: int  # foot that just landed at (x, y, psi) -> stance foot for depth+1
    x: float
    y: float
    psi: float
    other_x: float  # pose of the other foot (which lifts off next)
    other_y: float
    other_psi: float
    t: float  # elapsed time [s] after T_k + T_DS
    xi_x: float  # DCM capture point [m] at time t
    xi_y: float
    step_duration: float
    ds_duration: float
    is_goal_pair: bool
    parent: _SearchNode | None


@dataclass
class AStarSearchResult:
    """Result of Anytime Spatiotemporal A* search."""

    steps: list[FootstepTarget]
    xi_traj: np.ndarray
    reached_goal: bool
    expansions: int
    solve_time_ms: float


def check_step_kinematics(
    x_stance: float,
    y_stance: float,
    psi_stance: float,
    foot_stance: int,
    x_land: float,
    y_land: float,
    psi_land: float,
    foot_land: int,
    *,
    min_anti_crossover_y: float = G1_MIN_ANTI_CROSSOVER_Y,
    max_dx_fwd: float = 0.42,
    max_dx_bwd: float = 0.22,
    max_dy_outward: float = 0.38,
    max_dpsi: float = 0.48,
) -> bool:
    """Verify G1 kinematic reachability and strict anti-crossover in both foot frames."""
    if foot_land == foot_stance:
        return False

    c_s = math.cos(psi_stance)
    s_s = math.sin(psi_stance)
    rx = x_land - x_stance
    ry = y_land - y_stance
    dx = c_s * rx + s_s * ry
    dy = -s_s * rx + c_s * ry
    dpsi = math.atan2(math.sin(psi_land - psi_stance), math.cos(psi_land - psi_stance))

    if dx < -max_dx_bwd - 1e-6 or dx > max_dx_fwd + 1e-6:
        return False
    if abs(dpsi) > max_dpsi + 1e-6:
        return False

    if foot_land == FOOT_LEFT:
        # Left landing wrt Right stance: y_L_in_R > 0.14 m
        if dy <= min_anti_crossover_y or dy > max_dy_outward + 1e-6:
            return False
    else:
        # Right landing wrt Left stance: y_R_in_L < -0.14 m
        if dy >= -min_anti_crossover_y or dy < -max_dy_outward - 1e-6:
            return False

    # Also verify reverse relative y in landing heading frame (prevents toe/heel crossover on turns)
    c_l = math.cos(psi_land)
    s_l = math.sin(psi_land)
    dy_stance_in_land = -s_l * (-rx) + c_l * (-ry)
    if foot_land == FOOT_LEFT:
        # Right stance in Left landing frame: y_R_in_L < -0.14 m
        if dy_stance_in_land >= -min_anti_crossover_y:
            return False
    else:
        # Left stance in Right landing frame: y_L_in_R > 0.14 m
        if dy_stance_in_land <= min_anti_crossover_y:
            return False

    dx_lim = max_dx_fwd if dx >= 0.0 else max_dx_bwd
    ell = (dx / dx_lim) ** 2 + ((abs(dy) - G1_NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (dpsi / 0.52) ** 2
    return ell <= 1.30


def propagate_and_check_dcm_capture(
    x_stance: float,
    y_stance: float,
    psi_stance: float,
    xi_prev_x: float,
    xi_prev_y: float,
    x_land: float,
    y_land: float,
    psi_land: float,
    foot_land: int,
    step_duration: float,
    ds_duration: float,
    *,
    omega_0: float = G1_OMEGA_0,
    sole_half_len: float = 0.075,
    sole_half_wid: float = 0.035,
) -> tuple[bool, float, float]:
    """Propagate 3D-LIPM DCM over stance on ``p_stance`` + DS and check 1-2 step capturability.

    During swing of duration ``T_k``, the robot pivots on ``p_stance`` with bounded sole
    CoP ``dr_stance in [-0.075, +0.075] x [-0.035, +0.035] m`` steering touchdown DCM
    toward ``p_land``. At touchdown, ``xi_td`` must lie inside the 1-2 step capture region
    of ``p_land`` (strictly rejecting backward/static steps under high forward momentum).
    """
    b_sw = math.exp(omega_0 * step_duration)
    bm1 = max(b_sw - 1.0, 1e-6)

    # Nominal zero-ankle-torque touchdown DCM over p_stance
    xi_nom_x = x_stance + b_sw * (xi_prev_x - x_stance)
    xi_nom_y = y_stance + b_sw * (xi_prev_y - y_stance)

    # Optimal bounded CoP offset inside p_stance sole to steer xi_td toward p_land
    c_s = math.cos(psi_stance)
    s_s = math.sin(psi_stance)
    err_w_x = (xi_nom_x - x_land) / bm1
    err_w_y = (xi_nom_y - y_land) / bm1
    dr_loc_x = max(-sole_half_len, min(sole_half_len, c_s * err_w_x + s_s * err_w_y))
    dr_loc_y = max(-sole_half_wid, min(sole_half_wid, -s_s * err_w_x + c_s * err_w_y))
    dr_w_x = c_s * dr_loc_x - s_s * dr_loc_y
    dr_w_y = s_s * dr_loc_x + c_s * dr_loc_y

    xi_td_x = xi_nom_x - bm1 * dr_w_x
    xi_td_y = xi_nom_y - bm1 * dr_w_y

    # Express touchdown DCM error in landing foot frame F_land
    c_l = math.cos(psi_land)
    s_l = math.sin(psi_land)
    ex = c_l * (xi_td_x - x_land) + s_l * (xi_td_y - y_land)
    ey = -s_l * (xi_td_x - x_land) + c_l * (xi_td_y - y_land)

    # 1-2 step capturability region from p_land:
    # Next step from p_land can reach at most dx in [-0.22, +0.42] + sole_half_len (0.075) -> 0.495 m fwd, 0.295 m bwd.
    if ex > 0.495 or ex < -0.295:
        return False, xi_td_x, xi_td_y

    # Lateral anti-crossover capture asymmetry:
    # If Left foot just landed, next swing is Right (y in [-0.38, -0.14]), so outward +Y overshoot cannot exceed ~0.12 m,
    # while inward -Y toward the upcoming Right foot is capturable up to 0.42 m.
    if foot_land == FOOT_LEFT:
        if ey > 0.13 or ey < -0.44:
            return False, xi_td_x, xi_td_y
    else:
        if ey < -0.13 or ey > 0.44:
            return False, xi_td_x, xi_td_y

    # Optional DS dwell dampens/shifts DCM toward dual-foot support midpoint when already inside Convex Hull
    if ds_duration > 0.10:
        mid_x = 0.5 * (x_stance + x_land)
        mid_y = 0.5 * (y_stance + y_land)
        # In DS, ZMP can be placed ahead of xi inside Conv(p_stance, p_land) to brake momentum
        span_x = 0.5 * abs(x_land - x_stance) + sole_half_len
        span_y = 0.5 * abs(y_land - y_stance) + sole_half_wid
        b_ds = math.exp(omega_0 * min(ds_duration, 0.25))
        bm_ds = b_ds - 1.0
        cop_ds_x = max(mid_x - span_x, min(mid_x + span_x, xi_td_x + (xi_td_x - mid_x) / max(bm_ds, 1.0)))
        cop_ds_y = max(mid_y - span_y, min(mid_y + span_y, xi_td_y + (xi_td_y - mid_y) / max(bm_ds, 1.0)))
        xi_end_x = cop_ds_x + b_ds * (xi_td_x - cop_ds_x)
        xi_end_y = cop_ds_y + b_ds * (xi_td_y - cop_ds_y)
        # Only use DS braking if it brought DCM closer to midpoint
        if math.hypot(xi_end_x - mid_x, xi_end_y - mid_y) < math.hypot(xi_td_x - mid_x, xi_td_y - mid_y):
            return True, xi_end_x, xi_end_y

    return True, xi_td_x, xi_td_y


def _scalar_chord_signed_distance(
    obs: DynamicObstacleTube,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    ta: float,
    tb: float,
    clearance: float,
) -> float:
    """Allocation-free scalar chord signed distance for inner A* loop."""
    dt_a = max(0.0, ta - obs.t0)
    dt_b = max(0.0, max(ta, tb) - obs.t0)
    ox = float(obs.pos_xy[0])
    oy = float(obs.pos_xy[1])
    vx = float(obs.vel_xy[0])
    vy = float(obs.vel_xy[1])

    cax = ox + vx * dt_a
    cay = oy + vy * dt_a
    cbx = ox + vx * dt_b
    cby = oy + vy * dt_b
    ra = obs.radius + obs.sigma_v * dt_a + clearance
    rb = obs.radius + obs.sigma_v * dt_b + clearance

    r0x = ax - cax
    r0y = ay - cay
    drx = (bx - ax) - (cbx - cax)
    dry = (by - ay) - (cby - cay)
    dr_sq = drx * drx + dry * dry

    d0 = math.hypot(r0x, r0y) - ra
    d1 = math.hypot(r0x + drx, r0y + dry) - rb
    dm = math.hypot(r0x + 0.5 * drx, r0y + 0.5 * dry) - 0.5 * (ra + rb)
    best = min(d0, d1, dm)

    if dr_sq > 1e-12:
        sc = -(r0x * drx + r0y * dry) / dr_sq
        if 0.0 < sc < 1.0:
            dc = math.hypot(r0x + sc * drx, r0y + sc * dry) - (ra + sc * (rb - ra))
            best = min(best, dc)
    return best


def check_dual_envelope_collision(
    x_stance: float,
    y_stance: float,
    x_swing_start: float,
    y_swing_start: float,
    x_land: float,
    y_land: float,
    t_start: float,
    step_duration: float,
    ds_duration: float,
    obstacles: list[DynamicObstacleTube],
    *,
    foot_radius: float = G1_FOOT_COLLISION_RADIUS,
    body_radius: float = G1_UPPER_BODY_RADIUS,
) -> tuple[bool, float]:
    """Check both ground-foot/swing-chord and 0.32 m upper-body cylinder against moving tubes.

    Returns ``(collision_free, min_clearance_m)``.
    """
    if not obstacles:
        return True, 10.0

    t_td = t_start + step_duration
    t_end = t_td + ds_duration
    t_hold = t_end + 0.32

    body_start_x = 0.5 * (x_stance + x_swing_start)
    body_start_y = 0.5 * (y_stance + y_swing_start)
    body_end_x = 0.5 * (x_stance + x_land)
    body_end_y = 0.5 * (y_stance + y_land)

    min_clear = 10.0
    t_mid = 0.5 * (t_start + t_hold)
    for obs in obstacles:
        dt_mid = max(0.0, t_mid - obs.t0)
        cmx = float(obs.pos_xy[0]) + float(obs.vel_xy[0]) * dt_mid
        cmy = float(obs.pos_xy[1]) + float(obs.vel_xy[1]) * dt_mid
        dt_hold = max(0.0, t_hold - obs.t0)
        r_max = obs.radius + obs.sigma_v * dt_hold + body_radius + 0.85
        if abs(x_land - cmx) > r_max and abs(x_stance - cmx) > r_max:
            continue
        if abs(y_land - cmy) > r_max and abs(y_stance - cmy) > r_max:
            continue

        # Envelope 1a: Swing-foot chord [t_start, t_td]
        d_chord = _scalar_chord_signed_distance(
            obs, x_swing_start, y_swing_start, x_land, y_land, t_start, t_td, foot_radius
        )
        if d_chord <= 0.0:
            return False, d_chord

        # Envelope 1b: Landed stance foot [t_td, t_hold]
        d_foot_td = _scalar_chord_signed_distance(obs, x_land, y_land, x_land, y_land, t_td, t_hold, foot_radius)
        if d_foot_td <= 0.0:
            return False, d_foot_td

        d_min_obs = min(d_chord, d_foot_td)

        # Envelope 2: 0.32 m Upper-body cylinder along pelvis midpoint [t_start, t_end]
        if obs.height > 0.20:
            d_body = _scalar_chord_signed_distance(
                obs, body_start_x, body_start_y, body_end_x, body_end_y, t_start, t_end, body_radius
            )
            if d_body <= 0.0:
                return False, d_body
            d_min_obs = min(d_min_obs, d_body)

        min_clear = min(min_clear, d_min_obs)

    return True, min_clear


def _build_default_primitives() -> tuple[StepPrimitive, ...]:
    """Construct compact, expressive spatiotemporal G1 step primitive library."""
    prims: list[StepPrimitive] = []

    # 1. Cruise & turning primitives (T_k = 0.42 s, T_DS = 0.05 s)
    for dx in (-0.14, 0.0, 0.14, 0.26, 0.36):
        for dy in (0.17, 0.24, 0.33):
            for dpsi in (-0.32, -0.16, 0.0, 0.16, 0.32):
                if abs(dx) > 0.30 and abs(dpsi) > 0.20:
                    continue
                if abs(dx) > 0.30 and dy > 0.28:
                    continue
                effort = (
                    0.35
                    + 0.45 * abs(dy - G1_NOMINAL_STANCE_WIDTH)
                    + 0.25 * abs(dpsi)
                    + (0.18 if dx < -0.01 else 0.0)
                )
                prims.append(StepPrimitive(dx, dy, dpsi, 0.42, 0.05, effort))

    # 2. Fast capture / dash primitives (T_k = 0.32 s, T_DS = 0.05 s)
    for dx in (0.0, 0.20, 0.32, 0.40):
        for dy in (0.17, 0.24, 0.34):
            for dpsi in (-0.18, 0.0, 0.18):
                if dx > 0.34 and abs(dpsi) > 0.05:
                    continue
                effort = 0.42 + 0.45 * abs(dy - G1_NOMINAL_STANCE_WIDTH) + 0.25 * abs(dpsi)
                prims.append(StepPrimitive(dx, dy, dpsi, 0.32, 0.05, effort))

    # 3. Cautious slow / wait-and-yield primitives (T_k = 0.52 s, T_DS in {0.05, 0.40} s)
    for ds in (0.05, 0.40):
        for dx in (-0.08, 0.0, 0.12, 0.22):
            for dy in (0.20, 0.24, 0.30):
                for dpsi in (-0.20, 0.0, 0.20):
                    if ds > 0.20 and abs(dx) > 0.14:
                        continue
                    effort = (
                        0.40
                        + 0.30 * ds
                        + 0.45 * abs(dy - G1_NOMINAL_STANCE_WIDTH)
                        + 0.25 * abs(dpsi)
                    )
                    prims.append(StepPrimitive(dx, dy, dpsi, 0.52, ds, effort))

    # 4. Crisp in-place yield with nominal swing (T_k = 0.42 s, T_DS = 0.40 s)
    prims.append(StepPrimitive(0.0, 0.24, 0.0, 0.42, 0.40, 0.48))
    return tuple(prims)


DEFAULT_PRIMITIVES: tuple[StepPrimitive, ...] = _build_default_primitives()


class SpatiotemporalFootstepAStar:
    """10-20 Hz Anytime Spatiotemporal A* discrete footstep planner on CPU."""

    def __init__(
        self,
        primitives: tuple[StepPrimitive, ...] = DEFAULT_PRIMITIVES,
        *,
        horizon_steps: int = 5,
        min_expansions: int = 64,
        max_expansions: int = 220,
        time_budget_ms: float = 2.5,
        heuristic_weight: float = 1.25,
        omega_0: float = G1_OMEGA_0,
    ) -> None:
        self.primitives = primitives
        self.horizon_steps = int(max(2, horizon_steps))
        self.max_expansions = int(max(20, max_expansions))
        self.min_expansions = int(max(1, min(min_expansions, self.max_expansions)))
        self.time_budget_ms = float(max(0.2, time_budget_ms))
        self.heuristic_weight = float(max(1.0, heuristic_weight))
        self.omega_0 = float(omega_0)

    def _heuristic(
        self,
        x: float,
        y: float,
        psi: float,
        foot: int,
        other_x: float,
        other_y: float,
        other_psi: float,
        goal_L: tuple[float, float, float],
        goal_R: tuple[float, float, float],
    ) -> float:
        if foot == FOOT_LEFT:
            d1 = math.hypot(x - goal_L[0], y - goal_L[1])
            a1 = abs(math.atan2(math.sin(psi - goal_L[2]), math.cos(psi - goal_L[2])))
            d2 = math.hypot(other_x - goal_R[0], other_y - goal_R[1])
            a2 = abs(math.atan2(math.sin(other_psi - goal_R[2]), math.cos(other_psi - goal_R[2])))
        else:
            d1 = math.hypot(x - goal_R[0], y - goal_R[1])
            a1 = abs(math.atan2(math.sin(psi - goal_R[2]), math.cos(psi - goal_R[2])))
            d2 = math.hypot(other_x - goal_L[0], other_y - goal_L[1])
            a2 = abs(math.atan2(math.sin(other_psi - goal_L[2]), math.cos(other_psi - goal_L[2])))
        mid_x = 0.5 * (x + other_x)
        mid_y = 0.5 * (y + other_y)
        g_mid_x = 0.5 * (goal_L[0] + goal_R[0])
        g_mid_y = 0.5 * (goal_L[1] + goal_R[1])
        d_mid = math.hypot(mid_x - g_mid_x, mid_y - g_mid_y)
        return 1.8 * d_mid + 0.7 * (d1 + d2) + 0.45 * (a1 + a2)

    @staticmethod
    def _is_goal_reached(
        node: _SearchNode,
        goal_L: tuple[float, float, float],
        goal_R: tuple[float, float, float],
        pos_tol: float = 0.035,
        yaw_tol: float = 0.06,
    ) -> bool:
        if node.foot == FOOT_LEFT:
            lx, ly, lpsi = node.x, node.y, node.psi
            rx, ry, rpsi = node.other_x, node.other_y, node.other_psi
        else:
            rx, ry, rpsi = node.x, node.y, node.psi
            lx, ly, lpsi = node.other_x, node.other_y, node.other_psi

        if math.hypot(lx - goal_L[0], ly - goal_L[1]) > pos_tol:
            return False
        if math.hypot(rx - goal_R[0], ry - goal_R[1]) > pos_tol:
            return False
        if abs(math.atan2(math.sin(lpsi - goal_L[2]), math.cos(lpsi - goal_L[2]))) > yaw_tol:
            return False
        return abs(math.atan2(math.sin(rpsi - goal_R[2]), math.cos(rpsi - goal_R[2]))) <= yaw_tol

    def search(
        self,
        stance_foot: int | str,
        p_stance: np.ndarray,
        psi_stance: float,
        p_swing_start: np.ndarray,
        psi_swing_start: float,
        xi_0: np.ndarray,
        goal_left_pos: np.ndarray,
        goal_left_yaw: float,
        goal_right_pos: np.ndarray,
        goal_right_yaw: float,
        *,
        obstacles: list[DynamicObstacleTube] | None = None,
        t_start: float = 0.0,
        phi: float = 0.0,
        locked_step1: FootstepTarget | None = None,
        v_swing_max: float = 1.80,
        p_swing_cur: np.ndarray | None = None,
        min_steps: int = 4,
    ) -> AStarSearchResult:
        """Run Anytime Spatiotemporal A* and return a collision-free, DCM-capturable step sequence."""
        t_wall_0 = time.perf_counter()
        deadline = t_wall_0 + 1e-3 * self.time_budget_ms

        f_stance = parse_foot(stance_foot)
        ps = np.asarray(p_stance, dtype=np.float64)
        psw = np.asarray(p_swing_start, dtype=np.float64)
        ground_z = float(ps[2]) if ps.size >= 3 else 0.0
        psi_s = float(wrap_to_pi_np(psi_stance))
        psi_sw = float(wrap_to_pi_np(psi_swing_start))
        xi = np.asarray(xi_0, dtype=np.float64)[:2]

        gL = (float(goal_left_pos[0]), float(goal_left_pos[1]), float(wrap_to_pi_np(goal_left_yaw)))
        gR = (float(goal_right_pos[0]), float(goal_right_pos[1]), float(wrap_to_pi_np(goal_right_yaw)))
        obs_list = obstacles or []

        h0 = self._heuristic(float(ps[0]), float(ps[1]), psi_s, f_stance, float(psw[0]), float(psw[1]), psi_sw, gL, gR)
        root = _SearchNode(
            f_cost=self.heuristic_weight * h0,
            g_cost=0.0,
            h_cost=h0,
            depth=0,
            foot=f_stance,
            x=float(ps[0]),
            y=float(ps[1]),
            psi=psi_s,
            other_x=float(psw[0]),
            other_y=float(psw[1]),
            other_psi=psi_sw,
            t=float(t_start),
            xi_x=float(xi[0]),
            xi_y=float(xi[1]),
            step_duration=0.0,
            ds_duration=0.0,
            is_goal_pair=False,
            parent=None,
        )

        open_heap: list[tuple[float, int, _SearchNode]] = []
        tie_counter = 0
        heapq.heappush(open_heap, (root.f_cost, tie_counter, root))

        # Spatiotemporal visited dominance table: (foot, ix, iy, ipsi, it, depth) -> best_g
        visited: dict[tuple[int, int, int, int, int, int], float] = {}

        best_goal_node: _SearchNode | None = None
        best_anytime_node: _SearchNode = root
        best_anytime_score: float = h0 + 10.0  # prefer deeper progress when h decreases
        expansions = 0

        phi_c = float(np.clip(phi, 0.0, 1.0))
        p_sw_xy = np.asarray(p_swing_cur, dtype=np.float64)[:2] if p_swing_cur is not None else psw[:2]

        while open_heap and expansions < self.max_expansions:
            if (
                expansions >= self.min_expansions
                and (expansions & 3) == 0
                and time.perf_counter() >= deadline
            ):
                break

            _, _, cur = heapq.heappop(open_heap)
            if cur.is_goal_pair and cur.depth >= 2:
                best_goal_node = cur
                break

            if cur.depth >= self.horizon_steps:
                score = cur.h_cost + 0.08 * cur.g_cost
                if best_anytime_node.depth < min_steps or score < best_anytime_score:
                    best_anytime_node = cur
                    best_anytime_score = score
                continue

            expansions += 1
            swing_foot = 1 - cur.foot
            lat_sign = 1.0 if swing_foot == FOOT_LEFT else -1.0
            c_cur = math.cos(cur.psi)
            s_cur = math.sin(cur.psi)

            # Build candidate transitions at this depth
            candidates: list[tuple[float, float, float, float, float, float, bool]] = []

            if cur.depth == 0 and locked_step1 is not None and phi_c > 0.65:
                # Step 1 is strictly frozen at locked_step1!
                rem_t = max(0.02, (1.0 - phi_c) * locked_step1.step_duration)
                candidates.append(
                    (
                        float(locked_step1.pos[0]),
                        float(locked_step1.pos[1]),
                        float(locked_step1.yaw),
                        rem_t,
                        locked_step1.ds_duration,
                        0.1,
                        False,
                    )
                )
            else:
                # 1. Exact goal-snap candidate if swing_foot's terminal target is kinematically reachable
                gx, gy, gpsi = gL if swing_foot == FOOT_LEFT else gR
                if check_step_kinematics(cur.x, cur.y, cur.psi, cur.foot, gx, gy, gpsi, swing_foot):
                    for tk in STEP_DURATIONS:
                        eff_tk = max(0.05, (1.0 - phi_c) * tk) if (cur.depth == 0 and phi_c > 0.0) else tk
                        candidates.append((gx, gy, gpsi, eff_tk, 0.05, 0.15, True))

                # 2. Standard spatiotemporal discrete primitives
                for p in self.primitives:
                    dy = lat_sign * p.dy_outward
                    nx = cur.x + c_cur * p.dx - s_cur * dy
                    ny = cur.y + s_cur * p.dx + c_cur * dy
                    npsi = math.atan2(math.sin(cur.psi + p.dpsi), math.cos(cur.psi + p.dpsi))
                    eff_tk = (
                        max(0.05, (1.0 - phi_c) * p.step_duration)
                        if (cur.depth == 0 and phi_c > 0.0)
                        else p.step_duration
                    )
                    candidates.append((nx, ny, npsi, eff_tk, p.ds_duration, p.effort_cost, False))

            for nx, ny, npsi, eff_tk, ds_dur, effort, is_snap in candidates:
                # Mid-swing shrinking reachability filter at depth 0 for 0 < phi <= 0.65
                if cur.depth == 0 and 0.0 < phi_c <= 0.65:
                    r_reach = v_swing_max * eff_tk
                    if math.hypot(nx - float(p_sw_xy[0]), ny - float(p_sw_xy[1])) > r_reach + 1e-6:
                        continue

                if not (cur.depth == 0 and locked_step1 is not None and phi_c > 0.65) and not check_step_kinematics(
                    cur.x, cur.y, cur.psi, cur.foot, nx, ny, npsi, swing_foot
                ):
                    continue

                # 1-2 step DCM capturability pruning
                cap_ok, n_xi_x, n_xi_y = propagate_and_check_dcm_capture(
                    cur.x,
                    cur.y,
                    cur.psi,
                    cur.xi_x,
                    cur.xi_y,
                    nx,
                    ny,
                    npsi,
                    swing_foot,
                    eff_tk,
                    ds_dur,
                    omega_0=self.omega_0,
                )
                if not cap_ok and not (cur.depth == 0 and locked_step1 is not None and phi_c > 0.65):
                    continue

                # Dual-envelope moving-obstacle collision pruning
                col_free, min_clear = check_dual_envelope_collision(
                    cur.x,
                    cur.y,
                    cur.other_x,
                    cur.other_y,
                    nx,
                    ny,
                    cur.t,
                    eff_tk,
                    ds_dur,
                    obs_list,
                )
                if not col_free and not (cur.depth == 0 and locked_step1 is not None and phi_c > 0.65):
                    continue

                nt = cur.t + eff_tk + ds_dur
                key = (
                    swing_foot,
                    round(nx / 0.06),
                    round(ny / 0.06),
                    round(npsi / 0.16),
                    round(nt / 0.18),
                    cur.depth + 1,
                )

                prox_cost = 0.0
                if min_clear < 0.25:
                    prox_cost = 2.8 * (0.25 - max(0.0, min_clear)) ** 2
                dcm_cost = 0.35 * math.hypot(n_xi_x - nx, n_xi_y - ny)
                ng = cur.g_cost + effort + prox_cost + dcm_cost

                if not is_snap:
                    prev_best = visited.get(key)
                    if prev_best is not None and prev_best <= ng + 1e-4:
                        continue
                    visited[key] = ng

                nh = self._heuristic(nx, ny, npsi, swing_foot, cur.x, cur.y, cur.psi, gL, gR)
                child = _SearchNode(
                    f_cost=ng + self.heuristic_weight * nh,
                    g_cost=ng,
                    h_cost=nh,
                    depth=cur.depth + 1,
                    foot=swing_foot,
                    x=nx,
                    y=ny,
                    psi=npsi,
                    other_x=cur.x,
                    other_y=cur.y,
                    other_psi=cur.psi,
                    t=nt,
                    xi_x=n_xi_x,
                    xi_y=n_xi_y,
                    step_duration=eff_tk if not (cur.depth == 0 and phi_c > 0.0) else (
                        locked_step1.step_duration if (locked_step1 is not None and phi_c > 0.65) else eff_tk / max(1.0 - phi_c, 0.2)
                    ),
                    ds_duration=ds_dur,
                    is_goal_pair=False,
                    parent=cur,
                )
                child.is_goal_pair = self._is_goal_reached(child, gL, gR)
                if child.is_goal_pair:
                    child.ds_duration = 0.40

                tie_counter += 1
                heapq.heappush(open_heap, (child.f_cost, tie_counter, child))

                # Update anytime fallback tracker (prefer depth >= min(min_steps, horizon) or goal reach)
                cand_score = nh + 0.08 * ng - 0.15 * min(child.depth, min_steps)
                if child.is_goal_pair or cand_score < best_anytime_score:
                    best_anytime_score = cand_score
                    best_anytime_node = child

        chosen = best_goal_node if best_goal_node is not None else best_anytime_node
        reached = best_goal_node is not None or chosen.is_goal_pair

        # Reconstruct forward step chain
        chain: list[_SearchNode] = []
        ptr: _SearchNode | None = chosen
        while ptr is not None and ptr.parent is not None:
            chain.append(ptr)
            ptr = ptr.parent
        chain.reverse()

        steps: list[FootstepTarget] = []
        xi_pts = [[float(xi[0]), float(xi[1])]]
        t_prev = float(t_start)
        for idx, n in enumerate(chain):
            is_last_goal = reached and (idx == len(chain) - 1)
            t_k = float(np.clip(n.step_duration, 0.30, 0.55))
            steps.append(
                FootstepTarget(
                    foot=n.foot,
                    pos=np.array([n.x, n.y, ground_z], dtype=np.float64),
                    yaw=n.psi,
                    step_duration=t_k,
                    ds_duration=n.ds_duration,
                    is_stop=is_last_goal,
                    t_start=t_prev,
                    t_end=n.t,
                )
            )
            xi_pts.append([n.xi_x, n.xi_y])
            t_prev = n.t

        # Pad to min_steps (e.g. 4 steps for 4-Step DCM-DCBF QP) by alternating in-place / terminal pair holds
        if steps:
            while len(steps) < min_steps:
                prev_last = steps[-1]
                prev_prev = (
                    steps[-2]
                    if len(steps) >= 2
                    else FootstepTarget(
                        foot=f_stance,
                        pos=np.array([ps[0], ps[1], ground_z], dtype=np.float64),
                        yaw=psi_s,
                    )
                )
                next_foot = 1 - prev_last.foot
                if reached:
                    tx, ty, tpsi = gL if next_foot == FOOT_LEFT else gR
                else:
                    # Place next_foot cleanly beside prev_last at nominal hip width
                    lat = G1_NOMINAL_STANCE_WIDTH if next_foot == FOOT_LEFT else -G1_NOMINAL_STANCE_WIDTH
                    tx = prev_last.pos[0] - math.sin(prev_last.yaw) * lat
                    ty = prev_last.pos[1] + math.cos(prev_last.yaw) * lat
                    tpsi = prev_last.yaw
                    # Ensure valid wrt prev_last; fallback to prev_prev if needed
                    if not check_step_kinematics(
                        prev_last.pos[0], prev_last.pos[1], prev_last.yaw, prev_last.foot, tx, ty, tpsi, next_foot
                    ):
                        tx, ty, tpsi = prev_prev.pos[0], prev_prev.pos[1], prev_prev.yaw
                t_s = prev_last.t_end
                t_e = t_s + 0.42 + 0.05
                steps.append(
                    FootstepTarget(
                        foot=next_foot,
                        pos=np.array([tx, ty, ground_z], dtype=np.float64),
                        yaw=tpsi,
                        step_duration=0.42,
                        ds_duration=0.40 if len(steps) + 1 == min_steps and reached else 0.05,
                        is_stop=reached and (len(steps) + 1 >= min_steps),
                        t_start=t_s,
                        t_end=t_e,
                    )
                )
                xi_pts.append([0.5 * (prev_last.pos[0] + tx), 0.5 * (prev_last.pos[1] + ty)])

        elapsed_ms = (time.perf_counter() - t_wall_0) * 1e3
        return AStarSearchResult(
            steps=steps,
            xi_traj=np.asarray(xi_pts, dtype=np.float64),
            reached_goal=reached,
            expansions=expansions,
            solve_time_ms=elapsed_ms,
        )
