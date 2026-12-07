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
    FOOT_RIGHT,
    G1_FOOT_COLLISION_RADIUS,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_OMEGA_0,
    G1_UPPER_BODY_RADIUS,
    G1_V_SWING_MAX,
    DynamicObstacleTube,
    FootstepTarget,
    parse_foot,
    wrap_to_pi_np,
)

STEP_DURATIONS: tuple[float, float, float] = (0.32, 0.42, 0.52)
DS_DURATIONS: tuple[float, float] = (0.05, 0.40)


@dataclass(frozen=True)
class StepPrimitive:
    """Relative step primitive in stance-foot heading frame (outward-signed lateral & yaw).

    Both ``dy_outward`` and ``dpsi`` are multiplied by ``lat_sign`` (``+1`` for Left swing,
    ``-1`` for Right swing) during expansion, so ``dpsi in [-0.22, +0.45]`` enforces the
    asymmetric G1 inward (``-0.22 rad``) vs outward (``+0.45 rad``) hip-yaw limits symmetrically
    for both legs.
    """

    dx: float
    dy_outward: float  # +dy_outward for Left swing, -dy_outward for Right swing (in [0.15, 0.36] m)
    dpsi: float        # outward-signed yaw [rad] in [-0.22, +0.45] (applied as lat_sign * dpsi)
    step_duration: float  # T_k in {0.32, 0.42, 0.52}
    ds_duration: float  # T_DS in {0.05, 0.40}
    effort_cost: float


@dataclass(slots=True)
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
    min_anti_crossover_y: float = G1_MIN_LATERAL_Y,
    max_dx_fwd: float = G1_MAX_DX_FWD,
    max_dx_bwd: float = G1_MAX_DX_BWD,
    max_dy_outward: float = G1_MAX_LATERAL_Y,
    max_dpsi_inward: float = G1_MAX_DPSI_INWARD,
    max_dpsi_outward: float = G1_MAX_DPSI_OUTWARD,
    max_dpsi: float | None = None,
) -> bool:
    """Verify training-aligned G1 kinematic reachability, asymmetric yaw, and anti-crossover."""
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

    lat_sign = 1.0 if foot_land == FOOT_LEFT else -1.0
    inward_lim = max_dpsi_inward if max_dpsi is None else min(max_dpsi_inward, max_dpsi)
    outward_lim = max_dpsi_outward if max_dpsi is None else min(max_dpsi_outward, max_dpsi)
    signed_dpsi = lat_sign * dpsi
    if signed_dpsi < -inward_lim - 1e-6 or signed_dpsi > outward_lim + 1e-6:
        return False

    dy_out = lat_sign * dy
    if dy_out < min_anti_crossover_y - 1e-6 or dy_out > max_dy_outward + 1e-6:
        return False

    # Also verify reverse relative y in landing heading frame (prevents toe/heel crossover on turns)
    c_l = math.cos(psi_land)
    s_l = math.sin(psi_land)
    dy_stance_in_land = -s_l * (-rx) + c_l * (-ry)
    rev_min = min(G1_MIN_ANTI_CROSSOVER_Y, min_anti_crossover_y)
    if foot_land == FOOT_LEFT:
        if dy_stance_in_land >= -rev_min:
            return False
    else:
        if dy_stance_in_land <= rev_min:
            return False

    dx_lim = max_dx_fwd if dx >= 0.0 else max_dx_bwd
    ell = (dx / dx_lim) ** 2 + ((abs(dy) - G1_NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (dpsi / 0.52) ** 2
    return ell <= 1.35


def _dual_sole_hull_ccw_scalar(
    x_s: float,
    y_s: float,
    c_s: float,
    s_s: float,
    x_l: float,
    y_l: float,
    c_l: float,
    s_l: float,
    half_len: float,
    half_wid: float,
) -> list[tuple[float, float]]:
    """Fast scalar 2D Andrew monotone-chain CCW convex hull of the two oriented G1 soles."""
    pts: list[tuple[float, float]] = []
    for cx, cy, co, si in ((x_s, y_s, c_s, s_s), (x_l, y_l, c_l, s_l)):
        lx = co * half_len
        ly = si * half_len
        wx = -si * half_wid
        wy = co * half_wid
        pts.append((cx - lx - wx, cy - ly - wy))
        pts.append((cx - lx + wx, cy - ly + wy))
        pts.append((cx + lx + wx, cy + ly + wy))
        pts.append((cx + lx - wx, cy + ly - wy))
    pts.sort()
    lower: list[tuple[float, float]] = []
    for px, py in pts:
        while len(lower) >= 2:
            ox, oy = lower[-2]
            ax, ay = lower[-1]
            if (ax - ox) * (py - oy) - (ay - oy) * (px - ox) <= 1e-12:
                lower.pop()
            else:
                break
        lower.append((px, py))
    upper: list[tuple[float, float]] = []
    for px, py in reversed(pts):
        while len(upper) >= 2:
            ox, oy = upper[-2]
            ax, ay = upper[-1]
            if (ax - ox) * (py - oy) - (ay - oy) * (px - ox) <= 1e-12:
                upper.pop()
            else:
                break
        upper.append((px, py))
    return lower[:-1] + upper[:-1]


def _oriented_ds_dwell_dcm(
    x_stance: float,
    y_stance: float,
    c_s: float,
    s_s: float,
    x_land: float,
    y_land: float,
    c_l: float,
    s_l: float,
    foot_land: int,
    xi_td_x: float,
    xi_td_y: float,
    ds_duration: float,
    omega_0: float,
    sole_half_len: float,
    sole_half_wid: float,
) -> tuple[bool, float, float]:
    """Propagate DCM over DS dwell using the exact oriented dual-sole support polygon.

    * If ``xi_td`` lies inside ``Conv(Sole_stance, Sole_land)``, places the CoP along the ray
      from ``mid`` through ``xi_td`` inside the polygon to brake/center the DCM toward ``mid``.
    * If ``xi_td`` lies OUTSIDE ``Conv(Sole_stance, Sole_land)``, the DCM CANNOT freeze: it
      diverges away from the closest polygon boundary point ``r_cop = proj_hull(xi_td)`` over
      ``ds_duration`` and is rejected if ``xi_end`` escapes the 1-2 step capture region.
    """
    hull = _dual_sole_hull_ccw_scalar(
        x_stance, y_stance, c_s, s_s, x_land, y_land, c_l, s_l, sole_half_len, sole_half_wid
    )
    m = len(hull)
    if m < 3:
        return False, xi_td_x, xi_td_y

    inside = True
    for i in range(m):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % m]
        # Inward cross product for CCW hull: (x2 - x1)*(y - y1) - (y2 - y1)*(x - x1) >= 0
        if (x2 - x1) * (xi_td_y - y1) - (y2 - y1) * (xi_td_x - x1) < -1e-12:
            inside = False
            break

    b_ds = math.exp(omega_0 * ds_duration)
    if inside:
        mid_x = 0.5 * (x_stance + x_land)
        mid_y = 0.5 * (y_stance + y_land)
        bm_ds = max(b_ds - 1.0, 1e-6)
        dir_x = (xi_td_x - mid_x) / bm_ds
        dir_y = (xi_td_y - mid_y) / bm_ds
        t_max = 1.0
        for i in range(m):
            x1, y1 = hull[i]
            x2, y2 = hull[(i + 1) % m]
            nx = -(y2 - y1)
            ny = x2 - x1
            s0 = nx * (xi_td_x - x1) + ny * (xi_td_y - y1)
            nd = nx * dir_x + ny * dir_y
            if nd < -1e-12:
                cand = 0.0 if s0 <= 0.0 else s0 / (-nd)
                if cand < t_max:
                    t_max = cand
        cop_x = xi_td_x + t_max * dir_x
        cop_y = xi_td_y + t_max * dir_y
        xi_end_x = cop_x + b_ds * (xi_td_x - cop_x)
        xi_end_y = cop_y + b_ds * (xi_td_y - cop_y)
        return True, xi_end_x, xi_end_y

    # Outside support polygon: closest feasible CoP minimizes divergence, yet DCM strictly diverges!
    best_d2 = float("inf")
    cop_x = xi_td_x
    cop_y = xi_td_y
    for i in range(m):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % m]
        ex = x2 - x1
        ey = y2 - y1
        e2 = ex * ex + ey * ey
        if e2 <= 1e-18:
            qx, qy = x1, y1
        else:
            u = ((xi_td_x - x1) * ex + (xi_td_y - y1) * ey) / e2
            if u < 0.0:
                u = 0.0
            elif u > 1.0:
                u = 1.0
            qx = x1 + u * ex
            qy = y1 + u * ey
        dx_q = xi_td_x - qx
        dy_q = xi_td_y - qy
        d2 = dx_q * dx_q + dy_q * dy_q
        if d2 < best_d2:
            best_d2 = d2
            cop_x, cop_y = qx, qy

    xi_end_x = cop_x + b_ds * (xi_td_x - cop_x)
    xi_end_y = cop_y + b_ds * (xi_td_y - cop_y)

    # Re-check 1-2 step capturability from landing foot AFTER true DS divergence
    ex_e = c_l * (xi_end_x - x_land) + s_l * (xi_end_y - y_land)
    ey_e = -s_l * (xi_end_x - x_land) + c_l * (xi_end_y - y_land)
    if ex_e > G1_MAX_DX_FWD + sole_half_len or ex_e < -(G1_MAX_DX_BWD + sole_half_len):
        return False, xi_end_x, xi_end_y
    if foot_land == FOOT_LEFT:
        if ey_e > 0.125 or ey_e < -0.41:
            return False, xi_end_x, xi_end_y
    else:
        if ey_e < -0.125 or ey_e > 0.41:
            return False, xi_end_x, xi_end_y
    return True, xi_end_x, xi_end_y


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
    """Propagate 3D-LIPM DCM over stance on ``p_stance`` + oriented DS dwell and check capturability."""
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

    # 1-2 step capturability region aligned with training bounds (dx in [-0.22, +0.38], |dy| in [0.15, 0.36])
    if ex > G1_MAX_DX_FWD + sole_half_len or ex < -(G1_MAX_DX_BWD + sole_half_len):
        return False, xi_td_x, xi_td_y

    if foot_land == FOOT_LEFT:
        if ey > 0.125 or ey < -0.41:
            return False, xi_td_x, xi_td_y
    else:
        if ey < -0.125 or ey > 0.41:
            return False, xi_td_x, xi_td_y

    # Exact oriented dual-sole DS dwell DCM propagation (rejects uncapturable divergence!)
    if ds_duration > 0.10:
        return _oriented_ds_dwell_dcm(
            x_stance, y_stance, c_s, s_s,
            x_land, y_land, c_l, s_l,
            foot_land, xi_td_x, xi_td_y,
            ds_duration, omega_0, sole_half_len, sole_half_wid,
        )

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
    """Construct compact, zero-OOD training-aligned spatiotemporal G1 step primitive library.

    Every primitive satisfies:
      * ``-0.22 <= dx <= 0.38`` m
      * ``0.15 <= dy_outward <= 0.36`` m
      * ``-0.22 <= dpsi <= +0.45`` rad (outward-signed: inward ``-0.22``, outward ``+0.45``)
      * ``check_step_kinematics`` valid for BOTH Left and Right swing feet.
    """
    prims: list[StepPrimitive] = []

    def _maybe_add(dx: float, dy: float, dpsi: float, tk: float, ds: float, effort: float) -> None:
        if not (
            -G1_MAX_DX_BWD <= dx <= G1_MAX_DX_FWD
            and G1_MIN_LATERAL_Y <= dy <= G1_MAX_LATERAL_Y
            and -G1_MAX_DPSI_INWARD <= dpsi <= G1_MAX_DPSI_OUTWARD
        ):
            return
        if check_step_kinematics(0.0, 0.0, 0.0, FOOT_RIGHT, dx, dy, dpsi, FOOT_LEFT) and check_step_kinematics(
            0.0, 0.0, 0.0, FOOT_LEFT, dx, -dy, -dpsi, FOOT_RIGHT
        ):
            prims.append(StepPrimitive(dx, dy, dpsi, tk, ds, effort))

    # 1. Cruise & turning primitives (T_k = 0.42 s, T_DS = 0.05 s)
    for dx in (-0.14, 0.0, 0.14, 0.26, 0.36):
        for dy in (0.17, 0.24, 0.33):
            for dpsi in (-0.20, 0.0, 0.18, 0.34):
                if abs(dx) > 0.30 and abs(dpsi) > 0.16:
                    continue
                if abs(dx) > 0.30 and dy > 0.28:
                    continue
                if dx < -0.05 and abs(dpsi) > 0.20:
                    continue
                effort = (
                    0.35
                    + 0.45 * abs(dy - G1_NOMINAL_STANCE_WIDTH)
                    + 0.25 * abs(dpsi)
                    + (0.18 if dx < -0.01 else 0.0)
                )
                _maybe_add(dx, dy, dpsi, 0.42, 0.05, effort)

    # 2. Fast capture / dash primitives (T_k = 0.32 s, T_DS = 0.05 s; dx <= 0.35 <= 0.38 & <= 1.10*0.32)
    for dx in (0.0, 0.20, 0.32, 0.35):
        for dy in (0.18, 0.24, 0.34):
            for dpsi in (-0.18, 0.0, 0.18):
                if dx > 0.30 and abs(dpsi) > 0.05:
                    continue
                if dx > 0.30 and dy != 0.24:
                    continue
                effort = 0.42 + 0.45 * abs(dy - G1_NOMINAL_STANCE_WIDTH) + 0.25 * abs(dpsi)
                _maybe_add(dx, dy, dpsi, 0.32, 0.05, effort)

    # 3. Cautious slow / wait-and-yield primitives (T_k = 0.52 s, T_DS in {0.05, 0.40} s)
    for ds in (0.05, 0.40):
        for dx in (-0.08, 0.0, 0.14, 0.22):
            for dy in (0.20, 0.24, 0.30):
                for dpsi in (-0.18, 0.0, 0.20):
                    if ds > 0.20 and (abs(dx) > 0.14 or abs(dpsi) > 0.05):
                        continue
                    effort = (
                        0.40
                        + 0.30 * ds
                        + 0.45 * abs(dy - G1_NOMINAL_STANCE_WIDTH)
                        + 0.25 * abs(dpsi)
                    )
                    _maybe_add(dx, dy, dpsi, 0.52, ds, effort)

    # 4. Crisp in-place yield with nominal swing (T_k = 0.42 s, T_DS = 0.40 s)
    _maybe_add(0.0, 0.24, 0.0, 0.42, 0.40, 0.48)
    return tuple(prims)


def _vec_chord_signed_dist(
    ax: np.ndarray | float,
    ay: np.ndarray | float,
    bx: np.ndarray,
    by: np.ndarray,
    ta: float,
    tb: np.ndarray,
    ox: np.ndarray,
    oy: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    rad: np.ndarray,
    sv: np.ndarray,
    t0: np.ndarray,
    clearance: float,
) -> np.ndarray:
    """Vectorized chord signed distance over (K, 1) candidates vs (1, O) obstacles -> (K, O)."""
    dt_a = np.maximum(0.0, ta - t0)[None, :]  # (1, O)
    dt_b = np.maximum(0.0, np.maximum(ta, tb[:, None]) - t0[None, :])  # (K, O)
    cax = ox[None, :] + vx[None, :] * dt_a
    cay = oy[None, :] + vy[None, :] * dt_a
    cbx = ox[None, :] + vx[None, :] * dt_b
    cby = oy[None, :] + vy[None, :] * dt_b
    ra = rad[None, :] + sv[None, :] * dt_a + clearance
    rb = rad[None, :] + sv[None, :] * dt_b + clearance

    r0x = ax - cax
    r0y = ay - cay
    drx = (bx[:, None] - ax) - (cbx - cax)
    dry = (by[:, None] - ay) - (cby - cay)
    dr_sq = drx * drx + dry * dry

    d0 = np.hypot(r0x, r0y) - ra
    d1 = np.hypot(r0x + drx, r0y + dry) - rb
    dm = np.hypot(r0x + 0.5 * drx, r0y + 0.5 * dry) - 0.5 * (ra + rb)
    best = np.minimum(np.minimum(d0, d1), dm)

    has_dr = dr_sq > 1e-12
    if np.any(has_dr):
        safe_sq = np.where(has_dr, dr_sq, 1.0)
        sc = -(r0x * drx + r0y * dry) / safe_sq
        mid_m = has_dr & (sc > 0.0) & (sc < 1.0)
        if np.any(mid_m):
            sc_c = np.where(mid_m, sc, 0.0)
            dc = np.hypot(r0x + sc_c * drx, r0y + sc_c * dry) - (ra + sc_c * (rb - ra))
            best = np.where(mid_m, np.minimum(best, dc), best)
    return best


DEFAULT_PRIMITIVES: tuple[StepPrimitive, ...] = _build_default_primitives()


class SpatiotemporalFootstepAStar:
    """10-20 Hz Vectorized Anytime Spatiotemporal A* discrete footstep planner on CPU."""

    def __init__(
        self,
        primitives: tuple[StepPrimitive, ...] = DEFAULT_PRIMITIVES,
        *,
        horizon_steps: int = 5,
        min_expansions: int = 4,
        max_expansions: int = 220,
        time_budget_ms: float = 0.85,
        heuristic_weight: float = 1.25,
        omega_0: float = G1_OMEGA_0,
    ) -> None:
        self.primitives = primitives
        self.horizon_steps = int(max(2, horizon_steps))
        self.max_expansions = int(max(8, max_expansions))
        self.min_expansions = int(max(1, min(min_expansions, self.max_expansions)))
        self.time_budget_ms = float(max(0.2, time_budget_ms))
        self.heuristic_weight = float(max(1.0, heuristic_weight))
        self.omega_0 = float(omega_0)

        # Precompute vectorized primitive tables per swing foot (pre-filtered by check_step_kinematics)
        self._prim_tables: dict[int, dict[str, np.ndarray]] = {}
        for sw_foot in (FOOT_LEFT, FOOT_RIGHT):
            st_foot = 1 - sw_foot
            lat_sign = 1.0 if sw_foot == FOOT_LEFT else -1.0
            valid_p = [
                p
                for p in self.primitives
                if check_step_kinematics(
                    0.0, 0.0, 0.0, st_foot, p.dx, lat_sign * p.dy_outward, lat_sign * p.dpsi, sw_foot
                )
            ]
            dx_a = np.array([p.dx for p in valid_p], dtype=np.float64)
            dy_a = np.array([lat_sign * p.dy_outward for p in valid_p], dtype=np.float64)
            dpsi_a = np.array([lat_sign * p.dpsi for p in valid_p], dtype=np.float64)
            tk_a = np.array([p.step_duration for p in valid_p], dtype=np.float64)
            ds_a = np.array([p.ds_duration for p in valid_p], dtype=np.float64)
            eff_a = np.array([p.effort_cost for p in valid_p], dtype=np.float64)
            b_a = np.exp(self.omega_0 * tk_a)
            self._prim_tables[sw_foot] = {
                "dx": dx_a,
                "dy": dy_a,
                "dpsi": dpsi_a,
                "c_dpsi": np.cos(dpsi_a),
                "s_dpsi": np.sin(dpsi_a),
                "tk": tk_a,
                "ds": ds_a,
                "effort": eff_a,
                "b_sw": b_a,
                "bm1": np.maximum(b_a - 1.0, 1e-6),
                "has_ds": ds_a > 0.10,
            }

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
        v_swing_max: float = G1_V_SWING_MAX,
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
        psw_x, psw_y = float(p_sw_xy[0]), float(p_sw_xy[1])
        g_mid_x = 0.5 * (gL[0] + gR[0])
        g_mid_y = 0.5 * (gL[1] + gR[1])
        h_weight = self.heuristic_weight
        omega_0 = self.omega_0
        sole_hl = 0.075
        sole_hw = 0.035
        ex_max = G1_MAX_DX_FWD + sole_hl
        ex_min = -(G1_MAX_DX_BWD + sole_hl)
        foot_r = G1_FOOT_COLLISION_RADIUS
        body_r = G1_UPPER_BODY_RADIUS

        # Pack obstacles once into contiguous NumPy arrays for vectorized collision checking
        has_obs = len(obs_list) > 0
        if has_obs:
            obs_ox = np.array([float(o.pos_xy[0]) for o in obs_list], dtype=np.float64)
            obs_oy = np.array([float(o.pos_xy[1]) for o in obs_list], dtype=np.float64)
            obs_vx = np.array([float(o.vel_xy[0]) for o in obs_list], dtype=np.float64)
            obs_vy = np.array([float(o.vel_xy[1]) for o in obs_list], dtype=np.float64)
            obs_rad = np.array([float(o.radius) for o in obs_list], dtype=np.float64)
            obs_sv = np.array([float(o.sigma_v) for o in obs_list], dtype=np.float64)
            obs_t0 = np.array([float(o.t0) for o in obs_list], dtype=np.float64)
            tall_mask = np.array([o.height > 0.20 for o in obs_list], dtype=bool)
            has_tall_obs = bool(np.any(tall_mask))
            if has_tall_obs:
                t_ox, t_oy = obs_ox[tall_mask], obs_oy[tall_mask]
                t_vx, t_vy = obs_vx[tall_mask], obs_vy[tall_mask]
                t_rad, t_sv, t_t0 = obs_rad[tall_mask], obs_sv[tall_mask], obs_t0[tall_mask]

        def _push_child(
            cur_n: _SearchNode,
            sw_foot: int,
            nx: float,
            ny: float,
            npsi: float,
            eff_tk: float,
            orig_tk: float,
            ds_dur: float,
            n_xi_x: float,
            n_xi_y: float,
            effort: float,
            min_clear: float,
            is_snap: bool,
        ) -> None:
            nonlocal tie_counter, best_anytime_node, best_anytime_score
            nt = cur_n.t + eff_tk + ds_dur
            prox_cost = 2.8 * (0.25 - (min_clear if min_clear > 0.0 else 0.0)) ** 2 if min_clear < 0.25 else 0.0
            dcm_cost = 0.35 * math.hypot(n_xi_x - nx, n_xi_y - ny)
            ng = cur_n.g_cost + effort + prox_cost + dcm_cost
            if not is_snap:
                key = (
                    sw_foot,
                    round(nx * (1.0 / 0.06)),
                    round(ny * (1.0 / 0.06)),
                    round(npsi * (1.0 / 0.16)),
                    round(nt * (1.0 / 0.18)),
                    cur_n.depth + 1,
                )
                prev_best = visited.get(key)
                if prev_best is not None and prev_best <= ng + 1e-4:
                    return
                visited[key] = ng

            nh = self._heuristic(nx, ny, npsi, sw_foot, cur_n.x, cur_n.y, cur_n.psi, gL, gR)
            child = _SearchNode(
                f_cost=ng + h_weight * nh,
                g_cost=ng,
                h_cost=nh,
                depth=cur_n.depth + 1,
                foot=sw_foot,
                x=nx,
                y=ny,
                psi=npsi,
                other_x=cur_n.x,
                other_y=cur_n.y,
                other_psi=cur_n.psi,
                t=nt,
                xi_x=n_xi_x,
                xi_y=n_xi_y,
                step_duration=orig_tk,
                ds_duration=ds_dur,
                is_goal_pair=False,
                parent=cur_n,
            )
            child.is_goal_pair = self._is_goal_reached(child, gL, gR)
            if child.is_goal_pair:
                child.ds_duration = 0.40
            tie_counter += 1
            heapq.heappush(open_heap, (child.f_cost, tie_counter, child))
            cand_score = nh + 0.08 * ng - 0.15 * min(child.depth, min_steps)
            if child.is_goal_pair or cand_score < best_anytime_score:
                best_anytime_score = cand_score
                best_anytime_node = child

        while open_heap and expansions < self.max_expansions:
            if expansions >= self.min_expansions and time.perf_counter() >= deadline:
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
            c_cur = math.cos(cur.psi)
            s_cur = math.sin(cur.psi)

            if cur.depth == 0 and locked_step1 is not None and phi_c > 0.65:
                rem_t = max(0.02, (1.0 - phi_c) * locked_step1.step_duration)
                lx = float(locked_step1.pos[0])
                ly = float(locked_step1.pos[1])
                lpsi = float(locked_step1.yaw)
                _, n_xi_x, n_xi_y = propagate_and_check_dcm_capture(
                    cur.x, cur.y, cur.psi, cur.xi_x, cur.xi_y,
                    lx, ly, lpsi, swing_foot, rem_t, locked_step1.ds_duration, omega_0=omega_0,
                )
                _, min_clear = check_dual_envelope_collision(
                    cur.x, cur.y, cur.other_x, cur.other_y,
                    lx, ly, cur.t, rem_t, locked_step1.ds_duration, obs_list,
                )
                _push_child(
                    cur, swing_foot, lx, ly, lpsi, rem_t, locked_step1.step_duration,
                    locked_step1.ds_duration, n_xi_x, n_xi_y, 0.1, min_clear, False,
                )
                continue

            # 1. Exact goal-snap candidate if swing_foot's terminal target is kinematically reachable
            gx, gy, gpsi = gL if swing_foot == FOOT_LEFT else gR
            if check_step_kinematics(cur.x, cur.y, cur.psi, cur.foot, gx, gy, gpsi, swing_foot):
                for tk in STEP_DURATIONS:
                    eff_tk = max(0.05, (1.0 - phi_c) * tk) if (cur.depth == 0 and phi_c > 0.0) else tk
                    if cur.depth == 0 and 0.0 < phi_c <= 0.65:
                        if math.hypot(gx - psw_x, gy - psw_y) > v_swing_max * eff_tk + 1e-6:
                            continue
                    cap_ok, n_xi_x, n_xi_y = propagate_and_check_dcm_capture(
                        cur.x, cur.y, cur.psi, cur.xi_x, cur.xi_y,
                        gx, gy, gpsi, swing_foot, eff_tk, 0.05, omega_0=omega_0,
                    )
                    if not cap_ok:
                        continue
                    col_free, min_clear = check_dual_envelope_collision(
                        cur.x, cur.y, cur.other_x, cur.other_y,
                        gx, gy, cur.t, eff_tk, 0.05, obs_list,
                    )
                    if not col_free:
                        continue
                    _push_child(cur, swing_foot, gx, gy, gpsi, eff_tk, tk, 0.05, n_xi_x, n_xi_y, 0.15, min_clear, True)

            # 2. Vectorized NumPy expansion of pre-validated discrete spatiotemporal primitives
            tab = self._prim_tables[swing_foot]
            p_dx = tab["dx"]
            if p_dx.size == 0:
                continue
            p_dy = tab["dy"]
            p_dpsi = tab["dpsi"]
            p_tk = tab["tk"]
            p_ds = tab["ds"]
            p_eff = tab["effort"]

            nx_a = cur.x + c_cur * p_dx - s_cur * p_dy
            ny_a = cur.y + s_cur * p_dx + c_cur * p_dy
            c_dp = tab["c_dpsi"]
            s_dp = tab["s_dpsi"]
            c_l_a = c_cur * c_dp - s_cur * s_dp
            s_l_a = s_cur * c_dp + c_cur * s_dp

            if cur.depth == 0 and phi_c > 0.0:
                eff_tk_a = np.maximum(0.05, (1.0 - phi_c) * p_tk)
                b_sw_a = np.exp(omega_0 * eff_tk_a)
                bm1_a = np.maximum(b_sw_a - 1.0, 1e-6)
                if phi_c <= 0.65:
                    reach_ok = np.hypot(nx_a - psw_x, ny_a - psw_y) <= (v_swing_max * eff_tk_a + 1e-6)
                else:
                    reach_ok = np.ones(p_dx.size, dtype=bool)
            elif cur.depth == 0:
                eff_tk_a = p_tk
                b_sw_a = tab["b_sw"]
                bm1_a = tab["bm1"]
                # Enforce swing chord feasibility at step start so A* selects T_1=0.42/0.52 instead of
                # an unreachable T_1=0.32 dash under v_swing_max=1.10!
                reach_ok = np.hypot(nx_a - psw_x, ny_a - psw_y) <= (0.95 * v_swing_max * p_tk + 1e-6)
            else:
                eff_tk_a = p_tk
                b_sw_a = tab["b_sw"]
                bm1_a = tab["bm1"]
                reach_ok = None

            # Vectorized 3D-LIPM swing DCM propagation & capturability filter
            xi_nom_x = cur.x + b_sw_a * (cur.xi_x - cur.x)
            xi_nom_y = cur.y + b_sw_a * (cur.xi_y - cur.y)
            err_wx = (xi_nom_x - nx_a) / bm1_a
            err_wy = (xi_nom_y - ny_a) / bm1_a
            dr_lx = np.clip(c_cur * err_wx + s_cur * err_wy, -sole_hl, sole_hl)
            dr_ly = np.clip(-s_cur * err_wx + c_cur * err_wy, -sole_hw, sole_hw)
            xi_td_x = xi_nom_x - bm1_a * (c_cur * dr_lx - s_cur * dr_ly)
            xi_td_y = xi_nom_y - bm1_a * (s_cur * dr_lx + c_cur * dr_ly)

            dx_xi = xi_td_x - nx_a
            dy_xi = xi_td_y - ny_a
            ex_a = c_l_a * dx_xi + s_l_a * dy_xi
            ey_a = -s_l_a * dx_xi + c_l_a * dy_xi

            if swing_foot == FOOT_LEFT:
                mask = (ex_a <= ex_max) & (ex_a >= ex_min) & (ey_a <= 0.125) & (ey_a >= -0.41)
            else:
                mask = (ex_a <= ex_max) & (ex_a >= ex_min) & (ey_a >= -0.125) & (ey_a <= 0.41)
            if reach_ok is not None:
                mask &= reach_ok

            idxs = np.flatnonzero(mask)
            if idxs.size == 0:
                continue

            # Filter exact oriented DS polygon DCM check only on surviving candidates with ds_duration > 0.10
            has_ds_a = tab["has_ds"]
            xi_out_x = xi_td_x[idxs].copy()
            xi_out_y = xi_td_y[idxs].copy()
            ds_sub = has_ds_a[idxs]
            if np.any(ds_sub):
                keep_ds = np.ones(idxs.size, dtype=bool)
                for local_j in np.flatnonzero(ds_sub):
                    gi = int(idxs[local_j])
                    ok_ds, xex, xey = _oriented_ds_dwell_dcm(
                        cur.x, cur.y, c_cur, s_cur,
                        float(nx_a[gi]), float(ny_a[gi]), float(c_l_a[gi]), float(s_l_a[gi]),
                        swing_foot, float(xi_out_x[local_j]), float(xi_out_y[local_j]),
                        float(p_ds[gi]), omega_0, sole_hl, sole_hw,
                    )
                    if not ok_ds:
                        keep_ds[local_j] = False
                    else:
                        xi_out_x[local_j] = xex
                        xi_out_y[local_j] = xey
                if not np.all(keep_ds):
                    idxs = idxs[keep_ds]
                    if idxs.size == 0:
                        continue
                    xi_out_x = xi_out_x[keep_ds]
                    xi_out_y = xi_out_y[keep_ds]

            nx_s = nx_a[idxs]
            ny_s = ny_a[idxs]
            npsi_s = np.arctan2(s_l_a[idxs], c_l_a[idxs])
            etk_s = eff_tk_a[idxs]
            otk_s = p_tk[idxs]
            ds_s = p_ds[idxs]
            eff_s = p_eff[idxs]

            # Vectorized dual-envelope moving-obstacle collision pruning (with fast scalar AABB early-out)
            check_obs_here = False
            if has_obs:
                t_chk_a = cur.t
                t_chk_b = cur.t + 1.30
                for ob in obs_list:
                    dta = t_chk_a - ob.t0
                    if dta < 0.0:
                        dta = 0.0
                    dtb = t_chk_b - ob.t0
                    if dtb < 0.0:
                        dtb = 0.0
                    c_ax = float(ob.pos_xy[0]) + float(ob.vel_xy[0]) * dta
                    c_ay = float(ob.pos_xy[1]) + float(ob.vel_xy[1]) * dta
                    c_bx = float(ob.pos_xy[0]) + float(ob.vel_xy[0]) * dtb
                    c_by = float(ob.pos_xy[1]) + float(ob.vel_xy[1]) * dtb
                    margin_o = ob.radius + ob.sigma_v * dtb + body_r + 0.85
                    min_ox = (c_ax if c_ax < c_bx else c_bx) - margin_o
                    max_ox = (c_ax if c_ax > c_bx else c_bx) + margin_o
                    min_oy = (c_ay if c_ay < c_by else c_by) - margin_o
                    max_oy = (c_ay if c_ay > c_by else c_by) + margin_o
                    if (min_ox <= cur.x <= max_ox and min_oy <= cur.y <= max_oy) or (
                        min_ox <= cur.other_x <= max_ox and min_oy <= cur.other_y <= max_oy
                    ):
                        check_obs_here = True
                        break
            if check_obs_here:
                t_td_s = cur.t + etk_s
                t_end_s = t_td_s + ds_s
                t_hold_s = t_end_s + 0.32
                d_chord = _vec_chord_signed_dist(
                    cur.other_x, cur.other_y, nx_s, ny_s, cur.t, t_td_s,
                    obs_ox, obs_oy, obs_vx, obs_vy, obs_rad, obs_sv, obs_t0, foot_r,
                )
                min_c = np.min(d_chord, axis=1)
                alive = min_c > 0.0
                if not np.any(alive):
                    continue
                if not np.all(alive):
                    nx_s = nx_s[alive]; ny_s = ny_s[alive]; npsi_s = npsi_s[alive]
                    etk_s = etk_s[alive]; otk_s = otk_s[alive]; ds_s = ds_s[alive]; eff_s = eff_s[alive]
                    xi_out_x = xi_out_x[alive]; xi_out_y = xi_out_y[alive]
                    t_td_s = t_td_s[alive]; t_end_s = t_end_s[alive]; t_hold_s = t_hold_s[alive]
                    min_c = min_c[alive]

                # Envelope 1b: landed stance foot [t_td, t_hold] (stationary at nx_s, ny_s)
                dt_a_h = np.maximum(0.0, t_td_s[:, None] - obs_t0[None, :])
                dt_b_h = np.maximum(0.0, t_hold_s[:, None] - obs_t0[None, :])
                cax_h = obs_ox[None, :] + obs_vx[None, :] * dt_a_h
                cay_h = obs_oy[None, :] + obs_vy[None, :] * dt_a_h
                cbx_h = obs_ox[None, :] + obs_vx[None, :] * dt_b_h
                cby_h = obs_oy[None, :] + obs_vy[None, :] * dt_b_h
                ra_h = obs_rad[None, :] + obs_sv[None, :] * dt_a_h + foot_r
                rb_h = obs_rad[None, :] + obs_sv[None, :] * dt_b_h + foot_r
                r0x_h = nx_s[:, None] - cax_h
                r0y_h = ny_s[:, None] - cay_h
                drx_h = -(cbx_h - cax_h)
                dry_h = -(cby_h - cay_h)
                d_h = np.minimum(
                    np.minimum(np.hypot(r0x_h, r0y_h) - ra_h, np.hypot(r0x_h + drx_h, r0y_h + dry_h) - rb_h),
                    np.hypot(r0x_h + 0.5 * drx_h, r0y_h + 0.5 * dry_h) - 0.5 * (ra_h + rb_h),
                )
                dr2_h = drx_h * drx_h + dry_h * dry_h
                hm = dr2_h > 1e-12
                if np.any(hm):
                    sc_h = -(r0x_h * drx_h + r0y_h * dry_h) / np.where(hm, dr2_h, 1.0)
                    mm = hm & (sc_h > 0.0) & (sc_h < 1.0)
                    if np.any(mm):
                        scc = np.where(mm, sc_h, 0.0)
                        d_h = np.where(mm, np.minimum(d_h, np.hypot(r0x_h + scc * drx_h, r0y_h + scc * dry_h) - (ra_h + scc * (rb_h - ra_h))), d_h)
                min_c = np.minimum(min_c, np.min(d_h, axis=1))
                alive = min_c > 0.0
                if not np.any(alive):
                    continue
                if not np.all(alive):
                    nx_s = nx_s[alive]; ny_s = ny_s[alive]; npsi_s = npsi_s[alive]
                    etk_s = etk_s[alive]; otk_s = otk_s[alive]; ds_s = ds_s[alive]; eff_s = eff_s[alive]
                    xi_out_x = xi_out_x[alive]; xi_out_y = xi_out_y[alive]
                    t_end_s = t_end_s[alive]; min_c = min_c[alive]

                if has_tall_obs:
                    bsx = 0.5 * (cur.x + cur.other_x)
                    bsy = 0.5 * (cur.y + cur.other_y)
                    bex = 0.5 * (cur.x + nx_s)
                    bey = 0.5 * (cur.y + ny_s)
                    d_body = _vec_chord_signed_dist(
                        bsx, bsy, bex, bey, cur.t, t_end_s,
                        t_ox, t_oy, t_vx, t_vy, t_rad, t_sv, t_t0, body_r,
                    )
                    min_c = np.minimum(min_c, np.min(d_body, axis=1))
                    alive = min_c > 0.0
                    if not np.any(alive):
                        continue
                    if not np.all(alive):
                        nx_s = nx_s[alive]; ny_s = ny_s[alive]; npsi_s = npsi_s[alive]
                        etk_s = etk_s[alive]; otk_s = otk_s[alive]; ds_s = ds_s[alive]; eff_s = eff_s[alive]
                        xi_out_x = xi_out_x[alive]; xi_out_y = xi_out_y[alive]
                        min_c = min_c[alive]

            # Vectorized heuristic & cost for surviving candidates
            prox_a = np.where(min_c < 0.25, 2.8 * (0.25 - np.maximum(0.0, min_c)) ** 2, 0.0) if check_obs_here else 0.0
            ng_a = cur.g_cost + eff_s + prox_a + 0.35 * np.hypot(xi_out_x - nx_s, xi_out_y - ny_s)
            nt_a = cur.t + etk_s + ds_s
            if swing_foot == FOOT_LEFT:
                g1x, g1y, g1p = gL
                g2x, g2y, g2p = gR
            else:
                g1x, g1y, g1p = gR
                g2x, g2y, g2p = gL
            d2_c = math.hypot(cur.x - g2x, cur.y - g2y)
            a2_c = abs(math.atan2(math.sin(cur.psi - g2p), math.cos(cur.psi - g2p)))
            d1_a = np.hypot(nx_s - g1x, ny_s - g1y)
            dp1_a = npsi_s - g1p
            a1_a = np.abs(np.arctan2(np.sin(dp1_a), np.cos(dp1_a)))
            dmid_a = np.hypot(0.5 * (nx_s + cur.x) - g_mid_x, 0.5 * (ny_s + cur.y) - g_mid_y)
            nh_a = 1.8 * dmid_a + 0.7 * (d1_a + d2_c) + 0.45 * (a1_a + a2_c)
            nf_a = ng_a + h_weight * nh_a

            # Keep top-K lowest f-cost children per expansion to avoid allocating ~80 unpopped nodes
            top_k = 20
            n_surv = nf_a.size
            if n_surv > top_k:
                top_idx = np.argpartition(nf_a, top_k)[:top_k]
                nx_s = nx_s[top_idx]; ny_s = ny_s[top_idx]; npsi_s = npsi_s[top_idx]
                nt_a = nt_a[top_idx]; ng_a = ng_a[top_idx]; nh_a = nh_a[top_idx]; nf_a = nf_a[top_idx]
                xi_out_x = xi_out_x[top_idx]; xi_out_y = xi_out_y[top_idx]
                otk_s = otk_s[top_idx]; ds_s = ds_s[top_idx]
                d1_a = d1_a[top_idx]; a1_a = a1_a[top_idx]

            ix_l = np.rint(nx_s * (1.0 / 0.06)).astype(np.int64).tolist()
            iy_l = np.rint(ny_s * (1.0 / 0.06)).astype(np.int64).tolist()
            ip_l = np.rint(npsi_s * (1.0 / 0.16)).astype(np.int64).tolist()
            it_l = np.rint(nt_a * (1.0 / 0.18)).astype(np.int64).tolist()
            nx_l = nx_s.tolist(); ny_l = ny_s.tolist(); np_l = npsi_s.tolist()
            nt_l = nt_a.tolist(); ng_l = ng_a.tolist(); nh_l = nh_a.tolist(); nf_l = nf_a.tolist()
            xix_l = xi_out_x.tolist(); xiy_l = xi_out_y.tolist()
            otk_l = otk_s.tolist(); ds_l = ds_s.tolist()
            next_depth = cur.depth + 1
            depth_bonus = 0.15 * (next_depth if next_depth < min_steps else min_steps)
            other_ok = (d2_c <= 0.035) and (a2_c <= 0.06)
            d1_l = d1_a.tolist() if other_ok else None
            a1_l = a1_a.tolist() if other_ok else None

            for j in range(len(nx_l)):
                ng_v = ng_l[j]
                key = (swing_foot, ix_l[j], iy_l[j], ip_l[j], it_l[j], next_depth)
                prev_best = visited.get(key)
                if prev_best is not None and prev_best <= ng_v + 1e-4:
                    continue
                visited[key] = ng_v
                nh_v = nh_l[j]
                is_gp = other_ok and (d1_l[j] <= 0.035) and (a1_l[j] <= 0.06)  # type: ignore[index]
                child = _SearchNode(
                    f_cost=nf_l[j],
                    g_cost=ng_v,
                    h_cost=nh_v,
                    depth=next_depth,
                    foot=swing_foot,
                    x=nx_l[j],
                    y=ny_l[j],
                    psi=np_l[j],
                    other_x=cur.x,
                    other_y=cur.y,
                    other_psi=cur.psi,
                    t=nt_l[j],
                    xi_x=xix_l[j],
                    xi_y=xiy_l[j],
                    step_duration=otk_l[j],
                    ds_duration=0.40 if is_gp else ds_l[j],
                    is_goal_pair=is_gp,
                    parent=cur,
                )
                tie_counter += 1
                heapq.heappush(open_heap, (child.f_cost, tie_counter, child))
                cand_score = nh_v + 0.08 * ng_v - depth_bonus
                if is_gp or cand_score < best_anytime_score:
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
                t_s = prev_last.t_end
                t_e = t_s + 0.42 + 0.05
                if reached:
                    tx, ty, tpsi = gL if next_foot == FOOT_LEFT else gR
                else:
                    # Anytime tail rollout: advance cleanly toward goal within training-aligned bounds &
                    # dual-envelope obstacle clearance so short-budget A* still gives the 4-step DCM QP a
                    # forward walking reference (falling back to nominal side-by-side hold if blocked).
                    sgn_n = 1.0 if next_foot == FOOT_LEFT else -1.0
                    lat = sgn_n * G1_NOMINAL_STANCE_WIDTH
                    c_pl = math.cos(prev_last.yaw)
                    s_pl = math.sin(prev_last.yaw)
                    gx_n, gy_n, gp_n = gL if next_foot == FOOT_LEFT else gR
                    dgx = gx_n - float(prev_last.pos[0])
                    dgy = gy_n - float(prev_last.pos[1])
                    dx_loc = c_pl * dgx + s_pl * dgy
                    dy_loc = -s_pl * dgx + c_pl * dgy
                    dp_loc = math.atan2(math.sin(gp_n - prev_last.yaw), math.cos(gp_n - prev_last.yaw))
                    # Avoid commanding backward tail step while capturing positive forward DCM momentum
                    xi_lx = c_pl * (xi_pts[-1][0] - float(prev_last.pos[0])) + s_pl * (xi_pts[-1][1] - float(prev_last.pos[1]))
                    dx_min_pad = 0.0 if xi_lx > 0.04 else -0.18
                    dx_pad = min(0.28, max(dx_min_pad, dx_loc))
                    dy_pad = sgn_n * min(G1_MAX_LATERAL_Y, max(G1_MIN_LATERAL_Y + 0.01, sgn_n * dy_loc))
                    dp_pad = sgn_n * min(G1_MAX_DPSI_OUTWARD, max(-G1_MAX_DPSI_INWARD, sgn_n * dp_loc))
                    tx_c = float(prev_last.pos[0]) + c_pl * dx_pad - s_pl * dy_pad
                    ty_c = float(prev_last.pos[1]) + s_pl * dx_pad + c_pl * dy_pad
                    tpsi_c = math.atan2(math.sin(prev_last.yaw + dp_pad), math.cos(prev_last.yaw + dp_pad))
                    cand_ok = check_step_kinematics(
                        prev_last.pos[0], prev_last.pos[1], prev_last.yaw, prev_last.foot,
                        tx_c, ty_c, tpsi_c, next_foot,
                    )
                    if cand_ok and obs_list:
                        cand_ok, _ = check_dual_envelope_collision(
                            float(prev_last.pos[0]), float(prev_last.pos[1]),
                            float(prev_prev.pos[0]), float(prev_prev.pos[1]),
                            tx_c, ty_c, t_s, 0.42, 0.05, obs_list,
                        )
                    if cand_ok:
                        tx, ty, tpsi = tx_c, ty_c, tpsi_c
                    else:
                        # Place next_foot cleanly beside prev_last at nominal hip width
                        tx = float(prev_last.pos[0]) - s_pl * lat
                        ty = float(prev_last.pos[1]) + c_pl * lat
                        tpsi = prev_last.yaw
                        if not check_step_kinematics(
                            prev_last.pos[0], prev_last.pos[1], prev_last.yaw, prev_last.foot, tx, ty, tpsi, next_foot
                        ):
                            tx, ty, tpsi = float(prev_prev.pos[0]), float(prev_prev.pos[1]), prev_prev.yaw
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
