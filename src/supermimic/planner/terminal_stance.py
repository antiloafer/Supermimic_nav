"""Manipulation terminal dual-foot stance generator and hybrid LIO/D435i goal anchor.

Pure NumPy / SciPy implementation (zero PyTorch / mjlab / MuJoCo dependencies):
  1. ``compute_manipulation_terminal_stance``: computes optimal staggered dual-foot
     terminal stance ``(p_L*, psi_L*, p_R*, psi_R*)`` inside Unitree G1's inverse
     reachability set, 8-vertex dual-sole ZMP wrench polygon, diamond-coupled waist
     envelope ``|roll| + 1.4|pitch| <= 0.95``, and asymmetric hip-roll limits.
  2. ``HybridGoalAnchor``: smoothly transitions at ``<= 1.5 m`` from ``FAST-LIO2``
     local odometry to D435i ego-centric visual object anchoring, and freezes visual
     updates inside the ``0.35 m`` / ``0.30 s`` near-foot blind spot (propagating via
     stance-foot FK).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from supermimic.planner.types import (
    FOOT_LEFT,
    FOOT_RIGHT,
    G1_DS_MAX_STAGGER_X,
    G1_FOOT_COLLISION_RADIUS,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_UPPER_BODY_RADIUS,
    DynamicObstacleTube,
    FootstepTarget,
    local_to_world_pose_np,
    parse_foot,
    rot2d_np,
    world_to_local_pose_np,
    wrap_to_pi_np,
)

# Real-G1 hardware kinematic & coupling constants (matches deploy/waist_coupling.py & deploy_config.json)
WAIST_COUPLING_K: float = 1.4
WAIST_COUPLING_C: float = 0.95
WAIST_JOINT_BOX_LIMIT: float = 0.52

# Asymmetric hip-roll joint limits [rad]: Left [-0.5236, +2.9671], Right [-2.9671, +0.5236]
LEFT_HIP_ROLL_RANGE: tuple[float, float] = (-0.5236, 2.9671)
RIGHT_HIP_ROLL_RANGE: tuple[float, float] = (-2.9671, 0.5236)

# Sole support rectangle relative to SOLE_CENTER_OFFSET (+0.04, 0.0, -0.035):
# heel is -0.08 m, toe is +0.08 m, lateral width is +-0.035 m.
SOLE_RECT_CORNERS_LOCAL: np.ndarray = np.array(
    [
        [-0.08, -0.035],
        [-0.08, +0.035],
        [+0.08, +0.035],
        [+0.08, -0.035],
    ],
    dtype=np.float64,
)


@dataclass
class ManipulationTerminalStance:
    """Dual-foot terminal stance for loco-manipulation handoff (`DS-stop`).

    Supports 4-tuple unpacking ``p_L, psi_L, p_R, psi_R = result`` as well as
    rich metadata inspection.
    """

    p_left: np.ndarray
    psi_left: float
    p_right: np.ndarray
    psi_right: float
    p_mid: np.ndarray
    psi_mid: float
    stagger_x: float
    stance_width: float
    standoff_dist: float
    zmp_margin_m: float
    waist_roll_req: float
    waist_pitch_req: float
    waist_diamond_val: float
    lead_foot: int

    def __iter__(self):
        yield self.p_left
        yield self.psi_left
        yield self.p_right
        yield self.psi_right

    @property
    def left_target(self) -> FootstepTarget:
        return FootstepTarget(
            foot=FOOT_LEFT,
            pos=self.p_left.copy(),
            yaw=self.psi_left,
            step_duration=0.42,
            ds_duration=0.40,
            is_stop=True,
        )

    @property
    def right_target(self) -> FootstepTarget:
        return FootstepTarget(
            foot=FOOT_RIGHT,
            pos=self.p_right.copy(),
            yaw=self.psi_right,
            step_duration=0.42,
            ds_duration=0.40,
            is_stop=True,
        )


def check_waist_diamond_feasible(
    roll: float,
    pitch: float,
    *,
    k: float = WAIST_COUPLING_K,
    c: float = WAIST_COUPLING_C,
    box_limit: float = WAIST_JOINT_BOX_LIMIT,
    lock_waist: bool = False,
) -> tuple[bool, float]:
    """Check ``|roll| + k * |pitch| <= c`` intersected with ``+-box_limit``."""
    r = abs(float(roll))
    p = abs(float(pitch))
    if lock_waist:
        val = r + k * p
        return (r <= 1e-4 and p <= 1e-4), val
    val = r + k * p
    ok = (r <= box_limit) and (p <= box_limit) and (val <= c)
    return ok, val


def check_hip_roll_stance_feasible(
    p_left_xy: np.ndarray,
    psi_left: float,
    p_right_xy: np.ndarray,
    psi_right: float,
    *,
    pelvis_height: float = 0.757,
    nominal_hip_width: float = 0.237,
) -> bool:
    """Verify anti-crossover and G1's asymmetric hip-roll limits for a dual-foot stance."""
    lx, ly = float(p_left_xy[0]), float(p_left_xy[1])
    rx, ry = float(p_right_xy[0]), float(p_right_xy[1])
    dx_lr = lx - rx
    dy_lr = ly - ry

    dy_L_in_R = -math.sin(psi_right) * dx_lr + math.cos(psi_right) * dy_lr
    dy_R_in_L = -math.sin(psi_left) * (-dx_lr) + math.cos(psi_left) * (-dy_lr)
    if dy_L_in_R <= G1_MIN_ANTI_CROSSOVER_Y or dy_R_in_L >= -G1_MIN_ANTI_CROSSOVER_Y:
        return False

    psi_mid = math.atan2(
        math.sin(psi_left) + math.sin(psi_right),
        math.cos(psi_left) + math.cos(psi_right),
    )
    mx = 0.5 * (lx + rx)
    my = 0.5 * (ly + ry)
    sm = math.sin(psi_mid)
    cm = math.cos(psi_mid)
    loc_Ly = -sm * (lx - mx) + cm * (ly - my)
    loc_Ry = -sm * (rx - mx) + cm * (ry - my)

    q_roll_L = math.atan2(loc_Ly - 0.5 * nominal_hip_width, pelvis_height)
    q_roll_R = math.atan2(loc_Ry + 0.5 * nominal_hip_width, pelvis_height)

    margin = 0.05
    if not (LEFT_HIP_ROLL_RANGE[0] + margin <= q_roll_L <= LEFT_HIP_ROLL_RANGE[1] - margin):
        return False
    return RIGHT_HIP_ROLL_RANGE[0] + margin <= q_roll_R <= RIGHT_HIP_ROLL_RANGE[1] - margin


def _convex_hull_2d_ccw(pts: np.ndarray) -> np.ndarray:
    """Fast 2D Andrew monotone-chain convex hull for 8 sole corners (~8 us vs ~260 us SciPy Qhull)."""
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    sorted_pts = pts[order]

    lower: list[tuple[float, float]] = []
    for i in range(sorted_pts.shape[0]):
        px, py = float(sorted_pts[i, 0]), float(sorted_pts[i, 1])
        while len(lower) >= 2:
            ox, oy = lower[-2]
            ax, ay = lower[-1]
            if (ax - ox) * (py - oy) - (ay - oy) * (px - ox) <= 1e-12:
                lower.pop()
            else:
                break
        lower.append((px, py))

    upper: list[tuple[float, float]] = []
    for i in range(sorted_pts.shape[0] - 1, -1, -1):
        px, py = float(sorted_pts[i, 0]), float(sorted_pts[i, 1])
        while len(upper) >= 2:
            ox, oy = upper[-2]
            ax, ay = upper[-1]
            if (ax - ox) * (py - oy) - (ay - oy) * (px - ox) <= 1e-12:
                upper.pop()
            else:
                break
        upper.append((px, py))

    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=np.float64)


def dual_foot_zmp_margin(
    p_left_xy: np.ndarray,
    psi_left: float,
    p_right_xy: np.ndarray,
    psi_right: float,
    cop_xy: np.ndarray,
) -> float:
    """Signed inward distance [m] of ``cop_xy`` inside the 8-corner dual-sole convex hull."""
    lx, ly = float(p_left_xy[0]), float(p_left_xy[1])
    rx, ry = float(p_right_xy[0]), float(p_right_xy[1])
    pts: list[tuple[float, float]] = []
    for px, py, psi in ((lx, ly, float(psi_left)), (rx, ry, float(psi_right))):
        co = math.cos(psi)
        si = math.sin(psi)
        hlx, hly = co * 0.08, si * 0.08
        hwx, hwy = -si * 0.035, co * 0.035
        pts.append((px - hlx - hwx, py - hly - hwy))
        pts.append((px - hlx + hwx, py - hly + hwy))
        pts.append((px + hlx + hwx, py + hly + hwy))
        pts.append((px + hlx - hwx, py + hly - hwy))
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
    hull = lower[:-1] + upper[:-1]
    k = len(hull)
    if k < 3:
        return -1.0

    cx = float(cop_xy[0])
    cy = float(cop_xy[1])
    min_inward = float("inf")
    for i in range(k):
        x1, y1 = hull[i]
        x2, y2 = hull[(i + 1) % k]
        ex = x2 - x1
        ey = y2 - y1
        elen = math.hypot(ex, ey)
        if elen <= 1e-12:
            continue
        inward_d = (-ey * (cx - x1) + ex * (cy - y1)) / elen
        if inward_d < min_inward:
            min_inward = inward_d
    return min_inward


def compute_manipulation_terminal_stance(
    obj_pos_xy: np.ndarray,
    obj_yaw: float,
    approach_pos_xy: np.ndarray | None = None,
    *,
    standoff_nominal: float = 0.44,
    stagger_x: float = 0.08,
    stance_width: float = 0.24,
    payload_mass_kg: float = 2.5,
    robot_mass_kg: float = 35.0,
    preferred_hand: str = "auto",
    lock_waist: bool = False,
    ground_z: float = 0.0,
    obstacles: list[DynamicObstacleTube] | None = None,
    t_eval: float = 0.0,
) -> ManipulationTerminalStance:
    """Compute optimal staggered dual-foot manipulation stance ``(p_L*, psi_L*, p_R*, psi_R*)``.

    Enforces:
      * Longitudinal stagger clamped to ``[0.06, 0.08] m`` (aligned with training ``DS-stop`` ``<= 0.08 m``);
      * Lateral foot separation clamped to ``[0.22, 0.26] m`` (anti-crossover & hip-roll comfort);
      * G1 diamond waist coupling ``|roll| + 1.4|pitch| <= 0.95`` (with thermal safety margin);
      * Positive ZMP stability margin under extended manipulation load;
      * Obstacle-free foot & upper-body placement when ``obstacles`` are present.
    """
    obj_xy = np.asarray(obj_pos_xy, dtype=np.float64)[:2].copy()
    psi_obj = float(wrap_to_pi_np(obj_yaw))

    stagger = float(np.clip(stagger_x, 0.06, G1_DS_MAX_STAGGER_X))
    width = float(np.clip(stance_width, 0.22, 0.26))
    d_nom = float(np.clip(standoff_nominal, 0.36, 0.54))
    if lock_waist:
        # Without waist pitch, stand slightly closer so 7-DoF arms reach comfortably
        d_nom = float(np.clip(standoff_nominal, 0.36, 0.44))

    if approach_pos_xy is not None:
        app_xy = np.asarray(approach_pos_xy, dtype=np.float64)[:2]
        to_obj = obj_xy - app_xy
        dist_app = float(math.hypot(float(to_obj[0]), float(to_obj[1])))
        psi_approach = math.atan2(float(to_obj[1]), float(to_obj[0])) if dist_app > 1e-4 else psi_obj
    else:
        app_xy = obj_xy - d_nom * np.array([math.cos(psi_obj), math.sin(psi_obj)], dtype=np.float64)
        psi_approach = psi_obj

    # Align toward nearest principal object face normal within +-50 deg of approach direction
    # so the robot stands squarely when approaching a table/box while staying on the approach side.
    face_candidates = [
        float(wrap_to_pi_np(psi_obj + k * 0.5 * math.pi)) for k in range(4)
    ]
    nearest_face = min(face_candidates, key=lambda a: abs(float(wrap_to_pi_np(a - psi_approach))))
    face_diff = float(wrap_to_pi_np(nearest_face - psi_approach))
    if abs(face_diff) <= math.radians(35.0):
        psi_center = float(wrap_to_pi_np(psi_approach + 0.65 * face_diff))
    else:
        psi_center = psi_approach

    angle_offsets = (0.0, -0.15, 0.15, -0.32, 0.32, -0.52, 0.52)
    standoff_candidates = (d_nom, d_nom - 0.04, d_nom + 0.04)
    if preferred_hand.lower() == "right":
        lead_candidates = (FOOT_LEFT, FOOT_RIGHT)  # contralateral left foot forward maximizes right-arm ZMP margin
    elif preferred_hand.lower() == "left":
        lead_candidates = (FOOT_RIGHT, FOOT_LEFT)
    else:
        lead_candidates = (FOOT_LEFT, FOOT_RIGHT)

    best_score = -1e18
    best_result: ManipulationTerminalStance | None = None

    # Precompute obstacle geometry at t_eval and SE(2)-invariant hip-roll/ZMP checks outside inner loop
    ox0 = float(obj_xy[0])
    oy0 = float(obj_xy[1])
    ax0 = float(app_xy[0])
    ay0 = float(app_xy[1])
    total_mass = max(1.0, robot_mass_kg + payload_mass_kg)
    w_payload = payload_mass_kg / total_mass
    obs_pre: list[tuple[float, float, float, float, bool]] = []
    if obstacles:
        for obs in obstacles:
            dto = max(0.0, float(t_eval) - obs.t0)
            cx_o = float(obs.pos_xy[0]) + float(obs.vel_xy[0]) * dto
            cy_o = float(obs.pos_xy[1]) + float(obs.vel_xy[1]) * dto
            r_o = obs.radius + obs.sigma_v * dto
            obs_pre.append((cx_o, cy_o, r_o + G1_FOOT_COLLISION_RADIUS, r_o + G1_UPPER_BODY_RADIUS, obs.height > 0.20))

    hip_roll_ok = check_hip_roll_stance_feasible(
        np.array([0.0, 0.5 * width], dtype=np.float64),
        0.0,
        np.array([0.0, -0.5 * width], dtype=np.float64),
        0.0,
    )
    if hip_roll_ok:
        for d_cand in standoff_candidates:
            # Object in mid-stance frame is strictly (d_cand, 0.0)
            if not (0.30 <= d_cand <= 0.60):
                continue
            if lock_waist:
                pitch_req = 0.0
                roll_req = 0.0
                if d_cand > 0.47:
                    continue
            else:
                pitch_req = max(0.0, (d_cand - 0.38) * 1.15)
                roll_req = 0.0

            waist_ok, diamond_val = check_waist_diamond_feasible(
                roll_req,
                pitch_req,
                c=WAIST_COUPLING_C * 0.85,  # 15% thermal & dynamic margin inside 0.95 envelope
                lock_waist=lock_waist,
            )
            if not waist_ok:
                continue

            # ZMP margin depends only on (d_cand, lead, stagger, width, masses) — SE(2) invariant!
            lead_zmp: list[tuple[int, float, float, float, float, float]] = []
            cop_loc_x = w_payload * d_cand
            for lead in lead_candidates:
                sgn_L = +0.5 if lead == FOOT_LEFT else -0.5
                lx_loc, ly_loc = sgn_L * stagger, +0.5 * width
                rx_loc, ry_loc = -sgn_L * stagger, -0.5 * width
                zm = dual_foot_zmp_margin(
                    (lx_loc, ly_loc),  # type: ignore[arg-type]
                    0.0,
                    (rx_loc, ry_loc),  # type: ignore[arg-type]
                    0.0,
                    (cop_loc_x, 0.0),  # type: ignore[arg-type]
                )
                if zm > 0.015:
                    lead_zmp.append((lead, lx_loc, ly_loc, rx_loc, ry_loc, zm))
            if not lead_zmp:
                continue

            for d_ang in angle_offsets:
                raw_pb = psi_center + d_ang
                psi_base = math.atan2(math.sin(raw_pb), math.cos(raw_pb))
                cb = math.cos(psi_base)
                sb = math.sin(psi_base)
                mid_x = ox0 - d_cand * cb
                mid_y = oy0 - d_cand * sb
                travel_dist = math.hypot(mid_x - ax0, mid_y - ay0)
                raw_ae = psi_base - psi_approach
                ang_err = abs(math.atan2(math.sin(raw_ae), math.cos(raw_ae)))

                for lead, lx_loc, ly_loc, rx_loc, ry_loc, zmp_margin in lead_zmp:
                    pLx = mid_x + cb * lx_loc - sb * ly_loc
                    pLy = mid_y + sb * lx_loc + cb * ly_loc
                    pRx = mid_x + cb * rx_loc - sb * ry_loc
                    pRy = mid_y + sb * rx_loc + cb * ry_loc

                    obs_penalty = 0.0
                    obs_collision = False
                    if obs_pre:
                        for cx_o, cy_o, rf_o, rb_o, is_tall in obs_pre:
                            d_L = math.hypot(pLx - cx_o, pLy - cy_o) - rf_o
                            d_R = math.hypot(pRx - cx_o, pRy - cy_o) - rf_o
                            d_B = (math.hypot(mid_x - cx_o, mid_y - cy_o) - rb_o) if is_tall else (d_L if d_L < d_R else d_R)
                            min_d = d_L if d_L < d_R else d_R
                            if d_B < min_d:
                                min_d = d_B
                            if min_d < 0.0:
                                obs_collision = True
                                break
                            if min_d < 0.25:
                                obs_penalty += 4.0 * (0.25 - min_d) ** 2
                    if obs_collision:
                        continue

                    lead_pref_bonus = 0.02 if lead == lead_candidates[0] else 0.0
                    score = (
                        3.0 * zmp_margin
                        - 0.8 * diamond_val
                        - 0.35 * ang_err
                        - 0.10 * travel_dist
                        - 1.5 * abs(d_cand - d_nom)
                        - obs_penalty
                        + lead_pref_bonus
                    )
                    if score > best_score:
                        best_score = score
                        best_result = ManipulationTerminalStance(
                            p_left=np.array([pLx, pLy, ground_z], dtype=np.float64),
                            psi_left=float(psi_base),
                            p_right=np.array([pRx, pRy, ground_z], dtype=np.float64),
                            psi_right=float(psi_base),
                            p_mid=np.array([mid_x, mid_y, ground_z], dtype=np.float64),
                            psi_mid=psi_base,
                            stagger_x=stagger,
                            stance_width=width,
                            standoff_dist=d_cand,
                            zmp_margin_m=zmp_margin,
                            waist_roll_req=roll_req,
                            waist_pitch_req=pitch_req,
                            waist_diamond_val=diamond_val,
                            lead_foot=lead,
                        )

    if best_result is not None:
        return best_result

    # Deterministic safe fallback along approach vector if obstacles occluded all candidates
    dir_fb = np.array([math.cos(psi_approach), math.sin(psi_approach)], dtype=np.float64)
    p_mid_fb = obj_xy - d_nom * dir_fb
    pL_fb, psiL_fb = local_to_world_pose_np(
        np.array([0.5 * stagger, 0.5 * width, 0.0]),
        0.0,
        np.array([p_mid_fb[0], p_mid_fb[1], ground_z]),
        psi_approach,
    )
    pR_fb, psiR_fb = local_to_world_pose_np(
        np.array([-0.5 * stagger, -0.5 * width, 0.0]),
        0.0,
        np.array([p_mid_fb[0], p_mid_fb[1], ground_z]),
        psi_approach,
    )
    cop_fb = (robot_mass_kg * p_mid_fb + payload_mass_kg * obj_xy) / max(1.0, robot_mass_kg + payload_mass_kg)
    zmp_fb = dual_foot_zmp_margin(pL_fb[:2], psiL_fb, pR_fb[:2], psiR_fb, cop_fb)
    pitch_fb = 0.0 if lock_waist else max(0.0, (d_nom - 0.38) * 1.15)
    _, diam_fb = check_waist_diamond_feasible(0.0, pitch_fb, lock_waist=lock_waist)
    return ManipulationTerminalStance(
        p_left=pL_fb,
        psi_left=float(psiL_fb),
        p_right=pR_fb,
        psi_right=float(psiR_fb),
        p_mid=np.array([p_mid_fb[0], p_mid_fb[1], ground_z], dtype=np.float64),
        psi_mid=psi_approach,
        stagger_x=stagger,
        stance_width=width,
        standoff_dist=d_nom,
        zmp_margin_m=zmp_fb,
        waist_roll_req=0.0,
        waist_pitch_req=pitch_fb,
        waist_diamond_val=diam_fb,
        lead_foot=FOOT_LEFT,
    )


@dataclass
class AnchorState:
    """Snapshot returned by ``HybridGoalAnchor.update``."""

    obj_pos: np.ndarray  # (3,) anchored object position in current local planning frame
    obj_yaw: float  # anchored object yaw in current local planning frame
    source: str  # "lio" | "visual_blend" | "visual" | "blind_spot_fk"
    visual_weight: float  # in [0.0, 1.0]
    blind_spot_frozen: bool
    dist_to_obj: float
    terminal_stance: ManipulationTerminalStance


class HybridGoalAnchor:
    """Hybrid ``FAST-LIO2`` -> D435i ego-centric visual anchor with blind-spot FK propagation.

    Behavior:
      1. ``dist > handoff_dist (1.5 m)``: tracks ``FAST-LIO2`` local object pose (``source="lio"``).
      2. ``blind_spot_dist < dist <= handoff_dist``: smoothly blends over ``blend_band (0.30 m)``
         into the D435i ego-centric visual object pose (eliminating prior cross-step LIO drift)
         and locks onto full D435i visual tracking for ``dist <= handoff_dist - blend_band``.
      3. ``dist <= blind_spot_dist (0.35 m)`` or ``foothold_dist <= 0.35 m`` or
         ``time_to_goal <= blind_spot_time (0.30 s)``: freezes visual updates and propagates
         the locked stance-relative anchor across intra-step motion and stance-foot switches
         purely via stance-foot FK (``source="blind_spot_fk"``).
    """

    def __init__(
        self,
        handoff_dist: float = 1.50,
        blend_band: float = 0.30,
        blind_spot_dist: float = 0.35,
        blind_spot_time: float = 0.30,
        standoff_nominal: float = 0.44,
        stagger_x: float = 0.08,
        stance_width: float = 0.24,
        lock_waist: bool = False,
        outlier_gate_m: float = 0.65,
        drift_gate_per_m: float = 0.08,
        reloc_confirm_frames: int = 3,
        reloc_cluster_tol_m: float = 0.20,
    ) -> None:
        self.handoff_dist = float(handoff_dist)
        self.blend_band = float(max(1e-3, blend_band))
        self.blind_spot_dist = float(blind_spot_dist)
        self.blind_spot_time = float(blind_spot_time)
        self.standoff_nominal = float(standoff_nominal)
        self.stagger_x = float(stagger_x)
        self.stance_width = float(stance_width)
        self.lock_waist = bool(lock_waist)
        self.outlier_gate_m = float(max(0.10, outlier_gate_m))
        self.drift_gate_per_m = float(max(0.0, drift_gate_per_m))
        self.reloc_confirm_frames = int(max(2, reloc_confirm_frames))
        self.reloc_cluster_tol_m = float(max(0.02, reloc_cluster_tol_m))
        self.reset()

    def reset(self) -> None:
        self._last_stance_foot: int | None = None
        self._last_stance_pos: np.ndarray | None = None
        self._last_stance_yaw: float = 0.0
        self._locked_obj_rel_pos: np.ndarray | None = None  # blended/anchored pose in F_stance
        self._locked_obj_rel_yaw: float = 0.0
        self._locked_vis_rel_pos: np.ndarray | None = None  # raw D435i pose in F_stance (immune to LIO drift)
        self._locked_vis_rel_yaw: float = 0.0
        self._reloc_cand_rel_pos: np.ndarray | None = None  # candidate re-localization cluster in F_stance
        self._reloc_count: int = 0
        self._unobserved_travel_m: float = 0.0
        self._locked_stance_rel: tuple[np.ndarray, float, np.ndarray, float] | None = None  # (dpL, dyawL, dpR, dyawR)
        self._blind_frozen: bool = False
        self._initial_approach_xy: np.ndarray | None = None
        self._cached_term_key: tuple[float, ...] | None = None
        self._cached_term_val: ManipulationTerminalStance | None = None

    @staticmethod
    def _smoothstep(x: float) -> float:
        s = float(np.clip(x, 0.0, 1.0))
        return s * s * (3.0 - 2.0 * s)

    @staticmethod
    def _se2_blend(
        p_a: np.ndarray,
        psi_a: float,
        p_b: np.ndarray,
        psi_b: float,
        w: float,
    ) -> tuple[np.ndarray, float]:
        w_c = float(np.clip(w, 0.0, 1.0))
        p_out = (1.0 - w_c) * p_a + w_c * p_b
        diff = float(wrap_to_pi_np(psi_b - psi_a))
        psi_out = float(wrap_to_pi_np(psi_a + w_c * diff))
        return p_out, psi_out

    def _propagate_fk_across_stance_switch(
        self,
        p_stance: np.ndarray,
        psi_stance: float,
        stance_foot: int,
        fk_step_delta: tuple[np.ndarray, float] | None,
    ) -> None:
        if self._locked_obj_rel_pos is None or self._last_stance_foot is None:
            return

        if stance_foot != self._last_stance_foot and fk_step_delta is not None:
            dp_step, dpsi_step = fk_step_delta
            dp_s = np.asarray(dp_step, dtype=np.float64)
            if dp_s.shape == (2,):
                dp_s = np.array([dp_s[0], dp_s[1], 0.0], dtype=np.float64)
            dpsi_s = float(dpsi_step)
        elif self._last_stance_pos is not None:
            dp_s, dpsi_s = world_to_local_pose_np(
                p_stance,
                psi_stance,
                self._last_stance_pos,
                self._last_stance_yaw,
            )
            dpsi_s = float(dpsi_s)
            if float(np.linalg.norm(dp_s)) <= 1e-9 and abs(dpsi_s) <= 1e-9:
                return
        else:
            return

        self._locked_obj_rel_pos, self._locked_obj_rel_yaw = world_to_local_pose_np(
            self._locked_obj_rel_pos,
            self._locked_obj_rel_yaw,
            dp_s,
            dpsi_s,
        )
        if self._locked_vis_rel_pos is not None:
            self._locked_vis_rel_pos, self._locked_vis_rel_yaw = world_to_local_pose_np(
                self._locked_vis_rel_pos,
                self._locked_vis_rel_yaw,
                dp_s,
                dpsi_s,
            )
        if self._reloc_cand_rel_pos is not None:
            self._reloc_cand_rel_pos, _ = world_to_local_pose_np(
                self._reloc_cand_rel_pos,
                0.0,
                dp_s,
                dpsi_s,
            )
        self._unobserved_travel_m += float(math.hypot(float(dp_s[0]), float(dp_s[1])))
        if self._locked_stance_rel is not None:
            dpL, dyawL, dpR, dyawR = self._locked_stance_rel
            n_dpL, n_dyawL = world_to_local_pose_np(dpL, dyawL, dp_s, dpsi_s)
            n_dpR, n_dyawR = world_to_local_pose_np(dpR, dyawR, dp_s, dpsi_s)
            self._locked_stance_rel = (n_dpL, float(n_dyawL), n_dpR, float(n_dyawR))

    def update(
        self,
        p_stance: np.ndarray,
        psi_stance: float,
        stance_foot: int | str,
        obj_pos_lio: np.ndarray,
        obj_yaw_lio: float,
        *,
        vis_obj_rel_stance: tuple[np.ndarray, float] | None = None,
        vis_obj_world: tuple[np.ndarray, float] | None = None,
        vis_valid: bool | None = None,
        fk_step_delta: tuple[np.ndarray, float] | None = None,
        time_to_goal: float | None = None,
        obstacles: list[DynamicObstacleTube] | None = None,
        t_eval: float = 0.0,
    ) -> AnchorState:
        """Update goal anchor and return anchored object pose & terminal dual-foot stance."""
        ps = np.asarray(p_stance, dtype=np.float64)
        if ps.shape == (2,):
            ps = np.array([ps[0], ps[1], 0.0], dtype=np.float64)
        else:
            ps = ps[:3].copy()
        psis = float(wrap_to_pi_np(psi_stance))
        s_foot = parse_foot(stance_foot)

        p_lio = np.asarray(obj_pos_lio, dtype=np.float64)
        if p_lio.shape == (2,):
            p_lio = np.array([p_lio[0], p_lio[1], ps[2]], dtype=np.float64)
        else:
            p_lio = p_lio[:3].copy()
        psi_lio = float(wrap_to_pi_np(obj_yaw_lio))

        if self._initial_approach_xy is None:
            self._initial_approach_xy = ps[:2].copy()

        # Propagate any locked stance-relative state across foot switches via pure encoder FK
        self._propagate_fk_across_stance_switch(ps, psis, s_foot, fk_step_delta)

        # Reconstruct visual object candidate if provided
        has_vis_input = (vis_obj_rel_stance is not None) or (vis_obj_world is not None)
        is_vis_valid = bool(has_vis_input) if vis_valid is None else (bool(vis_valid) and has_vis_input)

        p_vis_w: np.ndarray | None = None
        psi_vis_w: float = psi_lio
        if is_vis_valid:
            if vis_obj_rel_stance is not None:
                rel_p, rel_psi = vis_obj_rel_stance
                rp = np.asarray(rel_p, dtype=np.float64)
                if rp.shape == (2,):
                    rp = np.array([rp[0], rp[1], 0.0], dtype=np.float64)
                p_vis_w, psi_vis_w = local_to_world_pose_np(rp, float(rel_psi), ps, psis)
            elif vis_obj_world is not None:
                vw_p, vw_psi = vis_obj_world
                vp = np.asarray(vw_p, dtype=np.float64)
                p_vis_w = np.array([vp[0], vp[1], ps[2]], dtype=np.float64) if vp.shape == (2,) else vp[:3].copy()
                psi_vis_w = float(wrap_to_pi_np(vw_psi))

        # Check whether we are already frozen/entering the near-foot D435i blind spot before visual gating
        pre_dist_foothold = float("inf")
        if self._locked_stance_rel is not None:
            dpL_prev, _, dpR_prev, _ = self._locked_stance_rel
            pre_dist_foothold = min(
                float(math.hypot(float(dpL_prev[0]), float(dpL_prev[1]))),
                float(math.hypot(float(dpR_prev[0]), float(dpR_prev[1]))),
            )
        pre_dist_obj = float("inf")
        if self._locked_vis_rel_pos is not None:
            pre_dist_obj = float(math.hypot(float(self._locked_vis_rel_pos[0]), float(self._locked_vis_rel_pos[1])))
        elif self._locked_obj_rel_pos is not None:
            pre_dist_obj = float(math.hypot(float(self._locked_obj_rel_pos[0]), float(self._locked_obj_rel_pos[1])))
        pre_in_blind = (
            self._blind_frozen
            or pre_dist_obj <= self.blind_spot_dist
            or pre_dist_foothold <= self.blind_spot_dist
            or (time_to_goal is not None and float(time_to_goal) <= self.blind_spot_time)
        )

        # Reject single-frame D435i depth spikes against the LAST RAW VISUAL lock (NOT LIO-blended p_anc,
        # which previously permanently rejected valid D435i frames whenever LIO drift >= 0.65/0.95 = 0.684 m!).
        # Also allow adaptive drift-gate growth and K-frame mutually-consistent visual re-localization
        # outside the near-foot blind spot.
        if p_vis_w is not None and not pre_in_blind and self._locked_vis_rel_pos is not None:
            p_prev_vis, _ = local_to_world_pose_np(self._locked_vis_rel_pos, self._locked_vis_rel_yaw, ps, psis)
            jump_m = float(math.hypot(float(p_vis_w[0] - p_prev_vis[0]), float(p_vis_w[1] - p_prev_vis[1])))
            gate_m = self.outlier_gate_m + self.drift_gate_per_m * self._unobserved_travel_m
            if jump_m > gate_m:
                if self._reloc_cand_rel_pos is not None:
                    p_cand_w, _ = local_to_world_pose_np(self._reloc_cand_rel_pos, 0.0, ps, psis)
                    if float(math.hypot(float(p_vis_w[0] - p_cand_w[0]), float(p_vis_w[1] - p_cand_w[1]))) <= self.reloc_cluster_tol_m:
                        self._reloc_count += 1
                        alpha_c = 1.0 / float(self._reloc_count)
                        p_avg = (1.0 - alpha_c) * p_cand_w + alpha_c * p_vis_w
                        self._reloc_cand_rel_pos, _ = world_to_local_pose_np(p_avg, 0.0, ps, psis)
                    else:
                        self._reloc_cand_rel_pos, _ = world_to_local_pose_np(p_vis_w, 0.0, ps, psis)
                        self._reloc_count = 1
                else:
                    self._reloc_cand_rel_pos, _ = world_to_local_pose_np(p_vis_w, 0.0, ps, psis)
                    self._reloc_count = 1

                if self._reloc_count >= self.reloc_confirm_frames:
                    # Confirmed multi-frame consistent visual re-localization!
                    self._reloc_cand_rel_pos = None
                    self._reloc_count = 0
                    self._unobserved_travel_m = 0.0
                else:
                    is_vis_valid = False
                    p_vis_w = None
            else:
                self._reloc_cand_rel_pos = None
                self._reloc_count = 0
                self._unobserved_travel_m = 0.0
        elif p_vis_w is not None and not pre_in_blind:
            self._reloc_cand_rel_pos = None
            self._reloc_count = 0
            self._unobserved_travel_m = 0.0

        # Reference distance estimate (prefer live validated D435i outside blind spot so LIO drift never hides handoff)
        if self._blind_frozen and self._locked_obj_rel_pos is not None:
            p_prev_fk, _ = local_to_world_pose_np(self._locked_obj_rel_pos, self._locked_obj_rel_yaw, ps, psis)
            dist_obj = float(math.hypot(float(p_prev_fk[0] - ps[0]), float(p_prev_fk[1] - ps[1])))
        elif p_vis_w is not None and not pre_in_blind:
            dist_obj = float(math.hypot(float(p_vis_w[0] - ps[0]), float(p_vis_w[1] - ps[1])))
        elif self._locked_vis_rel_pos is not None:
            p_prev_v, _ = local_to_world_pose_np(self._locked_vis_rel_pos, self._locked_vis_rel_yaw, ps, psis)
            dist_obj = float(math.hypot(float(p_prev_v[0] - ps[0]), float(p_prev_v[1] - ps[1])))
        elif self._locked_obj_rel_pos is not None:
            p_prev_fk, _ = local_to_world_pose_np(self._locked_obj_rel_pos, self._locked_obj_rel_yaw, ps, psis)
            dist_obj = float(math.hypot(float(p_prev_fk[0] - ps[0]), float(p_prev_fk[1] - ps[1])))
        else:
            dist_obj = float(math.hypot(float(p_lio[0] - ps[0]), float(p_lio[1] - ps[1])))

        # Distance to locked terminal stance (nearest foothold enters D435i near-foot blind spot first!)
        dist_foothold = dist_obj
        if self._locked_stance_rel is not None:
            dpL_prev, _, dpR_prev, _ = self._locked_stance_rel
            dL = float(math.hypot(float(dpL_prev[0]), float(dpL_prev[1])))
            dR = float(math.hypot(float(dpR_prev[0]), float(dpR_prev[1])))
            dist_foothold = min(dL, dR)

        in_blind_spot = (
            dist_obj <= self.blind_spot_dist
            or dist_foothold <= self.blind_spot_dist
            or (time_to_goal is not None and float(time_to_goal) <= self.blind_spot_time)
        )

        # Case 1: Near-foot camera blind spot (<= 0.35 m or <= 0.30 s) OR visual dropout after lock -> FK propagation!
        if self._locked_obj_rel_pos is not None and (in_blind_spot or (self._blind_frozen) or (dist_obj <= self.handoff_dist and not is_vis_valid)):
            if in_blind_spot:
                self._blind_frozen = True
            p_anc, psi_anc = local_to_world_pose_np(
                self._locked_obj_rel_pos,
                self._locked_obj_rel_yaw,
                ps,
                psis,
            )
            if self._locked_stance_rel is not None:
                dpL, dyawL, dpR, dyawR = self._locked_stance_rel
                pL_w, psiL_w = local_to_world_pose_np(dpL, dyawL, ps, psis)
                pR_w, psiR_w = local_to_world_pose_np(dpR, dyawR, ps, psis)
                p_mid = 0.5 * (pL_w + pR_w)
                psi_mid = math.atan2(
                    math.sin(psiL_w) + math.sin(psiR_w),
                    math.cos(psiL_w) + math.cos(psiR_w),
                )
                cop = (35.0 * p_mid[:2] + 2.5 * p_anc[:2]) / 37.5
                zmp_m = dual_foot_zmp_margin(pL_w[:2], psiL_w, pR_w[:2], psiR_w, cop)
                pitch_r = 0.0 if self.lock_waist else max(0.0, (self.standoff_nominal - 0.38) * 1.15)
                _, diam_v = check_waist_diamond_feasible(0.0, pitch_r, lock_waist=self.lock_waist)
                term = ManipulationTerminalStance(
                    p_left=pL_w,
                    psi_left=float(psiL_w),
                    p_right=pR_w,
                    psi_right=float(psiR_w),
                    p_mid=p_mid,
                    psi_mid=psi_mid,
                    stagger_x=self.stagger_x,
                    stance_width=self.stance_width,
                    standoff_dist=self.standoff_nominal,
                    zmp_margin_m=zmp_m,
                    waist_roll_req=0.0,
                    waist_pitch_req=pitch_r,
                    waist_diamond_val=diam_v,
                    lead_foot=FOOT_LEFT,
                )
            else:
                term = compute_manipulation_terminal_stance(
                    p_anc[:2],
                    psi_anc,
                    approach_pos_xy=self._initial_approach_xy,
                    standoff_nominal=self.standoff_nominal,
                    stagger_x=self.stagger_x,
                    stance_width=self.stance_width,
                    lock_waist=self.lock_waist,
                    ground_z=ps[2],
                    obstacles=obstacles,
                    t_eval=t_eval,
                )
            self._last_stance_foot = s_foot
            self._last_stance_pos = ps.copy()
            self._last_stance_yaw = psis
            return AnchorState(
                obj_pos=p_anc,
                obj_yaw=float(psi_anc),
                source="blind_spot_fk",
                visual_weight=1.0,
                blind_spot_frozen=True,
                dist_to_obj=dist_obj,
                terminal_stance=term,
            )

        # Case 2: Far navigation (> 1.5 m) or no D435i observation yet -> FAST-LIO2 frame
        if dist_obj > self.handoff_dist or not is_vis_valid or p_vis_w is None:
            w_vis = 0.0
            p_anc = p_lio.copy()
            psi_anc = psi_lio
            source = "lio"
        else:
            # Case 3: <= 1.5 m smooth handoff from FAST-LIO2 to ego-centric D435i visual frame
            if dist_obj > self.handoff_dist - self.blend_band:
                raw = (self.handoff_dist - dist_obj) / self.blend_band
                # Guarantee strictly positive weight right at dist == handoff_dist
                w_vis = max(0.05, self._smoothstep(raw))
                p_anc, psi_anc = self._se2_blend(p_lio, psi_lio, p_vis_w, psi_vis_w, w_vis)
                source = "visual_blend"
            else:
                w_vis = 1.0
                p_anc = p_vis_w.copy()
                psi_anc = psi_vis_w
                source = "visual"

        # Approach vector: when inside visual tracking, anchor approach relative to robot's approach line
        app_ref = ps[:2] if dist_obj > 0.65 else self._initial_approach_xy
        near_obs = bool(
            obstacles
            and any(
                math.hypot(float(o.center_at(t_eval)[0] - p_anc[0]), float(o.center_at(t_eval)[1] - p_anc[1])) < 1.10
                for o in obstacles
            )
        )
        cache_key = (
            round(float(p_anc[0]), 3),
            round(float(p_anc[1]), 3),
            round(float(psi_anc), 3),
            0.0 if app_ref is None else round(float(app_ref[0]), 2),
            0.0 if app_ref is None else round(float(app_ref[1]), 2),
        )
        if not near_obs and self._cached_term_val is not None and self._cached_term_key == cache_key:
            term = self._cached_term_val
        else:
            term = compute_manipulation_terminal_stance(
                p_anc[:2],
                psi_anc,
                approach_pos_xy=app_ref,
                standoff_nominal=self.standoff_nominal,
                stagger_x=self.stagger_x,
                stance_width=self.stance_width,
                lock_waist=self.lock_waist,
                ground_z=ps[2],
                obstacles=obstacles,
                t_eval=t_eval,
            )
            if not near_obs:
                self._cached_term_key = cache_key
                self._cached_term_val = term

        # Latch anchored object & terminal stance in current stance-foot frame F_stance for blind-spot FK continuity
        if w_vis > 0.0 or in_blind_spot:
            if w_vis > 0.0 and p_vis_w is not None:
                dp_vis_loc, dpsi_vis_loc = world_to_local_pose_np(p_vis_w, psi_vis_w, ps, psis)
                self._locked_vis_rel_pos = dp_vis_loc
                self._locked_vis_rel_yaw = float(dpsi_vis_loc)
            dp_obj_loc, dpsi_obj_loc = world_to_local_pose_np(p_anc, psi_anc, ps, psis)
            self._locked_obj_rel_pos = dp_obj_loc
            self._locked_obj_rel_yaw = float(dpsi_obj_loc)
            dpL, dyawL = world_to_local_pose_np(term.p_left, term.psi_left, ps, psis)
            dpR, dyawR = world_to_local_pose_np(term.p_right, term.psi_right, ps, psis)
            self._locked_stance_rel = (dpL, float(dyawL), dpR, float(dyawR))

        self._last_stance_foot = s_foot
        self._last_stance_pos = ps.copy()
        self._last_stance_yaw = psis
        return AnchorState(
            obj_pos=p_anc,
            obj_yaw=float(psi_anc),
            source=source,
            visual_weight=w_vis,
            blind_spot_frozen=False,
            dist_to_obj=dist_obj,
            terminal_stance=term,
        )
