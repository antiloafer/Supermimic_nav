"""Thin Pure-NumPy Ego-Vision Path-Conditioned Footstep Planner (Phase R0).

Strictly zero ``torch``, ``mjlab``, ``mujoco``, or ``scipy`` dependencies for onboard
Unitree G1 PC2 (Orin NX) execution and 1 kHz Sim2Sim deployment.

Architecture:
  * True O(1) ``HOLD_STEP`` fast-path (< 0.05 ms) at the top of ``plan_step`` with zero
    perception pull, zero path projection, zero DCM deadband, and zero static tube checks.
  * Only 2 mid-step replan triggers (upstream path jump when dirty; near-field moving
    obstacle hard intrusion when ``phi < 0.65``) plus atomic stop commitment lock.
  * Touchdown main inference: lazy ``(local_grid, DualESDF)`` pull -> schema=2
    ``NumpyEgoFootstepSampler`` -> kinematic projection -> batched ``NumpyLandabilityHead``
    -> single unified mode score (equal treatment for forward, curves, in-place turns,
    strafe, and backward) -> ultra-thin 4-iter analytic ESDF/dynamic projected-gradient
    guardrail (zero QP, zero A*, zero non-progress vetoes).
"""
# ruff: noqa: FURB136, PLR1730  # Hot scalar loops intentionally avoid CPython min()/max() call overhead.

from __future__ import annotations

import bisect
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self

import numpy as np

from supermimic.planner.ego_esdf import DualESDF
from supermimic.planner.ego_sampler_np import (
    EGO_HIDDEN_DIM,
    EGO_PATH_LOOKAHEAD_M,
    EGO_PATH_NUM_WAYPOINTS,
    EgoSampler,
    NumpyEgoFootstepSampler,
    decode_ego_output,
    shift_ego_grid,
    shift_ref_path_np,
)
from supermimic.planner.footstep_sampler_np import (
    SAMPLER_CONTACT_XI_DIM,
    SAMPLER_NUM_MODES,
    SAMPLER_OBS_STATE_DIM,
    DecodedSamplerOutput,
    extract_landability_obs_core_np,
)
from supermimic.planner.landability_np import (
    LANDABILITY_INPUT_DIM,
    LANDABILITY_LEG_JOINT_DIM,
    LANDABILITY_OBS_CORE_DIM,
    NumpyLandabilityHead,
)
from supermimic.planner.path_utils import (
    SE2Path,
    local_trajectory_to_se2_path_np,
)
from supermimic.planner.types import (
    FOOT_LEFT,
    FOOT_RIGHT,
    FOOTSTEP_CMD_DIM,
    G1_COM_HEIGHT,
    G1_DS_MAX_STAGGER_X,
    G1_ELLIPSOID_LIMIT,
    G1_FOOT_COLLISION_RADIUS,
    G1_FREEZE_PHI_LOCK,
    G1_LOW_OBS_HEIGHT_MAX,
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
    G1_UPPER_BODY_RADIUS,
    G1_V_SWING_MAX,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    DynamicObstacleTube,
    FootstepPlan,
    FootstepTarget,
    clamp_u1_local_np,
    encode_g_step_np,
    local_to_world_pose_np,
    parse_mode,
    world_to_local_pose_np,
    wrap_to_pi_np,
)

# Tier names aligned with sim2sim.FOOTSTEP_PLANNER_TIERS
_TIER_SAMPLER: str = "sampler_qp"
_TIER_CAPTURE_STOP: str = "capture_stop"
_TIER_DS_STOP: str = "ds_stop"
_TIER_CLOSING_SNAP: str = "closing_snap"
_TIER_HOLD_STEP: str = "hold_step"
_ALL_TIERS: tuple[str, ...] = (
    "sampler_qp",
    "astar_qp",
    "capture_stop",
    "ds_stop",
    "closing_snap",
    "cached_qp",
    "hold_step",
)

_DEFAULT_STAND_Q_LEGS_F32: np.ndarray = np.array(
    [-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0],
    dtype=np.float32,
)
_ZERO_LEGS_F32: np.ndarray = np.zeros(LANDABILITY_LEG_JOINT_DIM, dtype=np.float32)
_ZERO_XI_F32: np.ndarray = np.zeros(SAMPLER_CONTACT_XI_DIM, dtype=np.float32)
_UPRIGHT_PROJ_GRAV_F32: np.ndarray = np.array([0.0, 0.0, -1.0], dtype=np.float32)
_ZERO_VEC3_F32: np.ndarray = np.zeros(3, dtype=np.float32)
_SWING_MID_FOOT_RADIUS: float = 0.08
_DYN_REPLAN_COOLDOWN_S: float = 0.08
_DYN_REPLAN_HYST_M: float = 0.03
_TWO_PI: float = 2.0 * math.pi
_REF_STEP_S: float = EGO_PATH_LOOKAHEAD_M / float(EGO_PATH_NUM_WAYPOINTS - 1)
_REV_TARGET: float = G1_MIN_ANTI_CROSSOVER_Y + 1e-12
_PackedObs = tuple[float, float, float, float, float, float, float, bool]


@dataclass
class EgoPathPlannerCfg:
    """Configuration for :class:`EgoPathFootstepPlanner`."""

    pos_stop_tol: float = 0.08
    yaw_stop_tol: float = math.radians(8.0)
    phi_retarget_max: float = G1_RETARGET_PHI_MAX
    phi_freeze_hard: float = G1_FREEZE_PHI_LOCK
    v_swing_max: float = G1_V_SWING_MAX
    omega_0: float = G1_OMEGA_0
    quantize_duration: bool = True
    stop_threshold: float = 0.5
    ds_dwell_default_s: float = 0.05
    ds_dwell_stop_s: float = 0.40
    lock_waist: bool = False
    w_land: float = 2.0
    w_clr_pos: float = 4.0
    w_clr_neg: float = 25.0
    w_cont: float = 1.5
    p_feasible_floor: float = 0.35
    dyn_speed_thresh_mps: float = 0.08
    dyn_horizon_steps: int = 2
    static_horizon_steps: int = 3
    esdf_push_iters: int = 4
    esdf_push_step_max_m: float = 0.06
    terminal_dist_tol_m: float = 0.12
    terminal_s_tol_m: float = 0.12
    terminal_yaw_tol_rad: float = math.radians(10.0)
    stationary_yaw_tol_rad: float = math.radians(6.0)
    cursor_search_ahead_m: float = 1.80
    obs_safety_margin_m: float = 0.04


@dataclass
class EgoPathPlanDiagnostics:
    """Structured per-step diagnostics matching ``HybridPlanDiagnostics``."""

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
# Pure-NumPy Helpers
# ---------------------------------------------------------------------------


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(x, hi))


def _wrap_pi(a: float) -> float:
    return math.remainder(a, _TWO_PI)


def _clamp_u1_scalar(mode: int, dx: float, dy: float, yaw: float) -> tuple[float, float, float]:
    """Allocation-free scalar mirror of ``clamp_u1_local_np``."""
    yaw = math.remainder(yaw, _TWO_PI)
    if mode == MODE_DS_STOP:
        return dx, dy, yaw
    sign_y = 1.0 if mode == MODE_LEFT_SWING else -1.0
    dx = max(-G1_MAX_DX_BWD, min(dx, G1_MAX_DX_FWD))
    dy_out = max(G1_MIN_LATERAL_Y, min(sign_y * dy, G1_MAX_LATERAL_Y))
    yaw = sign_y * max(-G1_MAX_DPSI_INWARD, min(sign_y * yaw, G1_MAX_DPSI_OUTWARD))

    c_y = math.cos(yaw)
    s_signed = sign_y * math.sin(yaw)
    lat_rev = c_y * dy_out - s_signed * dx
    if lat_rev < G1_MIN_ANTI_CROSSOVER_Y:
        deficit = _REV_TARGET - lat_rev
        dy_cand = dy_out + deficit * c_y
        dx_cand = dx - deficit * s_signed
        if dy_cand > G1_MAX_LATERAL_Y:
            dy_cand = G1_MAX_LATERAL_Y
            if abs(s_signed) > 1e-12:
                dx_cand = (c_y * dy_cand - _REV_TARGET) / s_signed
        elif dx_cand < -G1_MAX_DX_BWD:
            dx_cand = -G1_MAX_DX_BWD
            dy_cand = (_REV_TARGET + s_signed * dx_cand) / c_y
        elif dx_cand > G1_MAX_DX_FWD:
            dx_cand = G1_MAX_DX_FWD
            dy_cand = (_REV_TARGET + s_signed * dx_cand) / c_y
        dx = max(-G1_MAX_DX_BWD, min(dx_cand, G1_MAX_DX_FWD))
        dy_out = max(G1_MIN_LATERAL_Y, min(dy_cand, G1_MAX_LATERAL_Y))

    dx_lim = G1_MAX_DX_FWD if dx >= 0.0 else G1_MAX_DX_BWD
    dy_off = dy_out - G1_NOMINAL_STANCE_WIDTH
    ell = (dx / dx_lim) ** 2 + (dy_off / 0.16) ** 2 + (yaw / 0.52) ** 2
    if ell > G1_ELLIPSOID_LIMIT:
        scale = math.sqrt(G1_ELLIPSOID_LIMIT / ell) * (1.0 - 1e-12)
        dx *= scale
        dy_out = G1_NOMINAL_STANCE_WIDTH + dy_off * scale
        yaw *= scale
        c_y = math.cos(yaw)
        s_signed = sign_y * math.sin(yaw)

    if c_y * dy_out - s_signed * dx < G1_MIN_ANTI_CROSSOVER_Y:
        if dy_out < G1_NOMINAL_STANCE_WIDTH:
            dy_need = (_REV_TARGET + s_signed * dx) / c_y
            dy_out = min(G1_NOMINAL_STANCE_WIDTH, max(dy_out, dy_need))
        if c_y * dy_out - s_signed * dx < G1_MIN_ANTI_CROSSOVER_Y and abs(s_signed) > 1e-12:
            dx = max(-G1_MAX_DX_BWD, min((c_y * dy_out - _REV_TARGET) / s_signed, G1_MAX_DX_FWD))

    return dx, sign_y * dy_out, yaw


def _encode_g_step_local_fast(
    mode: int,
    u1x: float,
    u1y: float,
    u1z: float,
    u1_yaw: float,
    phi: float,
    t_rem: float,
    has_u2: bool,
    u2x: float,
    u2y: float,
    u2z: float,
    u2_yaw: float,
    stop_flag_2: float,
) -> np.ndarray:
    """Fast scalar 17-D ``g_step`` encoder matching ``encode_g_step_local_np``."""
    g = np.zeros(FOOTSTEP_CMD_DIM, dtype=np.float64)
    mv = memoryview(g)
    mv[mode] = 1.0
    mv[3] = u1x
    mv[4] = u1y
    mv[5] = u1z
    mv[6] = math.cos(u1_yaw)
    mv[7] = math.sin(u1_yaw)
    phi_c = max(0.0, min(phi, 1.0))
    mv[8] = math.sin(math.pi * phi_c)
    mv[9] = math.cos(math.pi * phi_c)
    mv[10] = max(0.0, t_rem)
    if has_u2:
        mv[11] = u2x
        mv[12] = u2y
        mv[13] = u2z
        mv[14] = math.cos(u2_yaw)
        mv[15] = math.sin(u2_yaw)
    else:
        mv[12] = -G1_NOMINAL_STANCE_WIDTH if mode == MODE_LEFT_SWING else G1_NOMINAL_STANCE_WIDTH
        mv[14] = 1.0
    mv[16] = 1.0 if stop_flag_2 >= 0.5 else 0.0
    return g


def _encode_history_fast(
    steps: Sequence[FootstepTarget],
    st_x: float,
    st_y: float,
    psis: float,
    swing_foot: int,
    out_buf: np.ndarray,
    out_mv: memoryview,
) -> np.ndarray:
    """Allocation-free mirror of ``PlanKStep.encode_history`` into ``out_buf`` (28,)."""
    out_buf.fill(0.0)
    cx, cy, cyaw = st_x, st_y, psis
    n = min(4, len(steps))
    rem = math.remainder
    cos = math.cos
    sin = math.sin
    for k in range(n):
        step = steps[k]
        if step.foot != (swing_foot if k % 2 == 0 else 1 - swing_foot):
            break
        sp = step.pos
        sx, sy, syaw = float(sp[0]), float(sp[1]), float(step.yaw)
        dx, dy = sx - cx, sy - cy
        c_y, s_y = cos(cyaw), sin(cyaw)
        ang = rem(syaw - cyaw, _TWO_PI)
        b = 6 * k
        out_mv[b] = c_y * dx + s_y * dy
        out_mv[b + 1] = -s_y * dx + c_y * dy
        out_mv[b + 2] = cos(ang)
        out_mv[b + 3] = sin(ang)
        out_mv[b + 4] = step.step_duration
        out_mv[b + 5] = 1.0 if step.is_stop else 0.0
        out_mv[24 + k] = 1.0
        cx, cy, cyaw = sx, sy, syaw
    return out_buf


def _esdf_sample_fast(
    esdf: DualESDF,
    qx: float,
    qy: float,
    st_x: float,
    st_y: float,
    c_st: float,
    s_st: float,
    *,
    body: bool,
) -> tuple[float, float, float]:
    """Exact allocation-free scalar mirror of ``DualESDF.sample`` returning ``(dist, gx, gy)``."""
    ox, oy = esdf.origin
    inv_res = 1.0 / esdf.resolution
    dx, dy = qx - st_x, qy - st_y
    fi = (c_st * dx + s_st * dy - ox) * inv_res - 0.5
    fj = (-s_st * dx + c_st * dy - oy) * inv_res - 0.5
    field = esdf.body_m if body else esdf.foot_m
    nx, ny = field.shape
    if fi < -0.5 or fj < -0.5 or fi >= nx - 0.5 or fj >= ny - 0.5:
        return 1.0, 0.0, 0.0
    ci = max(0.0, min(fi, nx - 1.0))
    cj = max(0.0, min(fj, ny - 1.0))
    ii = min(int(ci), nx - 2)
    jj = min(int(cj), ny - 2)
    u, v = ci - ii, cj - jj
    a = float(field[ii, jj])
    b = float(field[ii + 1, jj])
    cv = float(field[ii, jj + 1])
    d = float(field[ii + 1, jj + 1])
    du = (1.0 - v) * (b - a) + v * (d - cv)
    dv = (1.0 - u) * (cv - a) + u * (d - b)
    dist = (1.0 - u) * ((1.0 - v) * a + v * cv) + u * ((1.0 - v) * b + v * d)
    return dist, (c_st * du - s_st * dv) * inv_res, (s_st * du + c_st * dv) * inv_res


def _esdf_clearance_fast(
    esdf: DualESDF,
    xs: Sequence[float],
    ys: Sequence[float],
    st_x: float,
    st_y: float,
    c_st: float,
    s_st: float,
    start_idx: int = 0,
    sw_x: float | None = None,
    sw_y: float | None = None,
) -> float:
    """Allocation-free 1D-memoryview scalar DualESDF clearance (foot + body + swing-arc)."""
    ox, oy = esdf.origin
    inv_res = 1.0 / esdf.resolution
    fm_a, bm_a = esdf.foot_m, esdf.body_m
    nxf, nyf = fm_a.shape
    nxb, nyb = bm_a.shape
    fm = memoryview(fm_a.ravel())
    bm = memoryview(bm_a.ravel())
    nxf1, nyf1, nxf2, nyf2 = nxf - 1.0, nyf - 1.0, nxf - 2, nyf - 2
    nxf_hi, nyf_hi = nxf - 0.5, nyf - 0.5
    nxb1, nyb1, nxb2, nyb2 = nxb - 1.0, nyb - 1.0, nxb - 2, nyb - 2
    nxb_hi, nyb_hi = nxb - 0.5, nyb - 0.5
    r_foot = esdf.radius(False)
    r_body = esdf.radius(True)
    r_sw = _SWING_MID_FOOT_RADIUS + esdf.margin
    c_ir, s_ir = c_st * inv_res, s_st * inv_res
    ox_off, oy_off = ox * inv_res + 0.5, oy * inv_res + 0.5
    minimum = 1.0
    prev_st_x, prev_st_y = st_x, st_y
    prev_sw_x, prev_sw_y = sw_x, sw_y
    for k in range(len(xs)):
        lx, ly = xs[k], ys[k]
        if k >= start_idx:
            # 1. Landing foot at (lx, ly)
            dx, dy = lx - st_x, ly - st_y
            fi = c_ir * dx + s_ir * dy - ox_off
            fj = -s_ir * dx + c_ir * dy - oy_off
            if -0.5 <= fi < nxf_hi and -0.5 <= fj < nyf_hi:
                ci = max(0.0, min(fi, nxf1))
                cj = max(0.0, min(fj, nyf1))
                ii = min(int(ci), nxf2)
                jj = min(int(cj), nyf2)
                u, v, base = ci - ii, cj - jj, ii * nyf + jj
                d_f = (1.0 - u) * ((1.0 - v) * fm[base] + v * fm[base + 1]) + u * (
                    (1.0 - v) * fm[base + nyf] + v * fm[base + nyf + 1]
                )
            else:
                d_f = 1.0
            minimum = min(minimum, d_f - r_foot)

            # 2. Upper-body torso midpoint at 0.5 * (prev_st + u_k)
            dx = 0.5 * (prev_st_x + lx) - st_x
            dy = 0.5 * (prev_st_y + ly) - st_y
            fi = c_ir * dx + s_ir * dy - ox_off
            fj = -s_ir * dx + c_ir * dy - oy_off
            if -0.5 <= fi < nxb_hi and -0.5 <= fj < nyb_hi:
                ci = max(0.0, min(fi, nxb1))
                cj = max(0.0, min(fj, nyb1))
                ii = min(int(ci), nxb2)
                jj = min(int(cj), nyb2)
                u, v, base = ci - ii, cj - jj, ii * nyb + jj
                d_b = (1.0 - u) * ((1.0 - v) * bm[base] + v * bm[base + 1]) + u * (
                    (1.0 - v) * bm[base + nyb] + v * bm[base + nyb + 1]
                )
            else:
                d_b = 1.0
            minimum = min(minimum, d_b - r_body)

            # 3. Swing-foot arc samples (0.50 & 0.75 along prev_sw -> u_k)
            if prev_sw_x is not None and prev_sw_y is not None:
                dx = 0.5 * (prev_sw_x + lx) - st_x
                dy = 0.5 * (prev_sw_y + ly) - st_y
                fi = c_ir * dx + s_ir * dy - ox_off
                fj = -s_ir * dx + c_ir * dy - oy_off
                if -0.5 <= fi < nxf_hi and -0.5 <= fj < nyf_hi:
                    ci = max(0.0, min(fi, nxf1))
                    cj = max(0.0, min(fj, nyf1))
                    ii = min(int(ci), nxf2)
                    jj = min(int(cj), nyf2)
                    u, v, base = ci - ii, cj - jj, ii * nyf + jj
                    d_sw = (1.0 - u) * ((1.0 - v) * fm[base] + v * fm[base + 1]) + u * (
                        (1.0 - v) * fm[base + nyf] + v * fm[base + nyf + 1]
                    )
                else:
                    d_sw = 1.0
                minimum = min(minimum, d_sw - r_sw)

                dx = 0.25 * prev_sw_x + 0.75 * lx - st_x
                dy = 0.25 * prev_sw_y + 0.75 * ly - st_y
                fi = c_ir * dx + s_ir * dy - ox_off
                fj = -s_ir * dx + c_ir * dy - oy_off
                if -0.5 <= fi < nxf_hi and -0.5 <= fj < nyf_hi:
                    ci = max(0.0, min(fi, nxf1))
                    cj = max(0.0, min(fj, nyf1))
                    ii = min(int(ci), nxf2)
                    jj = min(int(cj), nyf2)
                    u, v, base = ci - ii, cj - jj, ii * nyf + jj
                    d_sw = (1.0 - u) * ((1.0 - v) * fm[base] + v * fm[base + 1]) + u * (
                        (1.0 - v) * fm[base + nyf] + v * fm[base + nyf + 1]
                    )
                else:
                    d_sw = 1.0
                minimum = min(minimum, d_sw - r_sw)
        prev_sw_x, prev_sw_y = prev_st_x, prev_st_y
        prev_st_x, prev_st_y = lx, ly
    return minimum


def _esdf_clearance_multi_fast(
    esdf: DualESDF,
    mode_xs: Sequence[Sequence[float]],
    mode_ys: Sequence[Sequence[float]],
    n_stat: int,
    st_x: float,
    st_y: float,
    c_st: float,
    s_st: float,
    start_idx: int,
    sw_x: float,
    sw_y: float,
) -> list[float]:
    """Single-setup 1D-memoryview DualESDF clearance shared across all candidate modes."""
    ox, oy = esdf.origin
    inv_res = 1.0 / esdf.resolution
    fm_a, bm_a = esdf.foot_m, esdf.body_m
    nxf, nyf = fm_a.shape
    nxb, nyb = bm_a.shape
    fm = memoryview(fm_a.ravel())
    bm = memoryview(bm_a.ravel())
    nxf1, nyf1, nxf2, nyf2 = nxf - 1.0, nyf - 1.0, nxf - 2, nyf - 2
    nxf_hi, nyf_hi = nxf - 0.5, nyf - 0.5
    nxb1, nyb1, nxb2, nyb2 = nxb - 1.0, nyb - 1.0, nxb - 2, nyb - 2
    nxb_hi, nyb_hi = nxb - 0.5, nyb - 0.5
    r_foot = esdf.radius(False)
    r_body = esdf.radius(True)
    r_sw = _SWING_MID_FOOT_RADIUS + esdf.margin
    c_ir, s_ir = c_st * inv_res, s_st * inv_res
    ox_off, oy_off = ox * inv_res + 0.5, oy * inv_res + 0.5
    out: list[float] = []
    for m in range(len(mode_xs)):
        xs, ys = mode_xs[m], mode_ys[m]
        minimum = 1.0
        prev_st_x, prev_st_y = st_x, st_y
        prev_sw_x, prev_sw_y = sw_x, sw_y
        for k in range(n_stat):
            lx, ly = xs[k], ys[k]
            if k >= start_idx:
                dx, dy = lx - st_x, ly - st_y
                fi = c_ir * dx + s_ir * dy - ox_off
                fj = -s_ir * dx + c_ir * dy - oy_off
                if -0.5 <= fi < nxf_hi and -0.5 <= fj < nyf_hi:
                    ci = 0.0 if fi < 0.0 else (nxf1 if fi > nxf1 else fi)
                    cj = 0.0 if fj < 0.0 else (nyf1 if fj > nyf1 else fj)
                    ii, jj = int(ci), int(cj)
                    if ii > nxf2:
                        ii = nxf2
                    if jj > nyf2:
                        jj = nyf2
                    u, v, base = ci - ii, cj - jj, ii * nyf + jj
                    d = (1.0 - u) * ((1.0 - v) * fm[base] + v * fm[base + 1]) + u * (
                        (1.0 - v) * fm[base + nyf] + v * fm[base + nyf + 1]
                    ) - r_foot
                else:
                    d = 1.0 - r_foot
                if d < minimum:
                    minimum = d

                dx = 0.5 * (prev_st_x + lx) - st_x
                dy = 0.5 * (prev_st_y + ly) - st_y
                fi = c_ir * dx + s_ir * dy - ox_off
                fj = -s_ir * dx + c_ir * dy - oy_off
                if -0.5 <= fi < nxb_hi and -0.5 <= fj < nyb_hi:
                    ci = 0.0 if fi < 0.0 else (nxb1 if fi > nxb1 else fi)
                    cj = 0.0 if fj < 0.0 else (nyb1 if fj > nyb1 else fj)
                    ii, jj = int(ci), int(cj)
                    if ii > nxb2:
                        ii = nxb2
                    if jj > nyb2:
                        jj = nyb2
                    u, v, base = ci - ii, cj - jj, ii * nyb + jj
                    d = (1.0 - u) * ((1.0 - v) * bm[base] + v * bm[base + 1]) + u * (
                        (1.0 - v) * bm[base + nyb] + v * bm[base + nyb + 1]
                    ) - r_body
                else:
                    d = 1.0 - r_body
                if d < minimum:
                    minimum = d

                dx = 0.5 * (prev_sw_x + lx) - st_x
                dy = 0.5 * (prev_sw_y + ly) - st_y
                fi = c_ir * dx + s_ir * dy - ox_off
                fj = -s_ir * dx + c_ir * dy - oy_off
                if -0.5 <= fi < nxf_hi and -0.5 <= fj < nyf_hi:
                    ci = 0.0 if fi < 0.0 else (nxf1 if fi > nxf1 else fi)
                    cj = 0.0 if fj < 0.0 else (nyf1 if fj > nyf1 else fj)
                    ii, jj = int(ci), int(cj)
                    if ii > nxf2:
                        ii = nxf2
                    if jj > nyf2:
                        jj = nyf2
                    u, v, base = ci - ii, cj - jj, ii * nyf + jj
                    d = (1.0 - u) * ((1.0 - v) * fm[base] + v * fm[base + 1]) + u * (
                        (1.0 - v) * fm[base + nyf] + v * fm[base + nyf + 1]
                    ) - r_sw
                else:
                    d = 1.0 - r_sw
                if d < minimum:
                    minimum = d

                dx = 0.25 * prev_sw_x + 0.75 * lx - st_x
                dy = 0.25 * prev_sw_y + 0.75 * ly - st_y
                fi = c_ir * dx + s_ir * dy - ox_off
                fj = -s_ir * dx + c_ir * dy - oy_off
                if -0.5 <= fi < nxf_hi and -0.5 <= fj < nyf_hi:
                    ci = 0.0 if fi < 0.0 else (nxf1 if fi > nxf1 else fi)
                    cj = 0.0 if fj < 0.0 else (nyf1 if fj > nyf1 else fj)
                    ii, jj = int(ci), int(cj)
                    if ii > nxf2:
                        ii = nxf2
                    if jj > nyf2:
                        jj = nyf2
                    u, v, base = ci - ii, cj - jj, ii * nyf + jj
                    d = (1.0 - u) * ((1.0 - v) * fm[base] + v * fm[base + 1]) + u * (
                        (1.0 - v) * fm[base + nyf] + v * fm[base + nyf + 1]
                    ) - r_sw
                else:
                    d = 1.0 - r_sw
                if d < minimum:
                    minimum = d
            prev_sw_x, prev_sw_y = prev_st_x, prev_st_y
            prev_st_x, prev_st_y = lx, ly
        out.append(minimum)
    return out


def _project_cursor_list(
    qx: float, qy: float, s_l: list[float], x_l: list[float], y_l: list[float], s_lo: float, s_hi: float
) -> tuple[float, float]:
    """Allocation-free ``bisect`` cursor projection over cached Python float lists."""
    k = len(s_l)
    s0, s_end = s_l[0], s_l[-1]
    lo = s0 if s_lo < s0 else (s_end if s_lo > s_end else s_lo)
    hi = s0 if s_hi < s0 else (s_end if s_hi > s_end else s_hi)
    if hi < lo:
        hi = lo
    if k == 1 or s_end <= s0:
        return lo, math.hypot(qx - x_l[0], qy - y_l[0])
    i_lo = bisect.bisect_left(s_l, lo) - 1
    if i_lo < 0:
        i_lo = 0
    i_hi = bisect.bisect_right(s_l, hi)
    if i_hi > k - 2:
        i_hi = k - 2
    best_d2 = float("inf")
    best_s = lo
    for i in range(i_lo, i_hi + 1):
        sa, sb = s_l[i], s_l[i + 1]
        if sb < lo or sa > hi:
            continue
        ds = sb - sa
        if ds > 1e-12:
            t_lo = 0.0 if lo <= sa else (1.0 if lo >= sb else (lo - sa) / ds)
            t_hi = 0.0 if hi <= sa else (1.0 if hi >= sb else (hi - sa) / ds)
        else:
            t_lo = t_hi = 0.0
        ax, ay = x_l[i], y_l[i]
        abx, aby = x_l[i + 1] - ax, y_l[i + 1] - ay
        ab_sq = abx * abx + aby * aby
        if ab_sq > 1e-12:
            t = ((qx - ax) * abx + (qy - ay) * aby) / ab_sq
            if t < t_lo:
                t = t_lo
            elif t > t_hi:
                t = t_hi
        else:
            t = t_lo
        dx = qx - (ax + t * abx)
        dy = qy - (ay + t * aby)
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_s = sa + t * ds
    if best_s < lo:
        best_s = lo
    elif best_s > hi:
        best_s = hi
    return best_s, math.sqrt(best_d2) if best_d2 > 0.0 else 0.0


def _resample_ref_5d_list(
    s_l: list[float],
    x_l: list[float],
    y_l: list[float],
    p_l: list[float],
    st_x: float,
    st_y: float,
    psis: float,
    s_cursor: float,
    is_terminal: bool,
    out_buf: np.ndarray,
    out_mv: memoryview,
) -> np.ndarray:
    """Fast ``(12, 5)`` float32 path resampling over cached Python float lists into ``out_buf``."""
    k = len(s_l)
    s_start, s_end = s_l[0], s_l[-1]
    c_st, s_st = math.cos(psis), math.sin(psis)
    term_val = 1.0 if is_terminal else 0.0
    hi = 1 if k > 1 else 0
    if k > 1:
        sc0 = s_start if s_cursor < s_start else (s_end if s_cursor > s_end else s_cursor)
        hi = bisect.bisect_right(s_l, sc0)
        if hi < 1:
            hi = 1
        elif hi > k - 1:
            hi = k - 1
    end_x, end_y, end_p, s_end_eps = x_l[-1], y_l[-1], p_l[-1], s_end - 1e-5
    rem, cos, sin = math.remainder, math.cos, math.sin
    for i in range(EGO_PATH_NUM_WAYPOINTS):
        sq = s_cursor + i * _REF_STEP_S
        if k == 1 or sq >= s_end_eps:
            xw, yw, psiw, tv = end_x, end_y, end_p, term_val
        else:
            sc = s_start if sq < s_start else sq
            while hi < k - 1 and s_l[hi] <= sc:
                hi += 1
            lo = hi - 1
            sa = s_l[lo]
            ds = s_l[hi] - sa
            if ds > 1e-12:
                a = (sc - sa) / ds
                if a < 0.0:
                    a = 0.0
                elif a > 1.0:
                    a = 1.0
            else:
                a = 0.0
            ax, ay = x_l[lo], y_l[lo]
            xw = ax + a * (x_l[hi] - ax)
            yw = ay + a * (y_l[hi] - ay)
            p0 = p_l[lo]
            psiw = p0 + a * rem(p_l[hi] - p0, _TWO_PI)
            tv = 0.0
        dxw, dyw = xw - st_x, yw - st_y
        pl = rem(psiw - psis, _TWO_PI)
        b = i * 5
        out_mv[b] = c_st * dxw + s_st * dyw
        out_mv[b + 1] = -s_st * dxw + c_st * dyw
        out_mv[b + 2] = cos(pl)
        out_mv[b + 3] = sin(pl)
        out_mv[b + 4] = tv
    return out_buf


def _eval_se2_path_yaw_list(s_l: list[float], p_l: list[float], s_q: float) -> float:
    k = len(s_l)
    if k == 1:
        return p_l[0]
    sc = max(s_l[0], min(s_q, s_l[-1]))
    hi = min(k - 1, max(1, bisect.bisect_right(s_l, sc)))
    lo = hi - 1
    ds = s_l[hi] - s_l[lo]
    alpha = max(0.0, min((sc - s_l[lo]) / ds, 1.0)) if ds > 1e-12 else 0.0
    p0 = p_l[lo]
    return math.remainder(p0 + alpha * math.remainder(p_l[hi] - p0, _TWO_PI), _TWO_PI)


def _project_cursor_fast(qx: float, qy: float, path: SE2Path, s_lo: float, s_hi: float) -> tuple[float, float]:
    """Exact allocation-free cursor projection onto ``path`` within ``[s_lo, s_hi]``."""
    assert path.s is not None
    s = path.s
    pts = path.xy
    k = int(pts.shape[0])
    s0, s_end = float(s[0]), float(s[-1])
    lo = _clip(s_lo, s0, s_end)
    hi = max(lo, _clip(s_hi, s0, s_end))
    if k == 1 or s_end <= s0:
        return lo, math.hypot(qx - float(pts[0, 0]), qy - float(pts[0, 1]))

    i_lo = max(0, int(np.searchsorted(s, lo, side="left")) - 1)
    i_hi = min(k - 2, int(np.searchsorted(s, hi, side="right")))
    best_d2 = float("inf")
    best_s = lo
    for i in range(i_lo, i_hi + 1):
        sa, sb = float(s[i]), float(s[i + 1])
        if sb < lo or sa > hi:
            continue
        ds = sb - sa
        if ds > 1e-12:
            t_lo = _clip((lo - sa) / ds, 0.0, 1.0)
            t_hi = _clip((hi - sa) / ds, 0.0, 1.0)
        else:
            t_lo = t_hi = 0.0
        ax, ay = float(pts[i, 0]), float(pts[i, 1])
        abx, aby = float(pts[i + 1, 0]) - ax, float(pts[i + 1, 1]) - ay
        ab_sq = abx * abx + aby * aby
        t_raw = ((qx - ax) * abx + (qy - ay) * aby) / ab_sq if ab_sq > 1e-12 else t_lo
        t = _clip(t_raw, t_lo, t_hi)
        dx = qx - (ax + t * abx)
        dy = qy - (ay + t * aby)
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_s = sa + t * ds
    return _clip(best_s, lo, hi), math.sqrt(max(0.0, best_d2))


def _resample_ref_5d_fast(
    path: SE2Path | None,
    st_x: float,
    st_y: float,
    psis: float,
    s_cursor: float,
    is_stop_req: bool,
    mid_xy: np.ndarray,
    mid_yaw: float,
    is_terminal: bool,
) -> np.ndarray:
    """Fast scalar ``(12, 5)`` float32 mirror of ``resample_ref_path_5d_np``."""
    n = EGO_PATH_NUM_WAYPOINTS
    out = np.empty((n, 5), dtype=np.float32)
    c_st, s_st = math.cos(psis), math.sin(psis)
    if is_stop_req or path is None:
        dx = float(mid_xy[0]) - st_x
        dy = float(mid_xy[1]) - st_y
        psi_r = mid_yaw - psis
        psi_s = math.atan2(math.sin(psi_r), math.cos(psi_r))
        out[:, 0] = c_st * dx + s_st * dy
        out[:, 1] = -s_st * dx + c_st * dy
        out[:, 2] = math.cos(psi_s)
        out[:, 3] = math.sin(psi_s)
        out[:, 4] = 1.0
        return out

    assert path.s is not None
    s = path.s
    pts = path.xy
    psi = path.psi
    k = int(pts.shape[0])
    s_start, s_end = float(s[0]), float(s[-1])
    step_s = EGO_PATH_LOOKAHEAD_M / float(n - 1)
    term_val = 1.0 if is_terminal else 0.0
    hi = 1 if k > 1 else 0
    if k > 1:
        sc0 = _clip(s_cursor, s_start, s_end)
        hi = min(k - 1, max(1, int(np.searchsorted(s, sc0, side="right"))))
    for i in range(n):
        sq = s_cursor + i * step_s
        if k == 1 or sq >= s_end - 1e-5:
            xw, yw, psiw = float(pts[-1, 0]), float(pts[-1, 1]), float(psi[-1])
            tv = term_val
        else:
            sc = max(sq, s_start)
            while hi < k - 1 and float(s[hi]) <= sc:
                hi += 1
            lo = hi - 1
            sa = float(s[lo])
            ds = float(s[hi]) - sa
            a = _clip((sc - sa) / ds, 0.0, 1.0) if ds > 1e-12 else 0.0
            ax, ay = float(pts[lo, 0]), float(pts[lo, 1])
            xw = ax + a * (float(pts[hi, 0]) - ax)
            yw = ay + a * (float(pts[hi, 1]) - ay)
            p0 = float(psi[lo])
            dp_r = float(psi[hi]) - p0
            psiw = p0 + a * math.atan2(math.sin(dp_r), math.cos(dp_r))
            tv = 0.0
        dxw, dyw = xw - st_x, yw - st_y
        pr = psiw - psis
        pl = math.atan2(math.sin(pr), math.cos(pr))
        out[i, 0] = c_st * dxw + s_st * dyw
        out[i, 1] = -s_st * dxw + c_st * dyw
        out[i, 2] = math.cos(pl)
        out[i, 3] = math.sin(pl)
        out[i, 4] = tv
    return out


def _as_pos3(p: Sequence[float] | np.ndarray, default_z: float = 0.0) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64).reshape(-1)
    if arr.size == 2:
        return np.array([float(arr[0]), float(arr[1]), float(default_z)], dtype=np.float64)
    if arr.size >= 3:
        return np.array([float(arr[0]), float(arr[1]), float(arr[2])], dtype=np.float64)
    raise ValueError(f"Expected 2D or 3D position, got shape {arr.shape}.")


def _coerce_se2_path(path: SE2Path | np.ndarray) -> SE2Path:
    if isinstance(path, SE2Path):
        return path
    arr = np.asarray(path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected SE2Path or 2D array (K, 2..5), got shape {arr.shape}.")
    if arr.shape[1] in (4, 5):
        return SE2Path.from_array(arr)
    if arr.shape[1] == 3:
        return SE2Path(xy=arr[:, 0:2], psi=arr[:, 2], v_ref=np.zeros((arr.shape[0],), dtype=np.float64))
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
        return SE2Path(xy=arr, psi=psi, v_ref=np.zeros((k,), dtype=np.float64))
    raise ValueError(f"Unsupported path array column count {arr.shape[1]}; expected 2..5.")


def _eval_se2_path_yaw_at_s(path: SE2Path, s_q: float) -> float:
    assert path.s is not None
    s = path.s
    k = len(path)
    if k == 1:
        return float(path.psi[0])
    sc = _clip(s_q, float(s[0]), float(s[-1]))
    hi = min(k - 1, max(1, int(np.searchsorted(s, sc, side="right"))))
    lo = hi - 1
    ds = float(s[hi] - s[lo])
    alpha = _clip((sc - float(s[lo])) / ds, 0.0, 1.0) if ds > 1e-12 else 0.0
    dp_raw = float(path.psi[hi]) - float(path.psi[lo])
    dp = math.atan2(math.sin(dp_raw), math.cos(dp_raw))
    raw = float(path.psi[lo]) + alpha * dp
    return math.atan2(math.sin(raw), math.cos(raw))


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


def _anchor_landability_obs_core_ds_exit_np(
    obs_core_l: np.ndarray, first_swing_is_left: bool, t1_dur: float
) -> np.ndarray:
    """Re-anchor 29-D ``obs_state_core`` from ``MODE_DS_STOP`` ``F_L`` into the active exit stance frame."""
    core = np.array(obs_core_l, dtype=np.float32, copy=True)
    core[0] = np.float32(1.0 if first_swing_is_left else 0.0)
    core[1] = np.float32(0.0 if first_swing_is_left else 1.0)
    core[2] = np.float32(0.0)
    core[3] = np.float32(0.0)
    core[4] = np.float32(1.0)
    core[5] = np.float32(float(np.clip(t1_dur, G1_STEP_T_MIN, G1_STEP_T_MAX)))
    if not first_swing_is_left:
        return core
    rx, ry, rz = float(core[6]), float(core[7]), float(core[8])
    cr_raw, sr_raw = float(core[9]), float(core[10])
    rn = math.hypot(cr_raw, sr_raw)
    cr, sr = (cr_raw / rn, sr_raw / rn) if rn > 1e-6 else (1.0, 0.0)
    core[6] = np.float32(-(cr * rx + sr * ry))
    core[7] = np.float32(-(-sr * rx + cr * ry))
    core[8] = np.float32(-rz)
    core[9], core[10] = np.float32(cr), np.float32(-sr)
    core[11:14] = np.float32(0.0)
    dpx, dpy = float(core[14]) - rx, float(core[15]) - ry
    core[14], core[15] = np.float32(cr * dpx + sr * dpy), np.float32(-sr * dpx + cr * dpy)
    core[16] = np.float32(float(core[16]) - rz)
    cp, sp = float(core[17]), float(core[18])
    core[17], core[18] = np.float32(cp * cr + sp * sr), np.float32(sp * cr - cp * sr)
    vx, vy = float(core[19]), float(core[20])
    core[19], core[20] = np.float32(cr * vx + sr * vy), np.float32(-sr * vx + cr * vy)
    dxx, dxy = float(core[21]) - rx, float(core[22]) - ry
    core[21], core[22] = np.float32(cr * dxx + sr * dxy), np.float32(-sr * dxx + cr * dxy)
    return core


def _pack_tube(ob: DynamicObstacleTube) -> _PackedObs:
    return (
        float(ob.pos_xy[0]),
        float(ob.pos_xy[1]),
        float(ob.vel_xy[0]),
        float(ob.vel_xy[1]),
        float(ob.radius),
        float(ob.sigma_v),
        float(ob.t0),
        float(ob.height) > G1_LOW_OBS_HEIGHT_MAX,
    )


def _dual_envelope_tubes_packed(
    xs: Sequence[float],
    ys: Sequence[float],
    tks: Sequence[float],
    ds_durs: Sequence[float],
    st_x: float,
    st_y: float,
    packed_obs: Sequence[_PackedObs],
    *,
    t_now: float,
    phi: float,
    margin: float = 0.0,
    start_idx: int = 0,
    sw_x: float | None = None,
    sw_y: float | None = None,
) -> float:
    """Fast O(N_obs * K) dual-envelope + swing-arc clearance over pre-unpacked obstacle tuples."""
    if not packed_obs or not xs:
        return 10.0
    min_clr = 10.0
    prev_st_x, prev_st_y = st_x, st_y
    prev_sw_x, prev_sw_y = sw_x, sw_y
    t_acc = float(t_now)
    rf_off = float(margin) + G1_FOOT_COLLISION_RADIUS
    rb_off = float(margin) + G1_UPPER_BODY_RADIUS
    rs_off = float(margin) + _SWING_MID_FOOT_RADIUS
    hypot = math.hypot
    for k in range(len(xs)):
        tk = float(tks[k])
        dt_sw = (1.0 - phi) * tk if k == 0 else tk
        if k == 0 and dt_sw < 0.02:
            dt_sw = 0.02
        t_td = t_acc + dt_sw
        t_mid = t_acc + 0.5 * dt_sw
        t_q3 = t_acc + 0.75 * dt_sw
        lx, ly = float(xs[k]), float(ys[k])
        if k >= start_idx:
            mx, my = 0.5 * (prev_st_x + lx), 0.5 * (prev_st_y + ly)
            has_sw = prev_sw_x is not None and prev_sw_y is not None
            sw_mx = 0.5 * (prev_sw_x + lx) if has_sw else 0.0
            sw_my = 0.5 * (prev_sw_y + ly) if has_sw else 0.0
            sw_q3x = 0.25 * prev_sw_x + 0.75 * lx if has_sw else 0.0
            sw_q3y = 0.25 * prev_sw_y + 0.75 * ly if has_sw else 0.0
            for ox0, oy0, vx, vy, rad, sig_v, t0, is_tall in packed_obs:
                dt_ob = t_td - t0
                if dt_ob < 0.0:
                    dt_ob = 0.0
                cx = ox0 + vx * dt_ob
                cy = oy0 + vy * dt_ob
                r_base = rad + sig_v * dt_ob
                d = hypot(lx - cx, ly - cy) - (r_base + rf_off)
                if d < min_clr:
                    min_clr = d
                if is_tall:
                    d = hypot(mx - cx, my - cy) - (r_base + rb_off)
                    if d < min_clr:
                        min_clr = d
                if has_sw:
                    dt_m = t_mid - t0
                    if dt_m < 0.0:
                        dt_m = 0.0
                    d = hypot(sw_mx - (ox0 + vx * dt_m), sw_my - (oy0 + vy * dt_m)) - (rad + sig_v * dt_m + rs_off)
                    if d < min_clr:
                        min_clr = d
                    dt_q = t_q3 - t0
                    if dt_q < 0.0:
                        dt_q = 0.0
                    d = hypot(sw_q3x - (ox0 + vx * dt_q), sw_q3y - (oy0 + vy * dt_q)) - (rad + sig_v * dt_q + rs_off)
                    if d < min_clr:
                        min_clr = d
        ds_k = float(ds_durs[k])
        t_acc = t_td + (ds_k if ds_k > 0.0 else 0.0)
        prev_sw_x, prev_sw_y = prev_st_x, prev_st_y
        prev_st_x, prev_st_y = lx, ly
    return min_clr


def _dual_envelope_tubes_clearance(
    xs: Sequence[float],
    ys: Sequence[float],
    tks: Sequence[float],
    ds_durs: Sequence[float],
    st_x: float,
    st_y: float,
    obstacles: Sequence[DynamicObstacleTube],
    *,
    t_now: float,
    phi: float,
    margin: float = 0.0,
    start_idx: int = 0,
    sw_x: float | None = None,
    sw_y: float | None = None,
) -> float:
    """Fast O(N_obs * K) dual-envelope + swing-arc midpoint clearance."""
    if not obstacles or not xs:
        return 10.0
    return _dual_envelope_tubes_packed(
        xs, ys, tks, ds_durs, st_x, st_y, [_pack_tube(ob) for ob in obstacles],
        t_now=t_now, phi=phi, margin=margin, start_idx=start_idx, sw_x=sw_x, sw_y=sw_y,
    )


# ---------------------------------------------------------------------------
# Thin Ego-Vision Path-Conditioned Footstep Planner
# ---------------------------------------------------------------------------


class EgoPathFootstepPlanner:
    """Thin pure-NumPy ego-vision path-conditioned footstep planner (zero QP, zero A*)."""

    accepts_hybrid_state: bool = True

    def __init__(
        self,
        teacher: EgoSampler,
        *,
        landability: NumpyLandabilityHead | None = None,
        cfg: EgoPathPlannerCfg | Any | None = None,
        **cfg_overrides: Any,
    ) -> None:
        valid_fields = set(EgoPathPlannerCfg.__dataclass_fields__.keys())
        if isinstance(cfg, EgoPathPlannerCfg):
            base_cfg = replace(cfg)
        elif cfg is not None:
            copied = {k: getattr(cfg, k) for k in valid_fields if hasattr(cfg, k)}
            base_cfg = EgoPathPlannerCfg(**copied)
        else:
            base_cfg = EgoPathPlannerCfg()
        known = {k: v for k, v in cfg_overrides.items() if k in valid_fields}
        if known:
            base_cfg = replace(base_cfg, **known)

        self.cfg: EgoPathPlannerCfg = base_cfg
        self.teacher: EgoSampler = teacher
        self.landability: NumpyLandabilityHead | None = landability
        self.teacher_trace: list[dict[str, Any]] = []
        self._perception_provider: Any | None = None
        self._manual_perception: bool = False
        self._land_buf: np.ndarray = np.zeros((SAMPLER_NUM_MODES, LANDABILITY_INPUT_DIM), dtype=np.float32)
        self._obs40_buf: np.ndarray = np.zeros(SAMPLER_OBS_STATE_DIM + SAMPLER_CONTACT_XI_DIM, dtype=np.float32)
        self._obs34_view: np.ndarray = self._obs40_buf[:SAMPLER_OBS_STATE_DIM]
        self._obs40_mv: memoryview = memoryview(self._obs40_buf)
        self._obs_core_buf: np.ndarray = np.zeros(LANDABILITY_OBS_CORE_DIM, dtype=np.float32)
        self._hist_buf: np.ndarray = np.zeros(28, dtype=np.float32)
        self._hist_mv: memoryview = memoryview(self._hist_buf)
        self._ref_buf: np.ndarray = np.empty((EGO_PATH_NUM_WAYPOINTS, 5), dtype=np.float32)
        self._ref_mv: memoryview = memoryview(self._ref_buf.ravel())
        self._zero_delta_f32: np.ndarray = np.zeros(3, dtype=np.float32)

        self._path: SE2Path | None = None
        self._path_cache_ref: SE2Path | None = None
        self._path_is_stationary: bool = False
        self._path_s_start: float = 0.0
        self._path_s_end: float = 0.0
        self._path_total_length: float = 0.0
        self._path_s_list: list[float] = []
        self._path_x_list: list[float] = []
        self._path_y_list: list[float] = []
        self._path_psi_list: list[float] = []
        self._path_expire_t: float | None = None
        self._stop_req: bool = False
        self._path_is_terminal: bool = True
        self._obstacles: list[DynamicObstacleTube] = []
        self._dyn_obstacles: list[DynamicObstacleTube] = []
        self._dyn_obs_packed: list[_PackedObs] = []
        self._static_obs_packed: list[_PackedObs] = []
        self._teacher_hidden: np.ndarray = np.zeros(EGO_HIDDEN_DIM, dtype=np.float32)
        self._teacher_grid: np.ndarray = np.zeros((4, 64, 64), dtype=np.float32)
        self._teacher_grid[2] = 1.0
        self._teacher_esdf: DualESDF | None = None
        self._teacher_start: tuple[DecodedSamplerOutput, np.ndarray, float, bool] | None = None
        self._last_diagnostics: EgoPathPlanDiagnostics | None = None
        self.reset_runtime_state()

    @classmethod
    def from_npz(
        cls,
        teacher_npz: str | Path,
        *,
        landability_npz: str | Path | None = None,
        cfg: EgoPathPlannerCfg | Any | None = None,
        **cfg_overrides: Any,
    ) -> EgoPathFootstepPlanner:
        """Load schema=2 ``NumpyEgoFootstepSampler`` and optional ``NumpyLandabilityHead``."""
        teacher = NumpyEgoFootstepSampler.load_npz(teacher_npz)
        landability: NumpyLandabilityHead | None = None
        if landability_npz is not None:
            l_str = str(landability_npz).strip()
            if l_str and l_str.lower() != "none":
                landability = NumpyLandabilityHead.load_npz(l_str)
        return cls(teacher=teacher, landability=landability, cfg=cfg, **cfg_overrides)

    # ------------------------------------------------------------------ Properties & Lifecycle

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
    def last_diagnostics(self) -> EgoPathPlanDiagnostics | None:
        return self._last_diagnostics

    @property
    def in_ds_stop(self) -> bool:
        return bool(self._in_ds_stop)

    def stop(self) -> None:
        """No-op deterministic teardown (no background threads)."""

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def reset_diagnostics(self) -> None:
        self._last_diagnostics = None
        self._diag_total_calls: int = 0
        self._diag_replan_calls: int = 0
        self._diag_sampler_calls: int = 0
        self._diag_tier_counts: dict[str, int] = {t: 0 for t in _ALL_TIERS}
        self._diag_mode_counts: list[int] = [0, 0, 0]
        self._diag_p_feas_vals: list[float] = []
        self._diag_sampler_ms: list[float] = []
        self._diag_land_ms: list[float] = []
        self._diag_joint_ms: list[float] = []
        self._diag_total_ms: list[float] = []

    def _record_diagnostics(self, diag: EgoPathPlanDiagnostics) -> None:
        self._last_diagnostics = diag
        self._diag_total_calls += 1
        self._diag_tier_counts[diag.fallback_tier] = self._diag_tier_counts.get(diag.fallback_tier, 0) + 1
        if diag.replanned:
            self._diag_replan_calls += 1
        if diag.sampler_ms > 0.0:
            self._diag_sampler_calls += 1
            self._diag_sampler_ms.append(diag.sampler_ms)
            self._diag_joint_ms.append(diag.sampler_ms + diag.landability_ms)
        if diag.landability_ms > 0.0:
            self._diag_land_ms.append(diag.landability_ms)
        self._diag_total_ms.append(diag.total_ms)
        if (
            diag.selected_mode is not None
            and 0 <= diag.selected_mode < len(self._diag_mode_counts)
            and diag.fallback_tier == _TIER_SAMPLER
        ):
            self._diag_mode_counts[diag.selected_mode] += 1
        if diag.p_feasible is not None and math.isfinite(diag.p_feasible):
            self._diag_p_feas_vals.append(float(diag.p_feasible))

    def get_diagnostics(self) -> dict[str, Any]:
        tot = self._diag_total_calls
        rep = self._diag_replan_calls
        tier_rates = {k: (float(v) / tot if tot > 0 else 0.0) for k, v in self._diag_tier_counts.items()}
        replan_tiers = (_TIER_SAMPLER, "astar_qp", _TIER_CAPTURE_STOP, _TIER_CLOSING_SNAP)
        replan_tier_rates = {k: (float(self._diag_tier_counts.get(k, 0)) / rep if rep > 0 else 0.0) for k in replan_tiers}
        mean_pf = float(np.mean(self._diag_p_feas_vals)) if self._diag_p_feas_vals else None
        min_pf = float(np.min(self._diag_p_feas_vals)) if self._diag_p_feas_vals else None
        zero_timing = _timing_stats_dict([])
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
                "qp": zero_timing,
                "astar": zero_timing,
                "total": _timing_stats_dict(self._diag_total_ms),
            },
            "path_s": self.path_s_cursor,
            "path_progress": self.path_progress,
            "last": None if self._last_diagnostics is None else self._last_diagnostics.to_dict(),
        }

    def reset_runtime_state(self) -> None:
        self._path_s_cursor: float = 0.0 if self._path is None else float(self._path.s_start)
        self._cursor_initialized: bool = False
        self._last_path_s: float = self._path_s_cursor
        self._last_path_progress: float = 0.0
        self._last_path_lat_err: float = 0.0
        self._last_path_yaw_err: float = 0.0
        self._last_mid_xy: np.ndarray | None = None
        self._last_mid_yaw: float | None = None
        self._last_stance_foot: int | None = None
        self._last_mode: int | None = None
        self._last_step_id: int | None = None
        self._last_phi: float = 0.0
        self._in_ds_stop: bool = False
        self._stop_committed: bool = False
        self._prev_step_was_stop: bool = False
        self._closing_steps_taken: int = 0
        self._path_dirty: bool = False
        self._teacher_hidden.fill(0.0)
        self._teacher_grid.fill(0.0)
        self._teacher_grid[2] = 1.0
        self._teacher_esdf = None
        self._manual_perception = False
        self._teacher_start = None
        self.teacher_trace.clear()
        self._prev_committed_steps: list[FootstepTarget] = []
        self._committed_steps: list[FootstepTarget] = []
        self._committed_stance_target: FootstepTarget | None = None
        self._committed_xi_0: np.ndarray = np.zeros(2, dtype=np.float64)
        self._committed_xi_traj: np.ndarray = np.zeros((1, 2), dtype=np.float64)
        self._committed_qp_feasible: bool = True
        self._committed_used_capture_stop: bool = False
        self._committed_anchor_source: str = "se2_path"
        self._committed_dyn_clr: float = 10.0
        self._last_dyn_replan_t: float = -1e9
        self._committed_local_ref_path: np.ndarray | None = None
        self._committed_stop_req: bool = False
        self._latched_g_step: np.ndarray | None = None
        self._locked_u1_local: np.ndarray | None = None
        self._locked_u1_yaw: float = 0.0
        self._locked_t1: float = 0.42
        self._locked_stop1: bool = False
        self._cached_selected_mode: int | None = None
        self._cached_p_feasible: float | None = None
        self._cached_mode_p_feasible: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._cached_mode_obs_clear: tuple[bool, bool, bool] = (True, True, True)
        self._cached_mode_ranking: tuple[int, ...] = ()
        self._cached_mode_min_clr: tuple[float, float, float] = (10.0, 10.0, 10.0)
        self.reset_diagnostics()

    def _cache_path(self, se2: SE2Path | None) -> None:
        self._path_cache_ref = se2
        if se2 is None:
            self._path_is_stationary = False
            self._path_s_start = 0.0
            self._path_s_end = 0.0
            self._path_total_length = 0.0
            self._path_s_list = []
            self._path_x_list = []
            self._path_y_list = []
            self._path_psi_list = []
            return
        assert se2.s is not None
        self._path_is_stationary = se2.is_stationary
        self._path_s_start = se2.s_start
        self._path_s_end = se2.s_end
        self._path_total_length = se2.total_length
        self._path_s_list = se2.s.tolist()
        self._path_x_list = se2.xy[:, 0].tolist()
        self._path_y_list = se2.xy[:, 1].tolist()
        self._path_psi_list = se2.psi.tolist()

    def reset(self, *, keep_path: bool = False) -> None:
        if not keep_path:
            self._path = None
            self._cache_path(None)
            self._path_expire_t = None
            self._stop_req = False
            self._path_is_terminal = True
        self.reset_runtime_state()

    # ------------------------------------------------------------------ Path, Perception & Obstacles API

    def _path_has_remaining_work(self, se2: SE2Path, s_cursor: float, is_terminal: bool) -> bool:
        if not is_terminal:
            return True
        if se2.is_stationary:
            if self._last_mid_yaw is not None:
                rem_yaw = abs(float(wrap_to_pi_np(self._last_mid_yaw - float(se2.psi[-1]))))
                return rem_yaw >= self.cfg.stationary_yaw_tol_rad
            return se2.total_length >= self.cfg.stationary_yaw_tol_rad * 0.5
        if float(se2.s_end - s_cursor) >= self.cfg.terminal_s_tol_m:
            return True
        if self._last_mid_xy is not None and self._last_mid_yaw is not None:
            dist = math.hypot(
                float(self._last_mid_xy[0] - se2.xy[-1, 0]),
                float(self._last_mid_xy[1] - se2.xy[-1, 1]),
            )
            yaw_err = abs(float(wrap_to_pi_np(self._last_mid_yaw - float(se2.psi[-1]))))
            return dist >= self.cfg.terminal_dist_tol_m or yaw_err >= self.cfg.terminal_yaw_tol_rad
        return se2.total_length >= self.cfg.terminal_s_tol_m

    def set_path(
        self,
        path: SE2Path | np.ndarray,
        *,
        s_cursor: float = 0.0,
        reset_state: bool = True,
        terminal_stance_width: float = G1_NOMINAL_STANCE_WIDTH,
        is_terminal: bool = True,
    ) -> SE2Path:
        _ = terminal_stance_width
        se2 = _coerce_se2_path(path)
        self._path = se2
        self._cache_path(se2)
        self._path_expire_t = None
        self._stop_req = False
        self._path_is_terminal = bool(is_terminal)
        self._teacher_start = None
        s_cl = max(self._path_s_start, min(float(s_cursor), self._path_s_end))
        if reset_state:
            self.reset_runtime_state()
        else:
            self._path_dirty = True
            if self._path_has_remaining_work(se2, s_cl, bool(is_terminal)):
                self._stop_committed = False
                self._in_ds_stop = False
                self._prev_step_was_stop = False
                self._closing_steps_taken = 0
        self._path_s_cursor = s_cl
        self._cursor_initialized = False
        return se2

    def clear_path(self) -> None:
        self._path = None
        self._cache_path(None)
        self._path_expire_t = None
        self._stop_req = False
        self._path_is_terminal = True
        self._path_dirty = True
        self._committed_local_ref_path = None
        self._committed_stop_req = False
        self._path_s_cursor = 0.0
        self._cursor_initialized = False
        self._teacher_start = None

    def set_local_trajectory(
        self,
        waypoints: Sequence[Sequence[float]] | np.ndarray,
        *,
        t_obs: float,
        base_pos_odom: Sequence[float] | np.ndarray | None = None,
        base_yaw_odom: float | None = None,
        estimator: Any | None = None,
        t_now: float | None = None,
        is_terminal: bool = False,
        stop_req: bool = False,
        timeout_s: float = 2.0,
    ) -> SE2Path | None:
        if estimator is not None:
            p_base, yaw_base, ok = estimator.lookup_base_pose(t_obs, t_now=t_now)
            if not ok:
                if stop_req:
                    self._stop_req = True
                    self._path_dirty = True
                return None
        else:
            p_base = (
                np.zeros(2, dtype=np.float64)
                if base_pos_odom is None
                else np.asarray(base_pos_odom, dtype=np.float64)[:2]
            )
            yaw_base = 0.0 if base_yaw_odom is None else float(base_yaw_odom)
        se2 = local_trajectory_to_se2_path_np(np.asarray(waypoints, dtype=np.float64), p_base, yaw_base)
        t_cur = float(t_obs if t_now is None else t_now)
        if stop_req:
            self._path = se2
            self._cache_path(se2)
            self._path_is_terminal = bool(is_terminal)
            self._path_s_cursor = se2.s_start
            self._cursor_initialized = False
            self._stop_req = True
            self._path_dirty = True
            self._teacher_start = None
        else:
            self.set_path(se2, reset_state=False, is_terminal=is_terminal)
        self._path_expire_t = t_cur + float(timeout_s)
        return se2

    def set_local_subgoal(
        self,
        xy: Sequence[float] | np.ndarray,
        *,
        yaw: float | None = None,
        t_obs: float,
        base_pos_odom: Sequence[float] | np.ndarray | None = None,
        base_yaw_odom: float | None = None,
        estimator: Any | None = None,
        t_now: float | None = None,
        stop_on_arrival: bool = True,
        timeout_s: float = 2.0,
    ) -> SE2Path | None:
        xy_arr = np.asarray(xy, dtype=np.float64).reshape(-1)
        if xy_arr.size < 2 or not np.all(np.isfinite(xy_arr[:2])):
            raise ValueError(f"Expected finite (2,) xy subgoal, got {xy!r}.")
        gx, gy = float(xy_arr[0]), float(xy_arr[1])
        dist = math.hypot(gx, gy)
        if dist > 4.0:
            scale = 4.0 / dist
            gx, gy, dist = gx * scale, gy * scale, 4.0
        if yaw is None:
            yaw_loc = math.atan2(gy, gx) if dist >= 0.45 else 0.0
        else:
            yaw_f = float(yaw)
            if not math.isfinite(yaw_f):
                raise ValueError(f"Subgoal yaw must be finite, got {yaw!r}.")
            yaw_loc = float(wrap_to_pi_np(yaw_f))
        if dist < 0.05 and abs(yaw_loc) > 0.05:
            u = np.linspace(0.0, 1.0, 8, dtype=np.float64)
            waypoints = np.stack([np.zeros_like(u), np.zeros_like(u), u * yaw_loc], axis=1)
        else:
            waypoints = np.array([[0.0, 0.0, 0.0], [gx, gy, yaw_loc]], dtype=np.float64)
        return self.set_local_trajectory(
            waypoints,
            t_obs=t_obs,
            base_pos_odom=base_pos_odom,
            base_yaw_odom=base_yaw_odom,
            estimator=estimator,
            t_now=t_now,
            is_terminal=stop_on_arrival,
            timeout_s=timeout_s,
        )

    def set_perception_provider(self, provider: Any | Callable[[], tuple[np.ndarray, DualESDF]] | None) -> None:
        """Register lazy ``(local_grid, DualESDF)`` provider (called ONLY on replan ticks)."""
        self._perception_provider = provider
        self._manual_perception = False

    def set_teacher_perception(self, grid: np.ndarray, esdf: DualESDF | None) -> None:
        """Manually inject pinned-frame ``(local_grid, DualESDF)``."""
        self._teacher_grid = np.asarray(grid, dtype=np.float32)
        self._teacher_esdf = esdf
        self._manual_perception = True

    def _pull_perception(self) -> None:
        prov = self._perception_provider
        if prov is None or self._manual_perception:
            return
        if callable(prov):
            grid, esdf = prov()
        else:
            grid = prov.get_local_grid()
            esdf = DualESDF(*prov.get_static_dual_esdf_m())
        self._teacher_grid = np.asarray(grid, dtype=np.float32)
        self._teacher_esdf = esdf

    def set_obstacles(self, obstacles: Sequence[DynamicObstacleTube]) -> None:
        obs_list = list(obstacles)
        self._obstacles = obs_list
        v_thr = self.cfg.dyn_speed_thresh_mps
        dyn_tubes: list[DynamicObstacleTube] = []
        dyn_packed: list[_PackedObs] = []
        stat_packed: list[_PackedObs] = []
        for ob in obs_list:
            pk = _pack_tube(ob)
            if math.hypot(pk[2], pk[3]) > v_thr:
                dyn_tubes.append(ob)
                dyn_packed.append(pk)
            else:
                stat_packed.append(pk)
        self._dyn_obstacles = dyn_tubes
        self._dyn_obs_packed = dyn_packed
        self._static_obs_packed = stat_packed

    def set_local_obstacles(
        self,
        local_tubes: Sequence[DynamicObstacleTube],
        p_td: Sequence[float] | np.ndarray,
        psi_td: float,
        t_now: float = 0.0,
    ) -> list[DynamicObstacleTube]:
        if not local_tubes:
            self._obstacles = []
            self._dyn_obstacles = []
            self._dyn_obs_packed = []
            self._static_obs_packed = []
            return []
        ptd = np.asarray(p_td, dtype=np.float64).reshape(-1)
        px, py, psi, t_f = float(ptd[0]), float(ptd[1]), float(psi_td), float(t_now)
        c, s = math.cos(psi), math.sin(psi)
        v_thr = self.cfg.dyn_speed_thresh_mps
        odom_tubes: list[DynamicObstacleTube] = []
        dyn_tubes: list[DynamicObstacleTube] = []
        dyn_packed: list[_PackedObs] = []
        stat_packed: list[_PackedObs] = []
        for ob in local_tubes:
            dt_ob = max(0.0, t_f - float(ob.t0))
            lx = float(ob.pos_xy[0]) + float(ob.vel_xy[0]) * dt_ob
            ly = float(ob.pos_xy[1]) + float(ob.vel_xy[1]) * dt_ob
            lvx, lvy = float(ob.vel_xy[0]), float(ob.vel_xy[1])
            ox_w = px + c * lx - s * ly
            oy_w = py + s * lx + c * ly
            vx_w = c * lvx - s * lvy
            vy_w = s * lvx + c * lvy
            rad = float(ob.radius)
            sig_v = float(ob.sigma_v)
            h = float(ob.height)
            tube = DynamicObstacleTube(
                pos_xy=np.array([ox_w, oy_w], dtype=np.float64),
                vel_xy=np.array([vx_w, vy_w], dtype=np.float64),
                radius=rad,
                sigma_v=sig_v,
                t0=t_f,
                height=h,
                obs_id=int(ob.obs_id),
            )
            odom_tubes.append(tube)
            pk: _PackedObs = (ox_w, oy_w, vx_w, vy_w, rad, sig_v, t_f, h > G1_LOW_OBS_HEIGHT_MAX)
            if math.hypot(lvx, lvy) > v_thr:
                dyn_tubes.append(tube)
                dyn_packed.append(pk)
            else:
                stat_packed.append(pk)
        self._obstacles = odom_tubes
        self._dyn_obstacles = dyn_tubes
        self._dyn_obs_packed = dyn_packed
        self._static_obs_packed = stat_packed
        return odom_tubes

    # ------------------------------------------------------------------ Internal Path, Obs & Teacher Helpers

    def _update_path_cursor(
        self, mid_xy: np.ndarray, mid_yaw: float, *, commit: bool = True
    ) -> tuple[float, float, float, float]:
        path = self._path
        if path is None:
            return 0.0, 0.0, 0.0, 0.0
        if self._path_cache_ref is not path:
            self._cache_path(path)
        s_start, s_end = self._path_s_start, self._path_s_end
        tot_len = self._path_total_length
        s_l, x_l, y_l, p_l = self._path_s_list, self._path_x_list, self._path_y_list, self._path_psi_list
        cur_s = max(s_start, min(self._path_s_cursor, s_end))
        mx, my = float(mid_xy[0]), float(mid_xy[1])
        if self._path_is_stationary:
            if tot_len > 1e-6:
                n_pts = len(s_l)
                lo_idx = min(n_pts - 1, max(0, bisect.bisect_left(s_l, cur_s)))
                hi_s = s_end if not self._cursor_initialized else min(s_end, cur_s + self.cfg.cursor_search_ahead_m)
                hi_idx = min(n_pts, max(lo_idx + 1, bisect.bisect_right(s_l, hi_s)))
                best_err = float("inf")
                best_i = lo_idx
                for i in range(lo_idx, hi_idx):
                    e = abs(math.remainder(p_l[i] - mid_yaw, _TWO_PI))
                    if e < best_err:
                        best_err = e
                        best_i = i
                s_new = max(cur_s, s_l[best_i])
            else:
                s_new = s_end
            lat_err = math.hypot(mx - x_l[0], my - y_l[0])
        else:
            s_lo = cur_s if self._cursor_initialized else s_start
            s_hi = min(s_end, cur_s + self.cfg.cursor_search_ahead_m)
            s_proj, lat_err = _project_cursor_list(mx, my, s_l, x_l, y_l, s_lo, max(s_lo, s_hi))
            s_new = max(cur_s, s_proj) if self._cursor_initialized else s_proj
        if commit:
            self._path_s_cursor = max(s_start, min(s_new, s_end))
            self._cursor_initialized = True
        p_psi = _eval_se2_path_yaw_list(s_l, p_l, s_new)
        yaw_err = abs(math.remainder(mid_yaw - p_psi, _TWO_PI))
        prog = max(0.0, min((s_new - s_start) / tot_len, 1.0)) if tot_len > 1e-6 else 1.0
        return float(s_new), prog, float(lat_err), float(yaw_err)

    def _is_terminal_reached(self, mid_xy: np.ndarray, mid_yaw: float, path_s: float) -> bool:
        path = self._path
        if path is None or not self._path_is_terminal:
            return False
        if self._path_cache_ref is not path:
            self._cache_path(path)
        yaw_err = abs(math.remainder(mid_yaw - self._path_psi_list[-1], _TWO_PI))
        if self._path_is_stationary:
            return yaw_err < self.cfg.stationary_yaw_tol_rad
        if self._path_s_end - path_s > self.cfg.terminal_s_tol_m:
            return False
        dist = math.hypot(float(mid_xy[0]) - self._path_x_list[-1], float(mid_xy[1]) - self._path_y_list[-1])
        return dist < self.cfg.terminal_dist_tol_m and yaw_err < self.cfg.terminal_yaw_tol_rad

    def _build_local_ref_path(
        self, ps: np.ndarray, psis: float, path_s: float, is_stop_req: bool, mid_xy: np.ndarray, mid_yaw: float
    ) -> np.ndarray:
        path = self._path
        st_x, st_y = float(ps[0]), float(ps[1])
        if is_stop_req or path is None:
            c_st, s_st = math.cos(psis), math.sin(psis)
            dx = float(mid_xy[0]) - st_x
            dy = float(mid_xy[1]) - st_y
            psi_s = math.remainder(mid_yaw - psis, _TWO_PI)
            lx = c_st * dx + s_st * dy
            ly = -s_st * dx + c_st * dy
            cp, sp = math.cos(psi_s), math.sin(psi_s)
            mv = self._ref_mv
            for i in range(EGO_PATH_NUM_WAYPOINTS):
                b = i * 5
                mv[b] = lx
                mv[b + 1] = ly
                mv[b + 2] = cp
                mv[b + 3] = sp
                mv[b + 4] = 1.0
            return self._ref_buf
        if self._path_cache_ref is not path:
            self._cache_path(path)
        return _resample_ref_5d_list(
            self._path_s_list, self._path_x_list, self._path_y_list, self._path_psi_list,
            st_x, st_y, psis, path_s, self._path_is_terminal, self._ref_buf, self._ref_mv,
        )

    def _check_path_jump_trigger(self, local_ref_path: np.ndarray, is_stop_req: bool) -> bool:
        if self._committed_local_ref_path is None:
            return False
        if bool(is_stop_req) != bool(self._committed_stop_req):
            return True
        cur = np.asarray(local_ref_path, dtype=np.float64)
        prev = np.asarray(self._committed_local_ref_path, dtype=np.float64)
        n_chk = min(6, cur.shape[0], prev.shape[0])
        if n_chk <= 0:
            return False
        if bool(np.any(cur[:n_chk, 4] > 0.5)) != bool(np.any(prev[:n_chk, 4] > 0.5)):
            return True
        if float(np.mean(np.linalg.norm(cur[:n_chk, :2] - prev[:n_chk, :2], axis=-1))) > 0.35:
            return True
        dot = cur[:n_chk, 2] * prev[:n_chk, 2] + cur[:n_chk, 3] * prev[:n_chk, 3]
        cross = cur[:n_chk, 3] * prev[:n_chk, 2] - cur[:n_chk, 2] * prev[:n_chk, 3]
        return float(np.mean(np.abs(np.arctan2(cross, dot)))) > math.radians(25.0)

    @staticmethod
    def _sanitize_xi_contact(xi_contact_hat: np.ndarray | None) -> np.ndarray:
        if xi_contact_hat is None:
            return _ZERO_XI_F32
        if (
            isinstance(xi_contact_hat, np.ndarray)
            and xi_contact_hat.dtype == np.float32
            and xi_contact_hat.ndim == 1
            and xi_contact_hat.shape[0] == SAMPLER_CONTACT_XI_DIM
            and xi_contact_hat.flags.c_contiguous
        ):
            mv = memoryview(xi_contact_hat)
            isf = math.isfinite
            if isf(mv[0]) and isf(mv[1]) and isf(mv[2]) and isf(mv[3]) and isf(mv[4]) and isf(mv[5]):
                return xi_contact_hat
            return _ZERO_XI_F32
        arr = np.asarray(xi_contact_hat, dtype=np.float32).reshape(-1)
        if arr.size != SAMPLER_CONTACT_XI_DIM or not bool(np.isfinite(arr).all()):
            return _ZERO_XI_F32
        return arr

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
        copy_out: bool = True,
    ) -> np.ndarray:
        mv = self._obs40_mv
        mv[0] = 1.0 if mode == 0 else 0.0
        mv[1] = 1.0 if mode == 1 else 0.0
        mv[2] = 1.0 if mode == 2 else 0.0
        if mode == MODE_DS_STOP:
            phi_eff, t_rem = 1.0, 0.0
        else:
            phi_eff = max(0.0, min(float(phi), 1.0))
            t_rem = (1.0 - phi_eff) * max(G1_STEP_T_MIN, float(t1_dur))
        mv[3] = math.sin(math.pi * phi_eff)
        mv[4] = math.cos(math.pi * phi_eff)
        mv[5] = t_rem

        st_x, st_y, st_z = float(ps[0]), float(ps[1]), float(ps[2])
        c_st, s_st = math.cos(psis), math.sin(psis)
        dsw_x = float(p_sw_w[0]) - st_x
        dsw_y = float(p_sw_w[1]) - st_y
        sw_lx = c_st * dsw_x + s_st * dsw_y
        sw_ly = -s_st * dsw_x + c_st * dsw_y
        sw_lz = float(p_sw_w[2]) - st_z
        sw_yaw_l = math.remainder(psi_sw_w - psis, _TWO_PI)
        mv[6] = sw_lx
        mv[7] = sw_ly
        mv[8] = sw_lz
        mv[9] = math.cos(sw_yaw_l)
        mv[10] = math.sin(sw_yaw_l)

        if swing_vel_local is not None:
            n_sv = len(swing_vel_local) if isinstance(swing_vel_local, (list, tuple)) else int(swing_vel_local.size)
            mv[11] = float(swing_vel_local[0]) if n_sv >= 1 else 0.0
            mv[12] = float(swing_vel_local[1]) if n_sv >= 2 else 0.0
            mv[13] = float(swing_vel_local[2]) if n_sv >= 3 else 0.0
        else:
            mv[11] = 0.0
            mv[12] = 0.0
            mv[13] = 0.0

        if mode == MODE_DS_STOP:
            mv[14] = mv[6]
            mv[15] = mv[7]
            mv[16] = mv[8]
            mv[17] = mv[9]
            mv[18] = mv[10]
        elif active_u1_local is not None:
            n_au = len(active_u1_local) if isinstance(active_u1_local, (list, tuple)) else int(active_u1_local.size)
            mv[14] = float(active_u1_local[0])
            mv[15] = float(active_u1_local[1])
            mv[16] = float(active_u1_local[2]) if n_au >= 3 else 0.0
            if active_u1_yaw is not None:
                ay = float(active_u1_yaw)
                mv[17] = math.cos(ay)
                mv[18] = math.sin(ay)
            elif n_au >= 5:
                mv[17] = float(active_u1_local[3])
                mv[18] = float(active_u1_local[4])
            else:
                mv[17] = 1.0
                mv[18] = 0.0
        elif self._locked_u1_local is not None and self._last_mode == mode:
            lu = self._locked_u1_local
            mv[14] = float(lu[0])
            mv[15] = float(lu[1])
            mv[16] = float(lu[2])
            mv[17] = math.cos(self._locked_u1_yaw)
            mv[18] = math.sin(self._locked_u1_yaw)
        else:
            mv[14] = 0.0
            mv[15] = G1_NOMINAL_STANCE_WIDTH if mode == MODE_LEFT_SWING else -G1_NOMINAL_STANCE_WIDTH
            mv[16] = 0.0
            mv[17] = 1.0
            mv[18] = 0.0

        if pelvis_pos_local is not None:
            n_pp = len(pelvis_pos_local) if isinstance(pelvis_pos_local, (list, tuple)) else int(pelvis_pos_local.size)
            pel_x = float(pelvis_pos_local[0])
            pel_y = float(pelvis_pos_local[1])
            pel_z = float(pelvis_pos_local[2]) if n_pp >= 3 else G1_COM_HEIGHT
        elif com_pos_xy is not None:
            dx_c = float(com_pos_xy[0]) - st_x
            dy_c = float(com_pos_xy[1]) - st_y
            pel_x = c_st * dx_c + s_st * dy_c
            pel_y = -s_st * dx_c + c_st * dy_c
            pel_z = G1_COM_HEIGHT
        else:
            pel_x = 0.5 * sw_lx
            pel_y = 0.5 * sw_ly
            pel_z = G1_COM_HEIGHT
        pel_yaw = 0.5 * sw_yaw_l if pelvis_yaw_local is None else math.remainder(float(pelvis_yaw_local), _TWO_PI)
        mv[19] = pel_x
        mv[20] = pel_y
        mv[21] = pel_z
        mv[22] = math.cos(pel_yaw)
        mv[23] = math.sin(pel_yaw)

        dxi_x, dxi_y = float(xi_w[0]) - st_x, float(xi_w[1]) - st_y
        xi_lx = c_st * dxi_x + s_st * dxi_y
        xi_ly = -s_st * dxi_x + c_st * dxi_y
        mv[26] = xi_lx
        mv[27] = xi_ly
        if v_com_local is not None:
            mv[24] = float(v_com_local[0])
            mv[25] = float(v_com_local[1])
        elif com_vel_xy is not None:
            cvx, cvy = float(com_vel_xy[0]), float(com_vel_xy[1])
            mv[24] = c_st * cvx + s_st * cvy
            mv[25] = -s_st * cvx + c_st * cvy
        else:
            mv[24] = self.cfg.omega_0 * (xi_lx - pel_x)
            mv[25] = self.cfg.omega_0 * (xi_ly - pel_y)

        if proj_grav_b is not None:
            n_pg = len(proj_grav_b) if isinstance(proj_grav_b, (list, tuple)) else int(proj_grav_b.size)
            if n_pg >= 3:
                mv[28] = float(proj_grav_b[0])
                mv[29] = float(proj_grav_b[1])
                mv[30] = float(proj_grav_b[2])
            else:
                mv[28], mv[29], mv[30] = 0.0, 0.0, -1.0
        else:
            mv[28], mv[29], mv[30] = 0.0, 0.0, -1.0

        if ang_vel_b is not None:
            n_av = len(ang_vel_b) if isinstance(ang_vel_b, (list, tuple)) else int(ang_vel_b.size)
            if n_av >= 3:
                mv[31] = float(ang_vel_b[0])
                mv[32] = float(ang_vel_b[1])
                mv[33] = float(ang_vel_b[2])
            else:
                mv[31] = mv[32] = mv[33] = 0.0
        else:
            mv[31] = mv[32] = mv[33] = 0.0

        return self._obs34_view.copy() if copy_out else self._obs34_view

    def _teacher_obs(self, obs34: np.ndarray, xi_contact: np.ndarray) -> np.ndarray:
        if self.teacher.obs_dim == SAMPLER_OBS_STATE_DIM:
            return obs34
        if obs34 is self._obs34_view:
            self._obs40_buf[SAMPLER_OBS_STATE_DIM:] = xi_contact
            return self._obs40_buf
        return np.concatenate((obs34, xi_contact))

    def _teacher_startup(
        self, obs34: np.ndarray, local_ref_l: np.ndarray, xi_contact: np.ndarray, left_to_right: np.ndarray
    ) -> tuple[DecodedSamplerOutput, np.ndarray, float, bool]:
        t0 = time.perf_counter()
        obs = self._teacher_obs(obs34, xi_contact)
        raw, hidden = self.teacher.forward_raw(
            np.stack((self._teacher_grid, shift_ego_grid(self._teacher_grid, left_to_right))),
            np.stack((obs, obs)),
            np.stack((local_ref_l, shift_ref_path_np(local_ref_l, left_to_right))),
            np.stack((self._zero_delta_f32, left_to_right)),
            np.zeros((2, 28), dtype=np.float32),
            np.broadcast_to(self._teacher_hidden, (2, EGO_HIDDEN_DIM)),
        )
        left = bool(raw[0, -1] >= 0.0)
        self._teacher_hidden = hidden[int(left)].copy()
        decoded = decode_ego_output(
            raw[int(left)],
            obs,
            quantize_duration=self.cfg.quantize_duration,
            stop_threshold=self.cfg.stop_threshold,
            first_swing_is_left=left,
            enforce_u1_lock=False,
        )
        return decoded, extract_landability_obs_core_np(obs34), (time.perf_counter() - t0) * 1e3, left

    def _score_landability(
        self,
        obs_core_29: np.ndarray,
        steps_se2: np.ndarray,
        *,
        is_ds_exit: bool,
        first_swing_is_left: bool,
        q_legs: np.ndarray | None,
        dq_legs: np.ndarray | None,
        xi_contact: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        n_modes = int(steps_se2.shape[0])
        if self.landability is None:
            return np.ones(n_modes, dtype=np.float64), 0.0
        t0 = time.perf_counter()
        buf = self._land_buf
        if buf.shape[0] != n_modes:
            buf = np.zeros((n_modes, LANDABILITY_INPUT_DIM), dtype=np.float32)
            self._land_buf = buf
        if q_legs is None:
            ql = _DEFAULT_STAND_Q_LEGS_F32
        elif isinstance(q_legs, np.ndarray) and q_legs.dtype == np.float32 and q_legs.shape == (LANDABILITY_LEG_JOINT_DIM,):
            ql = q_legs
        else:
            ql = np.asarray(q_legs, dtype=np.float32).reshape(LANDABILITY_LEG_JOINT_DIM)
        if dq_legs is None:
            dql = _ZERO_LEGS_F32
        elif isinstance(dq_legs, np.ndarray) and dq_legs.dtype == np.float32 and dq_legs.shape == (LANDABILITY_LEG_JOINT_DIM,):
            dql = dq_legs
        else:
            dql = np.asarray(dq_legs, dtype=np.float32).reshape(LANDABILITY_LEG_JOINT_DIM)
        if is_ds_exit:
            for m in range(n_modes):
                buf[m, :LANDABILITY_OBS_CORE_DIM] = _anchor_landability_obs_core_ds_exit_np(
                    obs_core_29, first_swing_is_left, float(steps_se2[m, 0, 4])
                )
            buf[:, 29:41] = ql
            buf[:, 41:53] = dql
            buf[:, 53:59] = xi_contact
        else:
            buf[0, :LANDABILITY_OBS_CORE_DIM] = obs_core_29
            buf[0, 29:41] = ql
            buf[0, 41:53] = dql
            buf[0, 53:59] = xi_contact
            if n_modes > 1:
                buf[1:, :59] = buf[0, :59]
        s_c = steps_se2 if steps_se2.flags.c_contiguous else np.ascontiguousarray(steps_se2)
        s_mv = memoryview(s_c.ravel())
        b_mv = memoryview(buf.ravel())
        has_k2 = steps_se2.shape[1] >= 2
        stride_m = int(steps_se2.shape[1]) * 6
        for m in range(n_modes):
            sb = m * stride_m
            bb = m * LANDABILITY_INPUT_DIM + 59
            b_mv[bb] = s_mv[sb]
            b_mv[bb + 1] = s_mv[sb + 1]
            b_mv[bb + 2] = s_mv[sb + 2]
            b_mv[bb + 3] = s_mv[sb + 3]
            b_mv[bb + 4] = s_mv[sb + 4]
            s1 = s_mv[sb + 5]
            b_mv[bb + 5] = s1
            if has_k2 and s1 < 0.5:
                sb2 = sb + 6
                b_mv[bb + 6] = s_mv[sb2]
                b_mv[bb + 7] = s_mv[sb2 + 1]
                b_mv[bb + 8] = s_mv[sb2 + 2]
                b_mv[bb + 9] = s_mv[sb2 + 3]
                b_mv[bb + 10] = s_mv[sb2 + 5]
                b_mv[bb + 11] = 1.0
            else:
                b_mv[bb + 6] = 0.0
                b_mv[bb + 7] = 0.0
                b_mv[bb + 8] = 0.0
                b_mv[bb + 9] = 0.0
                b_mv[bb + 10] = 1.0
                b_mv[bb + 11] = 0.0
        pred = self.landability.predict(buf)
        return pred[:, 0].astype(np.float64), (time.perf_counter() - t0) * 1e3

    def _build_prev_shifted(self, expected_swing: int, stance_foot: int, is_new_step: bool) -> list[FootstepTarget]:
        if not self._prev_committed_steps:
            return []
        if is_new_step:
            if len(self._prev_committed_steps) >= 2 and self._prev_committed_steps[1].foot == expected_swing:
                raw = self._prev_committed_steps[1:]
            elif self._prev_committed_steps[0].foot == expected_swing:
                raw = self._prev_committed_steps
            else:
                return []
        else:
            raw = self._prev_committed_steps
        out: list[FootstepTarget] = []
        for k, st in enumerate(raw):
            if st.foot != (expected_swing if k % 2 == 0 else stance_foot):
                break
            out.append(st)
        return out

    def _analytic_push_steps(
        self,
        steps: list[FootstepTarget],
        eff_mode: int,
        ps: np.ndarray,
        psis: float,
        *,
        is_u1_locked: bool,
        t_now: float,
        phi_eff: float,
        p_sw_loc: np.ndarray | None = None,
        p_sw_xy: np.ndarray | None = None,
        same_active_step: bool = False,
    ) -> list[FootstepTarget]:
        """4-iter projected-gradient push on u1 (if unlocked) & u2 using DualESDF + swing-mid + dynamic repulsion."""
        esdf = self._teacher_esdf
        rep_obs = self._dyn_obstacles if esdf is not None else self._obstacles
        if not steps or (esdf is None and not rep_obs):
            return steps
        out = [s.copy() for s in steps]
        # Preserve original relative offsets of steps[2:] from steps[1] before pushing steps[0..1]
        tail_rel: list[tuple[np.ndarray, float]] = []
        for k in range(2, len(out)):
            dp_k, dpsi_k = world_to_local_pose_np(out[k].pos, out[k].yaw, out[k - 1].pos, out[k - 1].yaw)
            tail_rel.append((dp_k, float(dpsi_k)))

        p0 = ps[:2]
        st_x, st_y = float(p0[0]), float(p0[1])
        c_st, s_st = math.cos(psis), math.sin(psis)
        fast_esdf = type(esdf) is DualESDF
        m0 = eff_mode
        m1 = MODE_RIGHT_SWING if m0 == MODE_LEFT_SWING else MODE_LEFT_SWING
        step_max = float(self.cfg.esdf_push_step_max_m)
        obs_margin = float(self.cfg.obs_safety_margin_m)
        dt1 = max(0.02, (1.0 - phi_eff) * out[0].step_duration)
        t1_td = float(t_now) + dt1
        t1_mid = float(t_now) + 0.5 * dt1
        t1_q3 = float(t_now) + 0.75 * dt1
        t2_dur = out[1].step_duration if len(out) >= 2 else 0.42
        t2_td = t1_td + out[0].ds_duration + t2_dur
        t2_mid = t1_td + out[0].ds_duration + 0.5 * t2_dur
        t2_q3 = t1_td + out[0].ds_duration + 0.75 * t2_dur
        r_reach_u1 = (
            max(0.0, self.cfg.v_swing_max * (1.0 - phi_eff) * out[0].step_duration)
            if (same_active_step and phi_eff > 0.05 and p_sw_loc is not None)
            else None
        )
        u1_orig_xy = out[0].pos[:2].copy()
        u1_orig_loc, u1_orig_yaw = world_to_local_pose_np(out[0].pos, out[0].yaw, ps, psis)

        def _push_delta(
            pt: np.ndarray,
            prev_pt: np.ndarray,
            sw_pt: np.ndarray | None,
            t_td: float,
            t_mid: float,
            t_q3: float,
            m_step: int,
            ref_p: np.ndarray,
            ref_psi: float,
        ) -> np.ndarray:
            dp = np.zeros(2, dtype=np.float64)
            mid = 0.5 * (prev_pt + pt)
            sw_mid = None if sw_pt is None else 0.5 * (sw_pt + pt)
            sw_q3 = None if sw_pt is None else (0.25 * sw_pt + 0.75 * pt)
            if esdf is not None:
                queries: list[tuple[bool, np.ndarray, float, float]] = [
                    (False, pt, esdf.radius(False) + 0.01, 1.0),
                    (True, mid, esdf.radius(True) + 0.01, 2.0),
                ]
                if sw_mid is not None and sw_q3 is not None:
                    r_sw_req = _SWING_MID_FOOT_RADIUS + esdf.margin + 0.01
                    queries.append((False, sw_mid, r_sw_req, 2.0))
                    queries.append((False, sw_q3, r_sw_req, 1.35))
                for body, q_pt, req, gain in queries:
                    if fast_esdf:
                        dist, gx, gy = _esdf_sample_fast(esdf, float(q_pt[0]), float(q_pt[1]), st_x, st_y, c_st, s_st, body=body)
                    else:
                        dist, grad = esdf.sample(q_pt, p0, psis, body=body)
                        gx, gy = float(grad[0]), float(grad[1])
                    if dist < req:
                        gn = math.hypot(gx, gy)
                        if gn > 1e-4:
                            scale_g = gain * ((req - dist) / gn)
                            dp[0] += scale_g * gx
                            dp[1] += scale_g * gy
                        else:
                            # Flat interior fallback: nudge toward neutral stance side
                            sy = 1.0 if m_step == MODE_LEFT_SWING else -1.0
                            nom_w, _ = local_to_world_pose_np(np.array([0.0, sy * G1_NOMINAL_STANCE_WIDTH, 0.0]), 0.0, ref_p, ref_psi)
                            vec = nom_w[:2] - pt
                            vn = math.hypot(float(vec[0]), float(vec[1]))
                            if vn > 1e-4:
                                dp += min(req - dist, step_max) * (vec / vn)
            for ob in rep_obs:
                c_ob = ob.center_at(t_td)
                r_ob = ob.radius_at(t_td) + obs_margin
                vf = pt - c_ob
                df = math.hypot(float(vf[0]), float(vf[1]))
                req_f = r_ob + G1_FOOT_COLLISION_RADIUS
                if df < req_f:
                    if df > 1e-4:
                        dp += (req_f - df) * (vf / df)
                    else:
                        sy = 1.0 if m_step == MODE_LEFT_SWING else -1.0
                        dp += np.array([-sy * math.sin(ref_psi), sy * math.cos(ref_psi)]) * step_max
                if ob.height > G1_LOW_OBS_HEIGHT_MAX:
                    vb = mid - c_ob
                    db = math.hypot(float(vb[0]), float(vb[1]))
                    req_b = r_ob + G1_UPPER_BODY_RADIUS
                    if db < req_b and db > 1e-4:
                        dp += 2.0 * (req_b - db) * (vb / db)
                if sw_mid is not None and sw_q3 is not None:
                    for q_sw, t_sw, gain_sw in ((sw_mid, t_mid, 2.0), (sw_q3, t_q3, 1.35)):
                        c_m = ob.center_at(t_sw)
                        r_m = ob.radius_at(t_sw) + obs_margin + _SWING_MID_FOOT_RADIUS
                        vs = q_sw - c_m
                        ds_m = math.hypot(float(vs[0]), float(vs[1]))
                        if ds_m < r_m and ds_m > 1e-4:
                            dp += gain_sw * (r_m - ds_m) * (vs / ds_m)
            dn = math.hypot(float(dp[0]), float(dp[1]))
            if dn > step_max and dn > 1e-9:
                dp *= step_max / dn
            return dp

        for _ in range(max(0, int(self.cfg.esdf_push_iters))):
            moved = False
            if not is_u1_locked:
                dp1 = _push_delta(out[0].pos[:2], p0, p_sw_xy, t1_td, t1_mid, t1_q3, m0, ps, psis)
                if math.hypot(float(dp1[0]), float(dp1[1])) > 1e-5:
                    cx1 = float(out[0].pos[0]) + float(dp1[0]) - st_x
                    cy1 = float(out[0].pos[1]) + float(dp1[1]) - st_y
                    lx1 = c_st * cx1 + s_st * cy1
                    ly1 = -s_st * cx1 + c_st * cy1
                    if r_reach_u1 is not None and p_sw_loc is not None:
                        dvx = lx1 - float(p_sw_loc[0])
                        dvy = ly1 - float(p_sw_loc[1])
                        dd = math.hypot(dvx, dvy)
                        if dd > r_reach_u1 and dd > 1e-9:
                            sc_r = r_reach_u1 / dd
                            lx1 = float(p_sw_loc[0]) + dvx * sc_r
                            ly1 = float(p_sw_loc[1]) + dvy * sc_r
                    lx1, ly1, yaw1 = _clamp_u1_scalar(m0, lx1, ly1, out[0].yaw - psis)
                    out[0].pos = np.array([st_x + c_st * lx1 - s_st * ly1, st_y + s_st * lx1 + c_st * ly1, float(ps[2])], dtype=np.float64)
                    out[0].yaw = _wrap_pi(psis + yaw1)
                    moved = True
            if len(out) >= 2:
                dp2 = _push_delta(out[1].pos[:2], out[0].pos[:2], p0, t2_td, t2_mid, t2_q3, m1, out[0].pos, out[0].yaw)
                if moved or math.hypot(float(dp2[0]), float(dp2[1])) > 1e-5:
                    p1x, p1y, psi1 = float(out[0].pos[0]), float(out[0].pos[1]), float(out[0].yaw)
                    c1, s1 = math.cos(psi1), math.sin(psi1)
                    cx2 = float(out[1].pos[0]) + float(dp2[0]) - p1x
                    cy2 = float(out[1].pos[1]) + float(dp2[1]) - p1y
                    lx2, ly2, yaw2 = _clamp_u1_scalar(m1, c1 * cx2 + s1 * cy2, -s1 * cx2 + c1 * cy2, out[1].yaw - psi1)
                    out[1].pos = np.array([p1x + c1 * lx2 - s1 * ly2, p1y + s1 * lx2 + c1 * ly2, float(ps[2])], dtype=np.float64)
                    out[1].yaw = _wrap_pi(psi1 + yaw2)
                    if math.hypot(float(dp2[0]), float(dp2[1])) > 1e-5:
                        moved = True
            if not moved:
                break

        # O(1) 7-candidate saddle-escape rescue ONLY if u1 is unlocked and gradient push remained < 0.0
        if not is_u1_locked:
            sw_x0 = None if p_sw_xy is None else float(p_sw_xy[0])
            sw_y0 = None if p_sw_xy is None else float(p_sw_xy[1])

            def _eval_u1_clr(wx: float, wy: float) -> float:
                c_val = 1.0
                if esdf is not None:
                    if fast_esdf:
                        c_val = _esdf_clearance_fast(esdf, [wx], [wy], st_x, st_y, c_st, s_st, 0, sw_x0, sw_y0)
                    else:
                        xy_k = np.array([wx, wy], dtype=np.float64)
                        df, _ = esdf.sample(xy_k, p0, psis, body=False)
                        db, _ = esdf.sample(0.5 * (p0 + xy_k), p0, psis, body=True)
                        c_val = min(df - esdf.radius(False), db - esdf.radius(True))
                        if p_sw_xy is not None:
                            r_swc = _SWING_MID_FOOT_RADIUS + esdf.margin
                            for a_sw in (0.50, 0.75):
                                dsw, _ = esdf.sample((1.0 - a_sw) * p_sw_xy + a_sw * xy_k, p0, psis, body=False)
                                c_val = min(c_val, dsw - r_swc)
                if rep_obs:
                    c_obs = _dual_envelope_tubes_clearance(
                        [wx], [wy], [out[0].step_duration], [out[0].ds_duration],
                        st_x, st_y, rep_obs, t_now=t_now, phi=phi_eff, margin=obs_margin, sw_x=sw_x0, sw_y=sw_y0,
                    )
                    c_val = min(c_val, c_obs)
                return c_val

            cur_clr = _eval_u1_clr(float(out[0].pos[0]), float(out[0].pos[1]))
            if cur_clr < 0.0:
                sy = 1.0 if m0 == MODE_LEFT_SWING else -1.0
                x0, y0 = float(u1_orig_loc[0]), float(u1_orig_loc[1])
                y_nom = sy * G1_NOMINAL_STANCE_WIDTH
                y_out = sy * (G1_MAX_LATERAL_Y - 0.02)
                y_in = sy * (G1_MIN_LATERAL_Y + 0.01)
                cands = (
                    (x0, y_out),
                    (x0, y_in),
                    (0.5 * x0, y0),
                    (0.5 * x0, y_out),
                    (0.25 * x0, y_out),
                    (0.0, y_out),
                    (0.0, y_nom) if x0 >= 0.0 else (-0.10, y_nom),
                )
                best_clr = cur_clr
                best_score = min(cur_clr, 0.02) - 0.15 * math.hypot(
                    float(out[0].pos[0] - u1_orig_xy[0]), float(out[0].pos[1] - u1_orig_xy[1])
                )
                best_pose: tuple[np.ndarray, float] | None = None
                for cx_l, cy_l in cands:
                    loc_c = np.array([cx_l, cy_l, 0.0], dtype=np.float64)
                    if r_reach_u1 is not None and p_sw_loc is not None:
                        dv = loc_c[:2] - p_sw_loc[:2]
                        dd = math.hypot(float(dv[0]), float(dv[1]))
                        if dd > r_reach_u1 and dd > 1e-9:
                            loc_c[:2] = p_sw_loc[:2] + dv * (r_reach_u1 / dd)
                    loc_c, yaw_c = clamp_u1_local_np(m0, loc_c, float(u1_orig_yaw))
                    pw_c, psiw_c = local_to_world_pose_np(loc_c, yaw_c, ps, psis)
                    pw_c[2] = float(ps[2])
                    c_clr = _eval_u1_clr(float(pw_c[0]), float(pw_c[1]))
                    if c_clr > cur_clr + 0.01:
                        sc = min(c_clr, 0.02) - 0.15 * math.hypot(
                            float(pw_c[0] - u1_orig_xy[0]), float(pw_c[1] - u1_orig_xy[1])
                        )
                        if (best_clr < 0.0 and c_clr >= 0.0) or (
                            (c_clr >= 0.0) == (best_clr >= 0.0) and sc > best_score
                        ):
                            best_clr = c_clr
                            best_score = sc
                            best_pose = (pw_c, float(psiw_c))
                if best_pose is not None:
                    out[0].pos, out[0].yaw = best_pose
                    if len(out) >= 2:
                        loc2, yaw2 = world_to_local_pose_np(out[1].pos, out[1].yaw, out[0].pos, out[0].yaw)
                        loc2, yaw2 = clamp_u1_local_np(m1, loc2, float(yaw2))
                        pw2, psiw2 = local_to_world_pose_np(loc2, yaw2, out[0].pos, out[0].yaw)
                        pw2[2] = float(ps[2])
                        out[1].pos, out[1].yaw = pw2, float(psiw2)

        for idx, (dp_k, dpsi_k) in enumerate(tail_rel, start=2):
            pw_k, psiw_k = local_to_world_pose_np(dp_k, dpsi_k, out[idx - 1].pos, out[idx - 1].yaw)
            pw_k[2] = float(ps[2])
            out[idx].pos, out[idx].yaw = pw_k, float(psiw_k)
        return out

    def _build_capture_step_fuse(
        self,
        eff_mode: int,
        stance_foot: int,
        ps: np.ndarray,
        psis: float,
        xi: np.ndarray,
        *,
        phi_eff: float,
        t_cur_step: float,
        is_u1_locked: bool,
        locked_step1: FootstepTarget | None,
        same_active_step: bool,
        t_now: float,
        p_sw_loc: np.ndarray | None,
        p_sw_xy: np.ndarray | None,
    ) -> list[FootstepTarget]:
        """Pure-NumPy 1-step LIPM capture recovery placing u_1 at xi_td (full G1 bounds) & u_2 squaring up."""
        expected_swing = 1 - stance_foot
        sign_y = 1.0 if expected_swing == FOOT_LEFT else -1.0
        next_mode = MODE_RIGHT_SWING if eff_mode == MODE_LEFT_SWING else MODE_LEFT_SWING
        ds_def = self.cfg.ds_dwell_default_s
        t2_dur = 0.36

        if is_u1_locked and locked_step1 is not None:
            s1 = locked_step1.copy()
            s1.t_start = float(t_now)
            dt1 = max(0.02, (1.0 - phi_eff) * s1.step_duration)
            s1.t_end = float(t_now) + dt1 + s1.ds_duration
            xi_td1 = ps[:2] + math.exp(self.cfg.omega_0 * dt1) * (xi - ps[:2])
            xi_td2 = s1.pos[:2] + math.exp(self.cfg.omega_0 * (t2_dur + s1.ds_duration)) * (xi_td1 - s1.pos[:2])
            loc2_raw, _ = world_to_local_pose_np(
                np.array([xi_td2[0], xi_td2[1], float(ps[2])], dtype=np.float64), s1.yaw, s1.pos, s1.yaw
            )
            loc2, yaw2 = clamp_u1_local_np(next_mode, loc2_raw, 0.0)
            p2, psi2 = local_to_world_pose_np(loc2, yaw2, s1.pos, s1.yaw)
            p2[2] = float(ps[2])
            s2 = FootstepTarget(
                foot=stance_foot,
                pos=p2,
                yaw=float(psi2),
                step_duration=t2_dur,
                ds_duration=ds_def,
                is_stop=False,
                t_start=s1.t_end,
                t_end=s1.t_end + t2_dur + ds_def,
            )
            return self._analytic_push_steps(
                [s1, s2], eff_mode, ps, psis, is_u1_locked=True, t_now=t_now, phi_eff=phi_eff, p_sw_xy=p_sw_xy
            )

        t1 = _clip(t_cur_step, G1_STEP_T_MIN, G1_STEP_T_MAX) if same_active_step else 0.34
        dt1 = max(0.02, (1.0 - phi_eff) * t1)
        xi_td1 = ps[:2] + math.exp(self.cfg.omega_0 * dt1) * (xi - ps[:2])
        c_st, s_st = math.cos(psis), math.sin(psis)
        dx_w = float(xi_td1[0] - ps[0])
        dy_w = float(xi_td1[1] - ps[1])
        loc1 = np.array([c_st * dx_w + s_st * dy_w, -s_st * dx_w + c_st * dy_w, 0.0], dtype=np.float64)
        if same_active_step and phi_eff > 0.05 and p_sw_loc is not None:
            r_max = max(0.0, self.cfg.v_swing_max * dt1)
            dv = loc1[:2] - p_sw_loc[:2]
            dd = math.hypot(float(dv[0]), float(dv[1]))
            if dd > r_max and dd > 1e-9:
                loc1[:2] = p_sw_loc[:2] + dv * (r_max / dd)
        loc1, yaw1 = clamp_u1_local_np(eff_mode, loc1, 0.0)
        p1, psi1 = local_to_world_pose_np(loc1, yaw1, ps, psis)
        p1[2] = float(ps[2])
        s1 = FootstepTarget(
            foot=expected_swing,
            pos=p1,
            yaw=float(psi1),
            step_duration=t1,
            ds_duration=ds_def,
            is_stop=False,
            t_start=float(t_now),
            t_end=float(t_now) + dt1 + ds_def,
        )

        # If u1 hit kinematic reach limit short of xi_td1, let u2 catch residual xi_td2; else square up next to u1
        if math.hypot(float(xi_td1[0] - p1[0]), float(xi_td1[1] - p1[1])) > 0.04:
            xi_td2 = p1[:2] + math.exp(self.cfg.omega_0 * (t2_dur + ds_def)) * (xi_td1 - p1[:2])
            loc2_raw, _ = world_to_local_pose_np(
                np.array([xi_td2[0], xi_td2[1], float(ps[2])], dtype=np.float64), float(psi1), p1, float(psi1)
            )
        else:
            loc2_raw = np.array([0.0, -sign_y * G1_NOMINAL_STANCE_WIDTH, 0.0], dtype=np.float64)
        loc2, yaw2 = clamp_u1_local_np(next_mode, loc2_raw, 0.0)
        p2, psi2 = local_to_world_pose_np(loc2, yaw2, p1, float(psi1))
        p2[2] = float(ps[2])
        s2 = FootstepTarget(
            foot=stance_foot,
            pos=p2,
            yaw=float(psi2),
            step_duration=t2_dur,
            ds_duration=ds_def,
            is_stop=False,
            t_start=s1.t_end,
            t_end=s1.t_end + t2_dur + ds_def,
        )
        return self._analytic_push_steps(
            [s1, s2],
            eff_mode,
            ps,
            psis,
            is_u1_locked=False,
            t_now=t_now,
            phi_eff=phi_eff,
            p_sw_loc=p_sw_loc,
            p_sw_xy=p_sw_xy,
            same_active_step=same_active_step,
        )

    def _build_closing_snap_steps(
        self,
        eff_mode: int,
        stance_foot: int,
        ps: np.ndarray,
        psis: float,
        xi: np.ndarray,
        *,
        phi_eff: float,
        t_cur_step: float,
        is_u1_locked: bool,
        locked_step1: FootstepTarget | None,
        same_active_step: bool,
        t_now: float,
        target_yaw: float,
        p_sw_loc: np.ndarray | None,
        p_sw_xy: np.ndarray | None = None,
    ) -> list[FootstepTarget]:
        expected_swing = 1 - stance_foot
        sign_y = 1.0 if expected_swing == FOOT_LEFT else -1.0
        next_mode = MODE_RIGHT_SWING if eff_mode == MODE_LEFT_SWING else MODE_LEFT_SWING
        ds_stop = self.cfg.ds_dwell_stop_s

        if is_u1_locked and locked_step1 is not None:
            s1 = locked_step1.copy()
            s1.t_start = float(t_now)
            dt1 = max(0.02, (1.0 - phi_eff) * s1.step_duration)
            s1.t_end = float(t_now) + dt1 + s1.ds_duration
            dpsi2 = float(wrap_to_pi_np(target_yaw - s1.yaw))
            loc2, yaw2 = clamp_u1_local_np(next_mode, np.array([0.0, -sign_y * G1_NOMINAL_STANCE_WIDTH, 0.0]), dpsi2)
            p2, psi2 = local_to_world_pose_np(loc2, yaw2, s1.pos, s1.yaw)
            p2[2] = float(ps[2])
            s2 = FootstepTarget(
                foot=stance_foot,
                pos=p2,
                yaw=float(psi2),
                step_duration=0.36,
                ds_duration=ds_stop,
                is_stop=True,
                t_start=s1.t_end,
                t_end=s1.t_end + 0.36 + ds_stop,
            )
            return self._analytic_push_steps(
                [s1, s2], eff_mode, ps, psis, is_u1_locked=True, t_now=t_now, phi_eff=phi_eff, p_sw_xy=p_sw_xy
            )

        t1 = _clip(t_cur_step, G1_STEP_T_MIN, G1_STEP_T_MAX) if same_active_step else 0.36
        dt1 = max(0.02, (1.0 - phi_eff) * t1)
        xi_td = ps[:2] + math.exp(self.cfg.omega_0 * dt1) * (xi - ps[:2])
        c_st, s_st = math.cos(psis), math.sin(psis)
        dx_xi = c_st * float(xi_td[0] - ps[0]) + s_st * float(xi_td[1] - ps[1])
        dx1 = _clip(dx_xi, -G1_DS_MAX_STAGGER_X, G1_DS_MAX_STAGGER_X)
        dpsi1 = float(wrap_to_pi_np(target_yaw - psis))
        loc1 = np.array([dx1, sign_y * G1_NOMINAL_STANCE_WIDTH, 0.0], dtype=np.float64)
        if same_active_step and phi_eff > 0.05 and p_sw_loc is not None:
            r_max = max(0.0, self.cfg.v_swing_max * dt1)
            dv = loc1[:2] - p_sw_loc[:2]
            dd = math.hypot(float(dv[0]), float(dv[1]))
            if dd > r_max and dd > 1e-9:
                loc1[:2] = p_sw_loc[:2] + dv * (r_max / dd)
        loc1, yaw1 = clamp_u1_local_np(eff_mode, loc1, dpsi1)
        p1, psi1 = local_to_world_pose_np(loc1, yaw1, ps, psis)
        p1[2] = float(ps[2])
        s1 = FootstepTarget(
            foot=expected_swing,
            pos=p1,
            yaw=float(psi1),
            step_duration=t1,
            ds_duration=ds_stop,
            is_stop=True,
            t_start=float(t_now),
            t_end=float(t_now) + dt1 + ds_stop,
        )
        loc2, yaw2 = clamp_u1_local_np(next_mode, np.array([0.0, -sign_y * G1_NOMINAL_STANCE_WIDTH, 0.0]), 0.0)
        p2, psi2 = local_to_world_pose_np(loc2, yaw2, p1, float(psi1))
        p2[2] = float(ps[2])
        s2 = FootstepTarget(
            foot=stance_foot,
            pos=p2,
            yaw=float(psi2),
            step_duration=0.36,
            ds_duration=ds_stop,
            is_stop=True,
            t_start=s1.t_end,
            t_end=s1.t_end + 0.36 + ds_stop,
        )
        return self._analytic_push_steps(
            [s1, s2],
            eff_mode,
            ps,
            psis,
            is_u1_locked=False,
            t_now=t_now,
            phi_eff=phi_eff,
            p_sw_loc=p_sw_loc,
            p_sw_xy=p_sw_xy,
            same_active_step=same_active_step,
        )

    def _emit_ds_stop(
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
        self._in_ds_stop = True
        self._teacher_start = None
        self._locked_u1_local = None
        self._locked_stop1 = False
        self._last_mode = MODE_DS_STOP
        self._latched_g_step = None
        ds_stop = self.cfg.ds_dwell_stop_s
        stance_L = FootstepTarget(foot=FOOT_LEFT, pos=pL3.copy(), yaw=psiL, step_duration=0.0, ds_duration=ds_stop, is_stop=True)
        hold_R = FootstepTarget(foot=FOOT_RIGHT, pos=pR3.copy(), yaw=psiR, step_duration=0.0, ds_duration=ds_stop, is_stop=True)
        hold_L = FootstepTarget(foot=FOOT_LEFT, pos=pL3.copy(), yaw=psiL, step_duration=0.0, ds_duration=ds_stop, is_stop=True)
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
        diag = EgoPathPlanDiagnostics(
            fallback_tier=_TIER_DS_STOP,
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

    # ------------------------------------------------------------------ Public Planning Entry Points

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
        """Choose first swing mode when exiting ``MODE_DS_STOP`` via 2-row teacher startup."""
        if obstacles is not None:
            self.set_obstacles(obstacles)
        if self._path_expire_t is not None and float(t_now) > float(self._path_expire_t):
            self._stop_req = True
            self._path_dirty = True
        if self._stop_req or self._path is None:
            return MODE_DS_STOP

        pL3, pR3 = _as_pos3(p_left), _as_pos3(p_right)
        psiL, psiR = float(wrap_to_pi_np(psi_left)), float(wrap_to_pi_np(psi_right))
        mid_xy = 0.5 * (pL3[:2] + pR3[:2])
        mid_yaw = float(wrap_to_pi_np(psiL + 0.5 * wrap_to_pi_np(psiR - psiL)))
        self._last_mid_xy, self._last_mid_yaw = mid_xy.copy(), mid_yaw
        s_cur, _, _, _ = self._update_path_cursor(mid_xy, mid_yaw, commit=False)
        if self._is_terminal_reached(mid_xy, mid_yaw, s_cur):
            return MODE_DS_STOP

        self._pull_perception()
        if xi_dcm is not None:
            xi = np.asarray(xi_dcm, dtype=np.float64)[:2]
        elif com_pos_xy is not None and com_vel_xy is not None:
            xi = np.asarray(com_pos_xy, dtype=np.float64)[:2] + np.asarray(com_vel_xy, dtype=np.float64)[:2] / self.cfg.omega_0
        else:
            xi = mid_xy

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
        p_rl, yaw_rl = world_to_local_pose_np(pR3, psiR, pL3, psiL)
        local_ref_l = self._build_local_ref_path(pL3, psiL, s_cur, False, mid_xy, mid_yaw)
        self._teacher_start = self._teacher_startup(
            obs34, local_ref_l, self._sanitize_xi_contact(xi_contact_hat), np.array((*p_rl[:2], yaw_rl), dtype=np.float32)
        )
        return MODE_LEFT_SWING if self._teacher_start[3] else MODE_RIGHT_SWING

    def plan_step(
        self,
        mode: int | str,
        p_left: np.ndarray,
        psi_left: float,
        p_right: np.ndarray,
        psi_right: float,
        *,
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
        obstacles: Sequence[DynamicObstacleTube] | None = None,
        step_id: int | None = None,
        force_astar: bool = False,
        ds_canonical_u2: bool = False,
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
        teacher_step_delta: np.ndarray | None = None,
    ) -> FootstepPlan:
        """Execute one thin ego-path planning tick (O(1) ``HOLD_STEP`` or touchdown replan)."""
        _ = vis_obj_rel_stance, vis_obj_world, vis_valid, fk_step_delta, force_astar
        t0_wall = time.perf_counter()
        req_mode = parse_mode(mode)
        phi_c = 0.0 if phi < 0.0 else (1.0 if phi > 1.0 else float(phi))
        if obstacles is not None:
            self.set_obstacles(obstacles)

        # Watchdog check FIRST (even before HOLD_STEP)
        if self._path_expire_t is not None and float(t_now) > float(self._path_expire_t) and not self._stop_req:
            self._stop_req = True
            self._path_dirty = True

        # ------------------------------------------------------------------ 1. True O(1) HOLD_STEP Fast-Path (< 0.05 ms)
        if req_mode != MODE_DS_STOP and not force_replan and self._committed_steps and self._latched_g_step is not None:
            st_f = FOOT_RIGHT if req_mode == MODE_LEFT_SWING else FOOT_LEFT
            same_step = (
                self._last_mode == req_mode
                and self._last_stance_foot == st_f
                and (step_id is None or self._last_step_id is None or step_id == self._last_step_id)
                and phi_c >= self._last_phi - 0.25
                and phi_c > 1e-6
                and self._committed_steps[0].foot == (1 - st_f)
            )
            if same_step:
                trigger_reason: str | None = None
                if not self._stop_committed:
                    # Trigger 1: upstream path/stop change (checked ONLY when _path_dirty is True)
                    if self._path_dirty:
                        if bool(self._stop_req) != bool(self._committed_stop_req):
                            trigger_reason = "path_jump"
                        elif self._committed_local_ref_path is not None:
                            ps_h = _as_pos3(p_right if st_f == FOOT_RIGHT else p_left)
                            psis_h = float(wrap_to_pi_np(psi_right if st_f == FOOT_RIGHT else psi_left))
                            pL_h, pR_h = _as_pos3(p_left), _as_pos3(p_right)
                            mid_h = 0.5 * (pL_h[:2] + pR_h[:2])
                            myaw_h = float(wrap_to_pi_np(psi_left + 0.5 * wrap_to_pi_np(psi_right - psi_left)))
                            s_h, _, _, _ = self._update_path_cursor(mid_h, myaw_h, commit=False)
                            ref_h = self._build_local_ref_path(ps_h, psis_h, s_h, self._stop_req, mid_h, myaw_h)
                            if self._check_path_jump_trigger(ref_h, self._stop_req):
                                trigger_reason = "path_jump"
                            else:
                                self._path_dirty = False
                        else:
                            self._path_dirty = False
                    # Trigger 2: dynamic near-field hard intrusion (ONLY when moving obs present, phi < 0.65, cooldown ok)
                    if (
                        trigger_reason is None
                        and self._dyn_obs_packed
                        and phi_c < self.cfg.phi_retarget_max
                        and (
                            float(t_now) - self._last_dyn_replan_t >= _DYN_REPLAN_COOLDOWN_S - 1e-9
                            or float(t_now) < self._last_dyn_replan_t - 1e-9
                        )
                    ):
                        n_d = min(self.cfg.dyn_horizon_steps, len(self._committed_steps))
                        ps_arr = p_right if st_f == FOOT_RIGHT else p_left
                        sw_arr = p_swing_est if p_swing_est is not None else (p_left if st_f == FOOT_RIGHT else p_right)
                        clr_d = _dual_envelope_tubes_packed(
                            [float(s.pos[0]) for s in self._committed_steps[:n_d]],
                            [float(s.pos[1]) for s in self._committed_steps[:n_d]],
                            [s.step_duration for s in self._committed_steps[:n_d]],
                            [s.ds_duration for s in self._committed_steps[:n_d]],
                            float(ps_arr[0]),
                            float(ps_arr[1]),
                            self._dyn_obs_packed,
                            t_now=t_now,
                            phi=phi_c,
                            margin=0.0,
                            sw_x=float(sw_arr[0]),
                            sw_y=float(sw_arr[1]),
                        )
                        if clr_d < 0.0 and (
                            self._committed_dyn_clr >= 0.0 or clr_d < self._committed_dyn_clr - _DYN_REPLAN_HYST_M
                        ):
                            trigger_reason = "dyn_intrusion"

                if trigger_reason is None:
                    g_step = self._latched_g_step.copy()
                    t_rem = max(0.0, (1.0 - phi_c) * self._locked_t1)
                    g_step[8] = math.sin(math.pi * phi_c)
                    g_step[9] = math.cos(math.pi * phi_c)
                    g_step[10] = t_rem
                    self._last_phi = phi_c
                    self._last_step_id = step_id
                    is_frozen = phi_c > self.cfg.phi_retarget_max
                    total_ms = (time.perf_counter() - t0_wall) * 1e3
                    diag = EgoPathPlanDiagnostics(
                        fallback_tier=_TIER_HOLD_STEP,
                        selected_mode=self._cached_selected_mode,
                        p_feasible=self._cached_p_feasible,
                        mode_p_feasible=self._cached_mode_p_feasible,
                        mode_obs_clear=self._cached_mode_obs_clear,
                        mode_ranking=self._cached_mode_ranking,
                        mode_min_clearance_m=self._cached_mode_min_clr,
                        total_ms=total_ms,
                        path_s=self._last_path_s,
                        path_progress=self._last_path_progress,
                        path_lat_err=self._last_path_lat_err,
                        path_yaw_err=self._last_path_yaw_err,
                        replanned=False,
                        u1_locked=is_frozen,
                        qp_feasible=self._committed_qp_feasible,
                    )
                    self._record_diagnostics(diag)
                    assert self._committed_stance_target is not None
                    plan = FootstepPlan(
                        mode=req_mode,
                        stance_foot=self._committed_stance_target,
                        steps=list(self._committed_steps),
                        phi=phi_c,
                        t_rem=t_rem,
                        xi_0=self._committed_xi_0,
                        xi_traj=self._committed_xi_traj,
                        g_step=g_step,
                        qp_feasible=self._committed_qp_feasible,
                        used_capture_stop=self._committed_used_capture_stop,
                        mid_swing_frozen=is_frozen,
                        anchor_source=self._committed_anchor_source,
                        solve_time_ms=total_ms,
                    )
                    plan.diagnostics = diag  # type: ignore[attr-defined]
                    return plan
                replan_reason = trigger_reason
            else:
                replan_reason = "new_step"
        else:
            replan_reason = "force" if force_replan else "new_step"

        # ------------------------------------------------------------------ 2. Replan / Touchdown / DS-Stop State
        pL3 = (
            p_left
            if (isinstance(p_left, np.ndarray) and p_left.dtype == np.float64 and p_left.shape == (3,))
            else _as_pos3(p_left)
        )
        pR3 = (
            p_right
            if (isinstance(p_right, np.ndarray) and p_right.dtype == np.float64 and p_right.shape == (3,))
            else _as_pos3(p_right)
        )
        psiL, psiR = _wrap_pi(float(psi_left)), _wrap_pi(float(psi_right))
        mid_x = 0.5 * (float(pL3[0]) + float(pR3[0]))
        mid_y = 0.5 * (float(pL3[1]) + float(pR3[1]))
        mid_xy = np.array([mid_x, mid_y], dtype=np.float64)
        mid_yaw = _wrap_pi(psiL + 0.5 * _wrap_pi(psiR - psiL))
        self._last_mid_xy, self._last_mid_yaw = mid_xy, mid_yaw
        if xi_dcm is not None:
            xi = np.array([float(xi_dcm[0]), float(xi_dcm[1])], dtype=np.float64)
        elif com_pos_xy is not None and com_vel_xy is not None:
            inv_w = 1.0 / self.cfg.omega_0
            xi = np.array(
                [float(com_pos_xy[0]) + float(com_vel_xy[0]) * inv_w, float(com_pos_xy[1]) + float(com_vel_xy[1]) * inv_w],
                dtype=np.float64,
            )
        else:
            xi = mid_xy.copy()

        path_s, path_progress, path_lat_err, path_yaw_err = self._update_path_cursor(mid_xy, mid_yaw, commit=True)
        self._last_path_s, self._last_path_progress = path_s, path_progress
        self._last_path_lat_err, self._last_path_yaw_err = path_lat_err, path_yaw_err
        anchor_source = "se2_path" if self._path is not None else "direct"
        is_stop_req = bool(self._stop_req or self._path is None)
        terminal_reached = self._is_terminal_reached(mid_xy, mid_yaw, path_s)
        want_stop = is_stop_req or terminal_reached or self._stop_committed

        # Check transition into MODE_DS_STOP
        enter_ds = False
        if req_mode == MODE_DS_STOP and (not exit_ds or want_stop):
            enter_ds = True
        elif req_mode != MODE_DS_STOP and want_stop and phi_c <= 0.08:
            cL, sL = math.cos(psiL), math.sin(psiL)
            dx_rl = float(pR3[0]) - float(pL3[0])
            dy_rl = float(pR3[1]) - float(pL3[1])
            stagger_x = abs(cL * dx_rl + sL * dy_rl)
            lat_w = -(-sL * dx_rl + cL * dy_rl)
            compact_loose = stagger_x <= G1_DS_MAX_STAGGER_X + 0.08 and (G1_MIN_LATERAL_Y - 0.03) <= lat_w <= (G1_MAX_LATERAL_Y + 0.04)
            compact_tight = stagger_x <= G1_DS_MAX_STAGGER_X + 0.06 and (G1_MIN_LATERAL_Y - 0.02) <= lat_w <= (G1_MAX_LATERAL_Y + 0.02)
            v_com_mag: float | None = None
            if v_com_local is not None:
                v_com_mag = math.hypot(float(v_com_local[0]), float(v_com_local[1]))
            elif com_vel_xy is not None:
                v_com_mag = math.hypot(float(com_vel_xy[0]), float(com_vel_xy[1]))
            vel_ok = v_com_mag is None or v_com_mag <= 0.36
            if (self._prev_step_was_stop and compact_loose) or (compact_tight and vel_ok) or self._closing_steps_taken >= 2:
                enter_ds = True

        if enter_ds:
            ps_ds = pL3 if req_mode == MODE_DS_STOP else (pR3 if req_mode == MODE_LEFT_SWING else pL3)
            psis_ds = psiL if req_mode == MODE_DS_STOP else (psiR if req_mode == MODE_LEFT_SWING else psiL)
            self._committed_local_ref_path = self._build_local_ref_path(ps_ds, psis_ds, path_s, is_stop_req, mid_xy, mid_yaw)
            self._committed_stop_req = bool(is_stop_req)
            self._path_dirty = False
            return self._emit_ds_stop(
                pL3, psiL, pR3, psiR, xi,
                anchor_source=anchor_source, ds_canonical_u2=ds_canonical_u2,
                path_s=path_s, path_progress=path_progress, path_lat_err=path_lat_err, path_yaw_err=path_yaw_err,
                t0_wall=t0_wall,
            )

        self._in_ds_stop = False
        self._pull_perception()
        xi_c_f32 = self._sanitize_xi_contact(xi_contact_hat)
        sampler_ms = 0.0
        landability_ms = 0.0

        # Handle DS-stop exit directly inside plan_step if exit_ds=True
        is_ds_exit_startup = False
        startup = self._teacher_start
        self._teacher_start = None
        teacher_decoded: DecodedSamplerOutput | None = None
        teacher_obs_core: np.ndarray | None = None
        ds_first_swing_is_left = False

        if req_mode == MODE_DS_STOP and exit_ds:
            obs34_ds = self._build_obs_state_34(
                MODE_DS_STOP, 1.0, 0.0, pL3, psiL, pR3, psiR, xi,
                com_pos_xy=com_pos_xy, com_vel_xy=com_vel_xy,
                pelvis_pos_local=pelvis_pos_local, pelvis_yaw_local=pelvis_yaw_local,
                v_com_local=v_com_local, swing_vel_local=swing_vel_local,
                proj_grav_b=proj_grav_b, ang_vel_b=ang_vel_b,
            )
            p_rl, yaw_rl = world_to_local_pose_np(pR3, psiR, pL3, psiL)
            local_ref_l = self._build_local_ref_path(pL3, psiL, path_s, is_stop_req, mid_xy, mid_yaw)
            teacher_decoded, teacher_obs_core, sampler_ms, ds_first_swing_is_left = self._teacher_startup(
                obs34_ds, local_ref_l, xi_c_f32, np.array((*p_rl[:2], yaw_rl), dtype=np.float32)
            )
            eff_mode = MODE_LEFT_SWING if ds_first_swing_is_left else MODE_RIGHT_SWING
            phi_eff = 0.0
            is_ds_exit_startup = True
        else:
            eff_mode = req_mode
            phi_eff = phi_c
            if startup is not None and not want_stop and ((eff_mode == MODE_LEFT_SWING) == startup[3]):
                teacher_decoded, teacher_obs_core, sampler_ms, ds_first_swing_is_left = startup
                is_ds_exit_startup = True

        stance_foot = FOOT_RIGHT if eff_mode == MODE_LEFT_SWING else FOOT_LEFT
        expected_swing = 1 - stance_foot
        ps, psis = (pR3, psiR) if stance_foot == FOOT_RIGHT else (pL3, psiL)
        psw, psisw = (pL3, psiL) if stance_foot == FOOT_RIGHT else (pR3, psiR)

        same_active_step = (
            not is_ds_exit_startup
            and self._locked_u1_local is not None
            and self._last_mode == eff_mode
            and self._last_stance_foot == stance_foot
            and (step_id is None or self._last_step_id is None or step_id == self._last_step_id)
            and phi_eff >= self._last_phi - 0.25
        )
        is_u1_locked = (not is_ds_exit_startup) and (phi_eff > self.cfg.phi_retarget_max)
        if is_u1_locked and not same_active_step and active_u1_local is not None:
            au = np.asarray(active_u1_local, dtype=np.float64).reshape(-1)
            self._locked_u1_local = np.array([float(au[0]), float(au[1]), float(au[2]) if au.size >= 3 else 0.0], dtype=np.float64)
            self._locked_u1_yaw = (
                float(wrap_to_pi_np(active_u1_yaw))
                if active_u1_yaw is not None
                else (math.atan2(float(au[4]), float(au[3])) if au.size >= 5 else 0.0)
            )
            self._locked_t1 = float(np.clip(float(active_t1_dur), G1_STEP_T_MIN, G1_STEP_T_MAX)) if (active_t1_dur is not None and float(active_t1_dur) > 0.0) else 0.42
            self._locked_stop1 = False if active_stop_1 is None else bool(float(active_stop_1) >= 0.5)
            same_active_step = True

        t_cur_step = (
            self._locked_t1
            if same_active_step
            else (
                float(np.clip(float(active_t1_dur), G1_STEP_T_MIN, G1_STEP_T_MAX))
                if (active_t1_dur is not None and float(active_t1_dur) > 0.0)
                else 0.42
            )
        )
        locked_step1: FootstepTarget | None = None
        if is_u1_locked and self._locked_u1_local is not None:
            pw_l, psiw_l = local_to_world_pose_np(self._locked_u1_local, self._locked_u1_yaw, ps, psis)
            pw_l[2] = float(ps[2])
            locked_step1 = FootstepTarget(
                foot=expected_swing,
                pos=pw_l,
                yaw=float(psiw_l),
                step_duration=self._locked_t1,
                ds_duration=self.cfg.ds_dwell_stop_s if self._locked_stop1 else self.cfg.ds_dwell_default_s,
                is_stop=self._locked_stop1,
            )

        p_sw_cur = psw if p_swing_est is None else _as_pos3(p_swing_est, default_z=float(ps[2]))
        local_ref_path = self._build_local_ref_path(ps, psis, path_s, is_stop_req, mid_xy, mid_yaw)
        is_new_step = is_ds_exit_startup or not same_active_step or phi_eff <= 1e-6
        st_x, st_y, st_z = float(ps[0]), float(ps[1]), float(ps[2])
        c_st, s_st = math.cos(psis), math.sin(psis)

        def _get_p_sw_loc() -> np.ndarray:
            d_x = float(p_sw_cur[0]) - st_x
            d_y = float(p_sw_cur[1]) - st_y
            return np.array([c_st * d_x + s_st * d_y, -s_st * d_x + c_st * d_y, float(p_sw_cur[2]) - st_z], dtype=np.float64)

        # ------------------------------------------------------------------ 3. Atomic Closing Snap
        if want_stop:
            target_yaw = self._path_psi_list[-1] if (terminal_reached and self._path is not None and self._path_psi_list) else psis
            close_steps = self._build_closing_snap_steps(
                eff_mode, stance_foot, ps, psis, xi,
                phi_eff=phi_eff, t_cur_step=t_cur_step,
                is_u1_locked=is_u1_locked, locked_step1=locked_step1,
                same_active_step=same_active_step, t_now=t_now,
                target_yaw=target_yaw, p_sw_loc=_get_p_sw_loc(), p_sw_xy=p_sw_cur[:2],
            )
            self._stop_committed = True
            self._prev_step_was_stop = bool(close_steps[0].is_stop)
            if close_steps[0].is_stop:
                self._closing_steps_taken += 1
            return self._commit_and_emit(
                eff_mode=eff_mode, stance_foot=stance_foot, ps=ps, psis=psis, xi=xi,
                phi_eff=phi_eff, steps=close_steps, tier=_TIER_CLOSING_SNAP,
                selected_mode=None, p_feasible=None,
                mode_p_feasible=(0.0, 0.0, 0.0), mode_obs_clear=(True, True, True),
                mode_ranking=(), mode_min_clr=(10.0, 10.0, 10.0),
                sampler_ms=sampler_ms, landability_ms=0.0,
                path_s=path_s, path_progress=path_progress, path_lat_err=path_lat_err, path_yaw_err=path_yaw_err,
                is_u1_locked=is_u1_locked, step_id=step_id, t_now=t_now,
                anchor_source=anchor_source, local_ref_path=local_ref_path,
                is_stop_req=is_stop_req, replan_reason=replan_reason, t0_wall=t0_wall,
                qp_feasible=True, used_capture_stop=False,
            )

        # ------------------------------------------------------------------ 4. Teacher Inference & Unified Scoring
        if teacher_decoded is None or teacher_obs_core is None:
            obs34 = self._build_obs_state_34(
                eff_mode, phi_eff, t_cur_step, ps, psis, p_sw_cur, psisw, xi,
                com_pos_xy=com_pos_xy, com_vel_xy=com_vel_xy,
                pelvis_pos_local=pelvis_pos_local, pelvis_yaw_local=pelvis_yaw_local,
                v_com_local=v_com_local, swing_vel_local=swing_vel_local,
                proj_grav_b=proj_grav_b, ang_vel_b=ang_vel_b,
                active_u1_local=self._locked_u1_local if is_u1_locked else active_u1_local,
                active_u1_yaw=self._locked_u1_yaw if is_u1_locked else active_u1_yaw,
                copy_out=False,
            )
            self._obs_core_buf[:14] = obs34[:14]
            self._obs_core_buf[14:29] = obs34[19:34]
            teacher_obs_core = self._obs_core_buf
            delta = self._zero_delta_f32
            shifted = self._prev_committed_steps
            if is_new_step and self._last_stance_foot is not None and self._last_stance_foot != stance_foot:
                shifted = shifted[1:]
                if teacher_step_delta is not None:
                    delta = (
                        teacher_step_delta
                        if (isinstance(teacher_step_delta, np.ndarray) and teacher_step_delta.dtype == np.float32 and teacher_step_delta.shape == (3,))
                        else np.asarray(teacher_step_delta, dtype=np.float32).reshape(3)
                    )
            elif self._last_mode == MODE_DS_STOP:
                shifted = []
            history = _encode_history_fast(shifted, st_x, st_y, psis, expected_swing, self._hist_buf, self._hist_mv)
            obs_in = self._teacher_obs(obs34, xi_c_f32)
            t_s0 = time.perf_counter()
            raw, self._teacher_hidden = self.teacher.forward_raw(
                self._teacher_grid, obs_in, local_ref_path, delta, history, self._teacher_hidden
            )
            teacher_decoded = decode_ego_output(
                raw,
                obs_in,
                quantize_duration=self.cfg.quantize_duration,
                stop_threshold=self.cfg.stop_threshold,
                phi=phi_eff,
                active_t1=self._locked_t1 if is_u1_locked else t_cur_step,
                active_stop1=float(self._locked_stop1) if is_u1_locked else float(bool(active_stop_1)),
            )
            sampler_ms += (time.perf_counter() - t_s0) * 1e3

        steps_se2 = teacher_decoded.steps_se2
        mode_p_feas, landability_ms = self._score_landability(
            teacher_obs_core,
            steps_se2,
            is_ds_exit=is_ds_exit_startup,
            first_swing_is_left=ds_first_swing_is_left,
            q_legs=q_legs,
            dq_legs=dq_legs,
            xi_contact=xi_c_f32,
        )

        # Scalar log-softmax pi logits
        pi_arr = teacher_decoded.pi_logits
        n_modes = int(steps_se2.shape[0])
        k_len = int(steps_se2.shape[1])
        pi_vals = [float(pi_arr[m]) for m in range(n_modes)]
        max_l = max(pi_vals)
        lse = max_l + math.log(sum(math.exp(v - max_l) for v in pi_vals))
        log_pi = [v - lse for v in pi_vals]
        prev_shifted = [] if replan_reason == "path_jump" else self._build_prev_shifted(expected_swing, stance_foot, is_new_step)

        esdf = self._teacher_esdf
        fast_esdf = type(esdf) is DualESDF
        n_stat = min(self.cfg.static_horizon_steps, k_len)
        n_dyn = min(self.cfg.dyn_horizon_steps, k_len)
        start_chk = 1 if (is_u1_locked and n_stat >= 2) else 0
        sw_x0, sw_y0 = float(p_sw_cur[0]), float(p_sw_cur[1])
        obs_margin = self.cfg.obs_safety_margin_m
        l_prev = len(prev_shifted)
        prev_xy = [(float(prev_shifted[k_c].pos[0]), float(prev_shifted[k_c].pos[1])) for k_c in range(min(l_prev, 4))]
        l_cont = min(k_len, len(prev_xy))
        k_score = min(k_len, max(n_stat, n_dyn, l_cont))
        need_tube_times = bool(self._dyn_obs_packed or (esdf is None and self._static_obs_packed))
        k_time = max(n_dyn if self._dyn_obs_packed else 0, n_stat if (esdf is None and self._static_obs_packed) else 0)

        s_arr = steps_se2 if steps_se2.flags.c_contiguous else np.ascontiguousarray(steps_se2)
        s_mv = memoryview(s_arr.ravel())
        mode_xs: list[list[float]] = []
        mode_ys: list[list[float]] = []
        mode_tks: list[list[float]] = []
        mode_dss: list[list[float]] = []
        ds_def = self.cfg.ds_dwell_default_s
        ds_stp = self.cfg.ds_dwell_stop_s
        stop_thr = self.cfg.stop_threshold
        atan2, cos, sin, rem = math.atan2, math.cos, math.sin, math.remainder
        stride_m = k_len * 6
        lock_ok = is_u1_locked and locked_step1 is not None
        if lock_ok:
            assert locked_step1 is not None
            lk_x, lk_y, lk_yaw = float(locked_step1.pos[0]), float(locked_step1.pos[1]), float(locked_step1.yaw)
            lk_c, lk_s = cos(lk_yaw), sin(lk_yaw)
            lk_tk, lk_stp, lk_ds = float(locked_step1.step_duration), bool(locked_step1.is_stop), float(locked_step1.ds_duration)

        # Roll out ONLY k = 0..k_score-1 via unit-vector rotation (zero trig calls for losing modes!)
        for m in range(n_modes):
            cx, cy, c_y, s_y = st_x, st_y, c_st, s_st
            xs: list[float] = []
            ys: list[float] = []
            tks: list[float] = []
            ds_durs: list[float] = []
            base_m = m * stride_m
            for k in range(k_score):
                if k == 0 and lock_ok:
                    nx, ny, c_n, s_n = lk_x, lk_y, lk_c, lk_s
                    if need_tube_times and k < k_time:
                        tks.append(lk_tk)
                        ds_durs.append(lk_ds)
                else:
                    b = base_m + k * 6
                    dx, dy = s_mv[b], s_mv[b + 1]
                    cd, sd = s_mv[b + 2], s_mv[b + 3]
                    nx = cx + c_y * dx - s_y * dy
                    ny = cy + s_y * dx + c_y * dy
                    c_n = c_y * cd - s_y * sd
                    s_n = s_y * cd + c_y * sd
                    if need_tube_times and k < k_time:
                        if k == 0 and same_active_step:
                            tk = t_cur_step
                        else:
                            tk = s_mv[b + 4]
                            if tk < G1_STEP_T_MIN:
                                tk = G1_STEP_T_MIN
                            elif tk > G1_STEP_T_MAX:
                                tk = G1_STEP_T_MAX
                        tks.append(tk)
                        ds_durs.append(ds_stp if s_mv[b + 5] >= stop_thr else ds_def)
                xs.append(nx)
                ys.append(ny)
                cx, cy, c_y, s_y = nx, ny, c_n, s_n
            mode_xs.append(xs)
            mode_ys.append(ys)
            if need_tube_times:
                mode_tks.append(tks)
                mode_dss.append(ds_durs)

        if esdf is not None and fast_esdf:
            clr_stat_list = _esdf_clearance_multi_fast(
                esdf, mode_xs, mode_ys, n_stat, st_x, st_y, c_st, s_st, start_chk, sw_x0, sw_y0
            )
        elif esdf is not None:
            clr_stat_list = []
            r_sw_c = _SWING_MID_FOOT_RADIUS + esdf.margin
            for m in range(n_modes):
                xs_m, ys_m = mode_xs[m], mode_ys[m]
                c_s = 1.0
                prev_st = ps[:2]
                prev_sw = p_sw_cur[:2]
                for k_c in range(n_stat):
                    xy_k = np.array([xs_m[k_c], ys_m[k_c]], dtype=np.float64)
                    if k_c >= start_chk:
                        d_f, _ = esdf.sample(xy_k, ps[:2], psis, body=False)
                        c_s = min(c_s, d_f - esdf.radius(False))
                        d_b, _ = esdf.sample(0.5 * (prev_st + xy_k), ps[:2], psis, body=True)
                        c_s = min(c_s, d_b - esdf.radius(True))
                        for a_sw in (0.50, 0.75):
                            d_sw, _ = esdf.sample((1.0 - a_sw) * prev_sw + a_sw * xy_k, ps[:2], psis, body=False)
                            c_s = min(c_s, d_sw - r_sw_c)
                    prev_sw = prev_st
                    prev_st = xy_k
                clr_stat_list.append(c_s)
        elif self._static_obs_packed:
            clr_stat_list = [
                _dual_envelope_tubes_packed(
                    mode_xs[m][:n_stat], mode_ys[m][:n_stat], mode_tks[m][:n_stat], mode_dss[m][:n_stat],
                    st_x, st_y, self._static_obs_packed,
                    t_now=t_now, phi=phi_eff, margin=obs_margin, start_idx=start_chk, sw_x=sw_x0, sw_y=sw_y0,
                )
                for m in range(n_modes)
            ]
        else:
            clr_stat_list = [1.0] * n_modes

        if self._dyn_obs_packed:
            clr_dyn_list = [
                _dual_envelope_tubes_packed(
                    mode_xs[m][:n_dyn], mode_ys[m][:n_dyn], mode_tks[m][:n_dyn], mode_dss[m][:n_dyn],
                    st_x, st_y, self._dyn_obs_packed,
                    t_now=t_now, phi=phi_eff, margin=obs_margin, start_idx=start_chk, sw_x=sw_x0, sw_y=sw_y0,
                )
                for m in range(n_modes)
            ]
        else:
            clr_dyn_list = [1.0] * n_modes

        mode_clr: list[float] = []
        mode_clear_b: list[bool] = []
        mode_scores: list[float] = []
        w_land, w_cp, w_cn, w_cont = self.cfg.w_land, self.cfg.w_clr_pos, self.cfg.w_clr_neg, self.cfg.w_cont
        hypot = math.hypot

        for m in range(n_modes):
            clr_s, clr_d = clr_stat_list[m], clr_dyn_list[m]
            clr_m = clr_s if clr_s < clr_d else clr_d
            mode_clr.append(clr_m)
            mode_clear_b.append(clr_m >= 0.0)
            cont_l2 = 0.0
            if l_cont > 0:
                xs_m, ys_m = mode_xs[m], mode_ys[m]
                g_pow, acc = 1.0, 0.0
                for k_c in range(l_cont):
                    px_k, py_k = prev_xy[k_c]
                    acc += g_pow * hypot(xs_m[k_c] - px_k, ys_m[k_c] - py_k)
                    g_pow *= 0.85
                cont_l2 = acc / float(l_cont)
            mode_scores.append(
                log_pi[m]
                + w_land * float(mode_p_feas[m])
                + w_cp * (clr_m if clr_m < 0.15 else 0.15)
                - w_cn * (-clr_m if clr_m < 0.0 else 0.0)
                - w_cont * cont_l2
            )

        mode_ranking = tuple(sorted(range(n_modes), key=lambda m: (-mode_scores[m], m)))
        mode_p_t = (float(mode_p_feas[0]), float(mode_p_feas[1]), float(mode_p_feas[2]))
        mode_clear_t = (bool(mode_clear_b[0]), bool(mode_clear_b[1]), bool(mode_clear_b[2]))
        mode_clr_t = (float(mode_clr[0]), float(mode_clr[1]), float(mode_clr[2]))

        # ------------------------------------------------------------------ 5. Ultra-Thin Analytic Safety Guardrail
        feasible_modes = [m for m in mode_ranking if mode_p_feas[m] >= self.cfg.p_feasible_floor]
        if not feasible_modes:
            # Extreme fall fuse ONLY (all 3 modes p_feasible < 0.35): true 1-step LIPM capture recovery
            fb_steps = self._build_capture_step_fuse(
                eff_mode, stance_foot, ps, psis, xi,
                phi_eff=phi_eff, t_cur_step=t_cur_step,
                is_u1_locked=is_u1_locked, locked_step1=locked_step1,
                same_active_step=same_active_step, t_now=t_now,
                p_sw_loc=_get_p_sw_loc(), p_sw_xy=p_sw_cur[:2],
            )
            self._prev_step_was_stop = False
            return self._commit_and_emit(
                eff_mode=eff_mode, stance_foot=stance_foot, ps=ps, psis=psis, xi=xi,
                phi_eff=phi_eff, steps=fb_steps, tier=_TIER_CAPTURE_STOP,
                selected_mode=mode_ranking[0], p_feasible=float(mode_p_feas[mode_ranking[0]]),
                mode_p_feasible=mode_p_t, mode_obs_clear=mode_clear_t,
                mode_ranking=mode_ranking, mode_min_clr=mode_clr_t,
                sampler_ms=sampler_ms, landability_ms=landability_ms,
                path_s=path_s, path_progress=path_progress, path_lat_err=path_lat_err, path_yaw_err=path_yaw_err,
                is_u1_locked=is_u1_locked, step_id=step_id, t_now=t_now,
                anchor_source=anchor_source, local_ref_path=local_ref_path,
                is_stop_req=is_stop_req, replan_reason=replan_reason, t0_wall=t0_wall,
                qp_feasible=False, used_capture_stop=True, p_sw_xy=p_sw_cur[:2],
            )

        clear_feasible = [m for m in feasible_modes if mode_clr[m] >= 0.0]
        sel_m = clear_feasible[0] if clear_feasible else feasible_modes[0]

        # Full exact rollout ONLY for the 1 winning mode sel_m
        planned_steps: list[FootstepTarget] = []
        cur_f, t_acc = stance_foot, float(t_now)
        cx, cy, cyaw = st_x, st_y, float(psis)
        base_sel = sel_m * stride_m
        for k in range(k_len):
            nxt_f = 1 - cur_f
            if k == 0 and lock_ok:
                nx, ny, nyaw, tk, is_stp, ds_k = lk_x, lk_y, lk_yaw, lk_tk, lk_stp, lk_ds
            else:
                b = base_sel + k * 6
                dx, dy = s_mv[b], s_mv[b + 1]
                dpsi = atan2(s_mv[b + 3], s_mv[b + 2])
                if k == 0 and same_active_step:
                    tk = t_cur_step
                else:
                    tk = s_mv[b + 4]
                    if tk < G1_STEP_T_MIN:
                        tk = G1_STEP_T_MIN
                    elif tk > G1_STEP_T_MAX:
                        tk = G1_STEP_T_MAX
                c_y, s_y = (c_st, s_st) if k == 0 else (cos(cyaw), sin(cyaw))
                nx, ny = cx + c_y * dx - s_y * dy, cy + s_y * dx + c_y * dy
                nyaw = rem(cyaw + dpsi, _TWO_PI)
                is_stp = s_mv[b + 5] >= stop_thr
                ds_k = ds_stp if is_stp else ds_def
            dt_sw = (1.0 - phi_eff) * tk if k == 0 else tk
            if k == 0 and dt_sw < 0.02:
                dt_sw = 0.02
            t_end = t_acc + dt_sw + ds_k
            planned_steps.append(
                FootstepTarget(
                    foot=nxt_f,
                    pos=np.array([nx, ny, st_z], dtype=np.float64),
                    yaw=nyaw,
                    step_duration=tk,
                    ds_duration=ds_k,
                    is_stop=is_stp,
                    t_start=t_acc,
                    t_end=t_end,
                )
            )
            cx, cy, cyaw = nx, ny, nyaw
            cur_f, t_acc = nxt_f, t_end

        steps_modified = False
        if mode_clr[sel_m] < 0.0:
            planned_steps = self._analytic_push_steps(
                planned_steps,
                eff_mode,
                ps,
                psis,
                is_u1_locked=is_u1_locked,
                t_now=t_now,
                phi_eff=phi_eff,
                p_sw_loc=_get_p_sw_loc(),
                p_sw_xy=p_sw_cur[:2],
                same_active_step=same_active_step,
            )
            steps_modified = True
        elif not is_u1_locked and same_active_step and phi_eff > 0.05:
            # Mid-step retarget reachability disk guard
            p_sw_loc = _get_p_sw_loc()
            d1x, d1y = float(planned_steps[0].pos[0]) - st_x, float(planned_steps[0].pos[1]) - st_y
            l1x, l1y = c_st * d1x + s_st * d1y, -s_st * d1x + c_st * d1y
            r_max = max(0.0, self.cfg.v_swing_max * (1.0 - phi_eff) * planned_steps[0].step_duration)
            dvx, dvy = l1x - float(p_sw_loc[0]), l1y - float(p_sw_loc[1])
            dd = math.hypot(dvx, dvy)
            if dd > r_max and dd > 1e-9:
                sc_r = r_max / dd
                l1x, l1y, yaw1 = _clamp_u1_scalar(
                    eff_mode, float(p_sw_loc[0]) + dvx * sc_r, float(p_sw_loc[1]) + dvy * sc_r, planned_steps[0].yaw - psis
                )
                planned_steps[0].pos = np.array([st_x + c_st * l1x - s_st * l1y, st_y + s_st * l1x + c_st * l1y, st_z], dtype=np.float64)
                planned_steps[0].yaw = _wrap_pi(psis + yaw1)
                steps_modified = True

        pre_dyn_clr: float | None = None
        if not steps_modified and start_chk == 0:
            pre_dyn_clr = (clr_dyn_list[sel_m] + obs_margin) if self._dyn_obs_packed else 10.0

        self._prev_step_was_stop = False
        return self._commit_and_emit(
            eff_mode=eff_mode, stance_foot=stance_foot, ps=ps, psis=psis, xi=xi,
            phi_eff=phi_eff, steps=planned_steps, tier=_TIER_SAMPLER,
            selected_mode=sel_m, p_feasible=float(mode_p_feas[sel_m]),
            mode_p_feasible=mode_p_t, mode_obs_clear=mode_clear_t,
            mode_ranking=mode_ranking, mode_min_clr=mode_clr_t,
            sampler_ms=sampler_ms, landability_ms=landability_ms,
            path_s=path_s, path_progress=path_progress, path_lat_err=path_lat_err, path_yaw_err=path_yaw_err,
            is_u1_locked=is_u1_locked, step_id=step_id, t_now=t_now,
            anchor_source=anchor_source, local_ref_path=local_ref_path,
            is_stop_req=is_stop_req, replan_reason=replan_reason, t0_wall=t0_wall,
            qp_feasible=True, used_capture_stop=False, p_sw_xy=p_sw_cur[:2],
            precomputed_dyn_clr=pre_dyn_clr,
        )

    def _commit_and_emit(
        self,
        *,
        eff_mode: int,
        stance_foot: int,
        ps: np.ndarray,
        psis: float,
        xi: np.ndarray,
        phi_eff: float,
        steps: list[FootstepTarget],
        tier: str,
        selected_mode: int | None,
        p_feasible: float | None,
        mode_p_feasible: tuple[float, float, float],
        mode_obs_clear: tuple[bool, bool, bool],
        mode_ranking: tuple[int, ...],
        mode_min_clr: tuple[float, float, float],
        sampler_ms: float,
        landability_ms: float,
        path_s: float,
        path_progress: float,
        path_lat_err: float,
        path_yaw_err: float,
        is_u1_locked: bool,
        step_id: int | None,
        t_now: float,
        anchor_source: str,
        local_ref_path: np.ndarray,
        is_stop_req: bool,
        replan_reason: str,
        t0_wall: float,
        qp_feasible: bool,
        used_capture_stop: bool,
        p_sw_xy: np.ndarray | None = None,
        precomputed_dyn_clr: float | None = None,
    ) -> FootstepPlan:
        s1 = steps[0]
        st_x, st_y, st_z = float(ps[0]), float(ps[1]), float(ps[2])
        c_st, s_st = math.cos(psis), math.sin(psis)
        if is_u1_locked and self._locked_u1_local is not None:
            lu = self._locked_u1_local
            u1x, u1y, u1z = float(lu[0]), float(lu[1]), float(lu[2])
            u1_yaw = self._locked_u1_yaw
            t1_out = self._locked_t1
            stop1_out = self._locked_stop1
            p1x = st_x + c_st * u1x - s_st * u1y
            p1y = st_y + s_st * u1x + c_st * u1y
            psi1 = _wrap_pi(psis + u1_yaw)
            s1.pos = np.array([p1x, p1y, st_z], dtype=np.float64)
            s1.yaw, s1.step_duration, s1.is_stop = psi1, t1_out, stop1_out
            s1.ds_duration = self.cfg.ds_dwell_stop_s if stop1_out else self.cfg.ds_dwell_default_s
        else:
            d1x, d1y = float(s1.pos[0]) - st_x, float(s1.pos[1]) - st_y
            u1x, u1y, u1_yaw = _clamp_u1_scalar(
                eff_mode, c_st * d1x + s_st * d1y, -s_st * d1x + c_st * d1y, s1.yaw - psis
            )
            u1z = float(s1.pos[2]) - st_z
            t1_out = max(G1_STEP_T_MIN, min(float(s1.step_duration), G1_STEP_T_MAX))
            stop1_out = bool(s1.is_stop)
            p1x = st_x + c_st * u1x - s_st * u1y
            p1y = st_y + s_st * u1x + c_st * u1y
            psi1 = _wrap_pi(psis + u1_yaw)
            s1.pos = np.array([p1x, p1y, st_z], dtype=np.float64)
            s1.yaw, s1.step_duration = psi1, t1_out
            self._locked_u1_local = np.array([u1x, u1y, u1z], dtype=np.float64)
            self._locked_u1_yaw = u1_yaw
            self._locked_t1 = t1_out
            self._locked_stop1 = stop1_out

        t_rem = max(0.0, (1.0 - phi_eff) * t1_out)
        if len(steps) >= 2:
            s2 = steps[1]
            c1, s1_sin = math.cos(psi1), math.sin(psi1)
            d2x, d2y = float(s2.pos[0]) - p1x, float(s2.pos[1]) - p1y
            u2x = c1 * d2x + s1_sin * d2y
            u2y = -s1_sin * d2x + c1 * d2y
            u2z = float(s2.pos[2]) - st_z
            u2_yaw = _wrap_pi(s2.yaw - psi1)
            g_step = _encode_g_step_local_fast(
                eff_mode, u1x, u1y, u1z, u1_yaw, phi_eff, t_rem,
                True, u2x, u2y, u2z, u2_yaw, 1.0 if (stop1_out or s2.is_stop) else 0.0,
            )
        else:
            g_step = _encode_g_step_local_fast(
                eff_mode, u1x, u1y, u1z, u1_yaw, phi_eff, t_rem,
                False, 0.0, 0.0, 0.0, 0.0, 1.0 if stop1_out else 0.0,
            )

        self._latched_g_step = g_step.copy()
        self._committed_steps = steps
        self._prev_committed_steps = steps
        self._committed_stance_target = FootstepTarget(
            foot=stance_foot, pos=ps.copy(), yaw=psis, step_duration=0.0, ds_duration=self.cfg.ds_dwell_default_s
        )
        xi_x, xi_y = float(xi[0]), float(xi[1])
        self._committed_xi_0 = np.array([xi_x, xi_y], dtype=np.float64)
        xi_traj = np.empty((2, 2), dtype=np.float64)
        xi_traj[0, 0] = xi_traj[1, 0] = xi_x
        xi_traj[0, 1] = xi_traj[1, 1] = xi_y
        self._committed_xi_traj = xi_traj
        self._committed_qp_feasible = bool(qp_feasible)
        self._committed_used_capture_stop = bool(used_capture_stop)
        self._committed_anchor_source = anchor_source
        self._committed_local_ref_path = local_ref_path.copy()
        self._committed_stop_req = bool(is_stop_req)
        self._path_dirty = False
        if replan_reason == "dyn_intrusion":
            self._last_dyn_replan_t = float(t_now)
        if precomputed_dyn_clr is not None:
            self._committed_dyn_clr = precomputed_dyn_clr
        elif self._dyn_obs_packed:
            n_d = min(self.cfg.dyn_horizon_steps, len(steps))
            self._committed_dyn_clr = _dual_envelope_tubes_packed(
                [float(s.pos[0]) for s in steps[:n_d]], [float(s.pos[1]) for s in steps[:n_d]],
                [s.step_duration for s in steps[:n_d]], [s.ds_duration for s in steps[:n_d]],
                st_x, st_y, self._dyn_obs_packed, t_now=t_now, phi=phi_eff, margin=0.0,
                sw_x=None if p_sw_xy is None else float(p_sw_xy[0]),
                sw_y=None if p_sw_xy is None else float(p_sw_xy[1]),
            )
        else:
            self._committed_dyn_clr = 10.0

        self._cached_selected_mode = selected_mode
        self._cached_p_feasible = p_feasible
        self._cached_mode_p_feasible = mode_p_feasible
        self._cached_mode_obs_clear = mode_obs_clear
        self._cached_mode_ranking = mode_ranking
        self._cached_mode_min_clr = mode_min_clr
        self._last_stance_foot = stance_foot
        self._last_mode = eff_mode
        self._last_step_id = step_id
        self._last_phi = phi_eff

        self.teacher_trace.append(
            {
                "step_id": step_id,
                "phi": float(phi_eff),
                "time_s": float(t_now),
                "mode": int(eff_mode),
                "trigger": replan_reason,
                "tier": tier,
                "selected_mode": selected_mode,
                "mode_ranking": list(mode_ranking),
                "mode_clear": list(mode_obs_clear),
                "committed": [
                    {
                        "foot": int(s.foot),
                        "position": [float(s.pos[0]), float(s.pos[1]), float(s.pos[2])],
                        "yaw": float(s.yaw),
                        "duration": float(s.step_duration),
                        "stop": bool(s.is_stop),
                    }
                    for s in steps
                ],
            }
        )

        total_ms = (time.perf_counter() - t0_wall) * 1e3
        diag = EgoPathPlanDiagnostics(
            fallback_tier=tier,
            selected_mode=selected_mode,
            p_feasible=p_feasible,
            mode_p_feasible=mode_p_feasible,
            mode_obs_clear=mode_obs_clear,
            mode_ranking=mode_ranking,
            mode_min_clearance_m=mode_min_clr,
            sampler_ms=sampler_ms,
            landability_ms=landability_ms,
            qp_ms=0.0,
            astar_ms=0.0,
            total_ms=total_ms,
            path_s=path_s,
            path_progress=path_progress,
            path_lat_err=path_lat_err,
            path_yaw_err=path_yaw_err,
            replanned=True,
            u1_locked=is_u1_locked,
            qp_feasible=qp_feasible,
        )
        self._record_diagnostics(diag)
        plan = FootstepPlan(
            mode=eff_mode,
            stance_foot=self._committed_stance_target,
            steps=list(steps),
            phi=phi_eff,
            t_rem=t_rem,
            xi_0=self._committed_xi_0,
            xi_traj=self._committed_xi_traj,
            g_step=g_step,
            qp_feasible=qp_feasible,
            used_capture_stop=used_capture_stop,
            mid_swing_frozen=is_u1_locked,
            anchor_source=anchor_source,
            solve_time_ms=total_ms,
        )
        plan.diagnostics = diag  # type: ignore[attr-defined]
        return plan


__all__ = [
    "EgoPathFootstepPlanner",
    "EgoPathPlanDiagnostics",
    "EgoPathPlannerCfg",
]
