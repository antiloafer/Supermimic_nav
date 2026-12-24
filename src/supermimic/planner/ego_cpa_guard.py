"""External minimal dynamic obstacle tracker, velocity rasterizer & CPA guardrail (Option B / Route 2).

Strictly zero ``torch``, ``mjlab``, ``mujoco``, or ``scipy`` dependencies.
Operates strictly outside ``LocalEgoGridBuilder`` and pure-physics ``DualESDF``:
  * Leaves ``DualESDF`` and ``LocalEgoGridBuilder._local_grid[0..9]`` pure-physics (zero carving).
  * Rasterizes confirmed moving ``DynamicObstacleTube`` disks externally into ``ch[10:12]``
    (``EGO_WEIGHT_SCHEMA = 5``) without modifying occupancy or wall structure.
  * Feeds confirmed moving tubes solely to ``ch[10:12]``, ``dyn_intrusion``, and mode scoring.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import types as ft
from .ego_esdf import DualESDF
from .ego_grid import (
    EGO_GRID_CHANNELS,
    EGO_GRID_NX,
    EGO_GRID_NY,
    EGO_GRID_RES_M,
    EGO_GRID_X_MIN,
    EGO_GRID_Y_MIN,
    EGO_VEL_NORM_MPS,
)
from .landability_np import rotate_xy_np
from .types import DynamicObstacleTube, FootstepTarget

_CELL_X = EGO_GRID_X_MIN + (np.arange(EGO_GRID_NX, dtype=np.float32) + np.float32(0.5)) * np.float32(EGO_GRID_RES_M)
_CELL_Y = EGO_GRID_Y_MIN + (np.arange(EGO_GRID_NY, dtype=np.float32) + np.float32(0.5)) * np.float32(EGO_GRID_RES_M)
_GRID_CX, _GRID_CY = np.meshgrid(_CELL_X, _CELL_Y, indexing="ij")
_INV_RES = np.float32(1.0 / EGO_GRID_RES_M)
_X_MIN_F = np.float32(EGO_GRID_X_MIN)
_Y_MIN_F = np.float32(EGO_GRID_Y_MIN)


# ---------------------------------------------------------------------------
# Continuous-Time CPA Geometry (used by EgoPathFootstepPlanner backend only)
# ---------------------------------------------------------------------------


def cpa_gap_grad(
    q0_x: float,
    q0_y: float,
    q1_x: float,
    q1_y: float,
    ox: float,
    oy: float,
    vx: float,
    vy: float,
    dt: float,
    s_min: float,
) -> tuple[float, float, float, float]:
    """Closed-form minimum separation distance, time, and outward vector over ``[s_min, dt]``."""
    inv_dt = 1.0 / max(1e-6, dt)
    rvx, rvy = (q1_x - q0_x) * inv_dt - vx, (q1_y - q0_y) * inv_dt - vy
    rx, ry = q0_x - ox, q0_y - oy
    s = -(rx * rvx + ry * rvy) / (rvx * rvx + rvy * rvy + 1e-9)
    s = min(dt, max(s_min, s))
    dx, dy = rx + rvx * s, ry + rvy * s
    return math.hypot(dx, dy), s, dx, dy


def cpa_gap(
    q0_x: float,
    q0_y: float,
    q1_x: float,
    q1_y: float,
    ox: float,
    oy: float,
    vx: float,
    vy: float,
    dt: float,
    s_min: float,
) -> tuple[float, float]:
    """Closed-form minimum separation distance and time over ``[s_min, dt]``."""
    d, s, _, _ = cpa_gap_grad(q0_x, q0_y, q1_x, q1_y, ox, oy, vx, vy, dt, s_min)
    return d, s


def cpa_step_envelope(
    moving: list[tuple],
    stance: np.ndarray,
    swing: np.ndarray,
    step: FootstepTarget,
    now: float,
    dt: float,
    *,
    margin: float = 0.05,
) -> tuple[float, float, float]:
    """Minimum dynamic CPA clearance and outward gradient ``(gap, gx, gy)`` for one step."""
    if not moving:
        return 10.0, 0.0, 0.0
    x, y = float(step.pos[0]), float(step.pos[1])
    sx, sy = float(swing[0]), float(swing[1])
    stx, sty = float(stance[0]), float(stance[1])
    b0x, b0y = 0.5 * (stx + sx), 0.5 * (sty + sy)
    b1x, b1y = 0.5 * (x + stx), 0.5 * (y + sty)
    best_gap, best_gx, best_gy = 10.0, 0.0, 0.0
    for ox, oy, vx, vy, radius, sigma, t0, tall, _ in moving:
        age0 = max(0.0, now - t0)
        onx, ony = ox + age0 * vx, oy + age0 * vy
        dx, dy = x - onx - dt * vx, y - ony - dt * vy
        g_ft = math.hypot(dx, dy) - radius - sigma * (age0 + dt) - ft.G1_FOOT_COLLISION_RADIUS - margin
        if g_ft < best_gap:
            best_gap, best_gx, best_gy = g_ft, dx, dy
        if tall:
            d_b, s_b, dbx, dby = cpa_gap_grad(b0x, b0y, b1x, b1y, onx, ony, vx, vy, dt, 0.15 * dt)
            g_b = d_b - radius - sigma * (age0 + s_b) - ft.G1_UPPER_BODY_RADIUS - margin
            if g_b < best_gap:
                best_gap, best_gx, best_gy = g_b, dbx, dby
        d_sw, s_sw, dswx, dswy = cpa_gap_grad(sx, sy, x, y, onx, ony, vx, vy, dt, 0.25 * dt)
        g_sw = d_sw - radius - sigma * (age0 + s_sw) - 0.08 - margin
        if g_sw < best_gap:
            best_gap, best_gx, best_gy = g_sw, dswx, dswy
    return best_gap, best_gx, best_gy


def pack_moving_obstacles(obstacles, speed_thresh_mps: float) -> list[tuple]:
    """Pack ``DynamicObstacleTube`` sequence into lightweight scalar tuples."""
    out = []
    for idx, o in enumerate(obstacles):
        if math.hypot(float(o.vel_xy[0]), float(o.vel_xy[1])) > speed_thresh_mps:
            out.append((
                float(o.pos_xy[0]),
                float(o.pos_xy[1]),
                float(o.vel_xy[0]),
                float(o.vel_xy[1]),
                float(o.radius),
                float(o.sigma_v),
                float(o.t0),
                float(o.height) > ft.G1_LOW_OBS_HEIGHT_MAX,
                int(o.obs_id) if getattr(o, "obs_id", 0) != 0 else -(idx + 1),
            ))
    return out


def local_tubes_to_world(local_tubes, p_td, psi_td: float, t_now: float) -> list[DynamicObstacleTube]:
    """Transform ``F_stance_td`` obstacle tubes into planner odom frame."""
    p_base = np.asarray(p_td, dtype=np.float64)[:2]
    world = []
    for o in local_tubes:
        cx, cy = o.center_at(t_now)
        rx, ry = rotate_xy_np(cx, cy, -psi_td)
        vx, vy = rotate_xy_np(float(o.vel_xy[0]), float(o.vel_xy[1]), -psi_td)
        world.append(
            DynamicObstacleTube(
                pos_xy=np.array([p_base[0] + rx, p_base[1] + ry], dtype=np.float64),
                vel_xy=np.array([vx, vy], dtype=np.float64),
                radius=float(o.radius),
                sigma_v=float(o.sigma_v),
                t0=float(t_now),
                height=float(o.height),
                obs_id=int(o.obs_id),
            )
        )
    return world


def cpa_step0_and_plan_clearance_m(
    moving: list[tuple],
    stance: np.ndarray,
    swing: np.ndarray,
    steps: list[FootstepTarget],
    now: float,
    phi: float,
    *,
    horizon_steps: int = 2,
    margin: float = 0.05,
    locked: bool = False,
) -> tuple[float, float]:
    """Return ``(gap_all, gap_0)`` continuous-time CPA clearance over ``horizon_steps`` and step 0."""
    if not moving:
        return 10.0, 10.0
    st = stance
    sw = swing
    gap = 10.0
    gap_0 = 10.0
    t_cur = float(now)
    for i, step in enumerate(steps[: max(0, int(horizon_steps))]):
        dt = max(0.02, (1.0 - phi) * step.step_duration) if i == 0 else max(0.02, step.step_duration)
        if i or not locked:
            x, y = float(step.pos[0]), float(step.pos[1])
            sx, sy = float(sw[0]), float(sw[1])
            stx, sty = float(st[0]), float(st[1])
            b0x, b0y = 0.5 * (stx + sx), 0.5 * (sty + sy)
            b1x, b1y = 0.5 * (x + stx), 0.5 * (y + sty)
            for ox, oy, vx, vy, radius, sigma, t0, tall, _ in moving:
                age0 = max(0.0, t_cur - t0)
                onx, ony = ox + age0 * vx, oy + age0 * vy
                g_ft = (
                    math.hypot(x - onx - dt * vx, y - ony - dt * vy)
                    - radius - sigma * (age0 + dt) - ft.G1_FOOT_COLLISION_RADIUS - margin
                )
                gap = min(gap, g_ft)
                if tall:
                    d_b, s_b = cpa_gap(b0x, b0y, b1x, b1y, onx, ony, vx, vy, dt, 0.15 * dt)
                    g_b = d_b - radius - sigma * (age0 + s_b) - ft.G1_UPPER_BODY_RADIUS - margin
                    gap = min(gap, g_b)
                d_sw, s_sw = cpa_gap(sx, sy, x, y, onx, ony, vx, vy, dt, 0.25 * dt)
                g_sw = d_sw - radius - sigma * (age0 + s_sw) - 0.08 - margin
                gap = min(gap, g_sw)
        if i == 0:
            gap_0 = gap
        if step.is_stop:
            break
        t_cur += dt + step.ds_duration
        sw, st = st, step.pos
    return gap, gap_0


def cpa_plan_clearance_m(
    moving: list[tuple],
    stance: np.ndarray,
    swing: np.ndarray,
    steps: list[FootstepTarget],
    now: float,
    phi: float,
    *,
    horizon_steps: int = 2,
    margin: float = 0.05,
    locked: bool = False,
) -> float:
    """Minimum continuous-time CPA clearance along the first ``horizon_steps`` planned steps."""
    return cpa_step0_and_plan_clearance_m(
        moving,
        stance,
        swing,
        steps,
        now,
        phi,
        horizon_steps=horizon_steps,
        margin=margin,
        locked=locked,
    )[0]


def is_hard_cpa_trigger(
    gap_all: float,
    gap_0: float,
    commit_cpa_gap: float,
    *,
    margin_m: float = 0.05,
    hard_drop_m: float = 0.10,
) -> bool:
    """Return True for a step-0 physical breach or rapid negative CPA deterioration."""
    return (gap_0 < -margin_m) or (
        commit_cpa_gap < 0.0 and gap_0 < 0.0 and gap_all < commit_cpa_gap - hard_drop_m
    )


def should_trigger_cpa_midstep(
    moving: list[tuple],
    stance: np.ndarray,
    swing: np.ndarray,
    steps: list[FootstepTarget],
    t_now: float,
    phi: float,
    last_mid_check_time: float,
    mid_replan_count_step: int,
    commit_cpa_gap: float,
    cfg: Any,
) -> tuple[bool, float]:
    """Evaluate soft/hard two-tier (or legacy single-tier) ``dyn_intrusion`` mid-step trigger."""
    if not (cfg.enable_cpa_guard and moving) or (t_now - last_mid_check_time) < 0.08 - 1e-9:
        return False, 10.0
    if cfg.dyn_intrusion_soft_hard_gate:
        phi_soft = min(cfg.phi_retarget_max, cfg.dyn_intrusion_phi_soft_max)
        phi_hard = min(cfg.phi_retarget_max, max(cfg.dyn_intrusion_phi_soft_max, cfg.dyn_intrusion_hard_phi_max))
        max_soft = int(cfg.dyn_intrusion_soft_max_per_step)
        max_hard = max(max_soft, int(cfg.dyn_intrusion_max_per_step))
        if phi >= phi_hard or mid_replan_count_step >= max_hard:
            return False, 10.0
        gap_all, gap_0 = cpa_step0_and_plan_clearance_m(
            moving, stance, swing, steps, t_now, phi,
            horizon_steps=cfg.dyn_horizon_steps, margin=cfg.obs_safety_margin_m,
        )
        if not (gap_all < 0.0 and (commit_cpa_gap >= 0.0 or gap_all < commit_cpa_gap - cfg.dyn_intrusion_hyst_m)):
            return False, gap_all
        soft_ok = phi < phi_soft and mid_replan_count_step < max_soft
        hard_ok = is_hard_cpa_trigger(
            gap_all, gap_0, commit_cpa_gap,
            margin_m=cfg.obs_safety_margin_m, hard_drop_m=cfg.dyn_intrusion_hard_drop_m,
        )
        return (soft_ok or hard_ok), gap_all
    phi_lim = min(cfg.phi_retarget_max, cfg.dyn_intrusion_phi_max)
    if phi > phi_lim or mid_replan_count_step >= int(cfg.dyn_intrusion_max_per_step):
        return False, 10.0
    gap_all = cpa_plan_clearance_m(
        moving, stance, swing, steps, t_now, phi,
        horizon_steps=cfg.dyn_horizon_steps, margin=cfg.obs_safety_margin_m,
    )
    hit = gap_all < 0.0 and (commit_cpa_gap >= 0.0 or gap_all < commit_cpa_gap - cfg.dyn_intrusion_hyst_m)
    return hit, gap_all


# ---------------------------------------------------------------------------
# Minimal External 10 Hz Dynamic Foreground Centroid Velocity Tracker
# ---------------------------------------------------------------------------


@dataclass
class ExternalCPATrackerCfg:
    """Configuration for :class:`ExternalDynamicCPATracker`."""

    track_period_s: float = 0.10
    scan_timeout_s: float = 0.25
    stale_timeout_s: float = 0.35
    occ_binary_thresh: float = 0.50
    z_ground_clear_base: float = 0.045
    z_ground_clear_slope: float = 0.015
    z_low_max: float = 0.22
    z_body_max: float = 1.55
    r_cluster_min_m: float = 0.08
    r_compact_max_m: float = 0.35
    r_split_max_m: float = 0.26
    aspect_wall_min: float = 2.60
    gate_dist_m: float = 0.45
    gate_dr_m: float = 0.20
    ema_alpha: float = 0.45
    min_match_streak: int = 4
    min_move_streak: int = 3
    min_dynamic_mps: float = 0.10
    max_dynamic_mps: float = 1.20
    min_net_disp_m: float = 0.12
    min_net_speed_mps: float = 0.18
    keep_net_disp_m: float = 0.08
    keep_net_speed_mps: float = 0.14
    sigma_v_dynamic: float = 0.04
    near_trunc_dist_m: float = 1.20
    near_trunc_shrink_ratio: float = 0.55
    body_obs_height_m: float = 1.00
    low_obs_height_m: float = 0.18


@dataclass
class _Track:
    track_id: int
    pos_xy: np.ndarray
    vel_xy: np.ndarray
    radius: float
    height: float
    last_t: float
    match_streak: int = 0
    move_streak: int = 0
    confirmed: bool = False
    ref_num_cells: int = 0
    pos_hist: list[tuple[float, float, float]] = field(default_factory=list)


def _connected_components_8(mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fast pure-NumPy 8-connected components for sparse ``(64, 64)`` hit masks."""
    xs, ys = np.nonzero(mask)
    if xs.size < 2:
        return []
    nx, ny = mask.shape
    visited = np.zeros((nx, ny), dtype=bool)
    comps: list[tuple[np.ndarray, np.ndarray]] = []
    for x0, y0 in zip(xs.tolist(), ys.tolist(), strict=True):
        if visited[x0, y0]:
            continue
        visited[x0, y0] = True
        stack = [(x0, y0)]
        cx_l: list[int] = []
        cy_l: list[int] = []
        while stack:
            cx, cy = stack.pop()
            cx_l.append(cx)
            cy_l.append(cy)
            i0 = max(0, cx - 1)
            i1 = min(nx, cx + 2)
            j0 = max(0, cy - 1)
            j1 = min(ny, cy + 2)
            for ni in range(i0, i1):
                for nj in range(j0, j1):
                    if mask[ni, nj] and not visited[ni, nj]:
                        visited[ni, nj] = True
                        stack.append((ni, nj))
        if len(cx_l) >= 2:
            comps.append((np.array(cx_l, dtype=np.int32), np.array(cy_l, dtype=np.int32)))
    return comps


class ExternalDynamicCPATracker:
    """Lightweight external 10 Hz dynamic cylinder tracker (tall + low) in ``F_stance_td``."""

    def __init__(self, cfg: ExternalCPATrackerCfg | None = None) -> None:
        self.cfg = ExternalCPATrackerCfg() if cfg is None else cfg
        self._nx = EGO_GRID_NX
        self._ny = EGO_GRID_NY
        self._masks = np.zeros((4, self._nx, self._ny), dtype=bool)  # [d435_l, d435_b, mid_l, mid_b]
        self._buf_masks = np.empty_like(self._masks)
        self._reset_fields()

    def _reset_fields(self) -> None:
        self._masks.fill(False)
        self._d435_age = math.inf
        self._mid_age = math.inf
        self._last_d435_orig: tuple[float, float] | None = None
        self._last_mid_orig: tuple[float, float] | None = None
        self._tracks: list[_Track] = []
        self._next_tid = 1
        self._last_track_t: float | None = None
        self._last_eval_t: float | None = None
        self._cached_tubes: list[DynamicObstacleTube] = []

    @property
    def cached_tubes(self) -> list[DynamicObstacleTube]:
        return list(self._cached_tubes)

    @property
    def last_eval_t(self) -> float | None:
        return self._last_eval_t

    def reset(self) -> None:
        self._reset_fields()

    def decay(self, dt: float) -> None:
        if dt > 0.0:
            self._d435_age += float(dt)
            self._mid_age += float(dt)

    def roll_on_stance_switch(self, step_delta_xy, step_delta_yaw: float) -> None:
        """Warp scan masks and rigidly transform active tracks into the new ``F_stance_td``."""
        dxy = np.asarray(step_delta_xy, dtype=np.float64).reshape(-1)
        dx, dy = float(dxy[0]), float(dxy[1])
        dpsi = float(step_delta_yaw)
        c = math.cos(dpsi)
        s = math.sin(dpsi)

        x_old = np.float32(dx) + np.float32(c) * _GRID_CX - np.float32(s) * _GRID_CY
        y_old = np.float32(dy) + np.float32(s) * _GRID_CX + np.float32(c) * _GRID_CY
        ix = np.floor((x_old - _X_MIN_F) * _INV_RES).astype(np.int32)
        iy = np.floor((y_old - _Y_MIN_F) * _INV_RES).astype(np.int32)
        valid = (ix >= 0) & (ix < self._nx) & (iy >= 0) & (iy < self._ny)
        src = np.where(valid, ix * self._ny + iy, 0)
        np.take(self._masks.reshape(4, -1), src, axis=1, out=self._buf_masks)
        self._buf_masks &= valid
        self._masks, self._buf_masks = self._buf_masks, self._masks

        def _xform_xy(px: float, py: float) -> tuple[float, float]:
            tx, ty = px - dx, py - dy
            return c * tx + s * ty, -s * tx + c * ty

        def _rot_v(vx: float, vy: float) -> tuple[float, float]:
            return c * vx + s * vy, -s * vx + c * vy

        for tr in self._tracks:
            tr.pos_xy[:] = _xform_xy(float(tr.pos_xy[0]), float(tr.pos_xy[1]))
            tr.vel_xy[:] = _rot_v(float(tr.vel_xy[0]), float(tr.vel_xy[1]))
            tr.pos_hist = [(t_h, *_xform_xy(hx, hy)) for t_h, hx, hy in tr.pos_hist]
        if self._last_d435_orig is not None:
            self._last_d435_orig = _xform_xy(*self._last_d435_orig)
        if self._last_mid_orig is not None:
            self._last_mid_orig = _xform_xy(*self._last_mid_orig)
        self._cached_tubes = [
            DynamicObstacleTube(
                pos_xy=np.array(_xform_xy(float(tb.pos_xy[0]), float(tb.pos_xy[1])), dtype=np.float64),
                vel_xy=np.array(_rot_v(float(tb.vel_xy[0]), float(tb.vel_xy[1])), dtype=np.float64),
                radius=tb.radius,
                sigma_v=tb.sigma_v,
                t0=tb.t0,
                height=tb.height,
                obs_id=tb.obs_id,
            )
            for tb in self._cached_tubes
        ]

    def observe_scan(
        self,
        sensor_origin_in_stance,
        points_in_stance: np.ndarray,
        hit_mask: np.ndarray | None = None,
        *,
        sensor: str = "d435",
        dpsi_slip: float = 0.0,
        ground_plane: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Record latest instantaneous low/body hits for ``d435`` or ``mid360`` in ``F_stance_td``."""
        pts = np.asarray(points_in_stance, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
            return
        is_mid = sensor.strip().lower() in ("mid360", "lidar")
        i_low = 2 if is_mid else 0
        self._masks[i_low].fill(False)
        self._masks[i_low + 1].fill(False)

        orig = np.asarray(sensor_origin_in_stance, dtype=np.float32).reshape(3)
        hits = np.ones(pts.shape[0], dtype=bool) if hit_mask is None else np.asarray(hit_mask, dtype=bool).reshape(-1)
        ok = np.all(np.isfinite(pts), axis=1) & hits
        if is_mid:
            self._mid_age = 0.0
        else:
            self._d435_age = 0.0
        if not ok.any():
            return
        hp = pts[ok]
        if abs(float(dpsi_slip)) > 1e-8:
            cs, ss = np.float32(math.cos(float(dpsi_slip))), np.float32(math.sin(float(dpsi_slip)))
            ox, oy = float(cs * orig[0] - ss * orig[1]), float(ss * orig[0] + cs * orig[1])
            hx = cs * hp[:, 0] - ss * hp[:, 1]
            hy = ss * hp[:, 0] + cs * hp[:, 1]
        else:
            ox, oy = float(orig[0]), float(orig[1])
            hx, hy = hp[:, 0], hp[:, 1]
        if is_mid:
            self._last_mid_orig = (ox, oy)
        else:
            self._last_d435_orig = (ox, oy)
        hz = hp[:, 2]
        ga, gb, gc = ground_plane
        if abs(ga) > 1e-6 or abs(gb) > 1e-6 or abs(gc) > 1e-6:
            hz = hz - (np.float32(ga) * hx + np.float32(gb) * hy + np.float32(gc))

        ix = np.floor((hx - _X_MIN_F) * _INV_RES).astype(np.int32)
        iy = np.floor((hy - _Y_MIN_F) * _INV_RES).astype(np.int32)
        inb = (ix >= 0) & (ix < self._nx) & (iy >= 0) & (iy < self._ny)
        if not inb.any():
            return
        bx, by, bz = ix[inb], iy[inb], hz[inb]
        r_h = np.hypot(hx[inb], hy[inb])
        cfg = self.cfg
        z_clr = np.float32(cfg.z_ground_clear_base) + np.float32(cfg.z_ground_clear_slope) * r_h
        is_l = (bz >= z_clr) & (bz <= np.float32(cfg.z_low_max))
        is_b = (bz > np.float32(cfg.z_low_max)) & (bz <= np.float32(cfg.z_body_max))
        if is_l.any():
            self._masks[i_low, bx[is_l], by[is_l]] = True
        if is_b.any():
            self._masks[i_low + 1, bx[is_b], by[is_b]] = True

    def get_dynamic_tubes(self, grid_builder: Any, *, t_now: float) -> list[DynamicObstacleTube]:
        """Run 10 Hz external tracking gated by ``grid_builder`` Bayesian occupancy (no grid edits)."""
        t_f = float(t_now)
        self._last_eval_t = t_f
        cfg = self.cfg
        if (
            self._last_track_t is not None
            and 0.0 <= (t_f - self._last_track_t) < (cfg.track_period_s - 1e-6)
        ):
            return list(self._cached_tubes)

        dt_track = 0.0 if self._last_track_t is None else (t_f - self._last_track_t)
        self._last_track_t = t_f

        # Gate instantaneous scan masks by pure-physics Bayesian occupancy (kills single-frame ground shimmer).
        mid_ok = self._mid_age <= cfg.scan_timeout_s
        d435_ok = self._d435_age <= cfg.scan_timeout_s
        if not mid_ok and not d435_ok:
            self._tracks.clear()
            self._cached_tubes = []
            return []
        scan_low = np.zeros((self._nx, self._ny), dtype=bool)
        scan_body = np.zeros((self._nx, self._ny), dtype=bool)
        if d435_ok:
            scan_low |= self._masks[0]
            scan_body |= self._masks[1]
        if mid_ok:
            scan_low |= self._masks[2]
            scan_body |= self._masks[3]
        if not (scan_low.any() or scan_body.any()):
            self._cached_tubes = []
            return []

        thr = np.float32(cfg.occ_binary_thresh)
        vis_ok = grid_builder.vis_conf > np.float32(0.0)
        occ_body = (grid_builder.occ_body > thr) & vis_ok
        occ_low = (grid_builder.occ_low > thr) & vis_ok
        scan_body_bin = scan_body & occ_body
        scan_occ = (scan_low | scan_body) & (occ_low | occ_body)
        if not scan_occ.any():
            self._cached_tubes = []
            return []

        res = EGO_GRID_RES_M
        half_c = 0.5 * res
        max_span = (2.0 * cfg.r_compact_max_m + res) / res
        max_cells = math.ceil((2.0 * cfg.r_compact_max_m / res + 2.0) ** 2)
        reg = (0.75 * res) ** 2

        segs: list[tuple[np.ndarray, float, float, int]] = []  # (xy, rad, height, n_cells)
        for ix_c, iy_c in _connected_components_8(scan_occ):
            n_c = int(ix_c.size)
            if n_c > max_cells:
                continue
            if (int(ix_c.max()) - int(ix_c.min()) > max_span) or (int(iy_c.max()) - int(iy_c.min()) > max_span):
                continue
            xs = _CELL_X[ix_c].astype(np.float64)
            ys = _CELL_Y[iy_c].astype(np.float64)
            cx, cy = float(xs.mean()), float(ys.mean())
            dx_c, dy_c = xs - cx, ys - cy
            r_circ = float(np.max(np.hypot(dx_c, dy_c))) + half_c
            if r_circ > cfg.r_compact_max_m:
                continue
            if r_circ > cfg.r_split_max_m:
                inv_n = 1.0 / n_c
                c00 = float(np.dot(dx_c, dx_c)) * inv_n
                c01 = float(np.dot(dx_c, dy_c)) * inv_n
                c11 = float(np.dot(dy_c, dy_c)) * inv_n
                tr = c00 + c11
                disc = math.sqrt(max(0.0, 0.25 * (c00 - c11) ** 2 + c01 * c01))
                aspect = math.sqrt((max(0.0, 0.5 * tr + disc) + reg) / (max(0.0, 0.5 * tr - disc) + reg))
                if aspect >= cfg.aspect_wall_min:
                    continue
            h_val = cfg.body_obs_height_m if bool(scan_body_bin[ix_c, iy_c].any()) else cfg.low_obs_height_m
            rad = float(np.clip(r_circ, cfg.r_cluster_min_m, cfg.r_compact_max_m))
            segs.append((np.array([cx, cy], dtype=np.float64), rad, h_val, n_c))

        # Prune stale tracks and associate 1-to-1 greedily.
        self._tracks = [tr for tr in self._tracks if (t_f - tr.last_t) <= cfg.stale_timeout_s + 1e-6]
        if not self._tracks or dt_track <= 1e-4 or dt_track > cfg.stale_timeout_s + 1e-6:
            self._tracks = []
            for xy, rad, h_val, n_c in segs:
                self._tracks.append(
                    _Track(
                        track_id=self._next_tid,
                        pos_xy=xy.copy(),
                        vel_xy=np.zeros(2, dtype=np.float64),
                        radius=rad,
                        height=h_val,
                        last_t=t_f,
                        ref_num_cells=n_c,
                        pos_hist=[(t_f, float(xy[0]), float(xy[1]))],
                    )
                )
                self._next_tid += 1
            self._cached_tubes = []
            return []

        tubes: list[DynamicObstacleTube] = []
        matched_s: set[int] = set()
        matched_t: set[int] = set()
        if segs:
            s_xy = np.array([s[0] for s in segs], dtype=np.float64)
            s_rad = np.array([s[1] for s in segs], dtype=np.float64)
            t_pred = np.array(
                [tr.pos_xy + tr.vel_xy * max(0.0, t_f - tr.last_t) for tr in self._tracks], dtype=np.float64
            )
            t_rad = np.array([tr.radius for tr in self._tracks], dtype=np.float64)
            dist_m = np.hypot(s_xy[:, None, 0] - t_pred[None, :, 0], s_xy[:, None, 1] - t_pred[None, :, 1])
            gate = cfg.gate_dist_m * max(1.0, min(2.0, dt_track / max(cfg.track_period_s, 1e-3)))
            valid = (dist_m < gate) & (np.abs(s_rad[:, None] - t_rad[None, :]) < cfg.gate_dr_m)
            si_a, ti_a = np.nonzero(valid)
            order = np.argsort(dist_m[si_a, ti_a]) if si_a.size else np.empty(0, dtype=np.int64)
            alpha = cfg.ema_alpha
            sens_origs = [o for o, ok_s in ((self._last_d435_orig, d435_ok), (self._last_mid_orig, mid_ok)) if ok_s and o is not None]

            for idx_o in order.tolist():
                si, ti = int(si_a[idx_o]), int(ti_a[idx_o])
                if si in matched_s or ti in matched_t:
                    continue
                matched_s.add(si)
                matched_t.add(ti)
                xy, rad, h_val, n_c = segs[si]
                tr = self._tracks[ti]
                was_conf = tr.confirmed
                dt_tr = max(1e-3, t_f - tr.last_t)
                v_meas = (xy - tr.pos_xy) / dt_tr
                vm_spd = math.hypot(float(v_meas[0]), float(v_meas[1]))
                if vm_spd >= 0.10:
                    same_dir = float(tr.vel_xy[0] * v_meas[0] + tr.vel_xy[1] * v_meas[1]) > 0.0
                    tr.move_streak = (tr.move_streak + 1) if (tr.move_streak == 0 or same_dir) else 1
                else:
                    tr.move_streak = 0
                tr.vel_xy = v_meas.copy() if tr.match_streak == 0 else ((1.0 - alpha) * tr.vel_xy + alpha * v_meas)
                tr.pos_xy = xy.copy()
                tr.radius = (1.0 - alpha) * tr.radius + alpha * rad
                tr.height = h_val
                tr.last_t = t_f
                tr.match_streak += 1
                tr.pos_hist.append((t_f, float(xy[0]), float(xy[1])))
                if len(tr.pos_hist) > 7:
                    del tr.pos_hist[:-7]

                spd = math.hypot(float(tr.vel_xy[0]), float(tr.vel_xy[1]))
                is_mov = False
                if tr.match_streak >= cfg.min_match_streak and spd > cfg.min_dynamic_mps:
                    t0_h, p0_x, p0_y = tr.pos_hist[0]
                    dx_n, dy_n = float(xy[0]) - p0_x, float(xy[1]) - p0_y
                    d_net = math.hypot(dx_n, dy_n)
                    v_net = d_net / max(t_f - t0_h, 1e-3)
                    align = (float(tr.vel_xy[0]) * dx_n + float(tr.vel_xy[1]) * dy_n) / max(1e-9, spd * d_net)
                    if was_conf:
                        is_mov = d_net >= cfg.keep_net_disp_m and v_net >= cfg.keep_net_speed_mps and align > 0.35
                    else:
                        is_mov = (
                            tr.move_streak >= cfg.min_move_streak
                            and d_net >= cfg.min_net_disp_m
                            and v_net >= cfg.min_net_speed_mps
                            and align > 0.55
                        )
                        if is_mov and sens_origs and tr.ref_num_cells >= 4:
                            d_sens = min(math.hypot(float(xy[0]) - ox, float(xy[1]) - oy) for ox, oy in sens_origs)
                            if d_sens < cfg.near_trunc_dist_m and n_c <= cfg.near_trunc_shrink_ratio * tr.ref_num_cells:
                                is_mov = False
                tr.confirmed = is_mov
                if not is_mov:
                    tr.ref_num_cells = max(tr.ref_num_cells, n_c) if tr.match_streak <= 2 else n_c
                else:
                    v_out = tr.vel_xy.copy()
                    if spd > cfg.max_dynamic_mps:
                        v_out *= cfg.max_dynamic_mps / spd
                    tubes.append(
                        DynamicObstacleTube(
                            pos_xy=xy.copy(),
                            vel_xy=v_out,
                            radius=float(tr.radius),
                            sigma_v=cfg.sigma_v_dynamic,
                            t0=t_f,
                            height=float(h_val),
                            obs_id=tr.track_id,
                        )
                    )

        for si, (xy, rad, h_val, n_c) in enumerate(segs):
            if si not in matched_s:
                self._tracks.append(
                    _Track(
                        track_id=self._next_tid,
                        pos_xy=xy.copy(),
                        vel_xy=np.zeros(2, dtype=np.float64),
                        radius=rad,
                        height=h_val,
                        last_t=t_f,
                        ref_num_cells=n_c,
                        pos_hist=[(t_f, float(xy[0]), float(xy[1]))],
                    )
                )
                self._next_tid += 1

        self._cached_tubes = tubes
        return list(tubes)


def rasterize_confirmed_vel_channels(
    tubes: Sequence[DynamicObstacleTube],
    out_vx: np.ndarray | None = None,
    out_vy: np.ndarray | None = None,
    *,
    t_now: float | None = None,
    speed_thresh_mps: float = 0.10,
    vel_norm_mps: float = EGO_VEL_NORM_MPS,
    p_td: Sequence[float] | np.ndarray | None = None,
    psi_td: float | None = None,
    vis_conf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize confirmed moving obstacle disks ``||p - c|| <= r`` into ``(vx_norm, vy_norm)``.

    Writes ``clip(v_td / vel_norm_mps, -1, 1)`` strictly in ``F_stance_td`` without touching
    occupancy or ``DualESDF``. Overlapping disks resolve to the closest cylinder center.
    When ``vis_conf`` is supplied, cells with ``vis_conf <= 0`` remain strictly ``0.0``.
    """
    vx_buf = np.zeros((EGO_GRID_NX, EGO_GRID_NY), dtype=np.float32) if out_vx is None else out_vx
    vy_buf = np.zeros((EGO_GRID_NX, EGO_GRID_NY), dtype=np.float32) if out_vy is None else out_vy
    vx_buf.fill(0.0)
    vy_buf.fill(0.0)
    if not tubes:
        return vx_buf, vy_buf

    use_xform = p_td is not None and psi_td is not None
    if use_xform:
        p0 = np.asarray(p_td, dtype=np.float64)[:2]
        px0, py0 = float(p0[0]), float(p0[1])
        psi_f = float(psi_td)
    inv_norm = 1.0 / max(float(vel_norm_mps), 1e-6)
    thr_sq = float(speed_thresh_mps) ** 2
    vis_ok = None if vis_conf is None else (np.asarray(vis_conf, dtype=np.float32) > np.float32(0.0))
    best_d2: np.ndarray | None = None

    for o in tubes:
        r = float(o.radius)
        if r <= 0.0:
            continue
        ovx, ovy = float(o.vel_xy[0]), float(o.vel_xy[1])
        if (ovx * ovx + ovy * ovy) <= thr_sq:
            continue
        cx, cy = (float(o.pos_xy[0]), float(o.pos_xy[1])) if t_now is None else o.center_at(float(t_now))
        if use_xform:
            cx, cy = rotate_xy_np(cx - px0, cy - py0, psi_f)
            ovx, ovy = rotate_xy_np(ovx, ovy, psi_f)
        vx_n = np.float32(max(-1.0, min(1.0, ovx * inv_norm)))
        vy_n = np.float32(max(-1.0, min(1.0, ovy * inv_norm)))
        r_f = np.float32(r)
        cx_f, cy_f = np.float32(cx), np.float32(cy)
        i0 = max(0, math.floor((cx - r - EGO_GRID_X_MIN) / EGO_GRID_RES_M))
        i1 = min(EGO_GRID_NX, math.ceil((cx + r - EGO_GRID_X_MIN) / EGO_GRID_RES_M) + 1)
        j0 = max(0, math.floor((cy - r - EGO_GRID_Y_MIN) / EGO_GRID_RES_M))
        j1 = min(EGO_GRID_NY, math.ceil((cy + r - EGO_GRID_Y_MIN) / EGO_GRID_RES_M) + 1)
        if i0 >= i1 or j0 >= j1:
            continue
        dx = _CELL_X[i0:i1] - cx_f
        dy = _CELL_Y[j0:j1] - cy_f
        d2 = dx[:, None] * dx[:, None] + dy[None, :] * dy[None, :]
        mask = d2 <= (r_f * r_f)
        if vis_ok is not None:
            mask &= vis_ok[i0:i1, j0:j1]
        if not bool(mask.any()):
            continue
        if best_d2 is None:
            best_d2 = np.full((EGO_GRID_NX, EGO_GRID_NY), np.inf, dtype=np.float32)
        sub_best = best_d2[i0:i1, j0:j1]
        take = mask & (d2 < sub_best)
        if bool(take.any()):
            sub_best[take] = d2[take]
            vx_buf[i0:i1, j0:j1][take] = vx_n
            vy_buf[i0:i1, j0:j1][take] = vy_n
    return vx_buf, vy_buf


class CPAGridPerceptionProvider:
    """Callable provider pairing pure-physics ``DualESDF`` with externally rasterized ``ch[10:12]``."""

    def __init__(
        self,
        grid_builder: Any,
        cpa_tracker: ExternalDynamicCPATracker,
        *,
        margin: float = 0.05,
        speed_thresh_mps: float = 0.10,
        vel_norm_mps: float = EGO_VEL_NORM_MPS,
    ) -> None:
        self.grid_builder = grid_builder
        self.cpa_tracker = cpa_tracker
        self.margin = float(margin)
        self.speed_thresh_mps = float(speed_thresh_mps)
        self.vel_norm_mps = float(vel_norm_mps)
        self._grid_buf = np.zeros((EGO_GRID_CHANNELS, EGO_GRID_NX, EGO_GRID_NY), dtype=np.float32)

    def __call__(self) -> tuple[np.ndarray, DualESDF]:
        base = self.grid_builder.get_local_grid()
        self._grid_buf[:10] = base[:10]
        rasterize_confirmed_vel_channels(
            self.cpa_tracker.cached_tubes,
            self._grid_buf[10],
            self._grid_buf[11],
            t_now=self.cpa_tracker.last_eval_t,
            speed_thresh_mps=self.speed_thresh_mps,
            vel_norm_mps=self.vel_norm_mps,
            vis_conf=self.grid_builder.vis_conf,
        )
        esdf_fn = getattr(self.grid_builder, "get_dual_esdf_m", None) or self.grid_builder.get_static_dual_esdf_m
        return self._grid_buf, DualESDF(*esdf_fn(), margin=self.margin)
