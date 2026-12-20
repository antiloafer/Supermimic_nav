"""Single-track SE(2) footstep planning in the locked touchdown frame."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from . import ego_sampler_np as es
from . import path_utils as pu
from . import types as ft
from .ego_esdf import DualESDF
from .footstep_sampler_np import extract_landability_obs_core_np
from .landability_np import (
    NumpyLandabilityHead,
    anchor_landability_core_np,
    contact_or_zeros_np,
    rotate_xy_np,
)
from .types import FootstepPlan, FootstepTarget

_TIERS = ("sampler_qp", "astar_qp", "capture_stop", "ds_stop", "closing_snap", "cached_qp", "hold_step")
_STAND = np.array([-0.312, 0.0, 0.0, 0.669, -0.363, 0.0] * 2, dtype=np.float32)


@dataclass
class EgoPathPlannerCfg:
    """Configuration for :class:`EgoPathFootstepPlanner`."""

    pos_stop_tol: float = 0.08
    yaw_stop_tol: float = math.radians(8.0)
    phi_retarget_max: float = ft.G1_RETARGET_PHI_MAX
    phi_freeze_hard: float = ft.G1_FREEZE_PHI_LOCK
    v_swing_max: float = ft.G1_V_SWING_MAX
    omega_0: float = ft.G1_OMEGA_0
    quantize_duration: bool = True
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
    foot_stop_tol_m: float = 0.06
    foot_stop_yaw_tol_rad: float = math.radians(6.0)
    cursor_search_ahead_m: float = 1.80
    obs_safety_margin_m: float = 0.05
    dyn_intrusion_hyst_m: float = 0.05
    dyn_intrusion_phi_max: float = 0.55
    dyn_intrusion_max_per_step: int = 1
    dyn_intrusion_hard_phi_max: float = 0.62
    dyn_intrusion_hard_max_per_step: int = 2
    dyn_intrusion_hard_drop_m: float = 0.10
    enable_dynamic_evade: bool = False
    evade_side_ttl_s: float = 1.0
    evade_w_perp: float = 1.3
    evade_w_retreat: float = 0.8
    evade_w_retreat_deep: float = 0.35
    evade_gap_dyn_drop_tol_m: float = 0.01
    evade_w_side: float = 0.18
    evade_probe_dist_m: float = 1.0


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

    def to_dict(self):
        return {k: list(v) if isinstance(v, tuple) else v for k, v in vars(self).items()}


def _stats(samples):
    a = np.asarray(samples if samples else [0.0])
    median, p95, p99 = np.percentile(a, [50, 95, 99])
    return {"count": len(samples), "mean": float(a.mean()), "median": float(median),
            "p95": float(p95), "p99": float(p99), "max": float(a.max())}


def _pos3(p):
    p = np.asarray(p, dtype=np.float64)
    return p if p.shape == (3,) else np.array([*p[:2], 0.0])


def _midpoint(left, a, right, b):
    return (left[:2] + right[:2]) * 0.5, a + 0.5 * math.remainder(b - a, math.tau)


def _cpa_gap(q0_x, q0_y, q1_x, q1_y, ox, oy, vx, vy, dt, s_min):
    """Closed-form continuous-time closest point of approach over [s_min, dt]."""
    inv_dt = 1.0 / max(1e-6, dt)
    rvx, rvy = (q1_x - q0_x) * inv_dt - vx, (q1_y - q0_y) * inv_dt - vy
    rx, ry = q0_x - ox, q0_y - oy
    s = -(rx * rvx + ry * rvy) / (rvx * rvx + rvy * rvy + 1e-9)
    s = min(dt, max(s_min, s))
    dx, dy = rx + rvx * s, ry + rvy * s
    return math.hypot(dx, dy), s, dx, dy


def _ray_perp_signed(px, py, ox, oy, nx_hat, ny_hat):
    """Signed perpendicular offset from obstacle ray origin along unit lateral normal."""
    return (px - ox) * nx_hat + (py - oy) * ny_hat


class EgoPathFootstepPlanner:
    accepts_hybrid_state = True

    def __init__(self, teacher, *, landability=None, cfg=None, **cfg_overrides):
        fields = EgoPathPlannerCfg.__dataclass_fields__
        params = {k: getattr(cfg, k) for k in fields if hasattr(cfg, k)}
        params.update({k: v for k, v in cfg_overrides.items() if k in fields})
        self.cfg = EgoPathPlannerCfg(**params)
        self.teacher, self.landability = teacher, landability
        self.teacher_trace = []
        self._perception_provider = None
        self._land_buf = np.empty((3, 71), np.float32)
        self.set_obstacles([])
        self.reset()

    @classmethod
    def from_npz(cls, teacher_npz: str | Path, *, landability_npz=None, cfg=None, **cfg_overrides):
        head = None
        if str(landability_npz).strip().lower() not in ("", "none"):
            head = NumpyLandabilityHead.load_npz(landability_npz)
        return cls(es.NumpyEgoFootstepSampler.load_npz(teacher_npz), landability=head, cfg=cfg, **cfg_overrides)

    @property
    def path(self):
        return self._path

    @property
    def path_s_cursor(self):
        return self._path_s_cursor

    @property
    def path_progress(self):
        if self._path is None:
            return 0.0
        length = self._path.total_length
        return (self.path_s_cursor - self._path.s_start) / length if length > 1e-6 else 1.0

    @property
    def last_diagnostics(self):
        return self._last_diagnostics

    @property
    def in_ds_stop(self):
        return self._in_ds_stop

    def stop(self):
        """Synchronous planner, no worker to stop."""

    def close(self):
        self.stop()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def reset_diagnostics(self):
        self._last_diagnostics = None
        self._counts = dict.fromkeys(_TIERS, 0)
        self._modes = [0, 0, 0]
        self._times = {k: [] for k in ("total", "sampler", "landability", "sampler_plus_landability", "qp", "astar")}
        self._feas = []
        self._replans = 0

    def _record(self, plan, diag, start):
        diag.total_ms = plan.solve_time_ms = (perf_counter() - start) * 1e3
        self._last_diagnostics = plan.diagnostics = diag
        self._counts[diag.fallback_tier] += 1
        self._replans += int(diag.replanned)
        self._times["total"].append(diag.total_ms)
        if diag.sampler_ms:
            self._times["sampler"].append(diag.sampler_ms)
            self._times["sampler_plus_landability"].append(diag.sampler_ms + diag.landability_ms)
        if diag.landability_ms:
            self._times["landability"].append(diag.landability_ms)
        if diag.fallback_tier == "sampler_qp":
            self._modes[diag.selected_mode] += 1
        if diag.p_feasible is not None:
            self._feas.append(diag.p_feasible)
        return plan

    def get_diagnostics(self):
        n = sum(self._counts.values())
        return {
            "total_calls": n, "replan_calls": self._replans, "sampler_calls": len(self._times["sampler"]),
            "tier_counts": self._counts.copy(), "mode_counts": self._modes.copy(),
            "tier_rates": {k: v / max(1, n) for k, v in self._counts.items()},
            "replan_tier_rates": {k: self._counts[k] / max(1, self._replans) for k in
                                  ("sampler_qp", "astar_qp", "capture_stop", "closing_snap")},
            "mean_p_feasible": float(np.mean(self._feas)) if self._feas else None,
            "min_p_feasible": min(self._feas, default=None),
            "timing_ms": {k: _stats(v) for k, v in self._times.items()},
            "path_s": self.path_s_cursor, "path_progress": self.path_progress,
            "last": self.last_diagnostics.to_dict() if self.last_diagnostics else None,
        }

    def reset_runtime_state(self):
        self._path_s_cursor = self.path.s_start if self.path else 0.0
        self._last_feet = self._last_pose = self._plan = self._teacher_start = None
        self._step_id = self._committed_ref = None
        self._last_phi = 0.0
        self._stop_committed = self._in_ds_stop = self._path_dirty = False
        self._last_dyn_time, self._dyn_gap = -math.inf, 10.0
        self._dyn_replan_count_step = 0
        self._evade_side = {}
        self._hidden = np.zeros(es.EGO_HIDDEN_DIM, np.float32)
        self._grid = np.zeros((es.EGO_GRID_CHANNELS, 64, 64), np.float32)
        self._grid[2] = 1.0
        self._esdf, self._manual = None, False
        self.teacher_trace.clear()
        self.reset_diagnostics()

    def reset(self, *, keep_path=False):
        if not keep_path:
            self.clear_path()
        self.reset_runtime_state()

    def clear_path(self):
        self._terminal_pair = self._path = self._knots = self._path_expire_t = self._teacher_start = None
        self._path_is_terminal = self._path_dirty = True
        self._path_s_cursor = 0.0

    def _on_target(self, foot, p, yaw):
        target = self._terminal_pair[foot]
        return (math.hypot(p[0] - target[0], p[1] - target[1]) <= self.cfg.foot_stop_tol_m
                and abs(math.remainder(yaw - self._terminal_pair[2], math.tau)) <= self.cfg.foot_stop_yaw_tol_rad)

    def _aligned(self, cursor, locked=None):
        if self.path is None:
            return True
        if not self._path_is_terminal or self.path.s_end - cursor > es.EGO_PATH_LOOKAHEAD_M:
            return False
        feet = list(self._last_feet)
        if locked:
            feet[locked.foot] = locked.pos, locked.yaw
        return all(self._on_target(i, *foot) for i, foot in enumerate(feet))

    def _settled(self, velocity):
        (left, yaw), (right, _) = self._last_feet
        dx, dy = rotate_xy_np(*(right[:2] - left[:2]), yaw)
        compact = abs(dx) <= ft.G1_DS_MAX_STAGGER_X + 0.06 and 0.13 <= -dy <= 0.38
        landed = self._stop_committed and self._plan is not None and self._plan.steps[0].is_stop
        return landed or (compact and (velocity is None or math.hypot(*velocity[:2]) <= 0.36))

    def set_path(self, path, *, s_cursor=None, reset_state=True,
                 terminal_stance_width=ft.G1_NOMINAL_STANCE_WIDTH, is_terminal=True):
        if not isinstance(path, pu.SE2Path):
            arr = np.asarray(path)
            path = (pu.SE2Path.from_array(arr) if arr.ndim == 2 and arr.shape[1] >= 4
                    else pu.local_trajectory_to_se2_path_np(arr, np.zeros(2), 0.0))
        self._path, self._knots = path, pu.cache_se2_knots(path)
        self._path_is_terminal = bool(is_terminal)
        self._terminal_pair = pu.terminal_foot_pair_np(path, terminal_stance_width)
        self._path_expire_t = self._teacher_start = None
        if reset_state:
            self.reset_runtime_state()
        cursor = self.path_s_cursor if s_cursor is None else float(s_cursor)
        self._path_s_cursor = max(path.s_start, min(cursor, path.s_end))
        self._path_dirty = True
        locked = self._plan.steps[0] if self._plan and self._stop_committed else None
        if self._stop_committed and not (self._aligned(self.path_s_cursor) or self._aligned(self.path_s_cursor, locked)):
            self._stop_committed = self._in_ds_stop = False
        return path

    def set_local_trajectory(self, waypoints, *, t_obs, base_pos_odom=None, base_yaw_odom=None,
                             estimator=None, t_now=None, is_terminal=False, stop_req=False, timeout_s=2.0):
        now = t_obs if t_now is None else t_now
        if stop_req and self._last_pose is not None:
            return self.set_path(pu.terminal_pose_path(*self._last_pose), reset_state=False)
        if estimator is not None:
            pos, yaw, ok = estimator.lookup_base_pose(now if stop_req else t_obs, t_now=t_now)
            if not ok:
                return None
        else:
            pos = np.zeros(2) if base_pos_odom is None else np.asarray(base_pos_odom)[:2]
            yaw = 0.0 if base_yaw_odom is None else base_yaw_odom
        if stop_req:
            return self.set_path(pu.terminal_pose_path(pos, yaw), reset_state=False)
        path = pu.local_trajectory_to_se2_path_np(waypoints, pos, yaw)
        self.set_path(path, s_cursor=0.0, reset_state=False, is_terminal=is_terminal)
        self._path_expire_t = now + timeout_s
        return path

    def set_local_subgoal(self, xy, *, yaw=None, t_obs, base_pos_odom=None, base_yaw_odom=None,
                          estimator=None, t_now=None, stop_on_arrival=True, timeout_s=2.0):
        x, y = np.asarray(xy).ravel()[:2]
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Expected a finite local subgoal")
        dist = math.hypot(x, y)
        scale = 4.0 / max(4.0, dist)
        if yaw is None:
            yaw = math.atan2(y, x) if dist >= 0.45 else 0.0
        return self.set_local_trajectory([[0.0, 0.0, 0.0], [x * scale, y * scale, yaw]], t_obs=t_obs,
            base_pos_odom=base_pos_odom, base_yaw_odom=base_yaw_odom, estimator=estimator,
            t_now=t_now, is_terminal=stop_on_arrival, timeout_s=timeout_s)

    def set_perception_provider(self, provider):
        self._perception_provider, self._manual = provider, False

    def set_teacher_perception(self, grid, esdf):
        self._grid, self._esdf, self._manual = np.asarray(grid, np.float32), esdf, True

    def _pull(self):
        p = self._perception_provider
        if p is not None and not self._manual:
            self._grid, self._esdf = p() if callable(p) else (
                p.get_local_grid(), DualESDF(*p.get_static_dual_esdf_m(), margin=self.cfg.obs_safety_margin_m))

    def set_obstacles(self, obstacles):
        self._moving = [
            (*map(float, o.pos_xy), *map(float, o.vel_xy), float(o.radius), float(o.sigma_v),
             float(o.t0), o.height > ft.G1_LOW_OBS_HEIGHT_MAX,
             int(o.obs_id) if getattr(o, "obs_id", 0) != 0 else -(idx + 1))
            for idx, o in enumerate(obstacles) if math.hypot(*o.vel_xy) > self.cfg.dyn_speed_thresh_mps
        ]

    def set_local_obstacles(self, local_tubes, p_td, psi_td, t_now=0.0):
        world = [replace(o, pos_xy=np.asarray(p_td)[:2] + rotate_xy_np(*o.center_at(t_now), -psi_td),
                         vel_xy=np.array(rotate_xy_np(*o.vel_xy, -psi_td)), t0=t_now) for o in local_tubes]
        self.set_obstacles(world)
        return world

    def _update_pose(self, pose, now):
        self._last_pose = pose
        if self._path_expire_t is not None and now > self._path_expire_t:
            self.set_path(pu.terminal_pose_path(*pose), reset_state=False)

    def _project(self, pose):
        if self.path is None:
            return 0.0, 0.0, 0.0
        return pu.project_se2_cursor_np(self._knots, *pose, self.path_s_cursor, self.cfg.cursor_search_ahead_m)

    def _reference(self, p, yaw, cursor):
        return pu.resample_ref_path_5d_np(self.path, p, yaw, s_cursor=cursor,
                                         is_terminal=self._path_is_terminal, knots=self._knots)

    def _jump(self, ref):
        a, b = self._committed_ref[:6], ref[:6]
        delta = np.linalg.norm(a[:, :2] - b[:, :2], axis=1)
        angle = np.arctan2(a[:, 2] * b[:, 3] - a[:, 3] * b[:, 2], (a[:, 2:4] * b[:, 2:4]).sum(1))
        return (self._committed_ref[-1, 4] != ref[-1, 4] or a[0, 4] != b[0, 4]
                or delta.mean() > 0.35 or np.abs(angle).mean() > math.radians(25))

    def _static_envelope(self, stance, swing, step, frame, index):
        """Minimum static DualESDF clearance and outward gradient at the worst sample."""
        esdf = None if index >= self.cfg.static_horizon_steps else self._esdf
        if esdf is None:
            return 10.0, 0.0, 0.0
        x, y = float(step.pos[0]), float(step.pos[1])
        sx, sy = float(swing[0]), float(swing[1])
        stx, sty = float(stance[0]), float(stance[1])
        b1x, b1y = (x + stx) * 0.5, (y + sty) * 0.5
        best = 10.0, 0.0, 0.0
        for qx, qy, r, trunk in (
            (x, y, ft.G1_FOOT_COLLISION_RADIUS, False),
            (b1x, b1y, ft.G1_UPPER_BODY_RADIUS, True),
            ((x + sx) * 0.5, (y + sy) * 0.5, 0.08, False),
            (0.75 * x + 0.25 * sx, 0.75 * y + 0.25 * sy, 0.08, False),
        ):
            d, gx, gy = esdf.sample_xy(qx, qy, frame.pos, frame.yaw, trunk)
            gap = d - r - esdf.margin
            if gap < best[0]:
                best = gap, gx, gy
        return best

    def _envelope_parts(self, stance, swing, step, frame, index, now, duration, *, dynamic_only=False):
        """Compute static and dynamic clearances in one pass, returning (gap_stat, gap_dyn, gx, gy, threat)."""
        moving = self._moving if index < self.cfg.dyn_horizon_steps else ()
        if dynamic_only:
            gap_stat, s_gx, s_gy = 10.0, 0.0, 0.0
        else:
            gap_stat, s_gx, s_gy = self._static_envelope(stance, swing, step, frame, index)
        if not moving:
            return gap_stat, 10.0, s_gx, s_gy, None
        x, y = float(step.pos[0]), float(step.pos[1])
        sx, sy = float(swing[0]), float(swing[1])
        stx, sty = float(stance[0]), float(stance[1])
        b0x, b0y = (stx + sx) * 0.5, (sty + sy) * 0.5
        b1x, b1y = (x + stx) * 0.5, (y + sty) * 0.5
        d_gap, d_gx, d_gy, threat = 10.0, 0.0, 0.0, None
        margin = self.cfg.obs_safety_margin_m
        for ox, oy, vx, vy, radius, sigma, t0, tall, obs_id in moving:
            age0 = max(0.0, now - t0)
            onx, ony = ox + age0 * vx, oy + age0 * vy
            dx, dy = x - onx - duration * vx, y - ony - duration * vy
            gap = math.hypot(dx, dy) - radius - sigma * (age0 + duration) - ft.G1_FOOT_COLLISION_RADIUS - margin
            if gap < d_gap:
                d_gap, d_gx, d_gy = gap, dx, dy
                threat = (obs_id, onx, ony, vx, vy, radius, t0, tall)
            if tall:
                d, s, dx, dy = _cpa_gap(b0x, b0y, b1x, b1y, onx, ony, vx, vy, duration, 0.15 * duration)
                gap = d - radius - sigma * (age0 + s) - ft.G1_UPPER_BODY_RADIUS - margin
                if gap < d_gap:
                    d_gap, d_gx, d_gy = gap, dx, dy
                    threat = (obs_id, onx, ony, vx, vy, radius, t0, tall)
            d, s, dx, dy = _cpa_gap(sx, sy, x, y, onx, ony, vx, vy, duration, 0.25 * duration)
            gap = d - radius - sigma * (age0 + s) - 0.08 - margin
            if gap < d_gap:
                d_gap, d_gx, d_gy = gap, dx, dy
                threat = (obs_id, onx, ony, vx, vy, radius, t0, tall)
        if d_gap < gap_stat:
            return gap_stat, d_gap, d_gx, d_gy, threat
        return gap_stat, d_gap, s_gx, s_gy, None

    def _envelope_detail(self, stance, swing, step, frame, index, now, duration, *, dynamic_only=False):
        """Minimum signed clearance, outward direction, and dominant dynamic threat if any."""
        gap_stat, gap_dyn, gx, gy, threat = self._envelope_parts(
            stance, swing, step, frame, index, now, duration, dynamic_only=dynamic_only
        )
        return min(gap_stat, gap_dyn), gx, gy, threat

    def _envelope(self, stance, swing, step, frame, index, now, duration, *, dynamic_only=False):
        """Minimum signed clearance and outward direction at the worst sample."""
        gap, gx, gy, _ = self._envelope_detail(
            stance, swing, step, frame, index, now, duration, dynamic_only=dynamic_only
        )
        return gap, gx, gy

    def _ref_tangent_world(self, frame, ref):
        """Unit local reference tangent rotated into world coordinates."""
        if ref is not None and len(ref) >= 2:
            x0, y0 = float(ref[0, 0]), float(ref[0, 1])
            for k in range(1, len(ref)):
                dx, dy = float(ref[k, 0]) - x0, float(ref[k, 1]) - y0
                norm = math.hypot(dx, dy)
                if norm > 0.05:
                    wx, wy = rotate_xy_np(dx / norm, dy / norm, -frame.yaw)
                    return float(wx), float(wy)
        return math.cos(frame.yaw), math.sin(frame.yaw)

    def _probe_side_static_clearance(self, px, py, dir_x, dir_y, frame, tall):
        """Minimum static DualESDF clearance along a lateral ray up to evade_probe_dist_m."""
        if self._esdf is None:
            return 10.0
        r = ft.G1_UPPER_BODY_RADIUS if tall else ft.G1_FOOT_COLLISION_RADIUS
        d_max = self.cfg.evade_probe_dist_m
        min_gap = 10.0
        for dist in (0.35 * d_max, 0.65 * d_max, d_max):
            d, _, _ = self._esdf.sample_xy(px + dist * dir_x, py + dist * dir_y, frame.pos, frame.yaw, tall)
            min_gap = min(min_gap, d - r - self._esdf.margin)
        return min_gap

    def _pick_evade_side(self, obs_id, pt_x, pt_y, onx, ony, nx_hat, ny_hat, frame, tall, now):
        """Choose sticky lateral evasion side in {-1, +1}, flipping if static ESDF blocks it."""
        self._evade_side = {k: v for k, v in self._evade_side.items() if now <= v[1]}
        clr_pos = self._probe_side_static_clearance(pt_x, pt_y, nx_hat, ny_hat, frame, tall)
        clr_neg = self._probe_side_static_clearance(pt_x, pt_y, -nx_hat, -ny_hat, frame, tall)
        entry = self._evade_side.get(obs_id)
        is_sticky = False
        if entry is not None:
            side = entry[0]
            clr_pref = clr_pos if side > 0 else clr_neg
            clr_opp = clr_neg if side > 0 else clr_pos
            if clr_pref < 0.0 and clr_opp > clr_pref + 0.12:
                side = -side
            else:
                is_sticky = True
        elif abs(clr_pos - clr_neg) > 0.12:
            side = 1 if clr_pos > clr_neg else -1
        else:
            side = 1 if _ray_perp_signed(pt_x, pt_y, onx, ony, nx_hat, ny_hat) >= 0.0 else -1
        return side, is_sticky

    def _evade_dynamic(
        self, frame, swing, stance, step, index, dt, project, threat, ref, now, gap_stat_base, gap_dyn_base
    ):
        """Converged single-pass lateral evasion search with hard static & gap_dyn floor."""
        cfg = self.cfg
        obs_id, onx, ony, vx, vy, _, _, tall = threat
        tx, ty = self._ref_tangent_world(frame, ref)
        v_norm = math.hypot(vx, vy)
        nx_hat, ny_hat = (-vy / v_norm, vx / v_norm) if v_norm > 1e-6 else (-ty, tx)

        base = step.pos.copy()
        base_yaw = step.yaw
        bx0, by0 = float(base[0]), float(base[1])
        stx, sty = float(stance.pos[0]), float(stance.pos[1])
        sx, sy = float(swing[0]), float(swing[1])
        b0x, b0y = (stx + sx) * 0.5, (sty + sy) * 0.5
        ref_x = 0.5 * (bx0 + stx) if tall else bx0
        ref_y = 0.5 * (by0 + sty) if tall else by0
        pref_side, is_sticky = self._pick_evade_side(obs_id, ref_x, ref_y, onx, ony, nx_hat, ny_hat, frame, tall, now)
        side_weight = cfg.evade_w_side if is_sticky else min(0.005, cfg.evade_w_side)
        d_perp_before = abs(_ray_perp_signed(ref_x, ref_y, onx, ony, nx_hat, ny_hat))
        w_retreat = cfg.evade_w_retreat_deep if gap_dyn_base < -cfg.obs_safety_margin_m else cfg.evade_w_retreat
        dyn_floor = gap_dyn_base - cfg.evade_gap_dyn_drop_tol_m

        # Precompute per-obstacle state at t_start once across all candidate probes.
        t_start = step.t_start
        margin = cfg.obs_safety_margin_m
        mov_pre = []
        if index < cfg.dyn_horizon_steps:
            for ox, oy, mvx, mvy, rad, sig, t0, mtall, _ in self._moving:
                age0 = max(0.0, t_start - t0)
                ox0, oy0 = ox + age0 * mvx, oy + age0 * mvy
                mov_pre.append((
                    ox0, oy0, ox0 + dt * mvx, oy0 + dt * mvy, mvx, mvy,
                    rad + sig * (age0 + dt) + ft.G1_FOOT_COLLISION_RADIUS + margin,
                    rad + margin, sig, age0, mtall,
                ))

        head_on = (vx * tx + vy * ty) < -0.10
        offsets = (
            ((0.0, 0.14), (0.0, -0.14), (0.0, 0.24), (0.0, -0.24),
             (-0.06, 0.16), (-0.06, -0.16), (0.0, 0.08), (0.0, -0.08), (-0.10, 0.0))
            if head_on else
            ((0.0, 0.14), (0.0, -0.14), (0.0, 0.24), (0.0, -0.24),
             (0.10, 0.16), (0.10, -0.16), (0.06, 0.08), (0.06, -0.08), (-0.10, 0.0))
        )
        base_ss = 1 if gap_stat_base >= 0.0 else 0
        best_key = (base_ss, 1, min(gap_dyn_base, 0.15) + (25.0 * min(gap_stat_base, 0.0) if not base_ss else 0.0))
        best_pose = (base, base_yaw)
        best_lat_move = 0.0
        seen = [(bx0, by0)]
        s_body_min, s_sw_min = 0.15 * dt, 0.25 * dt

        for dt_off, dn_off in offsets:
            project(bx0 + dt_off * tx + dn_off * nx_hat, by0 + dt_off * ty + dn_off * ny_hat)
            cx, cy = float(step.pos[0]), float(step.pos[1])
            if any((cx - px0) * (cx - px0) + (cy - py0) * (cy - py0) < 1e-6 for px0, py0 in seen):
                continue
            seen.append((cx, cy))
            gap_stat = self._static_envelope(stance.pos, swing, step, frame, index)[0]
            gap_dyn = 10.0
            b1x, b1y = (cx + stx) * 0.5, (cy + sty) * 0.5
            for ox0, oy0, ox1, oy1, mvx, mvy, foot_pad, base_pad, sig, age0, mtall in mov_pre:
                g = math.hypot(cx - ox1, cy - oy1) - foot_pad
                gap_dyn = min(gap_dyn, g)
                if mtall:
                    d, s, _, _ = _cpa_gap(b0x, b0y, b1x, b1y, ox0, oy0, mvx, mvy, dt, s_body_min)
                    g = d - base_pad - sig * (age0 + s) - ft.G1_UPPER_BODY_RADIUS
                    gap_dyn = min(gap_dyn, g)
                d, s, _, _ = _cpa_gap(sx, sy, cx, cy, ox0, oy0, mvx, mvy, dt, s_sw_min)
                g = d - base_pad - sig * (age0 + s) - 0.08
                gap_dyn = min(gap_dyn, g)
            px = b1x if tall else cx
            py = b1y if tall else cy
            d_perp_after = abs(_ray_perp_signed(px, py, onx, ony, nx_hat, ny_hat))
            mv_x, mv_y = cx - bx0, cy - by0
            retreat = max(0.0, -(mv_x * tx + mv_y * ty))
            lat_move = mv_x * nx_hat + mv_y * ny_hat
            same_side = 1.0 if lat_move * pref_side > 0.015 else 0.0
            static_safe = 1 if gap_stat >= 0.0 else 0
            dyn_ok = 1 if gap_dyn >= dyn_floor else 0
            score = (
                min(gap_dyn, 0.15)
                + cfg.evade_w_perp * (d_perp_after - d_perp_before)
                - w_retreat * retreat
                + side_weight * same_side
                + (25.0 * min(gap_stat, 0.0) if not static_safe else 0.0)
                - (15.0 * (gap_dyn_base - gap_dyn) if not dyn_ok else 0.0)
            )
            key = (static_safe, dyn_ok, score)
            if key > best_key:
                best_key = key
                best_pose = (step.pos.copy(), step.yaw)
                best_lat_move = lat_move

        step.pos, step.yaw = best_pose
        chosen_side = pref_side if abs(best_lat_move) <= 0.015 else (1 if best_lat_move > 0.0 else -1)
        self._evade_side[obs_id] = (chosen_side, now + cfg.evade_side_ttl_s)

    def _clearance(self, frame, swing, steps, now, phi, locked=False, dynamic_only=False):
        if not self._moving and (dynamic_only or self._esdf is None):
            return 10.0
        n = self.cfg.dyn_horizon_steps
        if not dynamic_only:
            n = max(n, self.cfg.static_horizon_steps)
        stance, gap = frame.pos, 10.0
        for i, step in enumerate(steps[:n]):
            dt = max(0.02, (1 - phi) * step.step_duration) if i == 0 else step.step_duration
            if i or not locked:
                gap = min(gap, self._envelope(stance, swing, step, frame, i, now, dt, dynamic_only=dynamic_only)[0])
            if step.is_stop:
                break
            now += dt + step.ds_duration
            swing, stance = stance, step.pos
        return gap

    def _guard(self, frame, swing, steps, phi, locked, *, ref=None, in_terminal=False, t_now=None):
        """Project each free target back into its predecessor's reachable set after every push."""
        stance = frame
        for i, step in enumerate(steps[:2]):
            dt = step.t_end - step.t_start - step.ds_duration
            now = step.t_start if t_now is None else float(t_now)

            def project(x, y, i=i, step=step, swing=swing, stance=stance, dt=dt):
                if not i and 0.05 < phi <= self.cfg.phi_retarget_max:
                    dx, dy = x - swing[0], y - swing[1]
                    radius = min(ft.G1_RETARGET_PERT_CAP, self.cfg.v_swing_max * dt)
                    scale = min(1.0, radius / max(1e-9, math.hypot(dx, dy)))
                    x, y = swing[0] + dx * scale, swing[1] + dy * scale
                u = np.array([*rotate_xy_np(x - stance.pos[0], y - stance.pos[1], stance.yaw), 0.0])
                pos, yaw = ft.clamp_u1_local_np(step.foot, u, step.yaw - stance.yaw)
                step.pos, step.yaw = ft.local_to_world_pose_np(pos, yaw, stance.pos, stance.yaw)

            def adjust(x, y, i=i, step=step, swing=swing, stance=stance, dt=dt, project=project):
                project(x, y)
                return self._envelope_detail(stance.pos, swing, step, frame, i, step.t_start, dt)
            if i or not locked:
                project(*step.pos[:2])
                gap_stat, gap_dyn, gx, gy, threat = self._envelope_parts(
                    stance.pos, swing, step, frame, i, step.t_start, dt
                )
                gap = min(gap_stat, gap_dyn)
                if gap < 0.0 and threat is not None and self.cfg.enable_dynamic_evade:
                    # Preserve terminal alignment unless a real physical collision (beyond margin) looms.
                    if not (in_terminal and gap >= -self.cfg.obs_safety_margin_m):
                        self._evade_dynamic(
                            frame, swing, stance, step, i, dt, project, threat, ref, now, gap_stat, gap_dyn
                        )
                elif gap < 0.0:
                    for _ in range(self.cfg.esdf_push_iters):
                        if gap >= 0.0:
                            break
                        scale = min(self.cfg.esdf_push_step_max_m, 0.01 - gap) / max(1e-9, math.hypot(gx, gy))
                        gap, gx, gy, _ = adjust(step.pos[0] + scale * gx, step.pos[1] + scale * gy)
                    if gap < 0.0:
                        base = step.pos
                        best = gap, base, step.yaw
                        for dx, dy in ((0.12, 0.0), (-0.12, 0.0), (0.06, 0.10), (0.06, -0.10)):
                            x, y = rotate_xy_np(dx, dy, -stance.yaw)
                            gap = adjust(base[0] + x, base[1] + y)[0]
                            if gap > best[0]:
                                best = gap, step.pos, step.yaw
                        _, step.pos, step.yaw = best
            swing, stance = stance.pos, step

    def _observe(self, mode, stance, swing, yaw, xi, phi, duration, state, active=None, active_yaw=None):
        p, a = stance.pos, stance.yaw
        obs = np.zeros(self.teacher.obs_dim, np.float32)
        obs[mode] = 1.0
        obs[3:6] = math.sin(math.pi * phi), math.cos(math.pi * phi), duration * (1 - phi)
        delta = math.remainder(yaw - a, math.tau)
        obs[6:11] = (*rotate_xy_np(*(swing[:2] - p[:2]), a), swing[2] - p[2], math.cos(delta), math.sin(delta))
        if state["swing_vel_local"] is not None:
            obs[11:14] = state["swing_vel_local"]
        if mode == ft.MODE_DS_STOP:
            obs[14:19] = obs[6:11]
        elif active is None:
            obs[15], obs[17] = (1 - 2 * mode) * ft.G1_NOMINAL_STANCE_WIDTH, 1.0
        else:
            obs[14:17] = _pos3(active)
            if active_yaw is None and len(active) >= 5:
                active_yaw = math.atan2(active[4], active[3])
            obs[17:19] = math.cos(active_yaw or 0.0), math.sin(active_yaw or 0.0)
        pos, vel = state["com_pos_xy"], state["com_vel_xy"]
        obs[19:21] = 0.5 * obs[6:8] if pos is None else rotate_xy_np(*(pos[:2] - p[:2]), a)
        obs[21] = ft.G1_COM_HEIGHT
        obs[26:28] = rotate_xy_np(*(xi - p[:2]), a)
        obs[30] = -1.0
        for key, i, n in (("pelvis_pos_local", 19, 3), ("proj_grav_b", 28, 3), ("ang_vel_b", 31, 3)):
            if state[key] is not None:
                vals = state[key][:n]
                obs[i : i + len(vals)] = vals
        ang = state["pelvis_yaw_local"]
        ang = 0.5 * delta if ang is None else ang
        obs[22:24] = math.cos(ang), math.sin(ang)
        if state["v_com_local"] is not None:
            obs[24:26] = state["v_com_local"][:2]
        else:
            obs[24:26] = self.cfg.omega_0 * (obs[26:28] - obs[19:21]) if vel is None else rotate_xy_np(*vel[:2], a)
        if len(obs) == 40:
            obs[34:] = contact_or_zeros_np(state["xi_contact_hat"])
        return obs

    def _infer(self, obs, ref, delta, history, phi, duration, startup=False, locked=False):
        start = perf_counter()
        if startup:
            raw, h = self.teacher.forward_raw(
                np.stack((self._grid, es.shift_ego_grid(self._grid, delta))), np.stack((obs, obs)),
                np.stack((ref, es.shift_ref_path_np(ref, delta))), np.stack((np.zeros_like(delta), delta)),
                np.zeros((2, 28), np.float32), np.broadcast_to(self._hidden, (2, es.EGO_HIDDEN_DIM)))
            left = bool(raw[0, -1] >= 0.0)
            raw, self._hidden = raw[int(left)], h[int(left)].copy()
        else:
            left = None
            raw, self._hidden = self.teacher.forward_raw(self._grid, obs, ref, delta, history, self._hidden)
        # Disable decoder post-stop padding. Geometry gates the unmodified neural sequence.
        decoded = es.decode_ego_output(raw, obs, phi=phi, active_t1=duration, active_stop1=0.0,
            first_swing_is_left=left, quantize_duration=self.cfg.quantize_duration,
            stop_threshold=math.inf, enforce_u1_lock=locked)
        return decoded, extract_landability_obs_core_np(obs[:34]), (perf_counter() - start) * 1e3, left

    def _land(self, core, rows, left, q, dq, contact):
        if self.landability is None:
            return (1.0, 1.0, 1.0), 0.0
        start = perf_counter()
        buf = self._land_buf
        buf[:, :29] = core if left is None else [anchor_landability_core_np(core, left, t) for t in rows[:, 0, 4]]
        buf[:, 29:41] = _STAND if q is None else q
        buf[:, 41:53] = 0.0 if dq is None else dq
        buf[:, 53:59] = contact_or_zeros_np(contact)
        buf[:, 59:65] = rows[:, 0]
        buf[:, 65:69] = rows[:, 1, :4]
        buf[:, 69], buf[:, 70] = rows[:, 1, 5], 1.0
        buf[rows[:, 0, 5] >= 0.5, 65:] = (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        probs = self.landability.predict(buf)[:, 0].tolist()
        return tuple(probs), (perf_counter() - start) * 1e3

    def choose_initial_swing_mode(self, p_left, psi_left, p_right, psi_right, *, xi_dcm=None,
            com_pos_xy=None, com_vel_xy=None, t_now=0.0, obstacles=None, pelvis_pos_local=None,
            pelvis_yaw_local=None, v_com_local=None, swing_vel_local=None, proj_grav_b=None,
            ang_vel_b=None, xi_contact_hat=None):
        if obstacles is not None:
            self.set_obstacles(obstacles)
        left, right = _pos3(p_left), _pos3(p_right)
        pose = _midpoint(left, psi_left, right, psi_right)
        self._last_feet = ((left, psi_left), (right, psi_right))
        self._update_pose(pose, t_now)
        cursor, _, _ = self._project(pose)
        if self._aligned(cursor) and self._settled(v_com_local if v_com_local is not None else com_vel_xy):
            return ft.MODE_DS_STOP
        self._pull()
        stance = FootstepTarget(ft.FOOT_LEFT, left, psi_left)
        xi = _dcm(xi_dcm, com_pos_xy, com_vel_xy, pose[0], self.cfg.omega_0)
        obs = self._observe(ft.MODE_DS_STOP, stance, right, psi_right, xi, 1.0, 0.0, locals())
        delta = np.array([*obs[6:8], ft.wrap_to_pi_np(psi_right - psi_left)], np.float32)
        ref = self._reference(left, psi_left, cursor)
        self._teacher_start = self._infer(obs, ref, delta, None, 0.0, 0.0, True)
        return ft.MODE_LEFT_SWING if self._teacher_start[3] else ft.MODE_RIGHT_SWING

    def _chain(self, frame, rows, now, phi, locked, duration):
        steps = []
        x, y, z = frame.pos.tolist()
        yaw, foot = frame.yaw, frame.foot
        for k, (dx, dy, c, s, t, stop) in enumerate(rows):
            foot = 1 - foot
            if k == 0 and locked is not None:
                x, y, z = locked.pos.tolist()
                yaw, t, stop = locked.yaw, locked.step_duration, locked.is_stop
            else:
                u, v = rotate_xy_np(dx, dy, -yaw)
                x, y, yaw = x + u, y + v, yaw + math.atan2(s, c)
                if k == 0 and duration is not None:
                    t = duration
            ds = self.cfg.ds_dwell_stop_s if stop else self.cfg.ds_dwell_default_s
            end = now + max(0.02, t * (1 - phi) if k == 0 else t) + ds
            steps.append(FootstepTarget(foot, np.array([x, y, z]), yaw, t, ds, stop, now, end))
            now = end
        return steps

    def _capture(self, frame, xi, phi, now, duration, locked):
        t = duration or 0.34
        dx, dy = rotate_xy_np(*(xi - frame.pos[:2]), frame.yaw)
        factor = math.exp(self.cfg.omega_0 * max(0.02, t * (1 - phi)))
        width = (1 - 2 * frame.foot) * ft.G1_NOMINAL_STANCE_WIDTH
        rows = [(factor * dx, factor * dy, 1.0, 0.0, t, False), (0.0, width, 1.0, 0.0, 0.36, False)]
        return self._chain(frame, rows, now, phi, locked, duration)

    def _gate(self, frame, steps, terminal, locked):
        one, two = steps[:2]
        hit = bool(terminal) and self._on_target(one.foot, one.pos, one.yaw)
        if not locked:
            one.is_stop = hit and self._on_target(frame.foot, frame.pos, frame.yaw)
        two.is_stop = one.is_stop or (hit and self._on_target(two.foot, two.pos, two.yaw))
        shift = 0.0
        for step in steps:
            step.t_start += shift
            dwell = self.cfg.ds_dwell_stop_s if step.is_stop else self.cfg.ds_dwell_default_s
            shift += dwell - step.ds_duration
            step.ds_duration = dwell
            step.t_end += shift

    def _hold(self, old, phi, step_id, start):
        frozen = phi > self.cfg.phi_retarget_max
        g = old.g_step.copy()
        rem = (1 - phi) * old.steps[0].step_duration
        g[8:11] = math.sin(math.pi * phi), math.cos(math.pi * phi), rem
        plan = FootstepPlan(old.mode, old.stance_foot, old.steps.copy(), phi, rem, old.xi_0, old.xi_traj,
                            g, old.qp_feasible, old.used_capture_stop, frozen, old.anchor_source)
        d = old.diagnostics
        diag = EgoPathPlanDiagnostics("hold_step", d.selected_mode, d.p_feasible, d.mode_p_feasible,
              d.mode_obs_clear, d.mode_ranking, d.mode_min_clearance_m, path_s=d.path_s,
              path_progress=d.path_progress, path_lat_err=d.path_lat_err, path_yaw_err=d.path_yaw_err,
              u1_locked=frozen, qp_feasible=d.qp_feasible)
        self._last_phi, self._step_id = phi, step_id
        return self._record(plan, diag, start)

    def plan_step(self, mode, p_left, psi_left, p_right, psi_right, *, phi=0.0, xi_dcm=None,
            com_pos_xy=None, com_vel_xy=None, t_now=0.0, p_swing_est=None, vis_obj_rel_stance=None,
            vis_obj_world=None, vis_valid=None, fk_step_delta=None, obstacles=None, step_id=None,
            force_astar=False, ds_canonical_u2=False, q_legs=None, dq_legs=None, pelvis_pos_local=None,
            pelvis_yaw_local=None, v_com_local=None, swing_vel_local=None, proj_grav_b=None,
            ang_vel_b=None, xi_contact_hat=None, active_u1_local=None, active_u1_yaw=None,
            active_stop_1=None, active_t1_dur=None, exit_ds=False, force_replan=False, teacher_step_delta=None):
        start = perf_counter()
        mode, phi = ft.parse_mode(mode), min(1.0, max(0.0, float(phi)))
        if obstacles is not None:
            self.set_obstacles(obstacles)
        old = self._plan
        left, right = _pos3(p_left), _pos3(p_right)
        pose = _midpoint(left, psi_left, right, psi_right)
        self._last_feet = ((left, psi_left), (right, psi_right))
        self._update_pose(pose, t_now)
        same = (old is not None and old.mode == mode != ft.MODE_DS_STOP and phi > 0.0
                and phi >= self._last_phi - 0.25 and step_id in (None, self._step_id))
        reason = "force" if force_replan else "new_step"
        if same and (self._stop_committed or not force_replan):
            trigger = None
            if self._path_dirty and not self._stop_committed:
                cursor, _, _ = self._project(pose)
                frame = old.stance_foot
                if old.steps[0].is_stop or self._jump(self._reference(frame.pos, frame.yaw, cursor)):
                    trigger = "path_jump"
                self._path_dirty = False
            cfg = self.cfg
            phi_soft = min(cfg.phi_retarget_max, cfg.dyn_intrusion_phi_max)
            phi_hard = min(cfg.phi_retarget_max, max(cfg.dyn_intrusion_phi_max, cfg.dyn_intrusion_hard_phi_max))
            max_soft = cfg.dyn_intrusion_max_per_step
            max_hard = max(max_soft, cfg.dyn_intrusion_hard_max_per_step)
            if (not trigger and not self._stop_committed and self._moving and phi < phi_hard
                    and self._dyn_replan_count_step < max_hard
                    and not old.steps[0].is_stop and t_now - self._last_dyn_time >= 0.08 - 1e-9):
                sw = p_swing_est if p_swing_est is not None else (left if mode == ft.MODE_LEFT_SWING else right)
                gap = self._clearance(old.stance_foot, sw, old.steps, t_now, phi, dynamic_only=True)
                if gap < 0.0 and (self._dyn_gap >= 0.0 or gap < self._dyn_gap - cfg.dyn_intrusion_hyst_m):
                    dt0 = max(0.02, (1.0 - phi) * old.steps[0].step_duration)
                    gap0 = self._envelope(
                        old.stance_foot.pos, sw, old.steps[0], old.stance_foot, 0, t_now, dt0, dynamic_only=True
                    )[0]
                    is_hard = (gap0 < -cfg.obs_safety_margin_m) or (
                        self._dyn_gap < 0.0 and gap0 < 0.0 and gap < self._dyn_gap - cfg.dyn_intrusion_hard_drop_m
                    )
                    phi_lim = phi_hard if is_hard else phi_soft
                    cnt_lim = max_hard if is_hard else max_soft
                    if phi < phi_lim and self._dyn_replan_count_step < cnt_lim:
                        trigger, self._last_dyn_time = "dyn_intrusion", t_now
                        self._dyn_replan_count_step += 1
            if trigger is None:
                return self._hold(old, phi, step_id, start)
            reason = trigger
        else:
            self._dyn_replan_count_step = 0

        cursor, lat, err = self._project(pose)
        self._path_s_cursor = cursor
        xi = _dcm(xi_dcm, com_pos_xy, com_vel_xy, pose[0], self.cfg.omega_0)
        reached = (mode == ft.MODE_DS_STOP or phi <= 0.08) and self._aligned(cursor) and self._settled(
            v_com_local if v_com_local is not None else com_vel_xy)
        diag = EgoPathPlanDiagnostics("ds_stop", None, None, (0.0,) * 3, (True,) * 3, path_s=cursor,
            path_progress=self.path_progress, path_lat_err=lat, path_yaw_err=err)
        if mode == ft.MODE_DS_STOP and self.path is not None and not reached:
            mode = self.choose_initial_swing_mode(left, psi_left, right, psi_right, xi_dcm=xi, t_now=t_now,
                com_pos_xy=com_pos_xy, com_vel_xy=com_vel_xy, pelvis_pos_local=pelvis_pos_local,
                pelvis_yaw_local=pelvis_yaw_local, v_com_local=v_com_local, swing_vel_local=swing_vel_local,
                proj_grav_b=proj_grav_b, ang_vel_b=ang_vel_b, xi_contact_hat=xi_contact_hat)
            phi = 0.0
        if mode == ft.MODE_DS_STOP or reached:
            self._stop_committed = True
            self._plan = self._teacher_start = None
            self._in_ds_stop, diag.u1_locked = True, True
            l = FootstepTarget(ft.FOOT_LEFT, left, psi_left, 0.0, self.cfg.ds_dwell_stop_s, True)
            r = FootstepTarget(ft.FOOT_RIGHT, right, psi_right, 0.0, self.cfg.ds_dwell_stop_s, True)
            plan = FootstepPlan(ft.MODE_DS_STOP, l, [r, l.copy()], 1.0, 0.0, xi, xi[None], mid_swing_frozen=True)
            plan.g_step = plan.to_g_step(ds_canonical_u2=ds_canonical_u2)
            return self._record(plan, diag, start)

        self._in_ds_stop = self._path_dirty = False
        ps, a, sw, b = (right, psi_right, left, psi_left) if mode == ft.MODE_LEFT_SWING else (left, psi_left, right, psi_right)
        frame = FootstepTarget(1 - mode, ps, a, 0.0, self.cfg.ds_dwell_default_s)
        swing = sw if p_swing_est is None else _pos3(p_swing_est)
        ref = self._reference(ps, a, cursor)
        startup, self._teacher_start = self._teacher_start, None
        self._pull()
        duration = old.steps[0].step_duration if same else None
        locked = None
        if phi > self.cfg.phi_retarget_max:
            if same:
                locked = old.steps[0]
            elif active_u1_local is not None:
                ang = active_u1_yaw
                if ang is None and len(active_u1_local) >= 5:
                    ang = math.atan2(active_u1_local[4], active_u1_local[3])
                pos, yaw = ft.local_to_world_pose_np(_pos3(active_u1_local), ang or 0.0, ps, a)
                locked = FootstepTarget(mode, pos, yaw, min(0.55, max(0.30, active_t1_dur or 0.42)), is_stop=bool(active_stop_1))
        diag.replanned, diag.u1_locked = True, locked is not None
        prev = old.steps[1:] if old and old.mode != mode else (old.steps if old else [])
        if startup is None or startup[3] != (mode == ft.MODE_LEFT_SWING):
            if same and (locked or active_u1_local is None):
                active_u1_local, active_u1_yaw = ft.world_to_local_pose_np(old.steps[0].pos, old.steps[0].yaw, ps, a)
            t1 = duration or active_t1_dur or 0.42
            obs = self._observe(mode, frame, swing, b, xi, phi, t1, locals(), active_u1_local, active_u1_yaw)
            hist = es.PlanKStep(tuple(prev)).encode_history(ps, a, mode)
            delta = np.zeros(3, np.float32) if same or teacher_step_delta is None else np.asarray(teacher_step_delta, np.float32)
            startup = self._infer(obs, ref, delta, hist, phi, t1, locked=locked is not None)
        dec, core, diag.sampler_ms, first_left = startup
        rows = dec.steps_se2
        plans = [self._chain(frame, row, t_now, phi, locked, duration) for row in rows.tolist()]
        terminal = self._terminal_pair is not None and ref[-1, 4] > 0.5
        if terminal or locked:
            for row, plan_steps in zip(rows, plans, strict=True):
                self._gate(frame, plan_steps, terminal, locked)
                row[0, 5], row[1, 5] = plan_steps[0].is_stop, plan_steps[1].is_stop
        probs, diag.landability_ms = self._land(core, rows, first_left, q_legs, dq_legs, xi_contact_hat)
        gaps = tuple(self._clearance(frame, swing, p, t_now, phi, locked is not None) for p in plans)

        def score(m):
            continuity = 0.0
            if prev and reason != "path_jump":
                pairs = zip(plans[m], prev[:4], strict=False)
                continuity = sum(0.85**k * (math.dist(x.xy, y.xy) + 0.25 * abs(math.remainder(x.yaw - y.yaw, math.tau)))
                                 for k, (x, y) in enumerate(pairs)) / min(4, len(prev))
            cfg = self.cfg
            return (float(dec.pi_logits[m]) + cfg.w_land * probs[m] + cfg.w_clr_pos * min(gaps[m], 0.20)
                    - cfg.w_clr_neg * max(-gaps[m], 0.0) - cfg.w_cont * continuity)

        diag.mode_ranking = tuple(sorted(range(3), key=score, reverse=True))
        m = diag.mode_ranking[0]
        diag.selected_mode, diag.p_feasible, diag.mode_p_feasible = m, probs[m], probs
        diag.mode_min_clearance_m, diag.mode_obs_clear = gaps, tuple(g >= 0 for g in gaps)
        if max(probs) < float(np.float32(min(0.35, self.cfg.p_feasible_floor))):
            diag.fallback_tier, diag.qp_feasible = "capture_stop", False
            steps = self._capture(frame, xi, phi, t_now, duration, locked)
        else:
            diag.fallback_tier = "sampler_qp"
            steps = plans[m]
        if not diag.qp_feasible or gaps[m] < 0 or 0.05 < phi <= self.cfg.phi_retarget_max:
            self._guard(
                frame, swing, steps, phi, locked is not None,
                ref=ref, in_terminal=diag.qp_feasible and terminal, t_now=t_now,
            )
            self._gate(frame, steps, diag.qp_feasible and terminal, locked)
        self._stop_committed = steps[0].is_stop
        self._dyn_gap = self._clearance(frame, swing, steps, t_now, phi, dynamic_only=True)
        self._last_dyn_time = t_now
        plan = FootstepPlan(mode, frame, steps, phi, (1 - phi) * steps[0].step_duration, xi, np.stack((xi, xi)),
            qp_feasible=diag.qp_feasible, used_capture_stop=not diag.qp_feasible,
            mid_swing_frozen=diag.u1_locked, anchor_source="se2_path" if self.path else "direct")
        plan.g_step = plan.to_g_step()
        self._plan, self._committed_ref, self._last_phi, self._step_id = plan, ref, phi, step_id
        self.teacher_trace.append({
            "step_id": step_id, "phi": phi, "time_s": float(t_now), "mode": mode, "trigger": reason,
            "tier": diag.fallback_tier, "selected_mode": diag.selected_mode,
            "mode_ranking": list(diag.mode_ranking), "mode_clear": list(diag.mode_obs_clear),
            "committed": [{"foot": u.foot, "position": u.pos.tolist(), "yaw": u.yaw,
                          "duration": u.step_duration, "stop": u.is_stop} for u in steps],
        })
        return self._record(plan, diag, start)


def _dcm(xi, pos, vel, mid, omega):
    if xi is not None:
        return np.asarray(xi, dtype=float)[:2].copy()
    return mid.copy() if pos is None or vel is None else np.asarray(pos[:2]) + np.asarray(vel[:2]) / omega
