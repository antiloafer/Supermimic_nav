"""Pure-physics single-track SE(2) footstep planning in the locked touchdown frame."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from . import ego_cpa_guard as ecg
from . import ego_sampler_np as es
from . import landability_np as lnp
from . import path_utils as pu
from . import types as ft
from .ego_esdf import DualESDF
from .ego_occ_flow import compute_future_occ_points_np, min_point_clearance_m
from .footstep_sampler_np import extract_landability_obs_core_np
from .types import FootstepPlan, FootstepTarget

_TIERS = (
    "sampler_qp", "astar_qp", "capture_stop", "ds_stop",
    # "closing_snap" is retained solely for HybridPlanDiagnostics enum compatibility (no override).
    "closing_snap", "cached_qp", "hold_step",
)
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
    esdf_horizon_steps: int = 4
    esdf_push_iters: int = 4
    esdf_push_step_max_m: float = 0.06
    foot_stop_tol_m: float = 0.06
    foot_stop_yaw_tol_rad: float = math.radians(6.0)
    cursor_search_ahead_m: float = 1.80
    obs_safety_margin_m: float = 0.05
    mid_replan_phi_max: float = 0.60
    mid_replan_period_s: float = 0.10
    mid_replan_max_per_step: int = 2
    mid_replan_hysteresis: float = 0.15
    enable_occ_flow: bool = False
    occ_flow_horizon_steps: int = 2
    occ_flow_r_max_sq: int = 25
    occ_flow_min_support: int = 2
    occ_flow_min_new_frac: float = 0.0
    occ_flow_body_only: bool = True
    occ_flow_hyst_m: float = 0.05
    enable_cpa_guard: bool = True
    dyn_speed_thresh_mps: float = 0.10
    dyn_horizon_steps: int = 2
    dyn_intrusion_hyst_m: float = 0.05
    dyn_intrusion_phi_max: float = 0.58
    dyn_intrusion_max_per_step: int = 2
    dyn_intrusion_soft_hard_gate: bool = True
    dyn_intrusion_phi_soft_max: float = 0.55
    dyn_intrusion_soft_max_per_step: int = 1
    dyn_intrusion_hard_phi_max: float = 0.62
    dyn_intrusion_hard_drop_m: float = 0.10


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


def _stats(s):
    a = np.asarray(s if s else [0.0])
    m, p95, p99 = np.percentile(a, [50, 95, 99])
    return {"count": len(s), "mean": float(a.mean()), "median": float(m), "p95": float(p95), "p99": float(p99), "max": float(a.max())}

def _pos3(p):
    p = np.asarray(p, dtype=np.float64)
    return p if p.shape == (3,) else np.array([*p[:2], 0.0])

def _midpoint(l, a, r, b): return (l[:2] + r[:2]) * 0.5, a + 0.5 * math.remainder(b - a, math.tau)
def _dcm(xi, pos, vel, mid, omega):
    if xi is not None: return np.asarray(xi, dtype=float)[:2].copy()
    return mid.copy() if pos is None or vel is None else np.asarray(pos[:2]) + np.asarray(vel[:2]) / omega


def _envelope_probes(stance: np.ndarray, swing: np.ndarray, step: FootstepTarget):
    x, y = float(step.pos[0]), float(step.pos[1])
    sx, sy = float(swing[0]), float(swing[1])
    stx, sty = float(stance[0]), float(stance[1])
    return (
        (x, y, ft.G1_FOOT_COLLISION_RADIUS, False),
        (0.5 * (x + stx), 0.5 * (y + sty), ft.G1_UPPER_BODY_RADIUS, True),
        (0.5 * (x + sx), 0.5 * (y + sy), 0.08, False),
        (0.75 * x + 0.25 * sx, 0.75 * y + 0.25 * sy, 0.08, False),
    )


class EgoPathFootstepPlanner:
    """Thin pure-physics single-track SE(2) footstep planner using 12-ch BEV + confirmed vel."""

    accepts_hybrid_state = True

    def __init__(self, teacher, *, landability=None, cfg=None, **cfg_overrides):
        fields = EgoPathPlannerCfg.__dataclass_fields__
        params = {k: getattr(cfg, k) for k in fields if hasattr(cfg, k)}
        params.update({k: v for k, v in cfg_overrides.items() if k in fields})
        self.cfg = EgoPathPlannerCfg(**params)
        self.teacher, self.landability = teacher, landability
        self.teacher_trace, self._perception_provider = [], None
        self._land_buf = np.empty((3, 71), np.float32)
        self.reset()

    @classmethod
    def from_npz(cls, teacher_npz: str | Path, *, landability_npz=None, cfg=None, **cfg_overrides):
        head = None
        if str(landability_npz).strip().lower() not in ("", "none"):
            head = lnp.NumpyLandabilityHead.load_npz(landability_npz)
        sampler = es.NumpyEgoFootstepSampler.load_npz(teacher_npz)
        return cls(sampler, landability=head, cfg=cfg, **cfg_overrides)

    path = property(lambda self: self._path)
    path_s_cursor = property(lambda self: self._path_s_cursor)
    last_diagnostics = property(lambda self: self._last_diagnostics)
    in_ds_stop = property(lambda self: self._in_ds_stop)

    @property
    def path_progress(self):
        if self._path is None:
            return 0.0
        length = self._path.total_length
        return (self.path_s_cursor - self._path.s_start) / length if length > 1e-6 else 1.0

    def stop(self): """Synchronous planner, no worker to stop."""
    close = stop
    def __enter__(self): return self
    def __exit__(self, *a): self.close()

    def reset_diagnostics(self):
        self._last_diagnostics, self._modes, self._feas, self._replans = None, [0, 0, 0], [], 0
        self._counts = dict.fromkeys(_TIERS, 0)
        self._times = {k: [] for k in ("total", "sampler", "landability", "sampler_plus_landability", "qp", "astar")}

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
        replan_keys = ("sampler_qp", "astar_qp", "capture_stop", "closing_snap")
        return {
            "total_calls": n, "replan_calls": self._replans,
            "sampler_calls": len(self._times["sampler"]),
            "tier_counts": self._counts.copy(), "mode_counts": self._modes.copy(),
            "tier_rates": {k: v / max(1, n) for k, v in self._counts.items()},
            "replan_tier_rates": {k: self._counts[k] / max(1, self._replans) for k in replan_keys},
            "mean_p_feasible": float(np.mean(self._feas)) if self._feas else None,
            "min_p_feasible": min(self._feas, default=None),
            "timing_ms": {k: _stats(v) for k, v in self._times.items()},
            "path_s": self.path_s_cursor, "path_progress": self.path_progress,
            "last": self.last_diagnostics.to_dict() if self.last_diagnostics else None,
        }

    def reset_runtime_state(self):
        self._path_s_cursor = self.path.s_start if self.path else 0.0
        self._last_feet = self._last_pose = self._plan = self._teacher_start = None
        self._step_id = self._committed_ref = self._commit_swing = self._esdf = None
        self._last_phi, self._commit_gap, self._mid_replan_count_step = 0.0, 10.0, 0
        self._commit_fut_gap, self._commit_cpa_gap, self._consecutive_cs = 10.0, 10.0, 0
        self._fut_pts, self._moving = (None, None), []
        self._stop_committed = self._in_ds_stop = self._path_dirty = self._manual = False
        self._last_mid_check_time = self._last_cpa_time = -math.inf
        self._hidden = np.zeros(es.EGO_HIDDEN_DIM, np.float32)
        self._grid = np.zeros((es.EGO_GRID_CHANNELS, 64, 64), np.float32)
        self._grid[2] = 1.0
        self.teacher_trace.clear()
        self.reset_diagnostics()

    def reset(self, *, keep_path=False):
        if not keep_path:
            self.clear_path()
        self.reset_runtime_state()

    def clear_path(self):
        self._terminal_pair = self._path = self._knots = None
        self._path_expire_t = self._teacher_start = None
        self._path_is_terminal, self._path_dirty, self._path_s_cursor = True, True, 0.0

    def _pos_ok(self, foot, p, yaw):
        tgt = self._terminal_pair[foot]
        return math.hypot(p[0] - tgt[0], p[1] - tgt[1]) <= self.cfg.foot_stop_tol_m and abs(math.remainder(yaw - self._terminal_pair[2], math.tau)) <= self.cfg.foot_stop_yaw_tol_rad

    def _aligned(self, cursor, locked=None):
        if self.path is None:
            return True
        if not self._path_is_terminal or self.path.s_end - cursor > es.EGO_PATH_LOOKAHEAD_M:
            return False
        feet = list(self._last_feet)
        if locked:
            feet[locked.foot] = locked.pos, locked.yaw
        return all(self._pos_ok(i, *foot) for i, foot in enumerate(feet))

    def _settled(self, velocity):
        (left, yaw), (right, _) = self._last_feet
        dx, dy = lnp.rotate_xy_np(*(right[:2] - left[:2]), yaw)
        compact = abs(dx) <= ft.G1_DS_MAX_STAGGER_X + 0.06 and 0.13 <= -dy <= 0.38
        landed = self._stop_committed and self._plan is not None and self._plan.steps[0].is_stop
        return landed or (compact and (velocity is None or math.hypot(*velocity[:2]) <= 0.36))

    def set_path(self, path, *, s_cursor=None, reset_state=True, terminal_stance_width=ft.G1_NOMINAL_STANCE_WIDTH, is_terminal=True):
        if not isinstance(path, pu.SE2Path):
            arr = np.asarray(path)
            path = pu.SE2Path.from_array(arr) if arr.ndim == 2 and arr.shape[1] >= 4 else pu.local_trajectory_to_se2_path_np(arr, np.zeros(2), 0.0)
        self._path, self._knots = path, pu.cache_se2_knots(path)
        self._path_is_terminal, self._terminal_pair = bool(is_terminal), pu.terminal_foot_pair_np(path, terminal_stance_width)
        self._path_expire_t = self._teacher_start = None
        if reset_state:
            self.reset_runtime_state()
        self._path_s_cursor = max(path.s_start, min(self.path_s_cursor if s_cursor is None else float(s_cursor), path.s_end))
        self._path_dirty = True
        locked = self._plan.steps[0] if self._plan and self._stop_committed else None
        if self._stop_committed and not (self._aligned(self.path_s_cursor) or self._aligned(self.path_s_cursor, locked)):
            self._stop_committed = self._in_ds_stop = False
        return path

    def set_local_trajectory(
        self, waypoints, *, t_obs, base_pos_odom=None, base_yaw_odom=None,
        estimator=None, t_now=None, is_terminal=False, stop_req=False, timeout_s=2.0,
    ):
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

    def set_local_subgoal(
        self, xy, *, yaw=None, t_obs, base_pos_odom=None, base_yaw_odom=None,
        estimator=None, t_now=None, stop_on_arrival=True, timeout_s=2.0,
    ):
        x, y = np.asarray(xy).ravel()[:2]
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Expected a finite local subgoal")
        dist = math.hypot(x, y)
        scale = 4.0 / max(4.0, dist)
        yaw = (math.atan2(y, x) if dist >= 0.45 else 0.0) if yaw is None else yaw
        return self.set_local_trajectory(
            [[0.0, 0.0, 0.0], [x * scale, y * scale, yaw]], t_obs=t_obs,
            base_pos_odom=base_pos_odom, base_yaw_odom=base_yaw_odom,
            estimator=estimator, t_now=t_now, is_terminal=stop_on_arrival, timeout_s=timeout_s,
        )

    def set_perception_provider(self, provider): self._perception_provider, self._manual = provider, False
    def set_teacher_perception(self, grid, esdf): self._grid, self._esdf, self._manual = np.asarray(grid, np.float32), esdf, True

    def _refresh_occ_flow(self):
        c = self.cfg
        self._fut_pts = compute_future_occ_points_np(
            self._grid, r_max_sq=c.occ_flow_r_max_sq, min_support=c.occ_flow_min_support,
            min_new_frac=c.occ_flow_min_new_frac, body_only=c.occ_flow_body_only,
        ) if c.enable_occ_flow else (None, None)

    def _pull(self):
        p = self._perception_provider
        if p is not None and not self._manual:
            if callable(p): self._grid, self._esdf = p()
            else:
                esdf_fn = getattr(p, "get_dual_esdf_m", None) or p.get_static_dual_esdf_m
                self._grid, self._esdf = p.get_local_grid(), DualESDF(*esdf_fn(), margin=self.cfg.obs_safety_margin_m)
        self._refresh_occ_flow()

    def set_obstacles(self, obstacles):
        self._moving = ecg.pack_moving_obstacles(obstacles, self.cfg.dyn_speed_thresh_mps) if self.cfg.enable_cpa_guard else []

    def set_local_obstacles(self, local_tubes, p_td, psi_td, t_now=0.0):
        world = ecg.local_tubes_to_world(local_tubes, p_td, psi_td, t_now) if self.cfg.enable_cpa_guard else list(local_tubes)
        self.set_obstacles(world)
        return world

    def _update_pose(self, pose, now):
        self._last_pose = pose
        if self._path_expire_t is not None and now > self._path_expire_t: self.set_path(pu.terminal_pose_path(*pose), reset_state=False)

    def _project(self, pose):
        return (0.0, 0.0, 0.0) if self.path is None else pu.project_se2_cursor_np(self._knots, *pose, self.path_s_cursor, self.cfg.cursor_search_ahead_m)

    def _reference(self, p, yaw, cursor):
        return pu.resample_ref_path_5d_np(self.path, p, yaw, s_cursor=cursor, is_terminal=self._path_is_terminal, knots=self._knots)

    def _jump(self, ref):
        a, b = self._committed_ref[:6], ref[:6]
        delta = np.linalg.norm(a[:, :2] - b[:, :2], axis=1)
        angle = np.arctan2(a[:, 2] * b[:, 3] - a[:, 3] * b[:, 2], (a[:, 2:4] * b[:, 2:4]).sum(1))
        return (self._committed_ref[-1, 4] != ref[-1, 4] or a[0, 4] != b[0, 4] or delta.mean() > 0.35 or np.abs(angle).mean() > math.radians(25))

    def _envelope(self, stance, swing, step, frame):
        esdf = self._esdf
        if esdf is None: return 10.0, 0.0, 0.0
        best = 10.0, 0.0, 0.0
        for qx, qy, r, trunk in _envelope_probes(stance, swing, step):
            d, gx, gy = esdf.sample_xy(qx, qy, frame.pos, frame.yaw, trunk)
            if (gap := d - r - esdf.margin) < best[0]: best = gap, gx, gy
        return best

    def _cpa_clr(self, frame, swing, steps, now, phi, *, locked=False):
        return 10.0 if not (self.cfg.enable_cpa_guard and self._moving) else ecg.cpa_plan_clearance_m(
            self._moving, frame.pos, swing, steps, now, phi,
            horizon_steps=self.cfg.dyn_horizon_steps, margin=self.cfg.obs_safety_margin_m, locked=locked,
        )

    def _future_clearance(self, frame, swing, steps, *, max_steps=None, locked=False):
        pts_u, pts_b = self._fut_pts
        if pts_u is None and pts_b is None: return 10.0
        n, m, stance, gap = (self.cfg.occ_flow_horizon_steps if max_steps is None else int(max_steps)), self.cfg.obs_safety_margin_m, frame.pos, 10.0
        for i, step in enumerate(steps[:n]):
            if i or not locked:
                for qx, qy, r, trunk in _envelope_probes(stance, swing, step):
                    gap = min(gap, min_point_clearance_m(pts_b if trunk else pts_u, *lnp.rotate_xy_np(qx - frame.pos[0], qy - frame.pos[1], frame.yaw), r, m))
            if step.is_stop: break
            swing, stance = stance, step.pos
        return gap

    def _clearance(self, frame, swing, steps, *, max_steps=None, locked=False):
        if self._esdf is None: return 10.0
        n, stance, gap = (self.cfg.esdf_horizon_steps if max_steps is None else int(max_steps)), frame.pos, 10.0
        for i, step in enumerate(steps[:n]):
            if i or not locked: gap = min(gap, self._envelope(stance, swing, step, frame)[0])
            if step.is_stop: break
            swing, stance = stance, step.pos
        return gap

    def _guard_env(self, stance, swing, step, frame, idx, dt):
        g, gx, gy = self._envelope(stance, swing, step, frame)
        if self.cfg.enable_cpa_guard and self._moving and idx < self.cfg.dyn_horizon_steps:
            dg, dgx, dgy = ecg.cpa_step_envelope(self._moving, stance, swing, step, step.t_start, dt, margin=self.cfg.obs_safety_margin_m)
            if dg < g: return dg, dgx, dgy
        return g, gx, gy

    def _guard(self, frame, swing, steps, phi, locked):
        """Project each free target back into its predecessor's reachable set after every push."""
        stance = frame
        for i, step in enumerate(steps[:2]):
            dt = step.t_end - step.t_start - step.ds_duration

            def project(x, y, i=i, step=step, swing=swing, stance=stance, dt=dt):
                if not i and 0.05 < phi <= self.cfg.phi_retarget_max:
                    dx, dy = x - swing[0], y - swing[1]
                    cap = min(ft.G1_RETARGET_PERT_CAP, self.cfg.v_swing_max * dt)
                    s = min(1.0, cap / max(1e-9, math.hypot(dx, dy)))
                    x, y = swing[0] + dx * s, swing[1] + dy * s
                u = np.array([*lnp.rotate_xy_np(x - stance.pos[0], y - stance.pos[1], stance.yaw), 0.0])
                pos, yaw = ft.clamp_u1_local_np(step.foot, u, step.yaw - stance.yaw)
                step.pos, step.yaw = ft.local_to_world_pose_np(pos, yaw, stance.pos, stance.yaw)

            if i or not locked:
                project(*step.pos[:2])
                gap, gx, gy = self._guard_env(stance.pos, swing, step, frame, i, dt)
                for _ in range(self.cfg.esdf_push_iters if gap < 0.0 else 0):
                    if gap >= 0.0: break
                    s = min(self.cfg.esdf_push_step_max_m, 0.01 - gap) / max(1e-9, math.hypot(gx, gy))
                    project(step.pos[0] + s * gx, step.pos[1] + s * gy)
                    gap, gx, gy = self._guard_env(stance.pos, swing, step, frame, i, dt)
                if gap < 0.0:
                    base, best = step.pos, (gap, step.pos, step.yaw)
                    for dx, dy in ((0.12, 0.0), (-0.12, 0.0), (0.06, 0.10), (0.06, -0.10)):
                        rx, ry = lnp.rotate_xy_np(dx, dy, -stance.yaw)
                        project(base[0] + rx, base[1] + ry)
                        if (g_try := self._guard_env(stance.pos, swing, step, frame, i, dt)[0]) > best[0]: best = g_try, step.pos, step.yaw
                    _, step.pos, step.yaw = best
            swing, stance = stance.pos, step

    def _observe(self, mode, stance, swing, yaw, xi, phi, duration, state, active=None, active_yaw=None):
        p, a, obs = stance.pos, stance.yaw, np.zeros(self.teacher.obs_dim, np.float32)
        obs[mode], obs[3:6] = 1.0, (math.sin(math.pi * phi), math.cos(math.pi * phi), duration * (1 - phi))
        delta = math.remainder(yaw - a, math.tau)
        obs[6:11] = (*lnp.rotate_xy_np(*(swing[:2] - p[:2]), a), swing[2] - p[2], math.cos(delta), math.sin(delta))
        if state["swing_vel_local"] is not None:
            obs[11:14] = state["swing_vel_local"]
        if mode == ft.MODE_DS_STOP:
            obs[14:19] = obs[6:11]
        elif active is None:
            obs[15], obs[17] = (1 - 2 * mode) * ft.G1_NOMINAL_STANCE_WIDTH, 1.0
        else:
            obs[14:17] = _pos3(active)
            ay = math.atan2(active[4], active[3]) if (active_yaw is None and len(active) >= 5) else active_yaw
            obs[17:19] = math.cos(ay or 0.0), math.sin(ay or 0.0)
        pos, vel = state["com_pos_xy"], state["com_vel_xy"]
        obs[19:21] = 0.5 * obs[6:8] if pos is None else lnp.rotate_xy_np(*(pos[:2] - p[:2]), a)
        obs[21], obs[30], obs[26:28] = ft.G1_COM_HEIGHT, -1.0, lnp.rotate_xy_np(*(xi - p[:2]), a)
        for key, i in (("pelvis_pos_local", 19), ("proj_grav_b", 28), ("ang_vel_b", 31)):
            if state[key] is not None:
                vals = state[key][:3]
                obs[i : i + len(vals)] = vals
        ang = 0.5 * delta if state["pelvis_yaw_local"] is None else state["pelvis_yaw_local"]
        obs[22:24] = math.cos(ang), math.sin(ang)
        if state["v_com_local"] is not None:
            obs[24:26] = state["v_com_local"][:2]
        elif vel is not None:
            obs[24:26] = lnp.rotate_xy_np(*vel[:2], a)
        else:
            obs[24:26] = self.cfg.omega_0 * (obs[26:28] - obs[19:21])
        if len(obs) == 40:
            obs[34:] = lnp.contact_or_zeros_np(state["xi_contact_hat"])
        return obs

    def _infer(self, obs, ref, delta, history, phi, duration, startup=False, locked=False):
        start = perf_counter()
        if startup:
            raw, h = self.teacher.forward_raw(
                np.stack((self._grid, es.shift_ego_grid(self._grid, delta))),
                np.stack((obs, obs)), np.stack((ref, es.shift_ref_path_np(ref, delta))),
                np.stack((np.zeros_like(delta), delta)), np.zeros((2, 28), np.float32),
                np.broadcast_to(self._hidden, (2, es.EGO_HIDDEN_DIM)),
            )
            left = bool(raw[0, -1] >= 0.0)
            raw, self._hidden = raw[int(left)], h[int(left)].copy()
        else:
            left = None
            raw, self._hidden = self.teacher.forward_raw(self._grid, obs, ref, delta, history, self._hidden)
        decoded = es.decode_ego_output(
            raw, obs, phi=phi, active_t1=duration, active_stop1=0.0, first_swing_is_left=left,
            quantize_duration=self.cfg.quantize_duration, stop_threshold=math.inf, enforce_u1_lock=locked,
        )
        return decoded, extract_landability_obs_core_np(obs[:34]), (perf_counter() - start) * 1e3, left

    def _eval_land(self, core, rows, left, q, dq, contact):
        n = rows.shape[0]
        if self.landability is None:
            return [1.0] * n, 0.0
        start, buf = perf_counter(), self._land_buf
        buf[:n, :29] = core if left is None else [lnp.anchor_landability_core_np(core, left, t) for t in rows[:, 0, 4]]
        buf[:n, 29:41], buf[:n, 41:53] = _STAND if q is None else q, 0.0 if dq is None else dq
        buf[:n, 53:59], buf[:n, 59:65] = lnp.contact_or_zeros_np(contact), rows[:, 0]
        buf[:n, 65:69], buf[:n, 69], buf[:n, 70] = rows[:, 1, :4], rows[:, 1, 5], 1.0
        buf[:n][rows[:, 0, 5] >= 0.5, 65:] = (0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        return self.landability.predict(buf[:n])[:, 0].tolist(), (perf_counter() - start) * 1e3

    @staticmethod
    def _steps_to_local_pair(frame: FootstepTarget, steps: list[FootstepTarget]) -> np.ndarray:
        rows, p_st, y_st = np.zeros((2, 6), dtype=np.float32), frame.pos, frame.yaw
        for k, s in enumerate(steps[:2]):
            u, v = lnp.rotate_xy_np(*(s.pos[:2] - p_st[:2]), y_st)
            ang = math.remainder(s.yaw - y_st, math.tau)
            rows[k] = (u, v, math.cos(ang), math.sin(ang), s.step_duration, float(s.is_stop))
            p_st, y_st = s.pos, s.yaw
        return rows

    def _score_candidate(self, pi_logit: float, p_land: float, gap: float, cont: float) -> float:
        c = self.cfg
        return float(pi_logit) + c.w_land * p_land + c.w_clr_pos * min(gap, 0.20) - c.w_clr_neg * max(-gap, 0.0) - c.w_cont * cont

    def choose_initial_swing_mode(
        self, p_left, psi_left, p_right, psi_right, *,
        xi_dcm=None, com_pos_xy=None, com_vel_xy=None, t_now=0.0, obstacles=None,
        pelvis_pos_local=None, pelvis_yaw_local=None, v_com_local=None,
        swing_vel_local=None, proj_grav_b=None, ang_vel_b=None, xi_contact_hat=None,
    ):
        _ = obstacles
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
        self._teacher_start = self._infer(obs, self._reference(left, psi_left, cursor), delta, None, 0.0, 0.0, True)
        return ft.MODE_LEFT_SWING if self._teacher_start[3] else ft.MODE_RIGHT_SWING

    def _chain(self, frame, rows, now, phi, locked, duration):
        steps, (x, y, z), yaw, foot = [], frame.pos.tolist(), frame.yaw, frame.foot
        for k, (dx, dy, c, s, t, stop) in enumerate(rows):
            foot = 1 - foot
            if k == 0 and locked is not None:
                (x, y, z), yaw, t, stop = locked.pos.tolist(), locked.yaw, locked.step_duration, locked.is_stop
            else:
                u, v = lnp.rotate_xy_np(dx, dy, -yaw)
                x, y, yaw = x + u, y + v, yaw + math.atan2(s, c)
                t = duration if (k == 0 and duration is not None) else t
            ds = self.cfg.ds_dwell_stop_s if stop else self.cfg.ds_dwell_default_s
            end = now + max(0.02, t * (1 - phi) if k == 0 else t) + ds
            steps.append(FootstepTarget(foot, np.array([x, y, z]), yaw, t, ds, stop, now, end))
            now = end
        return steps

    def _capture(self, frame, xi, phi, now, duration, locked):
        t = duration or 0.34
        dx, dy = lnp.rotate_xy_np(*(xi - frame.pos[:2]), frame.yaw)
        cap_xi_m = 0.45 if self._consecutive_cs < 2 else max(0.15, 0.45 * (0.75 ** (self._consecutive_cs - 1)))
        xi_norm = math.hypot(dx, dy)
        if xi_norm > cap_xi_m:
            dx, dy = dx * (cap_xi_m / xi_norm), dy * (cap_xi_m / xi_norm)
        f = math.exp(self.cfg.omega_0 * max(0.02, t * (1 - phi)))
        w = (1 - 2 * frame.foot) * ft.G1_NOMINAL_STANCE_WIDTH
        return self._chain(frame, [(f * dx, f * dy, 1.0, 0.0, t, False), (0.0, w, 1.0, 0.0, 0.36, False)], now, phi, locked, duration)

    def _gate(self, frame, steps, terminal, locked):
        one, two = steps[:2]
        hit = bool(terminal) and self._pos_ok(one.foot, one.pos, one.yaw)
        if not locked:
            one.is_stop = hit and self._pos_ok(frame.foot, frame.pos, frame.yaw)
        two.is_stop = one.is_stop or (hit and self._pos_ok(two.foot, two.pos, two.yaw))
        shift = 0.0
        for step in steps:
            step.t_start += shift
            dwell = self.cfg.ds_dwell_stop_s if step.is_stop else self.cfg.ds_dwell_default_s
            shift += dwell - step.ds_duration
            step.ds_duration = dwell
            step.t_end += shift

    def _hold(self, old, phi, step_id, start):
        frozen, g, rem = phi > self.cfg.phi_retarget_max, old.g_step.copy(), (1 - phi) * old.steps[0].step_duration
        g[8:11] = math.sin(math.pi * phi), math.cos(math.pi * phi), rem
        plan = FootstepPlan(
            old.mode, old.stance_foot, old.steps.copy(), phi, rem, old.xi_0, old.xi_traj,
            g, old.qp_feasible, old.used_capture_stop, frozen, old.anchor_source,
        )
        d = old.diagnostics
        diag = EgoPathPlanDiagnostics(
            "hold_step", d.selected_mode, d.p_feasible, d.mode_p_feasible, d.mode_obs_clear,
            d.mode_ranking, d.mode_min_clearance_m, path_s=d.path_s, path_progress=d.path_progress,
            path_lat_err=d.path_lat_err, path_yaw_err=d.path_yaw_err, u1_locked=frozen, qp_feasible=d.qp_feasible,
        )
        self._last_phi, self._step_id = phi, step_id
        return self._record(plan, diag, start)

    def _check_midstep_hold(self, old, mode, left, right, pose, phi, t_now, p_swing_est, force_replan):
        """Return ``(hold_now, reason, pulled_this_tick, mid_old_eff_gap)`` when continuing a step."""
        cfg, pulled, mid_old_gap, trigger = self.cfg, False, 10.0, None
        if not self._stop_committed and force_replan:
            return False, "force", False, mid_old_gap
        if self._path_dirty and not self._stop_committed:
            cursor, _, _ = self._project(pose)
            if old.steps[0].is_stop or self._jump(self._reference(old.stance_foot.pos, old.stance_foot.yaw, cursor)): trigger = "path_jump"
            self._path_dirty = False
        phi_lim = min(cfg.phi_retarget_max, cfg.mid_replan_phi_max)
        cpa_phi_lim = min(cfg.phi_retarget_max, max(cfg.dyn_intrusion_phi_soft_max, cfg.dyn_intrusion_hard_phi_max) if cfg.dyn_intrusion_soft_hard_gate else cfg.dyn_intrusion_phi_max)
        if not trigger and not self._stop_committed and phi <= max(phi_lim, cpa_phi_lim) and self._mid_replan_count_step < max(cfg.mid_replan_max_per_step, cfg.dyn_intrusion_max_per_step) and not old.steps[0].is_stop:
            sw = _pos3(p_swing_est) if p_swing_est is not None else (self._commit_swing if self._commit_swing is not None else (left if mode == ft.MODE_LEFT_SWING else right))
            hit_cpa, cpa_g = ecg.should_trigger_cpa_midstep(self._moving, old.stance_foot.pos, sw, old.steps, t_now, phi, self._last_cpa_time, self._mid_replan_count_step, self._commit_cpa_gap, cfg)
            if hit_cpa:
                self._last_cpa_time, mid_old_gap, trigger = t_now, cpa_g, "dyn_intrusion"
            if not trigger and phi <= phi_lim and self._mid_replan_count_step < cfg.mid_replan_max_per_step and (t_now - self._last_mid_check_time) >= cfg.mid_replan_period_s - 1e-9:
                self._pull()
                pulled, self._last_mid_check_time = True, t_now
                mid_old_gap = self._clearance(old.stance_foot, sw, old.steps, max_steps=2)
                esdf_intr = mid_old_gap < 0.0 and (self._commit_gap >= 0.0 or mid_old_gap < self._commit_gap - 0.05)
                mid_fut_gap = self._future_clearance(old.stance_foot, sw, old.steps, max_steps=cfg.occ_flow_horizon_steps)
                flow_intr = mid_fut_gap < 0.0 and (self._commit_fut_gap >= 0.0 or mid_fut_gap < self._commit_fut_gap - cfg.occ_flow_hyst_m)
                mid_old_gap = min(mid_old_gap, mid_fut_gap)
                trigger = "occ_intrusion" if esdf_intr else ("occ_flow_intrusion" if flow_intr else None)
        return (trigger is None), ("new_step" if trigger is None else trigger), pulled, mid_old_gap

    def plan_step(
        self, mode, p_left, psi_left, p_right, psi_right, *, phi=0.0, xi_dcm=None,
        com_pos_xy=None, com_vel_xy=None, t_now=0.0, p_swing_est=None, vis_obj_rel_stance=None,
        vis_obj_world=None, vis_valid=None, fk_step_delta=None, obstacles=None, step_id=None,
        force_astar=False, ds_canonical_u2=False, q_legs=None, dq_legs=None,
        pelvis_pos_local=None, pelvis_yaw_local=None, v_com_local=None, swing_vel_local=None,
        proj_grav_b=None, ang_vel_b=None, xi_contact_hat=None, active_u1_local=None,
        active_u1_yaw=None, active_stop_1=None, active_t1_dur=None, exit_ds=False,
        force_replan=False, teacher_step_delta=None,
    ):
        _ = vis_obj_rel_stance, vis_obj_world, vis_valid, fk_step_delta, force_astar, exit_ds, obstacles
        start, mode, phi = perf_counter(), ft.parse_mode(mode), min(1.0, max(0.0, float(phi)))
        old, left, right = self._plan, _pos3(p_left), _pos3(p_right)
        pose = _midpoint(left, psi_left, right, psi_right)
        self._last_feet = ((left, psi_left), (right, psi_right))
        self._update_pose(pose, t_now)
        same = (
            old is not None and old.mode == mode != ft.MODE_DS_STOP
            and phi > 0.0 and phi >= self._last_phi - 0.25 and step_id in (None, self._step_id)
        )
        reason, pulled, mid_old_gap = ("force" if force_replan else "new_step"), False, 10.0
        if same:
            hold_now, reason, pulled, mid_old_gap = self._check_midstep_hold(
                old, mode, left, right, pose, phi, t_now, p_swing_est, force_replan
            )
            if hold_now:
                return self._hold(old, phi, step_id, start)
        else:
            self._mid_replan_count_step = 0

        cursor, lat, err = self._project(pose)
        self._path_s_cursor = cursor
        xi = _dcm(xi_dcm, com_pos_xy, com_vel_xy, pose[0], self.cfg.omega_0)
        vel_chk = v_com_local if v_com_local is not None else com_vel_xy
        reached = (mode == ft.MODE_DS_STOP or phi <= 0.08) and self._aligned(cursor) and self._settled(vel_chk)
        diag = EgoPathPlanDiagnostics(
            "ds_stop", None, None, (0.0,) * 3, (True,) * 3,
            path_s=cursor, path_progress=self.path_progress, path_lat_err=lat, path_yaw_err=err,
        )
        if mode == ft.MODE_DS_STOP and self.path is not None and not reached:
            mode = self.choose_initial_swing_mode(
                left, psi_left, right, psi_right, xi_dcm=xi, t_now=t_now,
                com_pos_xy=com_pos_xy, com_vel_xy=com_vel_xy, pelvis_pos_local=pelvis_pos_local,
                pelvis_yaw_local=pelvis_yaw_local, v_com_local=v_com_local,
                swing_vel_local=swing_vel_local, proj_grav_b=proj_grav_b,
                ang_vel_b=ang_vel_b, xi_contact_hat=xi_contact_hat,
            )
            phi, pulled = 0.0, True
        if mode == ft.MODE_DS_STOP or reached:
            self._stop_committed, self._plan, self._teacher_start = True, None, None
            self._in_ds_stop, diag.u1_locked, self._consecutive_cs = True, True, 0
            l_t = FootstepTarget(ft.FOOT_LEFT, left, psi_left, 0.0, self.cfg.ds_dwell_stop_s, True)
            r_t = FootstepTarget(ft.FOOT_RIGHT, right, psi_right, 0.0, self.cfg.ds_dwell_stop_s, True)
            plan = FootstepPlan(
                ft.MODE_DS_STOP, l_t, [r_t, l_t.copy()], 1.0, 0.0, xi, xi[None], mid_swing_frozen=True,
            )
            plan.g_step = plan.to_g_step(ds_canonical_u2=ds_canonical_u2)
            return self._record(plan, diag, start)

        self._in_ds_stop = self._path_dirty = False
        ps, a, sw, b = (right, psi_right, left, psi_left) if mode == ft.MODE_LEFT_SWING else (left, psi_left, right, psi_right)
        frame, swing = FootstepTarget(1 - mode, ps, a, 0.0, self.cfg.ds_dwell_default_s), (sw if p_swing_est is None else _pos3(p_swing_est))
        ref, startup, self._teacher_start = self._reference(ps, a, cursor), self._teacher_start, None
        if not pulled:
            self._pull()
        duration, locked = (old.steps[0].step_duration if same else None), None
        if phi > self.cfg.phi_retarget_max:
            if same:
                locked = old.steps[0]
            elif active_u1_local is not None:
                ang = active_u1_yaw if active_u1_yaw is not None else (
                    math.atan2(active_u1_local[4], active_u1_local[3]) if len(active_u1_local) >= 5 else 0.0
                )
                pos, yaw = ft.local_to_world_pose_np(_pos3(active_u1_local), ang, ps, a)
                locked = FootstepTarget(mode, pos, yaw, min(0.55, max(0.30, active_t1_dur or 0.42)), is_stop=bool(active_stop_1))
        diag.replanned, diag.u1_locked = True, locked is not None
        intruded = reason in ("occ_intrusion", "occ_flow_intrusion", "dyn_intrusion")
        prev = old.steps[1:] if old and old.mode != mode else (old.steps if old else [])
        h_saved = self._hidden.copy() if intruded else None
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
        probs_list, diag.landability_ms = self._eval_land(core, rows, first_left, q_legs, dq_legs, xi_contact_hat)
        probs = tuple(probs_list)
        gaps_static = tuple(self._clearance(frame, swing, p, locked=locked is not None) for p in plans)
        gaps_fut = tuple(self._future_clearance(frame, swing, p, locked=locked is not None) for p in plans)
        gaps_cpa = tuple(self._cpa_clr(frame, swing, p, t_now, phi, locked=locked is not None) for p in plans)
        gaps = tuple(min(gs, gf, gc) for gs, gf, gc in zip(gaps_static, gaps_fut, gaps_cpa, strict=True))

        def eval_cand(idx, steps_c, gap_c, p_land_c, check_cont=True):
            cont = (
                0.0 if not (check_cont and prev and reason != "path_jump") else sum(
                    0.85**k * (math.dist(x.xy, y.xy) + 0.25 * abs(math.remainder(x.yaw - y.yaw, math.tau)))
                    for k, (x, y) in enumerate(zip(steps_c, prev[:4], strict=False))
                ) / min(4, len(prev))
            )
            return self._score_candidate(dec.pi_logits[idx], p_land_c, gap_c, cont)

        scores = [eval_cand(i, plans[i], gaps[i], probs[i]) for i in range(3)]
        diag.mode_ranking = tuple(sorted(range(3), key=scores.__getitem__, reverse=True))
        m = diag.mode_ranking[0]
        if intruded and reason != "dyn_intrusion" and old is not None and locked is None:
            old_m = 0 if old.diagnostics.selected_mode is None else int(old.diagnostics.selected_mode)
            old_p = self._eval_land(core, self._steps_to_local_pair(frame, old.steps)[None], None, q_legs, dq_legs, xi_contact_hat)[0][0]
            old_gap_eff = min(self._clearance(frame, swing, old.steps), self._future_clearance(frame, swing, old.steps), self._cpa_clr(frame, swing, old.steps, t_now, phi))
            score_old = eval_cand(old_m, old.steps, old_gap_eff, old_p, check_cont=False)
            if scores[m] <= score_old + self.cfg.mid_replan_hysteresis and gaps[m] <= mid_old_gap + 0.02:
                if h_saved is not None:
                    self._hidden = h_saved
                return self._hold(old, phi, step_id, start)

        diag.selected_mode, diag.p_feasible, diag.mode_p_feasible = m, probs[m], probs
        diag.mode_min_clearance_m, diag.mode_obs_clear = gaps, tuple(g >= 0 for g in gaps)
        if max(probs) < float(np.float32(min(0.35, self.cfg.p_feasible_floor))):
            diag.fallback_tier, diag.qp_feasible = "capture_stop", False
            steps = self._capture(frame, xi, phi, t_now, duration, locked)
            self._consecutive_cs += 1
        else:
            diag.fallback_tier, steps, self._consecutive_cs = "sampler_qp", plans[m], 0
        if not diag.qp_feasible or (gaps[m] if self.cfg.enable_cpa_guard else gaps_static[m]) < 0 or 0.05 < phi <= self.cfg.phi_retarget_max:
            self._guard(frame, swing, steps, phi, locked is not None)
            self._gate(frame, steps, diag.qp_feasible and terminal, locked)
        if not diag.qp_feasible and self._consecutive_cs >= 3 and len(steps) >= 2:
            steps[1].is_stop, steps[1].ds_duration, steps[1].t_end = True, self.cfg.ds_dwell_stop_s, steps[1].t_start + steps[1].step_duration + self.cfg.ds_dwell_stop_s

        self._stop_committed = steps[0].is_stop
        self._mid_replan_count_step += int(intruded)
        self._last_mid_check_time, self._last_cpa_time, self._commit_swing = t_now, t_now, swing.copy()
        self._commit_gap = self._clearance(frame, swing, steps, max_steps=2, locked=locked is not None)
        self._commit_fut_gap = self._future_clearance(frame, swing, steps, max_steps=self.cfg.occ_flow_horizon_steps, locked=locked is not None)
        self._commit_cpa_gap = self._cpa_clr(frame, swing, steps, t_now, phi, locked=locked is not None)

        plan = FootstepPlan(
            mode, frame, steps, phi, (1 - phi) * steps[0].step_duration, xi, np.stack((xi, xi)),
            qp_feasible=diag.qp_feasible, used_capture_stop=not diag.qp_feasible,
            mid_swing_frozen=diag.u1_locked, anchor_source="se2_path" if self.path else "direct",
        )
        plan.g_step = plan.to_g_step()
        self._plan, self._committed_ref, self._last_phi, self._step_id = plan, ref, phi, step_id
        self.teacher_trace.append({
            "step_id": step_id, "phi": phi, "time_s": float(t_now), "mode": mode, "trigger": reason,
            "tier": diag.fallback_tier, "selected_mode": diag.selected_mode,
            "mode_ranking": list(diag.mode_ranking), "mode_clear": list(diag.mode_obs_clear),
            "committed": [{
                "foot": u.foot, "position": u.pos.tolist(), "yaw": u.yaw,
                "duration": u.step_duration, "stop": u.is_stop,
            } for u in steps],
        })
        return self._record(plan, diag, start)
