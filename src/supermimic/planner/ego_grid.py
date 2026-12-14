"""Pure-NumPy Ego-Centric 2.5D BEV Grid, Exact 2-Pass Parabolic Dual ESDF, & Bounded Clustering.

Strictly zero ``torch``, ``mjlab``, ``mujoco``, or ``scipy`` dependencies for onboard Unitree G1
PC2 (Orin NX) execution (``docs/EGO_VISION_FOOTSTEP_PLANNER_V2_DESIGN.md`` §3.1, §3.3, §3.4, §4.3.2).

Key contracts:
  * ``local_grid`` shape ``(4, 64, 64)`` float32 at ``resolution = 0.07 m/cell`` covering
    ``x in [-1.00, +3.48] m`` (``+X`` forward) and ``y in [-2.24, +2.24] m`` (``+Y`` left)
    pinned to touchdown stance frame ``F_stance_td`` intra-step and warped **once** per
    footstep upon ``StanceEstimate.stance_switched``.
  * Channels: ``[occ_low, occ_body, esdf_norm, vis_conf]`` with internal non-negative
    evidence ``L_low, L_body in [0.0, 4.0]`` and ``occ = tanh(L / 2)`` (``occ > 0.50 <=> L > ln(3)``).
  * Lightweight near-field ground-plane tilt compensation + distance-adaptive clearance
    ``z_ground_clear(r) = 0.045 + 0.015 * r``, ``0.22 m`` low/body height split, height-band-gated
    3D ray-clearing, and ``vis_conf < 0.15`` stale-cell eviction.
  * Pure-NumPy exact 2-pass 1D parabolic Euclidean Distance Transform exposing dual metric
    ESDFs ``(esdf_low_union_m, esdf_body_m)``.
  * Bounded-radius 8-connected BEV clustering with recursive PCA bisection (``r_split_max <= 0.20 m``),
    single-sided wall inward offset, ``height in {0.18, 1.70} m`` aligned with
    ``G1_LOW_OBS_HEIGHT_MAX = 0.20 m``, and fixed ``10 Hz`` 1-to-1 centroid velocity tracking
    (strictly disabled on split wall/box segments).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from supermimic.planner.types import (
    G1_LOW_OBS_HEIGHT_MAX,
    DynamicObstacleTube,
    wrap_to_pi_np,
)

# ---------------------------------------------------------------------------
# Locked Ego-Intent & BEV Grid Constants (§3.1, §3.3)
# ---------------------------------------------------------------------------

EGO_INTENT_DIM: int = 10
EGO_INTENT_MODE_VEL_HEADING: int = 0
EGO_INTENT_MODE_LOCAL_GOAL: int = 1

EGO_GRID_CHANNELS: int = 4
EGO_GRID_NX: int = 64
EGO_GRID_NY: int = 64
EGO_GRID_RES_M: float = 0.07
EGO_GRID_X_MIN: float = -1.00
EGO_GRID_X_MAX: float = EGO_GRID_X_MIN + EGO_GRID_NX * EGO_GRID_RES_M  # +3.48 m
EGO_GRID_Y_MIN: float = -2.24
EGO_GRID_Y_MAX: float = EGO_GRID_Y_MIN + EGO_GRID_NY * EGO_GRID_RES_M  # +2.24 m

_LOG_ODDS_OCC_THRESH: float = float(math.log(3.0))  # tanh(L/2) > 0.5 <=> L > ln(3) ~ 1.0986123


# ---------------------------------------------------------------------------
# 10-D Ego-Centric Intent Helpers (§3.1)
# ---------------------------------------------------------------------------


def make_ego_intent_np(
    *,
    mode: int | str = EGO_INTENT_MODE_VEL_HEADING,
    vx_des: float | None = None,
    vy_des: float | None = None,
    wz_des: float | None = None,
    v_x: float | None = None,
    v_y: float | None = None,
    w_z: float | None = None,
    local_goal_xy: Sequence[float] | np.ndarray | None = None,
    local_goal_yaw: float = 0.0,
    stop_req: float | bool = False,
) -> np.ndarray:
    """Construct canonical ``10-D float32`` ``ego_intent`` in ``F_stance`` (§3.1)."""
    if isinstance(mode, str):
        key = mode.strip().lower().replace("-", "_")
        if key in ("vel", "vel_heading", "velocity"):
            m_idx = EGO_INTENT_MODE_VEL_HEADING
        elif key in ("goal", "local_goal", "target"):
            m_idx = EGO_INTENT_MODE_LOCAL_GOAL
        else:
            raise ValueError(f"Unknown ego_intent mode {mode!r}; expected 'vel_heading' or 'local_goal'.")
    else:
        m_idx = int(mode)
        if m_idx not in (EGO_INTENT_MODE_VEL_HEADING, EGO_INTENT_MODE_LOCAL_GOAL):
            raise ValueError(f"Invalid ego_intent mode {mode!r}; expected 0 or 1.")

    vx_in = 0.0 if vx_des is None and v_x is None else (float(v_x) if vx_des is None else float(vx_des))
    vy_in = 0.0 if vy_des is None and v_y is None else (float(v_y) if vy_des is None else float(vy_des))
    wz_in = 0.0 if wz_des is None and w_z is None else (float(w_z) if wz_des is None else float(wz_des))
    vx = float(np.clip(vx_in, -0.30, 0.80))
    vy = float(np.clip(vy_in, -0.30, 0.30))
    wz = float(np.clip(wz_in, -0.80, 0.80))
    stop_val = 1.0 if (bool(stop_req) if isinstance(stop_req, bool) else float(stop_req) >= 0.5) else 0.0

    out = np.zeros(EGO_INTENT_DIM, dtype=np.float32)
    out[m_idx] = np.float32(1.0)
    out[2] = np.float32(vx)
    out[3] = np.float32(vy)
    out[4] = np.float32(wz)

    if m_idx == EGO_INTENT_MODE_LOCAL_GOAL:
        if local_goal_xy is None:
            gx, gy = 0.0, 0.0
        else:
            g_arr = np.asarray(local_goal_xy, dtype=np.float64).reshape(-1)
            gx, gy = float(g_arr[0]), float(g_arr[1])
        dist = math.hypot(gx, gy)
        if dist > 4.0 and dist > 1e-9:
            scale = 4.0 / dist
            gx *= scale
            gy *= scale
        g_psi = float(wrap_to_pi_np(float(local_goal_yaw)))
        out[5] = np.float32(gx)
        out[6] = np.float32(gy)
        out[7] = np.float32(math.cos(g_psi))
        out[8] = np.float32(math.sin(g_psi))
    else:
        v_xy = math.hypot(vx, vy)
        if local_goal_xy is not None:
            g_arr = np.asarray(local_goal_xy, dtype=np.float64).reshape(-1)
            gx, gy = float(g_arr[0]), float(g_arr[1])
            dist = math.hypot(gx, gy)
            if dist > 4.0 and dist > 1e-9:
                gx *= 4.0 / dist
                gy *= 4.0 / dist
            g_psi = float(wrap_to_pi_np(float(local_goal_yaw)))
            out[5] = np.float32(gx)
            out[6] = np.float32(gy)
            out[7] = np.float32(math.cos(g_psi))
            out[8] = np.float32(math.sin(g_psi))
        elif v_xy >= 0.05:
            th_v = math.atan2(vy, vx)
            dpsi_g = float(
                wrap_to_pi_np(th_v + float(np.clip(wz * 1.0, -math.pi / 3.0, math.pi / 3.0)))
            )
            out[5] = np.float32(2.5 * math.cos(th_v))
            out[6] = np.float32(2.5 * math.sin(th_v))
            out[7] = np.float32(math.cos(dpsi_g))
            out[8] = np.float32(math.sin(dpsi_g))
        elif abs(wz) >= 0.05:
            dpsi_g = float(np.clip(wz * 1.5, -0.5 * math.pi, 0.5 * math.pi))
            out[5] = np.float32(0.0)
            out[6] = np.float32(0.0)
            out[7] = np.float32(math.cos(dpsi_g))
            out[8] = np.float32(math.sin(dpsi_g))
        else:
            out[5] = np.float32(0.0)
            out[6] = np.float32(0.0)
            out[7] = np.float32(1.0)
            out[8] = np.float32(0.0)

    out[9] = np.float32(stop_val)
    return out


def sanitize_ego_intent_np(ego_intent: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate and canonicalize a ``(10,)`` ``ego_intent`` vector into finite ``float32``."""
    arr = np.asarray(ego_intent, dtype=np.float64).reshape(-1)
    if arr.size != EGO_INTENT_DIM:
        raise ValueError(f"Expected ego_intent of length {EGO_INTENT_DIM}, got shape {arr.shape}.")
    clean = np.where(np.isfinite(arr), arr, 0.0)
    is_goal = float(clean[1]) > float(clean[0])
    out = np.zeros(EGO_INTENT_DIM, dtype=np.float32)
    out[1 if is_goal else 0] = np.float32(1.0)
    out[2] = np.float32(np.clip(clean[2], -0.30, 0.80))
    out[3] = np.float32(np.clip(clean[3], -0.30, 0.30))
    out[4] = np.float32(np.clip(clean[4], -0.80, 0.80))

    gx, gy = float(clean[5]), float(clean[6])
    dist = math.hypot(gx, gy)
    if dist > 4.0 and dist > 1e-9:
        gx *= 4.0 / dist
        gy *= 4.0 / dist
    out[5] = np.float32(gx)
    out[6] = np.float32(gy)

    cg, sg = float(clean[7]), float(clean[8])
    cn = math.hypot(cg, sg)
    if cn > 1e-6:
        out[7] = np.float32(cg / cn)
        out[8] = np.float32(sg / cn)
    else:
        out[7] = np.float32(1.0)
        out[8] = np.float32(0.0)

    out[9] = np.float32(1.0 if float(clean[9]) >= 0.5 else 0.0)
    return out


# ---------------------------------------------------------------------------
# Pure-NumPy Exact 2-Pass 1D Parabolic EDT & Signed ESDF (Zero SciPy)
# ---------------------------------------------------------------------------

_EDT_D2_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _get_edt_tables(n: int) -> tuple[np.ndarray, np.ndarray]:
    cached = _EDT_D2_CACHE.get(n)
    if cached is not None:
        return cached
    idx = np.arange(n, dtype=np.int32)
    d2 = ((idx[:, None] - idx[None, :]) ** 2).astype(np.float32)
    _EDT_D2_CACHE[n] = (idx, d2)
    return idx, d2


def _pass1_1d_binary_sq(target_mask: np.ndarray, idx_x: np.ndarray) -> np.ndarray:
    """Exact 1D squared Euclidean distance along axis 0 to nearest ``True`` in ``target_mask``."""
    nx = int(idx_x.shape[0])
    neg_inf = np.int32(-2 * nx - 8)
    pos_inf = np.int32(3 * nx + 8)
    pos = np.where(target_mask, idx_x[:, None], neg_inf)
    left = np.maximum.accumulate(pos, axis=0)
    pos_r = np.where(target_mask[::-1, :], idx_x[::-1, None], pos_inf)
    right = np.minimum.accumulate(pos_r, axis=0)[::-1, :]
    d = np.minimum(idx_x[:, None] - left, right - idx_x[:, None]).astype(np.float32)
    return d * d


def _pass2_parabolic_min(g_pass1: np.ndarray, d2_y: np.ndarray, act_cols: np.ndarray) -> np.ndarray:
    """Exact 2nd-pass 1D parabolic lower-envelope minimization ``min_{y'} (g[x, y'] + (y - y')^2)``."""
    k_cols = int(act_cols.size)
    if k_cols <= 64:
        return (g_pass1[:, None, :] + d2_y[None, :, act_cols]).min(axis=2)
    chunk = 64
    d2 = (g_pass1[:, None, :chunk] + d2_y[None, :, act_cols[:chunk]]).min(axis=2)
    for s in range(chunk, k_cols, chunk):
        sub = (g_pass1[:, None, s : s + chunk] + d2_y[None, :, act_cols[s : s + chunk]]).min(axis=2)
        np.minimum(d2, sub, out=d2)
    return d2


def edt_2d_np(free_mask: np.ndarray, sampling: float = 1.0) -> np.ndarray:
    """Exact pure-NumPy 2-pass 1D parabolic Euclidean Distance Transform (Felzenszwalb-Huttenlocher).

    Computes exact Euclidean distance from every ``True`` cell in ``free_mask`` to the nearest
    ``False`` (zero/target) cell, matching ``scipy.ndimage.distance_transform_edt`` to ``< 1e-6``.
    """
    free = np.asarray(free_mask, dtype=bool)
    if free.ndim != 2:
        raise ValueError(f"Expected 2D boolean mask, got shape {free.shape}.")
    nx, ny = free.shape
    target = ~free
    if not bool(np.any(target)):
        return np.full((nx, ny), np.inf, dtype=np.float32)
    if bool(np.all(target)):
        return np.zeros((nx, ny), dtype=np.float32)

    idx_x, _ = _get_edt_tables(nx)
    _, d2_y = _get_edt_tables(ny)

    # Exact 4-boundary theorem: any target cell whose in-bounds 4-neighbors are all target
    # can never be the unique closest target cell to any free cell.
    up_t = np.ones_like(target)
    up_t[1:, :] = target[:-1, :]
    dn_t = np.ones_like(target)
    dn_t[:-1, :] = target[1:, :]
    lf_t = np.ones_like(target)
    lf_t[:, 1:] = target[:, :-1]
    rt_t = np.ones_like(target)
    rt_t[:, :-1] = target[:, 1:]
    bnd_target = target & ~(up_t & dn_t & lf_t & rt_t)

    act_cols = np.flatnonzero(np.any(bnd_target, axis=0))
    g_pass1 = _pass1_1d_binary_sq(bnd_target[:, act_cols], idx_x)  # (nx, K_cols)
    d2 = _pass2_parabolic_min(g_pass1, d2_y, act_cols)

    out = np.sqrt(d2, dtype=np.float32)
    if sampling != 1.0:
        out *= np.float32(sampling)
    out[target] = np.float32(0.0)
    return out


def compute_esdf_2d_np(
    occ_mask: np.ndarray,
    vis_conf: np.ndarray | None = None,
    *,
    resolution: float = EGO_GRID_RES_M,
    res_m: float | None = None,
    empty_val: float = 1.0,
    full_val: float = -0.5,
) -> np.ndarray:
    """Compute exact 2D metric Euclidean Signed Distance Field ``esdf_m`` in meters (§3.3).

    * Free cells (``occ_mask == False`` or unobserved ``vis_conf == 0``): ``+distance_to_nearest_occupied > 0`` [m].
    * Occupied cells (``occ_mask == True`` and ``vis_conf > 0``): ``-distance_to_nearest_free < 0`` [m].
    * Degenerate rules: all-empty -> ``+empty_val`` (``+1.0 m``); all-occupied -> ``full_val`` (``-0.5 m``).
    """
    occ = np.asarray(occ_mask, dtype=bool)
    if vis_conf is not None:
        occ = occ & (np.asarray(vis_conf, dtype=np.float32) > np.float32(0.0))
    res_use = float(resolution) if res_m is None else float(res_m)
    nx, ny = occ.shape
    if not bool(np.any(occ)):
        return np.full((nx, ny), float(empty_val), dtype=np.float32)
    if bool(np.all(occ)):
        return np.full((nx, ny), float(full_val), dtype=np.float32)

    idx_x, _ = _get_edt_tables(nx)
    _, d2_y = _get_edt_tables(ny)
    res_f = np.float32(res_use)

    up_o = np.ones_like(occ)
    up_o[1:, :] = occ[:-1, :]
    dn_o = np.ones_like(occ)
    dn_o[:-1, :] = occ[1:, :]
    lf_o = np.ones_like(occ)
    lf_o[:, 1:] = occ[:, :-1]
    rt_o = np.ones_like(occ)
    rt_o[:, :-1] = occ[:, 1:]
    deep_occ = occ & up_o & dn_o & lf_o & rt_o
    bnd_occ = occ & (~deep_occ)

    act_cols = np.flatnonzero(np.any(bnd_occ, axis=0))
    g_ext = _pass1_1d_binary_sq(bnd_occ[:, act_cols], idx_x)
    d2_ext = _pass2_parabolic_min(g_ext, d2_y, act_cols)

    esdf = np.sqrt(d2_ext, dtype=np.float32) * res_f
    # Any occupied cell adjacent to >= 1 free 4-neighbor has exact interior distance = 1 cell.
    # Note: an occupied cell touching ONLY the outer grid boundary while its in-bounds 4-neighbors
    # are occupied is still in deep_occ (up_o/dn_o/lf_o/rt_o default True at outer border), so
    # bnd_occ strictly contains ONLY occupied cells with an actual in-bounds free 4-neighbor!
    esdf[bnd_occ] = -res_f
    if bool(np.any(deep_occ)):
        dx, dy = np.nonzero(deep_occ)
        free_mask = ~occ
        free_cols = np.flatnonzero(np.any(free_mask, axis=0))
        g_int = _pass1_1d_binary_sq(free_mask[:, free_cols], idx_x)
        d2_deep = (g_int[dx, :] + d2_y[dy, :][:, free_cols]).min(axis=1)
        esdf[dx, dy] = -np.sqrt(d2_deep, dtype=np.float32) * res_f
    return esdf


# ---------------------------------------------------------------------------
# Local 2.5D Ego BEV Grid Configuration & Builder (§3.3, §3.4, §4.3.2)
# ---------------------------------------------------------------------------


@dataclass
class LocalEgoGridCfg:
    """Configuration for :class:`LocalEgoGridBuilder`."""

    nx: int = EGO_GRID_NX
    ny: int = EGO_GRID_NY
    resolution: float = EGO_GRID_RES_M
    x_min: float = EGO_GRID_X_MIN
    y_min: float = EGO_GRID_Y_MIN

    # Height bands & distance-dependent ground clearance (§3.3)
    z_ground_clear_base: float = 0.045
    z_ground_clear_slope: float = 0.015
    z_low_max: float = 0.22
    z_body_max: float = 1.55
    ground_fit_max_range_m: float = 2.50
    ground_fit_min_points: int = 15

    # Non-negative occupancy evidence L in [0.0, 4.0], occ = tanh(L / 2) (§3.3, §3.4)
    l_min: float = 0.0
    l_max: float = 4.0
    l_free: float = 0.45
    d435_near_range_m: float = 1.20
    l_hit_d435_near_multi: float = 1.50
    l_hit_d435_single: float = 0.75
    l_hit_mid360: float = 1.20

    # Short-horizon blind-spot memory decay & explicit stale eviction (§3.4.3)
    tau_mem: float = 1.50
    stale_vis_thresh: float = 0.15

    # Bounded-radius BEV clustering & height assignment (§4.3.2)
    occ_binary_thresh: float = 0.50
    r_compact_max_m: float = 0.32
    aspect_wall_min: float = 1.80
    r_split_max_m: float = 0.20
    r_cluster_min_m: float = 0.08
    low_obs_cluster_height: float = 0.18   # strictly < G1_LOW_OBS_HEIGHT_MAX = 0.20 m
    body_obs_cluster_height: float = 1.70  # > G1_LOW_OBS_HEIGHT_MAX = 0.20 m

    # Fixed 10 Hz 1-to-1 centroid velocity tracker (§4.3.2(3))
    vel_track_period_s: float = 0.10
    vel_gate_dist_m: float = 0.25
    vel_gate_dr_m: float = 0.08
    vel_ema_alpha: float = 0.35
    vel_min_dynamic_mps: float = 0.08
    vel_max_dynamic_mps: float = 1.20
    vel_min_match_streak: int = 2
    sigma_v_static: float = 0.02
    sigma_v_dynamic: float = 0.06
    track_stale_timeout_s: float = 0.35

    def __post_init__(self) -> None:
        assert self.low_obs_cluster_height < G1_LOW_OBS_HEIGHT_MAX
        assert self.body_obs_cluster_height > G1_LOW_OBS_HEIGHT_MAX

    @property
    def x_max(self) -> float:
        return float(self.x_min + self.nx * self.resolution)

    @property
    def y_max(self) -> float:
        return float(self.y_min + self.ny * self.resolution)


@dataclass
class _CentroidTrack:
    track_id: int
    pos_xy: np.ndarray
    vel_xy: np.ndarray
    radius: float
    height: float
    last_t: float
    match_streak: int = 0


@dataclass
class ClusterSegment:
    """Intermediate bounded BEV obstacle cluster in ``F_stance_td``."""

    pos_xy: np.ndarray
    radius: float
    height: float
    is_split_segment: bool
    num_cells: int
    cells: np.ndarray | None = None

    @property
    def center_xy(self) -> np.ndarray:
        return self.pos_xy

    @property
    def is_body(self) -> bool:
        return bool(self.height > G1_LOW_OBS_HEIGHT_MAX)


class LocalEgoGridBuilder:
    """Pure-NumPy local 2.5D BEV grid builder, dual ESDF maintainer, and bounded cluster tracker."""

    def __init__(self, cfg: LocalEgoGridCfg | None = None) -> None:
        self.cfg: LocalEgoGridCfg = LocalEgoGridCfg() if cfg is None else cfg
        nx, ny = int(self.cfg.nx), int(self.cfg.ny)
        res = float(self.cfg.resolution)

        ix = np.arange(nx, dtype=np.float32)
        iy = np.arange(ny, dtype=np.float32)
        self._cell_x_1d: np.ndarray = np.float32(self.cfg.x_min) + (ix + np.float32(0.5)) * np.float32(res)
        self._cell_y_1d: np.ndarray = np.float32(self.cfg.y_min) + (iy + np.float32(0.5)) * np.float32(res)
        gx, gy = np.meshgrid(self._cell_x_1d, self._cell_y_1d, indexing="ij")
        self._cell_cx: np.ndarray = gx
        self._cell_cy: np.ndarray = gy
        self._cell_r: np.ndarray = np.hypot(gx, gy).astype(np.float32)
        self._cell_z_clr_flat: np.ndarray = (
            np.float32(self.cfg.z_ground_clear_base) + np.float32(self.cfg.z_ground_clear_slope) * self._cell_r
        ).reshape(-1)
        self._near_d435_mask: np.ndarray = self._cell_r <= np.float32(self.cfg.d435_near_range_m)

        # Ray-clearing distance samples ds = 0.065 m (< 0.07 m cell size) out to 3.77 m
        self._ray_steps_m: np.ndarray = (np.arange(1, 59, dtype=np.float32) * np.float32(0.065))[None, :]

        self._l_low: np.ndarray = np.zeros((nx, ny), dtype=np.float32)
        self._l_body: np.ndarray = np.zeros((nx, ny), dtype=np.float32)
        self._vis_conf: np.ndarray = np.zeros((nx, ny), dtype=np.float32)
        self._occ_low: np.ndarray = np.zeros((nx, ny), dtype=np.float32)
        self._occ_body: np.ndarray = np.zeros((nx, ny), dtype=np.float32)
        self._esdf_low_union_m: np.ndarray = np.ones((nx, ny), dtype=np.float32)
        self._esdf_body_m: np.ndarray = np.ones((nx, ny), dtype=np.float32)
        self._local_grid: np.ndarray = np.zeros((EGO_GRID_CHANNELS, nx, ny), dtype=np.float32)
        self._local_grid[2].fill(1.0)

        self._occ_dirty: bool = False
        self._esdf_dirty: bool = False

        # 10 Hz velocity tracker state (in F_stance_td)
        self._moving_cells = np.zeros_like(self._vis_conf, dtype=bool)
        self._tracks: list[_CentroidTrack] = []
        self._next_track_id: int = 1
        self._last_track_time: float | None = None
        self._last_ground_plane: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def reset(self) -> None:
        """Clear all occupancy evidence, visibility confidence, ESDFs, and velocity tracks."""
        self._l_low.fill(0.0)
        self._l_body.fill(0.0)
        self._vis_conf.fill(0.0)
        self._occ_low.fill(0.0)
        self._occ_body.fill(0.0)
        self._esdf_low_union_m.fill(1.0)
        self._esdf_body_m.fill(1.0)
        self._local_grid.fill(0.0)
        self._local_grid[2].fill(1.0)
        self._occ_dirty = False
        self._esdf_dirty = False
        self._moving_cells.fill(False)
        self._tracks.clear()
        self._next_track_id = 1
        self._last_track_time = None
        self._last_ground_plane = (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ Properties

    def _sync_occ(self) -> None:
        if self._occ_dirty:
            np.tanh(0.5 * self._l_low, out=self._occ_low)
            np.tanh(0.5 * self._l_body, out=self._occ_body)
            self._occ_dirty = False

    def _sync_esdf_and_grid(self) -> None:
        self._sync_occ()
        if self._esdf_dirty:
            thr = np.float32(self.cfg.occ_binary_thresh)
            vis_ok = self._vis_conf > np.float32(0.0)
            mask_body = (self._occ_body > thr) & vis_ok
            mask_low_only = (self._occ_low > thr) & vis_ok
            mask_union = mask_body | mask_low_only

            self._esdf_low_union_m = compute_esdf_2d_np(
                mask_union, resolution=self.cfg.resolution, empty_val=1.0, full_val=-0.5
            )
            if not bool(np.any(mask_low_only & (~mask_body))):
                self._esdf_body_m = self._esdf_low_union_m.copy()
            else:
                self._esdf_body_m = compute_esdf_2d_np(
                    mask_body, resolution=self.cfg.resolution, empty_val=1.0, full_val=-0.5
                )

            self._local_grid[0] = self._occ_low
            self._local_grid[1] = self._occ_body
            np.clip(self._esdf_low_union_m, -0.5, 1.0, out=self._local_grid[2])
            self._local_grid[3] = self._vis_conf
            self._esdf_dirty = False

    @property
    def l_low(self) -> np.ndarray:
        return self._l_low

    @property
    def l_body(self) -> np.ndarray:
        return self._l_body

    @property
    def occ_low(self) -> np.ndarray:
        self._sync_occ()
        return self._occ_low

    @property
    def occ_body(self) -> np.ndarray:
        self._sync_occ()
        return self._occ_body

    @property
    def vis_conf(self) -> np.ndarray:
        return self._vis_conf

    @property
    def esdf_low_union_m(self) -> np.ndarray:
        self._sync_esdf_and_grid()
        return self._esdf_low_union_m

    @property
    def esdf_body_m(self) -> np.ndarray:
        self._sync_esdf_and_grid()
        return self._esdf_body_m

    @property
    def esdf_norm(self) -> np.ndarray:
        self._sync_esdf_and_grid()
        return self._local_grid[2]

    @property
    def local_grid(self) -> np.ndarray:
        """Return ``(4, 64, 64) float32`` ``[occ_low, occ_body, esdf_norm, vis_conf]``."""
        self._sync_esdf_and_grid()
        return self._local_grid

    def replace_evidence(self, low: np.ndarray, body: np.ndarray, confidence: np.ndarray) -> None:
        """Load fused log-odds and confidence from a batched grid backend."""
        self._l_low[:] = low
        self._l_body[:] = body
        self._vis_conf[:] = confidence
        self._occ_dirty = True
        self._esdf_dirty = True

    def get_local_grid(self) -> np.ndarray:
        """Return ``(4, 64, 64) float32`` ``[occ_low, occ_body, esdf_norm, vis_conf]``."""
        return self.local_grid

    def get_dual_esdf_m(self) -> tuple[np.ndarray, np.ndarray]:
        """Return metric dual ESDFs ``(esdf_low_union_m, esdf_body_m)`` in meters."""
        self._sync_esdf_and_grid()
        return self._esdf_low_union_m, self._esdf_body_m

    def xy_to_indices(
        self,
        x: np.ndarray | Sequence[float] | float,
        y: np.ndarray | Sequence[float] | float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map ``(x, y)`` coordinates in ``F_stance_td`` [m] to ``(ix, iy)`` integer grid indices."""
        xa = np.asarray(x, dtype=np.float32)
        ya = np.asarray(y, dtype=np.float32)
        inv_res = np.float32(1.0 / self.cfg.resolution)
        ix = np.floor((xa - np.float32(self.cfg.x_min)) * inv_res).astype(np.int32)
        iy = np.floor((ya - np.float32(self.cfg.y_min)) * inv_res).astype(np.int32)
        return ix, iy

    @property
    def last_ground_plane(self) -> tuple[float, float, float]:
        """Most recent fitted near-field ground plane ``(a, b, c0)`` where ``z_ground = a*x + b*y + c0``."""
        return self._last_ground_plane

    # ------------------------------------------------------------------ Memory Decay & Stance-Switch Warp (§3.4)

    def _evict_stale_cells(self) -> None:
        stale = (self._vis_conf > 0.0) & (self._vis_conf < np.float32(self.cfg.stale_vis_thresh))
        if bool(np.any(stale)):
            self._l_low[stale] = 0.0
            self._l_body[stale] = 0.0
            self._vis_conf[stale] = 0.0
        zero_vis = self._vis_conf <= 0.0
        if bool(np.any((self._l_low > 0.0) & zero_vis)) or bool(np.any((self._l_body > 0.0) & zero_vis)):
            self._l_low[zero_vis] = 0.0
            self._l_body[zero_vis] = 0.0

    def decay(self, dt: float) -> None:
        """Exponentially decay visibility confidence (``tau_mem = 1.5 s``) and evict ``vis_conf < 0.15``."""
        dt_f = float(dt)
        if dt_f <= 0.0:
            return
        factor = np.float32(math.exp(-dt_f / max(float(self.cfg.tau_mem), 1e-3)))
        self._vis_conf *= factor
        self._evict_stale_cells()
        self._occ_dirty = True
        self._esdf_dirty = True

    def decay_step(self, dt: float) -> None:
        """Alias for :meth:`decay`."""
        self.decay(dt)

    def roll_on_stance_switch(
        self,
        step_delta_xy: Sequence[float] | np.ndarray,
        step_delta_yaw: float,
    ) -> None:
        """Single-shot rigid backward warp upon footstep touchdown switch (§3.4.1).

        ``(step_delta_xy, step_delta_yaw)`` is the pose of **NEW** ``F_stance_td`` expressed in
        **OLD** ``F_stance_td`` (directly from ``StanceEstimate.last_step_delta_xy/yaw``).
        Out-of-bounds cells are filled strictly with ``L = 0, occ = 0, vis_conf = 0``.
        """
        dxy = np.asarray(step_delta_xy, dtype=np.float64).reshape(-1)
        dx = float(dxy[0])
        dy = float(dxy[1])
        dpsi = float(step_delta_yaw)
        c = math.cos(dpsi)
        s = math.sin(dpsi)

        # Map NEW grid cell centers (cx_new, cy_new) into OLD F_stance_td:
        # p_old = delta_xy + R_z(delta_yaw) @ p_new
        x_old = np.float32(dx) + np.float32(c) * self._cell_cx - np.float32(s) * self._cell_cy
        y_old = np.float32(dy) + np.float32(s) * self._cell_cx + np.float32(c) * self._cell_cy

        inv_res = np.float32(1.0 / self.cfg.resolution)
        ix_old = np.floor((x_old - np.float32(self.cfg.x_min)) * inv_res).astype(np.int32)
        iy_old = np.floor((y_old - np.float32(self.cfg.y_min)) * inv_res).astype(np.int32)

        nx, ny = int(self.cfg.nx), int(self.cfg.ny)
        valid = (ix_old >= 0) & (ix_old < nx) & (iy_old >= 0) & (iy_old < ny)

        new_l_low = np.zeros_like(self._l_low)
        new_l_body = np.zeros_like(self._l_body)
        new_vis = np.zeros_like(self._vis_conf)

        vx_idx = ix_old[valid]
        vy_idx = iy_old[valid]
        new_l_low[valid] = self._l_low[vx_idx, vy_idx]
        new_l_body[valid] = self._l_body[vx_idx, vy_idx]
        new_vis[valid] = self._vis_conf[vx_idx, vy_idx]

        self._l_low = new_l_low
        self._l_body = new_l_body
        self._vis_conf = new_vis
        self._evict_stale_cells()
        self._occ_dirty = True
        self._esdf_dirty = True

        # Transform active 10 Hz velocity-tracker tracks into NEW F_stance_td:
        # p_new = R_z(-dpsi) @ (p_old - dxy), v_new = R_z(-dpsi) @ v_old
        for tr in self._tracks:
            px_r = float(tr.pos_xy[0]) - dx
            py_r = float(tr.pos_xy[1]) - dy
            tr.pos_xy = np.array([c * px_r + s * py_r, -s * px_r + c * py_r], dtype=np.float64)
            vx_o, vy_o = float(tr.vel_xy[0]), float(tr.vel_xy[1])
            tr.vel_xy = np.array([c * vx_o + s * vy_o, -s * vx_o + c * vy_o], dtype=np.float64)

    # ------------------------------------------------------------------ Ground Compensation & Ray Ingestion (§3.3, §3.4)

    def z_ground_clear(self, r: float | np.ndarray) -> float | np.ndarray:
        """Distance-dependent ground-clearing threshold ``z_ground_clear(r) = 0.045 + 0.015 * r``."""
        if isinstance(r, np.ndarray):
            return np.float32(self.cfg.z_ground_clear_base) + np.float32(self.cfg.z_ground_clear_slope) * r
        return float(self.cfg.z_ground_clear_base + self.cfg.z_ground_clear_slope * float(r))

    def _fit_near_ground_plane(self, hit_pts_td: np.ndarray) -> tuple[float, float, float]:
        """Lightweight 2-pass trimmed-LS ground tilt estimator on near-field ``r <= 2.5 m`` low hits."""
        if hit_pts_td.shape[0] < self.cfg.ground_fit_min_points:
            return (0.0, 0.0, 0.0)
        r_xy = np.hypot(hit_pts_td[:, 0], hit_pts_td[:, 1])
        cand_mask = (r_xy <= self.cfg.ground_fit_max_range_m) & (np.abs(hit_pts_td[:, 2]) <= 0.16)
        n_cand = int(np.count_nonzero(cand_mask))
        if n_cand < self.cfg.ground_fit_min_points:
            return (0.0, 0.0, 0.0)

        cand = hit_pts_td[cand_mask]
        # Pass 1: trim top 30% high points (protects 0.12-0.18 m low boxes/steps from biasing ground plane)
        z_cut = float(np.percentile(cand[:, 2], 70.0)) + 0.025
        sub1 = cand[cand[:, 2] <= z_cut]
        if sub1.shape[0] < self.cfg.ground_fit_min_points:
            sub1 = cand

        def _solve_plane_3(pts: np.ndarray) -> tuple[float, float, float]:
            x = pts[:, 0].astype(np.float64)
            y = pts[:, 1].astype(np.float64)
            z = pts[:, 2].astype(np.float64)
            n = float(x.size)
            sx = float(np.sum(x))
            sy = float(np.sum(y))
            sz = float(np.sum(z))
            sxx = float(np.dot(x, x)) + 0.25
            sxy = float(np.dot(x, y))
            syy = float(np.dot(y, y)) + 0.25
            sxz = float(np.dot(x, z))
            syz = float(np.dot(y, z))
            a_mat = np.array([[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n + 1.0]], dtype=np.float64)
            b_vec = np.array([sxz, syz, sz], dtype=np.float64)
            try:
                sol = np.linalg.solve(a_mat, b_vec)
            except np.linalg.LinAlgError:
                return (0.0, 0.0, 0.0)
            # Clamp within realistic +-4.5 deg DR/posture slope & +-3.5 cm Z offset
            a_c = float(np.clip(sol[0], -0.08, 0.08))
            b_c = float(np.clip(sol[1], -0.08, 0.08))
            c_c = float(np.clip(sol[2], -0.035, 0.035))
            return (a_c, b_c, c_c)

        a1, b1, c1 = _solve_plane_3(sub1)
        res1 = np.abs(cand[:, 2] - (a1 * cand[:, 0] + b1 * cand[:, 1] + c1))
        inliers = cand[res1 <= 0.025]
        if inliers.shape[0] < self.cfg.ground_fit_min_points:
            return (0.0, 0.0, 0.0)
        return _solve_plane_3(inliers)

    def ingest_sensor_scan(
        self,
        sensor_origin_in_stance: Sequence[float] | np.ndarray,
        points_in_stance: np.ndarray,
        *,
        hit_mask: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        sensor_type: str = "d435",
        dpsi_slip: float = 0.0,
        dt: float = 0.0,
        enable_ground_tilt_comp: bool = True,
        enable_ray_clearing: bool = True,
    ) -> None:
        """Fuse one D435i or Mid-360 3D ray scan into ``F_stance_td`` (§3.3, §3.4).

        Parameters
        ----------
        sensor_origin_in_stance:
            ``(3,)`` sensor optical/LiDAR origin in live ``F_stance``.
        points_in_stance:
            ``(N, 3)`` ray endpoints in live ``F_stance`` (surface hits where ``hit_mask`` is True,
            or max-range cutoff endpoints where ``hit_mask`` is False for free-space ray clearing).
        hit_mask:
            Optional ``(N,)`` boolean array indicating surface hits (defaults to all True).
        valid_mask:
            Optional ``(N,)`` boolean array indicating valid rays (False for dropped/hole DR rays).
        sensor_type:
            ``"d435"`` or ``"mid360"``.
        dpsi_slip:
            Live stance yaw slip [rad]; rotates incoming points by ``+dpsi_slip`` into pinned ``F_stance_td``.
        dt:
            Optional elapsed time [s] to apply ``decay(dt)`` prior to scan fusion.
        """
        if dt > 0.0:
            self.decay(dt)

        pts = np.asarray(points_in_stance, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
            return
        orig = np.asarray(sensor_origin_in_stance, dtype=np.float32).reshape(3)

        stype = sensor_type.strip().lower()
        if stype not in ("d435", "d435i", "mid360", "lidar"):
            raise ValueError(f"Unsupported sensor_type {sensor_type!r}; expected 'd435' or 'mid360'.")
        is_mid360 = stype in ("mid360", "lidar")

        n_in = pts.shape[0]
        finite_ok = np.all(np.isfinite(pts), axis=1)
        if valid_mask is not None:
            finite_ok &= np.asarray(valid_mask, dtype=bool).reshape(n_in)
        if not bool(np.any(finite_ok)):
            return

        if hit_mask is None:
            hits = np.ones(int(np.count_nonzero(finite_ok)), dtype=bool)
        else:
            hits = np.asarray(hit_mask, dtype=bool).reshape(n_in)[finite_ok]
        pts_v = pts[finite_ok]

        # 1. Rotate from live F_stance by +dpsi_slip into pinned F_stance_td (§3.4.1)
        if abs(float(dpsi_slip)) > 1e-8:
            cs = np.float32(math.cos(float(dpsi_slip)))
            ss = np.float32(math.sin(float(dpsi_slip)))
            ox = cs * orig[0] - ss * orig[1]
            oy = ss * orig[0] + cs * orig[1]
            oz = orig[2]
            px = cs * pts_v[:, 0] - ss * pts_v[:, 1]
            py = ss * pts_v[:, 0] + cs * pts_v[:, 1]
            pz = pts_v[:, 2].copy()
        else:
            ox, oy, oz = orig[0], orig[1], orig[2]
            px = pts_v[:, 0]
            py = pts_v[:, 1]
            pz = pts_v[:, 2].copy()

        # 2. Near-field ground-plane tilt compensation (§3.3)
        if enable_ground_tilt_comp and bool(np.any(hits)):
            hit_xyz = np.stack([px[hits], py[hits], pz[hits]], axis=1)
            ga, gb, gc = self._fit_near_ground_plane(hit_xyz)
            self._last_ground_plane = (ga, gb, gc)
            if abs(ga) > 1e-6 or abs(gb) > 1e-6 or abs(gc) > 1e-6:
                pz = pz - (np.float32(ga) * px + np.float32(gb) * py + np.float32(gc))
                oz = np.float32(float(oz) - (ga * float(ox) + gb * float(oy) + gc))
        else:
            self._last_ground_plane = (0.0, 0.0, 0.0)

        nx, ny = int(self.cfg.nx), int(self.cfg.ny)
        n_cells = nx * ny
        x_min_f = np.float32(self.cfg.x_min)
        y_min_f = np.float32(self.cfg.y_min)
        inv_res = np.float32(1.0 / self.cfg.resolution)
        z_low_max = np.float32(self.cfg.z_low_max)
        z_body_max = np.float32(self.cfg.z_body_max)

        # 3. Classify hit endpoints into ground, low band [z_ground_clear(r), 0.22], body band (0.22, 1.55]
        count_low = np.zeros((nx, ny), dtype=np.int32)
        count_body = np.zeros((nx, ny), dtype=np.int32)
        ground_hit_mask = np.zeros((nx, ny), dtype=bool)
        obs_vis_mask = np.zeros((nx, ny), dtype=bool)

        if bool(np.any(hits)):
            hx = px[hits]
            hy = py[hits]
            hz = pz[hits]
            h_ix = np.floor((hx - x_min_f) * inv_res).astype(np.int32)
            h_iy = np.floor((hy - y_min_f) * inv_res).astype(np.int32)
            in_b = (h_ix >= 0) & (h_ix < nx) & (h_iy >= 0) & (h_iy < ny)
            if bool(np.any(in_b)):
                b_hx = hx[in_b]
                b_hy = hy[in_b]
                b_hz = hz[in_b]
                b_ix = h_ix[in_b]
                b_iy = h_iy[in_b]
                b_flat = b_ix * ny + b_iy

                r_hit = np.hypot(b_hx, b_hy)
                z_clr_hit = self.z_ground_clear(r_hit)

                is_gnd = (b_hz >= np.float32(-0.20)) & (b_hz < z_clr_hit)
                is_low = (b_hz >= z_clr_hit) & (b_hz <= z_low_max)
                is_body = (b_hz > z_low_max) & (b_hz <= z_body_max)

                if bool(np.any(is_gnd)):
                    ground_hit_mask.reshape(-1)[b_flat[is_gnd]] = True
                    obs_vis_mask.reshape(-1)[b_flat[is_gnd]] = True
                if bool(np.any(is_low)):
                    count_low = np.bincount(b_flat[is_low], minlength=n_cells).reshape(nx, ny)
                    obs_vis_mask |= count_low > 0
                if bool(np.any(is_body)):
                    count_body = np.bincount(b_flat[is_body], minlength=n_cells).reshape(nx, ny)
                    obs_vis_mask |= count_body > 0

        # 4. Height-band-gated 3D Ray-Clearing (§3.4.2)
        free_low_mask = ground_hit_mask.copy()
        free_body_mask = np.zeros((nx, ny), dtype=bool)
        if enable_ray_clearing:
            # Never apply flat ::2 stride on even-width images (e.g. 48x36 D435i), which skips 100% of odd
            # azimuth columns and leaves blind stripes / moving-obstacle wakes!
            dx_r = px - ox
            dy_r = py - oy
            dz_r = pz - oz
            len_xy = np.hypot(dx_r, dy_r)
            valid_ray = len_xy > np.float32(0.10)
            if bool(np.any(valid_ray)):
                rx_d = dx_r[valid_ray]
                ry_d = dy_r[valid_ray]
                rz_d = dz_r[valid_ray]
                r_len = len_xy[valid_ray]
                r_hit_flag = hits[valid_ray]
                max_clear_d = np.where(
                    r_hit_flag,
                    np.maximum(np.float32(0.0), r_len - np.float32(0.06)),
                    np.minimum(r_len, np.float32(3.75)),
                )
                # Analytically clip ray-marching distance to 3D BEV grid box [x_min, x_max]x[y_min, y_max]x[0, z_body_max]
                x_max_f = np.float32(self.cfg.x_max)
                y_max_f = np.float32(self.cfg.y_max)
                eps_d = np.float32(1e-6)
                tx = np.where(
                    rx_d > eps_d,
                    (x_max_f - ox) / np.maximum(rx_d, eps_d),
                    np.where(rx_d < -eps_d, (x_min_f - ox) / np.minimum(rx_d, -eps_d), np.float32(10.0)),
                )
                ty = np.where(
                    ry_d > eps_d,
                    (y_max_f - oy) / np.maximum(ry_d, eps_d),
                    np.where(ry_d < -eps_d, (y_min_f - oy) / np.minimum(ry_d, -eps_d), np.float32(10.0)),
                )
                tz = np.where(
                    rz_d > eps_d,
                    np.maximum(np.float32(0.0), (z_body_max - oz) / np.maximum(rz_d, eps_d)),
                    np.where(rz_d < -eps_d, np.maximum(np.float32(0.0), (np.float32(-0.05) - oz) / np.minimum(rz_d, -eps_d)), np.float32(10.0)),
                )
                t_box = np.minimum(np.minimum(np.maximum(tx, np.float32(0.0)), np.maximum(ty, np.float32(0.0))), tz)
                max_clear_d = np.minimum(max_clear_d, t_box * r_len)

                steps = self._ray_steps_m  # (1, S)
                active_s = steps < max_clear_d[:, None]
                if bool(np.any(active_s)):
                    inv_r_len = np.float32(1.0) / r_len
                    ray_i, step_j = np.nonzero(active_s)
                    tf = steps[0, step_j] * inv_r_len[ray_i]
                    sx = ox + tf * rx_d[ray_i]
                    sy = oy + tf * ry_d[ray_i]
                    sz = oz + tf * rz_d[ray_i]

                    s_ix = np.floor((sx - x_min_f) * inv_res).astype(np.int32)
                    s_iy = np.floor((sy - y_min_f) * inv_res).astype(np.int32)
                    s_in = (s_ix >= 0) & (s_ix < nx) & (s_iy >= 0) & (s_iy < ny)
                    if bool(np.any(s_in)):
                        c_ix = s_ix[s_in]
                        c_iy = s_iy[s_in]
                        c_sz = sz[s_in]
                        c_flat = c_ix * ny + c_iy
                        c_zclr = self._cell_z_clr_flat[c_flat]

                        pass_low = (c_sz >= c_zclr) & (c_sz <= z_low_max)
                        pass_body = (c_sz > z_low_max) & (c_sz <= z_body_max)
                        if bool(np.any(pass_low)):
                            fl_low = c_flat[pass_low]
                            free_low_mask.reshape(-1)[fl_low] = True
                            obs_vis_mask.reshape(-1)[fl_low] = True
                        if bool(np.any(pass_body)):
                            fl_body = c_flat[pass_body]
                            free_body_mask.reshape(-1)[fl_body] = True
                            obs_vis_mask.reshape(-1)[fl_body] = True

        # Never subtract L_free on a cell that received an obstacle hit in the same band this scan
        free_low_mask &= count_low == 0
        free_body_mask &= count_body == 0

        l_free = np.float32(self.cfg.l_free)
        if bool(np.any(free_low_mask)):
            self._l_low[free_low_mask] = np.maximum(np.float32(self.cfg.l_min), self._l_low[free_low_mask] - l_free)
        if bool(np.any(free_body_mask)):
            self._l_body[free_body_mask] = np.maximum(np.float32(self.cfg.l_min), self._l_body[free_body_mask] - l_free)

        # 5. Sensor & distance-adaptive positive log-odds hit accumulation (§3.3)
        for count_band, l_band in ((count_low, self._l_low), (count_body, self._l_body)):
            if not bool(np.any(count_band > 0)):
                continue
            if is_mid360:
                hit_cells = count_band >= 1
                l_band[hit_cells] = np.minimum(
                    np.float32(self.cfg.l_max),
                    l_band[hit_cells] + np.float32(self.cfg.l_hit_mid360),
                )
            else:
                near_multi = self._near_d435_mask & (count_band >= 2)
                single_or_far = ((self._near_d435_mask & (count_band == 1)) | ((~self._near_d435_mask) & (count_band >= 1)))
                if bool(np.any(near_multi)):
                    l_band[near_multi] = np.minimum(
                        np.float32(self.cfg.l_max),
                        l_band[near_multi] + np.float32(self.cfg.l_hit_d435_near_multi),
                    )
                if bool(np.any(single_or_far)):
                    l_band[single_or_far] = np.minimum(
                        np.float32(self.cfg.l_max),
                        l_band[single_or_far] + np.float32(self.cfg.l_hit_d435_single),
                    )

        if bool(np.any(obs_vis_mask)):
            self._vis_conf[obs_vis_mask] = np.float32(1.0)

        self._occ_dirty = True
        self._esdf_dirty = True

    def integrate_scan(
        self,
        sensor_origin_in_stance: Sequence[float] | np.ndarray,
        points_in_stance: np.ndarray,
        hit_mask: np.ndarray | None = None,
        *,
        sensor: str = "d435",
        valid_mask: np.ndarray | None = None,
        dpsi_slip: float = 0.0,
        dt: float = 0.0,
        enable_ground_tilt_comp: bool = True,
        enable_ray_clearing: bool = True,
    ) -> None:
        """Ergonomic positional-``hit_mask`` wrapper around :meth:`ingest_sensor_scan`."""
        self.ingest_sensor_scan(
            sensor_origin_in_stance,
            points_in_stance,
            hit_mask=hit_mask,
            valid_mask=valid_mask,
            sensor_type=sensor,
            dpsi_slip=dpsi_slip,
            dt=dt,
            enable_ground_tilt_comp=enable_ground_tilt_comp,
            enable_ray_clearing=enable_ray_clearing,
        )

    # ------------------------------------------------------------------ Bounded BEV Clustering & 10 Hz Velocity (§4.3.2)

    def _connected_components_8(self, occ_union: np.ndarray) -> list[np.ndarray]:
        """Fast pure-NumPy 8-connected components returning lists of ``(M, 2)`` ``(ix, iy)`` indices."""
        occ_coords = np.argwhere(occ_union)
        k_tot = int(occ_coords.shape[0])
        if k_tot == 0:
            return []

        nx, ny = occ_union.shape
        id_map = np.full((nx, ny), -1, dtype=np.int32)
        id_map[occ_coords[:, 0], occ_coords[:, 1]] = np.arange(k_tot, dtype=np.int32)

        visited = np.zeros(k_tot, dtype=bool)
        components: list[np.ndarray] = []
        nbr_offsets = (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        )
        cx_arr = occ_coords[:, 0].tolist()
        cy_arr = occ_coords[:, 1].tolist()

        for start in range(k_tot):
            if visited[start]:
                continue
            visited[start] = True
            queue = [start]
            q_head = 0
            while q_head < len(queue):
                cur = queue[q_head]
                q_head += 1
                ix0 = cx_arr[cur]
                iy0 = cy_arr[cur]
                for dx, dy in nbr_offsets:
                    jx = ix0 + dx
                    jy = iy0 + dy
                    if 0 <= jx < nx and 0 <= jy < ny:
                        nid = int(id_map[jx, jy])
                        if nid >= 0 and not visited[nid]:
                            visited[nid] = True
                            queue.append(nid)
            components.append(occ_coords[queue])
        return components

    def _split_and_bound_component(
        self,
        comp_ij: np.ndarray,
        occ_body_bin: np.ndarray,
        occ_union: np.ndarray,
    ) -> list[ClusterSegment]:
        """Recursively split elongated/large BEV clusters to ``<= r_split_max`` with wall inward offset."""
        cfg = self.cfg
        n_comp = int(comp_ij.shape[0])
        if n_comp == 1:
            i0 = int(comp_ij[0, 0])
            j0 = int(comp_ij[0, 1])
            h_1 = cfg.body_obs_cluster_height if bool(occ_body_bin[i0, j0]) else cfg.low_obs_cluster_height
            return [
                ClusterSegment(
                    pos_xy=np.array([float(self._cell_x_1d[i0]), float(self._cell_y_1d[j0])], dtype=np.float64),
                    radius=float(cfg.r_cluster_min_m),
                    height=float(h_1),
                    is_split_segment=False,
                    num_cells=1,
                )
            ]

        half_cell = 0.5 * float(cfg.resolution)
        nx, ny = int(cfg.nx), int(cfg.ny)
        x_min, y_min, res = float(cfg.x_min), float(cfg.y_min), float(cfg.resolution)

        pts_xy = np.empty((n_comp, 2), dtype=np.float64)
        pts_xy[:, 0] = self._cell_x_1d[comp_ij[:, 0]]
        pts_xy[:, 1] = self._cell_y_1d[comp_ij[:, 1]]
        body_flags = occ_body_bin[comp_ij[:, 0], comp_ij[:, 1]]

        def _pca_stats(pts: np.ndarray) -> tuple[np.ndarray, float, float, float, np.ndarray, np.ndarray]:
            c = np.mean(pts, axis=0)
            diffs = pts - c
            d_norms = np.hypot(diffs[:, 0], diffs[:, 1])
            r_max = float(np.max(d_norms)) if pts.shape[0] > 0 else 0.0
            if pts.shape[0] <= 1:
                return c, r_max, 0.0, 0.0, np.array([1.0, 0.0]), np.array([0.0, 1.0])
            cov00 = float(np.dot(diffs[:, 0], diffs[:, 0])) / pts.shape[0]
            cov01 = float(np.dot(diffs[:, 0], diffs[:, 1])) / pts.shape[0]
            cov11 = float(np.dot(diffs[:, 1], diffs[:, 1])) / pts.shape[0]
            tr = cov00 + cov11
            det_disc = math.sqrt(max(0.0, 0.25 * (cov00 - cov11) ** 2 + cov01 * cov01))
            lam_max = max(0.0, 0.5 * tr + det_disc)
            lam_min = max(0.0, 0.5 * tr - det_disc)
            if abs(cov01) > 1e-12:
                vx, vy = lam_max - cov11, cov01
            elif cov00 >= cov11:
                vx, vy = 1.0, 0.0
            else:
                vx, vy = 0.0, 1.0
            vn = math.hypot(vx, vy)
            v_max = np.array([vx / vn, vy / vn], dtype=np.float64) if vn > 1e-12 else np.array([1.0, 0.0])
            v_min = np.array([-v_max[1], v_max[0]], dtype=np.float64)
            return c, r_max, lam_max, lam_min, v_max, v_min

        c0, r_max0, lam_max0, lam_min0, _, _ = _pca_stats(pts_xy)
        r_circum0 = r_max0 + half_cell
        # Cell-thickness-aware variance floor (0.75 * res)^2 prevents single-sided 1-cell LiDAR crescents
        # on r=0.18-0.22 m cylinders from being falsely split as elongated walls (preserving 10 Hz velocity).
        reg = (0.75 * res) ** 2
        aspect0 = math.sqrt((lam_max0 + reg) / (lam_min0 + reg))

        if r_circum0 <= cfg.r_split_max_m or (
            r_circum0 <= cfg.r_compact_max_m and aspect0 < cfg.aspect_wall_min
        ):
            h_val = cfg.body_obs_cluster_height if bool(np.any(body_flags)) else cfg.low_obs_cluster_height
            rad = float(np.clip(r_circum0, cfg.r_cluster_min_m, cfg.r_compact_max_m))
            return [
                ClusterSegment(
                    pos_xy=c0,
                    radius=rad,
                    height=float(h_val),
                    is_split_segment=False,
                    num_cells=n_comp,
                    cells=comp_ij.copy(),
                )
            ]

        # Recursive PCA bisection until every sub-cluster fits inside r_split_max_m (<= 0.20 m)
        out_segments: list[ClusterSegment] = []
        stack: list[tuple[np.ndarray, np.ndarray]] = [(pts_xy, body_flags)]
        while stack:
            sub_pts, sub_body = stack.pop()
            m_sub = int(sub_pts.shape[0])
            c_s, r_max_s, lam_max_s, lam_min_s, v_max_s, v_min_s = _pca_stats(sub_pts)
            r_circ_s = r_max_s + half_cell

            if r_circ_s > cfg.r_split_max_m and m_sub >= 2:
                proj = (sub_pts - c_s) @ v_max_s
                med = float(np.median(proj))
                left_m = proj < med
                if not bool(np.any(left_m)) or bool(np.all(left_m)):
                    left_m = proj <= med
                if not bool(np.any(left_m)) or bool(np.all(left_m)):
                    mid_i = m_sub // 2
                    left_m = np.zeros(m_sub, dtype=bool)
                    left_m[:mid_i] = True
                right_m = ~left_m
                stack.append((sub_pts[right_m], sub_body[right_m]))
                stack.append((sub_pts[left_m], sub_body[left_m]))
                continue

            rad_s = float(np.clip(r_circ_s, cfg.r_cluster_min_m, cfg.r_split_max_m))
            h_s = cfg.body_obs_cluster_height if bool(np.any(sub_body)) else cfg.low_obs_cluster_height
            center_s = c_s.copy()

            # Single-sided wall/box surface inward offset (§4.3.2(2)):
            # Shift circle center away from the robot into the wall interior by max(0, r - 0.5*Delta)
            # when the sub-cluster is a thin surface shell backed by unobserved shadow or solid interior,
            # preventing r=0.18-0.20 m circles from bloating inward into 1.8 m corridors/corners.
            offset_mag = max(0.0, rad_s - half_cell)
            c_dist = float(math.hypot(float(c_s[0]), float(c_s[1])))
            if offset_mag > 1e-4 and c_dist > 0.15:
                if lam_max_s > 1.6 * (lam_min_s + 1e-6):
                    u_in = v_min_s.copy()
                    if float(u_in[0] * c_s[0] + u_in[1] * c_s[1]) < 0.0:
                        u_in = -u_in
                else:
                    u_in = c_s / c_dist

                thick_span = (
                    float(np.ptp((sub_pts - c_s) @ u_in)) if m_sub >= 2 else 0.0
                )
                if thick_span <= 2.2 * res:
                    probe_xy = c_s + (1.5 * res) * u_in
                    pix = math.floor((float(probe_xy[0]) - x_min) / res)
                    piy = math.floor((float(probe_xy[1]) - y_min) / res)
                    backed_by_wall_or_shadow = True
                    if (
                        0 <= pix < nx
                        and 0 <= piy < ny
                        and float(self._vis_conf[pix, piy]) >= 0.30
                        and not bool(occ_union[pix, piy])
                    ):
                        # If rear cell was explicitly observed as FREE space, do NOT push into free space
                        backed_by_wall_or_shadow = False
                    if backed_by_wall_or_shadow:
                        center_s = c_s + offset_mag * u_in

            out_segments.append(
                ClusterSegment(
                    pos_xy=center_s,
                    radius=rad_s,
                    height=float(h_s),
                    is_split_segment=True,
                    num_cells=m_sub,
                )
            )
        return out_segments

    def _update_velocity_tracks_10hz(
        self,
        compact_segments: list[ClusterSegment],
        t_now: float,
    ) -> dict[int, tuple[np.ndarray, float, int]]:
        """Run fixed 10 Hz 1-to-1 centroid velocity tracker on non-split compact clusters (§4.3.2(3))."""
        cfg = self.cfg
        # Prune expired tracks
        if self._tracks:
            self._tracks = [
                tr for tr in self._tracks if (t_now - tr.last_t) <= cfg.track_stale_timeout_s + 1e-6
            ]

        should_step_tracker = (
            self._last_track_time is None
            or (t_now - self._last_track_time) >= (cfg.vel_track_period_s - 1e-6)
            or t_now < self._last_track_time - 1e-6
        )

        seg_to_vel: dict[int, tuple[np.ndarray, float, int]] = {}
        if not compact_segments:
            if should_step_tracker:
                self._last_track_time = float(t_now)
            return seg_to_vel

        if not should_step_tracker:
            # Intermediate tick (< 0.10 s): read matched velocity without noisy 30/50 Hz differentiation
            if not self._tracks:
                return seg_to_vel
            s_xy = np.array([seg.pos_xy for seg in compact_segments], dtype=np.float64)  # (S, 2)
            s_rad = np.array([seg.radius for seg in compact_segments], dtype=np.float64)  # (S,)
            t_pred = np.array(
                [tr.pos_xy + tr.vel_xy * max(0.0, t_now - tr.last_t) for tr in self._tracks],
                dtype=np.float64,
            )  # (T, 2)
            t_rad = np.array([tr.radius for tr in self._tracks], dtype=np.float64)  # (T,)
            dist_mat = np.hypot(s_xy[:, None, 0] - t_pred[None, :, 0], s_xy[:, None, 1] - t_pred[None, :, 1])
            valid_m = (dist_mat < cfg.vel_gate_dist_m) & (np.abs(s_rad[:, None] - t_rad[None, :]) < cfg.vel_gate_dr_m)
            si_arr, ti_arr = np.nonzero(valid_m)
            if si_arr.size > 0:
                d_vals = dist_mat[si_arr, ti_arr]
                order = np.argsort(d_vals)
                used_tr: set[int] = set()
                matched_s: set[int] = set()
                for idx_o in order.tolist():
                    s_idx = int(si_arr[idx_o])
                    t_idx = int(ti_arr[idx_o])
                    if s_idx in matched_s or t_idx in used_tr:
                        continue
                    matched_s.add(s_idx)
                    used_tr.add(t_idx)
                    tr = self._tracks[t_idx]
                    spd = float(math.hypot(float(tr.vel_xy[0]), float(tr.vel_xy[1])))
                    if tr.match_streak >= cfg.vel_min_match_streak and spd > cfg.vel_min_dynamic_mps:
                        v_out = tr.vel_xy.copy()
                        if spd > cfg.vel_max_dynamic_mps:
                            v_out *= cfg.vel_max_dynamic_mps / spd
                        seg_to_vel[s_idx] = (v_out, cfg.sigma_v_dynamic, tr.track_id)
                    else:
                        seg_to_vel[s_idx] = (np.zeros(2, dtype=np.float64), cfg.sigma_v_static, tr.track_id)
            return seg_to_vel

        dt_track = (
            0.0 if self._last_track_time is None else float(t_now - self._last_track_time)
        )
        self._last_track_time = float(t_now)

        if not self._tracks or dt_track <= 1e-4 or dt_track > cfg.track_stale_timeout_s + 1e-6:
            self._tracks.clear()
            for s_idx, seg in enumerate(compact_segments):
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks.append(
                    _CentroidTrack(
                        track_id=tid,
                        pos_xy=seg.pos_xy.copy(),
                        vel_xy=np.zeros(2, dtype=np.float64),
                        radius=seg.radius,
                        height=seg.height,
                        last_t=float(t_now),
                        match_streak=0,
                    )
                )
                seg_to_vel[s_idx] = (np.zeros(2, dtype=np.float64), cfg.sigma_v_static, tid)
            return seg_to_vel

        # Vectorized 1-to-1 greedy global minimum-distance assignment with kinematic prediction & radius gating
        gate_scale = max(1.0, min(2.0, dt_track / max(cfg.vel_track_period_s, 1e-3)))
        dist_gate = cfg.vel_gate_dist_m * gate_scale
        s_xy = np.array([seg.pos_xy for seg in compact_segments], dtype=np.float64)  # (S, 2)
        s_rad = np.array([seg.radius for seg in compact_segments], dtype=np.float64)  # (S,)
        t_pos = np.array([tr.pos_xy for tr in self._tracks], dtype=np.float64)  # (T, 2)
        t_vel = np.array([tr.vel_xy for tr in self._tracks], dtype=np.float64)  # (T, 2)
        t_rad = np.array([tr.radius for tr in self._tracks], dtype=np.float64)  # (T,)
        t_dt = np.array([float(t_now - tr.last_t) for tr in self._tracks], dtype=np.float64)  # (T,)
        t_streak = np.array([tr.match_streak for tr in self._tracks], dtype=np.int32)  # (T,)
        t_spd = np.hypot(t_vel[:, 0], t_vel[:, 1])

        t_pred = t_pos + np.where((t_streak >= 1)[:, None], t_vel * np.maximum(0.0, t_dt)[:, None], 0.0)
        dist_raw = np.hypot(s_xy[:, None, 0] - t_pos[None, :, 0], s_xy[:, None, 1] - t_pos[None, :, 1])
        dist_pred = np.hypot(s_xy[:, None, 0] - t_pred[None, :, 0], s_xy[:, None, 1] - t_pred[None, :, 1])
        # Confirmed moving tracks match by constant-velocity prediction (prevents crossing-cylinder ID swaps!)
        use_pred_only = (t_streak >= cfg.vel_min_match_streak) & (t_spd > cfg.vel_min_dynamic_mps)
        dist_eff = np.where(use_pred_only[None, :], dist_pred, np.minimum(dist_raw, dist_pred))
        valid_m = (
            (t_dt[None, :] > 1e-4)
            & (dist_eff < dist_gate)
            & (np.abs(s_rad[:, None] - t_rad[None, :]) < cfg.vel_gate_dr_m)
        )
        si_arr, ti_arr = np.nonzero(valid_m)
        order = np.argsort(dist_eff[si_arr, ti_arr]) if si_arr.size > 0 else np.empty(0, dtype=np.int64)

        matched_segs: set[int] = set()
        matched_tracks: set[int] = set()
        alpha = float(cfg.vel_ema_alpha)

        for idx_o in order.tolist():
            s_idx = int(si_arr[idx_o])
            t_idx = int(ti_arr[idx_o])
            if s_idx in matched_segs or t_idx in matched_tracks:
                continue
            matched_segs.add(s_idx)
            matched_tracks.add(t_idx)
            seg = compact_segments[s_idx]
            tr = self._tracks[t_idx]
            dt_tr = max(1e-3, float(t_now - tr.last_t))
            v_meas = (seg.pos_xy - tr.pos_xy) / dt_tr
            if tr.match_streak == 0:
                tr.vel_xy = v_meas.copy()
            else:
                tr.vel_xy = (1.0 - alpha) * tr.vel_xy + alpha * v_meas
            tr.pos_xy = seg.pos_xy.copy()
            tr.radius = (1.0 - alpha) * tr.radius + alpha * seg.radius
            tr.height = seg.height
            tr.last_t = float(t_now)
            tr.match_streak += 1

            spd = float(math.hypot(float(tr.vel_xy[0]), float(tr.vel_xy[1])))
            if tr.match_streak >= cfg.vel_min_match_streak and spd > cfg.vel_min_dynamic_mps:
                if spd > cfg.vel_max_dynamic_mps:
                    tr.vel_xy *= cfg.vel_max_dynamic_mps / spd
                seg_to_vel[s_idx] = (tr.vel_xy.copy(), cfg.sigma_v_dynamic, tr.track_id)
            else:
                seg_to_vel[s_idx] = (np.zeros(2, dtype=np.float64), cfg.sigma_v_static, tr.track_id)

        # Spawn fresh tracks for unmatched compact segments
        for s_idx, seg in enumerate(compact_segments):
            if s_idx in matched_segs:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            self._tracks.append(
                _CentroidTrack(
                    track_id=tid,
                    pos_xy=seg.pos_xy.copy(),
                    vel_xy=np.zeros(2, dtype=np.float64),
                    radius=seg.radius,
                    height=seg.height,
                    last_t=float(t_now),
                    match_streak=0,
                )
            )
            seg_to_vel[s_idx] = (np.zeros(2, dtype=np.float64), cfg.sigma_v_static, tid)

        return seg_to_vel

    def extract_cluster_segments(self) -> list[ClusterSegment]:
        """Extract intermediate bounded BEV :class:`ClusterSegment` list prior to velocity attachment."""
        self._sync_occ()
        thr = np.float32(self.cfg.occ_binary_thresh)
        vis_ok = self._vis_conf > np.float32(0.0)
        occ_low_bin = (self._occ_low > thr) & vis_ok
        occ_body_bin = (self._occ_body > thr) & vis_ok
        occ_union = occ_low_bin | occ_body_bin
        if not bool(np.any(occ_union)):
            return []
        comps = self._connected_components_8(occ_union)
        all_segments: list[ClusterSegment] = []
        for comp in comps:
            all_segments.extend(self._split_and_bound_component(comp, occ_body_bin, occ_union))
        return all_segments

    def extract_bounded_obstacle_tubes(self, *, t_now: float = 0.0) -> list[DynamicObstacleTube]:
        """Extract bounded-radius :class:`DynamicObstacleTube` list in ``F_stance_td`` (§4.3.2)."""
        self._moving_cells.fill(False)
        all_segments = self.extract_cluster_segments()
        if not all_segments:
            self._update_velocity_tracks_10hz([], float(t_now))
            return []

        compact_indices = [i for i, seg in enumerate(all_segments) if not seg.is_split_segment]
        compact_segs = [all_segments[i] for i in compact_indices]
        vel_map = self._update_velocity_tracks_10hz(compact_segs, float(t_now))
        compact_pos_to_local = {orig_i: loc_i for loc_i, orig_i in enumerate(compact_indices)}

        tubes: list[DynamicObstacleTube] = []
        split_id_base = 10000
        for idx_seg, seg in enumerate(all_segments):
            if seg.is_split_segment:
                # Split wall/box segments strictly forbid velocity estimation (zero ghost creep!)
                vel_xy = np.zeros(2, dtype=np.float64)
                sigma_v = float(self.cfg.sigma_v_static)
                obs_id = split_id_base + idx_seg
            else:
                c_loc = compact_pos_to_local[idx_seg]
                vel_xy, sigma_v, obs_id = vel_map.get(
                    c_loc, (np.zeros(2, dtype=np.float64), float(self.cfg.sigma_v_static), idx_seg + 1)
                )
            if seg.cells is not None and np.linalg.norm(vel_xy) > 0.08:
                self._moving_cells[tuple(seg.cells.T)] = True
            tubes.append(
                DynamicObstacleTube(
                    pos_xy=seg.pos_xy.copy(),
                    vel_xy=vel_xy,
                    radius=float(seg.radius),
                    sigma_v=float(sigma_v),
                    t0=float(t_now),
                    height=float(seg.height),
                    obs_id=int(obs_id),
                )
            )
        return tubes


    def get_static_dual_esdf_m(self) -> tuple[np.ndarray, np.ndarray]:
        """Exclude only cells owned by confirmed moving segments."""
        if not self._moving_cells.any():
            return self.get_dual_esdf_m()
        self._sync_occ()
        static = (self._vis_conf > 0) & ~self._moving_cells
        body = (self._occ_body > self.cfg.occ_binary_thresh) & static
        union = body | ((self._occ_low > self.cfg.occ_binary_thresh) & static)
        return (
            compute_esdf_2d_np(union, resolution=self.cfg.resolution),
            compute_esdf_2d_np(body, resolution=self.cfg.resolution),
        )


def extract_bounded_obstacle_tubes(
    grid_or_builder: LocalEgoGridBuilder | np.ndarray,
    *,
    t_now: float = 0.0,
    cfg: LocalEgoGridCfg | None = None,
) -> list[DynamicObstacleTube]:
    """Extract bounded-radius :class:`DynamicObstacleTube` list in ``F_stance_td`` from a builder or ``(4, 64, 64)`` grid."""
    if isinstance(grid_or_builder, LocalEgoGridBuilder):
        return grid_or_builder.extract_bounded_obstacle_tubes(t_now=t_now)

    arr = np.asarray(grid_or_builder, dtype=np.float32)
    builder = LocalEgoGridBuilder(cfg)
    if arr.ndim == 3 and arr.shape[0] >= 2:
        occ_l = np.clip(arr[0], 0.0, 0.999)
        occ_b = np.clip(arr[1], 0.0, 0.999)
        builder._l_low = (2.0 * np.arctanh(occ_l)).astype(np.float32)
        builder._l_body = (2.0 * np.arctanh(occ_b)).astype(np.float32)
        if arr.shape[0] >= 4:
            builder._vis_conf = np.clip(arr[3], 0.0, 1.0).astype(np.float32)
        else:
            builder._vis_conf = np.where((occ_l > 0.0) | (occ_b > 0.0), 1.0, 0.5).astype(np.float32)
        builder._occ_dirty = True
        builder._esdf_dirty = True
        return builder.extract_bounded_obstacle_tubes(t_now=t_now)
    raise ValueError(f"Expected LocalEgoGridBuilder or (4, Nx, Ny) grid, got shape {arr.shape}.")


__all__ = [
    "EGO_GRID_CHANNELS",
    "EGO_GRID_NX",
    "EGO_GRID_NY",
    "EGO_GRID_RES_M",
    "EGO_GRID_X_MAX",
    "EGO_GRID_X_MIN",
    "EGO_GRID_Y_MAX",
    "EGO_GRID_Y_MIN",
    "EGO_INTENT_DIM",
    "EGO_INTENT_MODE_LOCAL_GOAL",
    "EGO_INTENT_MODE_VEL_HEADING",
    "ClusterSegment",
    "LocalEgoGridBuilder",
    "LocalEgoGridCfg",
    "compute_esdf_2d_np",
    "edt_2d_np",
    "extract_bounded_obstacle_tubes",
    "make_ego_intent_np",
    "sanitize_ego_intent_np",
]
