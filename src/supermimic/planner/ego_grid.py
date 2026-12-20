"""Pure-NumPy Ego-Centric 2.5D BEV Grid, Exact 2-Pass Parabolic Dual ESDF, & Bounded Clustering.

Strictly zero ``torch``, ``mjlab``, ``mujoco``, or ``scipy`` dependencies for onboard Unitree G1
PC2 (Orin NX) execution (``docs/EGO_VISION_FOOTSTEP_PLANNER_V2_DESIGN.md`` §3.1, §3.3, §3.4, §4.3.2).

Key contracts:
  * ``local_grid`` shape ``(6, 64, 64)`` float32 at ``resolution = 0.07 m/cell`` covering
    ``x in [-1.00, +3.48] m`` (``+X`` forward) and ``y in [-2.24, +2.24] m`` (``+Y`` left)
    pinned to touchdown stance frame ``F_stance_td`` intra-step and warped **once** per
    footstep upon ``StanceEstimate.stance_switched``.
  * Channels: ``[occ_low, occ_body, esdf_norm, vis_conf, vx_norm, vy_norm]`` with internal
    non-negative evidence ``L_low, L_body in [0.0, 4.0]``, ``occ = tanh(L / 2)``
    (``occ > 0.50 <=> L > ln(3)``), and normalized moving-obstacle velocities
    ``vx_norm, vy_norm = clip(v_td / EGO_VEL_NORM_MPS, -1, 1)`` (strictly ``0.0`` in
    static obstacles and free space).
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
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from supermimic.planner.types import (
    G1_LOW_OBS_HEIGHT_MAX,
    DynamicObstacleTube,
)

# ---------------------------------------------------------------------------
# Locked BEV Grid Constants (§3.3)
# ---------------------------------------------------------------------------

EGO_GRID_CHANNELS: int = 6
EGO_VEL_NORM_MPS: float = 1.20
EGO_GRID_NX: int = 64
EGO_GRID_NY: int = 64
EGO_GRID_RES_M: float = 0.07
EGO_GRID_X_MIN: float = -1.00
EGO_GRID_X_MAX: float = EGO_GRID_X_MIN + EGO_GRID_NX * EGO_GRID_RES_M  # +3.48 m
EGO_GRID_Y_MIN: float = -2.24
EGO_GRID_Y_MAX: float = EGO_GRID_Y_MIN + EGO_GRID_NY * EGO_GRID_RES_M  # +2.24 m

_LOG_ODDS_OCC_THRESH: float = float(math.log(3.0))  # tanh(L/2) > 0.5 <=> L > ln(3) ~ 1.0986123
_AZ_MID360_N: int = 72
_AZ_MID360_INV_SECTOR = np.float32(_AZ_MID360_N / (2.0 * math.pi))
_AZ_D435_N: int = 144
_AZ_D435_INV_SECTOR = np.float32(_AZ_D435_N / (2.0 * math.pi))
_AZ_MAX_N: int = max(_AZ_MID360_N, _AZ_D435_N)
_F32_PI = np.float32(math.pi)
_F32_INF = np.float32(np.inf)
_F32_ZERO = np.float32(0.0)
_F32_ONE = np.float32(1.0)
_F32_D_MIN_STEP = np.float32(0.065)
_F32_D_MIN_STEP_SQ = np.float32(0.065 * 0.065)
_F32_RAY_MIN_XY = np.float32(0.10)
_F32_HIT_MARGIN = np.float32(0.06)
_F32_MAX_CLEAR_D = np.float32(3.75)
_F32_EPS = np.float32(1e-5)


# ---------------------------------------------------------------------------
# Pure-NumPy Exact 2-Pass 1D Parabolic EDT & Signed ESDF (Zero SciPy)
# ---------------------------------------------------------------------------

_EDT_D2_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_EDT_I16_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}
_EDT_RES_SQRT_LUT: dict[float, np.ndarray] = {}
_EDT_I16_MAX_DIM: int = 90
_EDT_SQRT_LUT: np.ndarray = np.sqrt(
    np.arange(_EDT_I16_MAX_DIM * _EDT_I16_MAX_DIM * 2 + 1, dtype=np.float32),
    dtype=np.float32,
)
_EDT_TLS = threading.local()


def _get_res_sqrt_lut(res_use: float) -> np.ndarray:
    lut = _EDT_RES_SQRT_LUT.get(res_use)
    if lut is None:
        lut = (_EDT_SQRT_LUT * np.float32(res_use)).astype(np.float32, copy=False)
        _EDT_RES_SQRT_LUT[res_use] = lut
    return lut


def _get_edt_tables(n: int) -> tuple[np.ndarray, np.ndarray]:
    cached = _EDT_D2_CACHE.get(n)
    if cached is not None:
        return cached
    idx = np.arange(n, dtype=np.int32)
    d2 = ((idx[:, None] - idx[None, :]) ** 2).astype(np.float32)
    _EDT_D2_CACHE[n] = (idx, d2)
    return idx, d2


def _get_edt_tables_i16(n: int) -> tuple[np.ndarray, np.ndarray]:
    cached = _EDT_I16_CACHE.get(n)
    if cached is not None:
        return cached
    idx = np.arange(n, dtype=np.int16)
    d2 = ((idx[:, None].astype(np.int32) - idx[None, :].astype(np.int32)) ** 2).astype(np.int16)
    _EDT_I16_CACHE[n] = (idx, d2)
    return idx, d2


def _get_edt_i16_bufs(n0: int, n1: int) -> tuple[np.ndarray, np.ndarray]:
    cache = getattr(_EDT_TLS, "i16_bufs", None)
    if cache is None:
        cache = {}
        _EDT_TLS.i16_bufs = cache
    key = (n0, n1)
    pair = cache.get(key)
    if pair is None:
        pair = (
            np.empty((32, n0, n1), dtype=np.int16),
            np.empty((n0, n1), dtype=np.int16),
        )
        cache[key] = pair
    return pair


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


def _pass1_1d_binary_sq_i16(target_mask: np.ndarray, idx_a: np.ndarray) -> np.ndarray:
    """Exact 1D squared distance along axis 0 returning ``(K, N)`` int16 (for ``N <= 90``)."""
    n = int(idx_a.shape[0])
    neg_inf = np.int16(-2 * n - 4)
    pos_inf = np.int16(3 * n + 4)
    pos = np.where(target_mask, idx_a[:, None], neg_inf)
    left = np.maximum.accumulate(pos, axis=0)
    pos_r = np.where(target_mask[::-1, :], idx_a[::-1, None], pos_inf)
    right = np.minimum.accumulate(pos_r, axis=0)[::-1, :]
    d = np.minimum(idx_a[:, None] - left, right - idx_a[:, None])
    d *= d
    return np.ascontiguousarray(d.T)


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


def _pass2_parabolic_min_i16(
    g_kn: np.ndarray,
    d2_tbl: np.ndarray,
    act_k: np.ndarray,
) -> np.ndarray:
    """Exact int16 SIMD 2nd-pass parabolic lower-envelope min returning ``(N0, N1)`` int16."""
    k = int(act_k.size)
    n0 = int(g_kn.shape[1])
    n1 = int(d2_tbl.shape[1])
    buf, out = _get_edt_i16_bufs(n0, n1)
    dy_k = d2_tbl[act_k, :]
    chunk = 32
    c0 = min(chunk, k)
    np.add(g_kn[:c0, :, None], dy_k[:c0, None, :], out=buf[:c0])
    buf[:c0].min(axis=0, out=out)
    for s in range(c0, k, chunk):
        e = min(s + chunk, k)
        m = e - s
        np.add(g_kn[s:e, :, None], dy_k[s:e, None, :], out=buf[:m])
        np.minimum(out, buf[:m].min(axis=0), out=out)
    return out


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
    if not bool(target.any()):
        return np.full((nx, ny), np.inf, dtype=np.float32)
    if bool(target.all()):
        return np.zeros((nx, ny), dtype=np.float32)

    # Exact 4-boundary theorem: any target cell whose in-bounds 4-neighbors are all target
    # can never be the unique closest target cell to any free cell.
    deep_t = target.copy()
    deep_t[1:, :] &= target[:-1, :]
    deep_t[:-1, :] &= target[1:, :]
    deep_t[:, 1:] &= target[:, :-1]
    deep_t[:, :-1] &= target[:, 1:]
    bnd_target = target & (~deep_t)

    if nx <= _EDT_I16_MAX_DIM and ny <= _EDT_I16_MAX_DIM:
        idx_x16, d2_x16 = _get_edt_tables_i16(nx)
        idx_y16, d2_y16 = _get_edt_tables_i16(ny)
        act_cols = np.flatnonzero(bnd_target.any(axis=0))
        act_rows = np.flatnonzero(bnd_target.any(axis=1))
        if act_rows.size < act_cols.size:
            g_kn = _pass1_1d_binary_sq_i16(bnd_target[act_rows, :].T, idx_y16)
            d2 = _pass2_parabolic_min_i16(g_kn, d2_x16, act_rows).T
        else:
            g_kn = _pass1_1d_binary_sq_i16(bnd_target[:, act_cols], idx_x16)
            d2 = _pass2_parabolic_min_i16(g_kn, d2_y16, act_cols)
        out = _EDT_SQRT_LUT[d2]
        if sampling != 1.0:
            out = out * np.float32(sampling)
        else:
            out = out.copy()
        out[target] = _F32_ZERO
        return out

    idx_x, _ = _get_edt_tables(nx)
    _, d2_y = _get_edt_tables(ny)
    act_cols = np.flatnonzero(bnd_target.any(axis=0))
    g_pass1 = _pass1_1d_binary_sq(bnd_target[:, act_cols], idx_x)  # (nx, K_cols)
    d2 = _pass2_parabolic_min(g_pass1, d2_y, act_cols)

    out = np.sqrt(d2, dtype=np.float32)
    if sampling != 1.0:
        out *= np.float32(sampling)
    out[target] = _F32_ZERO
    return out


def _edt_ext_sq_i16(src: np.ndarray) -> np.ndarray:
    """Exterior squared distances. Copy the shared scratch result before a second EDT."""
    nx, ny = src.shape
    idx_x16, d2_x16 = _get_edt_tables_i16(nx)
    idx_y16, d2_y16 = _get_edt_tables_i16(ny)
    act_cols = np.flatnonzero(src.any(axis=0))
    act_rows = np.flatnonzero(src.any(axis=1))
    if act_rows.size < act_cols.size:
        g_kn = _pass1_1d_binary_sq_i16(src[act_rows, :].T, idx_y16)
        d2_ext = _pass2_parabolic_min_i16(g_kn, d2_x16, act_rows).T
    else:
        g_kn = _pass1_1d_binary_sq_i16(src[:, act_cols], idx_x16)
        d2_ext = _pass2_parabolic_min_i16(g_kn, d2_y16, act_cols)
    return d2_ext


@lru_cache(maxsize=4)
def _neighbor_table(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid indices ordered by squared radius through four cells, including the origin."""
    dx, dy = np.mgrid[-4:5, -4:5].reshape(2, -1)
    d2 = dx**2 + dy**2
    order = d2.argsort()[:np.count_nonzero(d2 <= 16)]
    cells = np.arange(nx * ny, dtype=np.int16)[:, None]
    x = cells // ny + dx[order]
    y = cells % ny + dy[order]
    valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
    return np.where(valid, x * ny + y, cells).astype(np.int16), d2[order]


def _finish_esdf_i16(d2_ext: np.ndarray, occ: np.ndarray, res_use: float) -> np.ndarray:
    """Exact signed distances. Sparse cylinders need only a local search inside the mask."""
    esdf = np.sqrt(d2_ext, dtype=np.float32, order="C")
    esdf *= np.float32(res_use)
    ids = np.flatnonzero(occ)
    if ids.size <= 256:
        neighbors, d2 = _neighbor_table(*occ.shape)
        occ_r = occ.ravel()
        esdf_r = esdf.ravel()
        esdf_r[ids] = -np.float32(res_use)
        deep_mask = occ_r[neighbors[ids, 1:5]].all(axis=1)
        if bool(deep_mask.any()):
            deep_ids = ids[deep_mask]
            nearest = occ_r[neighbors[deep_ids]].argmin(axis=1)
            if nearest.all():
                esdf_r[deep_ids] = -_get_res_sqrt_lut(res_use)[d2[nearest]]
                return esdf
        else:
            return esdf
    interior = edt_2d_np(occ, sampling=res_use)
    esdf[occ] = -interior[occ]
    return esdf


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
        occ = occ & (np.asarray(vis_conf, dtype=np.float32) > _F32_ZERO)
    res_use = float(resolution) if res_m is None else float(res_m)
    nx, ny = occ.shape
    if not bool(occ.any()):
        return np.full((nx, ny), float(empty_val), dtype=np.float32)
    if bool(occ.all()):
        return np.full((nx, ny), float(full_val), dtype=np.float32)

    if nx <= _EDT_I16_MAX_DIM and ny <= _EDT_I16_MAX_DIM:
        d2_ext = _edt_ext_sq_i16(occ)
        return _finish_esdf_i16(d2_ext, occ, res_use)

    res_f = np.float32(res_use)
    deep_occ = occ.copy()
    deep_occ[1:, :] &= occ[:-1, :]
    deep_occ[:-1, :] &= occ[1:, :]
    deep_occ[:, 1:] &= occ[:, :-1]
    deep_occ[:, :-1] &= occ[:, 1:]
    bnd_occ = occ & (~deep_occ)

    idx_x, _ = _get_edt_tables(nx)
    _, d2_y = _get_edt_tables(ny)
    act_cols = np.flatnonzero(bnd_occ.any(axis=0))
    g_ext = _pass1_1d_binary_sq(bnd_occ[:, act_cols], idx_x)
    d2_ext = _pass2_parabolic_min(g_ext, d2_y, act_cols)

    esdf = np.sqrt(d2_ext, dtype=np.float32) * res_f
    esdf[bnd_occ] = -res_f
    if bool(deep_occ.any()):
        dx, dy = np.nonzero(deep_occ)
        free_mask = ~occ
        free_cols = np.flatnonzero(free_mask.any(axis=0))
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
    azimuth_fold_clearing: bool = False

    # Bounded-radius BEV clustering & height assignment (§4.3.2)
    occ_binary_thresh: float = 0.50
    r_compact_max_m: float = 0.42
    aspect_wall_min: float = 2.50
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
    vel_min_net_disp_m: float = 0.08
    vel_min_net_speed_mps: float = 0.16
    sigma_v_static: float = 0.02
    sigma_v_dynamic: float = 0.06
    track_stale_timeout_s: float = 0.35
    scan_active_timeout_s: float = 0.25
    scan_bridge_1cell_gaps: bool = True

    # Frontier-expansion & near-field truncation gate + blind-cone vacated protection (P1-1)
    vel_frontier_gate: bool = True
    vel_frontier_min_new_cells: int = 2
    vel_frontier_min_new_frac: float = 0.15
    vel_frontier_cell_tol_m: float = 0.06
    vel_near_trunc_dist_m: float = 0.55
    vel_near_trunc_shrink_ratio: float = 0.70
    vacated_blind_cone_guard: bool = True
    mid360_low_blind_el_deg: float = 52.0
    d435_vacated_fov_margin_rad: float = 0.05
    d435_vacated_near_margin_m: float = 0.06

    # Low-dynamic blind-cone short-horizon kinematic extrapolation (P2-A; opt-in, default False)
    blind_coast_enable: bool = False
    blind_coast_max_s: float = 0.75
    blind_coast_min_clean_streak: int = 3
    blind_coast_max_speed_mps: float = 0.85
    blind_coast_use_area_radius: bool = True
    blind_coast_sigma_v: float = 0.06
    blind_coast_approach_only: bool = False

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
    move_streak: int = 0
    confirmed_moving: bool = False
    history_cells: list[np.ndarray] = field(default_factory=list)
    pos_hist: list[tuple[float, float, float]] = field(default_factory=list)
    ref_pts_xy: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float32))
    ref_num_cells: int = 0
    ref_center_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    vel_clean_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    radius_clean: float = 0.0
    peak_dyn_cells: int = 0
    was_confirmed_streak: int = 0
    clean_confirmed_streak: int = 0
    coast_active: bool = False
    coast_pos_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    coast_start_t: float = -math.inf
    coast_last_tick_t: float = -math.inf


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


def _bridge_1cell_gaps(mask: np.ndarray) -> np.ndarray:
    """Fill isolated 1-cell gaps strictly between opposite occupied neighbors (zero boundary dilation)."""
    out = mask.copy()
    out[1:-1, :] |= mask[:-2, :] & mask[2:, :]
    out[:, 1:-1] |= mask[:, :-2] & mask[:, 2:]
    out[1:-1, 1:-1] |= (mask[:-2, :-2] & mask[2:, 2:]) | (mask[:-2, 2:] & mask[2:, :-2])
    return out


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
        self._near_d435_flat: np.ndarray = self._near_d435_mask.reshape(-1)

        # Ray-clearing distance samples ds = 0.065 m (< 0.07 m cell size) out to 3.77 m
        self._ray_steps_m: np.ndarray = (np.arange(1, 59, dtype=np.float32) * np.float32(0.065))[None, :]
        # Reusable scratch buffers for ingest_sensor_scan (stay hot in L1 cache)
        self._az_body_lo: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._az_body_hi: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._az_body_stop: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._az_low_lo: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._az_low_hi: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._az_low_stop: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._buf_free_low: np.ndarray = np.zeros((nx, ny), dtype=bool)
        self._buf_free_body: np.ndarray = np.zeros((nx, ny), dtype=bool)
        self._buf_obs_vis: np.ndarray = np.zeros((nx, ny), dtype=bool)
        self._buf_roll_mov: np.ndarray = np.empty((nx, ny), dtype=bool)
        self._buf_roll_mov_tid: np.ndarray = np.empty((nx, ny), dtype=np.int32)
        self._buf_az_r2: np.ndarray = np.empty((nx, ny), dtype=np.float32)
        self._buf_az_ang: np.ndarray = np.empty((nx, ny), dtype=np.float32)
        self._buf_az_bins: np.ndarray = np.empty((nx, ny), dtype=np.int32)
        self._buf_az_tmp: np.ndarray = np.empty((nx, ny), dtype=np.float32)
        self._buf_az_b1: np.ndarray = np.empty((nx, ny), dtype=bool)
        self._buf_az_b2: np.ndarray = np.empty((nx, ny), dtype=bool)

        self._grid_layers: np.ndarray = np.zeros((5, nx, ny), dtype=np.float32)
        self._buf_grid_layers: np.ndarray = np.empty((5, nx, ny), dtype=np.float32)
        self._l_low: np.ndarray = self._grid_layers[0]
        self._l_body: np.ndarray = self._grid_layers[1]
        self._vis_conf: np.ndarray = self._grid_layers[2]
        self._vel_x: np.ndarray = self._grid_layers[3]
        self._vel_y: np.ndarray = self._grid_layers[4]
        self._occ_low: np.ndarray = np.zeros((nx, ny), dtype=np.float32)
        self._occ_body: np.ndarray = np.zeros((nx, ny), dtype=np.float32)
        self._esdf_low_union_m: np.ndarray = np.ones((nx, ny), dtype=np.float32)
        self._esdf_body_m: np.ndarray = np.ones((nx, ny), dtype=np.float32)
        self._local_grid: np.ndarray = np.zeros((EGO_GRID_CHANNELS, nx, ny), dtype=np.float32)
        self._local_grid[2].fill(1.0)

        self._occ_dirty: bool = False
        self._esdf_dirty: bool = False
        self._esdf_body_dirty: bool = False
        self._vel_dirty: bool = False
        self._grid_epoch: int = 0
        self._moving_epoch: int = 0
        self._static_esdf_cache: tuple[int, int, float, np.ndarray, np.ndarray] | None = None

        # 10 Hz velocity tracker state (in F_stance_td)
        self._moving_cells = np.zeros_like(self._vis_conf, dtype=bool)
        self._moving_tid: np.ndarray = np.zeros((nx, ny), dtype=np.int32)
        self._scan_layers: np.ndarray = np.zeros((8, nx, ny), dtype=bool)
        self._buf_scan_layers: np.ndarray = np.empty((8, nx, ny), dtype=bool)
        self._scan_mid360_low: np.ndarray = self._scan_layers[0]
        self._scan_mid360_body: np.ndarray = self._scan_layers[1]
        self._scan_d435_low: np.ndarray = self._scan_layers[2]
        self._scan_d435_body: np.ndarray = self._scan_layers[3]
        self._scan_mid360_free_low: np.ndarray = self._scan_layers[4]
        self._scan_mid360_free_body: np.ndarray = self._scan_layers[5]
        self._scan_d435_free_low: np.ndarray = self._scan_layers[6]
        self._scan_d435_free_body: np.ndarray = self._scan_layers[7]
        self._scan_mid360_age_s: float = math.inf
        self._scan_d435_age_s: float = math.inf
        self._last_mid360_origin: np.ndarray | None = None
        self._last_mid360_az_r_blind: np.ndarray | None = None
        self._last_mid360_az_yaw0: float = 0.0
        self._last_d435_origin: np.ndarray | None = None
        self._last_d435_fwd_xy: np.ndarray | None = None
        self._last_d435_cos_half_fov: float = 0.76
        self._last_d435_r_min_low: float = 0.40
        self._last_d435_r_max_low: float = 3.20
        self._newly_confirmed_history_cells: list[np.ndarray] = []
        self._tracks: list[_CentroidTrack] = []
        self._next_track_id: int = 1
        self._last_track_time: float | None = None
        self._cached_dyn_tubes: list[DynamicObstacleTube] = []
        self._last_dyn_track_time: float | None = None
        self._last_dyn_query_time: float | None = None
        self._last_ground_plane: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def reset(self) -> None:
        """Clear all occupancy evidence, visibility confidence, ESDFs, and velocity tracks."""
        self._grid_layers.fill(0.0)
        self._occ_low.fill(0.0)
        self._occ_body.fill(0.0)
        self._esdf_low_union_m.fill(1.0)
        self._esdf_body_m.fill(1.0)
        self._local_grid.fill(0.0)
        self._local_grid[2].fill(1.0)
        self._occ_dirty = False
        self._esdf_dirty = False
        self._esdf_body_dirty = False
        self._vel_dirty = False
        self._grid_epoch += 1
        self._moving_epoch += 1
        self._static_esdf_cache = None
        self._moving_cells.fill(False)
        self._moving_tid.fill(0)
        self._scan_layers.fill(False)
        self._scan_mid360_age_s = math.inf
        self._scan_d435_age_s = math.inf
        self._last_mid360_origin = None
        self._last_mid360_az_r_blind = None
        self._last_mid360_az_yaw0 = 0.0
        self._last_d435_origin = None
        self._last_d435_fwd_xy = None
        self._last_d435_cos_half_fov = 0.76
        self._last_d435_r_min_low = 0.40
        self._last_d435_r_max_low = 3.20
        self._newly_confirmed_history_cells.clear()
        self._tracks.clear()
        self._next_track_id = 1
        self._last_track_time = None
        self._cached_dyn_tubes.clear()
        self._last_dyn_track_time = None
        self._last_dyn_query_time = None
        self._last_ground_plane = (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ Properties

    def _sync_occ(self) -> None:
        if self._occ_dirty:
            np.tanh(0.5 * self._l_low, out=self._occ_low)
            np.tanh(0.5 * self._l_body, out=self._occ_body)
            self._occ_dirty = False
            self._esdf_dirty = True
            self._esdf_body_dirty = True
            self._grid_epoch += 1
            self._static_esdf_cache = None

    def _moving_prediction_key(self) -> float:
        """Compute the cache key without constructing the moving mask on a hit."""
        if (
            self._cached_dyn_tubes
            and self._last_dyn_query_time is not None
            and self._last_dyn_track_time is not None
            and (self._last_dyn_query_time - self._last_dyn_track_time) > 1e-6
        ):
            return float(self._last_dyn_query_time)
        return -1.0

    def _build_moving_mask(self, t_key: float) -> np.ndarray | None:
        """Build the active moving-cell exclusion mask for a cache miss."""
        if t_key == -1.0:
            return self._moving_cells if self._moving_cells.any() else None
        mov_mask = self._moving_cells.copy()
        half_cell = 0.5 * float(self.cfg.resolution)
        t_q = t_key
        max_dt = float(self.cfg.vel_track_period_s)
        for tb in self._cached_dyn_tubes:
            dt_p = min(max(0.0, t_q - float(tb.t0)), max_dt)
            px_p = np.float32(float(tb.pos_xy[0]) + float(tb.vel_xy[0]) * dt_p)
            py_p = np.float32(float(tb.pos_xy[1]) + float(tb.vel_xy[1]) * dt_p)
            r_pad = np.float32(float(tb.radius) + half_cell)
            dx_m = self._cell_x_1d - px_p
            dy_m = self._cell_y_1d - py_p
            mov_mask |= ((dx_m * dx_m)[:, None] + (dy_m * dy_m)[None, :]) <= (r_pad * r_pad)
        return mov_mask

    def _sync_grid_esdf(self) -> None:
        """Sync union ESDF, ``local_grid``, and pre-cache static dual ESDF via exact union-min EDT."""
        self._sync_occ()
        if not self._esdf_dirty:
            return
        nx, ny = int(self.cfg.nx), int(self.cfg.ny)
        res = float(self.cfg.resolution)
        thr = np.float32(self.cfg.occ_binary_thresh)
        vis_ok = self._vis_conf > _F32_ZERO
        occ_body_v = (self._occ_body > thr) & vis_ok
        occ_low_v = (self._occ_low > thr) & vis_ok
        occ_union_v = occ_body_v | occ_low_v

        if not bool(occ_union_v.any()):
            ones = np.full((nx, ny), 1.0, dtype=np.float32)
            self._esdf_low_union_m = ones
            self._esdf_body_m = ones.copy()
            self._esdf_body_dirty = False
            t_key = self._moving_prediction_key()
            self._static_esdf_cache = (self._grid_epoch, self._moving_epoch, t_key, ones, self._esdf_body_m)
        elif bool(occ_union_v.all()) or nx > _EDT_I16_MAX_DIM or ny > _EDT_I16_MAX_DIM:
            self._esdf_low_union_m = compute_esdf_2d_np(
                occ_union_v, resolution=res, empty_val=1.0, full_val=-0.5
            )
            if not bool((occ_low_v & (~occ_body_v)).any()):
                self._esdf_body_m = self._esdf_low_union_m.copy()
                self._esdf_body_dirty = False
            else:
                self._esdf_body_dirty = True
        else:
            # Exact Union-Min decomposition: occ_union = static_body U static_low_only U mov_occ.
            # Computes 1 full EDT (static_body) + 0-2 tiny mini-EDTs (low_only / mov_occ) and
            # pre-populates _static_esdf_cache so get_static_dual_esdf_m() hits O(1) cache!
            t_key = self._moving_prediction_key()
            mov_mask = self._build_moving_mask(t_key)
            mov_occ = (occ_union_v & mov_mask) if mov_mask is not None else None
            has_mv = mov_occ is not None and bool(mov_occ.any())
            if has_mv:
                not_mov = ~mov_mask  # type: ignore[operator]
                static_body = occ_body_v & not_mov
                static_low_only = occ_low_v & not_mov & (~static_body)
            else:
                static_body = occ_body_v
                static_low_only = occ_low_v & (~static_body)

            has_sb = bool(static_body.any())
            has_lo = bool(static_low_only.any())

            if has_sb:
                d2_sb_v = _edt_ext_sq_i16(static_body)
                d2_sb = d2_sb_v.copy() if (has_lo or has_mv) else d2_sb_v
                esdf_sb = _finish_esdf_i16(d2_sb, static_body, res)
            else:
                d2_sb = None
                esdf_sb = np.full((nx, ny), 1.0, dtype=np.float32)

            if has_lo:
                d2_lo = _edt_ext_sq_i16(static_low_only)
                d2_su = np.minimum(d2_sb, d2_lo) if d2_sb is not None else (d2_lo.copy() if has_mv else d2_lo)
                static_union = (static_body | static_low_only) if has_sb else static_low_only
                esdf_su = _finish_esdf_i16(d2_su, static_union, res)
            else:
                d2_su = d2_sb
                esdf_su = esdf_sb.copy()

            if has_mv:
                d2_mv = _edt_ext_sq_i16(mov_occ)  # type: ignore[arg-type]
                d2_u = np.minimum(d2_su, d2_mv) if d2_su is not None else d2_mv
                esdf_u = _finish_esdf_i16(d2_u, occ_union_v, res)
                self._esdf_low_union_m = esdf_u
                self._esdf_body_dirty = True
            else:
                self._esdf_low_union_m = esdf_su
                self._esdf_body_m = esdf_sb
                self._esdf_body_dirty = False

            self._static_esdf_cache = (self._grid_epoch, self._moving_epoch, t_key, esdf_su, esdf_sb)

        self._local_grid[0] = self._occ_low
        self._local_grid[1] = self._occ_body
        np.maximum(self._esdf_low_union_m, np.float32(-0.5), out=self._local_grid[2])
        np.minimum(self._local_grid[2], _F32_ONE, out=self._local_grid[2])
        self._local_grid[3] = self._vis_conf
        self._sync_vel_channels(occ_union_v)
        self._esdf_dirty = False

    def _sync_vel_channels(self, occ_union_v: np.ndarray | None = None) -> None:
        """Synchronize channels 4..5 (``vx_norm, vy_norm``) onto occupied observed cells."""
        if not (bool(self._moving_cells.any()) or bool(self._vel_x.any()) or bool(self._vel_y.any())):
            self._local_grid[4].fill(_F32_ZERO)
            self._local_grid[5].fill(_F32_ZERO)
            self._vel_dirty = False
            return
        if occ_union_v is None:
            thr = np.float32(self.cfg.occ_binary_thresh)
            vis_ok = self._vis_conf > _F32_ZERO
            occ_union_v = ((self._occ_low > thr) | (self._occ_body > thr)) & vis_ok
        np.multiply(self._vel_x, occ_union_v, out=self._local_grid[4])
        np.multiply(self._vel_y, occ_union_v, out=self._local_grid[5])
        t_key = self._moving_prediction_key()
        if t_key != -1.0 and self._cached_dyn_tubes:
            half_cell = 0.5 * float(self.cfg.resolution)
            max_dt = float(self.cfg.vel_track_period_s)
            inv_norm = 1.0 / EGO_VEL_NORM_MPS
            for tb in self._cached_dyn_tubes:
                dt_p = min(max(0.0, t_key - float(tb.t0)), max_dt)
                px_p = np.float32(float(tb.pos_xy[0]) + float(tb.vel_xy[0]) * dt_p)
                py_p = np.float32(float(tb.pos_xy[1]) + float(tb.vel_xy[1]) * dt_p)
                r_pad = np.float32(float(tb.radius) + half_cell)
                dx_m = self._cell_x_1d - px_p
                dy_m = self._cell_y_1d - py_p
                in_tb = (((dx_m * dx_m)[:, None] + (dy_m * dy_m)[None, :]) <= (r_pad * r_pad)) & occ_union_v
                if bool(in_tb.any()):
                    vx_n = np.float32(max(-1.0, min(1.0, float(tb.vel_xy[0]) * inv_norm)))
                    vy_n = np.float32(max(-1.0, min(1.0, float(tb.vel_xy[1]) * inv_norm)))
                    self._local_grid[4][in_tb] = vx_n
                    self._local_grid[5][in_tb] = vy_n
        self._vel_dirty = False

    def _sync_body_esdf(self) -> None:
        """Ensure both ``_esdf_low_union_m`` and ``_esdf_body_m`` are up to date."""
        self._sync_grid_esdf()
        if self._esdf_body_dirty:
            thr = np.float32(self.cfg.occ_binary_thresh)
            vis_ok = self._vis_conf > _F32_ZERO
            mask_body = (self._occ_body > thr) & vis_ok
            mask_low = (self._occ_low > thr) & vis_ok
            if not bool((mask_low & (~mask_body)).any()):
                self._esdf_body_m = self._esdf_low_union_m.copy()
            else:
                self._esdf_body_m = compute_esdf_2d_np(
                    mask_body, resolution=self.cfg.resolution, empty_val=1.0, full_val=-0.5
                )
            self._esdf_body_dirty = False

    def _sync_esdf_and_grid(self) -> None:
        """Backward-compatible helper syncing full dual ESDFs and ``local_grid``."""
        self._sync_body_esdf()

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
        self._sync_grid_esdf()
        return self._esdf_low_union_m

    @property
    def esdf_body_m(self) -> np.ndarray:
        self._sync_body_esdf()
        return self._esdf_body_m

    @property
    def esdf_norm(self) -> np.ndarray:
        self._sync_grid_esdf()
        return self._local_grid[2]

    @property
    def local_grid(self) -> np.ndarray:
        """Return ``(6, 64, 64) float32`` ``[occ_low, occ_body, esdf_norm, vis_conf, vx_norm, vy_norm]``."""
        self._sync_grid_esdf()
        if self._vel_dirty:
            self._sync_vel_channels()
        return self._local_grid

    def replace_evidence(self, low: np.ndarray, body: np.ndarray, confidence: np.ndarray) -> None:
        """Load fused log-odds and confidence from a batched grid backend."""
        self._l_low[:] = low
        self._l_body[:] = body
        self._vis_conf[:] = confidence
        self._occ_dirty = True
        self._esdf_dirty = True
        self._esdf_body_dirty = True
        self._vel_dirty = True
        self._grid_epoch += 1
        self._static_esdf_cache = None

    def record_scan_foreground(
        self, sensor: str, low_mask: np.ndarray, body_mask: np.ndarray
    ) -> None:
        """Record instantaneous single-frame foreground masks from an external scan backend."""
        stype = sensor.strip().lower()
        if stype in ("mid360", "lidar"):
            self._scan_mid360_low[:] = low_mask
            self._scan_mid360_body[:] = body_mask
            self._scan_mid360_age_s = 0.0
        else:
            self._scan_d435_low[:] = low_mask
            self._scan_d435_body[:] = body_mask
            self._scan_d435_age_s = 0.0

    def get_local_grid(self) -> np.ndarray:
        """Return ``(6, 64, 64) float32`` ``[occ_low, occ_body, esdf_norm, vis_conf, vx_norm, vy_norm]``."""
        return self.local_grid

    def get_dual_esdf_m(self) -> tuple[np.ndarray, np.ndarray]:
        """Return metric dual ESDFs ``(esdf_low_union_m, esdf_body_m)`` in meters."""
        self._sync_body_esdf()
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
            self._vel_x[stale] = 0.0
            self._vel_y[stale] = 0.0
        zero_vis = self._vis_conf <= 0.0
        if bool(
            np.any(
                ((self._l_low > 0.0) | (self._l_body > 0.0) | (self._vel_x != 0.0) | (self._vel_y != 0.0))
                & zero_vis
            )
        ):
            self._l_low[zero_vis] = 0.0
            self._l_body[zero_vis] = 0.0
            self._vel_x[zero_vis] = 0.0
            self._vel_y[zero_vis] = 0.0

    def decay(self, dt: float) -> None:
        """Exponentially decay visibility confidence (``tau_mem = 1.5 s``) and evict ``vis_conf < 0.15``."""
        dt_f = float(dt)
        if dt_f <= 0.0:
            return
        self._scan_mid360_age_s += dt_f
        self._scan_d435_age_s += dt_f
        factor = np.float32(math.exp(-dt_f / max(float(self.cfg.tau_mem), 1e-3)))
        self._vis_conf *= factor
        stale = (self._vis_conf > _F32_ZERO) & (self._vis_conf < np.float32(self.cfg.stale_vis_thresh))
        if stale.any():
            self._l_low[stale] = _F32_ZERO
            self._l_body[stale] = _F32_ZERO
            self._vis_conf[stale] = _F32_ZERO
            self._vel_x[stale] = _F32_ZERO
            self._vel_y[stale] = _F32_ZERO
        self._occ_dirty = True
        self._esdf_dirty = True
        self._esdf_body_dirty = True
        self._vel_dirty = True
        self._grid_epoch += 1
        self._static_esdf_cache = None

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
        src_safe = np.where(valid, ix_old * ny + iy_old, 0)

        np.take(self._grid_layers.reshape(5, -1), src_safe, axis=1, out=self._buf_grid_layers)
        self._buf_grid_layers *= valid
        self._grid_layers, self._buf_grid_layers = self._buf_grid_layers, self._grid_layers
        self._l_low = self._grid_layers[0]
        self._l_body = self._grid_layers[1]
        self._vis_conf = self._grid_layers[2]
        self._vel_x = self._grid_layers[3]
        self._vel_y = self._grid_layers[4]

        self._evict_stale_cells()
        has_vel = (self._vel_x != _F32_ZERO) | (self._vel_y != _F32_ZERO)
        if bool(has_vel.any()):
            vx_v = self._vel_x[has_vel]
            vy_v = self._vel_y[has_vel]
            c_f, s_f = np.float32(c), np.float32(s)
            self._vel_x[has_vel] = c_f * vx_v + s_f * vy_v
            self._vel_y[has_vel] = -s_f * vx_v + c_f * vy_v
        if bool(self._moving_cells.any()):
            np.take(self._moving_cells, src_safe, out=self._buf_roll_mov)
            self._buf_roll_mov &= valid
            self._buf_roll_mov &= self._vis_conf > np.float32(0.0)
            np.take(self._moving_tid, src_safe, out=self._buf_roll_mov_tid)
            self._buf_roll_mov_tid *= self._buf_roll_mov
            self._moving_cells, self._buf_roll_mov = self._buf_roll_mov, self._moving_cells
            self._moving_tid, self._buf_roll_mov_tid = self._buf_roll_mov_tid, self._moving_tid

        timeout = float(self.cfg.scan_active_timeout_s)
        if (self._scan_mid360_age_s <= timeout or self._scan_d435_age_s <= timeout) and bool(self._scan_layers.any()):
            np.take(self._scan_layers.reshape(8, -1), src_safe, axis=1, out=self._buf_scan_layers)
            self._buf_scan_layers &= valid
            self._scan_layers, self._buf_scan_layers = self._buf_scan_layers, self._scan_layers
            self._scan_mid360_low = self._scan_layers[0]
            self._scan_mid360_body = self._scan_layers[1]
            self._scan_d435_low = self._scan_layers[2]
            self._scan_d435_body = self._scan_layers[3]
            self._scan_mid360_free_low = self._scan_layers[4]
            self._scan_mid360_free_body = self._scan_layers[5]
            self._scan_d435_free_low = self._scan_layers[6]
            self._scan_d435_free_body = self._scan_layers[7]
        if self._last_mid360_origin is not None:
            mx_r = float(self._last_mid360_origin[0]) - dx
            my_r = float(self._last_mid360_origin[1]) - dy
            self._last_mid360_origin[0] = c * mx_r + s * my_r
            self._last_mid360_origin[1] = -s * mx_r + c * my_r
            self._last_mid360_az_yaw0 -= dpsi
        if self._last_d435_origin is not None:
            dx_r = float(self._last_d435_origin[0]) - dx
            dy_r = float(self._last_d435_origin[1]) - dy
            self._last_d435_origin[0] = c * dx_r + s * dy_r
            self._last_d435_origin[1] = -s * dx_r + c * dy_r
        if self._last_d435_fwd_xy is not None:
            fx_o, fy_o = float(self._last_d435_fwd_xy[0]), float(self._last_d435_fwd_xy[1])
            self._last_d435_fwd_xy[0] = c * fx_o + s * fy_o
            self._last_d435_fwd_xy[1] = -s * fx_o + c * fy_o
        self._newly_confirmed_history_cells.clear()
        self._occ_dirty = True
        self._esdf_dirty = True
        self._esdf_body_dirty = True
        self._vel_dirty = True
        self._grid_epoch += 1
        self._moving_epoch += 1
        self._static_esdf_cache = None

        # Transform active 10 Hz velocity-tracker tracks into NEW F_stance_td:
        # p_new = R_z(-dpsi) @ (p_old - dxy), v_new = R_z(-dpsi) @ v_old
        all_hc: list[np.ndarray] = []
        owners: list[tuple[_CentroidTrack, int]] = []
        c_f, s_f = np.float32(c), np.float32(s)
        dx_f, dy_f = np.float32(dx), np.float32(dy)
        for tr in self._tracks:
            px_r, py_r = tr.pos_xy.tolist()
            px_r -= dx
            py_r -= dy
            tr.pos_xy[0] = c * px_r + s * py_r
            tr.pos_xy[1] = -s * px_r + c * py_r
            vx_o, vy_o = tr.vel_xy.tolist()
            tr.vel_xy[0] = c * vx_o + s * vy_o
            tr.vel_xy[1] = -s * vx_o + c * vy_o
            if tr.pos_hist:
                tr.pos_hist = [
                    (ti, c * (pxi - dx) + s * (pyi - dy), -s * (pxi - dx) + c * (pyi - dy))
                    for ti, pxi, pyi in tr.pos_hist
                ]
            if tr.ref_pts_xy.shape[0] > 0:
                rx_p = tr.ref_pts_xy[:, 0] - dx_f
                ry_p = tr.ref_pts_xy[:, 1] - dy_f
                tr.ref_pts_xy = np.column_stack((c_f * rx_p + s_f * ry_p, -s_f * rx_p + c_f * ry_p)).astype(
                    np.float32, copy=False
                )
            rcx_r, rcy_r = tr.ref_center_xy.tolist()
            rcx_r -= dx
            rcy_r -= dy
            tr.ref_center_xy[0] = c * rcx_r + s * rcy_r
            tr.ref_center_xy[1] = -s * rcx_r + c * rcy_r
            vcx_o, vcy_o = tr.vel_clean_xy.tolist()
            tr.vel_clean_xy[0] = c * vcx_o + s * vcy_o
            tr.vel_clean_xy[1] = -s * vcx_o + c * vcy_o
            if tr.coast_active:
                cpx_r, cpy_r = tr.coast_pos_xy.tolist()
                cpx_r -= dx
                cpy_r -= dy
                tr.coast_pos_xy[0] = c * cpx_r + s * cpy_r
                tr.coast_pos_xy[1] = -s * cpx_r + c * cpy_r
            if tr.history_cells:
                for arr in tr.history_cells:
                    if arr.size:
                        all_hc.append(arr)
                        owners.append((tr, int(arr.shape[0])))
                tr.history_cells.clear()
        if all_hc:
            cat = all_hc[0] if len(all_hc) == 1 else np.concatenate(all_hc, axis=0)
            hx = self._cell_x_1d[cat[:, 0]] - np.float32(dx)
            hy = self._cell_y_1d[cat[:, 1]] - np.float32(dy)
            c_f, s_f = np.float32(c), np.float32(s)
            xmin_f, ymin_f = np.float32(self.cfg.x_min), np.float32(self.cfg.y_min)
            nix = np.floor((c_f * hx + s_f * hy - xmin_f) * inv_res).astype(np.int32)
            niy = np.floor((-s_f * hx + c_f * hy - ymin_f) * inv_res).astype(np.int32)
            ok = (nix >= 0) & (nix < nx) & (niy >= 0) & (niy < ny)
            warped = np.column_stack((nix, niy))
            off = 0
            for tr, cnt in owners:
                sl = ok[off : off + cnt]
                if bool(sl.any()):
                    tr.history_cells.append(warped[off : off + cnt][sl])
                off += cnt

        # Transform cached 10 Hz dynamic obstacle tubes into NEW F_stance_td as well
        if self._cached_dyn_tubes:
            transformed_dyn: list[DynamicObstacleTube] = []
            for tb in self._cached_dyn_tubes:
                px_r = float(tb.pos_xy[0]) - dx
                py_r = float(tb.pos_xy[1]) - dy
                vx_o, vy_o = float(tb.vel_xy[0]), float(tb.vel_xy[1])
                transformed_dyn.append(
                    DynamicObstacleTube(
                        pos_xy=np.array([c * px_r + s * py_r, -s * px_r + c * py_r], dtype=np.float64),
                        vel_xy=np.array([c * vx_o + s * vy_o, -s * vx_o + c * vy_o], dtype=np.float64),
                        radius=tb.radius,
                        sigma_v=tb.sigma_v,
                        t0=tb.t0,
                        height=tb.height,
                        obs_id=tb.obs_id,
                    )
                )
            self._cached_dyn_tubes = transformed_dyn

    # ------------------------------------------------------------------ Ground Compensation & Ray Ingestion (§3.3, §3.4)

    def z_ground_clear(self, r: float | np.ndarray) -> float | np.ndarray:
        """Distance-dependent ground-clearing threshold ``z_ground_clear(r) = 0.045 + 0.015 * r``."""
        if isinstance(r, np.ndarray):
            return np.float32(self.cfg.z_ground_clear_base) + np.float32(self.cfg.z_ground_clear_slope) * r
        return float(self.cfg.z_ground_clear_base + self.cfg.z_ground_clear_slope * float(r))

    @staticmethod
    def _solve_plane_3(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
        """Exact regularized 3x3 symmetric SPD plane fit via closed-form cofactors."""
        n = float(x.size)
        a00 = float(np.dot(x, x)) + 0.25
        a01 = float(np.dot(x, y))
        a11 = float(np.dot(y, y)) + 0.25
        a02 = float(x.sum())
        a12 = float(y.sum())
        a22 = n + 1.0
        b0 = float(np.dot(x, z))
        b1 = float(np.dot(y, z))
        b2 = float(z.sum())

        c00 = a11 * a22 - a12 * a12
        c01 = a12 * a02 - a01 * a22
        c02 = a01 * a12 - a11 * a02
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01

        det = a00 * c00 + a01 * c01 + a02 * c02
        if abs(det) <= 1e-12:
            return (0.0, 0.0, 0.0)
        inv_det = 1.0 / det
        a_c = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
        b_c = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
        c_c = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
        # Clamp within realistic +-4.5 deg DR/posture slope & +-3.5 cm Z offset
        if a_c < -0.08:
            a_c = -0.08
        elif a_c > 0.08:
            a_c = 0.08
        if b_c < -0.08:
            b_c = -0.08
        elif b_c > 0.08:
            b_c = 0.08
        if c_c < -0.035:
            c_c = -0.035
        elif c_c > 0.035:
            c_c = 0.035
        return (float(a_c), float(b_c), float(c_c))

    def _fit_near_ground_plane_xyz(
        self, hx: np.ndarray, hy: np.ndarray, hz: np.ndarray
    ) -> tuple[float, float, float]:
        """Lightweight 2-pass trimmed-LS ground tilt estimator on near-field ``r <= 2.5 m`` low hits."""
        min_pts = self.cfg.ground_fit_min_points
        n_in = int(hx.shape[0])
        if n_in < min_pts:
            return (0.0, 0.0, 0.0)
        # Fast pre-stride when raw hit count is huge (e.g. > 512) before computing r_sq, keeping >= 256 candidates
        max_r_sq = np.float32(self.cfg.ground_fit_max_range_m * self.cfg.ground_fit_max_range_m)
        cand_mask = (np.abs(hz) <= np.float32(0.16)) & ((hx * hx + hy * hy) <= max_r_sq)
        cand_idx = np.flatnonzero(cand_mask)
        n_cand = int(cand_idx.size)
        if n_cand < min_pts:
            return (0.0, 0.0, 0.0)

        if n_cand > 256:
            stride = (n_cand + 255) >> 8
            cand_idx = cand_idx[::stride]
        cx = hx[cand_idx]
        cy = hy[cand_idx]
        cz = hz[cand_idx]

        # Pass 1: exact 70th-percentile trim via fast sort (protects 0.12-0.18 m low boxes/steps)
        z_sorted = np.sort(cz)
        pos = 0.70 * float(z_sorted.size - 1)
        lo = int(pos)
        hi = lo + 1 if lo + 1 < z_sorted.size else lo
        z_cut = float(z_sorted[lo]) + (pos - lo) * (float(z_sorted[hi]) - float(z_sorted[lo])) + 0.025
        sub1_mask = cz <= np.float32(z_cut)
        n_sub1 = int(np.count_nonzero(sub1_mask))
        sub1_is_all = n_sub1 == cz.size or n_sub1 < min_pts
        if sub1_is_all:
            a1, b1, c1 = self._solve_plane_3(cx, cy, cz)
        else:
            a1, b1, c1 = self._solve_plane_3(cx[sub1_mask], cy[sub1_mask], cz[sub1_mask])

        res1 = np.abs(cz - (np.float32(a1) * cx + np.float32(b1) * cy + np.float32(c1)))
        inl_mask = res1 <= np.float32(0.025)
        n_inl = int(np.count_nonzero(inl_mask))
        if n_inl < min_pts:
            return (0.0, 0.0, 0.0)
        if n_inl == cz.size:
            return (a1, b1, c1) if sub1_is_all else self._solve_plane_3(cx, cy, cz)
        return self._solve_plane_3(cx[inl_mask], cy[inl_mask], cz[inl_mask])

    def _fit_near_ground_plane(self, hit_pts_td: np.ndarray) -> tuple[float, float, float]:
        """Lightweight 2-pass trimmed-LS ground tilt estimator on near-field ``r <= 2.5 m`` low hits."""
        if hit_pts_td.shape[0] < self.cfg.ground_fit_min_points:
            return (0.0, 0.0, 0.0)
        return self._fit_near_ground_plane_xyz(hit_pts_td[:, 0], hit_pts_td[:, 1], hit_pts_td[:, 2])

    def _azimuth_fold_ray_clear(
        self,
        ox: np.float32,
        oy: np.float32,
        oz: np.float32,
        px: np.ndarray,
        py: np.ndarray,
        pz: np.ndarray,
        hits: np.ndarray,
        low_ray_idx: np.ndarray | None,
        body_ray_idx: np.ndarray | None,
        free_low_mask: np.ndarray,
        free_body_mask: np.ndarray,
        *,
        is_mid360: bool = False,
    ) -> None:
        """Azimuth-folded 2.5D polar ray clearing (72 sectors Mid-360 / 144 sectors D435i, zero blind stripes)."""
        dx_r = px - ox
        dy_r = py - oy
        dz_r = pz - oz
        r_sq = dx_r * dx_r + dy_r * dy_r
        if float(r_sq.max()) <= 0.01:
            return
        r_len = np.sqrt(r_sq)

        n_az = _AZ_MID360_N if is_mid360 else _AZ_D435_N
        inv_sector = _AZ_MID360_INV_SECTOR if is_mid360 else _AZ_D435_INV_SECTOR
        max_bin = np.int32(n_az - 1)

        # Avoid copying 8 arrays when a few rays are <= 0.10 m; zero their d_end instead.
        has_short = float(r_sq.min()) <= 0.01
        rl_safe = np.maximum(r_len, _F32_RAY_MIN_XY) if has_short else r_len
        az = np.arctan2(dy_r, dx_r)
        az += _F32_PI
        az *= inv_sector
        bins = az.astype(np.int32)
        np.minimum(bins, max_bin, out=bins)

        d_end = np.where(
            hits,
            np.maximum(_F32_ZERO, r_len - _F32_HIT_MARGIN),
            np.minimum(r_len, _F32_MAX_CLEAR_D),
        )
        if has_short:
            d_end = np.where(r_sq > np.float32(0.01), d_end, _F32_ZERO)
        slope = dz_r / rl_safe

        z_base = np.float32(self.cfg.z_ground_clear_base)
        z_slope = np.float32(self.cfg.z_ground_clear_slope)
        z_low_max = np.float32(self.cfg.z_low_max)
        z_body_max = np.float32(self.cfg.z_body_max)

        body_lo = self._az_body_lo[:n_az]
        body_hi = self._az_body_hi[:n_az]
        body_stop = self._az_body_stop[:n_az]
        low_lo = self._az_low_lo[:n_az]
        low_hi = self._az_low_hi[:n_az]
        low_stop = self._az_low_stop[:n_az]
        body_hi.fill(_F32_ZERO)
        body_stop.fill(_F32_INF)
        low_lo.fill(_F32_INF)
        low_hi.fill(_F32_ZERO)
        low_stop.fill(_F32_INF)

        oz_f = float(oz)
        fast_body_lo = float(z_low_max) < oz_f <= float(z_body_max)
        if fast_body_lo:
            # Head/torso-mounted sensor fast path (0.22 < oz <= 1.55 m):
            # Every ray begins inside the body band at d_min_step and exits at z_low_max (down) or z_body_max (up).
            if float(slope.max()) < -1e-5:
                z_low_d = (z_low_max - oz) / slope
                b_hi = np.minimum(d_end, z_low_d)
                np.maximum.at(body_hi, bins, b_hi)
                l_lo_c = np.maximum(_F32_D_MIN_STEP, z_low_d)
                l_hi_c = np.minimum(d_end, (z_base - oz) / (slope - z_slope))
                ok_l = l_hi_c > l_lo_c
                if ok_l.any():
                    np.minimum.at(low_lo, bins, np.where(ok_l, l_lo_c, _F32_INF))
                    np.maximum.at(low_hi, bins, np.where(ok_l, l_hi_c, _F32_ZERO))
            else:
                b_hi = d_end.copy()
                down = slope < -_F32_EPS
                if down.any():
                    b_hi[down] = np.minimum(b_hi[down], (z_low_max - oz) / slope[down])
                up = slope > _F32_EPS
                if up.any():
                    b_hi[up] = np.minimum(b_hi[up], (z_body_max - oz) / slope[up])
                np.maximum.at(body_hi, bins, b_hi)
                low_idx = np.flatnonzero(down & (pz <= z_low_max))
                if low_idx.size > 0:
                    s_lc = slope[low_idx]
                    l_lo_c = np.maximum(_F32_D_MIN_STEP, (z_low_max - oz) / s_lc)
                    l_hi_c = np.minimum(d_end[low_idx], (z_base - oz) / (s_lc - z_slope))
                    ok_l = l_hi_c > l_lo_c
                    if ok_l.any():
                        lb = bins[low_idx]
                        np.minimum.at(low_lo, lb, np.where(ok_l, l_lo_c, _F32_INF))
                        np.maximum.at(low_hi, lb, np.where(ok_l, l_hi_c, _F32_ZERO))
        else:
            # General fallback for arbitrary sensor elevation oz <= z_low_max or oz > z_body_max.
            body_lo.fill(_F32_INF)
            down = slope < -_F32_EPS
            up = slope > _F32_EPS
            inv_sd = np.where(down, _F32_ONE / np.where(down, slope, np.float32(-1.0)), _F32_ZERO)
            inv_su = np.where(up, _F32_ONE / np.where(up, slope, _F32_ONE), _F32_ZERO)
            b_lo = np.where(
                down,
                np.maximum(_F32_D_MIN_STEP, (z_body_max - oz) * inv_sd),
                np.where(
                    up,
                    np.maximum(_F32_D_MIN_STEP, (z_low_max - oz) * inv_su),
                    np.where((oz > z_low_max) & (oz <= z_body_max), _F32_D_MIN_STEP, _F32_INF),
                ),
            )
            b_hi = np.where(
                down,
                np.minimum(d_end, (z_low_max - oz) * inv_sd),
                np.where(
                    up,
                    np.minimum(d_end, (z_body_max - oz) * inv_su),
                    np.where((oz > z_low_max) & (oz <= z_body_max), d_end, _F32_ZERO),
                ),
            )
            has_b = b_hi > b_lo
            if has_b.any():
                bb = bins[has_b]
                np.minimum.at(body_lo, bb, b_lo[has_b])
                np.maximum.at(body_hi, bb, b_hi[has_b])

            s_rel = slope - z_slope
            rel_d = s_rel < -_F32_EPS
            rel_u = s_rel > _F32_EPS
            inv_rd = np.where(rel_d, _F32_ONE / np.where(rel_d, s_rel, np.float32(-1.0)), _F32_ZERO)
            inv_ru = np.where(rel_u, _F32_ONE / np.where(rel_u, s_rel, _F32_ONE), _F32_ZERO)
            l_hi_clr = np.where(
                rel_d,
                (z_base - oz) * inv_rd,
                np.where(rel_u, _F32_INF, np.where(oz >= z_base, _F32_INF, _F32_ZERO)),
            )
            l_lo_clr = np.where(rel_u, np.maximum(_F32_D_MIN_STEP, (z_base - oz) * inv_ru), _F32_D_MIN_STEP)
            l_lo_top = np.where(
                down,
                np.maximum(_F32_D_MIN_STEP, (z_low_max - oz) * inv_sd),
                np.where(oz <= z_low_max, _F32_D_MIN_STEP, _F32_INF),
            )
            l_hi_top = np.where(up, (z_low_max - oz) * inv_su, _F32_INF)
            l_lo = np.maximum(l_lo_clr, l_lo_top)
            l_hi = np.minimum(d_end, np.minimum(l_hi_clr, l_hi_top))
            has_l = l_hi > l_lo
            if has_l.any():
                lb = bins[has_l]
                np.minimum.at(low_lo, lb, l_lo[has_l])
                np.maximum.at(low_hi, lb, l_hi[has_l])

        # Surface obstacle hits strictly cap clearing range within their respective height band
        # using already-computed per-ray bins & d_end (zero redundant arctan2/sqrt!).
        if body_ray_idx is not None:
            bi = body_ray_idx[r_sq[body_ray_idx] > np.float32(0.01)] if has_short else body_ray_idx
            if bi.size > 0:
                np.minimum.at(body_stop, bins[bi], d_end[bi])
                np.minimum(body_hi, body_stop, out=body_hi)
        if low_ray_idx is not None:
            li = low_ray_idx[r_sq[low_ray_idx] > np.float32(0.01)] if has_short else low_ray_idx
            if li.size > 0:
                np.minimum.at(low_stop, bins[li], d_end[li])
                np.minimum(low_hi, low_stop, out=low_hi)

        has_any_low = bool((low_hi > low_lo).any())
        has_any_body = bool((body_hi > (_F32_D_MIN_STEP if fast_body_lo else body_lo)).any())
        if not has_any_low and not has_any_body:
            return

        # Cell-centric 2.5D polar lookup using squared range (no per-cell sqrt, zero blind stripes!).
        cdx_1d = self._cell_x_1d - ox
        cdy_1d = self._cell_y_1d - oy
        cr_sq = self._buf_az_r2
        caz = self._buf_az_ang
        cbins = self._buf_az_bins
        buf_tmp = self._buf_az_tmp
        buf_b1 = self._buf_az_b1
        buf_b2 = self._buf_az_b2
        np.add((cdx_1d * cdx_1d)[:, None], (cdy_1d * cdy_1d)[None, :], out=cr_sq)
        np.arctan2(cdy_1d[None, :], cdx_1d[:, None], out=caz)
        caz += _F32_PI
        caz *= inv_sector
        np.copyto(cbins, caz, casting="unsafe")
        np.minimum(cbins, max_bin, out=cbins)

        if has_any_low:
            np.take(low_lo * low_lo, cbins, out=buf_tmp)
            np.greater_equal(cr_sq, buf_tmp, out=buf_b1)
            np.take(low_hi * low_hi, cbins, out=buf_tmp)
            np.less(cr_sq, buf_tmp, out=buf_b2)
            buf_b1 &= buf_b2
            free_low_mask |= buf_b1
        if has_any_body:
            if fast_body_lo:
                np.take(body_hi * body_hi, cbins, out=buf_tmp)
                np.less(cr_sq, buf_tmp, out=free_body_mask)
                np.greater_equal(cr_sq, _F32_D_MIN_STEP_SQ, out=buf_b1)
                free_body_mask &= buf_b1
            else:
                np.take(body_hi * body_hi, cbins, out=buf_tmp)
                np.less(cr_sq, buf_tmp, out=free_body_mask)
                np.take(body_lo * body_lo, cbins, out=buf_tmp)
                np.greater_equal(cr_sq, buf_tmp, out=buf_b1)
                free_body_mask &= buf_b1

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
        azimuth_fold_clearing: bool | None = None,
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
        azimuth_fold_clearing:
            Optional override for ``self.cfg.azimuth_fold_clearing``; when True on dense scans
            (``n_valid > 144``), uses 72-sector azimuth-folded 2.5D polar ray clearing.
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
        all_finite = bool(np.isfinite(pts).all())
        if all_finite and valid_mask is None:
            n_valid = n_in
            pts_v = pts
            hits = (
                np.ones(n_valid, dtype=bool)
                if hit_mask is None
                else np.asarray(hit_mask, dtype=bool).reshape(n_in)
            )
        else:
            if all_finite:
                finite_ok = np.asarray(valid_mask, dtype=bool).reshape(n_in)
            else:
                finite_ok = np.all(np.isfinite(pts), axis=1)
                if valid_mask is not None:
                    finite_ok = finite_ok & np.asarray(valid_mask, dtype=bool).reshape(n_in)
            n_valid = int(np.count_nonzero(finite_ok))
            if n_valid == 0:
                return
            if n_valid == n_in:
                pts_v = pts
                hits = (
                    np.ones(n_valid, dtype=bool)
                    if hit_mask is None
                    else np.asarray(hit_mask, dtype=bool).reshape(n_in)
                )
            else:
                pts_v = pts[finite_ok]
                hits = (
                    np.ones(n_valid, dtype=bool)
                    if hit_mask is None
                    else np.asarray(hit_mask, dtype=bool).reshape(n_in)[finite_ok]
                )

        # 1. Rotate from live F_stance by +dpsi_slip into pinned F_stance_td (§3.4.1)
        if abs(float(dpsi_slip)) > 1e-8:
            cs = np.float32(math.cos(float(dpsi_slip)))
            ss = np.float32(math.sin(float(dpsi_slip)))
            ox = cs * orig[0] - ss * orig[1]
            oy = ss * orig[0] + cs * orig[1]
            oz = orig[2]
            px = cs * pts_v[:, 0] - ss * pts_v[:, 1]
            py = ss * pts_v[:, 0] + cs * pts_v[:, 1]
            pz = pts_v[:, 2]
        else:
            ox, oy, oz = orig[0], orig[1], orig[2]
            px = pts_v[:, 0]
            py = pts_v[:, 1]
            pz = pts_v[:, 2]

        n_hits = int(np.count_nonzero(hits))
        hit_idx: np.ndarray | None = None
        hx: np.ndarray | None = None
        hy: np.ndarray | None = None
        hz: np.ndarray | None = None

        # 2. Near-field ground-plane tilt compensation (§3.3)
        if enable_ground_tilt_comp and n_hits > 0:
            if n_hits == n_valid:
                hx, hy, hz = px, py, pz
            else:
                hit_idx = np.flatnonzero(hits)
                hx = px[hit_idx]
                hy = py[hit_idx]
                hz = pz[hit_idx]
            ga, gb, gc = self._fit_near_ground_plane_xyz(hx, hy, hz)
            self._last_ground_plane = (ga, gb, gc)
            if abs(ga) > 1e-6 or abs(gb) > 1e-6 or abs(gc) > 1e-6:
                pz = pz - (np.float32(ga) * px + np.float32(gb) * py + np.float32(gc))
                oz = np.float32(float(oz) - (ga * float(ox) + gb * float(oy) + gc))
                hz = pz if hit_idx is None else pz[hit_idx]
        else:
            self._last_ground_plane = (0.0, 0.0, 0.0)

        nx, ny = int(self.cfg.nx), int(self.cfg.ny)
        x_min_f = np.float32(self.cfg.x_min)
        y_min_f = np.float32(self.cfg.y_min)
        inv_res = np.float32(1.0 / self.cfg.resolution)
        z_low_max = np.float32(self.cfg.z_low_max)
        z_body_max = np.float32(self.cfg.z_body_max)

        # 3. Classify hit endpoints into ground, low band [z_ground_clear(r), 0.22], body band (0.22, 1.55]
        low_u: np.ndarray | None = None
        low_c: np.ndarray | None = None
        body_u: np.ndarray | None = None
        body_c: np.ndarray | None = None
        low_ray_idx: np.ndarray | None = None
        body_ray_idx: np.ndarray | None = None
        free_low_mask = self._buf_free_low
        free_body_mask = self._buf_free_body
        obs_vis_mask = self._buf_obs_vis
        free_low_mask.fill(False)
        free_body_mask.fill(False)
        free_low_flat = free_low_mask.reshape(-1)
        free_body_flat = free_body_mask.reshape(-1)
        obs_vis_flat = obs_vis_mask.reshape(-1)

        if n_hits > 0:
            if hx is None or hy is None or hz is None:
                if n_hits == n_valid:
                    hx, hy, hz = px, py, pz
                else:
                    hit_idx = np.flatnonzero(hits)
                    hx = px[hit_idx]
                    hy = py[hit_idx]
                    hz = pz[hit_idx]
            h_ix = np.floor((hx - x_min_f) * inv_res).astype(np.int32)
            h_iy = np.floor((hy - y_min_f) * inv_res).astype(np.int32)
            in_b = (h_ix >= 0) & (h_ix < nx) & (h_iy >= 0) & (h_iy < ny)
            n_in_b = int(np.count_nonzero(in_b))
            if n_in_b > 0:
                if n_in_b == n_hits:
                    b_hx, b_hy, b_hz, b_ix, b_iy = hx, hy, hz, h_ix, h_iy
                    b_ray_idx = hit_idx  # None means identity 0..n_valid-1
                else:
                    in_b_sub = np.flatnonzero(in_b)
                    b_hx = hx[in_b_sub]
                    b_hy = hy[in_b_sub]
                    b_hz = hz[in_b_sub]
                    b_ix = h_ix[in_b_sub]
                    b_iy = h_iy[in_b_sub]
                    b_ray_idx = in_b_sub if hit_idx is None else hit_idx[in_b_sub]
                b_flat = b_ix * ny + b_iy

                r_hit = np.sqrt(b_hx * b_hx + b_hy * b_hy)
                z_clr_hit = self.z_ground_clear(r_hit)

                is_gnd = (b_hz >= np.float32(-0.20)) & (b_hz < z_clr_hit)
                is_low = (b_hz >= z_clr_hit) & (b_hz <= z_low_max)
                is_body = (b_hz > z_low_max) & (b_hz <= z_body_max)

                if is_gnd.any():
                    free_low_flat[b_flat[is_gnd]] = True
                if is_low.any():
                    lf = b_flat[is_low]
                    cnt_l = np.bincount(lf)
                    low_u = np.flatnonzero(cnt_l)
                    low_c = cnt_l[low_u]
                    low_ray_idx = np.flatnonzero(is_low) if b_ray_idx is None else b_ray_idx[is_low]
                if is_body.any():
                    bf = b_flat[is_body]
                    cnt_b = np.bincount(bf)
                    body_u = np.flatnonzero(cnt_b)
                    body_c = cnt_b[body_u]
                    body_ray_idx = np.flatnonzero(is_body) if b_ray_idx is None else b_ray_idx[is_body]

        # 4. Height-band-gated 3D Ray-Clearing (§3.4.2)
        use_az_fold = (
            self.cfg.azimuth_fold_clearing
            if azimuth_fold_clearing is None
            else bool(azimuth_fold_clearing)
        )
        if enable_ray_clearing and use_az_fold and n_valid > 144:
            self._azimuth_fold_ray_clear(
                ox,
                oy,
                oz,
                px,
                py,
                pz,
                hits,
                low_ray_idx,
                body_ray_idx,
                free_low_mask,
                free_body_mask,
                is_mid360=is_mid360,
            )
        elif enable_ray_clearing:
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
                            free_low_flat[fl_low] = True
                        if bool(np.any(pass_body)):
                            fl_body = c_flat[pass_body]
                            free_body_flat[fl_body] = True

        # Combine cleared free-space + obstacle hit cells into visibility confidence in one pass
        np.logical_or(free_low_mask, free_body_mask, out=obs_vis_mask)

        # Never subtract L_free on a cell that received an obstacle hit in the same band this scan
        if low_u is not None:
            obs_vis_flat[low_u] = True
            free_low_flat[low_u] = False
        if body_u is not None:
            obs_vis_flat[body_u] = True
            free_body_flat[body_u] = False

        l_free = np.float32(self.cfg.l_free)
        l_min_f = np.float32(self.cfg.l_min)
        nz_low = (self._l_low > l_min_f) & free_low_mask
        if nz_low.any():
            v_l = self._l_low[nz_low]
            v_l -= l_free
            np.maximum(v_l, l_min_f, out=v_l)
            self._l_low[nz_low] = v_l
        nz_body = (self._l_body > l_min_f) & free_body_mask
        if nz_body.any():
            v_b = self._l_body[nz_body]
            v_b -= l_free
            np.maximum(v_b, l_min_f, out=v_b)
            self._l_body[nz_body] = v_b

        # 5. Sensor & distance-adaptive positive log-odds hit accumulation (§3.3)
        l_max_f = np.float32(self.cfg.l_max)
        if is_mid360:
            l_hit_m = np.float32(self.cfg.l_hit_mid360)
            if low_u is not None:
                lf_band = self._l_low.reshape(-1)
                lf_band[low_u] = np.minimum(l_max_f, lf_band[low_u] + l_hit_m)
            if body_u is not None:
                bf_band = self._l_body.reshape(-1)
                bf_band[body_u] = np.minimum(l_max_f, bf_band[body_u] + l_hit_m)
        else:
            l_hit_nm = np.float32(self.cfg.l_hit_d435_near_multi)
            l_hit_sf = np.float32(self.cfg.l_hit_d435_single)
            near_flat = self._near_d435_flat
            if low_u is not None and low_c is not None:
                lf_band = self._l_low.reshape(-1)
                delta_l = np.where(near_flat[low_u] & (low_c >= 2), l_hit_nm, l_hit_sf)
                lf_band[low_u] = np.minimum(l_max_f, lf_band[low_u] + delta_l)
            if body_u is not None and body_c is not None:
                bf_band = self._l_body.reshape(-1)
                delta_b = np.where(near_flat[body_u] & (body_c >= 2), l_hit_nm, l_hit_sf)
                bf_band[body_u] = np.minimum(l_max_f, bf_band[body_u] + delta_b)

        if obs_vis_mask.any():
            self._vis_conf[obs_vis_mask] = _F32_ONE

        # Atomic per-sensor instantaneous single-frame foreground overwrite (no cross-frame accumulation)
        if is_mid360:
            scan_low_buf = self._scan_mid360_low
            scan_body_buf = self._scan_mid360_body
            self._scan_mid360_free_low[:] = free_low_mask
            self._scan_mid360_free_body[:] = free_body_mask
            self._scan_mid360_age_s = 0.0
            self._last_mid360_origin = np.array([float(ox), float(oy), float(oz)], dtype=np.float64)
            tan_bl = math.tan(math.radians(max(5.0, min(85.0, float(self.cfg.mid360_low_blind_el_deg)))))
            default_r_bl = max(0.25, (float(oz) - 0.14) / tan_bl + 0.04)
            az_r_bl = np.full(_AZ_MID360_N, default_r_bl, dtype=np.float32)
            dx_m = px - ox
            dy_m = py - oy
            r_xy_m = np.hypot(dx_m, dy_m)
            ok_m = r_xy_m > _F32_RAY_MIN_XY
            if bool(ok_m.any()):
                r_ok_m = r_xy_m[ok_m]
                down_slope = np.maximum(_F32_ZERO, (oz - pz[ok_m]) / r_ok_m)
                if int(r_ok_m.size) > 200:
                    az_m = np.arctan2(dy_m[ok_m], dx_m[ok_m]) + _F32_PI
                    bins_m = np.minimum(
                        (az_m * _AZ_MID360_INV_SECTOR).astype(np.int32), np.int32(_AZ_MID360_N - 1)
                    )
                    az_max_down = np.zeros(_AZ_MID360_N, dtype=np.float32)
                    np.maximum.at(az_max_down, bins_m, down_slope)
                    az_smooth = np.maximum(
                        az_max_down, np.maximum(np.roll(az_max_down, 1), np.roll(az_max_down, -1))
                    )
                    has_down = az_smooth > np.float32(0.05)
                    if bool(has_down.any()):
                        r_from_ray = (
                            np.maximum(
                                np.float32(0.20),
                                np.float32(max(0.0, float(oz) - 0.14))
                                / np.where(has_down, az_smooth, _F32_ONE),
                            )
                            + np.float32(0.04)
                        )
                        az_r_bl = np.where(has_down, r_from_ray, az_r_bl)
                else:
                    max_down = float(np.max(down_slope))
                    if max_down > 0.05:
                        az_r_bl.fill(np.float32(max(0.20, max(0.0, float(oz) - 0.14) / max_down)))
            self._last_mid360_az_r_blind = az_r_bl
            self._last_mid360_az_yaw0 = 0.0
        else:
            scan_low_buf = self._scan_d435_low
            scan_body_buf = self._scan_d435_body
            self._scan_d435_free_low[:] = free_low_mask
            self._scan_d435_free_body[:] = free_body_mask
            self._scan_d435_age_s = 0.0
            self._last_d435_origin = np.array([float(ox), float(oy), float(oz)], dtype=np.float64)
            dx_s = px - ox
            dy_s = py - oy
            r_xy_s = np.hypot(dx_s, dy_s)
            ok_r = r_xy_s > _F32_RAY_MIN_XY
            if bool(ok_r.any()):
                r_ok = r_xy_s[ok_r]
                inv_r = _F32_ONE / r_ok
                ux_m = float(np.mean(dx_s[ok_r] * inv_r))
                uy_m = float(np.mean(dy_s[ok_r] * inv_r))
                un = math.hypot(ux_m, uy_m)
                if un > 1e-4:
                    fx, fy = ux_m / un, uy_m / un
                    self._last_d435_fwd_xy = np.array([fx, fy], dtype=np.float64)
                    dots = (dx_s[ok_r] * np.float32(fx) + dy_s[ok_r] * np.float32(fy)) * inv_r
                    k_c = max(0, min(int(dots.size) - 1, int(dots.size) // 50))
                    min_cos = float(np.clip(np.partition(dots, k_c)[k_c], 0.725, 0.999))
                    half_ang = max(0.0, math.acos(min_cos) - float(self.cfg.d435_vacated_fov_margin_rad))
                    self._last_d435_cos_half_fov = float(math.cos(half_ang))
                low_r = ok_r & (pz <= z_low_max)
                if bool(low_r.any()):
                    r_lo = r_xy_s[low_r]
                    k_r = max(0, min(int(r_lo.size) - 1, int(r_lo.size) // 50))
                    r_min_est = float(np.partition(r_lo, k_r)[k_r])
                    self._last_d435_r_min_low = max(0.25, r_min_est) + float(self.cfg.d435_vacated_near_margin_m)
                    self._last_d435_r_max_low = min(3.35, float(np.max(r_lo)) - 0.05)
                else:
                    self._last_d435_r_min_low = 0.40
                    self._last_d435_r_max_low = 3.20
        scan_low_buf.fill(False)
        if low_u is not None:
            scan_low_buf.reshape(-1)[low_u] = True
        scan_body_buf.fill(False)
        if body_u is not None:
            scan_body_buf.reshape(-1)[body_u] = True

        self._occ_dirty = True
        self._esdf_dirty = True
        self._esdf_body_dirty = True
        self._grid_epoch += 1
        self._static_esdf_cache = None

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
        azimuth_fold_clearing: bool | None = None,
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
            azimuth_fold_clearing=azimuth_fold_clearing,
        )

    # ------------------------------------------------------------------ Bounded BEV Clustering & 10 Hz Velocity (§4.3.2)

    def _connected_components_8(self, occ_union: np.ndarray) -> list[np.ndarray]:
        """Fast pure-NumPy 8-connected components returning lists of ``(M, 2)`` ``(ix, iy)`` indices."""
        occ_coords = np.argwhere(occ_union)
        k_tot = int(occ_coords.shape[0])
        if k_tot == 0:
            return []

        cx_arr = occ_coords[:, 0].tolist()
        cy_arr = occ_coords[:, 1].tolist()
        pos_to_id = {(cx_arr[i], cy_arr[i]): i for i in range(k_tot)}

        visited = [False] * k_tot
        components: list[np.ndarray] = []
        nbr_offsets = (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        )
        pos_get = pos_to_id.get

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
                    nid = pos_get((ix0 + dx, iy0 + dy))
                    if nid is not None and not visited[nid]:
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
        self._newly_confirmed_history_cells.clear()
        # Prune expired tracks (coasting confirmed low tracks may stay alive up to blind_coast_max_s)
        if self._tracks:
            stale_lim = cfg.track_stale_timeout_s + 1e-6
            coast_on = bool(cfg.blind_coast_enable)
            coast_lim = max(cfg.track_stale_timeout_s, cfg.blind_coast_max_s) + 1e-6
            self._tracks = [
                tr
                for tr in self._tracks
                if (
                    (t_now - tr.last_t) <= stale_lim
                    or (
                        coast_on
                        and tr.coast_active
                        and tr.confirmed_moving
                        and tr.height <= G1_LOW_OBS_HEIGHT_MAX
                        and (t_now - tr.coast_start_t) <= coast_lim
                    )
                )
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
                    if tr.confirmed_moving and spd > cfg.vel_min_dynamic_mps:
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
                        confirmed_moving=False,
                        history_cells=(
                            [seg.cells.copy()] if (seg.cells is not None and seg.cells.size > 0) else []
                        ),
                        pos_hist=[(float(t_now), float(seg.pos_xy[0]), float(seg.pos_xy[1]))],
                        ref_pts_xy=self._cells_to_xy_f32(seg.cells),
                        ref_num_cells=int(seg.num_cells),
                        ref_center_xy=seg.pos_xy.copy(),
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
        t_gate = np.full(len(self._tracks), dist_gate, dtype=np.float64)
        use_pred_only = (t_streak >= cfg.vel_min_match_streak) & (t_spd > cfg.vel_min_dynamic_mps)
        if cfg.blind_coast_enable:
            for ti_c, tr_c in enumerate(self._tracks):
                if tr_c.coast_active:
                    vc = tr_c.vel_clean_xy if math.hypot(float(tr_c.vel_clean_xy[0]), float(tr_c.vel_clean_xy[1])) > cfg.vel_min_dynamic_mps else tr_c.vel_xy
                    dt_c_step = max(0.0, float(t_now) - tr_c.coast_last_tick_t)
                    t_pred[ti_c] = tr_c.coast_pos_xy + vc * dt_c_step
                    t_gate[ti_c] = min(0.45, dist_gate + 0.12 * max(0.0, float(t_now) - tr_c.coast_start_t))
                    if tr_c.radius_clean > 0.0:
                        t_rad[ti_c] = tr_c.radius_clean
                    use_pred_only[ti_c] = True
        dist_raw = np.hypot(s_xy[:, None, 0] - t_pos[None, :, 0], s_xy[:, None, 1] - t_pos[None, :, 1])
        dist_pred = np.hypot(s_xy[:, None, 0] - t_pred[None, :, 0], s_xy[:, None, 1] - t_pred[None, :, 1])
        # Confirmed moving tracks match by constant-velocity prediction (prevents crossing-cylinder ID swaps!)
        dist_eff = np.where(use_pred_only[None, :], dist_pred, np.minimum(dist_raw, dist_pred))
        valid_m = (
            (t_dt[None, :] > 1e-4)
            & (dist_eff < t_gate[None, :])
            & (np.abs(s_rad[:, None] - t_rad[None, :]) < cfg.vel_gate_dr_m)
        )
        si_arr, ti_arr = np.nonzero(valid_m)
        order = np.argsort(dist_eff[si_arr, ti_arr]) if si_arr.size > 0 else np.empty(0, dtype=np.int64)

        matched_segs: set[int] = set()
        matched_tracks: set[int] = set()
        alpha = float(cfg.vel_ema_alpha)
        frontier_tol_sq = np.float32(float(cfg.vel_frontier_cell_tol_m) ** 2)
        timeout = float(cfg.scan_active_timeout_s)
        mid_ok = self._scan_mid360_age_s <= timeout
        d435_ok = self._scan_d435_age_s <= timeout
        d435_orig = self._last_d435_origin if d435_ok else None
        mid_orig = self._last_mid360_origin if mid_ok else None

        for idx_o in order.tolist():
            s_idx = int(si_arr[idx_o])
            t_idx = int(ti_arr[idx_o])
            if s_idx in matched_segs or t_idx in matched_tracks:
                continue
            matched_segs.add(s_idx)
            matched_tracks.add(t_idx)
            seg = compact_segments[s_idx]
            tr = self._tracks[t_idx]
            was_confirmed = tr.confirmed_moving
            dt_tr = max(1e-3, float(t_now - tr.last_t))

            obs_seg_ok = True
            if cfg.blind_coast_enable and seg.height <= G1_LOW_OBS_HEIGHT_MAX:
                _, obs_seg_ok, _ = self._low_point_observability(
                    float(seg.pos_xy[0]), float(seg.pos_xy[1]), mid_ok, d435_ok
                )
            v_clean_spd = math.hypot(float(tr.vel_clean_xy[0]), float(tr.vel_clean_xy[1]))
            was_coasting = tr.coast_active
            tr.coast_active = False
            v_meas = (seg.pos_xy - tr.pos_xy) / dt_tr
            v_meas_spd = math.hypot(float(v_meas[0]), float(v_meas[1]))
            if v_meas_spd >= 0.10:
                if tr.move_streak == 0 or (
                    float(tr.vel_xy[0]) * float(v_meas[0]) + float(tr.vel_xy[1]) * float(v_meas[1]) > 0.0
                ):
                    tr.move_streak += 1
                else:
                    tr.move_streak = 1
            else:
                tr.move_streak = 0
            if tr.match_streak == 0:
                tr.vel_xy = v_meas.copy()
            elif was_coasting and v_clean_spd > cfg.vel_min_dynamic_mps:
                # Smoothly re-anchor velocity upon emerging from blind cone
                tr.vel_xy = (1.0 - alpha) * tr.vel_clean_xy + alpha * v_meas
            else:
                tr.vel_xy = (1.0 - alpha) * tr.vel_xy + alpha * v_meas
            tr.pos_xy = seg.pos_xy.copy()
            tr.radius = (1.0 - alpha) * tr.radius + alpha * seg.radius
            tr.height = seg.height
            tr.last_t = float(t_now)
            tr.match_streak += 1
            tr.pos_hist.append((float(t_now), float(seg.pos_xy[0]), float(seg.pos_xy[1])))
            if len(tr.pos_hist) > 6:
                del tr.pos_hist[:-6]

            spd = float(math.hypot(float(tr.vel_xy[0]), float(tr.vel_xy[1])))
            is_moving = False
            if tr.match_streak >= cfg.vel_min_match_streak and spd > cfg.vel_min_dynamic_mps:
                t0_h, p0_x, p0_y = tr.pos_hist[0]
                dt_w = float(t_now) - t0_h
                dx_n = float(seg.pos_xy[0]) - p0_x
                dy_n = float(seg.pos_xy[1]) - p0_y
                d_net = math.hypot(dx_n, dy_n)
                v_net = d_net / max(dt_w, 1e-3)
                align = (float(tr.vel_xy[0]) * dx_n + float(tr.vel_xy[1]) * dy_n) / max(1e-9, spd * d_net)
                if was_confirmed:
                    if d_net >= 0.055 and v_net >= 0.12 and align > 0.35:
                        is_moving = True
                elif (
                    tr.move_streak >= 2
                    and d_net >= cfg.vel_min_net_disp_m
                    and v_net >= cfg.vel_min_net_speed_mps
                    and align > 0.6
                ):
                    is_moving = True

            cur_pts: np.ndarray | None = None
            if is_moving and (not was_confirmed) and cfg.vel_frontier_gate and seg.cells is not None and seg.cells.size > 0:
                d_sens = math.inf
                if d435_orig is not None:
                    d_sens = min(
                        d_sens,
                        math.hypot(float(seg.pos_xy[0]) - float(d435_orig[0]), float(seg.pos_xy[1]) - float(d435_orig[1])),
                    )
                if mid_orig is not None:
                    d_sens = min(
                        d_sens,
                        math.hypot(float(seg.pos_xy[0]) - float(mid_orig[0]), float(seg.pos_xy[1]) - float(mid_orig[1])),
                    )
                if (
                    d_sens < float(cfg.vel_near_trunc_dist_m)
                    and tr.ref_num_cells >= 4
                    and int(seg.num_cells) <= float(cfg.vel_near_trunc_shrink_ratio) * float(tr.ref_num_cells)
                ):
                    is_moving = False
                else:
                    cur_pts = self._cells_to_xy_f32(seg.cells)
                    if tr.ref_pts_xy.shape[0] > 0:
                        dx_f = cur_pts[:, None, 0] - tr.ref_pts_xy[None, :, 0]
                        dy_f = cur_pts[:, None, 1] - tr.ref_pts_xy[None, :, 1]
                        is_new = (dx_f * dx_f + dy_f * dy_f).min(axis=1) > frontier_tol_sq
                    else:
                        is_new = np.ones(cur_pts.shape[0], dtype=bool)
                    n_cur = int(seg.num_cells)
                    n_new = int(np.count_nonzero(is_new))
                    frac_new = n_new / max(1, n_cur)
                    min_new = 1 if n_cur <= 4 else int(cfg.vel_frontier_min_new_cells)
                    if n_new < min_new or frac_new < float(cfg.vel_frontier_min_new_frac):
                        is_moving = False

            if is_moving:
                if spd > cfg.vel_max_dynamic_mps:
                    tr.vel_xy *= cfg.vel_max_dynamic_mps / spd
                if not tr.confirmed_moving:
                    tr.confirmed_moving = True
                    if tr.history_cells:
                        self._newly_confirmed_history_cells.extend(tr.history_cells)
                        tr.history_cells.clear()
                tr.was_confirmed_streak += 1
                v_now_spd = math.hypot(float(tr.vel_xy[0]), float(tr.vel_xy[1]))
                if (
                    cfg.blind_coast_enable
                    and seg.height <= G1_LOW_OBS_HEIGHT_MAX
                    and obs_seg_ok
                    and v_now_spd <= float(cfg.blind_coast_max_speed_mps)
                    and (
                        tr.peak_dyn_cells == 0
                        or int(seg.num_cells) >= 0.55 * float(tr.peak_dyn_cells)
                    )
                ):
                    tr.clean_confirmed_streak += 1
                    # Use multi-frame window velocity when available (5x less stance-switch jitter than 1-step EMA)
                    t0_h, p0_x, p0_y = tr.pos_hist[0]
                    dt_hw = float(t_now) - t0_h
                    if len(tr.pos_hist) >= 3 and dt_hw >= 0.18:
                        v_win = np.array(
                            [(float(seg.pos_xy[0]) - p0_x) / dt_hw, (float(seg.pos_xy[1]) - p0_y) / dt_hw],
                            dtype=np.float64,
                        )
                        if math.hypot(float(v_win[0]), float(v_win[1])) <= float(cfg.blind_coast_max_speed_mps):
                            if tr.clean_confirmed_streak == 1:
                                tr.vel_clean_xy = v_win
                            else:
                                tr.vel_clean_xy = 0.65 * tr.vel_clean_xy + 0.35 * v_win
                    elif tr.clean_confirmed_streak == 1:
                        tr.vel_clean_xy = tr.vel_xy.copy()
                    else:
                        tr.vel_clean_xy = 0.65 * tr.vel_clean_xy + 0.35 * tr.vel_xy
                    tr.radius_clean = float(tr.radius)
                    tr.peak_dyn_cells = max(tr.peak_dyn_cells, int(seg.num_cells))
                seg_to_vel[s_idx] = (tr.vel_xy.copy(), cfg.sigma_v_dynamic, tr.track_id)
            else:
                tr.confirmed_moving = False
                if tr.move_streak == 0:
                    if tr.was_confirmed_streak > 0:
                        tr.was_confirmed_streak -= 1
                    tr.clean_confirmed_streak = 0
                if seg.cells is not None and seg.cells.size > 0:
                    if was_confirmed:
                        tr.ref_pts_xy = self._cells_to_xy_f32(seg.cells) if cur_pts is None else cur_pts
                        tr.ref_num_cells = int(seg.num_cells)
                        tr.ref_center_xy = seg.pos_xy.copy()
                    elif (
                        tr.move_streak == 0
                        and math.hypot(
                            float(seg.pos_xy[0] - tr.ref_center_xy[0]),
                            float(seg.pos_xy[1] - tr.ref_center_xy[1]),
                        )
                        < 0.05
                    ):
                        pts_now = self._cells_to_xy_f32(seg.cells) if cur_pts is None else cur_pts
                        if tr.ref_pts_xy.shape[0] == 0:
                            tr.ref_pts_xy = pts_now
                        elif tr.ref_pts_xy.shape[0] < 32:
                            dx_m = pts_now[:, None, 0] - tr.ref_pts_xy[None, :, 0]
                            dy_m = pts_now[:, None, 1] - tr.ref_pts_xy[None, :, 1]
                            add = pts_now[(dx_m * dx_m + dy_m * dy_m).min(axis=1) > np.float32(0.04 * 0.04)]
                            if add.shape[0] > 0:
                                rem = 32 - int(tr.ref_pts_xy.shape[0])
                                tr.ref_pts_xy = np.vstack((tr.ref_pts_xy, add[:rem]))
                        tr.ref_num_cells = max(tr.ref_num_cells, int(seg.num_cells))
                if tr.move_streak >= 1 and tr.match_streak <= 5:
                    if seg.cells is not None and seg.cells.size > 0:
                        tr.history_cells.append(seg.cells.copy())
                        if len(tr.history_cells) > 5:
                            del tr.history_cells[:-5]
                else:
                    tr.history_cells.clear()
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
                    confirmed_moving=False,
                    history_cells=(
                        [seg.cells.copy()] if (seg.cells is not None and seg.cells.size > 0) else []
                    ),
                    pos_hist=[(float(t_now), float(seg.pos_xy[0]), float(seg.pos_xy[1]))],
                    ref_pts_xy=self._cells_to_xy_f32(seg.cells),
                    ref_num_cells=int(seg.num_cells),
                )
            )
            seg_to_vel[s_idx] = (np.zeros(2, dtype=np.float64), cfg.sigma_v_static, tid)

        return seg_to_vel

    def _cells_to_xy_f32(self, cells: np.ndarray | None) -> np.ndarray:
        """Convert ``(M, 2)`` integer cell indices into ``(M, 2) float32`` local cell centers."""
        if cells is None or cells.size == 0:
            return np.empty((0, 2), dtype=np.float32)
        out = np.empty((int(cells.shape[0]), 2), dtype=np.float32)
        out[:, 0] = self._cell_x_1d[cells[:, 0]]
        out[:, 1] = self._cell_y_1d[cells[:, 1]]
        return out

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
        self._cached_dyn_tubes.clear()
        self._last_dyn_track_time = None
        self._last_dyn_query_time = None
        self._moving_cells.fill(False)
        self._moving_tid.fill(0)
        self._vel_x.fill(_F32_ZERO)
        self._vel_y.fill(_F32_ZERO)
        self._vel_dirty = True
        self._moving_epoch += 1
        self._static_esdf_cache = None
        all_segments = self.extract_cluster_segments()
        if not all_segments:
            self._update_velocity_tracks_10hz([], float(t_now))
            return []

        compact_indices = [i for i, seg in enumerate(all_segments) if not seg.is_split_segment]
        compact_segs = [all_segments[i] for i in compact_indices]
        vel_map = self._update_velocity_tracks_10hz(compact_segs, float(t_now))
        self._newly_confirmed_history_cells.clear()
        compact_pos_to_local = {orig_i: loc_i for loc_i, orig_i in enumerate(compact_indices)}

        tubes: list[DynamicObstacleTube] = []
        split_id_base = 10000
        v_min_dyn = float(self.cfg.vel_min_dynamic_mps)
        inv_norm = 1.0 / EGO_VEL_NORM_MPS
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
            if seg.cells is not None and math.hypot(float(vel_xy[0]), float(vel_xy[1])) > v_min_dyn:
                ix_c, iy_c = seg.cells[:, 0], seg.cells[:, 1]
                self._moving_cells[ix_c, iy_c] = True
                self._moving_tid[ix_c, iy_c] = int(obs_id)
                self._vel_x[ix_c, iy_c] = np.float32(max(-1.0, min(1.0, float(vel_xy[0]) * inv_norm)))
                self._vel_y[ix_c, iy_c] = np.float32(max(-1.0, min(1.0, float(vel_xy[1]) * inv_norm)))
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

    def _build_vacated_observable_masks(
        self, mid_ok: bool, d435_ok: bool
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Build per-band sensor-observable masks so blind-cone cells are never wiped by vacated clearing."""
        if not self.cfg.vacated_blind_cone_guard:
            return None, None
        if self._last_mid360_origin is None and self._last_d435_origin is None:
            return None, None
        nx, ny = int(self.cfg.nx), int(self.cfg.ny)
        obs_low = np.zeros((nx, ny), dtype=bool)
        obs_body = np.zeros((nx, ny), dtype=bool)
        if mid_ok:
            obs_low |= self._scan_mid360_free_low
            obs_body |= self._scan_mid360_free_body
            if self._last_mid360_origin is not None:
                dx = self._cell_cx - np.float32(self._last_mid360_origin[0])
                dy = self._cell_cy - np.float32(self._last_mid360_origin[1])
                r2 = dx * dx + dy * dy
                if self._last_mid360_az_r_blind is not None:
                    c_az = np.arctan2(dy, dx) - np.float32(self._last_mid360_az_yaw0)
                    c_az = np.remainder(c_az + _F32_PI, np.float32(math.tau))
                    cbins = np.minimum(
                        (c_az * _AZ_MID360_INV_SECTOR).astype(np.int32), np.int32(_AZ_MID360_N - 1)
                    )
                    r_bl = self._last_mid360_az_r_blind[cbins]
                else:
                    r_bl = np.float32(0.85)
                obs_low |= (r2 >= r_bl * r_bl) & (r2 <= np.float32(4.8 * 4.8))
                obs_body |= (r2 >= np.float32(0.20 * 0.20)) & (r2 <= np.float32(4.8 * 4.8))
        if d435_ok:
            obs_low |= self._scan_d435_free_low
            obs_body |= self._scan_d435_free_body
            if self._last_d435_origin is not None and self._last_d435_fwd_xy is not None:
                dx = self._cell_cx - np.float32(self._last_d435_origin[0])
                dy = self._cell_cy - np.float32(self._last_d435_origin[1])
                r = np.hypot(dx, dy)
                dot = dx * np.float32(self._last_d435_fwd_xy[0]) + dy * np.float32(self._last_d435_fwd_xy[1])
                in_cone = dot >= r * np.float32(self._last_d435_cos_half_fov)
                obs_low |= in_cone & (r >= np.float32(self._last_d435_r_min_low)) & (
                    r <= np.float32(self._last_d435_r_max_low)
                )
                obs_body |= in_cone & (r >= np.float32(0.35)) & (r <= np.float32(3.35))
        return obs_low, obs_body

    def _clear_vacated_cells(
        self,
        vacated: np.ndarray,
        *,
        obs_low: np.ndarray | None = None,
        obs_body: np.ndarray | None = None,
    ) -> None:
        """Close vacated dynamic-obstacle trail cells in the static evidence layer (blind-cone safe)."""
        vac_low = vacated if obs_low is None else (vacated & obs_low)
        vac_body = vacated if obs_body is None else (vacated & obs_body)
        clr_low = (self._l_low > _F32_ZERO) & vac_low
        clr_body = (self._l_body > _F32_ZERO) & vac_body
        any_low = bool(clr_low.any())
        any_body = bool(clr_body.any())
        if any_low or any_body:
            if any_low:
                self._l_low[clr_low] = _F32_ZERO
            if any_body:
                self._l_body[clr_body] = _F32_ZERO
            self._occ_dirty = True
            self._esdf_dirty = True
            self._esdf_body_dirty = True
            self._grid_epoch += 1
            self._static_esdf_cache = None

    def _low_point_observability(
        self, px: float, py: float, mid_ok: bool, d435_ok: bool
    ) -> tuple[bool, bool, bool]:
        """O(1) scalar check: ``(in_grid, is_low_observable, actively_cleared_free)`` at ``(px, py)``."""
        nx, ny = int(self.cfg.nx), int(self.cfg.ny)
        ix = math.floor((px - float(self.cfg.x_min)) / float(self.cfg.resolution))
        iy = math.floor((py - float(self.cfg.y_min)) / float(self.cfg.resolution))
        if not (0 <= ix < nx and 0 <= iy < ny):
            return False, False, False
        if self._last_mid360_origin is None and self._last_d435_origin is None:
            return True, True, False
        act_free = (mid_ok and bool(self._scan_mid360_free_low[ix, iy])) or (
            d435_ok and bool(self._scan_d435_free_low[ix, iy])
        )
        if act_free:
            return True, True, True
        if mid_ok and self._last_mid360_origin is not None:
            dx = px - float(self._last_mid360_origin[0])
            dy = py - float(self._last_mid360_origin[1])
            r = math.hypot(dx, dy)
            if self._last_mid360_az_r_blind is not None:
                c_az = (math.atan2(dy, dx) - float(self._last_mid360_az_yaw0) + math.pi) % math.tau
                cbin = min(_AZ_MID360_N - 1, int(c_az * float(_AZ_MID360_INV_SECTOR)))
                r_bl = float(self._last_mid360_az_r_blind[cbin])
            else:
                r_bl = 0.85
            if r_bl <= r <= 4.8:
                return True, True, False
        if d435_ok and self._last_d435_origin is not None and self._last_d435_fwd_xy is not None:
            dx = px - float(self._last_d435_origin[0])
            dy = py - float(self._last_d435_origin[1])
            r = math.hypot(dx, dy)
            dot = dx * float(self._last_d435_fwd_xy[0]) + dy * float(self._last_d435_fwd_xy[1])
            if (
                dot >= r * float(self._last_d435_cos_half_fov)
                and float(self._last_d435_r_min_low) <= r <= float(self._last_d435_r_max_low)
            ):
                return True, True, False
        return True, False, False

    def _has_scan_near(self, scan_occ: np.ndarray | None, px: float, py: float, radius_m: float) -> bool:
        """Check if instantaneous ``scan_occ`` has any occupied cell within ``radius_m + res`` of ``(px, py)``."""
        if scan_occ is None:
            return False
        res = float(self.cfg.resolution)
        ix = math.floor((px - float(self.cfg.x_min)) / res)
        iy = math.floor((py - float(self.cfg.y_min)) / res)
        rad_c = max(1, math.ceil((radius_m + res) / res))
        x0, x1 = max(0, ix - rad_c), min(int(self.cfg.nx), ix + rad_c + 1)
        y0, y1 = max(0, iy - rad_c), min(int(self.cfg.ny), iy + rad_c + 1)
        return x0 < x1 and y0 < y1 and bool(scan_occ[x0:x1, y0:y1].any())

    def _coast_unmatched_low_tracks(
        self,
        t_f: float,
        active_tids: set[int],
        scan_occ: np.ndarray | None,
        mid_ok: bool,
        d435_ok: bool,
    ) -> list[DynamicObstacleTube]:
        """Short-horizon kinematic extrapolation strictly inside the low blind cone for clean confirmed tracks (P2-A)."""
        cfg = self.cfg
        if not cfg.blind_coast_enable or not self._tracks:
            return []
        out: list[DynamicObstacleTube] = []
        v_min = float(cfg.vel_min_dynamic_mps)
        v_max = float(cfg.blind_coast_max_speed_mps)
        max_s = float(cfg.blind_coast_max_s)
        min_clean = int(cfg.blind_coast_min_clean_streak)
        mid_orig = self._last_mid360_origin if mid_ok else None
        d435_orig = self._last_d435_origin if d435_ok else None
        for tr in self._tracks:
            if (
                tr.track_id in active_tids
                or (not tr.confirmed_moving)
                or tr.height > G1_LOW_OBS_HEIGHT_MAX
                or tr.clean_confirmed_streak < min_clean
            ):
                continue
            vc_spd = math.hypot(float(tr.vel_clean_xy[0]), float(tr.vel_clean_xy[1]))
            if not (v_min < vc_spd <= v_max):
                tr.coast_active = False
                continue
            v_use = tr.vel_clean_xy
            if tr.coast_active:
                start_t = tr.coast_start_t
                base_pos = tr.coast_pos_xy
                prev_tick_t = tr.coast_last_tick_t
            else:
                start_t = tr.last_t
                base_pos = tr.pos_xy
                prev_tick_t = tr.last_t
            dt_coast = max(0.0, t_f - start_t)
            if dt_coast > max_s + 1e-6:
                if tr.coast_active:
                    tr.coast_active = False
                    tr.confirmed_moving = False
                continue
            dt_step = max(0.0, t_f - prev_tick_t)
            p_pred = base_pos + v_use * dt_step
            in_grid, obs_ok, _ = self._low_point_observability(
                float(p_pred[0]), float(p_pred[1]), mid_ok, d435_ok
            )
            if not in_grid:
                if tr.coast_active:
                    tr.coast_active = False
                    tr.confirmed_moving = False
                continue
            r_base = tr.radius_clean if tr.radius_clean > 0.0 else tr.radius
            if cfg.blind_coast_use_area_radius and tr.peak_dyn_cells >= 2:
                res = float(cfg.resolution)
                r_area = math.sqrt(float(tr.peak_dyn_cells) * (res * res) / math.pi) + 0.02
                r_base = max(float(cfg.r_cluster_min_m), min(r_base, r_area))
            d_sens = math.inf
            if mid_orig is not None:
                d_sens = min(d_sens, math.hypot(float(p_pred[0]) - float(mid_orig[0]), float(p_pred[1]) - float(mid_orig[1])))
            if d435_orig is not None:
                d_sens = min(d_sens, math.hypot(float(p_pred[0]) - float(d435_orig[0]), float(p_pred[1]) - float(d435_orig[1])))
            if obs_ok:
                if tr.coast_active:
                    tr.coast_active = False
                    if not self._has_scan_near(scan_occ, float(p_pred[0]), float(p_pred[1]), r_base):
                        tr.confirmed_moving = False
                continue
            if mid_orig is not None:
                # Strictly near-field blind cone (reject far grid-edge noise)
                if d_sens > 1.25:
                    if tr.coast_active:
                        tr.coast_active = False
                    continue
                if cfg.blind_coast_approach_only and d_sens > 0.50:
                    rdx = float(p_pred[0]) - float(mid_orig[0])
                    rdy = float(p_pred[1]) - float(mid_orig[1])
                    if rdx * float(v_use[0]) + rdy * float(v_use[1]) >= 0.0:
                        if tr.coast_active:
                            tr.coast_active = False
                        continue
            if not tr.coast_active:
                tr.coast_active = True
                tr.coast_start_t = start_t
            tr.coast_pos_xy = p_pred
            tr.coast_last_tick_t = t_f
            out.append(
                DynamicObstacleTube(
                    pos_xy=p_pred.copy(),
                    vel_xy=v_use.copy(),
                    radius=float(min(r_base, float(cfg.r_compact_max_m))),
                    sigma_v=float(cfg.blind_coast_sigma_v),
                    t0=t_f,
                    height=float(tr.height),
                    obs_id=int(tr.track_id),
                )
            )
        return out

    def extract_dynamic_obstacle_tubes(self, *, t_now: float = 0.0) -> list[DynamicObstacleTube]:
        """10 Hz lightweight dynamic foreground tracker returning ONLY moving obstacle tubes.

        On intermediate frames (``0 <= t_now - _last_dyn_track_time < vel_track_period_s``),
        returns cached tubes in O(1) (``< 0.01 ms``). On 10 Hz ticks, extracts compact
        8-connected instantaneous foreground clusters (skipping walls/boxes without recursive
        PCA bisection), updates ``_update_velocity_tracks_10hz`` and ``_moving_cells``,
        clears vacated cells from the static memory layer, and emits only confirmed moving
        tubes (``|v| > cfg.vel_min_dynamic_mps``).
        """
        t_f = float(t_now)
        cfg = self.cfg
        if (
            self._last_dyn_track_time is not None
            and 0.0 <= (t_f - self._last_dyn_track_time) < (cfg.vel_track_period_s - 1e-6)
        ):
            self._last_dyn_query_time = t_f
            if self._cached_dyn_tubes:
                self._vel_dirty = True
            return list(self._cached_dyn_tubes)

        self._last_dyn_track_time = t_f
        self._last_dyn_query_time = t_f
        has_prev_mov = bool(self._moving_cells.any())
        prev_moving = self._moving_cells.copy()
        prev_tid = self._moving_tid.copy() if has_prev_mov else None
        self._moving_cells.fill(False)
        self._moving_tid.fill(0)
        self._vel_x.fill(_F32_ZERO)
        self._vel_y.fill(_F32_ZERO)
        self._vel_dirty = True
        self._moving_epoch += 1
        self._static_esdf_cache = None
        self._sync_occ()

        thr = np.float32(cfg.occ_binary_thresh)
        vis_ok = self._vis_conf > np.float32(0.0)
        occ_low_bin = (self._occ_low > thr) & vis_ok
        occ_body_bin = (self._occ_body > thr) & vis_ok
        occ_union = occ_low_bin | occ_body_bin

        timeout = float(cfg.scan_active_timeout_s)
        mid_ok = self._scan_mid360_age_s <= timeout
        d435_ok = self._scan_d435_age_s <= timeout
        if mid_ok and d435_ok:
            scan_low = self._scan_mid360_low | self._scan_d435_low
            scan_body = self._scan_mid360_body | self._scan_d435_body
        elif mid_ok:
            scan_low = self._scan_mid360_low
            scan_body = self._scan_mid360_body
        elif d435_ok:
            scan_low = self._scan_d435_low
            scan_body = self._scan_d435_body
        else:
            scan_low = None
            scan_body = None
        scan_occ = ((scan_low | scan_body) & occ_union) if (scan_low is not None and scan_body is not None) else None

        if scan_occ is None or not bool(np.any(scan_occ)):
            self._update_velocity_tracks_10hz([], t_f)
            coasted = self._coast_unmatched_low_tracks(t_f, set(), None, mid_ok, d435_ok)
            self._cached_dyn_tubes = coasted
            if bool(prev_moving.any()):
                vac_trail = np.zeros_like(prev_moving)
                vac_vanished = prev_moving
                if prev_tid is not None and coasted:
                    still_active = np.zeros_like(prev_moving)
                    for tb in coasted:
                        still_active |= prev_tid == int(tb.obs_id)
                    still_active &= prev_moving
                    vac_trail |= still_active
                    vac_vanished = prev_moving & (~still_active)
                if bool(vac_trail.any()):
                    self._clear_vacated_cells(vac_trail)
                if bool(vac_vanished.any()):
                    obs_l, obs_b = self._build_vacated_observable_masks(mid_ok, d435_ok)
                    self._clear_vacated_cells(vac_vanished, obs_low=obs_l, obs_body=obs_b)
            return list(self._cached_dyn_tubes)

        scan_body_bin = scan_body & occ_body_bin  # type: ignore[operator]
        use_bridge = bool(cfg.scan_bridge_1cell_gaps)
        if use_bridge:
            low_only = scan_occ & (~scan_body_bin)
            bridged_low = _bridge_1cell_gaps(low_only) & (~low_only)
            # Never bridge into or 8-adjacent to body-band cells (prevents welding tall & low obstacles).
            if bool(scan_body_bin.any()) and bool(bridged_low.any()):
                body_dil = scan_body_bin.copy()
                body_dil[1:, :] |= scan_body_bin[:-1, :]
                body_dil[:-1, :] |= scan_body_bin[1:, :]
                body_dil[:, 1:] |= body_dil[:, :-1]
                body_dil[:, :-1] |= body_dil[:, 1:]
                bridged_low &= ~body_dil
            scan_work = scan_occ | bridged_low
        else:
            scan_work = scan_occ
        comps = self._connected_components_8(scan_work)
        res = float(cfg.resolution)
        half_cell = 0.5 * res
        max_span_m = 2.0 * float(cfg.r_compact_max_m) + res
        max_span_cells = max_span_m / max(res, 1e-6)
        max_compact_cells = math.ceil((2.0 * float(cfg.r_compact_max_m) / max(res, 1e-6) + 2.0) ** 2)
        reg = (0.75 * res) ** 2

        compact_segs: list[ClusterSegment] = []
        for comp_ij in comps:
            real_ij = comp_ij[scan_occ[comp_ij[:, 0], comp_ij[:, 1]]] if use_bridge else comp_ij
            n_comp = int(real_ij.shape[0])
            if n_comp < 2:
                continue

            # Immediate O(1) static wall/box rejection by cell count & bbox span (zero PCA bisection!).
            if n_comp > max_compact_cells:
                continue
            ix_col = real_ij[:, 0]
            iy_col = real_ij[:, 1]
            if (
                int(ix_col.max()) - int(ix_col.min()) > max_span_cells
                or int(iy_col.max()) - int(iy_col.min()) > max_span_cells
            ):
                continue

            xs = self._cell_x_1d[ix_col].astype(np.float64)
            ys = self._cell_y_1d[iy_col].astype(np.float64)
            cx = float(np.mean(xs))
            cy = float(np.mean(ys))
            dx_c = xs - cx
            dy_c = ys - cy
            r_max = float(np.max(np.hypot(dx_c, dy_c)))
            r_circum = r_max + half_cell
            if r_circum > cfg.r_compact_max_m:
                continue

            if r_circum > cfg.r_split_max_m:
                inv_n = 1.0 / float(n_comp)
                cov00 = float(np.dot(dx_c, dx_c)) * inv_n
                cov01 = float(np.dot(dx_c, dy_c)) * inv_n
                cov11 = float(np.dot(dy_c, dy_c)) * inv_n
                tr = cov00 + cov11
                disc = math.sqrt(max(0.0, 0.25 * (cov00 - cov11) ** 2 + cov01 * cov01))
                lam_max = max(0.0, 0.5 * tr + disc)
                lam_min = max(0.0, 0.5 * tr - disc)
                aspect = math.sqrt((lam_max + reg) / (lam_min + reg))
                if aspect >= cfg.aspect_wall_min:
                    continue

            h_val = (
                cfg.body_obs_cluster_height
                if bool(np.any(scan_body_bin[ix_col, iy_col]))
                else cfg.low_obs_cluster_height
            )
            rad = float(np.clip(r_circum, cfg.r_cluster_min_m, cfg.r_compact_max_m))
            compact_segs.append(
                ClusterSegment(
                    pos_xy=np.array([cx, cy], dtype=np.float64),
                    radius=rad,
                    height=float(h_val),
                    is_split_segment=False,
                    num_cells=n_comp,
                    cells=real_ij.copy(),
                )
            )

        vel_map = self._update_velocity_tracks_10hz(compact_segs, t_f)
        dyn_tubes: list[DynamicObstacleTube] = []
        v_min_dyn = float(cfg.vel_min_dynamic_mps)
        inv_norm = 1.0 / EGO_VEL_NORM_MPS
        for s_idx, seg in enumerate(compact_segs):
            v_entry = vel_map.get(s_idx)
            if v_entry is None:
                continue
            vel_xy, sigma_v, obs_id = v_entry
            if math.hypot(float(vel_xy[0]), float(vel_xy[1])) <= v_min_dyn:
                continue
            if seg.cells is not None:
                ix_c, iy_c = seg.cells[:, 0], seg.cells[:, 1]
                self._moving_cells[ix_c, iy_c] = True
                self._moving_tid[ix_c, iy_c] = int(obs_id)
                self._vel_x[ix_c, iy_c] = np.float32(max(-1.0, min(1.0, float(vel_xy[0]) * inv_norm)))
                self._vel_y[ix_c, iy_c] = np.float32(max(-1.0, min(1.0, float(vel_xy[1]) * inv_norm)))
            dyn_tubes.append(
                DynamicObstacleTube(
                    pos_xy=seg.pos_xy.copy(),
                    vel_xy=vel_xy.copy(),
                    radius=float(seg.radius),
                    sigma_v=float(sigma_v),
                    t0=t_f,
                    height=float(seg.height),
                    obs_id=int(obs_id),
                )
            )

        active_tids = {int(tb.obs_id) for tb in dyn_tubes}
        if cfg.blind_coast_enable:
            dyn_tubes.extend(self._coast_unmatched_low_tracks(t_f, active_tids, scan_occ, mid_ok, d435_ok))

        vac_trail = np.zeros_like(prev_moving)
        if self._newly_confirmed_history_cells:
            for hc in self._newly_confirmed_history_cells:
                vac_trail[hc[:, 0], hc[:, 1]] = True
            self._newly_confirmed_history_cells.clear()
        vac_vanished = prev_moving
        if has_prev_mov and prev_tid is not None and dyn_tubes:
            still_active = np.zeros_like(prev_moving)
            for tb in dyn_tubes:
                still_active |= prev_tid == int(tb.obs_id)
            still_active &= prev_moving
            vac_trail |= still_active
            vac_vanished = prev_moving & (~still_active)
        if bool(vac_trail.any()):
            vac_trail &= ~scan_occ
            if bool(vac_trail.any()):
                self._clear_vacated_cells(vac_trail)
        if bool(vac_vanished.any()):
            vac_vanished &= ~scan_occ
            if bool(vac_vanished.any()):
                obs_l, obs_b = self._build_vacated_observable_masks(mid_ok, d435_ok)
                self._clear_vacated_cells(vac_vanished, obs_low=obs_l, obs_body=obs_b)

        self._cached_dyn_tubes = dyn_tubes
        return list(self._cached_dyn_tubes)


    def get_static_dual_esdf_m(self) -> tuple[np.ndarray, np.ndarray]:
        """Exclude only cells owned by confirmed moving segments (epoch-cached, union-min EDT)."""
        self._sync_occ()
        t_key = self._moving_prediction_key()
        cached = self._static_esdf_cache
        if cached is not None and cached[0] == self._grid_epoch and cached[1] == self._moving_epoch and cached[2] == t_key:
            return cached[3], cached[4]

        mov_mask = self._build_moving_mask(t_key)
        if mov_mask is None:
            esdf_u, esdf_b = self.get_dual_esdf_m()
            self._static_esdf_cache = (self._grid_epoch, self._moving_epoch, t_key, esdf_u, esdf_b)
            return esdf_u, esdf_b

        thr = np.float32(self.cfg.occ_binary_thresh)
        vis_ok = self._vis_conf > _F32_ZERO
        occ_body_v = (self._occ_body > thr) & vis_ok
        occ_low_v = (self._occ_low > thr) & vis_ok
        occ_union_v = occ_body_v | occ_low_v

        if not bool((occ_union_v & mov_mask).any()):
            esdf_u, esdf_b = self.get_dual_esdf_m()
            self._static_esdf_cache = (self._grid_epoch, self._moving_epoch, t_key, esdf_u, esdf_b)
            return esdf_u, esdf_b

        not_mov = ~mov_mask
        static_body = occ_body_v & not_mov
        static_low_only = occ_low_v & not_mov & (~static_body)
        nx, ny = int(self.cfg.nx), int(self.cfg.ny)
        res = float(self.cfg.resolution)
        has_sb = bool(static_body.any())
        has_lo = bool(static_low_only.any())

        if not has_sb and not has_lo:
            ones = np.full((nx, ny), 1.0, dtype=np.float32)
            esdf_u, esdf_b = ones, ones.copy()
        elif nx <= _EDT_I16_MAX_DIM and ny <= _EDT_I16_MAX_DIM and not bool((static_body | static_low_only).all()):
            if has_sb:
                d2_sb_v = _edt_ext_sq_i16(static_body)
                d2_sb = d2_sb_v.copy() if has_lo else d2_sb_v
                esdf_b = _finish_esdf_i16(d2_sb, static_body, res)
            else:
                d2_sb = None
                esdf_b = np.full((nx, ny), 1.0, dtype=np.float32)
            if has_lo:
                d2_lo = _edt_ext_sq_i16(static_low_only)
                d2_su = np.minimum(d2_sb, d2_lo) if d2_sb is not None else d2_lo
                static_union = (static_body | static_low_only) if has_sb else static_low_only
                esdf_u = _finish_esdf_i16(d2_su, static_union, res)
            else:
                esdf_u = esdf_b.copy()
        else:
            union = static_body | static_low_only
            esdf_u = compute_esdf_2d_np(union, resolution=res)
            esdf_b = esdf_u.copy() if not has_lo else compute_esdf_2d_np(static_body, resolution=res)

        self._static_esdf_cache = (self._grid_epoch, self._moving_epoch, t_key, esdf_u, esdf_b)
        return esdf_u, esdf_b


def extract_bounded_obstacle_tubes(
    grid_or_builder: LocalEgoGridBuilder | np.ndarray,
    *,
    t_now: float = 0.0,
    cfg: LocalEgoGridCfg | None = None,
) -> list[DynamicObstacleTube]:
    """Extract bounded-radius :class:`DynamicObstacleTube` list in ``F_stance_td`` from a builder or ``(6, 64, 64)`` grid."""
    if isinstance(grid_or_builder, LocalEgoGridBuilder):
        return grid_or_builder.extract_bounded_obstacle_tubes(t_now=t_now)

    arr = np.asarray(grid_or_builder, dtype=np.float32)
    builder = LocalEgoGridBuilder(cfg)
    if arr.ndim == 3 and arr.shape[0] >= 2:
        occ_l = np.clip(arr[0], 0.0, 0.999)
        occ_b = np.clip(arr[1], 0.0, 0.999)
        builder._l_low[:] = (2.0 * np.arctanh(occ_l)).astype(np.float32)
        builder._l_body[:] = (2.0 * np.arctanh(occ_b)).astype(np.float32)
        if arr.shape[0] >= 4:
            builder._vis_conf[:] = np.clip(arr[3], 0.0, 1.0).astype(np.float32)
        else:
            builder._vis_conf[:] = np.where((occ_l > 0.0) | (occ_b > 0.0), 1.0, 0.5).astype(np.float32)
        builder._occ_dirty = True
        builder._esdf_dirty = True
        builder._vel_dirty = True
        return builder.extract_bounded_obstacle_tubes(t_now=t_now)
    raise ValueError(f"Expected LocalEgoGridBuilder or ({EGO_GRID_CHANNELS}, Nx, Ny) grid, got shape {arr.shape}.")


__all__ = [
    "EGO_GRID_CHANNELS",
    "EGO_GRID_NX",
    "EGO_GRID_NY",
    "EGO_GRID_RES_M",
    "EGO_GRID_X_MAX",
    "EGO_GRID_X_MIN",
    "EGO_GRID_Y_MAX",
    "EGO_GRID_Y_MIN",
    "EGO_VEL_NORM_MPS",
    "ClusterSegment",
    "LocalEgoGridBuilder",
    "LocalEgoGridCfg",
    "compute_esdf_2d_np",
    "edt_2d_np",
    "extract_bounded_obstacle_tubes",
]
