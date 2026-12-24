"""Pure-NumPy Pure-Physics 12-Channel Multi-Frame BEV Grid & Exact 2-Pass Dual ESDF.

Strictly zero ``torch``, ``mjlab``, ``mujoco``, or ``scipy`` dependencies for onboard Unitree G1
PC2 (Orin NX) execution (v7 pure-physics multi-frame BEV + external velocity slots).

Key contracts:
  * ``local_grid`` shape ``(12, 64, 64)`` float32 at ``resolution = 0.07 m/cell`` covering
    ``x in [-1.00, +3.48] m`` (``+X`` forward) and ``y in [-2.24, +2.24] m`` (``+Y`` left)
    pinned to touchdown stance frame ``F_stance_td`` intra-step and warped **once** per
    footstep upon ``StanceEstimate.stance_switched``.
  * Channels ``0..9`` (all pure scalar spatial fields — zero vector rotation required on warp):
      - ``0: occ_low``   = ``tanh(L_low / 2)`` (Bayesian 3D-ray-fused low obstacle layer)
      - ``1: occ_body``  = ``tanh(L_body / 2)`` (Bayesian 3D-ray-fused body obstacle layer)
      - ``2: esdf_norm`` = ``clip(esdf_low_union_m, -0.5, 1.0)`` (exact union ESDF, no dynamic carving)
      - ``3: vis_conf``  = exponentially decayed observation freshness confidence (``tau_mem = 1.5 s``)
      - ``4: scan_low_t0``  = current ``0.25 s`` bin instantaneous low hit mask in ``{0, 1}``
      - ``5: scan_body_t0`` = current ``0.25 s`` bin instantaneous body hit mask in ``{0, 1}``
      - ``6: scan_low_t1``  = ``t - 0.25 s`` low hit snapshot warped to current ``F_stance_td``
      - ``7: scan_body_t1`` = ``t - 0.25 s`` body hit snapshot warped to current ``F_stance_td``
      - ``8: scan_low_t2``  = ``t - 0.50 s`` low hit snapshot warped to current ``F_stance_td``
      - ``9: scan_body_t2`` = ``t - 0.50 s`` body hit snapshot warped to current ``F_stance_td``
  * Channels ``10..11`` (external velocity slots, strictly ``0.0`` inside :class:`LocalEgoGridBuilder`):
      - ``10: vx_norm`` = ``clip(v_x_td / EGO_VEL_NORM_MPS, -1, 1)`` (injected externally from confirmed tracks)
      - ``11: vy_norm`` = ``clip(v_y_td / EGO_VEL_NORM_MPS, -1, 1)`` (injected externally from confirmed tracks)
  * Only real 3D ray traversal clears ``L_low / L_body``; unobserved blind cones preserve history
    naturally under ``tau_mem`` exponential decay without heuristic ``vacated`` or ``blind_coast`` patches.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from supermimic.planner.types import DynamicObstacleTube

# ---------------------------------------------------------------------------
# Locked BEV Grid Constants (v7 12-Channel: 10-ch Multi-Frame BEV + 2-ch Vel)
# ---------------------------------------------------------------------------

EGO_GRID_CHANNELS: int = 12
EGO_VEL_NORM_MPS: float = 1.20
EGO_GRID_NX: int = 64
EGO_GRID_NY: int = 64
EGO_GRID_RES_M: float = 0.07
EGO_GRID_X_MIN: float = -1.00
EGO_GRID_X_MAX: float = EGO_GRID_X_MIN + EGO_GRID_NX * EGO_GRID_RES_M  # +3.48 m
EGO_GRID_Y_MIN: float = -2.24
EGO_GRID_Y_MAX: float = EGO_GRID_Y_MIN + EGO_GRID_NY * EGO_GRID_RES_M  # +2.24 m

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
    order = d2.argsort()[: np.count_nonzero(d2 <= 16)]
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
    """Compute exact 2D metric Euclidean Signed Distance Field ``esdf_m`` in meters.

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
# Local 2.5D Ego BEV Grid Configuration & Builder
# ---------------------------------------------------------------------------


@dataclass
class LocalEgoGridCfg:
    """Configuration for :class:`LocalEgoGridBuilder`."""

    nx: int = EGO_GRID_NX
    ny: int = EGO_GRID_NY
    resolution: float = EGO_GRID_RES_M
    x_min: float = EGO_GRID_X_MIN
    y_min: float = EGO_GRID_Y_MIN

    # Height bands & distance-dependent ground clearance
    z_ground_clear_base: float = 0.045
    z_ground_clear_slope: float = 0.015
    z_low_max: float = 0.22
    z_body_max: float = 1.55
    ground_fit_max_range_m: float = 2.50
    ground_fit_min_points: int = 15

    # Non-negative occupancy evidence L in [0.0, 4.0], occ = tanh(L / 2)
    l_min: float = 0.0
    l_max: float = 4.0
    l_free: float = 0.45
    d435_near_range_m: float = 1.20
    l_hit_d435_near_multi: float = 1.50
    l_hit_d435_single: float = 0.75
    l_hit_mid360: float = 1.20

    # Short-horizon blind-spot memory decay, stale eviction & ESDF threshold
    tau_mem: float = 1.50
    stale_vis_thresh: float = 0.15
    azimuth_fold_clearing: bool = False
    occ_binary_thresh: float = 0.50

    # Multi-frame temporal scan snapshot stack (T = 3 bins * 0.25 s)
    scan_bin_dt_s: float = 0.25
    scan_num_bins: int = 3

    def __post_init__(self) -> None:
        if self.scan_bin_dt_s <= 0.0:
            raise ValueError(f"scan_bin_dt_s must be > 0, got {self.scan_bin_dt_s}")
        if int(self.scan_num_bins) != 3:
            raise ValueError(
                f"scan_num_bins must be 3 for 10-ch scalar BEV base, got {self.scan_num_bins}"
            )

    @property
    def x_max(self) -> float:
        return float(self.x_min + self.nx * self.resolution)

    @property
    def y_max(self) -> float:
        return float(self.y_min + self.ny * self.resolution)


class LocalEgoGridBuilder:
    """Pure-NumPy pure-physics 10-channel BEV grid builder & exact dual ESDF maintainer."""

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
        self._az_body_lo: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._az_body_hi: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._az_body_stop: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._az_low_lo: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._az_low_hi: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._az_low_stop: np.ndarray = np.empty(_AZ_MAX_N, dtype=np.float32)
        self._buf_free_low: np.ndarray = np.zeros((nx, ny), dtype=bool)
        self._buf_free_body: np.ndarray = np.zeros((nx, ny), dtype=bool)
        self._buf_obs_vis: np.ndarray = np.zeros((nx, ny), dtype=bool)
        self._buf_az_r2: np.ndarray = np.empty((nx, ny), dtype=np.float32)
        self._buf_az_ang: np.ndarray = np.empty((nx, ny), dtype=np.float32)
        self._buf_az_bins: np.ndarray = np.empty((nx, ny), dtype=np.int32)
        self._buf_az_tmp: np.ndarray = np.empty((nx, ny), dtype=np.float32)
        self._buf_az_b1: np.ndarray = np.empty((nx, ny), dtype=bool)
        self._buf_az_b2: np.ndarray = np.empty((nx, ny), dtype=bool)

        # 9 warpable scalar layers in F_stance_td:
        # [l_low, l_body, vis_conf, scan_low_t0, scan_body_t0, scan_low_t1, scan_body_t1, scan_low_t2, scan_body_t2]
        self._grid_layers: np.ndarray = np.zeros((9, nx, ny), dtype=np.float32)
        self._buf_grid_layers: np.ndarray = np.empty((9, nx, ny), dtype=np.float32)
        self._bind_layer_views()

        self._occ_low: np.ndarray = np.zeros((nx, ny), dtype=np.float32)
        self._occ_body: np.ndarray = np.zeros((nx, ny), dtype=np.float32)
        self._esdf_low_union_m: np.ndarray = np.ones((nx, ny), dtype=np.float32)
        self._esdf_body_m: np.ndarray = np.ones((nx, ny), dtype=np.float32)
        self._local_grid: np.ndarray = np.zeros((EGO_GRID_CHANNELS, nx, ny), dtype=np.float32)
        self._local_grid[2].fill(1.0)

        self._scan_bin_elapsed_s: float = 0.0
        self._occ_dirty: bool = False
        self._esdf_dirty: bool = False
        self._esdf_body_dirty: bool = False
        self._scan_bins_dirty: bool = False
        self._grid_epoch: int = 0
        self._last_ground_plane: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def _bind_layer_views(self) -> None:
        self._l_low: np.ndarray = self._grid_layers[0]
        self._l_body: np.ndarray = self._grid_layers[1]
        self._vis_conf: np.ndarray = self._grid_layers[2]
        self._scan_low_t0: np.ndarray = self._grid_layers[3]
        self._scan_body_t0: np.ndarray = self._grid_layers[4]
        self._scan_low_t1: np.ndarray = self._grid_layers[5]
        self._scan_body_t1: np.ndarray = self._grid_layers[6]
        self._scan_low_t2: np.ndarray = self._grid_layers[7]
        self._scan_body_t2: np.ndarray = self._grid_layers[8]

    def reset(self) -> None:
        """Clear all occupancy evidence, visibility confidence, ESDFs, and temporal scan bins."""
        self._grid_layers.fill(0.0)
        self._occ_low.fill(0.0)
        self._occ_body.fill(0.0)
        self._esdf_low_union_m.fill(1.0)
        self._esdf_body_m.fill(1.0)
        self._local_grid.fill(0.0)
        self._local_grid[2].fill(1.0)
        self._scan_bin_elapsed_s = 0.0
        self._occ_dirty = False
        self._esdf_dirty = False
        self._esdf_body_dirty = False
        self._scan_bins_dirty = False
        self._grid_epoch += 1
        self._last_ground_plane = (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------ Properties & ESDF Sync

    def _sync_occ(self) -> None:
        if self._occ_dirty:
            np.tanh(0.5 * self._l_low, out=self._occ_low)
            np.tanh(0.5 * self._l_body, out=self._occ_body)
            self._occ_dirty = False
            self._esdf_dirty = True
            self._esdf_body_dirty = True
            self._grid_epoch += 1

    def _sync_grid_esdf(self) -> None:
        """Synchronize exact Dual ESDFs and all 10 scalar channels of ``local_grid``."""
        self._sync_occ()
        if self._scan_bins_dirty and not self._esdf_dirty:
            self._local_grid[4:10] = self._grid_layers[3:9]
            self._scan_bins_dirty = False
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
            has_body = bool(occ_body_v.any())
            occ_low_only = occ_low_v & (~occ_body_v)
            has_low_only = bool(occ_low_only.any())
            if has_body:
                d2_b_v = _edt_ext_sq_i16(occ_body_v)
                d2_b = d2_b_v.copy() if has_low_only else d2_b_v
                self._esdf_body_m = _finish_esdf_i16(d2_b, occ_body_v, res)
            else:
                d2_b = None
                self._esdf_body_m = np.full((nx, ny), 1.0, dtype=np.float32)

            if has_low_only:
                d2_lo = _edt_ext_sq_i16(occ_low_only)
                d2_u = np.minimum(d2_b, d2_lo) if d2_b is not None else d2_lo
                self._esdf_low_union_m = _finish_esdf_i16(d2_u, occ_union_v, res)
            else:
                self._esdf_low_union_m = self._esdf_body_m.copy()
            self._esdf_body_dirty = False

        self._local_grid[0] = self._occ_low
        self._local_grid[1] = self._occ_body
        np.maximum(self._esdf_low_union_m, np.float32(-0.5), out=self._local_grid[2])
        np.minimum(self._local_grid[2], _F32_ONE, out=self._local_grid[2])
        self._local_grid[3] = self._vis_conf
        self._local_grid[4:10] = self._grid_layers[3:9]
        self._scan_bins_dirty = False
        self._esdf_dirty = False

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
        """Backward-compatible helper syncing dual ESDFs and ``local_grid``."""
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
    def scan_bins(self) -> np.ndarray:
        """Return ``(6, Nx, Ny)`` float32 view ``[low_t0, body_t0, low_t1, body_t1, low_t2, body_t2]``."""
        return self._grid_layers[3:9]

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
        """Return ``(12, 64, 64) float32`` BEV channels (``[10:12]`` stay ``0.0`` here)."""
        self._sync_grid_esdf()
        return self._local_grid

    def replace_evidence(
        self,
        low: np.ndarray,
        body: np.ndarray,
        confidence: np.ndarray,
        *,
        scan_bins: np.ndarray | None = None,
    ) -> None:
        """Load fused log-odds, visibility confidence, and optional scan bins from external backend."""
        self._l_low[:] = low
        self._l_body[:] = body
        self._vis_conf[:] = confidence
        if scan_bins is not None:
            self._grid_layers[3:9] = scan_bins
        self._occ_dirty = True
        self._esdf_dirty = True
        self._esdf_body_dirty = True
        self._scan_bins_dirty = True
        self._grid_epoch += 1

    def record_scan_foreground(
        self, sensor: str, low_mask: np.ndarray, body_mask: np.ndarray
    ) -> None:
        """Accumulate single-scan hits into active ``t0`` temporal snapshot channels."""
        _ = sensor
        self._scan_low_t0[np.asarray(low_mask, dtype=bool)] = _F32_ONE
        self._scan_body_t0[np.asarray(body_mask, dtype=bool)] = _F32_ONE
        self._scan_bins_dirty = True

    def get_local_grid(self) -> np.ndarray:
        """Return ``(12, 64, 64) float32`` BEV grid (``[10:12]`` stay ``0.0`` here)."""
        return self.local_grid

    def get_dual_esdf_m(self) -> tuple[np.ndarray, np.ndarray]:
        """Return metric dual ESDFs ``(esdf_low_union_m, esdf_body_m)`` in meters."""
        self._sync_body_esdf()
        return self._esdf_low_union_m, self._esdf_body_m

    def get_static_dual_esdf_m(self) -> tuple[np.ndarray, np.ndarray]:
        """Compatibility alias returning full pure-physics :meth:`get_dual_esdf_m`."""
        return self.get_dual_esdf_m()

    def extract_dynamic_obstacle_tubes(self, *, t_now: float = 0.0) -> list[DynamicObstacleTube]:
        """Thin legacy-planner stub (v6 removes fragile clustering/velocity tracking)."""
        _ = t_now
        return []

    def extract_bounded_obstacle_tubes(self, *, t_now: float = 0.0) -> list[DynamicObstacleTube]:
        """Thin legacy-planner stub (v6 removes fragile clustering/velocity tracking)."""
        _ = t_now
        return []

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

    # ------------------------------------------------------------------ Memory Decay & Stance-Switch Warp

    def _evict_stale_cells(self) -> None:
        stale = (self._vis_conf > _F32_ZERO) & (self._vis_conf < np.float32(self.cfg.stale_vis_thresh))
        if bool(stale.any()):
            self._l_low[stale] = _F32_ZERO
            self._l_body[stale] = _F32_ZERO
            self._vis_conf[stale] = _F32_ZERO
        zero_vis = self._vis_conf <= _F32_ZERO
        if bool(np.any(((self._l_low > _F32_ZERO) | (self._l_body > _F32_ZERO)) & zero_vis)):
            self._l_low[zero_vis] = _F32_ZERO
            self._l_body[zero_vis] = _F32_ZERO

    def decay(self, dt: float) -> None:
        """Decay visibility confidence, evict ``vis_conf < stale_vis_thresh``, and advance scan bins."""
        dt_f = float(dt)
        if dt_f <= 0.0:
            return
        factor = np.float32(math.exp(-dt_f / max(float(self.cfg.tau_mem), 1e-3)))
        self._vis_conf *= factor
        stale = (self._vis_conf > _F32_ZERO) & (self._vis_conf < np.float32(self.cfg.stale_vis_thresh))
        if stale.any():
            self._l_low[stale] = _F32_ZERO
            self._l_body[stale] = _F32_ZERO
            self._vis_conf[stale] = _F32_ZERO

        bin_dt = float(self.cfg.scan_bin_dt_s)
        elapsed_f32 = float(np.float32(self._scan_bin_elapsed_s) + np.float32(dt_f))
        shifts = math.floor((elapsed_f32 + 1e-6) / bin_dt)
        if shifts > 0:
            rem = elapsed_f32 - shifts * bin_dt
            self._scan_bin_elapsed_s = 0.0 if rem <= 0.0 else float(np.float32(rem))
            if shifts >= 3:
                self._grid_layers[3:9].fill(_F32_ZERO)
            elif shifts == 2:
                self._grid_layers[7:9] = self._grid_layers[3:5]
                self._grid_layers[3:7].fill(_F32_ZERO)
            else:
                self._grid_layers[7:9] = self._grid_layers[5:7]
                self._grid_layers[5:7] = self._grid_layers[3:5]
                self._grid_layers[3:5].fill(_F32_ZERO)
            self._scan_bins_dirty = True
        else:
            self._scan_bin_elapsed_s = elapsed_f32

        self._occ_dirty = True
        self._esdf_dirty = True
        self._esdf_body_dirty = True
        self._grid_epoch += 1

    def decay_step(self, dt: float) -> None:
        """Alias for :meth:`decay`."""
        self.decay(dt)

    def roll_on_stance_switch(
        self,
        step_delta_xy: Sequence[float] | np.ndarray,
        step_delta_yaw: float,
    ) -> None:
        """Single-shot rigid SE(2) backward warp upon footstep touchdown switch.

        Warps ``[l_low, l_body, vis_conf, scan_low_t0..t2, scan_body_t0..t2]`` synchronously into
        NEW ``F_stance_td``. Out-of-bounds cells are filled strictly with ``0.0``.
        """
        dxy = np.asarray(step_delta_xy, dtype=np.float64).reshape(-1)
        dx = float(dxy[0])
        dy = float(dxy[1])
        dpsi = float(step_delta_yaw)
        c = math.cos(dpsi)
        s = math.sin(dpsi)

        x_old = np.float32(dx) + np.float32(c) * self._cell_cx - np.float32(s) * self._cell_cy
        y_old = np.float32(dy) + np.float32(s) * self._cell_cx + np.float32(c) * self._cell_cy

        inv_res = np.float32(1.0 / self.cfg.resolution)
        ix_old = np.floor((x_old - np.float32(self.cfg.x_min)) * inv_res).astype(np.int32)
        iy_old = np.floor((y_old - np.float32(self.cfg.y_min)) * inv_res).astype(np.int32)

        nx, ny = int(self.cfg.nx), int(self.cfg.ny)
        valid = (ix_old >= 0) & (ix_old < nx) & (iy_old >= 0) & (iy_old < ny)
        src_safe = np.where(valid, ix_old * ny + iy_old, 0)

        np.take(self._grid_layers.reshape(9, -1), src_safe, axis=1, out=self._buf_grid_layers)
        self._buf_grid_layers *= valid
        self._grid_layers, self._buf_grid_layers = self._buf_grid_layers, self._grid_layers
        self._bind_layer_views()

        self._evict_stale_cells()
        self._occ_dirty = True
        self._esdf_dirty = True
        self._esdf_body_dirty = True
        self._scan_bins_dirty = True
        self._grid_epoch += 1

    # ------------------------------------------------------------------ Ground Compensation & Ray Ingestion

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
        a_c = max(-0.08, min(0.08, a_c))
        b_c = max(-0.08, min(0.08, b_c))
        c_c = max(-0.035, min(0.035, c_c))
        return (float(a_c), float(b_c), float(c_c))

    def _fit_near_ground_plane_xyz(
        self, hx: np.ndarray, hy: np.ndarray, hz: np.ndarray
    ) -> tuple[float, float, float]:
        """Lightweight 2-pass trimmed-LS ground tilt estimator on near-field ``r <= 2.5 m`` low hits."""
        min_pts = self.cfg.ground_fit_min_points
        n_in = int(hx.shape[0])
        if n_in < min_pts:
            return (0.0, 0.0, 0.0)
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
        """Fuse one D435i or Mid-360 3D ray scan into ``F_stance_td``."""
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

        # 1. Rotate from live F_stance by +dpsi_slip into pinned F_stance_td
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

        # 2. Near-field ground-plane tilt compensation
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

        # 3. Classify hit endpoints into ground, low [z_ground_clear(r), 0.22], body (0.22, 1.55]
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
                    b_ray_idx = hit_idx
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

        # 4. Height-band-gated 3D Ray-Clearing (only real 3D ray traversal clears L_low / L_body)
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
                    np.where(
                        rz_d < -eps_d,
                        np.maximum(np.float32(0.0), (np.float32(-0.05) - oz) / np.minimum(rz_d, -eps_d)),
                        np.float32(10.0),
                    ),
                )
                t_box = np.minimum(
                    np.minimum(np.maximum(tx, np.float32(0.0)), np.maximum(ty, np.float32(0.0))), tz
                )
                max_clear_d = np.minimum(max_clear_d, t_box * r_len)

                steps = self._ray_steps_m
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
                            free_low_flat[c_flat[pass_low]] = True
                        if bool(np.any(pass_body)):
                            free_body_flat[c_flat[pass_body]] = True

        np.logical_or(free_low_mask, free_body_mask, out=obs_vis_mask)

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

        # 5. Sensor & distance-adaptive positive log-odds hit accumulation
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

        # 6. Record instantaneous sensor hits into active 0.25 s t0 temporal window
        if low_u is not None:
            self._scan_low_t0.reshape(-1)[low_u] = _F32_ONE
            self._scan_bins_dirty = True
        if body_u is not None:
            self._scan_body_t0.reshape(-1)[body_u] = _F32_ONE
            self._scan_bins_dirty = True

        self._occ_dirty = True
        self._esdf_dirty = True
        self._esdf_body_dirty = True
        self._grid_epoch += 1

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
    "LocalEgoGridBuilder",
    "LocalEgoGridCfg",
    "compute_esdf_2d_np",
    "edt_2d_np",
]
