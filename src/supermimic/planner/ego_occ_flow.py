"""Pure-NumPy multi-frame occupancy temporal lookahead (v5.5-occ-flow).

Strictly zero ``torch``, ``mjlab``, ``mujoco``, or ``scipy`` dependencies.
Infers short-horizon (``~0.20-0.50 s``) future occupied cells directly from the
pure-physics temporal scan snapshots ``local_grid[4:10]`` (``t0 / t1 / t2``) with
zero clustering, zero ID tracking, and zero neural-network input changes.

Uses strictly-local rigid shift consistency (leading ``new02`` paired with nearby
vacated ``vac20``, ``t1`` midpoint confirmation, and a local ``new02 / t0`` motion
fraction gate) so static pillars across the grid cannot cross-contaminate one
another. Defaults to the ``body`` band (``ch 5, 7, 9``) to reject rough-terrain
ground-clearance shimmer in ``scan_low_*`` under ``sensor_dr=True``.
"""

from __future__ import annotations

import math
import threading

import numpy as np

from .ego_grid import (
    EGO_GRID_NX,
    EGO_GRID_NY,
    EGO_GRID_RES_M,
    EGO_GRID_X_MIN,
    EGO_GRID_Y_MIN,
)

_PAD = 6
_NX = EGO_GRID_NX
_NY = EGO_GRID_NY
_PNX = _NX + 2 * _PAD
_PNY = _NY + 2 * _PAD
_SWEEP_SCALES = (0.4, 0.8, 1.2, 1.6)
_R_VAC = 8
_R_LEAD = 4
_R_FRAC = 5
_SHIFT_CACHE: dict[tuple[int, int], tuple[np.ndarray, ...]] = {}
_TLS = threading.local()


def _get_shifts(r_min_sq: int = 4, r_max_sq: int = 25):
    key = (int(r_min_sq), int(r_max_sq))
    cached = _SHIFT_CACHE.get(key)
    if cached is not None:
        return cached
    rmax = math.isqrt(key[1])
    items: list[tuple[int, int, int]] = []
    for di in range(-rmax, rmax + 1):
        for dj in range(-rmax, rmax + 1):
            d2 = di * di + dj * dj
            if key[0] <= d2 <= key[1]:
                items.append((d2, di, dj))
    items.sort()
    di_a = np.array([x[1] for x in items], dtype=np.int32)
    dj_a = np.array([x[2] for x in items], dtype=np.int32)
    mi_a = np.rint(0.5 * di_a).astype(np.int32)
    mj_a = np.rint(0.5 * dj_a).astype(np.int32)
    off_d = (-di_a * _PNY - dj_a)[None, :]
    off_m = (-mi_a * _PNY - mj_a)[None, :]
    off_pd = (di_a * _PNY + dj_a)[None, :]
    off_pm = (mi_a * _PNY + mj_a)[None, :]
    rank_pen = np.arange(len(items), dtype=np.int32)
    cached = (di_a, dj_a, mi_a, mj_a, off_d, off_m, off_pd, off_pm, rank_pen)
    _SHIFT_CACHE[key] = cached
    return cached


def _get_ws() -> dict[str, np.ndarray]:
    ws = getattr(_TLS, "ws", None)
    if ws is None:
        pad_t2 = np.zeros(_PNX * _PNY, dtype=bool)
        pad_t0 = np.zeros(_PNX * _PNY, dtype=bool)
        pad_t1d = np.zeros(_PNX * _PNY, dtype=bool)
        ws = {
            "pad_t2": pad_t2,
            "pad_t0": pad_t0,
            "pad_t1d": pad_t1d,
            "pad_t2_2d": pad_t2.reshape(_PNX, _PNY),
            "pad_t0_2d": pad_t0.reshape(_PNX, _PNY),
            "pad_t1d_2d": pad_t1d.reshape(_PNX, _PNY),
            "tmp": np.empty((_NX, _NY), dtype=bool),
            "dil": np.empty((_NX, _NY), dtype=bool),
            "new02": np.empty((_NX, _NY), dtype=bool),
            "vac20": np.empty((_NX, _NY), dtype=bool),
            "fut_low": np.empty((_NX, _NY), dtype=bool),
            "fut_body": np.empty((_NX, _NY), dtype=bool),
            "fut_union": np.empty((_NX, _NY), dtype=bool),
        }
        _TLS.ws = ws
    return ws


def _dilate1_into(src: np.ndarray, tmp: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Separable 3x3 (8-connected) binary dilation with zero heap allocations."""
    np.copyto(tmp, src)
    tmp[1:, :] |= src[:-1, :]
    tmp[:-1, :] |= src[1:, :]
    np.copyto(out, tmp)
    out[:, 1:] |= tmp[:, :-1]
    out[:, :-1] |= tmp[:, 1:]
    return out


def _compute_layer_future_into(
    t0: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    out: np.ndarray,
    ws: dict[str, np.ndarray],
    *,
    r_min_sq: int = 4,
    r_max_sq: int = 25,
    min_support: int = 2,
    min_new_frac: float = 0.0,
    r_vac: int = _R_VAC,
    r_lead: int = _R_LEAD,
    r_frac: int = _R_FRAC,
    sweep_scales: tuple[float, ...] = _SWEEP_SCALES,
) -> bool:
    """Write ``(64, 64)`` predicted future occupancy mask into ``out``; return ``True`` if non-empty."""
    out.fill(False)
    if not (t0.any() and t1.any() and t2.any()):
        return False

    tmp, dil = ws["tmp"], ws["dil"]
    new02 = ws["new02"]
    _dilate1_into(t2, tmp, dil)
    np.logical_not(dil, out=dil)
    np.logical_and(t0, dil, out=new02)
    if not new02.any():
        return False

    vac20 = ws["vac20"]
    _dilate1_into(t0, tmp, dil)
    np.logical_not(dil, out=dil)
    np.logical_and(t2, dil, out=vac20)
    if not vac20.any():
        return False

    pi, pj = np.nonzero(new02)
    qi, qj = np.nonzero(vac20)
    near_pq = (np.abs(pi[:, None] - qi[None, :]) <= r_vac) & (np.abs(pj[:, None] - qj[None, :]) <= r_vac)
    ok_p = near_pq.sum(axis=1) >= min_support
    if min_new_frac > 0.0 and ok_p.any():
        t0i, t0j = np.nonzero(t0)
        ti_s, tj_s = pi[ok_p], pj[ok_p]
        near_pn = (np.abs(ti_s[:, None] - ti_s[None, :]) <= r_frac) & (np.abs(tj_s[:, None] - tj_s[None, :]) <= r_frac)
        near_pt0 = (np.abs(ti_s[:, None] - t0i[None, :]) <= r_frac) & (np.abs(tj_s[:, None] - t0j[None, :]) <= r_frac)
        ok_p[ok_p] = near_pn.sum(axis=1) >= min_new_frac * np.maximum(1, near_pt0.sum(axis=1))
    if not ok_p.any():
        return False

    pi, pj = pi[ok_p], pj[ok_p]
    near_pq = near_pq[ok_p]
    ok_q = near_pq.any(axis=0)
    qi, qj = qi[ok_q], qj[ok_q]
    near_pq = near_pq[:, ok_q]

    _dilate1_into(t1, tmp, dil)
    pad_t2, pad_t0, pad_t1d = ws["pad_t2"], ws["pad_t0"], ws["pad_t1d"]
    pad_t2.fill(False)
    pad_t0.fill(False)
    pad_t1d.fill(False)
    ws["pad_t2_2d"][_PAD : _PAD + _NX, _PAD : _PAD + _NY] = t2
    ws["pad_t0_2d"][_PAD : _PAD + _NX, _PAD : _PAD + _NY] = t0
    ws["pad_t1d_2d"][_PAD : _PAD + _NX, _PAD : _PAD + _NY] = dil

    di_a, dj_a, _, _, off_d, off_m, off_pd, off_pm, rank_pen = _get_shifts(r_min_sq, r_max_sq)
    p_flat = ((pi + _PAD) * _PNY + (pj + _PAD))[:, None]
    q_flat = ((qi + _PAD) * _PNY + (qj + _PAD))[:, None]

    lead_ok = pad_t2[p_flat + off_d] & pad_t1d[p_flat + off_m]
    trail_ok = pad_t0[q_flat + off_pd] & pad_t1d[q_flat + off_pm]

    near_pp = (np.abs(pi[:, None] - pi[None, :]) <= r_lead) & (np.abs(pj[:, None] - pj[None, :]) <= r_lead)
    loc_lead = near_pp.astype(np.int16) @ lead_ok.astype(np.int16)
    loc_trail = near_pq.astype(np.int16) @ trail_ok.astype(np.int16)

    valid = lead_ok & (loc_lead >= min_support) & (loc_trail >= min_support)
    row_has = valid.any(axis=1)
    if not row_has.any():
        return False

    k_score = np.minimum(loc_lead[row_has], loc_trail[row_has]).astype(np.int32) * 100 - rank_pen[None, :]
    scores = np.where(valid[row_has], k_score, -1)
    best_k = scores.argmax(axis=1)
    bi, bj = pi[row_has], pj[row_has]
    bdi, bdj = di_a[best_k], dj_a[best_k]

    any_hit = False
    for s in sweep_scales:
        fi = bi + np.rint(float(s) * bdi).astype(np.int32)
        fj = bj + np.rint(float(s) * bdj).astype(np.int32)
        inb = (fi >= 0) & (fi < _NX) & (fj >= 0) & (fj < _NY)
        if inb.any():
            out[fi[inb], fj[inb]] = True
            any_hit = True
    return any_hit


def compute_future_occ_masks_np(
    local_grid: np.ndarray,
    *,
    thresh: float = 0.5,
    r_min_sq: int = 4,
    r_max_sq: int = 25,
    min_support: int = 2,
    min_new_frac: float = 0.0,
    body_only: bool = True,
    sweep_scales: tuple[float, ...] = _SWEEP_SCALES,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(future_low, future_body)`` ``(64, 64)`` bool masks from ``local_grid[4:10]``."""
    ws = _get_ws()
    ws["fut_low"].fill(False)
    ws["fut_body"].fill(False)
    if local_grid is None or local_grid.ndim != 3 or local_grid.shape[0] < 10 or local_grid.shape[1:] != (_NX, _NY):
        return ws["fut_low"].copy(), ws["fut_body"].copy()
    kw = {
        "r_min_sq": r_min_sq,
        "r_max_sq": r_max_sq,
        "min_support": min_support,
        "min_new_frac": min_new_frac,
        "sweep_scales": sweep_scales,
    }
    if not body_only:
        _compute_layer_future_into(
            local_grid[4] > thresh, local_grid[6] > thresh, local_grid[8] > thresh, ws["fut_low"], ws, **kw
        )
    _compute_layer_future_into(
        local_grid[5] > thresh, local_grid[7] > thresh, local_grid[9] > thresh, ws["fut_body"], ws, **kw
    )
    return ws["fut_low"].copy(), ws["fut_body"].copy()


def _mask_to_xy_f64(mask: np.ndarray) -> np.ndarray | None:
    if not mask.any():
        return None
    ix, iy = np.nonzero(mask)
    x = EGO_GRID_X_MIN + (ix.astype(np.float64) + 0.5) * EGO_GRID_RES_M
    y = EGO_GRID_Y_MIN + (iy.astype(np.float64) + 0.5) * EGO_GRID_RES_M
    return np.column_stack((x, y))


def compute_future_occ_points_np(
    local_grid: np.ndarray,
    *,
    thresh: float = 0.5,
    r_min_sq: int = 4,
    r_max_sq: int = 25,
    min_support: int = 2,
    min_new_frac: float = 0.0,
    body_only: bool = True,
    sweep_scales: tuple[float, ...] = _SWEEP_SCALES,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return ``(pts_union_xy, pts_body_xy)`` in ``F_stance_td`` meters (or ``None`` when empty)."""
    if local_grid is None or local_grid.ndim != 3 or local_grid.shape[0] < 10 or local_grid.shape[1:] != (_NX, _NY):
        return None, None
    ws = _get_ws()
    kw = {
        "r_min_sq": r_min_sq,
        "r_max_sq": r_max_sq,
        "min_support": min_support,
        "min_new_frac": min_new_frac,
        "sweep_scales": sweep_scales,
    }
    has_l = False if body_only else _compute_layer_future_into(
        local_grid[4] > thresh, local_grid[6] > thresh, local_grid[8] > thresh, ws["fut_low"], ws, **kw
    )
    has_b = _compute_layer_future_into(
        local_grid[5] > thresh, local_grid[7] > thresh, local_grid[9] > thresh, ws["fut_body"], ws, **kw
    )
    if not has_l and not has_b:
        return None, None
    pts_b = _mask_to_xy_f64(ws["fut_body"]) if has_b else None
    if has_l and has_b:
        np.logical_or(ws["fut_low"], ws["fut_body"], out=ws["fut_union"])
        pts_u = _mask_to_xy_f64(ws["fut_union"])
    elif has_l:
        pts_u = _mask_to_xy_f64(ws["fut_low"])
    else:
        pts_u = pts_b
    return pts_u, pts_b


def min_point_clearance_m(pts_xy: np.ndarray | None, qx: float, qy: float, radius: float, margin: float) -> float:
    """Exact minimum Euclidean clearance from ``(qx, qy)`` to ``pts_xy`` in ``F_stance_td``."""
    if pts_xy is None or pts_xy.shape[0] == 0:
        return 10.0
    dx = pts_xy[:, 0] - qx
    dy = pts_xy[:, 1] - qy
    return float(math.sqrt(float((dx * dx + dy * dy).min()))) - radius - margin
