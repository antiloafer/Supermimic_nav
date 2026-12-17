"""Pure NumPy SE(2) local path resampling and dynamic obstacle tube encoding (Decision B1).

Zero PyTorch / mjlab / MuJoCo dependencies for PC2 Orin NX deployment, offline CPU
pseudo-label generation, and Sim2Sim closed-loop execution on the Unitree G1.

Locked representation contracts (see ``docs/FOOTSTEP_PLANNER_TRAINING_DESIGN.md`` §5.2.2):
  * ``path_waypoints``: shape ``(N, 6)``, default ``N = 10`` (spec ``N in [8, 12]``),
    fields ``[x, y, cos_psi, sin_psi, v_ref, is_terminal]`` in live gravity-leveled
    stance-foot heading frame ``F_stance``. Heading ``psi`` is strictly decoupled from
    path tangent to natively support strafing, backward walking, oblique approach, and
    stationary in-place turning.
  * ``obs_tubes``: shape ``(M, 7)``, default ``M = 6`` (spec ``M in [4, 6]``),
    fields ``[cx, cy, vx, vy, r, sigma_v, valid_mask]`` in ``F_stance``, ranked by
    surface signed distance ``||c_local||_2 - r_eff`` ascending (tie-broken by center
    distance, then original input order). Empty slots are strictly all ``0.0``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from supermimic.planner.types import G1_NOMINAL_STANCE_WIDTH, DynamicObstacleTube, wrap_to_pi_np

# ---------------------------------------------------------------------------
# Locked Canonical Constants (Decision B1 — shared with envs/path_generator.py)
# ---------------------------------------------------------------------------

DEFAULT_PATH_NUM_WAYPOINTS: int = 10
PATH_WAYPOINT_DIM: int = 6
DEFAULT_PATH_LOOKAHEAD_M: float = 2.25
DEFAULT_OBS_NUM_SLOTS: int = 6
OBS_TUBE_SLOT_DIM: int = 7
DEFAULT_YAW_PROGRESS_SCALE: float = 0.5  # m/rad virtual progress for stationary turns


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------


def _as_path_xy(xy: np.ndarray) -> np.ndarray:
    arr = np.asarray(xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(f"Expected path_xy with shape (K, 2) or (K, 3), got {arr.shape}.")
    if arr.shape[0] == 0:
        raise ValueError("Path must contain at least 1 knot (got K=0).")
    return arr[:, :2]


def _as_point_xy(p: np.ndarray, name: str = "point") -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] not in (2, 3):
        raise ValueError(f"Expected {name} with shape (2,) or (3,), got {arr.shape}.")
    return arr[:2]


def _validate_path_s(path_s: np.ndarray, num_knots: int) -> np.ndarray:
    s = np.asarray(path_s, dtype=np.float64)
    if s.ndim != 1 or s.shape[0] != num_knots:
        raise ValueError(f"Expected path_s with shape ({num_knots},), got {s.shape}.")
    if num_knots >= 2:
        diffs = np.diff(s)
        if np.any(diffs < -1e-6):
            raise ValueError(
                f"path_s must be monotonically non-decreasing (min diff={float(diffs.min()):.3e})."
            )
        if np.any(diffs < 0.0):
            s = np.maximum.accumulate(s)
    return s


# ---------------------------------------------------------------------------
# Arc-Length, SE(2) Progress, and Cursor Projection
# ---------------------------------------------------------------------------


def compute_arc_length_np(xy: np.ndarray) -> np.ndarray:
    """Return cumulative Euclidean arc length ``s`` starting at ``0.0`` (shape ``(K,)``)."""
    pts = _as_path_xy(xy)
    k = pts.shape[0]
    s = np.zeros((k,), dtype=np.float64)
    if k >= 2:
        dxy = np.diff(pts, axis=0)
        seg = np.hypot(dxy[:, 0], dxy[:, 1])
        np.cumsum(seg, out=s[1:])
    return s


def compute_se2_progress_np(
    xy: np.ndarray,
    psi: np.ndarray,
    yaw_weight_m_per_rad: float = 0.0,
    *,
    stationary_yaw_scale: float = DEFAULT_YAW_PROGRESS_SCALE,
    spatial_eps: float = 1e-6,
) -> np.ndarray:
    """Compute monotone SE(2) path progress ``s`` starting at ``0.0`` (shape ``(K,)``).

    Behavior:
      * When ``yaw_weight_m_per_rad > 0``: generalized SE(2) metric
        ``ds = sqrt(||dxy||^2 + (yaw_weight_m_per_rad * |wrap(dpsi)|)^2)``.
      * When ``yaw_weight_m_per_rad == 0`` (default): pure Euclidean arc length whenever
        total spatial arc length ``>= spatial_eps``.
      * Stationary in-place turn fallback (``yaw_weight_m_per_rad == 0`` and total spatial
        arc length ``< spatial_eps``): if ``stationary_yaw_scale > 0`` and total heading
        variation ``sum(|wrap(dpsi)|) >= 1e-6``, parameterize by cumulative
        ``|wrap(dpsi)| * stationary_yaw_scale`` so rotating heading ``psi`` remains
        visible across resampled waypoints instead of collapsing all ``N`` waypoints to
        the terminal angle. Truly static poses (constant ``xy`` and ``psi``) keep ``s = 0``.
    """
    pts = _as_path_xy(xy)
    k = pts.shape[0]
    psi_arr = np.asarray(psi, dtype=np.float64)
    if psi_arr.ndim != 1 or psi_arr.shape[0] != k:
        raise ValueError(f"Expected path_psi with shape ({k},), got {psi_arr.shape}.")
    w_yaw = float(yaw_weight_m_per_rad)
    if w_yaw < 0.0:
        raise ValueError(f"yaw_weight_m_per_rad must be >= 0, got {yaw_weight_m_per_rad}.")
    stat_scale = float(stationary_yaw_scale)
    if stat_scale < 0.0:
        raise ValueError(f"stationary_yaw_scale must be >= 0, got {stationary_yaw_scale}.")

    s = np.zeros((k,), dtype=np.float64)
    if k == 1:
        return s

    dxy = np.diff(pts, axis=0)
    ds_xy = np.hypot(dxy[:, 0], dxy[:, 1])
    dpsi = np.abs(np.asarray(wrap_to_pi_np(np.diff(psi_arr)), dtype=np.float64))

    if w_yaw > 0.0:
        ds = np.hypot(ds_xy, w_yaw * dpsi)
    elif float(np.sum(ds_xy)) >= float(spatial_eps):
        ds = ds_xy
    elif stat_scale > 0.0 and float(np.sum(dpsi)) >= 1e-6:
        ds = dpsi * stat_scale
    else:
        ds = np.zeros((k - 1,), dtype=np.float64)

    np.cumsum(ds, out=s[1:])
    return s


def project_cursor_onto_path_np(
    xy_query: np.ndarray,
    path_xy: np.ndarray,
    path_s: np.ndarray | None = None,
    s_min: float | None = 0.0,
    s_max: float | None = None,
) -> tuple[float, float, int]:
    """Project a 2D query point onto polyline ``path_xy`` within optional ``[s_min, s_max]``.

    Using ``s_min = s_cursor`` and ``s_max = s_cursor + window`` advances the cursor
    monotonically without jumping across self-intersections or parallel return legs.
    On zero-length spatial segments (e.g. stationary in-place turns), projection pins
    to the segment's lower allowed parameter ``t_lo`` rather than jumping ahead.

    Returns:
        ``(s_proj, dist_m, seg_idx)`` where ``seg_idx in [0, max(K - 2, 0)]``.
    """
    q = _as_point_xy(xy_query, "xy_query")
    pts = _as_path_xy(path_xy)
    k = pts.shape[0]
    s = compute_arc_length_np(pts) if path_s is None else _validate_path_s(path_s, k)

    s_lo = float(s[0]) if s_min is None else float(np.clip(float(s_min), float(s[0]), float(s[-1])))
    s_hi = float(s[-1]) if s_max is None else float(np.clip(float(s_max), float(s[0]), float(s[-1])))
    s_hi = max(s_hi, s_lo)

    if k == 1 or s[-1] <= s[0]:
        dist = float(math.hypot(float(q[0] - pts[0, 0]), float(q[1] - pts[0, 1])))
        return float(np.clip(s_lo, float(s[0]), float(s[-1]))), dist, 0

    a = pts[:-1]
    b = pts[1:]
    ab = b - a
    ab_sq = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]

    s_a = s[:-1]
    s_b = s[1:]
    ds = s_b - s_a
    overlap = (s_b >= s_lo) & (s_a <= s_hi)

    safe_ds = np.where(ds > 1e-12, ds, 1.0)
    t_lo = np.where(ds > 1e-12, np.clip((s_lo - s_a) / safe_ds, 0.0, 1.0), 0.0)
    t_hi = np.where(ds > 1e-12, np.clip((s_hi - s_a) / safe_ds, 0.0, 1.0), 0.0)

    qa = q[None, :] - a
    dot = qa[:, 0] * ab[:, 0] + qa[:, 1] * ab[:, 1]
    safe_ab_sq = np.where(ab_sq > 1e-12, ab_sq, 1.0)
    t_raw = np.where(ab_sq > 1e-12, dot / safe_ab_sq, t_lo)
    t = np.clip(t_raw, t_lo, t_hi)

    proj = a + t[:, None] * ab
    diff = q[None, :] - proj
    dist_sq = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
    dist_sq = np.where(overlap, dist_sq, np.inf)

    best = int(np.argmin(dist_sq))
    s_proj = float(s_a[best] + t[best] * ds[best])
    s_proj = float(np.clip(s_proj, s_lo, s_hi))
    dist_m = float(math.sqrt(max(0.0, float(dist_sq[best]))))
    return s_proj, dist_m, best


# ---------------------------------------------------------------------------
# Local Waypoint Resampling & Dynamic Obstacle Encoding
# ---------------------------------------------------------------------------


def resample_path_local_np(
    path_xy: np.ndarray,
    path_psi: np.ndarray,
    path_v_ref: np.ndarray,
    p_stance_xy: np.ndarray,
    psi_stance: float,
    *,
    s_cursor: float = 0.0,
    num_waypoints: int = DEFAULT_PATH_NUM_WAYPOINTS,
    lookahead_m: float = DEFAULT_PATH_LOOKAHEAD_M,
    path_s: np.ndarray | None = None,
    include_current: bool = True,
    terminal_eps: float = 1e-5,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Resample a decoupled SE(2) path into ``(N, 6)`` waypoints in ``F_stance``.

    Output columns: ``[x, y, cos_psi, sin_psi, v_ref, is_terminal]``.
      * Equal arc-length spacing starting at ``s_cursor`` when ``include_current=True``
        (``[0, ds, ..., lookahead_m]`` with ``ds = lookahead_m / max(N - 1, 1)``), or
        ``[ds, 2*ds, ..., lookahead_m]`` with ``ds = lookahead_m / N`` when ``False``.
      * ``(x, y)`` and ``v_ref`` are linearly interpolated; heading ``psi`` uses
        shortest-arc angle interpolation ``psi_a + alpha * wrap_to_pi(psi_b - psi_a)``.
      * Samples at or beyond ``s_end - terminal_eps`` (and all samples when ``K == 1``)
        repeat the terminal knot and set ``is_terminal = 1.0``.
      * When ``path_s is None``, progress is computed via ``compute_se2_progress_np``
        (pure Euclidean arc length for moving paths; virtual yaw progress for stationary
        in-place turns). Pass an explicit ``path_s`` to override parameterization.
    """
    n = int(num_waypoints)
    if n <= 0:
        raise ValueError(f"num_waypoints must be >= 1, got {num_waypoints}.")
    lh = float(lookahead_m)
    if lh < 0.0:
        raise ValueError(f"lookahead_m must be >= 0, got {lookahead_m}.")

    pts = _as_path_xy(path_xy)
    k = pts.shape[0]
    psi = np.asarray(path_psi, dtype=np.float64)
    if psi.ndim != 1 or psi.shape[0] != k:
        raise ValueError(f"Expected path_psi with shape ({k},), got {psi.shape}.")
    v_ref = np.asarray(path_v_ref, dtype=np.float64)
    if v_ref.ndim != 1 or v_ref.shape[0] != k:
        raise ValueError(f"Expected path_v_ref with shape ({k},), got {v_ref.shape}.")

    p_st = _as_point_xy(p_stance_xy, "p_stance_xy")
    psi_st = float(psi_stance)
    s = compute_se2_progress_np(pts, psi) if path_s is None else _validate_path_s(path_s, k)

    if include_current:
        offsets = (
            np.zeros((1,), dtype=np.float64)
            if n == 1
            else np.linspace(0.0, lh, n, dtype=np.float64)
        )
    else:
        offsets = np.arange(1, n + 1, dtype=np.float64) * (lh / float(n))

    s_q = float(s_cursor) + offsets
    s_start = float(s[0])
    s_end = float(s[-1])
    eps = float(terminal_eps)

    if k == 1:
        x_w = np.full((n,), float(pts[0, 0]), dtype=np.float64)
        y_w = np.full((n,), float(pts[0, 1]), dtype=np.float64)
        psi_w = np.full((n,), float(psi[0]), dtype=np.float64)
        v_w = np.full((n,), float(v_ref[0]), dtype=np.float64)
        is_term = np.ones((n,), dtype=bool)
    else:
        is_term = s_q >= (s_end - eps)
        s_clamped = np.clip(s_q, s_start, s_end)
        idx_hi = np.clip(np.searchsorted(s, s_clamped, side="right"), 1, k - 1)
        idx_lo = idx_hi - 1

        s_a = s[idx_lo]
        s_b = s[idx_hi]
        ds_seg = s_b - s_a
        safe_ds = np.where(ds_seg > 1e-12, ds_seg, 1.0)
        alpha = np.where(ds_seg > 1e-12, (s_clamped - s_a) / safe_ds, 0.0)
        alpha = np.clip(alpha, 0.0, 1.0)

        x_w = pts[idx_lo, 0] + alpha * (pts[idx_hi, 0] - pts[idx_lo, 0])
        y_w = pts[idx_lo, 1] + alpha * (pts[idx_hi, 1] - pts[idx_lo, 1])
        v_w = v_ref[idx_lo] + alpha * (v_ref[idx_hi] - v_ref[idx_lo])

        dpsi_seg = np.asarray(wrap_to_pi_np(psi[idx_hi] - psi[idx_lo]), dtype=np.float64)
        psi_w = psi[idx_lo] + alpha * dpsi_seg

        if np.any(is_term):
            x_w = np.where(is_term, pts[-1, 0], x_w)
            y_w = np.where(is_term, pts[-1, 1], y_w)
            psi_w = np.where(is_term, psi[-1], psi_w)
            v_w = np.where(is_term, v_ref[-1], v_w)

    dx_w = x_w - p_st[0]
    dy_w = y_w - p_st[1]
    c_st = math.cos(psi_st)
    s_st = math.sin(psi_st)

    x_loc = c_st * dx_w + s_st * dy_w
    y_loc = -s_st * dx_w + c_st * dy_w
    psi_loc = np.asarray(wrap_to_pi_np(psi_w - psi_st), dtype=np.float64)

    out = np.empty((n, PATH_WAYPOINT_DIM), dtype=np.float64)
    out[:, 0] = x_loc
    out[:, 1] = y_loc
    out[:, 2] = np.cos(psi_loc)
    out[:, 3] = np.sin(psi_loc)
    out[:, 4] = v_w
    out[:, 5] = is_term.astype(np.float64)
    return out.astype(dtype, copy=False)


def encode_obstacles_local_np(
    obstacles: Sequence[DynamicObstacleTube] | np.ndarray | None,
    p_stance_xy: np.ndarray,
    psi_stance: float,
    *,
    t_query: float = 0.0,
    num_slots: int = DEFAULT_OBS_NUM_SLOTS,
    max_range_m: float | None = None,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Encode the nearest ``M`` dynamic obstacle tubes into ``F_stance`` (shape ``(M, 7)``).

    Output columns: ``[cx, cy, vx, vy, r, sigma_v, valid_mask]``.
      * Accepts a sequence of :class:`DynamicObstacleTube` (evaluated via
        ``center_at(t_query)`` and ``radius_at(t_query)``) or a raw array of shape
        ``(K, 6)`` ``[cx, cy, vx, vy, r, sigma_v]`` (or ``(K, 7)`` with trailing
        ``valid_mask``), propagated from ``t0 = 0.0`` by ``dt = max(0.0, t_query)``.
      * Ranks valid obstacles by surface signed distance ``||c_local||_2 - r_eff``
        ascending, tie-breaking deterministically by center distance then input index.
      * If ``max_range_m`` is given, excludes obstacles with ``surf_dist > max_range_m``.
      * Empty slots are strictly all ``0.0`` (including ``valid_mask = 0.0``).
    """
    m = int(num_slots)
    if m < 0:
        raise ValueError(f"num_slots must be >= 0, got {num_slots}.")
    p_st = _as_point_xy(p_stance_xy, "p_stance_xy")
    psi_st = float(psi_stance)
    t_q = float(t_query)

    out = np.zeros((m, OBS_TUBE_SLOT_DIM), dtype=np.float64)
    if m == 0 or obstacles is None:
        return out.astype(dtype, copy=False)

    if isinstance(obstacles, np.ndarray):
        arr = np.asarray(obstacles, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] not in (6, 7):
            raise ValueError(
                f"Expected obstacles array with shape (K, 6) or (K, 7), got {arr.shape}."
            )
        if arr.shape[0] == 0:
            return out.astype(dtype, copy=False)
        if arr.shape[1] == 7:
            keep = arr[:, 6] > 0.5
            arr = arr[keep]
            if arr.shape[0] == 0:
                return out.astype(dtype, copy=False)
        dt = max(0.0, t_q)
        v_w = arr[:, 2:4]
        c_w = arr[:, 0:2] + v_w * dt
        r0 = np.maximum(0.0, arr[:, 4])
        sigma_v = np.maximum(0.0, arr[:, 5])
        r_eff = r0 + sigma_v * dt
    else:
        obs_list = list(obstacles)
        if len(obs_list) == 0:
            return out.astype(dtype, copy=False)
        if isinstance(obs_list[0], DynamicObstacleTube):
            k = len(obs_list)
            c_w = np.empty((k, 2), dtype=np.float64)
            v_w = np.empty((k, 2), dtype=np.float64)
            r_eff = np.empty((k,), dtype=np.float64)
            sigma_v = np.empty((k,), dtype=np.float64)
            for i, obs in enumerate(obs_list):
                if not isinstance(obs, DynamicObstacleTube):
                    raise TypeError(
                        f"Mixed obstacle sequence element at index {i}: expected "
                        f"DynamicObstacleTube, got {type(obs).__name__}."
                    )
                c_w[i] = obs.center_at(t_q)
                v_w[i] = obs.vel_xy
                r_eff[i] = obs.radius_at(t_q)
                sigma_v[i] = obs.sigma_v
        else:
            return encode_obstacles_local_np(
                np.asarray(obs_list, dtype=np.float64),
                p_st,
                psi_st,
                t_query=t_q,
                num_slots=m,
                max_range_m=max_range_m,
                dtype=dtype,
            )

    dc_x = c_w[:, 0] - p_st[0]
    dc_y = c_w[:, 1] - p_st[1]
    c_st = math.cos(psi_st)
    s_st = math.sin(psi_st)

    cx_loc = c_st * dc_x + s_st * dc_y
    cy_loc = -s_st * dc_x + c_st * dc_y
    vx_loc = c_st * v_w[:, 0] + s_st * v_w[:, 1]
    vy_loc = -s_st * v_w[:, 0] + c_st * v_w[:, 1]

    center_dist = np.hypot(cx_loc, cy_loc)
    surf_dist = center_dist - r_eff

    if max_range_m is not None:
        in_range = surf_dist <= float(max_range_m)
        if not np.any(in_range):
            return out.astype(dtype, copy=False)
        cx_loc = cx_loc[in_range]
        cy_loc = cy_loc[in_range]
        vx_loc = vx_loc[in_range]
        vy_loc = vy_loc[in_range]
        r_eff = r_eff[in_range]
        sigma_v = sigma_v[in_range]
        center_dist = center_dist[in_range]
        surf_dist = surf_dist[in_range]

    orig_idx = np.arange(surf_dist.shape[0], dtype=np.int64)
    order = np.lexsort((orig_idx, center_dist, surf_dist))
    take = min(m, int(order.shape[0]))
    sel = order[:take]

    out[:take, 0] = cx_loc[sel]
    out[:take, 1] = cy_loc[sel]
    out[:take, 2] = vx_loc[sel]
    out[:take, 3] = vy_loc[sel]
    out[:take, 4] = r_eff[sel]
    out[:take, 5] = sigma_v[sel]
    out[:take, 6] = 1.0
    return out.astype(dtype, copy=False)


# ---------------------------------------------------------------------------
# SE2Path Container
# ---------------------------------------------------------------------------


@dataclass
class SE2Path:
    """Decoupled SE(2) reference polyline in world coordinates.

    Attributes:
        xy: Knot positions ``(K, 2)`` in meters (``float64``).
        psi: Decoupled heading yaw ``(K,)`` in radians, wrapped to ``[-pi, pi]``.
        v_ref: Reference translational speed ``(K,)`` in m/s (``float64``).
        s: Cumulative monotone progress ``(K,)`` in meters. Computed automatically via
           :func:`compute_se2_progress_np` when omitted.
    """

    xy: np.ndarray
    psi: np.ndarray
    v_ref: np.ndarray
    s: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.xy = _as_path_xy(self.xy).copy()
        k = self.xy.shape[0]
        psi_arr = np.asarray(self.psi, dtype=np.float64)
        if psi_arr.ndim == 0:
            psi_arr = np.full((k,), float(psi_arr), dtype=np.float64)
        if psi_arr.ndim != 1 or psi_arr.shape[0] != k:
            raise ValueError(f"Expected psi with shape ({k},), got {psi_arr.shape}.")
        self.psi = np.asarray(wrap_to_pi_np(psi_arr), dtype=np.float64).copy()

        v_arr = np.asarray(self.v_ref, dtype=np.float64)
        if v_arr.ndim == 0:
            v_arr = np.full((k,), float(v_arr), dtype=np.float64)
        if v_arr.ndim != 1 or v_arr.shape[0] != k:
            raise ValueError(f"Expected v_ref with shape ({k},), got {v_arr.shape}.")
        self.v_ref = v_arr.copy()

        if self.s is None:
            self.s = compute_se2_progress_np(self.xy, self.psi)
        else:
            self.s = _validate_path_s(self.s, k).copy()

    @classmethod
    def from_array(
        cls,
        knots: np.ndarray,
        *,
        s: np.ndarray | None = None,
        yaw_weight_m_per_rad: float = 0.0,
        stationary_yaw_scale: float = DEFAULT_YAW_PROGRESS_SCALE,
    ) -> SE2Path:
        """Build an :class:`SE2Path` from ``(K, 4)`` ``[x, y, psi, v_ref]`` or ``(K, 5)`` ``[..., s]``."""
        arr = np.asarray(knots, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] not in (4, 5):
            raise ValueError(f"Expected knots array with shape (K, 4) or (K, 5), got {arr.shape}.")
        if arr.shape[0] == 0:
            raise ValueError("Path must contain at least 1 knot (got K=0).")
        xy = arr[:, 0:2]
        psi = arr[:, 2]
        v_ref = arr[:, 3]
        if s is not None:
            s_use = s
        elif arr.shape[1] == 5:
            s_use = arr[:, 4]
        else:
            s_use = compute_se2_progress_np(
                xy,
                psi,
                yaw_weight_m_per_rad=yaw_weight_m_per_rad,
                stationary_yaw_scale=stationary_yaw_scale,
            )
        return cls(xy=xy, psi=psi, v_ref=v_ref, s=s_use)

    def to_array(self, *, include_s: bool = False) -> np.ndarray:
        """Export knots as ``(K, 4)`` ``[x, y, psi, v_ref]`` or ``(K, 5)`` ``[..., s]``."""
        assert self.s is not None
        cols = [self.xy, self.psi[:, None], self.v_ref[:, None]]
        if include_s:
            cols.append(self.s[:, None])
        return np.concatenate(cols, axis=1)

    def __len__(self) -> int:
        return int(self.xy.shape[0])

    @property
    def s_start(self) -> float:
        assert self.s is not None
        return float(self.s[0])

    @property
    def s_end(self) -> float:
        assert self.s is not None
        return float(self.s[-1])

    @property
    def total_length(self) -> float:
        assert self.s is not None
        return float(self.s[-1] - self.s[0])

    @property
    def spatial_length(self) -> float:
        return float(compute_arc_length_np(self.xy)[-1])

    @property
    def is_stationary(self) -> bool:
        return self.spatial_length < 1e-6

    def project_cursor(
        self,
        xy_query: np.ndarray,
        *,
        s_min: float | None = 0.0,
        s_max: float | None = None,
    ) -> tuple[float, float, int]:
        """Project ``xy_query`` onto this path within ``[s_min, s_max]``."""
        return project_cursor_onto_path_np(
            xy_query, self.xy, path_s=self.s, s_min=s_min, s_max=s_max
        )

    def resample_local(
        self,
        p_stance_xy: np.ndarray,
        psi_stance: float,
        *,
        s_cursor: float = 0.0,
        num_waypoints: int = DEFAULT_PATH_NUM_WAYPOINTS,
        lookahead_m: float = DEFAULT_PATH_LOOKAHEAD_M,
        include_current: bool = True,
        terminal_eps: float = 1e-5,
        dtype: np.dtype | type = np.float32,
    ) -> np.ndarray:
        """Resample this path into ``(N, 6)`` local ``F_stance`` waypoints."""
        return resample_path_local_np(
            self.xy,
            self.psi,
            self.v_ref,
            p_stance_xy,
            psi_stance,
            s_cursor=s_cursor,
            num_waypoints=num_waypoints,
            lookahead_m=lookahead_m,
            path_s=self.s,
            include_current=include_current,
            terminal_eps=terminal_eps,
            dtype=dtype,
        )


def _extract_chord_tangent_headings_np(
    pts: np.ndarray,
    *,
    min_seg_len_m: float = 0.05,
    fallback_yaw: float | None = None,
) -> np.ndarray:
    """Compute per-knot 2D tangent headings, inheriting across ``< min_seg_len_m`` chords."""
    m = pts.shape[0]
    default_yaw = 0.0 if fallback_yaw is None else float(fallback_yaw)
    if m == 1:
        return np.array([default_yaw], dtype=np.float64)

    dxy = np.diff(pts, axis=0)
    seg_len = np.hypot(dxy[:, 0], dxy[:, 1])
    valid = seg_len >= float(min_seg_len_m)
    seg_yaw = np.arctan2(dxy[:, 1], dxy[:, 0])

    # Pre-scan first valid segment for leading short chords; if none exist, keep default_yaw.
    valid_indices = np.flatnonzero(valid)
    first_valid_yaw = float(seg_yaw[int(valid_indices[0])]) if valid_indices.size > 0 else default_yaw

    psi_loc = np.empty((m,), dtype=np.float64)
    prev_valid: float | None = None
    for k in range(m - 1):
        if valid[k]:
            prev_valid = float(seg_yaw[k])
            psi_loc[k] = prev_valid
        elif prev_valid is not None:
            psi_loc[k] = prev_valid
        else:
            psi_loc[k] = first_valid_yaw
    psi_loc[m - 1] = psi_loc[m - 2]
    return psi_loc


def local_trajectory_to_se2_path_np(
    waypoints: np.ndarray,
    base_pos_odom: np.ndarray,
    base_yaw_odom: float,
    *,
    fallback_yaw: float | None = None,
) -> SE2Path:
    """Convert ``(M, 2)`` or ``(M, 3)`` ``F_base(t_obs)`` waypoints into an odom ``SE2Path``."""
    wp = np.asarray(waypoints, dtype=np.float64)
    if wp.ndim != 2 or wp.shape[1] not in (2, 3):
        raise ValueError(f"Expected waypoints with shape (M, 2) or (M, 3), got {wp.shape}.")
    m = wp.shape[0]
    if m < 1:
        raise ValueError(f"Expected at least 1 waypoint (M >= 1), got M={m}.")
    if not np.all(np.isfinite(wp)):
        raise ValueError("waypoints must contain finite values.")

    p_base = _as_point_xy(base_pos_odom, "base_pos_odom")
    if not np.all(np.isfinite(p_base)):
        raise ValueError("base_pos_odom must contain finite values.")
    psi_base = float(base_yaw_odom)
    if not math.isfinite(psi_base):
        raise ValueError(f"base_yaw_odom must be finite, got {base_yaw_odom}.")
    if fallback_yaw is not None and not math.isfinite(float(fallback_yaw)):
        raise ValueError(f"fallback_yaw must be finite, got {fallback_yaw}.")

    if wp.shape[1] == 3:
        psi_loc = wp[:, 2]
    else:
        psi_loc = _extract_chord_tangent_headings_np(wp[:, :2], fallback_yaw=fallback_yaw)

    c_b = math.cos(psi_base)
    s_b = math.sin(psi_base)
    x_odom = p_base[0] + c_b * wp[:, 0] - s_b * wp[:, 1]
    y_odom = p_base[1] + s_b * wp[:, 0] + c_b * wp[:, 1]
    xy_odom = np.stack((x_odom, y_odom), axis=1)
    psi_odom = np.asarray(wrap_to_pi_np(psi_base + psi_loc), dtype=np.float64)
    v_ref = np.zeros((m,), dtype=np.float64)
    return SE2Path(xy=xy_odom, psi=psi_odom, v_ref=v_ref)


def cache_se2_knots(path: SE2Path):
    """Cache scalar knots once per path for the small CPU projection and slicing loops."""
    return path.s.tolist(), path.xy[:, 0].tolist(), path.xy[:, 1].tolist(), path.psi.tolist()


def project_se2_cursor_np(knots, xy, yaw, cursor, search_ahead_m=1.2):
    """Project onto each segment in its progress metric, including zero-length XY chords."""
    s, x, y, psi = knots
    lo, hi = max(s[0], min(s[-1], cursor)), min(s[-1], cursor + search_ahead_m)
    qx, qy = float(xy[0]), float(xy[1])
    best, progress = math.inf, lo
    lat, heading = math.hypot(qx - x[0], qy - y[0]), psi[0]
    begin = max(0, bisect.bisect_left(s, lo) - 1)
    for i in range(begin, min(len(s) - 1, bisect.bisect_right(s, hi))):
        dx, dy, ds = x[i + 1] - x[i], y[i + 1] - y[i], s[i + 1] - s[i]
        ax, ay = qx - x[i], qy - y[i]
        dp = math.remainder(psi[i + 1] - psi[i], math.tau)
        weight = 0.25 if dx * dx + dy * dy < 1e-12 else 0.0
        ap = math.remainder(yaw - psi[i], math.tau)
        t = (ax * dx + ay * dy + weight * ap * dp) / max(
            dx * dx + dy * dy + weight * dp * dp, 1e-12
        )
        t = min(1.0, (hi - s[i]) / max(ds, 1e-12), max(0.0, (lo - s[i]) / max(ds, 1e-12), t))
        d2 = (ax - t * dx) ** 2 + (ay - t * dy) ** 2
        error = d2 + weight * (ap - t * dp) ** 2
        if error < best:
            best, progress, lat, heading = error, s[i] + ds * t, math.sqrt(d2), psi[i] + t * dp
    return max(lo, progress), lat, abs(math.remainder(yaw - heading, math.tau))


def terminal_foot_pair_np(path: SE2Path, width: float = G1_NOMINAL_STANCE_WIDTH):
    """Left/right sole centers and common heading at the terminal SE(2) knot."""
    yaw = float(path.psi[-1])
    offset = (0.5 * width) * np.array((-math.sin(yaw), math.cos(yaw)))
    return path.xy[-1] + offset, path.xy[-1] - offset, yaw


def terminal_pose_path(xy, yaw):
    return SE2Path(np.tile(np.asarray(xy)[:2], (2, 1)), float(yaw), 0.0)


def resample_ref_path_5d_np(
    path: SE2Path | None,
    p_td_xy: np.ndarray,
    psi_td: float,
    *,
    s_cursor: float = 0.0,
    num_waypoints: int = 12,
    lookahead_m: float = 3.0,
    stop_req: bool = False,
    p_mid_xy: np.ndarray | None = None,
    mid_yaw: float | None = None,
    is_terminal: bool = True,
    dtype: np.dtype | type = np.float32,
    knots=None,
) -> np.ndarray:
    """Resample ``SE2Path`` into ``(12, 5)`` ``[x, y, cos_psi, sin_psi, is_terminal]`` in ``F_td``."""
    n = int(num_waypoints)
    if n <= 0:
        raise ValueError(f"num_waypoints must be >= 1, got {num_waypoints}.")
    lh = float(lookahead_m)
    if lh < 0.0:
        raise ValueError(f"lookahead_m must be >= 0, got {lookahead_m}.")

    if stop_req or path is None:
        path = terminal_pose_path(
            p_td_xy if p_mid_xy is None else p_mid_xy, psi_td if mid_yaw is None else mid_yaw
        )
        knots, is_terminal = None, True
    s, x, y, psi = cache_se2_knots(path) if knots is None else knots
    out = np.empty((n, 5), dtype=dtype)
    dst = memoryview(out)
    st_x, st_y = float(p_td_xy[0]), float(p_td_xy[1])
    c, sn = math.cos(psi_td), math.sin(psi_td)
    step = lh / max(1, n - 1)
    hi = max(1, bisect.bisect_right(s, s_cursor))
    for i in range(n):
        q = max(s[0], s_cursor + i * step)
        end = q >= s[-1] - 1e-5
        if end:
            px, py, angle = x[-1], y[-1], psi[-1]
        else:
            while s[hi] <= q:
                hi += 1
            j = hi - 1
            t = (q - s[j]) / (s[hi] - s[j])
            px, py = x[j] + t * (x[hi] - x[j]), y[j] + t * (y[hi] - y[j])
            angle = psi[j] + t * math.remainder(psi[hi] - psi[j], math.tau)
        dx, dy = px - st_x, py - st_y
        dst[i, 0], dst[i, 1] = c * dx + sn * dy, c * dy - sn * dx
        dst[i, 2], dst[i, 3] = math.cos(angle - psi_td), math.sin(angle - psi_td)
        dst[i, 4] = float(is_terminal and end)
    return out


__all__ = [
    "DEFAULT_OBS_NUM_SLOTS",
    "DEFAULT_PATH_LOOKAHEAD_M",
    "DEFAULT_PATH_NUM_WAYPOINTS",
    "DEFAULT_YAW_PROGRESS_SCALE",
    "OBS_TUBE_SLOT_DIM",
    "PATH_WAYPOINT_DIM",
    "SE2Path",
    "compute_arc_length_np",
    "compute_se2_progress_np",
    "encode_obstacles_local_np",
    "local_trajectory_to_se2_path_np",
    "project_cursor_onto_path_np",
    "resample_path_local_np",
    "resample_ref_path_5d_np",
]
