"""Dependency-free Phase 2 inference and committed-plan encoding."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from supermimic.planner.ego_grid import EGO_GRID_CHANNELS
from supermimic.planner.footstep_sampler_np import (
    _PROJ_SAFETY_EPS,
    SAMPLER_CONT_HALF,
    SAMPLER_CONT_MID,
    SAMPLER_DEFAULT_LOG_STD_MAX,
    SAMPLER_DEFAULT_LOG_STD_MIN,
    SAMPLER_NUM_MODES,
    SAMPLER_OBS_STATE_DIM,
    SAMPLER_OBS_STATE_WITH_XI_DIM,
    SAMPLER_STEP_DT,
    SAMPLER_T_TICK_MAX,
    SAMPLER_T_TICK_MIN,
    DecodedSamplerOutput,
    decode_sampler_output_np,
)
from supermimic.planner.types import (
    G1_ELLIPSOID_LIMIT,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_RETARGET_PHI_MAX,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    FootstepTarget,
)

EGO_PATH_NUM_WAYPOINTS = 12
EGO_PATH_WAYPOINT_DIM = 5
EGO_PATH_LOOKAHEAD_M = 3.0
EGO_PATH_HEATMAP_SIGMA_M = 0.12
EGO_HORIZON = 6
EGO_HIDDEN_DIM = 128
EGO_RAW_DIM = 166
EGO_INPUT_NAMES = (
    "local_grid",
    "obs_state",
    "local_ref_path",
    "step_delta",
    "prev_plan_shifted",
    "h_prev",
)
EGO_OUTPUT_NAMES = ("raw_output", "h_next")
EGO_WEIGHT_SCHEMA = 5


def ego_input_shapes(obs_dim: int) -> tuple[tuple[int, ...], ...]:
    if obs_dim not in (34, 40):
        raise ValueError("Teacher obs_dim must be 34 or 40")
    return (
        (EGO_GRID_CHANNELS, 64, 64),
        (obs_dim,),
        (EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM),
        (3,),
        (28,),
        (EGO_HIDDEN_DIM,),
    )


def grid_coordinates() -> np.ndarray:
    axis = np.linspace(-1.0, 1.0, 4, dtype=np.float32)
    return np.stack(np.meshgrid(axis, axis, indexing="ij"))[None]


def grid_cell_centers() -> np.ndarray:
    """Return ``(1, 64, 64, 2)`` float32 grid cell centers in ``F_stance_td``."""
    x, y = np.meshgrid(
        -1.0 + 0.07 * (np.arange(64) + 0.5),
        -2.24 + 0.07 * (np.arange(64) + 0.5),
        indexing="ij",
    )
    return np.stack((x, y), axis=-1)[None].astype(np.float32, copy=False)


_DEFAULT_X_1D = (-1.0 + 0.07 * (np.arange(64) + 0.5)).astype(np.float32)
_DEFAULT_Y_1D = (-2.24 + 0.07 * (np.arange(64) + 0.5)).astype(np.float32)
_DEFAULT_CELL_XY = grid_cell_centers()
_DEFAULT_X0: float = float(_DEFAULT_X_1D[0])
_DEFAULT_X63: float = float(_DEFAULT_X_1D[63])
_DEFAULT_Y0: float = float(_DEFAULT_Y_1D[0])
_DEFAULT_Y63: float = float(_DEFAULT_Y_1D[63])
_DEFAULT_INV_RES: float = 1.0 / 0.07
_F32_ZERO = np.float32(0.0)
_F32_ONE = np.float32(1.0)
_F32_NEG80 = np.float32(-80.0)
_F32_POS80 = np.float32(80.0)
_SPLAT_TLS = threading.local()


def _get_splat_buffers(min_elems: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bufs = getattr(_SPLAT_TLS, "bufs", None)
    if bufs is None or bufs[0].size < min_elems:
        cap = max(min_elems, 11 * 64 * 64)
        bufs = (
            np.empty(cap, dtype=np.float32),
            np.empty(cap, dtype=np.float32),
            np.empty(64 * 64, dtype=np.float32),
        )
        _SPLAT_TLS.bufs = bufs
    return bufs


def _splat_single_default_grid(
    pts_2d: np.ndarray,
    out_2d: np.ndarray,
    sigma: float,
    pad: float,
    inv_2s2: np.float32,
) -> None:
    """Fast exact bounding-box splat for one polyline onto the default 64x64 grid."""
    pts_l = pts_2d.tolist()
    n_seg = len(pts_l) - 1

    # Skip zero-length segments and merge consecutive collinear same-direction segments.
    merged: list[tuple[float, float, float, float, float]] = []
    any_nondeg = False
    has_micro_seg = False
    for k in range(n_seg):
        x0, y0 = pts_l[k]
        x1, y1 = pts_l[k + 1]
        dx_s = x1 - x0
        dy_s = y1 - y0
        lk2 = dx_s * dx_s + dy_s * dy_s
        if lk2 == 0.0:
            continue
        any_nondeg = True
        if lk2 < 1e-6:
            has_micro_seg = True
        if merged and not has_micro_seg:
            px0, py0, px1, py1, pl2 = merged[-1]
            if px1 == x0 and py1 == y0 and pl2 >= 1e-4 and lk2 >= 1e-4:
                dvx1 = px1 - px0
                dvy1 = py1 - py0
                cross = dvx1 * dy_s - dvy1 * dx_s
                dot = dvx1 * dx_s + dvy1 * dy_s
                if dot > 0.0 and cross * cross <= 1e-10 * pl2 * lk2:
                    ndx = x1 - px0
                    ndy = y1 - py0
                    merged[-1] = (px0, py0, x1, y1, ndx * ndx + ndy * ndy)
                    continue
        merged.append((x0, y0, x1, y1, lk2))

    # All-zero-length (e.g. stop_req=True or stationary turn): evaluate point distance once.
    if not any_nondeg:
        xa, ya = pts_l[0]
        i0 = max(0, math.floor((xa - pad - _DEFAULT_X0) * _DEFAULT_INV_RES))
        i1 = min(64, math.ceil((xa + pad - _DEFAULT_X0) * _DEFAULT_INV_RES) + 1)
        j0 = max(0, math.floor((ya - pad - _DEFAULT_Y0) * _DEFAULT_INV_RES))
        j1 = min(64, math.ceil((ya + pad - _DEFAULT_Y0) * _DEFAULT_INV_RES) + 1)
        if i0 < i1 and j0 < j1:
            dx = _DEFAULT_X_1D[i0:i1] - np.float32(xa)
            dy = _DEFAULT_Y_1D[j0:j1] - np.float32(ya)
            d2 = (dx * dx)[:, None] + (dy * dy)[None, :]
            d2 *= inv_2s2
            np.exp(d2, out=out_2d[i0:i1, j0:j1])
        return

    # Prune segments whose expanded bbox cannot reach the grid (without clipping endpoints).
    gx_lo = _DEFAULT_X0 - pad
    gx_hi = _DEFAULT_X63 + pad
    gy_lo = _DEFAULT_Y0 - pad
    gy_hi = _DEFAULT_Y63 + pad

    if has_micro_seg:
        # Exact alpha formula fallback for sub-millimeter segments where +1e-8 reg matters.
        min_x = 1e9
        max_x = -1e9
        min_y = 1e9
        max_y = -1e9
        act_m: list[tuple[float, float, float, float, float]] = []
        for x0, y0, x1, y1, lk2 in merged:
            lx = min(x0, x1)
            hx = max(x0, x1)
            ly = min(y0, y1)
            hy = max(y0, y1)
            if hx < gx_lo or lx > gx_hi or hy < gy_lo or ly > gy_hi:
                continue
            act_m.append((x0, y0, x1 - x0, y1 - y0, lk2 + 1e-8))
            min_x = min(min_x, lx)
            max_x = max(max_x, hx)
            min_y = min(min_y, ly)
            max_y = max(max_y, hy)
        if not act_m:
            return
        i0 = max(0, math.floor((min_x - pad - _DEFAULT_X0) * _DEFAULT_INV_RES))
        i1 = min(64, math.ceil((max_x + pad - _DEFAULT_X0) * _DEFAULT_INV_RES) + 1)
        j0 = max(0, math.floor((min_y - pad - _DEFAULT_Y0) * _DEFAULT_INV_RES))
        j1 = min(64, math.ceil((max_y + pad - _DEFAULT_Y0) * _DEFAULT_INV_RES) + 1)
        if i0 >= i1 or j0 >= j1:
            return
        hu = i1 - i0
        wu = j1 - j0
        xs = _DEFAULT_X_1D[i0:i1]
        ys = _DEFAULT_Y_1D[j0:j1]
        d2_min = np.full((hu, wu), np.float32(np.inf), dtype=np.float32)
        for x0, y0, vx0, vy0, l2r in act_m:
            dx = xs[:, None] - np.float32(x0)
            dy = ys[None, :] - np.float32(y0)
            vxf = np.float32(vx0)
            vyf = np.float32(vy0)
            alpha = np.clip((dx * vxf + dy * vyf) / np.float32(l2r), _F32_ZERO, _F32_ONE)
            ex = dx - alpha * vxf
            ey = dy - alpha * vyf
            np.minimum(d2_min, ex * ex + ey * ey, out=d2_min)
        d2_min *= inv_2s2
        np.exp(d2_min, out=out_2d[i0:i1, j0:j1])
        return

    ux_l: list[float] = []
    uy_l: list[float] = []
    mu_l: list[float] = []
    mn_l: list[float] = []
    hl_l: list[float] = []
    min_x = 1e9
    max_x = -1e9
    min_y = 1e9
    max_y = -1e9
    for x0, y0, x1, y1, lk2 in merged:
        lx = min(x0, x1)
        hx = max(x0, x1)
        ly = min(y0, y1)
        hy = max(y0, y1)
        if hx < gx_lo or lx > gx_hi or hy < gy_lo or ly > gy_hi:
            continue
        min_x = min(min_x, lx)
        max_x = max(max_x, hx)
        min_y = min(min_y, ly)
        max_y = max(max_y, hy)
        seg_len = math.sqrt(lk2)
        inv_len = 1.0 / seg_len
        ux0 = (x1 - x0) * inv_len
        uy0 = (y1 - y0) * inv_len
        mx0 = 0.5 * (x0 + x1)
        my0 = 0.5 * (y0 + y1)
        ux_l.append(ux0)
        uy_l.append(uy0)
        mu_l.append(mx0 * ux0 + my0 * uy0)
        mn_l.append(my0 * ux0 - mx0 * uy0)
        hl_l.append(0.5 * seg_len)

    k = len(ux_l)
    if k == 0:
        return

    i0 = max(0, math.floor((min_x - pad - _DEFAULT_X0) * _DEFAULT_INV_RES))
    i1 = min(64, math.ceil((max_x + pad - _DEFAULT_X0) * _DEFAULT_INV_RES) + 1)
    j0 = max(0, math.floor((min_y - pad - _DEFAULT_Y0) * _DEFAULT_INV_RES))
    j1 = min(64, math.ceil((max_y + pad - _DEFAULT_Y0) * _DEFAULT_INV_RES) + 1)
    if i0 >= i1 or j0 >= j1:
        return

    hu = i1 - i0
    wu = j1 - j0
    xs = _DEFAULT_X_1D[i0:i1]
    ys = _DEFAULT_Y_1D[j0:j1]
    n_tot = k * hu * wu
    buf1, buf2, d2_buf = _get_splat_buffers(n_tot)

    if k == 1:
        ux0_f = np.float32(ux_l[0])
        uy0_f = np.float32(uy_l[0])
        b1 = buf1[: hu * wu].reshape(hu, wu)
        b2 = buf2[: hu * wu].reshape(hu, wu)
        np.add((xs * ux0_f - np.float32(mu_l[0]))[:, None], (ys * uy0_f)[None, :], out=b1)
        np.abs(b1, out=b1)
        b1 -= np.float32(hl_l[0])
        np.maximum(b1, _F32_ZERO, out=b1)
        b1 *= b1
        np.subtract((ys * ux0_f - np.float32(mn_l[0]))[None, :], (xs * uy0_f)[:, None], out=b2)
        b2 *= b2
        b1 += b2
        b1 *= inv_2s2
        np.exp(b1, out=out_2d[i0:i1, j0:j1])
        return

    params = np.array((ux_l, uy_l, mu_l, mn_l, hl_l), dtype=np.float32)
    u_xy = params[:2].reshape(2 * k, 1)
    u_xs = u_xy * xs[None, :]  # (2k, hu): [:k] = ux*xs, [k:] = uy*xs
    u_ys = u_xy * ys[None, :]  # (2k, wu): [:k] = ux*ys, [k:] = uy*ys
    cx = u_xs[:k]
    cx -= params[2, :, None]
    tx = u_xs[k:]
    tx += params[3, :, None]
    ty = u_ys[:k]
    cy = u_ys[k:]

    if hu > wu:
        # Put the longer spatial axis innermost (k, wu, hu) for wider SIMD lanes.
        b1 = buf1[:n_tot].reshape(k, wu, hu)
        b2 = buf2[:n_tot].reshape(k, wu, hu)
        np.add(cy[:, :, None], cx[:, None, :], out=b1)
        np.abs(b1, out=b1)
        b1 -= params[4, :, None, None]
        np.maximum(b1, _F32_ZERO, out=b1)
        b1 *= b1
        np.subtract(ty[:, :, None], tx[:, None, :], out=b2)
        b2 *= b2
        b1 += b2
        d2 = d2_buf[: hu * wu].reshape(wu, hu)
        b1.min(axis=0, out=d2)
        d2 *= inv_2s2
        np.exp(d2, out=d2)
        out_2d[i0:i1, j0:j1] = d2.T
    else:
        b1 = buf1[:n_tot].reshape(k, hu, wu)
        b2 = buf2[:n_tot].reshape(k, hu, wu)
        np.add(cx[:, :, None], cy[:, None, :], out=b1)
        np.abs(b1, out=b1)
        b1 -= params[4, :, None, None]
        np.maximum(b1, _F32_ZERO, out=b1)
        b1 *= b1
        np.subtract(ty[:, None, :], tx[:, :, None], out=b2)
        b2 *= b2
        b1 += b2
        d2 = d2_buf[: hu * wu].reshape(hu, wu)
        b1.min(axis=0, out=d2)
        d2 *= inv_2s2
        np.exp(d2, out=out_2d[i0:i1, j0:j1])


_DEFAULT_SIGMA_PAD: float = max(0.60, 5.0 * EGO_PATH_HEATMAP_SIGMA_M)
_DEFAULT_INV_2S2 = np.float32(-1.0 / (2.0 * EGO_PATH_HEATMAP_SIGMA_M * EGO_PATH_HEATMAP_SIGMA_M))


def splat_ref_path_heatmap_np(
    local_ref_path: np.ndarray,
    *,
    cell_xy: np.ndarray | None = None,
    sigma_m: float = EGO_PATH_HEATMAP_SIGMA_M,
) -> np.ndarray:
    """Splat ``local_ref_path`` polyline into a ``(B, 1, 64, 64)`` or ``(1, 64, 64)`` heatmap."""
    sigma = float(sigma_m)
    if sigma <= 0.0 or not np.isfinite(sigma):
        raise ValueError(f"sigma_m must be finite and > 0, got {sigma_m}")
    ref = (
        local_ref_path
        if isinstance(local_ref_path, np.ndarray) and local_ref_path.dtype == np.float32
        else np.asarray(local_ref_path, dtype=np.float32)
    )
    single = ref.ndim == 2
    if single:
        if ref.shape[0] < 2 or ref.shape[1] < 2:
            raise ValueError(
                f"Expected local_ref_path with shape (B, 12, 5) or (12, 5), got {(1, *ref.shape)}"
            )
    elif ref.ndim != 3 or ref.shape[1] < 2 or ref.shape[2] < 2:
        raise ValueError(
            f"Expected local_ref_path with shape (B, 12, 5) or (12, 5), got {ref.shape}"
        )

    use_default = cell_xy is None or cell_xy is _DEFAULT_CELL_XY
    if not use_default:
        q = np.asarray(cell_xy, dtype=np.float32)
        if q.ndim == 3:
            q = q[None]
        if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != 2:
            raise ValueError(f"Expected cell_xy with shape (1, H, W, 2), got {q.shape}")
        if (
            q.shape == (1, 64, 64, 2)
            and float(q[0, 0, 0, 0]) == _DEFAULT_X0
            and float(q[0, 0, 0, 1]) == _DEFAULT_Y0
            and float(q[0, 63, 63, 0]) == _DEFAULT_X63
            and float(q[0, 63, 63, 1]) == _DEFAULT_Y63
            and np.array_equal(q, _DEFAULT_CELL_XY)
        ):
            use_default = True

    if sigma == EGO_PATH_HEATMAP_SIGMA_M:
        pad = _DEFAULT_SIGMA_PAD
        inv_2s2 = _DEFAULT_INV_2S2
    else:
        pad = max(0.60, 5.0 * sigma)
        inv_2s2 = np.float32(-1.0 / (2.0 * sigma * sigma))

    if use_default:
        if single:
            heat = np.zeros((1, 64, 64), dtype=np.float32)
            _splat_single_default_grid(ref[:, :2], heat[0], sigma, pad, inv_2s2)
            return heat
        batch = ref.shape[0]
        heat = np.zeros((batch, 1, 64, 64), dtype=np.float32)
        pts = ref[..., :2]
        for b in range(batch):
            _splat_single_default_grid(pts[b], heat[b, 0], sigma, pad, inv_2s2)
        return heat

    # General fallback for arbitrary custom cell_xy grids (skips degenerate segments cleanly).
    if single:
        ref = ref[None]
    batch = ref.shape[0]
    pts = ref[..., :2]
    a = pts[:, :-1, :]
    v = pts[:, 1:, :] - a
    l2_raw = v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1]
    l2 = l2_raw + np.float32(1e-8)

    h, w = q.shape[1], q.shape[2]
    qx = q[..., 0]
    qy = q[..., 1]
    d2_min = np.full((batch, h, w), np.float32(np.inf), dtype=np.float32)
    active_seg_mask = np.any(l2_raw > _F32_ZERO, axis=0)
    if not bool(np.any(active_seg_mask)):
        dx = qx - pts[:, 0, 0][:, None, None]
        dy = qy - pts[:, 0, 1][:, None, None]
        d2_min = dx * dx + dy * dy
    else:
        for k in np.flatnonzero(active_seg_mask).tolist():
            vx_k = v[:, k, 0][:, None, None]
            vy_k = v[:, k, 1][:, None, None]
            dx = qx - a[:, k, 0][:, None, None]
            dy = qy - a[:, k, 1][:, None, None]
            alpha = np.clip(
                (dx * vx_k + dy * vy_k) / l2[:, k][:, None, None],
                _F32_ZERO,
                _F32_ONE,
            )
            ex = dx - alpha * vx_k
            ey = dy - alpha * vy_k
            np.minimum(d2_min, ex * ex + ey * ey, out=d2_min)

    d2_min *= inv_2s2
    np.exp(d2_min, out=d2_min)
    heat = d2_min[:, None, :, :]
    return heat[0] if single else heat


class EgoSampler(Protocol):
    obs_dim: int

    def forward_raw(self, *inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class PlanKStep:
    """One alternating plan, with at most six valid world-frame targets."""

    steps: tuple[FootstepTarget, ...]

    def __post_init__(self) -> None:
        if len(self.steps) > EGO_HORIZON:
            raise ValueError("Teacher plans contain at most six steps")
        if any(a.foot == b.foot for a, b in zip(self.steps, self.steps[1:])):
            raise ValueError("Teacher steps must alternate feet")

    def encode_history(self, stance: np.ndarray, yaw: float, swing_foot: int) -> np.ndarray:
        history = np.zeros(28, dtype=np.float32)
        for k, step in enumerate(self.steps[:4]):
            if step.foot != (swing_foot if k % 2 == 0 else 1 - swing_foot):
                break
            dx = float(step.pos[0]) - float(stance[0])
            dy = float(step.pos[1]) - float(stance[1])
            c, s = math.cos(yaw), math.sin(yaw)
            angle = step.yaw - yaw
            history[6 * k : 6 * k + 6] = (
                c * dx + s * dy,
                c * dy - s * dx,
                math.cos(angle),
                math.sin(angle),
                step.step_duration,
                step.is_stop,
            )
            history[24 + k] = 1
            stance, yaw = step.pos, step.yaw
        return history


_EGO_CONT_MID_F32 = np.asarray(SAMPLER_CONT_MID, dtype=np.float32)
_EGO_CONT_HALF_F32 = np.asarray(SAMPLER_CONT_HALF, dtype=np.float32)
_EGO_SIGN_Y_POS = np.array((1.0, -1.0, 1.0, -1.0, 1.0, -1.0), dtype=np.float32)
_EGO_SIGN_Y_NEG = np.array((-1.0, 1.0, -1.0, 1.0, -1.0, 1.0), dtype=np.float32)
_EGO_DECODE_ALLOWED_KWARGS = frozenset(
    {
        "sample",
        "quantize_duration",
        "project_kinematics",
        "enforce_u1_lock",
        "phi",
        "active_t1",
        "active_stop1",
        "first_swing_is_left",
        "rng",
        "log_std_min",
        "log_std_max",
        "stop_threshold",
    }
)
_EGO_ELL_TARGET: float = float(G1_ELLIPSOID_LIMIT) * (1.0 - _PROJ_SAFETY_EPS) ** 2
_EGO_REV_TARGET: float = float(G1_MIN_ANTI_CROSSOVER_Y) + _PROJ_SAFETY_EPS
_EGO_INV_STEP_DT: float = 1.0 / float(SAMPLER_STEP_DT)


def _decode_ego_single_fast(
    raw: np.ndarray,
    obs: np.ndarray,
    *,
    quantize_duration: bool,
    project_kinematics: bool,
    enforce_u1_lock: bool,
    phi: float | None,
    active_t1: float | None,
    active_stop1: float | bool | None,
    first_swing_is_left: bool | None,
    log_std_min: float,
    log_std_max: float,
    stop_threshold: float,
) -> DecodedSamplerOutput:
    """Fast scalar-projected single-sample decoder (exact match to ``decode_sampler_output_np``)."""
    pi_logits = raw[:3]
    p0 = float(pi_logits[0])
    p1 = float(pi_logits[1])
    p2 = float(pi_logits[2])
    pmax = max(p0, p1, p2)
    e0 = math.exp(p0 - pmax)
    e1 = math.exp(p1 - pmax)
    e2 = math.exp(p2 - pmax)
    inv_s = 1.0 / (e0 + e1 + e2)
    pi_probs = np.array((e0 * inv_s, e1 * inv_s, e2 * inv_s), dtype=np.float32)

    cont = raw[3:147].reshape(3, 6, 4, 2)
    mu = cont[..., 0]
    log_std = np.minimum(
        np.maximum(cont[..., 1], np.float32(log_std_min)),
        np.float32(log_std_max),
    )

    sl_arr = raw[147:165].reshape(3, 6)
    sl_clamped = np.minimum(np.maximum(sl_arr, np.float32(-88.0)), np.float32(88.0))
    stop_probs = (_F32_ONE / (_F32_ONE + np.exp(-sl_clamped))).astype(np.float32, copy=False)

    first_swing_logit = raw[165:166]
    fs_l = float(first_swing_logit[0])
    fs_zc = max(-88.0, min(88.0, fs_l))
    fs_prob = np.asarray(1.0 / (1.0 + math.exp(-fs_zc)), dtype=np.float32)

    o0 = float(obs[0])
    o1 = float(obs[1])
    o2 = float(obs[2])
    if o0 >= o1 and o0 >= o2:
        mode_i = 0
    elif o1 >= o2:
        mode_i = 1
    else:
        mode_i = 2
    mode_arr = np.asarray(mode_i, dtype=np.int64)

    ds_fs_left = bool(first_swing_is_left) if first_swing_is_left is not None else (fs_l >= 0.0)
    if mode_i == MODE_LEFT_SWING:
        eff_fs_left_b = True
        s0 = 1.0
    elif mode_i == MODE_RIGHT_SWING:
        eff_fs_left_b = False
        s0 = -1.0
    else:
        eff_fs_left_b = ds_fs_left
        s0 = 1.0 if eff_fs_left_b else -1.0
    eff_fs_left = np.asarray(eff_fs_left_b, dtype=bool)
    sign_y = (_EGO_SIGN_Y_POS if s0 > 0.0 else _EGO_SIGN_Y_NEG).copy()

    if phi is None:
        sp = max(0.0, min(1.0, float(obs[3])))
        phi_f = max(0.0, min(1.0, math.atan2(sp, float(obs[4])) / math.pi))
    else:
        phi_f = max(0.0, min(1.0, float(phi)))
    phi_arr = np.asarray(phi_f, dtype=np.float32)
    u1_locked_b = bool(
        enforce_u1_lock
        and (mode_i != MODE_DS_STOP)
        and (float(phi_arr) > float(np.float32(G1_RETARGET_PHI_MAX)))
    )
    u1_locked = np.asarray(u1_locked_b, dtype=bool)

    if u1_locked_b:
        dx_l = float(obs[14])
        dy_l = float(obs[15])
        cos_l = float(obs[17])
        sin_l = float(obs[18])
        dpsi_l = math.atan2(sin_l, cos_l)
        if active_t1 is not None:
            t1_l = float(active_t1)
        else:
            denom = max(1.0 - float(phi_arr), 1.0e-6)
            t1_l = max(G1_STEP_T_MIN, min(G1_STEP_T_MAX, float(obs[5]) / denom))
        s1_l = (1.0 if float(active_stop1) >= 0.5 else 0.0) if active_stop1 is not None else 0.0
    else:
        dx_l = dy_l = cos_l = sin_l = dpsi_l = t1_l = s1_l = 0.0

    # Exact float32 pretanh -> physical squash in 1 tiny vectorized op (72 floats)
    phys_f32 = _EGO_CONT_MID_F32 + _EGO_CONT_HALF_F32 * np.tanh(mu)
    phys_l = phys_f32.tolist()
    sp_l = stop_probs.tolist()
    stop_thr = float(np.float32(stop_threshold))

    rev_min = float(G1_MIN_ANTI_CROSSOVER_Y)
    rev_target = _EGO_REV_TARGET
    ell_target = _EGO_ELL_TARGET
    dx_bwd_neg = -float(G1_MAX_DX_BWD)
    dx_fwd = float(G1_MAX_DX_FWD)
    dy_min = float(G1_MIN_LATERAL_Y)
    dy_max = float(G1_MAX_LATERAL_Y)
    dy_nom = float(G1_NOMINAL_STANCE_WIDTH)
    dpsi_in_neg = -float(G1_MAX_DPSI_INWARD)
    dpsi_out_pos = float(G1_MAX_DPSI_OUTWARD)
    t_min = float(G1_STEP_T_MIN)
    step_dt = float(SAMPLER_STEP_DT)
    inv_dt = _EGO_INV_STEP_DT
    tick_min = int(SAMPLER_T_TICK_MIN)
    tick_max = int(SAMPLER_T_TICK_MAX)

    raw_rows: list[list[tuple[float, float, float, float]]] = []
    se2_rows: list[list[tuple[float, float, float, float, float, float]]] = []
    sf_rows: list[list[float]] = []

    for m in range(3):
        pm = phys_l[m]
        spm = sp_l[m]
        prev_stopped = False
        r_m: list[tuple[float, float, float, float]] = []
        s_m: list[tuple[float, float, float, float, float, float]] = []
        f_m: list[float] = []
        for k in range(6):
            sy = s0 if (k & 1) == 0 else -s0
            if k >= 1 and prev_stopped:
                dy_h = sy * dy_nom
                r_m.append((0.0, dy_h, 0.0, t_min))
                s_m.append((0.0, dy_h, 1.0, 0.0, t_min, 1.0))
                f_m.append(1.0)
                continue

            if k == 0 and u1_locked_b:
                dx_c = dx_l
                dy_c = dy_l
                yaw = dpsi_l
                c_y = cos_l
                s_y = sin_l
                tk = t1_l
                sf = s1_l
            else:
                pk = pm[k]
                dx_a = pk[0]
                dy_signed = pk[1]
                dpsi_signed = pk[2]
                tk = pk[3]
                if project_kinematics:
                    # dpsi_signed from tanh is in [-0.22, +0.45] << pi, so no angle wrap needed.
                    dx_c = max(dx_bwd_neg, min(dx_fwd, dx_a))
                    dy_out = max(dy_min, min(dy_max, dy_signed))
                    yaw = sy * max(dpsi_in_neg, min(dpsi_out_pos, dpsi_signed))

                    c_yw = math.cos(yaw)
                    s_yw = math.sin(yaw)
                    s_sgn = sy * s_yw
                    lat_rev = c_yw * dy_out - s_sgn * dx_c
                    if lat_rev < rev_min:
                        deficit = max(0.0, rev_target - lat_rev)
                        dy_cand = dy_out + deficit * c_yw
                        dx_cand = dx_c - deficit * s_sgn
                        if dy_cand > dy_max:
                            dy_f = dy_max
                            dx_f = (c_yw * dy_max - rev_target) / s_sgn if abs(s_sgn) > 1.0e-12 else dx_cand
                        elif dx_cand < dx_bwd_neg:
                            dx_f = dx_bwd_neg
                            dy_f = (rev_target + s_sgn * dx_bwd_neg) / c_yw
                        elif dx_cand > dx_fwd:
                            dx_f = dx_fwd
                            dy_f = (rev_target + s_sgn * dx_fwd) / c_yw
                        else:
                            dx_f = dx_cand
                            dy_f = dy_cand
                        dx_c = max(dx_bwd_neg, min(dx_fwd, dx_f))
                        dy_out = max(dy_min, min(dy_max, dy_f))

                    dx_lim = dx_fwd if dx_c >= 0.0 else float(G1_MAX_DX_BWD)
                    dy_off = dy_out - dy_nom
                    ell = (dx_c / dx_lim) ** 2 + (dy_off / 0.16) ** 2 + (yaw / 0.52) ** 2
                    if ell > ell_target:
                        scale = math.sqrt(ell_target / ell)
                        dx_c *= scale
                        dy_out = dy_nom + dy_off * scale
                        yaw *= scale
                        c_yw = math.cos(yaw)
                        s_yw = math.sin(yaw)
                        s_sgn = sy * s_yw

                    lat_rev2 = c_yw * dy_out - s_sgn * dx_c
                    if lat_rev2 < rev_min:
                        if dy_out < dy_nom:
                            dy_need = min(dy_nom, (rev_target + s_sgn * dx_c) / c_yw)
                            dy_out = max(dy_out, dy_need)
                        lat_rev3 = c_yw * dy_out - s_sgn * dx_c
                        if lat_rev3 < rev_min and abs(s_sgn) > 1.0e-12:
                            dx_c = max(dx_bwd_neg, min(dx_fwd, (c_yw * dy_out - rev_target) / s_sgn))

                    dy_c = sy * dy_out
                    c_y = c_yw
                    s_y = s_yw
                else:
                    dx_c = dx_a
                    dy_c = sy * dy_signed
                    yaw = sy * dpsi_signed
                    c_y = math.cos(yaw)
                    s_y = math.sin(yaw)

                if quantize_duration:
                    ticks = max(tick_min, min(tick_max, round(tk * inv_dt)))
                    tk = ticks * step_dt

                sf = 1.0 if spm[k] >= stop_thr else 0.0

            if sf >= 0.5:
                prev_stopped = True
            r_m.append((dx_c, dy_c, yaw, tk))
            s_m.append((dx_c, dy_c, c_y, s_y, tk, sf))
            f_m.append(sf)
        raw_rows.append(r_m)
        se2_rows.append(s_m)
        sf_rows.append(f_m)

    steps_raw = np.array(raw_rows, dtype=np.float32)
    steps_se2 = np.array(se2_rows, dtype=np.float32)
    stop_flags = np.array(sf_rows, dtype=np.float32)

    return DecodedSamplerOutput(
        steps_se2=steps_se2,
        steps_raw=steps_raw,
        stop_flags=stop_flags,
        stop_probs=stop_probs,
        pi_logits=pi_logits,
        pi_probs=pi_probs,
        mu=mu,
        log_std=log_std,
        first_swing_logit=first_swing_logit,
        first_swing_prob=fs_prob,
        first_swing_is_left=eff_fs_left,
        u1_locked=u1_locked,
        sign_y=sign_y,
        mode=mode_arr,
        phi=phi_arr,
        raw_output=raw,
    )


def decode_ego_output(raw_output: np.ndarray, obs_state: np.ndarray, **kwargs):
    if (
        not kwargs.get("sample", False)
        and _EGO_DECODE_ALLOWED_KWARGS.issuperset(kwargs)
    ):
        raw = (
            raw_output
            if isinstance(raw_output, np.ndarray) and raw_output.dtype == np.float32
            else np.asarray(raw_output, dtype=np.float32)
        )
        obs = (
            obs_state
            if isinstance(obs_state, np.ndarray) and obs_state.dtype == np.float32
            else np.asarray(obs_state, dtype=np.float32)
        )
        if (
            raw.ndim == 1
            and obs.ndim == 1
            and raw.shape[0] == EGO_RAW_DIM
            and obs.shape[0] in (SAMPLER_OBS_STATE_DIM, SAMPLER_OBS_STATE_WITH_XI_DIM)
        ):
            phi_kw = kwargs.get("phi")
            t1_kw = kwargs.get("active_t1")
            s1_kw = kwargs.get("active_stop1")
            fs_kw = kwargs.get("first_swing_is_left")
            if (
                (phi_kw is None or np.ndim(phi_kw) == 0)
                and (t1_kw is None or np.ndim(t1_kw) == 0)
                and (s1_kw is None or np.ndim(s1_kw) == 0)
                and (fs_kw is None or np.ndim(fs_kw) == 0)
            ):
                return _decode_ego_single_fast(
                    raw,
                    obs,
                    quantize_duration=bool(kwargs.get("quantize_duration", True)),
                    project_kinematics=bool(kwargs.get("project_kinematics", True)),
                    enforce_u1_lock=bool(kwargs.get("enforce_u1_lock", True)),
                    phi=None if phi_kw is None else float(phi_kw),
                    active_t1=None if t1_kw is None else float(t1_kw),
                    active_stop1=None if s1_kw is None else float(s1_kw),
                    first_swing_is_left=None if fs_kw is None else bool(fs_kw),
                    log_std_min=float(kwargs.get("log_std_min", SAMPLER_DEFAULT_LOG_STD_MIN)),
                    log_std_max=float(kwargs.get("log_std_max", SAMPLER_DEFAULT_LOG_STD_MAX)),
                    stop_threshold=float(kwargs.get("stop_threshold", 0.5)),
                )
    return decode_sampler_output_np(
        raw_output, obs_state, horizon_steps=EGO_HORIZON, num_modes=SAMPLER_NUM_MODES, **kwargs
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    t = np.maximum(x, _F32_NEG80)
    np.negative(t, out=t)
    np.exp(t, out=t)
    t += _F32_ONE
    np.reciprocal(t, out=t)
    return t


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _silu_inplace(x: np.ndarray, tmp: np.ndarray | None = None) -> np.ndarray:
    if tmp is None:
        t = np.maximum(x, _F32_NEG80)
    else:
        t = tmp
        np.maximum(x, _F32_NEG80, out=t)
    np.negative(t, out=t)
    np.exp(t, out=t)
    t += _F32_ONE
    np.reciprocal(t, out=t)
    x *= t
    return x


class NumpyEgoFootstepSampler:
    """The CNN, PathHeatmapSplat, and PyTorch-compatible GRU gates, evaluated with NumPy only."""

    def __init__(self, obs_dim: int, weights: dict[str, np.ndarray]):
        self.obs_dim = obs_dim
        self.input_shapes = ego_input_shapes(obs_dim)
        layout = {
            "grid_proj": (128, 384),
            "path_fc": (64, EGO_PATH_NUM_WAYPOINTS * EGO_PATH_WAYPOINT_DIM),
            "state_fc1": (64, obs_dim + 31),
            "state_fc2": (64, 64),
            "head_fc": (128, 128),
            "head_out": (EGO_RAW_DIM, 128),
            "bottleneck": (24, 66, 1, 1),
        }
        layout.update(
            {
                f"convs.{i}": (b, a, 3, 3)
                for i, (a, b) in enumerate(
                    zip((EGO_GRID_CHANNELS + 1, 16, 32, 48), (16, 32, 48, 64), strict=True)
                )
            }
        )
        shapes = {f"{key}.weight": shape for key, shape in layout.items()}
        shapes.update({f"{key}.bias": (shape[0],) for key, shape in layout.items()})
        shapes.update(
            {
                "gru.weight_ih": (384, 256),
                "gru.weight_hh": (384, 128),
                "gru.bias_ih": (384,),
                "gru.bias_hh": (384,),
            }
        )
        self.weights = {}
        for key, shape in shapes.items():
            if key not in weights:
                raise ValueError(f"Missing Teacher weight {key}")
            arr = np.array(weights[key], dtype=np.float32, order="C", copy=True)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(
                    f"Invalid Teacher weight {key}, expected finite values of shape {shape}"
                )
            self.weights[key] = arr
        self._coords = grid_coordinates()
        self._coords_nhwc = np.ascontiguousarray(self._coords[0].transpose(1, 2, 0))
        self._cell_xy = _DEFAULT_CELL_XY

        # Pre-cache C-contiguous transposed weights (self.weights remains untouched for save_npz).
        self._conv_w_t: tuple[np.ndarray, ...] = tuple(
            np.ascontiguousarray(
                self.weights[f"convs.{i}.weight"].reshape(self.weights[f"convs.{i}.weight"].shape[0], -1).T
            )
            for i in range(4)
        )
        self._conv_b: tuple[np.ndarray, ...] = tuple(self.weights[f"convs.{i}.bias"] for i in range(4))
        self._bn_w_t: np.ndarray = np.ascontiguousarray(self.weights["bottleneck.weight"][:, :, 0, 0].T)
        self._bn_b: np.ndarray = self.weights["bottleneck.bias"]
        self._lin_w_t: dict[str, np.ndarray] = {
            name: np.ascontiguousarray(self.weights[f"{name}.weight"].T)
            for name in ("grid_proj", "path_fc", "state_fc1", "state_fc2", "head_fc", "head_out")
        }
        self._lin_b: dict[str, np.ndarray] = {
            name: self.weights[f"{name}.bias"]
            for name in ("grid_proj", "path_fc", "state_fc1", "state_fc2", "head_fc", "head_out")
        }
        self._gru_w_ih_t: np.ndarray = np.ascontiguousarray(self.weights["gru.weight_ih"].T)
        self._gru_b_ih: np.ndarray = self.weights["gru.bias_ih"]
        self._gru_w_hh_t: np.ndarray = np.ascontiguousarray(self.weights["gru.weight_hh"].T)
        self._gru_b_hh: np.ndarray = self.weights["gru.bias_hh"]

        # Reusable single-sample NCHW buffers preserving exact (ci, 3, 3) dot order (zero transposes).
        self._conv_w_nchw: tuple[np.ndarray, ...] = tuple(
            np.ascontiguousarray(
                self.weights[f"convs.{i}.weight"].reshape(self.weights[f"convs.{i}.weight"].shape[0], -1)
            )
            for i in range(4)
        )
        self._conv_b_col: tuple[np.ndarray, ...] = tuple(
            self.weights[f"convs.{i}.bias"][:, None] for i in range(4)
        )
        self._bn_w_nchw: np.ndarray = np.ascontiguousarray(self.weights["bottleneck.weight"][:, :, 0, 0])
        self._bn_b_col: np.ndarray = self.weights["bottleneck.bias"][:, None]
        self._pad_nchw: tuple[np.ndarray, ...] = tuple(
            np.zeros((c, h + 2, w + 2), dtype=np.float32)
            for h, w, c in (
                (64, 64, EGO_GRID_CHANNELS + 1),
                (32, 32, 16),
                (16, 16, 32),
                (8, 8, 48),
            )
        )
        # Keep stride-two 3x3 views into the padded inputs. One copy per layer
        # materializes the C-contiguous im2col matrix for the cached GEMM weights.
        self._patches = tuple(
            np.lib.stride_tricks.sliding_window_view(pad, (3, 3), axis=(1, 2))
            [:, ::2, ::2].transpose(0, 3, 4, 1, 2)
            for pad in self._pad_nchw
        )
        self._col_nchw = tuple(np.empty(v.shape, dtype=np.float32) for v in self._patches)
        self._conv_out_bufs: tuple[np.ndarray, ...] = tuple(
            np.empty((co, ho * wo), dtype=np.float32)
            for co, ho, wo in ((16, 32, 32), (32, 16, 16), (48, 8, 8), (64, 4, 4))
        )
        self._silu_tmp_bufs: tuple[np.ndarray, ...] = tuple(
            np.empty((co, ho * wo), dtype=np.float32)
            for co, ho, wo in ((16, 32, 32), (32, 16, 16), (48, 8, 8), (64, 4, 4))
        )
        self._bn_in_nchw: np.ndarray = np.empty((66, 4, 4), dtype=np.float32)
        self._bn_in_nchw[64:] = self._coords[0]
        self._bn_out_buf: np.ndarray = np.empty((24, 16), dtype=np.float32)
        self._bn_silu_tmp: np.ndarray = np.empty((24, 16), dtype=np.float32)
        self._state_buf: np.ndarray = np.empty(obs_dim + 31, dtype=np.float32)
        self._feat_buf: np.ndarray = np.empty(256, dtype=np.float32)

    def _linear(self, x: np.ndarray, name: str) -> np.ndarray:
        return x @ self._lin_w_t[name] + self._lin_b[name]

    def _forward_single(
        self,
        grid: np.ndarray,
        obs: np.ndarray,
        local_ref_path: np.ndarray,
        delta: np.ndarray,
        prev: np.ndarray,
        h_prev: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        p0 = self._pad_nchw[0]
        p0[:EGO_GRID_CHANNELS, 1:-1, 1:-1] = grid
        p0[EGO_GRID_CHANNELS, 1:-1, 1:-1].fill(_F32_ZERO)
        _splat_single_default_grid(
            local_ref_path[:, :2],
            p0[EGO_GRID_CHANNELS, 1:-1, 1:-1],
            EGO_PATH_HEATMAP_SIGMA_M,
            _DEFAULT_SIGMA_PAD,
            _DEFAULT_INV_2S2,
        )

        for i in range(4):
            cb = self._col_nchw[i]
            ci, _, _, ho, wo = cb.shape
            cb[...] = self._patches[i]
            out = self._conv_out_bufs[i]
            np.matmul(self._conv_w_nchw[i], cb.reshape(ci * 9, ho * wo), out=out)
            out += self._conv_b_col[i]
            _silu_inplace(out, self._silu_tmp_bufs[i])
            if i < 3:
                self._pad_nchw[i + 1][:, 1:-1, 1:-1] = out.reshape(-1, ho, wo)
            else:
                self._bn_in_nchw[:64] = out.reshape(64, 4, 4)

        bn = self._bn_out_buf
        np.matmul(self._bn_w_nchw, self._bn_in_nchw.reshape(66, 16), out=bn)
        bn += self._bn_b_col
        _silu_inplace(bn, self._bn_silu_tmp)

        feat = self._feat_buf
        feat[:128] = bn.reshape(384) @ self._lin_w_t["grid_proj"] + self._lin_b["grid_proj"]

        pf = local_ref_path.reshape(EGO_PATH_NUM_WAYPOINTS * EGO_PATH_WAYPOINT_DIM) @ self._lin_w_t["path_fc"]
        pf += self._lin_b["path_fc"]
        _silu_inplace(pf)
        feat[128:192] = pf

        st_in = self._state_buf
        st_in[: self.obs_dim] = obs
        st_in[self.obs_dim : self.obs_dim + 3] = delta
        st_in[self.obs_dim + 3 :] = prev
        st = st_in @ self._lin_w_t["state_fc1"]
        st += self._lin_b["state_fc1"]
        _silu_inplace(st)
        st = st @ self._lin_w_t["state_fc2"]
        st += self._lin_b["state_fc2"]
        _silu_inplace(st)
        feat[192:] = st

        gi = feat @ self._gru_w_ih_t
        gi += self._gru_b_ih
        gh = h_prev @ self._gru_w_hh_t
        gh += self._gru_b_hh
        z = _sigmoid(gi[128:256] + gh[128:256])
        r = _sigmoid(gi[:128] + gh[:128])
        n = np.tanh(gi[256:] + r * gh[256:])
        h_next = n + z * (h_prev - n)

        hd = h_next @ self._lin_w_t["head_fc"]
        hd += self._lin_b["head_fc"]
        _silu_inplace(hd)
        raw = hd @ self._lin_w_t["head_out"]
        raw += self._lin_b["head_out"]
        return raw, h_next

    def forward_raw(self, *inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(inputs) != len(self.input_shapes):
            raise ValueError("Teacher requires six inputs")
        arrays = tuple(np.asarray(x, dtype=np.float32) for x in inputs)
        single = arrays[0].ndim == 3
        if single:
            for name, x, shape in zip(EGO_INPUT_NAMES, arrays, self.input_shapes, strict=True):
                if x.shape != shape:
                    raise ValueError(f"Invalid {name} shape {(1, *x.shape)}, expected {(1, *shape)}")
            return self._forward_single(*arrays)

        batch = arrays[0].shape[0]
        for name, x, shape in zip(EGO_INPUT_NAMES, arrays, self.input_shapes, strict=True):
            if x.shape != (batch, *shape):
                raise ValueError(f"Invalid {name} shape {x.shape}, expected {(batch, *shape)}")
        if batch == 1:
            raw0, h0 = self._forward_single(*(x[0] for x in arrays))
            return raw0[None], h0[None]

        grid, obs, local_ref_path, delta, prev, h_prev = arrays
        path_heat = splat_ref_path_heatmap_np(local_ref_path, cell_xy=self._cell_xy)
        # Batched NHWC 3x3 stride-2 convs with cached C-contiguous weights.
        cur = np.empty((batch, 64, 64, EGO_GRID_CHANNELS + 1), dtype=np.float32)
        cur[:, :, :, :EGO_GRID_CHANNELS] = grid.transpose(0, 2, 3, 1)
        cur[:, :, :, EGO_GRID_CHANNELS] = path_heat[:, 0]
        for i in range(4):
            _, h_in, w_in, ci = cur.shape
            ho, wo = h_in // 2, w_in // 2
            h2, w2 = 2 * ho, 2 * wo
            pb = np.zeros((batch, h_in + 2, w_in + 2, ci), dtype=np.float32)
            pb[:, 1:-1, 1:-1, :] = cur
            cb = np.empty((batch, ho, wo, ci, 9), dtype=np.float32)
            cb[:, :, :, :, 0] = pb[:, 0:h2:2, 0:w2:2, :]
            cb[:, :, :, :, 1] = pb[:, 0:h2:2, 1 : w2 + 1 : 2, :]
            cb[:, :, :, :, 2] = pb[:, 0:h2:2, 2 : w2 + 2 : 2, :]
            cb[:, :, :, :, 3] = pb[:, 1 : h2 + 1 : 2, 0:w2:2, :]
            cb[:, :, :, :, 4] = pb[:, 1 : h2 + 1 : 2, 1 : w2 + 1 : 2, :]
            cb[:, :, :, :, 5] = pb[:, 1 : h2 + 1 : 2, 2 : w2 + 2 : 2, :]
            cb[:, :, :, :, 6] = pb[:, 2 : h2 + 2 : 2, 0:w2:2, :]
            cb[:, :, :, :, 7] = pb[:, 2 : h2 + 2 : 2, 1 : w2 + 1 : 2, :]
            cb[:, :, :, :, 8] = pb[:, 2 : h2 + 2 : 2, 2 : w2 + 2 : 2, :]
            out = cb.reshape(batch * ho * wo, ci * 9) @ self._conv_w_t[i]
            out += self._conv_b[i]
            _silu_inplace(out)
            cur = out.reshape(batch, ho, wo, -1)

        bn_in = np.empty((batch, 4, 4, 66), dtype=np.float32)
        bn_in[:, :, :, :64] = cur
        bn_in[:, :, :, 64:] = self._coords_nhwc
        bn = bn_in.reshape(batch * 16, 66) @ self._bn_w_t
        bn += self._bn_b
        _silu_inplace(bn)
        bn_nchw = bn.reshape(batch, 4, 4, 24).transpose(0, 3, 1, 2).reshape(batch, 384)

        grid_features = self._linear(bn_nchw, "grid_proj")
        path_features = _silu_inplace(
            self._linear(
                local_ref_path.reshape(batch, EGO_PATH_NUM_WAYPOINTS * EGO_PATH_WAYPOINT_DIM),
                "path_fc",
            )
        )
        state = np.concatenate((obs, delta, prev), axis=-1)
        state = _silu_inplace(
            self._linear(_silu_inplace(self._linear(state, "state_fc1")), "state_fc2")
        )
        features = np.concatenate((grid_features, path_features, state), axis=-1)
        gi = features @ self._gru_w_ih_t + self._gru_b_ih
        gh = h_prev @ self._gru_w_hh_t + self._gru_b_hh
        z = _sigmoid(gi[:, 128:256] + gh[:, 128:256])
        n = np.tanh(gi[:, 256:] + _sigmoid(gi[:, :128] + gh[:, :128]) * gh[:, 256:])
        h_next = n + z * (h_prev - n)
        raw = self._linear(_silu_inplace(self._linear(h_next, "head_fc")), "head_out")
        return raw, h_next

    def save_npz(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as target:
            np.savez_compressed(
                target, version=EGO_WEIGHT_SCHEMA, obs_dim=self.obs_dim, **self.weights
            )
        return path

    @classmethod
    def load_npz(cls, path: str | Path) -> NumpyEgoFootstepSampler:
        with np.load(path, allow_pickle=False) as data:
            if "version" not in data or int(data["version"]) != EGO_WEIGHT_SCHEMA:
                version_val = int(data["version"]) if "version" in data else None
                raise ValueError(
                    f"Unsupported Teacher weight schema {version_val!r}; "
                    f"expected {EGO_WEIGHT_SCHEMA}"
                )
            obs_dim = int(data["obs_dim"])
            weights = {key: data[key] for key in data.files if key not in ("version", "obs_dim")}
        return cls(obs_dim, weights)


def shift_ego_grid(grid: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Nearest-neighbor touchdown-frame resampling (rotating ``[10:12]`` velocity when present)."""
    c, s = np.cos(delta[2]), np.sin(delta[2])
    x, y = np.meshgrid(
        -1.0 + 0.07 * (np.arange(64) + 0.5),
        -2.24 + 0.07 * (np.arange(64) + 0.5),
        indexing="ij",
    )
    i = np.floor((delta[0] + c * x - s * y + 1.0) / 0.07).astype(int)
    j = np.floor((delta[1] + s * x + c * y + 2.24) / 0.07).astype(int)
    valid = (i >= 0) & (i < 64) & (j >= 0) & (j < 64)
    shifted = np.zeros_like(grid)
    if grid.shape[0] > 2:
        shifted[2] = 1.0
    shifted[:, valid] = grid[:, i[valid], j[valid]]
    if grid.shape[0] >= 12:
        vx = shifted[10, valid]
        vy = shifted[11, valid]
        c_f = np.asarray(c, dtype=shifted.dtype)
        s_f = np.asarray(s, dtype=shifted.dtype)
        shifted[10, valid] = c_f * vx + s_f * vy
        shifted[11, valid] = -s_f * vx + c_f * vy
    return shifted


def shift_ref_path_np(ref_path: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Transform ``local_ref_path (..., 12, 5)`` by ``delta = [dx, dy, dpsi]`` (``left_to_right``)."""
    ref = np.asarray(ref_path, dtype=np.float32)
    d = np.asarray(delta, dtype=np.float32)
    if ref.ndim < 2 or ref.shape[-1] != EGO_PATH_WAYPOINT_DIM:
        raise ValueError(
            f"Expected ref_path with shape (..., {EGO_PATH_WAYPOINT_DIM}), got {ref.shape}"
        )
    if d.shape[-1] != 3:
        raise ValueError(f"Expected delta with shape (..., 3), got {d.shape}")
    c = np.cos(d[..., 2])
    s = np.sin(d[..., 2])
    rot = np.stack((np.stack((c, -s), axis=-1), np.stack((s, c), axis=-1)), axis=-2).astype(
        np.float32, copy=False
    )
    d_xy = d[..., :2] if d.ndim == 1 else d[..., None, :2]
    out = ref.astype(np.float32, copy=True)
    out[..., :2] = (out[..., :2] - d_xy) @ rot
    out[..., 2:4] = out[..., 2:4] @ rot
    return out
