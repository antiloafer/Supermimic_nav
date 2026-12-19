"""Canonical types, frame transforms, 17-D ``g_step`` codec, and mid-swing target lock.

Pure NumPy implementation (zero PyTorch / mjlab / MuJoCo dependencies) for PC2 Orin NX
deployment and CPU local discrete footstep planning on the Unitree G1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Locked Canonical Constants (must match PyTorch trainer & C++/deploy stack)
# ---------------------------------------------------------------------------

SOLE_CENTER_OFFSET: tuple[float, float, float] = (0.04, 0.0, -0.035)
SOLE_OFFSETS: tuple[tuple[float, float, float], ...] = (
    (-0.04, 0.0, -0.035),  # heel
    (0.04, 0.0, -0.035),   # center
    (0.12, 0.0, -0.035),   # toe
)

FOOTSTEP_CMD_DIM: int = 17
FOOTSTEP_CMD_SCALE: tuple[float, ...] = (
    1.0, 1.0, 1.0,                     # [0:3]   e_mode
    0.5, 0.5, 0.25, 1.0, 1.0,          # [3:8]   u_1 in F_stance
    1.0, 1.0, 0.5,                     # [8:11]  [sin(pi*phi), cos(pi*phi), T_rem]
    0.5, 0.5, 0.25, 1.0, 1.0, 1.0,     # [11:17] u_2 in F_{u1} + stop_flag_2
)

FOOT_LEFT: int = 0
FOOT_RIGHT: int = 1

MODE_LEFT_SWING: int = 0   # [1, 0, 0] -> Left swings, Right is stance F_stance
MODE_RIGHT_SWING: int = 1  # [0, 1, 0] -> Right swings, Left is stance F_stance
MODE_DS_STOP: int = 2      # [0, 0, 1] -> Double-support stop, Left is reference F_stance

G1_GRAVITY: float = 9.81
G1_COM_HEIGHT: float = 0.757
G1_OMEGA_0: float = math.sqrt(G1_GRAVITY / G1_COM_HEIGHT)  # ~3.59986790 rad/s

G1_NOMINAL_STANCE_WIDTH: float = 0.24
G1_UPPER_BODY_RADIUS: float = 0.32
G1_FOOT_COLLISION_RADIUS: float = 0.10
G1_LOW_OBS_HEIGHT_MAX: float = 0.20

# Training-aligned discrete footstep bounds (single source of truth for planner, deploy & envs)
G1_MIN_LATERAL_Y: float = 0.15
G1_MIN_ANTI_CROSSOVER_Y: float = G1_MIN_LATERAL_Y
G1_MAX_LATERAL_Y: float = 0.36
G1_MAX_DX_FWD: float = 0.38
G1_MAX_DX_BWD: float = 0.22
G1_MAX_DPSI_INWARD: float = 0.22   # signed inward limit: sign_y * dpsi >= -0.22 rad
G1_MAX_DPSI_OUTWARD: float = 0.45  # signed outward limit: sign_y * dpsi <= +0.45 rad
G1_V_SWING_MAX: float = 1.10
G1_RETARGET_PERT_CAP: float = 0.14
G1_DS_MAX_STAGGER_X: float = 0.08
G1_STEP_T_MIN: float = 0.30
G1_STEP_T_MAX: float = 0.55
G1_RETARGET_PHI_MAX: float = 0.65
G1_FREEZE_PHI_LOCK: float = 0.70
G1_ELLIPSOID_LIMIT: float = 1.35

DS_CANONICAL_U2: tuple[float, float, float, float, float, float] = (
    0.0,
    0.24,
    0.0,
    1.0,
    0.0,
    1.0,
)


# ---------------------------------------------------------------------------
# SE(2) / Gravity-Leveled Stance Frame Math (Pure NumPy, scalar & batched)
# ---------------------------------------------------------------------------


def parse_mode(mode: int | str) -> int:
    """Normalize mode identifier to ``{0: L-swing, 1: R-swing, 2: DS-stop}``."""
    if isinstance(mode, (int, np.integer)):
        m = int(mode)
        if m in (MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP):
            return m
        raise ValueError(f"Invalid integer footstep mode {mode!r}; expected 0, 1, or 2.")
    key = str(mode).strip().lower()
    if key in ("l", "left", "left_swing", "l_swing"):
        return MODE_LEFT_SWING
    if key in ("r", "right", "right_swing", "r_swing"):
        return MODE_RIGHT_SWING
    if key in ("ds", "ds_stop", "ds-stop", "stop", "double_support"):
        return MODE_DS_STOP
    raise ValueError(f"Invalid string footstep mode {mode!r}.")


def parse_foot(foot: int | str) -> int:
    """Normalize foot identifier to ``{0: Left, 1: Right}``."""
    if isinstance(foot, (int, np.integer)):
        f = int(foot)
        if f in (FOOT_LEFT, FOOT_RIGHT):
            return f
        raise ValueError(f"Invalid foot index {foot!r}; expected 0 (L) or 1 (R).")
    key = str(foot).strip().lower()
    if key in ("l", "left"):
        return FOOT_LEFT
    if key in ("r", "right"):
        return FOOT_RIGHT
    raise ValueError(f"Invalid foot label {foot!r}.")


def wrap_to_pi_np(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) in radians into ``[-pi, pi]`` via ``atan2(sin, cos)``."""
    if isinstance(angle, (float, int, np.floating, np.integer)):
        a = float(angle)
        return math.atan2(math.sin(a), math.cos(a))
    if np.ndim(angle) == 0:
        a = float(angle)
        return math.atan2(math.sin(a), math.cos(a))
    arr = np.asarray(angle, dtype=np.float64)
    return np.arctan2(np.sin(arr), np.cos(arr))


def heading_yaw_np(q_wxyz: np.ndarray) -> float | np.ndarray:
    """Extract heading yaw ``psi = atan2(2*(w*z + x*y), 1 - 2*(y^2 + z^2))``.

    Matches ``supermimic.kinematics.rotations.heading_yaw`` bit-for-bit on unit
    quaternions ``(w, x, y, z)``. Supports shape ``(4,)`` (returns ``float``) and
    batched ``(..., 4)`` (returns ``np.ndarray``).
    """
    q = np.asarray(q_wxyz, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quaternion with last dim 4 (wxyz), got shape {q.shape}.")
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    need_norm = np.abs(n - 1.0) > 1e-6
    if np.any(need_norm):
        safe_n = np.where(n > 1e-8, n, 1.0)
        q = np.where(need_norm & (n > 1e-8), q / safe_n, q)
    w = q[..., 0]
    x = q[..., 1]
    y = q[..., 2]
    z = q[..., 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    psi = np.arctan2(siny_cosp, cosy_cosp)
    if q.ndim == 1:
        return float(psi)
    return psi


def rot2d_np(psi: float) -> np.ndarray:
    """2x2 planar rotation matrix ``R_2d(psi)``."""
    c = math.cos(float(psi))
    s = math.sin(float(psi))
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _as_3d_pos(p: np.ndarray) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64)
    if arr.shape[-1] == 3:
        return arr
    if arr.shape[-1] == 2:
        z = np.zeros((*arr.shape[:-1], 1), dtype=np.float64)
        return np.concatenate([arr, z], axis=-1)
    raise ValueError(f"Expected 2D or 3D position, got shape {arr.shape}.")


def world_to_local_pose_np(
    p_w: np.ndarray,
    psi_w: float | np.ndarray,
    p_ref: np.ndarray,
    psi_ref: float | np.ndarray,
) -> tuple[np.ndarray, float | np.ndarray]:
    """Transform world point ``p_w`` and yaw ``psi_w`` into gravity-leveled frame ``(p_ref, psi_ref)``.

    ``dp = R_z(-psi_ref) @ (p_w - p_ref)``
    ``dpsi = atan2(sin(psi_w - psi_ref), cos(psi_w - psi_ref))``
    """
    if (
        isinstance(p_w, np.ndarray) and p_w.ndim == 1
        and isinstance(p_ref, np.ndarray) and p_ref.ndim == 1
        and isinstance(psi_ref, (float, int, np.floating, np.integer))
        and isinstance(psi_w, (float, int, np.floating, np.integer))
    ):
        dx_w = float(p_w[0]) - float(p_ref[0])
        dy_w = float(p_w[1]) - float(p_ref[1])
        dz_w = (float(p_w[2]) if p_w.shape[0] == 3 else 0.0) - (float(p_ref[2]) if p_ref.shape[0] == 3 else 0.0)
        pr_f = float(psi_ref)
        c = math.cos(pr_f)
        s = math.sin(pr_f)
        raw_d = float(psi_w) - pr_f
        return np.array([c * dx_w + s * dy_w, -s * dx_w + c * dy_w, dz_w], dtype=np.float64), math.atan2(math.sin(raw_d), math.cos(raw_d))

    pw = _as_3d_pos(p_w)
    pr = _as_3d_pos(p_ref)
    diff = pw - pr

    psi_r = np.asarray(psi_ref, dtype=np.float64)
    psi_t = np.asarray(psi_w, dtype=np.float64)
    c = np.cos(psi_r)
    s = np.sin(psi_r)

    dx = c * diff[..., 0] + s * diff[..., 1]
    dy = -s * diff[..., 0] + c * diff[..., 1]
    dz = diff[..., 2]
    dp = np.stack([dx, dy, dz], axis=-1)

    raw_dpsi = psi_t - psi_r
    dpsi = np.arctan2(np.sin(raw_dpsi), np.cos(raw_dpsi))
    if pw.ndim == 1 and pr.ndim == 1 and psi_r.ndim == 0 and psi_t.ndim == 0:
        return dp.astype(np.float64), float(dpsi)
    return dp.astype(np.float64), dpsi


def local_to_world_pose_np(
    dp: np.ndarray,
    dpsi: float | np.ndarray,
    p_ref: np.ndarray,
    psi_ref: float | np.ndarray,
) -> tuple[np.ndarray, float | np.ndarray]:
    """Transform local pose ``(dp, dpsi)`` from gravity-leveled frame ``(p_ref, psi_ref)`` to world."""
    if (
        isinstance(dp, np.ndarray) and dp.ndim == 1
        and isinstance(p_ref, np.ndarray) and p_ref.ndim == 1
        and isinstance(psi_ref, (float, int, np.floating, np.integer))
        and isinstance(dpsi, (float, int, np.floating, np.integer))
    ):
        lx = float(dp[0]); ly = float(dp[1])
        lz = float(dp[2]) if dp.shape[0] == 3 else 0.0
        pr_f = float(psi_ref)
        c = math.cos(pr_f)
        s = math.sin(pr_f)
        raw_p = pr_f + float(dpsi)
        rz = float(p_ref[2]) if p_ref.shape[0] == 3 else 0.0
        return np.array([float(p_ref[0]) + c * lx - s * ly, float(p_ref[1]) + s * lx + c * ly, rz + lz], dtype=np.float64), math.atan2(math.sin(raw_p), math.cos(raw_p))

    loc = _as_3d_pos(dp)
    pr = _as_3d_pos(p_ref)
    psi_r = np.asarray(psi_ref, dtype=np.float64)
    dpsi_arr = np.asarray(dpsi, dtype=np.float64)
    c = np.cos(psi_r)
    s = np.sin(psi_r)

    xw = pr[..., 0] + c * loc[..., 0] - s * loc[..., 1]
    yw = pr[..., 1] + s * loc[..., 0] + c * loc[..., 1]
    zw = pr[..., 2] + loc[..., 2]
    pw = np.stack([xw, yw, zw], axis=-1)

    raw_psi = psi_r + dpsi_arr
    psi_w = np.arctan2(np.sin(raw_psi), np.cos(raw_psi))
    if loc.ndim == 1 and pr.ndim == 1 and psi_r.ndim == 0 and dpsi_arr.ndim == 0:
        return pw.astype(np.float64), float(psi_w)
    return pw.astype(np.float64), psi_w


def compensate_u1_yaw_slip_np(u1: np.ndarray, dpsi_slip: float) -> np.ndarray:
    """Counter-rotate ``u_1 = [dx, dy, dz, cos(dpsi), sin(dpsi)]`` by ``R_z(-dpsi_slip)``."""
    u = np.asarray(u1, dtype=np.float64).copy()
    c = math.cos(float(dpsi_slip))
    s = math.sin(float(dpsi_slip))
    dx, dy = u[..., 0].copy(), u[..., 1].copy()
    cd, sd = u[..., 3].copy(), u[..., 4].copy()
    u[..., 0] = c * dx + s * dy
    u[..., 1] = -s * dx + c * dy
    u[..., 3] = c * cd + s * sd
    u[..., 4] = -s * cd + c * sd
    return u


def clamp_u1_local_np(mode: int | str, u1_pos: np.ndarray, u1_yaw: float) -> tuple[np.ndarray, float]:
    """Clamp local swing target ``(u1_pos, u1_yaw)`` in ``F_stance`` into training-aligned G1 bounds.

    Enforces:
      1. Stance-frame box: ``dx in [-0.22, +0.38]``, ``sign_y * dy in [0.15, 0.36]``,
         and asymmetric yaw ``sign_y * dpsi in [-0.22, +0.45]``.
      2. Reverse landing-frame anti-crossover:
         ``-sign_y * dy_stance_in_land = cos(dpsi) * (sign_y * dy) - sign_y * sin(dpsi) * dx >= 0.15``.
      3. Coupled reachability ellipsoid around neutral stance ``(0, sign_y * 0.24, 0)``:
         ``(dx / dx_lim)^2 + ((|dy| - 0.24) / 0.16)^2 + (dpsi / 0.52)^2 <= G1_ELLIPSOID_LIMIT``.
    """
    m = parse_mode(mode)
    pos = _as_3d_pos(u1_pos).reshape(3).copy()
    yaw = float(wrap_to_pi_np(u1_yaw))
    if m == MODE_DS_STOP:
        return pos, yaw
    sign_y = 1.0 if m == MODE_LEFT_SWING else -1.0
    dx = float(np.clip(pos[0], -G1_MAX_DX_BWD, G1_MAX_DX_FWD))
    dy_out = float(np.clip(sign_y * pos[1], G1_MIN_LATERAL_Y, G1_MAX_LATERAL_Y))
    yaw = sign_y * float(np.clip(sign_y * yaw, -G1_MAX_DPSI_INWARD, G1_MAX_DPSI_OUTWARD))

    # Reverse F_land anti-crossover projection onto box ∩ half-space
    rev_min = G1_MIN_ANTI_CROSSOVER_Y
    rev_target = rev_min + 1e-12
    c_y = math.cos(yaw)
    s_signed = sign_y * math.sin(yaw)
    lat_rev = c_y * dy_out - s_signed * dx
    if lat_rev < rev_min:
        deficit = rev_target - lat_rev
        dy_cand = dy_out + deficit * c_y
        dx_cand = dx - deficit * s_signed
        if dy_cand > G1_MAX_LATERAL_Y:
            dy_cand = G1_MAX_LATERAL_Y
            if abs(s_signed) > 1e-12:
                dx_cand = (c_y * dy_cand - rev_target) / s_signed
        elif dx_cand < -G1_MAX_DX_BWD:
            dx_cand = -G1_MAX_DX_BWD
            dy_cand = (rev_target + s_signed * dx_cand) / c_y
        elif dx_cand > G1_MAX_DX_FWD:
            dx_cand = G1_MAX_DX_FWD
            dy_cand = (rev_target + s_signed * dx_cand) / c_y
        dx = float(np.clip(dx_cand, -G1_MAX_DX_BWD, G1_MAX_DX_FWD))
        dy_out = float(np.clip(dy_cand, G1_MIN_LATERAL_Y, G1_MAX_LATERAL_Y))

    # Coupled reachability ellipsoid shrink toward neutral stance (0, sign_y * 0.24, 0)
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

    # Monotone safety pass: moving dy_out toward nominal (0.24) and |dx| toward 0
    # both increase lat_rev and decrease ell.
    if c_y * dy_out - s_signed * dx < rev_min:
        if dy_out < G1_NOMINAL_STANCE_WIDTH:
            dy_need = (rev_target + s_signed * dx) / c_y
            dy_out = min(G1_NOMINAL_STANCE_WIDTH, max(dy_out, dy_need))
        if c_y * dy_out - s_signed * dx < rev_min and abs(s_signed) > 1e-12:
            dx = (c_y * dy_out - rev_target) / s_signed
            dx = float(np.clip(dx, -G1_MAX_DX_BWD, G1_MAX_DX_FWD))

    pos[0] = dx
    pos[1] = sign_y * dy_out
    return pos, yaw


def clamp_g_step_u1_bounds_np(g_step: np.ndarray, mode: int | None = None) -> np.ndarray:
    """Enforce training-aligned ``dx``, anti-crossover ``|dy|``, and asymmetric ``dpsi`` on ``g_step[3:8]``."""
    out = np.asarray(g_step, dtype=np.float64).copy()
    m = int(np.argmax(out[:3])) if mode is None else parse_mode(mode)
    if m == MODE_DS_STOP:
        return out
    yaw_in = math.atan2(float(out[7]), float(out[6]))
    pos_c, yaw_c = clamp_u1_local_np(m, out[3:6], yaw_in)
    out[3:6] = pos_c
    out[6] = math.cos(yaw_c)
    out[7] = math.sin(yaw_c)
    return out


# ---------------------------------------------------------------------------
# 17-D Discrete Footstep Command Codec (encode_g_step_np / decode_g_step_np)
# ---------------------------------------------------------------------------


def encode_g_step_local_np(
    mode: int | str,
    u1_pos: np.ndarray,
    u1_yaw: float,
    phi: float = 0.0,
    T_1: float = 0.42,
    u2_pos: np.ndarray | None = None,
    u2_yaw: float = 0.0,
    stop_flag_2: float | bool = 0.0,
    *,
    T_rem: float | None = None,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Encode 17-D ``g_step`` directly from local ``F_stance`` and ``F_{u1}`` poses."""
    m = parse_mode(mode)
    g = np.zeros(FOOTSTEP_CMD_DIM, dtype=np.float64)
    g[m] = 1.0

    p1 = _as_3d_pos(u1_pos)
    dpsi1 = float(u1_yaw)
    g[3:6] = p1
    g[6] = math.cos(dpsi1)
    g[7] = math.sin(dpsi1)

    if m == MODE_DS_STOP:
        phi_c = 1.0
        t_rem_c = 0.0
    else:
        phi_c = float(np.clip(phi, 0.0, 1.0))
        if T_rem is not None:
            t_rem_c = max(0.0, float(T_rem))
        else:
            t_rem_c = (1.0 - phi_c) * max(0.0, float(T_1))

    g[8] = math.sin(math.pi * phi_c)
    g[9] = math.cos(math.pi * phi_c)
    g[10] = t_rem_c

    if m == MODE_DS_STOP:
        if u2_pos is None:
            g[11:17] = DS_CANONICAL_U2
        else:
            p2 = _as_3d_pos(u2_pos)
            dpsi2 = float(u2_yaw)
            g[11:14] = p2
            g[14] = math.cos(dpsi2)
            g[15] = math.sin(dpsi2)
            g[16] = 1.0
    else:
        stop2 = 1.0 if float(stop_flag_2) >= 0.5 else 0.0
        if u2_pos is None:
            lat = -G1_NOMINAL_STANCE_WIDTH if m == MODE_LEFT_SWING else G1_NOMINAL_STANCE_WIDTH
            g[11:16] = (0.0, lat, 0.0, 1.0, 0.0)
        else:
            p2 = _as_3d_pos(u2_pos)
            dpsi2 = float(u2_yaw)
            g[11:14] = p2
            g[14] = math.cos(dpsi2)
            g[15] = math.sin(dpsi2)
        g[16] = stop2

    return g.astype(dtype, copy=False)


def encode_g_step_np(
    mode: int | str | np.ndarray,
    p_stance: np.ndarray,
    psi_stance: float | np.ndarray,
    p_u1: np.ndarray,
    psi_u1: float | np.ndarray,
    phi: float | np.ndarray = 0.0,
    T_1: float | np.ndarray = 0.42,
    p_u2: np.ndarray | None = None,
    psi_u2: float | np.ndarray | None = None,
    stop_flag_2: float | bool | np.ndarray = 0.0,
    *,
    T_rem: float | np.ndarray | None = None,
    ds_canonical_u2: bool = True,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Encode world/local-odometry poses into the canonical 17-D ``g_step`` vector.

    Supports both single-step inputs (returns shape ``(17,)``) and batched arrays
    ``(B, ...)`` (returns shape ``(B, 17)``).

    Layout:
      * ``[0:3]``   ``e_mode`` one-hot ``[L_swing, R_swing, DS_stop]``
      * ``[3:8]``   ``u_1`` in ``F_stance``: ``[dx1, dy1, dz1, cos(dpsi1), sin(dpsi1)]``
      * ``[8:11]``  ``[sin(pi*phi), cos(pi*phi), T_rem]`` (in ``DS-stop``: ``phi=1, T_rem=0``)
      * ``[11:17]`` ``u_2`` in ``F_{u1}``: ``[dx2, dy2, dz2, cos(dpsi2), sin(dpsi2), stop_flag_2]``
    """
    ps = _as_3d_pos(p_stance)
    pu1 = _as_3d_pos(p_u1)
    is_batched = (
        ps.ndim > 1
        or pu1.ndim > 1
        or (isinstance(mode, np.ndarray) and mode.ndim > 0)
        or np.ndim(psi_stance) > 0
    )

    if not is_batched:
        m = parse_mode(int(mode) if isinstance(mode, np.ndarray) else mode)
        dp1, dpsi1 = world_to_local_pose_np(pu1, float(psi_u1), ps, float(psi_stance))
        if m == MODE_DS_STOP and (p_u2 is None or ds_canonical_u2):
            return encode_g_step_local_np(
                m,
                dp1,
                float(dpsi1),
                phi=1.0,
                T_1=0.0,
                u2_pos=None,
                stop_flag_2=1.0,
                T_rem=0.0,
                dtype=dtype,
            )
        if p_u2 is None:
            return encode_g_step_local_np(
                m,
                dp1,
                float(dpsi1),
                phi=float(phi),
                T_1=float(T_1),
                u2_pos=None,
                stop_flag_2=stop_flag_2,
                T_rem=None if T_rem is None else float(T_rem),
                dtype=dtype,
            )
        psi2 = float(psi_u1) if psi_u2 is None else float(psi_u2)
        dp2, dpsi2 = world_to_local_pose_np(p_u2, psi2, pu1, float(psi_u1))
        return encode_g_step_local_np(
            m,
            dp1,
            float(dpsi1),
            phi=float(phi),
            T_1=float(T_1),
            u2_pos=dp2,
            u2_yaw=float(dpsi2),
            stop_flag_2=1.0 if m == MODE_DS_STOP else stop_flag_2,
            T_rem=None if T_rem is None else float(T_rem),
            dtype=dtype,
        )

    # Batched encoding (..., 17)
    batch_shape = np.broadcast_shapes(
        ps.shape[:-1],
        pu1.shape[:-1],
        np.shape(psi_stance),
        np.shape(psi_u1),
    )
    m_arr = np.broadcast_to(np.asarray(mode, dtype=np.int64), batch_shape)
    out = np.zeros((*batch_shape, FOOTSTEP_CMD_DIM), dtype=np.float64)
    for k in (MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP):
        out[..., k] = (m_arr == k).astype(np.float64)

    dp1, dpsi1 = world_to_local_pose_np(
        np.broadcast_to(pu1, (*batch_shape, 3)),
        np.broadcast_to(np.asarray(psi_u1, dtype=np.float64), batch_shape),
        np.broadcast_to(ps, (*batch_shape, 3)),
        np.broadcast_to(np.asarray(psi_stance, dtype=np.float64), batch_shape),
    )
    out[..., 3:6] = dp1
    out[..., 6] = np.cos(dpsi1)
    out[..., 7] = np.sin(dpsi1)

    is_ds = m_arr == MODE_DS_STOP
    phi_b = np.clip(np.broadcast_to(np.asarray(phi, dtype=np.float64), batch_shape), 0.0, 1.0)
    phi_eff = np.where(is_ds, 1.0, phi_b)
    if T_rem is not None:
        t_rem_b = np.maximum(0.0, np.broadcast_to(np.asarray(T_rem, dtype=np.float64), batch_shape))
    else:
        t1_b = np.maximum(0.0, np.broadcast_to(np.asarray(T_1, dtype=np.float64), batch_shape))
        t_rem_b = (1.0 - phi_eff) * t1_b
    t_rem_eff = np.where(is_ds, 0.0, t_rem_b)

    out[..., 8] = np.sin(math.pi * phi_eff)
    out[..., 9] = np.cos(math.pi * phi_eff)
    out[..., 10] = t_rem_eff

    stop2_b = (np.broadcast_to(np.asarray(stop_flag_2, dtype=np.float64), batch_shape) >= 0.5).astype(np.float64)
    stop2_eff = np.where(is_ds, 1.0, stop2_b)

    if p_u2 is None:
        lat = np.where(m_arr == MODE_LEFT_SWING, -G1_NOMINAL_STANCE_WIDTH, G1_NOMINAL_STANCE_WIDTH)
        out[..., 11] = 0.0
        out[..., 12] = lat
        out[..., 13] = 0.0
        out[..., 14] = 1.0
        out[..., 15] = 0.0
        out[..., 16] = stop2_eff
    else:
        pu2 = np.broadcast_to(_as_3d_pos(p_u2), (*batch_shape, 3))
        psi2_in = psi_u1 if psi_u2 is None else psi_u2
        psi2_b = np.broadcast_to(np.asarray(psi2_in, dtype=np.float64), batch_shape)
        dp2, dpsi2 = world_to_local_pose_np(
            pu2,
            psi2_b,
            np.broadcast_to(pu1, (*batch_shape, 3)),
            np.broadcast_to(np.asarray(psi_u1, dtype=np.float64), batch_shape),
        )
        out[..., 11:14] = dp2
        out[..., 14] = np.cos(dpsi2)
        out[..., 15] = np.sin(dpsi2)
        out[..., 16] = stop2_eff
        if ds_canonical_u2 and np.any(is_ds):
            out[is_ds, 11:17] = DS_CANONICAL_U2

    return out.astype(dtype, copy=False)


def decode_g_step_np(
    g_step: np.ndarray,
    p_stance: np.ndarray | None = None,
    psi_stance: float | np.ndarray | None = None,
) -> dict[str, object]:
    """Decode 17-D ``g_step`` into structured local (and optional world) targets."""
    g = np.asarray(g_step, dtype=np.float64)
    if g.shape[-1] != FOOTSTEP_CMD_DIM:
        raise ValueError(f"Expected last dimension {FOOTSTEP_CMD_DIM}, got shape {g.shape}.")
    single = g.ndim == 1

    e_mode = g[..., 0:3]
    mode_arr = np.argmax(e_mode, axis=-1)

    u1_pos_local = g[..., 3:6].copy()
    u1_yaw_local = np.arctan2(g[..., 7], g[..., 6])

    phi = np.clip(np.arctan2(g[..., 8], g[..., 9]) / math.pi, 0.0, 1.0)
    t_rem = np.maximum(0.0, g[..., 10])
    denom = np.maximum(1.0 - phi, 1e-6)
    t_1 = np.where(phi < 1.0 - 1e-5, t_rem / denom, 0.0)

    u2_pos_local = g[..., 11:14].copy()
    u2_yaw_local = np.arctan2(g[..., 15], g[..., 14])
    stop_flag_2 = g[..., 16].copy()

    res: dict[str, object] = {
        "mode": int(mode_arr) if single else mode_arr,
        "e_mode": e_mode.copy(),
        "u1_pos_local": u1_pos_local,
        "u1_yaw_local": float(u1_yaw_local) if single else u1_yaw_local,
        "phi": float(phi) if single else phi,
        "T_rem": float(t_rem) if single else t_rem,
        "T_1": float(t_1) if single else t_1,
        "u2_pos_local": u2_pos_local,
        "u2_yaw_local": float(u2_yaw_local) if single else u2_yaw_local,
        "stop_flag_2": float(stop_flag_2) if single else stop_flag_2,
    }

    if p_stance is not None and psi_stance is not None:
        p_u1, psi_u1 = local_to_world_pose_np(u1_pos_local, u1_yaw_local, p_stance, psi_stance)
        p_u2, psi_u2 = local_to_world_pose_np(u2_pos_local, u2_yaw_local, p_u1, psi_u1)
        res["p_u1"] = p_u1
        res["psi_u1"] = psi_u1
        res["p_u2"] = p_u2
        res["psi_u2"] = psi_u2

    return res


# ---------------------------------------------------------------------------
# Planner Dataclasses: FootstepTarget, DynamicObstacleTube, FootstepPlan
# ---------------------------------------------------------------------------


@dataclass
class FootstepTarget:
    """Single discrete foothold target in local planning / world coordinates."""

    foot: int  # 0 = Left (FOOT_LEFT), 1 = Right (FOOT_RIGHT)
    pos: np.ndarray  # (3,) sole center [x, y, z] in meters
    yaw: float  # heading yaw psi in radians
    step_duration: float = 0.42  # swing duration T_k in [0.30, 0.55] s
    ds_duration: float = 0.05  # post-landing double-support dwell T_DS [s]
    is_stop: bool = False  # whether step ends in DS-stop
    t_start: float = 0.0
    t_end: float = 0.42

    def __post_init__(self) -> None:
        f = self.foot
        if type(f) is not int or f not in (0, 1):
            self.foot = parse_foot(f)
        p = self.pos
        if isinstance(p, np.ndarray) and p.dtype == np.float64 and p.shape == (3,):
            self.pos = p.copy()
        else:
            self.pos = _as_3d_pos(p).reshape(3).astype(np.float64)
        y = self.yaw
        if type(y) is float:
            if y > math.pi or y < -math.pi:
                self.yaw = math.atan2(math.sin(y), math.cos(y))
        else:
            self.yaw = float(wrap_to_pi_np(y))
        if type(self.step_duration) is not float:
            self.step_duration = float(self.step_duration)
        if type(self.ds_duration) is not float:
            self.ds_duration = float(self.ds_duration)
        if type(self.is_stop) is not bool:
            self.is_stop = bool(self.is_stop)
        if type(self.t_start) is not float:
            self.t_start = float(self.t_start)
        if type(self.t_end) is not float:
            self.t_end = float(self.t_end)

    @property
    def xy(self) -> np.ndarray:
        return self.pos[:2]

    @property
    def foot_name(self) -> str:
        return "L" if self.foot == FOOT_LEFT else "R"

    def copy(self) -> FootstepTarget:
        return FootstepTarget(
            foot=self.foot,
            pos=self.pos,
            yaw=self.yaw,
            step_duration=self.step_duration,
            ds_duration=self.ds_duration,
            is_stop=self.is_stop,
            t_start=self.t_start,
            t_end=self.t_end,
        )


@dataclass
class DynamicObstacleTube:
    """Moving cylindrical obstacle with constant velocity and linear uncertainty growth.

    Radius grows over prediction horizon ``dt = max(0, t - t0)`` as:
        ``R(t) = radius + sigma_v * dt``
    """

    pos_xy: np.ndarray
    vel_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    radius: float = 0.30
    sigma_v: float = 0.08
    t0: float = 0.0
    height: float = 1.70
    obs_id: int = 0

    def __post_init__(self) -> None:
        self.pos_xy = np.asarray(self.pos_xy, dtype=np.float64).reshape(2).copy()
        self.vel_xy = np.asarray(self.vel_xy, dtype=np.float64).reshape(2).copy()
        self.radius = float(max(0.0, self.radius))
        self.sigma_v = float(max(0.0, self.sigma_v))
        self.t0 = float(self.t0)
        self.height = float(self.height)
        self.obs_id = int(self.obs_id)

    def center_at(self, t: float) -> np.ndarray:
        dt = max(0.0, float(t) - self.t0)
        return self.pos_xy + self.vel_xy * dt

    def radius_at(self, t: float) -> float:
        dt = max(0.0, float(t) - self.t0)
        return self.radius + self.sigma_v * dt

    def signed_distance(self, point_xy: np.ndarray, t: float, clearance: float = 0.0) -> float:
        """Signed distance ``||p - c(t)||_2 - (R(t) + clearance)`` (`> 0` is collision-free)."""
        p = np.asarray(point_xy, dtype=np.float64)[:2]
        c = self.center_at(t)
        dist = float(math.hypot(float(p[0] - c[0]), float(p[1] - c[1])))
        return dist - (self.radius_at(t) + float(clearance))

    def min_chord_signed_distance(
        self,
        p_a: np.ndarray,
        p_b: np.ndarray,
        t_a: float,
        t_b: float,
        clearance: float = 0.0,
    ) -> float:
        """Exact analytical minimum signed distance of linearly moving point ``p(s)`` over ``[t_a, t_b]``."""
        pa = np.asarray(p_a, dtype=np.float64)[:2]
        pb = np.asarray(p_b, dtype=np.float64)[:2]
        ta = float(t_a)
        tb = max(ta, float(t_b))
        ca = self.center_at(ta)
        cb = self.center_at(tb)
        ra = self.radius_at(ta) + float(clearance)
        rb = self.radius_at(tb) + float(clearance)

        r0 = pa - ca
        dr = (pb - pa) - (cb - ca)
        dr_sq = float(dr[0] * dr[0] + dr[1] * dr[1])

        candidates = [0.0, 0.5, 1.0]
        if dr_sq > 1e-12:
            s_closest = -float(r0[0] * dr[0] + r0[1] * dr[1]) / dr_sq
            candidates.append(float(np.clip(s_closest, 0.0, 1.0)))
            # Also stationary point of ||r0 + s*dr|| - s*(rb - ra) when dr > |rb - ra|:
            d_rad = rb - ra
            if abs(d_rad) > 1e-9 and dr_sq > d_rad * d_rad:
                # Check midpoint around s_closest
                candidates.append(float(np.clip(s_closest + 0.15, 0.0, 1.0)))
                candidates.append(float(np.clip(s_closest - 0.15, 0.0, 1.0)))

        best = float("inf")
        for s in candidates:
            rx = r0[0] + s * dr[0]
            ry = r0[1] + s * dr[1]
            d = math.hypot(rx, ry) - (ra + s * (rb - ra))
            best = min(best, d)
        return best


@dataclass
class FootstepPlan:
    """Output of the hierarchical local discrete footstep planner."""

    mode: int
    stance_foot: FootstepTarget
    steps: list[FootstepTarget]
    phi: float = 0.0
    t_rem: float = 0.0
    xi_0: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    xi_traj: np.ndarray = field(default_factory=lambda: np.zeros((1, 2), dtype=np.float64))
    g_step: np.ndarray = field(default_factory=lambda: np.zeros(FOOTSTEP_CMD_DIM, dtype=np.float64))
    qp_feasible: bool = True
    used_capture_stop: bool = False
    mid_swing_frozen: bool = False
    anchor_source: str = "lio"
    solve_time_ms: float = 0.0

    def to_g_step(
        self,
        p_stance: np.ndarray | None = None,
        psi_stance: float | None = None,
        *,
        ds_canonical_u2: bool = True,
    ) -> np.ndarray:
        """Encode this plan into the canonical 17-D ``g_step`` vector."""
        ps = self.stance_foot.pos if p_stance is None else _as_3d_pos(p_stance)
        psis = self.stance_foot.yaw if psi_stance is None else float(psi_stance)

        if self.mode == MODE_DS_STOP:
            if len(self.steps) >= 1:
                s1 = self.steps[0]
                p_u1, psi_u1 = s1.pos, s1.yaw
            else:
                p_u1, psi_u1 = local_to_world_pose_np(
                    np.array([0.0, -G1_NOMINAL_STANCE_WIDTH, 0.0]),
                    0.0,
                    ps,
                    psis,
                )
            p_u2 = None if (ds_canonical_u2 or len(self.steps) < 2) else self.steps[1].pos
            psi_u2 = None if (ds_canonical_u2 or len(self.steps) < 2) else self.steps[1].yaw
            return encode_g_step_np(
                MODE_DS_STOP,
                ps,
                psis,
                p_u1,
                psi_u1,
                phi=1.0,
                T_1=0.0,
                p_u2=p_u2,
                psi_u2=psi_u2,
                stop_flag_2=1.0,
                T_rem=0.0,
                ds_canonical_u2=ds_canonical_u2,
            )

        if len(self.steps) == 0:
            lat = G1_NOMINAL_STANCE_WIDTH if self.mode == MODE_LEFT_SWING else -G1_NOMINAL_STANCE_WIDTH
            p_u1, psi_u1 = local_to_world_pose_np(np.array([0.0, lat, 0.0]), 0.0, ps, psis)
            return encode_g_step_np(
                self.mode,
                ps,
                psis,
                p_u1,
                psi_u1,
                phi=self.phi,
                T_1=0.42,
                stop_flag_2=1.0,
                T_rem=self.t_rem,
            )

        s1 = self.steps[0]
        if len(self.steps) >= 2:
            s2 = self.steps[1]
            p_u2, psi_u2 = s2.pos, s2.yaw
            stop2 = 1.0 if (s1.is_stop or s2.is_stop) else 0.0
        else:
            p_u2, psi_u2 = None, None
            stop2 = 1.0 if s1.is_stop else 0.0

        return encode_g_step_np(
            self.mode,
            ps,
            psis,
            s1.pos,
            s1.yaw,
            phi=self.phi,
            T_1=s1.step_duration,
            p_u2=p_u2,
            psi_u2=psi_u2,
            stop_flag_2=stop2,
            T_rem=self.t_rem,
        )


# ---------------------------------------------------------------------------
# Mid-Swing Target Lock (phi <= 0.65 shrinking reachability, phi > 0.70 freeze)
# ---------------------------------------------------------------------------


class MidSwingTargetLock:
    """Hardware-safe mid-swing target lock preventing late-landing knee overspeed (>16 rad/s).

    Rules:
      1. ``phi <= phi_retarget_max`` (default ``0.65``): online re-targeting of ``u_1`` is
         allowed, clamped inside the shrinking reachability disk
         ``||u1_new - p_swing_est(phi)||_xy <= v_swing_max * (1 - phi) * T_1``
         (which simultaneously satisfies the L2 disk and L_inf reachability box).
      2. ``phi > phi_retarget_max`` (and strictly at hardware level for ``phi > 0.70``):
         ``u_1`` (and ``T_1``) is strictly frozen at its locked value; ONLY ``u_2`` may update.
      3. Resets automatically upon mode switch, explicit ``step_id`` change, or phase wrap.
    """

    def __init__(
        self,
        phi_retarget_max: float = G1_RETARGET_PHI_MAX,
        phi_freeze_hard: float = G1_FREEZE_PHI_LOCK,
        v_swing_max: float = G1_V_SWING_MAX,
        wz_swing_max: float = 3.50,
        max_retarget_pert: float = G1_RETARGET_PERT_CAP,
    ) -> None:
        self.phi_retarget_max = float(phi_retarget_max)
        self.phi_freeze_hard = float(phi_freeze_hard)
        self.v_swing_max = float(v_swing_max)
        self.wz_swing_max = float(wz_swing_max)
        self.max_retarget_pert = float(max(0.0, max_retarget_pert))
        self.reset()

    def reset(self) -> None:
        self._active_mode: int | None = None
        self._active_step_id: int | None = None
        self._last_phi: float = 0.0
        self._initial_u1_local: np.ndarray | None = None  # original locked p1 for perturbation cap
        self._locked_u1_local: np.ndarray | None = None  # [dx, dy, dz] in F_stance
        self._locked_u1_yaw: float = 0.0
        self._locked_t1: float = 0.42
        self._swing_start_local: np.ndarray | None = None
        self._is_frozen: bool = False

    @property
    def is_frozen(self) -> bool:
        return self._is_frozen

    @property
    def initial_u1_local(self) -> np.ndarray | None:
        return None if self._initial_u1_local is None else self._initial_u1_local.copy()

    @property
    def locked_u1_local(self) -> np.ndarray | None:
        return None if self._locked_u1_local is None else self._locked_u1_local.copy()

    @property
    def locked_u1_yaw(self) -> float:
        return self._locked_u1_yaw

    @property
    def locked_t1(self) -> float:
        return self._locked_t1

    def estimate_swing_pos_local(self, phi: float) -> np.ndarray:
        """Minimum-jerk swing sole estimate in ``F_stance`` when live FK is not supplied."""
        if self._locked_u1_local is None:
            return np.zeros(3, dtype=np.float64)
        p_start = self._swing_start_local
        if p_start is None:
            lat = G1_NOMINAL_STANCE_WIDTH if self._active_mode == MODE_LEFT_SWING else -G1_NOMINAL_STANCE_WIDTH
            p_start = np.array([0.0, lat, 0.0], dtype=np.float64)
        s = float(np.clip(phi, 0.0, 1.0))
        alpha = s * s * (3.0 - 2.0 * s)
        est = p_start + alpha * (self._locked_u1_local - p_start)
        est[2] = p_start[2] + alpha * (self._locked_u1_local[2] - p_start[2]) + 0.065 * math.sin(math.pi * s)
        return est

    def _check_step_transition(self, mode: int, phi: float, step_id: int | None) -> bool:
        if self._active_mode is None or mode != self._active_mode:
            return True
        if step_id is not None and self._active_step_id is not None and step_id != self._active_step_id:
            return True
        return phi < self._last_phi - 0.25

    def update_local(
        self,
        mode: int | str,
        u1_pos_local: np.ndarray,
        u1_yaw_local: float,
        phi: float,
        T_1: float,
        *,
        p_swing_local: np.ndarray | None = None,
        swing_start_local: np.ndarray | None = None,
        step_id: int | None = None,
    ) -> tuple[np.ndarray, float, float, bool]:
        """Apply mid-swing lock in ``F_stance``; returns ``(u1_pos, u1_yaw, T_1, is_frozen)``."""
        m = parse_mode(mode)
        phi_c = float(np.clip(phi, 0.0, 1.0))
        u1_cand = _as_3d_pos(u1_pos_local).reshape(3).copy()
        yaw_cand = float(wrap_to_pi_np(u1_yaw_local))
        t1_cand = float(np.clip(T_1, G1_STEP_T_MIN, G1_STEP_T_MAX)) if T_1 > 0.0 else 0.42

        if m == MODE_DS_STOP:
            self.reset()
            self._active_mode = MODE_DS_STOP
            return u1_cand, yaw_cand, 0.0, True

        is_new_step = self._check_step_transition(m, phi_c, step_id)
        if is_new_step or self._locked_u1_local is None:
            self._active_mode = m
            self._active_step_id = step_id
            self._last_phi = phi_c
            if swing_start_local is not None:
                self._swing_start_local = _as_3d_pos(swing_start_local).reshape(3).copy()
            elif p_swing_local is not None and phi_c <= 0.10:
                self._swing_start_local = _as_3d_pos(p_swing_local).reshape(3).copy()
            else:
                lat = G1_NOMINAL_STANCE_WIDTH if m == MODE_LEFT_SWING else -G1_NOMINAL_STANCE_WIDTH
                self._swing_start_local = np.array([0.0, lat, 0.0], dtype=np.float64)
            self._initial_u1_local = u1_cand.copy()
            self._locked_u1_local = u1_cand.copy()
            self._locked_u1_yaw = yaw_cand
            self._locked_t1 = t1_cand
            self._is_frozen = phi_c > self.phi_retarget_max
            return self._locked_u1_local.copy(), self._locked_u1_yaw, self._locked_t1, self._is_frozen

        self._last_phi = phi_c
        self._active_step_id = step_id

        # Strict freeze for phi > phi_retarget_max (enforces hardware freeze for all phi > 0.70 as well)
        if phi_c > self.phi_retarget_max:
            self._is_frozen = True
            return self._locked_u1_local.copy(), self._locked_u1_yaw, self._locked_t1, True

        # Online re-targeting for phi <= 0.65:
        #   * Keep T_1 fixed at the step's initial locked duration;
        #   * Cap perturbation around original locked target p1 to max_retarget_pert (0.14 m);
        #   * Clamp total distance from live swing foot to remaining reachability v_swing_max * t_rem;
        #   * Enforce training-aligned dx, |dy| in [0.15, 0.36], and asymmetric dpsi bounds.
        self._is_frozen = False
        t_eff = self._locked_t1
        clamped_u1 = u1_cand.copy()
        if self._initial_u1_local is not None and self.max_retarget_pert > 0.0:
            pert_x = float(clamped_u1[0] - self._initial_u1_local[0])
            pert_y = float(clamped_u1[1] - self._initial_u1_local[1])
            pert_dist = math.hypot(pert_x, pert_y)
            if pert_dist > self.max_retarget_pert and pert_dist > 1e-12:
                sc_p = self.max_retarget_pert / pert_dist
                clamped_u1[0] = float(self._initial_u1_local[0]) + pert_x * sc_p
                clamped_u1[1] = float(self._initial_u1_local[1]) + pert_y * sc_p

        is_retargeted = (
            float(np.max(np.abs(u1_cand[:2] - self._locked_u1_local[:2]))) > 1e-9
            or abs(float(wrap_to_pi_np(yaw_cand - self._locked_u1_yaw))) > 1e-9
        )
        if p_swing_local is not None or is_retargeted:
            p_sw = (
                _as_3d_pos(p_swing_local).reshape(3)
                if p_swing_local is not None
                else self.estimate_swing_pos_local(phi_c)
            )
            r_max = max(0.0, self.v_swing_max * (1.0 - phi_c) * t_eff)
            delta_xy = clamped_u1[:2] - p_sw[:2]
            dist_xy = float(math.hypot(float(delta_xy[0]), float(delta_xy[1])))
            if dist_xy > r_max and dist_xy > 1e-12:
                scale = r_max / dist_xy
                clamped_u1[0] = p_sw[0] + delta_xy[0] * scale
                clamped_u1[1] = p_sw[1] + delta_xy[1] * scale

        max_dyaw = max(0.0, self.wz_swing_max * (1.0 - phi_c) * t_eff)
        dyaw = float(wrap_to_pi_np(yaw_cand - self._locked_u1_yaw))
        clamped_yaw = float(wrap_to_pi_np(self._locked_u1_yaw + float(np.clip(dyaw, -max_dyaw, max_dyaw))))

        # Enforce training-aligned reachability, strict anti-crossover |dy| in [0.15, 0.36], & asymmetric dpsi
        clamped_u1, clamped_yaw = clamp_u1_local_np(m, clamped_u1, clamped_yaw)

        self._locked_u1_local = clamped_u1.copy()
        self._locked_u1_yaw = clamped_yaw
        return self._locked_u1_local.copy(), self._locked_u1_yaw, self._locked_t1, False

    def update_world(
        self,
        mode: int | str,
        p_stance: np.ndarray,
        psi_stance: float,
        step1: FootstepTarget,
        phi: float,
        *,
        p_swing_world: np.ndarray | None = None,
        swing_start_world: np.ndarray | None = None,
        step_id: int | None = None,
    ) -> tuple[FootstepTarget, bool]:
        """Apply mid-swing target lock to world-frame ``step1`` via ``F_stance``."""
        dp1, dpsi1 = world_to_local_pose_np(step1.pos, step1.yaw, p_stance, psi_stance)
        p_sw_loc = None
        if p_swing_world is not None:
            p_sw_loc, _ = world_to_local_pose_np(p_swing_world, psi_stance, p_stance, psi_stance)
        sw_start_loc = None
        if swing_start_world is not None:
            sw_start_loc, _ = world_to_local_pose_np(swing_start_world, psi_stance, p_stance, psi_stance)

        u1_loc, u1_yaw, t1_out, frozen = self.update_local(
            mode,
            dp1,
            float(dpsi1),
            phi,
            step1.step_duration,
            p_swing_local=p_sw_loc,
            swing_start_local=sw_start_loc,
            step_id=step_id,
        )
        pw, psiw = local_to_world_pose_np(u1_loc, u1_yaw, p_stance, psi_stance)
        out_step = step1.copy()
        out_step.pos = pw
        out_step.yaw = float(psiw)
        out_step.step_duration = t1_out
        return out_step, frozen

    def filter_g_step(
        self,
        g_step: np.ndarray,
        *,
        p_swing_local: np.ndarray | None = None,
        step_id: int | None = None,
    ) -> np.ndarray:
        """Directly filter a 17-D ``g_step`` vector, freezing ``u_1`` for ``phi > 0.65``/``0.70`` while allowing ``u_2`` updates."""
        dec = decode_g_step_np(g_step)
        mode = int(dec["mode"])
        if mode == MODE_DS_STOP:
            self.reset()
            self._active_mode = MODE_DS_STOP
            return np.asarray(g_step, dtype=np.float64).copy()

        phi = float(dec["phi"])
        t1_in = float(dec["T_1"]) if float(dec["T_1"]) > 1e-3 else (self._locked_t1 if self._locked_t1 > 0 else 0.42)
        u1_loc, u1_yaw, t1_out, _ = self.update_local(
            mode,
            np.asarray(dec["u1_pos_local"], dtype=np.float64),
            float(dec["u1_yaw_local"]),
            phi,
            t1_in,
            p_swing_local=p_swing_local,
            step_id=step_id,
        )
        t_rem = (1.0 - phi) * t1_out
        return encode_g_step_local_np(
            mode,
            u1_loc,
            u1_yaw,
            phi=phi,
            T_1=t1_out,
            u2_pos=np.asarray(dec["u2_pos_local"], dtype=np.float64),
            u2_yaw=float(dec["u2_yaw_local"]),
            stop_flag_2=float(dec["stop_flag_2"]),
            T_rem=t_rem,
        )
