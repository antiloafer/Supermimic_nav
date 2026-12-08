"""Pure-NumPy multimodal ``K=4, M_mode=3`` footstep sampler & hard-constraint post-processing.

Zero ``torch``, ``mjlab``, or ``mujoco`` dependencies for PC2 Orin NX deployment,
CPU offline evaluation, and Sim2Sim closed-loop execution on the Unitree G1
(Decisions B1–B4, D4, E1; ``docs/FOOTSTEP_PLANNER_TRAINING_DESIGN.md`` §5.2.2–5.2.4).

Locked onboard-observable input contracts (all in live gravity-leveled ``F_stance``):
  * ``obs_state``: ``(..., 34)`` (never ``z_adapt`` or privileged ``xi[6:41]``):
      - ``[0:3]``   ``e_mode``    ``[L_swing, R_swing, DS_stop]``
      - ``[3:6]``   ``timing``    ``[sin(pi * phi), cos(pi * phi), T_rem]``
      - ``[6:11]``  ``sw_pose``   ``[x_sw, y_sw, z_sw, cos_psi_sw, sin_psi_sw]``
      - ``[11:14]`` ``sw_vel``    ``[vx_sw, vy_sw, vz_sw]``
      - ``[14:19]`` ``active_u1`` ``[dx1, dy1, dz1, cos_dpsi1, sin_dpsi1]``
      - ``[19:24]`` ``pel_pose``  ``[x_pel, y_pel, z_pel, cos_psi_pel, sin_psi_pel]``
      - ``[24:26]`` ``v_com_xy``  ``[vx_com, vy_com]``
      - ``[26:28]`` ``xi_dcm_xy`` ``[xi_x, xi_y]``
      - ``[28:31]`` ``proj_grav`` ``[gx, gy, gz]`` in body frame (upright ``[0, 0, -1]``)
      - ``[31:34]`` ``ang_vel_b`` ``[wx, wy, wz]`` in body frame
    Optional trailing ``[34:40]`` ``xi_contact`` (6-D normalized ``xi[0:6]`` or
    ``Policy.aux_contact_head`` estimate) giving ``40-D`` input when ``use_contact_xi=True``.
  * ``path_waypoints``: ``(..., N, 6)``, default ``N = 10``,
    ``[x, y, cos_psi, sin_psi, v_ref, is_terminal]``.
  * ``obs_tubes``: ``(..., M, 7)``, default ``M = 6``,
    ``[cx, cy, vx, vy, r, sigma_v, valid_mask]``.

Locked default raw output layout (``112-D`` for ``M_mode = 3, K = 4``):
  * ``[0:3]``     ``pi_logits``         ``(..., 3)``
  * ``[3:99]``    ``cont_params``       ``(..., 3, 4, 4, 2)`` (``[..., 0]=mu, [..., 1]=log_std``)
  * ``[99:111]``  ``stop_logits``       ``(..., 3, 4, 1)``
  * ``[111:112]`` ``first_swing_logit`` ``(..., 1)`` (``>= 0`` / ``sigmoid >= 0.5`` => Left swings first)
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from supermimic.planner.landability_np import (
    LANDABILITY_CONTACT_XI_DIM,
    LANDABILITY_OBS_CORE_DIM,
)
from supermimic.planner.path_utils import (
    DEFAULT_OBS_NUM_SLOTS,
    DEFAULT_PATH_NUM_WAYPOINTS,
    OBS_TUBE_SLOT_DIM,
    PATH_WAYPOINT_DIM,
)
from supermimic.planner.types import (
    DS_CANONICAL_U2,
    FOOT_LEFT,
    FOOT_RIGHT,
    FOOTSTEP_CMD_DIM,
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
    encode_g_step_local_np,
)

# ---------------------------------------------------------------------------
# Locked Canonical Constants (shared with policy/footstep_planner_net.py)
# ---------------------------------------------------------------------------

SAMPLER_SCHEMA_VERSION: int = 1

SAMPLER_OBS_STATE_DIM: int = 34
SAMPLER_EMODE_SLICE: slice = slice(0, 3)
SAMPLER_TIMING_SLICE: slice = slice(3, 6)
SAMPLER_SW_POSE_SLICE: slice = slice(6, 11)
SAMPLER_SW_VEL_SLICE: slice = slice(11, 14)
SAMPLER_ACTIVE_U1_SLICE: slice = slice(14, 19)
SAMPLER_PEL_POSE_SLICE: slice = slice(19, 24)
SAMPLER_V_COM_SLICE: slice = slice(24, 26)
SAMPLER_XI_DCM_SLICE: slice = slice(26, 28)
SAMPLER_PROJ_GRAV_SLICE: slice = slice(28, 31)
SAMPLER_ANG_VEL_SLICE: slice = slice(31, 34)

SAMPLER_CONTACT_XI_DIM: int = 6
SAMPLER_XI_CONTACT_SLICE: slice = slice(34, 40)
SAMPLER_OBS_STATE_WITH_XI_DIM: int = SAMPLER_OBS_STATE_DIM + SAMPLER_CONTACT_XI_DIM  # 40

SAMPLER_DEFAULT_NUM_WAYPOINTS: int = 10
SAMPLER_WAYPOINT_DIM: int = 6
SAMPLER_DEFAULT_NUM_OBS_SLOTS: int = 6
SAMPLER_OBS_TUBE_DIM: int = 7
SAMPLER_OBS_TUBE_FEAT_DIM: int = 6
SAMPLER_OBS_TUBE_VALID_IDX: int = 6

SAMPLER_HORIZON_STEPS: int = 4
SAMPLER_NUM_MODES: int = 3
SAMPLER_CONT_PARAM_DIM: int = 4
SAMPLER_DECODED_STEP_SE2_DIM: int = 6

SAMPLER_PI_LOGITS_SLICE: slice = slice(0, 3)
SAMPLER_CONT_PARAMS_SLICE: slice = slice(3, 99)
SAMPLER_STOP_LOGITS_SLICE: slice = slice(99, 111)
SAMPLER_FIRST_SWING_LOGIT_SLICE: slice = slice(111, 112)
SAMPLER_RAW_OUTPUT_DIM: int = 112

SAMPLER_STEP_DT: float = 0.02
SAMPLER_T_TICK_MIN: int = 15
SAMPLER_T_TICK_MAX: int = 27
SAMPLER_DEFAULT_LOG_STD_MIN: float = -4.0
SAMPLER_DEFAULT_LOG_STD_MAX: float = 1.0
SAMPLER_SUPPORTED_ACTIVATIONS: tuple[str, ...] = ("silu", "gelu", "tanh", "relu")

# Swing-foot-signed continuous parameter bounds: [dx, dy_out, dpsi_out, T_k]
SAMPLER_CONT_LOWER: tuple[float, float, float, float] = (
    -G1_MAX_DX_BWD,
    G1_MIN_LATERAL_Y,
    -G1_MAX_DPSI_INWARD,
    G1_STEP_T_MIN,
)
SAMPLER_CONT_UPPER: tuple[float, float, float, float] = (
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MAX_DPSI_OUTWARD,
    G1_STEP_T_MAX,
)
SAMPLER_CONT_MID: tuple[float, float, float, float] = tuple(
    0.5 * (lo + hi) for lo, hi in zip(SAMPLER_CONT_LOWER, SAMPLER_CONT_UPPER, strict=True)
)  # type: ignore[assignment]
SAMPLER_CONT_HALF: tuple[float, float, float, float] = tuple(
    0.5 * (hi - lo) for lo, hi in zip(SAMPLER_CONT_LOWER, SAMPLER_CONT_UPPER, strict=True)
)  # type: ignore[assignment]

_CONT_MID_F32 = np.asarray(SAMPLER_CONT_MID, dtype=np.float32)
_CONT_HALF_F32 = np.asarray(SAMPLER_CONT_HALF, dtype=np.float32)
_CONT_MID_F64 = np.asarray(SAMPLER_CONT_MID, dtype=np.float64)
_CONT_HALF_F64 = np.asarray(SAMPLER_CONT_HALF, dtype=np.float64)
_TUBE_MAX_SENTINEL: float = -1.0e9
# Small inward safety margin so fp32-cast outputs strictly satisfy F_land >= 0.15 and ell <= 1.35.
_PROJ_SAFETY_EPS: float = 1.5e-6
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_ERF_FN: Callable[[np.ndarray], np.ndarray] | None = None

# Compile-time contract parity assertions.
assert (SAMPLER_SW_VEL_SLICE.stop - SAMPLER_EMODE_SLICE.start) + (
    SAMPLER_ANG_VEL_SLICE.stop - SAMPLER_PEL_POSE_SLICE.start
) == LANDABILITY_OBS_CORE_DIM == 29
assert SAMPLER_CONTACT_XI_DIM == LANDABILITY_CONTACT_XI_DIM == 6
assert SAMPLER_OBS_STATE_DIM == 34 and SAMPLER_OBS_STATE_WITH_XI_DIM == 40
assert SAMPLER_DEFAULT_NUM_WAYPOINTS == DEFAULT_PATH_NUM_WAYPOINTS == 10
assert SAMPLER_WAYPOINT_DIM == PATH_WAYPOINT_DIM == 6
assert SAMPLER_DEFAULT_NUM_OBS_SLOTS == DEFAULT_OBS_NUM_SLOTS == 6
assert SAMPLER_OBS_TUBE_DIM == OBS_TUBE_SLOT_DIM == 7
assert (
    SAMPLER_NUM_MODES
    + SAMPLER_NUM_MODES * SAMPLER_HORIZON_STEPS * SAMPLER_CONT_PARAM_DIM * 2
    + SAMPLER_NUM_MODES * SAMPLER_HORIZON_STEPS
    + 1
    == SAMPLER_RAW_OUTPUT_DIM
    == 112
)
assert SAMPLER_T_TICK_MIN * SAMPLER_STEP_DT >= G1_STEP_T_MIN - 1.0e-12
assert SAMPLER_T_TICK_MAX * SAMPLER_STEP_DT <= G1_STEP_T_MAX + 1.0e-12
assert FOOT_LEFT == 0 and FOOT_RIGHT == 1
assert len(DS_CANONICAL_U2) == 6 and FOOTSTEP_CMD_DIM == 17


def compute_sampler_raw_output_dim(
    num_modes: int = SAMPLER_NUM_MODES,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
) -> int:
    """Return flattened raw output dimension for ``(num_modes, horizon_steps)``."""
    m = int(num_modes)
    k = int(horizon_steps)
    if m < 1 or k < 1:
        raise ValueError(f"num_modes and horizon_steps must be >= 1, got ({m}, {k}).")
    return m + m * k * SAMPLER_CONT_PARAM_DIM * 2 + m * k + 1


# ---------------------------------------------------------------------------
# Overflow-Safe Float32 Activation Helpers (zero torch)
# ---------------------------------------------------------------------------


def _get_erf_fn() -> Callable[[np.ndarray], np.ndarray]:
    """Lazily resolve exact vectorized ``erf`` (SciPy if installed, else ``math.erf``)."""
    global _ERF_FN
    if _ERF_FN is None:
        try:
            from scipy.special import erf as _scipy_erf  # type: ignore[import-untyped]

            _ERF_FN = _scipy_erf
        except ImportError:
            _ERF_FN = np.vectorize(math.erf, otypes=[np.float64])
    return _ERF_FN


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Overflow-safe float32 logistic sigmoid without RuntimeWarnings."""
    x32 = np.asarray(x, dtype=np.float32)
    z = np.clip(x32, np.float32(-88.0), np.float32(88.0))
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-z))).astype(np.float32, copy=False)


def _softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable float32 softmax along ``axis``."""
    x32 = np.asarray(logits, dtype=np.float32)
    shifted = x32 - np.max(x32, axis=axis, keepdims=True)
    ex = np.exp(shifted)
    return (ex / np.sum(ex, axis=axis, keepdims=True)).astype(np.float32, copy=False)


def _activate_np(x: np.ndarray, activation: str) -> np.ndarray:
    """Apply hidden activation in float32 matching PyTorch exact formulas."""
    if activation == "silu":
        z = np.clip(x, np.float32(-88.0), np.float32(88.0))
        return (x / (np.float32(1.0) + np.exp(-z))).astype(np.float32, copy=False)
    if activation == "relu":
        return np.maximum(x, np.float32(0.0)).astype(np.float32, copy=False)
    if activation == "tanh":
        return np.tanh(x).astype(np.float32, copy=False)
    if activation == "gelu":
        erf_fn = _get_erf_fn()
        x64 = np.asarray(x, dtype=np.float64)
        return (0.5 * x64 * (1.0 + erf_fn(x64 * _INV_SQRT2))).astype(np.float32)
    raise ValueError(
        f"Unsupported activation {activation!r}; expected one of {SAMPLER_SUPPORTED_ACTIVATIONS}."
    )


# ---------------------------------------------------------------------------
# State Slicing, Continuous Squashing, Duration Quantization & Kinematics
# ---------------------------------------------------------------------------


def extract_landability_obs_core_np(obs_state: np.ndarray) -> np.ndarray:
    """Extract 29-D ``obs_state_core`` for ``LandabilityHead`` from 34-D or 40-D ``obs_state``.

    Strips ``active_u1`` (``[14:19]``) and optional ``xi_contact`` (``[34:40]``):
    ``concat(obs_state[..., :14], obs_state[..., 19:34])``.
    """
    arr = np.asarray(obs_state, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] not in (SAMPLER_OBS_STATE_DIM, SAMPLER_OBS_STATE_WITH_XI_DIM):
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} or "
            f"{SAMPLER_OBS_STATE_WITH_XI_DIM}, got shape {arr.shape}."
        )
    return np.concatenate(
        [arr[..., : SAMPLER_ACTIVE_U1_SLICE.start], arr[..., SAMPLER_ACTIVE_U1_SLICE.stop : 34]],
        axis=-1,
    ).astype(np.float32, copy=False)


def pack_sampler_obs_state_np(
    obs_state: np.ndarray,
    xi_contact: np.ndarray | None = None,
    *,
    use_contact_xi: bool = True,
) -> np.ndarray:
    """Pack ``obs_state`` (34-D or 40-D) with optional 6-D ``xi_contact`` into float32."""
    arr = np.asarray(obs_state, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected obs_state with ndim >= 1, got shape {arr.shape}.")
    if not use_contact_xi:
        if xi_contact is not None:
            raise ValueError("xi_contact cannot be passed when use_contact_xi=False.")
        if arr.shape[-1] != SAMPLER_OBS_STATE_DIM:
            raise ValueError(
                f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} "
                f"(use_contact_xi=False), got shape {arr.shape}."
            )
        return arr
    if arr.shape[-1] == SAMPLER_OBS_STATE_WITH_XI_DIM:
        if xi_contact is not None:
            raise ValueError(
                "Ambiguous input: obs_state already has trailing dim 40 and xi_contact was passed."
            )
        return arr
    if arr.shape[-1] != SAMPLER_OBS_STATE_DIM:
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} or "
            f"{SAMPLER_OBS_STATE_WITH_XI_DIM}, got shape {arr.shape}."
        )
    if xi_contact is None:
        xi = np.zeros((*arr.shape[:-1], SAMPLER_CONTACT_XI_DIM), dtype=np.float32)
    else:
        xi = np.asarray(xi_contact, dtype=np.float32)
        if xi.ndim < 1 or xi.shape[-1] != SAMPLER_CONTACT_XI_DIM:
            raise ValueError(
                f"Expected xi_contact trailing dim {SAMPLER_CONTACT_XI_DIM}, got shape {xi.shape}."
            )
        lead = np.broadcast_shapes(arr.shape[:-1], xi.shape[:-1])
        arr = np.broadcast_to(arr, (*lead, SAMPLER_OBS_STATE_DIM))
        xi = np.broadcast_to(xi, (*lead, SAMPLER_CONTACT_XI_DIM))
    return np.concatenate([arr, xi], axis=-1).astype(np.float32, copy=False)


def _resolve_obs_input_np(
    obs_state: np.ndarray,
    xi_contact: np.ndarray | None,
    use_contact_xi: bool,
) -> np.ndarray:
    """Strict input resolver for ``NumpyFootstepSampler`` (requires explicit ``xi_contact`` if 34-D)."""
    arr = np.asarray(obs_state, dtype=np.float32)
    if arr.ndim < 1:
        raise ValueError(f"Expected obs_state with ndim >= 1, got shape {arr.shape}.")
    if use_contact_xi:
        if arr.shape[-1] == SAMPLER_OBS_STATE_WITH_XI_DIM:
            if xi_contact is not None:
                raise ValueError(
                    "Ambiguous input: obs_state already has dim 40 and xi_contact was passed."
                )
            return arr
        if arr.shape[-1] == SAMPLER_OBS_STATE_DIM:
            if xi_contact is None:
                raise ValueError(
                    f"use_contact_xi=True requires obs_state dim {SAMPLER_OBS_STATE_WITH_XI_DIM} "
                    f"or (obs_state dim {SAMPLER_OBS_STATE_DIM} with xi_contact dim "
                    f"{SAMPLER_CONTACT_XI_DIM})."
                )
            return pack_sampler_obs_state_np(arr, xi_contact, use_contact_xi=True)
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} or "
            f"{SAMPLER_OBS_STATE_WITH_XI_DIM}, got shape {arr.shape}."
        )
    if xi_contact is not None:
        raise ValueError("xi_contact cannot be passed when use_contact_xi=False.")
    if arr.shape[-1] != SAMPLER_OBS_STATE_DIM:
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} (use_contact_xi=False), "
            f"got shape {arr.shape}."
        )
    return arr


def split_raw_sampler_output_np(
    raw_output: np.ndarray,
    *,
    num_modes: int = SAMPLER_NUM_MODES,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
    log_std_min: float = SAMPLER_DEFAULT_LOG_STD_MIN,
    log_std_max: float = SAMPLER_DEFAULT_LOG_STD_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split flat raw output ``(..., 112)`` into ``(pi_logits, mu, log_std, stop_logits, first_swing_logit)``."""
    raw = np.asarray(raw_output, dtype=np.float32)
    m = int(num_modes)
    k = int(horizon_steps)
    expected = compute_sampler_raw_output_dim(m, k)
    if raw.ndim < 1 or raw.shape[-1] != expected:
        raise ValueError(
            f"Expected raw_output trailing dim {expected} for (M={m}, K={k}), got {raw.shape}."
        )
    lead = raw.shape[:-1]
    n_cont = m * k * SAMPLER_CONT_PARAM_DIM * 2
    n_stop = m * k
    idx_cont_end = m + n_cont
    idx_stop_end = idx_cont_end + n_stop

    pi_logits = raw[..., :m]
    cont = raw[..., m:idx_cont_end].reshape(*lead, m, k, SAMPLER_CONT_PARAM_DIM, 2)
    mu = cont[..., 0]
    log_std = np.clip(cont[..., 1], np.float32(log_std_min), np.float32(log_std_max))
    stop_logits = raw[..., idx_cont_end:idx_stop_end].reshape(*lead, m, k, 1)
    first_swing_logit = raw[..., idx_stop_end : idx_stop_end + 1]
    return pi_logits, mu, log_std, stop_logits, first_swing_logit


def pretanh_to_physical_np(
    z: np.ndarray,
    sign_y: float | np.ndarray | None = None,
) -> np.ndarray:
    """Squash pre-tanh ``(..., 4)`` params via ``tanh`` into ``planner/types.py`` bounds.

    When ``sign_y`` is ``None``, returns swing-foot-signed ``[dx, dy_out, dpsi_out, T_k]``:
      * ``dx in [-0.22, +0.38]``
      * ``dy_out in [0.15, 0.36]``
      * ``dpsi_out in [-0.22, +0.45]``
      * ``T_k in [0.30, 0.55]``

    When ``sign_y`` (``+1.0`` Left swing, ``-1.0`` Right swing) is provided, converts
    ``dy = sign_y * dy_out`` and ``dpsi = sign_y * dpsi_out``.
    """
    z32 = np.asarray(z, dtype=np.float32)
    if z32.ndim < 1 or z32.shape[-1] != SAMPLER_CONT_PARAM_DIM:
        raise ValueError(
            f"Expected pre-tanh trailing dim {SAMPLER_CONT_PARAM_DIM}, got shape {z32.shape}."
        )
    out = (_CONT_MID_F32 + _CONT_HALF_F32 * np.tanh(z32)).astype(np.float32, copy=False)
    if sign_y is None:
        return out
    sy = np.asarray(sign_y, dtype=np.float32)
    lead = np.broadcast_shapes(out.shape[:-1], sy.shape)
    res = np.array(np.broadcast_to(out, (*lead, SAMPLER_CONT_PARAM_DIM)), dtype=np.float32, copy=True)
    sy_b = np.broadcast_to(sy, lead)
    res[..., 1] *= sy_b
    res[..., 2] *= sy_b
    return res


def physical_to_pretanh_np(
    steps: np.ndarray,
    sign_y: float | np.ndarray | None = None,
    *,
    eps: float = 1.0e-5,
) -> np.ndarray:
    """Exact inverse of :func:`pretanh_to_physical_np` with safe ``atanh`` clip ``1 - eps``."""
    arr = np.asarray(steps, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != SAMPLER_CONT_PARAM_DIM:
        raise ValueError(
            f"Expected steps trailing dim {SAMPLER_CONT_PARAM_DIM}, got shape {arr.shape}."
        )
    eps_f = float(eps)
    if not (0.0 < eps_f < 1.0):
        raise ValueError(f"eps must be in (0, 1), got {eps}.")
    if sign_y is not None:
        sy = np.asarray(sign_y, dtype=np.float64)
        lead = np.broadcast_shapes(arr.shape[:-1], sy.shape)
        signed = np.array(
            np.broadcast_to(arr, (*lead, SAMPLER_CONT_PARAM_DIM)), dtype=np.float64, copy=True
        )
        sy_b = np.broadcast_to(sy, lead)
        dpsi_w = np.arctan2(np.sin(signed[..., 2]), np.cos(signed[..., 2]))
        signed[..., 1] = sy_b * signed[..., 1]
        signed[..., 2] = sy_b * dpsi_w
    else:
        signed = arr.copy()
        signed[..., 2] = np.arctan2(np.sin(signed[..., 2]), np.cos(signed[..., 2]))
    u = (signed - _CONT_MID_F64) / _CONT_HALF_F64
    lim = 1.0 - eps_f
    u_c = np.clip(u, -lim, lim)
    return np.arctanh(u_c).astype(np.float32)


def quantize_step_duration_np(
    t_k: float | np.ndarray,
    *,
    dt: float = SAMPLER_STEP_DT,
    tick_min: int = SAMPLER_T_TICK_MIN,
    tick_max: int = SAMPLER_T_TICK_MAX,
) -> np.ndarray:
    """Quantize continuous step duration ``T_k`` onto integer ``dt = 0.02 s`` ticks ``[15, 27]``."""
    arr = np.asarray(t_k, dtype=np.float64)
    ticks = np.clip(np.round(arr / float(dt)), int(tick_min), int(tick_max))
    return (ticks * float(dt)).astype(np.float32)


def infer_phi_from_timing_np(timing: np.ndarray) -> np.ndarray:
    """Infer swing phase ``phi in [0, 1]`` from ``timing = [sin(pi * phi), cos(pi * phi), T_rem]``."""
    t = np.asarray(timing, dtype=np.float64)
    if t.ndim < 1 or t.shape[-1] != 3:
        raise ValueError(f"Expected timing trailing dim 3, got shape {t.shape}.")
    sin_p = np.clip(t[..., 0], 0.0, 1.0)
    cos_p = t[..., 1]
    phi = np.arctan2(sin_p, cos_p) / math.pi
    return np.clip(phi, 0.0, 1.0).astype(np.float32)


def infer_mode_from_emode_np(e_mode: np.ndarray) -> np.ndarray:
    """Infer integer mode ``{0: L-swing, 1: R-swing, 2: DS-stop}`` from one-hot ``e_mode (..., 3)``."""
    em = np.asarray(e_mode, dtype=np.float32)
    if em.ndim < 1 or em.shape[-1] != 3:
        raise ValueError(f"Expected e_mode trailing dim 3, got shape {em.shape}.")
    return np.asarray(np.argmax(em, axis=-1), dtype=np.int64)


def compute_swing_sign_schedule_np(
    mode: int | np.ndarray,
    first_swing_is_left: bool | np.ndarray,
    *,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
) -> np.ndarray:
    """Return alternating swing-foot lateral sign schedule ``(..., K)`` in ``{+1.0, -1.0}``.

    * ``MODE_LEFT_SWING (0)``  -> ``[+1, -1, +1, -1, ...]`` (strictly ignores ``first_swing_is_left``)
    * ``MODE_RIGHT_SWING (1)`` -> ``[-1, +1, -1, +1, ...]`` (strictly ignores ``first_swing_is_left``)
    * ``MODE_DS_STOP (2)``     -> uses ``first_swing_is_left`` (``True`` => ``+1``, ``False`` => ``-1``)
    """
    k = int(horizon_steps)
    if k < 1:
        raise ValueError(f"horizon_steps must be >= 1, got {horizon_steps}.")
    m_arr, fs_arr = np.broadcast_arrays(
        np.asarray(mode, dtype=np.int64),
        np.asarray(first_swing_is_left, dtype=bool),
    )
    ds_sign = np.where(fs_arr, np.float32(1.0), np.float32(-1.0))
    s0 = np.where(
        m_arr == MODE_LEFT_SWING,
        np.float32(1.0),
        np.where(m_arr == MODE_RIGHT_SWING, np.float32(-1.0), ds_sign),
    )
    alt = np.where((np.arange(k) % 2) == 0, np.float32(1.0), np.float32(-1.0))
    return (s0[..., None] * alt).astype(np.float32, copy=False)


def project_steps_kinematics_np(
    dx: float | np.ndarray,
    dy: float | np.ndarray,
    dpsi: float | np.ndarray,
    sign_y: float | np.ndarray,
    *,
    rev_min: float = G1_MIN_ANTI_CROSSOVER_Y,
    ell_limit: float = G1_ELLIPSOID_LIMIT,
    safety_eps: float = _PROJ_SAFETY_EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized projection onto G1 box ∩ reverse ``F_land`` anti-crossover ∩ ``1.35`` ellipsoid.

    Mirrors :func:`supermimic.planner.types.clamp_u1_local_np` identically in float64 with a small
    inward ``safety_eps`` (default ``1.5e-6``) so cast ``float32`` outputs strictly satisfy
    ``check_step_kinematics_batch_np`` (zero tolerance on ``ell <= 1.35``) while matching
    ``clamp_u1_local_np`` to ``< 1e-5``.
    """
    dx_a, dy_a, dpsi_raw, sy = np.broadcast_arrays(
        np.asarray(dx, dtype=np.float64),
        np.asarray(dy, dtype=np.float64),
        np.asarray(dpsi, dtype=np.float64),
        np.asarray(sign_y, dtype=np.float64),
    )
    eps = float(safety_eps)
    rev_m = float(rev_min)
    rev_target = rev_m + eps
    ell_lim = float(ell_limit)

    yaw_w = np.arctan2(np.sin(dpsi_raw), np.cos(dpsi_raw))
    dx_c = np.clip(dx_a, -G1_MAX_DX_BWD, G1_MAX_DX_FWD)
    dy_out = np.clip(sy * dy_a, G1_MIN_LATERAL_Y, G1_MAX_LATERAL_Y)
    yaw = sy * np.clip(sy * yaw_w, -G1_MAX_DPSI_INWARD, G1_MAX_DPSI_OUTWARD)

    # 1. Reverse F_land anti-crossover projection onto box ∩ half-space.
    c_y = np.cos(yaw)
    s_signed = sy * np.sin(yaw)
    lat_rev = c_y * dy_out - s_signed * dx_c
    viol_rev = lat_rev < rev_m
    if np.any(viol_rev):
        deficit = np.maximum(0.0, rev_target - lat_rev)
        dy_cand = dy_out + deficit * c_y
        dx_cand = dx_c - deficit * s_signed

        hit_hi_y = dy_cand > G1_MAX_LATERAL_Y
        hit_lo_x = (~hit_hi_y) & (dx_cand < -G1_MAX_DX_BWD)
        hit_hi_x = (~hit_hi_y) & (~hit_lo_x) & (dx_cand > G1_MAX_DX_FWD)

        s_nz = np.abs(s_signed) > 1.0e-12
        s_safe = np.where(s_nz, s_signed, 1.0)
        dx_hi_y = np.where(s_nz, (c_y * G1_MAX_LATERAL_Y - rev_target) / s_safe, dx_cand)

        dy_f = np.where(
            hit_hi_y,
            G1_MAX_LATERAL_Y,
            np.where(
                hit_lo_x,
                (rev_target + s_signed * (-G1_MAX_DX_BWD)) / c_y,
                np.where(hit_hi_x, (rev_target + s_signed * G1_MAX_DX_FWD) / c_y, dy_cand),
            ),
        )
        dx_f = np.where(
            hit_hi_y,
            dx_hi_y,
            np.where(hit_lo_x, -G1_MAX_DX_BWD, np.where(hit_hi_x, G1_MAX_DX_FWD, dx_cand)),
        )
        dx_f = np.clip(dx_f, -G1_MAX_DX_BWD, G1_MAX_DX_FWD)
        dy_f = np.clip(dy_f, G1_MIN_LATERAL_Y, G1_MAX_LATERAL_Y)
        dx_c = np.where(viol_rev, dx_f, dx_c)
        dy_out = np.where(viol_rev, dy_f, dy_out)

    # 2. Coupled reachability ellipsoid shrink toward neutral stance (0, sign_y * 0.24, 0).
    #    Trigger at ell_target = ell_lim * (1 - eps)^2 so boundary points near ell_lim - 1e-8
    #    retain ample margin under float32 rounding and cos/sin -> atan2 roundtrip.
    dx_lim = np.where(dx_c >= 0.0, G1_MAX_DX_FWD, G1_MAX_DX_BWD)
    dy_off = dy_out - G1_NOMINAL_STANCE_WIDTH
    ell = (dx_c / dx_lim) ** 2 + (dy_off / 0.16) ** 2 + (yaw / 0.52) ** 2
    ell_target = ell_lim * (1.0 - eps) * (1.0 - eps)
    over_ell = ell > ell_target
    if np.any(over_ell):
        safe_ell = np.where(over_ell, ell, max(ell_target, 1.0e-12))
        scale = np.sqrt(ell_target / safe_ell)
        dx_c = np.where(over_ell, dx_c * scale, dx_c)
        dy_out = np.where(over_ell, G1_NOMINAL_STANCE_WIDTH + dy_off * scale, dy_out)
        yaw = np.where(over_ell, yaw * scale, yaw)
        c_y = np.cos(yaw)
        s_signed = sy * np.sin(yaw)

    # 3. Monotone safety pass: moving dy_out toward nominal (0.24) and |dx| toward 0
    #    both increases lat_rev and strictly decreases ell inside the box.
    lat_rev2 = c_y * dy_out - s_signed * dx_c
    if np.any(lat_rev2 < rev_m):
        need_dy = (lat_rev2 < rev_m) & (dy_out < G1_NOMINAL_STANCE_WIDTH)
        dy_need = np.minimum(G1_NOMINAL_STANCE_WIDTH, (rev_target + s_signed * dx_c) / c_y)
        dy_out = np.where(need_dy, np.maximum(dy_out, dy_need), dy_out)

        lat_rev3 = c_y * dy_out - s_signed * dx_c
        s_nz2 = np.abs(s_signed) > 1.0e-12
        s_safe2 = np.where(s_nz2, s_signed, 1.0)
        need_dx = (lat_rev3 < rev_m) & s_nz2
        dx_fix = np.clip((c_y * dy_out - rev_target) / s_safe2, -G1_MAX_DX_BWD, G1_MAX_DX_FWD)
        dx_c = np.where(need_dx, dx_fix, dx_c)

    return (
        dx_c.astype(np.float32),
        (sy * dy_out).astype(np.float32),
        yaw.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# Structured Decoded Output & 17-D g_step Conversion (Pure NumPy)
# ---------------------------------------------------------------------------


@dataclass
class DecodedSamplerOutput:
    """Post-processed multimodal footstep sampler output (pure NumPy)."""

    steps_se2: np.ndarray  # (..., M_mode, K, 6) [dx, dy, cos_dpsi, sin_dpsi, T_k, stop_flag_k]
    steps_raw: np.ndarray  # (..., M_mode, K, 4) [dx, dy, dpsi, T_k]
    stop_flags: np.ndarray  # (..., M_mode, K) monotone binary {0.0, 1.0}
    stop_probs: np.ndarray  # (..., M_mode, K) sigmoid(stop_logits)
    pi_logits: np.ndarray  # (..., M_mode)
    pi_probs: np.ndarray  # (..., M_mode) softmax(pi_logits)
    mu: np.ndarray  # (..., M_mode, K, 4) pre-tanh mean
    log_std: np.ndarray  # (..., M_mode, K, 4) clamped pre-tanh log_std
    first_swing_logit: np.ndarray  # (..., 1)
    first_swing_prob: np.ndarray  # (...,)
    first_swing_is_left: np.ndarray  # (...,) bool (True => FOOT_LEFT swings first)
    u1_locked: np.ndarray  # (...,) bool (True => phi > G1_RETARGET_PHI_MAX & mode != DS_STOP)
    sign_y: np.ndarray  # (..., K) alternating {+1.0, -1.0}
    mode: np.ndarray  # (...,) int64 in {0, 1, 2}
    phi: np.ndarray  # (...,) float32 in [0, 1]
    raw_output: np.ndarray  # (..., raw_dim)

    def to_dict(self) -> dict[str, np.ndarray]:
        return {
            "steps_se2": self.steps_se2,
            "steps_raw": self.steps_raw,
            "stop_flags": self.stop_flags,
            "stop_probs": self.stop_probs,
            "pi_logits": self.pi_logits,
            "pi_probs": self.pi_probs,
            "mu": self.mu,
            "log_std": self.log_std,
            "first_swing_logit": self.first_swing_logit,
            "first_swing_prob": self.first_swing_prob,
            "first_swing_is_left": self.first_swing_is_left,
            "u1_locked": self.u1_locked,
            "sign_y": self.sign_y,
            "mode": self.mode,
            "phi": self.phi,
            "raw_output": self.raw_output,
        }


def decode_sampler_output_np(
    raw_output: np.ndarray,
    obs_state: np.ndarray,
    *,
    sample: bool = False,
    quantize_duration: bool = True,
    project_kinematics: bool = True,
    enforce_u1_lock: bool = True,
    phi: float | np.ndarray | None = None,
    active_t1: float | np.ndarray | None = None,
    active_stop1: float | bool | np.ndarray | None = None,
    first_swing_is_left: bool | np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    num_modes: int = SAMPLER_NUM_MODES,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
    log_std_min: float = SAMPLER_DEFAULT_LOG_STD_MIN,
    log_std_max: float = SAMPLER_DEFAULT_LOG_STD_MAX,
    stop_threshold: float = 0.5,
) -> DecodedSamplerOutput:
    """Decode raw ``(..., 112)`` sampler output with hard kinematics, monotone stop & ``u_1`` lock."""
    raw = np.asarray(raw_output, dtype=np.float32)
    obs = np.asarray(obs_state, dtype=np.float32)
    if obs.ndim < 1 or obs.shape[-1] not in (SAMPLER_OBS_STATE_DIM, SAMPLER_OBS_STATE_WITH_XI_DIM):
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} or "
            f"{SAMPLER_OBS_STATE_WITH_XI_DIM}, got shape {obs.shape}."
        )
    if raw.shape[:-1] != obs.shape[:-1]:
        raise ValueError(
            f"Leading batch shape mismatch: raw_output {raw.shape[:-1]} vs obs_state {obs.shape[:-1]}."
        )
    lead = raw.shape[:-1]
    m = int(num_modes)
    k = int(horizon_steps)

    pi_logits, mu, log_std, stop_logits, first_swing_logit = split_raw_sampler_output_np(
        raw,
        num_modes=m,
        horizon_steps=k,
        log_std_min=log_std_min,
        log_std_max=log_std_max,
    )
    pi_probs = _softmax_np(pi_logits, axis=-1)
    stop_probs = _sigmoid_np(stop_logits[..., 0])
    fs_logit_s = first_swing_logit[..., 0]
    fs_prob = _sigmoid_np(fs_logit_s)

    mode = infer_mode_from_emode_np(obs[..., SAMPLER_EMODE_SLICE])
    gen = np.random.default_rng() if (sample and rng is None) else rng

    if first_swing_is_left is not None:
        ds_fs_left = np.broadcast_to(np.asarray(first_swing_is_left, dtype=bool), lead)
    elif sample:
        assert gen is not None
        ds_fs_left = gen.random(lead) < fs_prob
    else:
        # Convention: logit >= 0.0 (equivalent to sigmoid >= 0.5) => FOOT_LEFT swings first.
        ds_fs_left = fs_logit_s >= np.float32(0.0)

    eff_fs_left = np.asarray(
        np.where(mode == MODE_LEFT_SWING, True, np.where(mode == MODE_RIGHT_SWING, False, ds_fs_left)),
        dtype=bool,
    )
    sign_y = compute_swing_sign_schedule_np(mode, eff_fs_left, horizon_steps=k)  # (..., K)
    sign_y_mk = np.broadcast_to(sign_y[..., None, :], (*lead, m, k))

    if sample:
        assert gen is not None
        eps = gen.standard_normal(mu.shape).astype(np.float32)
        z = mu + np.exp(log_std) * eps
    else:
        z = mu

    phys = pretanh_to_physical_np(z, sign_y=sign_y_mk)  # (..., M, K, 4)
    dx = phys[..., 0]
    dy = phys[..., 1]
    dpsi = phys[..., 2]
    t_k = phys[..., 3]

    if project_kinematics:
        dx, dy, dpsi = project_steps_kinematics_np(dx, dy, dpsi, sign_y_mk)

    if quantize_duration:
        t_k = quantize_step_duration_np(t_k)

    cos_dpsi = np.cos(dpsi).astype(np.float32, copy=False)
    sin_dpsi = np.sin(dpsi).astype(np.float32, copy=False)

    if sample:
        assert gen is not None
        stop_flags = (gen.random(stop_probs.shape) < stop_probs).astype(np.float32)
    else:
        stop_flags = (stop_probs >= np.float32(stop_threshold)).astype(np.float32)

    if phi is None:
        phi_arr = infer_phi_from_timing_np(obs[..., SAMPLER_TIMING_SLICE])
    else:
        phi_arr = np.clip(
            np.broadcast_to(np.asarray(phi, dtype=np.float32), lead),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32, copy=False)

    u1_locked = np.asarray(
        (mode != MODE_DS_STOP) & (phi_arr > np.float32(G1_RETARGET_PHI_MAX))
        if enforce_u1_lock
        else np.zeros(lead, dtype=bool),
        dtype=bool,
    )

    # Apply phi > 0.65 hard lock AFTER projection & quantization so zero drift occurs on step 0.
    if np.any(u1_locked):
        dx = dx.copy()
        dy = dy.copy()
        dpsi = dpsi.copy()
        cos_dpsi = cos_dpsi.copy()
        sin_dpsi = sin_dpsi.copy()
        t_k = t_k.copy()
        stop_flags = stop_flags.copy()

        act_u1 = obs[..., SAMPLER_ACTIVE_U1_SLICE]  # (..., 5) [dx, dy, dz, cos, sin]
        lock_m = u1_locked[..., None]  # (..., 1)

        dx_l = act_u1[..., 0:1]
        dy_l = act_u1[..., 1:2]
        cos_l = act_u1[..., 3:4]
        sin_l = act_u1[..., 4:5]
        dpsi_l = np.arctan2(sin_l, cos_l).astype(np.float32)

        if active_t1 is not None:
            t1_l = np.broadcast_to(np.asarray(active_t1, dtype=np.float32), lead)[..., None]
        else:
            t_rem = np.asarray(obs[..., 5], dtype=np.float64)
            denom = np.maximum(1.0 - phi_arr.astype(np.float64), 1.0e-6)
            t1_l = np.clip(t_rem / denom, G1_STEP_T_MIN, G1_STEP_T_MAX).astype(np.float32)[..., None]

        if active_stop1 is not None:
            s1_raw = np.broadcast_to(np.asarray(active_stop1, dtype=np.float32), lead)
            s1_l = (s1_raw >= np.float32(0.5)).astype(np.float32)[..., None]
        else:
            s1_l = np.zeros((*lead, 1), dtype=np.float32)

        dx[..., :, 0] = np.where(lock_m, dx_l, dx[..., :, 0])
        dy[..., :, 0] = np.where(lock_m, dy_l, dy[..., :, 0])
        cos_dpsi[..., :, 0] = np.where(lock_m, cos_l, cos_dpsi[..., :, 0])
        sin_dpsi[..., :, 0] = np.where(lock_m, sin_l, sin_dpsi[..., :, 0])
        dpsi[..., :, 0] = np.where(lock_m, dpsi_l, dpsi[..., :, 0])
        t_k[..., :, 0] = np.where(lock_m, t1_l, t_k[..., :, 0])
        stop_flags[..., :, 0] = np.where(lock_m, s1_l, stop_flags[..., :, 0])

    # Monotone stop_flag_k along horizon k = 0..K-1.
    stop_flags = np.maximum.accumulate(stop_flags, axis=-1).astype(np.float32, copy=False)

    # Canonical DS hold for any step k >= 1 where stop_flag_{k-1} == 1.0 (leaves step 0 untouched).
    if k > 1:
        prev_stopped = stop_flags[..., :-1] >= np.float32(0.5)
        if np.any(prev_stopped):
            dx = dx.copy()
            dy = dy.copy()
            dpsi = dpsi.copy()
            cos_dpsi = cos_dpsi.copy()
            sin_dpsi = sin_dpsi.copy()
            t_k = t_k.copy()
            stop_flags = stop_flags.copy()

            hold_dy = sign_y_mk[..., 1:] * np.float32(G1_NOMINAL_STANCE_WIDTH)
            dx[..., 1:] = np.where(prev_stopped, np.float32(0.0), dx[..., 1:])
            dy[..., 1:] = np.where(prev_stopped, hold_dy, dy[..., 1:])
            dpsi[..., 1:] = np.where(prev_stopped, np.float32(0.0), dpsi[..., 1:])
            cos_dpsi[..., 1:] = np.where(prev_stopped, np.float32(1.0), cos_dpsi[..., 1:])
            sin_dpsi[..., 1:] = np.where(prev_stopped, np.float32(0.0), sin_dpsi[..., 1:])
            t_k[..., 1:] = np.where(prev_stopped, np.float32(G1_STEP_T_MIN), t_k[..., 1:])
            stop_flags[..., 1:] = np.where(prev_stopped, np.float32(1.0), stop_flags[..., 1:])

    steps_raw = np.stack([dx, dy, dpsi, t_k], axis=-1).astype(np.float32, copy=False)
    steps_se2 = np.stack([dx, dy, cos_dpsi, sin_dpsi, t_k, stop_flags], axis=-1).astype(
        np.float32, copy=False
    )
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
        mode=mode,
        phi=phi_arr,
        raw_output=raw,
    )


def _select_mode_steps_np(
    decoded_or_steps: DecodedSamplerOutput | np.ndarray,
    lead: tuple[int, ...],
    mode_idx: int | np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract ``(..., K, 6)`` SE(2) steps for ``mode_idx`` and optional ``first_swing_is_left``."""
    fs_left: np.ndarray | None = None
    if isinstance(decoded_or_steps, DecodedSamplerOutput):
        arr = np.asarray(decoded_or_steps.steps_se2, dtype=np.float64)
        fs_left = np.asarray(decoded_or_steps.first_swing_is_left, dtype=bool)
    else:
        arr = np.asarray(decoded_or_steps, dtype=np.float64)

    if arr.ndim == len(lead) + 2 and arr.shape[:-2] == lead and arr.shape[-1] == 6:
        # Already mode-selected: (..., K, 6)
        return arr, fs_left
    if arr.ndim != len(lead) + 3 or arr.shape[:-3] != lead or arr.shape[-1] != 6:
        raise ValueError(
            f"Expected steps_se2 shape {(*lead, 'M_mode', 'K', 6)} or {(*lead, 'K', 6)}, "
            f"got {arr.shape}."
        )
    n_modes = arr.shape[-3]
    if isinstance(mode_idx, (int, np.integer)):
        idx = int(mode_idx)
        if not (-n_modes <= idx < n_modes):
            raise IndexError(f"mode_idx={idx} out of bounds for num_modes={n_modes}.")
        return arr[..., idx, :, :], fs_left

    idx_arr = np.broadcast_to(np.asarray(mode_idx, dtype=np.int64), lead)
    if np.any((idx_arr < -n_modes) | (idx_arr >= n_modes)):
        raise IndexError(f"mode_idx contains entries out of bounds for num_modes={n_modes}.")
    idx_pos = np.where(idx_arr < 0, idx_arr + n_modes, idx_arr)
    k = arr.shape[-2]
    flat_arr = arr.reshape(-1, n_modes, k, 6)
    flat_idx = idx_pos.reshape(-1)
    sel = flat_arr[np.arange(flat_arr.shape[0]), flat_idx]
    return sel.reshape(*lead, k, 6), fs_left


def encode_sampler_mode_to_g_step_np(
    decoded_or_steps: DecodedSamplerOutput | np.ndarray,
    obs_state: np.ndarray,
    mode_idx: int | np.ndarray = 0,
    *,
    phi: float | np.ndarray | None = None,
    t_rem: float | np.ndarray | None = None,
    exit_ds: bool = False,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Convert selected sampler mode into canonical 17-D ``g_step`` via ``encode_g_step_local_np``.

    Strictly preserves the locked 17-D ``g_step`` contract (zero modification to ``types.py``).
    When ``obs_state`` is in ``MODE_DS_STOP``:
      * ``exit_ds=False`` (default): keeps ``MODE_DS_STOP`` (``phi=1.0, T_rem=0.0, u_2=DS_CANONICAL_U2``).
      * ``exit_ds=True`` and ``stop_flag_1 < 0.5``: encodes the first swing step leaving DS-stop
        (``MODE_LEFT_SWING`` if ``first_swing_is_left`` else ``MODE_RIGHT_SWING``, ``phi=0.0``).
    """
    obs = np.asarray(obs_state, dtype=np.float64)
    if obs.ndim < 1 or obs.shape[-1] not in (SAMPLER_OBS_STATE_DIM, SAMPLER_OBS_STATE_WITH_XI_DIM):
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} or "
            f"{SAMPLER_OBS_STATE_WITH_XI_DIM}, got shape {obs.shape}."
        )
    lead = obs.shape[:-1]
    steps, fs_left = _select_mode_steps_np(decoded_or_steps, lead, mode_idx)
    k = steps.shape[-2]
    if k < 1:
        raise ValueError("steps_se2 must contain at least 1 horizon step.")

    mode_arr = infer_mode_from_emode_np(obs[..., SAMPLER_EMODE_SLICE])
    if phi is None:
        phi_arr = infer_phi_from_timing_np(obs[..., SAMPLER_TIMING_SLICE]).astype(np.float64)
    else:
        phi_arr = np.clip(np.broadcast_to(np.asarray(phi, dtype=np.float64), lead), 0.0, 1.0)

    trem_in = (
        None
        if t_rem is None
        else np.maximum(0.0, np.broadcast_to(np.asarray(t_rem, dtype=np.float64), lead))
    )

    n_items = int(math.prod(lead)) if lead else 1
    obs_f = obs.reshape(n_items, obs.shape[-1])
    steps_f = steps.reshape(n_items, k, 6)
    mode_f = mode_arr.reshape(n_items)
    phi_f = phi_arr.reshape(n_items)
    trem_f = None if trem_in is None else trem_in.reshape(n_items)
    fs_f = None if fs_left is None else fs_left.reshape(n_items)

    out = np.empty((n_items, FOOTSTEP_CMD_DIM), dtype=np.float64)
    for i in range(n_items):
        m_i = int(mode_f[i])
        s1 = steps_f[i, 0]
        dx1, dy1, c1, sn1, t1_val, stop1_val = (
            float(s1[0]),
            float(s1[1]),
            float(s1[2]),
            float(s1[3]),
            float(s1[4]),
            float(s1[5]),
        )
        dpsi1 = math.atan2(sn1, c1)
        phi_i = float(phi_f[i])
        is_locked = (m_i != MODE_DS_STOP) and (phi_i > G1_RETARGET_PHI_MAX)
        dz1 = float(obs_f[i, 16]) if is_locked else 0.0
        u1_pos = np.array([dx1, dy1, dz1], dtype=np.float64)

        if m_i == MODE_DS_STOP and exit_ds and stop1_val < 0.5:
            go_left = bool(fs_f[i]) if fs_f is not None else (dy1 >= 0.0)
            m_out = MODE_LEFT_SWING if go_left else MODE_RIGHT_SWING
            phi_out = 0.0
            trem_out = max(0.0, t1_val) if trem_f is None else float(trem_f[i])
        elif m_i == MODE_DS_STOP:
            m_out = MODE_DS_STOP
            phi_out = 1.0
            trem_out = 0.0
        else:
            m_out = m_i
            phi_out = phi_i
            if trem_f is not None:
                trem_out = float(trem_f[i])
            elif is_locked:
                trem_out = max(0.0, float(obs_f[i, 5]))
            else:
                trem_out = (1.0 - phi_out) * max(0.0, t1_val)

        if m_out == MODE_DS_STOP or k < 2:
            out[i] = encode_g_step_local_np(
                m_out,
                u1_pos,
                dpsi1,
                phi=phi_out,
                T_1=0.0 if m_out == MODE_DS_STOP else t1_val,
                u2_pos=None,
                stop_flag_2=1.0 if m_out == MODE_DS_STOP else 0.0,
                T_rem=trem_out,
                dtype=np.float64,
            )
        else:
            s2 = steps_f[i, 1]
            u2_pos = np.array([float(s2[0]), float(s2[1]), 0.0], dtype=np.float64)
            dpsi2 = math.atan2(float(s2[3]), float(s2[2]))
            stop2_val = 1.0 if float(s2[5]) >= 0.5 else 0.0
            out[i] = encode_g_step_local_np(
                m_out,
                u1_pos,
                dpsi1,
                phi=phi_out,
                T_1=t1_val,
                u2_pos=u2_pos,
                u2_yaw=dpsi2,
                stop_flag_2=stop2_val,
                T_rem=trem_out,
                dtype=np.float64,
            )

    res = out.reshape(*lead, FOOTSTEP_CMD_DIM)
    return res.astype(dtype, copy=False)


# ---------------------------------------------------------------------------
# Pure-NumPy FootstepSamplerNet Inference Replica
# ---------------------------------------------------------------------------


def _validate_linear_pair(
    w_raw: np.ndarray,
    b_raw: np.ndarray,
    *,
    expected_in: int,
    expected_out: int | None,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    w = np.ascontiguousarray(w_raw, dtype=np.float32)
    b = np.ascontiguousarray(b_raw, dtype=np.float32)
    if w.ndim != 2 or b.ndim != 1 or w.shape[0] != b.shape[0]:
        raise ValueError(f"{name} shape mismatch: weight {w.shape}, bias {b.shape}.")
    if w.shape[1] != expected_in:
        raise ValueError(f"{name} expected in_features={expected_in}, got {w.shape[1]}.")
    if expected_out is not None and w.shape[0] != expected_out:
        raise ValueError(f"{name} expected out_features={expected_out}, got {w.shape[0]}.")
    return w, b


class NumpyFootstepSampler:
    """Zero-``torch`` pure-NumPy replica of :class:`supermimic.policy.footstep_planner_net.FootstepSamplerNet`."""

    def __init__(
        self,
        *,
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        obs_enc_w: np.ndarray,
        obs_enc_b: np.ndarray,
        path_conv_w: np.ndarray,
        path_conv_b: np.ndarray,
        path_fc_w: np.ndarray,
        path_fc_b: np.ndarray,
        tube_fc1_w: np.ndarray,
        tube_fc1_b: np.ndarray,
        tube_fc2_w: np.ndarray,
        tube_fc2_b: np.ndarray,
        trunk_weights: Sequence[np.ndarray],
        trunk_biases: Sequence[np.ndarray],
        use_contact_xi: bool = True,
        num_waypoints: int = SAMPLER_DEFAULT_NUM_WAYPOINTS,
        num_obs_slots: int = SAMPLER_DEFAULT_NUM_OBS_SLOTS,
        horizon_steps: int = SAMPLER_HORIZON_STEPS,
        num_modes: int = SAMPLER_NUM_MODES,
        activation: str = "silu",
        log_std_min: float = SAMPLER_DEFAULT_LOG_STD_MIN,
        log_std_max: float = SAMPLER_DEFAULT_LOG_STD_MAX,
        quantize_duration_eval: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.use_contact_xi = bool(use_contact_xi)
        self.obs_dim = SAMPLER_OBS_STATE_WITH_XI_DIM if self.use_contact_xi else SAMPLER_OBS_STATE_DIM
        self.num_waypoints = int(num_waypoints)
        self.num_obs_slots = int(num_obs_slots)
        self.horizon_steps = int(horizon_steps)
        self.num_modes = int(num_modes)
        if self.num_waypoints < 1:
            raise ValueError(f"num_waypoints must be >= 1, got {self.num_waypoints}.")
        if self.num_obs_slots < 1:
            raise ValueError(f"num_obs_slots must be >= 1, got {self.num_obs_slots}.")
        self.raw_output_dim = compute_sampler_raw_output_dim(self.num_modes, self.horizon_steps)

        act = str(activation).lower()
        if act not in SAMPLER_SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation {activation!r}; expected one of {SAMPLER_SUPPORTED_ACTIVATIONS}."
            )
        self.activation = act

        lmin = float(log_std_min)
        lmax = float(log_std_max)
        if not (math.isfinite(lmin) and math.isfinite(lmax) and lmin <= lmax):
            raise ValueError(f"Invalid log_std bounds: ({log_std_min!r}, {log_std_max!r}).")
        self.log_std_min = lmin
        self.log_std_max = lmax
        self.quantize_duration_eval = bool(quantize_duration_eval)

        mean = np.ascontiguousarray(obs_mean, dtype=np.float32)
        std = np.ascontiguousarray(obs_std, dtype=np.float32)
        if mean.shape != (self.obs_dim,) or std.shape != (self.obs_dim,):
            raise ValueError(
                f"Expected obs_mean/obs_std shape ({self.obs_dim},), got {mean.shape} and {std.shape}."
            )
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std))):
            raise ValueError("obs_mean and obs_std must be strictly finite.")
        if np.any(std < 0.0):
            raise ValueError("obs_std must be non-negative.")
        self.obs_mean = mean
        self.obs_std = np.maximum(std, np.float32(1.0e-6))

        self.obs_enc_w, self.obs_enc_b = _validate_linear_pair(
            obs_enc_w, obs_enc_b, expected_in=self.obs_dim, expected_out=None, name="obs_enc"
        )
        self.obs_hidden_dim = int(self.obs_enc_w.shape[0])

        pc_w = np.ascontiguousarray(path_conv_w, dtype=np.float32)
        pc_b = np.ascontiguousarray(path_conv_b, dtype=np.float32)
        if pc_w.ndim != 3 or pc_b.ndim != 1 or pc_w.shape[0] != pc_b.shape[0]:
            raise ValueError(f"path_conv shape mismatch: weight {pc_w.shape}, bias {pc_b.shape}.")
        if pc_w.shape[1] != SAMPLER_WAYPOINT_DIM:
            raise ValueError(
                f"path_conv expected in_channels={SAMPLER_WAYPOINT_DIM}, got {pc_w.shape[1]}."
            )
        ks = int(pc_w.shape[2])
        if ks < 1 or (ks % 2) != 1:
            raise ValueError(f"path_conv kernel_size must be odd and >= 1, got {ks}.")
        self.path_conv_w = pc_w
        self.path_conv_b = pc_b
        self.path_conv_channels = int(pc_w.shape[0])
        self.path_conv_kernel = ks
        self._path_conv_pad = ks // 2

        self.path_fc_w, self.path_fc_b = _validate_linear_pair(
            path_fc_w,
            path_fc_b,
            expected_in=self.path_conv_channels * self.num_waypoints,
            expected_out=None,
            name="path_fc",
        )
        self.path_hidden_dim = int(self.path_fc_w.shape[0])

        self.tube_fc1_w, self.tube_fc1_b = _validate_linear_pair(
            tube_fc1_w,
            tube_fc1_b,
            expected_in=SAMPLER_OBS_TUBE_FEAT_DIM,
            expected_out=None,
            name="tube_fc1",
        )
        self.tube_hidden_dim = int(self.tube_fc1_w.shape[0])
        self.tube_fc2_w, self.tube_fc2_b = _validate_linear_pair(
            tube_fc2_w,
            tube_fc2_b,
            expected_in=self.tube_hidden_dim,
            expected_out=self.tube_hidden_dim,
            name="tube_fc2",
        )

        if len(trunk_weights) == 0 or len(trunk_weights) != len(trunk_biases):
            raise ValueError(
                f"Expected non-empty matching trunk weights/biases, got "
                f"{len(trunk_weights)} and {len(trunk_biases)}."
            )
        tw_list: list[np.ndarray] = []
        tb_list: list[np.ndarray] = []
        expected_in = self.obs_hidden_dim + self.path_hidden_dim + 2 * self.tube_hidden_dim
        for i, (wr, br) in enumerate(zip(trunk_weights, trunk_biases, strict=True)):
            w, b = _validate_linear_pair(
                wr, br, expected_in=expected_in, expected_out=None, name=f"trunk_{i}"
            )
            tw_list.append(w)
            tb_list.append(b)
            expected_in = int(w.shape[0])
        if expected_in != self.raw_output_dim:
            raise ValueError(
                f"Final trunk layer expected out_features={self.raw_output_dim}, got {expected_in}."
            )
        self.trunk_weights = tw_list
        self.trunk_biases = tb_list

        # Pre-transposed contiguous float32 matrices for minimal single-thread CPU latency.
        self._obs_enc_wt = np.ascontiguousarray(self.obs_enc_w.T, dtype=np.float32)
        # Conv1d(C_in, C_out, K) flattened output order in PyTorch is (B, C_out, N) -> (B, C_out * N).
        # Storing per-tap (C_in, C_out) matrices keeps GEMMs small and avoids zero-padding copies.
        self._path_conv_wt_taps: list[np.ndarray] = [
            np.ascontiguousarray(self.path_conv_w[:, :, tap].T, dtype=np.float32)
            for tap in range(ks)
        ]
        # Permute path_fc input columns from PyTorch (C_out, N) flatten order to (N, C_out) order
        # so we skip an extra transpose+copy of the (B, N, C_out) conv feature map every inference!
        perm = np.arange(self.path_conv_channels * self.num_waypoints).reshape(
            self.path_conv_channels, self.num_waypoints
        )
        perm_nc = perm.T.reshape(-1)
        self._path_fc_wt_nc = np.ascontiguousarray(self.path_fc_w[:, perm_nc].T, dtype=np.float32)
        self._tube_fc1_wt = np.ascontiguousarray(self.tube_fc1_w.T, dtype=np.float32)
        self._tube_fc2_wt = np.ascontiguousarray(self.tube_fc2_w.T, dtype=np.float32)
        self._trunk_wt = [np.ascontiguousarray(w.T, dtype=np.float32) for w in tw_list]

        meta = dict(metadata or {})
        schema_ver = int(meta.get("schema_version", SAMPLER_SCHEMA_VERSION))
        if schema_ver != SAMPLER_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported FootstepSamplerNet schema_version={schema_ver}; "
                f"expected {SAMPLER_SCHEMA_VERSION}."
            )
        meta["schema_version"] = SAMPLER_SCHEMA_VERSION
        meta.setdefault("obs_dim", self.obs_dim)
        meta.setdefault("use_contact_xi", self.use_contact_xi)
        meta.setdefault("num_waypoints", self.num_waypoints)
        meta.setdefault("num_obs_slots", self.num_obs_slots)
        meta.setdefault("horizon_steps", self.horizon_steps)
        meta.setdefault("num_modes", self.num_modes)
        meta.setdefault("raw_output_dim", self.raw_output_dim)
        meta.setdefault("obs_hidden_dim", self.obs_hidden_dim)
        meta.setdefault("path_conv_channels", self.path_conv_channels)
        meta.setdefault("path_conv_kernel", self.path_conv_kernel)
        meta.setdefault("path_hidden_dim", self.path_hidden_dim)
        meta.setdefault("tube_hidden_dim", self.tube_hidden_dim)
        meta.setdefault("trunk_hidden_dims", [int(w.shape[0]) for w in tw_list[:-1]])
        meta.setdefault("activation", self.activation)
        meta.setdefault("log_std_min", self.log_std_min)
        meta.setdefault("log_std_max", self.log_std_max)
        meta.setdefault("quantize_duration_eval", self.quantize_duration_eval)
        self.metadata: dict[str, Any] = meta

    @property
    def schema_version(self) -> int:
        return int(self.metadata["schema_version"])

    @property
    def trunk_hidden_dims(self) -> tuple[int, ...]:
        return tuple(int(w.shape[0]) for w in self.trunk_weights[:-1])

    def _encode_path_flat(self, path_b: np.ndarray) -> np.ndarray:
        """Encode ``(B, N, 6)`` waypoints -> ``(B, path_hidden_dim)`` matching PyTorch Conv1d+Flatten."""
        bsz, n_wp, _ = path_b.shape
        pad = self._path_conv_pad
        taps = self._path_conv_wt_taps
        ks = self.path_conv_kernel
        conv_out = np.broadcast_to(
            self.path_conv_b, (bsz, n_wp, self.path_conv_channels)
        ).copy()
        for tap in range(ks):
            shift = tap - pad
            wt = taps[tap]
            if shift == 0:
                conv_out += path_b @ wt
            elif shift < 0:
                off = -shift
                if off < n_wp:
                    conv_out[:, off:, :] += path_b[:, : n_wp - off, :] @ wt
            else:
                if shift < n_wp:
                    conv_out[:, : n_wp - shift, :] += path_b[:, shift:, :] @ wt
        conv_act = _activate_np(conv_out, self.activation)
        flat_nc = conv_act.reshape(bsz, n_wp * self.path_conv_channels)
        return _activate_np(flat_nc @ self._path_fc_wt_nc + self.path_fc_b, self.activation)

    def _encode_path_single(self, path_s: np.ndarray) -> np.ndarray:
        """Fast ``B=1`` path encoder for ``(N, 6)`` -> ``(path_hidden_dim,)``."""
        n_wp = path_s.shape[0]
        pad = self._path_conv_pad
        taps = self._path_conv_wt_taps
        ks = self.path_conv_kernel
        conv_out = path_s @ taps[pad] + self.path_conv_b
        for tap in range(ks):
            if tap == pad:
                continue
            shift = tap - pad
            wt = taps[tap]
            if shift < 0:
                off = -shift
                if off < n_wp:
                    conv_out[off:] += path_s[: n_wp - off] @ wt
            else:
                if shift < n_wp:
                    conv_out[: n_wp - shift] += path_s[shift:] @ wt
        conv_act = _activate_np(conv_out, self.activation)
        flat_nc = conv_act.reshape(-1)
        return _activate_np(flat_nc @ self._path_fc_wt_nc + self.path_fc_b, self.activation)

    def _encode_tubes_single(self, tubes_s: np.ndarray) -> np.ndarray:
        """Fast ``B=1`` masked Set encoder for ``(M, 7)`` -> ``(2 * tube_hidden_dim,)``."""
        valid = tubes_s[:, SAMPLER_OBS_TUBE_VALID_IDX] > np.float32(0.5)
        n_valid = int(np.count_nonzero(valid))
        hd = self.tube_hidden_dim
        if n_valid == 0:
            return np.zeros(2 * hd, dtype=np.float32)
        feats_v = tubes_s[valid, :SAMPLER_OBS_TUBE_FEAT_DIM]
        h = _activate_np(feats_v @ self._tube_fc1_wt + self.tube_fc1_b, self.activation)
        h = _activate_np(h @ self._tube_fc2_wt + self.tube_fc2_b, self.activation)
        out = np.empty(2 * hd, dtype=np.float32)
        if n_valid == 1:
            row = h[0]
            out[:hd] = row
            out[hd:] = row
        else:
            out[:hd] = h.sum(axis=0) / np.float32(n_valid)
            out[hd:] = h.max(axis=0)
        return out

    def _encode_tubes_batch(self, tubes_b: np.ndarray) -> np.ndarray:
        """Vectorized batched masked Set encoder for ``(B, M, 7)`` -> ``(B, 2 * tube_hidden_dim)``."""
        valid = tubes_b[..., SAMPLER_OBS_TUBE_VALID_IDX : SAMPLER_OBS_TUBE_VALID_IDX + 1] > np.float32(0.5)
        feats = tubes_b[..., :SAMPLER_OBS_TUBE_FEAT_DIM]
        feats_safe = np.where(valid, feats, np.float32(0.0))
        h = _activate_np(feats_safe @ self._tube_fc1_wt + self.tube_fc1_b, self.activation)
        h = _activate_np(h @ self._tube_fc2_wt + self.tube_fc2_b, self.activation)
        h_masked = np.where(valid, h, np.float32(0.0))
        count = valid.astype(np.float32).sum(axis=1)  # (B, 1)
        h_mean = h_masked.sum(axis=1) / np.maximum(count, np.float32(1.0))
        any_valid = count > np.float32(0.5)
        h_for_max = np.where(valid, h_masked, np.float32(_TUBE_MAX_SENTINEL))
        h_max = np.where(any_valid, h_for_max.max(axis=1), np.float32(0.0))
        return np.concatenate([h_mean, h_max], axis=-1).astype(np.float32, copy=False)

    def _run_trunk(self, z: np.ndarray) -> np.ndarray:
        h = z
        wt = self._trunk_wt
        tb = self.trunk_biases
        last = len(wt) - 1
        act = self.activation
        for i in range(last):
            h = _activate_np(h @ wt[i] + tb[i], act)
        return (h @ wt[last] + tb[last]).astype(np.float32, copy=False)

    def forward_raw(
        self,
        obs_state: np.ndarray,
        path_waypoints: np.ndarray,
        obs_tubes: np.ndarray,
        *,
        xi_contact: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute raw ``(..., raw_output_dim)`` float32 network output (``112-D`` by default)."""
        obs = _resolve_obs_input_np(obs_state, xi_contact, self.use_contact_xi)
        path = np.asarray(path_waypoints, dtype=np.float32)
        tubes = np.asarray(obs_tubes, dtype=np.float32)

        lead = obs.shape[:-1]
        if path.shape != (*lead, self.num_waypoints, SAMPLER_WAYPOINT_DIM):
            raise ValueError(
                f"Expected path_waypoints shape {(*lead, self.num_waypoints, SAMPLER_WAYPOINT_DIM)}, "
                f"got {path.shape}."
            )
        if tubes.shape != (*lead, self.num_obs_slots, SAMPLER_OBS_TUBE_DIM):
            raise ValueError(
                f"Expected obs_tubes shape {(*lead, self.num_obs_slots, SAMPLER_OBS_TUBE_DIM)}, "
                f"got {tubes.shape}."
            )

        # Ultra-low-latency fast path for single-sample inference (unbatched 1D or B=1).
        if len(lead) == 0 or (len(lead) == 1 and lead[0] == 1):
            obs_s = obs if len(lead) == 0 else obs[0]
            path_s = path if len(lead) == 0 else path[0]
            tubes_s = tubes if len(lead) == 0 else tubes[0]
            obs_norm = (obs_s - self.obs_mean) / self.obs_std
            obs_emb = _activate_np(obs_norm @ self._obs_enc_wt + self.obs_enc_b, self.activation)
            path_emb = self._encode_path_single(path_s)
            tube_emb = self._encode_tubes_single(tubes_s)
            fused = np.concatenate((obs_emb, path_emb, tube_emb))
            out_s = self._run_trunk(fused)
            return out_s if len(lead) == 0 else out_s[None, :]

        bsz = int(math.prod(lead))
        if bsz == 0:
            return np.empty((*lead, self.raw_output_dim), dtype=np.float32)
        obs_b = obs.reshape(bsz, self.obs_dim)
        path_b = path.reshape(bsz, self.num_waypoints, SAMPLER_WAYPOINT_DIM)
        tubes_b = tubes.reshape(bsz, self.num_obs_slots, SAMPLER_OBS_TUBE_DIM)

        obs_norm = (obs_b - self.obs_mean) / self.obs_std
        obs_emb = _activate_np(obs_norm @ self._obs_enc_wt + self.obs_enc_b, self.activation)
        path_emb = self._encode_path_flat(path_b)
        tube_emb = self._encode_tubes_batch(tubes_b)
        fused = np.concatenate((obs_emb, path_emb, tube_emb), axis=-1)
        out_b = self._run_trunk(fused)
        return out_b.reshape(*lead, self.raw_output_dim)

    def predict(
        self,
        obs_state: np.ndarray,
        path_waypoints: np.ndarray,
        obs_tubes: np.ndarray,
        *,
        xi_contact: np.ndarray | None = None,
        sample: bool = False,
        quantize_duration: bool | None = None,
        project_kinematics: bool = True,
        enforce_u1_lock: bool = True,
        phi: float | np.ndarray | None = None,
        active_t1: float | np.ndarray | None = None,
        active_stop1: float | bool | np.ndarray | None = None,
        first_swing_is_left: bool | np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        stop_threshold: float = 0.5,
    ) -> DecodedSamplerOutput:
        """Run forward pass and apply post-processing constraints -> :class:`DecodedSamplerOutput`."""
        obs = _resolve_obs_input_np(obs_state, xi_contact, self.use_contact_xi)
        raw = self.forward_raw(obs, path_waypoints, obs_tubes)
        q_dur = self.quantize_duration_eval if quantize_duration is None else bool(quantize_duration)
        return decode_sampler_output_np(
            raw,
            obs,
            sample=sample,
            quantize_duration=q_dur,
            project_kinematics=project_kinematics,
            enforce_u1_lock=enforce_u1_lock,
            phi=phi,
            active_t1=active_t1,
            active_stop1=active_stop1,
            first_swing_is_left=first_swing_is_left,
            rng=rng,
            num_modes=self.num_modes,
            horizon_steps=self.horizon_steps,
            log_std_min=self.log_std_min,
            log_std_max=self.log_std_max,
            stop_threshold=stop_threshold,
        )

    def __call__(
        self,
        obs_state: np.ndarray,
        path_waypoints: np.ndarray,
        obs_tubes: np.ndarray,
        **kwargs: Any,
    ) -> DecodedSamplerOutput:
        return self.predict(obs_state, path_waypoints, obs_tubes, **kwargs)

    def save_npz(self, path: str | Path) -> Path:
        """Serialize weights, normalizer, and architecture metadata to a compact ``.npz`` file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(self.metadata)
        meta["schema_version"] = SAMPLER_SCHEMA_VERSION
        payload: dict[str, np.ndarray] = {
            "schema_version": np.asarray(SAMPLER_SCHEMA_VERSION, dtype=np.int64),
            "use_contact_xi": np.asarray(self.use_contact_xi, dtype=np.bool_),
            "num_waypoints": np.asarray(self.num_waypoints, dtype=np.int64),
            "num_obs_slots": np.asarray(self.num_obs_slots, dtype=np.int64),
            "horizon_steps": np.asarray(self.horizon_steps, dtype=np.int64),
            "num_modes": np.asarray(self.num_modes, dtype=np.int64),
            "activation": np.asarray(self.activation),
            "log_std_min": np.asarray(self.log_std_min, dtype=np.float32),
            "log_std_max": np.asarray(self.log_std_max, dtype=np.float32),
            "quantize_duration_eval": np.asarray(self.quantize_duration_eval, dtype=np.bool_),
            "metadata_json": np.asarray(json.dumps(meta, sort_keys=True)),
            "obs_mean": self.obs_mean.astype(np.float32, copy=False),
            "obs_std": self.obs_std.astype(np.float32, copy=False),
            "obs_enc_w": self.obs_enc_w.astype(np.float32, copy=False),
            "obs_enc_b": self.obs_enc_b.astype(np.float32, copy=False),
            "path_conv_w": self.path_conv_w.astype(np.float32, copy=False),
            "path_conv_b": self.path_conv_b.astype(np.float32, copy=False),
            "path_fc_w": self.path_fc_w.astype(np.float32, copy=False),
            "path_fc_b": self.path_fc_b.astype(np.float32, copy=False),
            "tube_fc1_w": self.tube_fc1_w.astype(np.float32, copy=False),
            "tube_fc1_b": self.tube_fc1_b.astype(np.float32, copy=False),
            "tube_fc2_w": self.tube_fc2_w.astype(np.float32, copy=False),
            "tube_fc2_b": self.tube_fc2_b.astype(np.float32, copy=False),
            "num_trunk_layers": np.asarray(len(self.trunk_weights), dtype=np.int64),
        }
        for i, (w, b) in enumerate(zip(self.trunk_weights, self.trunk_biases, strict=True)):
            payload[f"trunk_w_{i}"] = w.astype(np.float32, copy=False)
            payload[f"trunk_b_{i}"] = b.astype(np.float32, copy=False)
        with out_path.open("wb") as fh:
            np.savez(fh, **payload)
        return out_path

    def save(self, path: str | Path) -> Path:
        """Alias for :meth:`save_npz`."""
        return self.save_npz(path)

    @classmethod
    def load_npz(cls, path: str | Path) -> NumpyFootstepSampler:
        """Load ``.npz`` sampler weights with strict ``schema_version`` and shape checks."""
        src = Path(path)
        with np.load(str(src), allow_pickle=False) as data:
            if "schema_version" not in data:
                raise ValueError(f"Missing 'schema_version' in {src}.")
            schema_ver = int(data["schema_version"].item())
            if schema_ver != SAMPLER_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported schema_version={schema_ver} in {src}; "
                    f"expected {SAMPLER_SCHEMA_VERSION}."
                )
            meta: dict[str, Any] = {}
            if "metadata_json" in data:
                parsed = json.loads(str(data["metadata_json"].item()))
                if not isinstance(parsed, dict):
                    raise ValueError(f"Invalid metadata_json in {src}: expected JSON object.")
                meta = parsed
            if "schema_version" in meta and int(meta["schema_version"]) != SAMPLER_SCHEMA_VERSION:
                raise ValueError(
                    f"Metadata schema_version={meta['schema_version']} != {SAMPLER_SCHEMA_VERSION}."
                )
            meta["schema_version"] = schema_ver

            n_trunk = int(data["num_trunk_layers"].item())
            if n_trunk < 1:
                raise ValueError(f"Invalid num_trunk_layers={n_trunk} in {src}.")
            trunk_w = [np.array(data[f"trunk_w_{i}"], dtype=np.float32, copy=True) for i in range(n_trunk)]
            trunk_b = [np.array(data[f"trunk_b_{i}"], dtype=np.float32, copy=True) for i in range(n_trunk)]

            return cls(
                obs_mean=np.array(data["obs_mean"], dtype=np.float32, copy=True),
                obs_std=np.array(data["obs_std"], dtype=np.float32, copy=True),
                obs_enc_w=np.array(data["obs_enc_w"], dtype=np.float32, copy=True),
                obs_enc_b=np.array(data["obs_enc_b"], dtype=np.float32, copy=True),
                path_conv_w=np.array(data["path_conv_w"], dtype=np.float32, copy=True),
                path_conv_b=np.array(data["path_conv_b"], dtype=np.float32, copy=True),
                path_fc_w=np.array(data["path_fc_w"], dtype=np.float32, copy=True),
                path_fc_b=np.array(data["path_fc_b"], dtype=np.float32, copy=True),
                tube_fc1_w=np.array(data["tube_fc1_w"], dtype=np.float32, copy=True),
                tube_fc1_b=np.array(data["tube_fc1_b"], dtype=np.float32, copy=True),
                tube_fc2_w=np.array(data["tube_fc2_w"], dtype=np.float32, copy=True),
                tube_fc2_b=np.array(data["tube_fc2_b"], dtype=np.float32, copy=True),
                trunk_weights=trunk_w,
                trunk_biases=trunk_b,
                use_contact_xi=bool(data["use_contact_xi"].item()),
                num_waypoints=int(data["num_waypoints"].item()),
                num_obs_slots=int(data["num_obs_slots"].item()),
                horizon_steps=int(data["horizon_steps"].item()),
                num_modes=int(data["num_modes"].item()),
                activation=str(data["activation"].item()),
                log_std_min=float(data["log_std_min"].item()),
                log_std_max=float(data["log_std_max"].item()),
                quantize_duration_eval=bool(data["quantize_duration_eval"].item()),
                metadata=meta,
            )

    @classmethod
    def load(cls, path: str | Path) -> NumpyFootstepSampler:
        """Load ``.npz`` sampler weights (alias for :meth:`load_npz`)."""
        return cls.load_npz(path)


# ---------------------------------------------------------------------------
# Pure-NumPy CPU Latency Benchmark Helper
# ---------------------------------------------------------------------------


def benchmark_footstep_sampler_np(
    sampler: NumpyFootstepSampler,
    *,
    batch_size: int = 1,
    warmup: int = 50,
    iters: int = 500,
    seed: int = 0,
    quantize_duration: bool = True,
    num_valid_obstacles: int = 3,
    landability_head: Any | None = None,
) -> dict[str, float]:
    """Measure CPU wall-clock latency (ms) for raw forward, decode, and optional LandabilityHead."""
    bsz = int(batch_size)
    if bsz < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    n_warm = max(0, int(warmup))
    n_iter = max(1, int(iters))
    rng = np.random.default_rng(int(seed))

    obs = np.zeros((bsz, sampler.obs_dim), dtype=np.float32)
    obs[:, MODE_LEFT_SWING] = 1.0
    phi0 = 0.25
    obs[:, 3] = math.sin(math.pi * phi0)
    obs[:, 4] = math.cos(math.pi * phi0)
    obs[:, 5] = (1.0 - phi0) * 0.42
    obs[:, 6:14] = rng.standard_normal((bsz, 8)).astype(np.float32) * 0.1
    obs[:, 14:19] = np.asarray([0.20, 0.24, 0.0, 1.0, 0.0], dtype=np.float32)
    obs[:, 19:24] = np.asarray([0.05, 0.12, 0.757, 1.0, 0.0], dtype=np.float32)
    obs[:, 24:28] = rng.standard_normal((bsz, 4)).astype(np.float32) * 0.15
    obs[:, 28:31] = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
    obs[:, 31:34] = rng.standard_normal((bsz, 3)).astype(np.float32) * 0.05
    if sampler.use_contact_xi:
        obs[:, 34:40] = rng.uniform(-0.5, 0.5, size=(bsz, 6)).astype(np.float32)

    path = rng.standard_normal((bsz, sampler.num_waypoints, SAMPLER_WAYPOINT_DIM)).astype(np.float32) * 0.5
    tubes = np.zeros((bsz, sampler.num_obs_slots, SAMPLER_OBS_TUBE_DIM), dtype=np.float32)
    n_val = max(0, min(int(num_valid_obstacles), sampler.num_obs_slots))
    if n_val > 0:
        tubes[:, :n_val, :6] = rng.standard_normal((bsz, n_val, 6)).astype(np.float32) * 0.5
        tubes[:, :n_val, 4] = np.abs(tubes[:, :n_val, 4]) + 0.25
        tubes[:, :n_val, 6] = 1.0

    for _ in range(n_warm):
        sampler.forward_raw(obs, path, tubes)
    raw_ms = np.empty(n_iter, dtype=np.float64)
    for i in range(n_iter):
        t0 = time.perf_counter()
        sampler.forward_raw(obs, path, tubes)
        raw_ms[i] = (time.perf_counter() - t0) * 1.0e3

    for _ in range(n_warm):
        sampler.predict(obs, path, tubes, quantize_duration=quantize_duration)
    pred_ms = np.empty(n_iter, dtype=np.float64)
    for i in range(n_iter):
        t0 = time.perf_counter()
        sampler.predict(obs, path, tubes, quantize_duration=quantize_duration)
        pred_ms[i] = (time.perf_counter() - t0) * 1.0e3

    res: dict[str, float] = {
        "batch_size": float(bsz),
        "warmup": float(n_warm),
        "iters": float(n_iter),
        "raw_median_ms": float(np.median(raw_ms)),
        "raw_mean_ms": float(np.mean(raw_ms)),
        "raw_p95_ms": float(np.percentile(raw_ms, 95.0)),
        "raw_p99_ms": float(np.percentile(raw_ms, 99.0)),
        "predict_median_ms": float(np.median(pred_ms)),
        "predict_mean_ms": float(np.mean(pred_ms)),
        "predict_p95_ms": float(np.percentile(pred_ms, 95.0)),
        "predict_p99_ms": float(np.percentile(pred_ms, 99.0)),
    }

    if landability_head is not None:
        m_modes = sampler.num_modes
        q_legs = np.zeros(12, dtype=np.float32)
        dq_legs = np.zeros(12, dtype=np.float32)
        core = extract_landability_obs_core_np(obs[0])
        xi = obs[0, 34:40] if sampler.use_contact_xi else np.zeros(6, dtype=np.float32)
        land_x = np.empty((m_modes, 71), dtype=np.float32)
        land_x[:, :29] = core
        land_x[:, 29:41] = q_legs
        land_x[:, 41:53] = dq_legs
        land_x[:, 53:59] = xi
        land_x[:, 70] = 1.0 if sampler.horizon_steps >= 2 else 0.0

        for _ in range(n_warm):
            dec = sampler.predict(obs[:1], path[:1], tubes[:1], quantize_duration=quantize_duration)
            land_x[:, 59:65] = dec.steps_se2[0, :, 0, :]
            if sampler.horizon_steps >= 2:
                land_x[:, 65:69] = dec.steps_se2[0, :, 1, :4]
                land_x[:, 69] = dec.steps_se2[0, :, 1, 5]
            else:
                land_x[:, 65:69] = 0.0
                land_x[:, 69] = 1.0
            landability_head.predict(land_x)

        land_ms = np.empty(n_iter, dtype=np.float64)
        for i in range(n_iter):
            t0 = time.perf_counter()
            landability_head.predict(land_x)
            land_ms[i] = (time.perf_counter() - t0) * 1.0e3

        comb_ms = np.empty(n_iter, dtype=np.float64)
        for i in range(n_iter):
            t0 = time.perf_counter()
            dec = sampler.predict(obs[:1], path[:1], tubes[:1], quantize_duration=quantize_duration)
            land_x[:, 59:65] = dec.steps_se2[0, :, 0, :]
            if sampler.horizon_steps >= 2:
                land_x[:, 65:69] = dec.steps_se2[0, :, 1, :4]
                land_x[:, 69] = dec.steps_se2[0, :, 1, 5]
            else:
                land_x[:, 65:69] = 0.0
                land_x[:, 69] = 1.0
            landability_head.predict(land_x)
            comb_ms[i] = (time.perf_counter() - t0) * 1.0e3

        res.update(
            {
                "landability_b3_median_ms": float(np.median(land_ms)),
                "landability_b3_p99_ms": float(np.percentile(land_ms, 99.0)),
                "combined_median_ms": float(np.median(comb_ms)),
                "combined_mean_ms": float(np.mean(comb_ms)),
                "combined_p95_ms": float(np.percentile(comb_ms, 95.0)),
                "combined_p99_ms": float(np.percentile(comb_ms, 99.0)),
            }
        )
    return res


__all__ = [
    "SAMPLER_ACTIVE_U1_SLICE",
    "SAMPLER_ANG_VEL_SLICE",
    "SAMPLER_CONTACT_XI_DIM",
    "SAMPLER_CONT_HALF",
    "SAMPLER_CONT_LOWER",
    "SAMPLER_CONT_MID",
    "SAMPLER_CONT_PARAMS_SLICE",
    "SAMPLER_CONT_PARAM_DIM",
    "SAMPLER_CONT_UPPER",
    "SAMPLER_DECODED_STEP_SE2_DIM",
    "SAMPLER_DEFAULT_LOG_STD_MAX",
    "SAMPLER_DEFAULT_LOG_STD_MIN",
    "SAMPLER_DEFAULT_NUM_OBS_SLOTS",
    "SAMPLER_DEFAULT_NUM_WAYPOINTS",
    "SAMPLER_EMODE_SLICE",
    "SAMPLER_FIRST_SWING_LOGIT_SLICE",
    "SAMPLER_HORIZON_STEPS",
    "SAMPLER_NUM_MODES",
    "SAMPLER_OBS_STATE_DIM",
    "SAMPLER_OBS_STATE_WITH_XI_DIM",
    "SAMPLER_OBS_TUBE_DIM",
    "SAMPLER_OBS_TUBE_FEAT_DIM",
    "SAMPLER_OBS_TUBE_VALID_IDX",
    "SAMPLER_PEL_POSE_SLICE",
    "SAMPLER_PI_LOGITS_SLICE",
    "SAMPLER_PROJ_GRAV_SLICE",
    "SAMPLER_RAW_OUTPUT_DIM",
    "SAMPLER_SCHEMA_VERSION",
    "SAMPLER_STEP_DT",
    "SAMPLER_STOP_LOGITS_SLICE",
    "SAMPLER_SUPPORTED_ACTIVATIONS",
    "SAMPLER_SW_POSE_SLICE",
    "SAMPLER_SW_VEL_SLICE",
    "SAMPLER_TIMING_SLICE",
    "SAMPLER_T_TICK_MAX",
    "SAMPLER_T_TICK_MIN",
    "SAMPLER_V_COM_SLICE",
    "SAMPLER_WAYPOINT_DIM",
    "SAMPLER_XI_CONTACT_SLICE",
    "SAMPLER_XI_DCM_SLICE",
    "DecodedSamplerOutput",
    "NumpyFootstepSampler",
    "benchmark_footstep_sampler_np",
    "compute_sampler_raw_output_dim",
    "compute_swing_sign_schedule_np",
    "decode_sampler_output_np",
    "encode_sampler_mode_to_g_step_np",
    "extract_landability_obs_core_np",
    "infer_mode_from_emode_np",
    "infer_phi_from_timing_np",
    "pack_sampler_obs_state_np",
    "physical_to_pretanh_np",
    "pretanh_to_physical_np",
    "project_steps_kinematics_np",
    "quantize_step_duration_np",
    "split_raw_sampler_output_np",
]
