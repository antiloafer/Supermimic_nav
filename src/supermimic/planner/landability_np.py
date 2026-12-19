"""Pure-NumPy ``LandabilityHead`` inference and G1 kinematic step-grid masking (Decisions C1–C4).

Zero ``torch``, ``mjlab``, or ``mujoco`` dependencies for PC2 Orin NX onboard deployment,
offline CPU planner candidate ranking, and 2D ``query_grid`` landability heatmap export.

Locked 71-D onboard-observable input layout (spec §5.2.5, mirrors ``step_outcome_buffer.py``):
  * ``[0:29]``  ``obs_state_core`` in live gravity-leveled stance-foot heading frame ``F_stance``:
    ``[e_mode(3), timing(3)=[sin(pi*phi), cos(pi*phi), t_rem], sw_pose(5)=[x,y,z,cos,sin],``
    `` sw_vel(3), pel_pose(5)=[x,y,z,cos,sin], v_com_xy(2), xi_dcm_xy(2), proj_grav(3), ang_vel_b(3)]``
  * ``[29:41]`` ``q_legs`` (12-DoF raw leg joint angles, rad)
  * ``[41:53]`` ``dq_legs`` (12-DoF raw leg joint velocities, rad/s)
  * ``[53:59]`` ``xi_contact`` (6-D normalized ``xi[0:6]`` or ``Policy.aux_contact_head`` estimate)
  * ``[59:71]`` ``query``: ``[u1(4)=[dx1,dy1,cos dpsi1,sin dpsi1] in F_stance, T_1(1), stop_1(1),``
    `` u2(4)=[dx2,dy2,cos dpsi2,sin dpsi2] in F_{u1}, stop_2(1), has_u2_mask(1)]``

Locked 8-D output layout:
  * ``[0]``   ``P(feasible) = sigmoid(feasible_logit / temperature)``
  * ``[1:7]`` non-negative margins via ``softplus(raw, beta=softplus_beta)``:
    ``[e_land_xy, e_land_yaw, peak_tilt, max_slip, torque_ratio, e_dcm]``
  * ``[7]``   ``p_fall = sigmoid(p_fall_logit)``
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from supermimic.planner.types import (
    G1_ELLIPSOID_LIMIT,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
)

# ---------------------------------------------------------------------------
# Locked Canonical Constants (shared with world_model/landability.py)
# ---------------------------------------------------------------------------

LANDABILITY_SCHEMA_VERSION: int = 1
LANDABILITY_LABEL_SOURCE_REAL_SIM: str = "real_sim"

LANDABILITY_OBS_CORE_DIM: int = 29
LANDABILITY_LEG_JOINT_DIM: int = 12
LANDABILITY_CONTACT_XI_DIM: int = 6
LANDABILITY_QUERY_DIM: int = 12
LANDABILITY_BASE_STATE_DIM: int = (
    LANDABILITY_OBS_CORE_DIM
    + LANDABILITY_LEG_JOINT_DIM
    + LANDABILITY_LEG_JOINT_DIM
    + LANDABILITY_CONTACT_XI_DIM
)  # 59
LANDABILITY_INPUT_DIM: int = LANDABILITY_BASE_STATE_DIM + LANDABILITY_QUERY_DIM  # 71
LANDABILITY_MARGIN_DIM: int = 7
LANDABILITY_CONT_MARGIN_DIM: int = 6
LANDABILITY_OUTPUT_DIM: int = 1 + LANDABILITY_MARGIN_DIM  # 8

LANDABILITY_MARGIN_NAMES: tuple[str, ...] = (
    "e_land_xy",
    "e_land_yaw",
    "peak_tilt",
    "max_slip",
    "torque_ratio",
    "e_dcm",
    "p_fall",
)
LANDABILITY_CONT_MARGIN_NAMES: tuple[str, ...] = LANDABILITY_MARGIN_NAMES[:6]
LANDABILITY_SUPPORTED_ACTIVATIONS: tuple[str, ...] = ("silu", "gelu", "tanh", "relu")

LANDABILITY_OBS_CORE_SLICE: slice = slice(0, 29)
LANDABILITY_Q_LEGS_SLICE: slice = slice(29, 41)
LANDABILITY_DQ_LEGS_SLICE: slice = slice(41, 53)
LANDABILITY_XI_CONTACT_SLICE: slice = slice(53, 59)
LANDABILITY_QUERY_SLICE: slice = slice(59, 71)
LANDABILITY_U1_SLICE: slice = slice(59, 63)
LANDABILITY_T1_IDX: int = 63
LANDABILITY_STOP1_IDX: int = 64
LANDABILITY_U2_SLICE: slice = slice(65, 69)
LANDABILITY_STOP2_IDX: int = 69
LANDABILITY_HAS_U2_IDX: int = 70

_SOFTPLUS_THRESHOLD: float = 20.0
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_ERF_FN = np.vectorize(math.erf, otypes=[np.float64])


# ---------------------------------------------------------------------------
# Overflow-Safe Elementwise Math Helpers (float32, zero torch)
# ---------------------------------------------------------------------------


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Overflow-safe float32 logistic sigmoid without RuntimeWarnings."""
    x32 = x if isinstance(x, np.ndarray) and x.dtype == np.float32 else np.asarray(x, dtype=np.float32)
    if x32.ndim == 0:
        zc = max(-88.0, min(88.0, float(x32)))
        return np.asarray(1.0 / (1.0 + math.exp(-zc)), dtype=np.float32)
    t = np.maximum(x32, np.float32(-88.0))
    np.minimum(t, np.float32(88.0), out=t)
    np.negative(t, out=t)
    np.exp(t, out=t)
    t += np.float32(1.0)
    np.reciprocal(t, out=t)
    return t


def _softplus_np(
    x: np.ndarray,
    beta: float = 1.0,
    threshold: float = _SOFTPLUS_THRESHOLD,
) -> np.ndarray:
    """Overflow-safe softplus matching ``torch.nn.functional.softplus(x, beta, threshold=20.0)``."""
    x32 = np.asarray(x, dtype=np.float32)
    t32 = np.float32(threshold)
    if beta == 1.0:
        safe = np.minimum(x32, t32)
        return np.where(x32 > t32, x32, np.log1p(np.exp(safe))).astype(np.float32, copy=False)
    b32 = np.float32(beta)
    bx = b32 * x32
    safe = np.minimum(bx, t32)
    sp = np.log1p(np.exp(safe)) / b32
    return np.where(bx > t32, x32, sp).astype(np.float32, copy=False)


def _activate_np(x: np.ndarray, activation: str) -> np.ndarray:
    """Apply supported MLP hidden activation in float32 matching PyTorch exact formulas."""
    if activation == "silu":
        return (x * _sigmoid_np(x)).astype(np.float32, copy=False)
    if activation == "relu":
        return np.maximum(x, np.float32(0.0)).astype(np.float32, copy=False)
    if activation == "tanh":
        return np.tanh(x).astype(np.float32, copy=False)
    if activation == "gelu":
        x64 = np.asarray(x, dtype=np.float64)
        return (0.5 * x64 * (1.0 + _ERF_FN(x64 * _INV_SQRT2))).astype(np.float32)
    raise ValueError(
        f"Unsupported activation {activation!r}; expected one of {LANDABILITY_SUPPORTED_ACTIVATIONS}."
    )


# ---------------------------------------------------------------------------
# Input Canonicalization & Kinematic Grid Masking
# ---------------------------------------------------------------------------


def canonicalize_landability_input_np(x: np.ndarray) -> np.ndarray:
    """Canonicalize ``(..., 71)`` input so ``has_u2_mask == 0`` strictly ignores ``u2`` and ``stop_2``.

    Matches :class:`StepOutcomeBuffer` and :meth:`LandabilityHead.canonicalize_input`:
      * ``has_u2 = clip(x[..., 70:71], 0.0, 1.0)``
      * ``u2 = where(has_u2 > 0, x[..., 65:69], 0.0) * has_u2``
      * ``stop_2 = where(has_u2 > 0, x[..., 69:70], 1.0) * has_u2 + (1.0 - has_u2)``
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] != LANDABILITY_INPUT_DIM:
        raise ValueError(
            f"Expected input trailing dim {LANDABILITY_INPUT_DIM}, got shape {arr.shape}."
        )
    out = np.array(arr, dtype=np.float32, copy=True)
    has_u2 = np.clip(out[..., LANDABILITY_HAS_U2_IDX : LANDABILITY_HAS_U2_IDX + 1], np.float32(0.0), np.float32(1.0))
    has_mask = has_u2 > np.float32(0.0)
    safe_u2 = np.where(has_mask, out[..., LANDABILITY_U2_SLICE], np.float32(0.0))
    safe_s2 = np.where(
        has_mask,
        out[..., LANDABILITY_STOP2_IDX : LANDABILITY_STOP2_IDX + 1],
        np.float32(1.0),
    )
    out[..., LANDABILITY_U2_SLICE] = safe_u2 * has_u2
    out[..., LANDABILITY_STOP2_IDX : LANDABILITY_STOP2_IDX + 1] = safe_s2 * has_u2 + (
        np.float32(1.0) - has_u2
    )
    out[..., LANDABILITY_HAS_U2_IDX : LANDABILITY_HAS_U2_IDX + 1] = has_u2
    return out


def pack_base_state_np(
    obs_state_core: np.ndarray,
    q_legs: np.ndarray,
    dq_legs: np.ndarray,
    xi_hat: np.ndarray | None = None,
) -> np.ndarray:
    """Pack ``(obs_state_core(29), q_legs(12), dq_legs(12), xi_hat(6))`` into ``(..., 59)`` float32."""
    core = np.asarray(obs_state_core, dtype=np.float32)
    ql = np.asarray(q_legs, dtype=np.float32)
    dql = np.asarray(dq_legs, dtype=np.float32)
    if core.shape[-1] != LANDABILITY_OBS_CORE_DIM:
        raise ValueError(
            f"Expected obs_state_core trailing dim {LANDABILITY_OBS_CORE_DIM}, got {core.shape}."
        )
    if ql.shape[-1] != LANDABILITY_LEG_JOINT_DIM:
        raise ValueError(
            f"Expected q_legs trailing dim {LANDABILITY_LEG_JOINT_DIM}, got {ql.shape}."
        )
    if dql.shape[-1] != LANDABILITY_LEG_JOINT_DIM:
        raise ValueError(
            f"Expected dq_legs trailing dim {LANDABILITY_LEG_JOINT_DIM}, got {dql.shape}."
        )
    if xi_hat is None:
        lead = np.broadcast_shapes(core.shape[:-1], ql.shape[:-1], dql.shape[:-1])
        xi = np.zeros((*lead, LANDABILITY_CONTACT_XI_DIM), dtype=np.float32)
    else:
        xi = np.asarray(xi_hat, dtype=np.float32)
        if xi.shape[-1] != LANDABILITY_CONTACT_XI_DIM:
            raise ValueError(
                f"Expected xi_hat trailing dim {LANDABILITY_CONTACT_XI_DIM}, got {xi.shape}."
            )
        lead = np.broadcast_shapes(core.shape[:-1], ql.shape[:-1], dql.shape[:-1], xi.shape[:-1])
    return np.concatenate(
        [
            np.broadcast_to(core, (*lead, LANDABILITY_OBS_CORE_DIM)),
            np.broadcast_to(ql, (*lead, LANDABILITY_LEG_JOINT_DIM)),
            np.broadcast_to(dql, (*lead, LANDABILITY_LEG_JOINT_DIM)),
            np.broadcast_to(xi, (*lead, LANDABILITY_CONTACT_XI_DIM)),
        ],
        axis=-1,
    ).astype(np.float32, copy=False)


def build_step_query_np(
    dx_1: float | np.ndarray,
    dy_1: float | np.ndarray,
    dpsi_1: float | np.ndarray = 0.0,
    T_1: float | np.ndarray = 0.42,
    *,
    stop_1: float | bool | np.ndarray = 0.0,
    u2: np.ndarray | Sequence[float] | None = None,
    stop_2: float | bool | np.ndarray = 1.0,
    has_u2: float | bool | np.ndarray = False,
) -> np.ndarray:
    """Build canonical ``(..., 12)`` float32 query ``[u1(4), T_1, stop_1, u2(4), stop_2, has_u2]``."""
    dx_a = np.asarray(dx_1, dtype=np.float32)
    dy_a = np.asarray(dy_1, dtype=np.float32)
    dpsi_a = np.asarray(dpsi_1, dtype=np.float32)
    t1_a = np.asarray(T_1, dtype=np.float32)
    s1_a = np.asarray(stop_1, dtype=np.float32)
    s2_a = np.asarray(stop_2, dtype=np.float32)
    hu2_a = np.clip(np.asarray(has_u2, dtype=np.float32), np.float32(0.0), np.float32(1.0))

    if u2 is None:
        if np.any(hu2_a > np.float32(0.0)):
            raise ValueError("u2 must be provided when has_u2 > 0.")
        lead = np.broadcast_shapes(
            dx_a.shape, dy_a.shape, dpsi_a.shape, t1_a.shape, s1_a.shape, s2_a.shape, hu2_a.shape
        )
        u2_a = np.zeros((*lead, 4), dtype=np.float32)
    else:
        u2_raw = np.asarray(u2, dtype=np.float32)
        if u2_raw.ndim < 1 or u2_raw.shape[-1] != 4:
            raise ValueError(f"Expected u2 trailing dim 4, got shape {u2_raw.shape}.")
        lead = np.broadcast_shapes(
            dx_a.shape,
            dy_a.shape,
            dpsi_a.shape,
            t1_a.shape,
            s1_a.shape,
            s2_a.shape,
            hu2_a.shape,
            u2_raw.shape[:-1],
        )
        u2_a = np.broadcast_to(u2_raw, (*lead, 4))

    hu2_b = np.broadcast_to(hu2_a, lead)[..., None]
    has_mask = hu2_b > np.float32(0.0)
    u2_eff = np.where(has_mask, u2_a, np.float32(0.0)) * hu2_b
    s2_b = np.broadcast_to(s2_a, lead)[..., None]
    s2_eff = np.where(has_mask, s2_b, np.float32(1.0)) * hu2_b + (np.float32(1.0) - hu2_b)

    return np.concatenate(
        [
            np.broadcast_to(dx_a, lead)[..., None],
            np.broadcast_to(dy_a, lead)[..., None],
            np.cos(np.broadcast_to(dpsi_a, lead))[..., None],
            np.sin(np.broadcast_to(dpsi_a, lead))[..., None],
            np.broadcast_to(t1_a, lead)[..., None],
            np.broadcast_to(s1_a, lead)[..., None],
            u2_eff,
            s2_eff,
            hu2_b,
        ],
        axis=-1,
    ).astype(np.float32, copy=False)


def rotate_xy_np(x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    return c * x + s * y, c * y - s * x


def anchor_landability_core_np(core, left, duration):
    """Convert the DS observation to the selected swing frame for the frozen head."""
    out = core.copy()
    out[:6] = (left, not left, 0.0, 0.0, 1.0, duration)
    if left:
        x, y, z, c, sn = core[6:11]
        angle = math.atan2(sn, c)
        out[6:11] = (*rotate_xy_np(-x, -y, angle), -z, c, -sn)
        out[11:14] = 0
        out[14:17] = (*rotate_xy_np(core[14] - x, core[15] - y, angle), core[16] - z)
        out[17:19] = rotate_xy_np(*core[17:19], angle)
        out[19:21] = rotate_xy_np(*core[19:21], angle)
        out[21:23] = rotate_xy_np(core[21] - x, core[22] - y, angle)
    return out


def contact_or_zeros_np(value):
    if value is None or np.size(value) != 6 or not np.isfinite(value).all():
        return np.zeros(6, np.float32)
    return np.asarray(value, np.float32).reshape(6)


def infer_swing_sign_y_from_emode_np(e_mode: np.ndarray) -> float:
    """Infer ``swing_sign_y`` (``+1.0`` L-swing, ``-1.0`` R-swing) from ``e_mode[0:3]``.

    Raises ``ValueError`` for ``DS-stop`` or ambiguous non-one-hot mode vectors.
    """
    em = np.asarray(e_mode, dtype=np.float64)
    if em.shape != (3,) or not np.all(np.isfinite(em)):
        raise ValueError(f"Expected finite e_mode of shape (3,), got shape={em.shape}, val={em!r}.")
    is_l = bool(em[MODE_LEFT_SWING] > 0.5)
    is_r = bool(em[MODE_RIGHT_SWING] > 0.5)
    is_ds = bool(em[MODE_DS_STOP] > 0.5)
    if is_l and not is_r and not is_ds:
        return 1.0
    if is_r and not is_l and not is_ds:
        return -1.0
    raise ValueError(
        f"Cannot infer swing_sign_y from ambiguous or DS-stop e_mode={em.tolist()}; "
        "pass swing_sign_y=+1.0 (left swing) or -1.0 (right swing) explicitly."
    )


def _validate_swing_sign_y_scalar(swing_sign_y: float) -> float:
    s = float(swing_sign_y)
    if s not in (-1.0, 1.0):
        raise ValueError(
            f"swing_sign_y must be +1.0 (left swing) or -1.0 (right swing), got {swing_sign_y!r}."
        )
    return s


def check_step_kinematics_batch_np(
    dx: float | np.ndarray,
    dy: float | np.ndarray,
    dpsi: float | np.ndarray,
    swing_sign_y: float | np.ndarray,
    *,
    min_anti_crossover_y: float = G1_MIN_LATERAL_Y,
    max_dx_fwd: float = G1_MAX_DX_FWD,
    max_dx_bwd: float = G1_MAX_DX_BWD,
    max_dy_outward: float = G1_MAX_LATERAL_Y,
    max_dpsi_inward: float = G1_MAX_DPSI_INWARD,
    max_dpsi_outward: float = G1_MAX_DPSI_OUTWARD,
    max_dpsi: float | None = None,
) -> np.ndarray:
    """Vectorized exact mirror of ``spatiotemporal_astar.check_step_kinematics`` in ``F_stance``.

    Enforces:
      1. Stance-frame box: ``dx in [-0.22, +0.38]``, ``sign_y * dy in [0.15, 0.36]``.
      2. Asymmetric yaw: ``sign_y * wrap_to_pi(dpsi) in [-0.22, +0.45]``.
      3. Reverse landing-frame ``F_land`` anti-crossover: ``>= 0.15 m`` (``1e-6`` tolerance).
      4. Coupled reachability ellipsoid around neutral stance ``(0, sign_y * 0.24, 0)``:
         ``(dx / dx_lim)^2 + ((|dy| - 0.24) / 0.16)^2 + (dpsi / 0.52)^2 <= 1.35``.
    """
    dx_a, dy_a, dpsi_raw, sign_a = np.broadcast_arrays(
        np.asarray(dx, dtype=np.float64),
        np.asarray(dy, dtype=np.float64),
        np.asarray(dpsi, dtype=np.float64),
        np.asarray(swing_sign_y, dtype=np.float64),
    )
    if not np.all((sign_a == 1.0) | (sign_a == -1.0)):
        raise ValueError("swing_sign_y entries must all be +1.0 (left swing) or -1.0 (right swing).")

    dpsi_w = np.arctan2(np.sin(dpsi_raw), np.cos(dpsi_raw))
    inward_lim = max_dpsi_inward if max_dpsi is None else min(max_dpsi_inward, max_dpsi)
    outward_lim = max_dpsi_outward if max_dpsi is None else min(max_dpsi_outward, max_dpsi)

    ok_dx = (dx_a >= -max_dx_bwd - 1e-6) & (dx_a <= max_dx_fwd + 1e-6)
    signed_dpsi = sign_a * dpsi_w
    ok_dpsi = (signed_dpsi >= -inward_lim - 1e-6) & (signed_dpsi <= outward_lim + 1e-6)
    dy_out = sign_a * dy_a
    ok_dy_fwd = (dy_out >= min_anti_crossover_y - 1e-6) & (dy_out <= max_dy_outward + 1e-6)

    # Reverse F_land relative y of stance foot: dy_stance_in_land = -sin(dpsi)*(-dx) + cos(dpsi)*(-dy)
    c_l = np.cos(dpsi_w)
    s_l = np.sin(dpsi_w)
    dy_stance_in_land = s_l * dx_a - c_l * dy_a
    rev_min = float(min_anti_crossover_y)
    ok_dy_rev = np.where(
        sign_a > 0.0,
        dy_stance_in_land <= -rev_min + 1e-6,
        dy_stance_in_land >= rev_min - 1e-6,
    )

    dx_lim = np.where(dx_a >= 0.0, max_dx_fwd, max_dx_bwd)
    ell = (
        (dx_a / dx_lim) ** 2
        + ((np.abs(dy_a) - G1_NOMINAL_STANCE_WIDTH) / 0.16) ** 2
        + (dpsi_w / 0.52) ** 2
    )
    ok_ell = ell <= G1_ELLIPSOID_LIMIT
    return np.asarray(ok_dx & ok_dpsi & ok_dy_fwd & ok_dy_rev & ok_ell, dtype=bool)


def compute_step_grid_valid_mask_np(
    dx_grid: Sequence[float] | np.ndarray,
    dy_grid: Sequence[float] | np.ndarray,
    *,
    swing_sign_y: float,
    dpsi: float = 0.0,
    min_anti_crossover_y: float = G1_MIN_LATERAL_Y,
    max_dx_fwd: float = G1_MAX_DX_FWD,
    max_dx_bwd: float = G1_MAX_DX_BWD,
    max_dy_outward: float = G1_MAX_LATERAL_Y,
    max_dpsi_inward: float = G1_MAX_DPSI_INWARD,
    max_dpsi_outward: float = G1_MAX_DPSI_OUTWARD,
    max_dpsi: float | None = None,
) -> np.ndarray:
    """Compute ``(len(dx_grid), len(dy_grid))`` ``bool`` mask (``indexing='ij'``) of valid steps.

    Reuses canonical ``planner.types`` bounds and mirrors ``check_step_kinematics`` including
    bidirectional ``0.15 m`` anti-crossover (``F_stance`` + reverse ``F_land``), asymmetric
    ``dpsi``, and the ``1.35`` reachability ellipsoid.
    """
    dx_g = np.asarray(dx_grid, dtype=np.float64)
    dy_g = np.asarray(dy_grid, dtype=np.float64)
    if dx_g.ndim != 1 or dy_g.ndim != 1:
        raise ValueError(
            f"Expected 1-D dx_grid and dy_grid, got shapes {dx_g.shape} and {dy_g.shape}."
        )
    sign = _validate_swing_sign_y_scalar(swing_sign_y)
    dx_mesh, dy_mesh = np.meshgrid(dx_g, dy_g, indexing="ij")
    return check_step_kinematics_batch_np(
        dx_mesh,
        dy_mesh,
        float(dpsi),
        sign,
        min_anti_crossover_y=min_anti_crossover_y,
        max_dx_fwd=max_dx_fwd,
        max_dx_bwd=max_dx_bwd,
        max_dy_outward=max_dy_outward,
        max_dpsi_inward=max_dpsi_inward,
        max_dpsi_outward=max_dpsi_outward,
        max_dpsi=max_dpsi,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy LandabilityHead
# ---------------------------------------------------------------------------


def _validate_provenance_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    meta = dict(metadata)
    schema_ver = int(meta.get("schema_version", LANDABILITY_SCHEMA_VERSION))
    if schema_ver != LANDABILITY_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported LandabilityHead schema_version={schema_ver}; "
            f"expected {LANDABILITY_SCHEMA_VERSION}."
        )
    label_src = str(meta.get("label_source", LANDABILITY_LABEL_SOURCE_REAL_SIM))
    if label_src != LANDABILITY_LABEL_SOURCE_REAL_SIM:
        raise ValueError(
            f"NumpyLandabilityHead forbids non-{LANDABILITY_LABEL_SOURCE_REAL_SIM!r} labels "
            f"(Decision C3 prohibits WM counterfactual labels), got {label_src!r}."
        )
    meta["schema_version"] = LANDABILITY_SCHEMA_VERSION
    meta["label_source"] = LANDABILITY_LABEL_SOURCE_REAL_SIM
    return meta


class NumpyLandabilityHead:
    """Zero-``torch`` pure-NumPy replica of :class:`supermimic.world_model.landability.LandabilityHead`."""

    def __init__(
        self,
        weights: Sequence[np.ndarray],
        biases: Sequence[np.ndarray],
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        *,
        temperature: float = 1.0,
        activation: str = "silu",
        softplus_beta: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if len(weights) == 0 or len(weights) != len(biases):
            raise ValueError(
                f"Expected non-empty matching weights/biases lists, got {len(weights)} and {len(biases)}."
            )
        w_list: list[np.ndarray] = []
        b_list: list[np.ndarray] = []
        expected_in = LANDABILITY_INPUT_DIM
        for idx, (w_raw, b_raw) in enumerate(zip(weights, biases, strict=True)):
            w = np.ascontiguousarray(w_raw, dtype=np.float32)
            b = np.ascontiguousarray(b_raw, dtype=np.float32)
            if w.ndim != 2 or b.ndim != 1 or w.shape[0] != b.shape[0]:
                raise ValueError(
                    f"Layer {idx} shape mismatch: weight {w.shape}, bias {b.shape}."
                )
            if w.shape[1] != expected_in:
                raise ValueError(
                    f"Layer {idx} expected in_features={expected_in}, got {w.shape[1]}."
                )
            w_list.append(w)
            b_list.append(b)
            expected_in = int(w.shape[0])
        if expected_in != LANDABILITY_OUTPUT_DIM:
            raise ValueError(
                f"Final layer expected out_features={LANDABILITY_OUTPUT_DIM}, got {expected_in}."
            )

        mean = np.ascontiguousarray(obs_mean, dtype=np.float32)
        std = np.ascontiguousarray(obs_std, dtype=np.float32)
        if mean.shape != (LANDABILITY_INPUT_DIM,) or std.shape != (LANDABILITY_INPUT_DIM,):
            raise ValueError(
                f"Expected obs_mean and obs_std shape ({LANDABILITY_INPUT_DIM},), "
                f"got {mean.shape} and {std.shape}."
            )
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std))):
            raise ValueError("obs_mean and obs_std must be strictly finite.")
        if np.any(std < 0.0):
            raise ValueError("obs_std must be non-negative.")

        temp = float(temperature)
        if not math.isfinite(temp) or temp <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature!r}.")

        act = str(activation).lower()
        if act not in LANDABILITY_SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation {activation!r}; "
                f"expected one of {LANDABILITY_SUPPORTED_ACTIVATIONS}."
            )

        beta = float(softplus_beta)
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError(f"softplus_beta must be finite and > 0, got {softplus_beta!r}.")

        self.weights: list[np.ndarray] = w_list
        self.biases: list[np.ndarray] = b_list
        self._weights_t: list[np.ndarray] = [
            np.ascontiguousarray(w.T, dtype=np.float32) for w in w_list
        ]
        self.obs_mean: np.ndarray = mean
        self.obs_std: np.ndarray = np.maximum(std, np.float32(1.0e-6))
        self.temperature: float = temp
        self.activation: str = act
        self.softplus_beta: float = beta

        meta = _validate_provenance_metadata(metadata or {})
        meta.setdefault("hidden_dims", [int(w.shape[0]) for w in w_list[:-1]])
        meta.setdefault("activation", act)
        meta.setdefault("softplus_beta", beta)
        meta.setdefault("temperature", temp)
        meta.setdefault("input_dim", LANDABILITY_INPUT_DIM)
        meta.setdefault("output_dim", LANDABILITY_OUTPUT_DIM)
        meta.setdefault("margin_names", list(LANDABILITY_MARGIN_NAMES))
        meta.setdefault("policy_ckpt_sha", "")
        self.metadata: dict[str, Any] = meta

    @property
    def schema_version(self) -> int:
        return int(self.metadata["schema_version"])

    @property
    def label_source(self) -> str:
        return str(self.metadata["label_source"])

    @property
    def policy_ckpt_sha(self) -> str:
        return str(self.metadata.get("policy_ckpt_sha", ""))

    @property
    def hidden_dims(self) -> tuple[int, ...]:
        return tuple(int(w.shape[0]) for w in self.weights[:-1])

    @property
    def thresholds(self) -> dict[str, float] | None:
        raw = self.metadata.get("thresholds")
        return None if raw is None else {str(k): float(v) for k, v in raw.items()}

    def forward_raw(self, x: np.ndarray) -> np.ndarray:
        """Compute uncalibrated raw logits/pre-softplus outputs of shape ``(..., 8)`` (float32)."""
        x_can = canonicalize_landability_input_np(x)
        h = (x_can - self.obs_mean) / self.obs_std
        n_layers = len(self._weights_t)
        last = n_layers - 1
        act = self.activation
        for i in range(n_layers):
            h = h @ self._weights_t[i] + self.biases[i]
            if i < last:
                h = _activate_np(h, act)
        return np.asarray(h, dtype=np.float32)

    def _postprocess_raw(self, raw: np.ndarray) -> np.ndarray:
        out = np.empty_like(raw, dtype=np.float32)
        out[..., 0] = _sigmoid_np(raw[..., 0] / np.float32(self.temperature))
        out[..., 1:7] = _softplus_np(raw[..., 1:7], beta=self.softplus_beta)
        out[..., 7] = _sigmoid_np(raw[..., 7])
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict calibrated ``[p_feasible, margins_6, p_fall]`` with shape ``(..., 8)``."""
        return self._postprocess_raw(self.forward_raw(x))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.predict(x)

    def predict_dict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Predict structured dictionary of logits, probabilities, and named margins."""
        raw = self.forward_raw(x)
        pred = self._postprocess_raw(raw)
        res: dict[str, np.ndarray] = {
            "feasible_logit": raw[..., 0],
            "feasible_prob": pred[..., 0],
            "raw_margins_6": raw[..., 1:7],
            "margins_6": pred[..., 1:7],
            "p_fall_logit": raw[..., 7],
            "p_fall": pred[..., 7],
            "margins": pred[..., 1:8],
            "predictions": pred,
            "raw_output": raw,
        }
        for i, name in enumerate(LANDABILITY_CONT_MARGIN_NAMES):
            res[name] = pred[..., 1 + i]
        return res

    def query_grid(
        self,
        base_state: np.ndarray,
        dx_grid: Sequence[float] | np.ndarray,
        dy_grid: Sequence[float] | np.ndarray,
        *,
        dpsi: float = 0.0,
        T_1: float = 0.42,
        stop_1: float = 0.0,
        u2: np.ndarray | Sequence[float] | None = None,
        stop_2: float = 1.0,
        has_u2: bool = False,
        swing_sign_y: float | None = None,
        apply_kinematic_mask: bool = True,
    ) -> dict[str, np.ndarray]:
        """Sweep a 2D ``(dx_grid, dy_grid)`` landing grid in one batched forward pass (``ij``)."""
        bs = np.asarray(base_state, dtype=np.float32)
        if bs.ndim != 1 or bs.shape[0] not in (LANDABILITY_BASE_STATE_DIM, LANDABILITY_INPUT_DIM):
            raise ValueError(
                f"Expected 1-D base_state of length {LANDABILITY_BASE_STATE_DIM} or "
                f"{LANDABILITY_INPUT_DIM}, got shape {bs.shape}."
            )
        base59 = bs[:LANDABILITY_BASE_STATE_DIM]

        dx_g = np.asarray(dx_grid, dtype=np.float32)
        dy_g = np.asarray(dy_grid, dtype=np.float32)
        if dx_g.ndim != 1 or dy_g.ndim != 1 or dx_g.size == 0 or dy_g.size == 0:
            raise ValueError(
                f"Expected non-empty 1-D dx_grid and dy_grid, got shapes {dx_g.shape} and {dy_g.shape}."
            )
        nx, ny = int(dx_g.shape[0]), int(dy_g.shape[0])
        dx_mesh, dy_mesh = np.meshgrid(dx_g, dy_g, indexing="ij")

        if apply_kinematic_mask:
            sign = (
                infer_swing_sign_y_from_emode_np(base59[:3])
                if swing_sign_y is None
                else _validate_swing_sign_y_scalar(swing_sign_y)
            )
            valid_mask = compute_step_grid_valid_mask_np(
                dx_g.astype(np.float64),
                dy_g.astype(np.float64),
                swing_sign_y=sign,
                dpsi=float(dpsi),
            )
        else:
            if swing_sign_y is not None:
                _validate_swing_sign_y_scalar(swing_sign_y)
            valid_mask = np.ones((nx, ny), dtype=bool)

        has_u2_f = float(np.clip(float(has_u2), 0.0, 1.0))
        if has_u2_f > 0.0:
            if u2 is None:
                raise ValueError("u2 must be provided when has_u2 is True.")
            u2_arr = np.asarray(u2, dtype=np.float32)
            if u2_arr.shape != (4,):
                raise ValueError(f"Expected u2 shape (4,), got {u2_arr.shape}.")
            u2_eff = u2_arr * np.float32(has_u2_f)
            stop2_eff = np.float32(float(stop_2) * has_u2_f + (1.0 - has_u2_f))
        else:
            u2_eff = np.zeros(4, dtype=np.float32)
            stop2_eff = np.float32(1.0)

        n_total = nx * ny
        batch = np.empty((n_total, LANDABILITY_INPUT_DIM), dtype=np.float32)
        batch[:, :LANDABILITY_BASE_STATE_DIM] = base59
        batch[:, 59] = dx_mesh.reshape(-1)
        batch[:, 60] = dy_mesh.reshape(-1)
        batch[:, 61] = np.float32(math.cos(float(dpsi)))
        batch[:, 62] = np.float32(math.sin(float(dpsi)))
        batch[:, 63] = np.float32(float(T_1))
        batch[:, 64] = np.float32(float(stop_1))
        batch[:, 65:69] = u2_eff
        batch[:, 69] = stop2_eff
        batch[:, 70] = np.float32(has_u2_f)

        raw = self.forward_raw(batch).reshape(nx, ny, LANDABILITY_OUTPUT_DIM)
        pred = self._postprocess_raw(raw)
        feasible_prob = pred[..., 0]
        masked_feasible_prob = (
            np.where(valid_mask, feasible_prob, np.float32(0.0))
            if apply_kinematic_mask
            else feasible_prob.copy()
        )

        out: dict[str, np.ndarray] = {
            "dx_grid": dx_g,
            "dy_grid": dy_g,
            "dx_mesh": dx_mesh,
            "dy_mesh": dy_mesh,
            "feasible_prob": feasible_prob,
            "feasible_logit": raw[..., 0],
            "p_fall": pred[..., 7],
            "p_fall_logit": raw[..., 7],
            "margins": pred[..., 1:8],
            "predictions": pred,
            "raw_output": raw,
            "valid_mask": valid_mask,
            "masked_feasible_prob": masked_feasible_prob,
        }
        for i, name in enumerate(LANDABILITY_CONT_MARGIN_NAMES):
            out[name] = pred[..., 1 + i]
        return out

    def save_npz(self, path: str | Path) -> Path:
        """Serialize weights, normalizer, temperature, and provenance metadata to ``.npz``."""
        meta = _validate_provenance_metadata(self.metadata)
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "schema_version": np.asarray(LANDABILITY_SCHEMA_VERSION, dtype=np.int64),
            "label_source": np.asarray(LANDABILITY_LABEL_SOURCE_REAL_SIM),
            "num_layers": np.asarray(len(self.weights), dtype=np.int64),
            "obs_mean": self.obs_mean.astype(np.float32, copy=False),
            "obs_std": self.obs_std.astype(np.float32, copy=False),
            "temperature": np.asarray(self.temperature, dtype=np.float32),
            "activation": np.asarray(self.activation),
            "softplus_beta": np.asarray(self.softplus_beta, dtype=np.float32),
            "metadata_json": np.asarray(json.dumps(meta, sort_keys=True)),
        }
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            payload[f"w_{i}"] = w.astype(np.float32, copy=False)
            payload[f"b_{i}"] = b.astype(np.float32, copy=False)
        with out_path.open("wb") as fh:
            np.savez(fh, **payload)
        return out_path

    @classmethod
    def load_npz(cls, path: str | Path) -> NumpyLandabilityHead:
        """Load ``.npz`` weights with strict ``schema_version`` and ``label_source == 'real_sim'`` checks."""
        src = Path(path)
        with np.load(str(src), allow_pickle=False) as data:
            if "schema_version" not in data:
                raise ValueError(f"Missing 'schema_version' in {src}.")
            schema_ver = int(data["schema_version"].item())
            if schema_ver != LANDABILITY_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported schema_version={schema_ver} in {src}; "
                    f"expected {LANDABILITY_SCHEMA_VERSION}."
                )
            if "label_source" not in data:
                raise ValueError(f"Missing 'label_source' in {src}.")
            label_src = str(data["label_source"].item())
            if label_src != LANDABILITY_LABEL_SOURCE_REAL_SIM:
                raise ValueError(
                    f"Refusing to load {src}: label_source must be "
                    f"{LANDABILITY_LABEL_SOURCE_REAL_SIM!r}, got {label_src!r}."
                )
            meta: dict[str, Any] = {}
            if "metadata_json" in data:
                parsed = json.loads(str(data["metadata_json"].item()))
                if not isinstance(parsed, dict):
                    raise ValueError(f"Invalid metadata_json in {src}: expected JSON object.")
                meta = parsed
            meta_src = str(meta.get("label_source", label_src))
            if meta_src != LANDABILITY_LABEL_SOURCE_REAL_SIM:
                raise ValueError(
                    f"Refusing to load {src}: metadata label_source must be "
                    f"{LANDABILITY_LABEL_SOURCE_REAL_SIM!r}, got {meta_src!r}."
                )
            meta_ver = int(meta.get("schema_version", schema_ver))
            if meta_ver != LANDABILITY_SCHEMA_VERSION:
                raise ValueError(
                    f"Refusing to load {src}: metadata schema_version={meta_ver} "
                    f"!= {LANDABILITY_SCHEMA_VERSION}."
                )
            meta["schema_version"] = schema_ver
            meta["label_source"] = label_src

            num_layers = int(data["num_layers"].item())
            if num_layers < 1:
                raise ValueError(f"Invalid num_layers={num_layers} in {src}.")
            weights = [np.array(data[f"w_{i}"], dtype=np.float32, copy=True) for i in range(num_layers)]
            biases = [np.array(data[f"b_{i}"], dtype=np.float32, copy=True) for i in range(num_layers)]
            obs_mean = np.array(data["obs_mean"], dtype=np.float32, copy=True)
            obs_std = np.array(data["obs_std"], dtype=np.float32, copy=True)
            temperature = float(data["temperature"].item())
            activation = str(data["activation"].item())
            softplus_beta = float(data["softplus_beta"].item())
        return cls(
            weights=weights,
            biases=biases,
            obs_mean=obs_mean,
            obs_std=obs_std,
            temperature=temperature,
            activation=activation,
            softplus_beta=softplus_beta,
            metadata=meta,
        )


__all__ = [
    "LANDABILITY_BASE_STATE_DIM",
    "LANDABILITY_CONTACT_XI_DIM",
    "LANDABILITY_CONT_MARGIN_DIM",
    "LANDABILITY_CONT_MARGIN_NAMES",
    "LANDABILITY_DQ_LEGS_SLICE",
    "LANDABILITY_HAS_U2_IDX",
    "LANDABILITY_INPUT_DIM",
    "LANDABILITY_LABEL_SOURCE_REAL_SIM",
    "LANDABILITY_LEG_JOINT_DIM",
    "LANDABILITY_MARGIN_DIM",
    "LANDABILITY_MARGIN_NAMES",
    "LANDABILITY_OBS_CORE_DIM",
    "LANDABILITY_OBS_CORE_SLICE",
    "LANDABILITY_OUTPUT_DIM",
    "LANDABILITY_QUERY_DIM",
    "LANDABILITY_QUERY_SLICE",
    "LANDABILITY_Q_LEGS_SLICE",
    "LANDABILITY_SCHEMA_VERSION",
    "LANDABILITY_STOP1_IDX",
    "LANDABILITY_STOP2_IDX",
    "LANDABILITY_SUPPORTED_ACTIVATIONS",
    "LANDABILITY_T1_IDX",
    "LANDABILITY_U1_SLICE",
    "LANDABILITY_U2_SLICE",
    "LANDABILITY_XI_CONTACT_SLICE",
    "NumpyLandabilityHead",
    "build_step_query_np",
    "canonicalize_landability_input_np",
    "check_step_kinematics_batch_np",
    "compute_step_grid_valid_mask_np",
    "infer_swing_sign_y_from_emode_np",
    "pack_base_state_np",
]
