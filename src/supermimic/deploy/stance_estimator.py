"""Pure-NumPy G1 leg/whole-body FK, GRF momentum observer, and 1 kHz dorsal-IMU stance estimator.

Runs on G1's onboard Orin NX (PC2) inside ``DeployCore`` with ZERO ``torch`` or ``mjlab`` imports.

Capabilities:
  1. ``g1_leg_fk_np`` / ``g1_full_fk_np``: Exact batched pure-NumPy forward kinematics matching
     PyTorch ``G1Kinematics`` (``src/supermimic/kinematics/g1_fk.py``) and MuJoCo ``g1.xml``
     to ``< 1e-12`` in float64 (``< 1e-6`` in float32), including the 3 canonical sole keypoints
     ``SOLE_OFFSETS`` and ``SOLE_CENTER_OFFSET = (0.04, 0.0, -0.035)`` m.
  2. ``StanceStateEstimator`` with automatic dual-mode degradation:
     * Mode A (Zero-hardware fallback): 500 Hz Generalized Momentum / ``tau_est`` (+ optional PD
       residual) external torque observer -> regularized least-squares vertical GRF ``F_z``
       (Tikhonov-damped when ``q_knee < 0.15 rad``) fused in a log-odds Bayes filter with FK
       sole height/velocity, pelvis IMU impact, and optional gait phase ``phi``.
     * Mode B (1 kHz Dual Dorsal-Foot 6-Axis MEMS IMU fusion): high-pass impact ``||acc_foot_hp||``
       + ZUPT (``||gyro_foot|| < 0.15 rad/s`` & ``| ||acc_foot|| - g | < 0.8 m/s^2``) + ``tau_est``
       load gate (``F_z > 45 N`` rejecting mid-swing toe-scuffs and 0 N hoist suspension!) +
       direct dorsal-foot ground-tilt horizon leveling ``R_tilt_foot`` + real-time stance yaw-slip
       integration ``dpsi_slip(t)`` with ``compensate_u1_slip(u1, dpsi_slip)``.
  3. Internal kinematic-inertial CoM velocity & Divergent Component of Motion (DCM / Capture Point)
     estimator ``xi_hat = p_CoM_xy + v_CoM_xy / omega_0`` (never exposed as a velocity command).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# ------------------------------------------------------------------ Locked Canonical Interface Constants
SOLE_OFFSETS: np.ndarray = np.array(
    [
        [-0.04, 0.0, -0.035],  # heel
        [0.04, 0.0, -0.035],   # center (canonical stance origin)
        [0.12, 0.0, -0.035],   # toe
    ],
    dtype=np.float64,
)
SOLE_CENTER_OFFSET: np.ndarray = np.array([0.04, 0.0, -0.035], dtype=np.float64)

GRAVITY: float = 9.81
STAND_PELVIS_Z: float = 0.757
OMEGA_0: float = math.sqrt(GRAVITY / STAND_PELVIS_Z)  # ~3.60010976 rad/s

ZUPT_GYRO_MAX: float = 0.15       # rad/s
ZUPT_ACC_TOL: float = 0.8         # m/s^2
LOAD_GATE_FZ_MIN: float = 45.0    # N
KNEE_SINGULARITY_RAD: float = 0.15  # rad

FOOT_LEFT: int = 0
FOOT_RIGHT: int = 1

MODE_L_SWING: int = 0  # e_mode = [1, 0, 0], Right is stance F_stance
MODE_R_SWING: int = 1  # e_mode = [0, 1, 0], Left is stance F_stance
MODE_DS_STOP: int = 2  # e_mode = [0, 0, 1], Left is reference F_stance, u_1 is Right in F_L

FOOTSTEP_CMD_DIM: int = 17
FOOTSTEP_CMD_SCALE: tuple[float, ...] = (
    1.0, 1.0, 1.0,
    0.5, 0.5, 0.25, 1.0, 1.0,
    1.0, 1.0, 0.5,
    0.5, 0.5, 0.25, 1.0, 1.0, 1.0,
)

# ------------------------------------------------------------------ Exact G1 30-Body Kinematic & Inertial Model (mjlab g1.xml)
G1_BODY_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
    "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
    "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
    "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
    "waist_yaw_link", "waist_roll_link", "torso_link",
    "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
    "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
    "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
    "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
)
LEFT_ANKLE_BODY_IDX: int = 6
RIGHT_ANKLE_BODY_IDX: int = 12

_PARENT_IDX: tuple[int, ...] = (
    -1,
    0, 1, 2, 3, 4, 5,
    0, 7, 8, 9, 10, 11,
    0, 13, 14,
    15, 16, 17, 18, 19, 20, 21,
    15, 23, 24, 25, 26, 27, 28,
)

_BODY_POS: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.793],
        [0.0, 0.064452, -0.1027],
        [0.0, 0.052, -0.030465],
        [0.025001, 0.0, -0.12412],
        [-0.078273, 0.0021489, -0.17734],
        [0.0, -9.4445e-05, -0.30001],
        [0.0, 0.0, -0.017558],
        [0.0, -0.064452, -0.1027],
        [0.0, -0.052, -0.030465],
        [0.025001, 0.0, -0.12412],
        [-0.078273, -0.0021489, -0.17734],
        [0.0, 9.4445e-05, -0.30001],
        [0.0, 0.0, -0.017558],
        [0.0, 0.0, 0.0],
        [-0.0039635, 0.0, 0.044],
        [0.0, 0.0, 0.0],
        [0.0039563, 0.10022, 0.24778],
        [0.0, 0.038, -0.013831],
        [0.0, 0.00624, -0.1032],
        [0.015783, 0.0, -0.080518],
        [0.1, 0.00188791, -0.01],
        [0.038, 0.0, 0.0],
        [0.046, 0.0, 0.0],
        [0.0039563, -0.10021, 0.24778],
        [0.0, -0.038, -0.013831],
        [0.0, -0.00624, -0.1032],
        [0.015783, 0.0, -0.080518],
        [0.1, -0.00188791, -0.01],
        [0.038, 0.0, 0.0],
        [0.046, 0.0, 0.0],
    ],
    dtype=np.float64,
)

_BODY_QUAT: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.996178685660368, 0.0, -0.08733857244071258, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.996178685660368, 0.0, 0.08733857244071258, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.996178685660368, 0.0, -0.08733857244071258, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.996178685660368, 0.0, 0.08733857244071258, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.9902641396131312, 0.13920101962535997, 1.387220195578278e-05, -9.868681391343435e-05],
        [0.9902682191424201, -0.13917203079821713, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.9902641396131312, -0.13920101962535997, 1.387220195578278e-05, 9.868681391343435e-05],
        [0.9902682191424201, 0.13917203079821713, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

_JNT_AXIS: np.ndarray = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

_BODY_MASS: np.ndarray = np.array(
    [
        3.813,
        1.35, 1.52, 1.702, 1.932, 0.074, 0.608,
        1.35, 1.52, 1.702, 1.932, 0.074, 0.608,
        0.214, 0.086, 7.818,
        0.718, 0.643, 0.734, 0.6, 0.085445, 0.48405, 0.254576,
        0.718, 0.643, 0.734, 0.6, 0.085445, 0.48405, 0.254576,
    ],
    dtype=np.float64,
)
G1_TOTAL_MASS: float = float(np.sum(_BODY_MASS))  # 33.341142 kg

_BODY_IPOS: np.ndarray = np.array(
    [
        [0.0, 0.0, -0.07605],
        [0.002741, 0.047791, -0.02606],
        [0.029812, -0.001045, -0.087934],
        [-0.057709, -0.010981, -0.15078],
        [0.005457, 0.003964, -0.12074],
        [-0.007269, 0.0, 0.011137],
        [0.026505, 0.0, -0.016425],
        [0.002741, -0.047791, -0.02606],
        [0.029812, 0.001045, -0.087934],
        [-0.057709, 0.010981, -0.15078],
        [0.005457, -0.003964, -0.12074],
        [-0.007269, 0.0, 0.011137],
        [0.026505, 0.0, -0.016425],
        [0.003494, 0.000233, 0.018034],
        [0.0, 2.3e-05, 0.0],
        [0.00203158, 0.000339683, 0.184568],
        [0.0, 0.035892, -0.011628],
        [-0.000227, 0.00727, -0.063243],
        [0.010773, -0.002949, -0.072009],
        [0.064956, 0.004454, -0.010062],
        [0.0171394, 0.000537591, 4.8864e-07],
        [0.0229999, -0.00111685, -0.00111658],
        [0.0708244, 0.000191745, 0.00161742],
        [0.0, -0.035892, -0.011628],
        [-0.000227, -0.00727, -0.063243],
        [0.010773, 0.002949, -0.072009],
        [0.064956, -0.004454, -0.010062],
        [0.0171394, -0.000537591, 4.8864e-07],
        [0.0229999, 0.00111685, -0.00111658],
        [0.0708244, -0.000191745, 0.00161742],
    ],
    dtype=np.float64,
)

# Default standing upper-body joint positions (joints 12..28) when only 12 leg joints are given.
DEFAULT_JOINT_POS_29: np.ndarray = np.array(
    [
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        0.0, 0.0, 0.0,
        0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
        0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)

# Training leg PD gains & reflected rotor+link diagonal effective inertias [kg*m^2] for generalized momentum observer.
DEFAULT_LEG_KP_12: np.ndarray = np.array(
    [
        40.17923863450712, 99.09842777666111, 40.17923863450712, 99.09842777666111, 28.50124619574858, 28.50124619574858,
        40.17923863450712, 99.09842777666111, 40.17923863450712, 99.09842777666111, 28.50124619574858, 28.50124619574858,
    ],
    dtype=np.float64,
)
DEFAULT_LEG_KD_12: np.ndarray = np.array(
    [
        2.557889775413375, 6.308801853496639, 2.557889775413375, 6.308801853496639, 1.814445686584846, 1.814445686584846,
        2.557889775413375, 6.308801853496639, 2.557889775413375, 6.308801853496639, 1.814445686584846, 1.814445686584846,
    ],
    dtype=np.float64,
)
_LEG_EFF_INERTIA_6: np.ndarray = np.array([0.18, 0.22, 0.06, 0.09, 0.012, 0.010], dtype=np.float64)
_LEG_EFF_INERTIA_12_T: tuple[float, ...] = tuple(float(x) for x in _LEG_EFF_INERTIA_6) * 2

# Precomputed pure-Python scalar kinematic tables for single-pass 30-body FK (< 0.15 ms on CPU).
_BODY_POS_T: tuple[tuple[float, float, float], ...] = tuple(
    (float(_BODY_POS[i, 0]), float(_BODY_POS[i, 1]), float(_BODY_POS[i, 2])) for i in range(30)
)
_BODY_IPOS_T: tuple[tuple[float, float, float], ...] = tuple(
    (float(_BODY_IPOS[i, 0]), float(_BODY_IPOS[i, 1]), float(_BODY_IPOS[i, 2])) for i in range(30)
)
_BODY_MASS_T: tuple[float, ...] = tuple(float(_BODY_MASS[i]) for i in range(30))
_BODY_WEIGHT_T: tuple[float, ...] = tuple(float(_BODY_MASS[i] / G1_TOTAL_MASS) for i in range(30))
_JNT_AXIS_CODE: tuple[int, ...] = tuple(
    0 if _JNT_AXIS[i, 0] > 0.5 else (1 if _JNT_AXIS[i, 1] > 0.5 else 2) for i in range(30)
)


def _quat_to_rot9(w: float, x: float, y: float, z: float) -> tuple[float, ...]:
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
        2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
        2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy),
    )


_BODY_ROT_T: tuple[tuple[float, ...] | None, ...] = tuple(
    None
    if (
        abs(float(_BODY_QUAT[i, 0]) - 1.0) < 1e-14
        and abs(float(_BODY_QUAT[i, 1])) < 1e-14
        and abs(float(_BODY_QUAT[i, 2])) < 1e-14
        and abs(float(_BODY_QUAT[i, 3])) < 1e-14
    )
    else _quat_to_rot9(
        float(_BODY_QUAT[i, 0]),
        float(_BODY_QUAT[i, 1]),
        float(_BODY_QUAT[i, 2]),
        float(_BODY_QUAT[i, 3]),
    )
    for i in range(30)
)
_DEFAULT_JOINT_POS_29_T: tuple[float, ...] = tuple(float(x) for x in DEFAULT_JOINT_POS_29)
_SOLE_CX: float = float(SOLE_CENTER_OFFSET[0])
_SOLE_CY: float = float(SOLE_CENTER_OFFSET[1])
_SOLE_CZ: float = float(SOLE_CENTER_OFFSET[2])


def _parse_foot_id(foot: int | str) -> int:
    """Normalize foot identifier to ``{0: Left, 1: Right}``."""
    if isinstance(foot, (int, np.integer)) and not isinstance(foot, bool):
        f = int(foot)
        if f in (FOOT_LEFT, FOOT_RIGHT):
            return f
        raise ValueError(f"foot must be 0 (left) or 1 (right), got {foot!r}")
    if isinstance(foot, str):
        key = foot.strip().lower()
        if key in ("l", "left"):
            return FOOT_LEFT
        if key in ("r", "right"):
            return FOOT_RIGHT
    raise ValueError(f"Invalid foot identifier {foot!r}; expected 0/1 or 'L'/'R'.")


def _solve_3x3_sym_spd(
    a00: float, a01: float, a02: float,
    a11: float, a12: float, a22: float,
    b0: float, b1: float, b2: float,
) -> tuple[float, float, float]:
    """Exact 3x3 symmetric linear solve (cofactor expansion) without NumPy dispatch overhead."""
    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) <= 1e-30:
        return (0.0, 0.0, 0.0)
    inv_det = 1.0 / det
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    return (
        (c00 * b0 + c01 * b1 + c02 * b2) * inv_det,
        (c01 * b0 + c11 * b1 + c12 * b2) * inv_det,
        (c02 * b0 + c12 * b1 + c22 * b2) * inv_det,
    )


def _tilt_rot9_from_up(ux: float, uy: float, uz: float) -> tuple[float, ...]:
    """Scalar version of ``tilt_rotation_from_up_np`` returning a row-major 9-tuple."""
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    if un > 1e-8:
        inv_u = 1.0 / un
        r30, r31, r32 = ux * inv_u, uy * inv_u, uz * inv_u
    else:
        r30, r31, r32 = 0.0, 0.0, 1.0
    yz_sq = r31 * r31 + r32 * r32
    yz = math.sqrt(max(1e-16, yz_sq))
    inv_yz = 1.0 / yz
    return (
        yz, -(r30 * r31) * inv_yz, -(r30 * r32) * inv_yz,
        0.0, r32 * inv_yz, -r31 * inv_yz,
        r30, r31, r32,
    )


def _fast_single_fk_30(
    q29: list[float],
    dq29: list[float],
    gx: float, gy: float, gz: float,
    rt: tuple[float, ...],
):
    """Single-pass scalar 30-body FK in pelvis frame + leg Jacobians, gravity torques, and CoM."""
    _cos = math.cos
    _sin = math.sin
    p_idx = _PARENT_IDX
    b_pos = _BODY_POS_T
    b_rot = _BODY_ROT_T
    b_ipos = _BODY_IPOS_T
    b_wt = _BODY_WEIGHT_T
    b_mass = _BODY_MASS_T
    ax_code = _JNT_AXIS_CODE

    px = [0.0] * 30
    py = [0.0] * 30
    pz = [0.0] * 30
    vx = [0.0] * 30
    vy = [0.0] * 30
    vz = [0.0] * 30
    wx = [0.0] * 30
    wy = [0.0] * 30
    wz = [0.0] * 30
    rot: list[tuple[float, ...]] = [(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)] * 30

    wx[0], wy[0], wz[0] = gx, gy, gz
    # Body 0 (pelvis) CoM contribution (R0 = I, pos0 = 0, lin0 = 0)
    w0 = b_wt[0]
    ip0x, ip0y, ip0z = b_ipos[0]
    com_x = w0 * ip0x
    com_y = w0 * ip0y
    com_z = w0 * ip0z
    com_vx = w0 * (gy * ip0z - gz * ip0y)
    com_vy = w0 * (gz * ip0x - gx * ip0z)
    com_vz = w0 * (gx * ip0y - gy * ip0x)

    # Store leg joint axes and body CoMs for O(6) gravity torque & Jacobian assembly
    leg_ax_x = [0.0] * 12
    leg_ax_y = [0.0] * 12
    leg_ax_z = [0.0] * 12
    leg_com_x = [0.0] * 12
    leg_com_y = [0.0] * 12
    leg_com_z = [0.0] * 12

    for i in range(1, 30):
        p = p_idx[i]
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = rot[p]
        ox, oy, oz = b_pos[i]
        dx = r00 * ox + r01 * oy + r02 * oz
        dy = r10 * ox + r11 * oy + r12 * oz
        dz = r20 * ox + r21 * oy + r22 * oz
        cpx = px[p] + dx
        cpy = py[p] + dy
        cpz = pz[p] + dz
        px[i], py[i], pz[i] = cpx, cpy, cpz

        br = b_rot[i]
        if br is not None:
            b00, b01, b02, b10, b11, b12, b20, b21, b22 = br
            m00 = r00 * b00 + r01 * b10 + r02 * b20
            m01 = r00 * b01 + r01 * b11 + r02 * b21
            m02 = r00 * b02 + r01 * b12 + r02 * b22
            m10 = r10 * b00 + r11 * b10 + r12 * b20
            m11 = r10 * b01 + r11 * b11 + r12 * b21
            m12 = r10 * b02 + r11 * b12 + r12 * b22
            m20 = r20 * b00 + r21 * b10 + r22 * b20
            m21 = r20 * b01 + r21 * b11 + r22 * b21
            m22 = r20 * b02 + r21 * b12 + r22 * b22
        else:
            m00, m01, m02, m10, m11, m12, m20, m21, m22 = r00, r01, r02, r10, r11, r12, r20, r21, r22

        ang = q29[i - 1]
        c = _cos(ang)
        s = _sin(ang)
        ac = ax_code[i]
        if ac == 0:  # X axis
            axx, axy, axz = m00, m10, m20
            n00, n10, n20 = m00, m10, m20
            n01 = m01 * c + m02 * s
            n11 = m11 * c + m12 * s
            n21 = m21 * c + m22 * s
            n02 = -m01 * s + m02 * c
            n12 = -m11 * s + m12 * c
            n22 = -m21 * s + m22 * c
        elif ac == 1:  # Y axis
            axx, axy, axz = m01, m11, m21
            n01, n11, n21 = m01, m11, m21
            n00 = m00 * c - m02 * s
            n10 = m10 * c - m12 * s
            n20 = m20 * c - m22 * s
            n02 = m00 * s + m02 * c
            n12 = m10 * s + m12 * c
            n22 = m20 * s + m22 * c
        else:  # Z axis
            axx, axy, axz = m02, m12, m22
            n02, n12, n22 = m02, m12, m22
            n00 = m00 * c + m01 * s
            n10 = m10 * c + m11 * s
            n20 = m20 * c + m21 * s
            n01 = -m00 * s + m01 * c
            n11 = -m10 * s + m11 * c
            n21 = -m20 * s + m21 * c

        rot[i] = (n00, n01, n02, n10, n11, n12, n20, n21, n22)

        pwx, pwy, pwz = wx[p], wy[p], wz[p]
        qd = dq29[i - 1]
        cwx = pwx + axx * qd
        cwy = pwy + axy * qd
        cwz = pwz + axz * qd
        wx[i], wy[i], wz[i] = cwx, cwy, cwz

        cvx = vx[p] + (pwy * dz - pwz * dy)
        cvy = vy[p] + (pwz * dx - pwx * dz)
        cvz = vz[p] + (pwx * dy - pwy * dx)
        vx[i], vy[i], vz[i] = cvx, cvy, cvz

        ix, iy, iz = b_ipos[i]
        rix = n00 * ix + n01 * iy + n02 * iz
        riy = n10 * ix + n11 * iy + n12 * iz
        riz = n20 * ix + n21 * iy + n22 * iz
        bcx = cpx + rix
        bcy = cpy + riy
        bcz = cpz + riz
        wi = b_wt[i]
        com_x += wi * bcx
        com_y += wi * bcy
        com_z += wi * bcz
        com_vx += wi * (cvx + (cwy * riz - cwz * riy))
        com_vy += wi * (cvy + (cwz * rix - cwx * riz))
        com_vz += wi * (cvz + (cwx * riy - cwy * rix))

        if i <= 12:
            j = i - 1
            leg_ax_x[j], leg_ax_y[j], leg_ax_z[j] = axx, axy, axz
            leg_com_x[j], leg_com_y[j], leg_com_z[j] = bcx, bcy, bcz

    # Left & right sole centers + velocities in pelvis body frame
    rl = rot[6]
    sl_rx = rl[0] * _SOLE_CX + rl[2] * _SOLE_CZ
    sl_ry = rl[3] * _SOLE_CX + rl[5] * _SOLE_CZ
    sl_rz = rl[6] * _SOLE_CX + rl[8] * _SOLE_CZ
    pl_x, pl_y, pl_z = px[6] + sl_rx, py[6] + sl_ry, pz[6] + sl_rz
    vl_x = vx[6] + (wy[6] * sl_rz - wz[6] * sl_ry)
    vl_y = vy[6] + (wz[6] * sl_rx - wx[6] * sl_rz)
    vl_z = vz[6] + (wx[6] * sl_ry - wy[6] * sl_rx)

    rr = rot[12]
    sr_rx = rr[0] * _SOLE_CX + rr[2] * _SOLE_CZ
    sr_ry = rr[3] * _SOLE_CX + rr[5] * _SOLE_CZ
    sr_rz = rr[6] * _SOLE_CX + rr[8] * _SOLE_CZ
    pr_x, pr_y, pr_z = px[12] + sr_rx, py[12] + sr_ry, pz[12] + sr_rz
    vr_x = vx[12] + (wy[12] * sr_rz - wz[12] * sr_ry)
    vr_y = vy[12] + (wz[12] * sr_rx - wx[12] * sr_rz)
    vr_z = vz[12] + (wx[12] * sr_ry - wy[12] * sr_rx)

    # Gravity vector in pelvis body frame: g_b = R_tilt_p^T @ [0, 0, -GRAVITY]
    rt00, rt01, rt02, rt10, rt11, rt12, rt20, rt21, rt22 = rt
    gbx, gby, gbz = -GRAVITY * rt20, -GRAVITY * rt21, -GRAVITY * rt22

    # O(6) backward recursion for leg gravity torques (rotation invariant!)
    g_leg = [0.0] * 12
    for base in (0, 6):
        m_sub = 0.0
        mcx = 0.0
        mcy = 0.0
        mcz = 0.0
        for k in range(5, -1, -1):
            j = base + k
            mk = b_mass[j + 1]
            m_sub += mk
            mcx += mk * leg_com_x[j]
            mcy += mk * leg_com_y[j]
            mcz += mk * leg_com_z[j]
            rx_j = mcx - m_sub * px[j + 1]
            ry_j = mcy - m_sub * py[j + 1]
            rz_j = mcz - m_sub * pz[j + 1]
            # -(ax_j . (r_j x g_b))
            tx = ry_j * gbz - rz_j * gby
            ty = rz_j * gbx - rx_j * gbz
            tz = rx_j * gby - ry_j * gbx
            g_leg[j] = -(leg_ax_x[j] * tx + leg_ax_y[j] * ty + leg_ax_z[j] * tz)

    # Analytical 3x6 leg sole linear Jacobians in pelvis-tilted frame (R_tilt_p @ J_b)
    j_l_0 = [0.0] * 6; j_l_1 = [0.0] * 6; j_l_2 = [0.0] * 6
    j_r_0 = [0.0] * 6; j_r_1 = [0.0] * 6; j_r_2 = [0.0] * 6
    for k in range(6):
        bi = k + 1
        rx = pl_x - px[bi]; ry = pl_y - py[bi]; rz = pl_z - pz[bi]
        ax_x, ax_y, ax_z = leg_ax_x[k], leg_ax_y[k], leg_ax_z[k]
        cx = ax_y * rz - ax_z * ry
        cy = ax_z * rx - ax_x * rz
        cz = ax_x * ry - ax_y * rx
        j_l_0[k] = rt00 * cx + rt01 * cy + rt02 * cz
        j_l_1[k] = rt10 * cx + rt11 * cy + rt12 * cz
        j_l_2[k] = rt20 * cx + rt21 * cy + rt22 * cz

        kr = 6 + k
        bir = kr + 1
        rx = pr_x - px[bir]; ry = pr_y - py[bir]; rz = pr_z - pz[bir]
        ax_x, ax_y, ax_z = leg_ax_x[kr], leg_ax_y[kr], leg_ax_z[kr]
        cx = ax_y * rz - ax_z * ry
        cy = ax_z * rx - ax_x * rz
        cz = ax_x * ry - ax_y * rx
        j_r_0[k] = rt00 * cx + rt01 * cy + rt02 * cz
        j_r_1[k] = rt10 * cx + rt11 * cy + rt12 * cz
        j_r_2[k] = rt20 * cx + rt21 * cy + rt22 * cz

    return (
        g_leg,
        (j_l_0, j_l_1, j_l_2),
        (j_r_0, j_r_1, j_r_2),
        (pl_x, pl_y, pl_z),
        (vl_x, vl_y, vl_z),
        rl,
        (pr_x, pr_y, pr_z),
        (vr_x, vr_y, vr_z),
        rr,
        (com_x, com_y, com_z),
        (com_vx, com_vy, com_vz),
    )


# ------------------------------------------------------------------ Pure-NumPy Rotation & Frame Helpers
def quat_normalize_np(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    safe = np.where(n > 1e-8, q / np.maximum(n, 1e-8), np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0]), q.shape))
    return safe


def quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_inv_np(q_wxyz: np.ndarray) -> np.ndarray:
    q = quat_normalize_np(q_wxyz)
    return np.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def quat_apply_np(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    vec = np.asarray(v, dtype=np.float64)
    w, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    vx, vy, vz = vec[..., 0], vec[..., 1], vec[..., 2]
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return np.stack(
        [
            vx + w * tx + (qy * tz - qz * ty),
            vy + w * ty + (qz * tx - qx * tz),
            vz + w * tz + (qx * ty - qy * tx),
        ],
        axis=-1,
    )


def quat_apply_inverse_np(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    vec = np.asarray(v, dtype=np.float64)
    w, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    vx, vy, vz = vec[..., 0], vec[..., 1], vec[..., 2]
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return np.stack(
        [
            vx - w * tx + (qy * tz - qz * ty),
            vy - w * ty + (qz * tx - qx * tz),
            vz - w * tz + (qx * ty - qy * tx),
        ],
        axis=-1,
    )


def quat_from_angle_axis_np(angle: np.ndarray | float, axis: np.ndarray) -> np.ndarray:
    ang = np.asarray(angle, dtype=np.float64)[..., None]
    ax = np.asarray(axis, dtype=np.float64)
    ax_norm = np.linalg.norm(ax, axis=-1, keepdims=True)
    ax_unit = np.where(ax_norm > 1e-12, ax / np.maximum(ax_norm, 1e-12), ax)
    half = 0.5 * ang
    return np.concatenate([np.cos(half), np.sin(half) * ax_unit], axis=-1)


def quat_from_rotvec_np(v: np.ndarray) -> np.ndarray:
    vec = np.asarray(v, dtype=np.float64)
    angle_sq = np.sum(vec * vec, axis=-1, keepdims=True)
    angle = np.sqrt(np.maximum(angle_sq, 1e-30))
    half = 0.5 * angle
    small = angle < 1e-4
    k = np.where(small, 0.5 - angle_sq / 48.0, np.sin(half) / angle)
    w = np.where(small, 1.0 - angle_sq / 8.0, np.cos(half))
    return np.concatenate([w, vec * k], axis=-1)


def matrix_from_quat_np(q_wxyz: np.ndarray) -> np.ndarray:
    q = quat_normalize_np(q_wxyz)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r0 = np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1)
    r1 = np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1)
    r2 = np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1)
    return np.stack([r0, r1, r2], axis=-2)


def heading_yaw_np(q_wxyz: np.ndarray) -> np.ndarray:
    """Canonical heading yaw ``atan2(2*(w*z + x*y), 1 - 2*(y^2 + z^2))`` matching ``rotations.heading_yaw``."""
    q = quat_normalize_np(q_wxyz)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw_np(yaw: np.ndarray | float) -> np.ndarray:
    half = 0.5 * np.asarray(yaw, dtype=np.float64)
    z = np.zeros_like(half)
    return np.stack([np.cos(half), z, z, np.sin(half)], axis=-1)


def heading_quat_np(q_wxyz: np.ndarray) -> np.ndarray:
    return quat_from_yaw_np(heading_yaw_np(q_wxyz))


def projected_gravity_np(q_wxyz: np.ndarray) -> np.ndarray:
    q = quat_normalize_np(q_wxyz)
    g = np.zeros(q.shape[:-1] + (3,), dtype=np.float64)
    g[..., 2] = -1.0
    return quat_apply_inverse_np(q, g)


def wrap_to_pi_np(angle: np.ndarray | float) -> np.ndarray | float:
    arr = (np.asarray(angle, dtype=np.float64) + math.pi) % (2.0 * math.pi) - math.pi
    return float(arr) if np.ndim(angle) == 0 else arr


def tilt_rotation_from_up_np(u_up_in_body: np.ndarray) -> np.ndarray:
    """Exact horizon-leveling matrix ``R_tilt`` mapping body-frame vectors to its gravity-leveled heading frame.

    Given unit world-up vector ``u = R_w^T [0, 0, 1]`` measured in a body frame (e.g. from dorsal-foot IMU
    proper acceleration ``acc / ||acc||`` during ZUPT), returns ``R_tilt`` in ``SO(3)`` satisfying:
      1. ``R_tilt^T [0, 0, 1] = u``  (+Z aligned with true world vertical);
      2. ``(R_tilt [1, 0, 0])_y = 0`` and ``(R_tilt [1, 0, 0])_x > 0`` (+X aligned with body heading).
    Identical to ``R_z(-heading_yaw(q_w)) @ R(q_w)`` to machine precision (``< 1e-15``) for tilts < 90 deg.
    """
    u = np.asarray(u_up_in_body, dtype=np.float64)
    un = np.linalg.norm(u, axis=-1, keepdims=True)
    r3 = np.where(un > 1e-8, u / np.maximum(un, 1e-8), np.broadcast_to(np.array([0.0, 0.0, 1.0]), u.shape))
    ux, uy, uz = r3[..., 0], r3[..., 1], r3[..., 2]
    yz_norm = np.sqrt(np.maximum(uy * uy + uz * uz, 1e-16))
    r2 = np.stack([np.zeros_like(ux), uz / yz_norm, -uy / yz_norm], axis=-1)
    r1 = np.stack([yz_norm, -(ux * uy) / yz_norm, -(ux * uz) / yz_norm], axis=-1)
    return np.stack([r1, r2, r3], axis=-2)


def world_to_frame_np(
    p_w: np.ndarray,
    psi_w: np.ndarray | float,
    p_ref_w: np.ndarray,
    psi_ref_w: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray | float]:
    """Transform world point ``p_w`` and yaw ``psi_w`` into gravity-leveled heading frame ``(p_ref_w, psi_ref_w)``."""
    dp_w = np.asarray(p_w, dtype=np.float64) - np.asarray(p_ref_w, dtype=np.float64)
    psi_r = np.asarray(psi_ref_w, dtype=np.float64)
    c, s = np.cos(psi_r), np.sin(psi_r)
    dx = c * dp_w[..., 0] + s * dp_w[..., 1]
    dy = -s * dp_w[..., 0] + c * dp_w[..., 1]
    dz = dp_w[..., 2]
    dp_loc = np.stack([dx, dy, dz], axis=-1)
    dpsi_raw = np.asarray(psi_w, dtype=np.float64) - psi_r
    dpsi = np.arctan2(np.sin(dpsi_raw), np.cos(dpsi_raw))
    if np.ndim(psi_w) == 0 and np.ndim(psi_ref_w) == 0:
        return dp_loc, float(dpsi)
    return dp_loc, dpsi


def compensate_u1_slip(u_or_g_step: np.ndarray, dpsi_slip: float | np.ndarray) -> np.ndarray:
    """Counter-rotate immediate step target ``u_1`` by ``R_z(-dpsi_slip)`` to cancel stance-foot yaw slip.

    Supports:
      * 5-D ``u_1 = [dx1, dy1, dz1, cos(dpsi1), sin(dpsi1)]`` (with optional leading batch dims);
      * 17-D ``g_step`` (rotates ``g_step[..., 3:8]`` in a copy; ``u_2`` in ``F_{u1}`` stays invariant);
      * 3-D ``[dx1, dy1, dz1]``.
    """
    arr = np.asarray(u_or_g_step, dtype=np.float64).copy()
    slip = np.asarray(dpsi_slip, dtype=np.float64)
    c = np.cos(slip)
    s = np.sin(slip)
    dim = arr.shape[-1]
    if dim == 17:
        dx, dy = arr[..., 3].copy(), arr[..., 4].copy()
        cd, sd = arr[..., 6].copy(), arr[..., 7].copy()
        arr[..., 3] = c * dx + s * dy
        arr[..., 4] = -s * dx + c * dy
        arr[..., 6] = cd * c + sd * s
        arr[..., 7] = sd * c - cd * s
        return arr.astype(u_or_g_step.dtype, copy=False) if isinstance(u_or_g_step, np.ndarray) else arr
    if dim == 5:
        dx, dy = arr[..., 0].copy(), arr[..., 1].copy()
        cd, sd = arr[..., 3].copy(), arr[..., 4].copy()
        arr[..., 0] = c * dx + s * dy
        arr[..., 1] = -s * dx + c * dy
        arr[..., 3] = cd * c + sd * s
        arr[..., 4] = sd * c - cd * s
        return arr.astype(u_or_g_step.dtype, copy=False) if isinstance(u_or_g_step, np.ndarray) else arr
    if dim == 3:
        dx, dy = arr[..., 0].copy(), arr[..., 1].copy()
        arr[..., 0] = c * dx + s * dy
        arr[..., 1] = -s * dx + c * dy
        return arr.astype(u_or_g_step.dtype, copy=False) if isinstance(u_or_g_step, np.ndarray) else arr
    raise ValueError(f"compensate_u1_slip expected last dim in (3, 5, 17), got shape {arr.shape}")


# ------------------------------------------------------------------ Batched Pure-NumPy G1 Forward Kinematics
def _sole_points_from_ankle_np(
    ankle_pos: np.ndarray,
    ankle_quat: np.ndarray,
    ankle_lin_vel: np.ndarray | None = None,
    ankle_ang_vel: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    shape = ankle_pos.shape[:-1] + (3, 3)
    offs = np.broadcast_to(SOLE_OFFSETS, shape)
    q_exp = np.broadcast_to(ankle_quat[..., None, :], ankle_quat.shape[:-1] + (3, 4))
    r_w = quat_apply_np(q_exp, offs)
    pts = ankle_pos[..., None, :] + r_w
    if ankle_lin_vel is None or ankle_ang_vel is None:
        return pts, None
    w_exp = np.broadcast_to(ankle_ang_vel[..., None, :], shape)
    vels = ankle_lin_vel[..., None, :] + np.cross(w_exp, r_w)
    return pts, vels


def g1_full_fk_np(qpos: np.ndarray, qvel: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Exact pure-NumPy 30-body FK matching ``G1Kinematics.forward(qpos, qvel)`` to ``< 1e-12`` in fp64.

    Args:
      qpos: ``(..., 36)`` MuJoCo generalized positions ``[root_pos(3), root_quat_wxyz(4), joints(29)]``.
      qvel: ``(..., 35)`` optional generalized velocities ``[root_lin_vel_w(3), root_ang_vel_b(3), dq(29)]``.
    Returns:
      dict with ``pos (..., 30, 3)``, ``quat (..., 30, 4)``, ``com_pos (..., 3)``, and when ``qvel`` is given,
      ``lin_vel (..., 30, 3)``, ``ang_vel (..., 30, 3)``, ``com_vel (..., 3)``.
    """
    qp = np.asarray(qpos, dtype=np.float64)
    if qp.shape[-1] != 36:
        raise ValueError(f"g1_full_fk_np expected qpos (..., 36), got {qp.shape}")
    batch = qp.shape[:-1]
    nb = 30
    compute_vel = qvel is not None
    qv = np.asarray(qvel, dtype=np.float64) if compute_vel else None
    if compute_vel and qv.shape != batch + (35,):
        raise ValueError(f"g1_full_fk_np expected qvel {batch + (35,)}, got {qv.shape}")

    pos: list[np.ndarray] = [None] * nb  # type: ignore[list-item]
    quat: list[np.ndarray] = [None] * nb  # type: ignore[list-item]
    lin: list[np.ndarray] = [None] * nb  # type: ignore[list-item]
    ang: list[np.ndarray] = [None] * nb  # type: ignore[list-item]

    root_pos = qp[..., 0:3]
    root_quat = quat_normalize_np(qp[..., 3:7])
    pos[0] = root_pos
    quat[0] = root_quat
    if compute_vel:
        assert qv is not None
        lin[0] = qv[..., 0:3]
        ang[0] = quat_apply_np(root_quat, qv[..., 3:6])

    for i in range(1, nb):
        p = _PARENT_IDX[i]
        pq = quat[p]
        pp = pos[p]
        b_pos = pp + quat_apply_np(pq, np.broadcast_to(_BODY_POS[i], batch + (3,)))
        b_quat = quat_mul_np(pq, np.broadcast_to(_BODY_QUAT[i], batch + (4,)))
        axis_loc = np.broadcast_to(_JNT_AXIS[i], batch + (3,))
        axis_w = quat_apply_np(b_quat, axis_loc)
        angle = qp[..., 6 + i]
        q_loc = quat_from_angle_axis_np(angle, axis_loc)
        b_quat = quat_mul_np(b_quat, q_loc)
        if compute_vel:
            assert qv is not None
            qd = qv[..., 5 + i : 6 + i]
            w_joint = axis_w * qd
            ang[i] = ang[p] + w_joint
            lin[i] = lin[p] + np.cross(ang[p], b_pos - pp)
        pos[i] = b_pos
        quat[i] = b_quat

    pos_arr = np.stack(pos, axis=-2)
    quat_arr = np.stack(quat, axis=-2)
    ipos_b = np.broadcast_to(_BODY_IPOS, batch + (nb, 3))
    r_ipos_w = quat_apply_np(quat_arr, ipos_b)
    com_bodies = pos_arr + r_ipos_w
    weights = _BODY_MASS / G1_TOTAL_MASS
    com_pos = np.sum(com_bodies * weights[..., :, None], axis=-2)

    out: dict[str, np.ndarray] = {"pos": pos_arr, "quat": quat_arr, "com_pos": com_pos}
    if compute_vel:
        lin_arr = np.stack(lin, axis=-2)
        ang_arr = np.stack(ang, axis=-2)
        com_vel_bodies = lin_arr + np.cross(ang_arr, r_ipos_w)
        com_vel = np.sum(com_vel_bodies * weights[..., :, None], axis=-2)
        out["lin_vel"] = lin_arr
        out["ang_vel"] = ang_arr
        out["com_vel"] = com_vel
    return out


def g1_leg_fk_np(
    q: np.ndarray,
    root_pos: np.ndarray | None = None,
    root_quat: np.ndarray | None = None,
    dq: np.ndarray | None = None,
    root_lin_vel_w: np.ndarray | None = None,
    root_ang_vel_b: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Exact pure-NumPy 12-DoF G1 leg FK matching ``G1Kinematics`` + ``SOLE_OFFSETS`` to ``< 1e-12`` in fp64.

    Args:
      q: ``(..., 12)`` or ``(..., 29)`` joint angles (first 12 are left[0:6] & right[6:12] leg joints).
      root_pos: ``(..., 3)`` pelvis world position (defaults to zeros).
      root_quat: ``(..., 4)`` pelvis quaternion ``wxyz`` (defaults to identity ``[1, 0, 0, 0]``).
      dq: ``(..., 12)`` or ``(..., 29)`` optional joint velocities.
      root_lin_vel_w: ``(..., 3)`` optional pelvis world linear velocity.
      root_ang_vel_b: ``(..., 3)`` optional pelvis body-frame angular velocity.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.shape[-1] not in (12, 29):
        raise ValueError(f"g1_leg_fk_np expected last dim 12 or 29, got {q_arr.shape}")
    q_leg = q_arr[..., :12]
    batch = q_leg.shape[:-1]

    p0 = np.zeros(batch + (3,), dtype=np.float64) if root_pos is None else np.broadcast_to(np.asarray(root_pos, dtype=np.float64), batch + (3,)).copy()
    if root_quat is None:
        q0 = np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), batch + (4,)).copy()
    else:
        q0 = quat_normalize_np(np.broadcast_to(np.asarray(root_quat, dtype=np.float64), batch + (4,)))

    compute_vel = dq is not None or root_lin_vel_w is not None or root_ang_vel_b is not None
    if compute_vel:
        dq_leg = np.zeros(batch + (12,), dtype=np.float64) if dq is None else np.asarray(dq, dtype=np.float64)[..., :12]
        v0_w = np.zeros(batch + (3,), dtype=np.float64) if root_lin_vel_w is None else np.broadcast_to(np.asarray(root_lin_vel_w, dtype=np.float64), batch + (3,))
        w0_b = np.zeros(batch + (3,), dtype=np.float64) if root_ang_vel_b is None else np.broadcast_to(np.asarray(root_ang_vel_b, dtype=np.float64), batch + (3,))
        w0_w = quat_apply_np(q0, w0_b)

    leg_pos: list[np.ndarray] = [None] * 12  # type: ignore[list-item]
    leg_quat: list[np.ndarray] = [None] * 12  # type: ignore[list-item]
    leg_axis_w: list[np.ndarray] = [None] * 12  # type: ignore[list-item]
    leg_lin: list[np.ndarray] = [None] * 12  # type: ignore[list-item]
    leg_ang: list[np.ndarray] = [None] * 12  # type: ignore[list-item]

    # Left leg is bodies 1..6 (joints 0..5); Right leg is bodies 7..12 (joints 6..11).
    for leg_base_b, j_off in ((1, 0), (7, 6)):
        pp, pq = p0, q0
        if compute_vel:
            lp, ap = v0_w, w0_w
        for k in range(6):
            b_idx = leg_base_b + k
            j_idx = j_off + k
            b_pos = pp + quat_apply_np(pq, np.broadcast_to(_BODY_POS[b_idx], batch + (3,)))
            b_quat = quat_mul_np(pq, np.broadcast_to(_BODY_QUAT[b_idx], batch + (4,)))
            axis_loc = np.broadcast_to(_JNT_AXIS[b_idx], batch + (3,))
            ax_w = quat_apply_np(b_quat, axis_loc)
            q_loc = quat_from_angle_axis_np(q_leg[..., j_idx], axis_loc)
            b_quat = quat_mul_np(b_quat, q_loc)
            leg_pos[j_idx] = b_pos
            leg_quat[j_idx] = b_quat
            leg_axis_w[j_idx] = ax_w
            if compute_vel:
                w_j = ax_w * dq_leg[..., j_idx : j_idx + 1]
                cur_ang = ap + w_j
                cur_lin = lp + np.cross(ap, b_pos - pp)
                leg_ang[j_idx] = cur_ang
                leg_lin[j_idx] = cur_lin
                lp, ap = cur_lin, cur_ang
            pp, pq = b_pos, b_quat

    l_ank_pos, l_ank_quat = leg_pos[5], leg_quat[5]
    r_ank_pos, r_ank_quat = leg_pos[11], leg_quat[11]
    l_pts, l_pts_vel = _sole_points_from_ankle_np(
        l_ank_pos,
        l_ank_quat,
        leg_lin[5] if compute_vel else None,
        leg_ang[5] if compute_vel else None,
    )
    r_pts, r_pts_vel = _sole_points_from_ankle_np(
        r_ank_pos,
        r_ank_quat,
        leg_lin[11] if compute_vel else None,
        leg_ang[11] if compute_vel else None,
    )

    out: dict[str, np.ndarray] = {
        "left_ankle_pos": l_ank_pos,
        "left_ankle_quat": l_ank_quat,
        "right_ankle_pos": r_ank_pos,
        "right_ankle_quat": r_ank_quat,
        "left_sole_points": l_pts,
        "right_sole_points": r_pts,
        "left_sole_pos": l_pts[..., 1, :],
        "right_sole_pos": r_pts[..., 1, :],
        "left_yaw": heading_yaw_np(l_ank_quat),
        "right_yaw": heading_yaw_np(r_ank_quat),
        "leg_pos": np.stack(leg_pos, axis=-2),
        "leg_quat": np.stack(leg_quat, axis=-2),
        "leg_axis_w": np.stack(leg_axis_w, axis=-2),
    }
    if compute_vel:
        assert l_pts_vel is not None and r_pts_vel is not None
        out["left_ankle_lin_vel"] = leg_lin[5]
        out["left_ankle_ang_vel"] = leg_ang[5]
        out["right_ankle_lin_vel"] = leg_lin[11]
        out["right_ankle_ang_vel"] = leg_ang[11]
        out["left_sole_points_vel"] = l_pts_vel
        out["right_sole_points_vel"] = r_pts_vel
        out["left_sole_vel"] = l_pts_vel[..., 1, :]
        out["right_sole_vel"] = r_pts_vel[..., 1, :]
    return out


def g1_leg_jacobian_np(
    q: np.ndarray,
    root_quat: np.ndarray | None = None,
    sole_offset: np.ndarray = SOLE_CENTER_OFFSET,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical ``(..., 3, 6)`` linear Jacobians ``(J_left, J_right)`` of the sole point in world/root-tilted frame."""
    fk = g1_leg_fk_np(q, root_quat=root_quat)
    off = np.asarray(sole_offset, dtype=np.float64)
    p_l = fk["left_ankle_pos"] + quat_apply_np(fk["left_ankle_quat"], np.broadcast_to(off, fk["left_ankle_pos"].shape))
    p_r = fk["right_ankle_pos"] + quat_apply_np(fk["right_ankle_quat"], np.broadcast_to(off, fk["right_ankle_pos"].shape))
    leg_pos = fk["leg_pos"]
    leg_ax = fk["leg_axis_w"]
    cols_l = [np.cross(leg_ax[..., j, :], p_l - leg_pos[..., j, :]) for j in range(6)]
    cols_r = [np.cross(leg_ax[..., 6 + j, :], p_r - leg_pos[..., 6 + j, :]) for j in range(6)]
    j_l = np.stack(cols_l, axis=-1)
    j_r = np.stack(cols_r, axis=-1)
    return j_l, j_r


_DEFAULT_GRAVITY_W = np.array([0.0, 0.0, -GRAVITY], dtype=np.float64)
_DEFAULT_UNIT_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
_DEFAULT_ZERO_GYRO = np.zeros(3, dtype=np.float64)
_DEFAULT_REST_ACC = np.array([0.0, 0.0, GRAVITY], dtype=np.float64)


def g1_leg_gravity_torque_np(
    q: np.ndarray,
    root_quat: np.ndarray | None = None,
    gravity_w: np.ndarray = _DEFAULT_GRAVITY_W,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact ``(..., 6)`` gravitational joint torques ``(g_left, g_right)`` of the 12 leg links."""
    fk = g1_leg_fk_np(q, root_quat=root_quat)
    leg_pos = fk["leg_pos"]
    leg_quat = fk["leg_quat"]
    leg_ax = fk["leg_axis_w"]
    batch = leg_pos.shape[:-2]
    g_vec = np.asarray(gravity_w, dtype=np.float64)

    ipos_l = np.broadcast_to(_BODY_IPOS[1:7], batch + (6, 3))
    ipos_r = np.broadcast_to(_BODY_IPOS[7:13], batch + (6, 3))
    com_l = leg_pos[..., :6, :] + quat_apply_np(leg_quat[..., :6, :], ipos_l)
    com_r = leg_pos[..., 6:12, :] + quat_apply_np(leg_quat[..., 6:12, :], ipos_r)
    m_l = _BODY_MASS[1:7]
    m_r = _BODY_MASS[7:13]

    g_tau_l = []
    g_tau_r = []
    for j in range(6):
        tau_j_l = np.zeros(batch, dtype=np.float64)
        tau_j_r = np.zeros(batch, dtype=np.float64)
        p_j_l = leg_pos[..., j, :]
        p_j_r = leg_pos[..., 6 + j, :]
        a_j_l = leg_ax[..., j, :]
        a_j_r = leg_ax[..., 6 + j, :]
        for k in range(j, 6):
            f_g_l = m_l[k] * g_vec
            f_g_r = m_r[k] * g_vec
            tau_j_l = tau_j_l - np.sum(a_j_l * np.cross(com_l[..., k, :] - p_j_l, f_g_l), axis=-1)
            tau_j_r = tau_j_r - np.sum(a_j_r * np.cross(com_r[..., k, :] - p_j_r, f_g_r), axis=-1)
        g_tau_l.append(tau_j_l)
        g_tau_r.append(tau_j_r)
    return np.stack(g_tau_l, axis=-1), np.stack(g_tau_r, axis=-1)


def compute_static_leg_torque_np(
    q: np.ndarray,
    grf_left_w: np.ndarray,
    grf_right_w: np.ndarray,
    root_quat: np.ndarray | None = None,
) -> np.ndarray:
    """Static equilibrium 12-DoF leg motor torques ``tau = g_leg(q) - J_sole(q)^T F_grf``."""
    g_l, g_r = g1_leg_gravity_torque_np(q, root_quat=root_quat)
    j_l, j_r = g1_leg_jacobian_np(q, root_quat=root_quat)
    f_l = np.asarray(grf_left_w, dtype=np.float64)[..., :, None]
    f_r = np.asarray(grf_right_w, dtype=np.float64)[..., :, None]
    tau_l = g_l - np.squeeze(np.swapaxes(j_l, -1, -2) @ f_l, axis=-1)
    tau_r = g_r - np.squeeze(np.swapaxes(j_r, -1, -2) @ f_r, axis=-1)
    return np.concatenate([tau_l, tau_r], axis=-1)


def build_footstep_goal_np(
    q: np.ndarray,
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    e_mode: np.ndarray,
    p1_w: np.ndarray,
    psi1_w: np.ndarray | float,
    phi: np.ndarray | float,
    t_step: np.ndarray | float,
    p2_w: np.ndarray,
    psi2_w: np.ndarray | float,
    stop_flag_2: np.ndarray | float,
) -> np.ndarray:
    """Project world targets ``(F_1, F_2)`` into live gravity-leveled ``F_stance`` -> canonical 17-D ``g_step``."""
    fk = g1_leg_fk_np(q, root_pos=root_pos, root_quat=root_quat)
    em = np.asarray(e_mode, dtype=np.float64)
    # Left swing (em[...,0]==1) -> Right foot is stance; Right swing or DS-stop -> Left foot is reference F_stance.
    right_is_stance = em[..., 0] > 0.5
    p_st = np.where(right_is_stance[..., None], fk["right_sole_pos"], fk["left_sole_pos"])
    psi_st = np.where(right_is_stance, fk["right_yaw"], fk["left_yaw"])

    is_ds = em[..., 2] > 0.5
    phi_eff = np.where(is_ds, 1.0, np.clip(np.asarray(phi, dtype=np.float64), 0.0, 1.0))
    t_rem = np.where(is_ds, 0.0, (1.0 - phi_eff) * np.asarray(t_step, dtype=np.float64))

    dp1, dpsi1 = world_to_frame_np(p1_w, psi1_w, p_st, psi_st)
    dp2, dpsi2 = world_to_frame_np(p2_w, psi2_w, p1_w, psi1_w)
    u1 = np.concatenate([dp1, np.cos(dpsi1)[..., None], np.sin(dpsi1)[..., None]], axis=-1)

    sf2 = np.where(is_ds, 1.0, np.asarray(stop_flag_2, dtype=np.float64))
    u2_dyn = np.concatenate([dp2, np.cos(dpsi2)[..., None], np.sin(dpsi2)[..., None], sf2[..., None]], axis=-1)
    u2_ds = np.broadcast_to(np.array([0.0, 0.24, 0.0, 1.0, 0.0, 1.0], dtype=np.float64), u2_dyn.shape)
    u2 = np.where(is_ds[..., None], u2_ds, u2_dyn)

    timing = np.stack([np.sin(math.pi * phi_eff), np.cos(math.pi * phi_eff), t_rem], axis=-1)
    return np.concatenate([em, u1, timing, u2], axis=-1)


# ------------------------------------------------------------------ Dorsal IMU & StanceStateEstimator
@dataclass
class FootImuReading:
    """Single 1 kHz 6-axis dorsal-foot MEMS IMU sample in ``ankle_roll_link`` frame."""

    gyro: np.ndarray       # (3,) angular velocity [rad/s]
    acc: np.ndarray        # (3,) proper acceleration [m/s^2] ([0, 0, +9.81] at flat rest)
    timestamp_ns: int = 0
    seq: int = 0
    valid: bool = True
    t_rx: float | None = None

    @classmethod
    def from_any(cls, obj: Any) -> FootImuReading | None:
        if obj is None:
            return None
        if isinstance(obj, cls):
            return obj
        # Structured numpy scalar / 1-element array from g1_bridge_io FOOT_IMU_DTYPE
        if isinstance(obj, np.ndarray) and obj.dtype.names is not None:
            rec = obj[0] if obj.ndim > 0 else obj
            return cls(
                gyro=np.asarray(rec["gyro"], dtype=np.float64).reshape(3),
                acc=np.asarray(rec["acc"], dtype=np.float64).reshape(3),
                timestamp_ns=int(rec["timestamp_ns"]),
                seq=int(rec["seq"]),
                valid=bool(rec["valid"]) and int(rec["seq"]) > 0,
                t_rx=float(rec["t_rx"]) if "t_rx" in obj.dtype.names else None,
            )
        if isinstance(obj, np.void) and obj.dtype.names is not None:
            return cls(
                gyro=np.asarray(obj["gyro"], dtype=np.float64).reshape(3),
                acc=np.asarray(obj["acc"], dtype=np.float64).reshape(3),
                timestamp_ns=int(obj["timestamp_ns"]),
                seq=int(obj["seq"]),
                valid=bool(obj["valid"]) and int(obj["seq"]) > 0,
                t_rx=float(obj["t_rx"]) if "t_rx" in obj.dtype.names else None,
            )
        if isinstance(obj, dict):
            return cls(
                gyro=np.asarray(obj["gyro"], dtype=np.float64).reshape(3),
                acc=np.asarray(obj["acc"], dtype=np.float64).reshape(3),
                timestamp_ns=int(obj.get("timestamp_ns", 0)),
                seq=int(obj.get("seq", 1)),
                valid=bool(obj.get("valid", True)),
                t_rx=None if obj.get("t_rx") is None else float(obj["t_rx"]),
            )
        if isinstance(obj, (tuple, list)) and len(obj) >= 2:
            valid = bool(obj[2]) if len(obj) >= 3 else True
            return cls(
                gyro=np.asarray(obj[0], dtype=np.float64).reshape(3),
                acc=np.asarray(obj[1], dtype=np.float64).reshape(3),
                seq=1,
                valid=valid,
            )
        raise TypeError(f"Unsupported dorsal foot IMU input type: {type(obj)!r}")


@dataclass
class StanceEstimatorCfg:
    zupt_gyro_max: float = ZUPT_GYRO_MAX
    zupt_acc_tol: float = ZUPT_ACC_TOL
    load_gate_fz: float = LOAD_GATE_FZ_MIN
    knee_singularity_rad: float = KNEE_SINGULARITY_RAD
    jacobian_reg_base: float = 1e-7
    jacobian_reg_sing: float = 5e-4
    momentum_ko: float = 60.0
    hp_cutoff_hz: float = 25.0
    impact_decay_tau: float = 0.035
    foot_imu_timeout_s: float = 0.025
    slip_gyro_deadzone: float = ZUPT_GYRO_MAX
    com_vel_fusion_bw: float = 25.0
    stand_pelvis_z: float = STAND_PELVIS_Z
    contact_prob_on: float = 0.65
    contact_prob_off: float = 0.35
    log_odds_decay_ref: float = 0.88
    log_odds_ref_dt: float = 0.02
    z_ground: float = 0.0
    z_odom_leak: float = 0.85
    z_odom_max_dev: float = 0.50
    pose_ring_capacity: int = 128
    pose_ring_min_dt: float = 0.02
    pose_ring_max_age_s: float = 1.5


@dataclass
class StanceEstimate:
    contact_prob: np.ndarray        # (2,) in [0, 1] [left, right]
    contact_state: np.ndarray       # (2,) bool [left, right]
    stance_foot: int                # 0 = left, 1 = right
    is_double_support: bool
    fz_est: np.ndarray              # (2,) vertical GRF [N] [left, right]
    grf_est: np.ndarray             # (2, 3) 3D GRF [N] in gravity-leveled frame
    zupt: np.ndarray                # (2,) bool [left, right]
    foot_impact_hp: np.ndarray      # (2,) high-pass dorsal accel envelope [m/s^2]
    dorsal_imu_active: np.ndarray   # (2,) bool [left, right] (False -> auto Mode A fallback)
    r_tilt_foot: np.ndarray         # (2, 3, 3) horizon-leveling rotation per foot
    r_tilt_stance: np.ndarray       # (3, 3) active stance foot horizon-leveling rotation
    dpsi_slip: float                # [rad] integrated yaw slip on active stance foot
    swing_pos_in_stance: np.ndarray  # (3,) current swing sole center in F_stance
    swing_yaw_in_stance: float       # [rad] current swing heading yaw in F_stance
    swing_vel_in_stance: np.ndarray  # (3,) current swing sole velocity in F_stance
    stance_pos_odom: np.ndarray      # (3,) active stance sole center in continuous local odometry
    stance_yaw_odom: float           # [rad] active stance heading yaw in continuous local odometry
    left_sole_pos_odom: np.ndarray   # (3,)
    right_sole_pos_odom: np.ndarray  # (3,)
    left_yaw_odom: float
    right_yaw_odom: float
    com_pos_in_stance: np.ndarray    # (3,) CoM in F_stance
    com_vel_in_stance: np.ndarray    # (3,) fused CoM linear velocity in F_stance
    xi_dcm_in_stance: np.ndarray     # (2,) DCM capture point p_CoM_xy + v_CoM_xy / omega_0 in F_stance
    com_pos_odom: np.ndarray         # (3,) CoM in local odometry frame
    com_vel_odom: np.ndarray         # (3,) CoM velocity in local odometry frame
    xi_dcm_odom: np.ndarray          # (2,) DCM capture point in local odometry frame
    last_step_delta_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    last_step_delta_yaw: float = 0.0
    stance_switched: bool = False
    base_pos_odom: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    base_yaw_odom: float = 0.0


class _FootDorsalTracker:
    """Per-foot 1 kHz dorsal MEMS IMU signal processor (HP impact, ZUPT, gravity-up complementary filter)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.last_seq: int = 0
        self.last_timestamp_ns: int = 0
        self.last_t_rx: float = -1e9
        self.valid: bool = False
        self.gyro: np.ndarray = np.zeros(3, dtype=np.float64)
        self.acc: np.ndarray = np.array([0.0, 0.0, GRAVITY], dtype=np.float64)
        self.acc_lp: np.ndarray = np.array([0.0, 0.0, GRAVITY], dtype=np.float64)
        self.impact_env: float = 0.0
        self.zupt: bool = False
        self.u_up_body: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def ingest(
        self,
        gyro: np.ndarray,
        acc: np.ndarray,
        cfg: StanceEstimatorCfg,
        *,
        dt: float = 0.001,
        t_rx: float = 0.0,
        timestamp_ns: int = 0,
        seq: int = 1,
        valid: bool = True,
    ) -> float:
        """Process one 1 kHz dorsal IMU sample and return world-vertical angular velocity ``omega_z_w`` [rad/s]."""
        self.valid = bool(valid) and np.all(np.isfinite(gyro)) and np.all(np.isfinite(acc))
        if not self.valid:
            self.zupt = False
            return 0.0

        if self.initialized and timestamp_ns > self.last_timestamp_ns > 0:
            raw_gap = (timestamp_ns - self.last_timestamp_ns) * 1e-9
            # Guard against multi-packet UDP gaps: fall back to nominal dt if timestamp jumps > 5x nominal dt.
            dt_eff = float(np.clip(raw_gap, 1e-4, 0.05)) if raw_gap <= max(5.0 * dt, 0.01) else float(np.clip(dt, 1e-4, 0.05))
        else:
            dt_eff = float(np.clip(dt, 1e-4, 0.05))

        self.last_seq = int(seq)
        self.last_timestamp_ns = int(timestamp_ns)
        self.last_t_rx = float(t_rx)
        self.gyro = np.asarray(gyro, dtype=np.float64).reshape(3)
        self.acc = np.asarray(acc, dtype=np.float64).reshape(3)

        acc_norm = float(np.linalg.norm(self.acc))
        gyro_norm = float(np.linalg.norm(self.gyro))
        self.zupt = (gyro_norm < cfg.zupt_gyro_max) and (abs(acc_norm - GRAVITY) < cfg.zupt_acc_tol)

        if not self.initialized:
            self.acc_lp = self.acc.copy()
            if acc_norm > 1.0:
                u0 = self.acc / acc_norm
                if u0[2] > -0.2:
                    self.u_up_body = u0
            self.initialized = True
            self.impact_env = 0.0
        else:
            rc = 1.0 / (2.0 * math.pi * max(cfg.hp_cutoff_hz, 1.0))
            beta_lp = dt_eff / (rc + dt_eff)
            hp_norm = float(np.linalg.norm(self.acc - self.acc_lp))
            self.acc_lp = (1.0 - beta_lp) * self.acc_lp + beta_lp * self.acc
            decay = math.exp(-dt_eff / max(cfg.impact_decay_tau, 1e-3))
            self.impact_env = max(hp_norm, self.impact_env * decay)

            # Gyro propagation of world-up vector in foot frame: du/dt = -omega x u
            u_pred = self.u_up_body - np.cross(self.gyro, self.u_up_body) * dt_eff
            un = float(np.linalg.norm(u_pred))
            u_pred = u_pred / max(un, 1e-8)
            if acc_norm > 1.0:
                u_acc = self.acc / acc_norm
                if self.zupt:
                    gain = 1.0 - math.exp(-40.0 * dt_eff)
                    u_pred = (1.0 - gain) * u_pred + gain * u_acc
                elif abs(acc_norm - GRAVITY) < 1.5:
                    gain = 1.0 - math.exp(-2.0 * dt_eff)
                    u_pred = (1.0 - gain) * u_pred + gain * u_acc
                u_pred = u_pred / max(float(np.linalg.norm(u_pred)), 1e-8)
            self.u_up_body = u_pred

        return float(np.dot(self.gyro, self.u_up_body))


class StanceStateEstimator:
    """Pluggable G1 stance/contact, ground-tilt, yaw-slip, and DCM capture-point estimator."""

    def __init__(self, cfg: StanceEstimatorCfg | None = None) -> None:
        self.cfg = cfg or StanceEstimatorCfg()
        self._omega_0 = math.sqrt(GRAVITY / max(self.cfg.stand_pelvis_z, 0.2))
        self._dorsal = [_FootDorsalTracker(), _FootDorsalTracker()]
        self.reset()

    def reset(
        self,
        stance_foot: int = FOOT_LEFT,
        stance_pos_xy: tuple[float, float] = (0.0, 0.0),
        stance_yaw: float = 0.0,
    ) -> None:
        self._clock: float = time.monotonic()
        self._using_explicit_clock: bool = False
        self.stance_foot: int = _parse_foot_id(stance_foot)
        self.stance_pos_odom: np.ndarray = np.array(
            [stance_pos_xy[0], stance_pos_xy[1], self.cfg.z_ground], dtype=np.float64
        )
        self.stance_yaw_odom: float = float(stance_yaw)
        self.dpsi_slip: float = 0.0

        self._log_odds: np.ndarray = np.array([1.5, 1.5], dtype=np.float64)
        self._contact_state: np.ndarray = np.array([True, True], dtype=bool)
        self._tau_ext_hat: np.ndarray = np.zeros(12, dtype=np.float64)
        self._prev_mom: list[float] | None = None
        self._grf_est: np.ndarray = np.zeros((2, 3), dtype=np.float64)
        self._fz_est: np.ndarray = np.zeros(2, dtype=np.float64)
        self._pelvis_acc_lp: float = GRAVITY

        self._com_vel_in_stance: np.ndarray = np.zeros(3, dtype=np.float64)
        self._vel_initialized: bool = False
        self._last_step_delta_xy: np.ndarray = np.zeros(2, dtype=np.float64)
        self._last_step_delta_yaw: float = 0.0
        self._pending_forced_switch: bool = False
        self._last_estimate: StanceEstimate | None = None
        self._reset_pose_ring()
        for tracker in self._dorsal:
            tracker.reset()

    def _reset_pose_ring(self) -> None:
        """Initialize or clear the 50 Hz downsampled base-odometry SE(2) ring buffer."""
        cap = max(1, int(self.cfg.pose_ring_capacity))
        self._pose_ring_t: np.ndarray = np.zeros(cap, dtype=np.float64)
        self._pose_ring_x: np.ndarray = np.zeros(cap, dtype=np.float64)
        self._pose_ring_y: np.ndarray = np.zeros(cap, dtype=np.float64)
        self._pose_ring_yaw: np.ndarray = np.zeros(cap, dtype=np.float64)
        self._pose_ring_head: int = 0
        self._pose_ring_count: int = 0
        self._pose_ring_last_t: float = -1e18

    def _update_odom_z(self, z_prev: float, dz: float) -> float:
        """Leaky symmetric Z odometry update avoiding the ``max(0, z)`` upward drift ratchet."""
        z_g = float(self.cfg.z_ground)
        leak = float(self.cfg.z_odom_leak)
        max_dev = float(self.cfg.z_odom_max_dev)
        z_rel = leak * ((z_prev - z_g) + dz)
        if z_rel > max_dev:
            z_rel = max_dev
        elif z_rel < -max_dev:
            z_rel = -max_dev
        return z_g + z_rel

    def _apply_stance_switch_odom(
        self,
        new_foot: int,
        dp_old_to_new: tuple[float, float, float] | np.ndarray,
        dpsi_old_to_new: float,
    ) -> None:
        """Re-anchor local odometry and CoM velocity onto ``new_foot`` and reset yaw slip."""
        dpx, dpy, dpz = float(dp_old_to_new[0]), float(dp_old_to_new[1]), float(dp_old_to_new[2])
        c_sl, s_sl = math.cos(self.dpsi_slip), math.sin(self.dpsi_slip)
        self._last_step_delta_xy = np.array(
            [c_sl * dpx - s_sl * dpy, s_sl * dpx + c_sl * dpy],
            dtype=np.float64,
        )
        raw_delta_yaw = self.dpsi_slip + float(dpsi_old_to_new)
        self._last_step_delta_yaw = math.atan2(math.sin(raw_delta_yaw), math.cos(raw_delta_yaw))
        raw_old = self.stance_yaw_odom + self.dpsi_slip
        eff_yaw_old = math.atan2(math.sin(raw_old), math.cos(raw_old))
        c_o, s_o = math.cos(eff_yaw_old), math.sin(eff_yaw_old)
        self.stance_pos_odom = np.array(
            [
                float(self.stance_pos_odom[0]) + c_o * dpx - s_o * dpy,
                float(self.stance_pos_odom[1]) + s_o * dpx + c_o * dpy,
                self._update_odom_z(float(self.stance_pos_odom[2]), dpz),
            ],
            dtype=np.float64,
        )
        c_d, s_d = math.cos(dpsi_old_to_new), math.sin(dpsi_old_to_new)
        vx_old = float(self._com_vel_in_stance[0])
        vy_old = float(self._com_vel_in_stance[1])
        vz_old = float(self._com_vel_in_stance[2])
        self._com_vel_in_stance = np.array(
            [c_d * vx_old + s_d * vy_old, -s_d * vx_old + c_d * vy_old, vz_old],
            dtype=np.float64,
        )
        self.stance_foot = int(new_foot)
        raw_new = eff_yaw_old + dpsi_old_to_new
        self.stance_yaw_odom = math.atan2(math.sin(raw_new), math.cos(raw_new))
        self.dpsi_slip = 0.0

    def force_stance_foot(self, foot: int | str) -> None:
        """Explicitly promote ``foot`` (``0``/``1`` or ``'L'``/``'R'``) to active load-bearing stance.

        Sets ``_contact_state[foot] = True``, boosts ``_log_odds[foot]`` to strong positive contact
        confidence so a subsequent ``update(dt)`` will not immediately clear it back to ``False``,
        switches ``stance_foot``, resets yaw slip, and cleanly re-anchors odometry.
        """
        f_new = _parse_foot_id(foot)
        f_other = FOOT_RIGHT if f_new == FOOT_LEFT else FOOT_LEFT
        self._contact_state[f_new] = True
        self._log_odds[f_new] = 6.0

        if f_new != self.stance_foot:
            self._contact_state[f_other] = False
            if float(self._log_odds[f_other]) > -1.5:
                self._log_odds[f_other] = -1.5
            if self._last_estimate is not None:
                self._apply_stance_switch_odom(
                    f_new,
                    self._last_estimate.swing_pos_in_stance,
                    float(self._last_estimate.swing_yaw_in_stance),
                )
            else:
                self._last_step_delta_xy = np.zeros(2, dtype=np.float64)
                self._last_step_delta_yaw = 0.0
                self.stance_foot = f_new
                self.dpsi_slip = 0.0
            self._pending_forced_switch = True

        if self._last_estimate is not None:
            prob = 1.0 / (1.0 + np.exp(-self._log_odds))
            self._last_estimate.stance_foot = self.stance_foot
            self._last_estimate.contact_state = self._contact_state.copy()
            self._last_estimate.contact_prob = prob
            self._last_estimate.is_double_support = bool(self._contact_state[0] and self._contact_state[1])
            self._last_estimate.stance_pos_odom = self.stance_pos_odom.copy()
            self._last_estimate.stance_yaw_odom = float(self.stance_yaw_odom)
            self._last_estimate.dpsi_slip = 0.0
            if self._pending_forced_switch:
                self._last_estimate.last_step_delta_xy = self._last_step_delta_xy.copy()
                self._last_estimate.last_step_delta_yaw = float(self._last_step_delta_yaw)
                self._last_estimate.stance_switched = True

    @property
    def omega_0(self) -> float:
        return self._omega_0

    @property
    def last_estimate(self) -> StanceEstimate | None:
        return self._last_estimate

    def lookup_base_pose(
        self,
        t_obs: float,
        *,
        t_now: float | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        """Look up SE(2) base odometry pose ``(base_pos_odom[2], base_yaw_odom, ok)`` at ``t_obs``."""
        t_obs_f = float(t_obs)
        if self._pose_ring_count == 0 or not math.isfinite(t_obs_f):
            return np.zeros(2, dtype=np.float64), 0.0, False
        if t_now is not None and not math.isfinite(float(t_now)):
            return np.zeros(2, dtype=np.float64), 0.0, False

        ring_t = self._pose_ring_t
        ring_x = self._pose_ring_x
        ring_y = self._pose_ring_y
        ring_yaw = self._pose_ring_yaw
        cap = ring_t.shape[0]
        count = self._pose_ring_count
        start = (self._pose_ring_head - count) % cap

        t_oldest = float(ring_t[start])
        t_latest = float(ring_t[(start + count - 1) % cap])
        t_ref = max(t_latest, self._clock if t_now is None else float(t_now))

        if (
            t_obs_f < t_oldest - 0.05
            or t_obs_f > t_ref + 0.10
            or (t_ref - t_obs_f) > (float(self.cfg.pose_ring_max_age_s) + 1e-6)
        ):
            return np.zeros(2, dtype=np.float64), 0.0, False

        if count == 1:
            return (
                np.array([float(ring_x[start]), float(ring_y[start])], dtype=np.float64),
                float(ring_yaw[start]),
                True,
            )

        t_q = float(np.clip(t_obs_f, t_oldest, t_latest))
        lo = 0
        hi = count - 1
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if float(ring_t[(start + mid) % cap]) <= t_q:
                lo = mid
            else:
                hi = mid

        i0 = (start + lo) % cap
        i1 = (start + hi) % cap
        t0 = float(ring_t[i0])
        t1 = float(ring_t[i1])
        dt = t1 - t0
        alpha = 0.0 if dt <= 1e-12 else min(1.0, max(0.0, (t_q - t0) / dt))

        x0 = float(ring_x[i0])
        y0 = float(ring_y[i0])
        x = x0 + alpha * (float(ring_x[i1]) - x0)
        y = y0 + alpha * (float(ring_y[i1]) - y0)

        yaw0 = float(ring_yaw[i0])
        yaw1 = float(ring_yaw[i1])
        dyaw = math.atan2(math.sin(yaw1 - yaw0), math.cos(yaw1 - yaw0))
        raw_yaw = yaw0 + alpha * dyaw
        yaw = math.atan2(math.sin(raw_yaw), math.cos(raw_yaw))
        return np.array([x, y], dtype=np.float64), float(yaw), True

    def reset_slip(self) -> None:
        self.dpsi_slip = 0.0

    def compensate_g_step(self, g_step: np.ndarray) -> np.ndarray:
        """Apply active stance yaw-slip counter-rotation ``u_1 <- R_z(-dpsi_slip) u_1`` to 17-D ``g_step``."""
        return compensate_u1_slip(g_step, self.dpsi_slip)

    def ingest_foot_imu(
        self,
        foot: int,
        gyro: np.ndarray,
        acc: np.ndarray,
        *,
        dt: float = 0.001,
        t_rx: float | None = None,
        timestamp_ns: int = 0,
        seq: int | None = None,
        valid: bool = True,
    ) -> None:
        """High-rate (1 kHz) dorsal-foot IMU update for ``foot`` (0=left, 1=right)."""
        if foot not in (FOOT_LEFT, FOOT_RIGHT):
            raise ValueError(f"foot must be 0 (left) or 1 (right), got {foot}")
        tracker = self._dorsal[foot]
        if t_rx is None:
            rx_time = self._clock if self._using_explicit_clock else time.monotonic()
        else:
            rx_time = float(t_rx)
        next_seq = (tracker.last_seq + 1) if seq is None else int(seq)
        dt_slip = float(np.clip(dt, 1e-4, 0.05))
        if tracker.initialized and timestamp_ns > tracker.last_timestamp_ns > 0:
            raw_gap = (timestamp_ns - tracker.last_timestamp_ns) * 1e-9
            if raw_gap <= max(5.0 * dt, 0.01):
                dt_slip = float(np.clip(raw_gap, 1e-4, 0.05))
        omega_z_w = tracker.ingest(
            gyro,
            acc,
            self.cfg,
            dt=dt,
            t_rx=rx_time,
            timestamp_ns=timestamp_ns,
            seq=next_seq,
            valid=valid,
        )
        if (
            valid
            and foot == self.stance_foot
            and self._fz_est[foot] > self.cfg.load_gate_fz
            and abs(omega_z_w) >= self.cfg.slip_gyro_deadzone
        ):
            self.dpsi_slip = float(wrap_to_pi_np(self.dpsi_slip + omega_z_w * dt_slip))

    def _estimate_grf_from_fk(
        self,
        q_leg: list[float],
        dq_leg: list[float],
        tau_leg: list[float],
        g_leg: list[float],
        j_l_rows: tuple[list[float], list[float], list[float]],
        j_r_rows: tuple[list[float], list[float], list[float]],
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """500 Hz Generalized Momentum external torque observer -> regularized 3D GRF ``(2, 3)``."""
        iner = _LEG_EFF_INERTIA_12_T
        mom = [iner[i] * dq_leg[i] for i in range(12)]
        tau_ext = self._tau_ext_hat
        if self._prev_mom is None or dt <= 0.0:
            for i in range(12):
                tau_ext[i] = g_leg[i] - tau_leg[i]
        else:
            alpha = math.exp(-self.cfg.momentum_ko * dt)
            one_m_a = 1.0 - alpha
            inv_dt = 1.0 / (max(1e-05, dt))
            pm = self._prev_mom
            for i in range(12):
                dmom_dt = (mom[i] - pm[i]) * inv_dt
                tau_ext[i] = alpha * float(tau_ext[i]) + one_m_a * (dmom_dt + (g_leg[i] - tau_leg[i]))
        self._prev_mom = mom

        grf = np.empty((2, 3), dtype=np.float64)
        sing_rad = self.cfg.knee_singularity_rad
        inv_sing = 1.0 / (max(0.0001, sing_rad))
        reg_base = self.cfg.jacobian_reg_base
        reg_sing = self.cfg.jacobian_reg_sing

        for f, j_rows, off, q_knee in (
            (0, j_l_rows, 0, q_leg[3]),
            (1, j_r_rows, 6, q_leg[9]),
        ):
            r0, r1, r2 = j_rows
            deficit = (sing_rad - q_knee) * inv_sing if q_knee < sing_rad else 0.0
            lam = reg_base + reg_sing * (deficit * deficit)
            a00 = lam; a01 = 0.0; a02 = 0.0; a11 = lam; a12 = 0.0; a22 = lam
            b0 = 0.0; b1 = 0.0; b2 = 0.0
            for k in range(6):
                x0 = r0[k]; x1 = r1[k]; x2 = r2[k]
                tk = float(tau_ext[off + k])
                a00 += x0 * x0; a01 += x0 * x1; a02 += x0 * x2
                a11 += x1 * x1; a12 += x1 * x2; a22 += x2 * x2
                b0 += x0 * tk; b1 += x1 * tk; b2 += x2 * tk
            fx, fy, fz_v = _solve_3x3_sym_spd(a00, a01, a02, a11, a12, a22, b0, b1, b2)
            grf[f, 0] = fx
            grf[f, 1] = fy
            grf[f, 2] = fz_v
        return grf, grf[:, 2].copy()

    def _estimate_grf(
        self,
        q_leg: np.ndarray,
        dq_leg: np.ndarray,
        tau_leg: np.ndarray,
        quat_tilt_pelvis: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Backward-compatible wrapper around single-pass ``_estimate_grf_from_fk``."""
        ql = [float(x) for x in np.asarray(q_leg, dtype=np.float64).reshape(-1)[:12]]
        dql = [float(x) for x in np.asarray(dq_leg, dtype=np.float64).reshape(-1)[:12]]
        tl = [float(x) for x in np.asarray(tau_leg, dtype=np.float64).reshape(-1)[:12]]
        q29 = ql + list(_DEFAULT_JOINT_POS_29_T[12:])
        dq29 = dql + [0.0] * 17
        qt = quat_normalize_np(np.asarray(quat_tilt_pelvis, dtype=np.float64).reshape(4))
        rt = _quat_to_rot9(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]))
        g_leg, jl, jr, *_ = _fast_single_fk_30(q29, dq29, 0.0, 0.0, 0.0, rt)
        return self._estimate_grf_from_fk(ql, dql, tl, g_leg, jl, jr, dt)

    def _mode_to_index(self, mode: int | str | np.ndarray | None) -> int | None:
        if mode is None:
            return None
        if isinstance(mode, (int, np.integer)):
            return int(mode)
        if isinstance(mode, str):
            m = mode.lower().replace("-", "_")
            if m in ("l_swing", "left_swing", "l"):
                return MODE_L_SWING
            if m in ("r_swing", "right_swing", "r"):
                return MODE_R_SWING
            if m in ("ds_stop", "ds", "stop", "double_support"):
                return MODE_DS_STOP
            return None
        arr = np.asarray(mode, dtype=np.float64).reshape(-1)
        if arr.size >= 3:
            return int(np.argmax(arr[:3]))
        return None

    def update(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        tau_est: np.ndarray | None = None,
        quat_wxyz: np.ndarray = _DEFAULT_UNIT_QUAT,
        gyro_b: np.ndarray = _DEFAULT_ZERO_GYRO,
        acc_b: np.ndarray = _DEFAULT_REST_ACC,
        *,
        dt: float = 0.002,
        t_now: float | None = None,
        mode: int | str | np.ndarray | None = None,
        phi: float | None = None,
        q_target: np.ndarray | None = None,
        kp_leg: np.ndarray | None = None,
        kd_leg: np.ndarray | None = None,
        left_foot_imu: Any = None,
        right_foot_imu: Any = None,
        allow_stance_switch: bool = True,
    ) -> StanceEstimate:
        """Run one estimator step (500 Hz in bridge/runner or 50 Hz in DeployCore)."""
        dt_eff = float(dt)
        if dt_eff < 1e-4:
            dt_eff = 1e-4
        elif dt_eff > 0.1:
            dt_eff = 0.1

        if t_now is None:
            now_s = time.monotonic()
            self._clock = now_s
            self._using_explicit_clock = False
        else:
            now_s = float(t_now)
            self._clock = now_s
            self._using_explicit_clock = True

        q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        dq_arr = np.asarray(dq, dtype=np.float64).reshape(-1)
        nq_in = q_arr.size
        ndq_in = dq_arr.size
        if nq_in < 12 or ndq_in < 12:
            raise ValueError(f"q and dq must have at least 12 leg elements, got {nq_in} and {ndq_in}")

        q_list = q_arr.tolist()
        dq_list = dq_arr.tolist()
        if nq_in >= 29:
            q_full_l = q_list[:29]
        else:
            q_full_l = q_list + list(_DEFAULT_JOINT_POS_29_T[nq_in:])
        if ndq_in >= 29:
            dq_full_l = dq_list[:29]
        else:
            dq_full_l = dq_list + [0.0] * (29 - ndq_in)
        q_leg_l = q_full_l[:12]
        dq_leg_l = dq_full_l[:12]

        qp_raw = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
        qw, qx, qy, qz = float(qp_raw[0]), float(qp_raw[1]), float(qp_raw[2]), float(qp_raw[3])
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if qn > 1e-8:
            inv_qn = 1.0 / qn
            qw *= inv_qn; qx *= inv_qn; qy *= inv_qn; qz *= inv_qn
        else:
            qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0

        gp_raw = np.asarray(gyro_b, dtype=np.float64).reshape(-1)
        gx, gy, gz = float(gp_raw[0]), float(gp_raw[1]), float(gp_raw[2])
        ap_raw = np.asarray(acc_b, dtype=np.float64).reshape(-1)
        ax_p, ay_p, az_p = float(ap_raw[0]), float(ap_raw[1]), float(ap_raw[2])

        # Tilt-only pelvis rotation matrix R_tilt_p = R_z(-psi_p) @ R(quat_p) (exact, yaw stripped).
        psi_p = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        hp = -0.5 * psi_p
        ch, sh = math.cos(hp), math.sin(hp)
        # q_tilt = [ch, 0, 0, sh] * [qw, qx, qy, qz]
        rt = _quat_to_rot9(
            ch * qw - sh * qz,
            ch * qx - sh * qy,
            ch * qy + sh * qx,
            ch * qz + sh * qw,
        )

        # Single consolidated 30-body scalar FK pass (pelvis frame) + leg gravity torques & tilted Jacobians.
        (
            g_leg,
            j_l_rows,
            j_r_rows,
            p_l_b,
            v_l_b,
            r_l_b,
            p_r_b,
            v_r_b,
            r_r_b,
            com_pos_b,
            com_vel_b0,
        ) = _fast_single_fk_30(q_full_l, dq_full_l, gx, gy, gz, rt)

        # 1. Generalized momentum / tau_est (+ PD fallback) vertical GRF observer.
        if tau_est is not None:
            tau_leg_l = np.asarray(tau_est, dtype=np.float64).reshape(-1)[:12].tolist()
        elif q_target is not None:
            qt_leg = np.asarray(q_target, dtype=np.float64).reshape(-1)[:12]
            kp = DEFAULT_LEG_KP_12 if kp_leg is None else np.asarray(kp_leg, dtype=np.float64).reshape(-1)[:12]
            kd = DEFAULT_LEG_KD_12 if kd_leg is None else np.asarray(kd_leg, dtype=np.float64).reshape(-1)[:12]
            tau_leg_l = (kp * (qt_leg - q_arr[:12]) - kd * dq_arr[:12]).tolist()
        else:
            tau_leg_l = [0.0] * 12

        self._grf_est, self._fz_est = self._estimate_grf_from_fk(
            q_leg_l, dq_leg_l, tau_leg_l, g_leg, j_l_rows, j_r_rows, dt_eff
        )

        # 2. Ingest optional left/right dorsal-foot IMU samples (if newly arrived or passed directly).
        for f, raw_imu in ((FOOT_LEFT, left_foot_imu), (FOOT_RIGHT, right_foot_imu)):
            sample = FootImuReading.from_any(raw_imu)
            if sample is None:
                continue
            tracker = self._dorsal[f]
            if not sample.valid:
                tracker.valid = False
                tracker.zupt = False
                continue
            # Skip duplicate bridge shm snapshot when seq has not incremented (unless seq==0/1 direct test call).
            is_bridge_dup = sample.t_rx is not None and sample.seq == tracker.last_seq and tracker.initialized
            if not is_bridge_dup:
                rx_t = now_s if sample.t_rx is None else float(sample.t_rx)
                self.ingest_foot_imu(
                    f,
                    sample.gyro,
                    sample.acc,
                    dt=dt_eff,
                    t_rx=rx_t,
                    timestamp_ns=sample.timestamp_ns,
                    seq=sample.seq if sample.seq > 0 else tracker.last_seq + 1,
                    valid=sample.valid,
                )

        timeout_s = float(self.cfg.foot_imu_timeout_s)
        t0_d, t1_d = self._dorsal[0], self._dorsal[1]
        dt0 = now_s - t0_d.last_t_rx
        dt1 = now_s - t1_d.last_t_rx
        da0 = bool(t0_d.initialized and t0_d.valid and (0.0 <= dt0 <= timeout_s))
        da1 = bool(t1_d.initialized and t1_d.valid and (0.0 <= dt1 <= timeout_s))
        dorsal_active = np.array([da0, da1], dtype=bool)

        # 3. Relative tilted foot heights and pelvis vertical proper-acceleration high-pass (reusing FK).
        rt20, rt21, rt22 = rt[6], rt[7], rt[8]
        z_l = rt20 * p_l_b[0] + rt21 * p_l_b[1] + rt22 * p_l_b[2]
        z_r = rt20 * p_r_b[0] + rt21 * p_r_b[1] + rt22 * p_r_b[2]
        z_min = min(z_r, z_l)
        rel_z = (z_l - z_min, z_r - z_min)

        pelvis_az = rt20 * ax_p + rt21 * ay_p + rt22 * az_p
        beta_paz = dt_eff / (0.04 + dt_eff)
        self._pelvis_acc_lp = (1.0 - beta_paz) * self._pelvis_acc_lp + beta_paz * pelvis_az
        pelvis_impact = pelvis_az - self._pelvis_acc_lp
        pelvis_impact = max(pelvis_impact, 0.0)

        mode_idx = self._mode_to_index(mode)

        # 4. Rate-invariant (exponentially dt-scaled) log-odds Bayes contact filter per foot.
        ref_decay = float(self.cfg.log_odds_decay_ref)
        ref_dt = max(float(self.cfg.log_odds_ref_dt), 1e-5)
        decay = ref_decay ** (dt_eff / ref_dt)
        one_m_ref = max(1.0 - ref_decay, 1e-6)
        rate_scale = (1.0 - decay) / one_m_ref
        load_gate = float(self.cfg.load_gate_fz)
        for f in (FOOT_LEFT, FOOT_RIGHT):
            fz = float(self._fz_est[f])
            load_ok = fz > load_gate
            # Load log-likelihood: strongly negative near 0 N (rejects hoist & unloaded air), positive > 45 N.
            llr = (fz - load_gate) / 22.0
            if llr < -2.4:
                llr = -2.4
            elif llr > 2.8:
                llr = 2.8

            if da0 if f == FOOT_LEFT else da1:
                tr = self._dorsal[f]
                if tr.zupt and load_ok:
                    llr += 2.6  # ZUPT + load-bearing confirmation
                elif tr.zupt and not load_ok:
                    llr -= 1.2  # Stationary in air (hoist) -> NOT in ground contact!
                elif not tr.zupt and not load_ok:
                    llr -= 1.8  # Moving in swing with no load
                # High-pass impact edge STRICTLY gated by load_ok (rejects mid-swing toe-scuffs with F_z <= 45 N!).
                if load_ok and tr.impact_env > 6.0:
                    llr += min(1.8, 0.12 * tr.impact_env)
            else:
                # Mode A zero-hardware kinematic + pelvis IMU cues.
                if rel_z[f] > 0.025 and not load_ok:
                    llr -= 2.0
                elif rel_z[f] < 0.008 and load_ok:
                    llr += 1.4
                if load_ok and pelvis_impact > 3.0:
                    llr += min(1.0, 0.10 * pelvis_impact)

            # Mild phase prior when walking command mode & phi are provided.
            if mode_idx is not None and phi is not None:
                phi_c = float(phi)
                if phi_c < 0.0:
                    phi_c = 0.0
                elif phi_c > 1.0:
                    phi_c = 1.0
                is_scheduled_swing = (mode_idx == MODE_L_SWING and f == FOOT_LEFT) or (
                    mode_idx == MODE_R_SWING and f == FOOT_RIGHT
                )
                if mode_idx == MODE_DS_STOP:
                    llr += 0.4 if load_ok else -0.2
                elif is_scheduled_swing:
                    if phi_c < 0.75 and not load_ok:
                        llr -= 0.8
                    elif phi_c > 0.85 and load_ok:
                        llr += 0.6
                else:
                    if load_ok:
                        llr += 0.6

            # Leaky log-odds integration bounded in [-6, +6] -> p_c in [0.0025, 0.9975].
            lo_new = decay * float(self._log_odds[f]) + rate_scale * llr
            if lo_new < -6.0:
                lo_new = -6.0
            elif lo_new > 6.0:
                lo_new = 6.0
            self._log_odds[f] = lo_new

        cp0 = 1.0 / (1.0 + math.exp(-float(self._log_odds[0])))
        cp1 = 1.0 / (1.0 + math.exp(-float(self._log_odds[1])))
        contact_prob = np.array([cp0, cp1], dtype=np.float64)
        for f, cp in ((FOOT_LEFT, cp0), (FOOT_RIGHT, cp1)):
            if self._contact_state[f]:
                if cp < self.cfg.contact_prob_off:
                    self._contact_state[f] = False
            else:
                if cp > self.cfg.contact_prob_on and float(self._fz_est[f]) > load_gate:
                    self._contact_state[f] = True

        # 5. Horizon-leveling matrix R_tilt_foot per foot (Mode B dorsal IMU vs Mode A pelvis IMU + FK).
        if da0:
            u0 = t0_d.u_up_body
            rt_f0 = _tilt_rot9_from_up(float(u0[0]), float(u0[1]), float(u0[2]))
        else:
            # u_up in ankle frame = R_l_b^T @ R_tilt_p^T @ [0, 0, 1] = R_l_b^T @ [rt20, rt21, rt22]
            rt_f0 = _tilt_rot9_from_up(
                r_l_b[0] * rt20 + r_l_b[3] * rt21 + r_l_b[6] * rt22,
                r_l_b[1] * rt20 + r_l_b[4] * rt21 + r_l_b[7] * rt22,
                r_l_b[2] * rt20 + r_l_b[5] * rt21 + r_l_b[8] * rt22,
            )
        if da1:
            u1 = t1_d.u_up_body
            rt_f1 = _tilt_rot9_from_up(float(u1[0]), float(u1[1]), float(u1[2]))
        else:
            rt_f1 = _tilt_rot9_from_up(
                r_r_b[0] * rt20 + r_r_b[3] * rt21 + r_r_b[6] * rt22,
                r_r_b[1] * rt20 + r_r_b[4] * rt21 + r_r_b[7] * rt22,
                r_r_b[2] * rt20 + r_r_b[5] * rt21 + r_r_b[8] * rt22,
            )
        rt_f_pair = (rt_f0, rt_f1)
        r_tilt_foot = np.array(
            [
                [[rt_f0[0], rt_f0[1], rt_f0[2]], [rt_f0[3], rt_f0[4], rt_f0[5]], [rt_f0[6], rt_f0[7], rt_f0[8]]],
                [[rt_f1[0], rt_f1[1], rt_f1[2]], [rt_f1[3], rt_f1[4], rt_f1[5]], [rt_f1[6], rt_f1[7], rt_f1[8]]],
            ],
            dtype=np.float64,
        )

        def _rel_in_foot_stance(st_foot: int):
            if st_foot == FOOT_LEFT:
                r_st, r_sw = r_l_b, r_r_b
                p_st, p_sw = p_l_b, p_r_b
                v_st, v_sw = v_l_b, v_r_b
            else:
                r_st, r_sw = r_r_b, r_l_b
                p_st, p_sw = p_r_b, p_l_b
                v_st, v_sw = v_r_b, v_l_b
            tf = rt_f_pair[st_foot]
            # R_pelvis_in_st = R_tilt_st @ R_st^T
            rp00 = tf[0] * r_st[0] + tf[1] * r_st[1] + tf[2] * r_st[2]
            rp01 = tf[0] * r_st[3] + tf[1] * r_st[4] + tf[2] * r_st[5]
            rp02 = tf[0] * r_st[6] + tf[1] * r_st[7] + tf[2] * r_st[8]
            rp10 = tf[3] * r_st[0] + tf[4] * r_st[1] + tf[5] * r_st[2]
            rp11 = tf[3] * r_st[3] + tf[4] * r_st[4] + tf[5] * r_st[5]
            rp12 = tf[3] * r_st[6] + tf[4] * r_st[7] + tf[5] * r_st[8]
            rp20 = tf[6] * r_st[0] + tf[7] * r_st[1] + tf[8] * r_st[2]
            rp21 = tf[6] * r_st[3] + tf[7] * r_st[4] + tf[8] * r_st[5]
            rp22 = tf[6] * r_st[6] + tf[7] * r_st[7] + tf[8] * r_st[8]

            dpx = p_sw[0] - p_st[0]; dpy = p_sw[1] - p_st[1]; dpz = p_sw[2] - p_st[2]
            dp_st = np.array(
                [
                    rp00 * dpx + rp01 * dpy + rp02 * dpz,
                    rp10 * dpx + rp11 * dpy + rp12 * dpz,
                    rp20 * dpx + rp21 * dpy + rp22 * dpz,
                ],
                dtype=np.float64,
            )
            # First column of R_sw_stance = R_pelvis_in_st @ R_sw[:, 0]
            sw_x0 = rp00 * r_sw[0] + rp01 * r_sw[3] + rp02 * r_sw[6]
            sw_y0 = rp10 * r_sw[0] + rp11 * r_sw[3] + rp12 * r_sw[6]
            dpsi_st = math.atan2(sw_y0, sw_x0)

            dvx = v_sw[0] - v_st[0]; dvy = v_sw[1] - v_st[1]; dvz = v_sw[2] - v_st[2]
            v_sw_st = np.array(
                [
                    rp00 * dvx + rp01 * dvy + rp02 * dvz,
                    rp10 * dvx + rp11 * dvy + rp12 * dvz,
                    rp20 * dvx + rp21 * dvy + rp22 * dvz,
                ],
                dtype=np.float64,
            )
            rp_t = (rp00, rp01, rp02, rp10, rp11, rp12, rp20, rp21, rp22)
            return dp_st, dpsi_st, v_sw_st, rp_t

        # 6. Stance-leg transition & local odometry propagation.
        other_foot = FOOT_RIGHT if self.stance_foot == FOOT_LEFT else FOOT_LEFT
        should_switch = False
        if allow_stance_switch:
            if mode_idx == MODE_DS_STOP and self.stance_foot != FOOT_LEFT and self._contact_state[FOOT_LEFT] or mode_idx == MODE_L_SWING and self.stance_foot != FOOT_RIGHT and self._contact_state[FOOT_RIGHT] or mode_idx == MODE_R_SWING and self.stance_foot != FOOT_LEFT and self._contact_state[FOOT_LEFT]:
                should_switch = True
            elif mode_idx is None:
                # Autonomous contact-driven switch: new foot confirmed load+contact while old foot unloads.
                other_da = da0 if other_foot == FOOT_LEFT else da1
                other_ready = bool(self._contact_state[other_foot]) and (
                    (not other_da) or self._dorsal[other_foot].zupt or float(self._fz_est[other_foot]) > 120.0
                )
                if other_ready and (
                    (not self._contact_state[self.stance_foot])
                    or float(self._fz_est[other_foot]) > float(self._fz_est[self.stance_foot]) + 80.0
                ):
                    should_switch = True

        if should_switch:
            dp_old_to_new, dpsi_old_to_new, _, _ = _rel_in_foot_stance(self.stance_foot)
            self._apply_stance_switch_odom(other_foot, dp_old_to_new, dpsi_old_to_new)
        switched_this_step = bool(should_switch or self._pending_forced_switch)
        self._pending_forced_switch = False

        swing_pos_st, swing_yaw_st, swing_vel_st, rp_t = _rel_in_foot_stance(self.stance_foot)
        r_tilt_st = r_tilt_foot[self.stance_foot]

        # 7. Exact 30-body kinematic-inertial CoM & DCM capture point estimator in F_stance (reusing single FK).
        p_st_b = p_l_b if self.stance_foot == FOOT_LEFT else p_r_b
        v_st_b = v_l_b if self.stance_foot == FOOT_LEFT else v_r_b
        rp00, rp01, rp02, rp10, rp11, rp12, rp20, rp21, rp22 = rp_t

        cx_b = com_pos_b[0] - p_st_b[0]
        cy_b = com_pos_b[1] - p_st_b[1]
        cz_b = com_pos_b[2] - p_st_b[2]
        com_pos_st = np.array(
            [
                rp00 * cx_b + rp01 * cy_b + rp02 * cz_b,
                rp10 * cx_b + rp11 * cy_b + rp12 * cz_b,
                rp20 * cx_b + rp21 * cy_b + rp22 * cz_b,
            ],
            dtype=np.float64,
        )
        # Shifting pelvis velocity by -v_st_b shifts every body velocity (hence CoM velocity) by -v_st_b.
        cvx_b = com_vel_b0[0] - v_st_b[0]
        cvy_b = com_vel_b0[1] - v_st_b[1]
        cvz_b = com_vel_b0[2] - v_st_b[2]
        cvx_k = rp00 * cvx_b + rp01 * cvy_b + rp02 * cvz_b
        cvy_k = rp10 * cvx_b + rp11 * cvy_b + rp12 * cvz_b
        cvz_k = rp20 * cvx_b + rp21 * cvy_b + rp22 * cvz_b

        # Inertial prediction from pelvis proper acceleration in F_stance + kinematic stance update:
        awx = rp00 * ax_p + rp01 * ay_p + rp02 * az_p
        awy = rp10 * ax_p + rp11 * ay_p + rp12 * az_p
        awz = rp20 * ax_p + rp21 * ay_p + rp22 * az_p - GRAVITY
        stance_conf = max(cp1, cp0)
        if not self._vel_initialized:
            self._com_vel_in_stance = np.array([cvx_k, cvy_k, cvz_k], dtype=np.float64)
            self._vel_initialized = True
        elif should_switch:
            # Avoid fusing discontinuous touchdown/impact kinematic differentiation spikes on the exact
            # stance-switch tick; propagate pre-switch velocity (rotated into the new stance frame) inertially.
            cv0 = self._com_vel_in_stance
            cv0[0] = float(cv0[0]) + awx * dt_eff
            cv0[1] = float(cv0[1]) + awy * dt_eff
            cv0[2] = float(cv0[2]) + awz * dt_eff
        else:
            kv = (1.0 - math.exp(-self.cfg.com_vel_fusion_bw * dt_eff)) * stance_conf
            omk = 1.0 - kv
            cv0 = self._com_vel_in_stance
            cv0[0] = omk * (float(cv0[0]) + awx * dt_eff) + kv * cvx_k
            cv0[1] = omk * (float(cv0[1]) + awy * dt_eff) + kv * cvy_k
            cv0[2] = omk * (float(cv0[2]) + awz * dt_eff) + kv * cvz_k

        inv_w0 = 1.0 / self._omega_0
        cv_x = float(self._com_vel_in_stance[0])
        cv_y = float(self._com_vel_in_stance[1])
        cv_z = float(self._com_vel_in_stance[2])
        xi_dcm_st = np.array(
            [float(com_pos_st[0]) + cv_x * inv_w0, float(com_pos_st[1]) + cv_y * inv_w0],
            dtype=np.float64,
        )

        # Map sole poses, CoM, and DCM to continuous local odometry frame (incorporating live yaw slip).
        raw_psi = self.stance_yaw_odom + self.dpsi_slip
        psi_st_live = math.atan2(math.sin(raw_psi), math.cos(raw_psi))
        c_st, s_st = math.cos(psi_st_live), math.sin(psi_st_live)
        spx = float(self.stance_pos_odom[0])
        spy = float(self.stance_pos_odom[1])
        spz = float(self.stance_pos_odom[2])

        swx, swy, swz = float(swing_pos_st[0]), float(swing_pos_st[1]), float(swing_pos_st[2])
        sw_pos_odom = np.array(
            [spx + c_st * swx - s_st * swy, spy + s_st * swx + c_st * swy, spz + swz],
            dtype=np.float64,
        )
        raw_sw_yaw = psi_st_live + swing_yaw_st
        sw_yaw_odom = math.atan2(math.sin(raw_sw_yaw), math.cos(raw_sw_yaw))
        if self.stance_foot == FOOT_LEFT:
            l_pos_odom, l_yaw_odom = self.stance_pos_odom.copy(), psi_st_live
            r_pos_odom, r_yaw_odom = sw_pos_odom, sw_yaw_odom
        else:
            r_pos_odom, r_yaw_odom = self.stance_pos_odom.copy(), psi_st_live
            l_pos_odom, l_yaw_odom = sw_pos_odom, sw_yaw_odom

        cpx_s, cpy_s, cpz_s = float(com_pos_st[0]), float(com_pos_st[1]), float(com_pos_st[2])
        com_pos_odom = np.array(
            [spx + c_st * cpx_s - s_st * cpy_s, spy + s_st * cpx_s + c_st * cpy_s, spz + cpz_s],
            dtype=np.float64,
        )
        com_vel_odom = np.array(
            [c_st * cv_x - s_st * cv_y, s_st * cv_x + c_st * cv_y, cv_z],
            dtype=np.float64,
        )
        xi_dcm_odom = np.array(
            [float(com_pos_odom[0]) + float(com_vel_odom[0]) * inv_w0, float(com_pos_odom[1]) + float(com_vel_odom[1]) * inv_w0],
            dtype=np.float64,
        )

        # Pelvis (base) SE(2) pose in continuous local odometry reusing rp_t and p_st_b (zero extra FK).
        ppx_s = -(rp00 * p_st_b[0] + rp01 * p_st_b[1] + rp02 * p_st_b[2])
        ppy_s = -(rp10 * p_st_b[0] + rp11 * p_st_b[1] + rp12 * p_st_b[2])
        base_pos_odom = np.array(
            [spx + c_st * ppx_s - s_st * ppy_s, spy + s_st * ppx_s + c_st * ppy_s],
            dtype=np.float64,
        )
        raw_base_yaw = psi_st_live + math.atan2(rp10, rp00)
        base_yaw_odom = math.atan2(math.sin(raw_base_yaw), math.cos(raw_base_yaw))

        if math.isfinite(now_s):
            if self._pose_ring_count > 0 and now_s < self._pose_ring_last_t - 1e-6:
                self._reset_pose_ring()
            if (
                self._pose_ring_count == 0
                or switched_this_step
                or (now_s - self._pose_ring_last_t) >= (self.cfg.pose_ring_min_dt - 1e-4)
            ):
                cap = self._pose_ring_t.shape[0]
                if self._pose_ring_count > 0 and abs(now_s - self._pose_ring_last_t) <= 1e-9:
                    idx = (self._pose_ring_head - 1) % cap
                else:
                    idx = self._pose_ring_head
                    self._pose_ring_head = (idx + 1) % cap
                    self._pose_ring_count = min(cap, self._pose_ring_count + 1)
                self._pose_ring_t[idx] = now_s
                self._pose_ring_x[idx] = float(base_pos_odom[0])
                self._pose_ring_y[idx] = float(base_pos_odom[1])
                self._pose_ring_yaw[idx] = base_yaw_odom
                self._pose_ring_last_t = now_s

        est = StanceEstimate(
            contact_prob=contact_prob,
            contact_state=self._contact_state.copy(),
            stance_foot=self.stance_foot,
            is_double_support=bool(self._contact_state[0] and self._contact_state[1]),
            fz_est=self._fz_est.copy(),
            grf_est=self._grf_est.copy(),
            zupt=np.array([t0_d.zupt and da0, t1_d.zupt and da1], dtype=bool),
            foot_impact_hp=np.array(
                [t0_d.impact_env if da0 else 0.0, t1_d.impact_env if da1 else 0.0],
                dtype=np.float64,
            ),
            dorsal_imu_active=dorsal_active,
            r_tilt_foot=r_tilt_foot,
            r_tilt_stance=r_tilt_st,
            dpsi_slip=self.dpsi_slip,
            swing_pos_in_stance=swing_pos_st,
            swing_yaw_in_stance=swing_yaw_st,
            swing_vel_in_stance=swing_vel_st,
            stance_pos_odom=self.stance_pos_odom.copy(),
            stance_yaw_odom=psi_st_live,
            left_sole_pos_odom=l_pos_odom,
            right_sole_pos_odom=r_pos_odom,
            left_yaw_odom=l_yaw_odom,
            right_yaw_odom=r_yaw_odom,
            com_pos_in_stance=com_pos_st,
            com_vel_in_stance=self._com_vel_in_stance.copy(),
            xi_dcm_in_stance=xi_dcm_st,
            com_pos_odom=com_pos_odom,
            com_vel_odom=com_vel_odom,
            xi_dcm_odom=xi_dcm_odom,
            last_step_delta_xy=self._last_step_delta_xy.copy(),
            last_step_delta_yaw=float(self._last_step_delta_yaw),
            stance_switched=switched_this_step,
            base_pos_odom=base_pos_odom,
            base_yaw_odom=base_yaw_odom,
        )
        self._last_estimate = est
        return est
