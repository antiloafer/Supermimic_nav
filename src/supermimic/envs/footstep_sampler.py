"""Procedural discrete 2-step footstep sampler, correlated gait bouts, closed-loop & pre-rolled targets,
differentiable 17-D ``g_step`` projection, and 84-D normalized privileged Critic residual ``e_step_priv``.

Locked Canonical Interface Contract:
  * Sole center in ``ankle_roll_link`` frame: ``SOLE_CENTER_OFFSET = (0.04, 0.0, -0.035)`` m
    (matching ``SOLE_OFFSETS`` index 1: heel=(-0.04,0,-0.035), center=(+0.04,0,-0.035), toe=(+0.12,0,-0.035)).
  * Heading yaw from unit quaternion ``q_wxyz = (w, x, y, z)``:
    ``psi = atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))`` (matching ``supermimic.kinematics.rotations.heading_yaw``).
  * Gravity-leveled stance-foot heading frame ``F_stance``:
    Origin = live stance sole center ``p_stance_sole``; ``+Z`` = world up ``(0, 0, 1)``;
    ``+X`` = ``(cos(psi_stance), sin(psi_stance), 0)``.
  * 17-D Discrete Footstep Command ``g_step`` (zero body velocity variable):
      - ``[0:3]``   ``e_mode``: ``[1,0,0]`` = Left swing (Right is ``F_stance``),
                                ``[0,1,0]`` = Right swing (Left is ``F_stance``),
                                ``[0,0,1]`` = ``DS-stop`` (Left is ``F_stance``, ``u_1`` is Right sole target in ``F_L``,
                                              ``phi = 1.0``, ``T_rem = 0.0``).
      - ``[3:8]``   ``u_1`` in ``F_stance``: ``[dx1, dy1, dz1, cos(dpsi1), sin(dpsi1)]``.
      - ``[8:11]``  ``timing``: ``[sin(pi * phi), cos(pi * phi), T_rem]``, ``phi in [0, 1]``, ``T_rem = (1 - phi) * T_1``.
      - ``[11:17]`` ``u_2`` in ``F_{u1}``: ``[dx2, dy2, dz2, cos(dpsi2), sin(dpsi2), stop_flag_2]``
                    (in ``DS-stop``, ``u_2 = [0.0, +0.24, 0.0, 1.0, 0.0, 1.0]``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul, sample_uniform

from supermimic.data.motion_convert import load_g1_model
from supermimic.data.vel_synthesizer import build_symmetric_stand_ref71
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import quat_normalize, safe_atan2
from supermimic.planner.types import (
    FOOTSTEP_CMD_DIM,
    FOOTSTEP_CMD_SCALE,
    G1_COM_HEIGHT,
    G1_DS_MAX_STAGGER_X,
    G1_ELLIPSOID_LIMIT,
    G1_FREEZE_PHI_LOCK,
    G1_GRAVITY,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_RETARGET_PERT_CAP,
    G1_RETARGET_PHI_MAX,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    G1_V_SWING_MAX,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    SOLE_CENTER_OFFSET,
    SOLE_OFFSETS,
)

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

FOOTSTEP_PRIV_ERR_DIM: int = 84
FOOTSTEP_HORIZON_DEFAULT: int = 36

# Correlated gait bout types (Wave 2 / P1 #1)
BOUT_FWD_CRUISE: int = 0
BOUT_BWD_CRUISE: int = 1
BOUT_STRAFE_LEFT: int = 2
BOUT_STRAFE_RIGHT: int = 3
BOUT_ARC_TURN: int = 4
BOUT_INPLACE_TURN: int = 5
BOUT_ACCEL_DECEL: int = 6
BOUT_MIXED_RANDOM: int = 7
BOUT_STEPS_MIN: int = 4
BOUT_STEPS_MAX: int = 12
STEP_DV_MAX: float = 0.75
DCM_CAP_OFFSET_MAX: float = 0.145

# Gen 2+ per-env mixed-command bucket IDs (Decision D2, default OFF)
GEN2_BUCKET_LEARNED_PATH: int = 0
GEN2_BUCKET_BOUNDARY_EXPLORE: int = 1
GEN2_BUCKET_RETARGET_STOP: int = 2
_STANDARD_PLAN_KEYS: tuple[str, ...] = (
    "mode",
    "p0_w",
    "psi0_w",
    "p1_w",
    "psi1_w",
    "p2_w",
    "psi2_w",
    "phi",
    "t1_dur",
    "t2_dur",
    "stop_flag_1",
    "stop_flag_2",
    "ds_hold_rem",
    "retarget_done",
    "bout_type",
    "bout_rem",
    "bout_cmd",
)
assert len(_STANDARD_PLAN_KEYS) == 17

assert len(FOOTSTEP_CMD_SCALE) == FOOTSTEP_CMD_DIM == 17

# Backward-compatible aliases backed by supermimic.planner.types (single source of truth).
NOMINAL_STANCE_WIDTH: float = G1_NOMINAL_STANCE_WIDTH
MIN_LATERAL_CLEARANCE: float = G1_MIN_LATERAL_Y
MIN_ANTI_CROSSOVER_Y: float = G1_MIN_ANTI_CROSSOVER_Y
MAX_LATERAL_REACH: float = G1_MAX_LATERAL_Y
STEP_DX_BACK_MAX: float = -G1_MAX_DX_BWD
STEP_DX_FWD_MAX: float = G1_MAX_DX_FWD
STEP_DYAW_INWARD_MAX: float = -G1_MAX_DPSI_INWARD
STEP_DYAW_MAX: float = G1_MAX_DPSI_OUTWARD
STEP_T_MIN: float = G1_STEP_T_MIN
STEP_T_MAX: float = G1_STEP_T_MAX
V_SWING_MAX: float = G1_V_SWING_MAX
RETARGET_PHI_MAX: float = G1_RETARGET_PHI_MAX
FREEZE_PHI_LOCK: float = G1_FREEZE_PHI_LOCK
RETARGET_PERT_CAP: float = G1_RETARGET_PERT_CAP
DS_MAX_STAGGER_X: float = G1_DS_MAX_STAGGER_X
ELLIPSOID_LIMIT: float = G1_ELLIPSOID_LIMIT
GRAVITY_ACCEL: float = G1_GRAVITY


# ---------------------------------------------------------------------- Differentiable kinematics & frame transforms


def _heading_cos_sin_from_quat(q_wxyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Smooth C^infinity horizontal heading ``(cos(psi), sin(psi), psi)`` matching ``rotations.heading_yaw``.

    Computes ``(cos, sin)`` algebraically from ``(1 - 2(y^2+z^2), 2(wz+xy))`` without ``atan2`` branch-cut
    gradient discontinuities at ``+-pi``, while matching ``atan2`` numerically to < 1e-7 in fp32.
    """
    q = quat_normalize(q_wxyz)
    w, x, y, z = q.unbind(-1)
    s = 2.0 * (w * z + x * y)
    c = 1.0 - 2.0 * (y * y + z * z)
    inv_norm = torch.rsqrt(c * c + s * s + 1.0e-8)
    cos_psi = c * inv_norm
    sin_psi = s * inv_norm
    psi = safe_atan2(s, c)
    return cos_psi, sin_psi, psi


_SOLE_OFFSET_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_SOLE_OFFSETS_3PT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_U2_DS_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_RANGE_KEYS: tuple[str, ...] = ("x", "y", "z", "roll", "pitch", "yaw")


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    return bool(compiler is not None and compiler.is_compiling())


def _get_sole_center_offset(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached ``SOLE_CENTER_OFFSET`` tensor on ``(device, dtype)``, safe under compile & inference_mode."""
    if _is_compiling():
        return torch.tensor(SOLE_CENTER_OFFSET, dtype=dtype, device=device)
    key = (device, dtype)
    t = _SOLE_OFFSET_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False):
            t = torch.tensor(SOLE_CENTER_OFFSET, dtype=dtype, device=device)
        _SOLE_OFFSET_CACHE[key] = t
    return t


def _get_sole_offsets_3pt(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached ``SOLE_OFFSETS`` ``(3, 3)`` tensor ``[heel, center, toe]``, safe under compile & inference_mode."""
    if _is_compiling():
        return torch.tensor(SOLE_OFFSETS, dtype=dtype, device=device)
    key = (device, dtype)
    t = _SOLE_OFFSETS_3PT_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False):
            t = torch.tensor(SOLE_OFFSETS, dtype=dtype, device=device)
        _SOLE_OFFSETS_3PT_CACHE[key] = t
    return t


def _sole_3pt_z_from_ankle(ankle_pos_w: torch.Tensor, ankle_quat_w: torch.Tensor) -> torch.Tensor:
    """World Z heights ``(..., 3)`` for the 3 sole keypoints ``[heel, center, toe]`` (matching ``rewards.sole_points_fk``)."""
    q = quat_normalize(ankle_quat_w)
    offs = _get_sole_offsets_3pt(ankle_pos_w.device, ankle_pos_w.dtype)  # (3, 3)
    lead = ankle_pos_w.shape[:-1]
    q_exp = q[..., None, :].expand(*lead, 3, 4)
    r_exp = offs.reshape(*(1,) * len(lead), 3, 3).expand(*lead, 3, 3)
    r_w = quat_apply(q_exp, r_exp)
    return ankle_pos_w[..., None, 2] + r_w[..., 2]


def _get_u2_ds_const(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached canonical ``DS-stop`` ``u_2`` tensor on ``(device, dtype)``, safe under compile & inference_mode."""
    if _is_compiling():
        return torch.tensor([0.0, NOMINAL_STANCE_WIDTH, 0.0, 1.0, 0.0, 1.0], dtype=dtype, device=device)
    key = (device, dtype)
    t = _U2_DS_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False):
            t = torch.tensor([0.0, NOMINAL_STANCE_WIDTH, 0.0, 1.0, 0.0, 1.0], dtype=dtype, device=device)
        _U2_DS_CACHE[key] = t
    return t


def sole_center_and_heading_from_ankle(
    ankle_pos_w: torch.Tensor,
    ankle_quat_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(sole_pos_w (..., 3), cos_psi (...), sin_psi (...), psi (...))`` from ankle_roll_link pose."""
    q = quat_normalize(ankle_quat_w)
    off = _get_sole_center_offset(ankle_pos_w.device, ankle_pos_w.dtype)
    off = off.reshape(*(1,) * (ankle_pos_w.dim() - 1), 3).expand_as(ankle_pos_w)
    p_sole = ankle_pos_w + quat_apply(q, off)
    cos_psi, sin_psi, psi = _heading_cos_sin_from_quat(q)
    return p_sole, cos_psi, sin_psi, psi


def fk_sole_centers_and_yaw(
    state: torch.Tensor,
    fk: G1Kinematics | None = None,
    left_body_idx: int | None = None,
    right_body_idx: int | None = None,
    ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable batched G1 FK -> ``(p_sole_L, psi_L, p_sole_R, psi_R)`` in origin-free world frame."""
    if ankle_poses is not None:
        pos_l, quat_l, pos_r, quat_r = ankle_poses
    else:
        if fk is None:
            raise ValueError("fk must be provided when ankle_poses is None")
        l_idx = fk.body_index("left_ankle_roll_link") if left_body_idx is None else int(left_body_idx)
        r_idx = fk.body_index("right_ankle_roll_link") if right_body_idx is None else int(right_body_idx)
        out = fk(state[..., :36])
        pos_l, quat_l = out["pos"][..., l_idx, :], out["quat"][..., l_idx, :]
        pos_r, quat_r = out["pos"][..., r_idx, :], out["quat"][..., r_idx, :]
    p_l, _, _, psi_l = sole_center_and_heading_from_ankle(pos_l, quat_l)
    p_r, _, _, psi_r = sole_center_and_heading_from_ankle(pos_r, quat_r)
    return p_l, psi_l, p_r, psi_r


def _fk_sole_centers_cos_sin(
    state: torch.Tensor,
    fk: G1Kinematics | None = None,
    left_body_idx: int | None = None,
    right_body_idx: int | None = None,
    ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable ``(p_L, cos_L, sin_L, p_R, cos_R, sin_R)`` without branch-cut discontinuities."""
    if ankle_poses is not None:
        pos_l, quat_l, pos_r, quat_r = ankle_poses
    else:
        if fk is None:
            raise ValueError("fk must be provided when ankle_poses is None")
        l_idx = fk.body_index("left_ankle_roll_link") if left_body_idx is None else int(left_body_idx)
        r_idx = fk.body_index("right_ankle_roll_link") if right_body_idx is None else int(right_body_idx)
        out = fk(state[..., :36])
        pos_l, quat_l = out["pos"][..., l_idx, :], out["quat"][..., l_idx, :]
        pos_r, quat_r = out["pos"][..., r_idx, :], out["quat"][..., r_idx, :]
    p_l, cos_l, sin_l, _ = sole_center_and_heading_from_ankle(pos_l, quat_l)
    p_r, cos_r, sin_r, _ = sole_center_and_heading_from_ankle(pos_r, quat_r)
    return p_l, cos_l, sin_l, p_r, cos_r, sin_r


def _rot2d_inv(cos_ref: torch.Tensor, sin_ref: torch.Tensor, v_xy: torch.Tensor) -> torch.Tensor:
    """Apply ``R_z(-psi_ref)`` to 2D vector ``v_xy (..., 2)``."""
    vx = cos_ref * v_xy[..., 0] + sin_ref * v_xy[..., 1]
    vy = -sin_ref * v_xy[..., 0] + cos_ref * v_xy[..., 1]
    return torch.stack([vx, vy], dim=-1)


def _rot3d_inv(cos_ref: torch.Tensor, sin_ref: torch.Tensor, v_xyz: torch.Tensor) -> torch.Tensor:
    """Apply ``R_z(-psi_ref)`` to 3D vector ``v_xyz (..., 3)``."""
    vx = cos_ref * v_xyz[..., 0] + sin_ref * v_xyz[..., 1]
    vy = -sin_ref * v_xyz[..., 0] + cos_ref * v_xyz[..., 1]
    return torch.stack([vx, vy, v_xyz[..., 2]], dim=-1)


def _rot2d_fwd(psi: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ``R_z(+psi)`` to scalar components ``(dx, dy)``."""
    c, s = torch.cos(psi), torch.sin(psi)
    return c * dx - s * dy, s * dx + c * dy


def _wrap_angle(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def _quat_apply_inv(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) ``v`` by inverse of unit quaternion ``q_wxyz = (w, x, y, z)``."""
    q = quat_normalize(q_wxyz)
    q_conj = torch.cat([q[..., 0:1], -q[..., 1:4]], dim=-1)
    return quat_apply(q_conj, v)


def _projected_gravity_from_quat(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Gravity unit vector ``(0, 0, -1)`` in pelvis body frame (upright -> ``[0, 0, -1]``)."""
    q = quat_normalize(q_wxyz)
    w, x, y, z = q.unbind(-1)
    gx = 2.0 * (w * y - x * z)
    gy = -2.0 * (y * z + w * x)
    gz = 2.0 * (x * x + y * y) - 1.0
    return torch.stack([gx, gy, gz], dim=-1)


def build_sampler_obs_state_torch(
    *,
    mode: torch.Tensor,
    phi: torch.Tensor,
    t1_dur: torch.Tensor,
    p0_w: torch.Tensor,
    p1_w: torch.Tensor,
    psi1_w: torch.Tensor,
    p_l: torch.Tensor,
    psi_l: torch.Tensor,
    p_r: torch.Tensor,
    psi_r: torch.Tensor,
    p_pel_loc: torch.Tensor,
    q_pel_w: torch.Tensor,
    v_pel_w: torch.Tensor,
    ang_vel_b: torch.Tensor,
    v_l: torch.Tensor | None = None,
    v_r: torch.Tensor | None = None,
    xi_contact: torch.Tensor | None = None,
    use_contact_xi: bool = False,
    stand_pelvis_z: float = G1_COM_HEIGHT,
    use_target_dz: bool = True,
) -> torch.Tensor:
    """Build canonical 34-D (or 40-D with ``xi_contact``) ``FootstepSamplerNet`` ``obs_state`` in ``F_stance``.

    Matches ``planner/footstep_sampler_np.py`` & ``data/step_outcome_buffer.py``:
      - ``MODE_LEFT_SWING``: Right sole is ``F_stance``; Left sole is swing.
      - ``MODE_RIGHT_SWING`` / ``MODE_DS_STOP``: Left sole is ``F_stance``; Right sole is stored in
        ``sw_pose`` (``[6:11]``) and ``active_u1`` (``[14:19]``).
      - ``proj_grav`` (``[28:31]``) is ``[0, 0, -1]`` when upright.
    """
    dev = p_l.device
    dtype = torch.float32
    mode_l = mode.to(device=dev, dtype=torch.long)
    is_l_sw = mode_l == MODE_LEFT_SWING
    is_ds = mode_l == MODE_DS_STOP
    e_mode = F.one_hot(mode_l.clamp(0, 2), num_classes=3).to(dtype=dtype)

    phi_f = phi.to(device=dev, dtype=dtype)
    t1_f = t1_dur.to(device=dev, dtype=dtype)
    phi_eff = torch.where(is_ds, torch.ones_like(phi_f), phi_f.clamp(0.0, 1.0))
    t_rem = torch.where(is_ds, torch.zeros_like(phi_f), (1.0 - phi_eff) * t1_f.clamp(min=STEP_T_MIN))
    timing = torch.stack([torch.sin(math.pi * phi_eff), torch.cos(math.pi * phi_eff), t_rem], dim=-1)

    p_l_f = p_l.to(device=dev, dtype=dtype)
    psi_l_f = psi_l.to(device=dev, dtype=dtype)
    p_r_f = p_r.to(device=dev, dtype=dtype)
    psi_r_f = psi_r.to(device=dev, dtype=dtype)
    v_l_f = torch.zeros_like(p_l_f) if v_l is None else v_l.to(device=dev, dtype=dtype)
    v_r_f = torch.zeros_like(p_r_f) if v_r is None else v_r.to(device=dev, dtype=dtype)

    p_st = torch.where(is_l_sw.unsqueeze(-1), p_r_f, p_l_f)
    psi_st = torch.where(is_l_sw, psi_r_f, psi_l_f)
    p_sw = torch.where(is_l_sw.unsqueeze(-1), p_l_f, p_r_f)
    psi_sw = torch.where(is_l_sw, psi_l_f, psi_r_f)
    v_sw = torch.where(is_l_sw.unsqueeze(-1), v_l_f, v_r_f)

    c_st = torch.cos(psi_st)
    s_st = torch.sin(psi_st)

    p_sw_loc = _rot3d_inv(c_st, s_st, p_sw - p_st)
    c_sw, s_sw = torch.cos(psi_sw), torch.sin(psi_sw)
    sw_pose = torch.cat(
        [
            p_sw_loc,
            (c_sw * c_st + s_sw * s_st).unsqueeze(-1),
            (s_sw * c_st - c_sw * s_st).unsqueeze(-1),
        ],
        dim=-1,
    )
    sw_vel = _rot3d_inv(c_st, s_st, v_sw)

    p0_f = p0_w.to(device=dev, dtype=dtype)
    p1_f = p1_w.to(device=dev, dtype=dtype)
    psi1_f = psi1_w.to(device=dev, dtype=dtype)
    dp1 = _rot3d_inv(c_st, s_st, p1_f - p_st)
    if use_target_dz:
        dp1 = torch.stack([dp1[..., 0], dp1[..., 1], p1_f[..., 2] - p0_f[..., 2]], dim=-1)
    c1, s1 = torch.cos(psi1_f), torch.sin(psi1_f)
    active_u1 = torch.cat(
        [
            dp1,
            (c1 * c_st + s1 * s_st).unsqueeze(-1),
            (s1 * c_st - c1 * s_st).unsqueeze(-1),
        ],
        dim=-1,
    )

    p_pel_f = p_pel_loc.to(device=dev, dtype=dtype)
    q_pel_f = q_pel_w.to(device=dev, dtype=dtype)
    v_pel_f = v_pel_w.to(device=dev, dtype=dtype)
    ang_b_f = ang_vel_b.to(device=dev, dtype=dtype)

    p_pel_rel = _rot3d_inv(c_st, s_st, p_pel_f - p_st)
    c_pel, s_pel, _ = _heading_cos_sin_from_quat(q_pel_f)
    pel_pose = torch.cat(
        [
            p_pel_rel,
            (c_pel * c_st + s_pel * s_st).unsqueeze(-1),
            (s_pel * c_st - c_pel * s_st).unsqueeze(-1),
        ],
        dim=-1,
    )
    v_com_xy = _rot2d_inv(c_st, s_st, v_pel_f[..., 0:2])
    omega_0 = math.sqrt(GRAVITY_ACCEL / max(float(stand_pelvis_z), 0.20))
    xi_dcm_xy = p_pel_rel[..., 0:2] + v_com_xy / omega_0
    proj_grav = _projected_gravity_from_quat(q_pel_f)

    obs_34 = torch.cat(
        [e_mode, timing, sw_pose, sw_vel, active_u1, pel_pose, v_com_xy, xi_dcm_xy, proj_grav, ang_b_f],
        dim=-1,
    )
    if not use_contact_xi:
        return obs_34
    if xi_contact is None:
        xi_c = torch.zeros((*obs_34.shape[:-1], 6), device=dev, dtype=dtype)
    else:
        xi_c = xi_contact.to(device=dev, dtype=dtype)
    return torch.cat([obs_34, xi_c], dim=-1)


def _reanchor_se2_pose(
    p_tgt: torch.Tensor,
    psi_tgt: torch.Tensor,
    p_old_ref: torch.Tensor,
    psi_old_ref: torch.Tensor,
    p_new_ref: torch.Tensor,
    psi_new_ref: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rigidly SE(2)-transform ``(p_tgt, psi_tgt)`` from ``(p_old_ref, psi_old_ref)`` to ``(p_new_ref, psi_new_ref)``."""
    d_psi = psi_new_ref - psi_old_ref
    diff = p_tgt - p_old_ref
    rx, ry = _rot2d_fwd(d_psi, diff[..., 0], diff[..., 1])
    p_out = torch.stack([p_new_ref[..., 0] + rx, p_new_ref[..., 1] + ry, p_new_ref[..., 2] + diff[..., 2]], dim=-1)
    psi_out = _wrap_angle(psi_tgt + d_psi)
    return p_out, psi_out


# ---------------------------------------------------------------------- Target containers


@dataclass
class FootstepStepTargets:
    """Single-timestep batched footstep targets ``(n, ·)`` in continuous origin-free world frame."""

    mode: torch.Tensor  # (n,) int64: 0=L_swing, 1=R_swing, 2=DS_stop
    p0_w: torch.Tensor  # (n, 3) active stance target sole center (R* for mode=0; L* for mode in {1,2})
    psi0_w: torch.Tensor  # (n,) active stance target yaw [rad]
    p1_w: torch.Tensor  # (n, 3) u_1 target sole center (L* for mode=0; R* for mode in {1,2})
    psi1_w: torch.Tensor  # (n,) u_1 target yaw [rad]
    phi: torch.Tensor  # (n,) normalized step phase in [0, 1] (1.0 in DS_stop)
    t_rem: torch.Tensor  # (n,) remaining step duration (1 - phi) * T_1 [s] (0.0 in DS_stop)
    p2_w: torch.Tensor  # (n, 3) u_2 lookahead sole center
    psi2_w: torch.Tensor  # (n,) u_2 lookahead yaw [rad]
    stop_flag_2: torch.Tensor  # (n,) float in {0.0, 1.0}
    t2_dur: torch.Tensor  # (n,) duration T_2 of step 2 [s]
    # Optional privileged / reward-consistency fields (appended to keep 11-field positional contract intact):
    stop_flag_1: torch.Tensor | None = None  # (n,) float in {0.0, 1.0}: closing step into DS-stop
    t1_dur: torch.Tensor | None = None  # (n,) duration T_1 of step 1 [s]
    ds_hold_rem: torch.Tensor | None = None  # (n,) remaining DS-stop dwell timer [s]
    retarget_done: torch.Tensor | None = None  # (n,) bool/float mid-swing retarget flag


@dataclass
class FootstepHorizonTargets:
    """Pre-rolled ``(H+1, n, ·)`` continuous world-frame targets for ``imagine(..., footstep_walk=True)``."""

    mode: torch.Tensor  # (H+1, n) int64
    p0_w: torch.Tensor  # (H+1, n, 3)
    psi0_w: torch.Tensor  # (H+1, n)
    p1_w: torch.Tensor  # (H+1, n, 3)
    psi1_w: torch.Tensor  # (H+1, n)
    phi: torch.Tensor  # (H+1, n)
    t_rem: torch.Tensor  # (H+1, n)
    p2_w: torch.Tensor  # (H+1, n, 3)
    psi2_w: torch.Tensor  # (H+1, n)
    stop_flag_2: torch.Tensor  # (H+1, n)
    t2_dur: torch.Tensor  # (H+1, n)
    stop_flag_1: torch.Tensor | None = None  # (H+1, n)
    t1_dur: torch.Tensor | None = None  # (H+1, n)
    ds_hold_rem: torch.Tensor | None = None  # (H+1, n)
    retarget_done: torch.Tensor | None = None  # (H+1, n)

    def at(self, t: int) -> FootstepStepTargets:
        return FootstepStepTargets(
            mode=self.mode[t],
            p0_w=self.p0_w[t],
            psi0_w=self.psi0_w[t],
            p1_w=self.p1_w[t],
            psi1_w=self.psi1_w[t],
            phi=self.phi[t],
            t_rem=self.t_rem[t],
            p2_w=self.p2_w[t],
            psi2_w=self.psi2_w[t],
            stop_flag_2=self.stop_flag_2[t],
            t2_dur=self.t2_dur[t],
            stop_flag_1=None if self.stop_flag_1 is None else self.stop_flag_1[t],
            t1_dur=None if self.t1_dur is None else self.t1_dur[t],
            ds_hold_rem=None if self.ds_hold_rem is None else self.ds_hold_rem[t],
            retarget_done=None if self.retarget_done is None else self.retarget_done[t],
        )


# ---------------------------------------------------------------------- Canonical 17-D g_step & 84-D e_step_priv


def encode_g_step_torch(
    mode: torch.Tensor,
    p_stance_w: torch.Tensor,
    psi_stance_w: torch.Tensor,
    p1_w: torch.Tensor,
    psi1_w: torch.Tensor,
    phi: torch.Tensor,
    t_rem: torch.Tensor,
    p2_w: torch.Tensor | None = None,
    psi2_w: torch.Tensor | None = None,
    stop_flag_2: torch.Tensor | None = None,
    *,
    cos_stance: torch.Tensor | None = None,
    sin_stance: torch.Tensor | None = None,
    dz1_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Encode the locked canonical 17-D ``g_step`` tensor from world-frame poses and stance frame."""
    dtype = p_stance_w.dtype
    dev = p_stance_w.device
    mode_l = mode.to(dtype=torch.long)
    is_ds = mode_l == MODE_DS_STOP

    e_mode = F.one_hot(mode_l.clamp(0, 2), num_classes=3).to(dtype=dtype)

    c_st = torch.cos(psi_stance_w) if cos_stance is None else cos_stance
    s_st = torch.sin(psi_stance_w) if sin_stance is None else sin_stance

    dp1 = _rot3d_inv(c_st, s_st, p1_w - p_stance_w)
    if dz1_override is not None:
        dz1 = dz1_override.to(device=dev, dtype=dtype).expand_as(dp1[..., 2])
        dp1 = torch.stack([dp1[..., 0], dp1[..., 1], dz1], dim=-1)
    c1, s1 = torch.cos(psi1_w), torch.sin(psi1_w)
    cos_dpsi1 = c1 * c_st + s1 * s_st
    sin_dpsi1 = s1 * c_st - c1 * s_st
    u1 = torch.cat([dp1, cos_dpsi1.unsqueeze(-1), sin_dpsi1.unsqueeze(-1)], dim=-1)

    phi_eff = torch.where(is_ds, torch.ones_like(phi), phi.clamp(0.0, 1.0))
    trem_eff = torch.where(is_ds, torch.zeros_like(t_rem), t_rem.clamp(min=0.0))
    timing = torch.stack(
        [torch.sin(math.pi * phi_eff), torch.cos(math.pi * phi_eff), trem_eff],
        dim=-1,
    )

    u2_ds = _get_u2_ds_const(dev, dtype).reshape(*(1,) * (p_stance_w.dim() - 1), 6).expand(*p_stance_w.shape[:-1], 6)

    if p2_w is None or psi2_w is None:
        u2 = u2_ds
    else:
        sf2 = torch.zeros_like(phi) if stop_flag_2 is None else stop_flag_2.to(dtype=dtype)
        sf2 = torch.where(is_ds, torch.ones_like(sf2), sf2)
        dp2 = _rot3d_inv(c1, s1, p2_w - p1_w)
        c2, s2 = torch.cos(psi2_w), torch.sin(psi2_w)
        cos_dpsi2 = c2 * c1 + s2 * s1
        sin_dpsi2 = s2 * c1 - c2 * s1
        u2_step = torch.cat([dp2, cos_dpsi2.unsqueeze(-1), sin_dpsi2.unsqueeze(-1), sf2.unsqueeze(-1)], dim=-1)
        u2 = torch.where(is_ds.unsqueeze(-1), u2_ds, u2_step)

    return torch.cat([e_mode, u1, timing, u2], dim=-1)


def build_footstep_goal_tensor(
    state: torch.Tensor,
    targets_t: FootstepStepTargets,
    fk: G1Kinematics | None = None,
    left_body_idx: int | None = None,
    right_body_idx: int | None = None,
    ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    *,
    use_target_dz: bool = True,
) -> torch.Tensor:
    """Smooth C^infinity projection of ``targets_t`` into the live gravity-leveled stance-foot frame -> ``(..., 17)``.

    For ``mode == 0`` (Left swing), Right sole is ``F_stance``.
    For ``mode in {1, 2}`` (Right swing or ``DS-stop``), Left sole is ``F_stance``.
    When ``use_target_dz=True`` (default), ``dp1.z = targets_t.p1_w.z - targets_t.p0_w.z`` to eliminate
    live ``-p_st.z`` micro-roughness noise leakage on flat ground (Audit §3.3 P1 #10).
    """
    p_l, cos_l, sin_l, p_r, cos_r, sin_r = _fk_sole_centers_cos_sin(
        state, fk, left_body_idx, right_body_idx, ankle_poses=ankle_poses
    )
    is_l_swing = targets_t.mode == MODE_LEFT_SWING
    p_st = torch.where(is_l_swing.unsqueeze(-1), p_r, p_l)
    c_st = torch.where(is_l_swing, cos_r, cos_l)
    s_st = torch.where(is_l_swing, sin_r, sin_l)
    psi_dummy = torch.zeros_like(c_st)
    dz1_ov = (targets_t.p1_w[..., 2] - targets_t.p0_w[..., 2]) if use_target_dz else None
    return encode_g_step_torch(
        mode=targets_t.mode,
        p_stance_w=p_st,
        psi_stance_w=psi_dummy,
        p1_w=targets_t.p1_w,
        psi1_w=targets_t.psi1_w,
        phi=targets_t.phi,
        t_rem=targets_t.t_rem,
        p2_w=targets_t.p2_w,
        psi2_w=targets_t.psi2_w,
        stop_flag_2=targets_t.stop_flag_2,
        cos_stance=c_st,
        sin_stance=s_st,
        dz1_override=dz1_ov,
    )


def compute_target_capture_point_xy(
    mode: torch.Tensor,
    p0_w: torch.Tensor,
    p1_w: torch.Tensor,
    p2_w: torch.Tensor,
    stop_flag_2: torch.Tensor,
    t2_dur: torch.Tensor,
    omega_0: float,
    stop_flag_1: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ideal end-of-step 2D Capture Point ``p_cap_xy*`` in world frame for DCM residual computation.

    In ``DS-stop`` or during a closing stop step (``stop_flag_1 > 0.5``), targets the exact
    double-support midpoint ``0.5 * (p0_w[:2] + p1_w[:2])`` (eliminates the 7.92 cm entry jump).
    """
    is_ds = mode == MODE_DS_STOP
    is_mid = is_ds if stop_flag_1 is None else (is_ds | (stop_flag_1 > 0.5))
    p_cap_ds = 0.5 * (p0_w[..., :2] + p1_w[..., :2])

    is_stop2 = stop_flag_2 > 0.5
    p_end_stop = 0.5 * (p1_w[..., :2] + p2_w[..., :2])
    p_end = torch.where(is_stop2.unsqueeze(-1), p_end_stop, p2_w[..., :2])
    decay = torch.exp(-float(omega_0) * t2_dur.clamp(min=0.10)).unsqueeze(-1)
    p_cap_step = p1_w[..., :2] + decay * (p_end - p1_w[..., :2])
    return torch.where(is_mid.unsqueeze(-1), p_cap_ds, p_cap_step)


def compute_phase_interpolated_dcm_xy(
    mode: torch.Tensor,
    p0_w: torch.Tensor,
    p1_w: torch.Tensor,
    phi: torch.Tensor,
    p_cap_end_xy: torch.Tensor,
    omega_0: float,
    t1_dur: torch.Tensor | None = None,
) -> torch.Tensor:
    """3D-LIPM phase-interpolated DCM target ``xi*(phi)`` in world frame (Audit §3.2 P1 #6).

    During swing: ``p0_xy + exp(-omega_0 * (1 - phi) * T_1) * (p_cap_end_xy - p0_xy)``.
    During ``DS-stop``: ``p_cap_end_xy`` (= ``0.5 * (p0_xy + p1_xy)``).
    """
    is_ds = mode == MODE_DS_STOP
    t1 = 0.42 if t1_dur is None else t1_dur.clamp(min=STEP_T_MIN)
    t_rem = (1.0 - phi.clamp(0.0, 1.0)) * t1
    alpha = torch.exp(-float(omega_0) * t_rem).unsqueeze(-1)
    xi_swing = p0_w[..., :2] + alpha * (p_cap_end_xy - p0_w[..., :2])
    return torch.where(is_ds.unsqueeze(-1), p_cap_end_xy, xi_swing)


def _soft_clamp_sym(x: torch.Tensor, knee: float = 8.0, margin: float = 2.0) -> torch.Tensor:
    """Piecewise C^1-smooth clamp: exact identity inside ``[-knee, knee]``, saturating to ``+-(knee + margin)``."""
    ax = x.abs()
    excess = (ax - knee).clamp(min=0.0)
    return torch.where(ax <= knee, x, x.sign() * (knee + margin * torch.tanh(excess / margin)))


def compute_e_step_priv(
    state: torch.Tensor,
    targets_t: FootstepStepTargets,
    fk: G1Kinematics | None = None,
    stand_pelvis_z: float = G1_COM_HEIGHT,
    left_body_idx: int | None = None,
    right_body_idx: int | None = None,
    ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    *,
    ankle_lin_vels: tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None = None,
    ankle_ang_vels: tuple[torch.Tensor, torch.Tensor] | torch.Tensor | None = None,
    prev_action: torch.Tensor | None = None,
    prev_prev_action: torch.Tensor | None = None,
    roughness_amp: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """84-D normalized privileged Critic residual ``e_step_priv`` (SE(2)-aligned to ``psi0_w``).

    Layout (total = 84 dims, smoothly soft-clamped outside ``[-8, 8]`` to ``(-10, 10)``):
      0..3   ``e_stance``       (3)  / ``[0.15, 0.15, 0.05]``
      3..6   ``e_swing``        (3)  / ``[0.35, 0.35, 0.10]``
      6..8   ``swing_yaw_err``  (2)  ``[cos-1, sin] / 0.5``
      8..10  ``v_com_xy``       (2)  / ``1.0``
      10..12 ``e_dcm_xy``       (2)  phase-interpolated ``(xi - xi*(phi)) / 0.30``
      12..13 ``ds_hold_rem``    (1)  / ``1.30`` (zeros if ``None``)
      13..14 ``stop_flag_1``    (1)  / ``1.0`` (``(mode == DS_STOP).float()`` if ``None``)
      14..15 ``t2_dur``         (1)  / ``0.55``
      15..16 ``retarget_done``  (1)  / ``1.0`` (zeros if ``None``)
      16..18 ``stance_yaw_err`` (2)  ``[cos-1, sin] / 0.5``
      18..24 ``v_feet``         (6)  ``[v_L(3), v_R(3)]`` in ``psi0_w`` frame / ``[1.5,1.5,1.0,1.5,1.5,1.0]``
                                     (lever-arm transported to sole center when ``ankle_ang_vels`` is provided or from FK)
      24..26 ``c_soft``         (2)  ``[c_soft_L, c_soft_R]`` 3-pt ``amax`` over ``[heel, center, toe]`` in ``(0, 1)``
      26..55 ``prev_action``    (29) (zeros if ``None``)
      55..84 ``prev_prev_act``  (29) (zeros if ``None``)
    """
    has_qvel = fk is not None and state.shape[-1] >= 36 + fk.nv
    if fk is not None and (ankle_poses is None or (ankle_lin_vels is None and has_qvel)):
        l_idx = fk.body_index("left_ankle_roll_link") if left_body_idx is None else int(left_body_idx)
        r_idx = fk.body_index("right_ankle_roll_link") if right_body_idx is None else int(right_body_idx)
        out = fk(state[..., :36], state[..., 36 : 36 + fk.nv] if has_qvel else None)
        if ankle_poses is None:
            ankle_poses = (
                out["pos"][..., l_idx, :],
                out["quat"][..., l_idx, :],
                out["pos"][..., r_idx, :],
                out["quat"][..., r_idx, :],
            )
        if ankle_lin_vels is None and "lin_vel" in out:
            ankle_lin_vels = (out["lin_vel"][..., l_idx, :], out["lin_vel"][..., r_idx, :])
            if ankle_ang_vels is None and "ang_vel" in out:
                ankle_ang_vels = (out["ang_vel"][..., l_idx, :], out["ang_vel"][..., r_idx, :])
    if ankle_poses is None:
        raise ValueError("fk must be provided when ankle_poses is None")
    pos_l, quat_l, pos_r, quat_r = ankle_poses
    p_l, cos_l, sin_l, p_r, cos_r, sin_r = _fk_sole_centers_cos_sin(
        state, fk, left_body_idx, right_body_idx, ankle_poses=ankle_poses
    )
    dtype = p_l.dtype
    dev = p_l.device
    lead = p_l.shape[:-1]
    is_l_swing = targets_t.mode == MODE_LEFT_SWING

    p_stance = torch.where(is_l_swing.unsqueeze(-1), p_r, p_l)
    p_swing = torch.where(is_l_swing.unsqueeze(-1), p_l, p_r)
    cos_sw = torch.where(is_l_swing, cos_l, cos_r)
    sin_sw = torch.where(is_l_swing, sin_l, sin_r)
    cos_st = torch.where(is_l_swing, cos_r, cos_l)
    sin_st = torch.where(is_l_swing, sin_r, sin_l)

    c0 = torch.cos(targets_t.psi0_w)
    s0 = torch.sin(targets_t.psi0_w)
    e_stance_raw = _rot3d_inv(c0, s0, p_stance - targets_t.p0_w)
    e_swing_raw = _rot3d_inv(c0, s0, p_swing - targets_t.p1_w)
    st_scale = e_stance_raw.new_tensor([1.0 / 0.15, 1.0 / 0.15, 1.0 / 0.05])
    sw_scale = e_swing_raw.new_tensor([1.0 / 0.35, 1.0 / 0.35, 1.0 / 0.10])
    e_stance = e_stance_raw * st_scale
    e_swing = e_swing_raw * sw_scale

    c1 = torch.cos(targets_t.psi1_w)
    s1 = torch.sin(targets_t.psi1_w)
    sw_cos_err = ((cos_sw * c1 + sin_sw * s1 - 1.0) * 2.0).unsqueeze(-1)
    sw_sin_err = ((sin_sw * c1 - cos_sw * s1) * 2.0).unsqueeze(-1)

    v_w_xy = state[..., 36:38]
    v_com_xy = _rot2d_inv(c0, s0, v_w_xy)

    omega_0 = math.sqrt(GRAVITY_ACCEL / max(float(stand_pelvis_z), 0.20))
    xi_dcm_xy = state[..., 0:2] + v_w_xy / omega_0
    p_cap_end_xy = compute_target_capture_point_xy(
        targets_t.mode,
        targets_t.p0_w,
        targets_t.p1_w,
        targets_t.p2_w,
        targets_t.stop_flag_2,
        targets_t.t2_dur,
        omega_0,
        stop_flag_1=targets_t.stop_flag_1,
    )
    xi_tgt_xy = compute_phase_interpolated_dcm_xy(
        targets_t.mode,
        targets_t.p0_w,
        targets_t.p1_w,
        targets_t.phi,
        p_cap_end_xy,
        omega_0,
        t1_dur=targets_t.t1_dur,
    )
    e_dcm_xy = _rot2d_inv(c0, s0, xi_dcm_xy - xi_tgt_xy) * (1.0 / 0.30)

    zeros_1 = torch.zeros((*lead, 1), dtype=dtype, device=dev)
    ds_hold_rem = (
        zeros_1
        if targets_t.ds_hold_rem is None
        else (targets_t.ds_hold_rem.to(device=dev, dtype=dtype) * (1.0 / 1.30)).unsqueeze(-1)
    )
    stop_flag_1 = (
        (targets_t.mode == MODE_DS_STOP).to(dtype=dtype).unsqueeze(-1)
        if targets_t.stop_flag_1 is None
        else targets_t.stop_flag_1.to(device=dev, dtype=dtype).unsqueeze(-1)
    )
    t2_dur_n = (targets_t.t2_dur.to(device=dev, dtype=dtype) * (1.0 / 0.55)).unsqueeze(-1)
    retarget_done = (
        zeros_1
        if targets_t.retarget_done is None
        else targets_t.retarget_done.to(device=dev, dtype=dtype).unsqueeze(-1)
    )

    st_cos_err = ((cos_st * c0 + sin_st * s0 - 1.0) * 2.0).unsqueeze(-1)
    st_sin_err = ((sin_st * c0 - cos_st * s0) * 2.0).unsqueeze(-1)

    if ankle_lin_vels is None:
        v_feet = torch.zeros((*lead, 6), dtype=dtype, device=dev)
    else:
        if isinstance(ankle_lin_vels, torch.Tensor):
            v_l_w = ankle_lin_vels[..., 0, :].to(device=dev, dtype=dtype)
            v_r_w = ankle_lin_vels[..., 1, :].to(device=dev, dtype=dtype)
        else:
            v_l_w = ankle_lin_vels[0].to(device=dev, dtype=dtype)
            v_r_w = ankle_lin_vels[1].to(device=dev, dtype=dtype)
        if ankle_ang_vels is not None:
            if isinstance(ankle_ang_vels, torch.Tensor):
                w_l_w = ankle_ang_vels[..., 0, :].to(device=dev, dtype=dtype)
                w_r_w = ankle_ang_vels[..., 1, :].to(device=dev, dtype=dtype)
            else:
                w_l_w = ankle_ang_vels[0].to(device=dev, dtype=dtype)
                w_r_w = ankle_ang_vels[1].to(device=dev, dtype=dtype)
            r_off = _get_sole_center_offset(dev, dtype).reshape(*(1,) * len(lead), 3)
            r_l_w = quat_apply(quat_normalize(quat_l.to(device=dev, dtype=dtype)), r_off.expand_as(v_l_w))
            r_r_w = quat_apply(quat_normalize(quat_r.to(device=dev, dtype=dtype)), r_off.expand_as(v_r_w))
            v_l_w = v_l_w + torch.cross(w_l_w, r_l_w, dim=-1)
            v_r_w = v_r_w + torch.cross(w_r_w, r_r_w, dim=-1)
        v_l_loc = _rot3d_inv(c0, s0, v_l_w)
        v_r_loc = _rot3d_inv(c0, s0, v_r_w)
        vf_scale = v_l_loc.new_tensor([1.0 / 1.5, 1.0 / 1.5, 1.0])
        v_feet = torch.cat([v_l_loc * vf_scale, v_r_loc * vf_scale], dim=-1)

    if roughness_amp is None:
        r_amp_3: torch.Tensor | float = 0.0
    elif isinstance(roughness_amp, torch.Tensor):
        r_amp_3 = roughness_amp.to(device=dev, dtype=dtype).reshape(lead).unsqueeze(-1)
    else:
        r_amp_3 = float(roughness_amp)
    z_l_3 = _sole_3pt_z_from_ankle(pos_l.to(device=dev, dtype=dtype), quat_l.to(device=dev, dtype=dtype))
    z_r_3 = _sole_3pt_z_from_ankle(pos_r.to(device=dev, dtype=dtype), quat_r.to(device=dev, dtype=dtype))
    c_soft_l = torch.sigmoid((0.020 + r_amp_3 - z_l_3) / 0.005).amax(dim=-1)
    c_soft_r = torch.sigmoid((0.020 + r_amp_3 - z_r_3) / 0.005).amax(dim=-1)
    c_soft = torch.stack([c_soft_l, c_soft_r], dim=-1)

    a_prev = (
        torch.zeros((*lead, 29), dtype=dtype, device=dev)
        if prev_action is None
        else prev_action.to(device=dev, dtype=dtype)
    )
    a_prev_prev = (
        torch.zeros((*lead, 29), dtype=dtype, device=dev)
        if prev_prev_action is None
        else prev_prev_action.to(device=dev, dtype=dtype)
    )

    raw = torch.cat(
        [
            e_stance,       # 3  [0:3]
            e_swing,        # 3  [3:6]
            sw_cos_err,     # 1  [6:7]
            sw_sin_err,     # 1  [7:8]
            v_com_xy,       # 2  [8:10]
            e_dcm_xy,       # 2  [10:12]
            ds_hold_rem,    # 1  [12:13]
            stop_flag_1,    # 1  [13:14]
            t2_dur_n,       # 1  [14:15]
            retarget_done,  # 1  [15:16]
            st_cos_err,     # 1  [16:17]
            st_sin_err,     # 1  [17:18]
            v_feet,         # 6  [18:24]
            c_soft,         # 2  [24:26]
            a_prev,         # 29 [26:55]
            a_prev_prev,    # 29 [55:84]
        ],
        dim=-1,
    )
    return _soft_clamp_sym(raw, knee=8.0, margin=2.0)


# ---------------------------------------------------------------------- Procedural step sampling primitives


def _clamp_step_scale(
    step_scale: float | torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> float | torch.Tensor:
    if isinstance(step_scale, torch.Tensor):
        return step_scale.to(device=device, dtype=dtype).clamp(0.0, 1.0)
    return float(max(0.0, min(1.0, step_scale)))


def _project_rel_step_feasible(
    dx: torch.Tensor,
    dy: torch.Tensor,
    dpsi: torch.Tensor,
    sign_y: torch.Tensor,
    *,
    dx_lo: torch.Tensor,
    dx_hi: torch.Tensor,
    lat_lo: torch.Tensor,
    lat_hi: torch.Tensor,
    dpsi_signed_lo: torch.Tensor,
    dpsi_signed_hi: torch.Tensor,
    rev_min: float = MIN_ANTI_CROSSOVER_Y,
    ell_limit: float = ELLIPSOID_LIMIT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless ``torch.compile``-friendly projection onto box ∩ reverse-``F_land`` ∩ reach ellipsoid.

    Mirrors ``supermimic.planner.types.clamp_u1_local_np`` in batched fp32 tensor ops:
      1. Stance-frame box ``[dx_lo, dx_hi] x [lat_lo, lat_hi] x [dpsi_signed_lo, dpsi_signed_hi]``.
      2. Reverse landing-frame anti-crossover:
         ``-sign_y * y_stance_in_land = cos(dpsi) * (sign_y * dy) - sign_y * sin(dpsi) * dx >= rev_min``.
      3. Coupled reachability ellipsoid around neutral stance ``(0, sign_y * 0.24, 0)``:
         ``(dx / dx_lim)^2 + ((|dy| - 0.24) / 0.16)^2 + (dpsi / 0.52)^2 <= ell_limit``.
    Neutral stance ``(0, sign_y * 0.24, 0)`` and all valid closing stops are strictly feasible.
    """
    eps = 1.0e-5
    dx_c = torch.maximum(torch.minimum(dx, dx_hi), dx_lo)
    dy_out = torch.maximum(torch.minimum(sign_y * dy, lat_hi), lat_lo)
    yaw_s = torch.maximum(torch.minimum(sign_y * dpsi, dpsi_signed_hi), dpsi_signed_lo)
    yaw = sign_y * yaw_s

    # 1. Reverse F_land anti-crossover projection onto box ∩ half-space.
    rev_target = float(rev_min) + eps
    c_y = torch.cos(yaw)
    s_signed = sign_y * torch.sin(yaw)
    s_nz = s_signed.abs() > 1.0e-8
    s_safe = torch.where(
        s_nz,
        s_signed,
        torch.where(s_signed >= 0.0, torch.full_like(s_signed, 1.0e-8), torch.full_like(s_signed, -1.0e-8)),
    )
    lat_rev = c_y * dy_out - s_signed * dx_c
    viol_rev = lat_rev < float(rev_min)
    deficit = (rev_target - lat_rev).clamp(min=0.0)
    dy_cand = dy_out + deficit * c_y
    dx_cand = dx_c - deficit * s_signed

    hit_hi_y = dy_cand > lat_hi
    hit_lo_x = (~hit_hi_y) & (dx_cand < dx_lo)
    hit_hi_x = (~hit_hi_y) & (~hit_lo_x) & (dx_cand > dx_hi)

    dy_f = torch.where(
        hit_hi_y,
        lat_hi,
        torch.where(
            hit_lo_x,
            (rev_target + s_signed * dx_lo) / c_y,
            torch.where(hit_hi_x, (rev_target + s_signed * dx_hi) / c_y, dy_cand),
        ),
    )
    dx_hi_y = torch.where(s_nz, (c_y * lat_hi - rev_target) / s_safe, dx_cand)
    dx_f = torch.where(
        hit_hi_y,
        dx_hi_y,
        torch.where(hit_lo_x, dx_lo, torch.where(hit_hi_x, dx_hi, dx_cand)),
    )
    dx_f = torch.maximum(torch.minimum(dx_f, dx_hi), dx_lo)
    dy_f = torch.maximum(torch.minimum(dy_f, lat_hi), lat_lo)
    dx_c = torch.where(viol_rev, dx_f, dx_c)
    dy_out = torch.where(viol_rev, dy_f, dy_out)

    # 2. Coupled reachability ellipsoid shrink toward neutral stance (0, sign_y * NOMINAL_STANCE_WIDTH, 0).
    dx_lim = torch.where(
        dx_c >= 0.0,
        torch.full_like(dx_c, G1_MAX_DX_FWD),
        torch.full_like(dx_c, G1_MAX_DX_BWD),
    )
    dy_off = dy_out - NOMINAL_STANCE_WIDTH
    ell = (dx_c / dx_lim) ** 2 + (dy_off / 0.16) ** 2 + (yaw / 0.52) ** 2
    over_ell = ell > float(ell_limit)
    scale = torch.sqrt((float(ell_limit) / ell.clamp(min=1.0e-12)).clamp(max=1.0)) * (1.0 - eps)
    dx_c = torch.where(over_ell, dx_c * scale, dx_c)
    dy_out = torch.where(over_ell, NOMINAL_STANCE_WIDTH + dy_off * scale, dy_out)
    yaw = torch.where(over_ell, yaw * scale, yaw)

    # 3. Monotone safety pass: moving dy_out toward NOMINAL_STANCE_WIDTH and |dx| toward 0
    #    both increases lat_rev and strictly decreases ell while staying inside the box.
    c_y = torch.cos(yaw)
    s_signed = sign_y * torch.sin(yaw)
    lat_rev = c_y * dy_out - s_signed * dx_c
    need_dy = (lat_rev < float(rev_min)) & (dy_out < NOMINAL_STANCE_WIDTH)
    dy_need = ((rev_target + s_signed * dx_c) / c_y).clamp(max=NOMINAL_STANCE_WIDTH)
    dy_out = torch.where(need_dy, torch.maximum(dy_out, dy_need), dy_out)

    lat_rev = c_y * dy_out - s_signed * dx_c
    s_nz2 = s_signed.abs() > 1.0e-8
    s_safe2 = torch.where(
        s_nz2,
        s_signed,
        torch.where(s_signed >= 0.0, torch.full_like(s_signed, 1.0e-8), torch.full_like(s_signed, -1.0e-8)),
    )
    need_dx = (lat_rev < float(rev_min)) & s_nz2
    dx_fix = torch.maximum(torch.minimum((c_y * dy_out - rev_target) / s_safe2, dx_hi), dx_lo)
    dx_c = torch.where(need_dx, dx_fix, dx_c)

    return dx_c, sign_y * dy_out, yaw


def _clamp_dpsi_rev_and_ell(
    dx: torch.Tensor,
    lat_out: torch.Tensor,
    dpsi: torch.Tensor,
    sign_y: torch.Tensor,
    dpsi_signed_lo: torch.Tensor,
    dpsi_signed_hi: torch.Tensor,
    *,
    rev_min: float = MIN_ANTI_CROSSOVER_Y,
    ell_limit: float = ELLIPSOID_LIMIT,
) -> torch.Tensor:
    """Shrink ``|dpsi|`` toward 0 (leaving ``(dx, dy)`` fixed) to satisfy ellipsoid & reverse ``F_land``."""
    eps = 1.0e-5
    yaw_s = torch.maximum(torch.minimum(sign_y * dpsi, dpsi_signed_hi), dpsi_signed_lo)

    # Fit remaining ellipsoid budget without moving (dx, dy).
    dx_lim = torch.where(
        dx >= 0.0,
        torch.full_like(dx, G1_MAX_DX_FWD),
        torch.full_like(dx, G1_MAX_DX_BWD),
    )
    ell_xy = (dx / dx_lim) ** 2 + ((lat_out - NOMINAL_STANCE_WIDTH) / 0.16) ** 2
    yaw_ell_max = 0.52 * torch.sqrt((float(ell_limit) - ell_xy).clamp(min=0.0)) * (1.0 - eps)
    yaw_s = torch.maximum(torch.minimum(yaw_s, yaw_ell_max), -yaw_ell_max)

    # Exact closed-form reverse F_land interval: lat_out*cos(u) - dx*sin(u) = R*cos(u + alpha) >= rev_eff.
    # Because rev_eff <= lat_out <= R, u = 0 always lies in [-theta_max - alpha, theta_max - alpha],
    # so clamping never increases |yaw_s| (preserving both ellipsoid and box yaw bounds).
    rev_eff = torch.minimum(lat_out, torch.full_like(lat_out, float(rev_min) + eps))
    r_xy = torch.sqrt(dx * dx + lat_out * lat_out + 1.0e-12)
    alpha = torch.atan2(dx, lat_out.clamp(min=1.0e-6))
    theta_max = torch.acos((rev_eff / r_xy).clamp(-1.0, 1.0))
    u_lo = -theta_max - alpha
    u_hi = theta_max - alpha
    lat_rev = torch.cos(yaw_s) * lat_out - torch.sin(yaw_s) * dx
    yaw_rev = torch.maximum(torch.minimum(yaw_s, u_hi), u_lo)
    yaw_s = torch.where(lat_rev < float(rev_min), yaw_rev, yaw_s)
    return sign_y * yaw_s


def sample_relative_footstep(
    swing_is_left: torch.Tensor,
    *,
    step_scale: float | torch.Tensor = 1.0,
    is_closing_stop: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample kinematically feasible, crossover-free relative footstep ``(dx, dy, dz, dpsi)`` in ``F_stance``.

    Args:
        swing_is_left: ``(n,)`` bool; True when Left foot swings wrt Right stance (requires ``dy > 0``),
                       False when Right foot swings wrt Left stance (requires ``dy < 0``).
        step_scale: Curriculum scale in ``[0, 1]`` (scalar float or 0-D tensor) scaling step excursions.
        is_closing_stop: ``(n,)`` optional bool; when True, samples a staggered manipulation terminal stance
                         (``dx in [-0.08, +0.08]``, ``|dy| in [0.22, 0.26]``, ``dpsi in [-0.08, +0.08]``).
    Returns:
        ``(dx, dy, dz, dpsi)`` each of shape ``(n,)`` plus ``dur (n,)`` in ``[0.30, 0.55]`` s when called via helper.
    """
    dev = swing_is_left.device
    n = swing_is_left.shape[0]
    dtype = torch.float32
    s = _clamp_step_scale(step_scale, dev, dtype)
    sign_y = torch.where(swing_is_left, 1.0, -1.0).to(dtype)

    # Family mixture: 35% straight, 25% lateral/diagonal, 25% turning, 15% short/in-place adjustment
    fam = torch.rand(n, device=dev)
    m_straight = fam < 0.35
    m_diag = (fam >= 0.35) & (fam < 0.60)
    m_turn = (fam >= 0.60) & (fam < 0.85)

    # Longitudinal dx
    dx_str = (STEP_DX_BACK_MAX + (STEP_DX_FWD_MAX - STEP_DX_BACK_MAX) * torch.rand(n, device=dev, dtype=dtype)) * s
    dx_diag = (-0.15 + 0.42 * torch.rand(n, device=dev, dtype=dtype)) * s
    dx_turn = (-0.08 + 0.20 * torch.rand(n, device=dev, dtype=dtype)) * s
    dx_short = (-0.06 + 0.12 * torch.rand(n, device=dev, dtype=dtype)) * s
    dx = torch.where(m_straight, dx_str, torch.where(m_diag, dx_diag, torch.where(m_turn, dx_turn, dx_short)))

    # Lateral |dy| strictly >= MIN_LATERAL_CLEARANCE (zero leg crossover!)
    w_nom = NOMINAL_STANCE_WIDTH
    lat_str = w_nom + 0.03 * (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * s
    lat_diag = w_nom + (0.02 + (MAX_LATERAL_REACH - w_nom - 0.02) * torch.rand(n, device=dev, dtype=dtype)) * s
    # Outward vs inward bias kept strictly >= MIN_LATERAL_CLEARANCE
    lat_in = w_nom - (w_nom - MIN_LATERAL_CLEARANCE) * torch.rand(n, device=dev, dtype=dtype) * s
    lat_diag = torch.where(torch.rand(n, device=dev) < 0.70, lat_diag, lat_in)
    lat_turn = w_nom + 0.05 * (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * s
    lat_mag = torch.where(m_straight, lat_str, torch.where(m_diag, lat_diag, lat_turn))
    lat_mag = lat_mag.clamp(MIN_LATERAL_CLEARANCE, MAX_LATERAL_REACH)
    dy = sign_y * lat_mag

    # Toe yaw dpsi (outward turns can be wider than inward pigeon-toed turns on G1 hip_yaw)
    dpsi_turn = (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * (STEP_DYAW_MAX * s)
    dpsi_diag = (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * (0.20 * s)
    dpsi_small = (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * (0.08 * s)
    dpsi = torch.where(m_turn, dpsi_turn, torch.where(m_diag, dpsi_diag, dpsi_small))
    # Prevent inward toe-in collision: if sign_y * dpsi < STEP_DYAW_INWARD_MAX (-0.22 rad), clamp inward rotation
    signed_dpsi = sign_y * dpsi
    dpsi = sign_y * signed_dpsi.clamp(min=STEP_DYAW_INWARD_MAX, max=STEP_DYAW_MAX)

    ones = torch.ones(n, device=dev, dtype=dtype)
    dx_lo = ones * STEP_DX_BACK_MAX
    dx_hi = ones * STEP_DX_FWD_MAX
    lat_lo = ones * MIN_LATERAL_CLEARANCE
    lat_hi = ones * MAX_LATERAL_REACH
    dpsi_lo = ones * STEP_DYAW_INWARD_MAX
    dpsi_hi = ones * STEP_DYAW_MAX
    if is_closing_stop is not None:
        s_stop = s.clamp(min=0.4) if isinstance(s, torch.Tensor) else max(0.4, s)
        dx_stop = (-DS_MAX_STAGGER_X + (2.0 * DS_MAX_STAGGER_X) * torch.rand(n, device=dev, dtype=dtype)) * s_stop
        dy_stop = sign_y * (0.22 + 0.04 * torch.rand(n, device=dev, dtype=dtype))
        dpsi_stop = (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * 0.08
        dx = torch.where(is_closing_stop, dx_stop, dx)
        dy = torch.where(is_closing_stop, dy_stop, dy)
        dpsi = torch.where(is_closing_stop, dpsi_stop, dpsi)
        stop_dx_lim = ones * (DS_MAX_STAGGER_X * s_stop)
        dx_lo = torch.where(is_closing_stop, -stop_dx_lim, dx_lo)
        dx_hi = torch.where(is_closing_stop, stop_dx_lim, dx_hi)
        lat_lo = torch.where(is_closing_stop, ones * 0.22, lat_lo)
        lat_hi = torch.where(is_closing_stop, ones * 0.26, lat_hi)
        dpsi_lo = torch.where(is_closing_stop, ones * -0.08, dpsi_lo)
        dpsi_hi = torch.where(is_closing_stop, ones * 0.08, dpsi_hi)

    dx, dy, dpsi = _project_rel_step_feasible(
        dx,
        dy,
        dpsi,
        sign_y,
        dx_lo=dx_lo,
        dx_hi=dx_hi,
        lat_lo=lat_lo,
        lat_hi=lat_hi,
        dpsi_signed_lo=dpsi_lo,
        dpsi_signed_hi=dpsi_hi,
    )
    dz = torch.zeros(n, device=dev, dtype=dtype)
    return dx, dy, dz, dpsi


def sample_step_duration(n: int, device: torch.device, step_scale: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Sample variable step duration ``T_k in [0.30, 0.55]`` s (narrower near 0.42 s at early curriculum)."""
    s = _clamp_step_scale(step_scale, device, torch.float32)
    mid = 0.42
    lo = mid - (mid - STEP_T_MIN) * (0.35 + 0.65 * s)
    hi = mid + (STEP_T_MAX - mid) * (0.35 + 0.65 * s)
    return (lo + (hi - lo) * torch.rand(n, device=device, dtype=torch.float32)).clamp(STEP_T_MIN, STEP_T_MAX)


def apply_world_rel_step(
    p_ref_w: torch.Tensor,
    psi_ref_w: torch.Tensor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    dz: torch.Tensor,
    dpsi: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose relative footstep ``(dx, dy, dz, dpsi)`` in ``(p_ref_w, psi_ref_w)`` -> ``(p_new_w, psi_new_w)``."""
    wx, wy = _rot2d_fwd(psi_ref_w, dx, dy)
    p_new = torch.stack([p_ref_w[..., 0] + wx, p_ref_w[..., 1] + wy, p_ref_w[..., 2] + dz], dim=-1)
    psi_new = _wrap_angle(psi_ref_w + dpsi)
    return p_new, psi_new


def sample_gait_bout(
    n: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample correlated 4-12 step gait bouts (Wave 2 / P1 #1) using pure branchless tensor ops.

    Returns:
        bout_type: ``(n,)`` int64 in ``0..7``:
            0=forward cruise (24%), 1=backward cruise (10%), 2=left strafe (10%), 3=right strafe (10%),
            4=sustained arc turn (16%), 5=in-place turn (10%), 6=accel/decel ramp (10%), 7=mixed random (10%).
        bout_rem: ``(n,)`` int64 remaining steps in ``[BOUT_STEPS_MIN, BOUT_STEPS_MAX]`` (4..12).
        bout_cmd: ``(n, 4)`` float ``[dx_base, lat_shift, dpsi_base, dx_slope]`` at full ``step_scale=1.0``.
    """
    u = torch.rand(n, device=device, dtype=dtype)
    bout_type = torch.where(
        u < 0.24,
        torch.full((n,), BOUT_FWD_CRUISE, dtype=torch.long, device=device),
        torch.where(
            u < 0.34,
            torch.full((n,), BOUT_BWD_CRUISE, dtype=torch.long, device=device),
            torch.where(
                u < 0.44,
                torch.full((n,), BOUT_STRAFE_LEFT, dtype=torch.long, device=device),
                torch.where(
                    u < 0.54,
                    torch.full((n,), BOUT_STRAFE_RIGHT, dtype=torch.long, device=device),
                    torch.where(
                        u < 0.70,
                        torch.full((n,), BOUT_ARC_TURN, dtype=torch.long, device=device),
                        torch.where(
                            u < 0.80,
                            torch.full((n,), BOUT_INPLACE_TURN, dtype=torch.long, device=device),
                            torch.where(
                                u < 0.90,
                                torch.full((n,), BOUT_ACCEL_DECEL, dtype=torch.long, device=device),
                                torch.full((n,), BOUT_MIXED_RANDOM, dtype=torch.long, device=device),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    bout_rem = torch.randint(BOUT_STEPS_MIN, BOUT_STEPS_MAX + 1, (n,), dtype=torch.long, device=device)

    zeros = torch.zeros(n, device=device, dtype=dtype)
    yaw_sign = torch.where(torch.rand(n, device=device) < 0.5, torch.ones_like(zeros), -torch.ones_like(zeros))
    small_dpsi = (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * 0.03

    # Forward cruise: dx in [0.18, 0.31] m fits cleanly under ||p2-p0|| / T_2 <= V_SWING_MAX=1.10 at T_2 <= 0.55 s.
    dx_fwd = 0.18 + 0.13 * torch.rand(n, device=device, dtype=dtype)
    dx_bwd = -0.22 + 0.13 * torch.rand(n, device=device, dtype=dtype)
    dx_strf = -0.04 + 0.09 * torch.rand(n, device=device, dtype=dtype)
    lat_strf = 0.05 + 0.06 * torch.rand(n, device=device, dtype=dtype)
    dx_arc = 0.12 + 0.14 * torch.rand(n, device=device, dtype=dtype)
    dpsi_arc = yaw_sign * (0.12 + 0.22 * torch.rand(n, device=device, dtype=dtype))
    dx_inp = (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * 0.03
    dpsi_inp = yaw_sign * (0.14 + 0.26 * torch.rand(n, device=device, dtype=dtype))

    is_accel = torch.rand(n, device=device) < 0.5
    dx_r0_a = 0.02 + 0.10 * torch.rand(n, device=device, dtype=dtype)
    dx_r1_a = 0.24 + 0.14 * torch.rand(n, device=device, dtype=dtype)
    dx_r0_d = 0.24 + 0.12 * torch.rand(n, device=device, dtype=dtype)
    dx_r1_d = -0.10 + 0.16 * torch.rand(n, device=device, dtype=dtype)
    dx_ramp0 = torch.where(is_accel, dx_r0_a, dx_r0_d)
    dx_ramp1 = torch.where(is_accel, dx_r1_a, dx_r1_d)
    dx_slope_ramp = (dx_ramp1 - dx_ramp0) / bout_rem.to(dtype=dtype).clamp(min=1.0)

    dx_base = torch.where(
        bout_type == BOUT_FWD_CRUISE,
        dx_fwd,
        torch.where(
            bout_type == BOUT_BWD_CRUISE,
            dx_bwd,
            torch.where(
                (bout_type == BOUT_STRAFE_LEFT) | (bout_type == BOUT_STRAFE_RIGHT),
                dx_strf,
                torch.where(
                    bout_type == BOUT_ARC_TURN,
                    dx_arc,
                    torch.where(
                        bout_type == BOUT_INPLACE_TURN,
                        dx_inp,
                        torch.where(bout_type == BOUT_ACCEL_DECEL, dx_ramp0, zeros),
                    ),
                ),
            ),
        ),
    )
    lat_shift = torch.where(
        bout_type == BOUT_STRAFE_LEFT,
        lat_strf,
        torch.where(bout_type == BOUT_STRAFE_RIGHT, -lat_strf, zeros),
    )
    dpsi_base = torch.where(
        bout_type == BOUT_ARC_TURN,
        dpsi_arc,
        torch.where(bout_type == BOUT_INPLACE_TURN, dpsi_inp, small_dpsi),
    )
    dx_slope = torch.where(bout_type == BOUT_ACCEL_DECEL, dx_slope_ramp, zeros)
    bout_cmd = torch.stack([dx_base, lat_shift, dpsi_base, dx_slope], dim=-1)
    return bout_type, bout_rem, bout_cmd


def _advance_bout_state(
    bout_type: torch.Tensor,
    bout_rem: torch.Tensor,
    bout_cmd: torch.Tensor,
    advance_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decrement remaining bout step count, step accel/decel ramp, and resample expired bouts branchlessly."""
    n = bout_type.shape[0]
    dev = bout_type.device
    dtype = bout_cmd.dtype
    rem_dec = bout_rem - 1
    dx_next = (bout_cmd[:, 0] + bout_cmd[:, 3]).clamp(STEP_DX_BACK_MAX, STEP_DX_FWD_MAX)
    cmd_stepped = torch.stack([dx_next, bout_cmd[:, 1], bout_cmd[:, 2], bout_cmd[:, 3]], dim=-1)

    fresh_type, fresh_rem, fresh_cmd = sample_gait_bout(n, dev, dtype=dtype)
    expired = rem_dec <= 0
    bt_upd = torch.where(expired, fresh_type, bout_type)
    br_upd = torch.where(expired, fresh_rem, rem_dec)
    bc_upd = torch.where(expired.unsqueeze(-1), fresh_cmd, cmd_stepped)

    return (
        torch.where(advance_mask, bt_upd, bout_type),
        torch.where(advance_mask, br_upd, bout_rem),
        torch.where(advance_mask.unsqueeze(-1), bc_upd, bout_cmd),
    )


def sample_bout_relative_footstep(
    swing_is_left: torch.Tensor,
    bout_type: torch.Tensor,
    bout_cmd: torch.Tensor,
    *,
    step_scale: float | torch.Tensor = 1.0,
    is_closing_stop: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw a relative footstep ``(dx, dy, dz, dpsi)`` following the per-env correlated gait bout."""
    dev = swing_is_left.device
    n = swing_is_left.shape[0]
    dtype = bout_cmd.dtype
    s = _clamp_step_scale(step_scale, dev, dtype)
    sign_y = torch.where(swing_is_left, torch.ones(n, device=dev, dtype=dtype), -torch.ones(n, device=dev, dtype=dtype))

    # Correlated bout candidate with mild per-step natural jitter
    dx_jit = (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * 0.025
    lat_jit = (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * 0.015
    dpsi_jit = (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * 0.03

    dx_b = ((bout_cmd[:, 0] + dx_jit) * s).clamp(STEP_DX_BACK_MAX, STEP_DX_FWD_MAX)
    # Positive lat_shift = strafe LEFT: left swing opens (+lat_shift), right swing closes (-lat_shift).
    lat_b = (NOMINAL_STANCE_WIDTH + (sign_y * bout_cmd[:, 1] + lat_jit) * s).clamp(
        MIN_LATERAL_CLEARANCE, MAX_LATERAL_REACH
    )
    dy_b = sign_y * lat_b
    dpsi_raw = (bout_cmd[:, 2] + dpsi_jit) * s
    dpsi_b = sign_y * (sign_y * dpsi_raw).clamp(min=STEP_DYAW_INWARD_MAX, max=STEP_DYAW_MAX)

    # Mixed random bout falls back to the diverse i.i.d. step family mixture
    dx_r, dy_r, dz_r, dpsi_r = sample_relative_footstep(
        swing_is_left, step_scale=step_scale, is_closing_stop=is_closing_stop
    )
    dx_r, dy_r, dz_r, dpsi_r = dx_r.to(dtype), dy_r.to(dtype), dz_r.to(dtype), dpsi_r.to(dtype)
    is_mix = bout_type == BOUT_MIXED_RANDOM
    dx = torch.where(is_mix, dx_r, dx_b)
    dy = torch.where(is_mix, dy_r, dy_b)
    dpsi = torch.where(is_mix, dpsi_r, dpsi_b)

    ones = torch.ones(n, device=dev, dtype=dtype)
    dx_lo = ones * STEP_DX_BACK_MAX
    dx_hi = ones * STEP_DX_FWD_MAX
    lat_lo = ones * MIN_LATERAL_CLEARANCE
    lat_hi = ones * MAX_LATERAL_REACH
    dpsi_lo = ones * STEP_DYAW_INWARD_MAX
    dpsi_hi = ones * STEP_DYAW_MAX
    if is_closing_stop is not None:
        # Reuse the exact closing-stop draw already computed in sample_relative_footstep when is_closing_stop=True.
        dx = torch.where(is_closing_stop, dx_r, dx)
        dy = torch.where(is_closing_stop, dy_r, dy)
        dpsi = torch.where(is_closing_stop, dpsi_r, dpsi)
        s_stop = s.clamp(min=0.4) if isinstance(s, torch.Tensor) else max(0.4, s)
        stop_dx_lim = ones * (DS_MAX_STAGGER_X * s_stop)
        dx_lo = torch.where(is_closing_stop, -stop_dx_lim, dx_lo)
        dx_hi = torch.where(is_closing_stop, stop_dx_lim, dx_hi)
        lat_lo = torch.where(is_closing_stop, ones * 0.22, lat_lo)
        lat_hi = torch.where(is_closing_stop, ones * 0.26, lat_hi)
        dpsi_lo = torch.where(is_closing_stop, ones * -0.08, dpsi_lo)
        dpsi_hi = torch.where(is_closing_stop, ones * 0.08, dpsi_hi)

    dx, dy, dpsi = _project_rel_step_feasible(
        dx,
        dy,
        dpsi,
        sign_y,
        dx_lo=dx_lo,
        dx_hi=dx_hi,
        lat_lo=lat_lo,
        lat_hi=lat_hi,
        dpsi_signed_lo=dpsi_lo,
        dpsi_signed_hi=dpsi_hi,
    )
    return dx, dy, dz_r, dpsi


def sample_boundary_extreme_footstep(
    swing_is_left: torch.Tensor,
    *,
    step_scale: float | torch.Tensor = 1.0,
    is_closing_stop: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample extreme kinematically valid boundary steps along ``planner/types.py`` edges (Gen 2+ Bucket 1).

    Biases draws toward all six kinematic/timing envelope boundaries (max forward stride, max backward
    stride, max outward lateral reach, tight anti-crossover inner clearance, max outward/inward yaw spin,
    and coupled ellipsoid-edge diagonal + fast/slow duration) while projecting onto exact B4 bounds
    (bidirectional ``>= 0.15 m`` anti-crossover + coupled ellipsoid ``<= 1.35``) to supply hallucination-free
    real marginal/negative samples for ``StepOutcomeBuffer``.
    """
    dev = swing_is_left.device
    n = int(swing_is_left.shape[0])
    dtype = torch.float32
    s = _clamp_step_scale(step_scale, dev, dtype)
    ones = torch.ones(n, device=dev, dtype=dtype)
    sign_y = torch.where(swing_is_left, ones, -ones)

    u = torch.rand(n, device=dev, dtype=dtype)
    r0 = u < 0.20  # max forward stride
    r1 = (u >= 0.20) & (u < 0.35)  # max backward stride
    r2 = (u >= 0.35) & (u < 0.50)  # max outward lateral reach
    r3 = (u >= 0.50) & (u < 0.65)  # tight anti-crossover inner edge
    r4 = (u >= 0.65) & (u < 0.85)  # max outward / inward yaw spin
    # r5 = u >= 0.85: coupled ellipsoid-edge diagonal + fast/slow duration

    u1 = torch.rand(n, device=dev, dtype=dtype)
    u2 = torch.rand(n, device=dev, dtype=dtype)
    u3 = torch.rand(n, device=dev, dtype=dtype)
    u4 = torch.rand(n, device=dev, dtype=dtype)

    # Regime 0: max forward stride
    dx_0 = 0.30 + (STEP_DX_FWD_MAX - 0.30) * u1
    lat_0 = 0.18 + 0.12 * u2
    yaw_s_0 = -0.10 + 0.28 * u3
    t_0 = STEP_T_MIN + 0.08 * u4

    # Regime 1: max backward stride
    dx_1 = STEP_DX_BACK_MAX + (-0.16 - STEP_DX_BACK_MAX) * u1
    lat_1 = 0.18 + 0.12 * u2
    yaw_s_1 = -0.10 + 0.24 * u3
    t_1 = STEP_T_MIN + 0.12 * u4

    # Regime 2: max outward lateral reach
    dx_2 = -0.14 + 0.38 * u1
    lat_2 = 0.31 + (MAX_LATERAL_REACH - 0.31) * u2
    yaw_s_2 = -0.12 + 0.37 * u3
    t_2 = STEP_T_MIN + 0.14 * u4

    # Regime 3: tight anti-crossover inner edge
    dx_3 = -0.12 + 0.34 * u1
    lat_3 = MIN_LATERAL_CLEARANCE + 0.025 * u2
    yaw_s_3 = -0.18 + 0.33 * u3
    t_3 = STEP_T_MIN + 0.14 * u4

    # Regime 4: max outward (50%) / inward (50%) yaw spin
    out_yaw = torch.rand(n, device=dev, dtype=dtype) < 0.5
    dx_4 = -0.10 + 0.30 * u1
    lat_4 = 0.18 + 0.14 * u2
    yaw_s_4 = torch.where(
        out_yaw,
        0.34 + (STEP_DYAW_MAX - 0.34) * u3,
        STEP_DYAW_INWARD_MAX + (-0.15 - STEP_DYAW_INWARD_MAX) * u3,
    )
    t_4 = STEP_T_MIN + 0.12 * u4

    # Regime 5: combined ellipsoid-edge diagonal + extreme fast/slow duration
    fwd_diag = torch.rand(n, device=dev, dtype=dtype) < 0.55
    wide_diag = torch.rand(n, device=dev, dtype=dtype) < 0.55
    out_diag = torch.rand(n, device=dev, dtype=dtype) < 0.55
    fast_t = torch.rand(n, device=dev, dtype=dtype) < 0.5
    dx_5 = torch.where(
        fwd_diag,
        0.28 + (STEP_DX_FWD_MAX - 0.28) * u1,
        STEP_DX_BACK_MAX + (-0.15 - STEP_DX_BACK_MAX) * u1,
    )
    lat_5 = torch.where(
        wide_diag,
        0.31 + (MAX_LATERAL_REACH - 0.31) * u2,
        MIN_LATERAL_CLEARANCE + 0.03 * u2,
    )
    yaw_s_5 = torch.where(
        out_diag,
        0.28 + (STEP_DYAW_MAX - 0.28) * u3,
        STEP_DYAW_INWARD_MAX + (-0.14 - STEP_DYAW_INWARD_MAX) * u3,
    )
    t_5 = torch.where(fast_t, STEP_T_MIN + 0.04 * u4, 0.50 + (STEP_T_MAX - 0.50) * u4)

    dx_raw = torch.where(
        r0, dx_0, torch.where(r1, dx_1, torch.where(r2, dx_2, torch.where(r3, dx_3, torch.where(r4, dx_4, dx_5))))
    )
    lat_raw = torch.where(
        r0, lat_0, torch.where(r1, lat_1, torch.where(r2, lat_2, torch.where(r3, lat_3, torch.where(r4, lat_4, lat_5))))
    )
    yaw_s_raw = torch.where(
        r0,
        yaw_s_0,
        torch.where(r1, yaw_s_1, torch.where(r2, yaw_s_2, torch.where(r3, yaw_s_3, torch.where(r4, yaw_s_4, yaw_s_5)))),
    )
    t_raw = torch.where(
        r0, t_0, torch.where(r1, t_1, torch.where(r2, t_2, torch.where(r3, t_3, torch.where(r4, t_4, t_5))))
    )

    # Scale excursions around neutral stance (0, NOMINAL_STANCE_WIDTH, 0) by step_scale.
    dx_s = dx_raw * s
    lat_s = (NOMINAL_STANCE_WIDTH + (lat_raw - NOMINAL_STANCE_WIDTH) * s).clamp(
        MIN_LATERAL_CLEARANCE, MAX_LATERAL_REACH
    )
    dy_s = sign_y * lat_s
    dpsi_s = sign_y * (yaw_s_raw * s)
    t_dur = (0.42 + (t_raw - 0.42) * (0.35 + 0.65 * s)).clamp(STEP_T_MIN, STEP_T_MAX)

    # Exact fp64 B4 projection guarantees bidirectional >= 0.15 m anti-crossover & ellipsoid <= 1.35.
    dx_p, dy_p, dpsi_p = _project_queue_step_b4(dx_s, dy_s, dpsi_s, sign_y)

    if is_closing_stop is not None:
        dx_c, dy_c, _, dpsi_c = sample_relative_footstep(
            swing_is_left, step_scale=step_scale, is_closing_stop=is_closing_stop
        )
        dx_p = torch.where(is_closing_stop, dx_c.to(dtype), dx_p)
        dy_p = torch.where(is_closing_stop, dy_c.to(dtype), dy_p)
        dpsi_p = torch.where(is_closing_stop, dpsi_c.to(dtype), dpsi_p)

    dz = torch.zeros(n, device=dev, dtype=dtype)
    return dx_p, dy_p, dz, dpsi_p, t_dur


def enforce_step_feasibility(
    p_prev_w: torch.Tensor,
    psi_prev_w: torch.Tensor,
    p_ref_w: torch.Tensor,
    psi_ref_w: torch.Tensor,
    dx: torch.Tensor,
    dy: torch.Tensor,
    dz: torch.Tensor,
    dpsi: torch.Tensor,
    t_dur: torch.Tensor,
    swing_is_left: torch.Tensor,
    *,
    t_prev_dur: torch.Tensor | None = None,
    is_closing_stop: torch.Tensor | None = None,
    step_scale: float | torch.Tensor = 1.0,
    stand_pelvis_z: float = G1_COM_HEIGHT,
    enforce_vel_continuity: bool = True,
    _allow_lengthen_t: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Enforce ``||p_new - p_prev||_xy / T <= V_SWING_MAX``, reverse ``F_land`` anti-crossover, ellipsoid reach, and 3D-LIPM continuity (SE(2)-invariant).

    ``p_prev_w`` is the swinging foot's starting world position (e.g. ``p0_w`` when planning ``u_2`` from ``p1_w``).
    First projects ``(dx, dy, dpsi)`` onto box ∩ reverse ``F_land`` ∩ reach ellipsoid, lengthens ``t_dur`` within
    ``[STEP_T_MIN, STEP_T_MAX]``, then clamps ``(dx, dy)`` inside the feasible stance-relative box intersected with
    the ``V_SWING_MAX * t_dur`` disk around ``p_prev_w`` and re-enforces ellipsoid & reverse ``F_land`` bounds.
    """
    dev = dx.device
    dtype = dx.dtype
    n = dx.shape[0]
    ones = torch.ones(n, device=dev, dtype=dtype)
    sign_y = torch.where(swing_is_left, ones, -ones)
    s = _clamp_step_scale(step_scale, dev, dtype)
    s_stop = s.clamp(min=0.4) if isinstance(s, torch.Tensor) else max(0.4, float(s))

    dx_lo_base = ones * STEP_DX_BACK_MAX
    dx_hi_base = ones * STEP_DX_FWD_MAX
    lat_lo_base = ones * MIN_LATERAL_CLEARANCE
    lat_hi_base = ones * MAX_LATERAL_REACH
    dpsi_lim_lo = (
        torch.where(is_closing_stop, ones * -0.08, ones * STEP_DYAW_INWARD_MAX)
        if is_closing_stop is not None
        else ones * STEP_DYAW_INWARD_MAX
    )
    dpsi_lim_hi = (
        torch.where(is_closing_stop, ones * 0.08, ones * STEP_DYAW_MAX)
        if is_closing_stop is not None
        else ones * STEP_DYAW_MAX
    )
    if is_closing_stop is not None:
        stop_dx_lim = ones * (DS_MAX_STAGGER_X * s_stop)
        dx_lo = torch.where(is_closing_stop, -stop_dx_lim, dx_lo_base)
        dx_hi = torch.where(is_closing_stop, stop_dx_lim, dx_hi_base)
        lat_lo = torch.where(is_closing_stop, ones * 0.22, lat_lo_base)
        lat_hi = torch.where(is_closing_stop, ones * 0.26, lat_hi_base)
    else:
        dx_lo, dx_hi, lat_lo, lat_hi = dx_lo_base, dx_hi_base, lat_lo_base, lat_hi_base

    # Express p_prev_w in F_{p_ref} so all feasibility bounds are strictly SE(2)-invariant.
    c_ref, s_ref = torch.cos(psi_ref_w), torch.sin(psi_ref_w)
    prev_in_ref = _rot2d_inv(c_ref, s_ref, p_prev_w[:, :2] - p_ref_w[:, :2])
    x0 = prev_in_ref[:, 0]
    y0 = prev_in_ref[:, 1]

    t_out = t_dur.to(device=dev, dtype=dtype).clamp(STEP_T_MIN, STEP_T_MAX)
    dx_out = torch.maximum(torch.minimum(dx, dx_hi), dx_lo)
    lat_out = torch.maximum(torch.minimum(sign_y * dy, lat_hi), lat_lo)
    dy_out = sign_y * lat_out
    dpsi_out = sign_y * torch.maximum(torch.minimum(sign_y * dpsi, dpsi_lim_hi), dpsi_lim_lo)

    # 1. Step-to-step longitudinal velocity continuity (prevents physically uncapturable full-speed reversals).
    if enforce_vel_continuity and t_prev_dur is not None:
        t_prev_eff = t_prev_dur.to(device=dev, dtype=dtype).clamp(min=STEP_T_MIN)
        v1_x = (-x0) / t_prev_eff
        dx_vmin = (v1_x - STEP_DV_MAX) * t_out
        dx_vmax = (v1_x + STEP_DV_MAX) * t_out
        dx_cont = torch.maximum(torch.minimum(dx_out, dx_vmax), dx_vmin)
        dx_cont = torch.maximum(torch.minimum(dx_cont, dx_hi), dx_lo)
        if is_closing_stop is not None:
            dx_out = torch.where(is_closing_stop, dx_out, dx_cont)
        else:
            dx_out = dx_cont

    # 1b. Enforce box ∩ reverse F_land anti-crossover ∩ coupled reachability ellipsoid.
    dx_out, dy_out, dpsi_out = _project_rel_step_feasible(
        dx_out,
        dy_out,
        dpsi_out,
        sign_y,
        dx_lo=dx_lo,
        dx_hi=dx_hi,
        lat_lo=lat_lo,
        lat_hi=lat_hi,
        dpsi_signed_lo=dpsi_lim_lo,
        dpsi_signed_hi=dpsi_lim_hi,
    )
    lat_out = sign_y * dy_out

    # 2. Lengthen t_dur within [STEP_T_MIN, STEP_T_MAX] for 3D-LIPM DCM offset & swing speed feasibility.
    v_lim = V_SWING_MAX - 1.0e-4
    dist_prev = torch.sqrt((dx_out - x0) ** 2 + (dy_out - y0) ** 2 + 1.0e-12)
    if _allow_lengthen_t:
        omega_0 = math.sqrt(GRAVITY_ACCEL / max(float(stand_pelvis_z), 0.20))
        step_len = torch.sqrt(dx_out * dx_out + dy_out * dy_out + 1.0e-12)
        end_len = torch.where(is_closing_stop, 0.5 * step_len, step_len) if is_closing_stop is not None else step_len
        t_dcm_req = torch.log((end_len / DCM_CAP_OFFSET_MAX).clamp(min=1.0)) / omega_0
        t_sw_req = dist_prev / v_lim
        t_out = torch.maximum(t_out, torch.maximum(t_dcm_req, t_sw_req)).clamp(STEP_T_MIN, STEP_T_MAX)

    # 3. If dist_prev still exceeds V_SWING_MAX * t_out, clamp (dx, dy) inside disk ∩ box.
    rad = v_lim * t_out
    over = dist_prev > rad
    y0_signed = sign_y * y0
    lat_pull = torch.maximum(torch.minimum(y0_signed, lat_hi), lat_lo)
    lat_need_pull = (dy_out - y0).abs() > rad
    lat_fix = torch.where(lat_need_pull, lat_pull, lat_out)
    dy_fix = sign_y * lat_fix
    max_ddx = torch.sqrt((rad * rad - (dy_fix - y0) ** 2).clamp(min=0.0))
    dx_fix = x0 + (dx_out - x0).clamp(-max_ddx, max_ddx)
    dx_fix = torch.maximum(torch.minimum(dx_fix, dx_hi), dx_lo)

    dx_out = torch.where(over, dx_fix, dx_out)
    dy_out = torch.where(over, dy_fix, dy_out)
    lat_out = sign_y * dy_out

    # 4. Post-disk safety pass: keep (dx_out, dy_out) inside ell_xy <= ELLIPSOID_LIMIT (without leaving the disk)
    #    and shrink |dpsi| toward 0 via closed-form acos so reverse F_land & ellipsoid hold simultaneously.
    dx_lim = torch.where(
        dx_out >= 0.0,
        torch.full_like(dx_out, G1_MAX_DX_FWD),
        torch.full_like(dx_out, G1_MAX_DX_BWD),
    )
    dy_off = lat_out - NOMINAL_STANCE_WIDTH
    ell_xy = (dx_out / dx_lim) ** 2 + (dy_off / 0.16) ** 2
    over_xy = over & (ell_xy > ELLIPSOID_LIMIT)
    sc_xy = torch.sqrt((ELLIPSOID_LIMIT / ell_xy.clamp(min=1.0e-12)).clamp(max=1.0)) * (1.0 - 1.0e-5)
    dx_sh = dx_out * sc_xy
    lat_sh = NOMINAL_STANCE_WIDTH + dy_off * sc_xy
    dy_sh = sign_y * lat_sh
    dist_sh = torch.sqrt((dx_sh - x0) ** 2 + (dy_sh - y0) ** 2 + 1.0e-12)
    # If neutral-shrunk point fell outside disk (only possible for extreme synthetic p_prev), step from (x0, y0)
    # along the chord toward neutral stance (0, sign_y * NOMINAL_STANCE_WIDTH) to the disk boundary.
    y_nom = sign_y * NOMINAL_STANCE_WIDTH
    d_nom = torch.sqrt(x0 * x0 + (y_nom - y0) ** 2 + 1.0e-12)
    frac_nom = (rad / d_nom).clamp(max=1.0)
    dx_ch = torch.maximum(torch.minimum(x0 * (1.0 - frac_nom), dx_hi), dx_lo)
    lat_ch = torch.maximum(torch.minimum(sign_y * (y0 + frac_nom * (y_nom - y0)), lat_hi), lat_lo)
    use_sh = dist_sh <= rad
    dx_out = torch.where(over_xy, torch.where(use_sh, dx_sh, dx_ch), dx_out)
    lat_out = torch.where(over_xy, torch.where(use_sh, lat_sh, lat_ch), lat_out)
    dy_out = sign_y * lat_out

    dpsi_out = _clamp_dpsi_rev_and_ell(
        dx_out, lat_out, dpsi_out, sign_y, dpsi_lim_lo, dpsi_lim_hi
    )
    return dx_out, dy_out, dz, dpsi_out, t_out


def sample_next_step(
    p0_w: torch.Tensor,
    psi0_w: torch.Tensor,
    p1_w: torch.Tensor,
    psi1_w: torch.Tensor,
    next_swing_is_left: torch.Tensor,
    *,
    t1_dur: torch.Tensor | None = None,
    step_scale: float | torch.Tensor = 1.0,
    is_closing_stop: torch.Tensor | None = None,
    bout_type: torch.Tensor | None = None,
    bout_cmd: torch.Tensor | None = None,
    stand_pelvis_z: float = 0.757,
    enforce_vel_continuity: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a correlated, velocity- & DCM-feasible next footstep ``(dx2, dy2, dz2, dpsi2, t2_dur)`` in ``F_{u1}``."""
    dev = p1_w.device
    dtype = p1_w.dtype
    n = p1_w.shape[0]
    if bout_type is not None and bout_cmd is not None:
        dx2, dy2, dz2, dpsi2 = sample_bout_relative_footstep(
            next_swing_is_left,
            bout_type,
            bout_cmd,
            step_scale=step_scale,
            is_closing_stop=is_closing_stop,
        )
    else:
        dx2, dy2, dz2, dpsi2 = sample_relative_footstep(
            next_swing_is_left,
            step_scale=step_scale,
            is_closing_stop=is_closing_stop,
        )
    dx2, dy2, dz2, dpsi2 = dx2.to(dtype), dy2.to(dtype), dz2.to(dtype), dpsi2.to(dtype)
    t2_dur = sample_step_duration(n, dev, step_scale=step_scale).to(dtype=dtype)
    return enforce_step_feasibility(
        p0_w,
        psi0_w,
        p1_w,
        psi1_w,
        dx2,
        dy2,
        dz2,
        dpsi2,
        t2_dur,
        next_swing_is_left,
        t_prev_dur=t1_dur,
        is_closing_stop=is_closing_stop,
        step_scale=step_scale,
        stand_pelvis_z=stand_pelvis_z,
        enforce_vel_continuity=enforce_vel_continuity,
    )


def maybe_retarget_mid_swing(
    mode: torch.Tensor,
    phi: torch.Tensor,
    t1_dur: torch.Tensor,
    p0_w: torch.Tensor,
    psi0_w: torch.Tensor,
    p1_w: torch.Tensor,
    psi1_w: torch.Tensor,
    p2_w: torch.Tensor,
    psi2_w: torch.Tensor,
    stop_flag_2: torch.Tensor,
    *,
    p_swing_curr_w: torch.Tensor | None = None,
    retarget_mask: torch.Tensor,
    step_scale: float | torch.Tensor = 1.0,
    stop_flag_1: torch.Tensor | None = None,
    t2_dur: torch.Tensor | None = None,
    stand_pelvis_z: float = G1_COM_HEIGHT,
    return_t2_dur: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Apply online mid-swing re-target perturbation ONLY when ``phi <= 0.65`` and ``mode != DS_STOP``.

    Strictly enforces the hardware safety lock: ZERO modification for any row with ``phi > 0.70`` (in fact ``> 0.65``),
    clamps ``u_1_new`` inside the shrinking reachability disk ``||u1_new - p_swing(phi)||_xy <= v_max*(1-phi)*T_1``
    plus box ∩ reverse-``F_land`` ∩ reach ellipsoid, and enforces ``||p2 - p0||_xy / t2_dur <= V_SWING_MAX``
    (lengthening ``t2_dur`` within ``[STEP_T_MIN, STEP_T_MAX]`` when ``return_t2_dur=True``, then clamping inside
    disk ∩ box ∩ reverse-``F_land`` ∩ ellipsoid) on shifted lookahead ``u_2``.
    """
    eligible = retarget_mask & (mode != MODE_DS_STOP) & (phi <= RETARGET_PHI_MAX)

    dev = p1_w.device
    dtype = p1_w.dtype
    n = p1_w.shape[0]
    ones = torch.ones(n, device=dev, dtype=dtype)
    swing_is_left = mode == MODE_LEFT_SWING
    sign_y = torch.where(swing_is_left, ones, -ones)

    # Estimate current swing-foot XY if live FK not passed: linear interpolation from opposite side
    if p_swing_curr_w is None:
        wx_nom, wy_nom = _rot2d_fwd(psi0_w, torch.zeros_like(psi0_w), sign_y * NOMINAL_STANCE_WIDTH)
        p_sw_start = torch.stack([p0_w[:, 0] + wx_nom, p0_w[:, 1] + wy_nom, p0_w[:, 2]], dim=-1)
        alpha = (0.5 - 0.5 * torch.cos(math.pi * phi)).unsqueeze(-1)
        p_sw_est = (1.0 - alpha) * p_sw_start + alpha * p1_w
    else:
        p_sw_est = p_swing_curr_w

    raw_rad = V_SWING_MAX * (1.0 - phi).clamp(min=0.0) * t1_dur
    s_clamped = _clamp_step_scale(step_scale, dev, dtype)
    if isinstance(s_clamped, torch.Tensor):
        step_scale_t: torch.Tensor | None = s_clamped
        pert_rad = torch.minimum(raw_rad, RETARGET_PERT_CAP * s_clamped.clamp(min=0.3))
        s_stop: torch.Tensor | float = s_clamped.clamp(min=0.4)
    else:
        step_scale_t = None
        pert_rad = raw_rad.clamp(max=RETARGET_PERT_CAP * max(0.3, float(s_clamped)))
        s_stop = max(0.4, float(s_clamped))

    # Sample perturbation around original target p1_w within pert_rad, then clamp total remaining
    # distance from current swing foot p_sw_est using raw_rad (NOT pert_rad! Audit §2 P0 #5).
    ang = (2.0 * math.pi) * torch.rand(n, device=dev, dtype=dtype)
    r_draw = torch.sqrt(torch.rand(n, device=dev, dtype=dtype).clamp(min=1.0e-12)) * pert_rad
    cand_xy = p1_w[:, :2] + torch.stack([r_draw * torch.cos(ang), r_draw * torch.sin(ang)], dim=-1)
    delta_from_sw = cand_xy - p_sw_est[:, :2]
    dist = torch.sqrt((delta_from_sw ** 2).sum(-1) + 1.0e-12)
    scale = torch.minimum(ones, raw_rad / dist)
    new_xy_w = p_sw_est[:, :2] + delta_from_sw * scale.unsqueeze(-1)

    # Per-env phase scaling (no phi.mean() cross-env coupling! Audit §4 P2)
    dpsi_pert = (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * (0.12 * (1.0 - 0.5 * phi.clamp(0.0, 1.0)))
    rel_yaw_raw = _wrap_angle(psi1_w - psi0_w + dpsi_pert)

    # Project into F_stance (p0_w, psi0_w) enforcing box ∩ reverse F_land ∩ ellipsoid reach.
    c0, s0 = torch.cos(psi0_w), torch.sin(psi0_w)
    rel_xy = _rot2d_inv(c0, s0, new_xy_w - p0_w[:, :2])
    dx_lo = ones * STEP_DX_BACK_MAX
    dx_hi = ones * STEP_DX_FWD_MAX
    lat_lo = ones * MIN_LATERAL_CLEARANCE
    lat_hi = ones * MAX_LATERAL_REACH
    dpsi_lo = ones * STEP_DYAW_INWARD_MAX
    dpsi_hi = ones * STEP_DYAW_MAX
    is_stop1 = None if stop_flag_1 is None else (stop_flag_1 > 0.5)
    if is_stop1 is not None:
        stop_dx_lim = ones * (DS_MAX_STAGGER_X * s_stop)
        dx_lo = torch.where(is_stop1, -stop_dx_lim, dx_lo)
        dx_hi = torch.where(is_stop1, stop_dx_lim, dx_hi)
        lat_lo = torch.where(is_stop1, ones * 0.22, lat_lo)
        lat_hi = torch.where(is_stop1, ones * 0.26, lat_hi)
        dpsi_lo = torch.where(is_stop1, ones * -0.08, dpsi_lo)
        dpsi_hi = torch.where(is_stop1, ones * 0.08, dpsi_hi)
    dx_clamped, dy_clamped, rel_yaw = _project_rel_step_feasible(
        rel_xy[:, 0],
        rel_xy[:, 1],
        rel_yaw_raw,
        sign_y,
        dx_lo=dx_lo,
        dx_hi=dx_hi,
        lat_lo=lat_lo,
        lat_hi=lat_hi,
        dpsi_signed_lo=dpsi_lo,
        dpsi_signed_hi=dpsi_hi,
    )
    wx_c, wy_c = _rot2d_fwd(psi0_w, dx_clamped, dy_clamped)
    cand_c_xy = torch.stack([p0_w[:, 0] + wx_c, p0_w[:, 1] + wy_c], dim=-1)

    # Re-verify shrinking reachability radius raw_rad (and pert_rad when old p1_w was reachable) after projection.
    reach_ok = ((cand_c_xy - p_sw_est[:, :2]) ** 2).sum(-1) <= (raw_rad + 1.0e-5) ** 2
    p1_in_reach = ((p1_w[:, :2] - p_sw_est[:, :2]) ** 2).sum(-1) <= (raw_rad + 1.0e-5) ** 2
    pert_ok = (~p1_in_reach) | (((cand_c_xy - p1_w[:, :2]) ** 2).sum(-1) <= (pert_rad + 1.0e-5) ** 2)
    apply_mask = eligible & reach_ok & pert_ok

    psi1_cand = _wrap_angle(psi0_w + rel_yaw)
    p1_cand = torch.cat([cand_c_xy, p1_w[:, 2:3]], dim=-1)

    p1_out = torch.where(apply_mask.unsqueeze(-1), p1_cand, p1_w)
    psi1_out = torch.where(apply_mask, psi1_cand, psi1_w)

    # Smoothly adjust lookahead u_2 from p1_out preserving old relative displacement, then enforce
    # ||p2 - p0||_xy / t2_dur <= V_SWING_MAX (lengthening t2_dur when returned), reverse F_land, and ellipsoid.
    c1_old, s1_old = torch.cos(psi1_w), torch.sin(psi1_w)
    rel2_xy = _rot2d_inv(c1_old, s1_old, p2_w[:, :2] - p1_w[:, :2])
    dpsi2_raw = _wrap_angle(psi2_w - psi1_w)
    dz2_in = p2_w[:, 2] - p1_w[:, 2]
    is_stop2 = stop_flag_2 > 0.5
    if is_stop1 is not None:
        is_stop2 = is_stop2 | is_stop1
    t2_in = (
        torch.full((n,), STEP_T_MAX, device=dev, dtype=dtype)
        if t2_dur is None
        else t2_dur.to(device=dev, dtype=dtype)
    )
    dx2_f, dy2_f, dz2_f, dpsi2_f, t2_cand = enforce_step_feasibility(
        p0_w,
        psi0_w,
        p1_out,
        psi1_out,
        rel2_xy[:, 0],
        rel2_xy[:, 1],
        dz2_in,
        dpsi2_raw,
        t2_in,
        ~swing_is_left,
        t_prev_dur=t1_dur,
        is_closing_stop=is_stop2,
        step_scale=s_clamped if step_scale_t is None else step_scale_t,
        stand_pelvis_z=stand_pelvis_z,
        enforce_vel_continuity=False,
        _allow_lengthen_t=bool(return_t2_dur or t2_dur is None),
    )
    p2_cand, psi2_cand = apply_world_rel_step(p1_out, psi1_out, dx2_f, dy2_f, dz2_f, dpsi2_f)
    if is_stop1 is not None:
        p2_cand = torch.where(is_stop1.unsqueeze(-1), p0_w, p2_cand)
        psi2_cand = torch.where(is_stop1, psi0_w, psi2_cand)
        t2_cand = torch.where(is_stop1, t2_in, t2_cand)
    p2_out = torch.where(apply_mask.unsqueeze(-1), p2_cand, p2_w)
    psi2_out = torch.where(apply_mask, psi2_cand, psi2_w)
    if return_t2_dur:
        t2_out_base = t2_in if t2_dur is None else t2_dur.to(device=dev, dtype=t2_dur.dtype)
        t2_out = torch.where(apply_mask, t2_cand.to(dtype=t2_out_base.dtype), t2_out_base)
        return p1_out, psi1_out, p2_out, psi2_out, t2_out
    return p1_out, psi1_out, p2_out, psi2_out


# ---------------------------------------------------------------------- Pre-rolled (H+1) imagination horizon


@torch.no_grad()
def init_plan_state_from_robot_state(
    state: torch.Tensor,
    fk: G1Kinematics | None = None,
    *,
    step_scale: float = 1.0,
    ds_prob: float = 0.15,
    ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Synthesize a consistent initial ``synth_state`` dict from ``state (n, 71)`` (used in standalone tests / fallback)."""
    dev = state.device
    n = state.shape[0]
    p_l, psi_l, p_r, psi_r = fk_sole_centers_and_yaw(state, fk, ankle_poses=ankle_poses)
    floor_z = torch.zeros_like(psi_l)
    p_l_gnd = torch.stack([p_l[:, 0], p_l[:, 1], floor_z], dim=-1)
    p_r_gnd = torch.stack([p_r[:, 0], p_r[:, 1], floor_z], dim=-1)

    u = torch.rand(n, device=dev)
    is_ds = u < ds_prob
    is_l_sw = (~is_ds) & (torch.rand(n, device=dev) < 0.5)
    mode = torch.where(is_ds, MODE_DS_STOP, torch.where(is_l_sw, MODE_LEFT_SWING, MODE_RIGHT_SWING))

    p0_w = torch.where(is_l_sw.unsqueeze(-1), p_r_gnd, p_l_gnd)
    psi0_w = torch.where(is_l_sw, psi_r, psi_l)
    p_sw_gnd = torch.where(is_l_sw.unsqueeze(-1), p_l_gnd, p_r_gnd)
    psi_sw_gnd = torch.where(is_l_sw, psi_l, psi_r)

    bout_type, bout_rem, bout_cmd = sample_gait_bout(n, dev, dtype=p0_w.dtype)
    stop2 = (~is_ds) & (torch.rand(n, device=dev) < 0.18)
    dx1, dy1, dz1, dpsi1, t1_dur = sample_next_step(
        p_sw_gnd,
        psi_sw_gnd,
        p0_w,
        psi0_w,
        is_l_sw,
        step_scale=step_scale,
        bout_type=bout_type,
        bout_cmd=bout_cmd,
        enforce_vel_continuity=False,
    )
    p1_step, psi1_step = apply_world_rel_step(p0_w, psi0_w, dx1, dy1, dz1, dpsi1)
    p1_w = torch.where(is_ds.unsqueeze(-1), p_r_gnd, p1_step)
    psi1_w = torch.where(is_ds, psi_r, psi1_step)

    bt2, br2, bc2 = _advance_bout_state(bout_type, bout_rem, bout_cmd, ~is_ds)
    dx2, dy2, dz2, dpsi2, t2_dur = sample_next_step(
        p0_w,
        psi0_w,
        p1_w,
        psi1_w,
        ~is_l_sw,
        t1_dur=t1_dur,
        step_scale=step_scale,
        is_closing_stop=stop2,
        bout_type=bt2,
        bout_cmd=bc2,
    )
    p2_step, psi2_step = apply_world_rel_step(p1_w, psi1_w, dx2, dy2, dz2, dpsi2)
    wx_ds, wy_ds = _rot2d_fwd(psi1_w, torch.zeros_like(psi1_w), torch.full_like(psi1_w, NOMINAL_STANCE_WIDTH))
    p2_ds = torch.stack([p1_w[:, 0] + wx_ds, p1_w[:, 1] + wy_ds, p1_w[:, 2]], dim=-1)
    p2_w = torch.where(is_ds.unsqueeze(-1), p2_ds, p2_step)
    psi2_w = torch.where(is_ds, psi1_w, psi2_step)

    phi = torch.where(is_ds, torch.ones(n, device=dev, dtype=p0_w.dtype), torch.zeros(n, device=dev, dtype=p0_w.dtype))
    ds_hold_rem = torch.where(
        is_ds,
        0.40 + 0.80 * torch.rand(n, device=dev, dtype=p0_w.dtype),
        torch.zeros(n, device=dev, dtype=p0_w.dtype),
    )
    stop_flag_1 = is_ds.to(p0_w.dtype)
    stop_flag_2 = (is_ds | stop2).to(p0_w.dtype)
    retarget_done = torch.zeros(n, dtype=torch.bool, device=dev)

    return {
        "mode": mode.to(torch.long),
        "p0_w": p0_w,
        "psi0_w": psi0_w,
        "p1_w": p1_w,
        "psi1_w": psi1_w,
        "p2_w": p2_w,
        "psi2_w": psi2_w,
        "phi": phi,
        "t1_dur": t1_dur,
        "t2_dur": t2_dur,
        "stop_flag_1": stop_flag_1,
        "stop_flag_2": stop_flag_2,
        "ds_hold_rem": ds_hold_rem,
        "retarget_done": retarget_done,
        "bout_type": bt2,
        "bout_rem": br2,
        "bout_cmd": bc2,
    }


def _normalize_dt_tensor(
    dt: torch.Tensor,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Broadcast tensor ``dt`` (0-D, ``(1,)``, or ``(n,)``) to ``(dt_step >= 0, dt_pos)`` without CPU syncs."""
    dt_t = dt.to(device=device, dtype=dtype)
    if dt_t.ndim == 0 or (dt_t.ndim == 1 and dt_t.shape[0] == 1):
        dt_vec = dt_t.expand(n)
    elif dt_t.ndim == 1 and dt_t.shape[0] == n:
        dt_vec = dt_t
    else:
        raise ValueError(f"tensor dt must be 0-D or shape (1,) / ({n},), got {tuple(dt_t.shape)}")
    dt_pos = dt_vec > 0.0
    dt_step = torch.where(dt_pos, dt_vec, torch.zeros_like(dt_vec))
    return dt_step, dt_pos


def _advance_plan_one_tick(
    plan: dict[str, torch.Tensor],
    dt: float | torch.Tensor,
    *,
    step_scale: float | torch.Tensor = 1.0,
    retarget_prob: float | torch.Tensor = 0.0,
    stop_trans_prob: float | torch.Tensor = 0.18,
    p_swing_curr_w: torch.Tensor | None = None,
    p_l_curr_w: torch.Tensor | None = None,
    psi_l_curr_w: torch.Tensor | None = None,
    p_r_curr_w: torch.Tensor | None = None,
    psi_r_curr_w: torch.Tensor | None = None,
    _use_retarget: bool | None = None,
    _mask_inactive: bool = True,
    _dt_pos: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Advance batched discrete footstep plan by one ``dt`` control step without GPU->CPU syncs or redundant clones.

    When live sole poses ``(p_l_curr_w, psi_l_curr_w, p_r_curr_w, psi_r_curr_w)`` are provided (headings expected in
    ``[-pi, pi]`` as returned by ``atan2`` in ``sole_center_and_heading_from_ankle``), stance frames are re-anchored on
    discrete mode transitions (``cont_step``, ``enter_ds``, ``exit_ds``) while rigidly SE(2)-transforming downstream
    planned targets (preserving floor ``z`` and relative feasible steps). Non-transition ticks never alter
    ``(p1_w, psi1_w)`` via re-anchoring (preserving the ``phi > 0.70`` hardware freeze contract). Leaving all four live
    sole arguments ``None`` runs pure open-loop advancement (used for ``rollout_footstep_horizon`` imagination pre-roll).
    """
    live_args = (p_l_curr_w, psi_l_curr_w, p_r_curr_w, psi_r_curr_w)
    has_live_soles = all(x is not None for x in live_args)
    if any(x is not None for x in live_args) and not has_live_soles:
        raise ValueError(
            "p_l_curr_w, psi_l_curr_w, p_r_curr_w, and psi_r_curr_w must either all be provided or all be None"
        )

    mode = plan["mode"]
    p0_w = plan["p0_w"]
    psi0_w = plan["psi0_w"]
    p1_w = plan["p1_w"]
    psi1_w = plan["psi1_w"]
    p2_w = plan["p2_w"]
    psi2_w = plan["psi2_w"]
    phi = plan["phi"]
    t1_dur = plan["t1_dur"]
    t2_dur = plan["t2_dur"]
    stop_flag_2 = plan["stop_flag_2"]
    stop_flag_1_raw = plan.get("stop_flag_1")
    stop_flag_1 = (
        torch.zeros_like(stop_flag_2)
        if stop_flag_1_raw is None
        else stop_flag_1_raw.to(device=stop_flag_2.device, dtype=stop_flag_2.dtype)
    )
    ds_hold_rem = plan["ds_hold_rem"]
    retarget_done = plan["retarget_done"]

    dev = p0_w.device
    dtype = p0_w.dtype
    n = p0_w.shape[0]
    if "bout_type" in plan and "bout_rem" in plan and "bout_cmd" in plan:
        bout_type = plan["bout_type"].to(device=dev, dtype=torch.long)
        bout_rem = plan["bout_rem"].to(device=dev, dtype=torch.long)
        bout_cmd = plan["bout_cmd"].to(device=dev, dtype=dtype)
    else:
        # Backward compatibility for legacy plan dicts omitting bout keys: deterministic zero-rem -> sampled on transition.
        bout_type = torch.full((n,), BOUT_MIXED_RANDOM, dtype=torch.long, device=dev)
        bout_rem = torch.zeros((n,), dtype=torch.long, device=dev)
        bout_cmd = torch.zeros((n, 4), dtype=dtype, device=dev)

    if isinstance(dt, torch.Tensor):
        if _dt_pos is not None:
            dt_step = dt
            dt_pos: torch.Tensor | None = _dt_pos if _mask_inactive else None
        else:
            dt_step, dt_pos_norm = _normalize_dt_tensor(dt, n, dev, phi.dtype)
            dt_pos = dt_pos_norm if _mask_inactive else None
        orig_plan: dict[str, torch.Tensor] | None = (
            {
                "mode": mode,
                "p0_w": p0_w,
                "psi0_w": psi0_w,
                "p1_w": p1_w,
                "psi1_w": psi1_w,
                "p2_w": p2_w,
                "psi2_w": psi2_w,
                "phi": phi,
                "t1_dur": t1_dur,
                "t2_dur": t2_dur,
                "stop_flag_1": stop_flag_1,
                "stop_flag_2": stop_flag_2,
                "ds_hold_rem": ds_hold_rem,
                "retarget_done": retarget_done,
                "bout_type": bout_type,
                "bout_rem": bout_rem,
                "bout_cmd": bout_cmd,
            }
            if dt_pos is not None
            else None
        )
    else:
        dt_f = float(dt)
        if not (dt_f > 0.0):
            return {
                "mode": mode,
                "p0_w": p0_w,
                "psi0_w": psi0_w,
                "p1_w": p1_w,
                "psi1_w": psi1_w,
                "p2_w": p2_w,
                "psi2_w": psi2_w,
                "phi": phi,
                "t1_dur": t1_dur,
                "t2_dur": t2_dur,
                "stop_flag_1": stop_flag_1,
                "stop_flag_2": stop_flag_2,
                "ds_hold_rem": ds_hold_rem,
                "retarget_done": retarget_done,
                "bout_type": bout_type,
                "bout_rem": bout_rem,
                "bout_cmd": bout_cmd,
            }
        dt_step = dt_f
        dt_pos = None
        orig_plan = None

    if has_live_soles:
        assert p_l_curr_w is not None and psi_l_curr_w is not None
        assert p_r_curr_w is not None and psi_r_curr_w is not None
        p_l_live = p_l_curr_w.to(device=dev, dtype=dtype)
        psi_l_live = psi_l_curr_w.to(device=dev, dtype=dtype)
        p_r_live = p_r_curr_w.to(device=dev, dtype=dtype)
        psi_r_live = psi_r_curr_w.to(device=dev, dtype=dtype)
        if p_swing_curr_w is None:
            p_swing_curr_w = torch.where((mode == MODE_LEFT_SWING).unsqueeze(-1), p_l_live, p_r_live)
    is_ds = mode == MODE_DS_STOP
    is_step = ~is_ds

    # 1. Advance phase on active swing steps; decrement hold timer on DS-stop
    dphi = dt_step / t1_dur.clamp(min=STEP_T_MIN)
    phi_next = phi + dphi
    phi = torch.where(is_step, phi_next, torch.ones_like(phi))
    ds_hold_rem = torch.where(is_ds, ds_hold_rem - dt_step, ds_hold_rem)

    # 2. Optional mid-swing re-targeting strictly for phi <= 0.65 (NEVER when phi > 0.70!)
    # Exact discrete uniform hazard over [0.20, RETARGET_PHI_MAX]: total per-step probability == retarget_prob,
    # conditional trigger phase uniformly distributed across all ticks in the window (Audit §4 P2).
    do_retarget = (
        bool(_use_retarget)
        if _use_retarget is not None
        else (True if isinstance(retarget_prob, torch.Tensor) else float(retarget_prob) > 0.0)
    )
    if do_retarget:
        rp = (
            retarget_prob.to(device=dev, dtype=phi.dtype).clamp(0.0, 1.0)
            if isinstance(retarget_prob, torch.Tensor)
            else max(0.0, min(1.0, float(retarget_prob)))
        )
        dphi_safe = dphi.clamp(min=1.0e-6)
        phi_lo_win = 0.20 - 1.0e-6
        k_done = torch.floor(((phi - phi_lo_win) / dphi_safe).clamp(min=0.0))
        k_rem = torch.floor(((RETARGET_PHI_MAX - phi) / dphi_safe).clamp(min=0.0)) + 1.0
        k_tot = (k_done + k_rem).clamp(min=1.0)
        rp_thresh = (rp / (k_tot - rp * k_done).clamp(min=1.0e-6)).clamp(0.0, 1.0)
        in_win = is_step & (~retarget_done) & (phi >= phi_lo_win) & (phi <= RETARGET_PHI_MAX)
        trig = in_win & (torch.rand(n, device=dev, dtype=phi.dtype) < rp_thresh)
        p1_w, psi1_w, p2_w, psi2_w, t2_dur = maybe_retarget_mid_swing(
            mode=mode,
            phi=phi,
            t1_dur=t1_dur,
            p0_w=p0_w,
            psi0_w=psi0_w,
            p1_w=p1_w,
            psi1_w=psi1_w,
            p2_w=p2_w,
            psi2_w=psi2_w,
            stop_flag_2=stop_flag_2,
            p_swing_curr_w=p_swing_curr_w,
            retarget_mask=trig,
            step_scale=step_scale,
            stop_flag_1=stop_flag_1,
            t2_dur=t2_dur,
            return_t2_dur=True,
        )
        stop_flag_2 = torch.where(trig & (stop_flag_1 > 0.5), torch.ones_like(stop_flag_2), stop_flag_2)
        retarget_done = retarget_done | trig

    # 3. Handle swing touchdown transitions (phi >= 1.0) purely with branchless GPU tensor ops (zero CPU sync!)
    landed = is_step & (phi >= 1.0 - 1.0e-6)
    was_l_sw = mode == MODE_LEFT_SWING
    enter_ds = landed & (stop_flag_1 > 0.5)
    cont_step = landed & (~enter_ds)

    # Case 3a: Step 1 was the closing step into DS-stop -> canonicalize (L = F_0, R = F_1).
    # Anchor BOTH feet to their live planted poses (matching spawn) so neither foot is dragged (Audit §2 P0 #6).
    p_l_land = torch.where(was_l_sw.unsqueeze(-1), p1_w, p0_w)
    psi_l_land = torch.where(was_l_sw, psi1_w, psi0_w)
    p_r_land = torch.where(was_l_sw.unsqueeze(-1), p0_w, p1_w)
    psi_r_land = torch.where(was_l_sw, psi0_w, psi1_w)
    if has_live_soles:
        p_l_ds = torch.stack([p_l_live[:, 0], p_l_live[:, 1], p_l_land[:, 2]], dim=-1)
        psi_l_ds = psi_l_live
        p_r_ds = torch.stack([p_r_live[:, 0], p_r_live[:, 1], p_r_land[:, 2]], dim=-1)
        psi_r_ds = psi_r_live
    else:
        p_l_ds, psi_l_ds = p_l_land, psi_l_land
        p_r_ds, psi_r_ds = p_r_land, psi_r_land

    wx_ds, wy_ds = _rot2d_fwd(psi_r_ds, torch.zeros_like(psi_r_ds), torch.full_like(psi_r_ds, NOMINAL_STANCE_WIDTH))
    p2_ds = torch.stack([p_r_ds[:, 0] + wx_ds, p_r_ds[:, 1] + wy_ds, p_r_ds[:, 2]], dim=-1)

    p0_after_ds = torch.where(enter_ds.unsqueeze(-1), p_l_ds, p0_w)
    psi0_after_ds = torch.where(enter_ds, psi_l_ds, psi0_w)
    p1_after_ds = torch.where(enter_ds.unsqueeze(-1), p_r_ds, p1_w)
    psi1_after_ds = torch.where(enter_ds, psi_r_ds, psi1_w)
    p2_after_ds = torch.where(enter_ds.unsqueeze(-1), p2_ds, p2_w)
    psi2_after_ds = torch.where(enter_ds, psi_r_ds, psi2_w)
    mode_after_ds = torch.where(enter_ds, torch.full_like(mode, MODE_DS_STOP), mode)
    phi_after_ds = torch.where(enter_ds, torch.ones_like(phi), phi)
    sf1_after_ds = torch.where(enter_ds, torch.ones_like(stop_flag_1), stop_flag_1)
    sf2_after_ds = torch.where(enter_ds, torch.ones_like(stop_flag_2), stop_flag_2)
    ds_hold_rem = torch.where(enter_ds, 0.45 + 0.85 * torch.rand(n, device=dev, dtype=dtype), ds_hold_rem)
    ret_after_ds = torch.where(enter_ds, torch.zeros_like(retarget_done), retarget_done)

    # Case 3b: Continue stepping -> new stance F_0 <- old u_1 (re-anchored if live soles given),
    # new u_1 <- old u_2 (rigidly SE(2)-transformed), sample correlated feasible fresh u_2.
    new_mode = torch.where(was_l_sw, torch.full_like(mode, MODE_RIGHT_SWING), torch.full_like(mode, MODE_LEFT_SWING))
    new_l_sw = new_mode == MODE_LEFT_SWING
    if has_live_soles:
        live_st_p = torch.where(new_l_sw.unsqueeze(-1), p_r_live, p_l_live)
        live_st_psi = torch.where(new_l_sw, psi_r_live, psi_l_live)
        p0_cont = torch.stack([live_st_p[:, 0], live_st_p[:, 1], p1_w[:, 2]], dim=-1)
        psi0_cont = live_st_psi
        p1_cont, psi1_cont = _reanchor_se2_pose(p2_w, psi2_w, p1_w, psi1_w, p0_cont, psi0_cont)
    else:
        p0_cont, psi0_cont = p1_w, psi1_w
        p1_cont, psi1_cont = p2_w, psi2_w

    # Concentrate DS-stop transitions at bout ends so 4-12 step correlated bouts stay intact
    # while keeping stop_trans_prob == 0 strictly zero-stop and preserving healthy overall stop rate.
    at_bout_end = bout_rem <= 1
    new_stop1 = stop_flag_2 > 0.5
    if isinstance(stop_trans_prob, torch.Tensor):
        stp_base = stop_trans_prob.to(device=dev, dtype=phi.dtype).clamp(0.0, 1.0)
        stp_end = (stp_base * 3.0).clamp(max=0.65)
        stp_mid = stp_base * 0.25
    else:
        stp_f = max(0.0, min(1.0, float(stop_trans_prob)))
        stp_end = torch.full((n,), min(0.65, stp_f * 3.0), device=dev, dtype=phi.dtype)
        stp_mid = torch.full((n,), stp_f * 0.25, device=dev, dtype=phi.dtype)
    stp_eff = torch.where(at_bout_end, stp_end, stp_mid)
    new_stop2 = new_stop1 | (torch.rand(n, device=dev, dtype=phi.dtype) < stp_eff)

    bt_cont, br_cont, bc_cont = _advance_bout_state(bout_type, bout_rem, bout_cmd, cont_step)
    dx3, dy3, dz3, dpsi3, t3_dur = sample_next_step(
        p0_cont,
        psi0_cont,
        p1_cont,
        psi1_cont,
        ~new_l_sw,
        t1_dur=t2_dur,
        step_scale=step_scale,
        is_closing_stop=new_stop2,
        bout_type=bt_cont,
        bout_cmd=bc_cont,
    )
    p3_step, psi3_step = apply_world_rel_step(p1_cont, psi1_cont, dx3, dy3, dz3, dpsi3)
    # When executing a closing stop (new_stop1 == True), set canonical stop lookahead p2 to the planted stance foot
    # (compute_target_capture_point_xy uses stop_flag_1 > 0.5 directly -> exact DS midpoint, zero 7.92 cm jump).
    p2_cont = torch.where(new_stop1.unsqueeze(-1), p0_cont, p3_step)
    psi2_cont = torch.where(new_stop1, psi0_cont, psi3_step)
    t3_dur = torch.where(new_stop1, torch.full_like(t3_dur, STEP_T_MIN), t3_dur).to(dtype=t2_dur.dtype)

    mode = torch.where(cont_step, new_mode, mode_after_ds)
    p0_w = torch.where(cont_step.unsqueeze(-1), p0_cont, p0_after_ds)
    psi0_w = torch.where(cont_step, psi0_cont, psi0_after_ds)
    p1_w = torch.where(cont_step.unsqueeze(-1), p1_cont, p1_after_ds)
    psi1_w = torch.where(cont_step, psi1_cont, psi1_after_ds)
    p2_w = torch.where(cont_step.unsqueeze(-1), p2_cont, p2_after_ds)
    psi2_w = torch.where(cont_step, psi2_cont, psi2_after_ds)
    phi = torch.where(cont_step, (phi_after_ds - 1.0).clamp(0.0, 0.25), phi_after_ds)
    t1_dur = torch.where(cont_step, t2_dur, t1_dur)
    t2_dur = torch.where(cont_step, t3_dur, t2_dur)
    stop_flag_1 = torch.where(cont_step, new_stop1.to(stop_flag_1.dtype), sf1_after_ds)
    stop_flag_2 = torch.where(cont_step, new_stop2.to(stop_flag_2.dtype), sf2_after_ds)
    retarget_done = torch.where(cont_step, torch.zeros_like(ret_after_ds), ret_after_ds)
    bout_type, bout_rem, bout_cmd = bt_cont, br_cont, bc_cont

    # 4. Handle transitions OUT of DS-stop when hold timer expires (branchless, zero CPU sync)
    exit_ds = is_ds & (ds_hold_rem <= 0.0)
    pick_l_sw = torch.rand(n, device=dev) < 0.5
    new_mode_ex = torch.where(pick_l_sw, torch.full_like(mode, MODE_LEFT_SWING), torch.full_like(mode, MODE_RIGHT_SWING))
    st_p_plan = torch.where(pick_l_sw.unsqueeze(-1), p1_w, p0_w)  # R* if L swings, else L*
    st_psi_plan = torch.where(pick_l_sw, psi1_w, psi0_w)
    sw_p_plan = torch.where(pick_l_sw.unsqueeze(-1), p0_w, p1_w)
    sw_psi_plan = torch.where(pick_l_sw, psi0_w, psi1_w)
    if has_live_soles:
        live_ex_p = torch.where(pick_l_sw.unsqueeze(-1), p_r_live, p_l_live)
        live_ex_psi = torch.where(pick_l_sw, psi_r_live, psi_l_live)
        live_sw_p = torch.where(pick_l_sw.unsqueeze(-1), p_l_live, p_r_live)
        live_sw_psi = torch.where(pick_l_sw, psi_l_live, psi_r_live)
        st_p = torch.stack([live_ex_p[:, 0], live_ex_p[:, 1], st_p_plan[:, 2]], dim=-1)
        st_psi = live_ex_psi
        sw_p0 = torch.stack([live_sw_p[:, 0], live_sw_p[:, 1], sw_p_plan[:, 2]], dim=-1)
        sw_psi0 = live_sw_psi
    else:
        st_p = st_p_plan
        st_psi = st_psi_plan
        sw_p0 = sw_p_plan
        sw_psi0 = sw_psi_plan

    ex_bt, ex_br, ex_bc = sample_gait_bout(n, dev, dtype=dtype)
    dx1, dy1, dz1, dpsi1, t1_ex = sample_next_step(
        sw_p0,
        sw_psi0,
        st_p,
        st_psi,
        pick_l_sw,
        step_scale=step_scale,
        bout_type=ex_bt,
        bout_cmd=ex_bc,
        enforce_vel_continuity=False,
    )
    u1_p, u1_psi = apply_world_rel_step(st_p, st_psi, dx1, dy1, dz1, dpsi1)
    new_stop2_ex = torch.rand(n, device=dev) < 0.10
    ex_bt2, ex_br2, ex_bc2 = _advance_bout_state(ex_bt, ex_br, ex_bc, exit_ds)
    dx2, dy2, dz2, dpsi2, t2_ex = sample_next_step(
        st_p,
        st_psi,
        u1_p,
        u1_psi,
        ~pick_l_sw,
        t1_dur=t1_ex,
        step_scale=step_scale,
        is_closing_stop=new_stop2_ex,
        bout_type=ex_bt2,
        bout_cmd=ex_bc2,
    )
    u2_p, u2_psi = apply_world_rel_step(u1_p, u1_psi, dx2, dy2, dz2, dpsi2)

    mode = torch.where(exit_ds, new_mode_ex, mode)
    p0_w = torch.where(exit_ds.unsqueeze(-1), st_p, p0_w)
    psi0_w = torch.where(exit_ds, st_psi, psi0_w)
    p1_w = torch.where(exit_ds.unsqueeze(-1), u1_p, p1_w)
    psi1_w = torch.where(exit_ds, u1_psi, psi1_w)
    p2_w = torch.where(exit_ds.unsqueeze(-1), u2_p, p2_w)
    psi2_w = torch.where(exit_ds, u2_psi, psi2_w)
    phi = torch.where(exit_ds, torch.zeros_like(phi), phi)
    t1_dur = torch.where(exit_ds, t1_ex.to(dtype=t1_dur.dtype), t1_dur)
    t2_dur = torch.where(exit_ds, t2_ex.to(dtype=t2_dur.dtype), t2_dur)
    stop_flag_1 = torch.where(exit_ds, torch.zeros_like(stop_flag_1), stop_flag_1)
    stop_flag_2 = torch.where(exit_ds, new_stop2_ex.to(stop_flag_2.dtype), stop_flag_2)
    retarget_done = torch.where(exit_ds, torch.zeros_like(retarget_done), retarget_done)
    bout_type = torch.where(exit_ds, ex_bt2, bout_type)
    bout_rem = torch.where(exit_ds, ex_br2, bout_rem)
    bout_cmd = torch.where(exit_ds.unsqueeze(-1), ex_bc2, bout_cmd)

    out = {
        "mode": mode,
        "p0_w": p0_w,
        "psi0_w": psi0_w,
        "p1_w": p1_w,
        "psi1_w": psi1_w,
        "p2_w": p2_w,
        "psi2_w": psi2_w,
        "phi": phi.clamp(0.0, 1.0),
        "t1_dur": t1_dur,
        "t2_dur": t2_dur,
        "stop_flag_1": stop_flag_1,
        "stop_flag_2": stop_flag_2,
        "ds_hold_rem": ds_hold_rem,
        "retarget_done": retarget_done,
        "bout_type": bout_type,
        "bout_rem": bout_rem,
        "bout_cmd": bout_cmd,
    }
    if dt_pos is not None and orig_plan is not None:
        return {
            k: torch.where(dt_pos.unsqueeze(-1) if v.dim() == 2 else dt_pos, v, orig_plan[k])
            for k, v in out.items()
        }
    return out


def footstep_plan_to_targets(plan: dict[str, torch.Tensor]) -> FootstepStepTargets:
    """Convert a batched footstep ``plan`` dict into a 15-field :class:`FootstepStepTargets` (pure tensor ops)."""
    is_ds = plan["mode"] == MODE_DS_STOP
    phi = torch.where(is_ds, torch.ones_like(plan["phi"]), plan["phi"].clamp(0.0, 1.0))
    t_rem = torch.where(is_ds, torch.zeros_like(phi), (1.0 - phi) * plan["t1_dur"])
    sf1_raw = plan.get("stop_flag_1")
    sf1 = is_ds.to(dtype=plan["stop_flag_2"].dtype) if sf1_raw is None else sf1_raw
    return FootstepStepTargets(
        mode=plan["mode"],
        p0_w=plan["p0_w"],
        psi0_w=plan["psi0_w"],
        p1_w=plan["p1_w"],
        psi1_w=plan["psi1_w"],
        phi=phi,
        t_rem=t_rem,
        p2_w=plan["p2_w"],
        psi2_w=plan["psi2_w"],
        stop_flag_2=plan["stop_flag_2"],
        t2_dur=plan["t2_dur"],
        stop_flag_1=sf1,
        t1_dur=plan["t1_dur"],
        ds_hold_rem=plan.get("ds_hold_rem"),
        retarget_done=plan.get("retarget_done"),
    )


_plan_dict_to_step_targets = footstep_plan_to_targets


@torch.no_grad()
def init_footstep_plan_state(
    state: torch.Tensor,
    synth_state: dict[str, torch.Tensor] | None,
    fk: G1Kinematics | None = None,
    *,
    ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    step_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Initialize a complete batched footstep ``plan`` dict from replay ``synth_state`` (or synthesize via FK)."""
    dev = state.device
    dtype = state.dtype
    n = state.shape[0]
    required = {"mode", "p0_w", "psi0_w", "p1_w", "psi1_w", "p2_w", "psi2_w", "phi", "t1_dur", "t2_dur", "stop_flag_2"}
    if synth_state is not None and required <= set(synth_state.keys()):
        if "bout_type" in synth_state and "bout_rem" in synth_state and "bout_cmd" in synth_state:
            bout_type = synth_state["bout_type"].to(device=dev, dtype=torch.long)
            bout_rem = synth_state["bout_rem"].to(device=dev, dtype=torch.long)
            bout_cmd = synth_state["bout_cmd"].to(device=dev, dtype=dtype)
        else:
            bout_type, bout_rem, bout_cmd = sample_gait_bout(n, dev, dtype=dtype)
        mode_t = synth_state["mode"].to(device=dev, dtype=torch.long)
        return {
            "mode": mode_t,
            "p0_w": synth_state["p0_w"].to(device=dev, dtype=dtype),
            "psi0_w": synth_state["psi0_w"].to(device=dev, dtype=dtype),
            "p1_w": synth_state["p1_w"].to(device=dev, dtype=dtype),
            "psi1_w": synth_state["psi1_w"].to(device=dev, dtype=dtype),
            "p2_w": synth_state["p2_w"].to(device=dev, dtype=dtype),
            "psi2_w": synth_state["psi2_w"].to(device=dev, dtype=dtype),
            "phi": synth_state["phi"].to(device=dev, dtype=dtype),
            "t1_dur": synth_state["t1_dur"].to(device=dev, dtype=dtype),
            "t2_dur": synth_state["t2_dur"].to(device=dev, dtype=dtype),
            "stop_flag_1": (
                synth_state["stop_flag_1"].to(device=dev, dtype=dtype)
                if "stop_flag_1" in synth_state
                else (mode_t == MODE_DS_STOP).to(dtype=dtype)
            ),
            "stop_flag_2": synth_state["stop_flag_2"].to(device=dev, dtype=dtype),
            "ds_hold_rem": (
                synth_state["ds_hold_rem"].to(device=dev, dtype=dtype)
                if "ds_hold_rem" in synth_state
                else torch.full((n,), 0.5, device=dev, dtype=dtype)
            ),
            "retarget_done": (
                synth_state["retarget_done"].to(device=dev, dtype=torch.bool)
                if "retarget_done" in synth_state
                else torch.zeros(n, dtype=torch.bool, device=dev)
            ),
            "bout_type": bout_type,
            "bout_rem": bout_rem,
            "bout_cmd": bout_cmd,
        }
    return init_plan_state_from_robot_state(state, fk, step_scale=step_scale, ankle_poses=ankle_poses)


def step_footstep_plan_closed_loop(
    plan: dict[str, torch.Tensor],
    dt: float | torch.Tensor,
    p_l: torch.Tensor,
    psi_l: torch.Tensor,
    p_r: torch.Tensor,
    psi_r: torch.Tensor,
    *,
    step_scale: float | torch.Tensor = 1.0,
    retarget_prob: float | torch.Tensor = 0.0,
    stop_trans_prob: float | torch.Tensor = 0.18,
    _use_retarget: bool | None = None,
) -> dict[str, torch.Tensor]:
    """Advance ``plan`` by one tick using **detached** live sole poses for real-time SE(2) reanchoring (Audit §2 P0 #1).

    Pure branchless tensor ops (no ``.item()``, ``torch.compile``-friendly). Always detaches live sole poses so
    actor BPTT gradients cannot tamper with planned targets while preserving landing reward gradients.
    """
    p_l_d = p_l.detach()
    psi_l_d = psi_l.detach()
    p_r_d = p_r.detach()
    psi_r_d = psi_r.detach()
    p_sw_d = torch.where((plan["mode"] == MODE_LEFT_SWING).unsqueeze(-1), p_l_d, p_r_d)
    return _advance_plan_one_tick(
        plan,
        dt,
        step_scale=step_scale,
        retarget_prob=retarget_prob,
        stop_trans_prob=stop_trans_prob,
        p_swing_curr_w=p_sw_d,
        p_l_curr_w=p_l_d,
        psi_l_curr_w=psi_l_d,
        p_r_curr_w=p_r_d,
        psi_r_curr_w=psi_r_d,
        _use_retarget=_use_retarget,
        _mask_inactive=isinstance(dt, torch.Tensor),
    )


_QUEUE_PROJ_SAFETY_EPS: float = 1.5e-6


def quantize_step_duration_torch(t_dur: torch.Tensor, dt: float = 0.02) -> torch.Tensor:
    """Quantize continuous step durations ``T_k`` to integer ``dt`` ticks in ``[STEP_T_MIN, STEP_T_MAX]``.

    Uses ``tick_min = ceil(G1_STEP_T_MIN / dt)`` and ``tick_max = floor(G1_STEP_T_MAX / dt)``
    (for ``dt = 0.02`` s: ticks ``[15, 27]`` -> ``[0.30, 0.54]`` s), evaluated internally in
    ``float64`` to match :func:`supermimic.policy.footstep_planner_net.quantize_step_duration_torch`.
    """
    dt_f = float(dt)
    if not (math.isfinite(dt_f) and dt_f > 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    tick_min = max(1, math.ceil(STEP_T_MIN / dt_f - 1.0e-12))
    tick_max = max(tick_min, math.floor(STEP_T_MAX / dt_f + 1.0e-12))
    ticks = torch.round(t_dur.to(dtype=torch.float64) / dt_f).clamp(
        min=float(tick_min), max=float(tick_max)
    )
    return (ticks * dt_f).to(dtype=t_dur.dtype)


def _project_queue_step_b4(
    dx: torch.Tensor,
    dy: torch.Tensor,
    dpsi: torch.Tensor,
    sign_y: torch.Tensor,
    *,
    rev_min: float = MIN_ANTI_CROSSOVER_Y,
    ell_limit: float = ELLIPSOID_LIMIT,
    safety_eps: float = _QUEUE_PROJ_SAFETY_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless ``float64``-backed B4 projection with ``L1`` ``(1 - eps)^2`` ellipsoid shrink for fp32 safety.

    Enforces ``dx in [-G1_MAX_DX_BWD, +G1_MAX_DX_FWD]``, ``sign_y * dy in [G1_MIN_LATERAL_Y, G1_MAX_LATERAL_Y]``,
    ``sign_y * dpsi in [-G1_MAX_DPSI_INWARD, +G1_MAX_DPSI_OUTWARD]``, reverse ``F_land`` anti-crossover
    ``>= rev_min``, and coupled reachability ellipsoid ``<= ell_limit * (1 - eps)^2``.
    Matches :func:`supermimic.policy.footstep_planner_net.project_steps_kinematics_torch` without
    importing ``supermimic.policy`` into ``supermimic.envs``.
    """
    dev = dx.device
    out_dtype = dx.dtype
    dx_b, dy_b, dpsi_b, sy = torch.broadcast_tensors(
        dx.to(dtype=torch.float64),
        dy.to(device=dev, dtype=torch.float64),
        dpsi.to(device=dev, dtype=torch.float64),
        sign_y.to(device=dev, dtype=torch.float64),
    )
    eps = float(safety_eps)
    rev_m = float(rev_min)
    rev_target = rev_m + eps
    ell_lim = float(ell_limit)

    yaw_w = torch.atan2(torch.sin(dpsi_b), torch.cos(dpsi_b))
    dx_c = dx_b.clamp(-G1_MAX_DX_BWD, G1_MAX_DX_FWD)
    dy_out = (sy * dy_b).clamp(G1_MIN_LATERAL_Y, G1_MAX_LATERAL_Y)
    yaw = sy * (sy * yaw_w).clamp(-G1_MAX_DPSI_INWARD, G1_MAX_DPSI_OUTWARD)

    # 1. Reverse F_land anti-crossover projection onto box ∩ half-space (with fp32 safety margin).
    c_y = torch.cos(yaw)
    s_signed = sy * torch.sin(yaw)
    lat_rev = c_y * dy_out - s_signed * dx_c
    viol_rev = lat_rev < rev_target
    deficit = (rev_target - lat_rev).clamp(min=0.0)
    dy_cand = dy_out + deficit * c_y
    dx_cand = dx_c - deficit * s_signed

    hit_hi_y = dy_cand > G1_MAX_LATERAL_Y
    hit_lo_x = (~hit_hi_y) & (dx_cand < -G1_MAX_DX_BWD)
    hit_hi_x = (~hit_hi_y) & (~hit_lo_x) & (dx_cand > G1_MAX_DX_FWD)

    s_nz = s_signed.abs() > 1.0e-12
    s_safe = torch.where(s_nz, s_signed, torch.ones_like(s_signed))
    dx_hi_y = torch.where(s_nz, (c_y * G1_MAX_LATERAL_Y - rev_target) / s_safe, dx_cand)

    dy_f = torch.where(
        hit_hi_y,
        torch.full_like(dy_cand, G1_MAX_LATERAL_Y),
        torch.where(
            hit_lo_x,
            (rev_target + s_signed * (-G1_MAX_DX_BWD)) / c_y,
            torch.where(hit_hi_x, (rev_target + s_signed * G1_MAX_DX_FWD) / c_y, dy_cand),
        ),
    )
    dx_f = torch.where(
        hit_hi_y,
        dx_hi_y,
        torch.where(
            hit_lo_x,
            torch.full_like(dx_cand, -G1_MAX_DX_BWD),
            torch.where(hit_hi_x, torch.full_like(dx_cand, G1_MAX_DX_FWD), dx_cand),
        ),
    )
    dx_f = dx_f.clamp(-G1_MAX_DX_BWD, G1_MAX_DX_FWD)
    dy_f = dy_f.clamp(G1_MIN_LATERAL_Y, G1_MAX_LATERAL_Y)
    dx_c = torch.where(viol_rev, dx_f, dx_c)
    dy_out = torch.where(viol_rev, dy_f, dy_out)

    # 2. Coupled reachability ellipsoid shrink toward neutral stance (0, sign_y * 0.24, 0) with L1 margin.
    dx_lim = torch.where(
        dx_c >= 0.0,
        torch.full_like(dx_c, G1_MAX_DX_FWD),
        torch.full_like(dx_c, G1_MAX_DX_BWD),
    )
    dy_off = dy_out - G1_NOMINAL_STANCE_WIDTH
    ell = (dx_c / dx_lim) ** 2 + (dy_off / 0.16) ** 2 + (yaw / 0.52) ** 2
    ell_target = ell_lim * (1.0 - eps) * (1.0 - eps)
    over_ell = ell > ell_target
    safe_ell = torch.where(over_ell, ell, torch.full_like(ell, max(ell_target, 1.0e-12)))
    scale = torch.sqrt(ell_target / safe_ell)
    dx_c = torch.where(over_ell, dx_c * scale, dx_c)
    dy_out = torch.where(over_ell, G1_NOMINAL_STANCE_WIDTH + dy_off * scale, dy_out)
    yaw = torch.where(over_ell, yaw * scale, yaw)

    # 3. Monotone safety pass toward nominal lateral width (0.24) and |dx| -> 0.
    c_y = torch.cos(yaw)
    s_signed = sy * torch.sin(yaw)
    lat_rev2 = c_y * dy_out - s_signed * dx_c
    need_dy = (lat_rev2 < rev_target) & (dy_out < G1_NOMINAL_STANCE_WIDTH)
    dy_need = ((rev_target + s_signed * dx_c) / c_y).clamp(max=G1_NOMINAL_STANCE_WIDTH)
    dy_out = torch.where(need_dy, torch.maximum(dy_out, dy_need), dy_out)

    lat_rev3 = c_y * dy_out - s_signed * dx_c
    s_nz2 = s_signed.abs() > 1.0e-12
    s_safe2 = torch.where(s_nz2, s_signed, torch.ones_like(s_signed))
    need_dx = (lat_rev3 < rev_target) & s_nz2
    dx_fix = ((c_y * dy_out - rev_target) / s_safe2).clamp(-G1_MAX_DX_BWD, G1_MAX_DX_FWD)
    dx_c = torch.where(need_dx, dx_fix, dx_c)

    return (
        dx_c.to(dtype=out_dtype),
        (sy * dy_out).to(dtype=out_dtype),
        yaw.to(dtype=out_dtype),
    )


def _unpack_queue_steps_4(steps: torch.Tensor, *, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack ``(B, K, 4)`` ``[x, y, psi, T_k]`` or ``(B, K, 5)`` ``[x, y, cos_psi, sin_psi, T_k]``."""
    if steps.ndim != 3 or steps.shape[1] < 1 or steps.shape[2] not in (4, 5):
        raise ValueError(
            f"Expected steps_4 shape (B, K>=1, 4|5), got {tuple(steps.shape)}"
        )
    st = steps.to(device=device, dtype=dtype)
    x = st[..., 0]
    y = st[..., 1]
    if st.shape[2] == 5:
        psi = torch.atan2(st[..., 3], st[..., 2])
        t_k = st[..., 4]
    else:
        psi = st[..., 2]
        t_k = st[..., 3]
    return x, y, psi, t_k


def init_footstep_plan_from_queue(
    start_plan: dict[str, torch.Tensor],
    steps_4: torch.Tensor,
    stop_4: torch.Tensor,
    first_swing_is_left: torch.Tensor,
    *,
    p_l_w: torch.Tensor,
    psi_l_w: torch.Tensor,
    p_r_w: torch.Tensor,
    psi_r_w: torch.Tensor,
    dt: float = 0.02,
    relative: bool = True,
    default_ds_hold_s: float = 0.60,
    stand_pelvis_z: float = G1_COM_HEIGHT,
) -> dict[str, torch.Tensor]:
    """Initialize a closed-loop ``K``-step (default ``K = 4``) footstep queue plan dict from an external sampler queue.

    Semantics (consistent with M2 :func:`supermimic.policy.footstep_planner_net.decode_sampler_output_torch`
    and :func:`encode_sampler_mode_to_g_step_torch(..., exit_ds=True)`):
      * ``p_l_w, psi_l_w, p_r_w, psi_r_w`` are always explicitly ``.detach()``ed.
      * ``MODE_DS_STOP`` + ``stop_4[:, 0] > 0.5``: stay in canonical ``MODE_DS_STOP`` (both live soles anchored
        at ``start_plan`` ground Z, ``phi = 1.0``, ``ds_hold_rem = default_ds_hold_s``, ``queue_len = 0``).
      * ``MODE_DS_STOP`` + ``stop_4[:, 0] <= 0.5``: immediately exit ``DS-stop`` with ``phi = 0.0`` anchored on
        the live predicted effective stance sole (**right foot** ``(p_r_w, psi_r_w)`` when ``first_swing_is_left``
        is True, **left foot** ``(p_l_w, psi_l_w)`` when False — matching the M2 ``M1`` right-foot anchor invariant),
        ``u_1 = step 0`` (with ``stop_flag_1 = 0.0``), ``u_2 = step 1`` (or symmetric closing fallback if ``K == 1``).
      * Swing (``mode in {0, 1}``) with ``phi > G1_RETARGET_PHI_MAX`` (``0.65``): **hard lock** preserves
        ``start_plan``'s ``p0_w, psi0_w, p1_w, psi1_w, t1_dur, stop_flag_1, phi, retarget_done`` with exact
        bit-for-bit zero drift; replaces only ``u_2..u_K`` relative to locked ``(p1_w, psi1_w)``. When locked
        ``stop_flag_1 > 0.5``, forces all subsequent queued stop flags to ``1.0`` (monotone) and sets canonical
        post-stop ``p2_w = p0_w, psi2_w = psi0_w, t2_dur = STEP_T_MIN``.
      * Swing with ``phi <= 0.65``: updates ``u_1`` relative to ``start_plan``'s ``(p0_w, psi0_w)`` with tick-quantized
        ``T_1`` and B4 projection; ``stop_4[:, 0] > 0.5`` marks ``u_1`` as an active closing stop step
        (``stop_flag_1 = 1.0``, entering ``MODE_DS_STOP`` on touchdown with canonical ``p2_w = p0_w``).
      * ``relative=False`` converts world-frame ``[x_w, y_w, psi_w, T_k]`` (or 5-D ``cos/sin``) into chained
        B4-feasible relative displacements so touchdown re-anchoring on detached live soles preserves exact SE(2) steps.

    Returns a non-mutating dict containing all 17 standard ``plan`` keys plus:
      ``queue_rel (B, K, 4)``, ``queue_stop (B, K)``, ``queue_len (B,) int64``, ``queue_first_swing_is_left (B,) bool``.
    """
    _ = stand_pelvis_z
    dt_f = float(dt)
    if not (math.isfinite(dt_f) and dt_f > 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    hold_s = max(0.0, float(default_ds_hold_s))

    p0_start = start_plan["p0_w"]
    dev = p0_start.device
    dtype = p0_start.dtype
    n = int(p0_start.shape[0])

    mode0 = start_plan["mode"].to(device=dev, dtype=torch.long)
    psi0_start = start_plan["psi0_w"].to(device=dev, dtype=dtype)
    p1_start = start_plan["p1_w"].to(device=dev, dtype=dtype)
    psi1_start = start_plan["psi1_w"].to(device=dev, dtype=dtype)
    phi0 = start_plan["phi"].to(device=dev, dtype=dtype)
    t1_start = start_plan["t1_dur"].to(device=dev, dtype=dtype)
    t2_start = start_plan["t2_dur"].to(device=dev, dtype=dtype)
    sf1_start_raw = start_plan.get("stop_flag_1")
    sf1_start = (
        (mode0 == MODE_DS_STOP).to(dtype=dtype)
        if sf1_start_raw is None
        else sf1_start_raw.to(device=dev, dtype=dtype)
    )
    ret_start_raw = start_plan.get("retarget_done")
    ret_start = (
        torch.zeros(n, dtype=torch.bool, device=dev)
        if ret_start_raw is None
        else ret_start_raw.to(device=dev, dtype=torch.bool)
    )
    if "bout_type" in start_plan and "bout_rem" in start_plan and "bout_cmd" in start_plan:
        bout_type = start_plan["bout_type"].to(device=dev, dtype=torch.long)
        bout_rem = start_plan["bout_rem"].to(device=dev, dtype=torch.long)
        bout_cmd = start_plan["bout_cmd"].to(device=dev, dtype=dtype)
    else:
        bout_type = torch.full((n,), BOUT_MIXED_RANDOM, dtype=torch.long, device=dev)
        bout_rem = torch.zeros((n,), dtype=torch.long, device=dev)
        bout_cmd = torch.zeros((n, 4), dtype=dtype, device=dev)

    x_in, y_in, psi_in, t_in = _unpack_queue_steps_4(steps_4, device=dev, dtype=dtype)
    if x_in.shape[0] != n:
        raise ValueError(f"steps_4 batch size {x_in.shape[0]} must match start_plan batch size {n}")
    k_steps = int(x_in.shape[1])

    stop_t = stop_4.to(device=dev)
    if stop_t.ndim == 3 and stop_t.shape[-1] == 1:
        stop_t = stop_t.squeeze(-1)
    if stop_t.shape != (n, k_steps):
        raise ValueError(f"Expected stop_4 shape {(n, k_steps)}, got {tuple(stop_t.shape)}")
    stop_bin = stop_t.to(dtype=dtype) if stop_t.dtype == torch.bool else (stop_t > 0.5).to(dtype=dtype)

    fs_t = first_swing_is_left.to(device=dev)
    if fs_t.ndim == 2 and fs_t.shape[-1] == 1:
        fs_t = fs_t.squeeze(-1)
    if fs_t.shape != (n,):
        raise ValueError(f"Expected first_swing_is_left shape {(n,)}, got {tuple(fs_t.shape)}")
    fs_left_in = fs_t if fs_t.dtype == torch.bool else (fs_t > 0.5)

    # Always detach live sole poses (no gradients back into targets).
    p_l_d = p_l_w.detach().to(device=dev, dtype=dtype)
    psi_l_d = psi_l_w.detach().to(device=dev, dtype=dtype)
    p_r_d = p_r_w.detach().to(device=dev, dtype=dtype)
    psi_r_d = psi_r_w.detach().to(device=dev, dtype=dtype)
    if p_l_d.shape != (n, 3) or p_r_d.shape != (n, 3):
        raise ValueError(
            f"Expected p_l_w and p_r_w shape {(n, 3)}, got {tuple(p_l_d.shape)} and {tuple(p_r_d.shape)}"
        )
    if psi_l_d.shape != (n,) or psi_r_d.shape != (n,):
        raise ValueError(
            f"Expected psi_l_w and psi_r_w shape {(n,)}, got {tuple(psi_l_d.shape)} and {tuple(psi_r_d.shape)}"
        )

    is_ds0 = mode0 == MODE_DS_STOP
    is_sw0 = ~is_ds0
    lock_u1 = is_sw0 & (phi0 > G1_RETARGET_PHI_MAX)

    # Override step-0 stop flag on hard-locked swing rows BEFORE monotone cummax (matches M2 decode).
    sf1_locked_bin = (sf1_start > 0.5).to(dtype=dtype)
    stop0_eff = torch.where(lock_u1, sf1_locked_bin, stop_bin[:, 0])
    if k_steps > 1:
        stop_pre = torch.cat([stop0_eff.unsqueeze(1), stop_bin[:, 1:]], dim=1)
    else:
        stop_pre = stop0_eff.unsqueeze(1)
    eff_stop = torch.cummax(stop_pre, dim=1).values  # (B, K) in {0.0, 1.0}

    ds_stay = is_ds0 & (eff_stop[:, 0] > 0.5)
    ds_exit = is_ds0 & (~ds_stay)
    sw_unlock = is_sw0 & (~lock_u1)

    # Effective first-swing foot & alternating lateral sign schedule (B, K) in {+1.0, -1.0}.
    eff_fs_left = torch.where(
        mode0 == MODE_LEFT_SWING,
        torch.ones(n, dtype=torch.bool, device=dev),
        torch.where(mode0 == MODE_RIGHT_SWING, torch.zeros(n, dtype=torch.bool, device=dev), fs_left_in),
    )
    ones_n = torch.ones(n, device=dev, dtype=dtype)
    zeros_n = torch.zeros(n, device=dev, dtype=dtype)
    s0 = torch.where(eff_fs_left, ones_n, -ones_n)
    alt = torch.where(
        (torch.arange(k_steps, device=dev) % 2) == 0,
        torch.ones(k_steps, device=dev, dtype=dtype),
        torch.full((k_steps,), -1.0, device=dev, dtype=dtype),
    )
    sign_y = s0.unsqueeze(1) * alt.unsqueeze(0)  # (B, K)

    # Effective stance anchor (M2 M1 invariant: in DS-stop with first_swing_is_left=True, RIGHT foot is stance).
    p_l_gnd = torch.stack([p_l_d[:, 0], p_l_d[:, 1], p0_start[:, 2]], dim=-1)
    p_r_gnd = torch.stack([p_r_d[:, 0], p_r_d[:, 1], p1_start[:, 2]], dim=-1)
    st_p_exit = torch.where(fs_left_in.unsqueeze(-1), p_r_gnd, p_l_gnd)
    st_psi_exit = torch.where(fs_left_in, psi_r_d, psi_l_d)
    st_p0 = torch.where(ds_exit.unsqueeze(-1), st_p_exit, p0_start)
    st_psi0 = torch.where(ds_exit, st_psi_exit, psi0_start)

    # Tick-quantize step durations in [ceil(0.30/dt), floor(0.55/dt)] * dt.
    t_q = quantize_step_duration_torch(t_in, dt=dt_f)  # (B, K)

    # Project steps to B4 feasible chained relative [dx, dy, dpsi, T_k].
    if relative:
        dx_rel, dy_rel, dpsi_rel = _project_queue_step_b4(x_in, y_in, psi_in, sign_y)
    else:
        dx_list: list[torch.Tensor] = []
        dy_list: list[torch.Tensor] = []
        dpsi_list: list[torch.Tensor] = []
        prev_p = st_p0
        prev_psi = st_psi0
        for k in range(k_steps):
            c_prev = torch.cos(prev_psi)
            s_prev = torch.sin(prev_psi)
            tgt_xy_k = torch.stack([x_in[:, k], y_in[:, k]], dim=-1)
            rel_xy_k = _rot2d_inv(c_prev, s_prev, tgt_xy_k - prev_p[:, :2])
            dpsi_raw_k = _wrap_angle(psi_in[:, k] - prev_psi)
            dx_k, dy_k, dpsi_k = _project_queue_step_b4(
                rel_xy_k[:, 0], rel_xy_k[:, 1], dpsi_raw_k, sign_y[:, k]
            )
            dx_list.append(dx_k)
            dy_list.append(dy_k)
            dpsi_list.append(dpsi_k)
            next_p, next_psi = apply_world_rel_step(prev_p, prev_psi, dx_k, dy_k, zeros_n, dpsi_k)
            if k == 0:
                prev_p = torch.where(lock_u1.unsqueeze(-1), p1_start, next_p)
                prev_psi = torch.where(lock_u1, psi1_start, next_psi)
            else:
                prev_p = next_p
                prev_psi = next_psi
        dx_rel = torch.stack(dx_list, dim=1)
        dy_rel = torch.stack(dy_list, dim=1)
        dpsi_rel = torch.stack(dpsi_list, dim=1)

    # Canonical hold fill for tail slots k >= 1 strictly after a stop_flag_{k-1} == 1.0 (matches M2 decode).
    if k_steps > 1:
        prev_stopped = eff_stop[:, :-1] > 0.5
        hold_dy = sign_y[:, 1:] * NOMINAL_STANCE_WIDTH
        zeros_tail = torch.zeros_like(dx_rel[:, 1:])
        tmin_tail = torch.full_like(t_q[:, 1:], STEP_T_MIN)
        dx_rel = torch.cat([dx_rel[:, :1], torch.where(prev_stopped, zeros_tail, dx_rel[:, 1:])], dim=1)
        dy_rel = torch.cat([dy_rel[:, :1], torch.where(prev_stopped, hold_dy, dy_rel[:, 1:])], dim=1)
        dpsi_rel = torch.cat([dpsi_rel[:, :1], torch.where(prev_stopped, zeros_tail, dpsi_rel[:, 1:])], dim=1)
        t_q = torch.cat([t_q[:, :1], torch.where(prev_stopped, tmin_tail, t_q[:, 1:])], dim=1)

    steps_rel = torch.stack([dx_rel, dy_rel, dpsi_rel, t_q], dim=-1)  # (B, K, 4)

    # Active step (ds_exit | sw_unlock | lock_u1).
    exit_mode = torch.where(
        fs_left_in,
        torch.full_like(mode0, MODE_LEFT_SWING),
        torch.full_like(mode0, MODE_RIGHT_SWING),
    )
    mode_active = torch.where(ds_exit, exit_mode, mode0)
    p0_active = st_p0
    psi0_active = st_psi0

    p1_cand, psi1_cand = apply_world_rel_step(
        p0_active, psi0_active, dx_rel[:, 0], dy_rel[:, 0], zeros_n, dpsi_rel[:, 0]
    )
    # Hard lock phi > 0.65: preserve start_plan's u_1 / T_1 / stop_flag_1 with exact zero drift.
    p1_active = torch.where(lock_u1.unsqueeze(-1), p1_start, p1_cand)
    psi1_active = torch.where(lock_u1, psi1_start, psi1_cand)
    t1_active = torch.where(lock_u1, t1_start, t_q[:, 0])
    sf1_active = torch.where(lock_u1, sf1_start, eff_stop[:, 0])
    phi_active = torch.where(ds_exit, zeros_n, torch.where(lock_u1, phi0, phi0.clamp(0.0, 1.0)))

    # Lookahead u_2 for active swing rows.
    t2_fb_val = quantize_step_duration_torch(torch.full((n,), 0.42, device=dev, dtype=dtype), dt=dt_f)
    next_sign_y = -s0
    if k_steps >= 2:
        p2_from_q, psi2_from_q = apply_world_rel_step(
            p1_active, psi1_active, dx_rel[:, 1], dy_rel[:, 1], zeros_n, dpsi_rel[:, 1]
        )
        t2_from_q = t_q[:, 1]
        sf2_from_q = eff_stop[:, 1]
    else:
        p2_from_q, psi2_from_q = apply_world_rel_step(
            p1_active, psi1_active, zeros_n, next_sign_y * NOMINAL_STANCE_WIDTH, zeros_n, zeros_n
        )
        t2_from_q = t2_fb_val
        sf2_from_q = ones_n

    is_stop1_active = sf1_active > 0.5
    p2_active = torch.where(is_stop1_active.unsqueeze(-1), p0_active, p2_from_q)
    psi2_active = torch.where(is_stop1_active, psi0_active, psi2_from_q)
    t2_active = torch.where(is_stop1_active, torch.full_like(t2_from_q, STEP_T_MIN), t2_from_q)
    sf2_active = torch.where(is_stop1_active, ones_n, sf2_from_q)

    retarget_changed = sw_unlock & (phi0 > 1.0e-5) & (
        (((p1_cand[:, :2] - p1_start[:, :2]) ** 2).sum(dim=-1) > 1.0e-8)
        | (_wrap_angle(psi1_cand - psi1_start).abs() > 1.0e-6)
    )
    ret_active = torch.where(ds_exit, torch.zeros_like(ret_start), ret_start | retarget_changed)

    # Canonical DS-stop hold for rows remaining in MODE_DS_STOP (stop_4[:, 0] > 0.5).
    wx_ds, wy_ds = _rot2d_fwd(psi_r_d, zeros_n, torch.full_like(psi_r_d, NOMINAL_STANCE_WIDTH))
    p2_ds = torch.stack([p_r_gnd[:, 0] + wx_ds, p_r_gnd[:, 1] + wy_ds, p_r_gnd[:, 2]], dim=-1)

    ds_stay_3 = ds_stay.unsqueeze(-1)
    mode_out = torch.where(ds_stay, torch.full_like(mode0, MODE_DS_STOP), mode_active)
    p0_out = torch.where(ds_stay_3, p_l_gnd, p0_active)
    psi0_out = torch.where(ds_stay, psi_l_d, psi0_active)
    p1_out = torch.where(ds_stay_3, p_r_gnd, p1_active)
    psi1_out = torch.where(ds_stay, psi_r_d, psi1_active)
    p2_out = torch.where(ds_stay_3, p2_ds, p2_active)
    psi2_out = torch.where(ds_stay, psi_r_d, psi2_active)
    phi_out = torch.where(ds_stay, ones_n, phi_active)
    t1_out = torch.where(ds_stay, t1_start, t1_active)
    t2_out = torch.where(ds_stay, t2_start, t2_active)
    sf1_out = torch.where(ds_stay, ones_n, sf1_active)
    sf2_out = torch.where(ds_stay, ones_n, sf2_active)
    ds_hold_out = torch.where(ds_stay, torch.full((n,), hold_s, device=dev, dtype=dtype), zeros_n)
    ret_out = torch.where(ds_stay, torch.zeros_like(ret_start), ret_active)

    # Build remaining unpopped queue: [u_2, ..., u_K, pad] with shape (B, K, 4).
    pad_step = torch.zeros((n, 1, 4), device=dev, dtype=dtype)
    pad_step[:, :, 3] = STEP_T_MIN
    pad_stop = torch.ones((n, 1), device=dev, dtype=dtype)
    if k_steps > 1:
        q_rel_active = torch.cat([steps_rel[:, 1:, :], pad_step], dim=1)
        q_stop_active = torch.cat([eff_stop[:, 1:], pad_stop], dim=1)
    else:
        q_rel_active = pad_step
        q_stop_active = pad_stop

    q_rel_pad = pad_step.expand(n, k_steps, 4).clone()
    q_stop_pad = torch.ones((n, k_steps), device=dev, dtype=dtype)
    queue_rel = torch.where(ds_stay[:, None, None], q_rel_pad, q_rel_active)
    queue_stop = torch.where(ds_stay[:, None], q_stop_pad, q_stop_active)
    queue_len = torch.where(
        ds_stay,
        torch.zeros(n, dtype=torch.long, device=dev),
        torch.full((n,), k_steps - 1, dtype=torch.long, device=dev),
    )

    return {
        "mode": mode_out,
        "p0_w": p0_out,
        "psi0_w": psi0_out,
        "p1_w": p1_out,
        "psi1_w": psi1_out,
        "p2_w": p2_out,
        "psi2_w": psi2_out,
        "phi": phi_out,
        "t1_dur": t1_out,
        "t2_dur": t2_out,
        "stop_flag_1": sf1_out,
        "stop_flag_2": sf2_out,
        "ds_hold_rem": ds_hold_out,
        "retarget_done": ret_out,
        "bout_type": bout_type,
        "bout_rem": bout_rem,
        "bout_cmd": bout_cmd,
        "queue_rel": queue_rel,
        "queue_stop": queue_stop,
        "queue_len": queue_len,
        "queue_first_swing_is_left": eff_fs_left,
    }


def step_footstep_plan_queue_closed_loop(
    q_plan: dict[str, torch.Tensor],
    p_l_w: torch.Tensor,
    psi_l_w: torch.Tensor,
    p_r_w: torch.Tensor,
    psi_r_w: torch.Tensor,
    *,
    dt: float = 0.02,
    stand_pelvis_z: float = G1_COM_HEIGHT,
    default_ds_hold_s: float = 0.60,
) -> dict[str, torch.Tensor]:
    """Advance an external ``K``-step queue plan by one ``dt`` tick using **detached** live predicted soles.

    Purely branchless, non-mutating vectorized tensor ops:
      * Advances ``phi += dt / clamp(t1_dur, min=STEP_T_MIN)`` for swinging envs and decrements
        ``ds_hold_rem`` (clamped ``>= 0``) for ``MODE_DS_STOP`` envs without ever exiting ``DS-stop``
        into a random procedural step.
      * Non-touchdown ticks leave ``(p0_w, psi0_w, p1_w, psi1_w, p2_w, psi2_w, t1_dur, t2_dur,
        stop_flag_1, stop_flag_2, queue_*)`` bit-exact untouched (preserving the ``phi > 0.70`` freeze).
      * On touchdown (``is_swing & (phi_next >= 1.0 - 1e-6)``):
          - ``enter_ds`` when ``(stop_flag_1 > 0.5) | (queue_len <= 0)``: anchor both live predicted soles
            at ground Z (matching ``_advance_plan_one_tick``), set ``MODE_DS_STOP``, ``phi = 1.0``,
            ``ds_hold_rem = default_ds_hold_s``, ``stop_flag_1 = stop_flag_2 = 1.0``, ``queue_len = 0``.
          - ``cont_step`` otherwise: swap ``mode`` (``0 <-> 1``), re-anchor ``(p0_w, psi0_w)`` to the detached
            live predicted new stance sole (preserving ground Z ``p1_w[:, 2]``), pop ``queue_rel[:, 0]`` as
            new ``u_1`` (B4-projected + tick-quantized, placed in ``F_{new_stance}``), shift ``queue_rel`` and
            ``queue_stop`` left by 1, decrement ``queue_len`` by 1, and set lookahead ``u_2`` from the new
            ``queue_rel[:, 0]`` (or canonical ``p0_w`` when ``new_stop1 > 0.5``, or symmetric closing fallback
            ``(0, sign_y2 * 0.24, 0, T=0.42, stop_flag_2=1.0)`` when ``new_queue_len == 0``).
    """
    _ = stand_pelvis_z
    dt_f = float(dt)
    if not (math.isfinite(dt_f) and dt_f >= 0.0):
        raise ValueError(f"dt must be finite and >= 0, got {dt}")
    hold_s = max(0.0, float(default_ds_hold_s))

    mode = q_plan["mode"]
    p0_w = q_plan["p0_w"]
    dev = p0_w.device
    dtype = p0_w.dtype
    n = int(p0_w.shape[0])

    mode_l = mode.to(device=dev, dtype=torch.long)
    psi0_w = q_plan["psi0_w"].to(device=dev, dtype=dtype)
    p1_w = q_plan["p1_w"].to(device=dev, dtype=dtype)
    psi1_w = q_plan["psi1_w"].to(device=dev, dtype=dtype)
    p2_w = q_plan["p2_w"].to(device=dev, dtype=dtype)
    psi2_w = q_plan["psi2_w"].to(device=dev, dtype=dtype)
    phi = q_plan["phi"].to(device=dev, dtype=dtype)
    t1_dur = q_plan["t1_dur"].to(device=dev, dtype=dtype)
    t2_dur = q_plan["t2_dur"].to(device=dev, dtype=dtype)
    stop_flag_2 = q_plan["stop_flag_2"].to(device=dev, dtype=dtype)
    sf1_raw = q_plan.get("stop_flag_1")
    stop_flag_1 = (
        (mode_l == MODE_DS_STOP).to(dtype=dtype)
        if sf1_raw is None
        else sf1_raw.to(device=dev, dtype=dtype)
    )
    ds_hold_rem = q_plan["ds_hold_rem"].to(device=dev, dtype=dtype)
    retarget_done = q_plan["retarget_done"].to(device=dev, dtype=torch.bool)
    bout_type = q_plan.get("bout_type", torch.full((n,), BOUT_MIXED_RANDOM, dtype=torch.long, device=dev)).to(
        device=dev, dtype=torch.long
    )
    bout_rem = q_plan.get("bout_rem", torch.zeros((n,), dtype=torch.long, device=dev)).to(
        device=dev, dtype=torch.long
    )
    bout_cmd = q_plan.get("bout_cmd", torch.zeros((n, 4), dtype=dtype, device=dev)).to(device=dev, dtype=dtype)
    queue_rel = q_plan["queue_rel"].to(device=dev, dtype=dtype)
    queue_stop = q_plan["queue_stop"].to(device=dev, dtype=dtype)
    queue_len = q_plan["queue_len"].to(device=dev, dtype=torch.long)
    q_fs_left = q_plan.get("queue_first_swing_is_left", mode_l == MODE_LEFT_SWING).to(
        device=dev, dtype=torch.bool
    )
    if queue_rel.ndim != 3 or queue_rel.shape[0] != n or queue_rel.shape[1] < 1 or queue_rel.shape[2] != 4:
        raise ValueError(f"Expected queue_rel shape ({n}, K>=1, 4), got {tuple(queue_rel.shape)}")
    k_steps = int(queue_rel.shape[1])

    if dt_f == 0.0:
        return {
            "mode": mode_l,
            "p0_w": p0_w,
            "psi0_w": psi0_w,
            "p1_w": p1_w,
            "psi1_w": psi1_w,
            "p2_w": p2_w,
            "psi2_w": psi2_w,
            "phi": phi,
            "t1_dur": t1_dur,
            "t2_dur": t2_dur,
            "stop_flag_1": stop_flag_1,
            "stop_flag_2": stop_flag_2,
            "ds_hold_rem": ds_hold_rem,
            "retarget_done": retarget_done,
            "bout_type": bout_type,
            "bout_rem": bout_rem,
            "bout_cmd": bout_cmd,
            "queue_rel": queue_rel,
            "queue_stop": queue_stop,
            "queue_len": queue_len,
            "queue_first_swing_is_left": q_fs_left,
        }

    # Explicitly detach live predicted sole poses.
    p_l_d = p_l_w.detach().to(device=dev, dtype=dtype)
    psi_l_d = psi_l_w.detach().to(device=dev, dtype=dtype)
    p_r_d = p_r_w.detach().to(device=dev, dtype=dtype)
    psi_r_d = psi_r_w.detach().to(device=dev, dtype=dtype)

    ones_n = torch.ones(n, device=dev, dtype=dtype)
    zeros_n = torch.zeros(n, device=dev, dtype=dtype)

    is_ds = mode_l == MODE_DS_STOP
    is_step = ~is_ds
    phi_next = phi + dt_f / t1_dur.clamp(min=STEP_T_MIN)
    phi_adv = torch.where(is_step, phi_next, ones_n)
    ds_hold_adv = torch.where(is_ds, (ds_hold_rem - dt_f).clamp(min=0.0), ds_hold_rem)

    landed = is_step & (phi_next >= 1.0 - 1.0e-6)
    was_l_sw = mode_l == MODE_LEFT_SWING
    enter_ds = landed & ((stop_flag_1 > 0.5) | (queue_len <= 0))
    cont_step = landed & (~enter_ds)

    # Branch 1: enter_ds (canonical L = p0_w, R = p1_w anchored at detached live predicted soles + ground Z).
    p_l_land_z = torch.where(was_l_sw, p1_w[:, 2], p0_w[:, 2])
    p_r_land_z = torch.where(was_l_sw, p0_w[:, 2], p1_w[:, 2])
    p_l_ds = torch.stack([p_l_d[:, 0], p_l_d[:, 1], p_l_land_z], dim=-1)
    p_r_ds = torch.stack([p_r_d[:, 0], p_r_d[:, 1], p_r_land_z], dim=-1)
    wx_ds, wy_ds = _rot2d_fwd(psi_r_d, zeros_n, torch.full_like(psi_r_d, NOMINAL_STANCE_WIDTH))
    p2_ds = torch.stack([p_r_ds[:, 0] + wx_ds, p_r_ds[:, 1] + wy_ds, p_r_ds[:, 2]], dim=-1)

    pad_step = torch.zeros((n, 1, 4), device=dev, dtype=dtype)
    pad_step[:, :, 3] = STEP_T_MIN
    pad_stop = torch.ones((n, 1), device=dev, dtype=dtype)
    q_rel_empty = pad_step.expand(n, k_steps, 4)
    q_stop_empty = torch.ones((n, k_steps), device=dev, dtype=dtype)

    # Branch 2: cont_step (swap swing/stance, re-anchor on detached live predicted new stance sole, pop queue[0]).
    new_mode = torch.where(
        was_l_sw,
        torch.full_like(mode_l, MODE_RIGHT_SWING),
        torch.full_like(mode_l, MODE_LEFT_SWING),
    )
    new_l_sw = new_mode == MODE_LEFT_SWING
    new_sign_y = torch.where(new_l_sw, ones_n, -ones_n)
    live_st_p = torch.where(new_l_sw.unsqueeze(-1), p_r_d, p_l_d)
    live_st_psi = torch.where(new_l_sw, psi_r_d, psi_l_d)
    p0_cont = torch.stack([live_st_p[:, 0], live_st_p[:, 1], p1_w[:, 2]], dim=-1)
    psi0_cont = live_st_psi

    pop_step = queue_rel[:, 0, :]
    pop_stop = (queue_stop[:, 0] > 0.5).to(dtype=dtype)
    dx1_p, dy1_p, dpsi1_p = _project_queue_step_b4(
        pop_step[:, 0], pop_step[:, 1], pop_step[:, 2], new_sign_y
    )
    t1_cont = quantize_step_duration_torch(pop_step[:, 3], dt=dt_f)
    p1_cont, psi1_cont = apply_world_rel_step(p0_cont, psi0_cont, dx1_p, dy1_p, zeros_n, dpsi1_p)

    # Shift queue left by 1 and decrement queue_len.
    if k_steps > 1:
        q_rel_shifted = torch.cat([queue_rel[:, 1:, :], pad_step], dim=1)
        q_stop_shifted = torch.cat([queue_stop[:, 1:], pad_stop], dim=1)
    else:
        q_rel_shifted = pad_step
        q_stop_shifted = pad_stop
    q_stop_shifted = torch.cummax(
        torch.maximum(q_stop_shifted, pop_stop.unsqueeze(1)), dim=1
    ).values
    q_len_shifted = (queue_len - 1).clamp(min=0)

    # Set lookahead u_2 from newly shifted queue[0] when available, else canonical closing lookahead.
    new_stop1 = pop_stop > 0.5
    has_next_u2 = (q_len_shifted > 0) & (~new_stop1)
    next_u2_sign = -new_sign_y
    nxt_step = q_rel_shifted[:, 0, :]
    dx2_p, dy2_p, dpsi2_p = _project_queue_step_b4(
        nxt_step[:, 0], nxt_step[:, 1], nxt_step[:, 2], next_u2_sign
    )
    t2_from_q = quantize_step_duration_torch(nxt_step[:, 3], dt=dt_f)
    sf2_from_q = (q_stop_shifted[:, 0] > 0.5).to(dtype=dtype)
    p2_from_q, psi2_from_q = apply_world_rel_step(p1_cont, psi1_cont, dx2_p, dy2_p, zeros_n, dpsi2_p)

    # Symmetric in-distribution closing lookahead when u_K just became active (q_len_shifted == 0, new_stop1 == False).
    p2_fb, psi2_fb = apply_world_rel_step(
        p1_cont, psi1_cont, zeros_n, next_u2_sign * NOMINAL_STANCE_WIDTH, zeros_n, zeros_n
    )
    t2_fb = quantize_step_duration_torch(torch.full((n,), 0.42, device=dev, dtype=dtype), dt=dt_f)

    p2_cont = torch.where(
        new_stop1.unsqueeze(-1),
        p0_cont,
        torch.where(has_next_u2.unsqueeze(-1), p2_from_q, p2_fb),
    )
    psi2_cont = torch.where(new_stop1, psi0_cont, torch.where(has_next_u2, psi2_from_q, psi2_fb))
    t2_cont = torch.where(
        new_stop1,
        torch.full_like(t2_from_q, STEP_T_MIN),
        torch.where(has_next_u2, t2_from_q, t2_fb),
    )
    sf2_cont = torch.where(new_stop1, ones_n, torch.where(has_next_u2, sf2_from_q, ones_n))

    phi_rem = phi_adv - 1.0
    phi_cont = torch.where(phi_rem <= 1.0e-5, zeros_n, phi_rem.clamp(0.0, 0.25))

    # Merge enter_ds and cont_step branchlessly on top of non-touchdown state.
    enter_ds_3 = enter_ds.unsqueeze(-1)
    cont_3 = cont_step.unsqueeze(-1)

    mode_out = torch.where(cont_step, new_mode, torch.where(enter_ds, torch.full_like(mode_l, MODE_DS_STOP), mode_l))
    p0_out = torch.where(cont_3, p0_cont, torch.where(enter_ds_3, p_l_ds, p0_w))
    psi0_out = torch.where(cont_step, psi0_cont, torch.where(enter_ds, psi_l_d, psi0_w))
    p1_out = torch.where(cont_3, p1_cont, torch.where(enter_ds_3, p_r_ds, p1_w))
    psi1_out = torch.where(cont_step, psi1_cont, torch.where(enter_ds, psi_r_d, psi1_w))
    p2_out = torch.where(cont_3, p2_cont, torch.where(enter_ds_3, p2_ds, p2_w))
    psi2_out = torch.where(cont_step, psi2_cont, torch.where(enter_ds, psi_r_d, psi2_w))
    phi_out = torch.where(cont_step, phi_cont, torch.where(enter_ds, ones_n, phi_adv.clamp(0.0, 1.0)))
    t1_out = torch.where(cont_step, t1_cont, t1_dur)
    t2_out = torch.where(cont_step, t2_cont, t2_dur)
    sf1_out = torch.where(cont_step, pop_stop, torch.where(enter_ds, ones_n, stop_flag_1))
    sf2_out = torch.where(cont_step, sf2_cont, torch.where(enter_ds, ones_n, stop_flag_2))
    ds_hold_out = torch.where(
        enter_ds,
        torch.full((n,), hold_s, device=dev, dtype=dtype),
        torch.where(cont_step, zeros_n, ds_hold_adv),
    )
    ret_out = torch.where(landed, torch.zeros_like(retarget_done), retarget_done)
    q_rel_out = torch.where(
        cont_step[:, None, None],
        q_rel_shifted,
        torch.where(enter_ds[:, None, None], q_rel_empty, queue_rel),
    )
    q_stop_out = torch.where(
        cont_step[:, None],
        q_stop_shifted,
        torch.where(enter_ds[:, None], q_stop_empty, queue_stop),
    )
    q_len_out = torch.where(
        cont_step,
        q_len_shifted,
        torch.where(enter_ds, torch.zeros_like(queue_len), queue_len),
    )

    return {
        "mode": mode_out,
        "p0_w": p0_out,
        "psi0_w": psi0_out,
        "p1_w": p1_out,
        "psi1_w": psi1_out,
        "p2_w": p2_out,
        "psi2_w": psi2_out,
        "phi": phi_out,
        "t1_dur": t1_out,
        "t2_dur": t2_out,
        "stop_flag_1": sf1_out,
        "stop_flag_2": sf2_out,
        "ds_hold_rem": ds_hold_out,
        "retarget_done": ret_out,
        "bout_type": bout_type,
        "bout_rem": bout_rem,
        "bout_cmd": bout_cmd,
        "queue_rel": q_rel_out,
        "queue_stop": q_stop_out,
        "queue_len": q_len_out,
        "queue_first_swing_is_left": q_fs_left,
    }


def replan_footstep_plan_on_push(
    plan: dict[str, torch.Tensor],
    push_mask: torch.Tensor,
    state: torch.Tensor,
    p_l: torch.Tensor,
    psi_l: torch.Tensor,
    p_r: torch.Tensor,
    psi_r: torch.Tensor,
    *,
    stand_pelvis_z: float = G1_COM_HEIGHT,
    step_scale: float | torch.Tensor = 1.0,
    ds_exit_vel_deadband: float = 0.12,
    ds_exit_dcm_deadband: float = 0.06,
    dt: float = 0.02,
) -> dict[str, torch.Tensor]:
    """Synchronous 3D-LIPM capture-point replanning on external velocity impulses (Audit §3.1 P1 #3).

    Pure branchless tensor ops (``torch.compile``-friendly, detaches all robot state/sole inputs):
      * In ``DS-stop`` (when speed > ``ds_exit_vel_deadband`` or DCM error > ``ds_exit_dcm_deadband``):
        exits ``DS-stop`` into an outward recovery swing step (left swings if pushed left, right if pushed right,
        never crossing legs!) aimed at the extrapolated touchdown capture point, clamped to feasible bounds and
        ``V_SWING_MAX * t_rec``.
      * In swing (strictly gated by ``phi <= FREEZE_PHI_LOCK`` [0.70] and ``t_rem > dt + 1e-5``): shifts ``p1_w``
        toward the extrapolated touchdown capture point ``xi_td`` clamped to stance-relative feasible bounds
        (box ∩ reverse ``F_land`` ∩ reach ellipsoid) and remaining reachability ``V_SWING_MAX * t_rem``; releases a
        closing stop if pushed outside the terminal stance box; updates ``p2_w`` smoothly relative to ``p1_new``.
    """
    mode = plan["mode"]
    p0_w = plan["p0_w"]
    psi0_w = plan["psi0_w"]
    p1_w = plan["p1_w"]
    psi1_w = plan["psi1_w"]
    p2_w = plan["p2_w"]
    psi2_w = plan["psi2_w"]
    phi = plan["phi"]
    t1_dur = plan["t1_dur"]
    t2_dur = plan["t2_dur"]
    stop_flag_2 = plan["stop_flag_2"]
    stop_flag_1 = plan.get("stop_flag_1", (mode == MODE_DS_STOP).to(dtype=stop_flag_2.dtype))
    ds_hold_rem = plan["ds_hold_rem"]
    retarget_done = plan["retarget_done"]

    dev = p0_w.device
    dtype = p0_w.dtype
    n = p0_w.shape[0]
    pm = push_mask.to(device=dev, dtype=torch.bool)
    if pm.dim() > 1:
        pm = pm.squeeze(-1)

    p_l_d = p_l.detach().to(device=dev, dtype=dtype)
    psi_l_d = psi_l.detach().to(device=dev, dtype=dtype)
    p_r_d = p_r.detach().to(device=dev, dtype=dtype)
    psi_r_d = psi_r.detach().to(device=dev, dtype=dtype)
    root_xy = state[:, 0:2].detach().to(device=dev, dtype=dtype)
    vel_xy = state[:, 36:38].detach().to(device=dev, dtype=dtype)

    omega_0 = math.sqrt(GRAVITY_ACCEL / max(float(stand_pelvis_z), 0.20))
    xi_0 = root_xy + vel_xy / omega_0
    speed_xy = torch.sqrt((vel_xy ** 2).sum(-1) + 1.0e-12)

    is_ds = mode == MODE_DS_STOP
    is_sw = ~is_ds
    ones = torch.ones(n, device=dev, dtype=dtype)

    # ---- Branch A: Exit DS-stop into an outward recovery swing step ----
    p_mid = 0.5 * (p_l_d[:, :2] + p_r_d[:, :2])
    dcm_err_ds = torch.sqrt(((xi_0 - p_mid) ** 2).sum(-1) + 1.0e-12)
    push_ds_exit = pm & is_ds & ((speed_xy > float(ds_exit_vel_deadband)) | (dcm_err_ds > float(ds_exit_dcm_deadband)))

    cm_raw = torch.cos(psi_l_d) + torch.cos(psi_r_d)
    sm_raw = torch.sin(psi_l_d) + torch.sin(psi_r_d)
    inv_cm = torch.rsqrt(cm_raw * cm_raw + sm_raw * sm_raw + 1.0e-8)
    c_mid, s_mid = cm_raw * inv_cm, sm_raw * inv_cm
    drift_xy = xi_0 - p_mid
    drift_y_body = -s_mid * drift_xy[:, 0] + c_mid * drift_xy[:, 1]
    # Push toward robot LEFT (+Y) -> Left foot swings outward; push toward RIGHT (-Y) -> Right foot swings outward.
    rec_l_sw = drift_y_body >= 0.0
    rec_sign_y = torch.where(rec_l_sw, ones, -ones)
    rec_mode = torch.where(rec_l_sw, torch.full_like(mode, MODE_LEFT_SWING), torch.full_like(mode, MODE_RIGHT_SWING))

    rec_p0_xy = torch.where(rec_l_sw.unsqueeze(-1), p_r_d[:, :2], p_l_d[:, :2])
    rec_p0_z = torch.where(rec_l_sw, p1_w[:, 2], p0_w[:, 2])
    rec_p0 = torch.cat([rec_p0_xy, rec_p0_z.unsqueeze(-1)], dim=-1)
    rec_psi0 = torch.where(rec_l_sw, psi_r_d, psi_l_d)
    rec_sw_xy = torch.where(rec_l_sw.unsqueeze(-1), p_l_d[:, :2], p_r_d[:, :2])

    t1_rec = torch.full((n,), 0.36, device=dev, dtype=dtype).clamp(STEP_T_MIN, STEP_T_MAX)
    t2_rec = torch.full((n,), 0.40, device=dev, dtype=dtype).clamp(STEP_T_MIN, STEP_T_MAX)
    xi_td_ds = rec_p0_xy + torch.exp(omega_0 * t1_rec).clamp(max=8.0).unsqueeze(-1) * (xi_0 - rec_p0_xy)

    c0_r, s0_r = torch.cos(rec_psi0), torch.sin(rec_psi0)
    rel_ds = _rot2d_inv(c0_r, s0_r, xi_td_ds - rec_p0_xy)
    dx_ds = rel_ds[:, 0].clamp(STEP_DX_BACK_MAX, STEP_DX_FWD_MAX)
    lat_ds = (rec_sign_y * rel_ds[:, 1]).clamp(MIN_LATERAL_CLEARANCE, MAX_LATERAL_REACH)
    dy_ds = rec_sign_y * lat_ds
    wx_r1, wy_r1 = _rot2d_fwd(rec_psi0, dx_ds, dy_ds)
    cand_ds_xy = torch.stack([rec_p0_xy[:, 0] + wx_r1, rec_p0_xy[:, 1] + wy_r1], dim=-1)
    rad_ds = V_SWING_MAX * t1_rec
    d_sw_ds = cand_ds_xy - rec_sw_xy
    dist_ds = torch.sqrt((d_sw_ds ** 2).sum(-1) + 1.0e-12)
    cand_ds_xy = rec_sw_xy + d_sw_ds * torch.minimum(ones, rad_ds / dist_ds).unsqueeze(-1)
    # Re-project inside stance-relative box ∩ reverse F_land ∩ reach ellipsoid (dpsi == 0).
    rel_ds2 = _rot2d_inv(c0_r, s0_r, cand_ds_xy - rec_p0_xy)
    zeros_n = torch.zeros_like(rel_ds2[:, 0])
    dx_ds2, dy_ds2, _ = _project_rel_step_feasible(
        rel_ds2[:, 0],
        rel_ds2[:, 1],
        zeros_n,
        rec_sign_y,
        dx_lo=ones * STEP_DX_BACK_MAX,
        dx_hi=ones * STEP_DX_FWD_MAX,
        lat_lo=ones * MIN_LATERAL_CLEARANCE,
        lat_hi=ones * MAX_LATERAL_REACH,
        dpsi_signed_lo=zeros_n,
        dpsi_signed_hi=zeros_n,
    )
    rec_p1, rec_psi1 = apply_world_rel_step(rec_p0, rec_psi0, dx_ds2, dy_ds2, zeros_n, zeros_n)
    # Smooth closing step u_2 beside recovery u_1
    rec_p2, rec_psi2 = apply_world_rel_step(
        rec_p1,
        rec_psi1,
        torch.zeros_like(dx_ds2),
        -rec_sign_y * NOMINAL_STANCE_WIDTH,
        torch.zeros_like(dx_ds2),
        torch.zeros_like(dx_ds2),
    )

    # ---- Branch B: Mid-swing DCM capture-point replanning ----
    sw_is_l = mode == MODE_LEFT_SWING
    sw_sign_y = torch.where(sw_is_l, ones, -ones)
    p_sw_live = torch.where(sw_is_l.unsqueeze(-1), p_l_d, p_r_d)
    t_rem = ((1.0 - phi.clamp(0.0, 1.0)) * t1_dur.clamp(min=STEP_T_MIN)).clamp(min=0.0)
    raw_rad = V_SWING_MAX * t_rem

    xi_td_sw = p0_w[:, :2] + torch.exp(omega_0 * t_rem).clamp(max=8.0).unsqueeze(-1) * (xi_0 - p0_w[:, :2])
    c0_s, s0_s = torch.cos(psi0_w), torch.sin(psi0_w)
    rel_xi = _rot2d_inv(c0_s, s0_s, xi_td_sw - p0_w[:, :2])

    was_stop1 = stop_flag_1 > 0.5
    s_eff = _clamp_step_scale(step_scale, dev, dtype)
    s_stop = s_eff.clamp(min=0.4) if isinstance(s_eff, torch.Tensor) else max(0.4, float(s_eff))
    dx_stop_lim = ones * (0.08 * s_stop)
    # Release closing-stop if push knocked capture point outside terminal stance tolerance
    release_stop1 = was_stop1 & ((rel_xi[:, 0].abs() > (dx_stop_lim + 0.04)) | ((sw_sign_y * rel_xi[:, 1] - NOMINAL_STANCE_WIDTH).abs() > 0.05))
    keep_stop1 = was_stop1 & (~release_stop1)

    dx_sw = rel_xi[:, 0].clamp(STEP_DX_BACK_MAX, STEP_DX_FWD_MAX)
    lat_sw = (sw_sign_y * rel_xi[:, 1]).clamp(MIN_LATERAL_CLEARANCE, MAX_LATERAL_REACH)
    dx_sw = torch.where(keep_stop1, torch.maximum(torch.minimum(rel_xi[:, 0], dx_stop_lim), -dx_stop_lim), dx_sw)
    lat_sw = torch.where(keep_stop1, (sw_sign_y * rel_xi[:, 1]).clamp(0.22, 0.26), lat_sw)
    wx_s1, wy_s1 = _rot2d_fwd(psi0_w, dx_sw, sw_sign_y * lat_sw)
    des_sw_xy = torch.stack([p0_w[:, 0] + wx_s1, p0_w[:, 1] + wy_s1], dim=-1)

    d_from_sw = des_sw_xy - p_sw_live[:, :2]
    dist_sw = torch.sqrt((d_from_sw ** 2).sum(-1) + 1.0e-12)
    clamped_sw_xy = p_sw_live[:, :2] + d_from_sw * torch.minimum(ones, raw_rad / dist_sw).unsqueeze(-1)
    rel_sw2 = _rot2d_inv(c0_s, s0_s, clamped_sw_xy - p0_w[:, :2])
    dx_lo_sw = torch.where(keep_stop1, -dx_stop_lim, ones * STEP_DX_BACK_MAX)
    dx_hi_sw = torch.where(keep_stop1, dx_stop_lim, ones * STEP_DX_FWD_MAX)
    lat_lo_sw = torch.where(keep_stop1, ones * 0.22, ones * MIN_LATERAL_CLEARANCE)
    lat_hi_sw = torch.where(keep_stop1, ones * 0.26, ones * MAX_LATERAL_REACH)
    dpsi_lo_sw = torch.where(keep_stop1, ones * -0.08, ones * STEP_DYAW_INWARD_MAX)
    dpsi_hi_sw = torch.where(keep_stop1, ones * 0.08, ones * STEP_DYAW_MAX)
    dx_sw2, dy_sw2, rel_yaw_sw = _project_rel_step_feasible(
        rel_sw2[:, 0],
        rel_sw2[:, 1],
        _wrap_angle(psi1_w - psi0_w),
        sw_sign_y,
        dx_lo=dx_lo_sw,
        dx_hi=dx_hi_sw,
        lat_lo=lat_lo_sw,
        lat_hi=lat_hi_sw,
        dpsi_signed_lo=dpsi_lo_sw,
        dpsi_signed_hi=dpsi_hi_sw,
    )
    wx_s2, wy_s2 = _rot2d_fwd(psi0_w, dx_sw2, dy_sw2)
    cand_sw_xy = torch.stack([p0_w[:, 0] + wx_s2, p0_w[:, 1] + wy_s2], dim=-1)

    reach_ok = ((cand_sw_xy - p_sw_live[:, :2]) ** 2).sum(-1) <= (raw_rad + 1.0e-5) ** 2
    dt_guard = max(0.0, float(dt)) + 1.0e-5
    push_sw = pm & is_sw & (phi <= FREEZE_PHI_LOCK) & (t_rem > dt_guard) & reach_ok

    p1_sw_new = torch.cat([cand_sw_xy, p1_w[:, 2:3]], dim=-1)
    psi1_sw_new = _wrap_angle(psi0_w + rel_yaw_sw)

    # Smoothly adjust u_2 relative to updated u_1 (preserving relative displacement, clamped + feasible)
    next_sign_y = -sw_sign_y
    c1_old, s1_old = torch.cos(psi1_w), torch.sin(psi1_w)
    rel2 = _rot2d_inv(c1_old, s1_old, p2_w[:, :2] - p1_w[:, :2])
    dpsi2_old = _wrap_angle(psi2_w - psi1_w)
    # If closing stop was released, place recovery u_2 neatly beside p1_sw_new as a closing step
    dx2_in = torch.where(release_stop1, torch.zeros_like(rel2[:, 0]), rel2[:, 0])
    dy2_in = torch.where(release_stop1, next_sign_y * NOMINAL_STANCE_WIDTH, rel2[:, 1])
    dpsi2_in = torch.where(release_stop1, torch.zeros_like(dpsi2_old), dpsi2_old)
    sf2_sw_bool = (stop_flag_2 > 0.5) | release_stop1 | keep_stop1
    dx2_f, dy2_f, dz2_f, dpsi2_f, t2_sw_new = enforce_step_feasibility(
        p0_w,
        psi0_w,
        p1_sw_new,
        psi1_sw_new,
        dx2_in,
        dy2_in,
        p2_w[:, 2] - p1_w[:, 2],
        dpsi2_in,
        t2_dur,
        ~sw_is_l,
        t_prev_dur=t1_dur,
        is_closing_stop=sf2_sw_bool,
        step_scale=step_scale,
        stand_pelvis_z=stand_pelvis_z,
        enforce_vel_continuity=False,
    )
    p2_sw_cand, psi2_sw_cand = apply_world_rel_step(p1_sw_new, psi1_sw_new, dx2_f, dy2_f, dz2_f, dpsi2_f)
    p2_sw_new = torch.where(keep_stop1.unsqueeze(-1), p0_w, p2_sw_cand)
    psi2_sw_new = torch.where(keep_stop1, psi0_w, psi2_sw_cand)
    sf1_sw_new = keep_stop1.to(dtype=stop_flag_1.dtype)
    sf2_sw_new = sf2_sw_bool.to(dtype=stop_flag_2.dtype)

    # Combine Branch B (swing replan) and Branch A (DS-stop exit)
    out_mode = torch.where(push_ds_exit, rec_mode, mode)
    out_p0 = torch.where(push_ds_exit.unsqueeze(-1), rec_p0, p0_w)
    out_psi0 = torch.where(push_ds_exit, rec_psi0, psi0_w)
    out_p1 = torch.where(push_ds_exit.unsqueeze(-1), rec_p1, torch.where(push_sw.unsqueeze(-1), p1_sw_new, p1_w))
    out_psi1 = torch.where(push_ds_exit, rec_psi1, torch.where(push_sw, psi1_sw_new, psi1_w))
    out_p2 = torch.where(push_ds_exit.unsqueeze(-1), rec_p2, torch.where(push_sw.unsqueeze(-1), p2_sw_new, p2_w))
    out_psi2 = torch.where(push_ds_exit, rec_psi2, torch.where(push_sw, psi2_sw_new, psi2_w))
    out_phi = torch.where(push_ds_exit, torch.zeros_like(phi), phi)
    out_t1 = torch.where(push_ds_exit, t1_rec.to(dtype=t1_dur.dtype), t1_dur)
    out_t2 = torch.where(
        push_ds_exit,
        t2_rec.to(dtype=t2_dur.dtype),
        torch.where(push_sw, t2_sw_new.to(dtype=t2_dur.dtype), t2_dur),
    )
    out_sf1 = torch.where(push_ds_exit, torch.zeros_like(stop_flag_1), torch.where(push_sw, sf1_sw_new, stop_flag_1))
    out_sf2 = torch.where(push_ds_exit, torch.ones_like(stop_flag_2), torch.where(push_sw, sf2_sw_new, stop_flag_2))
    out_ds_rem = torch.where(push_ds_exit, torch.zeros_like(ds_hold_rem), ds_hold_rem)
    out_ret = torch.where(push_ds_exit, torch.zeros_like(retarget_done), retarget_done | push_sw)

    out = dict(plan)
    out.update(
        mode=out_mode,
        p0_w=out_p0,
        psi0_w=out_psi0,
        p1_w=out_p1,
        psi1_w=out_psi1,
        p2_w=out_p2,
        psi2_w=out_psi2,
        phi=out_phi,
        t1_dur=out_t1,
        t2_dur=out_t2,
        stop_flag_1=out_sf1,
        stop_flag_2=out_sf2,
        ds_hold_rem=out_ds_rem,
        retarget_done=out_ret,
    )
    return out


def _make_open_loop_step_fn(use_retarget: bool):
    """Build flat-tensor single-step open-loop kernel taking 0-D tensor scalars (prevents Dynamo float recompile storms)."""

    def _open_loop_step(
        mode: torch.Tensor,
        p0_w: torch.Tensor,
        psi0_w: torch.Tensor,
        p1_w: torch.Tensor,
        psi1_w: torch.Tensor,
        p2_w: torch.Tensor,
        psi2_w: torch.Tensor,
        phi: torch.Tensor,
        t1_dur: torch.Tensor,
        t2_dur: torch.Tensor,
        stop_flag_1: torch.Tensor,
        stop_flag_2: torch.Tensor,
        ds_hold_rem: torch.Tensor,
        retarget_done: torch.Tensor,
        bout_type: torch.Tensor,
        bout_rem: torch.Tensor,
        bout_cmd: torch.Tensor,
        dt_t: torch.Tensor,
        step_scale_t: torch.Tensor,
        retarget_prob_t: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        nxt = _advance_plan_one_tick(
            {
                "mode": mode,
                "p0_w": p0_w,
                "psi0_w": psi0_w,
                "p1_w": p1_w,
                "psi1_w": psi1_w,
                "p2_w": p2_w,
                "psi2_w": psi2_w,
                "phi": phi,
                "t1_dur": t1_dur,
                "t2_dur": t2_dur,
                "stop_flag_1": stop_flag_1,
                "stop_flag_2": stop_flag_2,
                "ds_hold_rem": ds_hold_rem,
                "retarget_done": retarget_done,
                "bout_type": bout_type,
                "bout_rem": bout_rem,
                "bout_cmd": bout_cmd,
            },
            dt_t,
            step_scale=step_scale_t,
            retarget_prob=retarget_prob_t,
            _use_retarget=use_retarget,
            _mask_inactive=False,
        )
        is_ds = nxt["mode"] == MODE_DS_STOP
        phi_tgt = torch.where(is_ds, torch.ones_like(nxt["phi"]), nxt["phi"].clamp(0.0, 1.0))
        t_rem = torch.where(is_ds, torch.zeros_like(phi_tgt), (1.0 - phi_tgt) * nxt["t1_dur"])
        return (
            nxt["mode"],          # 0
            nxt["p0_w"],          # 1
            nxt["psi0_w"],        # 2
            nxt["p1_w"],          # 3
            nxt["psi1_w"],        # 4
            nxt["p2_w"],          # 5
            nxt["psi2_w"],        # 6
            nxt["phi"],           # 7
            nxt["t1_dur"],        # 8
            nxt["t2_dur"],        # 9
            nxt["stop_flag_1"],   # 10
            nxt["stop_flag_2"],   # 11
            nxt["ds_hold_rem"],   # 12
            nxt["retarget_done"], # 13
            nxt["bout_type"],     # 14
            nxt["bout_rem"],      # 15
            nxt["bout_cmd"],      # 16
            phi_tgt,              # 17
            t_rem,                # 18
        )

    return _open_loop_step


_OPEN_LOOP_EAGER_FNS: dict[bool, Any] = {
    False: _make_open_loop_step_fn(False),
    True: _make_open_loop_step_fn(True),
}
_COMPILED_OPEN_LOOP_STEP_CACHE: dict[tuple[bool, str, str], Any] = {}


def _get_open_loop_step_fn(use_retarget: bool, device_type: str, compile_mode: str | None) -> tuple[Any, Any, tuple[bool, str, str] | None]:
    eager_fn = _OPEN_LOOP_EAGER_FNS[bool(use_retarget)]
    if compile_mode is None or compile_mode == "" or _is_compiling():
        return eager_fn, eager_fn, None
    key = (bool(use_retarget), device_type, compile_mode)
    cached = _COMPILED_OPEN_LOOP_STEP_CACHE.get(key)
    if cached is not None:
        return cached, eager_fn, key
    if not hasattr(torch, "compile"):
        _COMPILED_OPEN_LOOP_STEP_CACHE[key] = eager_fn
        return eager_fn, eager_fn, key
    try:
        if not os.access(Path.home(), os.W_OK):
            os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
            os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")
        mode = None if compile_mode == "default" else compile_mode
        compiled_fn = torch.compile(eager_fn, mode=mode, dynamic=False)
    except Exception:  # noqa: BLE001 - torch.compile backends raise arbitrary compiler/runtime errors
        compiled_fn = eager_fn
    _COMPILED_OPEN_LOOP_STEP_CACHE[key] = compiled_fn
    return compiled_fn, eager_fn, key


@torch.no_grad()
def rollout_footstep_horizon(
    start_state: torch.Tensor,
    synth_state: dict[str, torch.Tensor] | None,
    horizon: int,
    dt: float,
    fk: G1Kinematics | None = None,
    *,
    step_scale: float = 1.0,
    retarget_prob: float = 0.0,
    ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    compile_mode: str | None = "auto",
) -> FootstepHorizonTargets:
    """Pre-roll ``(H+1)`` continuous origin-free world-frame ``FootstepHorizonTargets`` under ``@torch.no_grad()``.

    ``compile_mode="auto"`` enables static single-step ``torch.compile(..., dynamic=False)`` on CUDA tensors only
    (passing ``dt``, ``step_scale``, and ``retarget_prob`` as 0-D tensors to avoid curriculum recompile storms), while
    staying eager on CPU. Pass ``compile_mode="default"`` to opt into compilation explicitly or ``None`` for eager.
    """
    dev = start_state.device
    plan = init_footstep_plan_state(
        start_state, synth_state, fk, ankle_poses=ankle_poses, step_scale=step_scale
    )

    st0 = footstep_plan_to_targets(plan)
    steps = [st0]
    dt_f = float(dt)
    if horizon > 0 and not (dt_f > 0.0):
        steps.extend([st0] * horizon)
    elif horizon > 0:
        eff_mode = ("default" if dev.type == "cuda" else None) if compile_mode == "auto" else compile_mode
        if eff_mode:
            use_retarget = float(retarget_prob) > 0.0
            step_fn, eager_fn, cache_key = _get_open_loop_step_fn(use_retarget, dev.type, eff_mode)
            dt_t = torch.full((), dt_f, device=dev, dtype=plan["phi"].dtype)
            step_scale_t = torch.full((), float(step_scale), device=dev, dtype=plan["phi"].dtype)
            retarget_prob_t = torch.full((), float(retarget_prob), device=dev, dtype=plan["phi"].dtype)
            state_tuple: tuple[torch.Tensor, ...] = (
                plan["mode"],
                plan["p0_w"],
                plan["psi0_w"],
                plan["p1_w"],
                plan["psi1_w"],
                plan["p2_w"],
                plan["psi2_w"],
                plan["phi"],
                plan["t1_dur"],
                plan["t2_dur"],
                plan["stop_flag_1"],
                plan["stop_flag_2"],
                plan["ds_hold_rem"],
                plan["retarget_done"],
                plan["bout_type"],
                plan["bout_rem"],
                plan["bout_cmd"],
            )
            for _ in range(horizon):
                try:
                    step_out = step_fn(*state_tuple, dt_t, step_scale_t, retarget_prob_t)
                except Exception:
                    if step_fn is eager_fn:
                        raise
                    if cache_key is not None:
                        _COMPILED_OPEN_LOOP_STEP_CACHE[cache_key] = eager_fn
                    step_fn = eager_fn
                    step_out = step_fn(*state_tuple, dt_t, step_scale_t, retarget_prob_t)
                state_tuple = step_out[:17]
                steps.append(
                    FootstepStepTargets(
                        mode=step_out[0],
                        p0_w=step_out[1],
                        psi0_w=step_out[2],
                        p1_w=step_out[3],
                        psi1_w=step_out[4],
                        phi=step_out[17],
                        t_rem=step_out[18],
                        p2_w=step_out[5],
                        psi2_w=step_out[6],
                        stop_flag_2=step_out[11],
                        t2_dur=step_out[9],
                        stop_flag_1=step_out[10],
                        t1_dur=step_out[8],
                        ds_hold_rem=step_out[12],
                        retarget_done=step_out[13],
                    )
                )
        else:
            for _ in range(horizon):
                plan = _advance_plan_one_tick(
                    plan,
                    dt_f,
                    step_scale=step_scale,
                    retarget_prob=retarget_prob,
                    _mask_inactive=False,
                )
                steps.append(footstep_plan_to_targets(plan))

    return FootstepHorizonTargets(
        mode=torch.stack([st.mode for st in steps], dim=0),
        p0_w=torch.stack([st.p0_w for st in steps], dim=0),
        psi0_w=torch.stack([st.psi0_w for st in steps], dim=0),
        p1_w=torch.stack([st.p1_w for st in steps], dim=0),
        psi1_w=torch.stack([st.psi1_w for st in steps], dim=0),
        phi=torch.stack([st.phi for st in steps], dim=0),
        t_rem=torch.stack([st.t_rem for st in steps], dim=0),
        p2_w=torch.stack([st.p2_w for st in steps], dim=0),
        psi2_w=torch.stack([st.psi2_w for st in steps], dim=0),
        stop_flag_2=torch.stack([st.stop_flag_2 for st in steps], dim=0),
        t2_dur=torch.stack([st.t2_dur for st in steps], dim=0),
        stop_flag_1=torch.stack([st.stop_flag_1 for st in steps if st.stop_flag_1 is not None], dim=0),
        t1_dur=torch.stack([st.t1_dur for st in steps if st.t1_dur is not None], dim=0),
        ds_hold_rem=torch.stack([st.ds_hold_rem for st in steps if st.ds_hold_rem is not None], dim=0),
        retarget_done=torch.stack([st.retarget_done for st in steps if st.retarget_done is not None], dim=0),
    )


# ---------------------------------------------------------------------- mjlab CommandTerm for Simulator Rollouts


class FootstepWalkCommand(CommandTerm):
    """Procedural discrete 2-step footstep command term for ``ManagerBasedRlEnv`` (``footstep_walk=True``)."""

    cfg: FootstepWalkCommandCfg
    _env: ManagerBasedRlEnv

    def __init__(self, cfg: FootstepWalkCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
        self.robot_root_body_index = self.robot.body_names.index(cfg.root_body_name)
        bnames = [nm.split("/")[-1] for nm in self.robot.body_names]
        self.left_ankle_idx = bnames.index("left_ankle_roll_link")
        self.right_ankle_idx = bnames.index("right_ankle_roll_link")
        if cfg.body_names:
            self.body_indexes = torch.tensor(
                self.robot.find_bodies(cfg.body_names, preserve_order=True)[0],
                dtype=torch.long,
                device=self.device,
            )
        else:
            self.body_indexes = torch.tensor([self.robot_root_body_index], dtype=torch.long, device=self.device)

        default_joint_pos = self.robot.data.default_joint_pos[0].detach()
        self._locked = tuple(cfg.locked_joint_ids)
        if self._locked:
            from supermimic.envs.lock_waist import expand_joints, joint_slots

            slots = joint_slots(self.robot.joint_names)
            self._slots = torch.tensor(slots, dtype=torch.long, device=self.device)
            default_joint_pos = expand_joints(default_joint_pos, self._slots, 0.0)

        stand_ref_np, _ = build_symmetric_stand_ref71(default_joint_pos.cpu().numpy())
        self._stand_ref_71 = torch.as_tensor(stand_ref_np, dtype=torch.float32, device=self.device)
        self.stand_pelvis_z: float = float(cfg.stand_pelvis_z) if cfg.stand_pelvis_z is not None else float(stand_ref_np[2])
        self._fk = G1Kinematics(load_g1_model(), device=self.device, dtype=torch.float32)
        self._fk_left_ankle_idx: int = int(self._fk.body_index("left_ankle_roll_link"))
        self._fk_right_ankle_idx: int = int(self._fk.body_index("right_ankle_roll_link"))

        n = self.num_envs
        dev = self.device
        self.step_scale: float = float(cfg.initial_step_scale)
        self.retarget_prob: float = float(cfg.initial_retarget_prob)
        self.clip_end = torch.zeros((n,), dtype=torch.bool, device=dev)
        self._frame = torch.zeros((n,), dtype=torch.long, device=dev)
        self._root_z_offset = torch.tensor([0.0, 0.0, self.stand_pelvis_z], dtype=torch.float32, device=dev)
        self._id_quat = torch.zeros((n, 4), dtype=torch.float32, device=dev)
        self._id_quat[:, 0] = 1.0
        self.forced_g_step: torch.Tensor | None = None
        self._compute_dt: float | torch.Tensor | None = None
        self._pose_ranges: torch.Tensor | None = (
            torch.tensor([cfg.pose_range.get(k, (0.0, 0.0)) for k in _RANGE_KEYS], dtype=torch.float32, device=dev)
            if cfg.pose_range
            else None
        )
        self._vel_ranges: torch.Tensor | None = (
            torch.tensor([cfg.velocity_range.get(k, (0.0, 0.0)) for k in _RANGE_KEYS], dtype=torch.float32, device=dev)
            if cfg.velocity_range
            else None
        )
        self._cached_live_soles: tuple[torch.Tensor, ...] | None = None
        self._cached_foot_err: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._sole_cache_step: int | None = None
        self._sole_cache_refs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._sole_cache_vers: tuple[int, int, int] | None = None

        self.plan: dict[str, torch.Tensor] = {
            "mode": torch.full((n,), MODE_DS_STOP, dtype=torch.long, device=dev),
            "p0_w": torch.zeros((n, 3), dtype=torch.float32, device=dev),
            "psi0_w": torch.zeros((n,), dtype=torch.float32, device=dev),
            "p1_w": torch.zeros((n, 3), dtype=torch.float32, device=dev),
            "psi1_w": torch.zeros((n,), dtype=torch.float32, device=dev),
            "p2_w": torch.zeros((n, 3), dtype=torch.float32, device=dev),
            "psi2_w": torch.zeros((n,), dtype=torch.float32, device=dev),
            "phi": torch.ones((n,), dtype=torch.float32, device=dev),
            "t1_dur": torch.full((n,), 0.42, dtype=torch.float32, device=dev),
            "t2_dur": torch.full((n,), 0.42, dtype=torch.float32, device=dev),
            "stop_flag_1": torch.ones((n,), dtype=torch.float32, device=dev),
            "stop_flag_2": torch.ones((n,), dtype=torch.float32, device=dev),
            "ds_hold_rem": torch.full((n,), 0.50, dtype=torch.float32, device=dev),
            "retarget_done": torch.zeros((n,), dtype=torch.bool, device=dev),
            "bout_type": torch.full((n,), BOUT_MIXED_RANDOM, dtype=torch.long, device=dev),
            "bout_rem": torch.zeros((n,), dtype=torch.long, device=dev),
            "bout_cmd": torch.zeros((n, 4), dtype=torch.float32, device=dev),
        }

        # Shared per-env reset sole XY cache for SpatialFootTribology step-0 accuracy before sim.forward().
        self._reset_foot_xy_l = torch.zeros((n, 2), dtype=torch.float32, device=dev)
        self._reset_foot_xy_r = torch.zeros((n, 2), dtype=torch.float32, device=dev)
        self._reset_foot_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        env._sm_reset_foot_xy_local = (self._reset_foot_xy_l, self._reset_foot_xy_r, self._reset_foot_step)

        for k in ("error_foot_xy", "error_foot_yaw", "error_td_xy", "error_td_yaw", "error_td_valid", "step_scale"):
            self.metrics[k] = torch.zeros(n, dtype=torch.float32, device=dev)
        self.metrics["step_scale"][:] = self.step_scale

        # Opt-in Gen 2+ 70/20/10 mixed-command state (strictly default OFF -> 0 B GPU overhead).
        self._gen2_enabled: bool = False
        self._gen2_sampler: Any = None
        self._gen2_cfg: Any = None
        self._gen2_path_gen: Any = None
        self._gen2_path_table: Any = None
        self._gen2_env_bucket: torch.Tensor | None = None
        self._gen2_replan_timer: torch.Tensor | None = None
        self._gen2_ep_time: torch.Tensor | None = None
        self._gen2_ratio_learned: float = 0.0
        self._gen2_ratio_boundary: float = 1.0
        self._gen2_ratio_retarget: float = 0.0
        self._gen2_replan_count: torch.Tensor | None = None
        self._gen2_u1_lock_count: torch.Tensor | None = None
        self._gen2_ds_exit_count: torch.Tensor | None = None
        self._gen2_boundary_extreme_steps: torch.Tensor | None = None
        self._gen2_retarget_bucket_triggers: torch.Tensor | None = None
        self._gen2_step_count: int = 0

    # ------------------------------------------------------------------ Public API

    @property
    def gen2_enabled(self) -> bool:
        return bool(self._gen2_enabled)

    @property
    def env_cmd_bucket(self) -> torch.Tensor | None:
        return self._gen2_env_bucket

    @property
    def path_episode_id(self) -> torch.Tensor | None:
        return None if self._gen2_path_table is None else self._gen2_path_table.env_episode_id

    @property
    def path_s_cursor(self) -> torch.Tensor | None:
        return None if self._gen2_path_table is None else self._gen2_path_table.env_s_cursor

    def configure_gen2_mixed_cmd(
        self,
        sampler_net: Any,
        cfg: Any = None,
        path_generator: Any = None,
        path_table: Any = None,
    ) -> None:
        """Enable opt-in Gen 2+ 70/20/10 mixed-command mode with a frozen ``FootstepSamplerNet``.

        Keeps ``self.plan`` strictly at its 17 canonical keys; full SE(2) paths and obstacle tubes
        live in ``EpisodePathTable`` (compact ``8 B/row`` per-env index, memory-decoupled from
        ``ReplayBuffer.extra_state``).
        """
        from supermimic.envs.path_generator import (
            EpisodePathTable,
            PathGeneratorCfg,
            RandomPathGenerator,
        )
        from supermimic.training.schedule import Gen2MixedCmdCfg, compute_gen2_mixed_cmd_ratios

        if sampler_net is None or not callable(getattr(sampler_net, "predict", None)):
            raise TypeError("configure_gen2_mixed_cmd requires a FootstepSamplerNet with a .predict() method")

        gen2_cfg = Gen2MixedCmdCfg() if cfg is None else cfg
        ratios = compute_gen2_mixed_cmd_ratios(0.0, gen2_cfg)

        if hasattr(sampler_net, "to"):
            sampler_net.to(self.device)
        if hasattr(sampler_net, "eval"):
            sampler_net.eval()
        if hasattr(sampler_net, "requires_grad_"):
            sampler_net.requires_grad_(False)

        n = self.num_envs
        dev = self.device
        if path_generator is not None:
            if path_table is not None and path_generator.table is not path_table:
                raise ValueError("path_generator.table must match provided path_table")
            if int(path_generator.num_envs) != n:
                raise ValueError(
                    f"path_generator.num_envs={path_generator.num_envs} must match command num_envs={n}"
                )
            path_generator.to(dev)
            pg = path_generator
            pt = path_generator.table
        elif path_table is not None:
            if int(path_table.num_envs) != n:
                raise ValueError(f"path_table.num_envs={path_table.num_envs} must match command num_envs={n}")
            pt = path_table.to(dev)
            pg_cfg = PathGeneratorCfg(
                capacity_episodes=int(pt.capacity_episodes),
                num_knots=int(pt.num_knots),
                max_obstacles=int(pt.max_obstacles),
                obstacle_prob=float(gen2_cfg.obstacle_prob),
            )
            pg = RandomPathGenerator(num_envs=n, cfg=pg_cfg, table=pt, device=dev)
        else:
            pg_cfg = PathGeneratorCfg(
                capacity_episodes=int(gen2_cfg.path_table_capacity),
                num_knots=int(gen2_cfg.path_max_waypoints),
                max_obstacles=int(gen2_cfg.path_max_obs),
                obstacle_prob=float(gen2_cfg.obstacle_prob),
            )
            pt = EpisodePathTable(
                capacity_episodes=pg_cfg.capacity_episodes,
                num_knots=pg_cfg.num_knots,
                max_obstacles=pg_cfg.max_obstacles,
                num_envs=n,
                device=dev,
            )
            pg = RandomPathGenerator(num_envs=n, cfg=pg_cfg, table=pt, device=dev)

        self._gen2_sampler = sampler_net
        self._gen2_cfg = gen2_cfg
        self._gen2_path_gen = pg
        self._gen2_path_table = pt
        self._gen2_ratio_learned = float(ratios.learned_path_ratio)
        self._gen2_ratio_boundary = float(ratios.boundary_explore_ratio)
        self._gen2_ratio_retarget = float(ratios.retarget_stop_ratio)
        self._gen2_env_bucket = torch.zeros((n,), dtype=torch.long, device=dev)
        self._gen2_replan_timer = torch.zeros((n,), dtype=torch.float32, device=dev)
        self._gen2_ep_time = torch.zeros((n,), dtype=torch.float32, device=dev)
        self._gen2_replan_count = torch.zeros((), dtype=torch.long, device=dev)
        self._gen2_u1_lock_count = torch.zeros((), dtype=torch.long, device=dev)
        self._gen2_ds_exit_count = torch.zeros((), dtype=torch.long, device=dev)
        self._gen2_boundary_extreme_steps = torch.zeros((), dtype=torch.long, device=dev)
        self._gen2_retarget_bucket_triggers = torch.zeros((), dtype=torch.long, device=dev)
        self._gen2_step_count = 0
        self._gen2_enabled = True
        self._assign_gen2_buckets(torch.arange(n, dtype=torch.long, device=dev))

    def set_gen2_mix_ratios(self, learned: float, boundary: float, retarget_stop: float) -> None:
        """Update active Gen 2+ per-env bucket mixture ratios (enforcing sum=1 and anti-collapse floor)."""
        from supermimic.training.schedule import _validate_gen2_ratios

        floor = (
            float(self._gen2_cfg.min_boundary_explore_ratio)
            if self._gen2_cfg is not None
            else 1.0e-9
        )
        l_r, b_r, r_r, _ = _validate_gen2_ratios(learned, boundary, retarget_stop, floor)
        self._gen2_ratio_learned = l_r
        self._gen2_ratio_boundary = b_r
        self._gen2_ratio_retarget = r_r

    @torch.no_grad()
    def gen2_mix_metrics(self) -> dict[str, float]:
        """Return compact Gen 2+ telemetry dict for ``loop.py`` logging (empty dict when OFF)."""
        if not self._gen2_enabled or self._gen2_env_bucket is None:
            return {}
        b = self._gen2_env_bucket
        is_l = b == GEN2_BUCKET_LEARNED_PATH
        is_b = b == GEN2_BUCKET_BOUNDARY_EXPLORE
        is_r = b == GEN2_BUCKET_RETARGET_STOP
        n_l = int(is_l.sum().item())
        mean_s = 0.0
        valid_frac = 0.0
        if n_l > 0 and self._gen2_path_table is not None:
            ep_l = self._gen2_path_table.env_episode_id[is_l]
            sc_l = self._gen2_path_table.env_s_cursor[is_l]
            valid_l = self._gen2_path_table.is_valid(ep_l)
            valid_frac = float(valid_l.to(torch.float32).mean().item())
            if bool(valid_l.any().item()):
                mean_s = float(sc_l[valid_l].mean().item())
        return {
            "ratio_learned_target": float(self._gen2_ratio_learned),
            "ratio_boundary_target": float(self._gen2_ratio_boundary),
            "ratio_retarget_target": float(self._gen2_ratio_retarget),
            "frac_learned_active": float(is_l.to(torch.float32).mean().item()),
            "frac_boundary_active": float(is_b.to(torch.float32).mean().item()),
            "frac_retarget_active": float(is_r.to(torch.float32).mean().item()),
            "replan_count": float(self._gen2_replan_count.item()) if self._gen2_replan_count is not None else 0.0,
            "u1_lock_count": float(self._gen2_u1_lock_count.item()) if self._gen2_u1_lock_count is not None else 0.0,
            "ds_exit_count": float(self._gen2_ds_exit_count.item()) if self._gen2_ds_exit_count is not None else 0.0,
            "boundary_extreme_steps": (
                float(self._gen2_boundary_extreme_steps.item())
                if self._gen2_boundary_extreme_steps is not None
                else 0.0
            ),
            "retarget_bucket_triggers": (
                float(self._gen2_retarget_bucket_triggers.item())
                if self._gen2_retarget_bucket_triggers is not None
                else 0.0
            ),
            "mean_path_s_cursor": mean_s,
            "valid_path_frac": valid_frac,
            "step_count": float(self._gen2_step_count),
        }

    def _assign_gen2_buckets(self, env_ids: torch.Tensor) -> torch.Tensor:
        assert self._gen2_env_bucket is not None
        m = int(env_ids.numel())
        dev = self.device
        u = torch.rand(m, device=dev, dtype=torch.float32)
        t0 = float(self._gen2_ratio_learned)
        t1 = t0 + float(self._gen2_ratio_boundary)
        bucket = torch.where(
            u < t0,
            torch.full((m,), GEN2_BUCKET_LEARNED_PATH, dtype=torch.long, device=dev),
            torch.where(
                u < t1,
                torch.full((m,), GEN2_BUCKET_BOUNDARY_EXPLORE, dtype=torch.long, device=dev),
                torch.full((m,), GEN2_BUCKET_RETARGET_STOP, dtype=torch.long, device=dev),
            ),
        )
        self._gen2_env_bucket[env_ids] = bucket
        return bucket

    @torch.no_grad()
    def _read_gen2_contact_xi(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Read 6-D normalized contact ``xi[0:6]`` when available on env replay recorder, else zeros."""
        m = int(env_ids.numel())
        dev = self.device
        rec_mgr = getattr(self._env, "recorder_manager", None)
        if rec_mgr is not None and hasattr(rec_mgr, "get_term"):
            try:
                replay = rec_mgr.get_term("replay")
                ctx = getattr(replay, "ctx", None)
                if ctx is not None and getattr(ctx, "dim", 0) >= 6 and hasattr(ctx, "read"):
                    from supermimic.data.step_outcome_buffer import normalize_contact_xi

                    xi_raw = ctx.read()[env_ids]
                    return normalize_contact_xi(xi_raw).to(device=dev, dtype=torch.float32)
            except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
                return torch.zeros((m, 6), dtype=torch.float32, device=dev)
        return torch.zeros((m, 6), dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _read_gen2_robot_kinematics(
        self,
        env_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Read pelvis pose/velocity and optional sole linear velocities for ``env_ids`` with mock fallbacks."""
        m = int(env_ids.numel())
        dev = self.device
        origins = self._env.scene.env_origins[env_ids]
        rdata = self.robot.data

        root_pos_w = getattr(rdata, "root_link_pos_w", None)
        if root_pos_w is not None:
            p_pel_loc = (root_pos_w[env_ids] - origins).to(device=dev, dtype=torch.float32)
        else:
            p_pel_loc = (rdata.body_link_pos_w[env_ids, self.robot_root_body_index, :] - origins).to(
                device=dev, dtype=torch.float32
            )

        root_quat_w = getattr(rdata, "root_link_quat_w", None)
        if root_quat_w is not None:
            q_pel_w = root_quat_w[env_ids].to(device=dev, dtype=torch.float32)
        else:
            q_pel_w = rdata.body_link_quat_w[env_ids, self.robot_root_body_index, :].to(
                device=dev, dtype=torch.float32
            )

        root_lin_w = getattr(rdata, "root_link_lin_vel_w", None)
        body_lin_w = getattr(rdata, "body_link_lin_vel_w", None)
        if root_lin_w is not None:
            v_pel_w = root_lin_w[env_ids].to(device=dev, dtype=torch.float32)
        elif body_lin_w is not None:
            v_pel_w = body_lin_w[env_ids, self.robot_root_body_index, :].to(device=dev, dtype=torch.float32)
        else:
            v_pel_w = torch.zeros((m, 3), dtype=torch.float32, device=dev)

        root_ang_b = getattr(rdata, "root_link_ang_vel_b", None)
        root_ang_w = getattr(rdata, "root_link_ang_vel_w", None)
        if root_ang_b is not None:
            ang_vel_b = root_ang_b[env_ids].to(device=dev, dtype=torch.float32)
        elif root_ang_w is not None:
            ang_vel_b = _quat_apply_inv(q_pel_w, root_ang_w[env_ids].to(device=dev, dtype=torch.float32))
        else:
            ang_vel_b = torch.zeros((m, 3), dtype=torch.float32, device=dev)

        v_l: torch.Tensor | None = None
        v_r: torch.Tensor | None = None
        if body_lin_w is not None:
            v_l = body_lin_w[env_ids, self.left_ankle_idx, :].to(device=dev, dtype=torch.float32)
            v_r = body_lin_w[env_ids, self.right_ankle_idx, :].to(device=dev, dtype=torch.float32)
            body_ang_w = getattr(rdata, "body_link_ang_vel_w", None)
            if body_ang_w is not None:
                quat_w = rdata.body_link_quat_w[env_ids]
                r_off = _get_sole_center_offset(dev, torch.float32).unsqueeze(0).expand(m, 3)
                rl = quat_apply(quat_normalize(quat_w[:, self.left_ankle_idx, :].to(torch.float32)), r_off)
                rr = quat_apply(quat_normalize(quat_w[:, self.right_ankle_idx, :].to(torch.float32)), r_off)
                v_l = v_l + torch.cross(body_ang_w[env_ids, self.left_ankle_idx, :].to(torch.float32), rl, dim=-1)
                v_r = v_r + torch.cross(body_ang_w[env_ids, self.right_ankle_idx, :].to(torch.float32), rr, dim=-1)
        return p_pel_loc, q_pel_w, v_pel_w, ang_vel_b, v_l, v_r

    @torch.no_grad()
    def _replan_learned_path_envs(
        self,
        env_ids: torch.Tensor,
        *,
        p_l: torch.Tensor,
        psi_l: torch.Tensor,
        p_r: torch.Tensor,
        psi_r: torch.Tensor,
        p_pel_loc: torch.Tensor | None = None,
        q_pel_w: torch.Tensor | None = None,
        v_pel_w: torch.Tensor | None = None,
        ang_vel_b: torch.Tensor | None = None,
        v_l: torch.Tensor | None = None,
        v_r: torch.Tensor | None = None,
        dt_f: float = 0.02,
    ) -> None:
        """Invoke frozen ``FootstepSamplerNet`` on learned-path ``env_ids`` and write 17-key ``self.plan``.

        Preserves:
          - ``phi > G1_RETARGET_PHI_MAX`` (``0.65``) exact bit-for-bit zero-drift lock on ``u_1``;
          - ``MODE_DS_STOP`` ``L3`` right-foot anchor (``exit_ds=True``) via ``init_footstep_plan_from_queue``;
          - B4 kinematic validity (bidirectional ``>= 0.15 m`` + ellipsoid ``<= 1.35``) & exact 17-key ``self.plan``.
        """
        m = int(env_ids.numel())
        if m == 0:
            return
        assert self._gen2_sampler is not None
        assert self._gen2_cfg is not None
        assert self._gen2_path_gen is not None
        assert self._gen2_path_table is not None
        assert self._gen2_ep_time is not None

        dev = self.device
        sampler = self._gen2_sampler
        cfg = self._gen2_cfg
        pg = self._gen2_path_gen
        pt = self._gen2_path_table

        # Ensure every learned-path env has a resident EpisodePathTable entry (guards against ring eviction).
        ep_ids = pt.env_episode_id[env_ids]
        valid_ep = pt.is_valid(ep_ids)
        if not bool(valid_ep.all().item()):
            inv_local = (~valid_ep).nonzero(as_tuple=False).squeeze(-1)
            inv_env_ids = env_ids[inv_local]
            mid_xy = 0.5 * (p_l[inv_local, :2] + p_r[inv_local, :2])
            mid_yaw = torch.atan2(
                torch.sin(psi_l[inv_local]) + torch.sin(psi_r[inv_local]),
                torch.cos(psi_l[inv_local]) + torch.cos(psi_r[inv_local]),
            )
            pg.sample_episodes(
                inv_env_ids,
                mid_xy,
                mid_yaw,
                difficulty=max(0.2, float(self.step_scale)),
                obstacle_prob=float(cfg.obstacle_prob),
            )
            self._gen2_ep_time[inv_env_ids] = 0.0
            ep_ids = pt.env_episode_id[env_ids]

        s_cur = pt.env_s_cursor[env_ids]
        t_el = self._gen2_ep_time[env_ids]
        sub_plan = {k: self.plan[k][env_ids] for k in _STANDARD_PLAN_KEYS}

        if p_pel_loc is None or q_pel_w is None or v_pel_w is None or ang_vel_b is None:
            r_pel, r_quat, r_vel, r_ang, r_vl, r_vr = self._read_gen2_robot_kinematics(env_ids)
            if p_pel_loc is None:
                p_pel_loc = r_pel
            if q_pel_w is None:
                q_pel_w = r_quat
            if v_pel_w is None:
                v_pel_w = r_vel
            if ang_vel_b is None:
                ang_vel_b = r_ang
            if v_l is None:
                v_l = r_vl
            if v_r is None:
                v_r = r_vr

        # Canonical reference F_stance: Right sole for L-swing; Left sole for R-swing and DS-stop.
        is_l_sw = sub_plan["mode"] == MODE_LEFT_SWING
        p_st = torch.where(is_l_sw.unsqueeze(-1), p_r, p_l)
        psi_st = torch.where(is_l_sw, psi_r, psi_l)

        n_wp = int(getattr(sampler, "num_waypoints", 10))
        n_obs = int(getattr(sampler, "num_obs_slots", 6))
        path_wp = pg.resample_local(ep_ids, s_cur, p_st[:, :2], psi_st, num_waypoints=n_wp)
        obs_tubes = pg.encode_obstacles_local(ep_ids, t_el, p_st[:, :2], psi_st, num_slots=n_obs)

        use_xi = bool(getattr(sampler, "use_contact_xi", False))
        xi_c = self._read_gen2_contact_xi(env_ids) if use_xi else None
        obs_state = build_sampler_obs_state_torch(
            mode=sub_plan["mode"],
            phi=sub_plan["phi"],
            t1_dur=sub_plan["t1_dur"],
            p0_w=sub_plan["p0_w"],
            p1_w=sub_plan["p1_w"],
            psi1_w=sub_plan["psi1_w"],
            p_l=p_l,
            psi_l=psi_l,
            p_r=p_r,
            psi_r=psi_r,
            p_pel_loc=p_pel_loc,
            q_pel_w=q_pel_w,
            v_pel_w=v_pel_w,
            ang_vel_b=ang_vel_b,
            v_l=v_l,
            v_r=v_r,
            xi_contact=xi_c,
            use_contact_xi=use_xi,
            stand_pelvis_z=self.stand_pelvis_z,
            use_target_dz=bool(getattr(self.cfg, "use_target_dz", True)),
        )

        det = bool(cfg.deterministic_sampler)
        decoded = sampler.predict(
            obs_state,
            path_wp,
            obs_tubes,
            sample=not det,
            quantize_duration=True,
            project_kinematics=True,
            enforce_u1_lock=True,
            phi=sub_plan["phi"],
            active_t1=sub_plan["t1_dur"],
            active_stop1=sub_plan["stop_flag_1"],
        )
        if det:
            mode_idx = torch.argmax(decoded.pi_logits, dim=-1)
        else:
            mode_idx = torch.multinomial(decoded.pi_probs.clamp(min=1.0e-8), num_samples=1).squeeze(-1)

        k_steps = int(decoded.steps_raw.shape[-2])
        gather_steps = mode_idx.view(m, 1, 1, 1).expand(m, 1, k_steps, 4)
        gather_stop = mode_idx.view(m, 1, 1).expand(m, 1, k_steps)
        steps_4 = torch.gather(decoded.steps_raw, dim=1, index=gather_steps).squeeze(1)
        stop_4 = torch.gather(decoded.stop_flags, dim=1, index=gather_stop).squeeze(1)

        q_plan = init_footstep_plan_from_queue(
            sub_plan,
            steps_4,
            stop_4,
            decoded.first_swing_is_left,
            p_l_w=p_l,
            psi_l_w=psi_l,
            p_r_w=p_r,
            psi_r_w=psi_r,
            dt=max(1.0e-4, float(dt_f)),
            relative=True,
            stand_pelvis_z=self.stand_pelvis_z,
        )

        # Write ONLY the 17 canonical plan keys (never leak queue_* tensors into self.plan / ReplayBuffer).
        for k in _STANDARD_PLAN_KEYS:
            self.plan[k][env_ids] = q_plan[k].to(device=dev, dtype=self.plan[k].dtype)

        if self._gen2_replan_count is not None:
            self._gen2_replan_count.add_(m)
        if self._gen2_u1_lock_count is not None:
            self._gen2_u1_lock_count.add_(decoded.u1_locked.to(torch.long).sum())
        if self._gen2_ds_exit_count is not None:
            exited = (sub_plan["mode"] == MODE_DS_STOP) & (q_plan["mode"] != MODE_DS_STOP)
            self._gen2_ds_exit_count.add_(exited.to(torch.long).sum())

    def set_curriculum(self, step_scale: float, retarget_prob: float) -> None:
        self.step_scale = float(max(0.0, min(1.0, step_scale)))
        self.retarget_prob = float(max(0.0, min(0.5, retarget_prob)))
        self.metrics["step_scale"][:] = self.step_scale

    @torch.no_grad()
    def replan_on_push(
        self,
        env_ids: torch.Tensor,
        *,
        root_lin_vel_w: torch.Tensor | None = None,
    ) -> None:
        """Synchronously trigger 3D-LIPM DCM replanning (and exit ``DS-stop`` if needed) on pushed ``env_ids``."""
        if self.forced_g_step is not None:
            return
        ids = env_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        m = ids.numel()
        if m == 0:
            return
        self._clear_step_caches()

        origins = self._env.scene.env_origins[ids]
        pos_w = self.robot.data.body_link_pos_w[ids]
        quat_w = self.robot.data.body_link_quat_w[ids]
        p_l, _, _, psi_l = sole_center_and_heading_from_ankle(
            pos_w[:, self.left_ankle_idx, :] - origins,
            quat_w[:, self.left_ankle_idx, :],
        )
        p_r, _, _, psi_r = sole_center_and_heading_from_ankle(
            pos_w[:, self.right_ankle_idx, :] - origins,
            quat_w[:, self.right_ankle_idx, :],
        )

        # Build minimal (m, 71) state carrying fresh post-push root XY and horizontal velocity.
        has_mj_q = (
            hasattr(self.robot, "indexing")
            and hasattr(self.robot.data, "data")
            and hasattr(self.robot.data.data, "qpos")
            and hasattr(self.robot.data.data, "qvel")
        )
        if has_mj_q:
            q_adr = self.robot.indexing.free_joint_q_adr
            root_pos_loc = self.robot.data.data.qpos[:][ids][:, q_adr[0:3]] - origins
            if root_lin_vel_w is None:
                v_adr = self.robot.indexing.free_joint_v_adr
                vel_w = self.robot.data.data.qvel[:][ids][:, v_adr[0:3]]
            else:
                vel_w = root_lin_vel_w.to(device=self.device, dtype=root_pos_loc.dtype)
        else:
            root_pos_loc = self.robot.data.root_link_pos_w[ids] - origins
            vel_w = (
                self.robot.data.root_link_lin_vel_w[ids]
                if root_lin_vel_w is None
                else root_lin_vel_w.to(device=self.device, dtype=root_pos_loc.dtype)
            )
        state_min = torch.zeros((m, 71), device=self.device, dtype=self.plan["p0_w"].dtype)
        state_min[:, 0:3] = root_pos_loc.to(dtype=state_min.dtype)
        state_min[:, 36:39] = vel_w[:, 0:3].to(dtype=state_min.dtype)

        sub = {k: v[ids] for k, v in self.plan.items()}
        upd = replan_footstep_plan_on_push(
            sub,
            torch.ones(m, dtype=torch.bool, device=self.device),
            state_min,
            p_l,
            psi_l,
            p_r,
            psi_r,
            stand_pelvis_z=self.stand_pelvis_z,
            step_scale=self.step_scale,
            dt=float(getattr(self._env, "step_dt", 0.02)),
        )
        for k, v in upd.items():
            if k in self.plan:
                self.plan[k][ids] = v
        if self._gen2_enabled and self._gen2_replan_timer is not None:
            self._gen2_replan_timer[ids] = 0.0

    def current_step_targets(self) -> FootstepStepTargets:
        return footstep_plan_to_targets(self.plan)

    def imagination_state(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.plan.items()}

    def imagination_state_view(self) -> dict[str, torch.Tensor]:
        """Read-only view of ``self.plan`` (no per-tensor clone); callers must copy before storing/mutating."""
        return self.plan

    @staticmethod
    def _tensor_version(t: torch.Tensor) -> int:
        return -1 if t.is_inference() else int(t._version)

    def _clear_step_caches(self) -> None:
        self._cached_live_soles = None
        self._cached_foot_err = None
        self._sole_cache_step = None
        self._sole_cache_refs = None
        self._sole_cache_vers = None

    def _store_sole_cache(self, soles: tuple[torch.Tensor, ...]) -> None:
        origins = self._env.scene.env_origins
        pos_w = self.robot.data.body_link_pos_w
        quat_w = self.robot.data.body_link_quat_w
        self._cached_live_soles = soles
        self._sole_cache_step = getattr(self._env, "_sim_step_counter", None)
        self._sole_cache_refs = (origins, pos_w, quat_w)
        self._sole_cache_vers = (
            self._tensor_version(origins),
            self._tensor_version(pos_w),
            self._tensor_version(quat_w),
        )

    def _pop_cached_live_soles(self) -> tuple[torch.Tensor, ...]:
        soles = getattr(self, "_cached_live_soles", None)
        cache_step = getattr(self, "_sole_cache_step", None)
        refs = getattr(self, "_sole_cache_refs", None)
        vers = getattr(self, "_sole_cache_vers", None)
        self._cached_live_soles = None
        self._sole_cache_step = None
        self._sole_cache_refs = None
        self._sole_cache_vers = None
        if soles is not None and refs is not None and vers is not None:
            cur_step = getattr(self._env, "_sim_step_counter", None)
            if cur_step == cache_step:
                origins = self._env.scene.env_origins
                pos_w = self.robot.data.body_link_pos_w
                quat_w = self.robot.data.body_link_quat_w
                if origins is refs[0] and pos_w is refs[1] and quat_w is refs[2]:
                    cur_vers = (
                        self._tensor_version(origins),
                        self._tensor_version(pos_w),
                        self._tensor_version(quat_w),
                    )
                    if cur_vers == vers and (cur_step is not None or (-1 not in cur_vers)):
                        return soles
        return self._live_sole_poses_local_w()

    def _live_sole_poses_local_w(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        origins = self._env.scene.env_origins
        pos_w = self.robot.data.body_link_pos_w
        quat_w = self.robot.data.body_link_quat_w
        p_l, cos_l, sin_l, psi_l = sole_center_and_heading_from_ankle(
            pos_w[:, self.left_ankle_idx, :] - origins,
            quat_w[:, self.left_ankle_idx, :],
        )
        p_r, cos_r, sin_r, psi_r = sole_center_and_heading_from_ankle(
            pos_w[:, self.right_ankle_idx, :] - origins,
            quat_w[:, self.right_ankle_idx, :],
        )
        return p_l, cos_l, sin_l, psi_l, p_r, cos_r, sin_r, psi_r

    @staticmethod
    def _compute_foot_error(
        mode: torch.Tensor,
        p1_w: torch.Tensor,
        psi1_w: torch.Tensor,
        p_l: torch.Tensor,
        cos_l: torch.Tensor,
        sin_l: torch.Tensor,
        p_r: torch.Tensor,
        cos_r: torch.Tensor,
        sin_r: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        is_l_sw = mode == MODE_LEFT_SWING
        p_act = torch.where(is_l_sw.unsqueeze(-1), p_l, p_r)
        cos_act = torch.where(is_l_sw, cos_l, cos_r)
        sin_act = torch.where(is_l_sw, sin_l, sin_r)
        c1, s1 = torch.cos(psi1_w), torch.sin(psi1_w)
        err_xy = torch.norm(p_act[:, :2] - p1_w[:, :2], dim=-1).to(dtype=torch.float32)
        err_yaw = torch.atan2(sin_act * c1 - cos_act * s1, cos_act * c1 + sin_act * s1).abs().to(dtype=torch.float32)
        return p_act, err_xy, err_yaw

    @property
    def goal(self) -> torch.Tensor:
        if self.forced_g_step is not None:
            self._clear_step_caches()
            fg = self.forced_g_step.to(device=self.device, dtype=torch.float32)
            if fg.dim() == 1:
                fg = fg.unsqueeze(0)
            if fg.shape[0] == 1 and self.num_envs > 1:
                fg = fg.expand(self.num_envs, FOOTSTEP_CMD_DIM)
            return fg
        p_l, cos_l, sin_l, _, p_r, cos_r, sin_r, _ = self._pop_cached_live_soles()
        st = self.current_step_targets()
        is_l_sw = st.mode == MODE_LEFT_SWING
        p_st = torch.where(is_l_sw.unsqueeze(-1), p_r, p_l)
        c_st = torch.where(is_l_sw, cos_r, cos_l)
        s_st = torch.where(is_l_sw, sin_r, sin_l)
        dz1_ov = (st.p1_w[..., 2] - st.p0_w[..., 2]) if getattr(self.cfg, "use_target_dz", True) else None
        return encode_g_step_torch(
            mode=st.mode,
            p_stance_w=p_st,
            psi_stance_w=torch.zeros_like(c_st),
            p1_w=st.p1_w,
            psi1_w=st.psi1_w,
            phi=st.phi,
            t_rem=st.t_rem,
            p2_w=st.p2_w,
            psi2_w=st.psi2_w,
            stop_flag_2=st.stop_flag_2,
            cos_stance=c_st,
            sin_stance=s_st,
            dz1_override=dz1_ov,
        )

    @property
    def command(self) -> torch.Tensor:
        return self.goal

    @property
    def frame(self) -> torch.Tensor:
        return self._frame

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self._env.scene.env_origins + self._root_z_offset

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self._id_quat

    @property
    def robot_root_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.robot_root_body_index]

    @property
    def robot_root_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.robot_root_body_index]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.robot_anchor_body_index]

    # ------------------------------------------------------------------ Reset & step lifecycle

    def _write_state_to_sim(
        self, env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel
    ) -> torch.Tensor:
        if self._locked:
            joint_pos, joint_vel = joint_pos[:, self._slots], joint_vel[:, self._slots]
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, limits[:, :, 0], limits[:, :, 1])
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        root_state = torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1)
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
        self.robot.reset(env_ids=env_ids)
        if self._locked:
            joint_pos_29 = torch.zeros((joint_pos.shape[0], 29), dtype=joint_pos.dtype, device=joint_pos.device)
            joint_pos_29[:, self._slots] = joint_pos
            return joint_pos_29
        return joint_pos

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, float]:
        """Reset command state/metrics for ``env_ids`` without ``CommandTerm.reset``'s 6 unused ``.item()`` GPU syncs.

        ``Trainer`` reads ``self.metrics`` directly on ``log_interval`` and never consumes ``CommandManager.reset``'s
        ``Metrics/...`` scalars, so returning ``{}`` avoids 6 CUDA D2H syncs on every auto-reset step.
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        assert isinstance(env_ids, torch.Tensor)
        self._clear_step_caches()
        for metric_value in self.metrics.values():
            metric_value[env_ids] = 0.0
        self.command_counter[env_ids] = 0
        self._resample(env_ids)
        return {}

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self._clear_step_caches()
        if env_ids.numel() == 0:
            return
        m = env_ids.numel()
        dev = self.device
        self.clip_end[env_ids] = False

        origins = self._env.scene.env_origins[env_ids]
        root_pos = self._stand_ref_71[0:3].unsqueeze(0).expand(m, 3).clone() + origins
        root_pos[:, 2] += float(self.cfg.reset_z_offset)
        rand_yaw = (
            sample_uniform(-math.pi, math.pi, (m,), device=dev)
            if self.cfg.random_heading_reset
            else torch.zeros(m, device=dev)
        )
        zeros = torch.zeros_like(rand_yaw)
        root_ori = quat_from_euler_xyz(zeros, zeros, rand_yaw)
        root_lin_vel = torch.zeros((m, 3), dtype=torch.float32, device=dev)
        root_ang_vel = torch.zeros((m, 3), dtype=torch.float32, device=dev)
        joint_pos = self._stand_ref_71[7:36].unsqueeze(0).expand(m, 29).clone()
        joint_vel = torch.zeros((m, 29), dtype=torch.float32, device=dev)

        if self._pose_ranges is not None:
            rs = sample_uniform(self._pose_ranges[:, 0], self._pose_ranges[:, 1], (m, 6), device=dev)
            root_pos = root_pos + rs[:, 0:3]
            root_ori = quat_mul(quat_from_euler_xyz(rs[:, 3], rs[:, 4], rs[:, 5]), root_ori)
        if self._vel_ranges is not None:
            rs = sample_uniform(self._vel_ranges[:, 0], self._vel_ranges[:, 1], (m, 6), device=dev)
            root_lin_vel = root_lin_vel + rs[:, 0:3]
            root_ang_vel = root_ang_vel + rs[:, 3:6]
        lo, hi = self.cfg.joint_position_range
        if hi > lo:
            joint_pos = joint_pos + sample_uniform(lo, hi, joint_pos.shape, device=dev)

        # Clip to soft joint limits and guard spawn foot distance >= MIN_LATERAL_CLEARANCE (0.15 m) & floor clearance
        # before writing to sim once (eliminates 5% reset foot overlap & flat penetration, Audit §4 P2).
        if self._locked:
            jp_chk = joint_pos[:, self._slots]
            limits = self.robot.data.soft_joint_pos_limits[env_ids]
            jp_chk = torch.clip(jp_chk, limits[:, :, 0], limits[:, :, 1])
            joint_pos_pre = torch.zeros((m, 29), dtype=joint_pos.dtype, device=dev)
            joint_pos_pre[:, self._slots] = jp_chk
        else:
            limits = self.robot.data.soft_joint_pos_limits[env_ids]
            joint_pos_pre = torch.clip(joint_pos, limits[:, :, 0], limits[:, :, 1])

        qpos_local = torch.cat(
            [
                (root_pos - origins).to(dtype=self._fk.dtype),
                root_ori.to(dtype=self._fk.dtype),
                joint_pos_pre.to(dtype=self._fk.dtype),
            ],
            dim=-1,
        )
        with torch.no_grad():
            fk_out = self._fk(qpos_local)
            pos_l = fk_out["pos"][:, self._fk_left_ankle_idx, :]
            quat_l = fk_out["quat"][:, self._fk_left_ankle_idx, :]
            pos_r = fk_out["pos"][:, self._fk_right_ankle_idx, :]
            quat_r = fk_out["quat"][:, self._fk_right_ankle_idx, :]
            p_l, _, _, psi_l = sole_center_and_heading_from_ankle(pos_l, quat_l)
            p_r, _, _, psi_r = sole_center_and_heading_from_ankle(pos_r, quat_r)
            foot_sep = torch.norm(p_l[:, :2] - p_r[:, :2], dim=-1)
            too_close = foot_sep < MIN_LATERAL_CLEARANCE
            if hi > lo:
                # Reset leg roll/yaw joints (1=L_hip_roll, 2=L_hip_yaw, 5=L_ankle_roll, 7/8/11=R) back to stand_ref
                # on rows where random joint noise squeezed feet closer than MIN_LATERAL_CLEARANCE (branchless!).
                ref_j = self._stand_ref_71[7:36].unsqueeze(0).expand(m, 29)
                for jid in (1, 2, 5, 7, 8, 11):
                    joint_pos[:, jid] = torch.where(too_close, ref_j[:, jid], joint_pos[:, jid])
                    joint_pos_pre[:, jid] = torch.where(too_close, ref_j[:, jid], joint_pos_pre[:, jid])
                qpos_local2 = torch.cat(
                    [
                        (root_pos - origins).to(dtype=self._fk.dtype),
                        root_ori.to(dtype=self._fk.dtype),
                        joint_pos_pre.to(dtype=self._fk.dtype),
                    ],
                    dim=-1,
                )
                fk_out2 = self._fk(qpos_local2)
                pos_l2 = fk_out2["pos"][:, self._fk_left_ankle_idx, :]
                quat_l2 = fk_out2["quat"][:, self._fk_left_ankle_idx, :]
                pos_r2 = fk_out2["pos"][:, self._fk_right_ankle_idx, :]
                quat_r2 = fk_out2["quat"][:, self._fk_right_ankle_idx, :]
                p_l2, _, _, psi_l2 = sole_center_and_heading_from_ankle(pos_l2, quat_l2)
                p_r2, _, _, psi_r2 = sole_center_and_heading_from_ankle(pos_r2, quat_r2)
                tc3 = too_close.unsqueeze(-1)
                pos_l = torch.where(tc3, pos_l2, pos_l)
                quat_l = torch.where(tc3, quat_l2, quat_l)
                pos_r = torch.where(tc3, pos_r2, pos_r)
                quat_r = torch.where(tc3, quat_r2, quat_r)
                p_l = torch.where(tc3, p_l2, p_l)
                psi_l = torch.where(too_close, psi_l2, psi_l)
                p_r = torch.where(tc3, p_r2, p_r)
                psi_r = torch.where(too_close, psi_r2, psi_r)

            # Check all 3 sole keypoints [heel, center, toe] on both feet and lift root_pos.z to preserve
            # at least max(reset_z_offset, max_roughness_m + 0.002) (prevents pitched heel/toe penetration
            # and guarantees command_manager.reset() never wipes out rough-terrain Z clearance).
            z_pts_l = _sole_3pt_z_from_ankle(pos_l, quat_l)
            z_pts_r = _sole_3pt_z_from_ankle(pos_r, quat_r)
            min_sole_z = torch.minimum(z_pts_l.amin(dim=-1), z_pts_r.amin(dim=-1))
            target_z_clear = float(self.cfg.reset_z_offset)
            terrain = getattr(self._env.scene, "terrain", None)
            if terrain is not None and getattr(getattr(terrain, "cfg", None), "terrain_type", "plane") == "generator":
                trib = getattr(self._env, "_sm_tribology", None)
                max_r = float(getattr(trib, "max_roughness_m", 0.0) or 0.0) if trib is not None else 0.0
                if max_r > 0.0:
                    target_z_clear = max(target_z_clear, max_r + 0.002)
            z_lift = (target_z_clear - min_sole_z).clamp(min=0.0, max=0.15).to(dtype=root_pos.dtype)
            root_pos[:, 2] = root_pos[:, 2] + z_lift

        self._write_state_to_sim(
            env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel
        )
        p_l = p_l.to(dtype=torch.float32)
        p_r = p_r.to(dtype=torch.float32)
        psi_l = psi_l.to(dtype=torch.float32)
        psi_r = psi_r.to(dtype=torch.float32)
        p_l[:, 2] = 0.0
        p_r[:, 2] = 0.0

        # Publish exact post-reset sole XY for SpatialFootTribology.reset() (runs before sim.forward()).
        if hasattr(self, "_reset_foot_xy_l"):
            self._reset_foot_xy_l[env_ids] = p_l[:, :2]
            self._reset_foot_xy_r[env_ids] = p_r[:, :2]
            cur_step = getattr(self._env, "_sim_step_counter", None)
            self._reset_foot_step[env_ids] = -1 if cur_step is None else int(cur_step)

        if not self._gen2_enabled:
            is_ds = torch.rand(m, device=dev) < float(self.cfg.ds_spawn_prob)
            is_l_sw = (~is_ds) & (torch.rand(m, device=dev) < 0.5)
            mode = torch.where(is_ds, MODE_DS_STOP, torch.where(is_l_sw, MODE_LEFT_SWING, MODE_RIGHT_SWING)).to(torch.long)
            p0_w = torch.where(is_l_sw.unsqueeze(-1), p_r, p_l)
            psi0_w = torch.where(is_l_sw, psi_r, psi_l)
            p_sw0 = torch.where(is_l_sw.unsqueeze(-1), p_l, p_r)
            psi_sw0 = torch.where(is_l_sw, psi_l, psi_r)

            bout_type, bout_rem, bout_cmd = sample_gait_bout(m, dev, dtype=torch.float32)
            stop2 = (~is_ds) & (torch.rand(m, device=dev) < 0.12)
            dx1, dy1, dz1, dpsi1, t1_dur = sample_next_step(
                p_sw0,
                psi_sw0,
                p0_w,
                psi0_w,
                is_l_sw,
                step_scale=self.step_scale,
                bout_type=bout_type,
                bout_cmd=bout_cmd,
                stand_pelvis_z=self.stand_pelvis_z,
                enforce_vel_continuity=False,
            )
            p1_step, psi1_step = apply_world_rel_step(p0_w, psi0_w, dx1, dy1, dz1, dpsi1)
            p1_w = torch.where(is_ds.unsqueeze(-1), p_r, p1_step)
            psi1_w = torch.where(is_ds, psi_r, psi1_step)

            bt2, br2, bc2 = _advance_bout_state(bout_type, bout_rem, bout_cmd, ~is_ds)
            dx2, dy2, dz2, dpsi2, t2_dur = sample_next_step(
                p0_w,
                psi0_w,
                p1_w,
                psi1_w,
                ~is_l_sw,
                t1_dur=t1_dur,
                step_scale=self.step_scale,
                is_closing_stop=stop2,
                bout_type=bt2,
                bout_cmd=bc2,
                stand_pelvis_z=self.stand_pelvis_z,
            )
            p2_step, psi2_step = apply_world_rel_step(p1_w, psi1_w, dx2, dy2, dz2, dpsi2)
            wx_ds, wy_ds = _rot2d_fwd(psi1_w, torch.zeros_like(psi1_w), torch.full_like(psi1_w, NOMINAL_STANCE_WIDTH))
            p2_ds = torch.stack([p1_w[:, 0] + wx_ds, p1_w[:, 1] + wy_ds, p1_w[:, 2]], dim=-1)
            p2_w = torch.where(is_ds.unsqueeze(-1), p2_ds, p2_step)
            psi2_w = torch.where(is_ds, psi1_w, psi2_step)

            self.plan["mode"][env_ids] = mode
            self.plan["p0_w"][env_ids] = p0_w
            self.plan["psi0_w"][env_ids] = psi0_w
            self.plan["p1_w"][env_ids] = p1_w
            self.plan["psi1_w"][env_ids] = psi1_w
            self.plan["p2_w"][env_ids] = p2_w
            self.plan["psi2_w"][env_ids] = psi2_w
            self.plan["phi"][env_ids] = torch.where(is_ds, torch.ones(m, device=dev), torch.zeros(m, device=dev))
            self.plan["t1_dur"][env_ids] = t1_dur
            self.plan["t2_dur"][env_ids] = t2_dur
            self.plan["stop_flag_1"][env_ids] = is_ds.to(torch.float32)
            self.plan["stop_flag_2"][env_ids] = (is_ds | stop2).to(torch.float32)
            self.plan["ds_hold_rem"][env_ids] = torch.where(is_ds, 0.35 + 0.65 * torch.rand(m, device=dev), torch.zeros(m, device=dev))
            self.plan["retarget_done"][env_ids] = False
            self.plan["bout_type"][env_ids] = bt2
            self.plan["bout_rem"][env_ids] = br2
            self.plan["bout_cmd"][env_ids] = bc2

            self.metrics["error_td_xy"][env_ids] = 0.0
            self.metrics["error_td_yaw"][env_ids] = 0.0
            self.metrics["error_td_valid"][env_ids] = 0.0
            self.metrics["step_scale"][env_ids] = self.step_scale
            return

        # Gen 2+ 70/20/10 mixed-command reset path
        from supermimic.envs.path_generator import INVALID_EPISODE_ID

        assert self._gen2_cfg is not None
        assert self._gen2_path_gen is not None
        assert self._gen2_path_table is not None
        assert self._gen2_replan_timer is not None
        assert self._gen2_ep_time is not None

        cfg_g2 = self._gen2_cfg
        bucket = self._assign_gen2_buckets(env_ids)
        self._gen2_replan_timer[env_ids] = 0.0
        self._gen2_ep_time[env_ids] = 0.0

        is_b0 = bucket == GEN2_BUCKET_LEARNED_PATH
        is_b1 = bucket == GEN2_BUCKET_BOUNDARY_EXPLORE
        is_b2 = bucket == GEN2_BUCKET_RETARGET_STOP

        is_ds = torch.rand(m, device=dev) < float(self.cfg.ds_spawn_prob)
        is_l_sw = (~is_ds) & (torch.rand(m, device=dev) < 0.5)
        mode = torch.where(is_ds, MODE_DS_STOP, torch.where(is_l_sw, MODE_LEFT_SWING, MODE_RIGHT_SWING)).to(torch.long)
        p0_w = torch.where(is_l_sw.unsqueeze(-1), p_r, p_l)
        psi0_w = torch.where(is_l_sw, psi_r, psi_l)
        p_sw0 = torch.where(is_l_sw.unsqueeze(-1), p_l, p_r)
        psi_sw0 = torch.where(is_l_sw, psi_l, psi_r)

        bout_type, bout_rem, bout_cmd = sample_gait_bout(m, dev, dtype=torch.float32)
        stop2_prob = torch.where(
            is_b2,
            torch.full((m,), float(cfg_g2.retarget_bucket_stop_prob), device=dev, dtype=torch.float32),
            torch.full((m,), 0.12, device=dev, dtype=torch.float32),
        )
        stop2 = (~is_ds) & (torch.rand(m, device=dev) < stop2_prob)
        dx1, dy1, dz1, dpsi1, t1_dur = sample_next_step(
            p_sw0,
            psi_sw0,
            p0_w,
            psi0_w,
            is_l_sw,
            step_scale=self.step_scale,
            bout_type=bout_type,
            bout_cmd=bout_cmd,
            stand_pelvis_z=self.stand_pelvis_z,
            enforce_vel_continuity=False,
        )

        # Bucket 1 (20%): bias boundary_extreme_prob of u_1 draws toward valid kinematic edges.
        b_ext_prob = float(cfg_g2.boundary_extreme_prob)
        if b_ext_prob > 0.0:
            do_ext1 = is_b1 & (~is_ds) & (torch.rand(m, device=dev) < b_ext_prob)
            if bool(do_ext1.any().item()):
                dx1_e, dy1_e, dz1_e, dpsi1_e, t1_e = sample_boundary_extreme_footstep(
                    is_l_sw, step_scale=self.step_scale
                )
                dx1_e, dy1_e, dz1_e, dpsi1_e, t1_e = enforce_step_feasibility(
                    p_sw0,
                    psi_sw0,
                    p0_w,
                    psi0_w,
                    dx1_e,
                    dy1_e,
                    dz1_e,
                    dpsi1_e,
                    t1_e,
                    is_l_sw,
                    step_scale=self.step_scale,
                    stand_pelvis_z=self.stand_pelvis_z,
                    enforce_vel_continuity=False,
                )
                dx1 = torch.where(do_ext1, dx1_e, dx1)
                dy1 = torch.where(do_ext1, dy1_e, dy1)
                dz1 = torch.where(do_ext1, dz1_e, dz1)
                dpsi1 = torch.where(do_ext1, dpsi1_e, dpsi1)
                t1_dur = torch.where(do_ext1, t1_e, t1_dur)
                if self._gen2_boundary_extreme_steps is not None:
                    self._gen2_boundary_extreme_steps.add_(do_ext1.to(torch.long).sum())

        p1_step, psi1_step = apply_world_rel_step(p0_w, psi0_w, dx1, dy1, dz1, dpsi1)
        p1_w = torch.where(is_ds.unsqueeze(-1), p_r, p1_step)
        psi1_w = torch.where(is_ds, psi_r, psi1_step)

        bt2, br2, bc2 = _advance_bout_state(bout_type, bout_rem, bout_cmd, ~is_ds)
        dx2, dy2, dz2, dpsi2, t2_dur = sample_next_step(
            p0_w,
            psi0_w,
            p1_w,
            psi1_w,
            ~is_l_sw,
            t1_dur=t1_dur,
            step_scale=self.step_scale,
            is_closing_stop=stop2,
            bout_type=bt2,
            bout_cmd=bc2,
            stand_pelvis_z=self.stand_pelvis_z,
        )
        if b_ext_prob > 0.0:
            do_ext2 = is_b1 & (~is_ds) & (~stop2) & (torch.rand(m, device=dev) < b_ext_prob)
            if bool(do_ext2.any().item()):
                dx2_e, dy2_e, dz2_e, dpsi2_e, t2_e = sample_boundary_extreme_footstep(
                    ~is_l_sw, step_scale=self.step_scale
                )
                dx2_e, dy2_e, dz2_e, dpsi2_e, t2_e = enforce_step_feasibility(
                    p0_w,
                    psi0_w,
                    p1_w,
                    psi1_w,
                    dx2_e,
                    dy2_e,
                    dz2_e,
                    dpsi2_e,
                    t2_e,
                    ~is_l_sw,
                    step_scale=self.step_scale,
                    stand_pelvis_z=self.stand_pelvis_z,
                    enforce_vel_continuity=False,
                )
                dx2 = torch.where(do_ext2, dx2_e, dx2)
                dy2 = torch.where(do_ext2, dy2_e, dy2)
                dz2 = torch.where(do_ext2, dz2_e, dz2)
                dpsi2 = torch.where(do_ext2, dpsi2_e, dpsi2)
                t2_dur = torch.where(do_ext2, t2_e, t2_dur)
                if self._gen2_boundary_extreme_steps is not None:
                    self._gen2_boundary_extreme_steps.add_(do_ext2.to(torch.long).sum())

        p2_step, psi2_step = apply_world_rel_step(p1_w, psi1_w, dx2, dy2, dz2, dpsi2)
        wx_ds, wy_ds = _rot2d_fwd(psi1_w, torch.zeros_like(psi1_w), torch.full_like(psi1_w, NOMINAL_STANCE_WIDTH))
        p2_ds = torch.stack([p1_w[:, 0] + wx_ds, p1_w[:, 1] + wy_ds, p1_w[:, 2]], dim=-1)
        p2_w = torch.where(is_ds.unsqueeze(-1), p2_ds, p2_step)
        psi2_w = torch.where(is_ds, psi1_w, psi2_step)

        self.plan["mode"][env_ids] = mode
        self.plan["p0_w"][env_ids] = p0_w
        self.plan["psi0_w"][env_ids] = psi0_w
        self.plan["p1_w"][env_ids] = p1_w
        self.plan["psi1_w"][env_ids] = psi1_w
        self.plan["p2_w"][env_ids] = p2_w
        self.plan["psi2_w"][env_ids] = psi2_w
        self.plan["phi"][env_ids] = torch.where(is_ds, torch.ones(m, device=dev), torch.zeros(m, device=dev))
        self.plan["t1_dur"][env_ids] = t1_dur
        self.plan["t2_dur"][env_ids] = t2_dur
        self.plan["stop_flag_1"][env_ids] = is_ds.to(torch.float32)
        self.plan["stop_flag_2"][env_ids] = (is_ds | stop2).to(torch.float32)
        self.plan["ds_hold_rem"][env_ids] = torch.where(is_ds, 0.35 + 0.65 * torch.rand(m, device=dev), torch.zeros(m, device=dev))
        self.plan["retarget_done"][env_ids] = False
        self.plan["bout_type"][env_ids] = bt2
        self.plan["bout_rem"][env_ids] = br2
        self.plan["bout_cmd"][env_ids] = bc2

        # Invalidate path indices for non-learned buckets (Buckets 1 & 2).
        if not bool(is_b0.all().item()):
            non_l = env_ids[~is_b0]
            self._gen2_path_table.env_episode_id[non_l] = INVALID_EPISODE_ID
            self._gen2_path_table.env_s_cursor[non_l] = 0.0

        # Bucket 0 (70%): allocate SE(2) paths + obstacles and run frozen FootstepSamplerNet on post-reset FK poses.
        if bool(is_b0.any().item()):
            b0_local = is_b0.nonzero(as_tuple=False).squeeze(-1)
            b0_ids = env_ids[b0_local]
            p_l_b0 = p_l[b0_local]
            p_r_b0 = p_r[b0_local]
            psi_l_b0 = psi_l[b0_local]
            psi_r_b0 = psi_r[b0_local]
            start_xy = 0.5 * (p_l_b0[:, :2] + p_r_b0[:, :2])
            _, _, start_psi = _heading_cos_sin_from_quat(root_ori[b0_local])
            self._gen2_path_gen.sample_episodes(
                b0_ids,
                start_xy,
                start_psi,
                difficulty=max(0.2, float(self.step_scale)),
                obstacle_prob=float(cfg_g2.obstacle_prob),
            )
            p_pel_b0 = (root_pos[b0_local] - origins[b0_local]).to(dtype=torch.float32)
            q_pel_b0 = root_ori[b0_local].to(dtype=torch.float32)
            v_pel_b0 = root_lin_vel[b0_local].to(dtype=torch.float32)
            ang_b_b0 = _quat_apply_inv(q_pel_b0, root_ang_vel[b0_local].to(dtype=torch.float32))
            self._replan_learned_path_envs(
                b0_ids,
                p_l=p_l_b0,
                psi_l=psi_l_b0,
                p_r=p_r_b0,
                psi_r=psi_r_b0,
                p_pel_loc=p_pel_b0,
                q_pel_w=q_pel_b0,
                v_pel_w=v_pel_b0,
                ang_vel_b=ang_b_b0,
                v_l=None,
                v_r=None,
                dt_f=float(getattr(self._env, "step_dt", 0.02)),
            )

        self.metrics["error_td_xy"][env_ids] = 0.0
        self.metrics["error_td_yaw"][env_ids] = 0.0
        self.metrics["error_td_valid"][env_ids] = 0.0
        self.metrics["step_scale"][env_ids] = self.step_scale

    def compute(self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        """Forward ``dt`` transiently to ``_update_command`` so ``dt == 0`` calls refresh metrics without advancing plan."""
        contact_tracker = getattr(self._env, "_sm_foot_contact_tracker", None)
        if contact_tracker is not None:
            contact_tracker.update(env_ids)
        self._clear_step_caches()
        prev_dt = getattr(self, "_compute_dt", None)
        self._compute_dt = dt
        try:
            super().compute(dt, env_ids=env_ids)
        finally:
            self._compute_dt = prev_dt
            self._cached_foot_err = None

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        compute_dt = getattr(self, "_compute_dt", None)
        in_compute = compute_dt is not None
        cached_err = getattr(self, "_cached_foot_err", None) if in_compute else None
        self._cached_foot_err = None
        if self.forced_g_step is not None:
            if not in_compute:
                self._clear_step_caches()
            return
        if env_ids is not None and env_ids.numel() == 0:
            if not in_compute:
                self._clear_step_caches()
            return
        raw_dt = self._env.step_dt if compute_dt is None else compute_dt
        if isinstance(raw_dt, torch.Tensor):
            dt_step: float | torch.Tensor
            dt_step, dt_pos = _normalize_dt_tensor(raw_dt, self.num_envs, self.device, self.plan["phi"].dtype)
        else:
            dt_f = float(raw_dt)
            if not (dt_f > 0.0):
                if not in_compute:
                    self._clear_step_caches()
                return
            dt_step = dt_f
            dt_pos = None

        cached_soles = getattr(self, "_cached_live_soles", None) if in_compute else None
        if cached_soles is not None:
            soles = cached_soles
        else:
            soles = self._live_sole_poses_local_w()
            if in_compute:
                self._store_sole_cache(soles)
            else:
                self._clear_step_caches()
        p_l, cos_l, sin_l, psi_l, p_r, cos_r, sin_r, psi_r = soles
        if self._gen2_enabled:
            self._update_command_gen2(env_ids, dt_step, dt_pos, soles, cached_err)
            return
        if env_ids is None:
            reset_buf = getattr(self._env, "reset_buf", None)
            active = None if reset_buf is None else (~reset_buf.to(dtype=torch.bool))
            if dt_pos is not None:
                active = dt_pos if active is None else (active & dt_pos)
            is_step = self.plan["mode"] != MODE_DS_STOP
            phi_next = self.plan["phi"] + dt_step / self.plan["t1_dur"].clamp(min=STEP_T_MIN)
            td_mask = is_step & (phi_next >= 1.0 - 1.0e-6)
            if active is not None:
                td_mask = td_mask & active
            if cached_err is not None:
                p_sw, td_xy, td_yaw = cached_err
            else:
                p_sw, td_xy, td_yaw = self._compute_foot_error(
                    self.plan["mode"], self.plan["p1_w"], self.plan["psi1_w"], p_l, cos_l, sin_l, p_r, cos_r, sin_r
                )
            self.metrics["error_td_xy"].copy_(torch.where(td_mask, td_xy, self.metrics["error_td_xy"]))
            self.metrics["error_td_yaw"].copy_(torch.where(td_mask, td_yaw, self.metrics["error_td_yaw"]))
            self.metrics["error_td_valid"].copy_(
                torch.where(td_mask, torch.ones_like(self.metrics["error_td_valid"]), self.metrics["error_td_valid"])
            )

            nxt = _advance_plan_one_tick(
                self.plan,
                dt_step,
                step_scale=self.step_scale,
                retarget_prob=self.retarget_prob,
                p_swing_curr_w=p_sw,
                p_l_curr_w=p_l,
                psi_l_curr_w=psi_l,
                p_r_curr_w=p_r,
                psi_r_curr_w=psi_r,
                _mask_inactive=False,
                _dt_pos=dt_pos,
            )
            if active is None:
                self.plan = nxt
            else:
                for k, v in nxt.items():
                    m = active.unsqueeze(-1) if v.dim() == 2 else active
                    prev = self.plan.get(k, torch.zeros_like(v))
                    self.plan[k] = torch.where(m, v, prev)
            return

        ids = env_ids
        sub = {k: v[ids] for k, v in self.plan.items()}
        dt_step_s = dt_step[ids] if isinstance(dt_step, torch.Tensor) else dt_step
        dt_pos_s = None if dt_pos is None else dt_pos[ids]
        p_l_s, cos_l_s, sin_l_s, psi_l_s = p_l[ids], cos_l[ids], sin_l[ids], psi_l[ids]
        p_r_s, cos_r_s, sin_r_s, psi_r_s = p_r[ids], cos_r[ids], sin_r[ids], psi_r[ids]
        is_step = sub["mode"] != MODE_DS_STOP
        phi_next = sub["phi"] + dt_step_s / sub["t1_dur"].clamp(min=STEP_T_MIN)
        td_mask = is_step & (phi_next >= 1.0 - 1.0e-6)
        if dt_pos_s is not None:
            td_mask = td_mask & dt_pos_s
        if cached_err is not None:
            p_sw, td_xy, td_yaw = cached_err[0][ids], cached_err[1][ids], cached_err[2][ids]
        else:
            p_sw, td_xy, td_yaw = self._compute_foot_error(
                sub["mode"], sub["p1_w"], sub["psi1_w"], p_l_s, cos_l_s, sin_l_s, p_r_s, cos_r_s, sin_r_s
            )
        self.metrics["error_td_xy"][ids] = torch.where(td_mask, td_xy, self.metrics["error_td_xy"][ids])
        self.metrics["error_td_yaw"][ids] = torch.where(td_mask, td_yaw, self.metrics["error_td_yaw"][ids])
        self.metrics["error_td_valid"][ids] = torch.where(
            td_mask, torch.ones_like(td_xy), self.metrics["error_td_valid"][ids]
        )

        nxt = _advance_plan_one_tick(
            sub,
            dt_step_s,
            step_scale=self.step_scale,
            retarget_prob=self.retarget_prob,
            p_swing_curr_w=p_sw,
            p_l_curr_w=p_l_s,
            psi_l_curr_w=psi_l_s,
            p_r_curr_w=p_r_s,
            psi_r_curr_w=psi_r_s,
            _mask_inactive=False,
            _dt_pos=dt_pos_s,
        )
        for k, v in nxt.items():
            if k not in self.plan:
                self.plan[k] = torch.zeros((self.num_envs, *v.shape[1:]), dtype=v.dtype, device=v.device)
            if dt_pos_s is None:
                self.plan[k][ids] = v
            else:
                m = dt_pos_s.unsqueeze(-1) if v.dim() == 2 else dt_pos_s
                self.plan[k][ids] = torch.where(m, v, self.plan[k][ids])

    @torch.no_grad()
    def _update_command_gen2(
        self,
        env_ids: torch.Tensor | None,
        dt_step: float | torch.Tensor,
        dt_pos: torch.Tensor | None,
        soles: tuple[torch.Tensor, ...],
        cached_err: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> None:
        """Gen 2+ 70/20/10 per-env mixed-command tick update (zero overhead when default OFF)."""
        assert self._gen2_cfg is not None
        assert self._gen2_env_bucket is not None
        assert self._gen2_replan_timer is not None
        assert self._gen2_ep_time is not None
        assert self._gen2_path_gen is not None
        assert self._gen2_path_table is not None

        dev = self.device
        cfg = self._gen2_cfg
        p_l, cos_l, sin_l, psi_l, p_r, cos_r, sin_r, psi_r = soles

        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long, device=dev)
            sub = self.plan
            dt_step_s = dt_step
            dt_pos_s = dt_pos
            reset_buf = getattr(self._env, "reset_buf", None)
            active: torch.Tensor | None = None if reset_buf is None else (~reset_buf.to(dtype=torch.bool))
            if dt_pos_s is not None:
                active = dt_pos_s if active is None else (active & dt_pos_s)
            p_l_s, cos_l_s, sin_l_s, psi_l_s = p_l, cos_l, sin_l, psi_l
            p_r_s, cos_r_s, sin_r_s, psi_r_s = p_r, cos_r, sin_r, psi_r
        else:
            ids = env_ids
            sub = {k: v[ids] for k, v in self.plan.items()}
            dt_step_s = dt_step[ids] if isinstance(dt_step, torch.Tensor) else dt_step
            dt_pos_s = None if dt_pos is None else dt_pos[ids]
            active = dt_pos_s
            p_l_s, cos_l_s, sin_l_s, psi_l_s = p_l[ids], cos_l[ids], sin_l[ids], psi_l[ids]
            p_r_s, cos_r_s, sin_r_s, psi_r_s = p_r[ids], cos_r[ids], sin_r[ids], psi_r[ids]

        m = int(ids.numel())
        active_b = torch.ones((m,), dtype=torch.bool, device=dev) if active is None else active

        prev_mode = sub["mode"]
        prev_sf1 = sub["stop_flag_1"]
        prev_ret = sub["retarget_done"]
        prev_is_ds = prev_mode == MODE_DS_STOP
        is_step = ~prev_is_ds
        phi_next = sub["phi"] + dt_step_s / sub["t1_dur"].clamp(min=STEP_T_MIN)
        td_mask = is_step & (phi_next >= 1.0 - 1.0e-6) & active_b

        if cached_err is not None:
            p_sw, td_xy, td_yaw = (
                (cached_err[0], cached_err[1], cached_err[2])
                if env_ids is None
                else (cached_err[0][ids], cached_err[1][ids], cached_err[2][ids])
            )
        else:
            p_sw, td_xy, td_yaw = self._compute_foot_error(
                prev_mode, sub["p1_w"], sub["psi1_w"], p_l_s, cos_l_s, sin_l_s, p_r_s, cos_r_s, sin_r_s
            )
        if env_ids is None:
            self.metrics["error_td_xy"].copy_(torch.where(td_mask, td_xy, self.metrics["error_td_xy"]))
            self.metrics["error_td_yaw"].copy_(torch.where(td_mask, td_yaw, self.metrics["error_td_yaw"]))
            self.metrics["error_td_valid"].copy_(
                torch.where(td_mask, torch.ones_like(self.metrics["error_td_valid"]), self.metrics["error_td_valid"])
            )
        else:
            self.metrics["error_td_xy"][ids] = torch.where(td_mask, td_xy, self.metrics["error_td_xy"][ids])
            self.metrics["error_td_yaw"][ids] = torch.where(td_mask, td_yaw, self.metrics["error_td_yaw"][ids])
            self.metrics["error_td_valid"][ids] = torch.where(
                td_mask, torch.ones_like(td_xy), self.metrics["error_td_valid"][ids]
            )

        bucket_s = self._gen2_env_bucket[ids]
        is_b0 = bucket_s == GEN2_BUCKET_LEARNED_PATH
        is_b1 = bucket_s == GEN2_BUCKET_BOUNDARY_EXPLORE
        is_b2 = bucket_s == GEN2_BUCKET_RETARGET_STOP

        # Per-env retarget and stop probabilities by bucket:
        #   Bucket 0: 0.0 procedural retarget / 0.0 procedural stop (driven by frozen FootstepSamplerNet)
        #   Bucket 1: standard v3 curriculum retarget_prob & 0.18 stop_trans_prob + boundary_extreme_prob edges
        #   Bucket 2: elevated mid-swing retarget [0.20, 0.65] & elevated closing/emergency stop transitions
        b2_rp = max(float(self.retarget_prob), float(cfg.retarget_bucket_retarget_prob))
        retarget_vec = torch.where(
            is_b0,
            torch.zeros((m,), dtype=torch.float32, device=dev),
            torch.where(
                is_b2,
                torch.full((m,), b2_rp, dtype=torch.float32, device=dev),
                torch.full((m,), float(self.retarget_prob), dtype=torch.float32, device=dev),
            ),
        )
        stop_vec = torch.where(
            is_b0,
            torch.zeros((m,), dtype=torch.float32, device=dev),
            torch.where(
                is_b2,
                torch.full((m,), float(cfg.retarget_bucket_stop_prob), dtype=torch.float32, device=dev),
                torch.full((m,), 0.18, dtype=torch.float32, device=dev),
            ),
        )

        # Protect Bucket 0 DS-stop envs from random procedural exit_ds; FootstepSamplerNet governs DS exit.
        plan_in = dict(sub)
        dt_guard_val = float(dt_step_s.max().item()) if isinstance(dt_step_s, torch.Tensor) else float(dt_step_s)
        b0_in_ds = is_b0 & prev_is_ds
        if bool(b0_in_ds.any().item()):
            plan_in["ds_hold_rem"] = torch.where(
                b0_in_ds,
                sub["ds_hold_rem"].clamp(min=dt_guard_val + 1.0),
                sub["ds_hold_rem"],
            )

        nxt = _advance_plan_one_tick(
            plan_in,
            dt_step_s,
            step_scale=self.step_scale,
            retarget_prob=retarget_vec,
            stop_trans_prob=stop_vec,
            p_swing_curr_w=p_sw,
            p_l_curr_w=p_l_s,
            psi_l_curr_w=psi_l_s,
            p_r_curr_w=p_r_s,
            psi_r_curr_w=psi_r_s,
            _mask_inactive=False,
            _dt_pos=dt_pos_s,
        )
        if bool(b0_in_ds.any().item()):
            nxt["ds_hold_rem"] = torch.where(
                b0_in_ds,
                (sub["ds_hold_rem"] - dt_step_s).clamp(min=0.0),
                nxt["ds_hold_rem"],
            )

        just_enter_ds = (~prev_is_ds) & td_mask & (prev_sf1 > 0.5)
        just_cont_step = (~prev_is_ds) & td_mask & (prev_sf1 <= 0.5)
        just_exit_ds = prev_is_ds & active_b & (nxt["mode"] != MODE_DS_STOP)

        # Bucket 1 (20%): bias boundary_extreme_prob of newly sampled steps toward valid kinematic edges.
        b_ext_prob = float(cfg.boundary_extreme_prob)
        if b_ext_prob > 0.0:
            b1_cont = is_b1 & just_cont_step & (nxt["stop_flag_1"] <= 0.5) & (nxt["stop_flag_2"] <= 0.5)
            do_ext_c = b1_cont & (torch.rand(m, device=dev) < b_ext_prob)
            if bool(do_ext_c.any().item()):
                next_sw_l = ~(nxt["mode"] == MODE_LEFT_SWING)
                dx_e, dy_e, dz_e, dpsi_e, t_e = sample_boundary_extreme_footstep(
                    next_sw_l, step_scale=self.step_scale
                )
                dx_e, dy_e, dz_e, dpsi_e, t_e = enforce_step_feasibility(
                    nxt["p0_w"],
                    nxt["psi0_w"],
                    nxt["p1_w"],
                    nxt["psi1_w"],
                    dx_e,
                    dy_e,
                    dz_e,
                    dpsi_e,
                    t_e,
                    next_sw_l,
                    step_scale=self.step_scale,
                    stand_pelvis_z=self.stand_pelvis_z,
                    enforce_vel_continuity=False,
                )
                p2_e, psi2_e = apply_world_rel_step(nxt["p1_w"], nxt["psi1_w"], dx_e, dy_e, dz_e, dpsi_e)
                nxt["p2_w"] = torch.where(do_ext_c.unsqueeze(-1), p2_e, nxt["p2_w"])
                nxt["psi2_w"] = torch.where(do_ext_c, psi2_e, nxt["psi2_w"])
                nxt["t2_dur"] = torch.where(do_ext_c, t_e.to(nxt["t2_dur"].dtype), nxt["t2_dur"])
                if self._gen2_boundary_extreme_steps is not None:
                    self._gen2_boundary_extreme_steps.add_(do_ext_c.to(torch.long).sum())

            b1_exit = is_b1 & just_exit_ds
            do_ext_ex = b1_exit & (torch.rand(m, device=dev) < b_ext_prob)
            if bool(do_ext_ex.any().item()):
                ex_sw_l = nxt["mode"] == MODE_LEFT_SWING
                sw_live_p = torch.where(ex_sw_l.unsqueeze(-1), p_l_s, p_r_s)
                sw_live_psi = torch.where(ex_sw_l, psi_l_s, psi_r_s)
                dx1_e, dy1_e, dz1_e, dpsi1_e, t1_e = sample_boundary_extreme_footstep(
                    ex_sw_l, step_scale=self.step_scale
                )
                dx1_e, dy1_e, dz1_e, dpsi1_e, t1_e = enforce_step_feasibility(
                    sw_live_p,
                    sw_live_psi,
                    nxt["p0_w"],
                    nxt["psi0_w"],
                    dx1_e,
                    dy1_e,
                    dz1_e,
                    dpsi1_e,
                    t1_e,
                    ex_sw_l,
                    step_scale=self.step_scale,
                    stand_pelvis_z=self.stand_pelvis_z,
                    enforce_vel_continuity=False,
                )
                p1_e, psi1_e = apply_world_rel_step(nxt["p0_w"], nxt["psi0_w"], dx1_e, dy1_e, dz1_e, dpsi1_e)
                nxt["p1_w"] = torch.where(do_ext_ex.unsqueeze(-1), p1_e, nxt["p1_w"])
                nxt["psi1_w"] = torch.where(do_ext_ex, psi1_e, nxt["psi1_w"])
                nxt["t1_dur"] = torch.where(do_ext_ex, t1_e.to(nxt["t1_dur"].dtype), nxt["t1_dur"])
                # Re-sync lookahead u_2 wrt updated extreme u_1.
                dx2_s, dy2_s, dz2_s, dpsi2_s, t2_s = sample_next_step(
                    nxt["p0_w"],
                    nxt["psi0_w"],
                    nxt["p1_w"],
                    nxt["psi1_w"],
                    ~ex_sw_l,
                    t1_dur=nxt["t1_dur"],
                    step_scale=self.step_scale,
                    is_closing_stop=nxt["stop_flag_2"] > 0.5,
                    bout_type=nxt["bout_type"],
                    bout_cmd=nxt["bout_cmd"],
                    stand_pelvis_z=self.stand_pelvis_z,
                )
                p2_s, psi2_s = apply_world_rel_step(nxt["p1_w"], nxt["psi1_w"], dx2_s, dy2_s, dz2_s, dpsi2_s)
                nxt["p2_w"] = torch.where(do_ext_ex.unsqueeze(-1), p2_s, nxt["p2_w"])
                nxt["psi2_w"] = torch.where(do_ext_ex, psi2_s, nxt["psi2_w"])
                nxt["t2_dur"] = torch.where(do_ext_ex, t2_s.to(nxt["t2_dur"].dtype), nxt["t2_dur"])
                if self._gen2_boundary_extreme_steps is not None:
                    self._gen2_boundary_extreme_steps.add_(do_ext_ex.to(torch.long).sum())

        # Bucket 2 (10%): elevate mid-bout emergency closing-stop transitions & shorten DS hold dwell.
        b2_stop_p = float(cfg.retarget_bucket_stop_prob)
        if b2_stop_p > 0.0:
            b2_cont_open = is_b2 & just_cont_step & (nxt["stop_flag_1"] <= 0.5) & (nxt["stop_flag_2"] <= 0.5)
            p_mid_already = 0.25 * b2_stop_p
            p_extra = max(0.0, (b2_stop_p - p_mid_already) / max(1.0 - p_mid_already, 1.0e-6))
            do_emg = b2_cont_open & (torch.rand(m, device=dev) < p_extra)
            if bool(do_emg.any().item()):
                next_sw_l = ~(nxt["mode"] == MODE_LEFT_SWING)
                dx2_st, dy2_st, dz2_st, dpsi2_st, t2_st = sample_next_step(
                    nxt["p0_w"],
                    nxt["psi0_w"],
                    nxt["p1_w"],
                    nxt["psi1_w"],
                    next_sw_l,
                    t1_dur=nxt["t1_dur"],
                    step_scale=self.step_scale,
                    is_closing_stop=torch.ones((m,), dtype=torch.bool, device=dev),
                    stand_pelvis_z=self.stand_pelvis_z,
                    enforce_vel_continuity=False,
                )
                p2_st, psi2_st = apply_world_rel_step(nxt["p1_w"], nxt["psi1_w"], dx2_st, dy2_st, dz2_st, dpsi2_st)
                nxt["p2_w"] = torch.where(do_emg.unsqueeze(-1), p2_st, nxt["p2_w"])
                nxt["psi2_w"] = torch.where(do_emg, psi2_st, nxt["psi2_w"])
                nxt["t2_dur"] = torch.where(do_emg, t2_st.to(nxt["t2_dur"].dtype), nxt["t2_dur"])
                nxt["stop_flag_2"] = torch.where(do_emg, torch.ones_like(nxt["stop_flag_2"]), nxt["stop_flag_2"])
            b2_enter = is_b2 & just_enter_ds
            if bool(b2_enter.any().item()):
                short_hold = 0.30 + 0.45 * torch.rand(m, device=dev, dtype=nxt["ds_hold_rem"].dtype)
                nxt["ds_hold_rem"] = torch.where(b2_enter, short_hold, nxt["ds_hold_rem"])

        if self._gen2_retarget_bucket_triggers is not None:
            b2_ret_hit = is_b2 & active_b & (~prev_ret) & nxt["retarget_done"]
            self._gen2_retarget_bucket_triggers.add_(b2_ret_hit.to(torch.long).sum())

        # Write all 17 canonical plan keys back to self.plan (strictly preserving 17-key layout).
        if env_ids is None:
            if active is None:
                self.plan = {k: nxt[k] for k in _STANDARD_PLAN_KEYS}
            else:
                for k in _STANDARD_PLAN_KEYS:
                    v = nxt[k]
                    mask = active.unsqueeze(-1) if v.dim() == 2 else active
                    self.plan[k] = torch.where(mask, v, self.plan[k])
        else:
            for k in _STANDARD_PLAN_KEYS:
                v = nxt[k]
                if active is None:
                    self.plan[k][ids] = v
                else:
                    mask = active.unsqueeze(-1) if v.dim() == 2 else active
                    self.plan[k][ids] = torch.where(mask, v, self.plan[k][ids])

        # Advance elapsed time & replan timer on active envs.
        dt_vec = (
            dt_step_s.to(device=dev, dtype=torch.float32)
            if isinstance(dt_step_s, torch.Tensor)
            else torch.full((m,), float(dt_step_s), device=dev, dtype=torch.float32)
        )
        self._gen2_ep_time[ids] = torch.where(active_b, self._gen2_ep_time[ids] + dt_vec, self._gen2_ep_time[ids])
        self._gen2_replan_timer[ids] = torch.where(
            active_b, self._gen2_replan_timer[ids] + dt_vec, self._gen2_replan_timer[ids]
        )

        # Bucket 0 (70%): advance EpisodePathTable s_cursor & trigger frozen FootstepSamplerNet replans
        # on touchdown (phi ≈ 0) and every replan_period_s (~12.5 Hz / 0.08 s).
        active_b0 = active_b & is_b0
        if bool(active_b0.any().item()):
            b0_loc = active_b0.nonzero(as_tuple=False).squeeze(-1)
            b0_env_ids = ids[b0_loc]
            mid_xy = 0.5 * (p_l_s[b0_loc, :2] + p_r_s[b0_loc, :2])
            mid_yaw = torch.atan2(sin_l_s[b0_loc] + sin_r_s[b0_loc], cos_l_s[b0_loc] + cos_r_s[b0_loc])
            self._gen2_path_gen.advance_cursor(
                self._gen2_path_table.env_episode_id[b0_env_ids],
                self._gen2_path_table.env_s_cursor[b0_env_ids],
                mid_xy,
                yaw_curr=mid_yaw,
                update_table_env_ids=b0_env_ids,
            )

            timer_due = self._gen2_replan_timer[ids] >= (float(cfg.replan_period_s) - 1.0e-6)
            need_replan = active_b0 & (just_cont_step | (timer_due & (~just_enter_ds)))
            reset_timer_mask = need_replan | (active_b0 & just_enter_ds)
            self._gen2_replan_timer[ids] = torch.where(
                reset_timer_mask,
                torch.zeros_like(self._gen2_replan_timer[ids]),
                self._gen2_replan_timer[ids],
            )
            if bool(need_replan.any().item()):
                rep_loc = need_replan.nonzero(as_tuple=False).squeeze(-1)
                rep_env_ids = ids[rep_loc]
                dt_scalar = float(getattr(self._env, "step_dt", 0.02))
                if not isinstance(dt_step_s, torch.Tensor):
                    dt_scalar = float(dt_step_s)
                self._replan_learned_path_envs(
                    rep_env_ids,
                    p_l=p_l_s[rep_loc],
                    psi_l=psi_l_s[rep_loc],
                    p_r=p_r_s[rep_loc],
                    psi_r=psi_r_s[rep_loc],
                    dt_f=dt_scalar,
                )

        self._gen2_step_count += 1

    def _update_metrics(self) -> None:
        soles = self._live_sole_poses_local_w()
        p_l, cos_l, sin_l, _, p_r, cos_r, sin_r, _ = soles
        st = self.current_step_targets()
        p_act, err_xy, err_yaw = self._compute_foot_error(
            st.mode, st.p1_w, st.psi1_w, p_l, cos_l, sin_l, p_r, cos_r, sin_r
        )
        self.metrics["error_foot_xy"].copy_(err_xy)
        self.metrics["error_foot_yaw"].copy_(err_yaw)
        self.metrics["step_scale"][:] = self.step_scale
        if getattr(self, "_compute_dt", None) is not None:
            self._store_sole_cache(soles)
            self._cached_foot_err = (p_act, err_xy, err_yaw)
        else:
            self._clear_step_caches()


@dataclass(kw_only=True)
class FootstepWalkCommandCfg(CommandTermCfg):
    entity_name: str = "robot"
    anchor_body_name: str = "torso_link"
    root_body_name: str = "pelvis"
    body_names: tuple[str, ...] = ()
    pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    joint_position_range: tuple[float, float] = (0.0, 0.0)
    reset_z_offset: float = 0.009
    random_heading_reset: bool = True
    ds_spawn_prob: float = 0.15
    initial_step_scale: float = 0.50
    initial_retarget_prob: float = 0.0
    stand_pelvis_z: float | None = 0.757
    use_target_dz: bool = True
    locked_joint_ids: tuple[int, ...] = ()
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    gen2_mixed_cmd: Any = None

    def build(self, env: ManagerBasedRlEnv) -> FootstepWalkCommand:
        return FootstepWalkCommand(self, env)
