"""Procedural discrete 2-step footstep sampler, pre-rolled ``FootstepHorizonTargets``,
differentiable 17-D ``g_step`` projection, and 12-D privileged Critic residual ``e_step_priv``.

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
from supermimic.kinematics.rotations import quat_normalize

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

FOOTSTEP_CMD_DIM: int = 17
FOOTSTEP_PRIV_ERR_DIM: int = 12
FOOTSTEP_HORIZON_DEFAULT: int = 36

MODE_LEFT_SWING: int = 0
MODE_RIGHT_SWING: int = 1
MODE_DS_STOP: int = 2

SOLE_CENTER_OFFSET: tuple[float, float, float] = (0.04, 0.0, -0.035)
FOOTSTEP_CMD_SCALE: tuple[float, ...] = (
    1.0,
    1.0,
    1.0,
    0.5,
    0.5,
    0.25,
    1.0,
    1.0,
    1.0,
    1.0,
    0.5,
    0.5,
    0.5,
    0.25,
    1.0,
    1.0,
    1.0,
)
assert len(FOOTSTEP_CMD_SCALE) == FOOTSTEP_CMD_DIM == 17

NOMINAL_STANCE_WIDTH: float = 0.24
MIN_LATERAL_CLEARANCE: float = 0.15
MAX_LATERAL_REACH: float = 0.36
STEP_DX_BACK_MAX: float = -0.22
STEP_DX_FWD_MAX: float = 0.38
STEP_DYAW_MAX: float = 0.45
STEP_T_MIN: float = 0.30
STEP_T_MAX: float = 0.55
V_SWING_MAX: float = 1.10
RETARGET_PHI_MAX: float = 0.65
FREEZE_PHI_LOCK: float = 0.70
GRAVITY_ACCEL: float = 9.81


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
    inv_norm = torch.rsqrt(c * c + s * s + 1.0e-12)
    cos_psi = c * inv_norm
    sin_psi = s * inv_norm
    psi = torch.atan2(s, c)
    return cos_psi, sin_psi, psi


_SOLE_OFFSET_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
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
        )


# ---------------------------------------------------------------------- Canonical 17-D g_step & 12-D e_step_priv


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
) -> torch.Tensor:
    """Smooth C^infinity projection of ``targets_t`` into the live gravity-leveled stance-foot frame -> ``(..., 17)``.

    For ``mode == 0`` (Left swing), Right sole is ``F_stance``.
    For ``mode in {1, 2}`` (Right swing or ``DS-stop``), Left sole is ``F_stance``.
    """
    p_l, cos_l, sin_l, p_r, cos_r, sin_r = _fk_sole_centers_cos_sin(
        state, fk, left_body_idx, right_body_idx, ankle_poses=ankle_poses
    )
    is_l_swing = targets_t.mode == MODE_LEFT_SWING
    p_st = torch.where(is_l_swing.unsqueeze(-1), p_r, p_l)
    c_st = torch.where(is_l_swing, cos_r, cos_l)
    s_st = torch.where(is_l_swing, sin_r, sin_l)
    psi_dummy = torch.zeros_like(c_st)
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
    )


def compute_target_capture_point_xy(
    mode: torch.Tensor,
    p0_w: torch.Tensor,
    p1_w: torch.Tensor,
    p2_w: torch.Tensor,
    stop_flag_2: torch.Tensor,
    t2_dur: torch.Tensor,
    omega_0: float,
) -> torch.Tensor:
    """Ideal target 2D Capture Point ``p_cap_xy*`` in world frame for DCM residual computation."""
    is_ds = mode == MODE_DS_STOP
    p_cap_ds = 0.5 * (p0_w[..., :2] + p1_w[..., :2])

    is_stop2 = stop_flag_2 > 0.5
    p_end_stop = 0.5 * (p1_w[..., :2] + p2_w[..., :2])
    p_end = torch.where(is_stop2.unsqueeze(-1), p_end_stop, p2_w[..., :2])
    decay = torch.exp(-float(omega_0) * t2_dur.clamp(min=0.10)).unsqueeze(-1)
    p_cap_step = p1_w[..., :2] + decay * (p_end - p1_w[..., :2])
    return torch.where(is_ds.unsqueeze(-1), p_cap_ds, p_cap_step)


def compute_e_step_priv(
    state: torch.Tensor,
    targets_t: FootstepStepTargets,
    fk: G1Kinematics | None = None,
    stand_pelvis_z: float = 0.757,
    left_body_idx: int | None = None,
    right_body_idx: int | None = None,
    ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """12-D privileged Critic residual ``e_step_priv`` (SE(2)-aligned to ``psi0_w``):
    ``[p_stance - p0*(3), p_swing - p1*(3), cos(dpsi1)-1 (1), sin(dpsi1) (1), v_com_xy (2), xi_dcm_xy - p_cap_xy* (2)]``.
    """
    p_l, cos_l, sin_l, p_r, cos_r, sin_r = _fk_sole_centers_cos_sin(
        state, fk, left_body_idx, right_body_idx, ankle_poses=ankle_poses
    )
    is_l_swing = targets_t.mode == MODE_LEFT_SWING

    p_stance = torch.where(is_l_swing.unsqueeze(-1), p_r, p_l)
    p_swing = torch.where(is_l_swing.unsqueeze(-1), p_l, p_r)
    cos_sw = torch.where(is_l_swing, cos_l, cos_r)
    sin_sw = torch.where(is_l_swing, sin_l, sin_r)

    c0 = torch.cos(targets_t.psi0_w)
    s0 = torch.sin(targets_t.psi0_w)
    e_stance = _rot3d_inv(c0, s0, p_stance - targets_t.p0_w)
    e_swing = _rot3d_inv(c0, s0, p_swing - targets_t.p1_w)

    c1 = torch.cos(targets_t.psi1_w)
    s1 = torch.sin(targets_t.psi1_w)
    cos_err = (cos_sw * c1 + sin_sw * s1 - 1.0).unsqueeze(-1)
    sin_err = (sin_sw * c1 - cos_sw * s1).unsqueeze(-1)

    v_w_xy = state[..., 36:38]
    v_com_xy = _rot2d_inv(c0, s0, v_w_xy)

    omega_0 = math.sqrt(GRAVITY_ACCEL / max(float(stand_pelvis_z), 0.20))
    xi_dcm_xy = state[..., 0:2] + v_w_xy / omega_0
    p_cap_xy = compute_target_capture_point_xy(
        targets_t.mode,
        targets_t.p0_w,
        targets_t.p1_w,
        targets_t.p2_w,
        targets_t.stop_flag_2,
        targets_t.t2_dur,
        omega_0,
    )
    e_dcm_xy = _rot2d_inv(c0, s0, xi_dcm_xy - p_cap_xy)

    return torch.cat([e_stance, e_swing, cos_err, sin_err, v_com_xy, e_dcm_xy], dim=-1)


# ---------------------------------------------------------------------- Procedural step sampling primitives


def _clamp_step_scale(
    step_scale: float | torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> float | torch.Tensor:
    if isinstance(step_scale, torch.Tensor):
        return step_scale.to(device=device, dtype=dtype).clamp(0.0, 1.0)
    return float(max(0.0, min(1.0, step_scale)))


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
    # Prevent inward toe-in collision: if sign_y * dpsi < -0.22 rad, clamp inward rotation
    inward_lim = -0.22
    signed_dpsi = sign_y * dpsi
    dpsi = sign_y * signed_dpsi.clamp(min=inward_lim, max=STEP_DYAW_MAX)

    if is_closing_stop is not None:
        s_stop = s.clamp(min=0.4) if isinstance(s, torch.Tensor) else max(0.4, s)
        dx_stop = (-0.08 + 0.16 * torch.rand(n, device=dev, dtype=dtype)) * s_stop
        dy_stop = sign_y * (0.22 + 0.04 * torch.rand(n, device=dev, dtype=dtype))
        dpsi_stop = (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * 0.08
        dx = torch.where(is_closing_stop, dx_stop, dx)
        dy = torch.where(is_closing_stop, dy_stop, dy)
        dpsi = torch.where(is_closing_stop, dpsi_stop, dpsi)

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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply online mid-swing re-target perturbation ONLY when ``phi <= 0.65`` and ``mode != DS_STOP``.

    Strictly enforces the hardware safety lock: ZERO modification for any row with ``phi > 0.70`` (in fact ``> 0.65``),
    and clamps ``u_1_new`` inside the shrinking reachability disk ``||u1_new - p_swing(phi)||_xy <= v_max*(1-phi)*T_1``
    plus the no-crossover stance-relative feasible box.
    """
    eligible = retarget_mask & (mode != MODE_DS_STOP) & (phi <= RETARGET_PHI_MAX)

    dev = p1_w.device
    dtype = p1_w.dtype
    n = p1_w.shape[0]
    swing_is_left = mode == MODE_LEFT_SWING
    sign_y = torch.where(swing_is_left, 1.0, -1.0).to(dtype)

    # Estimate current swing-foot XY if live FK not passed: linear interpolation from opposite side
    if p_swing_curr_w is None:
        wx_nom, wy_nom = _rot2d_fwd(psi0_w, torch.zeros_like(psi0_w), sign_y * NOMINAL_STANCE_WIDTH)
        p_sw_start = torch.stack([p0_w[:, 0] + wx_nom, p0_w[:, 1] + wy_nom, p0_w[:, 2]], dim=-1)
        alpha = (0.5 - 0.5 * torch.cos(math.pi * phi)).unsqueeze(-1)
        p_sw_est = (1.0 - alpha) * p_sw_start + alpha * p1_w
    else:
        p_sw_est = p_swing_curr_w

    raw_rad = V_SWING_MAX * (1.0 - phi).clamp(min=0.0) * t1_dur
    if isinstance(step_scale, torch.Tensor):
        step_scale_t = step_scale.to(device=dev, dtype=dtype)
        max_rad = torch.minimum(raw_rad, 0.14 * step_scale_t.clamp(min=0.3))
    else:
        step_scale_t = None
        max_rad = raw_rad.clamp(max=0.14 * max(0.3, float(step_scale)))
    ang = (2.0 * math.pi) * torch.rand(n, device=dev, dtype=dtype)
    r_draw = torch.rand(n, device=dev, dtype=dtype) * max_rad
    cand_xy = p_sw_est[:, :2] + torch.stack([r_draw * torch.cos(ang), r_draw * torch.sin(ang)], dim=-1)
    # Blend perturbation around existing p1_w while staying strictly inside ||cand - p_sw_est|| <= max_rad
    delta_from_sw = (p1_w[:, :2] + 0.5 * (cand_xy - p_sw_est[:, :2])) - p_sw_est[:, :2]
    dist = torch.sqrt((delta_from_sw ** 2).sum(-1) + 1.0e-12)
    scale = torch.minimum(torch.ones_like(dist), max_rad / dist)
    new_xy_w = p_sw_est[:, :2] + delta_from_sw * scale.unsqueeze(-1)

    # Project into F_stance (p0_w, psi0_w) to enforce strict no-crossover & kinematic reach bounds
    c0, s0 = torch.cos(psi0_w), torch.sin(psi0_w)
    rel_xy = _rot2d_inv(c0, s0, new_xy_w - p0_w[:, :2])
    dx_clamped = rel_xy[:, 0].clamp(STEP_DX_BACK_MAX, STEP_DX_FWD_MAX)
    signed_y = (sign_y * rel_xy[:, 1]).clamp(MIN_LATERAL_CLEARANCE, MAX_LATERAL_REACH)
    is_stop1 = None if stop_flag_1 is None else (stop_flag_1 > 0.5)
    if is_stop1 is not None:
        if step_scale_t is not None:
            dx_stop_lim = 0.08 * step_scale_t.clamp(0.4, 1.0)
            dx_stop_c = torch.maximum(torch.minimum(rel_xy[:, 0], dx_stop_lim), -dx_stop_lim)
        else:
            s_eff = float(max(0.0, min(1.0, step_scale)))
            dx_stop_lim_f = 0.08 * max(0.4, s_eff)
            dx_stop_c = rel_xy[:, 0].clamp(-dx_stop_lim_f, dx_stop_lim_f)
        dx_clamped = torch.where(is_stop1, dx_stop_c, dx_clamped)
        signed_y = torch.where(is_stop1, (sign_y * rel_xy[:, 1]).clamp(0.22, 0.26), signed_y)
    dy_clamped = sign_y * signed_y
    wx_c, wy_c = _rot2d_fwd(psi0_w, dx_clamped, dy_clamped)
    cand_c_xy = torch.stack([p0_w[:, 0] + wx_c, p0_w[:, 1] + wy_c], dim=-1)

    # Re-verify shrinking reachability radius after box projection (if box projection pushed outside, keep old p1_w)
    reach_ok = ((cand_c_xy - p_sw_est[:, :2]) ** 2).sum(-1) <= (max_rad + 1.0e-5) ** 2
    apply_mask = eligible & reach_ok

    dpsi_pert = (2.0 * torch.rand(n, device=dev, dtype=dtype) - 1.0) * (0.12 * (1.0 - 0.5 * phi.mean()))
    rel_yaw = _wrap_angle(psi1_w - psi0_w + dpsi_pert)
    rel_yaw = sign_y * (sign_y * rel_yaw).clamp(-0.22, STEP_DYAW_MAX)
    if is_stop1 is not None:
        rel_yaw = torch.where(is_stop1, rel_yaw.clamp(-0.08, 0.08), rel_yaw)
    psi1_cand = _wrap_angle(psi0_w + rel_yaw)
    p1_cand = torch.cat([cand_c_xy, p1_w[:, 2:3]], dim=-1)

    p1_out = torch.where(apply_mask.unsqueeze(-1), p1_cand, p1_w)
    psi1_out = torch.where(apply_mask, psi1_cand, psi1_w)

    # Re-anchor lookahead u_2 consistently relative to updated u_1 so u_2 never crosses over u_1
    next_swing_left = ~swing_is_left
    is_stop2 = stop_flag_2 > 0.5
    if is_stop1 is not None:
        is_stop2 = is_stop2 | is_stop1
    dx2, dy2, dz2, dpsi2 = sample_relative_footstep(
        next_swing_left,
        step_scale=step_scale,
        is_closing_stop=is_stop2,
    )
    p2_cand, psi2_cand = apply_world_rel_step(p1_out, psi1_out, dx2, dy2, dz2, dpsi2)
    if is_stop1 is not None:
        p2_cand = torch.where(is_stop1.unsqueeze(-1), p0_w, p2_cand)
        psi2_cand = torch.where(is_stop1, psi0_w, psi2_cand)
    p2_out = torch.where(apply_mask.unsqueeze(-1), p2_cand, p2_w)
    psi2_out = torch.where(apply_mask, psi2_cand, psi2_w)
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

    stop2 = (~is_ds) & (torch.rand(n, device=dev) < 0.18)
    dx1, dy1, dz1, dpsi1 = sample_relative_footstep(is_l_sw, step_scale=step_scale)
    p1_step, psi1_step = apply_world_rel_step(p0_w, psi0_w, dx1, dy1, dz1, dpsi1)
    p1_w = torch.where(is_ds.unsqueeze(-1), p_r_gnd, p1_step)
    psi1_w = torch.where(is_ds, psi_r, psi1_step)

    dx2, dy2, dz2, dpsi2 = sample_relative_footstep(~is_l_sw, step_scale=step_scale, is_closing_stop=stop2)
    p2_step, psi2_step = apply_world_rel_step(p1_w, psi1_w, dx2, dy2, dz2, dpsi2)
    wx_ds, wy_ds = _rot2d_fwd(psi1_w, torch.zeros_like(psi1_w), torch.full_like(psi1_w, NOMINAL_STANCE_WIDTH))
    p2_ds = torch.stack([p1_w[:, 0] + wx_ds, p1_w[:, 1] + wy_ds, p1_w[:, 2]], dim=-1)
    p2_w = torch.where(is_ds.unsqueeze(-1), p2_ds, p2_step)
    psi2_w = torch.where(is_ds, psi1_w, psi2_step)

    t1_dur = sample_step_duration(n, dev, step_scale=step_scale)
    t2_dur = sample_step_duration(n, dev, step_scale=step_scale)
    phi = torch.where(is_ds, torch.ones(n, device=dev), torch.zeros(n, device=dev))
    ds_hold_rem = torch.where(is_ds, 0.40 + 0.80 * torch.rand(n, device=dev), torch.zeros(n, device=dev))
    stop_flag_1 = is_ds.to(torch.float32)
    stop_flag_2 = (is_ds | stop2).to(torch.float32)
    retarget_done = torch.zeros(n, dtype=torch.bool, device=dev)

    return dict(
        mode=mode.to(torch.long),
        p0_w=p0_w,
        psi0_w=psi0_w,
        p1_w=p1_w,
        psi1_w=psi1_w,
        p2_w=p2_w,
        psi2_w=psi2_w,
        phi=phi,
        t1_dur=t1_dur,
        t2_dur=t2_dur,
        stop_flag_1=stop_flag_1,
        stop_flag_2=stop_flag_2,
        ds_hold_rem=ds_hold_rem,
        retarget_done=retarget_done,
    )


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
    if isinstance(dt, torch.Tensor):
        if _dt_pos is not None:
            dt_step = dt
            dt_pos: torch.Tensor | None = _dt_pos if _mask_inactive else None
        else:
            dt_step, dt_pos_norm = _normalize_dt_tensor(dt, n, dev, phi.dtype)
            dt_pos = dt_pos_norm if _mask_inactive else None
        orig_plan: dict[str, torch.Tensor] | None = (
            dict(
                mode=mode,
                p0_w=p0_w,
                psi0_w=psi0_w,
                p1_w=p1_w,
                psi1_w=psi1_w,
                p2_w=p2_w,
                psi2_w=psi2_w,
                phi=phi,
                t1_dur=t1_dur,
                t2_dur=t2_dur,
                stop_flag_1=stop_flag_1,
                stop_flag_2=stop_flag_2,
                ds_hold_rem=ds_hold_rem,
                retarget_done=retarget_done,
            )
            if dt_pos is not None
            else None
        )
    else:
        dt_f = float(dt)
        if not (dt_f > 0.0):
            return dict(
                mode=mode,
                p0_w=p0_w,
                psi0_w=psi0_w,
                p1_w=p1_w,
                psi1_w=psi1_w,
                p2_w=p2_w,
                psi2_w=psi2_w,
                phi=phi,
                t1_dur=t1_dur,
                t2_dur=t2_dur,
                stop_flag_1=stop_flag_1,
                stop_flag_2=stop_flag_2,
                ds_hold_rem=ds_hold_rem,
                retarget_done=retarget_done,
            )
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
    phi_next = phi + dt_step / t1_dur.clamp(min=STEP_T_MIN)
    phi = torch.where(is_step, phi_next, torch.ones_like(phi))
    ds_hold_rem = torch.where(is_ds, ds_hold_rem - dt_step, ds_hold_rem)

    # 2. Optional mid-swing re-targeting strictly for phi <= 0.65 (NEVER when phi > 0.70!)
    do_retarget = (
        bool(_use_retarget)
        if _use_retarget is not None
        else (True if isinstance(retarget_prob, torch.Tensor) else float(retarget_prob) > 0.0)
    )
    if do_retarget:
        rp_thresh = (
            retarget_prob.to(device=dev, dtype=phi.dtype) * 0.20
            if isinstance(retarget_prob, torch.Tensor)
            else float(retarget_prob) * 0.20
        )
        in_win = is_step & (~retarget_done) & (phi >= 0.20) & (phi <= RETARGET_PHI_MAX)
        trig = in_win & (torch.rand(n, device=dev) < rp_thresh)
        p1_w, psi1_w, p2_w, psi2_w = maybe_retarget_mid_swing(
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
        )
        stop_flag_2 = torch.where(trig & (stop_flag_1 > 0.5), torch.ones_like(stop_flag_2), stop_flag_2)
        retarget_done = retarget_done | trig

    # 3. Handle swing touchdown transitions (phi >= 1.0) purely with branchless GPU tensor ops (zero CPU sync!)
    landed = is_step & (phi >= 1.0 - 1.0e-6)
    was_l_sw = mode == MODE_LEFT_SWING
    enter_ds = landed & (stop_flag_1 > 0.5)
    cont_step = landed & (~enter_ds)

    # Case 3a: Step 1 was the closing step into DS-stop -> canonicalize (L = F_0, R = F_1)
    p_l_land = torch.where(was_l_sw.unsqueeze(-1), p1_w, p0_w)
    psi_l_land = torch.where(was_l_sw, psi1_w, psi0_w)
    p_r_land = torch.where(was_l_sw.unsqueeze(-1), p0_w, p1_w)
    psi_r_land = torch.where(was_l_sw, psi0_w, psi1_w)
    if has_live_soles:
        p_l_ds = torch.stack([p_l_live[:, 0], p_l_live[:, 1], p_l_land[:, 2]], dim=-1)
        psi_l_ds = psi_l_live
        p_r_ds, psi_r_ds = _reanchor_se2_pose(p_r_land, psi_r_land, p_l_land, psi_l_land, p_l_ds, psi_l_ds)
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
    ds_hold_rem = torch.where(enter_ds, 0.45 + 0.85 * torch.rand(n, device=dev), ds_hold_rem)
    ret_after_ds = torch.where(enter_ds, torch.zeros_like(retarget_done), retarget_done)

    # Case 3b: Continue stepping -> new stance F_0 <- old u_1 (re-anchored if live soles given),
    # new u_1 <- old u_2 (rigidly SE(2)-transformed), sample fresh u_2 (or hold stance on closing stop).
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

    new_stop1 = stop_flag_2 > 0.5
    stp = (
        stop_trans_prob.to(device=dev, dtype=phi.dtype)
        if isinstance(stop_trans_prob, torch.Tensor)
        else float(stop_trans_prob)
    )
    new_stop2 = new_stop1 | (torch.rand(n, device=dev) < stp)
    dx3, dy3, dz3, dpsi3 = sample_relative_footstep(
        ~new_l_sw,
        step_scale=step_scale,
        is_closing_stop=new_stop2,
    )
    p3_step, psi3_step = apply_world_rel_step(p1_cont, psi1_cont, dx3, dy3, dz3, dpsi3)
    # When executing a closing stop (new_stop1 == True), set canonical stop lookahead p2 to the planted stance foot
    # (matching deploy closing-snap close_s2 and yielding exact terminal DS midpoint in capture point).
    p2_cont = torch.where(new_stop1.unsqueeze(-1), p0_cont, p3_step)
    psi2_cont = torch.where(new_stop1, psi0_cont, psi3_step)
    t3_dur = sample_step_duration(n, dev, step_scale=step_scale).to(dtype=t2_dur.dtype)
    t3_dur = torch.where(new_stop1, torch.full_like(t3_dur, STEP_T_MIN), t3_dur)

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

    # 4. Handle transitions OUT of DS-stop when hold timer expires (branchless, zero CPU sync)
    exit_ds = is_ds & (ds_hold_rem <= 0.0)
    pick_l_sw = torch.rand(n, device=dev) < 0.5
    new_mode_ex = torch.where(pick_l_sw, torch.full_like(mode, MODE_LEFT_SWING), torch.full_like(mode, MODE_RIGHT_SWING))
    st_p_plan = torch.where(pick_l_sw.unsqueeze(-1), p1_w, p0_w)  # R* if L swings, else L*
    st_psi_plan = torch.where(pick_l_sw, psi1_w, psi0_w)
    if has_live_soles:
        live_ex_p = torch.where(pick_l_sw.unsqueeze(-1), p_r_live, p_l_live)
        live_ex_psi = torch.where(pick_l_sw, psi_r_live, psi_l_live)
        st_p = torch.stack([live_ex_p[:, 0], live_ex_p[:, 1], st_p_plan[:, 2]], dim=-1)
        st_psi = live_ex_psi
    else:
        st_p = st_p_plan
        st_psi = st_psi_plan

    dx1, dy1, dz1, dpsi1 = sample_relative_footstep(pick_l_sw, step_scale=step_scale)
    u1_p, u1_psi = apply_world_rel_step(st_p, st_psi, dx1, dy1, dz1, dpsi1)
    new_stop2_ex = torch.rand(n, device=dev) < 0.15
    dx2, dy2, dz2, dpsi2 = sample_relative_footstep(~pick_l_sw, step_scale=step_scale, is_closing_stop=new_stop2_ex)
    u2_p, u2_psi = apply_world_rel_step(u1_p, u1_psi, dx2, dy2, dz2, dpsi2)

    mode = torch.where(exit_ds, new_mode_ex, mode)
    p0_w = torch.where(exit_ds.unsqueeze(-1), st_p, p0_w)
    psi0_w = torch.where(exit_ds, st_psi, psi0_w)
    p1_w = torch.where(exit_ds.unsqueeze(-1), u1_p, p1_w)
    psi1_w = torch.where(exit_ds, u1_psi, psi1_w)
    p2_w = torch.where(exit_ds.unsqueeze(-1), u2_p, p2_w)
    psi2_w = torch.where(exit_ds, u2_psi, psi2_w)
    phi = torch.where(exit_ds, torch.zeros_like(phi), phi)
    t1_dur = torch.where(exit_ds, sample_step_duration(n, dev, step_scale=step_scale).to(dtype=t1_dur.dtype), t1_dur)
    t2_dur = torch.where(exit_ds, sample_step_duration(n, dev, step_scale=step_scale).to(dtype=t2_dur.dtype), t2_dur)
    stop_flag_1 = torch.where(exit_ds, torch.zeros_like(stop_flag_1), stop_flag_1)
    stop_flag_2 = torch.where(exit_ds, new_stop2_ex.to(stop_flag_2.dtype), stop_flag_2)
    retarget_done = torch.where(exit_ds, torch.zeros_like(retarget_done), retarget_done)

    out = dict(
        mode=mode,
        p0_w=p0_w,
        psi0_w=psi0_w,
        p1_w=p1_w,
        psi1_w=psi1_w,
        p2_w=p2_w,
        psi2_w=psi2_w,
        phi=phi.clamp(0.0, 1.0),
        t1_dur=t1_dur,
        t2_dur=t2_dur,
        stop_flag_1=stop_flag_1,
        stop_flag_2=stop_flag_2,
        ds_hold_rem=ds_hold_rem,
        retarget_done=retarget_done,
    )
    if dt_pos is not None and orig_plan is not None:
        return {
            k: torch.where(dt_pos.unsqueeze(-1) if v.dim() == 2 else dt_pos, v, orig_plan[k])
            for k, v in out.items()
        }
    return out


def _plan_dict_to_step_targets(plan: dict[str, torch.Tensor]) -> FootstepStepTargets:
    is_ds = plan["mode"] == MODE_DS_STOP
    phi = torch.where(is_ds, torch.ones_like(plan["phi"]), plan["phi"].clamp(0.0, 1.0))
    t_rem = torch.where(is_ds, torch.zeros_like(phi), (1.0 - phi) * plan["t1_dur"])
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
    )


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
            nxt["mode"],
            nxt["p0_w"],
            nxt["psi0_w"],
            nxt["p1_w"],
            nxt["psi1_w"],
            nxt["p2_w"],
            nxt["psi2_w"],
            nxt["phi"],
            nxt["t1_dur"],
            nxt["t2_dur"],
            nxt["stop_flag_1"],
            nxt["stop_flag_2"],
            nxt["ds_hold_rem"],
            nxt["retarget_done"],
            phi_tgt,
            t_rem,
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
    except Exception:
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
    dtype = start_state.dtype
    n = start_state.shape[0]
    required = {"mode", "p0_w", "psi0_w", "p1_w", "psi1_w", "p2_w", "psi2_w", "phi", "t1_dur", "t2_dur", "stop_flag_2"}
    if synth_state is not None and required <= set(synth_state.keys()):
        plan = {
            "mode": synth_state["mode"].to(device=dev, dtype=torch.long),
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
                else torch.zeros(n, device=dev, dtype=dtype)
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
        }
    else:
        plan = init_plan_state_from_robot_state(start_state, fk, step_scale=step_scale, ankle_poses=ankle_poses)

    st0 = _plan_dict_to_step_targets(plan)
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
                state_tuple = step_out[:14]
                steps.append(
                    FootstepStepTargets(
                        mode=step_out[0],
                        p0_w=step_out[1],
                        psi0_w=step_out[2],
                        p1_w=step_out[3],
                        psi1_w=step_out[4],
                        phi=step_out[14],
                        t_rem=step_out[15],
                        p2_w=step_out[5],
                        psi2_w=step_out[6],
                        stop_flag_2=step_out[11],
                        t2_dur=step_out[9],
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
                steps.append(_plan_dict_to_step_targets(plan))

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
    )


# ---------------------------------------------------------------------- mjlab CommandTerm for Simulator Rollouts


class FootstepWalkCommand(CommandTerm):
    """Procedural discrete 2-step footstep command term for ``ManagerBasedRlEnv`` (``footstep_walk=True``)."""

    cfg: "FootstepWalkCommandCfg"
    _env: "ManagerBasedRlEnv"

    def __init__(self, cfg: "FootstepWalkCommandCfg", env: "ManagerBasedRlEnv"):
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

        self.plan: dict[str, torch.Tensor] = dict(
            mode=torch.full((n,), MODE_DS_STOP, dtype=torch.long, device=dev),
            p0_w=torch.zeros((n, 3), dtype=torch.float32, device=dev),
            psi0_w=torch.zeros((n,), dtype=torch.float32, device=dev),
            p1_w=torch.zeros((n, 3), dtype=torch.float32, device=dev),
            psi1_w=torch.zeros((n,), dtype=torch.float32, device=dev),
            p2_w=torch.zeros((n, 3), dtype=torch.float32, device=dev),
            psi2_w=torch.zeros((n,), dtype=torch.float32, device=dev),
            phi=torch.ones((n,), dtype=torch.float32, device=dev),
            t1_dur=torch.full((n,), 0.42, dtype=torch.float32, device=dev),
            t2_dur=torch.full((n,), 0.42, dtype=torch.float32, device=dev),
            stop_flag_1=torch.ones((n,), dtype=torch.float32, device=dev),
            stop_flag_2=torch.ones((n,), dtype=torch.float32, device=dev),
            ds_hold_rem=torch.full((n,), 0.50, dtype=torch.float32, device=dev),
            retarget_done=torch.zeros((n,), dtype=torch.bool, device=dev),
        )

        for k in ("error_foot_xy", "error_foot_yaw", "error_td_xy", "error_td_yaw", "error_td_valid", "step_scale"):
            self.metrics[k] = torch.zeros(n, dtype=torch.float32, device=dev)
        self.metrics["step_scale"][:] = self.step_scale

    # ------------------------------------------------------------------ Public API

    def set_curriculum(self, step_scale: float, retarget_prob: float) -> None:
        self.step_scale = float(max(0.0, min(1.0, step_scale)))
        self.retarget_prob = float(max(0.0, min(0.5, retarget_prob)))
        self.metrics["step_scale"][:] = self.step_scale

    def current_step_targets(self) -> FootstepStepTargets:
        return _plan_dict_to_step_targets(self.plan)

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

        joint_pos_29 = self._write_state_to_sim(
            env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel
        )

        # Initialize footstep plan via direct FK on the freshly written state (sim.forward() runs AFTER _reset_idx()).
        qpos_local = torch.cat(
            [
                (root_pos - origins).to(dtype=self._fk.dtype),
                root_ori.to(dtype=self._fk.dtype),
                joint_pos_29.to(dtype=self._fk.dtype),
            ],
            dim=-1,
        )
        with torch.no_grad():
            p_l, psi_l, p_r, psi_r = fk_sole_centers_and_yaw(
                qpos_local,
                self._fk,
                left_body_idx=self._fk_left_ankle_idx,
                right_body_idx=self._fk_right_ankle_idx,
            )
        p_l[:, 2] = 0.0
        p_r[:, 2] = 0.0

        is_ds = torch.rand(m, device=dev) < float(self.cfg.ds_spawn_prob)
        is_l_sw = (~is_ds) & (torch.rand(m, device=dev) < 0.5)
        mode = torch.where(is_ds, MODE_DS_STOP, torch.where(is_l_sw, MODE_LEFT_SWING, MODE_RIGHT_SWING)).to(torch.long)
        p0_w = torch.where(is_l_sw.unsqueeze(-1), p_r, p_l)
        psi0_w = torch.where(is_l_sw, psi_r, psi_l)

        stop2 = (~is_ds) & (torch.rand(m, device=dev) < 0.18)
        dx1, dy1, dz1, dpsi1 = sample_relative_footstep(is_l_sw, step_scale=self.step_scale)
        p1_step, psi1_step = apply_world_rel_step(p0_w, psi0_w, dx1, dy1, dz1, dpsi1)
        p1_w = torch.where(is_ds.unsqueeze(-1), p_r, p1_step)
        psi1_w = torch.where(is_ds, psi_r, psi1_step)

        dx2, dy2, dz2, dpsi2 = sample_relative_footstep(~is_l_sw, step_scale=self.step_scale, is_closing_stop=stop2)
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
        self.plan["t1_dur"][env_ids] = sample_step_duration(m, dev, step_scale=self.step_scale)
        self.plan["t2_dur"][env_ids] = sample_step_duration(m, dev, step_scale=self.step_scale)
        self.plan["stop_flag_1"][env_ids] = is_ds.to(torch.float32)
        self.plan["stop_flag_2"][env_ids] = (is_ds | stop2).to(torch.float32)
        self.plan["ds_hold_rem"][env_ids] = torch.where(is_ds, 0.35 + 0.65 * torch.rand(m, device=dev), torch.zeros(m, device=dev))
        self.plan["retarget_done"][env_ids] = False

        self.metrics["error_td_xy"][env_ids] = 0.0
        self.metrics["error_td_yaw"][env_ids] = 0.0
        self.metrics["error_td_valid"][env_ids] = 0.0
        self.metrics["step_scale"][env_ids] = self.step_scale

    def compute(self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        """Forward ``dt`` transiently to ``_update_command`` so ``dt == 0`` calls refresh metrics without advancing plan."""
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
    locked_joint_ids: tuple[int, ...] = ()
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: "ManagerBasedRlEnv") -> FootstepWalkCommand:
        return FootstepWalkCommand(self, env)
