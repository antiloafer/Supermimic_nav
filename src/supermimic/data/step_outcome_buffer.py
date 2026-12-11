"""Pure-PyTorch real-sim step outcome ring buffer and per-env accumulator (Decisions C3 / D2 / E1).

Zero ``mjlab`` and zero ``mujoco`` imports so this module can be unit-tested standalone and reused
directly during M1 ``LandabilityHead`` training.

Design guarantees:
* **Pure real-sim provenance (C3 / D2)**: enforces ``label_source == "real_sim"`` (forbids world-model
  counterfactual augmentation) and tracks ``policy_ckpt_sha`` so policy-conditioned outcomes from
  different checkpoints (e.g. ``footstep_walk_v2`` vs ``footstep_walk_v3``) cannot be mixed silently
  on ``merge()`` or ``load_state_dict()``.
* **Zero GPU->CPU sync in hot paths**: ``StepOutcomeBuffer.write_masked()`` and
  ``StepOutcomeAccumulator.{reset, pre_reset, step, clear}()`` never call ``.item()``, ``.cpu()``,
  ``.tolist()``, ``.nonzero()``, or boolean-mask indexing (``tensor[bool_mask]``). Fixed-shape writes
  use ``cumsum`` prefix indices with ``ptr`` and ``total_written`` held as 0-D ``int64`` device tensors
  and an extra unread dummy sink slot at index ``capacity``.
* **Deterministic mode note**: for every batch, kept ``True`` entries map to strictly distinct indices
  in ``[0, capacity)`` (even when ``write_count > capacity``, where only the latest ``capacity`` valid
  rows are kept in chronological order). Discarded/``False`` entries write to the unread dummy sink
  slot ``capacity``. Tested with ``torch.use_deterministic_algorithms(True)`` on PyTorch CUDA/CPU via
  ``index_copy_(0, slots, vals)``; all observable slots ``[0, capacity)`` are strictly race-free and
  deterministic, while slot ``capacity`` is never sampled or serialized in ``state_dict()``.
* **Onboard-observable 71-D ``LandabilityHead`` layout (spec §5.2.5)**:
  - ``obs_state_core (29)`` in live gravity-leveled stance-foot heading frame ``F_stance``:
    ``[e_mode(3), timing(3)=[sin(pi*phi), cos(pi*phi), t_rem], sw_pose(5)=[x,y,z,cos,sin],``
    `` sw_vel(3), pel_pose(5)=[x,y,z,cos,sin], v_com_xy(2), xi_dcm_xy(2), proj_grav(3), ang_vel_b(3)]``
  - ``q_legs (12)``: raw leg joint angles ``s[..., 7:19]`` (rad, ``G1_LEG_JOINT_NAMES`` / AMP order)
  - ``dq_legs (12)``: raw leg joint velocities ``s[..., 42:54]`` (rad/s, same 12-DoF order)
  - ``xi_contact (6)``: normalized ``xi[..., 0:6]`` matching ``StateSpec.normalize_xi(xi)[..., :6]``
    for ``[mu_slide_L, mu_slide_R, mu_torsion_L, mu_torsion_R, solref_tc, roughness_amp]``
  - ``query (12)``: ``[u1(4)=[dx1,dy1,cos dpsi1,sin dpsi1] in F_stance, t1_dur(1), stop_1(1),``
    `` u2(4)=[dx2,dy2,cos dpsi2,sin dpsi2] in F_{u1}, stop_2(1), has_u2(1)]``
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from supermimic.data.landability_collect_mix import (
    BUCKET_NAMES,
    BUCKET_UNKNOWN,
    SRC_NAMES,
    SRC_UNKNOWN,
)
from supermimic.planner.types import (
    G1_OMEGA_0,
    G1_RETARGET_PHI_MAX,
    G1_STEP_T_MIN,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    SOLE_CENTER_OFFSET,
)

LABEL_SOURCE_REAL_SIM: str = "real_sim"
DEFAULT_STEP_OUTCOME_CAPACITY: int = 65536

OBS_STATE_CORE_DIM: int = 29
LEG_JOINT_DIM: int = 12
CONTACT_XI_DIM: int = 6
STEP_QUERY_DIM: int = 12
LANDABILITY_INPUT_DIM: int = (
    OBS_STATE_CORE_DIM + LEG_JOINT_DIM + LEG_JOINT_DIM + CONTACT_XI_DIM + STEP_QUERY_DIM
)  # 71
LANDABILITY_MARGIN_DIM: int = 7

# First 12 hinge joints of the 71-D MuJoCo state s = [root_pos(3), root_quat(4), qj(29), v_w(3), w_b(3), qd(29)].
# Matches G1_JOINT_NAMES[:12] and AMPDiscriminator (src/supermimic/policy/amp.py).
LEG_QPOS_SLICE: slice = slice(7, 19)
LEG_QVEL_SLICE: slice = slice(42, 54)
G1_LEG_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

# Exact match to supermimic.world_model.state_spec.OMNI_XI_OFFSET[:6] / OMNI_XI_SCALE[:6]:
# [mu_slide_L, mu_slide_R, mu_torsion_L, mu_torsion_R, solref_tc, roughness_amp]
CONTACT_XI_OFFSET: tuple[float, ...] = (0.75, 0.75, 0.02, 0.02, 0.022, 0.004)
CONTACT_XI_SCALE: tuple[float, ...] = (0.50, 0.50, 0.015, 0.015, 0.010, 0.004)

_TD_PHI_EPS: float = 1.0e-6
_MIN_TARGET_PHI: float = 1.0e-4
_MID_PHI_DRIFT_EPS: float = 1.0e-6
_MID_PHI_DRIFT_PER_TICK: float = 6.0e-8  # >= 0.5 ulp(1.0) in float32 (2^-24)
_P1_CHANGE_SQ_EPS: float = 1.0e-10
_PSI1_CHANGE_EPS: float = 1.0e-5
_STATE_DICT_VERSION: int = 2
_V2_PROVENANCE_FIELDS: tuple[str, ...] = ("cmd_source_u1", "cmd_source_u2", "env_bucket")

_CONST_CACHE: dict[tuple[str, torch.device, torch.dtype], torch.Tensor] = {}


def _cached_const(
    name: str,
    values: tuple[float, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    key = (name, device, dtype)
    t = _CONST_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False):
            t = torch.tensor(values, device=device, dtype=dtype)
        _CONST_CACHE[key] = t
        if t.device != device:
            _CONST_CACHE[(name, t.device, dtype)] = t
    return t


# ---------------------------------------------------------------------------
# Pure-PyTorch SE(2) / Quaternion / Contact-Context Helpers (zero mjlab)
# ---------------------------------------------------------------------------


def _quat_normalize(q_wxyz: torch.Tensor) -> torch.Tensor:
    return q_wxyz / q_wxyz.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)


def _quat_apply(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) ``v`` by unit quaternion(s) ``q_wxyz = (w, x, y, z)``."""
    w = q_wxyz[..., 0:1]
    u = q_wxyz[..., 1:4]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def _projected_gravity(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Gravity unit vector ``(0, 0, -1)`` expressed in body frame (upright -> ``[0, 0, -1]``)."""
    q = _quat_normalize(q_wxyz)
    w, x, y, z = q.unbind(-1)
    gx = 2.0 * (w * y - x * z)
    gy = -2.0 * (y * z + w * x)
    gz = 2.0 * (x * x + y * y) - 1.0
    return torch.stack([gx, gy, gz], dim=-1)


def tilt_rad_from_quat(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Pelvis tilt angle in radians ``acos(clamp(-proj_grav_z, -1, 1))`` (upright -> ``0.0``)."""
    q = _quat_normalize(q_wxyz)
    x = q[..., 1]
    y = q[..., 2]
    neg_gz = 1.0 - 2.0 * (x * x + y * y)
    return torch.acos(neg_gz.clamp(-1.0, 1.0))


def _heading_cos_sin_yaw(q_wxyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Heading ``(cos(psi), sin(psi), psi)`` matching ``rotations.heading_yaw`` / ``planner.types.heading_yaw_np``."""
    q = _quat_normalize(q_wxyz)
    w, x, y, z = q.unbind(-1)
    s = 2.0 * (w * z + x * y)
    c = 1.0 - 2.0 * (y * y + z * z)
    inv_norm = torch.rsqrt(c * c + s * s + 1.0e-8)
    return c * inv_norm, s * inv_norm, torch.atan2(s, c)


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _rot2d_inv(cos_ref: torch.Tensor, sin_ref: torch.Tensor, v_xy: torch.Tensor) -> torch.Tensor:
    """Rotate 2D vector(s) into heading frame ``R_z(-psi_ref) @ v_xy``."""
    vx = cos_ref * v_xy[..., 0] + sin_ref * v_xy[..., 1]
    vy = -sin_ref * v_xy[..., 0] + cos_ref * v_xy[..., 1]
    return torch.stack([vx, vy], dim=-1)


def _rot3d_inv(cos_ref: torch.Tensor, sin_ref: torch.Tensor, v_xyz: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) into gravity-leveled heading frame ``R_z(-psi_ref) @ v_xyz``."""
    vx = cos_ref * v_xyz[..., 0] + sin_ref * v_xyz[..., 1]
    vy = -sin_ref * v_xyz[..., 0] + cos_ref * v_xyz[..., 1]
    return torch.stack([vx, vy, v_xyz[..., 2]], dim=-1)


def normalize_contact_xi(xi: torch.Tensor) -> torch.Tensor:
    """Normalize first 6 contact/tribology terms of ``xi`` matching ``StateSpec.normalize_xi(xi)[..., :6]``.

    Args:
        xi: Raw simulator context tensor ``(..., >=6)`` (e.g. 41-D omni/footstep ``xi`` or raw 6-D slice).

    Returns:
        Normalized ``(..., 6)`` tensor for
        ``[mu_slide_L, mu_slide_R, mu_torsion_L, mu_torsion_R, solref_tc, roughness_amp]``.
    """
    if xi.shape[-1] < CONTACT_XI_DIM:
        raise ValueError(f"expected xi trailing dim >= {CONTACT_XI_DIM}, got {tuple(xi.shape)}")
    x6 = xi[..., :CONTACT_XI_DIM]
    off = _cached_const("xi_off", CONTACT_XI_OFFSET, x6.device, x6.dtype)
    scale = _cached_const("xi_scale", CONTACT_XI_SCALE, x6.device, x6.dtype)
    return (x6 - off) / scale


def compute_target_capture_point_xy(
    mode: torch.Tensor,
    p0_w: torch.Tensor,
    p1_w: torch.Tensor,
    p2_w: torch.Tensor,
    stop_flag_2: torch.Tensor,
    t2_dur: torch.Tensor,
    omega_0: float = G1_OMEGA_0,
    stop_flag_1: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-PyTorch ideal end-of-step 2D Capture Point ``p_cap_xy*`` in origin-free world frame.

    Bit-exact mirror of ``supermimic.envs.footstep_sampler.compute_target_capture_point_xy`` without
    importing ``mjlab``. In ``DS-stop`` or during a closing stop step (``stop_flag_1 > 0.5``), targets
    the exact double-support midpoint ``0.5 * (p0_w[..., :2] + p1_w[..., :2])``.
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


def sole_kinematics_from_ankles(
    pos_l: torch.Tensor,
    quat_l: torch.Tensor,
    pos_r: torch.Tensor,
    quat_r: torch.Tensor,
    lin_vel_l: torch.Tensor | None = None,
    ang_vel_l: torch.Tensor | None = None,
    lin_vel_r: torch.Tensor | None = None,
    ang_vel_r: torch.Tensor | None = None,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]:
    """Compute sole-center poses and lever-arm transported linear velocities from ``ankle_roll_link`` kinematics.

    Returns:
        ``(sole_poses, sole_vels)`` where ``sole_poses = (p_l, psi_l, p_r, psi_r)`` and
        ``sole_vels = (v_l, v_r)`` in the same origin-free world frame as ``pos_l``/``pos_r``.
    """
    ql = _quat_normalize(quat_l)
    qr = _quat_normalize(quat_r)
    off = _cached_const("sole_off", SOLE_CENTER_OFFSET, pos_l.device, pos_l.dtype)
    off_exp = off.reshape(*(1,) * (pos_l.dim() - 1), 3).expand_as(pos_l)
    rl_w = _quat_apply(ql, off_exp)
    rr_w = _quat_apply(qr, off_exp)
    p_l = pos_l + rl_w
    p_r = pos_r + rr_w
    _, _, psi_l = _heading_cos_sin_yaw(ql)
    _, _, psi_r = _heading_cos_sin_yaw(qr)
    if lin_vel_l is not None and lin_vel_r is not None:
        v_l = lin_vel_l if ang_vel_l is None else (lin_vel_l + torch.cross(ang_vel_l, rl_w, dim=-1))
        v_r = lin_vel_r if ang_vel_r is None else (lin_vel_r + torch.cross(ang_vel_r, rr_w, dim=-1))
    else:
        v_l = torch.zeros_like(p_l)
        v_r = torch.zeros_like(p_r)
    return (p_l, psi_l, p_r, psi_r), (v_l, v_r)


def build_landability_snapshot(
    state: torch.Tensor,
    mode: torch.Tensor,
    phi: torch.Tensor,
    t1_dur: torch.Tensor,
    p1_w: torch.Tensor,
    psi1_w: torch.Tensor,
    sole_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    sole_vels: tuple[torch.Tensor, torch.Tensor] | None = None,
    xi: torch.Tensor | None = None,
    xi_normalized: bool = False,
    stop_flag_1: torch.Tensor | None = None,
    p2_w: torch.Tensor | None = None,
    psi2_w: torch.Tensor | None = None,
    stop_flag_2: torch.Tensor | None = None,
    has_u2: torch.Tensor | None = None,
    omega_0: float = G1_OMEGA_0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the 71-D onboard-observable ``LandabilityHead`` query ingredients (spec §5.2.5).

    Args:
        state: ``(..., 71)`` origin-free MuJoCo state ``[p(3), q_wxyz(4), qj(29), v_w(3), w_b(3), qd(29)]``.
        mode: ``(...,)`` integer gait mode (``0=L_swing, 1=R_swing, 2=DS_stop``).
        phi: ``(...,)`` step phase in ``[0, 1]``.
        t1_dur: ``(...,)`` active step duration in seconds.
        p1_w: ``(..., 3)`` active swing-foot target sole position (origin-free world).
        psi1_w: ``(...,)`` active swing-foot target heading yaw (rad).
        sole_poses: ``(p_l, psi_l, p_r, psi_r)`` live origin-free world sole poses.
        sole_vels: Optional ``(v_l, v_r)`` live lever-arm transported sole linear velocities (defaults to 0).
        xi: Optional simulator context ``(..., >=6)`` (normalized via :func:`normalize_contact_xi` unless
            ``xi_normalized=True``; defaults to zeros).
        xi_normalized: If ``True``, ``xi[..., :6]`` is assumed already normalized.
        stop_flag_1: Optional ``(...,)`` closing-stop flag for ``u_1`` (defaults to ``(mode == DS_STOP)``).
        p2_w: Optional ``(..., 3)`` lookahead step ``u_2`` sole target position (origin-free world).
        psi2_w: Optional ``(...,)`` lookahead step ``u_2`` heading yaw (rad).
        stop_flag_2: Optional ``(...,)`` closing-stop flag for ``u_2``. Canonicalized to ``1.0``
            whenever ``has_u2 == 0`` (including when ``p2_w`` or ``psi2_w`` is omitted).
        has_u2: Optional ``(...,)`` float/bool mask overriding lookahead availability. When ``None``,
            set to ``1.0`` iff ``p2_w`` and ``psi2_w`` are supplied and ``stop_flag_1 <= 0.5`` (and not DS).
        omega_0: LIPM natural frequency ``sqrt(g / z_c)`` (default :data:`G1_OMEGA_0`).

    Returns:
        Tuple ``(obs_state_core (..., 29), q_legs (..., 12), dq_legs (..., 12), xi_contact (..., 6), query (..., 12))``.
    """
    dtype = torch.float32
    dev = state.device
    s = state.to(dtype=dtype)
    lead = s.shape[:-1]

    p_l, psi_l, p_r, psi_r = (t.to(device=dev, dtype=dtype) for t in sole_poses)
    if sole_vels is not None:
        v_l = sole_vels[0].to(device=dev, dtype=dtype)
        v_r = sole_vels[1].to(device=dev, dtype=dtype)
    else:
        v_l = torch.zeros_like(p_l)
        v_r = torch.zeros_like(p_r)

    mode_l = mode.to(device=dev, dtype=torch.long)
    is_l_sw = mode_l == MODE_LEFT_SWING
    is_ds = mode_l == MODE_DS_STOP
    e_mode = F.one_hot(mode_l.clamp(0, 2), num_classes=3).to(dtype=dtype)

    phi_f = phi.to(device=dev, dtype=dtype)
    t1_f = t1_dur.to(device=dev, dtype=dtype)
    phi_eff = torch.where(is_ds, torch.ones_like(phi_f), phi_f.clamp(0.0, 1.0))
    t_rem = torch.where(is_ds, torch.zeros_like(phi_f), (1.0 - phi_eff) * t1_f.clamp(min=G1_STEP_T_MIN))
    timing = torch.stack([torch.sin(math.pi * phi_eff), torch.cos(math.pi * phi_eff), t_rem], dim=-1)

    p_st = torch.where(is_l_sw.unsqueeze(-1), p_r, p_l)
    psi_st = torch.where(is_l_sw, psi_r, psi_l)
    p_sw = torch.where(is_l_sw.unsqueeze(-1), p_l, p_r)
    psi_sw = torch.where(is_l_sw, psi_l, psi_r)
    v_sw = torch.where(is_l_sw.unsqueeze(-1), v_l, v_r)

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

    p_pel_w = s[..., 0:3]
    q_pel_w = s[..., 3:7]
    v_pel_w = s[..., 36:39]
    ang_vel_b = s[..., 39:42]

    p_pel_loc = _rot3d_inv(c_st, s_st, p_pel_w - p_st)
    c_pel, s_pel, _ = _heading_cos_sin_yaw(q_pel_w)
    pel_pose = torch.cat(
        [
            p_pel_loc,
            (c_pel * c_st + s_pel * s_st).unsqueeze(-1),
            (s_pel * c_st - c_pel * s_st).unsqueeze(-1),
        ],
        dim=-1,
    )
    v_com_xy = _rot2d_inv(c_st, s_st, v_pel_w[..., 0:2])
    inv_omega = 1.0 / float(omega_0)
    xi_dcm_xy = p_pel_loc[..., 0:2] + v_com_xy * inv_omega
    proj_grav = _projected_gravity(q_pel_w)

    obs_state_core = torch.cat(
        [e_mode, timing, sw_pose, sw_vel, pel_pose, v_com_xy, xi_dcm_xy, proj_grav, ang_vel_b],
        dim=-1,
    )

    q_legs = s[..., LEG_QPOS_SLICE]
    dq_legs = s[..., LEG_QVEL_SLICE]

    if xi is None:
        xi_contact = torch.zeros((*lead, CONTACT_XI_DIM), device=dev, dtype=dtype)
    else:
        xi_f = xi.to(device=dev, dtype=dtype)
        xi_contact = xi_f[..., :CONTACT_XI_DIM] if xi_normalized else normalize_contact_xi(xi_f)

    p1_f = p1_w.to(device=dev, dtype=dtype)
    psi1_f = psi1_w.to(device=dev, dtype=dtype)
    dp1_xy = _rot2d_inv(c_st, s_st, p1_f[..., 0:2] - p_st[..., 0:2])
    c1, s1 = torch.cos(psi1_f), torch.sin(psi1_f)
    u1 = torch.cat(
        [
            dp1_xy,
            (c1 * c_st + s1 * s_st).unsqueeze(-1),
            (s1 * c_st - c1 * s_st).unsqueeze(-1),
        ],
        dim=-1,
    )
    sf1 = (
        is_ds.to(dtype=dtype)
        if stop_flag_1 is None
        else stop_flag_1.to(device=dev, dtype=dtype)
    )
    has_p2 = (p2_w is not None) and (psi2_w is not None)
    if has_u2 is not None:
        hu2_mask = has_u2.to(device=dev, dtype=torch.bool) if has_u2.dtype == torch.bool else (has_u2.to(device=dev) > 0.5)
        if not has_p2:
            hu2_mask = torch.zeros_like(hu2_mask)
    elif has_p2:
        hu2_mask = (~is_ds) & (sf1 <= 0.5)
    else:
        hu2_mask = torch.zeros(lead, device=dev, dtype=torch.bool)
    hu2 = hu2_mask.to(dtype=dtype)

    if has_p2:
        assert p2_w is not None and psi2_w is not None
        p2_f = p2_w.to(device=dev, dtype=dtype)
        psi2_f = psi2_w.to(device=dev, dtype=dtype)
        dp2_xy = _rot2d_inv(c1, s1, p2_f[..., 0:2] - p1_f[..., 0:2])
        c2, s2 = torch.cos(psi2_f), torch.sin(psi2_f)
        u2_raw = torch.cat(
            [
                dp2_xy,
                (c2 * c1 + s2 * s1).unsqueeze(-1),
                (s2 * c1 - c2 * s1).unsqueeze(-1),
            ],
            dim=-1,
        )
        u2 = torch.where(hu2_mask.unsqueeze(-1), u2_raw, torch.zeros_like(u2_raw))
        sf2_raw = sf1 if stop_flag_2 is None else stop_flag_2.to(device=dev, dtype=dtype)
        sf2 = torch.where(hu2_mask, sf2_raw, torch.ones_like(sf2_raw))
    else:
        u2 = torch.zeros((*lead, 4), device=dev, dtype=dtype)
        sf2 = torch.ones(lead, device=dev, dtype=dtype)

    query = torch.cat(
        [
            u1,
            t1_f.unsqueeze(-1),
            sf1.unsqueeze(-1),
            u2,
            sf2.unsqueeze(-1),
            hu2.unsqueeze(-1),
        ],
        dim=-1,
    )
    return obs_state_core, q_legs, dq_legs, xi_contact, query


# ---------------------------------------------------------------------------
# Feasibility Thresholds & Batch Container (Decision E1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StepOutcomeThresholds:
    """Default E1 single-step ``feasible`` label thresholds (real-robot aligned)."""

    max_peak_tilt_rad: float = math.radians(18.0)  # 2 deg margin below 20 deg real-robot cutoff
    max_e_land_xy_m: float = 0.05
    max_e_land_yaw_rad: float = 0.15
    max_slip_m: float = 0.04
    max_torque_ratio: float = 0.95

    def to_dict(self) -> dict[str, float]:
        return {
            "max_peak_tilt_rad": float(self.max_peak_tilt_rad),
            "max_e_land_xy_m": float(self.max_e_land_xy_m),
            "max_e_land_yaw_rad": float(self.max_e_land_yaw_rad),
            "max_slip_m": float(self.max_slip_m),
            "max_torque_ratio": float(self.max_torque_ratio),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StepOutcomeThresholds:
        return cls(
            max_peak_tilt_rad=float(d.get("max_peak_tilt_rad", cls.max_peak_tilt_rad)),
            max_e_land_xy_m=float(d.get("max_e_land_xy_m", cls.max_e_land_xy_m)),
            max_e_land_yaw_rad=float(d.get("max_e_land_yaw_rad", cls.max_e_land_yaw_rad)),
            max_slip_m=float(d.get("max_slip_m", cls.max_slip_m)),
            max_torque_ratio=float(d.get("max_torque_ratio", cls.max_torque_ratio)),
        )


DEFAULT_STEP_OUTCOME_THRESHOLDS = StepOutcomeThresholds()


def compute_step_feasible(
    fell: torch.Tensor,
    peak_tilt: torch.Tensor,
    e_land_xy: torch.Tensor,
    e_land_yaw: torch.Tensor,
    max_slip: torch.Tensor,
    max_torque_ratio: torch.Tensor,
    thresholds: StepOutcomeThresholds = DEFAULT_STEP_OUTCOME_THRESHOLDS,
) -> torch.Tensor:
    """Compute boolean ``feasible`` mask per Decision E1 thresholds."""
    fell_b = fell if fell.dtype == torch.bool else (fell > 0.5)
    return (
        (~fell_b)
        & (peak_tilt <= float(thresholds.max_peak_tilt_rad))
        & (e_land_xy <= float(thresholds.max_e_land_xy_m))
        & (e_land_yaw <= float(thresholds.max_e_land_yaw_rad))
        & (max_slip <= float(thresholds.max_slip_m))
        & (max_torque_ratio <= float(thresholds.max_torque_ratio))
    )


@dataclass
class StepOutcomeBatch:
    """Mini-batch sampled from :class:`StepOutcomeBuffer` for ``LandabilityHead`` training/eval."""

    obs_state_core: torch.Tensor  # (B, 29) float32 in F_stance
    q_legs: torch.Tensor  # (B, 12) float32 raw leg joint pos (rad)
    dq_legs: torch.Tensor  # (B, 12) float32 raw leg joint vel (rad/s)
    xi_contact: torch.Tensor  # (B, 6) float32 normalized xi[0:6]
    query: torch.Tensor  # (B, 12) float32 [u1(4), t1_dur(1), stop_1(1), u2(4), stop_2(1), has_u2(1)]
    mode: torch.Tensor  # (B,) int64 (0=L_swing, 1=R_swing)
    phi: torch.Tensor  # (B,) float32 snapshot phase
    is_mid_swing: torch.Tensor  # (B,) bool whether mid-swing snapshot was selected
    mid_valid: torch.Tensor  # (B,) bool whether source row has a valid mid-swing snapshot
    snap_contacts: torch.Tensor  # (B, 2) float32 [c_L, c_R] at the selected snapshot
    start_contacts: torch.Tensor  # (B, 2) float32 [c_L, c_R] at step start
    mid_contacts: torch.Tensor  # (B, 2) float32 [c_L, c_R] at mid-swing snapshot (0 if ~mid_valid)
    end_contacts: torch.Tensor  # (B, 2) float32 [c_L, c_R] at step finalization
    contacts_valid: torch.Tensor  # (B,) bool whether real foot contacts were available for this step
    stance_contact_frac: torch.Tensor  # (B,) float32 in [0, 1] (0 if ~contacts_valid)
    swing_contact_frac: torch.Tensor  # (B,) float32 in [0, 1] (0 if ~contacts_valid)
    e_land_xy: torch.Tensor  # (B,) float32 (m)
    e_land_yaw: torch.Tensor  # (B,) float32 (rad)
    e_dcm: torch.Tensor  # (B,) float32 (m)
    peak_tilt: torch.Tensor  # (B,) float32 (rad)
    max_slip: torch.Tensor  # (B,) float32 (m)
    max_torque_ratio: torch.Tensor  # (B,) float32
    fell: torch.Tensor  # (B,) bool
    feasible: torch.Tensor  # (B,) bool
    end_phi: torch.Tensor  # (B,) float32 phase at finalization in [0, 1]
    step_ticks: torch.Tensor  # (B,) int32 executed control ticks in this step
    pushed_in_step: torch.Tensor  # (B,) bool
    retargeted_in_step: torch.Tensor  # (B,) bool
    retargeted_before_mid: torch.Tensor  # (B,) bool retarget occurred on/before mid_swing_snap
    retargeted_after_mid: torch.Tensor  # (B,) bool retarget occurred strictly after mid_swing_snap
    cmd_source_u1: torch.Tensor | None = None  # (B,) uint8 command source code for u_1
    cmd_source_u2: torch.Tensor | None = None  # (B,) uint8 command source code for u_2
    env_bucket: torch.Tensor | None = None  # (B,) uint8 env collection bucket ID

    def to_landability_input(self) -> torch.Tensor:
        """Assemble the 71-D ``LandabilityHead`` input tensor ``(B, 71)`` (spec §5.2.5)."""
        return torch.cat(
            [self.obs_state_core, self.q_legs, self.dq_legs, self.xi_contact, self.query],
            dim=-1,
        )

    @property
    def features_71(self) -> torch.Tensor:
        """Alias for :meth:`to_landability_input` returning ``(B, 71)``."""
        return self.to_landability_input()

    def to_target_margins(self) -> torch.Tensor:
        """Assemble the 7-D margin target ``[e_land_xy, e_land_yaw, peak_tilt, max_slip, torque_ratio, e_dcm, fell]``."""
        return torch.stack(
            [
                self.e_land_xy,
                self.e_land_yaw,
                self.peak_tilt,
                self.max_slip,
                self.max_torque_ratio,
                self.e_dcm,
                self.fell.to(dtype=self.e_land_xy.dtype),
            ],
            dim=-1,
        )


# ---------------------------------------------------------------------------
# Pure Real-Sim Zero-Sync Ring Buffer (Decision C3)
# ---------------------------------------------------------------------------

_BUFFER_FIELD_SPECS: tuple[tuple[str, tuple[int, ...], torch.dtype], ...] = (
    # Step-start snapshot (phi == 0 at reset / DS exit / touchdown switch)
    ("start_obs_state_core", (OBS_STATE_CORE_DIM,), torch.float32),
    ("start_q_legs", (LEG_JOINT_DIM,), torch.float32),
    ("start_dq_legs", (LEG_JOINT_DIM,), torch.float32),
    ("start_xi_contact", (CONTACT_XI_DIM,), torch.float32),
    ("start_query", (STEP_QUERY_DIM,), torch.float32),
    ("start_mode", (), torch.int8),
    ("start_phi", (), torch.float32),
    ("start_contacts", (2,), torch.float32),
    # Mid-swing snapshot (random phi in (0, 0.65])
    ("mid_obs_state_core", (OBS_STATE_CORE_DIM,), torch.float32),
    ("mid_q_legs", (LEG_JOINT_DIM,), torch.float32),
    ("mid_dq_legs", (LEG_JOINT_DIM,), torch.float32),
    ("mid_xi_contact", (CONTACT_XI_DIM,), torch.float32),
    ("mid_query", (STEP_QUERY_DIM,), torch.float32),
    ("mid_mode", (), torch.int8),
    ("mid_phi", (), torch.float32),
    ("mid_contacts", (2,), torch.float32),
    ("mid_valid", (), torch.bool),
    ("retargeted_before_mid", (), torch.bool),
    ("retargeted_after_mid", (), torch.bool),
    # Step outcomes at touchdown or episode termination
    ("e_land_xy", (), torch.float32),
    ("e_land_yaw", (), torch.float32),
    ("e_dcm", (), torch.float32),
    ("peak_tilt", (), torch.float32),
    ("max_slip", (), torch.float32),
    ("max_torque_ratio", (), torch.float32),
    ("fell", (), torch.bool),
    ("feasible", (), torch.bool),
    ("end_phi", (), torch.float32),
    ("step_ticks", (), torch.int32),
    ("pushed_in_step", (), torch.bool),
    ("retargeted_in_step", (), torch.bool),
    ("end_contacts", (2,), torch.float32),
    ("contacts_valid", (), torch.bool),
    ("stance_contact_frac", (), torch.float32),
    ("swing_contact_frac", (), torch.float32),
    ("valid", (), torch.bool),
    # Collection provenance tags (v2: +3 B/slot; 255 = unknown / legacy v1)
    ("cmd_source_u1", (), torch.uint8),
    ("cmd_source_u2", (), torch.uint8),
    ("env_bucket", (), torch.uint8),
)


class StepOutcomeBuffer:
    """Device-resident fixed-shape ring buffer for pure real-sim footstep outcomes.

    Backing tensors have leading dimension ``capacity + 1``: slots ``[0, capacity)`` store valid ring
    entries and slot ``capacity`` is an unread dummy sink absorbing masked-out (``False``) writes so
    ``write_masked()`` never triggers GPU->CPU synchronization.
    """

    def __init__(
        self,
        capacity: int,
        device: str | torch.device = "cpu",
        *,
        policy_ckpt_sha: str = "",
        label_source: str = LABEL_SOURCE_REAL_SIM,
        thresholds: StepOutcomeThresholds = DEFAULT_STEP_OUTCOME_THRESHOLDS,
    ) -> None:
        cap = int(capacity)
        if cap < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if label_source != LABEL_SOURCE_REAL_SIM:
            raise ValueError(
                f"StepOutcomeBuffer forbids non-{LABEL_SOURCE_REAL_SIM!r} labels "
                f"(Decision C3 prohibits WM counterfactual labels), got {label_source!r}"
            )
        self.capacity: int = cap
        raw_dev = torch.device(device)
        # 0-D GPU/device int64 ring pointers (updated without CPU sync); canonicalize e.g. 'cuda' -> 'cuda:0'.
        self._ptr = torch.zeros((), dtype=torch.int64, device=raw_dev)
        self.device: torch.device = self._ptr.device
        self.label_source: str = LABEL_SOURCE_REAL_SIM
        self.policy_ckpt_sha: str = str(policy_ckpt_sha)
        self.thresholds: StepOutcomeThresholds = (
            StepOutcomeThresholds.from_dict(thresholds) if isinstance(thresholds, dict) else thresholds
        )

        self._total_written = torch.zeros((), dtype=torch.int64, device=self.device)
        self._sink_idx = torch.tensor(cap, dtype=torch.int64, device=self.device)

        slots_total = cap + 1
        for name, tail_shape, dtype in _BUFFER_FIELD_SPECS:
            if name in _V2_PROVENANCE_FIELDS:
                t = torch.full(
                    (slots_total, *tail_shape),
                    SRC_UNKNOWN,
                    dtype=dtype,
                    device=self.device,
                )
            else:
                t = torch.zeros((slots_total, *tail_shape), dtype=dtype, device=self.device)
            setattr(self, name, t)

        # Pre-typed attribute hints for static checkers / IDEs.
        self.start_obs_state_core: torch.Tensor
        self.start_q_legs: torch.Tensor
        self.start_dq_legs: torch.Tensor
        self.start_xi_contact: torch.Tensor
        self.start_query: torch.Tensor
        self.start_mode: torch.Tensor
        self.start_phi: torch.Tensor
        self.start_contacts: torch.Tensor
        self.mid_obs_state_core: torch.Tensor
        self.mid_q_legs: torch.Tensor
        self.mid_dq_legs: torch.Tensor
        self.mid_xi_contact: torch.Tensor
        self.mid_query: torch.Tensor
        self.mid_mode: torch.Tensor
        self.mid_phi: torch.Tensor
        self.mid_contacts: torch.Tensor
        self.mid_valid: torch.Tensor
        self.retargeted_before_mid: torch.Tensor
        self.retargeted_after_mid: torch.Tensor
        self.e_land_xy: torch.Tensor
        self.e_land_yaw: torch.Tensor
        self.e_dcm: torch.Tensor
        self.peak_tilt: torch.Tensor
        self.max_slip: torch.Tensor
        self.max_torque_ratio: torch.Tensor
        self.fell: torch.Tensor
        self.feasible: torch.Tensor
        self.end_phi: torch.Tensor
        self.step_ticks: torch.Tensor
        self.pushed_in_step: torch.Tensor
        self.retargeted_in_step: torch.Tensor
        self.end_contacts: torch.Tensor
        self.contacts_valid: torch.Tensor
        self.stance_contact_frac: torch.Tensor
        self.swing_contact_frac: torch.Tensor
        self.valid: torch.Tensor
        self.cmd_source_u1: torch.Tensor
        self.cmd_source_u2: torch.Tensor
        self.env_bucket: torch.Tensor

    # ------------------------------------------------------------------ metadata / counters

    @property
    def ptr_tensor(self) -> torch.Tensor:
        """0-D ``int64`` next-write slot pointer on ``self.device`` (zero sync)."""
        return self._ptr

    @property
    def total_written_tensor(self) -> torch.Tensor:
        """0-D ``int64`` monotonic count of valid rows written on ``self.device`` (zero sync)."""
        return self._total_written

    @property
    def size_tensor(self) -> torch.Tensor:
        """0-D ``int64`` count of valid rows currently stored ``min(total_written, capacity)`` (zero sync)."""
        return self._total_written.clamp(max=self.capacity)

    @property
    def ptr(self) -> int:
        return int(self._ptr.item())

    @property
    def total_written(self) -> int:
        return int(self._total_written.item())

    @property
    def size(self) -> int:
        return int(self.size_tensor.item())

    def __len__(self) -> int:
        return self.size

    def memory_bytes(self) -> int:
        """Exact sum of ``numel() * element_size()`` across all backing tensors (including sink slot & pointers)."""
        total = (
            self._ptr.numel() * self._ptr.element_size()
            + self._total_written.numel() * self._total_written.element_size()
            + self._sink_idx.numel() * self._sink_idx.element_size()
        )
        for name, _, _ in _BUFFER_FIELD_SPECS:
            t: torch.Tensor = getattr(self, name)
            total += t.numel() * t.element_size()
        return int(total)

    @torch.no_grad()
    def clear(self) -> None:
        """Reset validity flags and ring pointers without CPU synchronization."""
        self.valid.zero_()
        self._ptr.zero_()
        self._total_written.zero_()

    # ------------------------------------------------------------------ zero-sync write

    @torch.no_grad()
    def write_masked(
        self,
        valid_mask: torch.Tensor,
        *,
        start_obs_state_core: torch.Tensor,
        start_q_legs: torch.Tensor,
        start_dq_legs: torch.Tensor,
        start_xi_contact: torch.Tensor,
        start_query: torch.Tensor,
        start_mode: torch.Tensor,
        start_phi: torch.Tensor,
        start_contacts: torch.Tensor,
        mid_obs_state_core: torch.Tensor,
        mid_q_legs: torch.Tensor,
        mid_dq_legs: torch.Tensor,
        mid_xi_contact: torch.Tensor,
        mid_query: torch.Tensor,
        mid_mode: torch.Tensor,
        mid_phi: torch.Tensor,
        mid_contacts: torch.Tensor,
        mid_valid: torch.Tensor,
        retargeted_before_mid: torch.Tensor,
        retargeted_after_mid: torch.Tensor,
        e_land_xy: torch.Tensor,
        e_land_yaw: torch.Tensor,
        e_dcm: torch.Tensor,
        peak_tilt: torch.Tensor,
        max_slip: torch.Tensor,
        max_torque_ratio: torch.Tensor,
        fell: torch.Tensor,
        end_phi: torch.Tensor,
        step_ticks: torch.Tensor,
        pushed_in_step: torch.Tensor,
        retargeted_in_step: torch.Tensor,
        end_contacts: torch.Tensor,
        contacts_valid: torch.Tensor,
        stance_contact_frac: torch.Tensor,
        swing_contact_frac: torch.Tensor,
        feasible: torch.Tensor | None = None,
        cmd_source_u1: torch.Tensor | None = None,
        cmd_source_u2: torch.Tensor | None = None,
        env_bucket: torch.Tensor | None = None,
    ) -> None:
        """Append rows where ``valid_mask`` is ``True`` into the ring with **zero GPU->CPU sync**.

        When ``valid_mask.sum() > capacity`` (e.g. small unit-test buffers where ``capacity < num_envs``),
        only the **latest** ``capacity`` ``True`` entries are kept so every kept write lands in a strictly
        unique slot in ``[0, capacity)`` in exact chronological ring order. All non-kept entries scatter
        into the unread dummy sink slot ``capacity``.
        """
        if valid_mask.ndim != 1:
            raise ValueError(f"valid_mask must be 1-D (N,), got shape {tuple(valid_mask.shape)}")
        n = valid_mask.shape[0]
        if n == 0:
            return

        dev = self.device
        cap = self.capacity
        m = valid_mask.to(device=dev, dtype=torch.bool)
        csum = torch.cumsum(m.to(dtype=torch.int64), dim=0)
        count = csum[-1]  # 0-D int64 on device (zero sync)
        rank = csum - 1
        keep = m & (rank >= (count - cap))
        slots = torch.where(keep, (self._ptr + rank) % cap, self._sink_idx)

        fell_b = fell.to(device=dev, dtype=torch.bool)
        peak_f = peak_tilt.to(device=dev, dtype=torch.float32)
        exy_f = e_land_xy.to(device=dev, dtype=torch.float32)
        eyaw_f = e_land_yaw.to(device=dev, dtype=torch.float32)
        slip_f = max_slip.to(device=dev, dtype=torch.float32)
        tq_f = max_torque_ratio.to(device=dev, dtype=torch.float32)
        feas_b = (
            compute_step_feasible(fell_b, peak_f, exy_f, eyaw_f, slip_f, tq_f, thresholds=self.thresholds)
            if feasible is None
            else feasible.to(device=dev, dtype=torch.bool)
        )

        self.start_obs_state_core.index_copy_(0, slots, start_obs_state_core.to(device=dev, dtype=torch.float32))
        self.start_q_legs.index_copy_(0, slots, start_q_legs.to(device=dev, dtype=torch.float32))
        self.start_dq_legs.index_copy_(0, slots, start_dq_legs.to(device=dev, dtype=torch.float32))
        self.start_xi_contact.index_copy_(0, slots, start_xi_contact.to(device=dev, dtype=torch.float32))
        self.start_query.index_copy_(0, slots, start_query.to(device=dev, dtype=torch.float32))
        self.start_mode.index_copy_(0, slots, start_mode.to(device=dev, dtype=torch.int8))
        self.start_phi.index_copy_(0, slots, start_phi.to(device=dev, dtype=torch.float32))
        self.start_contacts.index_copy_(0, slots, start_contacts.to(device=dev, dtype=torch.float32))

        self.mid_obs_state_core.index_copy_(0, slots, mid_obs_state_core.to(device=dev, dtype=torch.float32))
        self.mid_q_legs.index_copy_(0, slots, mid_q_legs.to(device=dev, dtype=torch.float32))
        self.mid_dq_legs.index_copy_(0, slots, mid_dq_legs.to(device=dev, dtype=torch.float32))
        self.mid_xi_contact.index_copy_(0, slots, mid_xi_contact.to(device=dev, dtype=torch.float32))
        self.mid_query.index_copy_(0, slots, mid_query.to(device=dev, dtype=torch.float32))
        self.mid_mode.index_copy_(0, slots, mid_mode.to(device=dev, dtype=torch.int8))
        self.mid_phi.index_copy_(0, slots, mid_phi.to(device=dev, dtype=torch.float32))
        self.mid_contacts.index_copy_(0, slots, mid_contacts.to(device=dev, dtype=torch.float32))
        self.mid_valid.index_copy_(0, slots, mid_valid.to(device=dev, dtype=torch.bool))
        self.retargeted_before_mid.index_copy_(0, slots, retargeted_before_mid.to(device=dev, dtype=torch.bool))
        self.retargeted_after_mid.index_copy_(0, slots, retargeted_after_mid.to(device=dev, dtype=torch.bool))

        self.e_land_xy.index_copy_(0, slots, exy_f)
        self.e_land_yaw.index_copy_(0, slots, eyaw_f)
        self.e_dcm.index_copy_(0, slots, e_dcm.to(device=dev, dtype=torch.float32))
        self.peak_tilt.index_copy_(0, slots, peak_f)
        self.max_slip.index_copy_(0, slots, slip_f)
        self.max_torque_ratio.index_copy_(0, slots, tq_f)
        self.fell.index_copy_(0, slots, fell_b)
        self.feasible.index_copy_(0, slots, feas_b)
        self.end_phi.index_copy_(0, slots, end_phi.to(device=dev, dtype=torch.float32))
        self.step_ticks.index_copy_(0, slots, step_ticks.to(device=dev, dtype=torch.int32))
        self.pushed_in_step.index_copy_(0, slots, pushed_in_step.to(device=dev, dtype=torch.bool))
        self.retargeted_in_step.index_copy_(0, slots, retargeted_in_step.to(device=dev, dtype=torch.bool))
        self.end_contacts.index_copy_(0, slots, end_contacts.to(device=dev, dtype=torch.float32))
        self.contacts_valid.index_copy_(0, slots, contacts_valid.to(device=dev, dtype=torch.bool))
        self.stance_contact_frac.index_copy_(0, slots, stance_contact_frac.to(device=dev, dtype=torch.float32))
        self.swing_contact_frac.index_copy_(0, slots, swing_contact_frac.to(device=dev, dtype=torch.float32))
        # All kept entries write True into [0, cap); non-kept write False into unread sink slot cap.
        self.valid.index_copy_(0, slots, keep)
        src_u1_u8 = (
            torch.full((n,), SRC_UNKNOWN, dtype=torch.uint8, device=dev)
            if cmd_source_u1 is None
            else cmd_source_u1.to(device=dev, dtype=torch.uint8)
        )
        src_u2_u8 = (
            torch.full((n,), SRC_UNKNOWN, dtype=torch.uint8, device=dev)
            if cmd_source_u2 is None
            else cmd_source_u2.to(device=dev, dtype=torch.uint8)
        )
        bucket_u8 = (
            torch.full((n,), BUCKET_UNKNOWN, dtype=torch.uint8, device=dev)
            if env_bucket is None
            else env_bucket.to(device=dev, dtype=torch.uint8)
        )
        self.cmd_source_u1.index_copy_(0, slots, src_u1_u8)
        self.cmd_source_u2.index_copy_(0, slots, src_u2_u8)
        self.env_bucket.index_copy_(0, slots, bucket_u8)

        self._ptr.add_(count).remainder_(cap)
        self._total_written.add_(count)

    # ------------------------------------------------------------------ sampling & stats

    def _eligible_mask(self, *, exclude_pushed: bool = True, exclude_retargeted: bool = False) -> torch.Tensor:
        c = self.capacity
        mask = self.valid[:c]
        if exclude_pushed:
            mask = mask & (~self.pushed_in_step[:c])
        if exclude_retargeted:
            mask = mask & (~self.retargeted_in_step[:c])
        return mask

    @torch.no_grad()
    def eligible_count(self, *, exclude_pushed: bool = True, exclude_retargeted: bool = False) -> int:
        return int(self._eligible_mask(exclude_pushed=exclude_pushed, exclude_retargeted=exclude_retargeted).sum().item())

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        *,
        exclude_pushed: bool = True,
        exclude_retargeted: bool = False,
        include_mid_swing: bool = True,
        mid_swing_prob: float = 0.5,
        thresholds: StepOutcomeThresholds | None = None,
        generator: torch.Generator | None = None,
    ) -> StepOutcomeBatch:
        """Uniformly sample ``batch_size`` completed real-sim step outcomes on ``self.device``.

        Note: intended for trainer/eval loops (outside the per-step sim hot path); checks eligible
        count safely before indexing so sampling an empty/all-filtered buffer raises ``RuntimeError``
        instead of launching an invalid device kernel.
        """
        bsz = int(batch_size)
        if bsz < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        msp = float(mid_swing_prob)
        if not (0.0 <= msp <= 1.0):
            raise ValueError(f"mid_swing_prob must be in [0, 1], got {mid_swing_prob}")

        mask = self._eligible_mask(exclude_pushed=exclude_pushed, exclude_retargeted=exclude_retargeted)
        elig = mask.nonzero(as_tuple=False).squeeze(-1)
        n_avail = int(elig.shape[0])
        if n_avail == 0:
            raise RuntimeError(
                "StepOutcomeBuffer has no eligible outcomes to sample "
                f"(size={self.size}, exclude_pushed={exclude_pushed}, exclude_retargeted={exclude_retargeted})"
            )
        pick = torch.randint(0, n_avail, (bsz,), device=self.device, generator=generator)
        idx = elig[pick]

        mid_ok = self.mid_valid[idx]
        if include_mid_swing and msp > 0.0:
            if msp >= 1.0:
                use_mid = mid_ok
            else:
                r = torch.rand(bsz, device=self.device, generator=generator)
                use_mid = mid_ok & (r < msp)
        else:
            use_mid = torch.zeros(bsz, dtype=torch.bool, device=self.device)
        um2 = use_mid.unsqueeze(-1)

        s_contacts = self.start_contacts[idx]
        m_contacts = self.mid_contacts[idx]
        e_land_xy = self.e_land_xy[idx]
        e_land_yaw = self.e_land_yaw[idx]
        peak_tilt = self.peak_tilt[idx]
        max_slip = self.max_slip[idx]
        max_torque_ratio = self.max_torque_ratio[idx]
        fell = self.fell[idx]
        feasible = (
            compute_step_feasible(
                fell, peak_tilt, e_land_xy, e_land_yaw, max_slip, max_torque_ratio, thresholds=thresholds
            )
            if thresholds is not None
            else self.feasible[idx]
        )
        return StepOutcomeBatch(
            obs_state_core=torch.where(um2, self.mid_obs_state_core[idx], self.start_obs_state_core[idx]),
            q_legs=torch.where(um2, self.mid_q_legs[idx], self.start_q_legs[idx]),
            dq_legs=torch.where(um2, self.mid_dq_legs[idx], self.start_dq_legs[idx]),
            xi_contact=torch.where(um2, self.mid_xi_contact[idx], self.start_xi_contact[idx]),
            query=torch.where(um2, self.mid_query[idx], self.start_query[idx]),
            mode=torch.where(use_mid, self.mid_mode[idx], self.start_mode[idx]).to(dtype=torch.long),
            phi=torch.where(use_mid, self.mid_phi[idx], self.start_phi[idx]),
            is_mid_swing=use_mid,
            mid_valid=mid_ok,
            snap_contacts=torch.where(um2, m_contacts, s_contacts),
            start_contacts=s_contacts,
            mid_contacts=m_contacts,
            end_contacts=self.end_contacts[idx],
            contacts_valid=self.contacts_valid[idx],
            stance_contact_frac=self.stance_contact_frac[idx],
            swing_contact_frac=self.swing_contact_frac[idx],
            e_land_xy=e_land_xy,
            e_land_yaw=e_land_yaw,
            e_dcm=self.e_dcm[idx],
            peak_tilt=peak_tilt,
            max_slip=max_slip,
            max_torque_ratio=max_torque_ratio,
            fell=fell,
            feasible=feasible,
            end_phi=self.end_phi[idx],
            step_ticks=self.step_ticks[idx],
            pushed_in_step=self.pushed_in_step[idx],
            retargeted_in_step=self.retargeted_in_step[idx],
            retargeted_before_mid=self.retargeted_before_mid[idx],
            retargeted_after_mid=self.retargeted_after_mid[idx],
            cmd_source_u1=self.cmd_source_u1[idx],
            cmd_source_u2=self.cmd_source_u2[idx],
            env_bucket=self.env_bucket[idx],
        )

    @torch.no_grad()
    def stats(self) -> dict[str, Any]:
        """Offline diagnostic summary of valid outcomes currently stored in the ring."""
        c = self.capacity
        v = self.valid[:c]
        n = int(v.sum().item())
        out: dict[str, Any] = {
            "label_source": self.label_source,
            "policy_ckpt_sha": self.policy_ckpt_sha,
            "capacity": c,
            "size": n,
            "total_written": self.total_written,
            "memory_bytes": self.memory_bytes(),
        }
        if n == 0:
            return out
        idx = v.nonzero(as_tuple=False).squeeze(-1)
        buckets = self.env_bucket[idx]
        src_u1 = self.cmd_source_u1[idx]
        feas_v = self.feasible[idx]
        fell_v = self.fell[idx]

        env_bucket_counts: dict[str, int] = {}
        env_bucket_feasible_rate: dict[str, float] = {}
        env_bucket_fell_rate: dict[str, float] = {}
        for bid, bname in BUCKET_NAMES.items():
            bm = buckets == bid
            cnt = int(bm.sum().item())
            env_bucket_counts[bname] = cnt
            if cnt > 0:
                env_bucket_feasible_rate[bname] = float(feas_v[bm].float().mean().item())
                env_bucket_fell_rate[bname] = float(fell_v[bm].float().mean().item())

        cmd_source_u1_counts: dict[str, int] = {
            sname: int((src_u1 == sid).sum().item()) for sid, sname in SRC_NAMES.items()
        }

        out.update(
            {
                "feasible_rate": float(feas_v.float().mean().item()),
                "fell_rate": float(fell_v.float().mean().item()),
                "pushed_rate": float(self.pushed_in_step[idx].float().mean().item()),
                "retargeted_rate": float(self.retargeted_in_step[idx].float().mean().item()),
                "mid_valid_rate": float(self.mid_valid[idx].float().mean().item()),
                "contacts_valid_rate": float(self.contacts_valid[idx].float().mean().item()),
                "mean_e_land_xy_m": float(self.e_land_xy[idx].mean().item()),
                "mean_e_land_yaw_rad": float(self.e_land_yaw[idx].mean().item()),
                "mean_e_dcm_m": float(self.e_dcm[idx].mean().item()),
                "mean_peak_tilt_rad": float(self.peak_tilt[idx].mean().item()),
                "mean_max_slip_m": float(self.max_slip[idx].mean().item()),
                "mean_max_torque_ratio": float(self.max_torque_ratio[idx].mean().item()),
                "env_bucket_counts": env_bucket_counts,
                "cmd_source_u1_counts": cmd_source_u1_counts,
                "env_bucket_feasible_rate": env_bucket_feasible_rate,
                "env_bucket_fell_rate": env_bucket_fell_rate,
            }
        )
        return out

    # ------------------------------------------------------------------ merge & serialization

    def _ordered_valid_indices(self) -> torch.Tensor:
        """Indices of valid rows in ``[0, capacity)`` ordered oldest -> newest."""
        c = self.capacity
        total = self.total_written
        if total == 0:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        if total >= c:
            p = self.ptr
            order = (torch.arange(c, dtype=torch.int64, device=self.device) + p) % c
        else:
            order = torch.arange(total, dtype=torch.int64, device=self.device)
        return order[self.valid[order]]

    @torch.no_grad()
    def merge(self, other: StepOutcomeBuffer, *, allow_sha_mismatch: bool = False) -> int:
        """Append valid rows of ``other`` into ``self`` (chronological order), enforcing provenance.

        Raises:
            ValueError: If ``other.label_source != "real_sim"`` or if ``policy_ckpt_sha`` differs
                when ``allow_sha_mismatch=False`` (except merging into an empty untagged buffer,
                which adopts ``other.policy_ckpt_sha``).
        """
        if other.label_source != LABEL_SOURCE_REAL_SIM:
            raise ValueError(
                f"Cannot merge buffer with label_source={other.label_source!r}; "
                f"expected {LABEL_SOURCE_REAL_SIM!r}"
            )
        if self.policy_ckpt_sha != other.policy_ckpt_sha:
            if not allow_sha_mismatch:
                if self.size == 0 and self.policy_ckpt_sha == "":
                    self.policy_ckpt_sha = other.policy_ckpt_sha
                elif other.size == 0 and other.policy_ckpt_sha == "":
                    return 0
                else:
                    raise ValueError(
                        "Refusing to merge StepOutcomeBuffers with mismatched policy_ckpt_sha "
                        f"({self.policy_ckpt_sha!r} vs {other.policy_ckpt_sha!r}); "
                        "Decision D2 forbids mixing v2/v3 policy-conditioned labels unless "
                        "allow_sha_mismatch=True."
                    )
            elif self.policy_ckpt_sha == "":
                self.policy_ckpt_sha = other.policy_ckpt_sha

        idx = other._ordered_valid_indices()
        n = int(idx.shape[0])
        if n == 0:
            return 0
        # If other holds more rows than self.capacity, only the latest self.capacity matter.
        if n > self.capacity:
            idx = idx[-self.capacity :]
            n = int(idx.shape[0])
        mask = torch.ones(n, dtype=torch.bool, device=self.device)
        kw: dict[str, torch.Tensor | None] = {}
        for name, _, _ in _BUFFER_FIELD_SPECS:
            if name in ("valid", "feasible"):
                continue
            other_t = getattr(other, name, None)
            kw[name] = None if other_t is None else other_t[idx]
        # Recompute feasible under self.thresholds so mixed threshold configs stay consistent.
        self.write_masked(mask, feasible=None, **kw)  # type: ignore[arg-type]
        return n

    @torch.no_grad()
    def state_dict(self) -> dict[str, Any]:
        """Serialize real slots ``[0, capacity)`` (excluding unread dummy sink) plus provenance metadata."""
        c = self.capacity
        tensors = {name: getattr(self, name)[:c].detach().cpu().clone() for name, _, _ in _BUFFER_FIELD_SPECS}
        return {
            "version": _STATE_DICT_VERSION,
            "label_source": self.label_source,
            "policy_ckpt_sha": self.policy_ckpt_sha,
            "capacity": c,
            "ptr": self.ptr,
            "total_written": self.total_written,
            "thresholds": self.thresholds.to_dict(),
            "tensors": tensors,
        }

    @torch.no_grad()
    def load_state_dict(self, state: dict[str, Any], *, allow_sha_mismatch: bool = False) -> None:
        """Restore buffer state from :meth:`state_dict`, enforcing provenance metadata."""
        src = state.get("label_source")
        if src != LABEL_SOURCE_REAL_SIM:
            raise ValueError(
                f"Cannot load StepOutcomeBuffer with label_source={src!r}; "
                f"Decision C3 requires {LABEL_SOURCE_REAL_SIM!r}"
            )
        incoming_sha = str(state.get("policy_ckpt_sha", ""))
        if self.policy_ckpt_sha != "" and incoming_sha != self.policy_ckpt_sha and not allow_sha_mismatch:
            raise ValueError(
                "Refusing to load StepOutcomeBuffer with mismatched policy_ckpt_sha "
                f"(buffer={self.policy_ckpt_sha!r}, checkpoint={incoming_sha!r}); "
                "pass allow_sha_mismatch=True to override."
            )
        cap = int(state["capacity"])
        if cap != self.capacity:
            raise ValueError(
                f"StepOutcomeBuffer capacity mismatch: buffer has {self.capacity}, checkpoint has {cap}"
            )
        ver = state.get("version", 1)
        if isinstance(ver, bool) or not isinstance(ver, int) or ver not in (1, 2):
            raise ValueError(
                f"Unsupported StepOutcomeBuffer state_dict version={ver!r}; expected 1 or 2"
            )
        tensors = state["tensors"]
        for name, tail_shape, dtype in _BUFFER_FIELD_SPECS:
            dst: torch.Tensor = getattr(self, name)
            if name not in tensors:
                if ver == 1 and name in _V2_PROVENANCE_FIELDS:
                    dst[:cap].fill_(SRC_UNKNOWN)
                    dst[cap].fill_(SRC_UNKNOWN)
                    continue
                raise KeyError(f"Missing tensor {name!r} in StepOutcomeBuffer state_dict")
            t_in = torch.as_tensor(tensors[name])
            expected_shape = (cap, *tail_shape)
            if tuple(t_in.shape) != expected_shape:
                raise ValueError(f"Tensor {name!r} shape mismatch: expected {expected_shape}, got {tuple(t_in.shape)}")
            dst[:cap].copy_(t_in.to(device=self.device, dtype=dtype))
            if name in _V2_PROVENANCE_FIELDS:
                dst[cap].fill_(SRC_UNKNOWN)
            else:
                dst[cap].zero_()

        self._ptr.fill_(int(state["ptr"]) % cap)
        self._total_written.fill_(int(state["total_written"]))
        self.policy_ckpt_sha = incoming_sha
        if "thresholds" in state and isinstance(state["thresholds"], dict):
            self.thresholds = StepOutcomeThresholds.from_dict(state["thresholds"])

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
        device: str | torch.device = "cpu",
    ) -> StepOutcomeBuffer:
        """Construct a new :class:`StepOutcomeBuffer` directly from a serialized ``state_dict``."""
        src = state.get("label_source")
        if src != LABEL_SOURCE_REAL_SIM:
            raise ValueError(
                f"Cannot load StepOutcomeBuffer with label_source={src!r}; "
                f"Decision C3 requires {LABEL_SOURCE_REAL_SIM!r}"
            )
        thr = (
            StepOutcomeThresholds.from_dict(state["thresholds"])
            if isinstance(state.get("thresholds"), dict)
            else DEFAULT_STEP_OUTCOME_THRESHOLDS
        )
        buf = cls(
            capacity=int(state["capacity"]),
            device=device,
            policy_ckpt_sha=str(state.get("policy_ckpt_sha", "")),
            label_source=src,
            thresholds=thr,
        )
        buf.load_state_dict(state)
        return buf


# ---------------------------------------------------------------------------
# Per-Env Zero-Sync Swing-Step Accumulator (Decision C3)
# ---------------------------------------------------------------------------


def _extract_step_source(
    step_source: dict[str, torch.Tensor] | None,
    m: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract ``(u1, u2, bucket)`` ``(m,) uint8`` tensors on ``device`` with 255 fallback (zero sync)."""
    if step_source is None:
        unk_src = torch.full((m,), SRC_UNKNOWN, dtype=torch.uint8, device=device)
        return unk_src, unk_src.clone(), unk_src.clone()

    def _get(key: str, default_val: int) -> torch.Tensor:
        raw = step_source.get(key)
        if raw is None:
            return torch.full((m,), default_val, dtype=torch.uint8, device=device)
        if tuple(raw.shape) != (m,):
            raise ValueError(
                f"step_source[{key!r}] must have shape ({m},), got {tuple(raw.shape)}"
            )
        return raw.to(device=device, dtype=torch.uint8)

    return (
        _get("u1", SRC_UNKNOWN),
        _get("u2", SRC_UNKNOWN),
        _get("bucket", BUCKET_UNKNOWN),
    )


def _extract_plan_fields(
    plan: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[
    torch.Tensor,  # mode (N,) int64
    torch.Tensor,  # p0_w (N, 3) float32
    torch.Tensor,  # p1_w (N, 3) float32
    torch.Tensor,  # psi1_w (N,) float32
    torch.Tensor,  # p2_w (N, 3) float32
    torch.Tensor,  # psi2_w (N,) float32
    torch.Tensor,  # phi (N,) float32
    torch.Tensor,  # t1_dur (N,) float32
    torch.Tensor,  # t2_dur (N,) float32
    torch.Tensor,  # stop_flag_1 (N,) float32
    torch.Tensor,  # stop_flag_2 (N,) float32
    torch.Tensor | None,  # retarget_done (N,) bool or None
    torch.Tensor | None,  # has_u2 (N,) float/bool or None
    bool,  # has_p2
]:
    mode = plan["mode"].to(device=device, dtype=torch.long)
    p0_w = plan["p0_w"].to(device=device, dtype=torch.float32)
    p1_w = plan["p1_w"].to(device=device, dtype=torch.float32)
    psi1_w = plan["psi1_w"].to(device=device, dtype=torch.float32)
    phi = plan["phi"].to(device=device, dtype=torch.float32)
    t1_dur = plan["t1_dur"].to(device=device, dtype=torch.float32)
    sf1_raw = plan.get("stop_flag_1")
    sf1 = (mode == MODE_DS_STOP).to(dtype=torch.float32) if sf1_raw is None else sf1_raw.to(device=device, dtype=torch.float32)

    p2_raw = plan.get("p2_w")
    psi2_raw = plan.get("psi2_w")
    has_p2 = (p2_raw is not None) and (psi2_raw is not None)
    p2_w = p2_raw.to(device=device, dtype=torch.float32) if has_p2 else p1_w
    psi2_w = psi2_raw.to(device=device, dtype=torch.float32) if has_p2 else psi1_w

    t2_raw = plan.get("t2_dur")
    t2_dur = t1_dur if t2_raw is None else t2_raw.to(device=device, dtype=torch.float32)
    sf2_raw = plan.get("stop_flag_2")
    if sf2_raw is None:
        sf2 = sf1 if has_p2 else torch.ones_like(sf1)
    else:
        sf2 = sf2_raw.to(device=device, dtype=torch.float32)
    ret_raw = plan.get("retarget_done")
    ret_done = None if ret_raw is None else ret_raw.to(device=device, dtype=torch.bool)
    has_u2 = plan.get("has_u2")
    return mode, p0_w, p1_w, psi1_w, p2_w, psi2_w, phi, t1_dur, t2_dur, sf1, sf2, ret_done, has_u2, has_p2


class StepOutcomeAccumulator:
    """Per-env real-sim swing-step tracker feeding :class:`StepOutcomeBuffer` with zero GPU->CPU sync.

    Tracks only active swing steps (``mode in {MODE_LEFT_SWING, MODE_RIGHT_SWING}``); ``MODE_DS_STOP``
    ticks are ignored and reset ``active = False``.

    Hook lifecycle matching ``mjlab.envs.manager_based_rl_env.ManagerBasedRlEnv``:
    1. :meth:`reset` on ``record_post_reset(env_ids)``: discards any prior uncommitted step on
       ``env_ids`` (handles partial ``env.reset()`` cleanly) and snapshots fresh swing starts.
    2. :meth:`pre_reset` on ``record_pre_reset(env_ids)``: updates running accumulators with terminal
       ``s_{T+1}``, finalizes active swing steps on ``terminated == True`` (with ``fell = True``,
       eliminating survivor bias across ``root_height`` / ``root_tilt`` / ``footstep_td_miss`` /
       ``undesirable_body_contact``) or on ``time_out`` if touchdown occurred on that exact tick
       (``fell = False``); discards incomplete ``time_out`` steps; marks ``active[env_ids] = False``.
    3. :meth:`step` on ``record_post_step()``: runs branchlessly across all ``num_envs`` masked by
       ``survive_mask = ~env.reset_buf``; updates accumulators, finalizes touchdown switches
       (``phi_prev + dt / max(t1_dur_prev, G1_STEP_T_MIN) >= 1.0 - 1e-6``), captures one random
       mid-swing snapshot at the first surviving tick with ``0 < target_phi <= phi <= mid_swing_phi_max``,
       tracks retarget timing (``retargeted_in_step``, ``retargeted_before_mid``, ``retargeted_after_mid``),
       and initializes fresh swing snapshots on ``cont_step`` / DS exit / push-recovery DS exit.
    """

    def __init__(
        self,
        num_envs: int,
        buffer: StepOutcomeBuffer,
        *,
        dt: float = 0.02,
        omega_0: float = G1_OMEGA_0,
        mid_swing_phi_max: float = G1_RETARGET_PHI_MAX,
        capture_point_fn: Callable[..., torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        e = int(num_envs)
        if e < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        if not (float(dt) > 0.0):
            raise ValueError(f"dt must be > 0, got {dt}")
        if not (0.0 < float(mid_swing_phi_max) <= 1.0):
            raise ValueError(f"mid_swing_phi_max must be in (0, 1], got {mid_swing_phi_max}")

        self.num_envs: int = e
        self.buffer: StepOutcomeBuffer = buffer
        self.device: torch.device = buffer.device
        self.dt: float = float(dt)
        self.omega_0: float = float(omega_0)
        self.mid_swing_phi_max: float = float(mid_swing_phi_max)
        self._capture_point_fn: Callable[..., torch.Tensor] = (
            compute_target_capture_point_xy if capture_point_fn is None else capture_point_fn
        )
        self.generator: torch.Generator | None = generator

        dev = self.device
        # Pre-warm cached small constants on device outside hot path (prevents H2D sync in step).
        _cached_const("xi_off", CONTACT_XI_OFFSET, dev, torch.float32)
        _cached_const("xi_scale", CONTACT_XI_SCALE, dev, torch.float32)
        _cached_const("sole_off", SOLE_CENTER_OFFSET, dev, torch.float32)
        self._zero_f = torch.zeros((), dtype=torch.float32, device=dev)
        self._zero_i32 = torch.zeros((), dtype=torch.int32, device=dev)
        self._zero_i8 = torch.zeros((), dtype=torch.int8, device=dev)
        self._false_b = torch.zeros((), dtype=torch.bool, device=dev)
        self._true_b = torch.ones((), dtype=torch.bool, device=dev)

        # Active step tracking state (E, ...)
        self.active = torch.zeros(e, dtype=torch.bool, device=dev)
        self.step_mode = torch.full((e,), MODE_DS_STOP, dtype=torch.int8, device=dev)
        self.step_p0_w = torch.zeros(e, 3, dtype=torch.float32, device=dev)
        self.step_p1_w = torch.zeros(e, 3, dtype=torch.float32, device=dev)
        self.step_psi1_w = torch.zeros(e, dtype=torch.float32, device=dev)
        self.step_p2_w = torch.zeros(e, 3, dtype=torch.float32, device=dev)
        self.step_psi2_w = torch.zeros(e, dtype=torch.float32, device=dev)
        self.step_phi = torch.zeros(e, dtype=torch.float32, device=dev)
        self.step_t1_dur = torch.full((e,), G1_STEP_T_MIN, dtype=torch.float32, device=dev)
        self.step_t2_dur = torch.full((e,), G1_STEP_T_MIN, dtype=torch.float32, device=dev)
        self.step_stop_flag_1 = torch.zeros(e, dtype=torch.float32, device=dev)
        self.step_stop_flag_2 = torch.zeros(e, dtype=torch.float32, device=dev)
        self.step_retarget_done = torch.zeros(e, dtype=torch.bool, device=dev)
        self.stance_start_xy = torch.zeros(e, 2, dtype=torch.float32, device=dev)

        # Step-start snapshot
        self.start_obs_state_core = torch.zeros(e, OBS_STATE_CORE_DIM, dtype=torch.float32, device=dev)
        self.start_q_legs = torch.zeros(e, LEG_JOINT_DIM, dtype=torch.float32, device=dev)
        self.start_dq_legs = torch.zeros(e, LEG_JOINT_DIM, dtype=torch.float32, device=dev)
        self.start_xi_contact = torch.zeros(e, CONTACT_XI_DIM, dtype=torch.float32, device=dev)
        self.start_query = torch.zeros(e, STEP_QUERY_DIM, dtype=torch.float32, device=dev)
        self.start_mode = torch.zeros(e, dtype=torch.int8, device=dev)
        self.start_phi = torch.zeros(e, dtype=torch.float32, device=dev)
        self.start_contacts = torch.zeros(e, 2, dtype=torch.float32, device=dev)
        self.start_src_u1 = torch.full((e,), SRC_UNKNOWN, dtype=torch.uint8, device=dev)
        self.start_src_u2 = torch.full((e,), SRC_UNKNOWN, dtype=torch.uint8, device=dev)
        self.start_bucket = torch.full((e,), BUCKET_UNKNOWN, dtype=torch.uint8, device=dev)

        # Mid-swing snapshot
        self.target_phi = torch.full((e,), self.mid_swing_phi_max, dtype=torch.float32, device=dev)
        self.mid_captured = torch.zeros(e, dtype=torch.bool, device=dev)
        self.mid_obs_state_core = torch.zeros(e, OBS_STATE_CORE_DIM, dtype=torch.float32, device=dev)
        self.mid_q_legs = torch.zeros(e, LEG_JOINT_DIM, dtype=torch.float32, device=dev)
        self.mid_dq_legs = torch.zeros(e, LEG_JOINT_DIM, dtype=torch.float32, device=dev)
        self.mid_xi_contact = torch.zeros(e, CONTACT_XI_DIM, dtype=torch.float32, device=dev)
        self.mid_query = torch.zeros(e, STEP_QUERY_DIM, dtype=torch.float32, device=dev)
        self.mid_mode = torch.zeros(e, dtype=torch.int8, device=dev)
        self.mid_phi = torch.zeros(e, dtype=torch.float32, device=dev)
        self.mid_contacts = torch.zeros(e, 2, dtype=torch.float32, device=dev)

        # Running in-step accumulators
        self.peak_tilt = torch.zeros(e, dtype=torch.float32, device=dev)
        self.max_slip = torch.zeros(e, dtype=torch.float32, device=dev)
        self.max_torque_ratio = torch.zeros(e, dtype=torch.float32, device=dev)
        self.pushed_in_step = torch.zeros(e, dtype=torch.bool, device=dev)
        self.retargeted_in_step = torch.zeros(e, dtype=torch.bool, device=dev)
        self.retargeted_before_mid = torch.zeros(e, dtype=torch.bool, device=dev)
        self.retargeted_after_mid = torch.zeros(e, dtype=torch.bool, device=dev)
        self.step_ticks = torch.zeros(e, dtype=torch.int32, device=dev)
        self.stance_contact_sum = torch.zeros(e, dtype=torch.float32, device=dev)
        self.swing_contact_sum = torch.zeros(e, dtype=torch.float32, device=dev)
        self.contacts_valid = torch.zeros(e, dtype=torch.bool, device=dev)

    def _sample_target_phi(self, start_phi: torch.Tensor, t1_dur: torch.Tensor, dt_f: float) -> torch.Tensor:
        """Sample per-env ``target_phi`` uniformly over reachable discrete ticks in ``(start_phi, mid_swing_phi_max]``.

        Draws ``k ~ Uniform({1, ..., k_max})`` where ``k_max`` is the largest discrete phase step
        remaining ``<= mid_swing_phi_max`` after guarding repeated fp32 ``phi + dphi`` accumulation
        drift, and places ``target_phi`` at the tick midpoint ``start_phi + (k - 0.5) * dphi`` so
        tick ``k`` (and never tick ``k - 1``) triggers ``nphi >= target_phi`` despite fp32 rounding.
        When no discrete tick fits (``k_max == 0``), returns ``mid_swing_phi_max`` so only an exact
        landing on ``mid_swing_phi_max`` captures and otherwise the step falls back cleanly to its
        start snapshot (``mid_valid=False``).
        """
        hi = self.mid_swing_phi_max
        s0 = start_phi.clamp(min=0.0)
        dphi = dt_f / t1_dur.clamp(min=G1_STEP_T_MIN)
        k_est = (hi - s0).clamp(min=0.0) / dphi
        drift_margin = _MID_PHI_DRIFT_EPS + k_est * _MID_PHI_DRIFT_PER_TICK
        k_max = torch.floor(((hi - drift_margin - s0) / dphi).clamp(min=0.0))
        has_tick = k_max >= 1.0
        k_safe = k_max.clamp(min=1.0)
        u = torch.rand(t1_dur.shape, device=self.device, dtype=torch.float32, generator=self.generator)
        k = torch.minimum(torch.floor(u * k_safe) + 1.0, k_safe)
        tgt_tick = (s0 + (k - 0.5) * dphi).clamp(min=_MIN_TARGET_PHI, max=hi)
        return torch.where(has_tick, tgt_tick, torch.full_like(s0, hi))

    @torch.no_grad()
    def clear(self, env_ids: torch.Tensor | None = None) -> None:
        """Discard active uncommitted step state without writing to the buffer (zero sync)."""
        if env_ids is None:
            self.active.zero_()
            self.mid_captured.zero_()
            self.peak_tilt.zero_()
            self.max_slip.zero_()
            self.max_torque_ratio.zero_()
            self.pushed_in_step.zero_()
            self.retargeted_in_step.zero_()
            self.retargeted_before_mid.zero_()
            self.retargeted_after_mid.zero_()
            self.step_ticks.zero_()
            self.stance_contact_sum.zero_()
            self.swing_contact_sum.zero_()
            self.contacts_valid.zero_()
            self.start_src_u1.fill_(SRC_UNKNOWN)
            self.start_src_u2.fill_(SRC_UNKNOWN)
            self.start_bucket.fill_(BUCKET_UNKNOWN)
            return
        ids = env_ids.to(device=self.device, dtype=torch.long)
        if ids.shape[0] == 0:
            return
        self.active.index_fill_(0, ids, False)
        self.mid_captured.index_fill_(0, ids, False)
        self.peak_tilt.index_fill_(0, ids, 0.0)
        self.max_slip.index_fill_(0, ids, 0.0)
        self.max_torque_ratio.index_fill_(0, ids, 0.0)
        self.pushed_in_step.index_fill_(0, ids, False)
        self.retargeted_in_step.index_fill_(0, ids, False)
        self.retargeted_before_mid.index_fill_(0, ids, False)
        self.retargeted_after_mid.index_fill_(0, ids, False)
        self.step_ticks.index_fill_(0, ids, 0)
        self.stance_contact_sum.index_fill_(0, ids, 0.0)
        self.swing_contact_sum.index_fill_(0, ids, 0.0)
        self.contacts_valid.index_fill_(0, ids, False)
        self.start_src_u1.index_fill_(0, ids, SRC_UNKNOWN)
        self.start_src_u2.index_fill_(0, ids, SRC_UNKNOWN)
        self.start_bucket.index_fill_(0, ids, BUCKET_UNKNOWN)

    @torch.no_grad()
    def reset(
        self,
        env_ids: torch.Tensor | None,
        state: torch.Tensor,
        plan: dict[str, torch.Tensor],
        *,
        sole_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        sole_vels: tuple[torch.Tensor, torch.Tensor] | None = None,
        xi: torch.Tensor | None = None,
        xi_normalized: bool = False,
        foot_contacts: torch.Tensor | None = None,
        dt: float | None = None,
        step_source: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """Initialize accumulator on post-reset envs (``env_ids=None`` resets all ``num_envs``).

        All tensor inputs must have leading dimension ``M = num_envs`` (when ``env_ids is None``) or
        ``M = env_ids.shape[0]`` (already sliced to ``env_ids``). Any prior uncommitted swing step on
        ``env_ids`` is discarded without writing to :attr:`buffer`.
        """
        dev = self.device
        dt_f = self.dt if dt is None else float(dt)
        if env_ids is not None:
            ids = env_ids.to(device=dev, dtype=torch.long)
            m = ids.shape[0]
            if m == 0:
                return
            if state.shape[0] != m:
                raise ValueError(f"state leading dim {state.shape[0]} must match env_ids length {m}")
        else:
            ids = None
            m = self.num_envs
            if state.shape[0] != m:
                raise ValueError(f"state leading dim {state.shape[0]} must match num_envs {m}")

        mode, p0_w, p1_w, psi1_w, p2_w, psi2_w, phi, t1_dur, t2_dur, sf1, sf2, ret_done, has_u2, has_p2 = (
            _extract_plan_fields(plan, dev)
        )
        is_swing = mode != MODE_DS_STOP
        is_l_sw = mode == MODE_LEFT_SWING

        p_l, psi_l, p_r, psi_r = (t.to(device=dev, dtype=torch.float32) for t in sole_poses)
        p_st_xy = torch.where(is_l_sw.unsqueeze(-1), p_r[:, 0:2], p_l[:, 0:2])

        obs_core, q_legs, dq_legs, xi_c, query = build_landability_snapshot(
            state.to(device=dev, dtype=torch.float32),
            mode,
            phi,
            t1_dur,
            p1_w,
            psi1_w,
            (p_l, psi_l, p_r, psi_r),
            sole_vels=sole_vels,
            xi=xi,
            xi_normalized=xi_normalized,
            stop_flag_1=sf1,
            p2_w=p2_w if has_p2 else None,
            psi2_w=psi2_w if has_p2 else None,
            stop_flag_2=sf2,
            has_u2=has_u2,
            omega_0=self.omega_0,
        )
        has_fc = foot_contacts is not None
        fc_f = (
            foot_contacts.to(device=dev, dtype=torch.float32)
            if has_fc
            else torch.zeros((m, 2), dtype=torch.float32, device=dev)
        )
        c_valid = is_swing if has_fc else torch.zeros(m, dtype=torch.bool, device=dev)
        ret_b = torch.zeros(m, dtype=torch.bool, device=dev) if ret_done is None else ret_done
        tgt_phi = self._sample_target_phi(phi, t1_dur, dt_f)
        mode_i8 = mode.to(dtype=torch.int8)
        src_u1, src_u2, src_bucket = _extract_step_source(step_source, m, dev)

        if ids is None:
            self.active.copy_(is_swing)
            self.step_mode.copy_(mode_i8)
            self.step_p0_w.copy_(p0_w)
            self.step_p1_w.copy_(p1_w)
            self.step_psi1_w.copy_(psi1_w)
            self.step_p2_w.copy_(p2_w)
            self.step_psi2_w.copy_(psi2_w)
            self.step_phi.copy_(phi)
            self.step_t1_dur.copy_(t1_dur)
            self.step_t2_dur.copy_(t2_dur)
            self.step_stop_flag_1.copy_(sf1)
            self.step_stop_flag_2.copy_(sf2)
            self.step_retarget_done.copy_(ret_b)
            self.stance_start_xy.copy_(p_st_xy)

            self.start_obs_state_core.copy_(obs_core)
            self.start_q_legs.copy_(q_legs)
            self.start_dq_legs.copy_(dq_legs)
            self.start_xi_contact.copy_(xi_c)
            self.start_query.copy_(query)
            self.start_mode.copy_(mode_i8)
            self.start_phi.copy_(phi)
            self.start_contacts.copy_(fc_f)
            self.start_src_u1.copy_(src_u1)
            self.start_src_u2.copy_(src_u2)
            self.start_bucket.copy_(src_bucket)

            self.target_phi.copy_(tgt_phi)
            self.mid_captured.zero_()
            self.mid_obs_state_core.zero_()
            self.mid_q_legs.zero_()
            self.mid_dq_legs.zero_()
            self.mid_xi_contact.zero_()
            self.mid_query.zero_()
            self.mid_mode.zero_()
            self.mid_phi.zero_()
            self.mid_contacts.zero_()

            self.peak_tilt.zero_()
            self.max_slip.zero_()
            self.max_torque_ratio.zero_()
            self.pushed_in_step.zero_()
            self.retargeted_in_step.zero_()
            self.retargeted_before_mid.zero_()
            self.retargeted_after_mid.zero_()
            self.step_ticks.zero_()
            self.stance_contact_sum.zero_()
            self.swing_contact_sum.zero_()
            self.contacts_valid.copy_(c_valid)
        else:
            self.active.index_copy_(0, ids, is_swing)
            self.step_mode.index_copy_(0, ids, mode_i8)
            self.step_p0_w.index_copy_(0, ids, p0_w)
            self.step_p1_w.index_copy_(0, ids, p1_w)
            self.step_psi1_w.index_copy_(0, ids, psi1_w)
            self.step_p2_w.index_copy_(0, ids, p2_w)
            self.step_psi2_w.index_copy_(0, ids, psi2_w)
            self.step_phi.index_copy_(0, ids, phi)
            self.step_t1_dur.index_copy_(0, ids, t1_dur)
            self.step_t2_dur.index_copy_(0, ids, t2_dur)
            self.step_stop_flag_1.index_copy_(0, ids, sf1)
            self.step_stop_flag_2.index_copy_(0, ids, sf2)
            self.step_retarget_done.index_copy_(0, ids, ret_b)
            self.stance_start_xy.index_copy_(0, ids, p_st_xy)

            self.start_obs_state_core.index_copy_(0, ids, obs_core)
            self.start_q_legs.index_copy_(0, ids, q_legs)
            self.start_dq_legs.index_copy_(0, ids, dq_legs)
            self.start_xi_contact.index_copy_(0, ids, xi_c)
            self.start_query.index_copy_(0, ids, query)
            self.start_mode.index_copy_(0, ids, mode_i8)
            self.start_phi.index_copy_(0, ids, phi)
            self.start_contacts.index_copy_(0, ids, fc_f)
            self.start_src_u1.index_copy_(0, ids, src_u1)
            self.start_src_u2.index_copy_(0, ids, src_u2)
            self.start_bucket.index_copy_(0, ids, src_bucket)

            self.target_phi.index_copy_(0, ids, tgt_phi)
            self.mid_captured.index_fill_(0, ids, False)
            self.mid_obs_state_core.index_fill_(0, ids, 0.0)
            self.mid_q_legs.index_fill_(0, ids, 0.0)
            self.mid_dq_legs.index_fill_(0, ids, 0.0)
            self.mid_xi_contact.index_fill_(0, ids, 0.0)
            self.mid_query.index_fill_(0, ids, 0.0)
            self.mid_mode.index_fill_(0, ids, 0)
            self.mid_phi.index_fill_(0, ids, 0.0)
            self.mid_contacts.index_fill_(0, ids, 0.0)

            self.peak_tilt.index_fill_(0, ids, 0.0)
            self.max_slip.index_fill_(0, ids, 0.0)
            self.max_torque_ratio.index_fill_(0, ids, 0.0)
            self.pushed_in_step.index_fill_(0, ids, False)
            self.retargeted_in_step.index_fill_(0, ids, False)
            self.retargeted_before_mid.index_fill_(0, ids, False)
            self.retargeted_after_mid.index_fill_(0, ids, False)
            self.step_ticks.index_fill_(0, ids, 0)
            self.stance_contact_sum.index_fill_(0, ids, 0.0)
            self.swing_contact_sum.index_fill_(0, ids, 0.0)
            self.contacts_valid.index_copy_(0, ids, c_valid)

    @torch.no_grad()
    def pre_reset(
        self,
        env_ids: torch.Tensor,
        state: torch.Tensor,
        terminated: torch.Tensor,
        *,
        sole_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        plan_live: dict[str, torch.Tensor] | None = None,
        foot_contacts: torch.Tensor | None = None,
        pushed: torch.Tensor | None = None,
        torque_ratio: torch.Tensor | None = None,
        dt: float | None = None,
    ) -> None:
        """Finalize active swing steps on resetting ``env_ids`` before ``_reset_idx`` (zero sync).

        * ``terminated == True`` (``root_height`` / ``root_tilt`` / ``footstep_td_miss`` /
          ``undesirable_body_contact``): writes outcome with ``fell = True`` regardless of ``phi``.
        * ``terminated == False`` (``time_out``): writes outcome with ``fell = False`` ONLY if
          touchdown occurred on this exact tick (``phi_next >= 1 - 1e-6``); otherwise discards the
          truncated in-flight step cleanly.
        """
        dev = self.device
        ids = env_ids.to(device=dev, dtype=torch.long)
        m = ids.shape[0]
        if m == 0:
            return
        if state.shape[0] != m:
            raise ValueError(f"state leading dim {state.shape[0]} must match env_ids length {m}")

        dt_f = self.dt if dt is None else float(dt)
        s = state.to(device=dev, dtype=torch.float32)
        term_b = terminated.to(device=dev, dtype=torch.bool) if terminated.dtype == torch.bool else (terminated.to(device=dev) > 0.5)
        p_l, psi_l, p_r, psi_r = (t.to(device=dev, dtype=torch.float32) for t in sole_poses)

        act = self.active[ids]
        st_mode_i8 = self.step_mode[ids]
        st_mode_l = st_mode_i8.to(dtype=torch.long)
        is_l_sw = st_mode_l == MODE_LEFT_SWING

        p0_eff = self.step_p0_w[ids]
        p1_eff = self.step_p1_w[ids]
        psi1_eff = self.step_psi1_w[ids]
        p2_eff = self.step_p2_w[ids]
        t1_eff = self.step_t1_dur[ids]
        t2_eff = self.step_t2_dur[ids]
        sf1_eff = self.step_stop_flag_1[ids]
        sf2_eff = self.step_stop_flag_2[ids]
        ret_step = self.retargeted_in_step[ids]
        mid_cap = self.mid_captured[ids]
        ret_after = self.retargeted_after_mid[ids]

        if plan_live is not None:
            lm, lp0, lp1, lpsi1, lp2, _, _, lt1, lt2, lsf1, lsf2, lret, _, _ = _extract_plan_fields(plan_live, dev)
            same_mode = lm == st_mode_l
            p1_chg = ((lp1 - p1_eff) ** 2).sum(dim=-1) > _P1_CHANGE_SQ_EPS
            psi1_chg = _wrap_to_pi(lpsi1 - psi1_eff).abs() > _PSI1_CHANGE_EPS
            ret_now = same_mode & (p1_chg | psi1_chg)
            if lret is not None:
                ret_now = ret_now | (same_mode & lret & (~self.step_retarget_done[ids]))
            ret_step = ret_step | ret_now
            ret_after = ret_after | (mid_cap & ret_now)
            sm2 = ret_now.unsqueeze(-1)
            p0_eff = torch.where(sm2, lp0, p0_eff)
            p1_eff = torch.where(sm2, lp1, p1_eff)
            psi1_eff = torch.where(ret_now, lpsi1, psi1_eff)
            p2_eff = torch.where(sm2, lp2, p2_eff)
            t1_eff = torch.where(ret_now, lt1, t1_eff)
            t2_eff = torch.where(ret_now, lt2, t2_eff)
            sf1_eff = torch.where(ret_now, lsf1, sf1_eff)
            sf2_eff = torch.where(ret_now, lsf2, sf2_eff)

        phi_next = self.step_phi[ids] + dt_f / t1_eff.clamp(min=G1_STEP_T_MIN)
        is_td = phi_next >= (1.0 - _TD_PHI_EPS)
        finalize = act & (term_b | is_td)

        tilt_now = tilt_rad_from_quat(s[:, 3:7])
        peak_tilt = torch.maximum(self.peak_tilt[ids], tilt_now)

        p_st = torch.where(is_l_sw.unsqueeze(-1), p_r, p_l)
        p_sw = torch.where(is_l_sw.unsqueeze(-1), p_l, p_r)
        psi_sw = torch.where(is_l_sw, psi_l, psi_r)

        slip_now = torch.linalg.norm(p_st[:, 0:2] - self.stance_start_xy[ids], dim=-1)
        max_slip = torch.maximum(self.max_slip[ids], slip_now)

        if torque_ratio is not None:
            tq_now = torque_ratio.to(device=dev, dtype=torch.float32).clamp(min=0.0)
            max_tq = torch.maximum(self.max_torque_ratio[ids], tq_now)
        else:
            max_tq = self.max_torque_ratio[ids]

        pushed_step = self.pushed_in_step[ids]
        if pushed is not None:
            pushed_step = pushed_step | pushed.to(device=dev, dtype=torch.bool)

        ticks = self.step_ticks[ids] + 1
        ticks_f = ticks.clamp(min=1).to(dtype=torch.float32)

        if foot_contacts is not None:
            fc_f = foot_contacts.to(device=dev, dtype=torch.float32)
            c_st = (torch.where(is_l_sw, fc_f[:, 1], fc_f[:, 0]) > 0.5).to(dtype=torch.float32)
            c_sw = (torch.where(is_l_sw, fc_f[:, 0], fc_f[:, 1]) > 0.5).to(dtype=torch.float32)
            c_valid = self.contacts_valid[ids]
            st_frac = torch.where(c_valid, (self.stance_contact_sum[ids] + c_st) / ticks_f, self._zero_f)
            sw_frac = torch.where(c_valid, (self.swing_contact_sum[ids] + c_sw) / ticks_f, self._zero_f)
        else:
            fc_f = torch.zeros((m, 2), dtype=torch.float32, device=dev)
            c_valid = torch.zeros(m, dtype=torch.bool, device=dev)
            st_frac = torch.zeros(m, dtype=torch.float32, device=dev)
            sw_frac = torch.zeros(m, dtype=torch.float32, device=dev)

        e_land_xy = torch.linalg.norm(p_sw[:, 0:2] - p1_eff[:, 0:2], dim=-1)
        e_land_yaw = _wrap_to_pi(psi_sw - psi1_eff).abs()
        xi_dcm_xy = s[:, 0:2] + s[:, 36:38] / self.omega_0
        p_cap_xy = self._capture_point_fn(
            st_mode_l,
            p0_eff,
            p1_eff,
            p2_eff,
            sf2_eff,
            t2_eff,
            self.omega_0,
            stop_flag_1=sf1_eff,
        )
        e_dcm = torch.linalg.norm(xi_dcm_xy - p_cap_xy, dim=-1)

        self.buffer.write_masked(
            finalize,
            start_obs_state_core=self.start_obs_state_core[ids],
            start_q_legs=self.start_q_legs[ids],
            start_dq_legs=self.start_dq_legs[ids],
            start_xi_contact=self.start_xi_contact[ids],
            start_query=self.start_query[ids],
            start_mode=self.start_mode[ids],
            start_phi=self.start_phi[ids],
            start_contacts=self.start_contacts[ids],
            mid_obs_state_core=self.mid_obs_state_core[ids],
            mid_q_legs=self.mid_q_legs[ids],
            mid_dq_legs=self.mid_dq_legs[ids],
            mid_xi_contact=self.mid_xi_contact[ids],
            mid_query=self.mid_query[ids],
            mid_mode=self.mid_mode[ids],
            mid_phi=self.mid_phi[ids],
            mid_contacts=self.mid_contacts[ids],
            mid_valid=mid_cap,
            retargeted_before_mid=self.retargeted_before_mid[ids],
            retargeted_after_mid=ret_after,
            e_land_xy=e_land_xy,
            e_land_yaw=e_land_yaw,
            e_dcm=e_dcm,
            peak_tilt=peak_tilt,
            max_slip=max_slip,
            max_torque_ratio=max_tq,
            fell=term_b,
            end_phi=phi_next.clamp(0.0, 1.0),
            step_ticks=ticks,
            pushed_in_step=pushed_step,
            retargeted_in_step=ret_step,
            end_contacts=fc_f,
            contacts_valid=c_valid,
            stance_contact_frac=st_frac,
            swing_contact_frac=sw_frac,
            cmd_source_u1=self.start_src_u1[ids],
            cmd_source_u2=self.start_src_u2[ids],
            env_bucket=self.start_bucket[ids],
        )

        # Clear active flag so repeated calls or deferred resets never double-finalize.
        self.active.index_fill_(0, ids, False)
        self.mid_captured.index_fill_(0, ids, False)

    @torch.no_grad()
    def step(
        self,
        state: torch.Tensor,
        plan_next: dict[str, torch.Tensor],
        *,
        sole_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        sole_vels: tuple[torch.Tensor, torch.Tensor] | None = None,
        survive_mask: torch.Tensor | None = None,
        xi: torch.Tensor | None = None,
        xi_normalized: bool = False,
        foot_contacts: torch.Tensor | None = None,
        pushed: torch.Tensor | None = None,
        torque_ratio: torch.Tensor | None = None,
        dt: float | None = None,
        step_source: dict[str, torch.Tensor] | None = None,
    ) -> None:
        """Advance all ``num_envs`` branchlessly on post-step surviving envs (zero GPU->CPU sync).

        All tensor arguments have leading dimension ``num_envs``. Rows where ``survive_mask`` is
        ``False`` (resetting envs already handled by :meth:`pre_reset` and :meth:`reset`) are left
        untouched.
        """
        e = self.num_envs
        if state.shape[0] != e:
            raise ValueError(f"state leading dim {state.shape[0]} must match num_envs {e}")

        dev = self.device
        dt_f = self.dt if dt is None else float(dt)
        s = state.to(device=dev, dtype=torch.float32)
        surv = (
            torch.ones(e, dtype=torch.bool, device=dev)
            if survive_mask is None
            else survive_mask.to(device=dev, dtype=torch.bool)
        )
        p_l, psi_l, p_r, psi_r = (t.to(device=dev, dtype=torch.float32) for t in sole_poses)

        # 1. Update running metrics against the PREVIOUS active swing step using post-step state s_{t+1}.
        act = self.active
        prev_mode_l = self.step_mode.to(dtype=torch.long)
        prev_l_sw = prev_mode_l == MODE_LEFT_SWING

        tilt_now = tilt_rad_from_quat(s[:, 3:7])
        peak_upd = torch.maximum(self.peak_tilt, tilt_now)

        p_st_prev = torch.where(prev_l_sw.unsqueeze(-1), p_r, p_l)
        p_sw_prev = torch.where(prev_l_sw.unsqueeze(-1), p_l, p_r)
        psi_sw_prev = torch.where(prev_l_sw, psi_l, psi_r)

        slip_now = torch.linalg.norm(p_st_prev[:, 0:2] - self.stance_start_xy, dim=-1)
        slip_upd = torch.maximum(self.max_slip, slip_now)

        if torque_ratio is not None:
            tq_now = torque_ratio.to(device=dev, dtype=torch.float32).clamp(min=0.0)
            tq_upd = torch.maximum(self.max_torque_ratio, tq_now)
        else:
            tq_upd = self.max_torque_ratio

        pushed_now = (
            torch.zeros(e, dtype=torch.bool, device=dev)
            if pushed is None
            else pushed.to(device=dev, dtype=torch.bool)
        )
        pushed_upd = self.pushed_in_step | pushed_now

        ticks_upd = self.step_ticks + 1
        ticks_f = ticks_upd.clamp(min=1).to(dtype=torch.float32)

        has_fc = foot_contacts is not None
        if has_fc:
            assert foot_contacts is not None
            fc_f = foot_contacts.to(device=dev, dtype=torch.float32)
            c_st = (torch.where(prev_l_sw, fc_f[:, 1], fc_f[:, 0]) > 0.5).to(dtype=torch.float32)
            c_sw = (torch.where(prev_l_sw, fc_f[:, 0], fc_f[:, 1]) > 0.5).to(dtype=torch.float32)
            st_sum_upd = self.stance_contact_sum + c_st
            sw_sum_upd = self.swing_contact_sum + c_sw
            c_valid_upd = self.contacts_valid
            st_frac_fin = torch.where(c_valid_upd, st_sum_upd / ticks_f, self._zero_f)
            sw_frac_fin = torch.where(c_valid_upd, sw_sum_upd / ticks_f, self._zero_f)
        else:
            fc_f = torch.zeros((e, 2), dtype=torch.float32, device=dev)
            st_sum_upd = torch.zeros(e, dtype=torch.float32, device=dev)
            sw_sum_upd = torch.zeros(e, dtype=torch.float32, device=dev)
            c_valid_upd = torch.zeros(e, dtype=torch.bool, device=dev)
            st_frac_fin = torch.zeros(e, dtype=torch.float32, device=dev)
            sw_frac_fin = torch.zeros(e, dtype=torch.float32, device=dev)

        # 2. Finalize completed touchdowns using the exact phase criterion of FootstepWalkCommand._update_command.
        phi_next_prev = self.step_phi + dt_f / self.step_t1_dur.clamp(min=G1_STEP_T_MIN)
        finalize_td = act & surv & (phi_next_prev >= (1.0 - _TD_PHI_EPS))

        e_land_xy = torch.linalg.norm(p_sw_prev[:, 0:2] - self.step_p1_w[:, 0:2], dim=-1)
        e_land_yaw = _wrap_to_pi(psi_sw_prev - self.step_psi1_w).abs()
        xi_dcm_xy = s[:, 0:2] + s[:, 36:38] / self.omega_0
        p_cap_xy = self._capture_point_fn(
            prev_mode_l,
            self.step_p0_w,
            self.step_p1_w,
            self.step_p2_w,
            self.step_stop_flag_2,
            self.step_t2_dur,
            self.omega_0,
            stop_flag_1=self.step_stop_flag_1,
        )
        e_dcm = torch.linalg.norm(xi_dcm_xy - p_cap_xy, dim=-1)
        fell_false = torch.zeros(e, dtype=torch.bool, device=dev)

        self.buffer.write_masked(
            finalize_td,
            start_obs_state_core=self.start_obs_state_core,
            start_q_legs=self.start_q_legs,
            start_dq_legs=self.start_dq_legs,
            start_xi_contact=self.start_xi_contact,
            start_query=self.start_query,
            start_mode=self.start_mode,
            start_phi=self.start_phi,
            start_contacts=self.start_contacts,
            mid_obs_state_core=self.mid_obs_state_core,
            mid_q_legs=self.mid_q_legs,
            mid_dq_legs=self.mid_dq_legs,
            mid_xi_contact=self.mid_xi_contact,
            mid_query=self.mid_query,
            mid_mode=self.mid_mode,
            mid_phi=self.mid_phi,
            mid_contacts=self.mid_contacts,
            mid_valid=self.mid_captured,
            retargeted_before_mid=self.retargeted_before_mid,
            retargeted_after_mid=self.retargeted_after_mid,
            e_land_xy=e_land_xy,
            e_land_yaw=e_land_yaw,
            e_dcm=e_dcm,
            peak_tilt=peak_upd,
            max_slip=slip_upd,
            max_torque_ratio=tq_upd,
            fell=fell_false,
            end_phi=phi_next_prev.clamp(0.0, 1.0),
            step_ticks=ticks_upd,
            pushed_in_step=pushed_upd,
            retargeted_in_step=self.retargeted_in_step,
            end_contacts=fc_f,
            contacts_valid=c_valid_upd,
            stance_contact_frac=st_frac_fin,
            swing_contact_frac=sw_frac_fin,
            cmd_source_u1=self.start_src_u1,
            cmd_source_u2=self.start_src_u2,
            env_bucket=self.start_bucket,
        )

        # 3. Partition surviving envs for next-step tracking:
        #    - enter_ds_or_abort: plan_next is DS_STOP -> inactive
        #    - start_new: cont_step touchdown, DS exit (incl. push-recovery exit), or forced mode flip
        #    - continuing: same ongoing swing step
        nm, np0, np1, npsi1, np2, npsi2, nphi, nt1, nt2, nsf1, nsf2, nret, nhas_u2, nhas_p2 = (
            _extract_plan_fields(plan_next, dev)
        )
        nm_i8 = nm.to(dtype=torch.int8)
        next_is_swing = nm != MODE_DS_STOP
        mode_changed_mid = act & surv & (~finalize_td) & next_is_swing & (nm_i8 != self.step_mode)
        start_new = surv & next_is_swing & (finalize_td | (~act) | mode_changed_mid)
        continuing = act & surv & (~finalize_td) & next_is_swing & (~mode_changed_mid)
        enter_ds = surv & (~next_is_swing)

        # Single vectorized snapshot computation shared by both start_new and capture_mid.
        obs_core, q_legs, dq_legs, xi_c, query = build_landability_snapshot(
            s,
            nm,
            nphi,
            nt1,
            np1,
            npsi1,
            (p_l, psi_l, p_r, psi_r),
            sole_vels=sole_vels,
            xi=xi,
            xi_normalized=xi_normalized,
            stop_flag_1=nsf1,
            p2_w=np2 if nhas_p2 else None,
            psi2_w=npsi2 if nhas_p2 else None,
            stop_flag_2=nsf2,
            has_u2=nhas_u2,
            omega_0=self.omega_0,
        )

        # Retarget detection on continuing swing steps (also covers mid-swing push replan Branch B).
        p1_chg = ((np1 - self.step_p1_w) ** 2).sum(dim=-1) > _P1_CHANGE_SQ_EPS
        psi1_chg = _wrap_to_pi(npsi1 - self.step_psi1_w).abs() > _PSI1_CHANGE_EPS
        ret_now = p1_chg | psi1_chg
        if nret is not None:
            ret_now = ret_now | (nret & (~self.step_retarget_done))
        ret_now_cont = continuing & ret_now

        already_mid = self.mid_captured
        ret_in_step_cont = self.retargeted_in_step | ret_now_cont
        ret_after_mid_cont = self.retargeted_after_mid | (already_mid & ret_now_cont)
        # First surviving tick with max(0, start_phi) < phi <= mid_swing_phi_max and phi >= target_phi.
        capture_mid = (
            continuing
            & (~already_mid)
            & (nphi > 0.0)
            & (nphi > self.start_phi)
            & (nphi >= self.target_phi)
            & (nphi <= self.mid_swing_phi_max)
        )
        ret_before_mid_cont = torch.where(capture_mid, ret_in_step_cont, self.retargeted_before_mid)

        # Fresh start-snapshot fields where start_new is True.
        sn2 = start_new.unsqueeze(-1)
        cm2 = capture_mid.unsqueeze(-1)
        upd_plan = start_new | continuing
        up2 = upd_plan.unsqueeze(-1)

        next_l_sw = nm == MODE_LEFT_SWING
        p_st_next_xy = torch.where(next_l_sw.unsqueeze(-1), p_r[:, 0:2], p_l[:, 0:2])
        tgt_phi_new = self._sample_target_phi(nphi, nt1, dt_f)
        nret_b = torch.zeros(e, dtype=torch.bool, device=dev) if nret is None else nret

        self.active = torch.where(start_new, self._true_b, torch.where(enter_ds, self._false_b, self.active))
        self.step_mode = torch.where(upd_plan, nm_i8, torch.where(enter_ds, nm_i8, self.step_mode))
        self.step_p0_w = torch.where(up2, np0, self.step_p0_w)
        self.step_p1_w = torch.where(up2, np1, self.step_p1_w)
        self.step_psi1_w = torch.where(upd_plan, npsi1, self.step_psi1_w)
        self.step_p2_w = torch.where(up2, np2, self.step_p2_w)
        self.step_psi2_w = torch.where(upd_plan, npsi2, self.step_psi2_w)
        self.step_phi = torch.where(upd_plan, nphi, self.step_phi)
        self.step_t1_dur = torch.where(upd_plan, nt1, self.step_t1_dur)
        self.step_t2_dur = torch.where(upd_plan, nt2, self.step_t2_dur)
        self.step_stop_flag_1 = torch.where(upd_plan, nsf1, self.step_stop_flag_1)
        self.step_stop_flag_2 = torch.where(upd_plan, nsf2, self.step_stop_flag_2)
        self.step_retarget_done = torch.where(
            start_new,
            nret_b,
            torch.where(continuing, (nret_b if nret is not None else (self.step_retarget_done | ret_now_cont)), self.step_retarget_done),
        )
        self.stance_start_xy = torch.where(sn2, p_st_next_xy, self.stance_start_xy)

        self.start_obs_state_core = torch.where(sn2, obs_core, self.start_obs_state_core)
        self.start_q_legs = torch.where(sn2, q_legs, self.start_q_legs)
        self.start_dq_legs = torch.where(sn2, dq_legs, self.start_dq_legs)
        self.start_xi_contact = torch.where(sn2, xi_c, self.start_xi_contact)
        self.start_query = torch.where(sn2, query, self.start_query)
        self.start_mode = torch.where(start_new, nm_i8, self.start_mode)
        self.start_phi = torch.where(start_new, nphi, self.start_phi)
        self.start_contacts = torch.where(sn2, fc_f, self.start_contacts)
        next_src_u1, next_src_u2, next_src_bucket = _extract_step_source(step_source, e, dev)
        self.start_src_u1 = torch.where(start_new, next_src_u1, self.start_src_u1)
        self.start_src_u2 = torch.where(start_new, next_src_u2, self.start_src_u2)
        self.start_bucket = torch.where(start_new, next_src_bucket, self.start_bucket)

        # Mid-swing snapshot: reset on start_new / enter_ds, populate on capture_mid.
        reset_mid = start_new | enter_ds
        rm2 = reset_mid.unsqueeze(-1)
        self.target_phi = torch.where(start_new, tgt_phi_new, self.target_phi)
        self.mid_captured = torch.where(reset_mid, self._false_b, torch.where(capture_mid, self._true_b, self.mid_captured))
        self.mid_obs_state_core = torch.where(rm2, self._zero_f, torch.where(cm2, obs_core, self.mid_obs_state_core))
        self.mid_q_legs = torch.where(rm2, self._zero_f, torch.where(cm2, q_legs, self.mid_q_legs))
        self.mid_dq_legs = torch.where(rm2, self._zero_f, torch.where(cm2, dq_legs, self.mid_dq_legs))
        self.mid_xi_contact = torch.where(rm2, self._zero_f, torch.where(cm2, xi_c, self.mid_xi_contact))
        self.mid_query = torch.where(rm2, self._zero_f, torch.where(cm2, query, self.mid_query))
        self.mid_mode = torch.where(reset_mid, self._zero_i8, torch.where(capture_mid, nm_i8, self.mid_mode))
        self.mid_phi = torch.where(reset_mid, self._zero_f, torch.where(capture_mid, nphi, self.mid_phi))
        self.mid_contacts = torch.where(rm2, self._zero_f, torch.where(cm2, fc_f, self.mid_contacts))

        # Running accumulators: zero on start_new / enter_ds, update on continuing.
        self.peak_tilt = torch.where(reset_mid, self._zero_f, torch.where(continuing, peak_upd, self.peak_tilt))
        self.max_slip = torch.where(reset_mid, self._zero_f, torch.where(continuing, slip_upd, self.max_slip))
        self.max_torque_ratio = torch.where(reset_mid, self._zero_f, torch.where(continuing, tq_upd, self.max_torque_ratio))
        self.pushed_in_step = torch.where(reset_mid, self._false_b, torch.where(continuing, pushed_upd, self.pushed_in_step))
        self.retargeted_in_step = torch.where(reset_mid, self._false_b, torch.where(continuing, ret_in_step_cont, self.retargeted_in_step))
        self.retargeted_before_mid = torch.where(reset_mid, self._false_b, torch.where(continuing, ret_before_mid_cont, self.retargeted_before_mid))
        self.retargeted_after_mid = torch.where(reset_mid, self._false_b, torch.where(continuing, ret_after_mid_cont, self.retargeted_after_mid))
        self.step_ticks = torch.where(reset_mid, self._zero_i32, torch.where(continuing, ticks_upd, self.step_ticks))
        self.stance_contact_sum = torch.where(reset_mid, self._zero_f, torch.where(continuing, st_sum_upd, self.stance_contact_sum))
        self.swing_contact_sum = torch.where(reset_mid, self._zero_f, torch.where(continuing, sw_sum_upd, self.swing_contact_sum))
        new_c_valid = self._true_b if has_fc else self._false_b
        self.contacts_valid = torch.where(
            start_new,
            new_c_valid,
            torch.where(enter_ds, self._false_b, torch.where(continuing, c_valid_upd, self.contacts_valid)),
        )


__all__ = [
    "CONTACT_XI_DIM",
    "CONTACT_XI_OFFSET",
    "CONTACT_XI_SCALE",
    "DEFAULT_STEP_OUTCOME_CAPACITY",
    "DEFAULT_STEP_OUTCOME_THRESHOLDS",
    "G1_LEG_JOINT_NAMES",
    "LABEL_SOURCE_REAL_SIM",
    "LANDABILITY_INPUT_DIM",
    "LANDABILITY_MARGIN_DIM",
    "LEG_JOINT_DIM",
    "LEG_QPOS_SLICE",
    "LEG_QVEL_SLICE",
    "OBS_STATE_CORE_DIM",
    "STEP_QUERY_DIM",
    "StepOutcomeAccumulator",
    "StepOutcomeBatch",
    "StepOutcomeBuffer",
    "StepOutcomeThresholds",
    "build_landability_snapshot",
    "compute_step_feasible",
    "compute_target_capture_point_xy",
    "normalize_contact_xi",
    "sole_kinematics_from_ankles",
    "tilt_rad_from_quat",
]
