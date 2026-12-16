"""Imagined rollouts through the world model (paper §3.3 + V1 omni-walk hybrid rollout)."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from supermimic.data.replay_buffer import StartBatch
from supermimic.envs.footstep_sampler import (
    FootstepHorizonTargets,
    FootstepStepTargets,
    build_footstep_goal_tensor,
    sole_center_and_heading_from_ankle,
)
from supermimic.envs.imu_model import ImuImagCfg, imu_gravity_step, imu_observation, random_tilt
from supermimic.envs.mdp.motion_library import MotionLibrary
from supermimic.imagination.compiled import (
    FOOTSTEP_WALK_REWARD_TERM_NAMES,
    FREE_WALK_REWARD_TERM_NAMES,
    OMNI_REWARD_TERM_NAMES,
    REWARD_TERM_NAMES,
    ImagStep,
    call_footstep_error_features,
)

try:
    from supermimic.envs.footstep_sampler import (
        footstep_plan_to_targets,
        init_footstep_plan_from_queue,
        init_footstep_plan_state,
    )
except ImportError:
    footstep_plan_to_targets = None  # type: ignore[assignment]
    init_footstep_plan_from_queue = None  # type: ignore[assignment]
    init_footstep_plan_state = None  # type: ignore[assignment]

_INIT_PLAN_HAS_STEP_SCALE: bool = (
    init_footstep_plan_state is not None
    and "step_scale" in inspect.signature(init_footstep_plan_state).parameters
)
from supermimic.kinematics.rotations import (
    projected_gravity,
    quat_apply,
    quat_apply_inverse,
    quat_normalize,
)
from supermimic.policy.nets import Policy
from supermimic.training.stability import StabilityCfg
from supermimic.world_model.heads import (
    _FOOTSTEP_ERR_FN_PARAMS,
    AnalyticHeads,
    ReferenceFrame,
    analytic_observation,
    anchor_relative_obs,
    flatten_history_term_major,
)
from supermimic.world_model.state_spec import _soft_clamp
from supermimic.world_model.wm_trainer import reference_at
from supermimic.world_model.world_model import WorldModel

try:
    from supermimic.policy.amp import extract_amp_features as _extract_amp_features
except ImportError:
    _extract_amp_features = None

# Paper Table A.1 sensor noise (uniform half-widths) in the 93-d observation order.
OBS_NOISE_HALF = torch.tensor([0.01] * 29 + [0.5] * 29 + [0.2] * 3 + [0.05] * 3 + [0.0] * 29)
ANCHOR_NOISE_HALF = torch.tensor([0.25] * 3 + [0.05] * 6)


@dataclass
class ImagRollout:
    states: torch.Tensor  # (H+1, n, 71)
    actions: torch.Tensor  # (H, n, 29)
    rewards: torch.Tensor  # (H, n)      r_{t+1}
    dhat: torch.Tensor  # (H+1, n)    predicted termination prob of s_t (d_0 = 0)
    survival: torch.Tensor  # (H+1, n)    c_t
    goals: torch.Tensor  # (H+1, n, 680|692|3|17)
    e_root: torch.Tensor  # (H+1, n, 4|8|84)
    frames: torch.Tensor  # (H+1, n)
    reward_terms: dict  # mean of each reward term over the rollout (diagnostics)
    obs_hists: torch.Tensor | None = None  # (H, n, 1395) flattened policy obs histories when omni_walk=True
    xi_norms: torch.Tensor | None = None  # (H+1, n, 41) normalized per-step contexts when omni_walk=True

    valid_mask: torch.Tensor | None = None  # (H, n), includes the transition crossing the cutoff
    bootstrap_mask: torch.Tensor | None = None  # (H+1, n), exactly one True per trajectory
    raw_actions: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    reward_components: torch.Tensor | None = None  # (H, n, terms)


def soft_clamp_action(x: torch.Tensor, knee: float = 5.0, margin: float = 3.0) -> torch.Tensor:
    """Preserve nonfinite outputs for the synchronized forward check, including infinities."""
    return torch.where(torch.isfinite(x), _soft_clamp(x, knee, margin), x)


def _advance(mask, new, old):
    """Freeze completed rows without a gradient path back to their terminal state."""
    return torch.where(mask.reshape((-1,) + (1,) * (new.ndim - 1)), new, old.detach())


def _freeze_targets(active, nxt, cur):
    return FootstepStepTargets(**{
        k: _advance(active, v, getattr(cur, k)) if isinstance(v, torch.Tensor) else v
        for k, v in vars(nxt).items()
    })


@dataclass
class OmniHorizonTargets:
    """Pre-rolled (H+1)-step reference frames and 692-d hybrid goals for omni_walk imagination."""

    goals: torch.Tensor  # (H+1, n, 692) = [g_kin(680) | c_cmd(12)]
    cmd_vel: torch.Tensor  # (H+1, n, 3)   = instantaneous target v*_t
    walk_mask: torch.Tensor  # (H+1, n)      = m_walk_t in {0, 1}
    refs: list[ReferenceFrame]  # len H+1
    frames: torch.Tensor | None = None  # (H+1, n) optional frame indices


@torch.no_grad()
def omni_targets_from_ref71(wm: WorldModel, ref_71_seq: torch.Tensor, goals_seq: torch.Tensor) -> OmniHorizonTargets:
    """Convert batched synthesizer output ``ref_71_seq`` (H+1, n, 71) (compact library layout where [39:42]
    is world-frame root angular velocity) and ``goals_seq`` (H+1, n, 692) into ``OmniHorizonTargets``."""
    H1, n, _ = ref_71_seq.shape
    flat = ref_71_seq.reshape(H1 * n, 71)
    root_pos_w = flat[:, 0:3]
    root_quat_w = flat[:, 3:7]
    joint_pos = flat[:, 7:36]
    root_lin_w = flat[:, 36:39]
    root_ang_b = quat_apply_inverse(root_quat_w, flat[:, 39:42])
    joint_vel = flat[:, 42:71]
    qpos = torch.cat([root_pos_w, root_quat_w, joint_pos], dim=-1)
    qvel = torch.cat([root_lin_w, root_ang_b, joint_vel], dim=-1)
    fk_out = wm.heads.fk(qpos, qvel)
    idx = wm.heads.tracked_idx
    pos_all = fk_out["pos"][:, idx, :].reshape(H1, n, -1, 3)
    quat_all = fk_out["quat"][:, idx, :].reshape(H1, n, -1, 4)
    lin_all = fk_out["lin_vel"][:, idx, :].reshape(H1, n, -1, 3)
    ang_all = fk_out["ang_vel"][:, idx, :].reshape(H1, n, -1, 3)
    rpos_all = root_pos_w.reshape(H1, n, 3)
    rquat_all = root_quat_w.reshape(H1, n, 4)
    refs = [ReferenceFrame(pos_all[t], quat_all[t], lin_all[t], ang_all[t], rpos_all[t], rquat_all[t]) for t in range(H1)]
    cmd_vel = goals_seq[..., 680:683]
    walk_mask = goals_seq[..., 691]
    return OmniHorizonTargets(goals=goals_seq, cmd_vel=cmd_vel, walk_mask=walk_mask, refs=refs)


@torch.no_grad()
def _coerce_omni_targets(wm: WorldModel, raw, n: int, horizon: int, device) -> OmniHorizonTargets:
    if isinstance(raw, OmniHorizonTargets):
        return raw
    if hasattr(raw, "goals") and hasattr(raw, "ref_at") and callable(raw.ref_at):
        goals = raw.goals
        H1 = goals.shape[0]
        refs = [raw.ref_at(t) for t in range(H1)]
        return OmniHorizonTargets(
            goals=goals,
            cmd_vel=getattr(raw, "cmd_vel", goals[..., 680:683]),
            walk_mask=getattr(raw, "walk_mask", goals[..., 691]),
            refs=refs,
            frames=getattr(raw, "frames", None),
        )
    if isinstance(raw, tuple) and len(raw) == 2:
        return omni_targets_from_ref71(wm, raw[0], raw[1])
    if isinstance(raw, dict):
        if "refs" in raw and "goals" in raw:
            goals = raw["goals"]
            return OmniHorizonTargets(
                goals=goals,
                cmd_vel=raw.get("cmd_vel", goals[..., 680:683]),
                walk_mask=raw.get("walk_mask", goals[..., 691]),
                refs=raw["refs"],
                frames=raw.get("frames"),
            )
        if "ref_71" in raw and "goal" in raw:
            return omni_targets_from_ref71(wm, raw["ref_71"], raw["goal"])
        if "ref_71" in raw and "goals" in raw:
            return omni_targets_from_ref71(wm, raw["ref_71"], raw["goals"])
    raise TypeError(f"Unsupported goal_rollout_fn return type: {type(raw)!r}")


@torch.no_grad()
def _default_omni_targets_from_library(
    lib: MotionLibrary,
    start: StartBatch,
    horizon: int,
    future_frames: int,
    dt: float,
) -> OmniHorizonTargets:
    """Fallback horizon builder from ``MotionLibrary`` when no external ``VelocityMotionSynthesizerTorch``
    is injected (used in standalone unit tests and clip-derived omni rollouts)."""
    device = start.state.device
    n = start.state.shape[0]
    H1 = horizon + 1
    last = lib.last_frame_of(start.frame)
    frames_all = torch.minimum(start.frame[None, :] + torch.arange(H1, device=device)[:, None], last[None, :])  # (H+1, n)
    ref_all = reference_at(lib, frames_all.reshape(-1))
    refs = [
        ReferenceFrame(
            ref_all.body_pos_w[t * n : (t + 1) * n],
            ref_all.body_quat_w[t * n : (t + 1) * n],
            ref_all.body_lin_vel_w[t * n : (t + 1) * n],
            ref_all.body_ang_vel_w[t * n : (t + 1) * n],
            ref_all.root_pos_w[t * n : (t + 1) * n],
            ref_all.root_quat_w[t * n : (t + 1) * n],
        )
        for t in range(H1)
    ]
    g_kin = lib.goal_window(frames_all.reshape(-1), future_frames).reshape(H1, n, future_frames * 68)
    if start.c_cmd is not None and start.c_cmd.abs().sum() > 0:
        # Advance gait phase causally along the rollout while holding the current command target.
        c0 = start.c_cmd  # (n, 12)
        v_star = c0[:, 0:3]
        v_prev5 = c0[:, 3:6]
        m_walk = c0[:, 11:12]
        phi0 = torch.atan2(c0[:, 9], c0[:, 10])
        v_xy_norm = torch.sqrt((v_star[:, :2] ** 2).sum(-1))
        cadence = (1.7 + 0.35 * v_xy_norm) * m_walk.squeeze(-1)
        t_steps = torch.arange(H1, device=device, dtype=c0.dtype)[:, None]
        phi = phi0[None, :] + (2.0 * math.pi * dt) * t_steps * cadence[None, :]
        # Smooth exponential decay of v*_t toward v*_{t+5} over the horizon (tau = 0.16s).
        decay = torch.exp(-t_steps * dt / 0.16)[..., None]
        vt = v_prev5[None] + (v_star[None] - v_prev5[None]) * decay
        vt5 = v_prev5[None].expand(H1, n, 3)
        dvt = (v_prev5[None] - vt) / 0.16
        c_cmd = torch.cat(
            [vt, vt5, dvt, torch.sin(phi)[..., None], torch.cos(phi)[..., None], m_walk[None].expand(H1, n, 1)],
            dim=-1,
        )
    else:
        # Synthesize causal (vx*, vy*, wz*) directly from the clip's reference heading lin_vel & body_z ang_vel.
        vx_vy = g_kin[..., 64:66]
        wz = g_kin[..., 63:64]
        v_t = torch.cat([vx_vy, wz], dim=-1)
        off5 = min(5, future_frames - 1)
        v_t5 = torch.cat([g_kin[..., off5 * 68 + 64 : off5 * 68 + 66], g_kin[..., off5 * 68 + 63 : off5 * 68 + 64]], dim=-1)
        dv_t = torch.zeros_like(v_t)
        dv_t[:-1] = (v_t[1:] - v_t[:-1]) / dt
        dv_t[-1] = dv_t[-2] if H1 >= 2 else 0.0
        speed_mag = (v_t[..., 0].abs() > 0.06) | (v_t[..., 1].abs() > 0.05) | (v_t[..., 2].abs() > 0.10)
        m_walk = speed_mag.to(g_kin.dtype)
        phi = (2.0 * math.pi * 1.8 * dt) * frames_all.to(g_kin.dtype)
        c_cmd = torch.cat([v_t, v_t5, dv_t, torch.sin(phi)[..., None], torch.cos(phi)[..., None], m_walk[..., None]], dim=-1)

    goals = torch.cat([g_kin, c_cmd], dim=-1)
    return OmniHorizonTargets(goals=goals, cmd_vel=c_cmd[..., 0:3], walk_mask=c_cmd[..., 11], refs=refs, frames=frames_all)


@torch.no_grad()
def _sample_split_mu_xi(xi0: torch.Tensor, horizon: int, split_mu_prob: float) -> torch.Tensor:
    """Build (H+1, n, 41) context trajectory with a 25%-probability mid-imagination friction/split-mu step switch
    at t_sw ~ U{4..min(20, H-1)} on xi[..., 0:4] = [mu_slide_L, mu_slide_R, mu_tor_L, mu_tor_R]."""
    n = xi0.shape[0]
    device = xi0.device
    H1 = horizon + 1
    xi_traj = xi0[None].expand(H1, n, -1).clone()
    if split_mu_prob <= 0.0 or horizon < 5:
        return xi_traj
    hi = min(21, horizon)
    do_sw = torch.rand(n, device=device) < split_mu_prob
    if not do_sw.any():
        return xi_traj
    t_sw = torch.randint(4, hi, (n,), device=device)
    # 50% split-foot asymmetric friction, 50% uniform floor transition across [0.20, 1.35].
    mu_L = 0.20 + 1.15 * torch.rand(n, device=device, dtype=xi0.dtype)
    mu_R_indep = 0.20 + 1.15 * torch.rand(n, device=device, dtype=xi0.dtype)
    is_split = torch.rand(n, device=device) < 0.5
    mu_R = torch.where(is_split, mu_R_indep, mu_L)
    r_eff_L = 0.015 + 0.023 * torch.rand(n, device=device, dtype=xi0.dtype)
    r_eff_R = 0.015 + 0.023 * torch.rand(n, device=device, dtype=xi0.dtype)
    xi_sw = xi0.clone()
    xi_sw[:, 0] = mu_L
    xi_sw[:, 1] = mu_R
    xi_sw[:, 2] = r_eff_L * mu_L
    xi_sw[:, 3] = r_eff_R * mu_R
    steps = torch.arange(H1, device=device)[:, None]
    sw_mask = do_sw[None, :] & (steps >= t_sw[None, :])
    return torch.where(sw_mask[..., None], xi_sw[None], xi_traj)


_SOLE_CENTER_OFFSET: tuple[float, float, float] = (0.04, 0.0, -0.035)


def _soft_clamp_sym_rollout(x: torch.Tensor, knee: float = 8.0, margin: float = 2.0) -> torch.Tensor:
    ax = x.abs()
    excess = (ax - knee).clamp(min=0.0)
    return torch.where(ax <= knee, x, x.sign() * (knee + margin * torch.tanh(excess / margin)))


def _inv_soft_clamp_sym(y: torch.Tensor, knee: float = 8.0, margin: float = 2.0) -> torch.Tensor:
    """Exact inverse of ``_soft_clamp_sym`` on ``(-(knee + margin), +(knee + margin))`` (NaN-free grads)."""
    ay = y.abs()
    u = ((ay - knee) / margin).clamp(min=0.0, max=1.0 - 1.0e-6)
    excess = margin * torch.atanh(u)
    return torch.where(ay <= knee, y, y.sign() * (knee + excess))


def _shift_soft_clamped(
    y: torch.Tensor, delta: torch.Tensor, knee: float = 8.0, margin: float = 2.0
) -> torch.Tensor:
    """Shift a soft-clamped feature ``y = soft_clamp(x)`` by ``delta`` in pre-clamp space and re-clamp."""
    shifted = _soft_clamp_sym_rollout(
        _inv_soft_clamp_sym(y, knee=knee, margin=margin) + delta,
        knee=knee,
        margin=margin,
    )
    return torch.where(delta == 0.0, y, shifted)


def apply_footstep_push_update(
    s_next: torch.Tensor,
    obs_clean: torch.Tensor,
    g_next: torch.Tensor,
    e_sp: torch.Tensor,
    d_s: torch.Tensor,
    st_next: FootstepStepTargets,
    inv_omega_0: float,
    *,
    ankle_pos: tuple[torch.Tensor, torch.Tensor] | None = None,
    ankle_quat: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(n) update of ``(s_next, obs_clean, g_next, e_sp)`` under velocity impulse ``d_s`` (zero FK calls).

    ``d_s`` modifies ONLY ``root_lin_vel_w[..., 36:38]`` and ``root_ang_vel_b[..., 39:42]`` (``qpos[..., 0:36]`` is 0),
    so ``g_next`` and ``e_sp[..., :8]`` are strictly invariant, ``obs_clean`` shifts only in ``base_ang_vel``
    ``[..., 58:61]``, ``e_sp[..., 8:12]`` (``v_com_xy`` & ``e_dcm_xy``) shifts in pre-soft-clamp space by
    ``R_z(-psi0_w) d_s[..., 36:38]``, and (when ``ankle_pos=(pos_l, pos_r)`` is provided for 84-D ``e_sp``)
    ``e_sp[..., 18:24]`` (``v_feet``) shifts in pre-soft-clamp space by the exact rigid-body impulse
    ``dv_w + dw_w x (p_ref - p_root)`` (using sole center when ``ankle_quat`` is also given, else ankle origin).
    """
    s_pushed = s_next + d_s
    obs_pushed = torch.cat(
        [obs_clean[..., :58], obs_clean[..., 58:61] + d_s[..., 39:42], obs_clean[..., 61:]],
        dim=-1,
    )
    c0 = torch.cos(st_next.psi0_w)
    s0 = torch.sin(st_next.psi0_w)
    dv_x = d_s[..., 36]
    dv_y = d_s[..., 37]
    dv_rot = torch.stack([c0 * dv_x + s0 * dv_y, -s0 * dv_x + c0 * dv_y], dim=-1)
    if e_sp.shape[-1] == 12:
        e_pushed = torch.cat(
            [e_sp[..., :8], e_sp[..., 8:10] + dv_rot, e_sp[..., 10:12] + dv_rot * float(inv_omega_0)],
            dim=-1,
        )
    else:
        # 84-D normalized e_step_priv (soft-clamped with knee=8.0, margin=2.0):
        # v_com_xy at [8:10] (/1.0), e_dcm_xy at [10:12] (/0.30),
        # v_feet at [18:24] (/ [1.5, 1.5, 1.0, 1.5, 1.5, 1.0]).
        # Closed-loop rollout with push replanning recomputes e_sp directly with exact shifted ankle velocities.
        v_com_pushed = _shift_soft_clamped(e_sp[..., 8:10], dv_rot)
        e_dcm_pushed = _shift_soft_clamped(e_sp[..., 10:12], dv_rot * (float(inv_omega_0) / 0.30))
        if ankle_pos is not None and e_sp.shape[-1] >= 24:
            pos_l, pos_r = ankle_pos
            if ankle_quat is not None:
                quat_l, quat_r = ankle_quat
                off = pos_l.new_tensor(_SOLE_CENTER_OFFSET).expand_as(pos_l)
                pos_l = pos_l + quat_apply(quat_normalize(quat_l), off)
                pos_r = pos_r + quat_apply(quat_normalize(quat_r), off)
            dv_w = d_s[..., 36:39]
            dw_w = quat_apply(quat_normalize(s_next[..., 3:7]), d_s[..., 39:42])
            p_root = s_next[..., 0:3]
            dv_l_w = dv_w + torch.cross(dw_w, pos_l - p_root, dim=-1)
            dv_r_w = dv_w + torch.cross(dw_w, pos_r - p_root, dim=-1)
            dv_l_loc = torch.stack(
                [c0 * dv_l_w[..., 0] + s0 * dv_l_w[..., 1], -s0 * dv_l_w[..., 0] + c0 * dv_l_w[..., 1], dv_l_w[..., 2]],
                dim=-1,
            )
            dv_r_loc = torch.stack(
                [c0 * dv_r_w[..., 0] + s0 * dv_r_w[..., 1], -s0 * dv_r_w[..., 0] + c0 * dv_r_w[..., 1], dv_r_w[..., 2]],
                dim=-1,
            )
            vf_scale = e_sp.new_tensor([1.0 / 1.5, 1.0 / 1.5, 1.0])
            dv_feet = torch.cat([dv_l_loc * vf_scale, dv_r_loc * vf_scale], dim=-1)
            v_feet_pushed = _shift_soft_clamped(e_sp[..., 18:24], dv_feet)
            tail = [e_sp[..., 12:18], v_feet_pushed, e_sp[..., 24:]]
        else:
            tail = [e_sp[..., 12:]]
        e_pushed = torch.cat(
            [
                e_sp[..., :8],
                v_com_pushed,
                e_dcm_pushed,
                *tail,
            ],
            dim=-1,
        )
    return s_pushed, obs_pushed, g_next, e_pushed


def imagine(
    wm: WorldModel,
    policy: Policy,
    lib: MotionLibrary | None,
    start: StartBatch,
    horizon: int,
    future_frames: int = 10,
    obs_noise: bool = True,
    step_fn: ImagStep | None = None,
    anchor_obs: bool = False,
    imu: ImuImagCfg | None = None,
    *,
    omni_walk: bool | None = None,
    free_walk: bool = False,
    footstep_walk: bool = False,
    goal_rollout_fn: Callable | None = None,
    split_mu_prob: float = 0.25,
    ema_alpha: float = 0.08,
    default_joint_pos: torch.Tensor | None = None,
    stand_pelvis_z: float = 0.757,
    amp_disc: nn.Module | None = None,
    w_amp: float = 0.0,
    imag_push_prob: float = 0.0,
    push_scale: float = 0.0,
    push_dv_xy_max: float = 1.2,
    push_dw_max: tuple[float, float, float] = (1.2, 1.2, 1.5),
    step_scale: float = 1.0,
    retarget_prob: float = 0.0,
    imag_reward_min: float | None = None,
    td_miss_threshold: float = 0.30,
    body_contact_min_height: float = 0.12,
    stability: StabilityCfg | None = None,
) -> ImagRollout:
    device = start.state.device
    n = start.state.shape[0]
    policy_cfg = getattr(policy, "cfg", None)
    is_footstep = bool(footstep_walk or getattr(policy_cfg, "footstep_walk", False))
    is_free = bool(free_walk or getattr(policy_cfg, "free_walk", False))
    if int(is_footstep) + int(is_free) + int(omni_walk is True) > 1:
        raise ValueError("imagine() allows at most one of omni_walk, free_walk, footstep_walk")
    if is_footstep or is_free:
        use_omni_walk = False
    else:
        use_omni_walk = wm.cfg.omni_walk if omni_walk is None else bool(omni_walk)
    q0 = default_joint_pos if default_joint_pos is not None else (lib.default_joint_pos if lib is not None else wm.heads.default_joint_pos)
    step_fn = step_fn or ImagStep(
        wm,
        q0,
        omni_walk=use_omni_walk,
        ema_alpha=ema_alpha,
        free_walk=is_free,
        footstep_walk=is_footstep,
        stand_pelvis_z=stand_pelvis_z,
        imag_reward_min=imag_reward_min,
        td_miss_threshold=td_miss_threshold,
        body_contact_min_height=body_contact_min_height,
    )
    noise_half = OBS_NOISE_HALF.to(device)
    if wm.spec.locked_joints:
        noise_half = noise_half.clone()
        for j in wm.spec.locked_joints:
            noise_half[j] = 0.0
            noise_half[29 + j] = 0.0
    anchor_noise_half = ANCHOR_NOISE_HALF.to(device)
    ai = wm.heads.anchor_index

    def add_noise(o):
        if obs_noise:
            return o + (torch.rand_like(o) * 2 - 1) * noise_half
        return o

    use_imu = imu is not None and imu.prob > 0.0
    if use_imu:
        imu_flag = torch.rand(n, device=device) < imu.prob
        imu_k = torch.rand(n, device=device) * imu.accel_k_max
        dt = wm.spec.dt

        def imu_obs(o, s_t, g_est, first=False):
            g_true = projected_gravity(s_t[..., 3:7])
            if first:
                g_est = random_tilt(g_true, imu.init_tilt_deg)
            else:
                g_est = imu_gravity_step(g_est, s_t[..., 39:42], g_true, imu_k, imu.gyro_limit, dt)
            return imu_observation(o, g_est, imu_flag, imu.gyro_limit), g_est

    # Initial observation history from the logged states/actions (noise re-sampled per frame).
    hist = []
    g_est = None
    for i in range(start.hist_states.shape[0]):
        o = analytic_observation(start.hist_states[i], start.hist_actions[i], start.xi, q0)
        if use_imu:
            o, g_est = imu_obs(o, start.hist_states[i], g_est, first=i == 0)
        hist.append(add_noise(o))

    s = start.state
    a_prev = start.prev_action
    c = torch.ones(n, device=device)
    states = [s]
    actions, rewards = [], []
    dhats, survivals = [torch.zeros(n, device=device)], [c]

    if is_footstep:
        # ---- footstep_walk=True discrete 17-D closed-loop footstep rollout + 84-D Critic (+ optional AMP) ----
        al, ar = int(wm.heads.ankle_indices[0]), int(wm.heads.ankle_indices[1])
        b0 = wm.heads.robot_bodies(s)
        ankle_poses_0 = (
            b0["pos"][..., al, :],
            b0["quat"][..., al, :],
            b0["pos"][..., ar, :],
            b0["quat"][..., ar, :],
        )
        xi_traj = _sample_split_mu_xi(start.xi, horizon, split_mu_prob)
        xi_norms_all = wm.spec.normalize_xi(xi_traj)
        a_prev_prev = start.prev_prev_action if start.prev_prev_action is not None else torch.zeros_like(a_prev)

        use_closed_loop = goal_rollout_fn is None
        if use_closed_loop:
            if init_footstep_plan_state is None or footstep_plan_to_targets is None:
                raise RuntimeError(
                    "Closed-loop footstep imagination requires init_footstep_plan_state and "
                    "footstep_plan_to_targets in supermimic.envs.footstep_sampler"
                )
            with torch.no_grad():
                init_kw = {"ankle_poses": ankle_poses_0}
                if _INIT_PLAN_HAS_STEP_SCALE:
                    init_kw["step_scale"] = step_scale
                plan = init_footstep_plan_state(start.state, start.synth_state, wm.heads.fk, **init_kw)
                st_cur = footstep_plan_to_targets(plan)
            fs_targets = None
            dt_t = torch.full((), float(wm.spec.dt), device=device, dtype=s.dtype)
            step_scale_t = torch.full((), float(step_scale), device=device, dtype=s.dtype)
            retarget_prob_t = torch.full((), float(retarget_prob), device=device, dtype=s.dtype)
        else:
            fs_targets = goal_rollout_fn(start, horizon)
            assert isinstance(fs_targets, FootstepHorizonTargets), type(fs_targets)
            plan = None
            st_cur = fs_targets.at(0)

        g_t = build_footstep_goal_tensor(s, st_cur, wm.heads.fk, ankle_poses=ankle_poses_0)
        goals_list = [g_t]
        e_step_privs = [
            call_footstep_error_features(
                wm.heads,
                s,
                st_cur,
                stand_pelvis_z=stand_pelvis_z,
                bodies=b0,
                ankle_poses=ankle_poses_0,
                prev_action=a_prev,
                prev_prev_action=a_prev_prev,
                roughness_amp=xi_traj[0, :, 5],
            )
        ]
        obs_hists = []
        term_sum = torch.zeros(len(FOOTSTEP_WALK_REWARD_TERM_NAMES), device=device)
        amp_sum = torch.zeros((), device=device)

        push_t_lo = 4
        push_t_hi = min(19, horizon)
        has_push = (
            (imag_push_prob > 0.0)
            and (push_scale > 0.0)
            and (float(push_dv_xy_max) > 0.0)
            and (push_t_hi > push_t_lo)
        )
        use_sole_vel_push = "ankle_ang_vels" in _FOOTSTEP_ERR_FN_PARAMS
        inv_omega_0 = 1.0 / math.sqrt(9.81 / max(float(stand_pelvis_z), 0.20))
        if has_push:
            with torch.no_grad():
                do_push = torch.rand(n, device=device) < float(imag_push_prob)
                t_push = torch.randint(push_t_lo, push_t_hi, (n,), device=device)
                theta = (2.0 * math.pi) * torch.rand(n, device=device, dtype=s.dtype)
                mag_xy = (0.25 + 0.75 * torch.rand(n, device=device, dtype=s.dtype)) * (
                    float(push_dv_xy_max) * float(push_scale)
                )
                dw_scale = torch.tensor(push_dw_max, device=device, dtype=s.dtype) * float(push_scale)
                dw_b = (2.0 * torch.rand(n, 3, device=device, dtype=s.dtype) - 1.0) * dw_scale
                push_delta = torch.zeros(n, s.shape[-1], device=device, dtype=s.dtype)
                push_delta[:, 36] = mag_xy * torch.cos(theta)
                push_delta[:, 37] = mag_xy * torch.sin(theta)
                push_delta[:, 39:42] = dw_b
                zero_delta = torch.zeros_like(push_delta)

        use_amp = (amp_disc is not None) and (w_amp > 0.0)
        if use_amp:
            fn_amp = _extract_amp_features
            if fn_amp is None:
                from supermimic.policy.amp import extract_amp_features as fn_amp
            with torch.no_grad():
                ankle_z_0 = torch.stack(
                    [ankle_poses_0[0][..., 2].detach(), ankle_poses_0[2][..., 2].detach()],
                    dim=-1,
                )
                phi_prev = fn_amp(s.detach(), ankle_z_0, q0)
        else:
            fn_amp = None
            phi_prev = None

        stability = stability or StabilityCfg()
        truncate = stability.enabled and stability.imag_truncate
        clamp = stability.enabled and stability.imag_action_soft_clamp
        active = torch.ones(n, dtype=torch.bool, device=device)
        masks, raw_actions, logit_trace, components, styles = [], [], [], [], []
        history = torch.stack(hist) if truncate else None
        if truncate:
            xi_current = xi_traj[0]
        for t in range(horizon):
            if truncate:
                masks.append(active)
                # Save the boundary state with its graph. Only feedback to the next step is detached.
                s = _advance(active, s, s)
                g_t = _advance(active, g_t, g_t)
                a_prev = _advance(active, a_prev, a_prev)
                a_prev_prev = _advance(active, a_prev_prev, a_prev_prev)
                xi_next = _advance(active, xi_traj[t + 1], xi_current)
                obs_flat = flatten_history_term_major(history)
                obs_flat = _advance(active, obs_flat, obs_flat)
            else:
                xi_current, xi_next = xi_traj[t], xi_traj[t + 1]
                obs_flat = flatten_history_term_major(torch.stack(hist, 0))
            obs_hists.append(obs_flat)
            a_raw = policy(obs_flat, g_t)
            if stability.enabled:
                raw_actions.append(a_raw.detach())
            a = soft_clamp_action(a_raw, stability.imag_action_knee, stability.imag_action_margin) if clamp else a_raw
            if truncate:
                a = torch.where(active[:, None], a, 0.0)
                old_plan = plan
            if use_closed_loop:
                if has_push and push_t_lo <= t < push_t_hi:
                    is_push_t = do_push & (t_push == t)
                    s_next, r, term_vec, logits, obs_clean, g_next, e_sp, ankle_z_next, plan = (
                        step_fn.step_footstep_closed_loop(
                            s,
                            a,
                            a_prev,
                            a_prev_prev,
                            xi_current,
                            xi_next,
                            plan,
                            dt_t,
                            step_scale_t,
                            retarget_prob_t,
                            push_mask=is_push_t,
                            push_delta=push_delta,
                        )
                    )
                else:
                    s_next, r, term_vec, logits, obs_clean, g_next, e_sp, ankle_z_next, plan = (
                        step_fn.step_footstep_closed_loop(
                            s,
                            a,
                            a_prev,
                            a_prev_prev,
                            xi_current,
                            xi_next,
                            plan,
                            dt_t,
                            step_scale_t,
                            retarget_prob_t,
                        )
                    )
            else:
                st_next = fs_targets.at(t + 1)
                if truncate:
                    st_next = _freeze_targets(active, st_next, st_cur)
                want_push_t = has_push and (push_t_lo <= t < push_t_hi)
                step_kw = {}
                if want_push_t and isinstance(step_fn, ImagStep):
                    step_kw["return_ankle_poses"] = True
                step_out = step_fn(
                    s,
                    a,
                    a_prev,
                    xi_current,
                    a_prev_prev=a_prev_prev,
                    step_targets_t=st_cur,
                    step_targets_next=st_next,
                    xi_next=xi_next,
                    **step_kw,
                )
                s_next, r, term_vec, logits, obs_clean, g_next, e_sp, ankle_z_next = step_out[:8]
                if want_push_t:
                    mask_t = (do_push & (t_push == t)).unsqueeze(-1)
                    d_s = torch.where(mask_t, push_delta, zero_delta)
                    ank_pos_t = (
                        (step_out[8][..., 0, :], step_out[8][..., 1, :]) if len(step_out) >= 9 else None
                    )
                    ank_quat_t = (
                        (step_out[9][..., 0, :], step_out[9][..., 1, :])
                        if (use_sole_vel_push and len(step_out) >= 10)
                        else None
                    )
                    s_next, obs_clean, g_next, e_sp = apply_footstep_push_update(
                        s_next,
                        obs_clean,
                        g_next,
                        e_sp,
                        d_s,
                        st_next,
                        inv_omega_0,
                        ankle_pos=ank_pos_t,
                        ankle_quat=ank_quat_t,
                    )
                st_cur = st_next
            if stability.enabled and stability.check_finite:
                logit_trace.append(logits.detach())
            if truncate:
                if use_closed_loop:
                    plan = {k: _advance(active, v, old_plan[k]) for k, v in plan.items()}
                s_next = _advance(active, s_next, s)
                g_next = _advance(active, g_next, g_t)
                e_sp = _advance(active, e_sp, e_step_privs[-1])
                xi_current = xi_next
            if use_amp:
                phi_next = fn_amp(s_next, ankle_z_next, q0)
                r_amp = (wm.spec.dt * float(w_amp)) * amp_disc.reward(phi_prev, phi_next)
                if truncate:
                    r_amp = torch.where(active, r_amp, 0.0)
                    phi_next = _advance(active, phi_next, phi_prev)
                r = r + r_amp
                amp_sum = amp_sum + r_amp.detach().mean()
                if truncate:
                    styles.append(r_amp.detach())
                phi_prev = phi_next
            d = torch.sigmoid(logits)
            if truncate:
                r = torch.where(active, r, 0.0)
                d = torch.where(active, d, 0.0)
                c = _advance(active, c * (1.0 - d), c)
            else:
                c = c * (1.0 - d)
            if stability.enabled:
                components.append(term_vec.detach().T)
            else:
                term_sum += term_vec.detach().mean(-1)

            if use_imu:
                obs_clean, g_new = imu_obs(obs_clean, s_next, g_est)
                g_est = _advance(active, g_new, g_est) if truncate else g_new
            if truncate:
                shifted = torch.cat((history[1:], add_noise(obs_clean)[None]), dim=0)
                history = torch.where(active[None, :, None], shifted, history.detach())
                a_prev_prev = _advance(active, a_prev, a_prev_prev)
                a_prev = _advance(active, a, a_prev)
                active = active & (c.detach() >= stability.imag_survival_cutoff)
            else:
                hist = hist[1:] + [add_noise(obs_clean)]
                a_prev_prev = a_prev
                a_prev = a
            s = s_next
            g_t = g_next
            states.append(s)
            actions.append(a)
            rewards.append(r)
            dhats.append(d)
            survivals.append(c)
            goals_list.append(g_t)
            e_step_privs.append(e_sp)

        valid = bootstrap = None
        times = torch.arange(horizon + 1, device=device)[:, None]
        if truncate:
            valid = torch.stack(masks)
            lengths = valid.sum(0)
            bootstrap = times == lengths
            times = torch.minimum(times, lengths)
            xi_norms_all = xi_norms_all[times, torch.arange(n, device=device)]
        frames_out = start.frame[None, :] + times
        reward_components = torch.stack(components) if components else None
        if reward_components is not None:
            term_sum = reward_components.mean(1).sum(0)
        rew_terms = {k: float(v / horizon) for k, v in zip(FOOTSTEP_WALK_REWARD_TERM_NAMES, term_sum.tolist())}
        rew_terms["amp_style"] = float(amp_sum.item() / horizon)
        if truncate:
            style = torch.stack(styles) if styles else torch.zeros_like(valid, dtype=s.dtype)
            reward_components = torch.cat([reward_components, style[..., None]], dim=-1)
        return ImagRollout(
            states=torch.stack(states),
            actions=torch.stack(actions),
            rewards=torch.stack(rewards),
            dhat=torch.stack(dhats),
            survival=torch.stack(survivals),
            goals=torch.stack(goals_list),
            e_root=torch.stack(e_step_privs),
            frames=frames_out,
            reward_terms=rew_terms,
            obs_hists=torch.stack(obs_hists),
            xi_norms=xi_norms_all,
            valid_mask=valid,
            bootstrap_mask=bootstrap,
            raw_actions=torch.stack(raw_actions) if raw_actions else None,
            logits=torch.stack(logit_trace) if logit_trace else None,
            reward_components=reward_components,
        )

    if is_free:
        # ---- free_walk=True pure 3D-command rollout + dual impulse + differentiable AMP ----
        cmd_vel = start.cmd_raw if start.cmd_raw is not None else torch.zeros(n, 3, device=device, dtype=s.dtype)
        walk_mask = ((cmd_vel[:, :2].norm(dim=-1) > 0.05) | (cmd_vel[:, 2].abs() > 0.08)).to(s.dtype)
        goals = cmd_vel[None].expand(horizon + 1, n, 3).contiguous()

        xi_traj = _sample_split_mu_xi(start.xi, horizon, split_mu_prob)
        xi_norms = [wm.spec.normalize_xi(xi_traj[t]) for t in range(horizon + 1)]
        a_prev_prev = start.prev_prev_action if start.prev_prev_action is not None else torch.zeros_like(a_prev)
        ema_vel = start.ema_vel_err.clone() if start.ema_vel_err is not None else torch.zeros(n, 3, device=device, dtype=s.dtype)
        e_vel_privs = [
            wm.heads.vel_error_features(
                s,
                cmd_vel,
                ema_vel,
                stand_pelvis_z,
                roughness_amp=xi_traj[0, :, 5],
            )
        ]
        obs_hists = []
        term_sum = torch.zeros(len(FREE_WALK_REWARD_TERM_NAMES), device=device)
        amp_sum = torch.zeros((), device=device)
        lag = wm.heads.reward_cfg.free_support_lag_steps
        support_history = start.support_history
        if support_history is None:
            support_history = s.new_zeros(lag, n)
        if support_history.shape != (lag, n):
            raise ValueError(f"expected support_history with shape {(lag, n)}, got {support_history.shape}")
        # At t=0 the reward for s_1 compares with s_{1-lag}. Later entries
        # are predicted support values kept on the actor's autograd graph.
        support = list(support_history.unbind(0))

        push_t_lo = 4
        push_t_hi = min(19, horizon)
        has_push = (imag_push_prob > 0.0) and (push_scale > 0.0) and (push_t_hi > push_t_lo)
        if has_push:
            with torch.no_grad():
                do_push = torch.rand(n, device=device) < float(imag_push_prob)
                t_push = torch.randint(push_t_lo, push_t_hi, (n,), device=device)
                theta = (2.0 * math.pi) * torch.rand(n, device=device, dtype=s.dtype)
                mag_xy = (0.25 + 0.75 * torch.rand(n, device=device, dtype=s.dtype)) * (
                    float(push_dv_xy_max) * float(push_scale)
                )
                dw_scale = torch.tensor(push_dw_max, device=device, dtype=s.dtype) * float(push_scale)
                dw_b = (2.0 * torch.rand(n, 3, device=device, dtype=s.dtype) - 1.0) * dw_scale
                push_delta = torch.zeros(n, s.shape[-1], device=device, dtype=s.dtype)
                push_delta[:, 36] = mag_xy * torch.cos(theta)
                push_delta[:, 37] = mag_xy * torch.sin(theta)
                push_delta[:, 39:42] = dw_b
                zero_delta = torch.zeros_like(push_delta)

        use_amp = (amp_disc is not None) and (w_amp > 0.0)
        if use_amp:
            fn_amp = _extract_amp_features
            if fn_amp is None:
                from supermimic.policy.amp import extract_amp_features as fn_amp
            with torch.no_grad():
                b0 = wm.heads.robot_bodies(s)
                al, ar = int(wm.heads.ankle_indices[0]), int(wm.heads.ankle_indices[1])
                ankle_z_0 = torch.stack([b0["pos"][..., al, 2], b0["pos"][..., ar, 2]], dim=-1)
                phi_prev = fn_amp(s, ankle_z_0, q0)
        else:
            fn_amp = None
            phi_prev = None

        for t in range(horizon):
            obs_flat = flatten_history_term_major(torch.stack(hist, 0))
            obs_hists.append(obs_flat)
            a = policy(obs_flat, cmd_vel)
            s_next, r, term_vec, logits, obs_clean, ema_next, e_vp, ankle_z_next, support_next = step_fn(
                s,
                a,
                a_prev,
                xi_traj[t],
                a_prev_prev=a_prev_prev,
                ema_vel_err=ema_vel,
                cmd_vel=cmd_vel,
                walk_mask=walk_mask,
                lagged_support_diff=support[t],
            )
            support.append(support_next)
            if has_push and push_t_lo <= t < push_t_hi:
                mask_t = (do_push & (t_push == t)).unsqueeze(-1)
                s_next = s_next + torch.where(mask_t, push_delta, zero_delta)
                obs_clean = analytic_observation(s_next, a, xi_traj[t], q0)
                e_vp = wm.heads.vel_error_features(
                    s_next,
                    cmd_vel,
                    ema_next,
                    stand_pelvis_z,
                    roughness_amp=xi_traj[t, :, 5],
                )
            if use_amp:
                phi_next = fn_amp(s_next, ankle_z_next, q0)
                r_amp = (wm.spec.dt * float(w_amp)) * amp_disc.reward(phi_prev, phi_next)
                r = r + r_amp
                amp_sum = amp_sum + r_amp.detach().mean()
                phi_prev = phi_next
            d = torch.sigmoid(logits)
            c = c * (1.0 - d)
            term_sum += term_vec.detach().mean(-1)

            if use_imu:
                obs_clean, g_est = imu_obs(obs_clean, s_next, g_est)
            hist = hist[1:] + [add_noise(obs_clean)]
            a_prev_prev = a_prev
            a_prev = a
            ema_vel = ema_next
            s = s_next
            states.append(s)
            actions.append(a)
            rewards.append(r)
            dhats.append(d)
            survivals.append(c)
            e_vel_privs.append(e_vp)

        frames_out = start.frame[None, :] + torch.arange(horizon + 1, device=device)[:, None]
        rew_terms = {k: float(v / horizon) for k, v in zip(FREE_WALK_REWARD_TERM_NAMES, term_sum.tolist())}
        rew_terms["amp_style"] = float(amp_sum.item() / horizon)
        return ImagRollout(
            states=torch.stack(states),
            actions=torch.stack(actions),
            rewards=torch.stack(rewards),
            dhat=torch.stack(dhats),
            survival=torch.stack(survivals),
            goals=goals,
            e_root=torch.stack(e_vel_privs),
            frames=frames_out,
            reward_terms=rew_terms,
            obs_hists=torch.stack(obs_hists),
            xi_norms=torch.stack(xi_norms),
        )

    if not use_omni_walk:
        assert lib is not None, "MotionLibrary required when omni_walk=False"

        def make_goal(frame_t, ref_t, anchor_pose):
            g = lib.goal_window(frame_t, future_frames)
            if not anchor_obs:
                return g
            rel = anchor_relative_obs(anchor_pose[..., 0:3], anchor_pose[..., 3:7], ref_t.body_pos_w[..., ai, :], ref_t.body_quat_w[..., ai, :])
            if obs_noise:
                rel = rel + (torch.rand_like(rel) * 2 - 1) * anchor_noise_half
            return torch.cat([g, rel], dim=-1)

        frame = start.frame.clone()
        frames = [frame]
        last = lib.last_frame_of(frame)
        frames_all = torch.minimum(frame[None, :] + torch.arange(horizon + 1, device=device)[:, None], last[None, :])
        ref_all = reference_at(lib, frames_all.reshape(-1))

        def ref_at(t):
            sl = slice(t * n, (t + 1) * n)
            return ReferenceFrame(ref_all.body_pos_w[sl], ref_all.body_quat_w[sl], ref_all.body_lin_vel_w[sl], ref_all.body_ang_vel_w[sl], ref_all.root_pos_w[sl], ref_all.root_quat_w[sl])

        ref = ref_at(0)
        if anchor_obs:
            b0 = wm.heads.robot_bodies(s)
            anchor_pose = torch.cat([b0["pos"][..., ai, :], b0["quat"][..., ai, :]], dim=-1)
        else:
            anchor_pose = None
        goals = [make_goal(frame, ref, anchor_pose)]
        e_roots = [wm.heads.root_error_features(s, ref)]
        term_sum = torch.zeros(len(REWARD_TERM_NAMES), device=device)

        for t in range(horizon):
            obs_flat = flatten_history_term_major(torch.stack(hist, 0))
            a = policy(obs_flat, goals[-1])
            s_next, r, term_vec, logits, obs_clean, anchor_pose = step_fn(s, a, a_prev, start.xi, ref)
            d = torch.sigmoid(logits)
            c = c * (1.0 - d)
            term_sum += term_vec.detach().mean(-1)

            frame = frames_all[t + 1]
            ref = ref_at(t + 1)
            if use_imu:
                obs_clean, g_est = imu_obs(obs_clean, s_next, g_est)
            hist = hist[1:] + [add_noise(obs_clean)]
            a_prev = a
            s = s_next
            states.append(s)
            actions.append(a)
            rewards.append(r)
            dhats.append(d)
            survivals.append(c)
            goals.append(make_goal(frame, ref, anchor_pose))
            e_roots.append(wm.heads.root_error_features(s, ref))
            frames.append(frame)

        return ImagRollout(
            states=torch.stack(states),
            actions=torch.stack(actions),
            rewards=torch.stack(rewards),
            dhat=torch.stack(dhats),
            survival=torch.stack(survivals),
            goals=torch.stack(goals),
            e_root=torch.stack(e_roots),
            frames=torch.stack(frames),
            reward_terms={k: float(v / horizon) for k, v in zip(REWARD_TERM_NAMES, term_sum.tolist())},
        )

    # ---- omni_walk=True hybrid rollout -------------------------------------------------
    if goal_rollout_fn is not None:
        targets = _coerce_omni_targets(wm, goal_rollout_fn(start, horizon, future_frames), n, horizon, device)
    else:
        assert lib is not None, "Either goal_rollout_fn or MotionLibrary is required for omni_walk imagine()"
        targets = _default_omni_targets_from_library(lib, start, horizon, future_frames, wm.spec.dt)

    xi_traj = _sample_split_mu_xi(start.xi, horizon, split_mu_prob)
    xi_norms = [wm.spec.normalize_xi(xi_traj[t]) for t in range(horizon + 1)]
    a_prev_prev = start.prev_prev_action if start.prev_prev_action is not None else torch.zeros_like(a_prev)
    ema_vel = start.ema_vel_err.clone() if start.ema_vel_err is not None else torch.zeros(n, 3, device=device, dtype=s.dtype)
    ref0 = targets.refs[0]
    e_vel_privs = [
        wm.heads.vel_error_features(
            s,
            targets.cmd_vel[0],
            ema_vel,
            ref0.root_pos_w[..., 2],
            roughness_amp=xi_traj[0, :, 5],
            ref_root_quat_w=ref0.root_quat_w,
        )
    ]
    obs_hists = []
    term_sum = torch.zeros(len(OMNI_REWARD_TERM_NAMES), device=device)

    for t in range(horizon):
        obs_flat = flatten_history_term_major(torch.stack(hist, 0))
        obs_hists.append(obs_flat)
        a = policy(obs_flat, targets.goals[t])
        s_next, r, term_vec, logits, obs_clean, _anchor_pose, ema_next, e_vp = step_fn(
            s,
            a,
            a_prev,
            xi_traj[t],
            targets.refs[t],
            a_prev_prev=a_prev_prev,
            ema_vel_err=ema_vel,
            cmd_vel=targets.cmd_vel[t],
            walk_mask=targets.walk_mask[t],
        )
        d = torch.sigmoid(logits)
        c = c * (1.0 - d)
        term_sum += term_vec.detach().mean(-1)

        if use_imu:
            obs_clean, g_est = imu_obs(obs_clean, s_next, g_est)
        hist = hist[1:] + [add_noise(obs_clean)]
        a_prev_prev = a_prev
        a_prev = a
        ema_vel = ema_next
        s = s_next
        states.append(s)
        actions.append(a)
        rewards.append(r)
        dhats.append(d)
        survivals.append(c)
        e_vel_privs.append(e_vp)

    frames_out = (
        targets.frames
        if targets.frames is not None
        else (start.frame[None, :] + torch.arange(horizon + 1, device=device)[:, None])
    )
    return ImagRollout(
        states=torch.stack(states),
        actions=torch.stack(actions),
        rewards=torch.stack(rewards),
        dhat=torch.stack(dhats),
        survival=torch.stack(survivals),
        goals=targets.goals,
        e_root=torch.stack(e_vel_privs),
        frames=frames_out,
        reward_terms={k: float(v / horizon) for k, v in zip(OMNI_REWARD_TERM_NAMES, term_sum.tolist())},
        obs_hists=torch.stack(obs_hists),
        xi_norms=torch.stack(xi_norms),
    )


@torch.no_grad()
def rollout_footstep_queue_closed_loop(
    wm: WorldModel,
    policy: Policy,
    heads: AnalyticHeads | None,
    target_critic: nn.Module | None,
    start_state: torch.Tensor,
    obs_hist: torch.Tensor,
    prev_action: torch.Tensor,
    xi: torch.Tensor,
    start_plan: dict[str, torch.Tensor],
    steps_4: torch.Tensor,
    stop_4: torch.Tensor,
    first_swing_is_left: torch.Tensor,
    *,
    horizon: int = 36,
    gamma: float = 0.99,
    dt: float = 0.02,
    relative: bool = True,
    amp_disc: nn.Module | None = None,
    w_amp: float = 0.0,
    add_obs_noise: bool = False,
    prev_prev_action: torch.Tensor | None = None,
    default_ds_hold_s: float = 0.60,
    return_trajectories: bool = False,
    imag_step: ImagStep | None = None,
) -> dict[str, Any]:
    """Evaluate external ``K``-step (default ``K = 4``) footstep plan queues through closed-loop WM imagination.

    Runs strictly under ``@torch.no_grad()`` using :meth:`ImagStep.step_footstep_queue_closed_loop`
    and :func:`supermimic.envs.footstep_sampler.step_footstep_plan_queue_closed_loop` with detached
    predicted live sole SE(2) re-anchoring on touchdown (never uses open-loop ``_step_footstep_walk``).

    Returns discounted closed-loop return ``wm_return = sum_{t=0}^{H-1} gamma^t c_t r_{t+1}``,
    frozen EMA twin ``target_critic`` truncation ``v_h = min(v1, v2)`` and
    ``discounted_v_h = gamma^H c_H v_h`` (``total_return = wm_return + discounted_v_h``),
    pre-pop touchdown errors (``e_land_xy``, ``e_land_yaw``, ``e_dcm_td``, ``has_td``,
    ``touchdown_count``), survival/safety diagnostics, terminal states/soles, ``final_plan``, and
    optional per-step trajectories when ``return_trajectories=True``.
    """
    if footstep_plan_to_targets is None or init_footstep_plan_from_queue is None:
        raise RuntimeError(
            "Closed-loop queue rollout requires footstep_plan_to_targets and "
            "init_footstep_plan_from_queue in supermimic.envs.footstep_sampler"
        )
    horizon_i = int(horizon)
    if horizon_i < 0:
        raise ValueError(f"horizon must be >= 0, got {horizon}")
    dt_f = float(dt)
    if not (math.isfinite(dt_f) and dt_f > 0.0):
        raise ValueError(f"dt must be finite and > 0, got {dt}")
    gamma_f = float(gamma)

    heads_eff = wm.heads if heads is None else heads
    s = start_state
    device = s.device
    dtype = s.dtype
    batch_size = int(s.shape[0])
    q0 = heads_eff.default_joint_pos

    if imag_step is None:
        stand_z = float(getattr(getattr(heads_eff, "reward_cfg", None), "stand_pelvis_z", 0.757))
        step_fn = ImagStep(
            wm,
            q0,
            compile_mode=None,
            footstep_walk=True,
            stand_pelvis_z=stand_z,
        )
    else:
        step_fn = imag_step
        if not step_fn.footstep_walk:
            raise RuntimeError("rollout_footstep_queue_closed_loop requires imag_step.footstep_walk=True")

    a_prev = prev_action
    a_prev_prev = torch.zeros_like(a_prev) if prev_prev_action is None else prev_prev_action
    xi_norm = wm.spec.normalize_xi(xi)

    noise_half: torch.Tensor | None = None
    if add_obs_noise:
        noise_half = OBS_NOISE_HALF.to(device=device, dtype=dtype)
        if wm.spec.locked_joints:
            noise_half = noise_half.clone()
            for j in wm.spec.locked_joints:
                noise_half[j] = 0.0
                noise_half[29 + j] = 0.0

    # Initial FK (t = 0) & external queue plan initialization anchored to detached live predicted soles.
    al, ar = int(heads_eff.ankle_indices[0]), int(heads_eff.ankle_indices[1])
    b0 = heads_eff.robot_bodies(s)
    pos_l0 = b0["pos"][..., al, :]
    quat_l0 = b0["quat"][..., al, :]
    pos_r0 = b0["pos"][..., ar, :]
    quat_r0 = b0["quat"][..., ar, :]
    ankle_poses_0 = (pos_l0, quat_l0, pos_r0, quat_r0)
    p_l0, _, _, psi_l0 = sole_center_and_heading_from_ankle(pos_l0.detach(), quat_l0.detach())
    p_r0, _, _, psi_r0 = sole_center_and_heading_from_ankle(pos_r0.detach(), quat_r0.detach())

    q_plan = init_footstep_plan_from_queue(
        start_plan,
        steps_4,
        stop_4,
        first_swing_is_left,
        p_l_w=p_l0,
        psi_l_w=psi_l0,
        p_r_w=p_r0,
        psi_r_w=psi_r0,
        dt=dt_f,
        relative=relative,
        default_ds_hold_s=default_ds_hold_s,
        stand_pelvis_z=step_fn.stand_pelvis_z,
    )
    st_0 = footstep_plan_to_targets(q_plan)
    g_t = build_footstep_goal_tensor(s, st_0, heads_eff.fk, ankle_poses=ankle_poses_0)
    start_e_step_priv = call_footstep_error_features(
        heads_eff,
        s,
        st_0,
        stand_pelvis_z=step_fn.stand_pelvis_z,
        bodies=b0,
        ankle_poses=ankle_poses_0,
        prev_action=a_prev,
        prev_prev_action=a_prev_prev,
        roughness_amp=xi[..., 5],
    )

    e_step_priv = start_e_step_priv
    sole_l_pos = p_l0
    sole_r_pos = p_r0
    sole_l_yaw = psi_l0
    sole_r_yaw = psi_r0
    hist_cur = obs_hist

    use_amp = (amp_disc is not None) and (float(w_amp) > 0.0)
    amp_phi_prev: torch.Tensor | None = None
    if use_amp:
        fn_amp = _extract_amp_features
        if fn_amp is None:
            from supermimic.policy.amp import extract_amp_features as fn_amp
        ankle_z_0 = torch.stack([pos_l0[..., 2].detach(), pos_r0[..., 2].detach()], dim=-1)
        amp_phi_prev = fn_amp(s.detach(), ankle_z_0, q0)

    c = torch.ones(batch_size, device=device, dtype=dtype)
    wm_return = torch.zeros(batch_size, device=device, dtype=dtype)
    rew_sum = torch.zeros(batch_size, device=device, dtype=dtype)
    surv_sum = torch.zeros(batch_size, device=device, dtype=dtype)
    td_count = torch.zeros(batch_size, device=device, dtype=torch.long)
    e_land_xy_sum = torch.zeros(batch_size, device=device, dtype=dtype)
    e_land_yaw_sum = torch.zeros(batch_size, device=device, dtype=dtype)
    e_dcm_td_sum = torch.zeros(batch_size, device=device, dtype=dtype)
    e_dcm_sum = torch.zeros(batch_size, device=device, dtype=dtype)
    peak_tilt_rad = torch.zeros(batch_size, device=device, dtype=dtype)
    max_slip = torch.zeros(batch_size, device=device, dtype=dtype)
    max_torque_ratio = torch.zeros(batch_size, device=device, dtype=dtype)

    traj_rewards: list[torch.Tensor] = []
    traj_survival: list[torch.Tensor] = []
    traj_modes: list[torch.Tensor] = []
    traj_phis: list[torch.Tensor] = []
    traj_sole_l_xy: list[torch.Tensor] = [p_l0[..., :2]] if return_trajectories else []
    traj_sole_r_xy: list[torch.Tensor] = [p_r0[..., :2]] if return_trajectories else []
    traj_p1_xy: list[torch.Tensor] = []

    disc_t = 1.0
    for _ in range(horizon_i):
        noise_t = (
            None
            if noise_half is None
            else (torch.rand((batch_size, 93), device=device, dtype=dtype) * 2.0 - 1.0) * noise_half
        )
        step_out = step_fn.step_footstep_queue_closed_loop(
            s,
            hist_cur,
            a_prev,
            a_prev_prev,
            xi,
            xi_norm,
            q_plan,
            policy=policy,
            heads=heads_eff,
            g_t=g_t,
            obs_noise=noise_t,
            amp_disc=amp_disc,
            w_amp=w_amp,
            amp_phi_prev=amp_phi_prev,
            dt=dt_f,
            default_ds_hold_s=default_ds_hold_s,
        )
        r = step_out["reward"]
        wm_return = wm_return + (disc_t * c) * r
        rew_sum = rew_sum + r
        disc_t *= gamma_f

        d = torch.sigmoid(step_out["term_logit"])
        c = c * (1.0 - d)
        surv_sum = surv_sum + c

        td_mask = step_out["td_mask"]
        td_f = td_mask.to(dtype=dtype)
        td_count = td_count + td_mask.to(dtype=torch.long)
        e_land_xy_sum = e_land_xy_sum + td_f * step_out["e_land_xy_tick"]
        e_land_yaw_sum = e_land_yaw_sum + td_f * step_out["e_land_yaw_tick"]
        e_dcm_td_sum = e_dcm_td_sum + td_f * step_out["e_dcm_tick"]
        e_dcm_sum = e_dcm_sum + step_out["e_dcm_tick"]

        peak_tilt_rad = torch.maximum(peak_tilt_rad, step_out["tilt_rad"])
        max_slip = torch.maximum(max_slip, step_out["stance_slip_tick"])
        max_torque_ratio = torch.maximum(max_torque_ratio, step_out["torque_ratio_tick"])

        if return_trajectories:
            traj_rewards.append(r)
            traj_survival.append(c)
            traj_modes.append(step_out["mode_cur"])
            traj_phis.append(step_out["phi_cur"])
            traj_sole_l_xy.append(step_out["sole_l_pos"][..., :2])
            traj_sole_r_xy.append(step_out["sole_r_pos"][..., :2])
            traj_p1_xy.append(step_out["p1_w_cur"][..., :2])

        a_prev_prev = a_prev
        a_prev = step_out["action"]
        s = step_out["next_s"]
        hist_cur = step_out["next_obs_hist"]
        q_plan = step_out["next_q_plan"]
        g_t = step_out["g_next"]
        e_step_priv = step_out["e_step_priv"]
        sole_l_pos = step_out["sole_l_pos"]
        sole_r_pos = step_out["sole_r_pos"]
        sole_l_yaw = step_out["sole_l_yaw"]
        sole_r_yaw = step_out["sole_r_yaw"]
        if use_amp:
            amp_phi_prev = step_out.get("amp_phi_next")

    if target_critic is None:
        v_h = torch.zeros(batch_size, device=device, dtype=dtype)
    else:
        feat_h = wm.spec.canonical(s)
        if hasattr(target_critic, "forward_both"):
            v1, v2 = target_critic.forward_both(feat_h, g_t, xi_norm, e_step_priv)
            v_h = torch.minimum(v1, v2).reshape(batch_size).to(dtype=dtype)
        else:
            v_h = target_critic(feat_h, g_t, xi_norm, e_step_priv).reshape(batch_size).to(dtype=dtype)

    discounted_v_h = (gamma_f**horizon_i) * c * v_h
    total_return = wm_return + discounted_v_h

    has_td = td_count > 0
    td_denom = td_count.to(dtype=dtype).clamp(min=1.0)
    zeros_b = torch.zeros(batch_size, device=device, dtype=dtype)
    e_land_xy = torch.where(has_td, e_land_xy_sum / td_denom, zeros_b)
    e_land_yaw = torch.where(has_td, e_land_yaw_sum / td_denom, zeros_b)
    e_dcm_td = torch.where(has_td, e_dcm_td_sum / td_denom, zeros_b)

    if horizon_i > 0:
        inv_h = 1.0 / float(horizon_i)
        rew_mean = rew_sum * inv_h
        survival_mean = surv_sum * inv_h
        e_dcm_mean = e_dcm_sum * inv_h
    else:
        rew_mean = zeros_b
        survival_mean = c
        e_dcm_mean = zeros_b

    result: dict[str, Any] = {
        "wm_return": wm_return,
        "survival_final": c,
        "survival_mean": survival_mean,
        "v_h": v_h,
        "discounted_v_h": discounted_v_h,
        "total_return": total_return,
        "rew_mean": rew_mean,
        "fall_prob": (1.0 - c).clamp(0.0, 1.0),
        "e_land_xy": e_land_xy,
        "e_land_yaw": e_land_yaw,
        "has_td": has_td,
        "touchdown_count": td_count,
        "peak_tilt_rad": peak_tilt_rad,
        "max_slip": max_slip,
        "max_torque_ratio": max_torque_ratio,
        "e_dcm_mean": e_dcm_mean,
        "e_dcm_td": e_dcm_td,
        "final_queue_len": q_plan["queue_len"],
        "final_state": s,
        "final_e_step_priv": e_step_priv,
        "start_e_step_priv": start_e_step_priv,
        "final_sole_l_xy": sole_l_pos[..., :2],
        "final_sole_r_xy": sole_r_pos[..., :2],
        "final_sole_l_yaw": sole_l_yaw,
        "final_sole_r_yaw": sole_r_yaw,
        "final_plan": q_plan,
    }
    if return_trajectories:
        if horizon_i > 0:
            result["step_rewards"] = torch.stack(traj_rewards, dim=0)
            result["step_survival"] = torch.stack(traj_survival, dim=0)
            result["step_modes"] = torch.stack(traj_modes, dim=0)
            result["step_phis"] = torch.stack(traj_phis, dim=0)
            result["step_p1_xy"] = torch.stack(traj_p1_xy, dim=0)
        else:
            result["step_rewards"] = torch.empty((0, batch_size), device=device, dtype=dtype)
            result["step_survival"] = torch.empty((0, batch_size), device=device, dtype=dtype)
            result["step_modes"] = torch.empty((0, batch_size), device=device, dtype=torch.long)
            result["step_phis"] = torch.empty((0, batch_size), device=device, dtype=dtype)
            result["step_p1_xy"] = torch.empty((0, batch_size, 2), device=device, dtype=dtype)
        result["step_sole_l_xy"] = torch.stack(traj_sole_l_xy, dim=0)
        result["step_sole_r_xy"] = torch.stack(traj_sole_r_xy, dim=0)
    return result
