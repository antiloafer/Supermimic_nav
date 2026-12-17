"""Analytic heads of the world model (plan D4 + V1 omni-walk): observation, reward, termination, drift features.

Everything here is a pure differentiable function of the 71-d simulator state
``s = [qpos(36) | qvel(35)]`` (root position expressed relative to the env origin,
see ``StateIO``), the previous clean action, the sim context ``xi`` and the
reference frame, so the same code serves the simulator-side tests and the
imagined rollouts.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import torch

from supermimic.envs.footstep_sampler import (
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    STEP_T_MIN,
    compute_e_step_priv,
)
from supermimic.envs.mdp.rewards import (
    TrackingRewardCfg,
    footstep_walk_reward_terms,
    free_walk_reward_with_support,
    reanchor_reference,
    tilt_error_angle,
    tracking_reward_terms,
)
from supermimic.envs.mdp.terminations import FOOTSTEP_UNDESIRABLE_CONTACT_BODIES
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import (
    heading_quat,
    projected_gravity,
    quat_apply,
    quat_apply_inverse,
    quat_inv,
    quat_mul,
    quat_normalize,
    yaw_quat,
)
from supermimic.world_model.state_spec import OMNI_ENC_BIAS_SLICE, OMNI_XI_DIM

OBS_DIM = 93
# Term layout of the ``policy`` observation group (order matters: term-major history).
OBS_TERMS = (("joint_pos", 29), ("joint_vel", 29), ("base_ang_vel", 3), ("projected_gravity", 3), ("actions", 29))

_REWARD_FN_PARAMS = frozenset(inspect.signature(tracking_reward_terms).parameters)
_FOOTSTEP_REWARD_FN_PARAMS = frozenset(inspect.signature(footstep_walk_reward_terms).parameters)
_FOOTSTEP_ERR_FN_PARAMS = frozenset(inspect.signature(compute_e_step_priv).parameters)
_SOLE_OFFSETS = ((-0.04, 0.0, -0.035), (0.04, 0.0, -0.035), (0.12, 0.0, -0.035))


def combine_termination_logits(logit_a: torch.Tensor, logit_b: torch.Tensor) -> torch.Tensor:
    """Exact logit of ``1 - (1 - sigmoid(a)) * (1 - sigmoid(b))`` without float32 cancellation."""
    return torch.logaddexp(torch.logaddexp(logit_a, logit_b), logit_a + logit_b)


def split_state(s: torch.Tensor):
    """-> root_pos (…,3), root_quat (…,4), joint_pos (…,29), root_lin_vel_w (…,3), root_ang_vel_b (…,3), joint_vel (…,29)."""
    return s[..., 0:3], s[..., 3:7], s[..., 7:36], s[..., 36:39], s[..., 39:42], s[..., 42:71]


def analytic_observation(
    s: torch.Tensor,
    prev_action: torch.Tensor,
    xi: torch.Tensor,
    default_joint_pos: torch.Tensor,
    bias_slice: slice | None = None,
) -> torch.Tensor:
    """Noise-free 93-d proprioceptive observation (paper Table A.1) from state + context.

    Encoder bias lives at ``xi[..., 1:30]`` in standard 33-d context and ``xi[..., 8:37]`` in 41-d omni context.
    """
    _, root_quat, q, _, ang_b, qd = split_state(s)
    if bias_slice is None:
        bias_slice = OMNI_ENC_BIAS_SLICE if xi.shape[-1] == OMNI_XI_DIM else slice(1, 30)
    bias = xi[..., bias_slice]
    return torch.cat([q + bias - default_joint_pos, qd, ang_b, projected_gravity(root_quat), prev_action], dim=-1)


def anchor_relative_obs(
    robot_anchor_pos: torch.Tensor,
    robot_anchor_quat: torch.Tensor,
    ref_anchor_pos: torch.Tensor,
    ref_anchor_quat: torch.Tensor,
) -> torch.Tensor:
    """Reference anchor pose expressed in the robot anchor frame: [pos (3), rot6d (6)] (= mjlab's
    motion_anchor_pos_b / motion_anchor_ori_b, plan D5 alternative)."""
    from supermimic.kinematics.rotations import matrix_from_quat

    q10 = quat_inv(robot_anchor_quat)
    pos = quat_apply_inverse(robot_anchor_quat, ref_anchor_pos - robot_anchor_pos)
    q12 = quat_mul(q10, ref_anchor_quat)
    mat = matrix_from_quat(q12)
    return torch.cat([pos, mat[..., :2].reshape(*q12.shape[:-1], 6)], dim=-1)


ANCHOR_OBS_DIM = 9


def flatten_history_term_major(hist: torch.Tensor) -> torch.Tensor:
    """(H, N, 93) oldest→newest  ->  (N, H*93) in mjlab's term-major layout [A_t0..A_tH-1, B_t0..]."""
    H, N, _ = hist.shape
    chunks = []
    start = 0
    for _, d in OBS_TERMS:
        chunks.append(hist[:, :, start : start + d].permute(1, 0, 2).reshape(N, H * d))
        start += d
    return torch.cat(chunks, dim=-1)


def compute_vel_step_error(s: torch.Tensor, cmd_vel: torch.Tensor) -> torch.Tensor:
    """Weighted instantaneous local velocity residual e_{v,t} (…, 3) driving the causal EMA drift state:
    [v_{x,h} - v*_x, sqrt(1.5)*(v_{y,h} - v*_y), 0.5*(w_{z,w} - w*_z)].
    """
    _, q, _, v_w, w_b, _ = split_state(s)
    q = quat_normalize(q)
    v_h = quat_apply_inverse(heading_quat(q), v_w)
    w_zw = quat_apply(q, w_b)[..., 2]
    evx = v_h[..., 0] - cmd_vel[..., 0]
    evy = math.sqrt(1.5) * (v_h[..., 1] - cmd_vel[..., 1])
    ewz = 0.5 * (w_zw - cmd_vel[..., 2])
    return torch.stack([evx, evy, ewz], dim=-1)


def _sole_points_fk_fallback(
    ankle_pos_w: torch.Tensor,
    ankle_quat_w: torch.Tensor,
    ankle_lin_vel_w: torch.Tensor,
    ankle_ang_vel_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(..., F, 3) -> sole world positions (..., F, 3, 3) and lever-arm transported world velocities (..., F, 3, 3)."""
    offs = torch.tensor(_SOLE_OFFSETS, dtype=ankle_pos_w.dtype, device=ankle_pos_w.device)  # (3, 3)
    shape = ankle_pos_w.shape[:-1] + (3, 3)
    q_exp = ankle_quat_w.unsqueeze(-2).expand(*ankle_quat_w.shape[:-1], 3, 4)
    r_w = quat_apply(q_exp, offs.expand(*shape))
    pos_pt = ankle_pos_w.unsqueeze(-2) + r_w
    vel_pt = ankle_lin_vel_w.unsqueeze(-2) + torch.cross(ankle_ang_vel_w.unsqueeze(-2).expand_as(r_w), r_w, dim=-1)
    return pos_pt, vel_pt


def _omni_reward_fallback(
    terms: dict[str, torch.Tensor],
    *,
    s_next: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    prev_prev_action: torch.Tensor | None,
    bodies: dict[str, torch.Tensor],
    ref: ReferenceFrame,
    anchor_index: int,
    ankle_indices: tuple[int, int],
    cmd_vel: torch.Tensor,
    walk_mask: torch.Tensor | None,
    ema_vel_err: torch.Tensor | None,
    roughness_amp: torch.Tensor | float | None,
    dt: float,
) -> dict[str, torch.Tensor]:
    """Standalone pre-merge omni-walk reward formula matching the reconciled V1 design (#12) when
    envs/mdp/rewards.py has not yet been merged with impl-env's extensions."""
    _, q_root, _, v_w, w_b, qd = split_state(s_next)
    q_root = quat_normalize(q_root)
    v_h = quat_apply_inverse(heading_quat(q_root), v_w)
    w_zw = quat_apply(q_root, w_b)[..., 2]

    ex = v_h[..., 0] - cmd_vel[..., 0]
    ey_scaled = math.sqrt(1.5) * (v_h[..., 1] - cmd_vel[..., 1])
    e_xy_sq = ex * ex + ey_scaled * ey_scaled
    e_psi = w_zw - cmd_vel[..., 2]

    r_lin = 1.2 * torch.exp(-e_xy_sq / (0.50 * 0.50)) + 1.3 * torch.exp(-(torch.sqrt(e_xy_sq + 1e-4) - 0.01) / 0.12)
    r_ang = 0.7 * torch.exp(-(e_psi * e_psi) / (0.80 * 0.80)) + 0.8 * torch.exp(-(torch.sqrt(e_psi * e_psi + 1e-4) - 0.01) / 0.18)

    if ema_vel_err is None:
        ema_vel_err = torch.stack([ex, ey_scaled, 0.5 * e_psi], dim=-1)
    r_vel_win = -2.5 * (ema_vel_err * ema_vel_err).sum(-1)

    ra_pos = bodies["pos"][..., anchor_index, :]
    ra_quat = bodies["quat"][..., anchor_index, :]
    ma_pos = ref.body_pos_w[..., anchor_index, :]
    ma_quat = ref.body_quat_w[..., anchor_index, :]
    r_amp = 0.0 if roughness_amp is None else roughness_amp
    dz_torso = ra_pos[..., 2] - r_amp - ma_pos[..., 2]
    grav_diff_sq = ((projected_gravity(ra_quat) - projected_gravity(ma_quat)) ** 2).sum(-1)
    r_upright = 0.30 * torch.exp(-(dz_torso * dz_torso) / (0.12 * 0.12)) + 0.40 * torch.exp(-grav_diff_sq / (0.25 * 0.25))

    # Yaw-reanchored body linear/angular velocities and anisotropic body position tracking.
    delta_ori = yaw_quat(quat_mul(ra_quat, quat_inv(ma_quat)))
    delta_ori_b = delta_ori[..., None, :].expand_as(ref.body_quat_w)
    rel_pos, _rel_quat = reanchor_reference(ref.body_pos_w, ref.body_quat_w, ma_pos, ma_quat, ra_pos, ra_quat)
    ref_lin_re = quat_apply(delta_ori_b, ref.body_lin_vel_w)
    ref_ang_re = quat_apply(delta_ori_b, ref.body_ang_vel_w)

    nb = bodies["pos"].shape[-2]
    dp = rel_pos - bodies["pos"]
    e_bp_nom = (dp * dp).sum(-1) / (0.30 * 0.30)
    e_bp_ank = 0.15 * ((dp[..., :2] ** 2).sum(-1) / (0.45 * 0.45)) + 0.85 * ((dp[..., 2] ** 2) / (0.05 * 0.05))
    ank_mask = torch.tensor([i in ankle_indices for i in range(nb)], dtype=torch.bool, device=s_next.device)
    bw_list = [1.0 if (i >= 7 or i in ankle_indices) else 0.45 for i in range(nb)]
    bw = torch.tensor(bw_list, dtype=s_next.dtype, device=s_next.device)
    e_bp_per = torch.where(ank_mask, e_bp_ank, e_bp_nom)
    e_bp = (e_bp_per * bw).sum(-1) / bw.sum()

    terms["motion_global_root_pos"] = torch.zeros_like(r_lin)
    terms["motion_global_root_ori"] = torch.zeros_like(r_lin)
    terms["motion_body_pos"] = dt * 0.6 * torch.exp(-e_bp)
    terms["motion_body_ori"] = terms["motion_body_ori"] * 0.5
    terms["motion_body_lin_vel"] = dt * 0.4 * torch.exp(-((ref_lin_re - bodies["lin_vel"]) ** 2).sum(-1).mean(-1) / 1.0**2)
    terms["motion_body_ang_vel"] = dt * 0.3 * torch.exp(-((ref_ang_re - bodies["ang_vel"]) ** 2).sum(-1).mean(-1) / 3.14**2)
    terms["action_rate_l2"] = dt * (-0.12) * ((action - prev_action) ** 2).sum(-1)

    # 3-point sole slip & swing clearance.
    f_idx = list(ankle_indices)
    pos_pt, vel_pt = _sole_points_fk_fallback(
        bodies["pos"][..., f_idx, :],
        bodies["quat"][..., f_idx, :],
        bodies["lin_vel"][..., f_idx, :],
        bodies["ang_vel"][..., f_idx, :],
    )
    r_amp_t = r_amp[..., None, None] if isinstance(r_amp, torch.Tensor) else r_amp
    c_st = torch.sigmoid((0.020 + r_amp_t - pos_pt[..., 2]) / 0.005)  # (N, 2, 3)
    v_xy_sq = (vel_pt[..., :2] ** 2).sum(-1)
    r_slip = -(0.5 / 3.0) * (c_st * v_xy_sq).sum(dim=(-1, -2))

    m_walk = torch.ones_like(r_lin) if walk_mask is None else walk_mask.to(r_lin.dtype)
    v_cmd_xy = torch.sqrt((cmd_vel[..., :2] ** 2).sum(-1) + 1e-8)
    h_des = (0.055 + 0.025 * v_cmd_xy).unsqueeze(-1)
    z_min_f = pos_pt[..., 2].min(dim=-1).values - (r_amp.unsqueeze(-1) if isinstance(r_amp, torch.Tensor) else r_amp)
    c_st_f = c_st.max(dim=-1).values
    v_ctr_xy = torch.sqrt((vel_pt[..., 1, :2] ** 2).sum(-1) + 1e-8)
    r_clear = -12.0 * m_walk * ((1.0 - c_st_f) * v_ctr_xy * ((h_des - z_min_f).clamp(min=0.0) ** 2)).sum(-1)
    r_stand = -0.8 * (1.0 - m_walk) * ((v_h[..., :2] ** 2).sum(-1) + 0.1 * (qd * qd).sum(-1))

    if prev_prev_action is not None:
        r_acc = -0.05 * ((action - 2.0 * prev_action + prev_prev_action) ** 2).sum(-1)
    else:
        r_acc = torch.zeros_like(r_lin)
    r_yaw_err = -0.15 * ((e_psi.abs() - 0.60).clamp(min=0.0) ** 2)
    r_gyro_sat = -0.10 * ((w_b.abs() - 7.5).clamp(min=0.0) ** 2).sum(-1)
    terms["yaw_rate_hinge"] = torch.zeros_like(r_lin)

    terms["omni_lin_vel"] = dt * r_lin
    terms["omni_ang_vel"] = dt * r_ang
    terms["omni_vel_win"] = dt * r_vel_win
    terms["omni_upright"] = dt * r_upright
    terms["omni_slip"] = dt * r_slip
    terms["omni_clear"] = dt * r_clear
    terms["omni_stand"] = dt * r_stand
    terms["action_acc_l2"] = dt * r_acc
    terms["yaw_err_hinge"] = dt * r_yaw_err
    terms["gyro_sat_hinge"] = dt * r_gyro_sat

    total = torch.zeros_like(r_lin)
    for k, v in terms.items():
        if k != "total":
            total = total + v
    terms["total"] = total
    return terms


@dataclass
class ReferenceFrame:
    """Reference quantities of one target frame for a batch (N, ·)."""

    body_pos_w: torch.Tensor  # (N, B, 3)
    body_quat_w: torch.Tensor  # (N, B, 4)
    body_lin_vel_w: torch.Tensor  # (N, B, 3)
    body_ang_vel_w: torch.Tensor  # (N, B, 3)
    root_pos_w: torch.Tensor  # (N, 3)
    root_quat_w: torch.Tensor  # (N, 4)


class AnalyticHeads:
    """Reward / termination features computed from the predicted state through differentiable FK."""

    def __init__(
        self,
        fk: G1Kinematics,
        tracked_body_names: tuple[str, ...],
        anchor_body_name: str,
        root_body_name: str,
        soft_limits: torch.Tensor,
        default_joint_pos: torch.Tensor,
        reward_cfg: TrackingRewardCfg | None = None,
        pd: dict[str, torch.Tensor] | None = None,
    ):
        self.fk = fk
        self.tracked_idx = fk.body_indices(tracked_body_names)
        self.anchor_index = tracked_body_names.index(anchor_body_name)
        self.root_fk_index = fk.body_index(root_body_name)
        self.ankle_indices = tuple(
            tracked_body_names.index(n)
            for n in ("left_ankle_roll_link", "right_ankle_roll_link")
            if n in tracked_body_names
        ) or (3, 6)
        self.undesirable_body_indices = tuple(
            tracked_body_names.index(n)
            for n in FOOTSTEP_UNDESIRABLE_CONTACT_BODIES
            if n in tracked_body_names
        )
        self.soft_limits = soft_limits
        self.default_joint_pos = default_joint_pos
        self.reward_cfg = reward_cfg or TrackingRewardCfg()
        self.pd = pd  # PD constants of the joint-torque term (only used when reward_cfg.w_joint_torque != 0)

    def robot_bodies(self, s: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.fk(s[..., :36], s[..., 36:])
        idx = self.tracked_idx
        return {
            "pos": out["pos"][..., idx, :],
            "quat": out["quat"][..., idx, :],
            "lin_vel": out["lin_vel"][..., idx, :],
            "ang_vel": out["ang_vel"][..., idx, :],
            "root_pos": out["pos"][..., self.root_fk_index, :],
            "root_quat": out["quat"][..., self.root_fk_index, :],
        }

    def reward(
        self,
        s_next: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        ref: ReferenceFrame,
        bodies=None,
        *,
        cmd_vel: torch.Tensor | None = None,
        walk_mask: torch.Tensor | None = None,
        ema_vel_err: torch.Tensor | None = None,
        prev_prev_action: torch.Tensor | None = None,
        roughness_amp: torch.Tensor | float | None = None,
    ):
        """Reward r_{t+1} of reaching s_next (= s_{t+1}) under target frame g_t. Returns dict with 'total'."""
        b = bodies if bodies is not None else self.robot_bodies(s_next)
        extra_kw = {}
        if "cmd_vel" in _REWARD_FN_PARAMS:
            if cmd_vel is not None:
                extra_kw["cmd_vel"] = cmd_vel
            if walk_mask is not None and "walk_mask" in _REWARD_FN_PARAMS:
                extra_kw["walk_mask"] = walk_mask
            if ema_vel_err is not None and "ema_vel_err" in _REWARD_FN_PARAMS:
                extra_kw["ema_vel_err"] = ema_vel_err
            if prev_prev_action is not None and "prev_prev_action" in _REWARD_FN_PARAMS:
                extra_kw["prev_prev_action"] = prev_prev_action
            if roughness_amp is not None and "roughness_amp" in _REWARD_FN_PARAMS:
                extra_kw["roughness_amp"] = roughness_amp
            if "root_lin_vel_w" in _REWARD_FN_PARAMS:
                extra_kw["root_lin_vel_w"] = s_next[..., 36:39]

        terms = tracking_reward_terms(
            robot_body_pos_w=b["pos"],
            robot_body_quat_w=b["quat"],
            robot_body_lin_vel_w=b["lin_vel"],
            robot_body_ang_vel_w=b["ang_vel"],
            ref_body_pos_w=ref.body_pos_w,
            ref_body_quat_w=ref.body_quat_w,
            ref_body_lin_vel_w=ref.body_lin_vel_w,
            ref_body_ang_vel_w=ref.body_ang_vel_w,
            anchor_index=self.anchor_index,
            action=action,
            prev_action=prev_action,
            joint_pos=s_next[..., 7:36],
            soft_limits=self.soft_limits,
            cfg=self.reward_cfg,
            robot_root_quat_w=b["root_quat"],
            ref_root_quat_w=ref.root_quat_w,
            pd=self.pd,
            joint_vel=s_next[..., 42:71],
            root_ang_vel_b=s_next[..., 39:42],
            **extra_kw,
        )
        if "cmd_vel" not in _REWARD_FN_PARAMS and (cmd_vel is not None or getattr(self.reward_cfg, "omni_walk", False)):
            if cmd_vel is None:
                cmd_vel = torch.zeros_like(s_next[..., 36:39])
            terms = _omni_reward_fallback(
                terms,
                s_next=s_next,
                action=action,
                prev_action=prev_action,
                prev_prev_action=prev_prev_action,
                bodies=b,
                ref=ref,
                anchor_index=self.anchor_index,
                ankle_indices=self.ankle_indices,
                cmd_vel=cmd_vel,
                walk_mask=walk_mask,
                ema_vel_err=ema_vel_err,
                roughness_amp=roughness_amp,
                dt=self.reward_cfg.dt,
            )
        return terms

    def free_walk_reward(
        self,
        s_next: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        bodies: dict[str, torch.Tensor] | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """The 22 analytic rewards and their total for reaching ``s_next``."""
        terms, _ = self.free_walk_reward_with_support(s_next, action, prev_action, bodies, **kwargs)
        return terms

    def free_walk_reward_with_support(
        self,
        s_next: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        bodies: dict[str, torch.Tensor] | None = None,
        *,
        cmd_vel: torch.Tensor,
        walk_mask: torch.Tensor | None = None,
        ema_vel_err: torch.Tensor | None = None,
        prev_prev_action: torch.Tensor | None = None,
        roughness_amp: torch.Tensor | float | None = None,
        lagged_support_diff: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        b = bodies if bodies is not None else self.robot_bodies(s_next)
        return free_walk_reward_with_support(
            robot_body_pos_w=b["pos"],
            robot_body_quat_w=b["quat"],
            robot_body_lin_vel_w=b["lin_vel"],
            robot_body_ang_vel_w=b["ang_vel"],
            anchor_index=self.anchor_index,
            action=action,
            prev_action=prev_action,
            joint_pos=s_next[..., 7:36],
            soft_limits=self.soft_limits,
            cfg=self.reward_cfg,
            cmd_vel=cmd_vel,
            default_joint_pos=self.default_joint_pos,
            robot_root_pos_w=b["root_pos"],
            robot_root_quat_w=b["root_quat"],
            root_lin_vel_w=s_next[..., 36:39],
            root_ang_vel_b=s_next[..., 39:42],
            joint_vel=s_next[..., 42:71],
            pd=self.pd,
            walk_mask=walk_mask,
            ema_vel_err=ema_vel_err,
            prev_prev_action=prev_prev_action,
            roughness_amp=roughness_amp,
            lagged_support_diff=lagged_support_diff,
        )

    def footstep_walk_reward(
        self,
        s_next: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        bodies: dict[str, torch.Tensor] | None = None,
        *,
        mode: torch.Tensor,
        p0_w: torch.Tensor,
        psi0_w: torch.Tensor,
        p1_w: torch.Tensor,
        psi1_w: torch.Tensor,
        phi: torch.Tensor,
        p2_w: torch.Tensor | None = None,
        stop_flag_2: torch.Tensor | None = None,
        t2_dur: torch.Tensor | None = None,
        stop_flag_1: torch.Tensor | None = None,
        t1_dur: torch.Tensor | None = None,
        prev_prev_action: torch.Tensor | None = None,
        roughness_amp: torch.Tensor | float | None = None,
        imag_reward_min: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Smooth differentiable footstep-walk rewards and their total for reaching ``s_next``."""
        b = bodies if bodies is not None else self.robot_bodies(s_next)
        extra_kw: dict[str, torch.Tensor] = {}
        if stop_flag_1 is not None and "stop_flag_1" in _FOOTSTEP_REWARD_FN_PARAMS:
            extra_kw["stop_flag_1"] = stop_flag_1
        if t1_dur is not None and "t1_dur" in _FOOTSTEP_REWARD_FN_PARAMS:
            extra_kw["t1_dur"] = t1_dur
        out = footstep_walk_reward_terms(
            robot_body_pos_w=b["pos"],
            robot_body_quat_w=b["quat"],
            robot_body_lin_vel_w=b["lin_vel"],
            robot_body_ang_vel_w=b["ang_vel"],
            anchor_index=self.anchor_index,
            action=action,
            prev_action=prev_action,
            joint_pos=s_next[..., 7:36],
            soft_limits=self.soft_limits,
            cfg=self.reward_cfg,
            mode=mode,
            p0_w=p0_w,
            psi0_w=psi0_w,
            p1_w=p1_w,
            psi1_w=psi1_w,
            phi=phi,
            p2_w=p2_w,
            stop_flag_2=stop_flag_2,
            t2_dur=t2_dur,
            default_joint_pos=self.default_joint_pos,
            robot_root_pos_w=b["root_pos"],
            robot_root_quat_w=b["root_quat"],
            root_lin_vel_w=s_next[..., 36:39],
            root_ang_vel_b=s_next[..., 39:42],
            joint_vel=s_next[..., 42:71],
            pd=self.pd,
            prev_prev_action=prev_prev_action,
            roughness_amp=roughness_amp,
            **extra_kw,
        )
        if imag_reward_min is not None:
            out["total"] = out["total"].clamp(min=float(imag_reward_min))
        return out

    def footstep_error_features(
        self,
        s: torch.Tensor,
        targets_t,
        stand_pelvis_z: float = 0.757,
        bodies: dict[str, torch.Tensor] | None = None,
        ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        *,
        ankle_lin_vels: tuple[torch.Tensor, torch.Tensor] | None = None,
        ankle_ang_vels: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_action: torch.Tensor | None = None,
        prev_prev_action: torch.Tensor | None = None,
        roughness_amp: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Critic-only privileged footstep & DCM capture residual ``e_step_priv``."""
        al, ar = int(self.ankle_indices[0]), int(self.ankle_indices[1])
        if ankle_poses is None and bodies is not None:
            ankle_poses = (
                bodies["pos"][..., al, :],
                bodies["quat"][..., al, :],
                bodies["pos"][..., ar, :],
                bodies["quat"][..., ar, :],
            )
        if ankle_lin_vels is None and bodies is not None and "lin_vel" in bodies:
            ankle_lin_vels = (
                bodies["lin_vel"][..., al, :],
                bodies["lin_vel"][..., ar, :],
            )
        if ankle_ang_vels is None and bodies is not None and "ang_vel" in bodies:
            ankle_ang_vels = (
                bodies["ang_vel"][..., al, :],
                bodies["ang_vel"][..., ar, :],
            )
        extra_kw: dict[str, object] = {}
        if ankle_lin_vels is not None and "ankle_lin_vels" in _FOOTSTEP_ERR_FN_PARAMS:
            extra_kw["ankle_lin_vels"] = ankle_lin_vels
        if ankle_ang_vels is not None and "ankle_ang_vels" in _FOOTSTEP_ERR_FN_PARAMS:
            extra_kw["ankle_ang_vels"] = ankle_ang_vels
        if prev_action is not None and "prev_action" in _FOOTSTEP_ERR_FN_PARAMS:
            extra_kw["prev_action"] = prev_action
        if prev_prev_action is not None and "prev_prev_action" in _FOOTSTEP_ERR_FN_PARAMS:
            extra_kw["prev_prev_action"] = prev_prev_action
        if roughness_amp is not None and "roughness_amp" in _FOOTSTEP_ERR_FN_PARAMS:
            extra_kw["roughness_amp"] = roughness_amp
        return compute_e_step_priv(
            s,
            targets_t,
            self.fk,
            stand_pelvis_z=stand_pelvis_z,
            ankle_poses=ankle_poses,
            **extra_kw,
        )

    def footstep_termination_logits(
        self,
        base_logits: torch.Tensor,
        bodies: dict[str, torch.Tensor],
        *,
        mode: torch.Tensor,
        p1_w: torch.Tensor,
        phi: torch.Tensor,
        t1_dur: torch.Tensor | None = None,
        dt: float | torch.Tensor = 0.02,
        roughness_amp: torch.Tensor | float | None = None,
        td_miss_threshold: float = 0.30,
        body_contact_min_height: float = 0.12,
        td_miss_sharpness: float = 0.02,
        body_contact_sharpness: float = 0.015,
        ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Combine pure ``(root_height | root_tilt)`` ``base_logits`` with smooth differentiable analytic
        ``footstep_td_miss`` and ``undesirable_body_contact`` termination logits so that
        ``sigmoid(out) == 1 - (1 - dhat_base) * (1 - dhat_td) * (1 - dhat_body)``.
        """
        logits = base_logits
        if td_miss_threshold > 0.0:
            if ankle_poses is not None:
                pos_l, quat_l, pos_r, quat_r = ankle_poses
            else:
                al, ar = int(self.ankle_indices[0]), int(self.ankle_indices[1])
                pos_l, quat_l = bodies["pos"][..., al, :], bodies["quat"][..., al, :]
                pos_r, quat_r = bodies["pos"][..., ar, :], bodies["quat"][..., ar, :]
            off = pos_l.new_tensor(_SOLE_OFFSETS[1]).expand_as(pos_l)
            p_l = pos_l + quat_apply(quat_normalize(quat_l), off)
            p_r = pos_r + quat_apply(quat_normalize(quat_r), off)
            is_l_sw = mode == MODE_LEFT_SWING
            p_sw = torch.where(is_l_sw.unsqueeze(-1), p_l, p_r)
            diff_xy = p_sw[..., :2] - p1_w[..., :2]
            err_xy = torch.sqrt((diff_xy * diff_xy).sum(dim=-1) + 1.0e-12)
            t1 = 0.42 if t1_dur is None else t1_dur.clamp(min=STEP_T_MIN)
            dt_val = dt if isinstance(dt, torch.Tensor) else float(dt)
            phi_next = phi + dt_val / t1
            td_mask = (mode != MODE_DS_STOP) & (phi_next >= 1.0 - 1.0e-6)
            logit_td = ((err_xy - float(td_miss_threshold)) / float(td_miss_sharpness)).clamp(-80.0, 80.0)
            logits = torch.where(td_mask, combine_termination_logits(logits, logit_td), logits)

        if body_contact_min_height > 0.0 and self.undesirable_body_indices:
            z_bodies = bodies["pos"][..., list(self.undesirable_body_indices), 2]
            if roughness_amp is not None:
                if isinstance(roughness_amp, torch.Tensor):
                    r_amp = roughness_amp.to(device=z_bodies.device, dtype=z_bodies.dtype)
                    if r_amp.dim() == z_bodies.dim() - 1:
                        r_amp = r_amp.unsqueeze(-1)
                    z_local = z_bodies - r_amp
                else:
                    z_local = z_bodies - float(roughness_amp)
            else:
                z_local = z_bodies
            logit_b_all = ((float(body_contact_min_height) - z_local) / float(body_contact_sharpness)).clamp(-80.0, 80.0)
            for j in range(len(self.undesirable_body_indices)):
                logits = combine_termination_logits(logits, logit_b_all[..., j])
        return logits

    @staticmethod
    def free_walk_termination_features(s_next: torch.Tensor, stand_pelvis_z: float = 0.757) -> torch.Tensor:
        """World-upright ``[height_err, tilt_err]`` (..., 2) matching ``TerminationHead`` input."""
        root_quat = quat_normalize(s_next[..., 3:7])
        height = float(stand_pelvis_z) - s_next[..., 2]
        tilt = -1.0 - projected_gravity(root_quat)[..., 2]
        return torch.stack([height, tilt], dim=-1)

    @staticmethod
    def termination_features(root_pos: torch.Tensor, root_quat: torch.Tensor, ref: ReferenceFrame) -> torch.Tensor:
        """[height error, tilt error] (N, 2) — the quantities the paper thresholds (0.25 m, 0.8)."""
        g = torch.tensor([0.0, 0.0, -1.0], dtype=root_quat.dtype, device=root_quat.device).expand(root_quat.shape[:-1] + (3,))
        tilt = quat_apply_inverse(ref.root_quat_w, g)[..., 2] - quat_apply_inverse(root_quat, g)[..., 2]
        height = ref.root_pos_w[..., 2] - root_pos[..., 2]
        return torch.stack([height, tilt], dim=-1)

    def terminated(self, s: torch.Tensor, ref: ReferenceFrame, height_thr: float = 0.25, tilt_thr: float = 0.8) -> torch.Tensor:
        f = self.termination_features(s[..., 0:3], s[..., 3:7], ref)  # pelvis == free-joint root
        return (f[..., 0].abs() > height_thr) | (f[..., 1].abs() > tilt_thr)

    @staticmethod
    def root_error_features(s: torch.Tensor, ref: ReferenceFrame) -> torch.Tensor:
        """Critic-only privileged drift features (plan D10): root position error in the reference
        heading frame (3) and yaw error (1). (N, 4)"""
        from supermimic.kinematics.rotations import heading_yaw, wrap_to_pi

        dp = quat_apply_inverse(yaw_quat(ref.root_quat_w), s[..., 0:3] - ref.root_pos_w)
        dyaw = wrap_to_pi(heading_yaw(s[..., 3:7]) - heading_yaw(ref.root_quat_w))
        return torch.cat([dp, dyaw[..., None]], dim=-1)

    @staticmethod
    def vel_error_features(
        s: torch.Tensor,
        cmd_vel: torch.Tensor,
        ema_vel_err: torch.Tensor,
        ref_root_z: torch.Tensor | float,
        roughness_amp: torch.Tensor | float = 0.0,
        ref_root_quat_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Critic-only privileged local velocity & posture drift features ``e_vel_priv`` (…, 8):
        [v_{x,h} - v*_x, v_{y,h} - v*_y, w_{z,w} - w*_z, ema_e_vx, ema_e_vy, ema_e_wz,
         z_pelvis - roughness_amp - ref_root_z, tilt_err].
        """
        p, q, _, v_w, w_b, _ = split_state(s)
        q = quat_normalize(q)
        v_h = quat_apply_inverse(heading_quat(q), v_w)
        w_zw = quat_apply(q, w_b)[..., 2]
        e_inst = torch.stack([v_h[..., 0] - cmd_vel[..., 0], v_h[..., 1] - cmd_vel[..., 1], w_zw - cmd_vel[..., 2]], dim=-1)
        if isinstance(ref_root_z, torch.Tensor) and ref_root_z.dim() > p[..., 2].dim():
            ref_root_z = ref_root_z.squeeze(-1)
        if isinstance(roughness_amp, torch.Tensor) and roughness_amp.dim() > p[..., 2].dim():
            roughness_amp = roughness_amp.squeeze(-1)
        dz = (p[..., 2] - roughness_amp - ref_root_z).unsqueeze(-1)
        if ref_root_quat_w is None:
            ref_root_quat_w = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=q.dtype, device=q.device).expand_as(q)
        tilt = tilt_error_angle(q, ref_root_quat_w).unsqueeze(-1)
        return torch.cat([e_inst, ema_vel_err, dz, tilt], dim=-1)
