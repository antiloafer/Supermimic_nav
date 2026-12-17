"""Analytic heads of the world model (plan D4 + Footstep-Walk): observation, reward, termination, drift features.

Everything here is a pure differentiable function of the 71-d simulator state
``s = [qpos(36) | qvel(35)]`` (root position expressed relative to the env origin,
see ``StateIO``), the previous clean action, the sim context ``xi`` and the
reference frame, so the same code serves the simulator-side tests and the
imagined rollouts.
"""

from __future__ import annotations

import inspect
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
    tracking_reward_terms,
)
from supermimic.envs.mdp.terminations import FOOTSTEP_UNDESIRABLE_CONTACT_BODIES
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import (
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
    ):
        """Reward r_{t+1} of reaching s_next (= s_{t+1}) under target frame g_t. Returns dict with 'total'."""
        b = bodies if bodies is not None else self.robot_bodies(s_next)
        return tracking_reward_terms(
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
