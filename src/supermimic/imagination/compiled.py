"""One imagined step as a single compiled function (plan 3.6: launch-overhead control).

``ImagStep`` bundles world-model dynamics, analytic FK reward, termination logits and the
next noise-free observation into one call so ``torch.compile`` can fuse the hundreds of
small kernels of the per-body FK loop. Reference quantities are passed as plain tensors
(already gathered from the motion library / velocity synthesizer) so the compiled graph has static shapes.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from supermimic.world_model.heads import ReferenceFrame, analytic_observation, compute_vel_step_error
from supermimic.world_model.world_model import WorldModel

REWARD_TERM_NAMES = (
    "motion_global_root_pos",
    "motion_global_root_ori",
    "motion_body_pos",
    "motion_body_ori",
    "motion_body_lin_vel",
    "motion_body_ang_vel",
    "action_rate_l2",
    "joint_limit",
    "locked_action_l2",  # identically 0 unless the robot is waist-locked
    "tilt_hinge",  # identically 0 unless --env.tilt-hinge-weight != 0
    "joint_torque",  # identically 0 unless --env.joint-torque-weight != 0
    "joint_vel_hinge",  # identically 0 unless --env.joint-vel-hinge-weight != 0
    "yaw_rate_hinge",  # identically 0 unless --env.yaw-rate-hinge-weight != 0
)

OMNI_REWARD_TERM_NAMES = REWARD_TERM_NAMES + (
    "omni_lin_vel",
    "omni_ang_vel",
    "omni_vel_win",
    "omni_upright",
    "omni_slip",
    "omni_clear",
    "omni_stand",
    "action_acc_l2",
    "yaw_err_hinge",
    "gyro_sat_hinge",
)

try:
    from supermimic.envs.mdp.rewards import FREE_WALK_REWARD_NAMES as FREE_WALK_REWARD_TERM_NAMES
except ImportError:
    FREE_WALK_REWARD_TERM_NAMES = (
        "free_lin_vel",
        "free_ang_vel",
        "free_vel_win",
        "free_stand",
        "world_upright",
        "torso_ang_vel_xy",
        "waist_posture",
        "tilt_hinge",
        "elbow_hyperext",
        "arm_posture",
        "free_slip",
        "free_clear",
        "base_z_vel",
        "leg_symmetry_reg",
        "joint_limit",
        "action_rate_l2",
        "action_acc_l2",
        "joint_torque",
        "joint_vel_hinge",
        "gyro_sat_hinge",
    )


class ImagStep:
    def __init__(
        self,
        wm: WorldModel,
        default_joint_pos: torch.Tensor,
        compile_mode: str | None = None,
        omni_walk: bool | None = None,
        ema_alpha: float = 0.08,
        *,
        free_walk: bool = False,
        stand_pelvis_z: float = 0.757,
    ):
        if free_walk and omni_walk is True:
            raise ValueError("ImagStep cannot enable both omni_walk and free_walk")
        self.wm = wm
        self.q0 = default_joint_pos
        self.free_walk = bool(free_walk)
        self.omni_walk = False if self.free_walk else (wm.cfg.omni_walk if omni_walk is None else bool(omni_walk))
        self.ema_alpha = float(ema_alpha)
        self.stand_pelvis_z = float(stand_pelvis_z)
        self._ankle_l = int(wm.heads.ankle_indices[0])
        self._ankle_r = int(wm.heads.ankle_indices[1])
        if self.free_walk:
            self.term_names = FREE_WALK_REWARD_TERM_NAMES
            base = self._step_free_walk
        elif self.omni_walk:
            self.term_names = OMNI_REWARD_TERM_NAMES
            base = self._step_omni
        else:
            self.term_names = REWARD_TERM_NAMES
            base = self._step
        self._fn = base
        if compile_mode:
            if not os.access(Path.home(), os.W_OK):
                os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
                os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")
            mode = None if compile_mode == "default" else compile_mode
            self._fn = torch.compile(base, mode=mode, dynamic=False)

    def _step(self, s, a, a_prev, xi, ref_body_pos, ref_body_quat, ref_body_lin, ref_body_ang, ref_root_pos, ref_root_quat):
        ref = ReferenceFrame(ref_body_pos, ref_body_quat, ref_body_lin, ref_body_ang, ref_root_pos, ref_root_quat)
        s_next = self.wm.step(s, a, xi)
        bodies = self.wm.heads.robot_bodies(s_next)
        terms = self.wm.heads.reward(s_next, a, a_prev, ref, bodies)
        r = terms["total"]
        term_vec = torch.stack([terms[k] for k in REWARD_TERM_NAMES], dim=0)
        logits = self.wm.termination_logits(s_next, ref)
        obs_clean = analytic_observation(s_next, a, xi, self.q0)
        ai = self.wm.heads.anchor_index
        anchor_pose = torch.cat([bodies["pos"][..., ai, :], bodies["quat"][..., ai, :]], dim=-1)
        return s_next, r, term_vec, logits, obs_clean, anchor_pose

    def _step_omni(
        self,
        s,
        a,
        a_prev,
        a_prev_prev,
        xi,
        ema_vel_err,
        cmd_vel,
        walk_mask,
        ref_body_pos,
        ref_body_quat,
        ref_body_lin,
        ref_body_ang,
        ref_root_pos,
        ref_root_quat,
    ):
        ref = ReferenceFrame(ref_body_pos, ref_body_quat, ref_body_lin, ref_body_ang, ref_root_pos, ref_root_quat)
        s_next = self.wm.step(s, a, xi, prev_action=a_prev)
        e_v = compute_vel_step_error(s_next, cmd_vel)
        ema_next = (1.0 - self.ema_alpha) * ema_vel_err + self.ema_alpha * e_v
        bodies = self.wm.heads.robot_bodies(s_next)
        roughness_amp = xi[..., 5]
        terms = self.wm.heads.reward(
            s_next,
            a,
            a_prev,
            ref,
            bodies,
            cmd_vel=cmd_vel,
            walk_mask=walk_mask,
            ema_vel_err=ema_next,
            prev_prev_action=a_prev_prev,
            roughness_amp=roughness_amp,
        )
        r = terms["total"]
        zero_r = torch.zeros_like(r)
        term_vec = torch.stack([terms.get(k, zero_r) for k in OMNI_REWARD_TERM_NAMES], dim=0)
        logits = self.wm.termination_logits(s_next, ref)
        obs_clean = analytic_observation(s_next, a, xi, self.q0)
        ai = self.wm.heads.anchor_index
        anchor_pose = torch.cat([bodies["pos"][..., ai, :], bodies["quat"][..., ai, :]], dim=-1)
        e_vel_priv = self.wm.heads.vel_error_features(
            s_next,
            cmd_vel,
            ema_next,
            ref_root_pos[..., 2],
            roughness_amp=roughness_amp,
            ref_root_quat_w=ref_root_quat,
        )
        return s_next, r, term_vec, logits, obs_clean, anchor_pose, ema_next, e_vel_priv

    def _step_free_walk(
        self,
        s,
        a,
        a_prev,
        a_prev_prev,
        xi,
        ema_vel_err,
        cmd_vel,
        walk_mask,
    ):
        s_next = self.wm.step(s, a, xi, prev_action=a_prev)
        e_v = compute_vel_step_error(s_next, cmd_vel)
        ema_next = (1.0 - self.ema_alpha) * ema_vel_err + self.ema_alpha * e_v
        bodies = self.wm.heads.robot_bodies(s_next)
        roughness_amp = xi[..., 5]
        terms = self.wm.heads.free_walk_reward(
            s_next,
            a,
            a_prev,
            bodies,
            cmd_vel=cmd_vel,
            walk_mask=walk_mask,
            ema_vel_err=ema_next,
            prev_prev_action=a_prev_prev,
            roughness_amp=roughness_amp,
        )
        r = terms["total"]
        zero_r = torch.zeros_like(r)
        term_vec = torch.stack([terms.get(k, zero_r) for k in FREE_WALK_REWARD_TERM_NAMES], dim=0)
        logits = self.wm.term_head(
            self.wm.heads.free_walk_termination_features(s_next, stand_pelvis_z=self.stand_pelvis_z)
        )
        obs_clean = analytic_observation(s_next, a, xi, self.q0)
        e_vel_priv = self.wm.heads.vel_error_features(
            s_next,
            cmd_vel,
            ema_next,
            self.stand_pelvis_z,
            roughness_amp=roughness_amp,
        )
        ankle_z = torch.stack(
            [bodies["pos"][..., self._ankle_l, 2], bodies["pos"][..., self._ankle_r, 2]],
            dim=-1,
        )
        return s_next, r, term_vec, logits, obs_clean, ema_next, e_vel_priv, ankle_z

    def __call__(
        self,
        s,
        a,
        a_prev,
        xi,
        ref: ReferenceFrame | None = None,
        *,
        a_prev_prev=None,
        ema_vel_err=None,
        cmd_vel=None,
        walk_mask=None,
    ):
        if self.free_walk:
            return self._fn(s, a, a_prev, a_prev_prev, xi, ema_vel_err, cmd_vel, walk_mask)
        if not self.omni_walk:
            assert ref is not None
            return self._fn(s, a, a_prev, xi, ref.body_pos_w, ref.body_quat_w, ref.body_lin_vel_w, ref.body_ang_vel_w, ref.root_pos_w, ref.root_quat_w)
        assert ref is not None
        return self._fn(
            s,
            a,
            a_prev,
            a_prev_prev,
            xi,
            ema_vel_err,
            cmd_vel,
            walk_mask,
            ref.body_pos_w,
            ref.body_quat_w,
            ref.body_lin_vel_w,
            ref.body_ang_vel_w,
            ref.root_pos_w,
            ref.root_quat_w,
        )
