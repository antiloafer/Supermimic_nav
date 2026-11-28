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


class ImagStep:
    def __init__(
        self,
        wm: WorldModel,
        default_joint_pos: torch.Tensor,
        compile_mode: str | None = None,
        omni_walk: bool | None = None,
        ema_alpha: float = 0.08,
    ):
        self.wm = wm
        self.q0 = default_joint_pos
        self.omni_walk = wm.cfg.omni_walk if omni_walk is None else bool(omni_walk)
        self.ema_alpha = float(ema_alpha)
        self.term_names = OMNI_REWARD_TERM_NAMES if self.omni_walk else REWARD_TERM_NAMES
        base = self._step_omni if self.omni_walk else self._step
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

    def __call__(self, s, a, a_prev, xi, ref: ReferenceFrame, *, a_prev_prev=None, ema_vel_err=None, cmd_vel=None, walk_mask=None):
        if not self.omni_walk:
            return self._fn(s, a, a_prev, xi, ref.body_pos_w, ref.body_quat_w, ref.body_lin_vel_w, ref.body_ang_vel_w, ref.root_pos_w, ref.root_quat_w)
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
