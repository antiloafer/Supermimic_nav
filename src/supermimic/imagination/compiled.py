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

from supermimic.envs.footstep_sampler import FootstepStepTargets, build_footstep_goal_tensor
from supermimic.envs.mdp.rewards import (
    FOOTSTEP_WALK_REWARD_NAMES as FOOTSTEP_WALK_REWARD_TERM_NAMES,
    FREE_WALK_REWARD_NAMES as FREE_WALK_REWARD_TERM_NAMES,
)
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
        *,
        free_walk: bool = False,
        footstep_walk: bool = False,
        stand_pelvis_z: float = 0.757,
    ):
        n_modes = int(bool(omni_walk is True)) + int(bool(free_walk)) + int(bool(footstep_walk))
        if n_modes > 1:
            raise ValueError("ImagStep allows at most one of omni_walk, free_walk, footstep_walk")
        self.wm = wm
        self.q0 = default_joint_pos
        self.free_walk = bool(free_walk)
        self.footstep_walk = bool(footstep_walk)
        self.omni_walk = (
            False
            if (self.free_walk or self.footstep_walk)
            else (wm.cfg.omni_walk if omni_walk is None else bool(omni_walk))
        )
        self.ema_alpha = float(ema_alpha)
        self.stand_pelvis_z = float(stand_pelvis_z)
        self._ankle_l = int(wm.heads.ankle_indices[0])
        self._ankle_r = int(wm.heads.ankle_indices[1])
        if self.footstep_walk:
            self.term_names = FOOTSTEP_WALK_REWARD_TERM_NAMES
            base = self._step_footstep_walk
        elif self.free_walk:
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
        lagged_support_diff,
    ):
        s_next = self.wm.step(s, a, xi, prev_action=a_prev)
        e_v = compute_vel_step_error(s_next, cmd_vel)
        ema_next = (1.0 - self.ema_alpha) * ema_vel_err + self.ema_alpha * e_v
        bodies = self.wm.heads.robot_bodies(s_next)
        roughness_amp = xi[..., 5]
        terms, support_diff = self.wm.heads.free_walk_reward_with_support(
            s_next,
            a,
            a_prev,
            bodies,
            cmd_vel=cmd_vel,
            walk_mask=walk_mask,
            ema_vel_err=ema_next,
            prev_prev_action=a_prev_prev,
            roughness_amp=roughness_amp,
            lagged_support_diff=lagged_support_diff,
        )
        r = terms["total"]
        term_vec = torch.stack([terms[k] for k in FREE_WALK_REWARD_TERM_NAMES], dim=0)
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
        return s_next, r, term_vec, logits, obs_clean, ema_next, e_vel_priv, ankle_z, support_diff

    def _step_footstep_walk(
        self,
        s,
        a,
        a_prev,
        a_prev_prev,
        xi,
        mode_t,
        p0_t,
        psi0_t,
        p1_t,
        psi1_t,
        phi_t,
        p2_t,
        stop2_t,
        t2_t,
        mode_n,
        p0_n,
        psi0_n,
        p1_n,
        psi1_n,
        phi_n,
        trem_n,
        p2_n,
        psi2_n,
        stop2_n,
        t2_n,
    ):
        s_next = self.wm.step(s, a, xi, prev_action=a_prev)
        bodies = self.wm.heads.robot_bodies(s_next)
        ankle_poses = (
            bodies["pos"][..., self._ankle_l, :],
            bodies["quat"][..., self._ankle_l, :],
            bodies["pos"][..., self._ankle_r, :],
            bodies["quat"][..., self._ankle_r, :],
        )
        roughness_amp = xi[..., 5]
        terms = self.wm.heads.footstep_walk_reward(
            s_next,
            a,
            a_prev,
            bodies,
            mode=mode_t,
            p0_w=p0_t,
            psi0_w=psi0_t,
            p1_w=p1_t,
            psi1_w=psi1_t,
            phi=phi_t,
            p2_w=p2_t,
            stop_flag_2=stop2_t,
            t2_dur=t2_t,
            prev_prev_action=a_prev_prev,
            roughness_amp=roughness_amp,
        )
        r = terms["total"]
        term_vec = torch.stack([terms[k] for k in FOOTSTEP_WALK_REWARD_TERM_NAMES], dim=0)
        logits = self.wm.term_head(
            self.wm.heads.free_walk_termination_features(s_next, stand_pelvis_z=self.stand_pelvis_z)
        )
        obs_clean = analytic_observation(s_next, a, xi, self.q0)
        targets_next = FootstepStepTargets(
            mode=mode_n,
            p0_w=p0_n,
            psi0_w=psi0_n,
            p1_w=p1_n,
            psi1_w=psi1_n,
            phi=phi_n,
            t_rem=trem_n,
            p2_w=p2_n,
            psi2_w=psi2_n,
            stop_flag_2=stop2_n,
            t2_dur=t2_n,
        )
        g_next = build_footstep_goal_tensor(s_next, targets_next, self.wm.heads.fk, ankle_poses=ankle_poses)
        e_step_priv = self.wm.heads.footstep_error_features(
            s_next,
            targets_next,
            stand_pelvis_z=self.stand_pelvis_z,
            bodies=bodies,
            ankle_poses=ankle_poses,
        )
        ankle_z = torch.stack([ankle_poses[0][..., 2], ankle_poses[2][..., 2]], dim=-1)
        return s_next, r, term_vec, logits, obs_clean, g_next, e_step_priv, ankle_z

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
        lagged_support_diff=None,
        step_targets_t: FootstepStepTargets | None = None,
        step_targets_next: FootstepStepTargets | None = None,
    ):
        """A Free-Walk call with a support lag also returns the reached state's support difference."""
        if self.footstep_walk:
            assert step_targets_t is not None and step_targets_next is not None
            return self._fn(
                s,
                a,
                a_prev,
                a_prev_prev,
                xi,
                step_targets_t.mode,
                step_targets_t.p0_w,
                step_targets_t.psi0_w,
                step_targets_t.p1_w,
                step_targets_t.psi1_w,
                step_targets_t.phi,
                step_targets_t.p2_w,
                step_targets_t.stop_flag_2,
                step_targets_t.t2_dur,
                step_targets_next.mode,
                step_targets_next.p0_w,
                step_targets_next.psi0_w,
                step_targets_next.p1_w,
                step_targets_next.psi1_w,
                step_targets_next.phi,
                step_targets_next.t_rem,
                step_targets_next.p2_w,
                step_targets_next.psi2_w,
                step_targets_next.stop_flag_2,
                step_targets_next.t2_dur,
            )
        if self.free_walk:
            result = self._fn(s, a, a_prev, a_prev_prev, xi, ema_vel_err, cmd_vel, walk_mask, lagged_support_diff)
            return result if lagged_support_diff is not None else result[:-1]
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
