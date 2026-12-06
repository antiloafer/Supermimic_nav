"""Short-horizon actor–critic through the frozen world model (paper §3.3, Table A.5 + V1 omni-walk)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F

from supermimic.data.replay_buffer import ReplayBuffer
from supermimic.envs.mdp.motion_library import MotionLibrary
from supermimic.imagination.objective import gae_targets, policy_objective
from supermimic.imagination.rollout import ImagRollout, imagine
from supermimic.policy.nets import Critic, Policy
from supermimic.training.distributed import allreduce_grads
from supermimic.world_model.world_model import WorldModel


@dataclass
class PolicyTrainerCfg:
    horizon: int = 32
    batch_size: int = 4096
    history: int = 10
    future_frames: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 2e-4
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip_norm: float = 1.0
    grad_clip_value: float = 0.1
    critic_lr: float = 2e-4
    critic_grad_clip: float = 1.0
    critic_epochs: int = 5
    critic_minibatches: int = 4
    use_critic: bool = True
    obs_noise: bool = True
    compile: str | None = "default"
    anchor_obs: bool = False  # None | "default" | "reduce-overhead" | "max-autotune-no-cudagraphs"
    # Saturating-IMU observation model in imagination (copied from EnvCfg.imu_* by the training loop; 0 = off).
    imu_sat_prob: float = 0.0
    imu_gyro_limit: float = 8.727
    imu_accel_k_max: float = 0.5
    imu_init_tilt_deg: float = 8.0
    # V1 omnidirectional walking extensions.
    omni_walk: bool = False
    aux_contact_weight: float = 0.1
    split_mu_prob: float = 0.25
    ema_vel_alpha: float = 0.08
    # V2 free_walk & discrete footstep_walk extensions.
    free_walk: bool = False
    footstep_walk: bool = False
    stand_pelvis_z: float = 0.757
    push_dv_xy_max: float = 1.2
    push_dw_max: tuple[float, float, float] = (1.2, 1.2, 1.5)

    def __post_init__(self) -> None:
        n_modes = int(bool(self.omni_walk)) + int(bool(self.free_walk)) + int(bool(self.footstep_walk))
        if n_modes > 1:
            raise ValueError("PolicyTrainerCfg allows at most one of omni_walk, free_walk, footstep_walk")
        if (self.omni_walk or self.free_walk or self.footstep_walk) and self.history == 10:
            self.history = 15
        if self.footstep_walk and self.horizon == 32:
            self.horizon = 36


class PolicyTrainer:
    def __init__(
        self,
        wm: WorldModel,
        policy: Policy,
        critic: Critic,
        lib: MotionLibrary | None,
        cfg: PolicyTrainerCfg,
        *,
        goal_rollout_fn: Callable | None = None,
        default_joint_pos: torch.Tensor | None = None,
        amp_disc: torch.nn.Module | None = None,
    ):
        self.wm, self.policy, self.critic, self.lib, self.cfg = wm, policy, critic, lib, cfg
        self.goal_rollout_fn = goal_rollout_fn
        self.amp_disc = amp_disc
        self.w_amp: float = 1.0 if ((cfg.free_walk or cfg.footstep_walk) and amp_disc is not None) else 0.0
        self.push_scale: float = 0.0
        self.imag_push_prob: float = 0.0
        self.step_scale: float = 1.0
        self.retarget_prob: float = 0.0
        self.q0 = default_joint_pos if default_joint_pos is not None else (lib.default_joint_pos if lib is not None else wm.heads.default_joint_pos)
        self.opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr, betas=cfg.betas)
        self.critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
        from supermimic.imagination.compiled import ImagStep

        self.step_fn = ImagStep(
            wm,
            self.q0,
            compile_mode=cfg.compile,
            omni_walk=cfg.omni_walk,
            ema_alpha=cfg.ema_vel_alpha,
            free_walk=cfg.free_walk,
            footstep_walk=cfg.footstep_walk,
            stand_pelvis_z=cfg.stand_pelvis_z,
        )

    def set_curriculum(
        self,
        w_amp: float,
        push_scale: float,
        imag_push_prob: float,
        step_scale: float = 1.0,
        retarget_prob: float = 0.0,
    ) -> None:
        self.w_amp = float(w_amp)
        self.push_scale = float(push_scale)
        self.imag_push_prob = float(imag_push_prob)
        self.step_scale = float(step_scale)
        self.retarget_prob = float(retarget_prob)

    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            g["lr"] = lr
        for g in self.critic_opt.param_groups:
            g["lr"] = lr

    def _critic_inputs(self, ro: ImagRollout):
        H1, n, _ = ro.states.shape
        feat = self.wm.spec.canonical(ro.states.reshape(H1 * n, -1)).reshape(H1, n, -1)
        return feat, ro.goals, ro.e_root

    def update(self, buffer: ReplayBuffer, xi_norm_fn=None) -> dict[str, float]:
        cfg = self.cfg
        start = buffer.sample_starts(cfg.batch_size, cfg.history)
        xi_norm = self.wm.spec.normalize_xi(start.xi)

        # ---- actor: BPTT through the frozen world model (& frozen AMP discriminator) -------
        self.wm.requires_grad_(False)
        self.critic.requires_grad_(False)
        amp_was_training = False
        if self.amp_disc is not None:
            amp_was_training = self.amp_disc.training
            self.amp_disc.requires_grad_(False)
            self.amp_disc.eval()
        try:
            imu = None
            if cfg.imu_sat_prob > 0.0:
                from supermimic.envs.imu_model import ImuImagCfg

                imu = ImuImagCfg(cfg.imu_sat_prob, cfg.imu_gyro_limit, cfg.imu_accel_k_max, cfg.imu_init_tilt_deg)
            ro = imagine(
                self.wm,
                self.policy,
                self.lib,
                start,
                cfg.horizon,
                cfg.future_frames,
                obs_noise=cfg.obs_noise,
                step_fn=self.step_fn,
                anchor_obs=cfg.anchor_obs,
                imu=imu,
                omni_walk=cfg.omni_walk,
                free_walk=cfg.free_walk,
                footstep_walk=cfg.footstep_walk,
                goal_rollout_fn=self.goal_rollout_fn,
                split_mu_prob=cfg.split_mu_prob,
                ema_alpha=cfg.ema_vel_alpha,
                default_joint_pos=self.q0,
                stand_pelvis_z=cfg.stand_pelvis_z,
                amp_disc=self.amp_disc,
                w_amp=self.w_amp,
                imag_push_prob=self.imag_push_prob,
                push_scale=self.push_scale,
                push_dv_xy_max=cfg.push_dv_xy_max,
                push_dw_max=cfg.push_dw_max,
                step_scale=self.step_scale,
                retarget_prob=self.retarget_prob,
            )
            feat, goals, e_root = self._critic_inputs(ro)
            xi_H = ro.xi_norms[-1] if ro.xi_norms is not None else xi_norm
            if cfg.use_critic:
                v_H = self.critic(feat[-1], goals[-1], xi_H, e_root[-1])
            else:
                v_H = None
            J = policy_objective(ro, v_H, cfg.gamma)
            loss = -J / cfg.horizon
            aux_loss = None
            if (
                (cfg.omni_walk or cfg.free_walk or cfg.footstep_walk)
                and cfg.aux_contact_weight > 0.0
                and ro.obs_hists is not None
                and ro.xi_norms is not None
            ):
                H, n, _ = ro.obs_hists.shape
                pred_xi6 = self.policy.predict_contact_xi(ro.obs_hists.detach().reshape(H * n, -1))
                target_xi6 = ro.xi_norms[:-1, :, :6].detach().reshape(H * n, 6)
                aux_loss = F.mse_loss(pred_xi6, target_xi6)
                loss = loss + cfg.aux_contact_weight * aux_loss

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            allreduce_grads(self.policy)
            gn = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.grad_clip_norm)
            torch.nn.utils.clip_grad_value_(self.policy.parameters(), cfg.grad_clip_value)
            self.opt.step()
        finally:
            self.wm.requires_grad_(True)
            self.critic.requires_grad_(True)
            if self.amp_disc is not None:
                self.amp_disc.requires_grad_(True)
                self.amp_disc.train(amp_was_training)

        metrics = {
            "imag_objective": float(J.detach()),
            "imag_return_undisc": float((ro.survival[:-1] * ro.rewards).sum(0).mean().detach()),
            "imag_reward_mean": float(ro.rewards.mean().detach()),
            "imag_survival_H": float(ro.survival[-1].mean().detach()),
            "imag_dhat_mean": float(ro.dhat[1:].mean().detach()),
            "policy_grad_norm": float(gn),
            "action_abs_mean": float(ro.actions.abs().mean().detach()),
        }
        if aux_loss is not None:
            metrics["aux_contact_mse"] = float(aux_loss.detach())
        if self.wm.spec.locked_joints:
            metrics["locked_action_abs_mean"] = float(ro.actions[..., list(self.wm.spec.locked_joints)].abs().mean().detach())
        for k, v in ro.reward_terms.items():
            metrics[f"imag_r/{k}"] = v

        # ---- critic: fit to GAE targets of this rollout (targets fixed) ---------------------
        if cfg.use_critic:
            with torch.no_grad():
                feat_d, goals_d, e_root_d = feat.detach(), goals.detach(), e_root.detach()
                H1, n, _ = feat_d.shape
                xi_rep = ro.xi_norms.detach() if ro.xi_norms is not None else xi_norm[None].expand(H1, n, -1)
                values = self.critic(
                    feat_d.reshape(H1 * n, -1),
                    goals_d.reshape(H1 * n, -1),
                    xi_rep.reshape(H1 * n, -1),
                    e_root_d.reshape(H1 * n, -1),
                ).reshape(H1, n)
                targets = gae_targets(ro.rewards.detach(), ro.dhat[1:].detach(), values, cfg.gamma, cfg.gae_lambda)
                X_feat = feat_d[:-1].reshape(-1, feat_d.shape[-1])
                X_goal = goals_d[:-1].reshape(-1, goals_d.shape[-1])
                X_xi = xi_rep[:-1].reshape(-1, xi_rep.shape[-1])
                X_er = e_root_d[:-1].reshape(-1, e_root_d.shape[-1])
                Y = targets.reshape(-1)
            N = Y.shape[0]
            mb = N // cfg.critic_minibatches
            last = torch.zeros((), device=Y.device)
            for _ in range(cfg.critic_epochs):
                perm = torch.randperm(N, device=Y.device)
                for i in range(cfg.critic_minibatches):
                    idx = perm[i * mb : (i + 1) * mb]
                    pred = self.critic(X_feat[idx], X_goal[idx], X_xi[idx], X_er[idx])
                    closs = F.mse_loss(pred, Y[idx])
                    self.critic_opt.zero_grad(set_to_none=True)
                    closs.backward()
                    allreduce_grads(self.critic)
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.critic_grad_clip)
                    self.critic_opt.step()
                    last = closs.detach()
            metrics["critic_loss"] = float(last)
            metrics["critic_value_mean"] = float(values.mean())
            metrics["critic_target_mean"] = float(targets.mean())
        return metrics
