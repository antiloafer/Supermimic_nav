"""Short-horizon actor–critic through the frozen world model (paper §3.3, Table A.5 + V1 omni-walk)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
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
    critic_loss_type: str = "mse"  # "mse" | "smooth_l1"
    critic_smooth_l1_beta: float = 1.0
    weight_decay: float = 0.0
    imag_reward_min: float | None = None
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
    footstep_td_miss_threshold: float = 0.30
    footstep_body_contact_min_height: float = 0.12

    def __post_init__(self) -> None:
        n_modes = int(bool(self.omni_walk)) + int(bool(self.free_walk)) + int(bool(self.footstep_walk))
        if n_modes > 1:
            raise ValueError("PolicyTrainerCfg allows at most one of omni_walk, free_walk, footstep_walk")
        if (self.omni_walk or self.free_walk or self.footstep_walk) and self.history == 10:
            self.history = 15
        if self.footstep_walk and self.horizon == 32:
            self.horizon = 36
        if self.critic_loss_type not in ("mse", "smooth_l1"):
            raise ValueError(f"critic_loss_type must be 'mse' or 'smooth_l1', got {self.critic_loss_type!r}")
        if self.critic_smooth_l1_beta <= 0.0:
            raise ValueError(f"critic_smooth_l1_beta must be > 0, got {self.critic_smooth_l1_beta}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")


def _make_optimizer(
    module: nn.Module,
    *,
    lr: float,
    weight_decay: float = 0.0,
    betas: tuple[float, float] | None = None,
) -> torch.optim.Optimizer:
    wd = float(weight_decay)
    opt_kw = {"lr": float(lr)}
    if betas is not None:
        opt_kw["betas"] = betas
    if wd <= 0.0:
        return torch.optim.Adam(module.parameters(), **opt_kw)
    decay_params = [p for p in module.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in module.parameters() if p.requires_grad and p.ndim < 2]
    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": wd})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return torch.optim.AdamW(groups or list(module.parameters()), **opt_kw)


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
        self.opt = _make_optimizer(policy, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
        self.critic_opt = _make_optimizer(critic, lr=cfg.critic_lr, weight_decay=cfg.weight_decay)
        critic_cfg = getattr(critic, "cfg", None)
        self.critic_ema_tau: float = float(getattr(critic_cfg, "ema_tau", 0.0) or 0.0)
        if self.critic_ema_tau > 0.0:
            self.target_critic: Critic | None = copy.deepcopy(critic).eval()
            self.target_critic.requires_grad_(False)
        else:
            self.target_critic = None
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
            imag_reward_min=cfg.imag_reward_min,
            td_miss_threshold=cfg.footstep_td_miss_threshold,
            body_contact_min_height=cfg.footstep_body_contact_min_height,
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
        cfg = getattr(self, "cfg", None)
        if cfg is not None:
            base_lr = float(cfg.lr)
            critic_ratio = float(cfg.critic_lr) / max(base_lr, 1e-12) if base_lr > 0.0 else 1.0
        else:
            critic_ratio = 1.0
        critic_lr_eff = float(lr) * critic_ratio
        for g in self.opt.param_groups:
            g["lr"] = float(lr)
        for g in self.critic_opt.param_groups:
            g["lr"] = critic_lr_eff

    def _value_net(self) -> Critic:
        return self.target_critic if self.target_critic is not None else self.critic

    @torch.no_grad()
    def _update_target_critic(self) -> None:
        if self.target_critic is None or self.critic_ema_tau <= 0.0:
            return
        tau = self.critic_ema_tau
        for p_tgt, p_src in zip(self.target_critic.parameters(), self.critic.parameters()):
            p_tgt.lerp_(p_src, tau)
        for b_tgt, b_src in zip(self.target_critic.buffers(), self.critic.buffers()):
            b_tgt.copy_(b_src)

    @torch.no_grad()
    def sync_target_critic(self) -> None:
        if self.target_critic is not None:
            self.target_critic.load_state_dict(self.critic.state_dict())
            self.target_critic.eval()
            self.target_critic.requires_grad_(False)

    def state_dict(self) -> dict:
        out = {
            "policy_opt": self.opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
        }
        if self.target_critic is not None:
            out["target_critic"] = self.target_critic.state_dict()
        return out

    def load_state_dict(self, state: dict) -> None:
        if "policy_opt" in state:
            self.opt.load_state_dict(state["policy_opt"])
        if "critic_opt" in state:
            self.critic_opt.load_state_dict(state["critic_opt"])
        if self.target_critic is not None:
            if "target_critic" in state:
                self.target_critic.load_state_dict(state["target_critic"])
                self.target_critic.eval()
                self.target_critic.requires_grad_(False)
            else:
                self.sync_target_critic()

    def _critic_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.cfg.critic_loss_type == "smooth_l1":
            return F.smooth_l1_loss(pred, target, beta=float(self.cfg.critic_smooth_l1_beta))
        return F.mse_loss(pred, target)

    def _critic_inputs(self, ro: ImagRollout):
        H1, n, _ = ro.states.shape
        feat = self.wm.spec.canonical(ro.states.reshape(H1 * n, -1)).reshape(H1, n, -1)
        return feat, ro.goals, ro.e_root

    def update(self, buffer: ReplayBuffer, xi_norm_fn=None, *, critic_only: bool = False) -> dict[str, float]:
        cfg = self.cfg
        start = buffer.sample_starts(cfg.batch_size, cfg.history)
        xi_norm = self.wm.spec.normalize_xi(start.xi)
        vnet = self._value_net()

        # ---- actor: BPTT through the frozen world model (& frozen AMP discriminator) -------
        self.wm.requires_grad_(False)
        self.critic.requires_grad_(False)
        if self.target_critic is not None:
            self.target_critic.requires_grad_(False)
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
            aux_loss = None
            if critic_only:
                with torch.no_grad():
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
                        imag_reward_min=cfg.imag_reward_min,
                        td_miss_threshold=cfg.footstep_td_miss_threshold,
                        body_contact_min_height=cfg.footstep_body_contact_min_height,
                    )
                    feat, goals, e_root = self._critic_inputs(ro)
                    xi_H = ro.xi_norms[-1] if ro.xi_norms is not None else xi_norm
                    v_H = vnet(feat[-1], goals[-1], xi_H, e_root[-1]) if cfg.use_critic else None
                    J = policy_objective(ro, v_H, cfg.gamma)
                gn = 0.0
            else:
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
                    imag_reward_min=cfg.imag_reward_min,
                    td_miss_threshold=cfg.footstep_td_miss_threshold,
                    body_contact_min_height=cfg.footstep_body_contact_min_height,
                )
                feat, goals, e_root = self._critic_inputs(ro)
                xi_H = ro.xi_norms[-1] if ro.xi_norms is not None else xi_norm
                if cfg.use_critic:
                    v_H = vnet(feat[-1], goals[-1], xi_H, e_root[-1])
                else:
                    v_H = None
                J = policy_objective(ro, v_H, cfg.gamma)
                loss = -J / cfg.horizon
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

        # ---- critic: fit to GAE targets of this rollout (targets fixed via EMA target critic when enabled) ---
        if cfg.use_critic:
            with torch.no_grad():
                feat_d, goals_d, e_root_d = feat.detach(), goals.detach(), e_root.detach()
                H1, n, _ = feat_d.shape
                xi_rep = ro.xi_norms.detach() if ro.xi_norms is not None else xi_norm[None].expand(H1, n, -1)
                values = vnet(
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
            is_twin = bool(getattr(self.critic, "is_twin", False)) and hasattr(self.critic, "forward_both")
            last = torch.zeros((), device=Y.device)
            last_v1_mean: torch.Tensor | None = None
            last_v2_mean: torch.Tensor | None = None
            last_twin_gap: torch.Tensor | None = None
            for _ in range(cfg.critic_epochs):
                perm = torch.randperm(N, device=Y.device)
                for i in range(cfg.critic_minibatches):
                    idx = perm[i * mb : (i + 1) * mb]
                    y_mb = Y[idx]
                    if is_twin:
                        v1, v2 = self.critic.forward_both(X_feat[idx], X_goal[idx], X_xi[idx], X_er[idx])
                        closs = 0.5 * (self._critic_loss(v1, y_mb) + self._critic_loss(v2, y_mb))
                        last_v1_mean = v1.detach().mean()
                        last_v2_mean = v2.detach().mean()
                        last_twin_gap = (v1.detach() - v2.detach()).abs().mean()
                    else:
                        pred = self.critic(X_feat[idx], X_goal[idx], X_xi[idx], X_er[idx])
                        closs = self._critic_loss(pred, y_mb)
                    self.critic_opt.zero_grad(set_to_none=True)
                    closs.backward()
                    allreduce_grads(self.critic)
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.critic_grad_clip)
                    self.critic_opt.step()
                    self._update_target_critic()
                    last = closs.detach()
            metrics["critic_loss"] = float(last)
            metrics["critic_value_mean"] = float(values.mean())
            metrics["critic_target_mean"] = float(targets.mean())
            if last_v1_mean is not None and last_v2_mean is not None and last_twin_gap is not None:
                metrics["critic_v1_mean"] = float(last_v1_mean)
                metrics["critic_v2_mean"] = float(last_v2_mean)
                metrics["critic_twin_gap"] = float(last_twin_gap)
        return metrics
