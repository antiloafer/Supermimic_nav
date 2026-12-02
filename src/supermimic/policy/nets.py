"""Policy (goal encoder + shared decoder), hybrid omni-walk & free-walk extensions, warm-start surgery, and critic (paper Table A.4)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn

from supermimic.world_model.dynamics import MLP
from supermimic.world_model.heads import OBS_TERMS

GOAL_DIM = 680
OMNI_CMD_DIM = 12
OMNI_GOAL_DIM = GOAL_DIM + OMNI_CMD_DIM  # 692
OMNI_HISTORY = 15
OMNI_OBS_DIM = 93 * OMNI_HISTORY  # 1395
OMNI_ADAPT_DIM = 16
OMNI_AUX_XI_DIM = 6
OMNI_CMD_SCALE: tuple[float, ...] = (1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 4.0, 1.0, 1.0, 1.0)
FREE_CMD_DIM = 3
FREE_CMD_SCALE: tuple[float, ...] = (1.0, 1.0, 2.0)
LATENT_DIM = 32
ACT_DIM = 29


@dataclass
class PolicyCfg:
    encoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    decoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    latent_dim: int = LATENT_DIM
    history: int = 10
    # Fixed per-term observation scales (divide): joint_pos, joint_vel, base_ang_vel, projected_gravity, actions.
    obs_term_scale: tuple[float, ...] = (1.0, 5.0, 2.0, 1.0, 1.0)
    # Fixed goal feature scales: joint_pos 29, joint_vel 29, grav 3, ang_vel_b 3, lin_vel_h 3, height 1.
    goal_term_scale: tuple[float, ...] = (1.0, 5.0, 1.0, 2.0, 1.0, 1.0)
    decoder_last_gain: float = 0.01
    goal_dim: int = GOAL_DIM  # 680 (+9 with anchor_obs, 692 with omni_walk, 3 with free_walk)
    omni_walk: bool = False
    free_walk: bool = False
    cmd_dim: int = OMNI_CMD_DIM
    cmd_term_scale: tuple[float, ...] = OMNI_CMD_SCALE
    adapt_hidden: tuple[int, ...] = (512, 256)
    adapt_dim: int = OMNI_ADAPT_DIM
    aux_xi_dim: int = OMNI_AUX_XI_DIM

    def __post_init__(self) -> None:
        if self.omni_walk and self.free_walk:
            raise ValueError("PolicyCfg cannot enable both omni_walk and free_walk")
        if self.omni_walk:
            if self.history == 10:
                self.history = OMNI_HISTORY
            if self.goal_dim == GOAL_DIM:
                self.goal_dim = GOAL_DIM + self.cmd_dim
        elif self.free_walk:
            if self.history == 10:
                self.history = OMNI_HISTORY
            if self.goal_dim == GOAL_DIM:
                self.goal_dim = FREE_CMD_DIM
            if self.cmd_dim == OMNI_CMD_DIM:
                self.cmd_dim = FREE_CMD_DIM
            if tuple(self.cmd_term_scale) == OMNI_CMD_SCALE:
                self.cmd_term_scale = FREE_CMD_SCALE


@dataclass
class CriticCfg:
    hidden: tuple[int, ...] = (256, 128)
    omni_walk: bool = False
    free_walk: bool = False
    err_dim: int = 4
    xi_dim: int = 33

    def __post_init__(self) -> None:
        if self.omni_walk and self.free_walk:
            raise ValueError("CriticCfg cannot enable both omni_walk and free_walk")
        if self.omni_walk or self.free_walk:
            if self.hidden == (256, 128):
                self.hidden = (512, 256)
            if self.err_dim == 4:
                self.err_dim = 8
            if self.xi_dim == 33:
                self.xi_dim = 41


def _obs_scale_vector(cfg: PolicyCfg) -> torch.Tensor:
    parts = []
    for (name, d), s in zip(OBS_TERMS, cfg.obs_term_scale):
        parts.append(torch.full((cfg.history * d,), 1.0 / s))
    return torch.cat(parts)  # term-major layout matches the flattened history


def _goal_scale_vector(cfg: PolicyCfg, goal_dim: int) -> torch.Tensor:
    if cfg.free_walk:
        scales = tuple(float(s) for s in cfg.cmd_term_scale)
        if len(scales) == goal_dim:
            return torch.tensor([1.0 / s for s in scales], dtype=torch.float32)
        return torch.ones(goal_dim, dtype=torch.float32)
    sizes = (29, 29, 3, 3, 3, 1)
    per_frame = torch.cat([torch.full((n,), 1.0 / s) for n, s in zip(sizes, cfg.goal_term_scale)])
    if cfg.omni_walk and goal_dim >= cfg.cmd_dim and (goal_dim - cfg.cmd_dim) % 68 == 0:
        k = (goal_dim - cfg.cmd_dim) // 68
        cmd_inv = torch.tensor([1.0 / float(s) for s in cfg.cmd_term_scale], dtype=torch.float32)
        return torch.cat([per_frame.repeat(k), cmd_inv])
    k, extra = divmod(goal_dim, 68)
    return torch.cat([per_frame.repeat(k), torch.ones(extra)])


class MotionEncoder(nn.Module):
    def __init__(self, cfg: PolicyCfg, goal_dim: int | None = None):
        super().__init__()
        goal_dim = goal_dim or cfg.goal_dim
        self.mlp = MLP(goal_dim, cfg.encoder_hidden, cfg.latent_dim)
        # MotionEncoder encodes only the kinematic frames (68 * K), never the trailing cmd block.
        sizes = (29, 29, 3, 3, 3, 1)
        per_frame = torch.cat([torch.full((n,), 1.0 / s) for n, s in zip(sizes, cfg.goal_term_scale)])
        k, extra = divmod(goal_dim, 68)
        self.register_buffer("scale", torch.cat([per_frame.repeat(k), torch.ones(extra)]))

    def forward(self, goal: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mlp(goal * self.scale))


class HistoryAdapter(nn.Module):
    """Proprioceptive history adapter: scaled obs_hist (N, 1395) -> z_adapt (N, 16) in (-1, 1)."""

    def __init__(self, cfg: PolicyCfg, obs_dim: int):
        super().__init__()
        self.mlp = MLP(obs_dim, tuple(cfg.adapt_hidden), cfg.adapt_dim)

    def forward(self, obs_scaled: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mlp(obs_scaled))


class Decoder(nn.Module):
    def __init__(
        self,
        cfg: PolicyCfg,
        obs_dim: int | None = None,
        extra_dim: int = 0,
        latent_dim: int | None = None,
    ):
        super().__init__()
        obs_dim = obs_dim if obs_dim is not None else (93 * cfg.history)
        lat_dim = cfg.latent_dim if latent_dim is None else int(latent_dim)
        self.mlp = MLP(lat_dim + extra_dim + obs_dim, cfg.decoder_hidden, ACT_DIM, last_gain=cfg.decoder_last_gain)
        self.register_buffer("scale", _obs_scale_vector(cfg))

    def forward(
        self,
        z: torch.Tensor | None,
        obs_hist: torch.Tensor,
        extra: torch.Tensor | None = None,
        pre_scaled: bool = False,
    ) -> torch.Tensor:
        obs_s = obs_hist if pre_scaled else (obs_hist * self.scale)
        parts = []
        if z is not None:
            parts.append(z)
        if extra is not None:
            parts.append(extra)
        parts.append(obs_s)
        return self.mlp(torch.cat(parts, dim=-1))


class Policy(nn.Module):
    """a = dec(enc_motion(g), o_hist), hybrid omni-walk policy, or pure-command free-walk policy."""

    def __init__(self, cfg: PolicyCfg):
        super().__init__()
        self.cfg = cfg
        obs_dim = 93 * cfg.history
        if cfg.free_walk:
            # Pure 3D-velocity free-walk architecture: NO MotionEncoder (1414 -> 2048 -> 1024 -> 512 -> 256 -> 29).
            self.history_adapter = HistoryAdapter(cfg, obs_dim=obs_dim)
            # Training-only auxiliary head predicting xi_norm[0:6]; never executed in forward() / ONNX export.
            self.aux_contact_head = nn.Linear(cfg.adapt_dim, cfg.aux_xi_dim)
            self.register_buffer("cmd_scale", torch.tensor([1.0 / float(s) for s in cfg.cmd_term_scale], dtype=torch.float32))
            self.decoder = Decoder(cfg, obs_dim=obs_dim, extra_dim=cfg.cmd_dim + cfg.adapt_dim, latent_dim=0)
        elif not cfg.omni_walk:
            self.encoders = nn.ModuleDict({"motion": MotionEncoder(cfg)})
            self.decoder = Decoder(cfg, obs_dim=obs_dim)
        else:
            kin_dim = cfg.goal_dim - cfg.cmd_dim
            self.encoders = nn.ModuleDict({"motion": MotionEncoder(cfg, goal_dim=kin_dim)})
            self.history_adapter = HistoryAdapter(cfg, obs_dim=obs_dim)
            # Training-only auxiliary head predicting xi_norm[0:6]; never executed in forward() / ONNX export.
            self.aux_contact_head = nn.Linear(cfg.adapt_dim, cfg.aux_xi_dim)
            self.register_buffer("cmd_scale", torch.tensor([1.0 / float(s) for s in cfg.cmd_term_scale], dtype=torch.float32))
            self.decoder = Decoder(cfg, obs_dim=obs_dim, extra_dim=cfg.cmd_dim + cfg.adapt_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, interface: str = "motion") -> torch.Tensor:
        if self.cfg.free_walk:
            cmd_s = goal * self.cmd_scale
            obs_s = obs_hist * self.decoder.scale
            z_adapt = self.history_adapter(obs_s)
            return self.decoder(None, obs_s, extra=torch.cat([cmd_s, z_adapt], dim=-1), pre_scaled=True)
        if not self.cfg.omni_walk:
            return self.decoder(self.encoders[interface](goal), obs_hist)
        kin_dim = self.cfg.goal_dim - self.cfg.cmd_dim
        g_kin = goal[..., :kin_dim]
        c_cmd = goal[..., kin_dim : kin_dim + self.cfg.cmd_dim] * self.cmd_scale
        z_kin = self.encoders[interface](g_kin)
        obs_s = obs_hist * self.decoder.scale
        z_adapt = self.history_adapter(obs_s)
        return self.decoder(z_kin, obs_s, extra=torch.cat([c_cmd, z_adapt], dim=-1), pre_scaled=True)

    def predict_contact_xi(self, obs_hist: torch.Tensor, pre_scaled: bool = False) -> torch.Tensor:
        """Training-only RMA auxiliary prediction of normalized contact tribology/roughness xi_norm[..., 0:6]."""
        if not (self.cfg.omni_walk or self.cfg.free_walk):
            raise RuntimeError("predict_contact_xi requires PolicyCfg(omni_walk=True) or PolicyCfg(free_walk=True)")
        obs_s = obs_hist if pre_scaled else (obs_hist * self.decoder.scale)
        return self.aux_contact_head(self.history_adapter(obs_s))


class HybridPolicy(Policy):
    """Convenience constructor guaranteeing omni_walk=True."""

    def __init__(self, cfg: PolicyCfg | None = None):
        cfg = PolicyCfg(omni_walk=True) if cfg is None else replace(cfg, omni_walk=True, free_walk=False)
        super().__init__(cfg)


class FreeWalkPolicy(Policy):
    """Convenience constructor guaranteeing free_walk=True."""

    def __init__(self, cfg: PolicyCfg | None = None):
        cfg = PolicyCfg(free_walk=True) if cfg is None else replace(cfg, free_walk=True, omni_walk=False)
        super().__init__(cfg)


class Critic(nn.Module):
    """V(canonical state 71, goal 680|692|3, xi 33|41, error 4|8) -> scalar."""

    def __init__(
        self,
        cfg: CriticCfg,
        feat_dim: int = 71,
        goal_dim: int | None = None,
        xi_dim: int | None = None,
        err_dim: int | None = None,
        pcfg: PolicyCfg | None = None,
    ):
        super().__init__()
        pcfg = pcfg or PolicyCfg(omni_walk=cfg.omni_walk, free_walk=cfg.free_walk)
        goal_dim = goal_dim if goal_dim is not None else pcfg.goal_dim
        xi_dim = xi_dim if xi_dim is not None else cfg.xi_dim
        err_dim = err_dim if err_dim is not None else cfg.err_dim
        self.mlp = MLP(feat_dim + goal_dim + xi_dim + err_dim, cfg.hidden, 1)
        self.register_buffer("goal_scale", _goal_scale_vector(pcfg, goal_dim))

    def forward(self, feat: torch.Tensor, goal: torch.Tensor, xi_norm: torch.Tensor, e_root: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([feat, goal * self.goal_scale, xi_norm, e_root], dim=-1)).squeeze(-1)


@torch.no_grad()
def warmstart_wm_from_mimic_ckpt(
    world_model: nn.Module,
    ckpt_state: dict | str | Path,
) -> dict[str, int]:
    """Exact 133-D -> 170-D WorldModel DynamicsMLP Layer-0 weight surgery + 1:1 TerminationHead copy
    from a standard SuperMimic checkpoint (e.g. ``logs/lafan1_paper_2gpu/ckpt_latest.pt``).

    Maps old 133-D input [canonical(s)(71), a_t(29), foot_friction(1), encoder_bias(29), torso_com(3)]
    to 170-D input [canonical(s)(71), a_t(29), a_{t-1}(29), mu_L, mu_R, mu_tor_L, mu_tor_R,
    solref_tc, rough_amp, kp, delay, encoder_bias(29), torso_com(3), mass(1)].
    """
    wm_dev = next(world_model.parameters()).device
    if isinstance(ckpt_state, (str, Path)):
        ckpt_state = torch.load(ckpt_state, map_location=wm_dev, weights_only=False)
    wm_sd: dict[str, torch.Tensor] | None = (
        ckpt_state.get("wm") if isinstance(ckpt_state, dict) and "wm" in ckpt_state else ckpt_state
    )
    if wm_sd is None:
        raise ValueError("checkpoint does not contain a 'wm' state dict")

    wm_params = dict(world_model.named_parameters())
    wm_buffers = dict(world_model.named_buffers())
    for k, v in wm_sd.items():
        if k == "dynamics.mlp.net.0.weight":
            continue
        if k in wm_params:
            wm_params[k].copy_(v.to(device=wm_params[k].device, dtype=wm_params[k].dtype))
        elif k in wm_buffers:
            wm_buffers[k].copy_(v.to(device=wm_buffers[k].device, dtype=wm_buffers[k].dtype))

    wm_w_old = wm_sd["dynamics.mlp.net.0.weight"].to(device=wm_dev, dtype=world_model.dynamics.mlp.net[0].weight.dtype)
    wm_w_new = world_model.dynamics.mlp.net[0].weight
    if wm_w_old.shape[1] == wm_w_new.shape[1]:
        wm_w_new.copy_(wm_w_old)
    elif wm_w_old.shape[1] == 133 and wm_w_new.shape[1] == 170:
        wm_w_new.zero_()
        # canonical(s) (0:71) and a_t (71:100) copied 1:1; a_{t-1} (100:129) stays 0.0.
        wm_w_new[:, 0:71].copy_(wm_w_old[:, 0:71])
        wm_w_new[:, 71:100].copy_(wm_w_old[:, 71:100])
        # xi mapping: old [foot_friction(1), encoder_bias(29), torso_com(3)] at 100:133
        # -> new [mu_L, mu_R, mu_tor_L, mu_tor_R, solref_tc, rough_amp, kp, delay, bias(29), com(3), mass(1)] at 129:170.
        wm_w_new[:, 129].copy_(0.5 * wm_w_old[:, 100])
        wm_w_new[:, 130].copy_(0.5 * wm_w_old[:, 100])
        wm_w_new[:, 129 + 8 : 129 + 37].copy_(wm_w_old[:, 101:130])
        wm_w_new[:, 129 + 37 : 129 + 40].copy_(wm_w_old[:, 130:133])
    else:
        raise ValueError(f"unexpected WM Layer-0 shapes: source {tuple(wm_w_old.shape)} -> target {tuple(wm_w_new.shape)}")
    return {"wm_layers": len(wm_sd)}


@torch.no_grad()
def warmstart_omni_from_mimic_ckpt(
    policy: Policy,
    world_model: nn.Module | None,
    ckpt_state: dict | str | Path,
) -> dict[str, int]:
    """Exact Layer-0 weight surgery from a standard 10-history / 680-goal / 133-WM SuperMimic checkpoint
    into an omni_walk HybridPolicy (15-history / 692-goal / 1455-decoder) and 170-D WorldModel.

    Guarantees exact step-0 output parity (<1e-6) between the warm-started HybridPolicy on 15-frame
    histories (whose newest 10 frames match the 10-frame history) and the source Policy.
    """
    if not policy.cfg.omni_walk:
        raise ValueError("warmstart_omni_from_mimic_ckpt expects policy.cfg.omni_walk == True")
    dev = next(policy.parameters()).device
    if isinstance(ckpt_state, (str, Path)):
        ckpt_state = torch.load(ckpt_state, map_location=dev, weights_only=False)

    p_sd: dict[str, torch.Tensor] = ckpt_state["policy"] if "policy" in ckpt_state else ckpt_state
    wm_sd: dict[str, torch.Tensor] | None = ckpt_state.get("wm") if isinstance(ckpt_state, dict) else None

    # 1. MotionEncoder: exact 1:1 copy (680 -> 2048 -> 1024 -> 512 -> 256 -> 32).
    enc_prefix = "encoders.motion.mlp.net."
    for k, v in p_sd.items():
        if k.startswith(enc_prefix):
            sub = k[len("encoders.motion.") :]
            target = dict(policy.encoders["motion"].named_parameters())[sub]
            target.copy_(v.to(device=target.device, dtype=target.dtype))

    # 2. Decoder hidden/output layers + Layer-0 bias: exact 1:1 copy.
    dec_params = dict(policy.decoder.named_parameters())
    for k, v in p_sd.items():
        if k.startswith("decoder.mlp.net.") and k != "decoder.mlp.net.0.weight":
            sub = k[len("decoder.") :]
            dec_params[sub].copy_(v.to(device=dec_params[sub].device, dtype=dec_params[sub].dtype))

    # 3. Decoder Layer-0 weight surgery: Linear(962, 2048) -> Linear(1455, 2048).
    w_old = p_sd["decoder.mlp.net.0.weight"].to(device=dev, dtype=dec_params["mlp.net.0.weight"].dtype)
    w_new = policy.decoder.mlp.net[0].weight
    latent_dim = policy.cfg.latent_dim  # 32
    cmd_dim = policy.cfg.cmd_dim  # 12
    adapt_dim = policy.cfg.adapt_dim  # 16
    new_hist = policy.cfg.history  # 15
    old_hist = (w_old.shape[1] - latent_dim) // 93  # 10
    if latent_dim + old_hist * 93 != w_old.shape[1]:
        raise ValueError(f"unexpected source decoder Layer-0 shape {tuple(w_old.shape)}")
    if new_hist < old_hist:
        raise ValueError(f"target history {new_hist} < source history {old_hist}")
    pad = new_hist - old_hist  # 5 oldest frames zeroed

    w_new.zero_()
    # z_kin (0:32) copied 1:1; c_cmd (32:44) and z_adapt (44:60) stay 0.0.
    w_new[:, :latent_dim].copy_(w_old[:, :latent_dim])
    old_off = latent_dim
    new_off = latent_dim + cmd_dim + adapt_dim  # 60
    for _, d in OBS_TERMS:
        w_new[:, new_off + pad * d : new_off + new_hist * d].copy_(w_old[:, old_off : old_off + old_hist * d])
        old_off += old_hist * d
        new_off += new_hist * d
    assert old_off == w_old.shape[1] and new_off == w_new.shape[1], (old_off, new_off, w_old.shape, w_new.shape)

    copied = {"policy_layers": len(p_sd), "wm_layers": 0}

    # 4. WorldModel DynamicsMLP (133 -> 170) & TerminationHead (1:1).
    if world_model is not None and wm_sd is not None:
        copied.update(warmstart_wm_from_mimic_ckpt(world_model, wm_sd))

    return copied
