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
FOOTSTEP_CMD_DIM = 17
FOOTSTEP_CMD_SCALE: tuple[float, ...] = (
    1.0,
    1.0,
    1.0,
    0.5,
    0.5,
    0.25,
    1.0,
    1.0,
    1.0,
    1.0,
    0.5,
    0.5,
    0.5,
    0.25,
    1.0,
    1.0,
    1.0,
)
FOOTSTEP_ERR_DIM = 84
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
    goal_dim: int = GOAL_DIM  # 680 (+9 with anchor_obs, 692 with omni_walk, 3 with free_walk, 17 with footstep_walk)
    omni_walk: bool = False
    free_walk: bool = False
    footstep_walk: bool = False
    cmd_dim: int = OMNI_CMD_DIM
    cmd_term_scale: tuple[float, ...] = OMNI_CMD_SCALE
    adapt_hidden: tuple[int, ...] = (512, 256)
    adapt_dim: int = OMNI_ADAPT_DIM
    aux_xi_dim: int = OMNI_AUX_XI_DIM

    def __post_init__(self) -> None:
        n_modes = int(bool(self.omni_walk)) + int(bool(self.free_walk)) + int(bool(self.footstep_walk))
        if n_modes > 1:
            raise ValueError("PolicyCfg allows at most one of omni_walk, free_walk, footstep_walk")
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
        elif self.footstep_walk:
            if self.history == 10:
                self.history = OMNI_HISTORY
            if self.goal_dim == GOAL_DIM:
                self.goal_dim = FOOTSTEP_CMD_DIM
            if self.cmd_dim == OMNI_CMD_DIM:
                self.cmd_dim = FOOTSTEP_CMD_DIM
            if tuple(self.cmd_term_scale) == OMNI_CMD_SCALE:
                self.cmd_term_scale = FOOTSTEP_CMD_SCALE


@dataclass
class CriticCfg:
    hidden: tuple[int, ...] = (256, 128)
    omni_walk: bool = False
    free_walk: bool = False
    footstep_walk: bool = False
    err_dim: int = 4
    xi_dim: int = 33
    twin: bool | None = None
    use_layernorm: bool | None = None
    ema_tau: float | None = None

    def __post_init__(self) -> None:
        n_modes = int(bool(self.omni_walk)) + int(bool(self.free_walk)) + int(bool(self.footstep_walk))
        if n_modes > 1:
            raise ValueError("CriticCfg allows at most one of omni_walk, free_walk, footstep_walk")
        twin_is_default = self.twin is None or getattr(self, "_twin_defaulted", False)
        ln_is_default = self.use_layernorm is None or getattr(self, "_ln_defaulted", False)
        ema_is_default = self.ema_tau is None or getattr(self, "_ema_defaulted", False)
        if self.footstep_walk:
            if self.hidden == (256, 128):
                self.hidden = (1024, 512, 256)
            if self.err_dim == 4:
                self.err_dim = FOOTSTEP_ERR_DIM
            if self.xi_dim == 33:
                self.xi_dim = 41
            if twin_is_default:
                self.twin = True
            if ln_is_default:
                self.use_layernorm = True
            if ema_is_default:
                self.ema_tau = 0.01
            self._twin_defaulted = False
            self._ln_defaulted = False
            self._ema_defaulted = False
        else:
            if self.omni_walk or self.free_walk:
                if self.hidden == (256, 128):
                    self.hidden = (512, 256)
                if self.err_dim == 4:
                    self.err_dim = 8
                if self.xi_dim == 33:
                    self.xi_dim = 41
            self._twin_defaulted = self.twin is None
            self._ln_defaulted = self.use_layernorm is None
            self._ema_defaulted = self.ema_tau is None
            if self.twin is None:
                self.twin = False
            if self.use_layernorm is None:
                self.use_layernorm = False
            if self.ema_tau is None:
                self.ema_tau = 0.0
        if not 0.0 <= float(self.ema_tau) <= 1.0:
            raise ValueError(f"CriticCfg.ema_tau must be in [0, 1], got {self.ema_tau}")


def _obs_scale_vector(cfg: PolicyCfg) -> torch.Tensor:
    parts = []
    for (name, d), s in zip(OBS_TERMS, cfg.obs_term_scale):
        parts.append(torch.full((cfg.history * d,), 1.0 / s))
    return torch.cat(parts)  # term-major layout matches the flattened history


def _goal_scale_vector(cfg: PolicyCfg, goal_dim: int) -> torch.Tensor:
    if cfg.free_walk or cfg.footstep_walk:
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
    """a = dec(enc_motion(g), o_hist), hybrid omni-walk policy, pure-command free-walk, or footstep-walk policy."""

    def __init__(self, cfg: PolicyCfg):
        super().__init__()
        self.cfg = cfg
        obs_dim = 93 * cfg.history
        if cfg.free_walk or cfg.footstep_walk:
            # Pure-command architecture: NO MotionEncoder ((cmd_dim + 16 + 1395) -> 2048 -> 1024 -> 512 -> 256 -> 29).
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
        if self.cfg.free_walk or self.cfg.footstep_walk:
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
        if not (self.cfg.omni_walk or self.cfg.free_walk or self.cfg.footstep_walk):
            raise RuntimeError(
                "predict_contact_xi requires PolicyCfg(omni_walk=True | free_walk=True | footstep_walk=True)"
            )
        obs_s = obs_hist if pre_scaled else (obs_hist * self.decoder.scale)
        return self.aux_contact_head(self.history_adapter(obs_s))


class HybridPolicy(Policy):
    """Convenience constructor guaranteeing omni_walk=True."""

    def __init__(self, cfg: PolicyCfg | None = None):
        cfg = PolicyCfg(omni_walk=True) if cfg is None else replace(cfg, omni_walk=True, free_walk=False, footstep_walk=False)
        super().__init__(cfg)


class FreeWalkPolicy(Policy):
    """Convenience constructor guaranteeing free_walk=True."""

    def __init__(self, cfg: PolicyCfg | None = None):
        cfg = PolicyCfg(free_walk=True) if cfg is None else replace(cfg, free_walk=True, omni_walk=False, footstep_walk=False)
        super().__init__(cfg)


class FootstepWalkPolicy(Policy):
    """Convenience constructor guaranteeing footstep_walk=True (17-D discrete footstep g_step, zero v_body)."""

    def __init__(self, cfg: PolicyCfg | None = None):
        cfg = (
            PolicyCfg(footstep_walk=True)
            if cfg is None
            else replace(cfg, footstep_walk=True, omni_walk=False, free_walk=False)
        )
        super().__init__(cfg)


class _LayerNormMLP(nn.Module):
    """MLP with LayerNorm on every hidden layer (mirrors ``MLP.net`` attribute layout)."""

    def __init__(self, in_dim: int, hidden: tuple[int, ...], out_dim: int, act=nn.SiLU):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), act()]
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _build_critic_mlp(in_dim: int, hidden: tuple[int, ...], use_layernorm: bool) -> nn.Module:
    if use_layernorm:
        return _LayerNormMLP(in_dim, hidden, 1)
    return MLP(in_dim, hidden, 1)


class Critic(nn.Module):
    """V(canonical state 71, goal 680|692|3|17, xi 33|41, error 4|8|84) -> scalar.

    When ``cfg.twin=True``, instantiates two independent value heads (``self.mlp`` and ``self.mlp2``);
    ``forward()`` returns ``torch.minimum(v1, v2)`` and ``forward_both()`` returns ``(v1, v2)``.
    Keeping ``self.mlp`` as the first head preserves 100% legacy single-critic checkpoint compatibility.
    """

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
        self.cfg = cfg
        pcfg = pcfg or PolicyCfg(omni_walk=cfg.omni_walk, free_walk=cfg.free_walk, footstep_walk=cfg.footstep_walk)
        goal_dim = goal_dim if goal_dim is not None else pcfg.goal_dim
        xi_dim = xi_dim if xi_dim is not None else cfg.xi_dim
        err_dim = err_dim if err_dim is not None else cfg.err_dim
        in_dim = feat_dim + goal_dim + xi_dim + err_dim
        self.is_twin = bool(cfg.twin)
        self.use_layernorm = bool(cfg.use_layernorm)
        self.mlp = _build_critic_mlp(in_dim, tuple(cfg.hidden), self.use_layernorm)
        self.mlp2 = _build_critic_mlp(in_dim, tuple(cfg.hidden), self.use_layernorm) if self.is_twin else None
        self.register_buffer("goal_scale", _goal_scale_vector(pcfg, goal_dim))

    def _cat_inputs(
        self, feat: torch.Tensor, goal: torch.Tensor, xi_norm: torch.Tensor, e_root: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat([feat, goal * self.goal_scale, xi_norm, e_root], dim=-1)

    def forward_both(
        self, feat: torch.Tensor, goal: torch.Tensor, xi_norm: torch.Tensor, e_root: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._cat_inputs(feat, goal, xi_norm, e_root)
        v1 = self.mlp(x).squeeze(-1)
        if self.mlp2 is None:
            return v1, v1
        v2 = self.mlp2(x).squeeze(-1)
        return v1, v2

    def forward(self, feat: torch.Tensor, goal: torch.Tensor, xi_norm: torch.Tensor, e_root: torch.Tensor) -> torch.Tensor:
        v1, v2 = self.forward_both(feat, goal, xi_norm, e_root)
        if self.mlp2 is None:
            return v1
        return torch.minimum(v1, v2)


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
        # Preserve target term_head.scale ([1/height_thr, 1/tilt_thr]) so pretrained normalized
        # termination boundaries rescale cleanly to target thresholds (e.g. 0.8 -> 0.36 for footstep_walk).
        if k in ("dynamics.mlp.net.0.weight", "term_head.scale"):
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
        # Compensate xi_scale change: old foot_friction scale=0.45 -> new mu_L/mu_R scale=0.50 (both offset 0.75).
        # (mu - 0.75) / 0.45 = (0.50 / 0.45) * (mu - 0.75) / 0.50, split 50/50 across mu_L and mu_R.
        scale_ratio = 0.5 * (0.50 / 0.45)
        wm_w_new[:, 129].copy_(scale_ratio * wm_w_old[:, 100])
        wm_w_new[:, 130].copy_(scale_ratio * wm_w_old[:, 100])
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


@torch.no_grad()
def warmstart_footstep_from_free_walk_ckpt(
    policy: Policy,
    world_model: nn.Module | None,
    ckpt_state: dict | str | Path,
    amp_disc: nn.Module | None = None,
) -> dict[str, int]:
    """Tier-B full inheritance from an Omni-Walk V2 (``free_walk``) checkpoint into ``FootstepWalkPolicy``.

    Copies ``history_adapter``, ``aux_contact_head``, ``decoder`` hidden/output layers + Layer-0 bias +
    ``decoder.scale`` 1:1, performs exact Layer-0 weight surgery ``Linear(1414, 2048) -> Linear(1428, 2048)``
    (zeroing ``w_new[:, :17]`` and copying ``w_old[:, 3:] -> w_new[:, 17:]`` for exact ``< 1e-6`` step-0
    parity with ``FreeWalkPolicy(obs_hist, zeros(3))``), copies the 170-D ``WorldModel`` 1:1, and optionally
    copies ``AMPDiscriminator`` weights/buffers 1:1 while leaving ``Critic`` freshly initialized.
    """
    if not policy.cfg.footstep_walk:
        raise ValueError("warmstart_footstep_from_free_walk_ckpt expects policy.cfg.footstep_walk == True")

    dev = next(policy.parameters()).device
    if isinstance(ckpt_state, (str, Path)):
        ckpt_state = torch.load(ckpt_state, map_location=dev, weights_only=False)

    p_sd: dict[str, torch.Tensor] = (
        ckpt_state["policy"] if isinstance(ckpt_state, dict) and "policy" in ckpt_state else ckpt_state
    )
    wm_sd: dict[str, torch.Tensor] | None = ckpt_state.get("wm") if isinstance(ckpt_state, dict) else None
    amp_sd: dict[str, torch.Tensor] | None = ckpt_state.get("amp") if isinstance(ckpt_state, dict) else None

    if "decoder.mlp.net.0.weight" not in p_sd:
        raise ValueError("source checkpoint policy state_dict missing 'decoder.mlp.net.0.weight'")
    if "history_adapter.mlp.net.0.weight" not in p_sd:
        raise ValueError("source checkpoint is not a FreeWalkPolicy (missing 'history_adapter.mlp.net.0.weight')")

    obs_dim = 93 * int(policy.cfg.history)
    adapt_dim = int(policy.cfg.adapt_dim)
    new_cmd_dim = int(policy.cfg.cmd_dim)
    w_new = policy.decoder.mlp.net[0].weight
    w_old = p_sd["decoder.mlp.net.0.weight"].to(device=dev, dtype=w_new.dtype)

    expected_new_in = new_cmd_dim + adapt_dim + obs_dim
    if w_new.shape[1] != expected_new_in:
        raise ValueError(f"unexpected target FootstepWalkPolicy Layer-0 shape {tuple(w_new.shape)} (expected in={expected_new_in})")
    old_cmd_dim = int(w_old.shape[1]) - (adapt_dim + obs_dim)
    if old_cmd_dim != FREE_CMD_DIM or w_old.shape[0] != w_new.shape[0]:
        raise ValueError(
            f"unexpected source FreeWalkPolicy Layer-0 shape {tuple(w_old.shape)} for target {tuple(w_new.shape)} "
            f"(inferred old_cmd_dim={old_cmd_dim}, expected {FREE_CMD_DIM})"
        )

    # 1. Copy history_adapter, aux_contact_head, and decoder (all params & buffers except cmd_scale & Layer-0 weight).
    p_params = dict(policy.named_parameters())
    p_buffers = dict(policy.named_buffers())
    copied_policy_tensors = 0
    for k, v in p_sd.items():
        if k in ("decoder.mlp.net.0.weight", "cmd_scale"):
            continue
        if k.startswith(("history_adapter.", "aux_contact_head.", "decoder.")):
            if k in p_params:
                if p_params[k].shape != v.shape:
                    raise ValueError(f"shape mismatch for parameter {k!r}: source {tuple(v.shape)} vs target {tuple(p_params[k].shape)}")
                p_params[k].copy_(v.to(device=p_params[k].device, dtype=p_params[k].dtype))
                copied_policy_tensors += 1
            elif k in p_buffers:
                if p_buffers[k].shape != v.shape:
                    raise ValueError(f"shape mismatch for buffer {k!r}: source {tuple(v.shape)} vs target {tuple(p_buffers[k].shape)}")
                p_buffers[k].copy_(v.to(device=p_buffers[k].device, dtype=p_buffers[k].dtype))
                copied_policy_tensors += 1

    # 2. Exact Decoder Layer-0 weight surgery: [0:new_cmd_dim] = 0.0, [new_cmd_dim:] <- w_old[:, old_cmd_dim:].
    w_new.zero_()
    w_new[:, new_cmd_dim:].copy_(w_old[:, old_cmd_dim:])
    copied_policy_tensors += 1

    copied: dict[str, int] = {
        "policy_layers": copied_policy_tensors,
        "wm_layers": 0,
        "amp_layers": 0,
    }

    # 3. 170-D WorldModel 1:1 copy (via warmstart_wm_from_mimic_ckpt).
    if world_model is not None and wm_sd is not None:
        copied.update(warmstart_wm_from_mimic_ckpt(world_model, wm_sd))

    # 4. Optional AMPDiscriminator 1:1 copy (including spectral_norm _u/_v buffers); skip gracefully on mismatch.
    if amp_disc is not None and isinstance(amp_sd, dict) and len(amp_sd) > 0:
        cur_amp_sd = amp_disc.state_dict()
        if set(cur_amp_sd.keys()) == set(amp_sd.keys()) and all(
            cur_amp_sd[k].shape == v.shape for k, v in amp_sd.items()
        ):
            amp_disc.load_state_dict(
                {k: v.to(device=cur_amp_sd[k].device, dtype=cur_amp_sd[k].dtype) for k, v in amp_sd.items()}
            )
            copied["amp_layers"] = len(amp_sd)

    return copied
