"""Policy (clip tracking encoder+decoder & discrete 17-D footstep-walk policy), WM warm-start surgery, and critic."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn

from supermimic.world_model.dynamics import MLP
from supermimic.world_model.heads import OBS_TERMS

GOAL_DIM = 680
OMNI_HISTORY = 15
OMNI_OBS_DIM = 93 * OMNI_HISTORY  # 1395
OMNI_ADAPT_DIM = 16
OMNI_AUX_XI_DIM = 6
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
    goal_dim: int = GOAL_DIM  # 680 (+9 with anchor_obs) or 17 with footstep_walk
    footstep_walk: bool = False
    cmd_dim: int = FOOTSTEP_CMD_DIM
    cmd_term_scale: tuple[float, ...] = FOOTSTEP_CMD_SCALE
    adapt_hidden: tuple[int, ...] = (512, 256)
    adapt_dim: int = OMNI_ADAPT_DIM
    aux_xi_dim: int = OMNI_AUX_XI_DIM

    def __post_init__(self) -> None:
        if self.footstep_walk:
            if self.history == 10:
                self.history = OMNI_HISTORY
            if self.goal_dim == GOAL_DIM:
                self.goal_dim = FOOTSTEP_CMD_DIM
            if len(self.cmd_term_scale) != self.cmd_dim:
                self.cmd_dim = FOOTSTEP_CMD_DIM
                self.cmd_term_scale = FOOTSTEP_CMD_SCALE


@dataclass
class CriticCfg:
    hidden: tuple[int, ...] = (256, 128)
    footstep_walk: bool = False
    err_dim: int = 4
    xi_dim: int = 33
    twin: bool | None = None
    use_layernorm: bool | None = None
    ema_tau: float | None = None

    def __post_init__(self) -> None:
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
    for (_name, d), s in zip(OBS_TERMS, cfg.obs_term_scale):
        parts.append(torch.full((cfg.history * d,), 1.0 / s))
    return torch.cat(parts)  # term-major layout matches the flattened history


def _goal_scale_vector(cfg: PolicyCfg, goal_dim: int) -> torch.Tensor:
    if cfg.footstep_walk:
        scales = tuple(float(s) for s in cfg.cmd_term_scale)
        if len(scales) == goal_dim:
            return torch.tensor([1.0 / s for s in scales], dtype=torch.float32)
        return torch.ones(goal_dim, dtype=torch.float32)
    sizes = (29, 29, 3, 3, 3, 1)
    per_frame = torch.cat([torch.full((n,), 1.0 / s) for n, s in zip(sizes, cfg.goal_term_scale)])
    k, extra = divmod(goal_dim, 68)
    return torch.cat([per_frame.repeat(k), torch.ones(extra)])


class MotionEncoder(nn.Module):
    def __init__(self, cfg: PolicyCfg, goal_dim: int | None = None):
        super().__init__()
        goal_dim = goal_dim or cfg.goal_dim
        self.mlp = MLP(goal_dim, cfg.encoder_hidden, cfg.latent_dim)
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
    """Clip tracking policy ``a = dec(enc_motion(g), o_hist)`` or discrete 17-D ``footstep_walk`` policy."""

    def __init__(self, cfg: PolicyCfg):
        super().__init__()
        self.cfg = cfg
        obs_dim = 93 * cfg.history
        if cfg.footstep_walk:
            # Pure-command architecture: NO MotionEncoder ((17 + 16 + 1395) -> 2048 -> 1024 -> 512 -> 256 -> 29).
            self.history_adapter = HistoryAdapter(cfg, obs_dim=obs_dim)
            # Training-only auxiliary head predicting xi_norm[0:6]; never executed in forward() / ONNX export.
            self.aux_contact_head = nn.Linear(cfg.adapt_dim, cfg.aux_xi_dim)
            self.register_buffer("cmd_scale", torch.tensor([1.0 / float(s) for s in cfg.cmd_term_scale], dtype=torch.float32))
            self.decoder = Decoder(cfg, obs_dim=obs_dim, extra_dim=cfg.cmd_dim + cfg.adapt_dim, latent_dim=0)
        else:
            self.encoders = nn.ModuleDict({"motion": MotionEncoder(cfg)})
            self.decoder = Decoder(cfg, obs_dim=obs_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, interface: str = "motion") -> torch.Tensor:
        if self.cfg.footstep_walk:
            cmd_s = goal * self.cmd_scale
            obs_s = obs_hist * self.decoder.scale
            z_adapt = self.history_adapter(obs_s)
            return self.decoder(None, obs_s, extra=torch.cat([cmd_s, z_adapt], dim=-1), pre_scaled=True)
        return self.decoder(self.encoders[interface](goal), obs_hist)

    def predict_contact_xi(self, obs_hist: torch.Tensor, pre_scaled: bool = False) -> torch.Tensor:
        """Training-only RMA auxiliary prediction of normalized contact tribology/roughness xi_norm[..., 0:6]."""
        if not self.cfg.footstep_walk:
            raise RuntimeError("predict_contact_xi requires PolicyCfg(footstep_walk=True)")
        obs_s = obs_hist if pre_scaled else (obs_hist * self.decoder.scale)
        return self.aux_contact_head(self.history_adapter(obs_s))


class FootstepWalkPolicy(Policy):
    """Convenience constructor guaranteeing footstep_walk=True (17-D discrete footstep g_step, zero v_body)."""

    def __init__(self, cfg: PolicyCfg | None = None):
        cfg = PolicyCfg(footstep_walk=True) if cfg is None else replace(cfg, footstep_walk=True)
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
    """V(canonical state 71, goal 680|17, xi 33|41, error 4|84) -> scalar.

    When ``cfg.twin=True``, instantiates two independent value heads (``self.mlp`` and ``self.mlp2``);
    ``forward()`` returns ``torch.minimum(v1, v2)`` and ``forward_both()`` returns ``(v1, v2)``.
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
        pcfg = pcfg or PolicyCfg(footstep_walk=cfg.footstep_walk)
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
    from a standard SuperMimic checkpoint (e.g. ``downloads/e11c_0220000/ckpt_e11c_0220000.pt``).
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
        wm_w_new[:, 0:71].copy_(wm_w_old[:, 0:71])
        wm_w_new[:, 71:100].copy_(wm_w_old[:, 71:100])
        scale_ratio = 0.5 * (0.50 / 0.45)
        wm_w_new[:, 129].copy_(scale_ratio * wm_w_old[:, 100])
        wm_w_new[:, 130].copy_(scale_ratio * wm_w_old[:, 100])
        wm_w_new[:, 129 + 8 : 129 + 37].copy_(wm_w_old[:, 101:130])
        wm_w_new[:, 129 + 37 : 129 + 40].copy_(wm_w_old[:, 130:133])
    else:
        raise ValueError(f"unexpected WM Layer-0 shapes: source {tuple(wm_w_old.shape)} -> target {tuple(wm_w_new.shape)}")
    return {"wm_layers": len(wm_sd)}
