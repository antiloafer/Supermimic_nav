"""Recurrent PPO for sampled Teacher actions and shielded physical transitions.

Provides full-GPU batched ``(T_max, B)`` recurrent PPO with an asymmetric privileged critic
(:class:`EgoAsymmetricCritic`), exact hybrid action masking (``phi > 0.65`` ``u_1`` lock,
monotone ``stop_flag_k``, and DS-stop dual-row ``first_swing_logit``), and exact analytical
``KL-to-BC`` trust region (:func:`ppo_update_batched`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from supermimic.planner.ego_sampler_np import (
    EGO_HIDDEN_DIM,
    EGO_HORIZON,
    EGO_PATH_NUM_WAYPOINTS,
    EGO_PATH_WAYPOINT_DIM,
)
from supermimic.planner.footstep_sampler_np import (
    SAMPLER_DEFAULT_LOG_STD_MAX,
    SAMPLER_DEFAULT_LOG_STD_MIN,
    SAMPLER_NUM_MODES,
)
from supermimic.policy.ego_footstep_net import EgoFootstepSamplerNet
from supermimic.policy.footstep_kinematics_torch import split_raw_sampler_output_torch
from supermimic.training.distributed import (
    allreduce_grads,
    nonfinite_flag,
    reduce_tensor,
    world_size,
)

EGO_PRIV_STATE_DIM: int = 32
# Shared by offline demonstrations and physical rollouts. Intra-step events are extra.
EGO_TRAIN_MAX_STEPS: int = 32

_LOG_2PI: float = math.log(2.0 * math.pi)
_LOG_2: float = math.log(2.0)

_ShiftGridFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
_ShiftRefPathFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
_SHIFT_FNS_CACHE: tuple[_ShiftGridFn, _ShiftRefPathFn] | None = None


def _get_ego_shift_fns() -> tuple[_ShiftGridFn, _ShiftRefPathFn]:
    """Lazily resolve GPU shift helpers from ``supermimic.envs.ego_grid_torch``."""
    global _SHIFT_FNS_CACHE
    if _SHIFT_FNS_CACHE is None:
        from supermimic.envs.ego_grid_torch import (
            shift_ego_grid_torch,
            shift_ref_path_torch,
        )

        _SHIFT_FNS_CACHE = (shift_ego_grid_torch, shift_ref_path_torch)
    return _SHIFT_FNS_CACHE


# ---------------------------------------------------------------------------
# Batched GPU Data Containers & Asymmetric Privileged Critic
# ---------------------------------------------------------------------------


@dataclass
class EgoRolloutBatch:
    """Compact ``(T, B)`` decision rollout buffer for batched recurrent PPO."""

    local_grid: torch.Tensor  # (T, B, 12, 64, 64) float32 (pre-shift Left-stance when first_swing_mask=True)
    obs_state: torch.Tensor  # (T, B, obs_dim) float32
    local_ref_path: torch.Tensor  # (T, B, 12, 5) float32 (pre-shift Left-stance when first_swing_mask=True)
    step_delta: torch.Tensor  # (T, B, 3) float32 (left_to_right when first_swing_mask=True, else stance delta or 0)
    prev_plan_shifted: torch.Tensor  # (T, B, 28) float32
    priv_state: torch.Tensor  # (T, B, priv_dim) float32
    mode: torch.Tensor  # (T, B) int64 in {0, 1, 2}
    latent: torch.Tensor  # (T, B, 6, 4) float32 (sampled pre-tanh for chosen mode)
    stops: torch.Tensor  # (T, B, 6) float32 in {0.0, 1.0}
    first_foot: torch.Tensor  # (T, B) int64 in {0, 1} (1=left, 0=right; used when first_swing_mask=True)
    valid_mask: torch.Tensor  # (T, B) bool
    done_mask: torch.Tensor  # (T, B) bool (resets GRU hidden state AFTER step t)
    u1_locked_mask: torch.Tensor  # (T, B) bool (phi > 0.65 during swing -> masks k=0)
    first_swing_mask: torch.Tensor  # (T, B) bool (DS-stop exit -> dual-row eval + first_swing_logit)
    old_log_prob: torch.Tensor  # (T, B) float32
    old_value: torch.Tensor  # (T, B) float32
    rewards: torch.Tensor  # (T, B) float32
    bootstrap_value: torch.Tensor | None = None  # (B,) float32
    executed_stops: torch.Tensor | None = None  # (T, B, 6) geometry-gated actions in physical rollouts


class EgoAsymmetricCritic(nn.Module):
    """Training-only asymmetric value critic ``V(h_t, priv_state) -> (*lead,)``.

    Strictly training-only and never exported to deployment ``.onnx`` / ``.npz`` artifacts.
    """

    def __init__(
        self,
        hidden_dim: int = EGO_HIDDEN_DIM,
        priv_dim: int = EGO_PRIV_STATE_DIM,
        mlp_hidden: tuple[int, ...] = (256, 128),
    ) -> None:
        super().__init__()
        h_dim = int(hidden_dim)
        p_dim = int(priv_dim)
        widths = tuple(int(w) for w in mlp_hidden)
        if h_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}.")
        if p_dim < 0:
            raise ValueError(f"priv_dim must be >= 0, got {priv_dim}.")
        if any(w < 1 for w in widths):
            raise ValueError(f"mlp_hidden entries must be >= 1, got {widths}.")

        self.hidden_dim = h_dim
        self.priv_dim = p_dim
        self.mlp_hidden = widths
        self.priv_norm: nn.Module = nn.LayerNorm(p_dim) if p_dim > 0 else nn.Identity()

        layers: list[nn.Module] = []
        in_dim = h_dim + p_dim
        for width in widths:
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.LayerNorm(width))
            layers.append(nn.SiLU())
            in_dim = width
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, h: torch.Tensor, priv_state: torch.Tensor) -> torch.Tensor:
        """Predict scalar state value of shape ``(*lead,)`` float32."""
        if h.ndim < 1 or h.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected h trailing dim {self.hidden_dim}, got shape {tuple(h.shape)}."
            )
        if self.priv_dim > 0:
            if priv_state.ndim < 1 or priv_state.shape[-1] != self.priv_dim:
                raise ValueError(
                    f"Expected priv_state trailing dim {self.priv_dim}, "
                    f"got shape {tuple(priv_state.shape)}."
                )
            priv = priv_state.to(device=h.device, dtype=h.dtype)
            if priv.shape[:-1] != h.shape[:-1]:
                lead = torch.broadcast_shapes(h.shape[:-1], priv.shape[:-1])
                h = h.expand(*lead, self.hidden_dim)
                priv = priv.expand(*lead, self.priv_dim)
            x = torch.cat((h, self.priv_norm(priv)), dim=-1)
        else:
            x = h
        return self.mlp(x).squeeze(-1)


@dataclass
class EgoPPOConfig:
    """Hyperparameters for batched recurrent PPO with analytical ``KL-to-BC``."""

    epochs: int = 4
    num_minibatches: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_loss_coef: float = 0.5
    huber_beta: float = 1.0
    ent_coef_discrete: float = 0.005
    ent_coef_continuous: float = 0.001
    w_kl_bc: float = 0.015
    kl_bc_target: float | None = 0.45
    w_kl_bc_min: float = 0.01
    w_kl_bc_max: float = 2.0
    target_kl: float | None = 0.05
    grad_clip: float = 1.0
    include_tanh_jacobian: bool = True
    detach_critic_hidden: bool = True
    kl_bc_adapt_factor: float = 1.5
    log_std_min: float = SAMPLER_DEFAULT_LOG_STD_MIN
    log_std_max: float = SAMPLER_DEFAULT_LOG_STD_MAX
    tanh_eps: float = 1.0e-6
    terminal_kl_boost: float = 6.0
    terminal_kl_radius_m: float = 0.75

    def __post_init__(self) -> None:
        self.epochs = int(self.epochs)
        self.num_minibatches = int(self.num_minibatches)
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}.")
        if self.num_minibatches < 1:
            raise ValueError(f"num_minibatches must be >= 1, got {self.num_minibatches}.")
        for name in ("gamma", "gae_lambda"):
            val = float(getattr(self, name))
            if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val}.")
        if not (math.isfinite(self.terminal_kl_boost) and self.terminal_kl_boost >= 1.0):
            raise ValueError("terminal_kl_boost must be finite and >= 1.0")
        for name in ("clip_eps", "huber_beta", "grad_clip", "terminal_kl_radius_m"):
            val = float(getattr(self, name))
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"{name} must be finite and > 0, got {val}.")
        for name in (
            "value_loss_coef",
            "ent_coef_discrete",
            "ent_coef_continuous",
            "w_kl_bc",
            "w_kl_bc_min",
            "w_kl_bc_max",
        ):
            val = float(getattr(self, name))
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {val}.")
        if float(self.w_kl_bc_min) > float(self.w_kl_bc_max):
            raise ValueError(
                f"w_kl_bc_min ({self.w_kl_bc_min}) must be <= w_kl_bc_max ({self.w_kl_bc_max})."
            )
        if self.kl_bc_target is not None:
            kt = float(self.kl_bc_target)
            if not (math.isfinite(kt) and kt > 0.0):
                raise ValueError(f"kl_bc_target must be None or > 0, got {self.kl_bc_target}.")
            self.kl_bc_target = kt
        if self.target_kl is not None:
            tk = float(self.target_kl)
            if not (math.isfinite(tk) and tk > 0.0):
                raise ValueError(f"target_kl must be None or > 0, got {self.target_kl}.")
            self.target_kl = tk
        if not (math.isfinite(float(self.kl_bc_adapt_factor)) and float(self.kl_bc_adapt_factor) >= 1.0):
            raise ValueError(
                f"kl_bc_adapt_factor must be finite and >= 1.0, got {self.kl_bc_adapt_factor}."
            )
        if not (
            math.isfinite(float(self.log_std_min))
            and math.isfinite(float(self.log_std_max))
            and float(self.log_std_min) <= float(self.log_std_max)
        ):
            raise ValueError(
                f"Expected finite log_std_min <= log_std_max, "
                f"got ({self.log_std_min}, {self.log_std_max})."
            )
        if not (math.isfinite(float(self.tanh_eps)) and 0.0 < float(self.tanh_eps) < 0.1):
            raise ValueError(f"tanh_eps must be in (0, 0.1), got {self.tanh_eps}.")


# ---------------------------------------------------------------------------
# Shared Zero-Sync Policy Distribution Helpers (Rollout == PPO bit-for-bit)
# ---------------------------------------------------------------------------


def _rand_tensor(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    gen_dev = device if generator is None else generator.device
    out = torch.rand(shape, device=gen_dev, dtype=dtype, generator=generator)
    return out if gen_dev == device else out.to(device=device)


def _randn_tensor(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    gen_dev = device if generator is None else generator.device
    out = torch.randn(shape, device=gen_dev, dtype=dtype, generator=generator)
    return out if gen_dev == device else out.to(device=device)


def _gather_mode(t: torch.Tensor, mode_idx: torch.Tensor, *, mode_dim: int) -> torch.Tensor:
    """Gather slice along ``mode_dim`` using ``mode_idx`` matching leading dims before ``mode_dim``."""
    pos_dim = mode_dim if mode_dim >= 0 else t.ndim + mode_dim
    lead = t.shape[:pos_dim]
    tail = t.shape[pos_dim + 1 :]
    idx = mode_idx.to(device=t.device, dtype=torch.int64).reshape(*lead, 1, *([1] * len(tail)))
    idx = idx.expand(*lead, 1, *tail)
    return torch.gather(t, dim=pos_dim, index=idx).squeeze(pos_dim)


def _bernoulli_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Overflow-safe analytical Bernoulli entropy ``H(sigmoid(logits))``."""
    p = torch.sigmoid(logits)
    log_p = -F.softplus(-logits)
    log_1mp = -F.softplus(logits)
    return (-(p * log_p + (1.0 - p) * log_1mp)).clamp_min(0.0)


def _bernoulli_kl_from_logits(logits_a: torch.Tensor, logits_r: torch.Tensor) -> torch.Tensor:
    """Overflow-safe exact Bernoulli KL ``D_KL(a || r)`` (exact ``0.0`` when equal)."""
    p_a = torch.sigmoid(logits_a)
    log_p_a = -F.softplus(-logits_a)
    log_1mp_a = -F.softplus(logits_a)
    log_p_r = -F.softplus(-logits_r)
    log_1mp_r = -F.softplus(logits_r)
    return (p_a * (log_p_a - log_p_r) + (1.0 - p_a) * (log_1mp_a - log_1mp_r)).clamp_min(0.0)


def _squeeze_last_if_singleton(t: torch.Tensor, target_ndim: int) -> torch.Tensor:
    if t.ndim == target_ndim + 1 and t.shape[-1] == 1:
        return t.squeeze(-1)
    return t


def compute_action_masks_torch(
    stops: torch.Tensor,
    u1_locked_mask: torch.Tensor,
    first_swing_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ``(cont_step_mask, stop_step_mask)`` in ``{0.0, 1.0}`` of shape ``(*lead, K)``.

    Masking invariants:
      * Monotone stop: any step ``j`` after the first ``k`` with ``stops[..., k] > 0.5`` is masked
        to ``0.0`` in both ``cont_step_mask`` and ``stop_step_mask``.
      * ``u1_locked_mask`` (``phi > 0.65`` during swing): masks ``k = 0`` to ``0.0`` in both
        ``cont_step_mask`` and ``stop_step_mask`` (exact zero gradient to ``u_1`` and ``stop_1``).
      * ``first_swing_mask`` (DS-stop exit): when ``stops[..., 0] > 0.5`` (staying in DS-stop),
        ``stop_step_mask[..., 0]`` stays active (unless ``u1_locked``), while ``cont_step_mask[..., 0]``
        is ``0.0`` because no step ``u_1`` is executed.
    """
    dev = stops.device
    stop_bin = stops > 0.5
    stop_i = stop_bin.to(dtype=torch.int64)
    prior_stop = (stop_i.cumsum(dim=-1) - stop_i) > 0
    open_mask = ~prior_stop

    u1_locked = u1_locked_mask.to(device=dev, dtype=torch.bool)
    first_swing = first_swing_mask.to(device=dev, dtype=torch.bool)

    stop0 = ~u1_locked
    cont0 = (~u1_locked) & (~(first_swing & stop_bin[..., 0]))

    if stops.shape[-1] > 1:
        tail = open_mask[..., 1:]
        stop_mask_bool = torch.cat((stop0.unsqueeze(-1), tail), dim=-1)
        cont_mask_bool = torch.cat((cont0.unsqueeze(-1), tail), dim=-1)
    else:
        stop_mask_bool = stop0.unsqueeze(-1)
        cont_mask_bool = cont0.unsqueeze(-1)

    out_dtype = stops.dtype if stops.is_floating_point() else torch.float32
    return cont_mask_bool.to(dtype=out_dtype), stop_mask_bool.to(dtype=out_dtype)


def forward_ego_step_torch(
    model: EgoFootstepSamplerNet,
    local_grid: torch.Tensor,
    obs_state: torch.Tensor,
    local_ref_path: torch.Tensor,
    step_delta: torch.Tensor,
    prev_plan_shifted: torch.Tensor,
    h_prev: torch.Tensor,
    first_swing_mask: torch.Tensor,
    first_foot: torch.Tensor | None = None,
    *,
    generator: torch.Generator | None = None,
    sample_first_foot: bool = False,
    check_ds_exit: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched zero-sync forward step handling normal ticks and DS-exit dual-row evaluation.

    Matches ``HybridFootstepPlanner._teacher_startup``:
      * Row 0 (Left-stance when ``first_swing_mask=True``, normal inputs otherwise):
        uses ``step_delta = 0`` and ``prev_plan_shifted = 0`` where ``first_swing_mask=True``;
        yields ``raw_0, h_0`` and ``first_swing_logit = raw_0[..., -1]``.
      * Row 1 (Right-stance hypothesis for ``first_swing_mask=True``):
        shifts ``local_grid`` and ``local_ref_path`` by ``step_delta`` (``left_to_right``) with
        ``prev_plan_shifted = 0``; selected via ``torch.where`` when
        ``first_swing_mask & (first_foot == 1)`` (Left swings first -> Right foot is stance).

    Returns ``(raw_chosen, h_chosen, first_swing_logit, chosen_first_foot)`` with shapes
    ``(B, 166)``, ``(B, 128)``, ``(B,)``, ``(B,)`` (int64 in ``{0, 1}``).
    """
    dev = local_grid.device
    dtype = local_grid.dtype
    fs_mask = first_swing_mask.to(device=dev, dtype=torch.bool)
    fs_col = fs_mask.unsqueeze(-1)

    zeros_delta = torch.zeros_like(step_delta)
    zeros_prev = torch.zeros_like(prev_plan_shifted)
    delta_0 = torch.where(fs_col, zeros_delta, step_delta)
    prev_0 = torch.where(fs_col, zeros_prev, prev_plan_shifted)

    if check_ds_exit:
        shift_grid_fn, shift_ref_path_fn = _get_ego_shift_fns()
        # Keep non-DS rows at zero delta so shift ops remain strictly finite everywhere.
        delta_1 = torch.where(fs_col, step_delta, zeros_delta)
        grid_1 = shift_grid_fn(local_grid, delta_1)
        ref_1 = shift_ref_path_fn(local_ref_path, delta_1)

        raw_2b, h_2b = model(
            torch.cat((local_grid, grid_1), dim=0),
            torch.cat((obs_state, obs_state), dim=0),
            torch.cat((local_ref_path, ref_1), dim=0),
            torch.cat((delta_0, delta_1), dim=0),
            torch.cat((prev_0, zeros_prev), dim=0),
            torch.cat((h_prev, h_prev), dim=0),
        )
        raw_0, raw_1 = raw_2b.chunk(2, dim=0)
        h_0, h_1 = h_2b.chunk(2, dim=0)
    else:
        raw_0, h_0 = model(local_grid, obs_state, local_ref_path, delta_0, prev_0, h_prev)
        raw_1, h_1 = raw_0, h_0

    first_swing_logit = raw_0[..., -1]

    if first_foot is not None:
        chosen_first_foot = first_foot.to(device=dev, dtype=torch.int64)
    elif sample_first_foot:
        p_left = torch.sigmoid(first_swing_logit)
        u = _rand_tensor(p_left.shape, device=dev, dtype=dtype, generator=generator)
        chosen_first_foot = (u < p_left).to(dtype=torch.int64)
    else:
        chosen_first_foot = (first_swing_logit >= 0.0).to(dtype=torch.int64)

    if check_ds_exit:
        use_row1 = (fs_mask & (chosen_first_foot == 1)).unsqueeze(-1)
        raw_chosen = torch.where(use_row1, raw_1, raw_0)
        h_chosen = torch.where(use_row1, h_1, h_0)
    else:
        raw_chosen = raw_0
        h_chosen = h_0

    return raw_chosen, h_chosen, first_swing_logit, chosen_first_foot


def evaluate_ego_action_torch(
    raw_chosen: torch.Tensor,
    first_swing_logit: torch.Tensor,
    mode: torch.Tensor,
    latent: torch.Tensor,
    stops: torch.Tensor,
    first_foot: torch.Tensor,
    first_swing_mask: torch.Tensor,
    u1_locked_mask: torch.Tensor,
    *,
    geometric_stops: bool = False,
    ref_raw_chosen: torch.Tensor | None = None,
    ref_first_swing_logit: torch.Tensor | None = None,
    include_tanh_jacobian: bool = True,
    tanh_eps: float = 1.0e-6,
    log_std_min: float = SAMPLER_DEFAULT_LOG_STD_MIN,
    log_std_max: float = SAMPLER_DEFAULT_LOG_STD_MAX,
) -> dict[str, torch.Tensor]:
    """Evaluate exact masked ``log_prob``, entropies, and optional analytical ``kl_bc``.

    Supports arbitrary leading batch/time dimensions ``(*lead, ...)``.
    """
    dev = raw_chosen.device
    dtype = raw_chosen.dtype
    lead_ndim = raw_chosen.ndim - 1

    pi_logits, mu, log_std, stop_logits_4d, _ = split_raw_sampler_output_torch(
        raw_chosen,
        num_modes=SAMPLER_NUM_MODES,
        horizon_steps=EGO_HORIZON,
        log_std_min=log_std_min,
        log_std_max=log_std_max,
    )
    stop_logits = stop_logits_4d.squeeze(-1)  # (*lead, M, K)
    fs_logit = _squeeze_last_if_singleton(
        first_swing_logit.to(device=dev, dtype=dtype), lead_ndim
    )

    mode_idx = mode.to(device=dev, dtype=torch.int64)
    z = latent.to(device=dev, dtype=dtype)
    stops_t = stops.to(device=dev, dtype=dtype)
    stops_bin = (stops_t > 0.5).to(dtype=dtype)
    fs_bool = first_swing_mask.to(device=dev, dtype=torch.bool)
    ff_bin = (first_foot.to(device=dev, dtype=dtype) > 0.5).to(dtype=dtype)

    # Geometry controls execution. A sampled stop cannot mask subsequent actions
    # that contributed to the best-pair reward, or cancel the first DS-exit step.
    mask_stops = torch.zeros_like(stops_bin) if geometric_stops else stops_bin
    cont_mask, stop_mask = compute_action_masks_torch(mask_stops, u1_locked_mask, fs_bool)
    cont_active = cont_mask > 0.5
    stop_active = stop_mask > 0.5

    # 1. Mode categorical log-prob and entropy (always active).
    log_pi = F.log_softmax(pi_logits, dim=-1)
    pi_probs = log_pi.exp()
    log_prob_pi = _gather_mode(log_pi, mode_idx, mode_dim=-1)
    ent_pi = (-(pi_probs * log_pi).sum(dim=-1)).clamp_min(0.0)

    # 2. Pre-tanh diagonal Gaussian log-prob and continuous entropy for chosen mode.
    mu_m = _gather_mode(mu, mode_idx, mode_dim=-3)  # (*lead, K, 4)
    ls_m = _gather_mode(log_std, mode_idx, mode_dim=-3)  # (*lead, K, 4)
    inv_std = torch.exp(-ls_m)
    norm_diff = (z - mu_m) * inv_std
    lp_gauss = -0.5 * (norm_diff * norm_diff + _LOG_2PI) - ls_m
    ent_gauss = 0.5 * (1.0 + _LOG_2PI) + ls_m

    if include_tanh_jacobian:
        # Exact log(sech^2(z) + tanh_eps) = log(1 - tanh(z)^2 + tanh_eps), overflow-safe
        # and zero-sync (uses pure Python float log_eps + softplus, no H2D tensor copy).
        log_sech2 = 2.0 * (_LOG_2 - z - F.softplus(-2.0 * z))
        log_eps = math.log(float(tanh_eps))
        log_det = log_eps + F.softplus(log_sech2 - log_eps)
        lp_cont_elem = lp_gauss - log_det
        ent_cont_elem = ent_gauss + log_det
    else:
        lp_cont_elem = lp_gauss
        ent_cont_elem = ent_gauss

    lp_cont_k = lp_cont_elem.sum(dim=-1)  # (*lead, K)
    log_prob_cont = torch.where(cont_active, lp_cont_k, torch.zeros_like(lp_cont_k)).sum(dim=-1)

    ent_cont_k = ent_cont_elem.sum(dim=-1)  # (*lead, K)
    entropy_continuous = torch.where(cont_active, ent_cont_k, torch.zeros_like(ent_cont_k)).sum(
        dim=-1
    )

    # 3. Monotone stop_flag_k Bernoulli log-prob and entropy for chosen mode.
    sl_m = _gather_mode(stop_logits, mode_idx, mode_dim=-2)  # (*lead, K)
    lp_stop_k = -F.binary_cross_entropy_with_logits(sl_m, stops_bin, reduction="none")
    log_prob_stop = torch.where(stop_active, lp_stop_k, torch.zeros_like(lp_stop_k)).sum(dim=-1)

    ent_stop_k = _bernoulli_entropy_from_logits(sl_m)
    ent_stop = torch.where(stop_active, ent_stop_k, torch.zeros_like(ent_stop_k)).sum(dim=-1)

    # 4. First-swing Bernoulli log-prob and entropy (strictly masked to DS-stop exit).
    lp_fs_raw = -F.binary_cross_entropy_with_logits(fs_logit, ff_bin, reduction="none")
    log_prob_fs = torch.where(fs_bool, lp_fs_raw, torch.zeros_like(lp_fs_raw))

    ent_fs_raw = _bernoulli_entropy_from_logits(fs_logit)
    ent_fs = torch.where(fs_bool, ent_fs_raw, torch.zeros_like(ent_fs_raw))

    log_prob = log_prob_pi + log_prob_cont + log_prob_stop + log_prob_fs
    entropy_discrete = ent_pi + ent_stop + ent_fs
    entropy = entropy_discrete + entropy_continuous

    # 5. Exact analytical KL-to-BC D_KL(actor || ref) under identical step & DS masks.
    if ref_raw_chosen is not None:
        ref_raw = ref_raw_chosen.detach().to(device=dev, dtype=dtype)
        ref_pi_logits, ref_mu, ref_log_std, ref_stop_4d, ref_fs_fallback = (
            split_raw_sampler_output_torch(
                ref_raw,
                num_modes=SAMPLER_NUM_MODES,
                horizon_steps=EGO_HORIZON,
                log_std_min=log_std_min,
                log_std_max=log_std_max,
            )
        )
        ref_stop_logits = ref_stop_4d.squeeze(-1)
        ref_fs = (
            ref_fs_fallback.squeeze(-1)
            if ref_first_swing_logit is None
            else _squeeze_last_if_singleton(
                ref_first_swing_logit.detach().to(device=dev, dtype=dtype), lead_ndim
            )
        )

        log_pi_ref = F.log_softmax(ref_pi_logits, dim=-1)
        kl_pi = (pi_probs * (log_pi - log_pi_ref)).sum(dim=-1).clamp_min(0.0)

        d_ls = log_std - ref_log_std
        var_ratio = torch.exp(2.0 * d_ls)
        mean_diff_sq = ((mu - ref_mu) * torch.exp(-ref_log_std)) ** 2
        kl_cont_mk = (
            0.5 * (var_ratio + mean_diff_sq - 1.0 - 2.0 * d_ls)
        ).clamp_min(0.0).sum(dim=-1)  # (*lead, M, K)
        kl_cont_masked = torch.where(
            cont_active.unsqueeze(-2), kl_cont_mk, torch.zeros_like(kl_cont_mk)
        )
        kl_cont = (pi_probs * kl_cont_masked.sum(dim=-1)).sum(dim=-1).clamp_min(0.0)

        kl_stop_mk = _bernoulli_kl_from_logits(stop_logits, ref_stop_logits)  # (*lead, M, K)
        kl_stop_masked = torch.where(
            stop_active.unsqueeze(-2), kl_stop_mk, torch.zeros_like(kl_stop_mk)
        )
        kl_stop = (pi_probs * kl_stop_masked.sum(dim=-1)).sum(dim=-1).clamp_min(0.0)

        kl_fs_raw = _bernoulli_kl_from_logits(fs_logit, ref_fs)
        kl_fs = torch.where(fs_bool, kl_fs_raw, torch.zeros_like(kl_fs_raw))

        kl_bc = kl_pi + kl_cont + kl_stop + kl_fs
    else:
        zeros = torch.zeros_like(log_prob)
        kl_pi = zeros
        kl_cont = zeros
        kl_stop = zeros
        kl_fs = zeros
        kl_bc = zeros

    return {
        "log_prob": log_prob,
        "log_prob_pi": log_prob_pi,
        "log_prob_cont": log_prob_cont,
        "log_prob_stop": log_prob_stop,
        "log_prob_first_swing": log_prob_fs,
        "entropy": entropy,
        "entropy_discrete": entropy_discrete,
        "entropy_continuous": entropy_continuous,
        "ent_pi": ent_pi,
        "ent_stop": ent_stop,
        "ent_first_swing": ent_fs,
        "cont_mask": cont_mask,
        "stop_mask": stop_mask,
        "kl_bc": kl_bc,
        "kl_pi": kl_pi,
        "kl_cont": kl_cont,
        "kl_stop": kl_stop,
        "kl_first_swing": kl_fs,
    }


def sample_ego_action_torch(
    raw_chosen: torch.Tensor,
    first_swing_logit: torch.Tensor,
    first_swing_mask: torch.Tensor,
    u1_locked_mask: torch.Tensor,
    *,
    first_foot: torch.Tensor | None = None,
    geometric_stops: bool = False,
    active_stop_1: torch.Tensor | None = None,
    deterministic: bool = False,
    generator: torch.Generator | None = None,
    include_tanh_jacobian: bool = True,
    tanh_eps: float = 1.0e-6,
    log_std_min: float = SAMPLER_DEFAULT_LOG_STD_MIN,
    log_std_max: float = SAMPLER_DEFAULT_LOG_STD_MAX,
) -> dict[str, torch.Tensor]:
    """Zero-sync GPU hybrid action sampling with bit-for-bit PPO log-prob evaluation."""
    dev = raw_chosen.device
    dtype = raw_chosen.dtype
    lead = raw_chosen.shape[:-1]
    lead_ndim = len(lead)

    pi_logits, mu, log_std, stop_logits_4d, _ = split_raw_sampler_output_torch(
        raw_chosen,
        num_modes=SAMPLER_NUM_MODES,
        horizon_steps=EGO_HORIZON,
        log_std_min=log_std_min,
        log_std_max=log_std_max,
    )
    stop_logits = stop_logits_4d.squeeze(-1)  # (*lead, M, K)
    fs_logit = _squeeze_last_if_singleton(
        first_swing_logit.to(device=dev, dtype=dtype), lead_ndim
    )

    # 1. Sample mode ~ Categorical(logits=pi) via branchless zero-sync inverse-CDF.
    if deterministic:
        mode_idx = torch.argmax(pi_logits, dim=-1).to(dtype=torch.int64)
    else:
        probs = torch.softmax(pi_logits, dim=-1)
        cdf = probs.cumsum(dim=-1)
        u_mode = _rand_tensor((*lead, 1), device=dev, dtype=dtype, generator=generator)
        mode_idx = (u_mode >= cdf).sum(dim=-1).clamp(max=SAMPLER_NUM_MODES - 1).to(
            dtype=torch.int64
        )

    # 2. Sample pre-tanh latent z ~ Normal(mu[mode], exp(log_std[mode])).
    mu_m = _gather_mode(mu, mode_idx, mode_dim=-3)  # (*lead, K, 4)
    ls_m = _gather_mode(log_std, mode_idx, mode_dim=-3)  # (*lead, K, 4)
    if deterministic:
        latent = mu_m.detach().clone()
    else:
        eps = _randn_tensor(mu_m.shape, device=dev, dtype=dtype, generator=generator)
        latent = (mu_m + torch.exp(ls_m) * eps).detach()

    # 3. Sample stop proposals ~ Bernoulli(logits=stop_logits[mode, :, 0]).
    sl_m = _gather_mode(stop_logits, mode_idx, mode_dim=-2)  # (*lead, K)
    if deterministic:
        stop_raw = (sl_m >= 0.0).to(dtype=dtype)
    else:
        u_stop = _rand_tensor(sl_m.shape, device=dev, dtype=dtype, generator=generator)
        stop_raw = (u_stop < torch.sigmoid(sl_m)).to(dtype=dtype)

    u1_locked = u1_locked_mask.to(device=dev, dtype=torch.bool)
    if active_stop_1 is not None:
        s1_locked = (active_stop_1.to(device=dev, dtype=dtype).expand(lead) >= 0.5).to(dtype=dtype)
    else:
        s1_locked = torch.zeros(lead, device=dev, dtype=dtype)
    s0 = torch.where(u1_locked, s1_locked, stop_raw[..., 0]).unsqueeze(-1)
    stop_pre = torch.cat((s0, stop_raw[..., 1:]), dim=-1) if EGO_HORIZON > 1 else s0
    stops = (stop_pre if geometric_stops else torch.cummax(stop_pre, dim=-1).values).detach()

    # 4. First foot (reuse value sampled during forward_ego_step_torch if provided).
    if first_foot is not None:
        chosen_first_foot = first_foot.to(device=dev, dtype=torch.int64)
    elif deterministic:
        chosen_first_foot = (fs_logit >= 0.0).to(dtype=torch.int64)
    else:
        u_fs = _rand_tensor(fs_logit.shape, device=dev, dtype=dtype, generator=generator)
        chosen_first_foot = (u_fs < torch.sigmoid(fs_logit)).to(dtype=torch.int64)

    eval_out = evaluate_ego_action_torch(
        raw_chosen,
        fs_logit,
        mode_idx,
        latent,
        stops,
        chosen_first_foot,
        first_swing_mask,
        u1_locked,
        geometric_stops=geometric_stops,
        include_tanh_jacobian=include_tanh_jacobian,
        tanh_eps=tanh_eps,
        log_std_min=log_std_min,
        log_std_max=log_std_max,
    )
    return {
        "mode": mode_idx.detach(),
        "latent": latent,
        "stops": stops,
        "first_foot": chosen_first_foot.detach(),
        **eval_out,
    }


# ---------------------------------------------------------------------------
# Masked Recurrent GAE & Batched (T, B) Recurrent PPO Update
# ---------------------------------------------------------------------------


def compute_masked_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    valid_mask: torch.Tensor,
    done_mask: torch.Tensor,
    bootstrap_value: torch.Tensor | None = None,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute masked ``(advantages, returns)`` over ``(T, B)`` respecting variable-length padding.

    Invalid/padded steps (``~valid_mask``) receive exact ``0.0`` advantage and return while
    passing ``next_val`` and ``last_gae`` through unchanged so ``bootstrap_value[b]`` properly
    bootstraps the last valid step of each environment ``b`` (whenever ``~done_mask`` at that step).
    """
    if rewards.ndim != 2 or values.shape != rewards.shape:
        raise ValueError(
            f"Expected 2-D (T, B) rewards and matching values, got {tuple(rewards.shape)} vs {tuple(values.shape)}."
        )
    t_len, bsz = rewards.shape
    dev = rewards.device
    dtype = rewards.dtype

    valid = valid_mask.to(device=dev, dtype=torch.bool)
    done = done_mask.to(device=dev, dtype=torch.bool)
    not_done_seq = (~done).to(dtype=dtype)

    next_val = (
        torch.zeros((bsz,), device=dev, dtype=dtype)
        if bootstrap_value is None
        else bootstrap_value.to(device=dev, dtype=dtype).reshape(bsz)
    )
    last_gae = torch.zeros((bsz,), device=dev, dtype=dtype)
    advantages = torch.zeros_like(rewards)
    returns = torch.zeros_like(rewards)

    g = float(gamma)
    lam = float(gae_lambda)
    zeros_b = torch.zeros((bsz,), device=dev, dtype=dtype)

    for t in range(t_len - 1, -1, -1):
        v_t = valid[t]
        nd_t = not_done_seq[t]
        delta = rewards[t] + g * nd_t * next_val - values[t]
        gae_t = delta + g * lam * nd_t * last_gae
        ret_t = gae_t + values[t]

        advantages[t] = torch.where(v_t, gae_t, zeros_b)
        returns[t] = torch.where(v_t, ret_t, zeros_b)

        last_gae = torch.where(v_t, gae_t, last_gae)
        next_val = torch.where(v_t, values[t], next_val)

    return advantages, returns


def _encode_ego_features(
    actor: EgoFootstepSamplerNet,
    local_grid: torch.Tensor,
    obs_state: torch.Tensor,
    local_ref_path: torch.Tensor,
    step_delta: torch.Tensor,
    prev_plan_shifted: torch.Tensor,
) -> torch.Tensor:
    """Fused CNN + PathHeatmapSplat + PathEncoder + StateEncoder matching ``actor.encode_features``."""
    lead = local_grid.shape[:-3]
    n = math.prod(lead)
    feats = actor.encode_features(
        local_grid.reshape(n, *local_grid.shape[-3:]),
        obs_state.reshape(n, obs_state.shape[-1]),
        local_ref_path.reshape(n, EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM),
        step_delta.reshape(n, step_delta.shape[-1]),
        prev_plan_shifted.reshape(n, prev_plan_shifted.shape[-1]),
    )
    return feats.reshape(*lead, -1)


def _rollout_recurrent_sequence(
    actor: EgoFootstepSamplerNet,
    local_grid: torch.Tensor,
    obs_state: torch.Tensor,
    local_ref_path: torch.Tensor,
    step_delta: torch.Tensor,
    prev_plan_shifted: torch.Tensor,
    first_swing_mask: torch.Tensor,
    first_foot: torch.Tensor,
    valid_mask: torch.Tensor,
    done_mask: torch.Tensor,
    *,
    step_has_ds: list[bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Propagate ``actor`` across ``t = 0..T-1`` for a minibatch ``(T, B_mb)``."""
    t_len, mb_b = valid_mask.shape
    dev = local_grid.device
    dtype = local_grid.dtype
    h = torch.zeros((mb_b, EGO_HIDDEN_DIM), device=dev, dtype=dtype)
    zeros_h = torch.zeros_like(h)

    if type(actor) is EgoFootstepSamplerNet:
        fs_col = first_swing_mask.unsqueeze(-1)
        zeros_delta = torch.zeros_like(step_delta)
        zeros_prev = torch.zeros_like(prev_plan_shifted)
        delta_0 = torch.where(fs_col, zeros_delta, step_delta)
        prev_0 = torch.where(fs_col, zeros_prev, prev_plan_shifted)

        # Fused (T * B_mb) CNN + PathEncoder + state MLP pass for Row 0.
        feat_0 = _encode_ego_features(actor, local_grid, obs_state, local_ref_path, delta_0, prev_0)

        ds_steps = (
            list(range(t_len))
            if step_has_ds is None
            else [t for t, has_ds in enumerate(step_has_ds) if has_ds]
        )
        ds_pos: dict[int, int] = {}
        feat_1_ds: torch.Tensor | None = None
        if ds_steps:
            shift_grid_fn, shift_ref_path_fn = _get_ego_shift_fns()
            ds_idx = torch.tensor(ds_steps, device=dev, dtype=torch.int64)
            g_ds = local_grid.index_select(0, ds_idx)
            o_ds = obs_state.index_select(0, ds_idx)
            r_ds = local_ref_path.index_select(0, ds_idx)
            d_raw = step_delta.index_select(0, ds_idx)
            d_ds = torch.where(
                first_swing_mask.index_select(0, ds_idx).unsqueeze(-1),
                d_raw,
                torch.zeros_like(d_raw),
            )
            n_ds = len(ds_steps) * mb_b
            g_shift = shift_grid_fn(
                g_ds.reshape(n_ds, *local_grid.shape[-3:]), d_ds.reshape(n_ds, 3)
            ).reshape(len(ds_steps), mb_b, *local_grid.shape[-3:])
            r_shift = shift_ref_path_fn(
                r_ds.reshape(n_ds, EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM),
                d_ds.reshape(n_ds, 3),
            ).reshape(len(ds_steps), mb_b, EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM)
            feat_1_ds = _encode_ego_features(
                actor,
                g_shift,
                o_ds,
                r_shift,
                d_ds,
                torch.zeros((len(ds_steps), mb_b, 28), device=dev, dtype=dtype),
            )
            ds_pos = {t: pos for pos, t in enumerate(ds_steps)}

        h_steps: list[torch.Tensor] = []
        h0_ds_steps: list[torch.Tensor] = []
        for t in range(t_len):
            h_0 = actor.gru(feat_0[t], h)
            if t in ds_pos:
                assert feat_1_ds is not None
                h_1 = actor.gru(feat_1_ds[ds_pos[t]], h)
                use_row1 = (first_swing_mask[t] & (first_foot[t] == 1)).unsqueeze(-1)
                h_next_t = torch.where(use_row1, h_1, h_0)
                h0_ds_steps.append(h_0)
            else:
                h_next_t = h_0
            v_t = valid_mask[t]
            d_t = done_mask[t]
            h_step = torch.where(v_t.unsqueeze(-1), h_next_t, h)
            h_steps.append(h_step)
            h = torch.where((v_t & d_t).unsqueeze(-1), zeros_h, h_step)

        h_stack = torch.stack(h_steps, dim=0)
        raw_seq = actor.head_out(F.silu(actor.head_fc(h_stack)))
        if ds_steps:
            h0_ds_stack = torch.stack(h0_ds_steps, dim=0)
            fs_ds_logits = actor.head_out(F.silu(actor.head_fc(h0_ds_stack)))[..., -1]
            fs_seq = torch.stack(
                [
                    fs_ds_logits[ds_pos[t]] if t in ds_pos else raw_seq[t, :, -1]
                    for t in range(t_len)
                ],
                dim=0,
            )
        else:
            fs_seq = raw_seq[..., -1]
        return raw_seq, h_stack, fs_seq

    raw_steps: list[torch.Tensor] = []
    h_steps = []
    fs_steps: list[torch.Tensor] = []

    for t in range(t_len):
        raw_t, h_next_t, fs_logit_t, _ = forward_ego_step_torch(
            actor,
            local_grid[t],
            obs_state[t],
            local_ref_path[t],
            step_delta[t],
            prev_plan_shifted[t],
            h,
            first_swing_mask[t],
            first_foot=first_foot[t],
            sample_first_foot=False,
            check_ds_exit=True if step_has_ds is None else step_has_ds[t],
        )
        v_t = valid_mask[t]
        d_t = done_mask[t]
        h_step = torch.where(v_t.unsqueeze(-1), h_next_t, h)
        raw_steps.append(raw_t)
        h_steps.append(h_step)
        fs_steps.append(fs_logit_t)
        h = torch.where((v_t & d_t).unsqueeze(-1), zeros_h, h_step)

    return (
        torch.stack(raw_steps, dim=0),
        torch.stack(h_steps, dim=0),
        torch.stack(fs_steps, dim=0),
    )


def _terminal_kl_multiplier(ref_path, step_delta, first_swing_mask, first_foot, cfg):
    """Smoothly strengthen the continuous BC anchor in the actor's chosen stance frame."""
    end = ref_path[..., -1, :]
    use_right = first_swing_mask & (first_foot == 1)
    # The rotation in shift_ref_path_torch preserves the translated endpoint norm.
    xy = end[..., :2]
    distance = torch.where(use_right[..., None], xy - step_delta[..., :2], xy).norm(dim=-1)
    radius = cfg.terminal_kl_radius_m
    inner = 0.30 if radius > 0.30 else 0.5 * radius
    t = ((radius - distance) / (radius - inner)).clamp(0.0, 1.0)
    return 1.0 + (cfg.terminal_kl_boost - 1.0) * t.square() * (3 - 2 * t) * (end[..., 4] > 0.5)


def ppo_update_batched(
    model: EgoFootstepSamplerNet,
    critic: EgoAsymmetricCritic,
    optimizer: torch.optim.Optimizer,
    batch: EgoRolloutBatch,
    *,
    ref_actor: EgoFootstepSamplerNet | None = None,
    cfg: EgoPPOConfig | None = None,
    w_kl_bc: float | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """Vectorized ``(T, B)`` recurrent PPO update with asymmetric critic and analytical ``KL-to-BC``."""
    use_cfg = EgoPPOConfig() if cfg is None else cfg
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    local_grid = batch.local_grid.to(device=device, dtype=dtype)
    obs_state = batch.obs_state.to(device=device, dtype=dtype)
    local_ref_path = batch.local_ref_path.to(device=device, dtype=dtype)
    step_delta = batch.step_delta.to(device=device, dtype=dtype)
    prev_plan_shifted = batch.prev_plan_shifted.to(device=device, dtype=dtype)
    priv_state = batch.priv_state.to(device=device, dtype=dtype)
    mode = batch.mode.to(device=device, dtype=torch.int64)
    latent = batch.latent.to(device=device, dtype=dtype)
    stops = batch.stops.to(device=device, dtype=dtype)
    first_foot = batch.first_foot.to(device=device, dtype=torch.int64)
    valid_mask = batch.valid_mask.to(device=device, dtype=torch.bool)
    done_mask = batch.done_mask.to(device=device, dtype=torch.bool)
    u1_locked_mask = batch.u1_locked_mask.to(device=device, dtype=torch.bool)
    first_swing_mask = batch.first_swing_mask.to(device=device, dtype=torch.bool)
    old_log_prob = batch.old_log_prob.to(device=device, dtype=dtype)
    old_value = batch.old_value.to(device=device, dtype=dtype)
    rewards = batch.rewards.to(device=device, dtype=dtype)
    bootstrap_value = (
        None
        if batch.bootstrap_value is None
        else batch.bootstrap_value.to(device=device, dtype=dtype)
    )

    ws = world_size()
    t_len, bsz = valid_mask.shape
    local_valid_decisions = int(valid_mask.sum().item())
    if ws > 1:
        shape_ok = 1 if (t_len > 0 and bsz > 0) else 0
        shape_t = torch.tensor([shape_ok], device=device, dtype=torch.int64)
        reduce_tensor(shape_t, op=dist.ReduceOp.MIN)
        if int(shape_t.item()) == 0:
            raise RuntimeError("Rollout batch contains no valid Teacher decisions")
        valid_t = torch.tensor([local_valid_decisions], device=device, dtype=torch.int64)
        reduce_tensor(valid_t, op=dist.ReduceOp.SUM)
        valid_decisions = int(valid_t.item())
        if valid_decisions == 0:
            raise RuntimeError("Rollout batch contains no valid Teacher decisions")
    else:
        valid_decisions = local_valid_decisions
        if t_len == 0 or bsz == 0 or valid_decisions == 0:
            raise RuntimeError("Rollout batch contains no valid Teacher decisions")

    with torch.no_grad():
        kl_mult = _terminal_kl_multiplier(
            local_ref_path, step_delta, first_swing_mask, first_foot, use_cfg
        )
        advantages, returns = compute_masked_gae(
            rewards,
            old_value,
            valid_mask,
            done_mask,
            bootstrap_value,
            gamma=use_cfg.gamma,
            gae_lambda=use_cfg.gae_lambda,
        )
        if ws > 1:
            adv_f64 = torch.where(
                valid_mask,
                advantages.to(dtype=torch.float64),
                torch.zeros((), device=device, dtype=torch.float64),
            )
            adv_stats = torch.stack(
                (
                    adv_f64.sum(),
                    (adv_f64 * adv_f64).sum(),
                    valid_mask.to(dtype=torch.float64).sum(),
                )
            )
            reduce_tensor(adv_stats, op=dist.ReduceOp.SUM)
            global_n = adv_stats[2].clamp_min(1.0)
            adv_mean_f64 = adv_stats[0] / global_n
            adv_var_f64 = (adv_stats[1] / global_n - adv_mean_f64 * adv_mean_f64).clamp_min(0.0)
            adv_mean = adv_mean_f64.to(dtype=dtype)
            adv_std = torch.sqrt(adv_var_f64).to(dtype=dtype).clamp_min(1.0e-6)
        else:
            valid_f = valid_mask.to(dtype=dtype)
            n_valid = valid_f.sum().clamp_min(1.0)
            adv_mean = (advantages * valid_f).sum() / n_valid
            adv_var = (((advantages - adv_mean) ** 2) * valid_f).sum() / n_valid
            adv_std = torch.sqrt(adv_var).clamp_min(1.0e-6)
        norm_adv = torch.where(
            valid_mask, (advantages - adv_mean) / adv_std, torch.zeros_like(advantages)
        )

    cur_w_kl_bc = float(use_cfg.w_kl_bc if w_kl_bc is None else w_kl_bc)
    mb_count = max(1, min(use_cfg.num_minibatches, bsz))
    if ws > 1:
        mb_count_t = torch.tensor([mb_count], device=device, dtype=torch.int64)
        reduce_tensor(mb_count_t, op=dist.ReduceOp.MIN)
        mb_count = int(mb_count_t.item())
    params_to_clip = [*model.parameters(), *critic.parameters()]

    acc: dict[str, float] = {
        "loss": 0.0,
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "entropy_discrete": 0.0,
        "entropy_continuous": 0.0,
        "kl_bc": 0.0,
        "kl_bc_weighted": 0.0,
        "approx_kl": 0.0,
        "clip_frac": 0.0,
        "mean_ratio": 0.0,
    }
    n_steps = 0
    epochs_ran = 0
    early_stopped = False

    for _ in range(use_cfg.epochs):
        if generator is not None and generator.device != device:
            perm = torch.randperm(bsz, device=generator.device, generator=generator).to(
                device=device
            )
        else:
            perm = torch.randperm(bsz, device=device, generator=generator)

        ep_kl_sum = 0.0
        ep_mb_cnt = 0

        for mb_idx in torch.tensor_split(perm, mb_count):
            mb_valid = valid_mask[:, mb_idx]
            mb_valid_count = int(mb_valid.sum().item())
            if ws > 1:
                mb_vc_t = torch.tensor([mb_valid_count], device=device, dtype=torch.int64)
                reduce_tensor(mb_vc_t, op=dist.ReduceOp.SUM)
                global_mb_valid_count = int(mb_vc_t.item())
                if global_mb_valid_count == 0:
                    continue
                loss_denom = float(global_mb_valid_count) / float(ws)
            else:
                if mb_valid_count == 0:
                    continue
                global_mb_valid_count = mb_valid_count
                loss_denom = float(mb_valid_count)

            mb_grid = local_grid[:, mb_idx]
            mb_obs = obs_state[:, mb_idx]
            mb_ref_path = local_ref_path[:, mb_idx]
            mb_delta = step_delta[:, mb_idx]
            mb_prev = prev_plan_shifted[:, mb_idx]
            mb_priv = priv_state[:, mb_idx]
            mb_fs_mask = first_swing_mask[:, mb_idx]
            mb_ff = first_foot[:, mb_idx]
            mb_done = done_mask[:, mb_idx]
            step_has_ds = (mb_fs_mask & mb_valid).any(dim=1).tolist()

            raw_seq, h_seq, fs_seq = _rollout_recurrent_sequence(
                model,
                mb_grid,
                mb_obs,
                mb_ref_path,
                mb_delta,
                mb_prev,
                mb_fs_mask,
                mb_ff,
                mb_valid,
                mb_done,
                step_has_ds=step_has_ds,
            )

            ref_raw_seq: torch.Tensor | None = None
            ref_fs_seq: torch.Tensor | None = None
            if ref_actor is not None:
                with torch.no_grad():
                    ref_raw_seq, _, ref_fs_seq = _rollout_recurrent_sequence(
                        ref_actor,
                        mb_grid,
                        mb_obs,
                        mb_ref_path,
                        mb_delta,
                        mb_prev,
                        mb_fs_mask,
                        mb_ff,
                        mb_valid,
                        mb_done,
                        step_has_ds=step_has_ds,
                    )

            eval_out = evaluate_ego_action_torch(
                raw_seq,
                fs_seq,
                mode[:, mb_idx],
                latent[:, mb_idx],
                stops[:, mb_idx],
                mb_ff,
                mb_fs_mask,
                u1_locked_mask[:, mb_idx],
                geometric_stops=batch.executed_stops is not None,
                ref_raw_chosen=ref_raw_seq,
                ref_first_swing_logit=ref_fs_seq,
                include_tanh_jacobian=use_cfg.include_tanh_jacobian,
                tanh_eps=use_cfg.tanh_eps,
                log_std_min=use_cfg.log_std_min,
                log_std_max=use_cfg.log_std_max,
            )

            zeros_mb = torch.zeros_like(eval_out["log_prob"])

            log_ratio = (eval_out["log_prob"] - old_log_prob[:, mb_idx]).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            adv_mb = norm_adv[:, mb_idx]
            surr1 = ratio * adv_mb
            surr2 = ratio.clamp(1.0 - use_cfg.clip_eps, 1.0 + use_cfg.clip_eps) * adv_mb
            pg_elem = -torch.minimum(surr1, surr2)
            pg_sum = torch.where(mb_valid, pg_elem, zeros_mb).sum()

            h_for_critic = h_seq.detach() if use_cfg.detach_critic_hidden else h_seq
            pred_value = critic(h_for_critic, mb_priv)
            val_elem = F.smooth_l1_loss(
                pred_value, returns[:, mb_idx], beta=use_cfg.huber_beta, reduction="none"
            )
            val_sum = torch.where(mb_valid, val_elem, zeros_mb).sum()

            ent_disc_sum = torch.where(mb_valid, eval_out["entropy_discrete"], zeros_mb).sum()
            ent_cont_sum = torch.where(mb_valid, eval_out["entropy_continuous"], zeros_mb).sum()
            kl_bc_sum = torch.where(mb_valid, eval_out["kl_bc"], zeros_mb).sum()
            # Keep the adaptive controller on raw global KL, including all discrete heads.
            weighted = eval_out["kl_bc"] + (kl_mult[:, mb_idx] - 1.0) * eval_out["kl_cont"]
            weighted_sum = torch.where(mb_valid, weighted, zeros_mb).sum()

            policy_loss = pg_sum / loss_denom
            value_loss = val_sum / loss_denom
            ent_disc = ent_disc_sum / loss_denom
            ent_cont = ent_cont_sum / loss_denom
            entropy = ent_disc + ent_cont
            kl_bc_mean = kl_bc_sum / loss_denom

            loss = (
                policy_loss
                + use_cfg.value_loss_coef * value_loss
                - use_cfg.ent_coef_discrete * ent_disc
                - use_cfg.ent_coef_continuous * ent_cont
            )
            if ref_actor is not None and cur_w_kl_bc > 0.0:
                loss = loss + cur_w_kl_bc * (weighted_sum / loss_denom)

            if ws > 1:
                loss_bad = (~torch.isfinite(loss.detach())).to(device=device, dtype=torch.int64)
                reduce_tensor(loss_bad, op=dist.ReduceOp.MAX)
                if int(loss_bad.item()) != 0:
                    raise RuntimeError("Non-finite recurrent PPO loss")
            elif not torch.isfinite(loss):
                raise RuntimeError("Non-finite recurrent PPO loss")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if ws > 1:
                grad_bad = nonfinite_flag(
                    [p.grad for p in params_to_clip if p.grad is not None], device
                ).to(dtype=torch.int64)
                reduce_tensor(grad_bad, op=dist.ReduceOp.MAX)
                if int(grad_bad.item()) != 0:
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError("Non-finite recurrent PPO gradients")
                allreduce_grads(model)
                allreduce_grads(critic)

            nn.utils.clip_grad_norm_(
                params_to_clip, use_cfg.grad_clip, error_if_nonfinite=True
            )
            optimizer.step()

            with torch.no_grad():
                approx_kl_elem = (ratio.detach() - 1.0) - log_ratio.detach()
                approx_kl_sum = torch.where(mb_valid, approx_kl_elem, zeros_mb).sum()
                clipped = ((ratio.detach() - 1.0).abs() > use_cfg.clip_eps).to(dtype=dtype)
                clip_sum = torch.where(mb_valid, clipped, zeros_mb).sum()
                ratio_sum = torch.where(mb_valid, ratio.detach(), zeros_mb).sum()

                if ws > 1:
                    loss_sum_det = (
                        pg_sum.detach()
                        + use_cfg.value_loss_coef * val_sum.detach()
                        - use_cfg.ent_coef_discrete * ent_disc_sum.detach()
                        - use_cfg.ent_coef_continuous * ent_cont_sum.detach()
                    )
                    if ref_actor is not None and cur_w_kl_bc > 0.0:
                        loss_sum_det = loss_sum_det + cur_w_kl_bc * weighted_sum.detach()
                    mb_stats = torch.stack(
                        (
                            loss_sum_det,
                            pg_sum.detach(),
                            val_sum.detach(),
                            ent_disc_sum.detach(),
                            ent_cont_sum.detach(),
                            kl_bc_sum.detach(),
                            approx_kl_sum,
                            clip_sum,
                            ratio_sum,
                            weighted_sum.detach(),
                        )
                    ).to(dtype=torch.float64)
                    reduce_tensor(mb_stats, op=dist.ReduceOp.SUM)
                    mb_means = (mb_stats / float(global_mb_valid_count)).tolist()
                    loss_val = float(mb_means[0])
                    policy_loss_val = float(mb_means[1])
                    value_loss_val = float(mb_means[2])
                    ent_disc_val = float(mb_means[3])
                    ent_cont_val = float(mb_means[4])
                    entropy_val = ent_disc_val + ent_cont_val
                    kl_bc_val = float(mb_means[5])
                    approx_kl_val = float(mb_means[6])
                    clip_frac_val = float(mb_means[7])
                    mean_ratio_val = float(mb_means[8])
                    weighted_val = float(mb_means[9])
                else:
                    inv_denom = 1.0 / loss_denom
                    loss_val = float(loss.detach().item())
                    policy_loss_val = float(policy_loss.detach().item())
                    value_loss_val = float(value_loss.detach().item())
                    ent_disc_val = float(ent_disc.detach().item())
                    ent_cont_val = float(ent_cont.detach().item())
                    entropy_val = float(entropy.detach().item())
                    kl_bc_val = float(kl_bc_mean.detach().item())
                    weighted_val = float((weighted_sum * inv_denom).item())
                    approx_kl_val = float((approx_kl_sum * inv_denom).item())
                    clip_frac_val = float((clip_sum * inv_denom).item())
                    mean_ratio_val = float((ratio_sum * inv_denom).item())

            acc["loss"] += loss_val
            acc["policy_loss"] += policy_loss_val
            acc["value_loss"] += value_loss_val
            acc["entropy"] += entropy_val
            acc["entropy_discrete"] += ent_disc_val
            acc["entropy_continuous"] += ent_cont_val
            acc["kl_bc"] += kl_bc_val
            acc["kl_bc_weighted"] += weighted_val
            acc["approx_kl"] += approx_kl_val
            acc["clip_frac"] += clip_frac_val
            acc["mean_ratio"] += mean_ratio_val
            n_steps += 1
            ep_kl_sum += approx_kl_val
            ep_mb_cnt += 1

            if use_cfg.target_kl is not None:
                stop_mb = approx_kl_val > 1.5 * use_cfg.target_kl
                if ws > 1:
                    stop_t = torch.tensor(
                        [1 if stop_mb else 0], device=device, dtype=torch.int64
                    )
                    reduce_tensor(stop_t, op=dist.ReduceOp.MAX)
                    stop_mb = int(stop_t.item()) != 0
                if stop_mb:
                    early_stopped = True
                    break

        epochs_ran += 1
        if early_stopped:
            break
        if use_cfg.target_kl is not None and ep_mb_cnt > 0:
            stop_ep = (ep_kl_sum / float(ep_mb_cnt)) > use_cfg.target_kl
            if ws > 1:
                stop_ep_t = torch.tensor(
                    [1 if stop_ep else 0], device=device, dtype=torch.int64
                )
                reduce_tensor(stop_ep_t, op=dist.ReduceOp.MAX)
                stop_ep = int(stop_ep_t.item()) != 0
            if stop_ep:
                early_stopped = True
                break

    denom = float(max(1, n_steps))
    metrics: dict[str, float] = {k: v / denom for k, v in acc.items()}

    next_w_kl_bc = cur_w_kl_bc
    if (
        ref_actor is not None
        and use_cfg.kl_bc_target is not None
        and cur_w_kl_bc > 0.0
        and math.isfinite(metrics["kl_bc"])
    ):
        target = float(use_cfg.kl_bc_target)
        fac = float(use_cfg.kl_bc_adapt_factor)
        if metrics["kl_bc"] > 1.5 * target:
            next_w_kl_bc = float(min(use_cfg.w_kl_bc_max, cur_w_kl_bc * fac))
        elif metrics["kl_bc"] < target / 1.5:
            next_w_kl_bc = float(max(use_cfg.w_kl_bc_min, cur_w_kl_bc / fac))
    if ws > 1:
        w_t = torch.tensor([next_w_kl_bc], device=device, dtype=torch.float64)
        dist.broadcast(w_t, src=0)
        next_w_kl_bc = float(w_t.item())

    metrics["w_kl_bc"] = next_w_kl_bc
    metrics["early_stopped"] = 1.0 if early_stopped else 0.0
    metrics["valid_decisions"] = float(valid_decisions)
    metrics["epochs_ran"] = float(epochs_ran)
    return metrics


__all__ = [
    "EGO_PRIV_STATE_DIM",
    "EgoAsymmetricCritic",
    "EgoPPOConfig",
    "EgoRolloutBatch",
    "compute_action_masks_torch",
    "compute_masked_gae",
    "evaluate_ego_action_torch",
    "forward_ego_step_torch",
    "ppo_update_batched",
    "sample_ego_action_torch",
]
