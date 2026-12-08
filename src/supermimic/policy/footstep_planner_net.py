"""Standalone multimodal ``K=4, M_mode=3`` footstep planner/sampler network (Decisions B1–B4, D4, E1).

Pure PyTorch + NumPy implementation with **zero ``mjlab`` and zero ``mujoco`` imports at top level**
so ``FootstepSamplerNetCfg`` can be re-exported by ``supermimic.config`` and this module can be
unit-tested, trained, and exported without initializing MuJoCo or ``mjlab``.

``encode_sampler_mode_to_g_step_torch`` performs a strictly lazy import of
``supermimic.envs.footstep_sampler.encode_g_step_torch`` when called, leaving the locked
``17-D g_step`` contract completely untouched.

Exports both:
  * **ONNX (IR <= 9, opset 17)** with dynamic ``batch`` axis on all 3 inputs
    ``(obs_state, path_waypoints, obs_tubes) -> raw_output (batch, 112)`` and zero external data.
  * **Pure-NumPy ``.npz``** loaded by
    :class:`supermimic.planner.footstep_sampler_np.NumpyFootstepSampler` (zero ``torch`` runtime).
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from supermimic.planner.footstep_sampler_np import (
    SAMPLER_ACTIVE_U1_SLICE,
    SAMPLER_ANG_VEL_SLICE,
    SAMPLER_CONT_HALF,
    SAMPLER_CONT_LOWER,
    SAMPLER_CONT_MID,
    SAMPLER_CONT_PARAM_DIM,
    SAMPLER_CONT_PARAMS_SLICE,
    SAMPLER_CONT_UPPER,
    SAMPLER_CONTACT_XI_DIM,
    SAMPLER_DECODED_STEP_SE2_DIM,
    SAMPLER_DEFAULT_LOG_STD_MAX,
    SAMPLER_DEFAULT_LOG_STD_MIN,
    SAMPLER_DEFAULT_NUM_OBS_SLOTS,
    SAMPLER_DEFAULT_NUM_WAYPOINTS,
    SAMPLER_EMODE_SLICE,
    SAMPLER_FIRST_SWING_LOGIT_SLICE,
    SAMPLER_HORIZON_STEPS,
    SAMPLER_NUM_MODES,
    SAMPLER_OBS_STATE_DIM,
    SAMPLER_OBS_STATE_WITH_XI_DIM,
    SAMPLER_OBS_TUBE_DIM,
    SAMPLER_OBS_TUBE_FEAT_DIM,
    SAMPLER_OBS_TUBE_VALID_IDX,
    SAMPLER_PEL_POSE_SLICE,
    SAMPLER_PI_LOGITS_SLICE,
    SAMPLER_PROJ_GRAV_SLICE,
    SAMPLER_RAW_OUTPUT_DIM,
    SAMPLER_SCHEMA_VERSION,
    SAMPLER_STEP_DT,
    SAMPLER_STOP_LOGITS_SLICE,
    SAMPLER_SUPPORTED_ACTIVATIONS,
    SAMPLER_SW_POSE_SLICE,
    SAMPLER_SW_VEL_SLICE,
    SAMPLER_T_TICK_MAX,
    SAMPLER_T_TICK_MIN,
    SAMPLER_TIMING_SLICE,
    SAMPLER_V_COM_SLICE,
    SAMPLER_WAYPOINT_DIM,
    SAMPLER_XI_CONTACT_SLICE,
    SAMPLER_XI_DCM_SLICE,
    DecodedSamplerOutput,
    NumpyFootstepSampler,
    compute_sampler_raw_output_dim,
)
from supermimic.planner.landability_np import (
    LANDABILITY_CONTACT_XI_DIM,
    LANDABILITY_OBS_CORE_DIM,
)
from supermimic.planner.path_utils import (
    DEFAULT_OBS_NUM_SLOTS,
    DEFAULT_PATH_NUM_WAYPOINTS,
    OBS_TUBE_SLOT_DIM,
    PATH_WAYPOINT_DIM,
)
from supermimic.planner.types import (
    FOOT_LEFT,
    FOOT_RIGHT,
    FOOTSTEP_CMD_DIM,
    G1_ELLIPSOID_LIMIT,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_RETARGET_PHI_MAX,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
)

# Compile-time parity assertions against planner/footstep_sampler_np.py, path_utils.py & landability_np.py.
assert SAMPLER_OBS_STATE_DIM == 34
assert SAMPLER_CONTACT_XI_DIM == LANDABILITY_CONTACT_XI_DIM == 6
assert SAMPLER_OBS_STATE_WITH_XI_DIM == 40
assert (SAMPLER_SW_VEL_SLICE.stop - SAMPLER_EMODE_SLICE.start) + (
    SAMPLER_ANG_VEL_SLICE.stop - SAMPLER_PEL_POSE_SLICE.start
) == LANDABILITY_OBS_CORE_DIM == 29
assert SAMPLER_DEFAULT_NUM_WAYPOINTS == DEFAULT_PATH_NUM_WAYPOINTS == 10
assert SAMPLER_WAYPOINT_DIM == PATH_WAYPOINT_DIM == 6
assert SAMPLER_DEFAULT_NUM_OBS_SLOTS == DEFAULT_OBS_NUM_SLOTS == 6
assert SAMPLER_OBS_TUBE_DIM == OBS_TUBE_SLOT_DIM == 7
assert SAMPLER_HORIZON_STEPS == 4 and SAMPLER_NUM_MODES == 3 and SAMPLER_CONT_PARAM_DIM == 4
assert compute_sampler_raw_output_dim(SAMPLER_NUM_MODES, SAMPLER_HORIZON_STEPS) == SAMPLER_RAW_OUTPUT_DIM == 112
assert FOOT_LEFT == 0 and FOOT_RIGHT == 1 and FOOTSTEP_CMD_DIM == 17

_TUBE_MAX_SENTINEL: float = -1.0e9
_PROJ_SAFETY_EPS: float = 1.5e-6


# ---------------------------------------------------------------------------
# Configuration Dataclass (re-exported by supermimic.config without mjlab)
# ---------------------------------------------------------------------------


@dataclass
class FootstepSamplerNetCfg:
    """Configuration for standalone multimodal ``FootstepSamplerNet`` & Stage 1 WTA BC training."""

    # Architecture
    num_waypoints: int = SAMPLER_DEFAULT_NUM_WAYPOINTS
    num_obs_slots: int = SAMPLER_DEFAULT_NUM_OBS_SLOTS
    horizon_steps: int = SAMPLER_HORIZON_STEPS
    num_modes: int = SAMPLER_NUM_MODES
    use_contact_xi: bool = True
    obs_hidden_dim: int = 64
    path_conv_channels: int = 24
    path_conv_kernel: int = 3
    path_hidden_dim: int = 64
    tube_hidden_dim: int = 32
    trunk_hidden_dims: tuple[int, ...] = (128, 128)
    activation: str = "silu"
    dropout: float = 0.0
    log_std_min: float = SAMPLER_DEFAULT_LOG_STD_MIN
    log_std_max: float = SAMPLER_DEFAULT_LOG_STD_MAX

    # Training-time xi_hat[0:6] augmentation (strictly OFF in eval)
    xi_noise_std: float = 0.05
    xi_dropout_prob: float = 0.15

    # WTA / BC loss weights
    w_wta_nll: float = 1.0
    w_wta_l1: float = 2.0
    w_wta_compete: float = 0.05
    w_pi_ce: float = 0.5
    w_pi_entropy: float = 0.05
    w_stop_bce: float = 1.0
    w_first_swing_bce: float = 0.5
    step_weights: tuple[float, ...] = (1.5, 1.2, 1.0, 0.8)
    dim_weights: tuple[float, ...] = (1.0, 1.2, 1.0, 0.6)
    smooth_l1_beta: float = 0.05

    # Analytic regularizer weights
    w_reg_path_xy: float = 0.25
    w_reg_path_yaw: float = 0.15
    w_reg_anticross: float = 2.0
    w_reg_ellipsoid: float = 2.0
    w_reg_dcm: float = 0.20
    w_reg_obstacle: float = 1.0
    obs_safety_margin_m: float = 0.12

    # Optimizer / training
    lr: float = 1.0e-3
    min_lr_ratio: float = 0.05
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    batch_size: int = 256
    epochs: int = 40
    val_fraction: float = 0.15
    seed: int = 42
    quantize_duration_eval: bool = True

    # Latency gate (ms, single-thread CPU Sampler B=1 + LandabilityHead B=3)
    gate_latency_hard_ms: float = 1.5
    gate_latency_stretch_ms: float = 0.85

    @property
    def obs_dim(self) -> int:
        return SAMPLER_OBS_STATE_WITH_XI_DIM if self.use_contact_xi else SAMPLER_OBS_STATE_DIM

    @property
    def raw_output_dim(self) -> int:
        return compute_sampler_raw_output_dim(self.num_modes, self.horizon_steps)

    def __post_init__(self) -> None:
        self.num_waypoints = int(self.num_waypoints)
        self.num_obs_slots = int(self.num_obs_slots)
        self.horizon_steps = int(self.horizon_steps)
        self.num_modes = int(self.num_modes)
        self.use_contact_xi = bool(self.use_contact_xi)
        self.obs_hidden_dim = int(self.obs_hidden_dim)
        self.path_conv_channels = int(self.path_conv_channels)
        self.path_conv_kernel = int(self.path_conv_kernel)
        self.path_hidden_dim = int(self.path_hidden_dim)
        self.tube_hidden_dim = int(self.tube_hidden_dim)
        self.trunk_hidden_dims = tuple(int(h) for h in self.trunk_hidden_dims)
        self.batch_size = int(self.batch_size)
        self.epochs = int(self.epochs)
        self.seed = int(self.seed)
        self.quantize_duration_eval = bool(self.quantize_duration_eval)

        for name in (
            "num_waypoints",
            "num_obs_slots",
            "horizon_steps",
            "num_modes",
            "obs_hidden_dim",
            "path_conv_channels",
            "path_conv_kernel",
            "path_hidden_dim",
            "tube_hidden_dim",
            "batch_size",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}.")
        if (self.path_conv_kernel % 2) != 1:
            raise ValueError(
                f"path_conv_kernel must be odd so padding=k//2 preserves N, got {self.path_conv_kernel}."
            )
        if any(h < 1 for h in self.trunk_hidden_dims):
            raise ValueError(
                f"trunk_hidden_dims entries must be >= 1, got {self.trunk_hidden_dims}."
            )

        self.activation = str(self.activation).lower()
        if self.activation not in SAMPLER_SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {SAMPLER_SUPPORTED_ACTIVATIONS}, "
                f"got {self.activation!r}."
            )
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}.")
        if not (
            math.isfinite(float(self.log_std_min))
            and math.isfinite(float(self.log_std_max))
            and float(self.log_std_min) <= float(self.log_std_max)
        ):
            raise ValueError(
                f"log_std_min must be <= log_std_max and finite, "
                f"got ({self.log_std_min}, {self.log_std_max})."
            )
        if not (math.isfinite(float(self.xi_noise_std)) and float(self.xi_noise_std) >= 0.0):
            raise ValueError(f"xi_noise_std must be finite and >= 0, got {self.xi_noise_std}.")
        if not (0.0 <= float(self.xi_dropout_prob) <= 1.0):
            raise ValueError(f"xi_dropout_prob must be in [0, 1], got {self.xi_dropout_prob}.")

        for w_name in (
            "w_wta_nll",
            "w_wta_l1",
            "w_wta_compete",
            "w_pi_ce",
            "w_pi_entropy",
            "w_stop_bce",
            "w_first_swing_bce",
            "w_reg_path_xy",
            "w_reg_path_yaw",
            "w_reg_anticross",
            "w_reg_ellipsoid",
            "w_reg_dcm",
            "w_reg_obstacle",
            "obs_safety_margin_m",
            "weight_decay",
            "grad_clip",
        ):
            val = float(getattr(self, w_name))
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{w_name} must be finite and >= 0, got {val}.")

        self.step_weights = tuple(float(w) for w in self.step_weights)
        if len(self.step_weights) != self.horizon_steps or any(
            (not math.isfinite(w)) or w < 0.0 for w in self.step_weights
        ):
            raise ValueError(
                f"step_weights must contain {self.horizon_steps} finite non-negative floats, "
                f"got {self.step_weights}."
            )
        self.dim_weights = tuple(float(w) for w in self.dim_weights)
        if len(self.dim_weights) != SAMPLER_CONT_PARAM_DIM or any(
            (not math.isfinite(w)) or w < 0.0 for w in self.dim_weights
        ):
            raise ValueError(
                f"dim_weights must contain {SAMPLER_CONT_PARAM_DIM} finite non-negative floats, "
                f"got {self.dim_weights}."
            )
        if not (math.isfinite(float(self.smooth_l1_beta)) and float(self.smooth_l1_beta) > 0.0):
            raise ValueError(f"smooth_l1_beta must be finite and > 0, got {self.smooth_l1_beta}.")
        if not (math.isfinite(float(self.lr)) and float(self.lr) > 0.0):
            raise ValueError(f"lr must be finite and > 0, got {self.lr}.")
        if not (0.0 <= float(self.min_lr_ratio) <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}.")
        if self.epochs < 0:
            raise ValueError(f"epochs must be >= 0, got {self.epochs}.")
        if not (0.0 <= float(self.val_fraction) < 1.0):
            raise ValueError(f"val_fraction must be in [0, 1), got {self.val_fraction}.")
        if not (
            math.isfinite(float(self.gate_latency_hard_ms))
            and float(self.gate_latency_hard_ms) > 0.0
            and math.isfinite(float(self.gate_latency_stretch_ms))
            and float(self.gate_latency_stretch_ms) > 0.0
            and float(self.gate_latency_stretch_ms) <= float(self.gate_latency_hard_ms)
        ):
            raise ValueError(
                f"Expected 0 < gate_latency_stretch_ms <= gate_latency_hard_ms, "
                f"got ({self.gate_latency_stretch_ms}, {self.gate_latency_hard_ms})."
            )


def _make_activation(name: str) -> nn.Module:
    key = str(name).lower()
    if key == "silu":
        return nn.SiLU()
    if key == "gelu":
        return nn.GELU()
    if key == "tanh":
        return nn.Tanh()
    if key == "relu":
        return nn.ReLU()
    raise ValueError(
        f"Unsupported activation {name!r}; expected one of {SAMPLER_SUPPORTED_ACTIVATIONS}."
    )


def _bounds_dict() -> dict[str, float | int]:
    return {
        "G1_MAX_DX_BWD": G1_MAX_DX_BWD,
        "G1_MAX_DX_FWD": G1_MAX_DX_FWD,
        "G1_MIN_LATERAL_Y": G1_MIN_LATERAL_Y,
        "G1_MIN_ANTI_CROSSOVER_Y": G1_MIN_ANTI_CROSSOVER_Y,
        "G1_MAX_LATERAL_Y": G1_MAX_LATERAL_Y,
        "G1_MAX_DPSI_INWARD": G1_MAX_DPSI_INWARD,
        "G1_MAX_DPSI_OUTWARD": G1_MAX_DPSI_OUTWARD,
        "G1_NOMINAL_STANCE_WIDTH": G1_NOMINAL_STANCE_WIDTH,
        "G1_ELLIPSOID_LIMIT": G1_ELLIPSOID_LIMIT,
        "G1_STEP_T_MIN": G1_STEP_T_MIN,
        "G1_STEP_T_MAX": G1_STEP_T_MAX,
        "G1_RETARGET_PHI_MAX": G1_RETARGET_PHI_MAX,
        "SAMPLER_STEP_DT": SAMPLER_STEP_DT,
        "SAMPLER_T_TICK_MIN": SAMPLER_T_TICK_MIN,
        "SAMPLER_T_TICK_MAX": SAMPLER_T_TICK_MAX,
    }


# ---------------------------------------------------------------------------
# PyTorch Math, Squashing, Duration Quantization & Hard Constraints
# ---------------------------------------------------------------------------


def extract_landability_obs_core_torch(obs_state: torch.Tensor) -> torch.Tensor:
    """Extract 29-D ``obs_state_core`` for ``LandabilityHead`` from 34-D or 40-D ``obs_state``."""
    if obs_state.ndim < 1 or obs_state.shape[-1] not in (
        SAMPLER_OBS_STATE_DIM,
        SAMPLER_OBS_STATE_WITH_XI_DIM,
    ):
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} or "
            f"{SAMPLER_OBS_STATE_WITH_XI_DIM}, got shape {tuple(obs_state.shape)}."
        )
    return torch.cat(
        [
            obs_state[..., : SAMPLER_ACTIVE_U1_SLICE.start],
            obs_state[..., SAMPLER_ACTIVE_U1_SLICE.stop : SAMPLER_OBS_STATE_DIM],
        ],
        dim=-1,
    )


def pack_sampler_obs_state_torch(
    obs_state: torch.Tensor,
    xi_contact: torch.Tensor | None = None,
    *,
    use_contact_xi: bool = True,
) -> torch.Tensor:
    """Pack ``obs_state`` (34-D or 40-D) with optional 6-D ``xi_contact``."""
    if obs_state.ndim < 1:
        raise ValueError(f"Expected obs_state with ndim >= 1, got shape {tuple(obs_state.shape)}.")
    if not use_contact_xi:
        if xi_contact is not None:
            raise ValueError("xi_contact cannot be passed when use_contact_xi=False.")
        if obs_state.shape[-1] != SAMPLER_OBS_STATE_DIM:
            raise ValueError(
                f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} "
                f"(use_contact_xi=False), got shape {tuple(obs_state.shape)}."
            )
        return obs_state
    if obs_state.shape[-1] == SAMPLER_OBS_STATE_WITH_XI_DIM:
        if xi_contact is not None:
            raise ValueError(
                "Ambiguous input: obs_state already has dim 40 and xi_contact was passed."
            )
        return obs_state
    if obs_state.shape[-1] != SAMPLER_OBS_STATE_DIM:
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} or "
            f"{SAMPLER_OBS_STATE_WITH_XI_DIM}, got shape {tuple(obs_state.shape)}."
        )
    if xi_contact is None:
        xi = torch.zeros(
            (*obs_state.shape[:-1], SAMPLER_CONTACT_XI_DIM),
            device=obs_state.device,
            dtype=obs_state.dtype,
        )
        return torch.cat([obs_state, xi], dim=-1)
    if xi_contact.ndim < 1 or xi_contact.shape[-1] != SAMPLER_CONTACT_XI_DIM:
        raise ValueError(
            f"Expected xi_contact trailing dim {SAMPLER_CONTACT_XI_DIM}, "
            f"got shape {tuple(xi_contact.shape)}."
        )
    xi = xi_contact.to(device=obs_state.device, dtype=obs_state.dtype)
    lead = torch.broadcast_shapes(obs_state.shape[:-1], xi.shape[:-1])
    return torch.cat(
        [
            obs_state.expand(*lead, SAMPLER_OBS_STATE_DIM),
            xi.expand(*lead, SAMPLER_CONTACT_XI_DIM),
        ],
        dim=-1,
    )


def _resolve_obs_input_torch(
    obs_state: torch.Tensor,
    xi_contact: torch.Tensor | None,
    use_contact_xi: bool,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    obs = obs_state if obs_state.dtype == target_dtype else obs_state.to(dtype=target_dtype)
    if obs.ndim < 1:
        raise ValueError(f"Expected obs_state with ndim >= 1, got shape {tuple(obs.shape)}.")
    if use_contact_xi:
        if obs.shape[-1] == SAMPLER_OBS_STATE_WITH_XI_DIM:
            if xi_contact is not None:
                raise ValueError(
                    "Ambiguous input: obs_state already has dim 40 and xi_contact was passed."
                )
            return obs
        if obs.shape[-1] == SAMPLER_OBS_STATE_DIM:
            if xi_contact is None:
                raise ValueError(
                    f"use_contact_xi=True requires obs_state dim {SAMPLER_OBS_STATE_WITH_XI_DIM} "
                    f"or (obs_state dim {SAMPLER_OBS_STATE_DIM} with xi_contact dim "
                    f"{SAMPLER_CONTACT_XI_DIM})."
                )
            return pack_sampler_obs_state_torch(obs, xi_contact, use_contact_xi=True)
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} or "
            f"{SAMPLER_OBS_STATE_WITH_XI_DIM}, got shape {tuple(obs.shape)}."
        )
    if xi_contact is not None:
        raise ValueError("xi_contact cannot be passed when use_contact_xi=False.")
    if obs.shape[-1] != SAMPLER_OBS_STATE_DIM:
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} (use_contact_xi=False), "
            f"got shape {tuple(obs.shape)}."
        )
    return obs


def split_raw_sampler_output_torch(
    raw_output: torch.Tensor,
    *,
    num_modes: int = SAMPLER_NUM_MODES,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
    log_std_min: float = SAMPLER_DEFAULT_LOG_STD_MIN,
    log_std_max: float = SAMPLER_DEFAULT_LOG_STD_MAX,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split raw ``(..., 112)`` tensor into ``(pi_logits, mu, log_std, stop_logits, first_swing_logit)``."""
    m = int(num_modes)
    k = int(horizon_steps)
    expected = compute_sampler_raw_output_dim(m, k)
    if raw_output.ndim < 1 or raw_output.shape[-1] != expected:
        raise ValueError(
            f"Expected raw_output trailing dim {expected} for (M={m}, K={k}), "
            f"got shape {tuple(raw_output.shape)}."
        )
    lead = raw_output.shape[:-1]
    n_cont = m * k * SAMPLER_CONT_PARAM_DIM * 2
    n_stop = m * k
    idx_cont_end = m + n_cont
    idx_stop_end = idx_cont_end + n_stop

    pi_logits = raw_output[..., :m]
    cont = raw_output[..., m:idx_cont_end].reshape(*lead, m, k, SAMPLER_CONT_PARAM_DIM, 2)
    mu = cont[..., 0]
    log_std = cont[..., 1].clamp(min=float(log_std_min), max=float(log_std_max))
    stop_logits = raw_output[..., idx_cont_end:idx_stop_end].reshape(*lead, m, k, 1)
    first_swing_logit = raw_output[..., idx_stop_end : idx_stop_end + 1]
    return pi_logits, mu, log_std, stop_logits, first_swing_logit


def pretanh_to_physical_torch(
    z: torch.Tensor,
    sign_y: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable ``tanh`` squash from pre-tanh ``(..., 4)`` to ``planner/types.py`` bounds."""
    if z.ndim < 1 or z.shape[-1] != SAMPLER_CONT_PARAM_DIM:
        raise ValueError(
            f"Expected pre-tanh trailing dim {SAMPLER_CONT_PARAM_DIM}, got shape {tuple(z.shape)}."
        )
    mid = z.new_tensor(SAMPLER_CONT_MID)
    half = z.new_tensor(SAMPLER_CONT_HALF)
    out = mid + half * torch.tanh(z)
    if sign_y is None:
        return out
    sy = (
        sign_y.to(device=z.device, dtype=z.dtype)
        if isinstance(sign_y, torch.Tensor)
        else z.new_tensor(float(sign_y))
    )
    lead = torch.broadcast_shapes(out.shape[:-1], sy.shape)
    out_b = out.expand(*lead, SAMPLER_CONT_PARAM_DIM)
    sy_b = sy.expand(lead)
    dx = out_b[..., 0]
    dy = out_b[..., 1] * sy_b
    dpsi = out_b[..., 2] * sy_b
    t_k = out_b[..., 3]
    return torch.stack([dx, dy, dpsi, t_k], dim=-1)


def physical_to_pretanh_torch(
    steps: torch.Tensor,
    sign_y: float | torch.Tensor | None = None,
    *,
    eps: float = 1.0e-5,
) -> torch.Tensor:
    """Exact inverse of :func:`pretanh_to_physical_torch` with safe ``atanh`` clip ``1 - eps``."""
    if steps.ndim < 1 or steps.shape[-1] != SAMPLER_CONT_PARAM_DIM:
        raise ValueError(
            f"Expected steps trailing dim {SAMPLER_CONT_PARAM_DIM}, got shape {tuple(steps.shape)}."
        )
    eps_f = float(eps)
    if not (0.0 < eps_f < 1.0):
        raise ValueError(f"eps must be in (0, 1), got {eps}.")

    orig_dtype = steps.dtype
    arr = steps.to(dtype=torch.float64)
    dpsi_w = torch.atan2(torch.sin(arr[..., 2]), torch.cos(arr[..., 2]))
    if sign_y is not None:
        sy = (
            sign_y.to(device=steps.device, dtype=torch.float64)
            if isinstance(sign_y, torch.Tensor)
            else torch.tensor(float(sign_y), device=steps.device, dtype=torch.float64)
        )
        lead = torch.broadcast_shapes(arr.shape[:-1], sy.shape)
        arr_b = arr.expand(*lead, SAMPLER_CONT_PARAM_DIM)
        dpsi_b = dpsi_w.expand(lead)
        sy_b = sy.expand(lead)
        signed = torch.stack(
            [arr_b[..., 0], sy_b * arr_b[..., 1], sy_b * dpsi_b, arr_b[..., 3]],
            dim=-1,
        )
    else:
        signed = torch.stack([arr[..., 0], arr[..., 1], dpsi_w, arr[..., 3]], dim=-1)

    mid = torch.tensor(SAMPLER_CONT_MID, device=steps.device, dtype=torch.float64)
    half = torch.tensor(SAMPLER_CONT_HALF, device=steps.device, dtype=torch.float64)
    lim = 1.0 - eps_f
    u = ((signed - mid) / half).clamp(-lim, lim)
    return torch.atanh(u).to(dtype=orig_dtype)


def quantize_step_duration_torch(
    t_k: torch.Tensor,
    *,
    dt: float = SAMPLER_STEP_DT,
    tick_min: int = SAMPLER_T_TICK_MIN,
    tick_max: int = SAMPLER_T_TICK_MAX,
) -> torch.Tensor:
    """Quantize continuous ``T_k`` onto integer ``dt = 0.02 s`` ticks ``[15, 27]`` (``[0.30, 0.54] s``)."""
    dt_f = float(dt)
    ticks = torch.round(t_k.to(dtype=torch.float64) / dt_f).clamp(
        min=float(int(tick_min)), max=float(int(tick_max))
    )
    return (ticks * dt_f).to(dtype=t_k.dtype)


def infer_phi_from_timing_torch(timing: torch.Tensor) -> torch.Tensor:
    """Infer swing phase ``phi in [0, 1]`` from ``timing = [sin(pi * phi), cos(pi * phi), T_rem]``."""
    if timing.ndim < 1 or timing.shape[-1] != 3:
        raise ValueError(f"Expected timing trailing dim 3, got shape {tuple(timing.shape)}.")
    t64 = timing.to(dtype=torch.float64)
    sin_p = t64[..., 0].clamp(0.0, 1.0)
    cos_p = t64[..., 1]
    phi = (torch.atan2(sin_p, cos_p) / math.pi).clamp(0.0, 1.0)
    return phi.to(dtype=timing.dtype)


def infer_mode_from_emode_torch(e_mode: torch.Tensor) -> torch.Tensor:
    """Infer integer mode ``{0: L-swing, 1: R-swing, 2: DS-stop}`` from one-hot ``e_mode (..., 3)``."""
    if e_mode.ndim < 1 or e_mode.shape[-1] != 3:
        raise ValueError(f"Expected e_mode trailing dim 3, got shape {tuple(e_mode.shape)}.")
    return torch.argmax(e_mode, dim=-1).to(dtype=torch.int64)


def compute_swing_sign_schedule_torch(
    mode: torch.Tensor,
    first_swing_is_left: torch.Tensor,
    *,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return alternating swing-foot lateral sign schedule ``(..., K)`` in ``{+1.0, -1.0}``."""
    k = int(horizon_steps)
    if k < 1:
        raise ValueError(f"horizon_steps must be >= 1, got {horizon_steps}.")
    dev = mode.device
    m_t = mode.to(dtype=torch.int64)
    fs_t = first_swing_is_left.to(device=dev, dtype=torch.bool)
    lead = torch.broadcast_shapes(m_t.shape, fs_t.shape)
    m_b = m_t.expand(lead)
    fs_b = fs_t.expand(lead)

    ones = torch.ones(lead, device=dev, dtype=dtype)
    neg_ones = -ones
    ds_sign = torch.where(fs_b, ones, neg_ones)
    s0 = torch.where(
        m_b == MODE_LEFT_SWING,
        ones,
        torch.where(m_b == MODE_RIGHT_SWING, neg_ones, ds_sign),
    )
    alt = torch.where(
        (torch.arange(k, device=dev) % 2) == 0,
        torch.ones(k, device=dev, dtype=dtype),
        torch.full((k,), -1.0, device=dev, dtype=dtype),
    )
    return s0.unsqueeze(-1) * alt


def project_steps_kinematics_torch(
    dx: torch.Tensor,
    dy: torch.Tensor,
    dpsi: torch.Tensor,
    sign_y: float | torch.Tensor,
    *,
    rev_min: float = G1_MIN_ANTI_CROSSOVER_Y,
    ell_limit: float = G1_ELLIPSOID_LIMIT,
    safety_eps: float = _PROJ_SAFETY_EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Branchless vectorized projection onto G1 box ∩ reverse ``F_land`` ∩ ``1.35`` ellipsoid.

    Computed internally in ``float64`` (cast back to ``dx.dtype``) so it matches
    :func:`project_steps_kinematics_np` bit-for-bit and matches ``clamp_u1_local_np`` to ``< 1e-5``
    while keeping all ``float32`` outputs strictly valid under ``check_step_kinematics_batch_np``.
    """
    dev = dx.device
    out_dtype = dx.dtype
    sy_t = (
        sign_y.to(device=dev, dtype=torch.float64)
        if isinstance(sign_y, torch.Tensor)
        else torch.tensor(float(sign_y), device=dev, dtype=torch.float64)
    )
    dx_b, dy_b, dpsi_b, sy = torch.broadcast_tensors(
        dx.to(dtype=torch.float64),
        dy.to(device=dev, dtype=torch.float64),
        dpsi.to(device=dev, dtype=torch.float64),
        sy_t,
    )

    eps = float(safety_eps)
    rev_m = float(rev_min)
    rev_target = rev_m + eps
    ell_lim = float(ell_limit)

    yaw_w = torch.atan2(torch.sin(dpsi_b), torch.cos(dpsi_b))
    dx_c = dx_b.clamp(-G1_MAX_DX_BWD, G1_MAX_DX_FWD)
    dy_out = (sy * dy_b).clamp(G1_MIN_LATERAL_Y, G1_MAX_LATERAL_Y)
    yaw = sy * (sy * yaw_w).clamp(-G1_MAX_DPSI_INWARD, G1_MAX_DPSI_OUTWARD)

    # 1. Reverse F_land anti-crossover projection onto box ∩ half-space.
    c_y = torch.cos(yaw)
    s_signed = sy * torch.sin(yaw)
    lat_rev = c_y * dy_out - s_signed * dx_c
    viol_rev = lat_rev < rev_m
    deficit = (rev_target - lat_rev).clamp(min=0.0)
    dy_cand = dy_out + deficit * c_y
    dx_cand = dx_c - deficit * s_signed

    hit_hi_y = dy_cand > G1_MAX_LATERAL_Y
    hit_lo_x = (~hit_hi_y) & (dx_cand < -G1_MAX_DX_BWD)
    hit_hi_x = (~hit_hi_y) & (~hit_lo_x) & (dx_cand > G1_MAX_DX_FWD)

    s_nz = s_signed.abs() > 1.0e-12
    s_safe = torch.where(s_nz, s_signed, torch.ones_like(s_signed))
    dx_hi_y = torch.where(s_nz, (c_y * G1_MAX_LATERAL_Y - rev_target) / s_safe, dx_cand)

    dy_f = torch.where(
        hit_hi_y,
        torch.full_like(dy_cand, G1_MAX_LATERAL_Y),
        torch.where(
            hit_lo_x,
            (rev_target + s_signed * (-G1_MAX_DX_BWD)) / c_y,
            torch.where(hit_hi_x, (rev_target + s_signed * G1_MAX_DX_FWD) / c_y, dy_cand),
        ),
    )
    dx_f = torch.where(
        hit_hi_y,
        dx_hi_y,
        torch.where(
            hit_lo_x,
            torch.full_like(dx_cand, -G1_MAX_DX_BWD),
            torch.where(hit_hi_x, torch.full_like(dx_cand, G1_MAX_DX_FWD), dx_cand),
        ),
    )
    dx_f = dx_f.clamp(-G1_MAX_DX_BWD, G1_MAX_DX_FWD)
    dy_f = dy_f.clamp(G1_MIN_LATERAL_Y, G1_MAX_LATERAL_Y)
    dx_c = torch.where(viol_rev, dx_f, dx_c)
    dy_out = torch.where(viol_rev, dy_f, dy_out)

    # 2. Coupled reachability ellipsoid shrink toward neutral stance (0, sign_y * 0.24, 0).
    #    Trigger at ell_target = ell_lim * (1 - eps)^2 so boundary points near ell_lim - 1e-8
    #    retain ample margin under float32 rounding and cos/sin -> atan2 roundtrip.
    dx_lim = torch.where(
        dx_c >= 0.0,
        torch.full_like(dx_c, G1_MAX_DX_FWD),
        torch.full_like(dx_c, G1_MAX_DX_BWD),
    )
    dy_off = dy_out - G1_NOMINAL_STANCE_WIDTH
    ell = (dx_c / dx_lim) ** 2 + (dy_off / 0.16) ** 2 + (yaw / 0.52) ** 2
    ell_target = ell_lim * (1.0 - eps) * (1.0 - eps)
    over_ell = ell > ell_target
    safe_ell = torch.where(over_ell, ell, torch.full_like(ell, max(ell_target, 1.0e-12)))
    scale = torch.sqrt(ell_target / safe_ell)
    dx_c = torch.where(over_ell, dx_c * scale, dx_c)
    dy_out = torch.where(over_ell, G1_NOMINAL_STANCE_WIDTH + dy_off * scale, dy_out)
    yaw = torch.where(over_ell, yaw * scale, yaw)

    # 3. Monotone safety pass toward nominal lateral width (0.24) and |dx| -> 0.
    c_y = torch.cos(yaw)
    s_signed = sy * torch.sin(yaw)
    lat_rev2 = c_y * dy_out - s_signed * dx_c
    need_dy = (lat_rev2 < rev_m) & (dy_out < G1_NOMINAL_STANCE_WIDTH)
    dy_need = ((rev_target + s_signed * dx_c) / c_y).clamp(max=G1_NOMINAL_STANCE_WIDTH)
    dy_out = torch.where(need_dy, torch.maximum(dy_out, dy_need), dy_out)

    lat_rev3 = c_y * dy_out - s_signed * dx_c
    s_nz2 = s_signed.abs() > 1.0e-12
    s_safe2 = torch.where(s_nz2, s_signed, torch.ones_like(s_signed))
    need_dx = (lat_rev3 < rev_m) & s_nz2
    dx_fix = ((c_y * dy_out - rev_target) / s_safe2).clamp(-G1_MAX_DX_BWD, G1_MAX_DX_FWD)
    dx_c = torch.where(need_dx, dx_fix, dx_c)

    return (
        dx_c.to(dtype=out_dtype),
        (sy * dy_out).to(dtype=out_dtype),
        yaw.to(dtype=out_dtype),
    )


# ---------------------------------------------------------------------------
# Structured Decoded Output & Lazy 17-D g_step Conversion (PyTorch)
# ---------------------------------------------------------------------------


@dataclass
class DecodedSamplerOutputTorch:
    """Post-processed multimodal footstep sampler output (PyTorch)."""

    steps_se2: torch.Tensor  # (..., M_mode, K, 6) [dx, dy, cos_dpsi, sin_dpsi, T_k, stop_flag_k]
    steps_raw: torch.Tensor  # (..., M_mode, K, 4) [dx, dy, dpsi, T_k]
    stop_flags: torch.Tensor  # (..., M_mode, K) monotone binary {0.0, 1.0}
    stop_probs: torch.Tensor  # (..., M_mode, K) sigmoid(stop_logits)
    pi_logits: torch.Tensor  # (..., M_mode)
    pi_probs: torch.Tensor  # (..., M_mode) softmax(pi_logits)
    mu: torch.Tensor  # (..., M_mode, K, 4) pre-tanh mean
    log_std: torch.Tensor  # (..., M_mode, K, 4) clamped pre-tanh log_std
    first_swing_logit: torch.Tensor  # (..., 1)
    first_swing_prob: torch.Tensor  # (...,)
    first_swing_is_left: torch.Tensor  # (...,) bool (True => FOOT_LEFT swings first)
    u1_locked: torch.Tensor  # (...,) bool (True => phi > G1_RETARGET_PHI_MAX & mode != DS_STOP)
    sign_y: torch.Tensor  # (..., K) alternating {+1.0, -1.0}
    mode: torch.Tensor  # (...,) int64 in {0, 1, 2}
    phi: torch.Tensor  # (...,) float32 in [0, 1]
    raw_output: torch.Tensor  # (..., raw_dim)

    def to_dict(self) -> dict[str, torch.Tensor]:
        return {
            "steps_se2": self.steps_se2,
            "steps_raw": self.steps_raw,
            "stop_flags": self.stop_flags,
            "stop_probs": self.stop_probs,
            "pi_logits": self.pi_logits,
            "pi_probs": self.pi_probs,
            "mu": self.mu,
            "log_std": self.log_std,
            "first_swing_logit": self.first_swing_logit,
            "first_swing_prob": self.first_swing_prob,
            "first_swing_is_left": self.first_swing_is_left,
            "u1_locked": self.u1_locked,
            "sign_y": self.sign_y,
            "mode": self.mode,
            "phi": self.phi,
            "raw_output": self.raw_output,
        }


def decode_sampler_output_torch(
    raw_output: torch.Tensor,
    obs_state: torch.Tensor,
    *,
    sample: bool = False,
    quantize_duration: bool = True,
    project_kinematics: bool = True,
    enforce_u1_lock: bool = True,
    phi: float | torch.Tensor | None = None,
    active_t1: float | torch.Tensor | None = None,
    active_stop1: float | bool | torch.Tensor | None = None,
    first_swing_is_left: bool | torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    num_modes: int = SAMPLER_NUM_MODES,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
    log_std_min: float = SAMPLER_DEFAULT_LOG_STD_MIN,
    log_std_max: float = SAMPLER_DEFAULT_LOG_STD_MAX,
    stop_threshold: float = 0.5,
) -> DecodedSamplerOutputTorch:
    """Decode raw ``(..., 112)`` sampler output with hard kinematics, monotone stop & ``u_1`` lock."""
    if obs_state.ndim < 1 or obs_state.shape[-1] not in (
        SAMPLER_OBS_STATE_DIM,
        SAMPLER_OBS_STATE_WITH_XI_DIM,
    ):
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} or "
            f"{SAMPLER_OBS_STATE_WITH_XI_DIM}, got shape {tuple(obs_state.shape)}."
        )
    if raw_output.shape[:-1] != obs_state.shape[:-1]:
        raise ValueError(
            f"Leading batch shape mismatch: raw_output {tuple(raw_output.shape[:-1])} vs "
            f"obs_state {tuple(obs_state.shape[:-1])}."
        )
    dev = raw_output.device
    dtype = raw_output.dtype
    obs = obs_state.to(device=dev, dtype=dtype)
    lead = raw_output.shape[:-1]
    m = int(num_modes)
    k = int(horizon_steps)

    pi_logits, mu, log_std, stop_logits, first_swing_logit = split_raw_sampler_output_torch(
        raw_output,
        num_modes=m,
        horizon_steps=k,
        log_std_min=log_std_min,
        log_std_max=log_std_max,
    )
    pi_probs = torch.softmax(pi_logits, dim=-1)
    stop_probs = torch.sigmoid(stop_logits[..., 0])
    fs_logit_s = first_swing_logit[..., 0]
    fs_prob = torch.sigmoid(fs_logit_s)

    mode = infer_mode_from_emode_torch(obs[..., SAMPLER_EMODE_SLICE])

    if first_swing_is_left is not None:
        fs_t = (
            first_swing_is_left.to(device=dev, dtype=torch.bool)
            if isinstance(first_swing_is_left, torch.Tensor)
            else torch.tensor(bool(first_swing_is_left), device=dev, dtype=torch.bool)
        )
        ds_fs_left = fs_t.expand(lead)
    elif sample:
        u_fs = torch.rand(lead, device=dev, dtype=dtype, generator=generator)
        ds_fs_left = u_fs < fs_prob
    else:
        # Convention: logit >= 0.0 (equivalent to sigmoid >= 0.5) => FOOT_LEFT swings first.
        ds_fs_left = fs_logit_s >= 0.0

    true_t = torch.ones(lead, device=dev, dtype=torch.bool)
    false_t = torch.zeros(lead, device=dev, dtype=torch.bool)
    eff_fs_left = torch.where(
        mode == MODE_LEFT_SWING,
        true_t,
        torch.where(mode == MODE_RIGHT_SWING, false_t, ds_fs_left),
    )
    sign_y = compute_swing_sign_schedule_torch(mode, eff_fs_left, horizon_steps=k, dtype=dtype)
    sign_y_mk = sign_y.unsqueeze(-2).expand(*lead, m, k)

    if sample:
        eps = torch.randn(mu.shape, device=dev, dtype=dtype, generator=generator)
        z = mu + torch.exp(log_std) * eps
    else:
        z = mu

    phys = pretanh_to_physical_torch(z, sign_y=sign_y_mk)
    dx = phys[..., 0]
    dy = phys[..., 1]
    dpsi = phys[..., 2]
    t_k = phys[..., 3]

    if project_kinematics:
        dx, dy, dpsi = project_steps_kinematics_torch(dx, dy, dpsi, sign_y_mk)

    if quantize_duration:
        t_k = quantize_step_duration_torch(t_k)

    cos_dpsi = torch.cos(dpsi)
    sin_dpsi = torch.sin(dpsi)

    if sample:
        u_st = torch.rand(stop_probs.shape, device=dev, dtype=dtype, generator=generator)
        stop_flags = (u_st < stop_probs).to(dtype=dtype)
    else:
        stop_flags = (stop_probs >= float(stop_threshold)).to(dtype=dtype)

    if phi is None:
        phi_t = infer_phi_from_timing_torch(obs[..., SAMPLER_TIMING_SLICE])
    else:
        p_raw = (
            phi.to(device=dev, dtype=dtype)
            if isinstance(phi, torch.Tensor)
            else torch.tensor(float(phi), device=dev, dtype=dtype)
        )
        phi_t = p_raw.expand(lead).clamp(0.0, 1.0)

    if enforce_u1_lock:
        u1_locked = (mode != MODE_DS_STOP) & (phi_t > G1_RETARGET_PHI_MAX)
    else:
        u1_locked = torch.zeros(lead, device=dev, dtype=torch.bool)

    # Apply phi > 0.65 hard lock AFTER projection & quantization (zero drift on step 0, branchless).
    if enforce_u1_lock:
        act_u1 = obs[..., SAMPLER_ACTIVE_U1_SLICE]  # (..., 5)
        lock_m = u1_locked.unsqueeze(-1).expand(*lead, m)

        dx_l = act_u1[..., 0:1].expand(*lead, m)
        dy_l = act_u1[..., 1:2].expand(*lead, m)
        cos_l = act_u1[..., 3:4].expand(*lead, m)
        sin_l = act_u1[..., 4:5].expand(*lead, m)
        dpsi_l = torch.atan2(sin_l, cos_l)

        if active_t1 is not None:
            t1_raw = (
                active_t1.to(device=dev, dtype=dtype)
                if isinstance(active_t1, torch.Tensor)
                else torch.tensor(float(active_t1), device=dev, dtype=dtype)
            )
            t1_l = t1_raw.expand(lead).unsqueeze(-1).expand(*lead, m)
        else:
            t_rem64 = obs[..., 5].to(dtype=torch.float64)
            denom64 = (1.0 - phi_t.to(dtype=torch.float64)).clamp(min=1.0e-6)
            t1_est = (t_rem64 / denom64).clamp(G1_STEP_T_MIN, G1_STEP_T_MAX).to(dtype=dtype)
            t1_l = t1_est.unsqueeze(-1).expand(*lead, m)

        if active_stop1 is not None:
            s1_raw = (
                active_stop1.to(device=dev, dtype=dtype)
                if isinstance(active_stop1, torch.Tensor)
                else torch.tensor(float(active_stop1), device=dev, dtype=dtype)
            )
            s1_l = (s1_raw.expand(lead) >= 0.5).to(dtype=dtype).unsqueeze(-1).expand(*lead, m)
        else:
            s1_l = torch.zeros((*lead, m), device=dev, dtype=dtype)

        dx0 = torch.where(lock_m, dx_l, dx[..., 0]).unsqueeze(-1)
        dy0 = torch.where(lock_m, dy_l, dy[..., 0]).unsqueeze(-1)
        cos0 = torch.where(lock_m, cos_l, cos_dpsi[..., 0]).unsqueeze(-1)
        sin0 = torch.where(lock_m, sin_l, sin_dpsi[..., 0]).unsqueeze(-1)
        dpsi0 = torch.where(lock_m, dpsi_l, dpsi[..., 0]).unsqueeze(-1)
        t0 = torch.where(lock_m, t1_l, t_k[..., 0]).unsqueeze(-1)
        s0 = torch.where(lock_m, s1_l, stop_flags[..., 0]).unsqueeze(-1)

        if k > 1:
            dx = torch.cat([dx0, dx[..., 1:]], dim=-1)
            dy = torch.cat([dy0, dy[..., 1:]], dim=-1)
            cos_dpsi = torch.cat([cos0, cos_dpsi[..., 1:]], dim=-1)
            sin_dpsi = torch.cat([sin0, sin_dpsi[..., 1:]], dim=-1)
            dpsi = torch.cat([dpsi0, dpsi[..., 1:]], dim=-1)
            t_k = torch.cat([t0, t_k[..., 1:]], dim=-1)
            stop_flags = torch.cat([s0, stop_flags[..., 1:]], dim=-1)
        else:
            dx, dy, cos_dpsi, sin_dpsi, dpsi, t_k, stop_flags = (
                dx0,
                dy0,
                cos0,
                sin0,
                dpsi0,
                t0,
                s0,
            )

    # Monotone stop_flag_k along horizon k = 0..K-1.
    stop_flags = torch.cummax(stop_flags, dim=-1).values

    # Canonical DS hold for any step k >= 1 where stop_flag_{k-1} == 1.0 (leaves step 0 untouched).
    if k > 1:
        prev_stopped = stop_flags[..., :-1] >= 0.5
        hold_dy = sign_y_mk[..., 1:] * G1_NOMINAL_STANCE_WIDTH
        zeros_tail = torch.zeros_like(dx[..., 1:])
        ones_tail = torch.ones_like(dx[..., 1:])
        tmin_tail = torch.full_like(t_k[..., 1:], G1_STEP_T_MIN)

        dx = torch.cat([dx[..., :1], torch.where(prev_stopped, zeros_tail, dx[..., 1:])], dim=-1)
        dy = torch.cat([dy[..., :1], torch.where(prev_stopped, hold_dy, dy[..., 1:])], dim=-1)
        dpsi = torch.cat(
            [dpsi[..., :1], torch.where(prev_stopped, zeros_tail, dpsi[..., 1:])], dim=-1
        )
        cos_dpsi = torch.cat(
            [cos_dpsi[..., :1], torch.where(prev_stopped, ones_tail, cos_dpsi[..., 1:])], dim=-1
        )
        sin_dpsi = torch.cat(
            [sin_dpsi[..., :1], torch.where(prev_stopped, zeros_tail, sin_dpsi[..., 1:])], dim=-1
        )
        t_k = torch.cat([t_k[..., :1], torch.where(prev_stopped, tmin_tail, t_k[..., 1:])], dim=-1)
        stop_flags = torch.cat(
            [stop_flags[..., :1], torch.where(prev_stopped, ones_tail, stop_flags[..., 1:])],
            dim=-1,
        )

    steps_raw = torch.stack([dx, dy, dpsi, t_k], dim=-1)
    steps_se2 = torch.stack([dx, dy, cos_dpsi, sin_dpsi, t_k, stop_flags], dim=-1)
    return DecodedSamplerOutputTorch(
        steps_se2=steps_se2,
        steps_raw=steps_raw,
        stop_flags=stop_flags,
        stop_probs=stop_probs,
        pi_logits=pi_logits,
        pi_probs=pi_probs,
        mu=mu,
        log_std=log_std,
        first_swing_logit=first_swing_logit,
        first_swing_prob=fs_prob,
        first_swing_is_left=eff_fs_left,
        u1_locked=u1_locked,
        sign_y=sign_y,
        mode=mode,
        phi=phi_t,
        raw_output=raw_output,
    )


def _select_mode_steps_torch(
    decoded_or_steps: DecodedSamplerOutputTorch | torch.Tensor,
    lead: tuple[int, ...],
    mode_idx: int | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    fs_left: torch.Tensor | None = None
    if isinstance(decoded_or_steps, DecodedSamplerOutputTorch):
        arr = decoded_or_steps.steps_se2
        fs_left = decoded_or_steps.first_swing_is_left
    else:
        arr = decoded_or_steps

    if arr.ndim == len(lead) + 2 and tuple(arr.shape[:-2]) == lead and arr.shape[-1] == 6:
        return arr, fs_left
    if arr.ndim != len(lead) + 3 or tuple(arr.shape[:-3]) != lead or arr.shape[-1] != 6:
        raise ValueError(
            f"Expected steps_se2 shape {(*lead, 'M_mode', 'K', 6)} or {(*lead, 'K', 6)}, "
            f"got {tuple(arr.shape)}."
        )
    n_modes = int(arr.shape[-3])
    if isinstance(mode_idx, int):
        if not (-n_modes <= mode_idx < n_modes):
            raise IndexError(f"mode_idx={mode_idx} out of bounds for num_modes={n_modes}.")
        return arr[..., mode_idx, :, :], fs_left

    idx_t = mode_idx.to(device=arr.device, dtype=torch.long).expand(lead)
    if bool(((idx_t < -n_modes) | (idx_t >= n_modes)).any().item()):
        raise IndexError(f"mode_idx contains entries out of bounds for num_modes={n_modes}.")
    idx_pos = torch.where(idx_t < 0, idx_t + n_modes, idx_t)
    k = int(arr.shape[-2])
    gather_idx = idx_pos.reshape(*lead, 1, 1, 1).expand(*lead, 1, k, 6)
    return torch.gather(arr, dim=-3, index=gather_idx).squeeze(-3), fs_left


def encode_sampler_mode_to_g_step_torch(
    decoded_or_steps: DecodedSamplerOutputTorch | torch.Tensor,
    obs_state: torch.Tensor,
    mode_idx: int | torch.Tensor = 0,
    *,
    phi: float | torch.Tensor | None = None,
    t_rem: float | torch.Tensor | None = None,
    exit_ds: bool = False,
) -> torch.Tensor:
    """Convert selected sampler mode into canonical 17-D ``g_step`` via lazy ``encode_g_step_torch``.

    Lazily imports ``supermimic.envs.footstep_sampler.encode_g_step_torch`` so importing
    ``supermimic.policy.footstep_planner_net`` never triggers ``mjlab`` or ``mujoco``.
    """
    from supermimic.envs.footstep_sampler import encode_g_step_torch

    if obs_state.ndim < 1 or obs_state.shape[-1] not in (
        SAMPLER_OBS_STATE_DIM,
        SAMPLER_OBS_STATE_WITH_XI_DIM,
    ):
        raise ValueError(
            f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_DIM} or "
            f"{SAMPLER_OBS_STATE_WITH_XI_DIM}, got shape {tuple(obs_state.shape)}."
        )
    lead = tuple(obs_state.shape[:-1])
    steps, fs_left = _select_mode_steps_torch(decoded_or_steps, lead, mode_idx)
    k = int(steps.shape[-2])
    if k < 1:
        raise ValueError("steps_se2 must contain at least 1 horizon step.")

    dev = steps.device
    dtype = steps.dtype
    obs = obs_state.to(device=dev, dtype=dtype)
    mode_in = infer_mode_from_emode_torch(obs[..., SAMPLER_EMODE_SLICE])

    if phi is None:
        phi_in = infer_phi_from_timing_torch(obs[..., SAMPLER_TIMING_SLICE])
    else:
        p_t = (
            phi.to(device=dev, dtype=dtype)
            if isinstance(phi, torch.Tensor)
            else torch.tensor(float(phi), device=dev, dtype=dtype)
        )
        phi_in = p_t.expand(lead).clamp(0.0, 1.0)

    s1 = steps[..., 0, :]
    dx1 = s1[..., 0]
    dy1 = s1[..., 1]
    c1_in = s1[..., 2]
    sn1_in = s1[..., 3]
    t1_val = s1[..., 4].clamp(min=0.0)
    stop1_val = s1[..., 5]
    dpsi1 = torch.atan2(sn1_in, c1_in)

    is_ds_in = mode_in == MODE_DS_STOP
    is_locked = (~is_ds_in) & (phi_in > G1_RETARGET_PHI_MAX)
    dz1 = torch.where(is_locked, obs[..., 16], torch.zeros_like(dx1))

    if exit_ds:
        do_exit = is_ds_in & (stop1_val < 0.5)
        go_left = fs_left.to(device=dev, dtype=torch.bool) if fs_left is not None else (dy1 >= 0.0)
        exit_mode = torch.where(
            go_left,
            torch.full_like(mode_in, MODE_LEFT_SWING),
            torch.full_like(mode_in, MODE_RIGHT_SWING),
        )
        mode_out = torch.where(do_exit, exit_mode, mode_in)
        phi_out = torch.where(do_exit, torch.zeros_like(phi_in), phi_in)
    else:
        do_exit = torch.zeros(lead, device=dev, dtype=torch.bool)
        mode_out = mode_in
        phi_out = phi_in

    if t_rem is not None:
        tr_t = (
            t_rem.to(device=dev, dtype=dtype)
            if isinstance(t_rem, torch.Tensor)
            else torch.tensor(float(t_rem), device=dev, dtype=dtype)
        )
        trem_out = tr_t.expand(lead).clamp(min=0.0)
    else:
        trem_calc = (1.0 - phi_out) * t1_val
        trem_locked = obs[..., 5].clamp(min=0.0)
        trem_out = torch.where(is_locked, trem_locked, torch.where(do_exit, t1_val, trem_calc))

    # Construct local poses expressed in F_stance (origin=0, psi=0) and delegate to encode_g_step_torch.
    p_st = torch.zeros((*lead, 3), device=dev, dtype=dtype)
    psi_st = torch.zeros(lead, device=dev, dtype=dtype)
    p1_w = torch.stack([dx1, dy1, dz1], dim=-1)

    if k >= 2:
        s2 = steps[..., 1, :]
        dx2 = s2[..., 0]
        dy2 = s2[..., 1]
        dpsi2 = torch.atan2(s2[..., 3], s2[..., 2])
        stop2_bin = (s2[..., 5] >= 0.5).to(dtype=dtype)
        c1 = torch.cos(dpsi1)
        sn1 = torch.sin(dpsi1)
        p2_x = dx1 + c1 * dx2 - sn1 * dy2
        p2_y = dy1 + sn1 * dx2 + c1 * dy2
        p2_w = torch.stack([p2_x, p2_y, dz1], dim=-1)
        psi2_w = dpsi1 + dpsi2
    else:
        lat = torch.where(
            mode_out == MODE_LEFT_SWING,
            torch.full_like(dx1, -G1_NOMINAL_STANCE_WIDTH),
            torch.full_like(dx1, G1_NOMINAL_STANCE_WIDTH),
        )
        c1 = torch.cos(dpsi1)
        sn1 = torch.sin(dpsi1)
        p2_w = torch.stack([dx1 - sn1 * lat, dy1 + c1 * lat, dz1], dim=-1)
        psi2_w = dpsi1
        stop2_bin = torch.zeros_like(dx1)

    return encode_g_step_torch(
        mode=mode_out,
        p_stance_w=p_st,
        psi_stance_w=psi_st,
        p1_w=p1_w,
        psi1_w=dpsi1,
        phi=phi_out,
        t_rem=trem_out,
        p2_w=p2_w,
        psi2_w=psi2_w,
        stop_flag_2=stop2_bin,
        dz1_override=dz1,
    )


# ---------------------------------------------------------------------------
# FootstepSamplerNet Module
# ---------------------------------------------------------------------------


class FootstepSamplerNet(nn.Module):
    """Compact low-latency multimodal footstep sampler ``(obs, path, obs_tubes) -> (..., 112)``.

    Architecture (all configurable via :class:`FootstepSamplerNetCfg`):
      * ``obs_encoder``: ``Linear(obs_dim, 64) -> act`` (+ optional dropout) after standardization
        by registered ``obs_mean`` / ``obs_std`` buffers. In ``train()`` mode only, ``xi_contact``
        (``obs_state[..., 34:40]``) receives additive Gaussian noise ``xi_noise_std`` followed by
        per-sample full 6-D modality dropout ``xi_dropout_prob`` (strictly OFF in ``eval()``),
        matching :class:`supermimic.world_model.landability.LandabilityHead`.
      * ``path_encoder``: ``Conv1d(6, 24, kernel_size=3, padding=1) -> act -> Flatten -> Linear(24*N, 64) -> act``.
      * ``tube_encoder``: masked Set encoder over ``(B, M, 7)`` with ``valid = obs_tubes[..., 6:7] > 0.5``;
        invalid slots are sanitized via ``torch.where`` before the shared 2-layer MLP (``6 -> 32 -> 32``)
        and pooled via masked mean + masked max (finite ``-1e9`` sentinel) -> ``64-D``. Even
        ``nan``/``inf``/``±1e6`` in invalid slots contribute exact ``0.0`` value and exact ``0.0`` gradient.
      * ``trunk``: ``cat([obs_emb, path_emb, tube_emb]) (192-D) -> MLP(128, 128) -> Linear(128, 112)``.
    """

    obs_mean: torch.Tensor
    obs_std: torch.Tensor
    normalizer_fitted: torch.Tensor

    def __init__(
        self,
        cfg: FootstepSamplerNetCfg | None = None,
        *,
        num_waypoints: int | None = None,
        num_obs_slots: int | None = None,
        horizon_steps: int | None = None,
        num_modes: int | None = None,
        use_contact_xi: bool | None = None,
        obs_hidden_dim: int | None = None,
        path_conv_channels: int | None = None,
        path_conv_kernel: int | None = None,
        path_hidden_dim: int | None = None,
        tube_hidden_dim: int | None = None,
        trunk_hidden_dims: Sequence[int] | None = None,
        activation: str | None = None,
        dropout: float | None = None,
        log_std_min: float | None = None,
        log_std_max: float | None = None,
        xi_noise_std: float | None = None,
        xi_dropout_prob: float | None = None,
        quantize_duration_eval: bool | None = None,
    ) -> None:
        super().__init__()
        base = FootstepSamplerNetCfg() if cfg is None else cfg
        merged = asdict(base)
        overrides: dict[str, Any] = {
            "num_waypoints": num_waypoints,
            "num_obs_slots": num_obs_slots,
            "horizon_steps": horizon_steps,
            "num_modes": num_modes,
            "use_contact_xi": use_contact_xi,
            "obs_hidden_dim": obs_hidden_dim,
            "path_conv_channels": path_conv_channels,
            "path_conv_kernel": path_conv_kernel,
            "path_hidden_dim": path_hidden_dim,
            "tube_hidden_dim": tube_hidden_dim,
            "trunk_hidden_dims": None if trunk_hidden_dims is None else tuple(int(h) for h in trunk_hidden_dims),
            "activation": activation,
            "dropout": dropout,
            "log_std_min": log_std_min,
            "log_std_max": log_std_max,
            "xi_noise_std": xi_noise_std,
            "xi_dropout_prob": xi_dropout_prob,
            "quantize_duration_eval": quantize_duration_eval,
        }
        for k, v in overrides.items():
            if v is not None:
                merged[k] = v
        if horizon_steps is not None and len(merged["step_weights"]) != int(horizon_steps):
            merged["step_weights"] = tuple(1.0 for _ in range(int(horizon_steps)))

        self.cfg: FootstepSamplerNetCfg = FootstepSamplerNetCfg(**merged)
        self.schema_version: int = SAMPLER_SCHEMA_VERSION
        self.num_waypoints: int = self.cfg.num_waypoints
        self.num_obs_slots: int = self.cfg.num_obs_slots
        self.horizon_steps: int = self.cfg.horizon_steps
        self.num_modes: int = self.cfg.num_modes
        self.use_contact_xi: bool = self.cfg.use_contact_xi
        self.obs_dim: int = self.cfg.obs_dim
        self.raw_output_dim: int = self.cfg.raw_output_dim
        self.obs_hidden_dim: int = self.cfg.obs_hidden_dim
        self.path_conv_channels: int = self.cfg.path_conv_channels
        self.path_conv_kernel: int = self.cfg.path_conv_kernel
        self.path_hidden_dim: int = self.cfg.path_hidden_dim
        self.tube_hidden_dim: int = self.cfg.tube_hidden_dim
        self.trunk_hidden_dims: tuple[int, ...] = self.cfg.trunk_hidden_dims
        self.activation: str = self.cfg.activation
        self.dropout: float = self.cfg.dropout
        self.log_std_min: float = self.cfg.log_std_min
        self.log_std_max: float = self.cfg.log_std_max
        self.xi_noise_std: float = self.cfg.xi_noise_std
        self.xi_dropout_prob: float = self.cfg.xi_dropout_prob
        self.quantize_duration_eval: bool = self.cfg.quantize_duration_eval

        # Observation encoder
        self.obs_fc = nn.Linear(self.obs_dim, self.obs_hidden_dim)
        self.obs_act = _make_activation(self.activation)
        self.obs_drop: nn.Module = nn.Dropout(p=self.dropout) if self.dropout > 0.0 else nn.Identity()

        # Lightweight 1D-Conv path encoder preserving exact arc-length waypoint order
        self.path_conv = nn.Conv1d(
            in_channels=SAMPLER_WAYPOINT_DIM,
            out_channels=self.path_conv_channels,
            kernel_size=self.path_conv_kernel,
            padding=self.path_conv_kernel // 2,
        )
        self.path_conv_act = _make_activation(self.activation)
        self.path_fc = nn.Linear(self.path_conv_channels * self.num_waypoints, self.path_hidden_dim)
        self.path_fc_act = _make_activation(self.activation)
        self.path_drop: nn.Module = nn.Dropout(p=self.dropout) if self.dropout > 0.0 else nn.Identity()

        # Masked obstacle tube Set encoder (mean + max pooling -> 2 * tube_hidden_dim)
        self.tube_fc1 = nn.Linear(SAMPLER_OBS_TUBE_FEAT_DIM, self.tube_hidden_dim)
        self.tube_act1 = _make_activation(self.activation)
        self.tube_fc2 = nn.Linear(self.tube_hidden_dim, self.tube_hidden_dim)
        self.tube_act2 = _make_activation(self.activation)
        self.tube_drop: nn.Module = nn.Dropout(p=self.dropout) if self.dropout > 0.0 else nn.Identity()

        # Fusion trunk MLP -> raw_output_dim (112)
        fused_dim = self.obs_hidden_dim + self.path_hidden_dim + 2 * self.tube_hidden_dim
        trunk_mods: list[nn.Module] = []
        in_d = fused_dim
        for h_d in self.trunk_hidden_dims:
            trunk_mods.append(nn.Linear(in_d, h_d))
            trunk_mods.append(_make_activation(self.activation))
            if self.dropout > 0.0:
                trunk_mods.append(nn.Dropout(p=self.dropout))
            in_d = h_d
        trunk_mods.append(nn.Linear(in_d, self.raw_output_dim))
        self.trunk = nn.Sequential(*trunk_mods)

        # Serializable input standardization buffers
        self.register_buffer("obs_mean", torch.zeros(self.obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(self.obs_dim, dtype=torch.float32))
        self.register_buffer("normalizer_fitted", torch.tensor(False, dtype=torch.bool))

    # ------------------------------------------------------------------ xi aug & normalizer

    def augment_xi(
        self,
        obs_state: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Apply Gaussian noise + per-sample full 6-D modality dropout on ``xi_contact`` (``[34:40]``).

        Noise is applied before the modality dropout mask so dropped samples become exact zeros in
        raw normalized-``xi`` space (matching ``LandabilityHead.augment_xi``). All non-``xi``
        slices (``[0:34]``) remain strictly untouched.
        """
        if not self.use_contact_xi:
            return obs_state
        if obs_state.ndim < 1 or obs_state.shape[-1] != SAMPLER_OBS_STATE_WITH_XI_DIM:
            raise ValueError(
                f"Expected obs_state trailing dim {SAMPLER_OBS_STATE_WITH_XI_DIM}, "
                f"got shape {tuple(obs_state.shape)}."
            )
        if self.xi_noise_std == 0.0 and self.xi_dropout_prob == 0.0:
            return obs_state
        xi = obs_state[..., SAMPLER_XI_CONTACT_SLICE]
        if self.xi_noise_std > 0.0:
            noise = (
                torch.randn(xi.shape, device=xi.device, dtype=xi.dtype, generator=generator)
                * self.xi_noise_std
            )
            xi = xi + noise
        if self.xi_dropout_prob > 0.0:
            if self.xi_dropout_prob >= 1.0:
                xi = torch.zeros_like(xi)
            else:
                keep_prob = 1.0 - self.xi_dropout_prob
                u = torch.rand(
                    (*xi.shape[:-1], 1), device=xi.device, dtype=xi.dtype, generator=generator
                )
                keep_mask = (u < keep_prob).to(dtype=xi.dtype)
                xi = xi * keep_mask
        return torch.cat([obs_state[..., :SAMPLER_OBS_STATE_DIM], xi], dim=-1)

    @torch.no_grad()
    def set_obs_normalizer(
        self,
        mean: torch.Tensor | np.ndarray,
        std: torch.Tensor | np.ndarray,
    ) -> None:
        """Set observation standardization buffers (``std`` clamped to ``>= 1e-6``)."""
        m = torch.as_tensor(mean, device=self.obs_mean.device, dtype=torch.float32)
        s = torch.as_tensor(std, device=self.obs_std.device, dtype=torch.float32)
        if m.shape != (self.obs_dim,) or s.shape != (self.obs_dim,):
            raise ValueError(
                f"Expected mean and std shape ({self.obs_dim},), "
                f"got {tuple(m.shape)} and {tuple(s.shape)}."
            )
        if not (bool(torch.isfinite(m).all().item()) and bool(torch.isfinite(s).all().item())):
            raise ValueError("obs_mean and obs_std must be strictly finite.")
        if bool((s < 0.0).any().item()):
            raise ValueError("obs_std must be non-negative.")
        self.obs_mean.copy_(m)
        self.obs_std.copy_(s.clamp_min(1.0e-6))
        self.normalizer_fitted.fill_(True)

    @torch.no_grad()
    def fit_obs_normalizer(
        self,
        obs_state: torch.Tensor | np.ndarray,
        xi_contact: torch.Tensor | np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fit ``obs_mean`` / ``obs_std`` on ``obs_state`` (constant columns ``std < 1e-6 -> 1.0``)."""
        obs_t = torch.as_tensor(obs_state, device=self.obs_mean.device, dtype=torch.float32).detach()
        xi_t = (
            None
            if xi_contact is None
            else torch.as_tensor(xi_contact, device=self.obs_mean.device, dtype=torch.float32).detach()
        )
        full = _resolve_obs_input_torch(obs_t, xi_t, self.use_contact_xi, torch.float32)
        flat = full.reshape(-1, self.obs_dim)
        if flat.shape[0] == 0:
            raise ValueError("Cannot fit obs normalizer on empty input tensor.")
        mean = flat.mean(dim=0)
        std = flat.std(dim=0, unbiased=False)
        safe_std = torch.where(std < 1.0e-6, torch.ones_like(std), std)
        self.set_obs_normalizer(mean, safe_std)
        return self.obs_mean.clone(), self.obs_std.clone()

    # ------------------------------------------------------------------ forward / inference

    def _encode_batch_core(
        self,
        obs_b: torch.Tensor,
        path_b: torch.Tensor,
        tubes_b: torch.Tensor,
    ) -> torch.Tensor:
        """Pure static-rank ``(B, obs_dim), (B, N, 6), (B, M, 7) -> (B, raw_output_dim)`` forward."""
        # 1. Standardized obs encoder
        obs_norm = (obs_b - self.obs_mean) / self.obs_std.clamp_min(1.0e-6)
        obs_emb = self.obs_drop(self.obs_act(self.obs_fc(obs_norm)))

        # 2. 1D-Conv path encoder over (B, 6, N)
        path_c = self.path_conv_act(self.path_conv(path_b.transpose(1, 2)))
        path_flat = path_c.reshape(path_b.shape[0], self.path_conv_channels * self.num_waypoints)
        path_emb = self.path_drop(self.path_fc_act(self.path_fc(path_flat)))

        # 3. Masked Set obstacle tube encoder (sanitizes nan/inf/±1e6 in invalid slots)
        valid = tubes_b[:, :, SAMPLER_OBS_TUBE_VALID_IDX : SAMPLER_OBS_TUBE_VALID_IDX + 1] > 0.5
        valid_f = valid.to(dtype=tubes_b.dtype)
        feats_raw = tubes_b[:, :, :SAMPLER_OBS_TUBE_FEAT_DIM]
        feats_safe = torch.where(valid, feats_raw, torch.zeros_like(feats_raw))
        h = self.tube_act1(self.tube_fc1(feats_safe))
        h = self.tube_drop(self.tube_act2(self.tube_fc2(h)))
        h_masked = torch.where(valid, h, torch.zeros_like(h))
        count = valid_f.sum(dim=1)  # (B, 1)
        h_mean = h_masked.sum(dim=1) / count.clamp(min=1.0)
        any_valid = count > 0.5
        # All supported activations (silu/gelu/tanh/relu) are bounded below by -1.0 >> -1e9.
        h_for_max = torch.where(valid, h_masked, torch.full_like(h_masked, _TUBE_MAX_SENTINEL))
        h_max = torch.where(any_valid, h_for_max.amax(dim=1), torch.zeros_like(h_mean))
        tube_emb = torch.cat([h_mean, h_max], dim=-1)

        # 4. Trunk MLP -> raw output logits & Gaussian params
        fused = torch.cat([obs_emb, path_emb, tube_emb], dim=-1)
        return self.trunk(fused)

    def forward_raw(
        self,
        obs_state: torch.Tensor,
        path_waypoints: torch.Tensor,
        obs_tubes: torch.Tensor,
        *,
        xi_contact: torch.Tensor | None = None,
        apply_xi_aug: bool | None = None,
    ) -> torch.Tensor:
        """Compute raw ``(..., raw_output_dim)`` tensor (default ``112-D``)."""
        dtype = self.obs_mean.dtype
        obs = _resolve_obs_input_torch(obs_state, xi_contact, self.use_contact_xi, dtype)
        path = path_waypoints if path_waypoints.dtype == dtype else path_waypoints.to(dtype=dtype)
        tubes = obs_tubes if obs_tubes.dtype == dtype else obs_tubes.to(dtype=dtype)

        lead = tuple(obs.shape[:-1])
        if tuple(path.shape) != (*lead, self.num_waypoints, SAMPLER_WAYPOINT_DIM):
            raise ValueError(
                f"Expected path_waypoints shape {(*lead, self.num_waypoints, SAMPLER_WAYPOINT_DIM)}, "
                f"got {tuple(path.shape)}."
            )
        if tuple(tubes.shape) != (*lead, self.num_obs_slots, SAMPLER_OBS_TUBE_DIM):
            raise ValueError(
                f"Expected obs_tubes shape {(*lead, self.num_obs_slots, SAMPLER_OBS_TUBE_DIM)}, "
                f"got {tuple(tubes.shape)}."
            )

        use_aug = self.training if apply_xi_aug is None else bool(apply_xi_aug)
        if use_aug:
            obs = self.augment_xi(obs)

        if len(lead) == 1:
            if lead[0] == 0:
                return obs.new_empty((0, self.raw_output_dim))
            return self._encode_batch_core(obs, path, tubes)

        bsz = int(math.prod(lead)) if lead else 1
        if bsz == 0:
            return obs.new_empty((*lead, self.raw_output_dim))
        out_b = self._encode_batch_core(
            obs.reshape(bsz, self.obs_dim),
            path.reshape(bsz, self.num_waypoints, SAMPLER_WAYPOINT_DIM),
            tubes.reshape(bsz, self.num_obs_slots, SAMPLER_OBS_TUBE_DIM),
        )
        return out_b.reshape(*lead, self.raw_output_dim)

    def forward(
        self,
        obs_state: torch.Tensor,
        path_waypoints: torch.Tensor,
        obs_tubes: torch.Tensor,
        *,
        xi_contact: torch.Tensor | None = None,
        apply_xi_aug: bool | None = None,
    ) -> torch.Tensor:
        """Forward pass returning flat raw ``(..., raw_output_dim)`` parameters."""
        return self.forward_raw(
            obs_state,
            path_waypoints,
            obs_tubes,
            xi_contact=xi_contact,
            apply_xi_aug=apply_xi_aug,
        )

    def forward_dict(
        self,
        obs_state: torch.Tensor,
        path_waypoints: torch.Tensor,
        obs_tubes: torch.Tensor,
        *,
        xi_contact: torch.Tensor | None = None,
        apply_xi_aug: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning differentiable split distribution parameter dictionary."""
        raw = self.forward_raw(
            obs_state,
            path_waypoints,
            obs_tubes,
            xi_contact=xi_contact,
            apply_xi_aug=apply_xi_aug,
        )
        pi_logits, mu, log_std, stop_logits, first_swing_logit = split_raw_sampler_output_torch(
            raw,
            num_modes=self.num_modes,
            horizon_steps=self.horizon_steps,
            log_std_min=self.log_std_min,
            log_std_max=self.log_std_max,
        )
        return {
            "raw_output": raw,
            "pi_logits": pi_logits,
            "pi_probs": torch.softmax(pi_logits, dim=-1),
            "mu": mu,
            "log_std": log_std,
            "stop_logits": stop_logits,
            "stop_probs": torch.sigmoid(stop_logits[..., 0]),
            "first_swing_logit": first_swing_logit,
            "first_swing_prob": torch.sigmoid(first_swing_logit[..., 0]),
        }

    def predict(
        self,
        obs_state: torch.Tensor,
        path_waypoints: torch.Tensor,
        obs_tubes: torch.Tensor,
        *,
        xi_contact: torch.Tensor | None = None,
        sample: bool = False,
        quantize_duration: bool | None = None,
        project_kinematics: bool = True,
        enforce_u1_lock: bool = True,
        phi: float | torch.Tensor | None = None,
        active_t1: float | torch.Tensor | None = None,
        active_stop1: float | bool | torch.Tensor | None = None,
        first_swing_is_left: bool | torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        stop_threshold: float = 0.5,
    ) -> DecodedSamplerOutputTorch:
        """Inference forward pass (no ``xi`` aug) with hard post-processing constraints."""
        obs = _resolve_obs_input_torch(obs_state, xi_contact, self.use_contact_xi, self.obs_mean.dtype)
        raw = self.forward_raw(obs, path_waypoints, obs_tubes, apply_xi_aug=False)
        q_dur = self.quantize_duration_eval if quantize_duration is None else bool(quantize_duration)
        return decode_sampler_output_torch(
            raw,
            obs,
            sample=sample,
            quantize_duration=q_dur,
            project_kinematics=project_kinematics,
            enforce_u1_lock=enforce_u1_lock,
            phi=phi,
            active_t1=active_t1,
            active_stop1=active_stop1,
            first_swing_is_left=first_swing_is_left,
            generator=generator,
            num_modes=self.num_modes,
            horizon_steps=self.horizon_steps,
            log_std_min=self.log_std_min,
            log_std_max=self.log_std_max,
            stop_threshold=stop_threshold,
        )

    # ------------------------------------------------------------------ metadata & serialization

    def trunk_linear_layers(self) -> list[nn.Linear]:
        """Return ordered ``nn.Linear`` layers of the fusion trunk."""
        return [m for m in self.trunk if isinstance(m, nn.Linear)]

    def get_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable architecture & schema metadata dictionary."""
        return {
            "schema_version": int(self.schema_version),
            "obs_dim": int(self.obs_dim),
            "use_contact_xi": bool(self.use_contact_xi),
            "num_waypoints": int(self.num_waypoints),
            "waypoint_dim": int(SAMPLER_WAYPOINT_DIM),
            "num_obs_slots": int(self.num_obs_slots),
            "obs_tube_dim": int(SAMPLER_OBS_TUBE_DIM),
            "horizon_steps": int(self.horizon_steps),
            "num_modes": int(self.num_modes),
            "cont_param_dim": int(SAMPLER_CONT_PARAM_DIM),
            "raw_output_dim": int(self.raw_output_dim),
            "obs_hidden_dim": int(self.obs_hidden_dim),
            "path_conv_channels": int(self.path_conv_channels),
            "path_conv_kernel": int(self.path_conv_kernel),
            "path_hidden_dim": int(self.path_hidden_dim),
            "tube_hidden_dim": int(self.tube_hidden_dim),
            "trunk_hidden_dims": list(self.trunk_hidden_dims),
            "activation": str(self.activation),
            "dropout": float(self.dropout),
            "log_std_min": float(self.log_std_min),
            "log_std_max": float(self.log_std_max),
            "xi_noise_std": float(self.xi_noise_std),
            "xi_dropout_prob": float(self.xi_dropout_prob),
            "quantize_duration_eval": bool(self.quantize_duration_eval),
            "normalizer_fitted": bool(self.normalizer_fitted.detach().cpu().item()),
            "bounds": _bounds_dict(),
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self.get_metadata()

    def checkpoint_dict(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build CPU-resident checkpoint dictionary."""
        sd_cpu = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        payload: dict[str, Any] = {
            "schema_version": SAMPLER_SCHEMA_VERSION,
            "cfg": asdict(self.cfg),
            "metadata": self.get_metadata(),
            "state_dict": sd_cpu,
        }
        if extra is not None:
            payload["extra"] = extra
        return payload

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        """Save ``.pt`` checkpoint file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint_dict(extra=extra), out_path)
        return out_path

    @classmethod
    def from_checkpoint(
        cls,
        path_or_dict: str | Path | dict[str, Any],
        *,
        map_location: str | torch.device = "cpu",
    ) -> FootstepSamplerNet:
        """Load :class:`FootstepSamplerNet` from a ``.pt`` file path or checkpoint dict."""
        if isinstance(path_or_dict, dict):
            payload = path_or_dict
        elif isinstance(path_or_dict, (str, os.PathLike)):
            payload = torch.load(
                os.fspath(path_or_dict), map_location=map_location, weights_only=False
            )
        else:
            raise TypeError(
                f"Expected checkpoint path or dict, got {type(path_or_dict).__name__}."
            )
        if not isinstance(payload, dict):
            raise TypeError(f"Expected checkpoint dict, got {type(payload).__name__}.")
        if "schema_version" not in payload:
            raise ValueError("Checkpoint missing required 'schema_version'.")
        schema_ver = int(payload["schema_version"])
        if schema_ver != SAMPLER_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported checkpoint schema_version={schema_ver}; "
                f"expected {SAMPLER_SCHEMA_VERSION}."
            )
        if "state_dict" not in payload:
            raise ValueError("Checkpoint missing required 'state_dict'.")

        raw_cfg = payload.get("cfg")
        cfg_obj: FootstepSamplerNetCfg | None = None
        if isinstance(raw_cfg, dict):
            valid_fields = set(FootstepSamplerNetCfg.__dataclass_fields__.keys())
            filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
            cfg_obj = FootstepSamplerNetCfg(**filtered)

        meta = payload.get("metadata") or {}
        if not isinstance(meta, dict):
            raise TypeError(f"Checkpoint 'metadata' must be a dict, got {type(meta).__name__}.")
        if "schema_version" in meta and int(meta["schema_version"]) != SAMPLER_SCHEMA_VERSION:
            raise ValueError(
                f"Checkpoint metadata schema_version={meta['schema_version']} "
                f"!= {SAMPLER_SCHEMA_VERSION}."
            )

        model = cls(
            cfg=cfg_obj,
            num_waypoints=meta.get("num_waypoints"),
            num_obs_slots=meta.get("num_obs_slots"),
            horizon_steps=meta.get("horizon_steps"),
            num_modes=meta.get("num_modes"),
            use_contact_xi=meta.get("use_contact_xi"),
            obs_hidden_dim=meta.get("obs_hidden_dim"),
            path_conv_channels=meta.get("path_conv_channels"),
            path_conv_kernel=meta.get("path_conv_kernel"),
            path_hidden_dim=meta.get("path_hidden_dim"),
            tube_hidden_dim=meta.get("tube_hidden_dim"),
            trunk_hidden_dims=meta.get("trunk_hidden_dims"),
            activation=meta.get("activation"),
            dropout=meta.get("dropout"),
            log_std_min=meta.get("log_std_min"),
            log_std_max=meta.get("log_std_max"),
            xi_noise_std=meta.get("xi_noise_std"),
            xi_dropout_prob=meta.get("xi_dropout_prob"),
            quantize_duration_eval=meta.get("quantize_duration_eval"),
        )
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(map_location)
        model.eval()
        return model

    def _clone_cpu_eval(self) -> FootstepSamplerNet:
        """Return a detached CPU ``eval()`` clone without mutating ``self`` device or mode."""
        clone = FootstepSamplerNet(cfg=self.cfg)
        clone.load_state_dict(
            {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}, strict=True
        )
        clone.eval()
        return clone

    def to_numpy(self) -> NumpyFootstepSampler:
        """Convert weights, normalizer, and metadata to pure-NumPy :class:`NumpyFootstepSampler`."""
        trunk_linears = self.trunk_linear_layers()
        return NumpyFootstepSampler(
            obs_mean=self.obs_mean.detach().cpu().numpy().astype(np.float32, copy=True),
            obs_std=self.obs_std.detach().cpu().numpy().astype(np.float32, copy=True),
            obs_enc_w=self.obs_fc.weight.detach().cpu().numpy().astype(np.float32, copy=True),
            obs_enc_b=self.obs_fc.bias.detach().cpu().numpy().astype(np.float32, copy=True),
            path_conv_w=self.path_conv.weight.detach().cpu().numpy().astype(np.float32, copy=True),
            path_conv_b=self.path_conv.bias.detach().cpu().numpy().astype(np.float32, copy=True),
            path_fc_w=self.path_fc.weight.detach().cpu().numpy().astype(np.float32, copy=True),
            path_fc_b=self.path_fc.bias.detach().cpu().numpy().astype(np.float32, copy=True),
            tube_fc1_w=self.tube_fc1.weight.detach().cpu().numpy().astype(np.float32, copy=True),
            tube_fc1_b=self.tube_fc1.bias.detach().cpu().numpy().astype(np.float32, copy=True),
            tube_fc2_w=self.tube_fc2.weight.detach().cpu().numpy().astype(np.float32, copy=True),
            tube_fc2_b=self.tube_fc2.bias.detach().cpu().numpy().astype(np.float32, copy=True),
            trunk_weights=[
                layer.weight.detach().cpu().numpy().astype(np.float32, copy=True)
                for layer in trunk_linears
            ],
            trunk_biases=[
                layer.bias.detach().cpu().numpy().astype(np.float32, copy=True)
                for layer in trunk_linears
            ],
            use_contact_xi=self.use_contact_xi,
            num_waypoints=self.num_waypoints,
            num_obs_slots=self.num_obs_slots,
            horizon_steps=self.horizon_steps,
            num_modes=self.num_modes,
            activation=self.activation,
            log_std_min=self.log_std_min,
            log_std_max=self.log_std_max,
            quantize_duration_eval=self.quantize_duration_eval,
            metadata=self.get_metadata(),
        )


# ---------------------------------------------------------------------------
# ONNX (IR <= 9, opset 17) & Pure-NumPy Export Utilities
# ---------------------------------------------------------------------------


class _FootstepSamplerOnnxExportWrapper(nn.Module):
    """Thin 3-input ``(obs_state, path_waypoints, obs_tubes) -> raw_output`` ONNX export wrapper."""

    def __init__(self, model: FootstepSamplerNet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        obs_state: torch.Tensor,
        path_waypoints: torch.Tensor,
        obs_tubes: torch.Tensor,
    ) -> torch.Tensor:
        return self.model._encode_batch_core(obs_state, path_waypoints, obs_tubes)


def _make_verification_inputs(
    model: FootstepSamplerNet,
    batch_size: int,
    seed: int,
    *,
    obs_mean: np.ndarray | torch.Tensor | None = None,
    obs_std: np.ndarray | torch.Tensor | None = None,
    include_nonfinite_invalid_slots: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic ``(obs, path, tubes)`` covering valid, mixed, and dirty invalid slots.

    Samples ``obs`` in-distribution around ``obs_mean + obs_std * N(0, 0.5)`` (defaulting to
    ``model.obs_mean`` / ``model.obs_std``) so fitted models with tight near-constant unit-vector
    columns (e.g. ``proj_grav_z`` or ``cos_psi_pel`` with ``std ~ 1e-3``) stay well-scaled in
    standardized space instead of hitting extreme sigma outliers. When ``obs_mean == 0`` and
    ``obs_std == 1`` across all dims, populates realistic one-hot ``e_mode`` and unit-circle
    ``timing`` on ``[0:6]``.
    """
    bsz = max(1, int(batch_size))
    rng = np.random.default_rng(int(seed))
    raw_mean = model.obs_mean if obs_mean is None else obs_mean
    raw_std = model.obs_std if obs_std is None else obs_std
    mean_np = (
        raw_mean.detach().cpu().numpy().astype(np.float64, copy=False)
        if isinstance(raw_mean, torch.Tensor)
        else np.asarray(raw_mean, dtype=np.float64)
    )
    std_np = (
        raw_std.detach().cpu().numpy().astype(np.float64, copy=False)
        if isinstance(raw_std, torch.Tensor)
        else np.asarray(raw_std, dtype=np.float64)
    )
    if mean_np.shape != (model.obs_dim,) or std_np.shape != (model.obs_dim,):
        raise ValueError(
            f"Expected obs_mean/obs_std shape ({model.obs_dim},), "
            f"got {mean_np.shape} and {std_np.shape}."
        )
    std_safe = np.maximum(std_np, 1.0e-6)
    z_obs = rng.standard_normal((bsz, model.obs_dim)) * 0.5
    obs = (mean_np[None, :] + std_safe[None, :] * z_obs).astype(np.float32)

    if bool(np.all(mean_np == 0.0) and np.all(std_safe == 1.0)):
        # Realistic one-hot e_mode and unit-circle timing for default unfitted 0/1 normalizer.
        obs[:, :3] = 0.0
        for i in range(bsz):
            m_i = i % 3
            obs[i, m_i] = 1.0
            phi_i = 1.0 if m_i == MODE_DS_STOP else float(rng.uniform(0.0, 0.95))
            obs[i, 3] = math.sin(math.pi * phi_i)
            obs[i, 4] = math.cos(math.pi * phi_i)
            obs[i, 5] = 0.0 if m_i == MODE_DS_STOP else (1.0 - phi_i) * 0.42

    path = (rng.standard_normal((bsz, model.num_waypoints, SAMPLER_WAYPOINT_DIM)) * 0.6).astype(
        np.float32
    )
    tubes = (rng.standard_normal((bsz, model.num_obs_slots, SAMPLER_OBS_TUBE_DIM)) * 0.5).astype(
        np.float32
    )
    tubes[:, :, 6] = 1.0

    # Populate diverse obstacle validity patterns with extreme/non-finite garbage in invalid slots.
    for i in range(bsz):
        if i % 3 == 0:
            # All invalid
            invalid_mask = np.ones(model.num_obs_slots, dtype=bool)
        elif i % 3 == 1:
            # Half valid, half invalid
            n_val = max(1, model.num_obs_slots // 2)
            invalid_mask = np.arange(model.num_obs_slots) >= n_val
        else:
            # All valid
            invalid_mask = np.zeros(model.num_obs_slots, dtype=bool)

        if np.any(invalid_mask):
            tubes[i, invalid_mask, 6] = 0.0
            inv_idx = np.flatnonzero(invalid_mask)
            for j, slot in enumerate(inv_idx):
                if include_nonfinite_invalid_slots and j % 4 == 0:
                    tubes[i, slot, :6] = np.nan
                elif include_nonfinite_invalid_slots and j % 4 == 1:
                    tubes[i, slot, :6] = np.inf
                elif include_nonfinite_invalid_slots and j % 4 == 2:
                    tubes[i, slot, :6] = -np.inf
                else:
                    tubes[i, slot, :6] = np.float32(1.0e6 if (i + j) % 2 == 0 else -1.0e6)

    return obs, path, tubes


def _import_ort(allow_reference_fallback: bool = True) -> Any:
    try:
        import onnxruntime as ort

        return ort
    except ImportError:
        overlay = os.environ.get("SM_ORT_OVERLAY")
        if overlay and overlay not in sys.path:
            sys.path.append(overlay)
        if overlay:
            import onnxruntime as ort

            return ort
        if allow_reference_fallback:
            return None
        raise


def run_onnx_footstep_sampler(
    onnx_path: str | Path,
    obs_state_np: np.ndarray,
    path_waypoints_np: np.ndarray,
    obs_tubes_np: np.ndarray,
    *,
    allow_reference_fallback: bool = True,
) -> tuple[np.ndarray, str]:
    """Run exported ``FootstepSamplerNet`` ONNX model on batched float32 NumPy inputs.

    Uses ``onnxruntime`` (``CPUExecutionProvider``) when installed (or via ``SM_ORT_OVERLAY``),
    falling back to ``onnx.reference.ReferenceEvaluator`` when ``allow_reference_fallback=True``.
    """
    src = Path(onnx_path)
    obs = np.ascontiguousarray(obs_state_np, dtype=np.float32)
    path = np.ascontiguousarray(path_waypoints_np, dtype=np.float32)
    tubes = np.ascontiguousarray(obs_tubes_np, dtype=np.float32)
    if obs.ndim != 2 or path.ndim != 3 or tubes.ndim != 3:
        raise ValueError(
            f"Expected batched shapes (B, obs_dim), (B, N, 6), (B, M, 7); "
            f"got {obs.shape}, {path.shape}, {tubes.shape}."
        )
    if not (obs.shape[0] == path.shape[0] == tubes.shape[0]):
        raise ValueError(
            f"Batch size mismatch: obs={obs.shape[0]}, path={path.shape[0]}, tubes={tubes.shape[0]}."
        )

    ort = _import_ort(allow_reference_fallback=allow_reference_fallback)
    if ort is not None:
        sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
        in_names = [inp.name for inp in sess.get_inputs()]
        out_name = sess.get_outputs()[0].name
        feed = {in_names[0]: obs, in_names[1]: path, in_names[2]: tubes}
        out = sess.run([out_name], feed)[0]
        return np.asarray(out, dtype=np.float32), "onnxruntime"

    import onnx as onnx_lib
    from onnx.reference import ReferenceEvaluator

    m = onnx_lib.load(str(src))
    in_names = [inp.name for inp in m.graph.input]
    out_name = m.graph.output[0].name
    ev = ReferenceEvaluator(m)
    feed = {in_names[0]: obs, in_names[1]: path, in_names[2]: tubes}
    out = ev.run([out_name], feed)[0]
    return np.asarray(out, dtype=np.float32), "onnx.reference"


def export_footstep_sampler_onnx(
    model: FootstepSamplerNet,
    out_path: str | Path,
    *,
    opset: int = 17,
    max_ir_version: int = 9,
    verify: bool = True,
    n_verify: int = 16,
    atol: float = 1.0e-5,
    seed: int = 0,
    allow_reference_fallback: bool = True,
) -> dict[str, Any]:
    """Export ``FootstepSamplerNet`` to standalone ONNX (``IR <= 9``, zero external data).

    Signature: ``(obs_state(batch, obs_dim), path_waypoints(batch, N, 6), obs_tubes(batch, M, 7))
    -> raw_output(batch, raw_output_dim)``. Does not mutate caller ``model`` device or mode.
    """
    import onnx as onnx_lib

    if int(max_ir_version) < 1:
        raise ValueError(f"max_ir_version must be >= 1, got {max_ir_version}.")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = model._clone_cpu_eval()
    wrapper = _FootstepSamplerOnnxExportWrapper(cpu_model).eval()

    # Use B=2 example so dynamic batch dimension is never specialized to B=1.
    ex_obs = torch.zeros(2, cpu_model.obs_dim, dtype=torch.float32)
    ex_path = torch.zeros(2, cpu_model.num_waypoints, SAMPLER_WAYPOINT_DIM, dtype=torch.float32)
    ex_tubes = torch.zeros(2, cpu_model.num_obs_slots, SAMPLER_OBS_TUBE_DIM, dtype=torch.float32)
    batch_dim = torch.export.Dim("batch", min=1)

    with torch.no_grad():
        prog = torch.onnx.export(
            wrapper,
            (ex_obs, ex_path, ex_tubes),
            dynamo=True,
            input_names=["obs_state", "path_waypoints", "obs_tubes"],
            output_names=["raw_output"],
            dynamic_shapes={
                "obs_state": {0: batch_dim},
                "path_waypoints": {0: batch_dim},
                "obs_tubes": {0: batch_dim},
            },
            opset_version=int(opset),
            external_data=False,
            verify=False,
        )
        assert prog is not None
        prog.save(str(out), external_data=False)

    m = onnx_lib.load(str(out))
    meta = cpu_model.get_metadata()
    props = {
        "schema_version": str(meta["schema_version"]),
        "obs_dim": str(meta["obs_dim"]),
        "use_contact_xi": str(meta["use_contact_xi"]),
        "num_waypoints": str(meta["num_waypoints"]),
        "num_obs_slots": str(meta["num_obs_slots"]),
        "horizon_steps": str(meta["horizon_steps"]),
        "num_modes": str(meta["num_modes"]),
        "raw_output_dim": str(meta["raw_output_dim"]),
        "activation": str(meta["activation"]),
        "metadata_json": json.dumps(meta, sort_keys=True),
    }
    del m.metadata_props[:]
    for k, v in props.items():
        entry = m.metadata_props.add()
        entry.key = k
        entry.value = v

    m.ir_version = min(m.ir_version, int(max_ir_version))
    onnx_lib.save(m, str(out))
    m = onnx_lib.load(str(out))
    onnx_lib.checker.check_model(m)

    if any(t.data_location == onnx_lib.TensorProto.EXTERNAL for t in m.graph.initializer):
        raise RuntimeError(f"Exported ONNX model {out} unexpectedly contains external data.")
    sidecar = Path(f"{out}.data")
    if sidecar.exists():
        raise RuntimeError(f"Exported ONNX model {out} unexpectedly wrote sidecar file {sidecar}.")
    if m.ir_version > int(max_ir_version):
        raise RuntimeError(
            f"Exported ONNX model {out} has ir_version={m.ir_version} > {max_ir_version}."
        )

    if len(m.graph.input) != 3 or len(m.graph.output) != 1:
        raise RuntimeError(
            f"Unexpected ONNX IO counts: inputs={len(m.graph.input)}, outputs={len(m.graph.output)}."
        )
    expected_tail = [
        (cpu_model.obs_dim,),
        (cpu_model.num_waypoints, SAMPLER_WAYPOINT_DIM),
        (cpu_model.num_obs_slots, SAMPLER_OBS_TUBE_DIM),
    ]
    for inp, tail in zip(m.graph.input, expected_tail, strict=True):
        dims = inp.type.tensor_type.shape.dim
        if len(dims) != 1 + len(tail) or tuple(d.dim_value for d in dims[1:]) != tail:
            raise RuntimeError(
                f"Unexpected ONNX input {inp.name} shape: "
                f"{[d.dim_value or d.dim_param for d in dims]}."
            )
    out_dims = m.graph.output[0].type.tensor_type.shape.dim
    if len(out_dims) != 2 or out_dims[1].dim_value != cpu_model.raw_output_dim:
        raise RuntimeError(
            f"Unexpected ONNX output shape: {[d.dim_value or d.dim_param for d in out_dims]}."
        )

    actual_opset = int(m.opset_import[0].version) if m.opset_import else int(opset)
    backend = "unverified"
    max_abs_diff = 0.0
    if verify:
        batch_sizes = sorted({1, 3, max(8, int(n_verify))})
        for idx, bsz in enumerate(batch_sizes):
            obs_v, path_v, tubes_v = _make_verification_inputs(
                cpu_model,
                bsz,
                seed=int(seed) + idx,
                obs_mean=cpu_model.obs_mean,
                obs_std=cpu_model.obs_std,
                include_nonfinite_invalid_slots=True,
            )
            with torch.no_grad():
                ref = cpu_model.forward_raw(
                    torch.from_numpy(obs_v),
                    torch.from_numpy(path_v),
                    torch.from_numpy(tubes_v),
                    apply_xi_aug=False,
                ).numpy()
            got, backend = run_onnx_footstep_sampler(
                out, obs_v, path_v, tubes_v, allow_reference_fallback=allow_reference_fallback
            )
            if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(got))):
                raise AssertionError(
                    f"Non-finite output during ONNX verification (B={bsz}, backend={backend})."
                )
            diff = float(np.abs(got - ref).max())
            max_abs_diff = max(max_abs_diff, diff)
        if not math.isfinite(max_abs_diff) or max_abs_diff >= float(atol):
            raise AssertionError(
                f"ONNX export alignment failed for {out} (backend={backend}): "
                f"max_abs_diff={max_abs_diff:.3e} >= atol={atol:.3e}."
            )

    return {
        "path": str(out),
        "bytes": int(out.stat().st_size),
        "ir_version": int(m.ir_version),
        "opset": actual_opset,
        "backend": backend,
        "max_abs_diff": float(max_abs_diff),
        "n_verify": int(max(8, int(n_verify))) if verify else 0,
    }


def export_footstep_sampler_numpy(
    model: FootstepSamplerNet,
    out_path: str | Path | None = None,
    *,
    verify: bool = True,
    n_verify: int = 16,
    atol: float = 1.0e-5,
    seed: int = 0,
) -> tuple[NumpyFootstepSampler, float]:
    """Export ``FootstepSamplerNet`` to pure-NumPy :class:`NumpyFootstepSampler` (and optional ``.npz``).

    When ``out_path`` is provided, reloads the serialized ``.npz`` via
    :meth:`NumpyFootstepSampler.load` before verifying parity across unbatched ``1-D`` and
    ``B in {1, 3, max(16, n_verify)}`` including ``valid_mask=0`` slots with ``±1e6/nan/inf``.
    Returns ``(np_sampler, max_abs_diff)``.
    """
    cpu_model = model._clone_cpu_eval()
    np_sampler = cpu_model.to_numpy()
    if out_path is not None:
        saved = np_sampler.save_npz(out_path)
        np_sampler = NumpyFootstepSampler.load(saved)

    max_abs_diff = 0.0
    if verify:
        for idx, bsz in enumerate((1, 3, max(16, int(n_verify)))):
            obs_v, path_v, tubes_v = _make_verification_inputs(
                cpu_model,
                bsz,
                seed=int(seed) + idx,
                obs_mean=cpu_model.obs_mean,
                obs_std=cpu_model.obs_std,
                include_nonfinite_invalid_slots=True,
            )
            with torch.no_grad():
                ref = cpu_model.forward_raw(
                    torch.from_numpy(obs_v),
                    torch.from_numpy(path_v),
                    torch.from_numpy(tubes_v),
                    apply_xi_aug=False,
                ).numpy()
            got = np_sampler.forward_raw(obs_v, path_v, tubes_v)
            if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(got))):
                raise AssertionError(f"Non-finite output during NumPy verification (B={bsz}).")
            max_abs_diff = max(max_abs_diff, float(np.abs(got - ref).max()))
            if bsz == 3:
                # Also verify unbatched single-sample path for all 3 validity patterns (empty/mixed/full).
                for r in range(3):
                    got_1d = np_sampler.forward_raw(obs_v[r], path_v[r], tubes_v[r])
                    if not np.all(np.isfinite(got_1d)):
                        raise AssertionError(f"Non-finite unbatched NumPy output (row={r}).")
                    max_abs_diff = max(max_abs_diff, float(np.abs(got_1d - ref[r]).max()))
        if not math.isfinite(max_abs_diff) or max_abs_diff >= float(atol):
            raise AssertionError(
                f"NumPy export alignment failed: max_abs_diff={max_abs_diff:.3e} >= atol={atol:.3e}."
            )
    return np_sampler, float(max_abs_diff)


__all__ = [
    "SAMPLER_ACTIVE_U1_SLICE",
    "SAMPLER_ANG_VEL_SLICE",
    "SAMPLER_CONTACT_XI_DIM",
    "SAMPLER_CONT_HALF",
    "SAMPLER_CONT_LOWER",
    "SAMPLER_CONT_MID",
    "SAMPLER_CONT_PARAMS_SLICE",
    "SAMPLER_CONT_PARAM_DIM",
    "SAMPLER_CONT_UPPER",
    "SAMPLER_DECODED_STEP_SE2_DIM",
    "SAMPLER_DEFAULT_LOG_STD_MAX",
    "SAMPLER_DEFAULT_LOG_STD_MIN",
    "SAMPLER_DEFAULT_NUM_OBS_SLOTS",
    "SAMPLER_DEFAULT_NUM_WAYPOINTS",
    "SAMPLER_EMODE_SLICE",
    "SAMPLER_FIRST_SWING_LOGIT_SLICE",
    "SAMPLER_HORIZON_STEPS",
    "SAMPLER_NUM_MODES",
    "SAMPLER_OBS_STATE_DIM",
    "SAMPLER_OBS_STATE_WITH_XI_DIM",
    "SAMPLER_OBS_TUBE_DIM",
    "SAMPLER_OBS_TUBE_FEAT_DIM",
    "SAMPLER_OBS_TUBE_VALID_IDX",
    "SAMPLER_PEL_POSE_SLICE",
    "SAMPLER_PI_LOGITS_SLICE",
    "SAMPLER_PROJ_GRAV_SLICE",
    "SAMPLER_RAW_OUTPUT_DIM",
    "SAMPLER_SCHEMA_VERSION",
    "SAMPLER_STEP_DT",
    "SAMPLER_STOP_LOGITS_SLICE",
    "SAMPLER_SUPPORTED_ACTIVATIONS",
    "SAMPLER_SW_POSE_SLICE",
    "SAMPLER_SW_VEL_SLICE",
    "SAMPLER_TIMING_SLICE",
    "SAMPLER_T_TICK_MAX",
    "SAMPLER_T_TICK_MIN",
    "SAMPLER_V_COM_SLICE",
    "SAMPLER_WAYPOINT_DIM",
    "SAMPLER_XI_CONTACT_SLICE",
    "SAMPLER_XI_DCM_SLICE",
    "DecodedSamplerOutput",
    "DecodedSamplerOutputTorch",
    "FootstepSamplerNet",
    "FootstepSamplerNetCfg",
    "NumpyFootstepSampler",
    "compute_sampler_raw_output_dim",
    "compute_swing_sign_schedule_torch",
    "decode_sampler_output_torch",
    "encode_sampler_mode_to_g_step_torch",
    "export_footstep_sampler_numpy",
    "export_footstep_sampler_onnx",
    "extract_landability_obs_core_torch",
    "infer_mode_from_emode_torch",
    "infer_phi_from_timing_torch",
    "pack_sampler_obs_state_torch",
    "physical_to_pretanh_torch",
    "pretanh_to_physical_torch",
    "project_steps_kinematics_torch",
    "quantize_step_duration_torch",
    "run_onnx_footstep_sampler",
    "split_raw_sampler_output_torch",
]
