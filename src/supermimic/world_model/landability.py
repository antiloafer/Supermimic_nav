"""Standalone, onboard-observable ``LandabilityHead`` (Decisions C1–C4, D2, E1).

Pure PyTorch + NumPy implementation with **zero ``mjlab`` and zero ``mujoco`` imports**.
Decoupled from the task-agnostic ``170-D DynamicsMLP`` and ``FootContactHead`` so training
gradients never perturb the warm-started world-model dynamics backbone.

Exports both:
  * **ONNX (IR <= 9)** with dynamic batch axis ``(batch, 71) -> (batch, 8)`` and zero external data
    (aligned with ``supermimic.deploy.export``).
  * **Pure-NumPy ``.npz``** via :class:`supermimic.planner.landability_np.NumpyLandabilityHead`
    (zero ``torch`` runtime dependency).
"""

from __future__ import annotations

import hashlib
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
import torch.nn.functional as F
from torch import nn

from supermimic.data.step_outcome_buffer import (
    CONTACT_XI_DIM,
    DEFAULT_STEP_OUTCOME_THRESHOLDS,
    LABEL_SOURCE_REAL_SIM,
    LANDABILITY_INPUT_DIM,
    LANDABILITY_MARGIN_DIM,
    LEG_JOINT_DIM,
    OBS_STATE_CORE_DIM,
    STEP_QUERY_DIM,
    StepOutcomeThresholds,
)
from supermimic.planner.landability_np import (
    LANDABILITY_BASE_STATE_DIM,
    LANDABILITY_CONT_MARGIN_DIM,
    LANDABILITY_CONT_MARGIN_NAMES,
    LANDABILITY_CONTACT_XI_DIM,
    LANDABILITY_DQ_LEGS_SLICE,
    LANDABILITY_HAS_U2_IDX,
    LANDABILITY_LABEL_SOURCE_REAL_SIM,
    LANDABILITY_LEG_JOINT_DIM,
    LANDABILITY_MARGIN_NAMES,
    LANDABILITY_OBS_CORE_DIM,
    LANDABILITY_OBS_CORE_SLICE,
    LANDABILITY_OUTPUT_DIM,
    LANDABILITY_Q_LEGS_SLICE,
    LANDABILITY_QUERY_DIM,
    LANDABILITY_QUERY_SLICE,
    LANDABILITY_SCHEMA_VERSION,
    LANDABILITY_STOP1_IDX,
    LANDABILITY_STOP2_IDX,
    LANDABILITY_SUPPORTED_ACTIVATIONS,
    LANDABILITY_T1_IDX,
    LANDABILITY_U1_SLICE,
    LANDABILITY_U2_SLICE,
    LANDABILITY_XI_CONTACT_SLICE,
    NumpyLandabilityHead,
    compute_step_grid_valid_mask_np,
    infer_swing_sign_y_from_emode_np,
)
from supermimic.planner.landability_np import (
    LANDABILITY_INPUT_DIM as _NP_LANDABILITY_INPUT_DIM,
)
from supermimic.planner.landability_np import (
    LANDABILITY_MARGIN_DIM as _NP_LANDABILITY_MARGIN_DIM,
)

# Assert compile-time parity between data/step_outcome_buffer.py and planner/landability_np.py.
assert OBS_STATE_CORE_DIM == LANDABILITY_OBS_CORE_DIM == 29
assert LEG_JOINT_DIM == LANDABILITY_LEG_JOINT_DIM == 12
assert CONTACT_XI_DIM == LANDABILITY_CONTACT_XI_DIM == 6
assert STEP_QUERY_DIM == LANDABILITY_QUERY_DIM == 12
assert OBS_STATE_CORE_DIM + 2 * LEG_JOINT_DIM + CONTACT_XI_DIM == LANDABILITY_BASE_STATE_DIM == 59
assert LANDABILITY_INPUT_DIM == _NP_LANDABILITY_INPUT_DIM == 71
assert LANDABILITY_MARGIN_DIM == _NP_LANDABILITY_MARGIN_DIM == 7
assert LABEL_SOURCE_REAL_SIM == LANDABILITY_LABEL_SOURCE_REAL_SIM == "real_sim"

_SOFTPLUS_THRESHOLD: float = 20.0
_MIN_TEMPERATURE: float = 1.0e-3


# ---------------------------------------------------------------------------
# Configuration Dataclass (re-exported by supermimic.config without mjlab)
# ---------------------------------------------------------------------------


@dataclass
class LandabilityCfg:
    """Configuration for standalone ``LandabilityHead`` model, training, calibration & collection."""

    hidden_dims: tuple[int, ...] = (128, 128)
    activation: str = "silu"
    dropout: float = 0.0
    softplus_beta: float = 1.0
    xi_noise_std: float = 0.05
    xi_dropout_prob: float = 0.15
    w_feasible_bce: float = 1.0
    w_margin_huber: float = 1.0
    margin_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    margin_huber_beta: float = 0.1
    w_fall_bce: float = 1.0
    auto_pos_weight: bool = True
    pos_weight_max: float = 10.0
    lr: float = 1.0e-3
    min_lr_ratio: float = 0.05
    weight_decay: float = 1.0e-4
    grad_clip: float = 1.0
    batch_size: int = 512
    epochs: int = 30
    val_fraction: float = 0.15
    seed: int = 42
    exclude_pushed: bool = True
    include_mid_swing: bool = True
    calibrate_temperature: bool = True
    ece_num_bins: int = 15
    high_risk_tilt_deg: float = 20.0
    decision_threshold: float = 0.5
    gate_auroc_min: float = 0.88
    gate_ece_max: float = 0.05
    gate_high_risk_fpr_max: float = 0.05
    buffer_capacity: int = 262144
    boundary_explore_ratio: float = 0.20
    collect_step_scale: float = 1.0
    collect_boundary_step_scale: float = 1.0
    collect_retarget_prob: float = 0.25

    def __post_init__(self) -> None:
        self.hidden_dims = tuple(int(h) for h in self.hidden_dims)
        if any(h < 1 for h in self.hidden_dims):
            raise ValueError(f"hidden_dims entries must be >= 1, got {self.hidden_dims}.")
        self.activation = str(self.activation).lower()
        if self.activation not in LANDABILITY_SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {LANDABILITY_SUPPORTED_ACTIVATIONS}, "
                f"got {self.activation!r}."
            )
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}.")
        if not (math.isfinite(float(self.softplus_beta)) and float(self.softplus_beta) > 0.0):
            raise ValueError(f"softplus_beta must be finite and > 0, got {self.softplus_beta}.")
        if not (math.isfinite(float(self.xi_noise_std)) and float(self.xi_noise_std) >= 0.0):
            raise ValueError(f"xi_noise_std must be finite and >= 0, got {self.xi_noise_std}.")
        if not (0.0 <= float(self.xi_dropout_prob) <= 1.0):
            raise ValueError(f"xi_dropout_prob must be in [0, 1], got {self.xi_dropout_prob}.")
        for w_name in ("w_feasible_bce", "w_margin_huber", "w_fall_bce"):
            val = float(getattr(self, w_name))
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{w_name} must be finite and >= 0, got {val}.")
        self.margin_weights = tuple(float(w) for w in self.margin_weights)
        if len(self.margin_weights) != LANDABILITY_CONT_MARGIN_DIM or any(
            (not math.isfinite(w)) or w < 0.0 for w in self.margin_weights
        ):
            raise ValueError(
                f"margin_weights must be {LANDABILITY_CONT_MARGIN_DIM} finite non-negative floats, "
                f"got {self.margin_weights}."
            )
        if not (math.isfinite(float(self.margin_huber_beta)) and float(self.margin_huber_beta) > 0.0):
            raise ValueError(
                f"margin_huber_beta must be finite and > 0, got {self.margin_huber_beta}."
            )
        if not (math.isfinite(float(self.pos_weight_max)) and float(self.pos_weight_max) >= 1.0):
            raise ValueError(f"pos_weight_max must be finite and >= 1, got {self.pos_weight_max}.")
        if not (math.isfinite(float(self.lr)) and float(self.lr) > 0.0):
            raise ValueError(f"lr must be finite and > 0, got {self.lr}.")
        if not (0.0 <= float(self.min_lr_ratio) <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}.")
        if not (math.isfinite(float(self.weight_decay)) and float(self.weight_decay) >= 0.0):
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay}.")
        if not (math.isfinite(float(self.grad_clip)) and float(self.grad_clip) >= 0.0):
            raise ValueError(f"grad_clip must be finite and >= 0, got {self.grad_clip}.")
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if int(self.epochs) < 0:
            raise ValueError(f"epochs must be >= 0, got {self.epochs}.")
        if not (0.0 <= float(self.val_fraction) < 1.0):
            raise ValueError(f"val_fraction must be in [0, 1), got {self.val_fraction}.")
        if int(self.ece_num_bins) < 1:
            raise ValueError(f"ece_num_bins must be >= 1, got {self.ece_num_bins}.")
        if not (
            math.isfinite(float(self.high_risk_tilt_deg)) and float(self.high_risk_tilt_deg) > 0.0
        ):
            raise ValueError(
                f"high_risk_tilt_deg must be finite and > 0, got {self.high_risk_tilt_deg}."
            )
        if not (0.0 <= float(self.decision_threshold) <= 1.0):
            raise ValueError(
                f"decision_threshold must be in [0, 1], got {self.decision_threshold}."
            )
        for g_name in ("gate_auroc_min", "gate_ece_max", "gate_high_risk_fpr_max"):
            gv = float(getattr(self, g_name))
            if not (0.0 <= gv <= 1.0):
                raise ValueError(f"{g_name} must be in [0, 1], got {gv}.")
        if int(self.buffer_capacity) < 1:
            raise ValueError(f"buffer_capacity must be >= 1, got {self.buffer_capacity}.")
        if not (0.0 <= float(self.boundary_explore_ratio) <= 1.0):
            raise ValueError(
                f"boundary_explore_ratio must be in [0, 1], got {self.boundary_explore_ratio}."
            )
        if not (
            math.isfinite(float(self.collect_step_scale)) and float(self.collect_step_scale) >= 0.0
        ):
            raise ValueError(
                f"collect_step_scale must be finite and >= 0, got {self.collect_step_scale}."
            )
        if not (
            math.isfinite(float(self.collect_boundary_step_scale))
            and float(self.collect_boundary_step_scale) >= 0.0
        ):
            raise ValueError(
                "collect_boundary_step_scale must be finite and >= 0, "
                f"got {self.collect_boundary_step_scale}."
            )
        if not (0.0 <= float(self.collect_retarget_prob) <= 1.0):
            raise ValueError(
                f"collect_retarget_prob must be in [0, 1], got {self.collect_retarget_prob}."
            )


# ---------------------------------------------------------------------------
# Structured Output & Input Packing Helpers
# ---------------------------------------------------------------------------


@dataclass
class LandabilityOutput:
    """Structured forward output of :class:`LandabilityHead`."""

    feasible_logit: torch.Tensor  # (...,)
    feasible_prob: torch.Tensor  # (...,) = sigmoid(feasible_logit / temperature)
    raw_margins_6: torch.Tensor  # (..., 6) pre-softplus margins
    margins_6: torch.Tensor  # (..., 6) non-negative margins via softplus
    p_fall_logit: torch.Tensor  # (...,)
    p_fall: torch.Tensor  # (...,) = sigmoid(p_fall_logit)
    margins: torch.Tensor  # (..., 7) = [margins_6, p_fall]
    predictions: torch.Tensor  # (..., 8) = [feasible_prob, margins_6, p_fall]
    raw_output: torch.Tensor  # (..., 8) = [feasible_logit, raw_margins_6, p_fall_logit]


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
        f"Unsupported activation {name!r}; expected one of {LANDABILITY_SUPPORTED_ACTIVATIONS}."
    )


def _coerce_thresholds(
    thresholds: StepOutcomeThresholds | dict[str, Any] | None,
) -> StepOutcomeThresholds:
    if thresholds is None:
        return DEFAULT_STEP_OUTCOME_THRESHOLDS
    if isinstance(thresholds, StepOutcomeThresholds):
        return thresholds
    if isinstance(thresholds, dict):
        return StepOutcomeThresholds.from_dict(thresholds)
    raise TypeError(
        f"thresholds must be StepOutcomeThresholds, dict, or None, got {type(thresholds).__name__}."
    )


def _check_label_source(label_source: str, context: str = "LandabilityHead") -> str:
    src = str(label_source)
    if src != LABEL_SOURCE_REAL_SIM:
        raise ValueError(
            f"{context} forbids non-{LABEL_SOURCE_REAL_SIM!r} labels "
            f"(Decision C3 prohibits WM counterfactual labels), got {label_source!r}."
        )
    return src


def compute_file_sha256(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """Compute lowercase SHA-256 hex digest of a file (e.g. ``policy_ckpt_sha``)."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Cannot compute SHA-256; file not found: {src}")
    h = hashlib.sha256()
    with src.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def pack_base_state(
    obs_state_core: torch.Tensor,
    q_legs: torch.Tensor,
    dq_legs: torch.Tensor,
    xi_hat: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack ``(obs_state_core(29), q_legs(12), dq_legs(12), xi_hat(6))`` into ``(..., 59)``."""
    if obs_state_core.shape[-1] != OBS_STATE_CORE_DIM:
        raise ValueError(
            f"Expected obs_state_core trailing dim {OBS_STATE_CORE_DIM}, "
            f"got {tuple(obs_state_core.shape)}."
        )
    if q_legs.shape[-1] != LEG_JOINT_DIM:
        raise ValueError(
            f"Expected q_legs trailing dim {LEG_JOINT_DIM}, got {tuple(q_legs.shape)}."
        )
    if dq_legs.shape[-1] != LEG_JOINT_DIM:
        raise ValueError(
            f"Expected dq_legs trailing dim {LEG_JOINT_DIM}, got {tuple(dq_legs.shape)}."
        )
    dev = obs_state_core.device
    dtype = torch.float32
    core = obs_state_core.to(device=dev, dtype=dtype)
    ql = q_legs.to(device=dev, dtype=dtype)
    dql = dq_legs.to(device=dev, dtype=dtype)
    if xi_hat is None:
        lead = torch.broadcast_shapes(core.shape[:-1], ql.shape[:-1], dql.shape[:-1])
        xi = torch.zeros((*lead, CONTACT_XI_DIM), device=dev, dtype=dtype)
    else:
        if xi_hat.shape[-1] != CONTACT_XI_DIM:
            raise ValueError(
                f"Expected xi_hat trailing dim {CONTACT_XI_DIM}, got {tuple(xi_hat.shape)}."
            )
        xi = xi_hat.to(device=dev, dtype=dtype)
        lead = torch.broadcast_shapes(
            core.shape[:-1], ql.shape[:-1], dql.shape[:-1], xi.shape[:-1]
        )
    return torch.cat(
        [
            core.expand(*lead, OBS_STATE_CORE_DIM),
            ql.expand(*lead, LEG_JOINT_DIM),
            dql.expand(*lead, LEG_JOINT_DIM),
            xi.expand(*lead, CONTACT_XI_DIM),
        ],
        dim=-1,
    )


def build_step_query(
    dx_1: float | torch.Tensor,
    dy_1: float | torch.Tensor,
    dpsi_1: float | torch.Tensor = 0.0,
    T_1: float | torch.Tensor = 0.42,
    *,
    stop_1: float | bool | torch.Tensor = 0.0,
    u2: torch.Tensor | Sequence[float] | np.ndarray | None = None,
    stop_2: float | bool | torch.Tensor = 1.0,
    has_u2: float | bool | torch.Tensor = False,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build differentiable canonical ``(..., 12)`` query ``[u1(4), T_1, stop_1, u2(4), stop_2, has_u2]``.

    Preserves smooth autograd paths through ``dx_1``, ``dy_1``, ``dpsi_1`` (via ``cos``/``sin``),
    and ``T_1``. Strictly masks ``u2`` to ``0.0`` and canonicalizes ``stop_2`` to ``1.0`` when
    ``has_u2 == 0``.
    """
    dev = device
    if dev is None:
        for cand in (dx_1, dy_1, dpsi_1, T_1, stop_1, u2, stop_2, has_u2):
            if isinstance(cand, torch.Tensor):
                dev = cand.device
                break

    def _to_t(val: Any) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            return val.to(device=dev, dtype=dtype)
        return torch.as_tensor(val, device=dev, dtype=dtype)

    dx_t = _to_t(dx_1)
    dy_t = _to_t(dy_1)
    dpsi_t = _to_t(dpsi_1)
    t1_t = _to_t(T_1)
    s1_t = _to_t(stop_1)
    s2_t = _to_t(stop_2)
    hu2_t = _to_t(has_u2).clamp(0.0, 1.0)

    if u2 is None:
        if bool((hu2_t > 0.0).any().item()):
            raise ValueError("u2 must be provided when has_u2 > 0.")
        lead = torch.broadcast_shapes(
            dx_t.shape, dy_t.shape, dpsi_t.shape, t1_t.shape, s1_t.shape, s2_t.shape, hu2_t.shape
        )
        u2_t = torch.zeros((*lead, 4), device=dx_t.device, dtype=dtype)
    else:
        u2_raw = _to_t(u2)
        if u2_raw.ndim < 1 or u2_raw.shape[-1] != 4:
            raise ValueError(f"Expected u2 trailing dim 4, got shape {tuple(u2_raw.shape)}.")
        lead = torch.broadcast_shapes(
            dx_t.shape,
            dy_t.shape,
            dpsi_t.shape,
            t1_t.shape,
            s1_t.shape,
            s2_t.shape,
            hu2_t.shape,
            u2_raw.shape[:-1],
        )
        u2_t = u2_raw.expand(*lead, 4)

    hu2_b = hu2_t.expand(lead).unsqueeze(-1)
    has_mask = hu2_b > 0.0
    safe_u2 = torch.where(has_mask, u2_t, torch.zeros_like(u2_t))
    s2_b = s2_t.expand(lead).unsqueeze(-1)
    safe_s2 = torch.where(has_mask, s2_b, torch.ones_like(s2_b))
    u2_eff = safe_u2 * hu2_b
    s2_eff = safe_s2 * hu2_b + (1.0 - hu2_b)

    dpsi_b = dpsi_t.expand(lead)
    return torch.cat(
        [
            dx_t.expand(lead).unsqueeze(-1),
            dy_t.expand(lead).unsqueeze(-1),
            torch.cos(dpsi_b).unsqueeze(-1),
            torch.sin(dpsi_b).unsqueeze(-1),
            t1_t.expand(lead).unsqueeze(-1),
            s1_t.expand(lead).unsqueeze(-1),
            u2_eff,
            s2_eff,
            hu2_b,
        ],
        dim=-1,
    )


# ---------------------------------------------------------------------------
# LandabilityHead Module (71 -> 8)
# ---------------------------------------------------------------------------


class LandabilityHead(nn.Module):
    """Continuous-query multi-margin footstep landability predictor ``(71 -> 8)``.

    Strictly real-sim supervised (``label_source == "real_sim"``) and completely independent of
    ``DynamicsMLP`` and ``FootContactHead``.
    """

    obs_mean: torch.Tensor
    obs_std: torch.Tensor
    temperature: torch.Tensor
    normalizer_fitted: torch.Tensor

    def __init__(
        self,
        cfg: LandabilityCfg | None = None,
        *,
        hidden_dims: Sequence[int] | None = None,
        activation: str | None = None,
        dropout: float | None = None,
        softplus_beta: float | None = None,
        xi_noise_std: float | None = None,
        xi_dropout_prob: float | None = None,
        temperature: float = 1.0,
        policy_ckpt_sha: str = "",
        label_source: str = LABEL_SOURCE_REAL_SIM,
        thresholds: StepOutcomeThresholds | dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        _check_label_source(label_source, context="LandabilityHead")

        base_cfg = LandabilityCfg() if cfg is None else cfg
        h_dims = tuple(int(h) for h in (base_cfg.hidden_dims if hidden_dims is None else hidden_dims))
        if any(h < 1 for h in h_dims):
            raise ValueError(f"hidden_dims entries must be >= 1, got {h_dims}.")
        act = str(base_cfg.activation if activation is None else activation).lower()
        if act not in LANDABILITY_SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation {act!r}; expected one of {LANDABILITY_SUPPORTED_ACTIVATIONS}."
            )
        drop = float(base_cfg.dropout if dropout is None else dropout)
        if not (0.0 <= drop < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {drop}.")
        beta = float(base_cfg.softplus_beta if softplus_beta is None else softplus_beta)
        if not (math.isfinite(beta) and beta > 0.0):
            raise ValueError(f"softplus_beta must be finite and > 0, got {beta}.")
        xi_std = float(base_cfg.xi_noise_std if xi_noise_std is None else xi_noise_std)
        if not (math.isfinite(xi_std) and xi_std >= 0.0):
            raise ValueError(f"xi_noise_std must be finite and >= 0, got {xi_std}.")
        xi_drop = float(base_cfg.xi_dropout_prob if xi_dropout_prob is None else xi_dropout_prob)
        if not (0.0 <= xi_drop <= 1.0):
            raise ValueError(f"xi_dropout_prob must be in [0, 1], got {xi_drop}.")
        temp = float(temperature)
        if not (math.isfinite(temp) and temp > 0.0):
            raise ValueError(f"temperature must be finite and > 0, got {temperature!r}.")
        temp_clamped = max(temp, _MIN_TEMPERATURE)

        self.hidden_dims: tuple[int, ...] = h_dims
        self.activation: str = act
        self.dropout: float = drop
        self.softplus_beta: float = beta
        self.xi_noise_std: float = xi_std
        self.xi_dropout_prob: float = xi_drop
        self.schema_version: int = LANDABILITY_SCHEMA_VERSION
        self.label_source: str = LABEL_SOURCE_REAL_SIM
        self.policy_ckpt_sha: str = str(policy_ckpt_sha)
        self.thresholds: StepOutcomeThresholds = _coerce_thresholds(thresholds)
        self.cfg: LandabilityCfg = LandabilityCfg(
            **{
                **asdict(base_cfg),
                "hidden_dims": h_dims,
                "activation": act,
                "dropout": drop,
                "softplus_beta": beta,
                "xi_noise_std": xi_std,
                "xi_dropout_prob": xi_drop,
            }
        )

        modules: list[nn.Module] = []
        in_dim = LANDABILITY_INPUT_DIM
        for h in h_dims:
            modules.append(nn.Linear(in_dim, h))
            modules.append(_make_activation(act))
            if drop > 0.0:
                modules.append(nn.Dropout(p=drop))
            in_dim = h
        modules.append(nn.Linear(in_dim, LANDABILITY_OUTPUT_DIM))
        self.net = nn.Sequential(*modules)

        self.register_buffer("obs_mean", torch.zeros(LANDABILITY_INPUT_DIM, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(LANDABILITY_INPUT_DIM, dtype=torch.float32))
        self.register_buffer("temperature", torch.tensor(temp_clamped, dtype=torch.float32))
        self.register_buffer("normalizer_fitted", torch.tensor(False, dtype=torch.bool))

    # ------------------------------------------------------------------ normalization / calibration

    @staticmethod
    def canonicalize_input(x: torch.Tensor) -> torch.Tensor:
        """Canonicalize ``(..., 71)`` input without in-place mutation (ONNX & autograd safe).

        When ``has_u2_mask`` (``x[..., 70:71]``) is ``0``:
          * ``u2`` (``x[..., 65:69]``) is strictly masked to ``0.0`` (zero output & zero grad).
          * ``stop_2`` (``x[..., 69:70]``) is canonicalized to ``1.0`` (zero output & zero grad).
        Preserves untouched smooth gradients through ``u1`` (``[59:63]``) and ``T_1`` (``[63]``).
        """
        if x.ndim < 1 or x.shape[-1] != LANDABILITY_INPUT_DIM:
            raise ValueError(
                f"Expected input trailing dim {LANDABILITY_INPUT_DIM}, got shape {tuple(x.shape)}."
            )
        prefix = x[..., : LANDABILITY_U2_SLICE.start]
        u2_raw = x[..., LANDABILITY_U2_SLICE]
        stop2_raw = x[..., LANDABILITY_STOP2_IDX : LANDABILITY_STOP2_IDX + 1]
        has_u2 = x[..., LANDABILITY_HAS_U2_IDX : LANDABILITY_HAS_U2_IDX + 1].clamp(0.0, 1.0)
        has_mask = has_u2 > 0.0
        safe_u2 = torch.where(has_mask, u2_raw, torch.zeros_like(u2_raw))
        safe_s2 = torch.where(has_mask, stop2_raw, torch.ones_like(stop2_raw))
        u2_eff = safe_u2 * has_u2
        stop2_eff = safe_s2 * has_u2 + (1.0 - has_u2)
        return torch.cat([prefix, u2_eff, stop2_eff, has_u2], dim=-1)

    def augment_xi(
        self,
        x: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Apply Gaussian noise + per-sample full 6-D modality dropout to ``xi_contact`` (``[53:59]``).

        Noise is applied before the modality dropout mask so dropped samples become exact zeros.
        All non-``xi`` slices (``[0:53]`` and ``[59:71]``) remain strictly untouched.
        """
        if x.ndim < 1 or x.shape[-1] != LANDABILITY_INPUT_DIM:
            raise ValueError(
                f"Expected input trailing dim {LANDABILITY_INPUT_DIM}, got shape {tuple(x.shape)}."
            )
        if self.xi_noise_std == 0.0 and self.xi_dropout_prob == 0.0:
            return x
        xi = x[..., LANDABILITY_XI_CONTACT_SLICE]
        if self.xi_noise_std > 0.0:
            noise = torch.randn(
                xi.shape, device=xi.device, dtype=xi.dtype, generator=generator
            ) * self.xi_noise_std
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
        return torch.cat(
            [
                x[..., : LANDABILITY_XI_CONTACT_SLICE.start],
                xi,
                x[..., LANDABILITY_XI_CONTACT_SLICE.stop :],
            ],
            dim=-1,
        )

    @torch.no_grad()
    def set_normalizer(
        self,
        mean: torch.Tensor | np.ndarray,
        std: torch.Tensor | np.ndarray,
    ) -> None:
        """Set input standardization buffers (``std`` clamped to ``>= 1e-6``)."""
        m = torch.as_tensor(mean, device=self.obs_mean.device, dtype=torch.float32)
        s = torch.as_tensor(std, device=self.obs_std.device, dtype=torch.float32)
        if m.shape != (LANDABILITY_INPUT_DIM,) or s.shape != (LANDABILITY_INPUT_DIM,):
            raise ValueError(
                f"Expected mean and std shape ({LANDABILITY_INPUT_DIM},), "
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
    def fit_normalizer(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fit ``obs_mean`` / ``obs_std`` on canonicalized ``x`` (constant cols get ``std = 1.0``)."""
        if x.ndim < 1 or x.shape[-1] != LANDABILITY_INPUT_DIM:
            raise ValueError(
                f"Expected input trailing dim {LANDABILITY_INPUT_DIM}, got shape {tuple(x.shape)}."
            )
        flat = self.canonicalize_input(x.detach().to(dtype=torch.float32)).reshape(
            -1, LANDABILITY_INPUT_DIM
        )
        if flat.shape[0] == 0:
            raise ValueError("Cannot fit normalizer on empty input tensor.")
        mean = flat.mean(dim=0)
        std = flat.std(dim=0, unbiased=False)
        safe_std = torch.where(std < 1.0e-6, torch.ones_like(std), std)
        self.set_normalizer(mean, safe_std)
        return self.obs_mean.clone(), self.obs_std.clone()

    @torch.no_grad()
    def set_temperature(self, t: float) -> float:
        """Set post-hoc calibration temperature (rejects non-finite or ``<= 0``, clamps ``>= 1e-3``)."""
        val = float(t)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {t!r}.")
        clamped = max(val, _MIN_TEMPERATURE)
        self.temperature.fill_(clamped)
        return clamped

    def set_provenance(
        self,
        *,
        policy_ckpt_sha: str | None = None,
        thresholds: StepOutcomeThresholds | dict[str, Any] | None = None,
        label_source: str | None = None,
    ) -> None:
        """Update provenance metadata while preserving strict ``label_source == 'real_sim'``."""
        if label_source is not None:
            _check_label_source(label_source, context="LandabilityHead.set_provenance")
            self.label_source = LABEL_SOURCE_REAL_SIM
        if policy_ckpt_sha is not None:
            self.policy_ckpt_sha = str(policy_ckpt_sha)
        if thresholds is not None:
            self.thresholds = _coerce_thresholds(thresholds)

    # ------------------------------------------------------------------ forward / inference

    def forward_raw(
        self,
        x: torch.Tensor,
        *,
        apply_xi_aug: bool | None = None,
    ) -> torch.Tensor:
        """Compute raw uncalibrated ``(..., 8)`` outputs ``[feasible_logit, raw_margins_6, p_fall_logit]``."""
        x_f = x if x.dtype == self.obs_mean.dtype else x.to(dtype=self.obs_mean.dtype)
        x_can = self.canonicalize_input(x_f)
        use_aug = self.training if apply_xi_aug is None else bool(apply_xi_aug)
        if use_aug:
            x_can = self.augment_xi(x_can)
        x_norm = (x_can - self.obs_mean) / self.obs_std
        return self.net(x_norm)

    def forward(
        self,
        x: torch.Tensor,
        *,
        apply_xi_aug: bool | None = None,
    ) -> LandabilityOutput:
        """Compute structured :class:`LandabilityOutput` for ``(..., 71)`` inputs."""
        raw = self.forward_raw(x, apply_xi_aug=apply_xi_aug)
        feasible_logit = raw[..., 0]
        feasible_prob = torch.sigmoid(feasible_logit / self.temperature)
        raw_margins_6 = raw[..., 1:7]
        margins_6 = F.softplus(
            raw_margins_6, beta=self.softplus_beta, threshold=_SOFTPLUS_THRESHOLD
        )
        p_fall_logit = raw[..., 7]
        p_fall = torch.sigmoid(p_fall_logit)
        margins = torch.cat([margins_6, p_fall.unsqueeze(-1)], dim=-1)
        predictions = torch.cat([feasible_prob.unsqueeze(-1), margins], dim=-1)
        return LandabilityOutput(
            feasible_logit=feasible_logit,
            feasible_prob=feasible_prob,
            raw_margins_6=raw_margins_6,
            margins_6=margins_6,
            p_fall_logit=p_fall_logit,
            p_fall=p_fall,
            margins=margins,
            predictions=predictions,
            raw_output=raw,
        )

    def predict_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """Predict calibrated ``(..., 8)`` tensor ``[p_feasible, margins_6, p_fall]`` (no ``xi`` aug)."""
        return self.forward(x, apply_xi_aug=False).predictions

    def query_grid(
        self,
        base_state: torch.Tensor | np.ndarray | Sequence[float],
        dx_grid: torch.Tensor | np.ndarray | Sequence[float],
        dy_grid: torch.Tensor | np.ndarray | Sequence[float],
        *,
        dpsi: float | torch.Tensor = 0.0,
        T_1: float | torch.Tensor = 0.42,
        stop_1: float | bool | torch.Tensor = 0.0,
        u2: torch.Tensor | np.ndarray | Sequence[float] | None = None,
        stop_2: float | bool | torch.Tensor = 1.0,
        has_u2: float | bool | torch.Tensor = False,
        swing_sign_y: float | None = None,
        apply_kinematic_mask: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Evaluate a 2D ``(dx_grid, dy_grid)`` landing grid in a single batched pass (``ij``).

        Keys and values match :meth:`NumpyLandabilityHead.query_grid`.
        """
        dev = self.obs_mean.device
        dtype = torch.float32

        bs = (
            base_state.to(device=dev, dtype=dtype)
            if isinstance(base_state, torch.Tensor)
            else torch.as_tensor(base_state, device=dev, dtype=dtype)
        )
        if bs.ndim != 1 or bs.shape[0] not in (LANDABILITY_BASE_STATE_DIM, LANDABILITY_INPUT_DIM):
            raise ValueError(
                f"Expected 1-D base_state of length {LANDABILITY_BASE_STATE_DIM} or "
                f"{LANDABILITY_INPUT_DIM}, got shape {tuple(bs.shape)}."
            )
        base59 = bs[:LANDABILITY_BASE_STATE_DIM]

        dx_g = (
            dx_grid.to(device=dev, dtype=dtype)
            if isinstance(dx_grid, torch.Tensor)
            else torch.as_tensor(dx_grid, device=dev, dtype=dtype)
        )
        dy_g = (
            dy_grid.to(device=dev, dtype=dtype)
            if isinstance(dy_grid, torch.Tensor)
            else torch.as_tensor(dy_grid, device=dev, dtype=dtype)
        )
        if dx_g.ndim != 1 or dy_g.ndim != 1 or dx_g.numel() == 0 or dy_g.numel() == 0:
            raise ValueError(
                f"Expected non-empty 1-D dx_grid and dy_grid, "
                f"got shapes {tuple(dx_g.shape)} and {tuple(dy_g.shape)}."
            )
        nx, ny = int(dx_g.shape[0]), int(dy_g.shape[0])
        dx_mesh, dy_mesh = torch.meshgrid(dx_g, dy_g, indexing="ij")

        dpsi_scalar = float(dpsi.detach().cpu().item()) if isinstance(dpsi, torch.Tensor) else float(dpsi)
        if apply_kinematic_mask:
            sign = (
                infer_swing_sign_y_from_emode_np(base59[:3].detach().cpu().numpy())
                if swing_sign_y is None
                else float(swing_sign_y)
            )
            valid_mask_np = compute_step_grid_valid_mask_np(
                dx_g.detach().cpu().numpy().astype(np.float64),
                dy_g.detach().cpu().numpy().astype(np.float64),
                swing_sign_y=sign,
                dpsi=dpsi_scalar,
            )
            valid_mask = torch.from_numpy(valid_mask_np).to(device=dev, dtype=torch.bool)
        else:
            if swing_sign_y is not None and float(swing_sign_y) not in (-1.0, 1.0):
                raise ValueError(
                    f"swing_sign_y must be +1.0 (left swing) or -1.0 (right swing), got {swing_sign_y!r}."
                )
            valid_mask = torch.ones((nx, ny), device=dev, dtype=torch.bool)

        query_flat = build_step_query(
            dx_mesh.reshape(-1),
            dy_mesh.reshape(-1),
            dpsi_1=dpsi,
            T_1=T_1,
            stop_1=stop_1,
            u2=u2,
            stop_2=stop_2,
            has_u2=has_u2,
            device=dev,
            dtype=dtype,
        )
        base_flat = base59.unsqueeze(0).expand(nx * ny, LANDABILITY_BASE_STATE_DIM)
        batch = torch.cat([base_flat, query_flat], dim=-1)

        out_struct = self.forward(batch, apply_xi_aug=False)
        raw = out_struct.raw_output.reshape(nx, ny, LANDABILITY_OUTPUT_DIM)
        pred = out_struct.predictions.reshape(nx, ny, LANDABILITY_OUTPUT_DIM)
        feasible_prob = pred[..., 0]
        masked_feasible_prob = (
            torch.where(valid_mask, feasible_prob, torch.zeros_like(feasible_prob))
            if apply_kinematic_mask
            else feasible_prob.clone()
        )

        res: dict[str, torch.Tensor] = {
            "dx_grid": dx_g,
            "dy_grid": dy_g,
            "dx_mesh": dx_mesh,
            "dy_mesh": dy_mesh,
            "feasible_prob": feasible_prob,
            "feasible_logit": raw[..., 0],
            "p_fall": pred[..., 7],
            "p_fall_logit": raw[..., 7],
            "margins": pred[..., 1:8],
            "predictions": pred,
            "raw_output": raw,
            "valid_mask": valid_mask,
            "masked_feasible_prob": masked_feasible_prob,
        }
        for i, name in enumerate(LANDABILITY_CONT_MARGIN_NAMES):
            res[name] = pred[..., 1 + i]
        return res

    # ------------------------------------------------------------------ metadata & checkpoints

    def linear_layers(self) -> list[nn.Linear]:
        """Return ordered ``nn.Linear`` layers of the MLP (excludes activations and dropout)."""
        return [m for m in self.net if isinstance(m, nn.Linear)]

    def get_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable architecture and provenance metadata dictionary."""
        return {
            "schema_version": int(self.schema_version),
            "label_source": str(self.label_source),
            "policy_ckpt_sha": str(self.policy_ckpt_sha),
            "thresholds": self.thresholds.to_dict(),
            "hidden_dims": list(self.hidden_dims),
            "activation": str(self.activation),
            "dropout": float(self.dropout),
            "softplus_beta": float(self.softplus_beta),
            "xi_noise_std": float(self.xi_noise_std),
            "xi_dropout_prob": float(self.xi_dropout_prob),
            "temperature": float(self.temperature.detach().cpu().item()),
            "normalizer_fitted": bool(self.normalizer_fitted.detach().cpu().item()),
            "input_dim": int(LANDABILITY_INPUT_DIM),
            "output_dim": int(LANDABILITY_OUTPUT_DIM),
            "margin_names": list(LANDABILITY_MARGIN_NAMES),
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self.get_metadata()

    def checkpoint_dict(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build CPU-resident checkpoint dictionary with strict real-sim provenance metadata."""
        _check_label_source(self.label_source, context="LandabilityHead.checkpoint_dict")
        meta = self.get_metadata()
        sd_cpu = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        payload: dict[str, Any] = {
            "schema_version": LANDABILITY_SCHEMA_VERSION,
            "label_source": LABEL_SOURCE_REAL_SIM,
            "policy_ckpt_sha": str(self.policy_ckpt_sha),
            "thresholds": self.thresholds.to_dict(),
            "cfg": asdict(self.cfg),
            "metadata": meta,
            "state_dict": sd_cpu,
        }
        if extra is not None:
            payload["extra"] = extra
        return payload

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        """Save model checkpoint ``.pt`` file with provenance metadata."""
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
    ) -> LandabilityHead:
        """Load :class:`LandabilityHead` from a ``.pt`` path or checkpoint dict.

        Hard-rejects ``label_source != "real_sim"`` and unknown ``schema_version``.
        """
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
        if schema_ver != LANDABILITY_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported checkpoint schema_version={schema_ver}; "
                f"expected {LANDABILITY_SCHEMA_VERSION}."
            )

        if "label_source" not in payload:
            raise ValueError("Checkpoint missing required 'label_source'.")
        _check_label_source(payload["label_source"], context="LandabilityHead.from_checkpoint")

        meta = payload.get("metadata") or {}
        if not isinstance(meta, dict):
            raise TypeError(f"Checkpoint 'metadata' must be a dict, got {type(meta).__name__}.")
        if "label_source" in meta:
            _check_label_source(
                meta["label_source"], context="LandabilityHead.from_checkpoint(metadata)"
            )
        if "schema_version" in meta and int(meta["schema_version"]) != LANDABILITY_SCHEMA_VERSION:
            raise ValueError(
                f"Checkpoint metadata schema_version={meta['schema_version']} "
                f"!= {LANDABILITY_SCHEMA_VERSION}."
            )

        sha_top = payload.get("policy_ckpt_sha")
        sha_meta = meta.get("policy_ckpt_sha")
        if sha_top is not None and sha_meta is not None and str(sha_top) != str(sha_meta):
            raise ValueError(
                f"Checkpoint policy_ckpt_sha mismatch: top={sha_top!r} vs metadata={sha_meta!r}."
            )
        sha = str(sha_top if sha_top is not None else (sha_meta or ""))

        raw_cfg = payload.get("cfg")
        cfg_obj: LandabilityCfg | None = None
        if isinstance(raw_cfg, dict):
            valid_fields = set(LandabilityCfg.__dataclass_fields__.keys())
            filtered = {k: v for k, v in raw_cfg.items() if k in valid_fields}
            cfg_obj = LandabilityCfg(**filtered)

        hidden_dims = meta.get("hidden_dims", None if cfg_obj is None else cfg_obj.hidden_dims)
        activation = meta.get("activation", None if cfg_obj is None else cfg_obj.activation)
        dropout = meta.get("dropout", None if cfg_obj is None else cfg_obj.dropout)
        softplus_beta = meta.get(
            "softplus_beta", None if cfg_obj is None else cfg_obj.softplus_beta
        )
        xi_noise_std = meta.get("xi_noise_std", None if cfg_obj is None else cfg_obj.xi_noise_std)
        xi_dropout_prob = meta.get(
            "xi_dropout_prob", None if cfg_obj is None else cfg_obj.xi_dropout_prob
        )
        thresholds = payload.get("thresholds", meta.get("thresholds"))

        if "state_dict" not in payload:
            raise ValueError("Checkpoint missing required 'state_dict'.")
        sd = payload["state_dict"]
        temp_val = float(sd["temperature"].detach().cpu().item()) if "temperature" in sd else float(
            meta.get("temperature", 1.0)
        )
        if not (math.isfinite(temp_val) and temp_val > 0.0):
            raise ValueError(f"Checkpoint contains invalid temperature={temp_val!r}.")

        model = cls(
            cfg=cfg_obj,
            hidden_dims=hidden_dims,
            activation=activation,
            dropout=dropout,
            softplus_beta=softplus_beta,
            xi_noise_std=xi_noise_std,
            xi_dropout_prob=xi_dropout_prob,
            temperature=temp_val,
            policy_ckpt_sha=sha,
            label_source=LABEL_SOURCE_REAL_SIM,
            thresholds=thresholds,
        )
        model.load_state_dict(sd, strict=True)
        model.to(map_location)
        model.eval()
        return model

    def _clone_cpu_eval(self) -> LandabilityHead:
        """Return a detached CPU copy in ``eval()`` mode without mutating ``self``."""
        _check_label_source(self.label_source, context="LandabilityHead._clone_cpu_eval")
        clone = LandabilityHead(
            cfg=self.cfg,
            hidden_dims=self.hidden_dims,
            activation=self.activation,
            dropout=self.dropout,
            softplus_beta=self.softplus_beta,
            xi_noise_std=self.xi_noise_std,
            xi_dropout_prob=self.xi_dropout_prob,
            temperature=float(self.temperature.detach().cpu().item()),
            policy_ckpt_sha=self.policy_ckpt_sha,
            label_source=self.label_source,
            thresholds=self.thresholds,
        )
        clone.load_state_dict(
            {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}, strict=True
        )
        clone.eval()
        return clone

    def to_numpy(self) -> NumpyLandabilityHead:
        """Convert current weights, normalizer, temperature, and metadata to pure NumPy."""
        _check_label_source(self.label_source, context="LandabilityHead.to_numpy")
        linears = self.linear_layers()
        weights = [layer.weight.detach().cpu().numpy().astype(np.float32, copy=True) for layer in linears]
        biases = [layer.bias.detach().cpu().numpy().astype(np.float32, copy=True) for layer in linears]
        return NumpyLandabilityHead(
            weights=weights,
            biases=biases,
            obs_mean=self.obs_mean.detach().cpu().numpy().astype(np.float32, copy=True),
            obs_std=self.obs_std.detach().cpu().numpy().astype(np.float32, copy=True),
            temperature=float(self.temperature.detach().cpu().item()),
            activation=self.activation,
            softplus_beta=self.softplus_beta,
            metadata=self.get_metadata(),
        )


# ---------------------------------------------------------------------------
# ONNX (IR <= 9) & Pure-NumPy Export Utilities
# ---------------------------------------------------------------------------


class _LandabilityOnnxExportWrapper(nn.Module):
    """Thin ``(batch, 71) -> (batch, 8)`` calibrated inference wrapper for ONNX export."""

    def __init__(self, model: LandabilityHead) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.predict_tensor(x)


def _make_verification_batch(n_verify: int, seed: int) -> np.ndarray:
    """Build deterministic ``(n_verify, 71)`` float32 test batch covering ``has_u2=0`` and ``1``."""
    n = max(2, int(n_verify))
    rng = np.random.default_rng(int(seed))
    x = (rng.standard_normal((n, LANDABILITY_INPUT_DIM)) * 0.75).astype(np.float32)
    # Half with has_u2=1, half with has_u2=0 and large arbitrary garbage in u2/stop_2.
    half = n // 2
    x[:half, LANDABILITY_HAS_U2_IDX] = 1.0
    x[half:, LANDABILITY_HAS_U2_IDX] = 0.0
    x[half:, LANDABILITY_U2_SLICE] = (
        rng.uniform(-500.0, 500.0, size=(n - half, 4)).astype(np.float32)
    )
    x[half:, LANDABILITY_STOP2_IDX] = rng.uniform(-50.0, 50.0, size=(n - half,)).astype(np.float32)
    return x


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


def run_onnx_landability(
    onnx_path: str | Path,
    x_np: np.ndarray,
    *,
    allow_reference_fallback: bool = True,
) -> tuple[np.ndarray, str]:
    """Run exported ``LandabilityHead`` ONNX model on ``(B, 71)`` float32 NumPy input.

    Uses ``onnxruntime`` (CPUExecutionProvider) when installed (or via ``SM_ORT_OVERLAY``),
    falling back to ``onnx.reference.ReferenceEvaluator`` when ``allow_reference_fallback=True``.

    Returns:
        ``(predictions_np (B, 8) float32, backend_name)``.
    """
    src = Path(onnx_path)
    arr = np.ascontiguousarray(x_np, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != LANDABILITY_INPUT_DIM:
        raise ValueError(
            f"Expected 2-D input shape (B, {LANDABILITY_INPUT_DIM}), got {arr.shape}."
        )
    ort = _import_ort(allow_reference_fallback=allow_reference_fallback)
    if ort is not None:
        sess = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        out = sess.run([out_name], {in_name: arr})[0]
        return np.asarray(out, dtype=np.float32), "onnxruntime"

    import onnx as onnx_lib
    from onnx.reference import ReferenceEvaluator

    m = onnx_lib.load(str(src))
    in_name = m.graph.input[0].name
    out_name = m.graph.output[0].name
    ev = ReferenceEvaluator(m)
    out = ev.run([out_name], {in_name: arr})[0]
    return np.asarray(out, dtype=np.float32), "onnx.reference"


def export_landability_onnx(
    model: LandabilityHead,
    out_path: str | Path,
    *,
    opset: int = 17,
    max_ir_version: int = 9,
    verify: bool = True,
    n_verify: int = 64,
    atol: float = 1.0e-5,
    seed: int = 0,
    allow_reference_fallback: bool = True,
) -> dict[str, Any]:
    """Export ``LandabilityHead`` to standalone ONNX ``(batch, 71) -> (batch, 8)`` with ``IR <= 9``.

    Follows the repository convention in ``supermimic.deploy.export`` (downgrading ``ir_version``
    to ``max_ir_version`` if PyTorch writes IR > 9, checking via ``onnx.checker.check_model``, and
    asserting zero external tensor data). Does not mutate caller ``model`` device or training mode.
    """
    import onnx as onnx_lib

    _check_label_source(model.label_source, context="export_landability_onnx")
    if int(max_ir_version) < 1:
        raise ValueError(f"max_ir_version must be >= 1, got {max_ir_version}.")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = model._clone_cpu_eval()
    wrapper = _LandabilityOnnxExportWrapper(cpu_model).eval()
    # Use batch size 2 for example input so dynamo dynamic_shapes does not specialize B=1.
    example = torch.zeros(2, LANDABILITY_INPUT_DIM, dtype=torch.float32)
    batch_dim = torch.export.Dim("batch", min=1)

    with torch.no_grad():
        prog = torch.onnx.export(
            wrapper,
            (example,),
            dynamo=True,
            input_names=["input"],
            output_names=["predictions"],
            dynamic_shapes={"x": {0: batch_dim}},
            opset_version=int(opset),
            external_data=False,
            verify=False,
        )
        assert prog is not None
        prog.save(str(out), external_data=False)

    m = onnx_lib.load(str(out))
    # Remove stale metadata keys if any, then attach strict real-sim provenance metadata.
    meta = cpu_model.get_metadata()
    props = {
        "schema_version": str(meta["schema_version"]),
        "label_source": str(meta["label_source"]),
        "policy_ckpt_sha": str(meta["policy_ckpt_sha"]),
        "activation": str(meta["activation"]),
        "softplus_beta": str(meta["softplus_beta"]),
        "temperature": str(meta["temperature"]),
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
    if m.ir_version > int(max_ir_version):
        raise RuntimeError(
            f"Exported ONNX model {out} has ir_version={m.ir_version} > {max_ir_version}."
        )

    in_dims = m.graph.input[0].type.tensor_type.shape.dim
    out_dims = m.graph.output[0].type.tensor_type.shape.dim
    if len(in_dims) != 2 or in_dims[1].dim_value != LANDABILITY_INPUT_DIM:
        raise RuntimeError(f"Unexpected ONNX input shape: {[d.dim_value or d.dim_param for d in in_dims]}.")
    if len(out_dims) != 2 or out_dims[1].dim_value != LANDABILITY_OUTPUT_DIM:
        raise RuntimeError(f"Unexpected ONNX output shape: {[d.dim_value or d.dim_param for d in out_dims]}.")

    actual_opset = int(m.opset_import[0].version) if m.opset_import else int(opset)
    backend = "unverified"
    max_abs_diff = 0.0
    if verify:
        x_val = _make_verification_batch(n_verify, seed)
        with torch.no_grad():
            ref = cpu_model.predict_tensor(torch.from_numpy(x_val)).numpy()
        got, backend = run_onnx_landability(
            out, x_val, allow_reference_fallback=allow_reference_fallback
        )
        max_abs_diff = float(np.abs(got - ref).max())
        # Also verify dynamic batch B=1 explicitly.
        got1, _ = run_onnx_landability(
            out, x_val[:1], allow_reference_fallback=allow_reference_fallback
        )
        max_abs_diff = max(max_abs_diff, float(np.abs(got1 - ref[:1]).max()))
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
        "n_verify": int(n_verify) if verify else 0,
    }


def export_landability_numpy(
    model: LandabilityHead,
    out_path: str | Path | None = None,
    *,
    verify: bool = True,
    n_verify: int = 64,
    atol: float = 1.0e-5,
    seed: int = 0,
) -> tuple[NumpyLandabilityHead, float]:
    """Export ``LandabilityHead`` to pure-NumPy :class:`NumpyLandabilityHead` (and optional ``.npz``).

    If ``out_path`` is provided, reloads the saved ``.npz`` from disk before parity verification.
    Returns ``(np_head, max_abs_diff)``.
    """
    _check_label_source(model.label_source, context="export_landability_numpy")
    cpu_model = model._clone_cpu_eval()
    np_head = cpu_model.to_numpy()
    if out_path is not None:
        saved = np_head.save_npz(out_path)
        np_head = NumpyLandabilityHead.load_npz(saved)

    max_abs_diff = 0.0
    if verify:
        x_val = _make_verification_batch(n_verify, seed)
        with torch.no_grad():
            ref = cpu_model.predict_tensor(torch.from_numpy(x_val)).numpy()
            ref_1d = cpu_model.predict_tensor(torch.from_numpy(x_val[0])).numpy()
        got = np_head.predict(x_val)
        got_1d = np_head.predict(x_val[0])
        max_abs_diff = max(
            float(np.abs(got - ref).max()),
            float(np.abs(got_1d - ref_1d).max()),
        )
        if not math.isfinite(max_abs_diff) or max_abs_diff >= float(atol):
            raise AssertionError(
                f"NumPy export alignment failed: max_abs_diff={max_abs_diff:.3e} >= atol={atol:.3e}."
            )
    return np_head, float(max_abs_diff)


__all__ = [
    "CONTACT_XI_DIM",
    "DEFAULT_STEP_OUTCOME_THRESHOLDS",
    "LABEL_SOURCE_REAL_SIM",
    "LANDABILITY_BASE_STATE_DIM",
    "LANDABILITY_CONT_MARGIN_DIM",
    "LANDABILITY_CONT_MARGIN_NAMES",
    "LANDABILITY_DQ_LEGS_SLICE",
    "LANDABILITY_HAS_U2_IDX",
    "LANDABILITY_INPUT_DIM",
    "LANDABILITY_MARGIN_DIM",
    "LANDABILITY_MARGIN_NAMES",
    "LANDABILITY_OBS_CORE_SLICE",
    "LANDABILITY_OUTPUT_DIM",
    "LANDABILITY_QUERY_SLICE",
    "LANDABILITY_Q_LEGS_SLICE",
    "LANDABILITY_SCHEMA_VERSION",
    "LANDABILITY_STOP1_IDX",
    "LANDABILITY_STOP2_IDX",
    "LANDABILITY_SUPPORTED_ACTIVATIONS",
    "LANDABILITY_T1_IDX",
    "LANDABILITY_U1_SLICE",
    "LANDABILITY_U2_SLICE",
    "LANDABILITY_XI_CONTACT_SLICE",
    "LEG_JOINT_DIM",
    "OBS_STATE_CORE_DIM",
    "STEP_QUERY_DIM",
    "LandabilityCfg",
    "LandabilityHead",
    "LandabilityOutput",
    "NumpyLandabilityHead",
    "StepOutcomeThresholds",
    "build_step_query",
    "compute_file_sha256",
    "export_landability_numpy",
    "export_landability_onnx",
    "pack_base_state",
    "run_onnx_landability",
]
