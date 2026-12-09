"""Stage 2 derivative-free RL fine-tuning for ``FootstepSamplerNet`` (Milestone M3, Gen 1).

Implements the complete ``@torch.no_grad()`` closed-loop rollout abstraction, hybrid multimodal
action distribution with exact masking & analytical ``KL-to-BC``, 8-term composite step-level
reward, asymmetric privileged critic (``s(71) + xi(41) + e_step_priv(84) = 196-D``), strict v3 /
``real_sim`` SHA provenance validation, and PPO / REINFORCE trainer (spec §5.3 Stage 2, §5.4 M3).

Hard isolation invariant:
  * **ZERO top-level ``mjlab`` or ``mujoco`` imports** (and zero top-level ``supermimic.envs`` or
    ``supermimic.imagination.rollout`` imports, since ``envs/__init__.py`` eagerly loads
    ``mjlab``/``mujoco``). All runtime simulator/WM rollout helpers are lazily imported strictly
    inside backend execution methods so ``supermimic.config`` can re-export
    :class:`FootstepSamplerRLCfg` and CPU tests run standalone without initializing MuJoCo.

Coordinate & masking invariants (aligned with M1 & M2):
  * ``MODE_DS_STOP`` stores the Left foot at reference origin ``F_stance = (0, 0, 0)`` and the
    Right foot in ``obs_state[..., 6:11]``. When ``first_swing_is_left == True``, the **Right
    foot** is the effective stance anchor for SE(2) chaining, LIPM-DCM, obstacle DCBF, and
    ``LandabilityHead`` queries (M2 audit ``M1``).
  * ``phi > 0.65`` during swing hard-locks ``(u_1, T_1, stop_1)`` with zero drift and masks
    ``k = 0`` completely out of ``log_prob``, entropy, and ``KL-to-BC`` (exact zero gradient).
  * Monotone ``stop_flag_k`` masks all redundant post-stop ``stop_j`` (``j > k_stop``) and unused
    post-stop continuous steps (``j > k_stop`` during swing; ``j >= 0`` in ``MODE_DS_STOP`` when
    ``stop_0 == 1``).
  * Invalid ``obs_tubes`` slots (``valid_mask <= 0.5`` or non-finite) are scrubbed with
    ``torch.where`` before any arithmetic so ``nan / ±inf / ±1e6`` produce exact ``0.0`` value and
    exact ``0.0`` gradient in both the asymmetric critic and analytical DCBF obstacle costs.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from supermimic.data.step_outcome_buffer import (
    CONTACT_XI_DIM,
    DEFAULT_STEP_OUTCOME_THRESHOLDS,
    LABEL_SOURCE_REAL_SIM,
    LEG_JOINT_DIM,
    LEG_QPOS_SLICE,
    LEG_QVEL_SLICE,
    StepOutcomeThresholds,
    normalize_contact_xi,
)
from supermimic.planner.footstep_sampler_np import (
    SAMPLER_ACTIVE_U1_SLICE,
    SAMPLER_CONTACT_XI_DIM,
    SAMPLER_DEFAULT_NUM_OBS_SLOTS,
    SAMPLER_DEFAULT_NUM_WAYPOINTS,
    SAMPLER_EMODE_SLICE,
    SAMPLER_HORIZON_STEPS,
    SAMPLER_NUM_MODES,
    SAMPLER_OBS_STATE_DIM,
    SAMPLER_OBS_STATE_WITH_XI_DIM,
    SAMPLER_OBS_TUBE_DIM,
    SAMPLER_OBS_TUBE_FEAT_DIM,
    SAMPLER_OBS_TUBE_VALID_IDX,
    SAMPLER_PEL_POSE_SLICE,
    SAMPLER_SCHEMA_VERSION,
    SAMPLER_SW_POSE_SLICE,
    SAMPLER_TIMING_SLICE,
    SAMPLER_WAYPOINT_DIM,
    SAMPLER_XI_CONTACT_SLICE,
    SAMPLER_XI_DCM_SLICE,
)
from supermimic.planner.landability_np import (
    LANDABILITY_SCHEMA_VERSION,
)
from supermimic.planner.types import (
    G1_COM_HEIGHT,
    G1_ELLIPSOID_LIMIT,
    G1_FOOT_COLLISION_RADIUS,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_OMEGA_0,
    G1_RETARGET_PHI_MAX,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    G1_UPPER_BODY_RADIUS,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
)
from supermimic.policy.footstep_planner_net import (
    FootstepSamplerNet,
    FootstepSamplerNetCfg,
    compute_swing_sign_schedule_torch,
    extract_landability_obs_core_torch,
    infer_mode_from_emode_torch,
    infer_phi_from_timing_torch,
    pretanh_to_physical_torch,
    project_steps_kinematics_torch,
    quantize_step_duration_torch,
    split_raw_sampler_output_torch,
)
from supermimic.world_model.landability import (
    LandabilityHead,
    build_step_query,
    compute_file_sha256,
    pack_base_state,
)

# ---------------------------------------------------------------------------
# Canonical Constants
# ---------------------------------------------------------------------------

SAMPLER_RL_SCHEMA_VERSION: int = 1
PRIV_STATE_DIM: int = 71
PRIV_XI_DIM: int = 41
PRIV_ERR_DIM: int = 84
PRIV_TOTAL_DIM: int = PRIV_STATE_DIM + PRIV_XI_DIM + PRIV_ERR_DIM  # 196
V3_CRITIC_IN_DIM: int = PRIV_STATE_DIM + 17 + PRIV_XI_DIM + PRIV_ERR_DIM  # 213

_DEFAULT_DS_DURATION_S: float = 0.05
_DCM_CAPTURE_MARGIN_M: float = 0.145
_TUBE_MAX_SENTINEL: float = -1.0e9
_LOG_2PI: float = math.log(2.0 * math.pi)
_LOG_2: float = math.log(2.0)
_BIFURCATION_SIDE_EPS_M: float = 0.03
_BIFURCATION_MIN_SPREAD_M: float = 0.12

ROLLOUT_OUTPUT_KEYS: tuple[str, ...] = (
    "wm_return",
    "survival_final",
    "survival_mean",
    "v_h",
    "discounted_v_h",
    "total_return",
    "rew_mean",
    "fall_prob",
    "e_land_xy",
    "e_land_yaw",
    "has_td",
    "touchdown_count",
    "peak_tilt_rad",
    "max_slip",
    "max_torque_ratio",
    "e_dcm_mean",
    "e_dcm_td",
    "final_queue_len",
    "final_state",
    "final_e_step_priv",
    "start_e_step_priv",
    "final_sole_l_xy",
    "final_sole_r_xy",
    "final_sole_l_yaw",
    "final_sole_r_yaw",
    "final_plan",
)

assert PRIV_TOTAL_DIM == 196
assert V3_CRITIC_IN_DIM == 213
assert CONTACT_XI_DIM == SAMPLER_CONTACT_XI_DIM == 6
assert LEG_JOINT_DIM == 12


# ---------------------------------------------------------------------------
# 1. Configuration Dataclass (re-exported by supermimic.config without mjlab)
# ---------------------------------------------------------------------------


@dataclass
class FootstepSamplerRLCfg:
    """Configuration for Stage 2 derivative-free RL fine-tuning of ``FootstepSamplerNet`` (M3)."""

    # Algorithm & replanning cadence
    algo: Literal["ppo", "reinforce"] = "ppo"
    horizon: int = 36
    dt: float = 0.02
    replan_period_s: float = 0.08
    gamma: float = 0.99
    gae_lambda: float = 0.95
    default_ds_hold_s: float = 0.60
    phi_lock_threshold: float = G1_RETARGET_PHI_MAX

    # Optimization
    ppo_clip: float = 0.2
    ppo_epochs: int = 4
    num_minibatches: int = 4
    value_clip: float | None = None
    value_loss_coef: float = 0.5
    smooth_l1_beta: float = 1.0
    grad_clip: float = 1.0
    lr_actor: float = 1.0e-4
    lr_critic: float = 3.0e-4
    weight_decay: float = 1.0e-4
    normalize_advantages: bool = True
    target_kl: float | None = 0.05
    apply_xi_aug_in_rl: bool = False

    # Asymmetric privileged critic (training-only: onboard obs + s(71) + xi(41) + e_step_priv(84))
    critic_hidden: tuple[int, ...] = (512, 256)
    critic_use_layernorm: bool = True
    critic_obs_hidden_dim: int = 64
    critic_path_conv_channels: int = 24
    critic_path_conv_kernel: int = 3
    critic_path_hidden_dim: int = 64
    critic_tube_hidden_dim: int = 32
    priv_state_dim: int = PRIV_STATE_DIM
    priv_xi_dim: int = PRIV_XI_DIM
    priv_err_dim: int = PRIV_ERR_DIM

    # 8 composite step-level reward weights (spec §5.3 Stage 2 table)
    # 1) Path arc-length progress + v_ref speed matching (u_1..u_4, anti-collapse)
    w_path_progress: float = 2.0
    w_v_ref: float = 1.0
    # 2) Path lateral / decoupled heading tracking + terminal stop precision (u_1..u_4)
    w_path_lat: float = 2.0
    w_path_yaw: float = 1.0
    w_terminal_stop: float = 2.0
    # 3) Closed-loop WM short-horizon return + survival c_t (u_1..u_2, H = 36)
    w_wm_return: float = 1.0
    w_survival: float = 1.0
    # 4) Terminal value truncation gamma^H * c_H * min(v1, v2) (strictly separated from wm_return)
    w_v_h: float = 1.0
    # 5) Far analytical path / LIPM-DCM / dynamic obstacle tube DCBF / kinematics (u_3..u_4)
    w_far_path: float = 1.0
    w_far_dcm: float = 1.5
    w_far_obs_dcbf: float = 3.0
    w_far_kin: float = 5.0
    far_obs_include_near: bool = True
    # 6) Frozen pure real_sim LandabilityHead safety margin penalty (u_1 + chained u_2)
    use_landability: bool = True
    w_landability: float = 2.0
    w_land_feasible: float = 1.0
    w_land_tilt: float = 1.5
    w_land_xy: float = 1.0
    w_land_yaw: float = 0.5
    w_land_slip: float = 1.0
    w_land_torque: float = 1.0
    w_land_dcm: float = 0.5
    w_land_fall: float = 2.0
    land_u2_discount: float = 0.5
    # 7) KL-to-BC trust region (exact analytical KL in actor objective by default; no double-count)
    w_kl_bc: float = 0.2
    kl_bc_min: float = 0.02
    kl_bc_max: float = 5.0
    kl_bc_target: float = 0.15
    kl_bc_adaptive: bool = True
    kl_bc_adapt_factor: float = 1.5
    kl_pi_weight: float = 1.0
    kl_cont_weight: float = 1.0
    kl_stop_weight: float = 1.0
    kl_first_swing_weight: float = 1.0
    kl_stop_mask_mode: Literal["ref_expected", "actor_expected", "none"] = "ref_expected"
    include_kl_in_reward: bool = False
    # 8) Multimodal entropy regularization (exact analytical bonus in actor objective by default)
    w_ent_pi: float = 0.05
    w_ent_cont: float = 0.01
    w_ent_stop: float = 0.005
    w_ent_first_swing: float = 0.005
    include_entropy_in_reward: bool = False

    # Action distribution bounds & tanh Jacobian
    log_std_min: float = -4.0
    log_std_max: float = 0.5
    tanh_eps: float = 1.0e-6
    use_tanh_jacobian: bool = True

    # Safety, anti-collapse & periodic real-sim correlation thresholds
    sim_corr_interval: int = 50
    sim_corr_num_samples: int = 256
    sim_corr_min_spearman: float = 0.60
    sim_corr_min_top1: float = 0.50
    sim_corr_kl_boost: float = 1.5
    min_mean_stride_m: float = 0.08
    max_tilt_warn_deg: float = 20.0
    min_eff_modes_warn: float = 1.3
    obs_clearance_margin_m: float = 0.08
    dcbf_alpha: float = 0.5
    require_strict_v3: bool = True
    require_sha_match: bool = True

    @property
    def priv_dim(self) -> int:
        """Total concatenated privileged critic dimension ``71 + 41 + 84 = 196``."""
        return int(self.priv_state_dim) + int(self.priv_xi_dim) + int(self.priv_err_dim)

    @property
    def replan_period_ticks(self) -> int:
        """Discrete control ticks between mid-swing replans (``round(0.08 / 0.02) = 4``)."""
        return max(1, round(float(self.replan_period_s) / float(self.dt)))

    def __post_init__(self) -> None:
        self.algo = str(self.algo).lower()  # type: ignore[assignment]
        if self.algo not in ("ppo", "reinforce"):
            raise ValueError(f"algo must be 'ppo' or 'reinforce', got {self.algo!r}.")
        self.kl_stop_mask_mode = str(self.kl_stop_mask_mode).lower()  # type: ignore[assignment]
        if self.kl_stop_mask_mode not in ("ref_expected", "actor_expected", "none"):
            raise ValueError(
                "kl_stop_mask_mode must be 'ref_expected', 'actor_expected', or 'none', "
                f"got {self.kl_stop_mask_mode!r}."
            )

        self.horizon = int(self.horizon)
        self.ppo_epochs = int(self.ppo_epochs)
        self.num_minibatches = int(self.num_minibatches)
        self.critic_hidden = tuple(int(h) for h in self.critic_hidden)
        self.critic_obs_hidden_dim = int(self.critic_obs_hidden_dim)
        self.critic_path_conv_channels = int(self.critic_path_conv_channels)
        self.critic_path_conv_kernel = int(self.critic_path_conv_kernel)
        self.critic_path_hidden_dim = int(self.critic_path_hidden_dim)
        self.critic_tube_hidden_dim = int(self.critic_tube_hidden_dim)
        self.priv_state_dim = int(self.priv_state_dim)
        self.priv_xi_dim = int(self.priv_xi_dim)
        self.priv_err_dim = int(self.priv_err_dim)
        self.sim_corr_interval = int(self.sim_corr_interval)
        self.sim_corr_num_samples = int(self.sim_corr_num_samples)

        for name in (
            "horizon",
            "ppo_epochs",
            "num_minibatches",
            "critic_obs_hidden_dim",
            "critic_path_conv_channels",
            "critic_path_conv_kernel",
            "critic_path_hidden_dim",
            "critic_tube_hidden_dim",
            "priv_state_dim",
            "priv_xi_dim",
            "priv_err_dim",
            "sim_corr_interval",
            "sim_corr_num_samples",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}.")
        if (self.critic_path_conv_kernel % 2) != 1:
            raise ValueError(
                f"critic_path_conv_kernel must be odd, got {self.critic_path_conv_kernel}."
            )
        if any(h < 1 for h in self.critic_hidden):
            raise ValueError(f"critic_hidden entries must be >= 1, got {self.critic_hidden}.")

        for name in (
            "dt",
            "replan_period_s",
            "ppo_clip",
            "smooth_l1_beta",
            "lr_actor",
            "lr_critic",
            "kl_bc_target",
            "max_tilt_warn_deg",
        ):
            val = float(getattr(self, name))
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"{name} must be finite and > 0, got {val}.")

        if self.value_clip is not None:
            vc = float(self.value_clip)
            if not (math.isfinite(vc) and vc > 0.0):
                raise ValueError(f"value_clip must be None or finite > 0, got {self.value_clip}.")
            self.value_clip = vc
        if self.target_kl is not None:
            tk = float(self.target_kl)
            if not (math.isfinite(tk) and tk > 0.0):
                raise ValueError(f"target_kl must be None or finite > 0, got {self.target_kl}.")
            self.target_kl = tk

        for name in ("gamma", "gae_lambda", "phi_lock_threshold", "dcbf_alpha", "sim_corr_min_top1"):
            val = float(getattr(self, name))
            if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val}.")

        sp_min = float(self.sim_corr_min_spearman)
        if not (math.isfinite(sp_min) and -1.0 <= sp_min <= 1.0):
            raise ValueError(f"sim_corr_min_spearman must be in [-1, 1], got {sp_min}.")

        for name in (
            "default_ds_hold_s",
            "value_loss_coef",
            "grad_clip",
            "weight_decay",
            "w_path_progress",
            "w_v_ref",
            "w_path_lat",
            "w_path_yaw",
            "w_terminal_stop",
            "w_wm_return",
            "w_survival",
            "w_v_h",
            "w_far_path",
            "w_far_dcm",
            "w_far_obs_dcbf",
            "w_far_kin",
            "w_landability",
            "w_land_feasible",
            "w_land_tilt",
            "w_land_xy",
            "w_land_yaw",
            "w_land_slip",
            "w_land_torque",
            "w_land_dcm",
            "w_land_fall",
            "land_u2_discount",
            "w_kl_bc",
            "kl_bc_min",
            "kl_bc_max",
            "kl_pi_weight",
            "kl_cont_weight",
            "kl_stop_weight",
            "kl_first_swing_weight",
            "w_ent_pi",
            "w_ent_cont",
            "w_ent_stop",
            "w_ent_first_swing",
            "min_mean_stride_m",
            "obs_clearance_margin_m",
        ):
            val = float(getattr(self, name))
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {val}.")

        if float(self.kl_bc_min) > float(self.kl_bc_max):
            raise ValueError(
                f"kl_bc_min ({self.kl_bc_min}) must be <= kl_bc_max ({self.kl_bc_max})."
            )
        if not (math.isfinite(float(self.kl_bc_adapt_factor)) and float(self.kl_bc_adapt_factor) >= 1.0):
            raise ValueError(
                f"kl_bc_adapt_factor must be finite and >= 1.0, got {self.kl_bc_adapt_factor}."
            )
        if not (math.isfinite(float(self.sim_corr_kl_boost)) and float(self.sim_corr_kl_boost) >= 1.0):
            raise ValueError(
                f"sim_corr_kl_boost must be finite and >= 1.0, got {self.sim_corr_kl_boost}."
            )
        if not (math.isfinite(float(self.min_eff_modes_warn)) and float(self.min_eff_modes_warn) >= 1.0):
            raise ValueError(
                f"min_eff_modes_warn must be finite and >= 1.0, got {self.min_eff_modes_warn}."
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
# 2. Freeze, Checksum Audit & Provenance Validation Utilities
# ---------------------------------------------------------------------------


def freeze_module(mod: nn.Module) -> nn.Module:
    """Switch ``mod`` to ``eval()`` and set ``requires_grad_(False)`` on all parameters."""
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


def assert_module_frozen(mod: nn.Module, *, name: str = "module") -> None:
    """Raise ``RuntimeError`` if ``mod`` (or any submodule) is in train mode or has grad params."""
    for sub_name, sub in mod.named_modules():
        if sub.training:
            label = f"{name}.{sub_name}" if sub_name else name
            raise RuntimeError(f"Expected frozen module {label!r} in eval() mode, found training=True.")
    for p_name, p in mod.named_parameters():
        if p.requires_grad:
            raise RuntimeError(
                f"Expected frozen parameter '{name}.{p_name}' with requires_grad=False, got True."
            )


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(f"{arr.dtype}:{tuple(arr.shape)}:".encode("ascii"))
    if arr.numel() > 0:
        # Flatten before uint8 view so 0-D scalar buffers (e.g. temperature) and bfloat16/bool work.
        raw_bytes = arr.reshape(-1).view(torch.uint8).numpy().tobytes()
        h.update(raw_bytes)
    return h.hexdigest()


def snapshot_module_checksums(mod: nn.Module) -> dict[str, str]:
    """Capture SHA-256 checksums of **both** parameters and buffers (including normalizers)."""
    snap: dict[str, str] = {}
    for k, p in mod.named_parameters():
        snap[f"param:{k}"] = _tensor_sha256(p)
    for k, b in mod.named_buffers():
        snap[f"buffer:{k}"] = _tensor_sha256(b)
    return snap


def verify_module_unchanged(
    mod: nn.Module,
    snapshot: Mapping[str, str],
    *,
    name: str = "module",
    raise_on_diff: bool = True,
) -> list[str]:
    """Verify no parameter or buffer of ``mod`` drifted from ``snapshot``."""
    cur = snapshot_module_checksums(mod)
    diffs: list[str] = []
    for k in sorted(set(snapshot.keys()) | set(cur.keys())):
        if k not in cur:
            diffs.append(f"missing:{k}")
        elif k not in snapshot:
            diffs.append(f"extra:{k}")
        elif cur[k] != snapshot[k]:
            diffs.append(f"changed:{k}")
    if diffs and raise_on_diff:
        preview = ", ".join(diffs[:8])
        suffix = f" (+{len(diffs) - 8} more)" if len(diffs) > 8 else ""
        raise RuntimeError(f"Frozen module {name!r} mutated ({len(diffs)} diffs): {preview}{suffix}.")
    return diffs


def validate_v3_checkpoint(
    ckpt_or_path: str | os.PathLike[str] | Mapping[str, Any],
    *,
    strict_v3: bool = True,
) -> dict[str, Any]:
    """Validate that a checkpoint dict/file is a discrete 17-D ``footstep_walk_v3`` checkpoint.

    When ``strict_v3=True``, hard-rejects legacy v2 single-head (``141-D`` / missing ``mlp2``)
    critics, missing ``target_critic``, or missing ``wm.contact_head.*``.
    """
    ckpt_sha: str | None = None
    if isinstance(ckpt_or_path, (str, os.PathLike)):
        src = Path(ckpt_or_path)
        if not src.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {src}")
        ckpt_sha = compute_file_sha256(src)
        ck = torch.load(os.fspath(src), map_location="cpu", weights_only=False)
    elif isinstance(ckpt_or_path, Mapping):
        ck = ckpt_or_path
    else:
        raise TypeError(
            f"Expected checkpoint path or dict/Mapping, got {type(ckpt_or_path).__name__}."
        )

    if not isinstance(ck, Mapping) or "policy" not in ck:
        raise ValueError("Expected checkpoint mapping containing a 'policy' state_dict.")
    if not isinstance(ck["policy"], Mapping):
        raise TypeError(
            f"Expected checkpoint 'policy' to be a state_dict mapping, got {type(ck['policy']).__name__}."
        )

    pol_sd = ck["policy"]
    cfg = ck.get("config") if isinstance(ck.get("config"), Mapping) else {}
    pol_cfg = cfg.get("policy") if isinstance(cfg.get("policy"), Mapping) else {}
    env_cfg = cfg.get("env") if isinstance(cfg.get("env"), Mapping) else {}
    cri_cfg = cfg.get("critic") if isinstance(cfg.get("critic"), Mapping) else {}

    cmd_scale = pol_sd.get("cmd_scale")
    cmd_scale_is_17 = cmd_scale is not None and tuple(getattr(cmd_scale, "shape", ())) == (17,)
    is_fs_cfg = bool(
        cfg.get("footstep_walk", False)
        or pol_cfg.get("footstep_walk", False)
        or env_cfg.get("footstep_walk", False)
    )
    if not (is_fs_cfg or cmd_scale_is_17):
        gdim = pol_cfg.get("goal_dim", "unknown")
        raise ValueError(
            f"Checkpoint is not a discrete 17-D footstep_walk checkpoint (goal_dim={gdim!r})."
        )

    wm_sd = ck.get("wm") if isinstance(ck.get("wm"), Mapping) else {}
    cri_sd = ck.get("critic") if isinstance(ck.get("critic"), Mapping) else {}
    tgt_sd = ck.get("target_critic") if isinstance(ck.get("target_critic"), Mapping) else {}

    has_wm = bool(wm_sd)
    has_contact_head = any(str(k).startswith("contact_head.") for k in wm_sd)
    has_critic = bool(cri_sd)
    has_twin_critic = any(str(k).startswith("mlp2.") for k in cri_sd)
    has_critic_layernorm = any(
        str(k).startswith("mlp.net.1.") and getattr(v, "ndim", 0) == 1 for k, v in cri_sd.items()
    )
    has_target_critic = bool(tgt_sd)
    target_has_twin = any(str(k).startswith("mlp2.") for k in tgt_sd)

    cri_w0 = cri_sd.get("mlp.net.0.weight")
    critic_in_dim = (
        int(cri_w0.shape[1]) if (cri_w0 is not None and getattr(cri_w0, "ndim", 0) == 2) else None
    )
    tgt_w0 = tgt_sd.get("mlp.net.0.weight")
    target_critic_in_dim = (
        int(tgt_w0.shape[1]) if (tgt_w0 is not None and getattr(tgt_w0, "ndim", 0) == 2) else None
    )
    critic_err_dim = int(cri_cfg["err_dim"]) if "err_dim" in cri_cfg else None

    failures: list[str] = []
    if not has_wm:
        failures.append("missing 'wm' state_dict")
    if not has_contact_head:
        failures.append("missing 'wm.contact_head.*'")
    if not has_critic:
        failures.append("missing 'critic' state_dict")
    if not has_twin_critic:
        failures.append("missing twin critic 'critic.mlp2.*'")
    if critic_in_dim is not None and critic_in_dim != V3_CRITIC_IN_DIM:
        failures.append(f"critic input dim={critic_in_dim} != {V3_CRITIC_IN_DIM} (v2 is 141-D)")
    elif critic_in_dim is None:
        failures.append("missing 'critic.mlp.net.0.weight' (cannot verify 213-D critic input)")
    if not has_target_critic:
        failures.append("missing 'target_critic' state_dict")
    elif not target_has_twin:
        failures.append("missing twin 'target_critic.mlp2.*'")
    elif target_critic_in_dim is not None and target_critic_in_dim != V3_CRITIC_IN_DIM:
        failures.append(f"target_critic input dim={target_critic_in_dim} != {V3_CRITIC_IN_DIM}")

    is_full_v3 = len(failures) == 0
    if is_full_v3:
        generation = "footstep_walk_v3"
    elif critic_in_dim == 141 or critic_err_dim == 12 or (has_critic and not has_twin_critic and not has_contact_head):
        generation = "footstep_walk_v2"
    else:
        generation = "footstep_walk_incomplete_v3"

    if strict_v3 and not is_full_v3:
        raise ValueError(
            f"Strict footstep_walk_v3 validation failed (generation={generation!r}): "
            + "; ".join(failures)
        )

    iter_raw = ck.get("iteration")
    iteration = int(iter_raw) if isinstance(iter_raw, (int, float)) else None
    return {
        "is_v3": is_full_v3,
        "generation": generation,
        "has_wm": has_wm,
        "has_contact_head": has_contact_head,
        "has_critic": has_critic,
        "has_twin_critic": has_twin_critic,
        "has_critic_layernorm": has_critic_layernorm,
        "has_target_critic": has_target_critic,
        "target_has_twin": target_has_twin,
        "critic_in_dim": critic_in_dim,
        "target_critic_in_dim": target_critic_in_dim,
        "critic_err_dim": critic_err_dim,
        "has_footstep_curriculum": isinstance(ck.get("footstep_curriculum"), Mapping),
        "iteration": iteration,
        "policy_ckpt_sha": ckpt_sha,
        "failures": failures,
    }


def validate_landability_checkpoint(
    land_ckpt_or_model: str | os.PathLike[str] | Mapping[str, Any] | LandabilityHead,
    *,
    expected_policy_ckpt_sha: str | None = None,
    require_sha_match: bool = True,
) -> dict[str, Any]:
    """Enforce ``label_source == 'real_sim'`` (Decision C3) and ``policy_ckpt_sha`` match (D2)."""
    land_sha: str | None = None
    if isinstance(land_ckpt_or_model, LandabilityHead):
        label_source = str(land_ckpt_or_model.label_source)
        policy_sha = str(land_ckpt_or_model.policy_ckpt_sha)
        schema_ver = int(land_ckpt_or_model.schema_version)
    else:
        if isinstance(land_ckpt_or_model, (str, os.PathLike)):
            src = Path(land_ckpt_or_model)
            if not src.is_file():
                raise FileNotFoundError(f"Landability checkpoint not found: {src}")
            land_sha = compute_file_sha256(src)
            payload = torch.load(os.fspath(src), map_location="cpu", weights_only=False)
        elif isinstance(land_ckpt_or_model, Mapping):
            payload = land_ckpt_or_model
        else:
            raise TypeError(
                "Expected LandabilityHead, checkpoint path, or mapping; "
                f"got {type(land_ckpt_or_model).__name__}."
            )
        if not isinstance(payload, Mapping):
            raise TypeError(f"Expected checkpoint mapping, got {type(payload).__name__}.")
        if "schema_version" in payload:
            schema_ver = int(payload["schema_version"])
            if schema_ver != LANDABILITY_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported LandabilityHead schema_version={schema_ver}; "
                    f"expected {LANDABILITY_SCHEMA_VERSION}."
                )
        else:
            schema_ver = LANDABILITY_SCHEMA_VERSION

        if "label_source" not in payload:
            raise ValueError("Landability checkpoint missing required 'label_source' field.")
        label_source = str(payload["label_source"])
        meta = payload.get("metadata")
        if meta is not None:
            if not isinstance(meta, Mapping):
                raise TypeError(
                    f"Landability checkpoint 'metadata' must be a mapping, got {type(meta).__name__}."
                )
            if "label_source" in meta and str(meta["label_source"]) != LABEL_SOURCE_REAL_SIM:
                raise ValueError(
                    f"Landability checkpoint metadata has forbidden label_source="
                    f"{meta['label_source']!r}; Decision C3 requires {LABEL_SOURCE_REAL_SIM!r}."
                )
            if "schema_version" in meta and int(meta["schema_version"]) != LANDABILITY_SCHEMA_VERSION:
                raise ValueError(
                    f"Landability checkpoint metadata schema_version={meta['schema_version']} "
                    f"!= {LANDABILITY_SCHEMA_VERSION}."
                )
        sha_top = payload.get("policy_ckpt_sha")
        sha_meta = meta.get("policy_ckpt_sha") if isinstance(meta, Mapping) else None
        if sha_top is not None and sha_meta is not None and str(sha_top) != str(sha_meta):
            raise ValueError(
                f"Landability checkpoint internal policy_ckpt_sha mismatch: "
                f"top={sha_top!r} vs metadata={sha_meta!r}."
            )
        policy_sha = str(sha_top if sha_top is not None else (sha_meta or ""))

    if label_source != LABEL_SOURCE_REAL_SIM:
        raise ValueError(
            f"Forbidden LandabilityHead label_source={label_source!r}; "
            f"Decision C3 requires pure {LABEL_SOURCE_REAL_SIM!r} labels."
        )

    sha_matched: bool | None = None
    if expected_policy_ckpt_sha is not None:
        exp = str(expected_policy_ckpt_sha)
        if require_sha_match:
            if not exp:
                raise ValueError(
                    "expected_policy_ckpt_sha is empty while require_sha_match=True (Decision D2)."
                )
            if not policy_sha:
                raise ValueError(
                    "Landability checkpoint has empty policy_ckpt_sha while require_sha_match=True "
                    f"(expected {exp!r}; Decision D2 forbids unverified cross-checkpoint reuse)."
                )
            if policy_sha != exp:
                raise ValueError(
                    f"Landability checkpoint policy_ckpt_sha mismatch (Decision D2): "
                    f"got {policy_sha!r}, expected {exp!r}."
                )
        sha_matched = bool(exp) and (policy_sha == exp)

    return {
        "schema_version": schema_ver,
        "label_source": label_source,
        "policy_ckpt_sha": policy_sha,
        "landability_ckpt_sha": land_sha,
        "sha_matched": sha_matched,
    }


# ---------------------------------------------------------------------------
# 3. Unified @torch.no_grad() Rollout Backend Abstraction
# ---------------------------------------------------------------------------


def _slice_plan_dict(plan: Mapping[str, torch.Tensor], idx: Any) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in plan.items() if isinstance(v, torch.Tensor)}


def _move_plan_dict(
    plan: Mapping[str, torch.Tensor], device: str | torch.device
) -> dict[str, torch.Tensor]:
    dev = torch.device(device)
    return {
        k: (v.to(device=dev) if isinstance(v, torch.Tensor) else v) for k, v in plan.items()
    }


@dataclass
class RolloutStartBatch:
    """Start states & onboard/privileged inputs for ``evaluate_footstep_candidates`` / RL steps."""

    obs_state: torch.Tensor  # (B, 34|40) onboard sampler state in live F_stance
    path_waypoints: torch.Tensor  # (B, N, 6) [x, y, cos_psi, sin_psi, v_ref, is_terminal]
    obs_tubes: torch.Tensor  # (B, M, 7) [cx, cy, vx, vy, r, sigma_v, valid_mask]
    state: torch.Tensor  # (B, 71) privileged simulator state
    xi: torch.Tensor  # (B, 41) privileged SimContext
    e_step_priv: torch.Tensor  # (B, 84) privileged step error features
    obs_hist: torch.Tensor  # (B, H_hist * 93) policy observation history
    prev_action: torch.Tensor  # (B, 29)
    plan: dict[str, torch.Tensor]  # 17-key footstep plan state dict
    prev_prev_action: torch.Tensor | None = None  # (B, 29)
    xi_hat: torch.Tensor | None = None  # (B, 6) estimated normalized contact xi[0:6]
    q_legs: torch.Tensor | None = None  # (B, 12) raw leg joint angles
    dq_legs: torch.Tensor | None = None  # (B, 12) raw leg joint velocities
    active_u1_t_dur: torch.Tensor | None = None  # (B,) active step-1 duration T_1
    active_stop_1: torch.Tensor | None = None  # (B,) active step-1 stop flag {0, 1}
    replan_mask: torch.Tensor | None = None  # (B,) bool mask of active replan rows

    @property
    def batch_size(self) -> int:
        return int(self.obs_state.shape[0])

    @property
    def device(self) -> torch.device:
        return self.obs_state.device

    def to(self, device: str | torch.device) -> RolloutStartBatch:
        dev = torch.device(device)

        def _mv(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.to(device=dev)

        return RolloutStartBatch(
            obs_state=self.obs_state.to(device=dev),
            path_waypoints=self.path_waypoints.to(device=dev),
            obs_tubes=self.obs_tubes.to(device=dev),
            state=self.state.to(device=dev),
            xi=self.xi.to(device=dev),
            e_step_priv=self.e_step_priv.to(device=dev),
            obs_hist=self.obs_hist.to(device=dev),
            prev_action=self.prev_action.to(device=dev),
            plan=_move_plan_dict(self.plan, dev),
            prev_prev_action=_mv(self.prev_prev_action),
            xi_hat=_mv(self.xi_hat),
            q_legs=_mv(self.q_legs),
            dq_legs=_mv(self.dq_legs),
            active_u1_t_dur=_mv(self.active_u1_t_dur),
            active_stop_1=_mv(self.active_stop_1),
            replan_mask=_mv(self.replan_mask),
        )

    def slice(self, idx: Any) -> RolloutStartBatch:
        def _sl(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t[idx]

        return RolloutStartBatch(
            obs_state=self.obs_state[idx],
            path_waypoints=self.path_waypoints[idx],
            obs_tubes=self.obs_tubes[idx],
            state=self.state[idx],
            xi=self.xi[idx],
            e_step_priv=self.e_step_priv[idx],
            obs_hist=self.obs_hist[idx],
            prev_action=self.prev_action[idx],
            plan=_slice_plan_dict(self.plan, idx),
            prev_prev_action=_sl(self.prev_prev_action),
            xi_hat=_sl(self.xi_hat),
            q_legs=_sl(self.q_legs),
            dq_legs=_sl(self.dq_legs),
            active_u1_t_dur=_sl(self.active_u1_t_dur),
            active_stop_1=_sl(self.active_stop_1),
            replan_mask=_sl(self.replan_mask),
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> RolloutStartBatch:
        required = (
            "obs_state",
            "path_waypoints",
            "obs_tubes",
            "state",
            "xi",
            "e_step_priv",
            "obs_hist",
            "prev_action",
            "plan",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise KeyError(f"RolloutStartBatch mapping missing required keys: {missing}.")
        return cls(
            obs_state=data["obs_state"],
            path_waypoints=data["path_waypoints"],
            obs_tubes=data["obs_tubes"],
            state=data["state"],
            xi=data["xi"],
            e_step_priv=data["e_step_priv"],
            obs_hist=data["obs_hist"],
            prev_action=data["prev_action"],
            plan=dict(data["plan"]),
            prev_prev_action=data.get("prev_prev_action"),
            xi_hat=data.get("xi_hat"),
            q_legs=data.get("q_legs"),
            dq_legs=data.get("dq_legs"),
            active_u1_t_dur=data.get("active_u1_t_dur", data.get("active_t1")),
            active_stop_1=data.get("active_stop_1", data.get("active_stop1")),
            replan_mask=data.get("replan_mask"),
        )


@dataclass
class Plan4Step:
    """External ``K = 4`` footstep queue candidate handed to a :class:`RolloutBackend`."""

    steps_4: torch.Tensor  # (B, K, 4) [dx, dy, dpsi, T_k] (relative=True) or [x_w, y_w, psi_w, T_k]
    stop_4: torch.Tensor  # (B, K) monotone binary {0.0, 1.0}
    first_swing_is_left: torch.Tensor  # (B,) bool or float {0.0, 1.0}
    mode_idx: torch.Tensor | None = None  # (B,) int64 selected sampler mode index
    relative: bool = True
    raw_steps_4: torch.Tensor | None = None  # (B, K, 4) optional pre-projection steps for kin hinge

    def slice(self, idx: Any) -> Plan4Step:
        return Plan4Step(
            steps_4=self.steps_4[idx],
            stop_4=self.stop_4[idx],
            first_swing_is_left=self.first_swing_is_left[idx],
            mode_idx=None if self.mode_idx is None else self.mode_idx[idx],
            relative=self.relative,
            raw_steps_4=None if self.raw_steps_4 is None else self.raw_steps_4[idx],
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> Plan4Step:
        for req in ("steps_4", "stop_4", "first_swing_is_left"):
            if req not in data:
                raise KeyError(f"Plan4Step mapping missing required key {req!r}.")
        return cls(
            steps_4=data["steps_4"],
            stop_4=data["stop_4"],
            first_swing_is_left=data["first_swing_is_left"],
            mode_idx=data.get("mode_idx"),
            relative=bool(data.get("relative", True)),
            raw_steps_4=data.get("raw_steps_4"),
        )


def _coerce_start_batch(start_batch: RolloutStartBatch | Mapping[str, Any]) -> RolloutStartBatch:
    if isinstance(start_batch, RolloutStartBatch):
        return start_batch
    if isinstance(start_batch, Mapping):
        return RolloutStartBatch.from_mapping(start_batch)
    raise TypeError(
        f"Expected RolloutStartBatch or dict/Mapping, got {type(start_batch).__name__}."
    )


def _coerce_plan_4step(plan_4step: Plan4Step | Mapping[str, Any]) -> Plan4Step:
    if isinstance(plan_4step, Plan4Step):
        return plan_4step
    if isinstance(plan_4step, Mapping):
        return Plan4Step.from_mapping(plan_4step)
    raise TypeError(f"Expected Plan4Step or dict/Mapping, got {type(plan_4step).__name__}.")


def _detach_rollout_dict(out: Mapping[str, Any]) -> dict[str, Any]:
    detached: dict[str, Any] = {}
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            detached[k] = v.detach()
        elif isinstance(v, Mapping):
            detached[k] = {
                sk: (sv.detach() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()
            }
        else:
            detached[k] = v
    return detached


def _fill_default_rollout_schema(
    raw: Mapping[str, Any],
    sb: RolloutStartBatch,
    *,
    horizon: int,
    gamma: float,
) -> dict[str, Any]:
    """Normalize backend output dict so WM and real-sim backends expose uniform keys."""
    out = _detach_rollout_dict(raw)
    bsz = sb.batch_size
    dev = sb.state.device
    dtype = torch.float32
    zeros_b = torch.zeros((bsz,), device=dev, dtype=dtype)
    ones_b = torch.ones((bsz,), device=dev, dtype=dtype)
    zeros_b2 = torch.zeros((bsz, 2), device=dev, dtype=dtype)

    if "wm_return" not in out:
        if "sim_return" in out:
            out["wm_return"] = out["sim_return"]
        elif "return" in out:
            out["wm_return"] = out["return"]
        else:
            out["wm_return"] = zeros_b
    wm_ret = out["wm_return"].to(device=dev, dtype=dtype)
    out["wm_return"] = wm_ret

    surv_final = out.setdefault("survival_final", ones_b).to(device=dev, dtype=dtype)
    out["survival_final"] = surv_final
    out.setdefault("survival_mean", surv_final)
    v_h = out.setdefault("v_h", zeros_b).to(device=dev, dtype=dtype)
    out["v_h"] = v_h
    disc_v_h = out.get("discounted_v_h")
    if disc_v_h is None:
        disc_v_h = (float(gamma) ** int(horizon)) * surv_final * v_h
    out["discounted_v_h"] = disc_v_h.to(device=dev, dtype=dtype)
    out.setdefault("total_return", wm_ret + out["discounted_v_h"])
    out.setdefault("rew_mean", wm_ret / float(max(1, int(horizon))))
    out.setdefault("fall_prob", (1.0 - surv_final).clamp(0.0, 1.0))
    out.setdefault("e_land_xy", zeros_b)
    out.setdefault("e_land_yaw", zeros_b)
    out.setdefault("has_td", torch.zeros((bsz,), device=dev, dtype=torch.bool))
    out.setdefault("touchdown_count", zeros_b)
    out.setdefault("peak_tilt_rad", zeros_b)
    out.setdefault("max_slip", zeros_b)
    out.setdefault("max_torque_ratio", zeros_b)
    out.setdefault("e_dcm_mean", zeros_b)
    out.setdefault("e_dcm_td", zeros_b)
    out.setdefault("final_queue_len", torch.zeros((bsz,), device=dev, dtype=torch.int64))
    out.setdefault("final_state", sb.state.detach())
    out.setdefault("final_e_step_priv", sb.e_step_priv.detach())
    out.setdefault("start_e_step_priv", sb.e_step_priv.detach())
    out.setdefault("final_sole_l_xy", zeros_b2)
    out.setdefault("final_sole_r_xy", zeros_b2)
    out.setdefault("final_sole_l_yaw", zeros_b)
    out.setdefault("final_sole_r_yaw", zeros_b)
    out.setdefault("final_plan", _detach_rollout_dict(sb.plan))
    return out


class RolloutBackend(ABC):
    """Unified ``@torch.no_grad()`` candidate evaluation backend (WM vs real MuJoCo Warp sim)."""

    @abstractmethod
    @torch.no_grad()
    def evaluate(
        self,
        start_batch: RolloutStartBatch | Mapping[str, Any],
        plan_4step: Plan4Step | Mapping[str, Any],
        *,
        horizon: int = 36,
    ) -> dict[str, Any]:
        """Evaluate ``plan_4step`` over ``horizon`` closed-loop control ticks without gradients."""

    def assert_frozen(self) -> None:
        """Verify all attached rollout models remain in ``eval()`` with ``requires_grad=False``."""


class WorldModelRolloutBackend(RolloutBackend):
    """Frozen closed-loop WorldModel + Policy + Twin ``target_critic`` evaluation backend.

    Lazily imports ``rollout_footstep_queue_closed_loop`` from ``supermimic.imagination.rollout``
    on first execution (or invokes an injected ``rollout_fn`` for zero-``mjlab`` unit testing).
    """

    def __init__(
        self,
        wm: nn.Module | None,
        policy: nn.Module | None,
        heads: Any,
        target_critic: nn.Module | None = None,
        *,
        gamma: float = 0.99,
        dt: float = 0.02,
        amp_disc: nn.Module | None = None,
        w_amp: float = 0.0,
        add_obs_noise: bool = False,
        default_ds_hold_s: float = 0.60,
        return_trajectories: bool = False,
        imag_step: Any = None,
        rollout_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.wm = wm
        self.policy = policy
        self.heads = heads
        self.target_critic = target_critic
        self.amp_disc = amp_disc
        self.gamma = float(gamma)
        self.dt = float(dt)
        self.w_amp = float(w_amp)
        self.add_obs_noise = bool(add_obs_noise)
        self.default_ds_hold_s = float(default_ds_hold_s)
        self.return_trajectories = bool(return_trajectories)
        self.imag_step = imag_step
        self.rollout_fn = rollout_fn

        self._frozen_modules: list[tuple[str, nn.Module]] = []
        for mod_name, mod in (
            ("wm", wm),
            ("policy", policy),
            ("heads", heads),
            ("target_critic", target_critic),
            ("amp_disc", amp_disc),
        ):
            if isinstance(mod, nn.Module):
                freeze_module(mod)
                self._frozen_modules.append((mod_name, mod))
        self.assert_frozen()

    def assert_frozen(self) -> None:
        for mod_name, mod in self._frozen_modules:
            assert_module_frozen(mod, name=f"WorldModelRolloutBackend.{mod_name}")

    def snapshot_checksums(self) -> dict[str, dict[str, str]]:
        return {mod_name: snapshot_module_checksums(mod) for mod_name, mod in self._frozen_modules}

    def verify_unchanged(
        self, snapshots: Mapping[str, Mapping[str, str]], *, raise_on_diff: bool = True
    ) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for mod_name, mod in self._frozen_modules:
            if mod_name in snapshots:
                out[mod_name] = verify_module_unchanged(
                    mod,
                    snapshots[mod_name],
                    name=f"WorldModelRolloutBackend.{mod_name}",
                    raise_on_diff=raise_on_diff,
                )
        return out

    @torch.no_grad()
    def evaluate(
        self,
        start_batch: RolloutStartBatch | Mapping[str, Any],
        plan_4step: Plan4Step | Mapping[str, Any],
        *,
        horizon: int = 36,
    ) -> dict[str, Any]:
        self.assert_frozen()
        h = int(horizon)
        if h < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}.")
        sb = _coerce_start_batch(start_batch)
        p4 = _coerce_plan_4step(plan_4step)

        fn = self.rollout_fn
        if fn is None:
            # Strictly lazy import: supermimic.imagination.rollout imports supermimic.envs.
            from supermimic.imagination.rollout import rollout_footstep_queue_closed_loop

            fn = rollout_footstep_queue_closed_loop

        raw_out = fn(
            self.wm,
            self.policy,
            self.heads,
            self.target_critic,
            sb.state.detach(),
            sb.obs_hist.detach(),
            sb.prev_action.detach(),
            sb.xi.detach(),
            _detach_rollout_dict(sb.plan),
            p4.steps_4.detach(),
            p4.stop_4.detach(),
            p4.first_swing_is_left.detach(),
            horizon=h,
            gamma=self.gamma,
            dt=self.dt,
            relative=bool(p4.relative),
            amp_disc=self.amp_disc,
            w_amp=self.w_amp,
            add_obs_noise=self.add_obs_noise,
            prev_prev_action=None if sb.prev_prev_action is None else sb.prev_prev_action.detach(),
            default_ds_hold_s=self.default_ds_hold_s,
            return_trajectories=self.return_trajectories,
            imag_step=self.imag_step,
        )
        return _fill_default_rollout_schema(raw_out, sb, horizon=h, gamma=self.gamma)


def _extract_tilt_rad_from_state(state: torch.Tensor) -> torch.Tensor:
    q = state[..., 3:7]
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
    neg_gz = (1.0 - 2.0 * (q[..., 1] ** 2 + q[..., 2] ** 2)).clamp(-1.0, 1.0)
    return torch.acos(neg_gz)


_OBS_TERM_DIMS_DEFAULT: tuple[int, ...] = (29, 29, 3, 3, 29)  # matches heads.OBS_TERMS (93-D)


def _get_scene_robot(scene: Any) -> Any:
    """Safely fetch ``scene['robot']`` without ``'robot' in scene`` (``mjlab.Scene`` lacks ``__contains__``)."""
    if scene is None:
        return None
    try:
        return scene["robot"]
    except (KeyError, TypeError, IndexError):
        return None


def _sync_plan_to_cmd_term(
    cmd_term: Any,
    q_plan: Mapping[str, Any],
    env_ids: torch.Tensor,
) -> None:
    """Mirror ``q_plan`` tensors into ``cmd_term.plan[k][env_ids]`` and invalidate step caches."""
    if cmd_term is None or not isinstance(getattr(cmd_term, "plan", None), dict):
        return
    for k, v in q_plan.items():
        if k in cmd_term.plan and isinstance(v, torch.Tensor):
            cmd_term.plan[k][env_ids] = v.to(
                device=cmd_term.plan[k].device, dtype=cmd_term.plan[k].dtype
            )
    clear_fn = getattr(cmd_term, "_clear_step_caches", None)
    if callable(clear_fn):
        clear_fn()


def _extract_policy_obs_from_env_obs(obs: Any, env_ids: torch.Tensor) -> torch.Tensor:
    raw_t: torch.Tensor | None = None
    if isinstance(obs, Mapping):
        for key in ("policy", "actor", "obs"):
            if key in obs and isinstance(obs[key], torch.Tensor):
                raw_t = obs[key]
                break
        if raw_t is None and obs:
            first = next(iter(obs.values()))
            if isinstance(first, torch.Tensor):
                raw_t = first
    elif isinstance(obs, torch.Tensor):
        raw_t = obs
    if raw_t is None:
        raise TypeError(f"Unsupported env observation container type: {type(obs).__name__}.")
    if raw_t.ndim == 3:
        return raw_t[:, env_ids]
    return raw_t[env_ids]


def _extract_latest_obs_frame_term_major(
    obs_b: torch.Tensor,
    *,
    term_dims: tuple[int, ...] = _OBS_TERM_DIMS_DEFAULT,
) -> torch.Tensor | None:
    """Extract only the newest 93-D frame from ``(B, H*93)`` term-major, ``(B, 93)``, or ``(H, B, 93)``."""
    frame_dim = sum(term_dims)
    if obs_b.ndim == 3 and obs_b.shape[-1] == frame_dim and obs_b.shape[0] >= 1:
        return obs_b[-1]
    if obs_b.ndim != 2:
        return None
    width = int(obs_b.shape[1])
    if width == frame_dim:
        return obs_b
    if width < frame_dim or (width % frame_dim) != 0:
        return None
    h_len = width // frame_dim
    parts: list[torch.Tensor] = []
    off = 0
    for dim in term_dims:
        blk = h_len * dim
        parts.append(obs_b[:, off + (h_len - 1) * dim : off + blk])
        off += blk
    return torch.cat(parts, dim=-1)


def _shift_obs_hist_term_major(
    obs_hist: torch.Tensor,
    obs_new: torch.Tensor,
    *,
    term_dims: tuple[int, ...] = _OBS_TERM_DIMS_DEFAULT,
) -> torch.Tensor:
    """Drop the oldest frame and append ``obs_new (B, 93)`` matching ``compiled._shift_obs_hist``."""
    if obs_hist.ndim == 3:
        return torch.cat([obs_hist[1:], obs_new.unsqueeze(0)], dim=0)
    frame_dim = sum(term_dims)
    h_len = int(obs_hist.shape[1]) // frame_dim
    if h_len <= 1:
        return obs_new
    chunks: list[torch.Tensor] = []
    hist_off = 0
    obs_off = 0
    for dim in term_dims:
        blk = h_len * dim
        chunks.append(obs_hist[:, hist_off + dim : hist_off + blk])
        chunks.append(obs_new[:, obs_off : obs_off + dim])
        hist_off += blk
        obs_off += dim
    return torch.cat(chunks, dim=-1)


def _parse_forcerange_limits(fr: torch.Tensor, env_ids: torch.Tensor) -> torch.Tensor | None:
    """Extract positive per-actuator force limit magnitude from MuJoCo ``actuator_forcerange``."""
    if fr.ndim == 2:
        return fr.abs().amax(dim=-1)
    if fr.ndim == 3 and fr.shape[0] == 1:
        return fr[0].abs().amax(dim=-1)
    if fr.ndim == 3:
        return fr[env_ids].abs().amax(dim=-1)
    return None


def _resolve_active_u1_meta(
    sb: RolloutStartBatch,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return ``(eff_t1, eff_s1)`` falling back to ``sb.plan['t1_dur']`` / ``sb.plan['stop_flag_1']``."""
    eff_t1 = sb.active_u1_t_dur if sb.active_u1_t_dur is not None else sb.plan.get("t1_dur")
    eff_s1 = sb.active_stop_1 if sb.active_stop_1 is not None else sb.plan.get("stop_flag_1")
    return eff_t1, eff_s1


class RealSimRolloutBackend(RolloutBackend):
    """Frozen real-simulator (MuJoCo Warp / injectable ``sim_step_fn``) evaluation backend.

    Zero top-level ``mjlab`` / ``mujoco`` imports: simulator utilities are imported lazily only
    when executing against a live ``env``. Returns the exact same 26-key dictionary schema as
    :class:`WorldModelRolloutBackend` (with ``sim_return`` and ``return`` aliased to
    ``wm_return``).
    """

    def __init__(
        self,
        env: Any = None,
        policy: nn.Module | None = None,
        *,
        target_critic: nn.Module | None = None,
        heads: Any = None,
        state_spec: Any = None,
        gamma: float = 0.99,
        dt: float = 0.02,
        default_ds_hold_s: float = 0.60,
        stand_pelvis_z: float = G1_COM_HEIGHT,
        sim_step_fn: Callable[..., dict[str, Any]] | None = None,
        state_io: Any = None,
        command_name: str = "footstep",
    ) -> None:
        if sim_step_fn is None and (env is None or policy is None):
            raise ValueError(
                "RealSimRolloutBackend requires either sim_step_fn or both env and policy."
            )
        self.env = env
        self.policy = policy
        self.target_critic = target_critic
        self.heads = heads
        self.state_spec = state_spec
        self.gamma = float(gamma)
        self.dt = float(dt)
        self.default_ds_hold_s = float(default_ds_hold_s)
        self.stand_pelvis_z = float(stand_pelvis_z)
        self.sim_step_fn = sim_step_fn
        self._state_io = state_io
        self.command_name = str(command_name)

        self._frozen_modules: list[tuple[str, nn.Module]] = []
        for mod_name, mod in (
            ("policy", policy),
            ("target_critic", target_critic),
            ("heads", heads),
            ("state_spec", state_spec),
        ):
            if isinstance(mod, nn.Module):
                freeze_module(mod)
                self._frozen_modules.append((mod_name, mod))
        self.assert_frozen()

    def assert_frozen(self) -> None:
        for mod_name, mod in self._frozen_modules:
            assert_module_frozen(mod, name=f"RealSimRolloutBackend.{mod_name}")

    def _get_state_io(self) -> Any:
        if self._state_io is None:
            from supermimic.envs.state_io import StateIO

            self._state_io = StateIO(self.env)
        return self._state_io

    def _get_footstep_cmd_term(self) -> Any:
        cm = getattr(self.env, "command_manager", None)
        if cm is None:
            return None
        if hasattr(cm, "get_term"):
            try:
                return cm.get_term(self.command_name)
            except (KeyError, ValueError):
                pass
        terms = getattr(cm, "_terms", None)
        if isinstance(terms, Mapping):
            for cand in (self.command_name, "motion", "footstep_walk"):
                if cand in terms:
                    return terms[cand]
            for term in terms.values():
                if hasattr(term, "plan"):
                    return term
        return None

    def _read_live_soles(
        self,
        cmd_term: Any,
        env_ids: torch.Tensor,
        fallback_plan: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if cmd_term is not None:
            # Native FootstepWalkCommand helper returning 8-tuple:
            # (p_l, cos_l, sin_l, psi_l, p_r, cos_r, sin_r, psi_r).
            live_fn = getattr(cmd_term, "_live_sole_poses_local_w", None)
            if callable(live_fn):
                res8 = live_fn()
                if isinstance(res8, tuple) and len(res8) == 8:
                    p_l, _cl, _sl, psi_l, p_r, _cr, _sr, psi_r = res8
                    if p_l.shape[0] != env_ids.shape[0]:
                        return (
                            p_l[env_ids].detach(),
                            psi_l[env_ids].detach(),
                            p_r[env_ids].detach(),
                            psi_r[env_ids].detach(),
                        )
                    return p_l.detach(), psi_l.detach(), p_r.detach(), psi_r.detach()
            for attr in ("_read_sole_poses_origin_free", "read_sole_poses_origin_free", "_foot_sole_poses"):
                fn = getattr(cmd_term, attr, None)
                if callable(fn):
                    res = fn(env_ids) if attr != "_foot_sole_poses" else fn()
                    if isinstance(res, tuple) and len(res) == 4:
                        p_l, psi_l, p_r, psi_r = res
                        if p_l.shape[0] != env_ids.shape[0]:
                            return (
                                p_l[env_ids].detach(),
                                psi_l[env_ids].detach(),
                                p_r[env_ids].detach(),
                                psi_r[env_ids].detach(),
                            )
                        return p_l.detach(), psi_l.detach(), p_r.detach(), psi_r.detach()
        # Fallback from robot body pose tensor if available (never use `'robot' in scene`).
        scene = getattr(self.env, "scene", None)
        robot = _get_scene_robot(scene)
        if robot is not None:
            from supermimic.kinematics.rotations import heading_yaw, quat_apply
            from supermimic.planner.types import SOLE_CENTER_OFFSET

            bnames = list(robot.body_names)
            l_name = next((n for n in ("left_ankle_roll_link", "left_foot_link") if n in bnames), None)
            r_name = next((n for n in ("right_ankle_roll_link", "right_foot_link") if n in bnames), None)
            if l_name is not None and r_name is not None:
                li, ri = bnames.index(l_name), bnames.index(r_name)
                origins = scene.env_origins[env_ids]
                bpos = robot.data.body_link_pos_w[env_ids]
                bquat = robot.data.body_link_quat_w[env_ids]
                off = torch.tensor(SOLE_CENTER_OFFSET, device=bpos.device, dtype=bpos.dtype)
                off_b = off.unsqueeze(0).expand(env_ids.shape[0], 3)
                p_l = bpos[:, li] - origins + quat_apply(bquat[:, li], off_b)
                p_r = bpos[:, ri] - origins + quat_apply(bquat[:, ri], off_b)
                psi_l = heading_yaw(bquat[:, li])
                psi_r = heading_yaw(bquat[:, ri])
                return p_l.detach(), psi_l.detach(), p_r.detach(), psi_r.detach()

        # Final fallback from plan anchors.
        p0 = fallback_plan["p0_w"]
        psi0 = fallback_plan["psi0_w"]
        p1 = fallback_plan.get("p1_w", p0)
        psi1 = fallback_plan.get("psi1_w", psi0)
        return p0.detach(), psi0.detach(), p1.detach(), psi1.detach()

    def _read_live_torque_ratio(
        self,
        scene: Any,
        env_ids: torch.Tensor,
        *,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Probe ``actuator_force`` first (native ``mjlab``), then ``applied_torque`` / ``sim.data``."""
        sim = getattr(self.env, "sim", None)
        sim_model = getattr(sim, "model", None)
        fr_raw = getattr(sim_model, "actuator_forcerange", None)

        robot = _get_scene_robot(scene)
        if robot is not None:
            rdata = getattr(robot, "data", None)
            tau_raw = getattr(rdata, "actuator_force", None)
            if tau_raw is None:
                tau_raw = getattr(rdata, "applied_torque", None)
            if tau_raw is not None:
                tau = tau_raw[:][env_ids]
                lim: torch.Tensor | None = None
                lim_raw = getattr(rdata, "joint_effort_limits", None)
                if lim_raw is not None:
                    lim_all = lim_raw[:]
                    lim = lim_all[env_ids] if lim_all.ndim >= 2 else lim_all
                elif fr_raw is not None:
                    lim = _parse_forcerange_limits(fr_raw[:], env_ids)
                if lim is not None and lim.shape[-1] == tau.shape[-1]:
                    lim_t = lim.to(device=tau.device, dtype=tau.dtype)
                    ratios = torch.where(
                        lim_t > 1.0e-6,
                        tau.abs() / lim_t.clamp_min(1.0e-6),
                        torch.zeros_like(tau),
                    )
                    return ratios.amax(dim=-1).to(device=device, dtype=torch.float32)

        sim_data = getattr(sim, "data", None)
        af_raw = getattr(sim_data, "actuator_force", None)
        if af_raw is not None and fr_raw is not None:
            tau = af_raw[:][env_ids]
            lim = _parse_forcerange_limits(fr_raw[:], env_ids)
            if lim is not None and lim.shape[-1] == tau.shape[-1]:
                lim_t = lim.to(device=tau.device, dtype=tau.dtype)
                ratios = torch.where(
                    lim_t > 1.0e-6,
                    tau.abs() / lim_t.clamp_min(1.0e-6),
                    torch.zeros_like(tau),
                )
                return ratios.amax(dim=-1).to(device=device, dtype=torch.float32)
        return None

    def _compute_e_step_priv_from_heads(
        self,
        state_b: torch.Tensor,
        targets_b: Any,
        *,
        prev_action: torch.Tensor,
        prev_prev_action: torch.Tensor,
        xi_b: torch.Tensor,
        fallback: torch.Tensor,
    ) -> torch.Tensor:
        """Compute privileged ``e_step_priv`` via frozen ``self.heads`` (falls back when unset)."""
        if self.heads is None:
            return fallback.detach()
        err_fn = getattr(self.heads, "footstep_error_features", None)
        if not callable(err_fn):
            return fallback.detach()

        import inspect

        q0 = getattr(self.heads, "default_joint_pos", None)
        h_dev = q0.device if isinstance(q0, torch.Tensor) else state_b.device
        s_h = state_b.to(device=h_dev, dtype=torch.float32)

        def _mv_targets(tgt: Any, target_dev: torch.device) -> Any:
            if not hasattr(tgt, "__dataclass_fields__"):
                return tgt
            vals = {}
            for fname in tgt.__dataclass_fields__:
                fv = getattr(tgt, fname)
                vals[fname] = fv.to(device=target_dev) if isinstance(fv, torch.Tensor) else fv
            return type(tgt)(**vals)

        tgt_h = _mv_targets(targets_b, h_dev)
        sig_params = inspect.signature(err_fn).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        kw: dict[str, Any] = {}
        if has_var_kw or "stand_pelvis_z" in sig_params:
            kw["stand_pelvis_z"] = self.stand_pelvis_z
        if has_var_kw or "prev_action" in sig_params:
            kw["prev_action"] = prev_action.to(device=h_dev, dtype=torch.float32)
        if has_var_kw or "prev_prev_action" in sig_params:
            kw["prev_prev_action"] = prev_prev_action.to(device=h_dev, dtype=torch.float32)
        if (has_var_kw or "roughness_amp" in sig_params) and xi_b.shape[-1] >= 6:
            kw["roughness_amp"] = xi_b[:, 5].to(device=h_dev, dtype=torch.float32)

        return err_fn(s_h, tgt_h, **kw).detach().to(device=fallback.device, dtype=torch.float32)

    def _eval_target_critic_vh(
        self,
        final_state: torch.Tensor,
        g_final: torch.Tensor,
        xi_b: torch.Tensor,
        final_e_step_priv: torch.Tensor,
        *,
        out_device: torch.device,
    ) -> torch.Tensor:
        """Evaluate frozen twin ``target_critic`` ``min(v1, v2)`` matching WM closed-loop rollout."""
        bsz = int(final_state.shape[0])
        if self.target_critic is None or (self.state_spec is None and self.heads is None):
            return torch.zeros((bsz,), device=out_device, dtype=torch.float32)

        tc = self.target_critic
        first_p = next(tc.parameters(), None) if isinstance(tc, nn.Module) else None
        tc_dev = first_p.device if first_p is not None else out_device

        spec = self.state_spec
        if spec is None:
            from supermimic.world_model.state_spec import OMNI_XI_DIM, StateSpec, StateSpecCfg

            spec = StateSpec(
                StateSpecCfg(omni_walk=(int(xi_b.shape[-1]) == OMNI_XI_DIM)), device=tc_dev
            )

        spec_off = getattr(spec, "xi_offset", None)
        spec_dev = spec_off.device if isinstance(spec_off, torch.Tensor) else tc_dev
        feat_h = spec.canonical(final_state.to(device=spec_dev, dtype=torch.float32)).to(
            device=tc_dev, dtype=torch.float32
        )
        xi_norm = spec.normalize_xi(xi_b.to(device=spec_dev, dtype=torch.float32)).to(
            device=tc_dev, dtype=torch.float32
        )
        g_tc = g_final.to(device=tc_dev, dtype=torch.float32)
        e_tc = final_e_step_priv.to(device=tc_dev, dtype=torch.float32)

        if hasattr(tc, "forward_both"):
            v1, v2 = tc.forward_both(feat_h, g_tc, xi_norm, e_tc)
            v_h = torch.minimum(v1, v2)
        else:
            v_h = tc(feat_h, g_tc, xi_norm, e_tc)
        return v_h.reshape(bsz).detach().to(device=out_device, dtype=torch.float32)

    @torch.no_grad()
    def _eval_env_chunk(
        self,
        sb: RolloutStartBatch,
        p4: Plan4Step,
        *,
        horizon: int,
    ) -> dict[str, Any]:
        # Lazily import env helpers only when running against a live MuJoCo Warp env.
        from supermimic.envs.footstep_sampler import (
            encode_g_step_torch,
            footstep_plan_to_targets,
            init_footstep_plan_from_queue,
            step_footstep_plan_queue_closed_loop,
        )

        bsz = sb.batch_size
        dev = sb.state.device
        env_dev = torch.device(getattr(self.env, "device", dev))
        env_ids = torch.arange(bsz, device=env_dev, dtype=torch.long)
        sio = self._get_state_io()
        cmd_term = self._get_footstep_cmd_term()

        # Restore exact start state in simulator.
        sio.write(env_ids, sb.state.to(device=env_dev), forward=True)
        p_l, psi_l, p_r, psi_r = self._read_live_soles(cmd_term, env_ids, _move_plan_dict(sb.plan, env_dev))

        q_plan = init_footstep_plan_from_queue(
            _move_plan_dict(sb.plan, env_dev),
            p4.steps_4.to(device=env_dev),
            p4.stop_4.to(device=env_dev),
            p4.first_swing_is_left.to(device=env_dev),
            p_l_w=p_l,
            psi_l_w=psi_l,
            p_r_w=p_r,
            psi_r_w=psi_r,
            dt=self.dt,
            relative=bool(p4.relative),
            default_ds_hold_s=self.default_ds_hold_s,
            stand_pelvis_z=self.stand_pelvis_z,
        )

        # Mirror initialized plan into command term and clear step caches so rewards/terminations stay aligned.
        _sync_plan_to_cmd_term(cmd_term, q_plan, env_ids)

        obs_hist = sb.obs_hist.to(device=env_dev).clone()
        xi_env = sb.xi.to(device=env_dev, dtype=torch.float32)
        a_prev = sb.prev_action.to(device=env_dev, dtype=torch.float32).clone()
        a_prev_prev = (
            a_prev.clone()
            if sb.prev_prev_action is None
            else sb.prev_prev_action.to(device=env_dev, dtype=torch.float32).clone()
        )
        start_state_env = sb.state.to(device=env_dev, dtype=torch.float32)
        start_e_step_priv = self._compute_e_step_priv_from_heads(
            start_state_env,
            footstep_plan_to_targets(q_plan),
            prev_action=a_prev,
            prev_prev_action=a_prev_prev,
            xi_b=xi_env,
            fallback=sb.e_step_priv,
        )

        # Lazily fetch canonical OBS_TERMS tuple without forcing top-level mjlab import.
        try:
            from supermimic.world_model.heads import OBS_TERMS as _HEADS_OBS_TERMS

            term_dims = tuple(int(d) for _, d in _HEADS_OBS_TERMS)
        except ImportError:
            term_dims = _OBS_TERM_DIMS_DEFAULT

        num_env_total = int(getattr(self.env, "num_envs", bsz))
        act_dim = int(sb.prev_action.shape[-1])
        full_action = torch.zeros((num_env_total, act_dim), device=env_dev, dtype=torch.float32)

        sim_return = torch.zeros((bsz,), device=env_dev, dtype=torch.float32)
        rew_sum = torch.zeros((bsz,), device=env_dev, dtype=torch.float32)
        alive = torch.ones((bsz,), device=env_dev, dtype=torch.float32)
        surv_sum = torch.zeros((bsz,), device=env_dev, dtype=torch.float32)
        peak_tilt = _extract_tilt_rad_from_state(start_state_env)
        e_land_xy_sum = torch.zeros((bsz,), device=env_dev, dtype=torch.float32)
        e_land_yaw_sum = torch.zeros((bsz,), device=env_dev, dtype=torch.float32)
        td_count = torch.zeros((bsz,), device=env_dev, dtype=torch.float32)
        has_td = torch.zeros((bsz,), device=env_dev, dtype=torch.bool)
        max_slip = torch.zeros((bsz,), device=env_dev, dtype=torch.float32)
        max_trq = torch.zeros((bsz,), device=env_dev, dtype=torch.float32)
        e_dcm_sum = torch.zeros((bsz,), device=env_dev, dtype=torch.float32)
        e_dcm_td_sum = torch.zeros((bsz,), device=env_dev, dtype=torch.float32)

        prev_p_l, prev_p_r = p_l.clone(), p_r.clone()
        disc = 1.0
        assert self.policy is not None

        def _encode_goal_from_live(plan_d: Mapping[str, torch.Tensor], pl: torch.Tensor, psil: torch.Tensor, pr: torch.Tensor, psir: torch.Tensor) -> tuple[Any, torch.Tensor]:
            tgts = footstep_plan_to_targets(plan_d)
            is_l = plan_d["mode"] == MODE_LEFT_SWING
            pst = torch.where(is_l.unsqueeze(-1), pr, pl)
            psist = torch.where(is_l, psir, psil)
            g_enc = encode_g_step_torch(
                mode=tgts.mode,
                p_stance_w=pst,
                psi_stance_w=psist,
                p1_w=tgts.p1_w,
                psi1_w=tgts.psi1_w,
                phi=tgts.phi,
                t_rem=tgts.t_rem,
                p2_w=tgts.p2_w,
                psi2_w=tgts.psi2_w,
                stop_flag_2=tgts.stop_flag_2,
                dz1_override=tgts.p1_w[:, 2] - tgts.p0_w[:, 2],
            )
            return tgts, g_enc

        for _ in range(horizon):
            cur_mode = q_plan["mode"]
            cur_phi = q_plan["phi"]
            cur_t1 = q_plan["t1_dur"].clamp_min(G1_STEP_T_MIN)
            cur_p1 = q_plan["p1_w"]
            cur_psi1 = q_plan["psi1_w"]
            _targets, g_step = _encode_goal_from_live(q_plan, p_l, psi_l, p_r, psi_r)

            act = self.policy(obs_hist, g_step)
            act_f = act.to(device=env_dev, dtype=torch.float32)
            full_action.zero_()
            full_action[env_ids] = act_f

            step_res = self.env.step(full_action)
            if len(step_res) == 5:
                next_obs, rew, terminated, _truncated, _info = step_res
            else:
                next_obs, rew, terminated, _info = step_res

            rew_b = rew[env_ids].to(device=env_dev, dtype=torch.float32)
            term_b = terminated[env_ids].to(device=env_dev, dtype=torch.bool)
            sim_return = sim_return + disc * alive * rew_b
            rew_sum = rew_sum + alive * rew_b
            alive = torch.where(term_b, torch.zeros_like(alive), alive)
            surv_sum = surv_sum + alive
            disc *= self.gamma

            s_next = sio.read()[env_ids].to(device=env_dev, dtype=torch.float32)
            p_l, psi_l, p_r, psi_r = self._read_live_soles(cmd_term, env_ids, q_plan)

            tilt_t = _extract_tilt_rad_from_state(s_next)
            peak_tilt = torch.maximum(peak_tilt, tilt_t * alive)

            # Stance foot slip estimate from sole XY displacement over alive ticks.
            dl = (p_l[:, :2] - prev_p_l[:, :2]).norm(dim=-1)
            dr = (p_r[:, :2] - prev_p_r[:, :2]).norm(dim=-1)
            slip_t = torch.where(
                cur_mode == MODE_LEFT_SWING,
                dr,
                torch.where(cur_mode == MODE_RIGHT_SWING, dl, torch.maximum(dl, dr)),
            )
            max_slip = torch.maximum(max_slip, slip_t * alive)
            prev_p_l, prev_p_r = p_l.clone(), p_r.clone()

            # Pre-pop touchdown error when swing reaches phi_next >= 1.0 - 1e-6.
            is_sw = cur_mode != MODE_DS_STOP
            phi_next = cur_phi + self.dt / cur_t1
            td_mask = is_sw & (phi_next >= 1.0 - 1e-6) & (alive > 0.5)
            sw_xy = torch.where((cur_mode == MODE_LEFT_SWING).unsqueeze(-1), p_l[:, :2], p_r[:, :2])
            sw_psi = torch.where(cur_mode == MODE_LEFT_SWING, psi_l, psi_r)
            exy = (sw_xy - cur_p1[:, :2]).norm(dim=-1)
            eyaw = torch.atan2(torch.sin(sw_psi - cur_psi1), torch.cos(sw_psi - cur_psi1)).abs()
            td_f = td_mask.to(dtype=torch.float32)
            e_land_xy_sum = e_land_xy_sum + exy * td_f
            e_land_yaw_sum = e_land_yaw_sum + eyaw * td_f
            td_count = td_count + td_f
            has_td = has_td | td_mask

            # Simple DCM tracking diagnostic in world frame.
            xi_w = s_next[:, 0:2] + s_next[:, 36:38] / G1_OMEGA_0
            p0_xy = q_plan["p0_w"][:, :2]
            p_mid_xy = 0.5 * (p0_xy + cur_p1[:, :2])
            e_dcm_t = (xi_w - torch.where(is_sw.unsqueeze(-1), cur_p1[:, :2], p_mid_xy)).norm(dim=-1)
            e_dcm_sum = e_dcm_sum + e_dcm_t
            e_dcm_td_sum = e_dcm_td_sum + e_dcm_t * td_f

            # Optional torque ratio (probes actuator_force first, never `'robot' in scene`).
            tr = self._read_live_torque_ratio(
                getattr(self.env, "scene", None), env_ids, device=env_dev
            )
            if tr is not None:
                max_trq = torch.maximum(max_trq, tr * alive)

            # Advance closed-loop external K=4 queue with real sim live sole poses.
            q_plan = step_footstep_plan_queue_closed_loop(
                q_plan,
                p_l_w=p_l.detach(),
                psi_l_w=psi_l.detach(),
                p_r_w=p_r.detach(),
                psi_r_w=psi_r.detach(),
                dt=self.dt,
                stand_pelvis_z=self.stand_pelvis_z,
                default_ds_hold_s=self.default_ds_hold_s,
            )
            _sync_plan_to_cmd_term(cmd_term, q_plan, env_ids)

            # Shift obs_hist by appending ONLY the newest 93-D frame (never overwrite prior history
            # with stale env.observation_manager ring buffer frames from earlier candidates!).
            new_frame: torch.Tensor | None = None
            try:
                obs_next_b = _extract_policy_obs_from_env_obs(next_obs, env_ids)
                new_frame = _extract_latest_obs_frame_term_major(obs_next_b, term_dims=term_dims)
            except (TypeError, KeyError, IndexError, ValueError):
                new_frame = None
            if new_frame is None and self.heads is not None:
                q0 = getattr(self.heads, "default_joint_pos", None)
                if isinstance(q0, torch.Tensor):
                    from supermimic.world_model.heads import analytic_observation

                    new_frame = analytic_observation(
                        s_next, act_f, xi_env, q0.to(device=env_dev, dtype=torch.float32)
                    )
            if new_frame is not None:
                obs_hist = _shift_obs_hist_term_major(
                    obs_hist,
                    new_frame.to(device=env_dev, dtype=obs_hist.dtype),
                    term_dims=term_dims,
                )

            a_prev_prev = a_prev
            a_prev = act_f

        final_state_env = sio.read()[env_ids].to(device=env_dev, dtype=torch.float32)
        final_state = final_state_env.to(device=dev, dtype=torch.float32)
        final_targets, g_final = _encode_goal_from_live(q_plan, p_l, psi_l, p_r, psi_r)
        final_e_step_priv = self._compute_e_step_priv_from_heads(
            final_state_env,
            final_targets,
            prev_action=a_prev,
            prev_prev_action=a_prev_prev,
            xi_b=xi_env,
            fallback=sb.e_step_priv,
        )
        td_denom = td_count.clamp_min(1.0)
        sim_ret_d = sim_return.to(device=dev)
        rew_mean_d = (rew_sum / float(horizon)).to(device=dev)
        surv_final_d = alive.to(device=dev)
        v_h_d = self._eval_target_critic_vh(
            final_state_env, g_final, xi_env, final_e_step_priv, out_device=dev
        )
        disc_v_h_d = (self.gamma**horizon) * surv_final_d * v_h_d
        raw = {
            "wm_return": sim_ret_d,
            "sim_return": sim_ret_d,
            "return": sim_ret_d,
            "survival_final": surv_final_d,
            "survival_mean": (surv_sum / float(horizon)).to(device=dev),
            "v_h": v_h_d,
            "discounted_v_h": disc_v_h_d,
            "total_return": sim_ret_d + disc_v_h_d,
            "rew_mean": rew_mean_d,
            "fall_prob": (1.0 - surv_final_d).clamp(0.0, 1.0),
            "e_land_xy": torch.where(has_td, e_land_xy_sum / td_denom, torch.zeros_like(td_count)).to(
                device=dev
            ),
            "e_land_yaw": torch.where(has_td, e_land_yaw_sum / td_denom, torch.zeros_like(td_count)).to(
                device=dev
            ),
            "has_td": has_td.to(device=dev),
            "touchdown_count": td_count.to(device=dev),
            "peak_tilt_rad": peak_tilt.to(device=dev),
            "max_slip": max_slip.to(device=dev),
            "max_torque_ratio": max_trq.to(device=dev),
            "e_dcm_mean": (e_dcm_sum / float(horizon)).to(device=dev),
            "e_dcm_td": torch.where(has_td, e_dcm_td_sum / td_denom, torch.zeros_like(td_count)).to(
                device=dev
            ),
            "final_queue_len": q_plan.get(
                "queue_len", torch.zeros((bsz,), device=env_dev, dtype=torch.int64)
            ).to(device=dev),
            "final_state": final_state,
            "final_e_step_priv": final_e_step_priv,
            "start_e_step_priv": start_e_step_priv,
            "final_sole_l_xy": p_l[:, :2].to(device=dev),
            "final_sole_r_xy": p_r[:, :2].to(device=dev),
            "final_sole_l_yaw": psi_l.to(device=dev),
            "final_sole_r_yaw": psi_r.to(device=dev),
            "final_plan": _move_plan_dict(q_plan, dev),
        }
        return _fill_default_rollout_schema(raw, sb, horizon=horizon, gamma=self.gamma)

    @torch.no_grad()
    def evaluate(
        self,
        start_batch: RolloutStartBatch | Mapping[str, Any],
        plan_4step: Plan4Step | Mapping[str, Any],
        *,
        horizon: int = 36,
    ) -> dict[str, Any]:
        self.assert_frozen()
        h = int(horizon)
        if h < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}.")
        sb = _coerce_start_batch(start_batch)
        p4 = _coerce_plan_4step(plan_4step)

        if self.sim_step_fn is not None:
            raw_out = self.sim_step_fn(sb, p4, horizon=h)
            norm = _fill_default_rollout_schema(raw_out, sb, horizon=h, gamma=self.gamma)
            norm.setdefault("sim_return", norm["wm_return"])
            norm.setdefault("return", norm["wm_return"])
            return norm

        bsz = sb.batch_size
        num_envs = int(getattr(self.env, "num_envs", bsz))
        if bsz <= num_envs:
            return self._eval_env_chunk(sb, p4, horizon=h)

        # Chunk when evaluating more candidates than live env slots.
        chunks: list[dict[str, Any]] = []
        for s_idx in range(0, bsz, num_envs):
            sl = slice(s_idx, min(bsz, s_idx + num_envs))
            chunks.append(self._eval_env_chunk(sb.slice(sl), p4.slice(sl), horizon=h))
        merged: dict[str, Any] = {}
        for k in chunks[0]:
            v0 = chunks[0][k]
            if isinstance(v0, torch.Tensor):
                merged[k] = torch.cat([c[k] for c in chunks], dim=0)
            elif isinstance(v0, Mapping):
                merged[k] = {
                    sk: torch.cat([c[k][sk] for c in chunks], dim=0)
                    for sk in v0
                    if isinstance(v0[sk], torch.Tensor)
                }
            else:
                merged[k] = v0
        return merged


@torch.no_grad()
def evaluate_footstep_candidates(
    start_batch: RolloutStartBatch | Mapping[str, Any],
    plan_4step: Plan4Step | Mapping[str, Any],
    *,
    horizon: int = 36,
    backend: str | RolloutBackend = "wm",
    wm_backend: RolloutBackend | None = None,
    sim_backend: RolloutBackend | None = None,
) -> dict[str, Any]:
    """Top-level ``@torch.no_grad()`` dispatcher evaluating ``plan_4step`` on WM or real sim."""
    if isinstance(backend, RolloutBackend) or (
        not isinstance(backend, str) and callable(getattr(backend, "evaluate", None))
    ):
        return backend.evaluate(start_batch, plan_4step, horizon=int(horizon))

    key = str(backend).lower()
    if key in ("wm", "world_model", "imagination"):
        if wm_backend is None:
            raise ValueError("backend='wm' requires a non-None wm_backend instance.")
        return wm_backend.evaluate(start_batch, plan_4step, horizon=int(horizon))
    if key in ("sim", "real_sim", "mujoco", "mujoco_warp"):
        if sim_backend is None:
            raise ValueError(f"backend={backend!r} requires a non-None sim_backend instance.")
        return sim_backend.evaluate(start_batch, plan_4step, horizon=int(horizon))
    raise ValueError(
        f"Unsupported rollout backend {backend!r}; expected 'wm', 'sim'/'real_sim', "
        "or a RolloutBackend instance."
    )


def _to_float64_np(x: torch.Tensor | np.ndarray | Sequence[Any]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(dtype=torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def _average_ranks_np(x: np.ndarray) -> np.ndarray:
    """Tie-aware 1-based average ranks (pure NumPy, no SciPy required)."""
    n = int(x.size)
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = xs[1:] != xs[:-1]
    edges = np.flatnonzero(diff)
    starts = edges[:-1]
    ends = edges[1:]
    avg = 0.5 * (starts.astype(np.float64) + 1.0 + ends.astype(np.float64))
    ranks_sorted = np.repeat(avg, ends - starts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _pearson_1d_np(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    da = a - float(np.mean(a))
    db = b - float(np.mean(b))
    va = float(np.dot(da, da))
    vb = float(np.dot(db, db))
    if va <= 0.0 or vb <= 0.0:
        return float("nan")
    return float(np.clip(float(np.dot(da, db)) / math.sqrt(va * vb), -1.0, 1.0))


def _spearman_1d_np(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    return _pearson_1d_np(_average_ranks_np(a), _average_ranks_np(b))


def compute_wm_vs_sim_rank_correlation(
    wm_scores: torch.Tensor | np.ndarray | Sequence[Any],
    sim_scores: torch.Tensor | np.ndarray | Sequence[Any],
    *,
    candidate_groups: int | torch.Tensor | np.ndarray | Sequence[int] | None = None,
    min_spearman: float = 0.60,
    min_top1: float = 0.50,
    current_w_kl_bc: float | None = None,
    kl_boost: float = 1.5,
    kl_bc_max: float = 5.0,
) -> dict[str, float | bool | int]:
    """Compute tie-aware Spearman, Pearson, and top-1 agreement between WM and real-sim scores.

    Supports both 2-D ``(N, M)`` candidate matrices (``N`` states × ``M`` candidates) and 1-D
    score vectors with optional ``candidate_groups`` (group size ``int`` or per-item group IDs).
    Pure NumPy (zero SciPy dependency).
    """
    wm_arr = _to_float64_np(wm_scores)
    sim_arr = _to_float64_np(sim_scores)
    if wm_arr.shape != sim_arr.shape:
        raise ValueError(
            f"wm_scores and sim_scores shape mismatch: {wm_arr.shape} vs {sim_arr.shape}."
        )
    if wm_arr.size == 0:
        suggested = float("nan") if current_w_kl_bc is None else float(current_w_kl_bc)
        return {
            "spearman": float("nan"),
            "group_spearman": float("nan"),
            "pearson": float("nan"),
            "top1_agreement": float("nan"),
            "pairwise_concordance": float("nan"),
            "mean_abs_err": float("nan"),
            "num_valid": 0,
            "num_groups": 0,
            "passed": False,
            "kl_tighten_recommended": True,
            "suggested_w_kl_bc": suggested,
        }

    wm_flat = wm_arr.reshape(-1)
    sim_flat = sim_arr.reshape(-1)
    finite_mask = np.isfinite(wm_flat) & np.isfinite(sim_flat)
    wf = wm_flat[finite_mask]
    sf = sim_flat[finite_mask]
    n_valid = int(wf.size)

    spearman = _spearman_1d_np(wf, sf)
    pearson = _pearson_1d_np(wf, sf)
    mae = float(np.mean(np.abs(wf - sf))) if n_valid > 0 else float("nan")

    # Pairwise concordance (O(n^2) only when small, else approximate via Spearman proxy <= 2048).
    if 2 <= n_valid <= 2048:
        dw = wf[:, None] - wf[None, :]
        ds = sf[:, None] - sf[None, :]
        iu = np.triu_indices(n_valid, k=1)
        prod = dw[iu] * ds[iu]
        n_pairs = int(prod.size)
        conc = float(np.sum(prod > 0.0) + 0.5 * np.sum(prod == 0.0))
        pairwise = conc / float(n_pairs) if n_pairs > 0 else float("nan")
    else:
        pairwise = 0.5 * (spearman + 1.0) if math.isfinite(spearman) else float("nan")

    # Build candidate groups for top-1 agreement and per-group Spearman.
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    if wm_arr.ndim == 2 and candidate_groups is None:
        n_g, m_g = wm_arr.shape
        if m_g >= 2:
            for i in range(n_g):
                ok = np.isfinite(wm_arr[i]) & np.isfinite(sim_arr[i])
                if int(np.sum(ok)) >= 2:
                    groups.append((wm_arr[i, ok], sim_arr[i, ok]))
    elif isinstance(candidate_groups, int) and not isinstance(candidate_groups, bool):
        gsize = int(candidate_groups)
        if gsize < 2 or (wm_flat.size % gsize) != 0:
            raise ValueError(
                f"Integer candidate_groups={gsize} must be >= 2 and divide total length {wm_flat.size}."
            )
        w2 = wm_flat.reshape(-1, gsize)
        s2 = sim_flat.reshape(-1, gsize)
        for i in range(w2.shape[0]):
            ok = np.isfinite(w2[i]) & np.isfinite(s2[i])
            if int(np.sum(ok)) >= 2:
                groups.append((w2[i, ok], s2[i, ok]))
    elif candidate_groups is not None:
        gids = np.asarray(
            candidate_groups.detach().cpu().numpy()
            if isinstance(candidate_groups, torch.Tensor)
            else candidate_groups
        ).reshape(-1)
        if gids.size != wm_flat.size:
            raise ValueError(
                f"candidate_groups length {gids.size} != score length {wm_flat.size}."
            )
        for gid in np.unique(gids):
            mask = (gids == gid) & finite_mask
            if int(np.sum(mask)) >= 2:
                groups.append((wm_flat[mask], sim_flat[mask]))
    elif n_valid >= 2:
        groups.append((wf, sf))

    top1_hits: list[float] = []
    grp_rhos: list[float] = []
    for wg, sg in groups:
        wm_best = int(np.argmax(wg))
        sim_max = float(np.max(sg))
        top1_hits.append(1.0 if float(sg[wm_best]) >= sim_max - 1.0e-12 else 0.0)
        rho_g = _spearman_1d_np(wg, sg)
        if math.isfinite(rho_g):
            grp_rhos.append(rho_g)

    top1_agreement = float(np.mean(top1_hits)) if top1_hits else float("nan")
    group_spearman = float(np.mean(grp_rhos)) if grp_rhos else spearman

    passed = bool(
        math.isfinite(spearman)
        and spearman >= float(min_spearman)
        and math.isfinite(top1_agreement)
        and top1_agreement >= float(min_top1)
    )
    kl_tighten = not passed
    if current_w_kl_bc is None:
        suggested = float("nan")
    else:
        cur_w = float(current_w_kl_bc)
        if kl_tighten and cur_w > 0.0:
            suggested = float(min(float(kl_bc_max), cur_w * float(kl_boost)))
        else:
            suggested = cur_w

    return {
        "spearman": float(spearman),
        "group_spearman": float(group_spearman),
        "pearson": float(pearson),
        "top1_agreement": float(top1_agreement),
        "pairwise_concordance": float(pairwise),
        "mean_abs_err": float(mae),
        "num_valid": n_valid,
        "num_groups": len(groups),
        "passed": passed,
        "kl_tighten_recommended": kl_tighten,
        "suggested_w_kl_bc": suggested,
    }


# ---------------------------------------------------------------------------
# 4. Structured Hybrid Action Distribution, Exact log_prob, Entropy & KL-to-BC
# ---------------------------------------------------------------------------


@dataclass
class SamplerDistParams:
    """Unpacked distribution parameters sliced from raw ``(..., 112)`` sampler output."""

    pi_logits: torch.Tensor  # (..., M)
    mu: torch.Tensor  # (..., M, K, 4)
    log_std: torch.Tensor  # (..., M, K, 4) clamped to [log_std_min, log_std_max]
    stop_logits: torch.Tensor  # (..., M, K)
    first_swing_logit: torch.Tensor  # (...,)


@dataclass
class HybridActionSample:
    """Sampled hybrid multimodal action retaining pre-tanh ``z`` for exact PPO ``log_prob``."""

    mode_idx: torch.Tensor  # (...,) int64
    z: torch.Tensor  # (..., K, 4) pre-tanh continuous sample for selected mode_idx
    stop_mono: torch.Tensor  # (..., K) monotone binary float {0.0, 1.0}
    first_swing_is_left: torch.Tensor  # (...,) bool (effective first swing; sampled in DS-stop)
    steps_4: torch.Tensor  # (..., K, 4) executed post-processed [dx, dy, dpsi, T_k]
    raw_steps_4: torch.Tensor  # (..., K, 4) unprojected physical [dx, dy, dpsi, T_k]
    sign_y: torch.Tensor  # (..., K) alternating {+1.0, -1.0}
    u1_locked: torch.Tensor  # (...,) bool
    mode: torch.Tensor  # (...,) int64 in {0, 1, 2}
    phi: torch.Tensor  # (...,) float32 in [0, 1]
    log_prob: torch.Tensor  # (...,) exact hybrid log_prob matching evaluate_hybrid_action
    log_prob_pi: torch.Tensor  # (...,)
    log_prob_cont: torch.Tensor  # (...,)
    log_prob_stop: torch.Tensor  # (...,)
    log_prob_first_swing: torch.Tensor  # (...,)
    ent_pi: torch.Tensor  # (...,)
    ent_cont: torch.Tensor  # (...,)
    ent_stop: torch.Tensor  # (...,)
    ent_first_swing: torch.Tensor  # (...,)
    cont_mask: torch.Tensor  # (..., K) float {0.0, 1.0}
    stop_mask: torch.Tensor  # (..., K) float {0.0, 1.0}
    first_swing_mask: torch.Tensor  # (...,) float {0.0, 1.0}

    def to_plan_4step(self, *, relative: bool = True) -> Plan4Step:
        return Plan4Step(
            steps_4=self.steps_4,
            stop_4=self.stop_mono,
            first_swing_is_left=self.first_swing_is_left,
            mode_idx=self.mode_idx,
            relative=relative,
            raw_steps_4=self.raw_steps_4,
        )

    def slice(self, idx: Any) -> HybridActionSample:
        return HybridActionSample(
            mode_idx=self.mode_idx[idx],
            z=self.z[idx],
            stop_mono=self.stop_mono[idx],
            first_swing_is_left=self.first_swing_is_left[idx],
            steps_4=self.steps_4[idx],
            raw_steps_4=self.raw_steps_4[idx],
            sign_y=self.sign_y[idx],
            u1_locked=self.u1_locked[idx],
            mode=self.mode[idx],
            phi=self.phi[idx],
            log_prob=self.log_prob[idx],
            log_prob_pi=self.log_prob_pi[idx],
            log_prob_cont=self.log_prob_cont[idx],
            log_prob_stop=self.log_prob_stop[idx],
            log_prob_first_swing=self.log_prob_first_swing[idx],
            ent_pi=self.ent_pi[idx],
            ent_cont=self.ent_cont[idx],
            ent_stop=self.ent_stop[idx],
            ent_first_swing=self.ent_first_swing[idx],
            cont_mask=self.cont_mask[idx],
            stop_mask=self.stop_mask[idx],
            first_swing_mask=self.first_swing_mask[idx],
        )


@dataclass
class HybridActionEval:
    """Exact differentiable ``log_prob`` and analytical entropy components for a hybrid action."""

    log_prob: torch.Tensor  # (...,)
    log_prob_pi: torch.Tensor  # (...,)
    log_prob_cont: torch.Tensor  # (...,)
    log_prob_stop: torch.Tensor  # (...,)
    log_prob_first_swing: torch.Tensor  # (...,)
    ent_pi: torch.Tensor  # (...,)
    ent_cont: torch.Tensor  # (...,)
    ent_stop: torch.Tensor  # (...,)
    ent_first_swing: torch.Tensor  # (...,)
    cont_mask: torch.Tensor  # (..., K)
    stop_mask: torch.Tensor  # (..., K)
    first_swing_mask: torch.Tensor  # (...,)
    u1_locked: torch.Tensor  # (...,) bool


def decode_sampler_dist_params(
    raw_output: torch.Tensor,
    cfg: FootstepSamplerRLCfg | None = None,
    *,
    num_modes: int = SAMPLER_NUM_MODES,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
    log_std_min: float | None = None,
    log_std_max: float | None = None,
) -> SamplerDistParams:
    """Slice raw ``(..., 112)`` sampler output into structured distribution parameters."""
    ls_min = (
        float(log_std_min)
        if log_std_min is not None
        else (-4.0 if cfg is None else float(cfg.log_std_min))
    )
    ls_max = (
        float(log_std_max)
        if log_std_max is not None
        else (0.5 if cfg is None else float(cfg.log_std_max))
    )
    pi_logits, mu, log_std, stop_logits, fs_logit = split_raw_sampler_output_torch(
        raw_output,
        num_modes=num_modes,
        horizon_steps=horizon_steps,
        log_std_min=ls_min,
        log_std_max=ls_max,
    )
    return SamplerDistParams(
        pi_logits=pi_logits,
        mu=mu,
        log_std=log_std,
        stop_logits=stop_logits.squeeze(-1),
        first_swing_logit=fs_logit.squeeze(-1),
    )


def _gather_mode(t: torch.Tensor, mode_idx: torch.Tensor, *, mode_dim: int) -> torch.Tensor:
    """Gather slice along ``mode_dim`` using ``mode_idx`` matching leading dims before ``mode_dim``."""
    pos_dim = mode_dim if mode_dim >= 0 else t.ndim + mode_dim
    lead = t.shape[:pos_dim]
    tail = t.shape[pos_dim + 1 :]
    idx = mode_idx.to(device=t.device, dtype=torch.long).reshape(*lead, 1, *([1] * len(tail)))
    idx = idx.expand(*lead, 1, *tail)
    return torch.gather(t, dim=pos_dim, index=idx).squeeze(pos_dim)


def _pretanh_gaussian_log_prob(
    z: torch.Tensor,
    mu: torch.Tensor,
    log_std: torch.Tensor,
    *,
    use_tanh_jacobian: bool,
    tanh_eps: float,
) -> torch.Tensor:
    """Elementwise log-density for pre-tanh Gaussian ``z ~ N(mu, exp(log_std))`` (shape = ``z``)."""
    inv_std = torch.exp(-log_std)
    norm_diff = (z - mu) * inv_std
    lp_gauss = -0.5 * (norm_diff * norm_diff + _LOG_2PI) - log_std
    if not use_tanh_jacobian:
        return lp_gauss
    # Exact log(sech^2(z)) = 2 * (log 2 - z - softplus(-2z)), smoothly floored by log(tanh_eps).
    log_sech2 = 2.0 * (_LOG_2 - z - F.softplus(-2.0 * z))
    log_eps = z.new_tensor(math.log(float(tanh_eps)))
    log_det = torch.logaddexp(log_sech2, log_eps)
    return lp_gauss - log_det


def _bernoulli_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Overflow-safe analytical Bernoulli entropy ``H(sigmoid(logits))``."""
    p = torch.sigmoid(logits)
    log_p = -F.softplus(-logits)
    log_1mp = -F.softplus(logits)
    return (-(p * log_p + (1.0 - p) * log_1mp)).clamp_min(0.0)


def _bernoulli_kl_from_logits(logits_a: torch.Tensor, logits_r: torch.Tensor) -> torch.Tensor:
    """Overflow-safe exact Bernoulli KL ``D_KL(a || r)`` (exact ``0.0`` when ``logits_a == logits_r``)."""
    p_a = torch.sigmoid(logits_a)
    log_p_a = -F.softplus(-logits_a)
    log_1mp_a = -F.softplus(logits_a)
    log_p_r = -F.softplus(-logits_r)
    log_1mp_r = -F.softplus(logits_r)
    return (p_a * (log_p_a - log_p_r) + (1.0 - p_a) * (log_1mp_a - log_1mp_r)).clamp_min(0.0)


def _compute_hybrid_action_masks(
    mode: torch.Tensor,
    phi: torch.Tensor,
    stop_mono: torch.Tensor,
    *,
    phi_lock_threshold: float,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(cont_mask (...,K), stop_mask (...,K), fs_mask (...,), u1_locked (...,))``.

    Masking rules:
      1. ``pi`` is always active (external to these masks).
      2. ``first_swing`` is active ONLY when ``mode == MODE_DS_STOP``.
      3. During swing with ``phi > phi_lock_threshold`` (``0.65``), ``k = 0`` is hard-locked and
         masked out of BOTH ``cont_mask`` and ``stop_mask`` (zero gradient to ``u_1/T_1/stop_1``).
      4. Monotone ``stop_mono``:
         - ``stop_mask[..., k]`` (``k >= 1``) is active iff ``stop_mono[..., k - 1] < 0.5``.
         - ``cont_mask[..., k]`` (``k >= 1``) is active iff ``stop_mono[..., k - 1] < 0.5``.
         - ``cont_mask[..., 0]``:
             * in ``MODE_DS_STOP``: active iff ``stop_mono[..., 0] < 0.5`` (staying stopped executes
               no step, so ``u_1`` is unused).
             * in swing: active iff ``~u1_locked`` (a closing stop ``stop_0 == 1`` executes ``u_1``).
    """
    is_ds = mode == MODE_DS_STOP
    u1_locked = (~is_ds) & (phi > float(phi_lock_threshold))
    horizon = int(stop_mono.shape[-1])

    stop0_active = ~u1_locked
    cont0_active = torch.where(is_ds, stop_mono[..., 0] < 0.5, ~u1_locked)

    if horizon > 1:
        prev_open = stop_mono[..., :-1] < 0.5  # (..., K - 1)
        stop_active = torch.cat([stop0_active.unsqueeze(-1), prev_open], dim=-1)
        cont_active = torch.cat([cont0_active.unsqueeze(-1), prev_open], dim=-1)
    else:
        stop_active = stop0_active.unsqueeze(-1)
        cont_active = cont0_active.unsqueeze(-1)

    return (
        cont_active.to(dtype=dtype),
        stop_active.to(dtype=dtype),
        is_ds.to(dtype=dtype),
        u1_locked,
    )


def evaluate_hybrid_action(
    raw_output: torch.Tensor,
    obs_state: torch.Tensor,
    action: HybridActionSample | Mapping[str, torch.Tensor],
    *,
    cfg: FootstepSamplerRLCfg | None = None,
    phi: torch.Tensor | None = None,
    phi_lock_threshold: float | None = None,
    num_modes: int = SAMPLER_NUM_MODES,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
) -> HybridActionEval:
    """Compute exact differentiable ``log_prob`` and analytical entropy of a sampled hybrid action."""
    use_cfg = FootstepSamplerRLCfg() if cfg is None else cfg
    lock_thr = use_cfg.phi_lock_threshold if phi_lock_threshold is None else float(phi_lock_threshold)

    params = decode_sampler_dist_params(
        raw_output, use_cfg, num_modes=num_modes, horizon_steps=horizon_steps
    )
    dtype = raw_output.dtype
    dev = raw_output.device
    obs = obs_state.to(device=dev, dtype=dtype)

    if isinstance(action, HybridActionSample):
        mode_idx = action.mode_idx.to(device=dev, dtype=torch.long)
        z = action.z.to(device=dev, dtype=dtype)
        stop_mono = action.stop_mono.to(device=dev, dtype=dtype)
        fs_left = action.first_swing_is_left.to(device=dev, dtype=dtype)
    else:
        mode_idx = action["mode_idx"].to(device=dev, dtype=torch.long)
        z = action["z"].to(device=dev, dtype=dtype)
        stop_mono = action["stop_mono"].to(device=dev, dtype=dtype)
        fs_left = action["first_swing_is_left"].to(device=dev, dtype=dtype)

    stop_mono_bin = (stop_mono >= 0.5).to(dtype=dtype)
    fs_bin = (fs_left >= 0.5).to(dtype=dtype)

    mode = infer_mode_from_emode_torch(obs[..., SAMPLER_EMODE_SLICE])
    phi_t = (
        infer_phi_from_timing_torch(obs[..., SAMPLER_TIMING_SLICE])
        if phi is None
        else phi.to(device=dev, dtype=dtype).clamp(0.0, 1.0)
    )

    cont_mask, stop_mask, fs_mask, u1_locked = _compute_hybrid_action_masks(
        mode, phi_t, stop_mono_bin, phi_lock_threshold=lock_thr, dtype=dtype
    )

    # 1. Mode categorical log_prob & entropy (always active).
    log_pi = F.log_softmax(params.pi_logits, dim=-1)
    pi_probs = log_pi.exp()
    log_prob_pi = _gather_mode(log_pi, mode_idx, mode_dim=-1)
    ent_pi = (-(pi_probs * log_pi).sum(dim=-1)).clamp_min(0.0)

    # 2. Continuous pre-tanh diagonal Gaussian for selected mode_idx.
    mu_m = _gather_mode(params.mu, mode_idx, mode_dim=-3)  # (..., K, 4)
    ls_m = _gather_mode(params.log_std, mode_idx, mode_dim=-3)  # (..., K, 4)
    lp_cont_elem = _pretanh_gaussian_log_prob(
        z,
        mu_m,
        ls_m,
        use_tanh_jacobian=bool(use_cfg.use_tanh_jacobian),
        tanh_eps=float(use_cfg.tanh_eps),
    )  # (..., K, 4)
    lp_cont_k = lp_cont_elem.sum(dim=-1)  # (..., K)
    log_prob_cont = torch.where(cont_mask > 0.5, lp_cont_k, torch.zeros_like(lp_cont_k)).sum(dim=-1)

    ent_cont_k = (0.5 * (1.0 + _LOG_2PI) + ls_m).sum(dim=-1)  # (..., K)
    ent_cont = torch.where(cont_mask > 0.5, ent_cont_k, torch.zeros_like(ent_cont_k)).sum(dim=-1)

    # 3. Monotone stop_flag_k hazard Bernoulli log_prob & entropy for selected mode_idx.
    sl_m = _gather_mode(params.stop_logits, mode_idx, mode_dim=-2)  # (..., K)
    lp_stop_k = -F.binary_cross_entropy_with_logits(sl_m, stop_mono_bin, reduction="none")
    log_prob_stop = torch.where(stop_mask > 0.5, lp_stop_k, torch.zeros_like(lp_stop_k)).sum(dim=-1)

    ent_stop_k = _bernoulli_entropy_from_logits(sl_m)
    ent_stop = torch.where(stop_mask > 0.5, ent_stop_k, torch.zeros_like(ent_stop_k)).sum(dim=-1)

    # 4. first_swing Bernoulli log_prob & entropy (strictly masked to MODE_DS_STOP).
    is_ds = fs_mask > 0.5
    lp_fs_raw = -F.binary_cross_entropy_with_logits(
        params.first_swing_logit, fs_bin, reduction="none"
    )
    log_prob_fs = torch.where(is_ds, lp_fs_raw, torch.zeros_like(lp_fs_raw))
    ent_fs_raw = _bernoulli_entropy_from_logits(params.first_swing_logit)
    ent_fs = torch.where(is_ds, ent_fs_raw, torch.zeros_like(ent_fs_raw))

    log_prob = log_prob_pi + log_prob_cont + log_prob_stop + log_prob_fs
    return HybridActionEval(
        log_prob=log_prob,
        log_prob_pi=log_prob_pi,
        log_prob_cont=log_prob_cont,
        log_prob_stop=log_prob_stop,
        log_prob_first_swing=log_prob_fs,
        ent_pi=ent_pi,
        ent_cont=ent_cont,
        ent_stop=ent_stop,
        ent_first_swing=ent_fs,
        cont_mask=cont_mask,
        stop_mask=stop_mask,
        first_swing_mask=fs_mask,
        u1_locked=u1_locked,
    )


def sample_hybrid_action(
    raw_output: torch.Tensor,
    obs_state: torch.Tensor,
    *,
    deterministic: bool = False,
    forced_mode_idx: int | torch.Tensor | None = None,
    cfg: FootstepSamplerRLCfg | None = None,
    active_u1_t_dur: float | torch.Tensor | None = None,
    active_stop_1: float | bool | torch.Tensor | None = None,
    phi: float | torch.Tensor | None = None,
    phi_lock_threshold: float | None = None,
    quantize_duration: bool = True,
    project_kinematics: bool = True,
    generator: torch.Generator | None = None,
    num_modes: int = SAMPLER_NUM_MODES,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
) -> HybridActionSample:
    """Sample (or deterministically decode) one hybrid ``K = 4`` action from raw ``(..., 112)``.

    Applies exact hard constraints to executed ``steps_4``:
      * ``T_k`` tick quantization onto ``dt = 0.02 s`` ticks ``[15, 27]`` (``[0.30, 0.54] s``).
      * Bidirectional ``0.15 m`` anti-crossover + ``1.35`` reachability ellipsoid projection.
      * Zero-drift hard lock on ``(u_1, T_1, stop_1)`` when swinging with ``phi > 0.65``.
      * Monotonic ``stop_mono = cummax(stop_raw)`` with canonical post-stop DS hold.
    """
    use_cfg = FootstepSamplerRLCfg() if cfg is None else cfg
    lock_thr = use_cfg.phi_lock_threshold if phi_lock_threshold is None else float(phi_lock_threshold)
    dev = raw_output.device
    dtype = raw_output.dtype
    gen_dev = dev if generator is None else generator.device
    obs = obs_state.to(device=dev, dtype=dtype)
    lead = raw_output.shape[:-1]
    m = int(num_modes)
    k = int(horizon_steps)

    params = decode_sampler_dist_params(raw_output, use_cfg, num_modes=m, horizon_steps=k)
    pi_probs = torch.softmax(params.pi_logits, dim=-1)

    # 1. Mode index m ~ Cat(pi) (or argmax / forced_mode_idx).
    if forced_mode_idx is not None:
        if isinstance(forced_mode_idx, int):
            if not (0 <= forced_mode_idx < m):
                raise IndexError(f"forced_mode_idx={forced_mode_idx} out of range [0, {m}).")
            mode_idx = torch.full(lead, forced_mode_idx, device=dev, dtype=torch.long)
        else:
            mode_idx = forced_mode_idx.to(device=dev, dtype=torch.long).expand(lead).clone()
    elif deterministic:
        mode_idx = torch.argmax(params.pi_logits, dim=-1).to(dtype=torch.long)
    else:
        flat_probs = pi_probs.reshape(-1, m).clamp_min(0.0)
        if gen_dev != dev:
            flat_idx = (
                torch.multinomial(
                    flat_probs.to(device=gen_dev), num_samples=1, generator=generator
                )
                .squeeze(-1)
                .to(device=dev)
            )
        else:
            flat_idx = torch.multinomial(flat_probs, num_samples=1, generator=generator).squeeze(-1)
        mode_idx = flat_idx.reshape(lead)

    mode = infer_mode_from_emode_torch(obs[..., SAMPLER_EMODE_SLICE])
    if phi is None:
        phi_t = infer_phi_from_timing_torch(obs[..., SAMPLER_TIMING_SLICE])
    elif isinstance(phi, torch.Tensor):
        phi_t = phi.to(device=dev, dtype=dtype).expand(lead).clamp(0.0, 1.0)
    else:
        phi_t = torch.full(lead, float(phi), device=dev, dtype=dtype).clamp(0.0, 1.0)
    u1_locked = (mode != MODE_DS_STOP) & (phi_t > lock_thr)

    # 2. First swing foot (sampled only for MODE_DS_STOP; logit >= 0 => Left).
    fs_prob = torch.sigmoid(params.first_swing_logit)
    if deterministic:
        ds_fs_left = params.first_swing_logit >= 0.0
    else:
        u_fs = torch.rand(lead, device=gen_dev, dtype=dtype, generator=generator).to(device=dev)
        ds_fs_left = u_fs < fs_prob
    eff_fs_left = torch.where(
        mode == MODE_LEFT_SWING,
        torch.ones(lead, device=dev, dtype=torch.bool),
        torch.where(
            mode == MODE_RIGHT_SWING,
            torch.zeros(lead, device=dev, dtype=torch.bool),
            ds_fs_left,
        ),
    )

    sign_y = compute_swing_sign_schedule_torch(mode, eff_fs_left, horizon_steps=k, dtype=dtype)

    # 3. Continuous pre-tanh sample z ~ N(mu_m, exp(log_std_m)).
    mu_m = _gather_mode(params.mu, mode_idx, mode_dim=-3)  # (..., K, 4)
    ls_m = _gather_mode(params.log_std, mode_idx, mode_dim=-3)  # (..., K, 4)
    if deterministic:
        z = mu_m.detach().clone()
    else:
        eps = torch.randn(mu_m.shape, device=gen_dev, dtype=dtype, generator=generator).to(
            device=dev
        )
        z = (mu_m + torch.exp(ls_m) * eps).detach()

    # 4. Monotone stop_flag_k (lock step 0 BEFORE cummax when u1_locked!).
    sl_m = _gather_mode(params.stop_logits, mode_idx, mode_dim=-2)  # (..., K)
    stop_probs = torch.sigmoid(sl_m)
    if deterministic:
        stop_raw = (sl_m >= 0.0).to(dtype=dtype)
    else:
        u_st = torch.rand(stop_probs.shape, device=gen_dev, dtype=dtype, generator=generator).to(
            device=dev
        )
        stop_raw = (u_st < stop_probs).to(dtype=dtype)

    if active_stop_1 is not None:
        s1_t = (
            active_stop_1.to(device=dev, dtype=dtype).expand(lead)
            if isinstance(active_stop_1, torch.Tensor)
            else torch.full(lead, float(active_stop_1), device=dev, dtype=dtype)
        )
        s1_locked = (s1_t >= 0.5).to(dtype=dtype)
    else:
        s1_locked = torch.zeros(lead, device=dev, dtype=dtype)

    s0 = torch.where(u1_locked, s1_locked, stop_raw[..., 0]).unsqueeze(-1)
    stop_pre = torch.cat([s0, stop_raw[..., 1:]], dim=-1) if k > 1 else s0
    stop_mono = torch.cummax(stop_pre, dim=-1).values.detach()

    # 5. Map pre-tanh z -> unprojected physical raw_steps_4 and post-processed steps_4.
    raw_steps_4 = pretanh_to_physical_torch(z, sign_y=sign_y)
    dx = raw_steps_4[..., 0]
    dy = raw_steps_4[..., 1]
    dpsi = raw_steps_4[..., 2]
    t_k = raw_steps_4[..., 3]

    if project_kinematics:
        dx, dy, dpsi = project_steps_kinematics_torch(dx, dy, dpsi, sign_y)
    if quantize_duration:
        t_k = quantize_step_duration_torch(t_k, dt=float(use_cfg.dt))

    # Apply exact zero-drift phi > 0.65 hard lock AFTER projection & quantization.
    act_u1 = obs[..., SAMPLER_ACTIVE_U1_SLICE]  # [dx1, dy1, dz1, cos_dpsi1, sin_dpsi1]
    dx1_l = act_u1[..., 0]
    dy1_l = act_u1[..., 1]
    dpsi1_l = torch.atan2(act_u1[..., 4], act_u1[..., 3])
    if active_u1_t_dur is not None:
        t1_l = (
            active_u1_t_dur.to(device=dev, dtype=dtype).expand(lead)
            if isinstance(active_u1_t_dur, torch.Tensor)
            else torch.full(lead, float(active_u1_t_dur), device=dev, dtype=dtype)
        )
    else:
        t_rem64 = obs[..., 5].to(dtype=torch.float64)
        denom64 = (1.0 - phi_t.to(dtype=torch.float64)).clamp(min=1.0e-6)
        t1_l = (t_rem64 / denom64).clamp(G1_STEP_T_MIN, G1_STEP_T_MAX).to(dtype=dtype)

    dx0 = torch.where(u1_locked, dx1_l, dx[..., 0]).unsqueeze(-1)
    dy0 = torch.where(u1_locked, dy1_l, dy[..., 0]).unsqueeze(-1)
    dpsi0 = torch.where(u1_locked, dpsi1_l, dpsi[..., 0]).unsqueeze(-1)
    t0 = torch.where(u1_locked, t1_l, t_k[..., 0]).unsqueeze(-1)
    if k > 1:
        dx = torch.cat([dx0, dx[..., 1:]], dim=-1)
        dy = torch.cat([dy0, dy[..., 1:]], dim=-1)
        dpsi = torch.cat([dpsi0, dpsi[..., 1:]], dim=-1)
        t_k = torch.cat([t0, t_k[..., 1:]], dim=-1)

        # Canonical DS hold for post-stop steps k >= 1 where stop_mono_{k-1} == 1.
        prev_stopped = stop_mono[..., :-1] >= 0.5
        hold_dy = sign_y[..., 1:] * G1_NOMINAL_STANCE_WIDTH
        zeros_tail = torch.zeros_like(dx[..., 1:])
        tmin_tail = torch.full_like(t_k[..., 1:], G1_STEP_T_MIN)
        dx = torch.cat([dx[..., :1], torch.where(prev_stopped, zeros_tail, dx[..., 1:])], dim=-1)
        dy = torch.cat([dy[..., :1], torch.where(prev_stopped, hold_dy, dy[..., 1:])], dim=-1)
        dpsi = torch.cat(
            [dpsi[..., :1], torch.where(prev_stopped, zeros_tail, dpsi[..., 1:])], dim=-1
        )
        t_k = torch.cat([t_k[..., :1], torch.where(prev_stopped, tmin_tail, t_k[..., 1:])], dim=-1)
    else:
        dx, dy, dpsi, t_k = dx0, dy0, dpsi0, t0

    steps_4 = torch.stack([dx, dy, dpsi, t_k], dim=-1).detach()

    # Exact log_prob & entropy via evaluate_hybrid_action so collect == update bit-for-bit.
    ev = evaluate_hybrid_action(
        raw_output,
        obs,
        {
            "mode_idx": mode_idx,
            "z": z,
            "stop_mono": stop_mono,
            "first_swing_is_left": eff_fs_left,
        },
        cfg=use_cfg,
        phi=phi_t,
        phi_lock_threshold=lock_thr,
        num_modes=m,
        horizon_steps=k,
    )
    return HybridActionSample(
        mode_idx=mode_idx.detach(),
        z=z.detach(),
        stop_mono=stop_mono.detach(),
        first_swing_is_left=eff_fs_left.detach(),
        steps_4=steps_4,
        raw_steps_4=raw_steps_4.detach(),
        sign_y=sign_y.detach(),
        u1_locked=u1_locked.detach(),
        mode=mode.detach(),
        phi=phi_t.detach(),
        log_prob=ev.log_prob,
        log_prob_pi=ev.log_prob_pi,
        log_prob_cont=ev.log_prob_cont,
        log_prob_stop=ev.log_prob_stop,
        log_prob_first_swing=ev.log_prob_first_swing,
        ent_pi=ev.ent_pi,
        ent_cont=ev.ent_cont,
        ent_stop=ev.ent_stop,
        ent_first_swing=ev.ent_first_swing,
        cont_mask=ev.cont_mask.detach(),
        stop_mask=ev.stop_mask.detach(),
        first_swing_mask=ev.first_swing_mask.detach(),
    )


def compute_kl_to_bc(
    actor_raw: torch.Tensor,
    ref_raw: torch.Tensor,
    obs_state: torch.Tensor,
    *,
    cfg: FootstepSamplerRLCfg | None = None,
    phi: torch.Tensor | None = None,
    active_stop_1: torch.Tensor | None = None,
    phi_lock_threshold: float | None = None,
    stop_mask_mode: Literal["ref_expected", "actor_expected", "none"] | None = None,
    num_modes: int = SAMPLER_NUM_MODES,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
) -> dict[str, torch.Tensor]:
    """Compute exact analytical ``D_KL(actor || ref)`` decomposed into all 4 hybrid branches.

    Because KL divergence is strictly invariant under smooth invertible reparameterizations,
    the diagonal Gaussian KL in pre-``tanh`` space equals the exact squashed-Gaussian KL in
    physical ``(dx, dy, dpsi, T_k)`` space. Guarantees ``kl >= 0.0`` always and **exact ``0.0``**
    when ``actor_raw == ref_raw``.
    """
    use_cfg = FootstepSamplerRLCfg() if cfg is None else cfg
    lock_thr = use_cfg.phi_lock_threshold if phi_lock_threshold is None else float(phi_lock_threshold)
    sm_mode = use_cfg.kl_stop_mask_mode if stop_mask_mode is None else str(stop_mask_mode).lower()
    if sm_mode not in ("ref_expected", "actor_expected", "none"):
        raise ValueError(
            f"stop_mask_mode must be 'ref_expected', 'actor_expected', or 'none', got {sm_mode!r}."
        )

    dev = actor_raw.device
    dtype = actor_raw.dtype
    obs = obs_state.to(device=dev, dtype=dtype)
    ref = ref_raw.detach().to(device=dev, dtype=dtype)
    m = int(num_modes)
    k = int(horizon_steps)

    pa = decode_sampler_dist_params(actor_raw, use_cfg, num_modes=m, horizon_steps=k)
    pr = decode_sampler_dist_params(ref, use_cfg, num_modes=m, horizon_steps=k)

    mode = infer_mode_from_emode_torch(obs[..., SAMPLER_EMODE_SLICE])
    phi_t = (
        infer_phi_from_timing_torch(obs[..., SAMPLER_TIMING_SLICE])
        if phi is None
        else phi.to(device=dev, dtype=dtype).clamp(0.0, 1.0)
    )
    is_ds = mode == MODE_DS_STOP
    u1_locked = (~is_ds) & (phi_t > lock_thr)
    lead = actor_raw.shape[:-1]

    # 1. Exact categorical KL on pi_logits.
    log_pi_a = F.log_softmax(pa.pi_logits, dim=-1)
    log_pi_r = F.log_softmax(pr.pi_logits, dim=-1)
    pi_a = log_pi_a.exp()
    kl_pi = (pi_a * (log_pi_a - log_pi_r)).sum(dim=-1).clamp_min(0.0)

    # Build step-level survival weights S(k) = P(stop_{k-1} == 0), shape (..., M, K).
    if sm_mode == "none":
        surv = torch.ones((*lead, m, k), device=dev, dtype=dtype)
        p_stay_ds = torch.zeros((*lead, m), device=dev, dtype=dtype)
    else:
        p_src = (
            torch.sigmoid(pr.stop_logits).detach()
            if sm_mode == "ref_expected"
            else torch.sigmoid(pa.stop_logits)
        )
        p_stay_ds = p_src[..., 0]
        if active_stop_1 is not None:
            s1_l = (active_stop_1.to(device=dev, dtype=dtype).expand(lead) >= 0.5).to(dtype=dtype)
            s1_lm = s1_l.unsqueeze(-1).expand(*lead, m)
            p0_eff = torch.where(u1_locked.unsqueeze(-1), s1_lm, p_src[..., 0])
        else:
            p0_eff = torch.where(u1_locked.unsqueeze(-1), torch.zeros_like(p_src[..., 0]), p_src[..., 0])
        cont_prob = (
            torch.cat([(1.0 - p0_eff).unsqueeze(-1), 1.0 - p_src[..., 1:]], dim=-1)
            if k > 1
            else (1.0 - p0_eff).unsqueeze(-1)
        )
        ones_0 = torch.ones((*lead, m, 1), device=dev, dtype=dtype)
        if k > 1:
            surv = torch.cat([ones_0, torch.cumprod(cont_prob[..., :-1], dim=-1)], dim=-1)
        else:
            surv = ones_0

    lock_m = u1_locked.unsqueeze(-1).expand(*lead, m)
    is_ds_m = is_ds.unsqueeze(-1).expand(*lead, m)

    # Step-0 weights: strictly 0 when u1_locked (exact zero grad on k=0 heads).
    w_stop_0 = torch.where(lock_m, torch.zeros_like(surv[..., 0]), surv[..., 0]).unsqueeze(-1)
    w_cont_0_ds = (1.0 - p_stay_ds) if sm_mode != "none" else torch.ones_like(surv[..., 0])
    w_cont_0 = torch.where(
        lock_m,
        torch.zeros_like(surv[..., 0]),
        torch.where(is_ds_m, w_cont_0_ds, surv[..., 0]),
    ).unsqueeze(-1)
    if k > 1:
        w_stop = torch.cat([w_stop_0, surv[..., 1:]], dim=-1)
        w_cont = torch.cat([w_cont_0, surv[..., 1:]], dim=-1)
    else:
        w_stop = w_stop_0
        w_cont = w_cont_0

    # 2. Exact diagonal Gaussian KL in pre-tanh space.
    d_ls = pa.log_std - pr.log_std
    var_ratio = torch.exp(2.0 * d_ls)
    mean_diff_sq = ((pa.mu - pr.mu) * torch.exp(-pr.log_std)) ** 2
    kl_cont_elem = (0.5 * (var_ratio + mean_diff_sq - 1.0 - 2.0 * d_ls)).clamp_min(0.0)
    kl_cont_mk = kl_cont_elem.sum(dim=-1)  # (..., M, K)
    kl_cont_mk_masked = torch.where(w_cont > 0.0, w_cont * kl_cont_mk, torch.zeros_like(kl_cont_mk))
    kl_cont = (pi_a * kl_cont_mk_masked.sum(dim=-1)).sum(dim=-1).clamp_min(0.0)

    # 3. Exact Bernoulli KL on stop_logits.
    kl_stop_mk = _bernoulli_kl_from_logits(pa.stop_logits, pr.stop_logits)  # (..., M, K)
    kl_stop_mk_masked = torch.where(w_stop > 0.0, w_stop * kl_stop_mk, torch.zeros_like(kl_stop_mk))
    kl_stop = (pi_a * kl_stop_mk_masked.sum(dim=-1)).sum(dim=-1).clamp_min(0.0)

    # 4. Exact Bernoulli KL on first_swing_logit (strictly masked to MODE_DS_STOP).
    kl_fs_raw = _bernoulli_kl_from_logits(pa.first_swing_logit, pr.first_swing_logit)
    kl_first_swing = torch.where(is_ds, kl_fs_raw, torch.zeros_like(kl_fs_raw))

    kl_total = (
        float(use_cfg.kl_pi_weight) * kl_pi
        + float(use_cfg.kl_cont_weight) * kl_cont
        + float(use_cfg.kl_stop_weight) * kl_stop
        + float(use_cfg.kl_first_swing_weight) * kl_first_swing
    )
    return {
        "kl_total": kl_total,
        "kl_pi": kl_pi,
        "kl_cont": kl_cont,
        "kl_stop": kl_stop,
        "kl_first_swing": kl_first_swing,
    }


# ---------------------------------------------------------------------------
# 5. Full 8-Term Composite Step-Level Reward (DS-stop Right-Foot Anchored)
# ---------------------------------------------------------------------------


def _effective_stance_anchor_torch(
    obs_state: torch.Tensor,
    mode: torch.Tensor,
    first_swing_is_left: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(p_st_xy (B,2), psi_st (B,), p_sw_eff_xy (B,2))`` in reference ``F_stance``.

    Matches M2 audit ``M1`` (``292ae17``): in ``MODE_DS_STOP`` the reference origin is the Left
    foot and ``obs_state[:, 6:11]`` stores the Right foot, so when ``first_swing_is_left == True``
    the **Right foot** is the effective stance anchor and the Left foot ``(0, 0)`` is the initial
    swing foot.
    """
    bsz = obs_state.shape[0]
    dev = obs_state.device
    dtype = obs_state.dtype
    fs_bool = (
        first_swing_is_left.to(device=dev, dtype=torch.bool)
        if first_swing_is_left.dtype == torch.bool
        else (first_swing_is_left.to(device=dev, dtype=dtype) > 0.5)
    )
    ds_left = (mode == MODE_DS_STOP) & fs_bool
    sw_pose = obs_state[:, SAMPLER_SW_POSE_SLICE]  # [x, y, z, cos, sin]
    sw_xy = sw_pose[:, 0:2]
    sw_psi = torch.atan2(sw_pose[:, 4], sw_pose[:, 3])
    zeros_2 = torch.zeros((bsz, 2), device=dev, dtype=dtype)
    zeros_1 = torch.zeros((bsz,), device=dev, dtype=dtype)
    p_st_xy = torch.where(ds_left.unsqueeze(-1), sw_xy, zeros_2)
    psi_st = torch.where(ds_left, sw_psi, zeros_1)
    p_sw_eff_xy = torch.where(ds_left.unsqueeze(-1), zeros_2, sw_xy)
    return p_st_xy, psi_st, p_sw_eff_xy


def _project_points_to_path_torch(
    pts_xy: torch.Tensor,
    path_waypoints: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized exact polyline projection of ``pts_xy (B, P, 2)`` onto ``path_waypoints (B, N, 6)``.

    Returns ``(arc_s (B,P), lat_dist (B,P), cos_wp (B,P), sin_wp (B,P), v_ref (B,P))``.
    """
    bsz, n_pts, _ = pts_xy.shape
    n_wp = int(path_waypoints.shape[1])
    dev = pts_xy.device
    dtype = pts_xy.dtype
    wp_xy = path_waypoints[:, :, 0:2]  # (B, N, 2)
    wp_cs = path_waypoints[:, :, 2:4]  # (B, N, 2)
    wp_cs = wp_cs / torch.sqrt((wp_cs * wp_cs).sum(dim=-1, keepdim=True).clamp_min(1.0e-8))
    wp_v = path_waypoints[:, :, 4]  # (B, N)

    if n_wp == 1:
        diff = pts_xy - wp_xy[:, 0:1, :]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1.0e-12)
        return (
            torch.zeros((bsz, n_pts), device=dev, dtype=dtype),
            dist,
            wp_cs[:, 0:1, 0].expand(bsz, n_pts),
            wp_cs[:, 0:1, 1].expand(bsz, n_pts),
            wp_v[:, 0:1].expand(bsz, n_pts),
        )

    seg = wp_xy[:, 1:, :] - wp_xy[:, :-1, :]  # (B, N-1, 2)
    seg_len_sq = (seg * seg).sum(dim=-1)  # (B, N-1)
    seg_len = torch.sqrt(seg_len_sq.clamp_min(1.0e-12))
    seg_len_exact = torch.where(seg_len_sq > 1.0e-12, seg_len, torch.zeros_like(seg_len))
    wp_s = torch.cat(
        [torch.zeros((bsz, 1), device=dev, dtype=dtype), torch.cumsum(seg_len_exact, dim=-1)],
        dim=-1,
    )  # (B, N)

    # Project each point (B, P, 1, 2) onto each segment (B, 1, N-1, 2).
    a = wp_xy[:, :-1, :].unsqueeze(1)  # (B, 1, N-1, 2)
    ab = seg.unsqueeze(1)  # (B, 1, N-1, 2)
    ap = pts_xy.unsqueeze(2) - a  # (B, P, N-1, 2)
    denom = seg_len_sq.unsqueeze(1).clamp_min(1.0e-12)
    t_raw = (ap * ab).sum(dim=-1) / denom
    t = torch.where(seg_len_sq.unsqueeze(1) > 1.0e-12, t_raw.clamp(0.0, 1.0), torch.zeros_like(t_raw))
    proj = a + t.unsqueeze(-1) * ab  # (B, P, N-1, 2)
    d_sq = ((pts_xy.unsqueeze(2) - proj) ** 2).sum(dim=-1)  # (B, P, N-1)

    best_seg = d_sq.argmin(dim=-1)  # (B, P)
    best_idx = best_seg.unsqueeze(-1)
    best_d_sq = d_sq.gather(2, best_idx).squeeze(-1)
    best_t = t.gather(2, best_idx).squeeze(-1)
    lat_dist = torch.sqrt(best_d_sq.clamp_min(0.0))

    s0 = wp_s[:, :-1].unsqueeze(1).expand(bsz, n_pts, n_wp - 1).gather(2, best_idx).squeeze(-1)
    slen = seg_len_exact.unsqueeze(1).expand(bsz, n_pts, n_wp - 1).gather(2, best_idx).squeeze(-1)
    arc_s = s0 + best_t * slen

    c0 = wp_cs[:, :-1, 0].unsqueeze(1).expand(bsz, n_pts, n_wp - 1).gather(2, best_idx).squeeze(-1)
    c1 = wp_cs[:, 1:, 0].unsqueeze(1).expand(bsz, n_pts, n_wp - 1).gather(2, best_idx).squeeze(-1)
    sn0 = wp_cs[:, :-1, 1].unsqueeze(1).expand(bsz, n_pts, n_wp - 1).gather(2, best_idx).squeeze(-1)
    sn1 = wp_cs[:, 1:, 1].unsqueeze(1).expand(bsz, n_pts, n_wp - 1).gather(2, best_idx).squeeze(-1)
    c_i = (1.0 - best_t) * c0 + best_t * c1
    s_i = (1.0 - best_t) * sn0 + best_t * sn1
    cs_n = torch.sqrt((c_i * c_i + s_i * s_i).clamp_min(1.0e-8))
    cos_wp = c_i / cs_n
    sin_wp = s_i / cs_n

    v0 = wp_v[:, :-1].unsqueeze(1).expand(bsz, n_pts, n_wp - 1).gather(2, best_idx).squeeze(-1)
    v1 = wp_v[:, 1:].unsqueeze(1).expand(bsz, n_pts, n_wp - 1).gather(2, best_idx).squeeze(-1)
    v_ref = (1.0 - best_t) * v0 + best_t * v1
    return arc_s, lat_dist, cos_wp, sin_wp, v_ref


def _rot2d_inv_torch(c: torch.Tensor, s: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    return torch.stack([c * xy[..., 0] + s * xy[..., 1], -s * xy[..., 0] + c * xy[..., 1]], dim=-1)


def _anchor_landability_obs_core_for_u1(
    obs_state: torch.Tensor,
    mode: torch.Tensor,
    fs_left_bool: torch.Tensor,
    t1_dur: torch.Tensor,
) -> torch.Tensor:
    """Build 29-D ``obs_state_core`` expressed in the effective stance frame for ``u_1``.

    In ``MODE_DS_STOP`` exiting into swing:
      * updates ``e_mode`` to the exit swing mode (``L_swing`` if ``fs_left_bool`` else ``R_swing``)
        and ``timing`` to ``[0, 1, t1_dur]``.
      * when ``fs_left_bool == True``, rigidly re-anchors ``sw_pose`` (Left foot in ``F_R``),
        ``sw_vel``, ``pel_pose``, ``v_com_xy``, and ``xi_dcm_xy`` from ``F_L`` into ``F_R``!
    """
    core = extract_landability_obs_core_torch(obs_state).to(dtype=torch.float32)
    is_ds = mode == MODE_DS_STOP
    if not bool(is_ds.any().item()):
        return core

    bsz = core.shape[0]
    dev = core.device
    ds_left = is_ds & fs_left_bool

    # Exit e_mode and timing for DS rows.
    e_mode_exit = torch.zeros((bsz, 3), device=dev, dtype=torch.float32)
    e_mode_exit[:, 0] = fs_left_bool.to(dtype=torch.float32)
    e_mode_exit[:, 1] = (~fs_left_bool).to(dtype=torch.float32)
    e_mode = torch.where(is_ds.unsqueeze(-1), e_mode_exit, core[:, 0:3])

    timing_exit = torch.stack(
        [
            torch.zeros((bsz,), device=dev, dtype=torch.float32),
            torch.ones((bsz,), device=dev, dtype=torch.float32),
            t1_dur.to(device=dev, dtype=torch.float32).clamp(G1_STEP_T_MIN, G1_STEP_T_MAX),
        ],
        dim=-1,
    )
    timing = torch.where(is_ds.unsqueeze(-1), timing_exit, core[:, 3:6])

    # Right foot pose in F_L stored in core[:, 6:11] = [xr, yr, zr, cos_r, sin_r].
    p_r_xy = core[:, 6:8]
    p_r_z = core[:, 8:9]
    cs_r = core[:, 9:11]
    cs_r_u = cs_r / torch.sqrt((cs_r * cs_r).sum(dim=-1, keepdim=True).clamp_min(1.0e-8))
    c_r, s_r = cs_r_u[:, 0], cs_r_u[:, 1]

    # Left foot (0, 0, 0, 1, 0) transformed into F_R.
    l_in_r_xy = _rot2d_inv_torch(c_r, s_r, -p_r_xy)
    sw_pose_r = torch.cat([l_in_r_xy, -p_r_z, c_r.unsqueeze(-1), (-s_r).unsqueeze(-1)], dim=-1)
    sw_pose = torch.where(ds_left.unsqueeze(-1), sw_pose_r, core[:, 6:11])

    # Left foot velocity in F_L is 0; keep zeros when swapping in DS-stop.
    sw_vel = torch.where(ds_left.unsqueeze(-1), torch.zeros_like(core[:, 11:14]), core[:, 11:14])

    # Pelvis pose, v_com_xy, xi_dcm_xy transformed into F_R.
    pel_xy_r = _rot2d_inv_torch(c_r, s_r, core[:, 14:16] - p_r_xy)
    pel_z_r = core[:, 16:17] - p_r_z
    c_p, s_p = core[:, 17], core[:, 18]
    pel_pose_r = torch.cat(
        [
            pel_xy_r,
            pel_z_r,
            (c_p * c_r + s_p * s_r).unsqueeze(-1),
            (s_p * c_r - c_p * s_r).unsqueeze(-1),
        ],
        dim=-1,
    )
    pel_pose = torch.where(ds_left.unsqueeze(-1), pel_pose_r, core[:, 14:19])

    v_com = torch.where(
        ds_left.unsqueeze(-1), _rot2d_inv_torch(c_r, s_r, core[:, 19:21]), core[:, 19:21]
    )
    xi_dcm = torch.where(
        ds_left.unsqueeze(-1),
        _rot2d_inv_torch(c_r, s_r, core[:, 21:23] - p_r_xy),
        core[:, 21:23],
    )
    # proj_grav [23:26] and ang_vel_b [26:29] are body-frame (unchanged).
    return torch.cat([e_mode, timing, sw_pose, sw_vel, pel_pose, v_com, xi_dcm, core[:, 23:29]], dim=-1)


def _extrapolate_landability_obs_core_for_u2(
    core_u1: torch.Tensor,
    step1: torch.Tensor,
    t2_dur: torch.Tensor,
    dt_1: torch.Tensor,
) -> torch.Tensor:
    """Build chained 29-D ``obs_state_core`` at ``u_1`` touchdown expressed in ``F_{u1}``."""
    bsz = core_u1.shape[0]
    dev = core_u1.device
    dtype = core_u1.dtype

    # Flip L_swing <-> R_swing for u_2.
    u1_is_left = core_u1[:, 0] >= core_u1[:, 1]
    e_mode_2 = torch.zeros((bsz, 3), device=dev, dtype=dtype)
    e_mode_2[:, 0] = (~u1_is_left).to(dtype=dtype)
    e_mode_2[:, 1] = u1_is_left.to(dtype=dtype)

    timing_2 = torch.stack(
        [
            torch.zeros((bsz,), device=dev, dtype=dtype),
            torch.ones((bsz,), device=dev, dtype=dtype),
            t2_dur.to(device=dev, dtype=dtype).clamp(G1_STEP_T_MIN, G1_STEP_T_MAX),
        ],
        dim=-1,
    )

    dx1 = step1[:, 0]
    dy1 = step1[:, 1]
    dpsi1 = step1[:, 2]
    c1 = torch.cos(dpsi1)
    s1 = torch.sin(dpsi1)
    u1_xy = torch.stack([dx1, dy1], dim=-1)

    # Previous stance foot (0, 0, 0) becomes swing foot at start of u_2, expressed in F_{u1}.
    sw2_xy = _rot2d_inv_torch(c1, s1, -u1_xy)
    sw_pose_2 = torch.cat(
        [
            sw2_xy,
            torch.zeros((bsz, 1), device=dev, dtype=dtype),
            c1.unsqueeze(-1),
            (-s1).unsqueeze(-1),
        ],
        dim=-1,
    )
    sw_vel_2 = torch.zeros((bsz, 3), device=dev, dtype=dtype)

    pel2_xy = 0.5 * sw2_xy
    pel2_z = core_u1[:, 16:17].clamp(0.55, 0.90)
    c_half = torch.cos(-0.5 * dpsi1).unsqueeze(-1)
    s_half = torch.sin(-0.5 * dpsi1).unsqueeze(-1)
    pel_pose_2 = torch.cat([pel2_xy, pel2_z, c_half, s_half], dim=-1)

    # Clamped LIPM DCM propagation over dt_1, shifted into F_{u1}.
    xi_0 = core_u1[:, 21:23]
    growth = torch.exp((G1_OMEGA_0 * dt_1.clamp(0.0, G1_STEP_T_MAX)).clamp(max=2.0)).unsqueeze(-1)
    xi_td_in_u0 = (xi_0 * growth).clamp(-1.5, 1.5)
    xi_2 = _rot2d_inv_torch(c1, s1, xi_td_in_u0 - u1_xy).clamp(-0.6, 0.6)
    v_com_2 = (G1_OMEGA_0 * (xi_2 - pel2_xy)).clamp(-1.5, 1.5)

    proj_grav_2 = torch.zeros((bsz, 3), device=dev, dtype=dtype)
    proj_grav_2[:, 2] = -1.0
    ang_vel_2 = torch.zeros((bsz, 3), device=dev, dtype=dtype)

    return torch.cat(
        [e_mode_2, timing_2, sw_pose_2, sw_vel_2, pel_pose_2, v_com_2, xi_2, proj_grav_2, ang_vel_2],
        dim=-1,
    )


def _score_landability_output(
    out: Any,
    cfg: FootstepSamplerRLCfg,
    thresholds: StepOutcomeThresholds,
) -> torch.Tensor:
    """Convert calibrated ``LandabilityOutput`` into a per-sample non-positive safety margin score."""
    m6 = out.margins_6  # [e_land_xy, e_land_yaw, peak_tilt, max_slip, torque_ratio, e_dcm]
    thr_xy = max(float(thresholds.max_e_land_xy_m), 1.0e-3)
    thr_yaw = max(float(thresholds.max_e_land_yaw_rad), 1.0e-3)
    thr_tilt = max(float(thresholds.max_peak_tilt_rad), 1.0e-3)
    thr_slip = max(float(thresholds.max_slip_m), 1.0e-3)
    thr_trq = max(float(thresholds.max_torque_ratio), 1.0e-3)

    e_xy = m6[..., 0]
    e_yaw = m6[..., 1]
    tilt = m6[..., 2]
    slip = m6[..., 3]
    trq = m6[..., 4]
    e_dcm = m6[..., 5]

    return (
        float(cfg.w_land_feasible) * (out.feasible_prob - 1.0)
        - float(cfg.w_land_xy) * (e_xy / thr_xy)
        - float(cfg.w_land_yaw) * (e_yaw / thr_yaw)
        - float(cfg.w_land_tilt) * (tilt / thr_tilt + F.relu(tilt - thr_tilt) / thr_tilt)
        - float(cfg.w_land_slip) * (slip / thr_slip)
        - float(cfg.w_land_torque) * (trq / thr_trq + F.relu(trq - thr_trq) / thr_trq)
        - float(cfg.w_land_dcm) * (e_dcm / _DCM_CAPTURE_MARGIN_M)
        - float(cfg.w_land_fall) * out.p_fall
    )


def compute_composite_step_reward(
    start_batch: RolloutStartBatch | Mapping[str, Any],
    plan_4step: Plan4Step | Mapping[str, Any],
    rollout_out: Mapping[str, Any],
    cfg: FootstepSamplerRLCfg,
    *,
    landability_head: LandabilityHead | None = None,
    kl_dict: Mapping[str, torch.Tensor] | None = None,
    ent_dict: Mapping[str, torch.Tensor] | None = None,
    w_kl_bc_override: float | None = None,
    raw_steps_4: torch.Tensor | None = None,
    horizon: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the full 8-term Stage 2 composite step-level reward (spec §5.3).

    Returns ``(total_reward (B,), breakdown_dict)`` where ``breakdown_dict`` exposes all 8 terms
    (``r_progress``, ``r_tracking``, ``r_wm``, ``r_v_h``, ``r_far_analytic``, ``r_landability``,
    ``r_kl_bc``, ``r_entropy``), ``r_total``, ``r_total_with_reg``, and physical diagnostics.
    """
    sb = _coerce_start_batch(start_batch)
    p4 = _coerce_plan_4step(plan_4step)

    dev = sb.obs_state.device
    dtype = torch.float32
    obs = sb.obs_state.detach().to(device=dev, dtype=dtype)
    path_wp = sb.path_waypoints.detach().to(device=dev, dtype=dtype)
    obs_tubes = sb.obs_tubes.detach().to(device=dev, dtype=dtype)
    steps = p4.steps_4.detach().to(device=dev, dtype=dtype)
    stop_raw = p4.stop_4.detach().to(device=dev, dtype=dtype)
    stop_4 = torch.cummax((stop_raw >= 0.5).to(dtype=dtype), dim=-1).values
    fs_in = p4.first_swing_is_left.detach().to(device=dev)
    fs_bool = fs_in.to(dtype=torch.bool) if fs_in.dtype == torch.bool else (fs_in > 0.5)

    bsz, k_len, _ = steps.shape
    h_eff = int(cfg.horizon if horizon is None else horizon)

    mode = infer_mode_from_emode_torch(obs[:, SAMPLER_EMODE_SLICE])
    phi = infer_phi_from_timing_torch(obs[:, SAMPLER_TIMING_SLICE]).clamp(0.0, 1.0)
    is_ds = mode == MODE_DS_STOP
    u1_locked = (~is_ds) & (phi > float(cfg.phi_lock_threshold))

    eff_fs_left = torch.where(
        mode == MODE_LEFT_SWING,
        torch.ones((bsz,), device=dev, dtype=torch.bool),
        torch.where(
            mode == MODE_RIGHT_SWING,
            torch.zeros((bsz,), device=dev, dtype=torch.bool),
            fs_bool,
        ),
    )
    sign_y = compute_swing_sign_schedule_torch(mode, eff_fs_left, horizon_steps=k_len, dtype=dtype)

    # Effective stance anchor (Right foot obs_state[6:11] when MODE_DS_STOP & first_swing_is_left).
    p_st_xy, psi_st, p_sw_eff_xy = _effective_stance_anchor_torch(obs, mode, eff_fs_left)
    p_mid_0 = 0.5 * (p_st_xy + p_sw_eff_xy)  # (B, 2)
    pel_pose = obs[:, SAMPLER_PEL_POSE_SLICE]
    psi_0 = torch.atan2(pel_pose[:, 4], pel_pose[:, 3])

    # Executed step mask: staying in DS-stop (is_ds & stop_4[:,0]==1) executes 0 steps.
    exec_0 = (~is_ds) | (stop_4[:, 0] < 0.5)
    if k_len > 1:
        exec_mask = torch.cat([exec_0.unsqueeze(-1), stop_4[:, :-1] < 0.5], dim=-1)  # (B, K)
    else:
        exec_mask = exec_0.unsqueeze(-1)
    exec_f = exec_mask.to(dtype=dtype)
    exec_count = exec_f.sum(dim=-1)  # (B,)

    # Chain relative SE(2) steps from effective stance anchor.
    px = p_st_xy[:, 0]
    py = p_st_xy[:, 1]
    psi = psi_st
    cur_mid = p_mid_0
    cur_psi_mid = psi_0
    t_acc = torch.zeros((bsz,), device=dev, dtype=dtype)

    p_stance_list: list[torch.Tensor] = []
    p_foot_list: list[torch.Tensor] = []
    p_mid_list: list[torch.Tensor] = []
    psi_mid_list: list[torch.Tensor] = []
    t_end_list: list[torch.Tensor] = []
    dt_list: list[torch.Tensor] = []
    stride_list: list[torch.Tensor] = []

    for k in range(k_len):
        ex_k = exec_mask[:, k]
        dx_k = steps[:, k, 0]
        dy_k = steps[:, k, 1]
        dpsi_k = steps[:, k, 2]
        tk = steps[:, k, 3].clamp(G1_STEP_T_MIN, G1_STEP_T_MAX)
        c_p = torch.cos(psi)
        s_p = torch.sin(psi)
        nx_c = px + c_p * dx_k - s_p * dy_k
        ny_c = py + s_p * dx_k + c_p * dy_k
        npsi_c = psi + dpsi_k
        mid_c = torch.stack([0.5 * (px + nx_c), 0.5 * (py + ny_c)], dim=-1)
        psi_mid_c = psi + 0.5 * dpsi_k

        dt_k_raw = (
            torch.where(is_ds, tk, ((1.0 - phi) * tk).clamp(0.02, G1_STEP_T_MAX)) if k == 0 else tk
        )
        dt_k = torch.where(ex_k, dt_k_raw, torch.zeros_like(dt_k_raw))
        t_end_k = t_acc + dt_k

        p_stance_list.append(torch.stack([px, py], dim=-1))
        nx = torch.where(ex_k, nx_c, px)
        ny = torch.where(ex_k, ny_c, py)
        npsi = torch.where(ex_k, npsi_c, psi)
        p_foot_k = torch.stack([nx, ny], dim=-1)
        p_mid_k = torch.where(ex_k.unsqueeze(-1), mid_c, cur_mid)
        psi_mid_k = torch.where(ex_k, psi_mid_c, cur_psi_mid)

        # Forward/planar center-of-mass stride displacement per executed step.
        stride_k = (p_mid_k - cur_mid).norm(dim=-1)
        stride_list.append(stride_k)

        p_foot_list.append(p_foot_k)
        p_mid_list.append(p_mid_k)
        psi_mid_list.append(psi_mid_k)
        t_end_list.append(t_end_k)
        dt_list.append(dt_k)

        cont_after = ex_k & (stop_4[:, k] < 0.5)
        t_acc = t_end_k + torch.where(
            cont_after,
            torch.full_like(t_end_k, _DEFAULT_DS_DURATION_S),
            torch.zeros_like(t_end_k),
        )
        px, py, psi = nx, ny, npsi
        cur_mid = p_mid_k
        cur_psi_mid = psi_mid_k

    p_stance_chain = torch.stack(p_stance_list, dim=1)  # (B, K, 2)
    p_foot_chain = torch.stack(p_foot_list, dim=1)  # (B, K, 2)
    p_mid_chain = torch.stack(p_mid_list, dim=1)  # (B, K, 2)
    psi_mid_chain = torch.stack(psi_mid_list, dim=1)  # (B, K)
    t_end_chain = torch.stack(t_end_list, dim=1)  # (B, K)
    dt_chain = torch.stack(dt_list, dim=1)  # (B, K)
    stride_chain = torch.stack(stride_list, dim=1)  # (B, K)

    # Project initial midpoint + K chained midpoints onto path polyline.
    all_mids = torch.cat([p_mid_0.unsqueeze(1), p_mid_chain], dim=1)  # (B, K+1, 2)
    arc_all, lat_all, cwp_all, swp_all, vref_all = _project_points_to_path_torch(all_mids, path_wp)
    arc_0 = arc_all[:, 0]
    lat_0 = lat_all[:, 0]
    cwp_0, swp_0 = cwp_all[:, 0], swp_all[:, 0]
    vref_0 = vref_all[:, 0]

    arc_k = arc_all[:, 1:]  # (B, K)
    lat_k = lat_all[:, 1:]  # (B, K)
    cwp_k, swp_k = cwp_all[:, 1:], swp_all[:, 1:]
    vref_k = vref_all[:, 1:]  # (B, K)
    yaw_err_k = (torch.cos(psi_mid_chain) - cwp_k) ** 2 + (torch.sin(psi_mid_chain) - swp_k) ** 2
    yaw_err_0 = (torch.cos(psi_0) - cwp_0) ** 2 + (torch.sin(psi_0) - swp_0) ** 2

    # Total path arc length to detect stationary in-place turn paths.
    if path_wp.shape[1] >= 2:
        wp_seg = path_wp[:, 1:, 0:2] - path_wp[:, :-1, 0:2]
        total_path_s = torch.sqrt((wp_seg * wp_seg).sum(dim=-1).clamp_min(1.0e-12))
        total_path_s = torch.where(
            (wp_seg * wp_seg).sum(dim=-1) > 1.0e-12, total_path_s, torch.zeros_like(total_path_s)
        ).sum(dim=-1)
    else:
        total_path_s = torch.zeros((bsz,), device=dev, dtype=dtype)
    is_stationary_path = total_path_s < 1.0e-4

    # ------------------------------------------------------------------
    # Term 1: Path arc-length progress + v_ref speed matching (u_1..u_4)
    # ------------------------------------------------------------------
    arc_last = arc_k[:, -1] if k_len > 0 else arc_0  # post-stop holds preserve last executed mid
    delta_s = torch.where(exec_count > 0.5, arc_last - arc_0, torch.zeros_like(arc_0)).clamp(
        -2.0, 3.0
    )

    # Stationary in-place turn yaw progress toward final waypoint heading.
    wp_end_cs = path_wp[:, -1, 2:4]
    wp_end_cs = wp_end_cs / torch.sqrt((wp_end_cs * wp_end_cs).sum(dim=-1, keepdim=True).clamp_min(1.0e-8))
    psi_goal_end = torch.atan2(wp_end_cs[:, 1], wp_end_cs[:, 0])
    d_psi_0 = torch.atan2(torch.sin(psi_0 - psi_goal_end), torch.cos(psi_0 - psi_goal_end)).abs()
    psi_last = psi_mid_chain[:, -1] if k_len > 0 else psi_0
    d_psi_last = torch.atan2(
        torch.sin(psi_last - psi_goal_end), torch.cos(psi_last - psi_goal_end)
    ).abs()
    yaw_prog = (d_psi_0 - d_psi_last).clamp(-math.pi, math.pi)
    progress_raw = torch.where(is_stationary_path, 0.5 * yaw_prog, delta_s)

    total_time = dt_chain.sum(dim=-1)
    v_exec = torch.where(
        exec_count > 0.5,
        delta_s.clamp_min(0.0) / total_time.clamp_min(0.10),
        torch.zeros_like(total_time),
    )
    v_ref_mean = torch.where(
        exec_count > 0.5,
        (vref_k * exec_f).sum(dim=-1) / exec_count.clamp_min(1.0),
        vref_0,
    ).clamp_min(0.0)
    v_ref_score = torch.exp(-(((v_exec - v_ref_mean) / 0.25) ** 2))
    r_progress = float(cfg.w_path_progress) * progress_raw + float(cfg.w_v_ref) * v_ref_score

    # ------------------------------------------------------------------
    # Term 2: Path lateral / heading tracking + terminal stop (u_1..u_4)
    # ------------------------------------------------------------------
    lat_smooth_k = F.smooth_l1_loss(lat_k, torch.zeros_like(lat_k), beta=0.10, reduction="none")
    lat_smooth_0 = F.smooth_l1_loss(lat_0, torch.zeros_like(lat_0), beta=0.10, reduction="none")
    mean_lat_loss = torch.where(
        exec_count > 0.5,
        (lat_smooth_k * exec_f).sum(dim=-1) / exec_count.clamp_min(1.0),
        lat_smooth_0,
    )
    mean_lat_m = torch.where(
        exec_count > 0.5,
        (lat_k * exec_f).sum(dim=-1) / exec_count.clamp_min(1.0),
        lat_0,
    )
    mean_yaw_err = torch.where(
        exec_count > 0.5,
        (yaw_err_k * exec_f).sum(dim=-1) / exec_count.clamp_min(1.0),
        yaw_err_0,
    )

    # Terminal waypoint stop precision (exact 0.0 when no waypoint has is_terminal > 0.5).
    term_flags = path_wp[:, :, 5] > 0.5  # (B, N)
    has_term = term_flags.any(dim=-1)  # (B,)
    n_wp = path_wp.shape[1]
    wp_arange = torch.arange(n_wp, device=dev).unsqueeze(0).expand(bsz, n_wp)
    first_term_idx = torch.where(term_flags, wp_arange, torch.full_like(wp_arange, n_wp - 1)).amin(
        dim=-1
    )  # (B,)
    idx_1 = first_term_idx.reshape(bsz, 1, 1)
    term_wp = path_wp.gather(1, idx_1.expand(bsz, 1, SAMPLER_WAYPOINT_DIM)).squeeze(1)  # (B, 6)
    term_xy = term_wp[:, 0:2]
    term_cs = term_wp[:, 2:4]
    term_cs = term_cs / torch.sqrt((term_cs * term_cs).sum(dim=-1, keepdim=True).clamp_min(1.0e-8))
    p_mid_last = p_mid_chain[:, -1] if k_len > 0 else p_mid_0
    d_term_0 = (p_mid_0 - term_xy).norm(dim=-1)
    d_term_last = (p_mid_last - term_xy).norm(dim=-1)
    yaw_term_last = (torch.cos(psi_last) - term_cs[:, 0]) ** 2 + (
        torch.sin(psi_last) - term_cs[:, 1]
    ) ** 2
    in_term_zone = has_term & ((d_term_0 <= 1.20) | (d_term_last <= 0.35))
    stopped_any = stop_4.amax(dim=-1) > 0.5
    stop_prec = torch.exp(-((d_term_last / 0.15) ** 2)) * torch.exp(-yaw_term_last / 0.25) - 0.5 * d_term_last
    miss_stop_pen = torch.where(
        (d_term_last < 0.18) & (term_wp[:, 4] < 0.05),
        -0.5 * torch.exp(-((d_term_last / 0.18) ** 2)),
        torch.zeros_like(d_term_last),
    )
    term_score = torch.where(
        in_term_zone,
        torch.where(stopped_any, stop_prec, miss_stop_pen),
        torch.zeros_like(d_term_last),
    )
    r_tracking = (
        -float(cfg.w_path_lat) * mean_lat_loss
        - float(cfg.w_path_yaw) * mean_yaw_err
        + float(cfg.w_terminal_stop) * term_score
    )

    # ------------------------------------------------------------------
    # Term 3: Closed-loop WM short-horizon return + survival (u_1..u_2)
    # ------------------------------------------------------------------
    wm_ret = (
        rollout_out.get("wm_return", rollout_out.get("sim_return"))
        .detach()
        .to(device=dev, dtype=dtype)
    )
    surv_final = rollout_out["survival_final"].detach().to(device=dev, dtype=dtype)
    r_wm = float(cfg.w_wm_return) * wm_ret + float(cfg.w_survival) * surv_final

    # ------------------------------------------------------------------
    # Term 4: Terminal value truncation gamma^H * c_H * min(v1, v2)
    # ------------------------------------------------------------------
    if "discounted_v_h" in rollout_out:
        disc_v_h = rollout_out["discounted_v_h"].detach().to(device=dev, dtype=dtype)
    else:
        v_h = rollout_out.get("v_h", torch.zeros_like(wm_ret)).detach().to(device=dev, dtype=dtype)
        disc_v_h = (float(cfg.gamma) ** h_eff) * surv_final * v_h
    r_v_h = float(cfg.w_v_h) * disc_v_h

    # ------------------------------------------------------------------
    # Term 5: Far analytical path / LIPM-DCM / obstacle DCBF / kin (u_3..u_4)
    # ------------------------------------------------------------------
    zeros_b = torch.zeros((bsz,), device=dev, dtype=dtype)
    far_start = min(2, k_len)
    if k_len > 2:
        far_exec = exec_f[:, far_start:]  # (B, K-2)
        far_cnt = far_exec.sum(dim=-1)
        far_path_per_k = lat_smooth_k[:, far_start:] + 0.5 * yaw_err_k[:, far_start:]
        far_path_cost = torch.where(
            far_cnt > 0.5,
            (far_path_per_k * far_exec).sum(dim=-1) / far_cnt.clamp_min(1.0),
            zeros_b,
        )
    else:
        far_path_cost = zeros_b

    # Backward-normalized multi-step LIPM-DCM residual (bounded exp(-omega_0 * dt) in (0, 1]).
    xi_0 = obs[:, SAMPLER_XI_DCM_SLICE]  # (B, 2)
    beta_prev = torch.ones((bsz,), device=dev, dtype=dtype)
    zmp_accum = torch.zeros((bsz, 2), device=dev, dtype=dtype)
    dcm_far_accum = torch.zeros((bsz,), device=dev, dtype=dtype)
    dcm_far_cnt = torch.zeros((bsz,), device=dev, dtype=dtype)
    for k in range(k_len):
        ex_kf = exec_f[:, k]
        alpha_k = torch.exp(-G1_OMEGA_0 * dt_chain[:, k].clamp(0.0, G1_STEP_T_MAX))
        beta_cur = beta_prev * alpha_k
        pst_k = p_stance_chain[:, k]
        pft_k = p_foot_chain[:, k]
        zmp_accum = zmp_accum + (beta_prev - beta_cur).unsqueeze(-1) * pst_k
        s_k = stop_4[:, k].unsqueeze(-1)
        target_k = (1.0 - s_k) * pft_k + s_k * (0.5 * (pst_k + pft_k))
        if k >= 2:
            res_back = xi_0 - zmp_accum - beta_cur.unsqueeze(-1) * target_k
            d_back = torch.sqrt((res_back * res_back).sum(dim=-1) + 1.0e-8)
            hinge_global = F.relu(d_back - _DCM_CAPTURE_MARGIN_M * beta_cur)
            # Bounded local step-k capture residual so u_3..u_4 keep non-vanishing scale.
            disp_k = (target_k - pst_k).norm(dim=-1)
            hinge_local = F.relu(alpha_k * disp_k - _DCM_CAPTURE_MARGIN_M * (1.0 + alpha_k))
            dcm_far_accum = dcm_far_accum + (hinge_global + hinge_local**2) * ex_kf
            dcm_far_cnt = dcm_far_cnt + ex_kf
        beta_prev = beta_cur
    far_dcm_cost = torch.where(
        dcm_far_cnt > 0.5, dcm_far_accum / dcm_far_cnt.clamp_min(1.0), zeros_b
    )

    # Masked DynamicObstacleTube dual-envelope DCBF clearance penalty.
    # Strictly sanitize invalid slots via torch.where BEFORE ANY arithmetic (immune to nan/±inf/±1e6).
    far_obs_cost = zeros_b
    near_obs_cost = zeros_b
    if obs_tubes.shape[1] > 0 and k_len > 0:
        raw_v = obs_tubes[:, :, SAMPLER_OBS_TUBE_VALID_IDX]
        obs_valid = torch.isfinite(raw_v) & (raw_v > 0.5)  # (B, M_obs)
        raw_f = obs_tubes[:, :, :SAMPLER_OBS_TUBE_FEAT_DIM]  # (B, M_obs, 6)
        safe_f = torch.where(obs_valid.unsqueeze(-1), raw_f, torch.zeros_like(raw_f))
        c0 = safe_f[:, :, 0:2]  # (B, M_obs, 2)
        vel = safe_f[:, :, 2:4]  # (B, M_obs, 2)
        rad = safe_f[:, :, 4].clamp_min(0.0)  # (B, M_obs)
        sig_v = safe_f[:, :, 5].clamp_min(0.0)  # (B, M_obs)

        margin = float(cfg.obs_clearance_margin_m)
        alpha_cbf = float(cfg.dcbf_alpha)

        # Initial t=0 clearance h_init (B, M_obs).
        d_foot_0 = torch.sqrt(((p_st_xy.unsqueeze(1) - c0) ** 2).sum(dim=-1) + 1.0e-8)
        d_body_0 = torch.sqrt(((p_mid_0.unsqueeze(1) - c0) ** 2).sum(dim=-1) + 1.0e-8)
        h_prev = torch.minimum(
            d_foot_0 - (rad + G1_FOOT_COLLISION_RADIUS + margin),
            d_body_0 - (rad + G1_UPPER_BODY_RADIUS + margin),
        )

        # Propagate across k = 0..K-1.
        c_t = c0.unsqueeze(1) + vel.unsqueeze(1) * t_end_chain[:, :, None, None]  # (B, K, M_obs, 2)
        r_t = rad.unsqueeze(1) + sig_v.unsqueeze(1) * t_end_chain[:, :, None]  # (B, K, M_obs)
        d_foot = torch.sqrt(((p_foot_chain.unsqueeze(2) - c_t) ** 2).sum(dim=-1) + 1.0e-8)
        d_body = torch.sqrt(((p_mid_chain.unsqueeze(2) - c_t) ** 2).sum(dim=-1) + 1.0e-8)
        h_foot = d_foot - (r_t + G1_FOOT_COLLISION_RADIUS + margin)
        h_body = d_body - (r_t + G1_UPPER_BODY_RADIUS + margin)
        h_all = torch.minimum(h_foot, h_body)  # (B, K, M_obs)

        h_seq_prev = (
            torch.cat([h_prev.unsqueeze(1), h_all[:, :-1, :]], dim=1)
            if k_len > 1
            else h_prev.unsqueeze(1)
        )
        pen_soft = F.relu(-h_foot) ** 2 + F.relu(-h_body) ** 2
        dcbf_viol = torch.where(
            h_all < 0.5,
            F.relu((1.0 - alpha_cbf) * h_seq_prev - h_all) ** 2,
            torch.zeros_like(h_all),
        )
        pen_raw = pen_soft + 0.5 * dcbf_viol
        pen_masked = torch.where(obs_valid.unsqueeze(1), pen_raw, torch.zeros_like(pen_raw))

        # Mask out locked step-0 (immutable active_u1) and unexecuted post-stop steps.
        unlock_0 = (~u1_locked).to(dtype=dtype).unsqueeze(-1)
        unlock_k = (
            torch.cat([unlock_0, torch.ones((bsz, k_len - 1), device=dev, dtype=dtype)], dim=-1)
            if k_len > 1
            else unlock_0
        )
        obs_step_w = exec_f * unlock_k  # (B, K)
        pen_per_k = pen_masked.sum(dim=-1) * obs_step_w  # (B, K)
        near_obs_cost = pen_per_k[:, :far_start].sum(dim=-1)
        far_obs_cost = pen_per_k[:, far_start:].sum(dim=-1) if k_len > 2 else zeros_b

    obs_dcbf_cost = (
        far_obs_cost + near_obs_cost if bool(cfg.far_obs_include_near) else far_obs_cost
    )

    # Bidirectional 0.15 m anti-crossover + 1.35 reachability ellipsoid hinge (pre-projection when given).
    kin_src = (
        raw_steps_4.detach().to(device=dev, dtype=dtype)
        if raw_steps_4 is not None
        else (
            p4.raw_steps_4.detach().to(device=dev, dtype=dtype)
            if p4.raw_steps_4 is not None
            else steps
        )
    )
    dx_r = kin_src[:, :, 0]
    dy_r = kin_src[:, :, 1]
    dpsi_r = kin_src[:, :, 2]
    lat_fwd = sign_y * dy_r
    lat_rev = torch.cos(dpsi_r) * lat_fwd - sign_y * torch.sin(dpsi_r) * dx_r
    viol_ac = (
        F.relu(G1_MIN_ANTI_CROSSOVER_Y - lat_fwd) ** 2
        + F.relu(G1_MIN_ANTI_CROSSOVER_Y - lat_rev) ** 2
    )
    dx_lim = torch.where(
        dx_r >= 0.0,
        torch.full_like(dx_r, G1_MAX_DX_FWD),
        torch.full_like(dx_r, G1_MAX_DX_BWD),
    )
    ell = (
        (dx_r / dx_lim) ** 2
        + ((dy_r.abs() - G1_NOMINAL_STANCE_WIDTH) / 0.16) ** 2
        + (dpsi_r / 0.52) ** 2
    )
    viol_ell = F.relu(ell - G1_ELLIPSOID_LIMIT) ** 2
    kin_viol_k = (viol_ac + viol_ell) * exec_f
    kin_cost_all = kin_viol_k.sum(dim=-1)
    if k_len > 2:
        far_kin_cost = kin_viol_k[:, far_start:].sum(dim=-1)
    else:
        far_kin_cost = zeros_b

    r_far_analytic = -(
        float(cfg.w_far_path) * far_path_cost
        + float(cfg.w_far_dcm) * far_dcm_cost
        + float(cfg.w_far_obs_dcbf) * obs_dcbf_cost
        + float(cfg.w_far_kin) * far_kin_cost
    )

    # ------------------------------------------------------------------
    # Term 6: Frozen pure real_sim LandabilityHead (u_1 + chained u_2)
    # ------------------------------------------------------------------
    land_p_feas_u1 = torch.ones((bsz,), device=dev, dtype=dtype)
    land_tilt_u1 = zeros_b
    land_p_fall_u1 = zeros_b
    land_p_feas_u2 = torch.ones((bsz,), device=dev, dtype=dtype)
    r_landability = zeros_b

    if bool(cfg.use_landability) and landability_head is not None and float(cfg.w_landability) > 0.0:
        with torch.no_grad():
            core_u1 = _anchor_landability_obs_core_for_u1(obs, mode, eff_fs_left, steps[:, 0, 3])
            q_legs = (
                sb.q_legs.detach().to(device=dev, dtype=dtype)
                if sb.q_legs is not None
                else sb.state[:, LEG_QPOS_SLICE].detach().to(device=dev, dtype=dtype)
            )
            dq_legs = (
                sb.dq_legs.detach().to(device=dev, dtype=dtype)
                if sb.dq_legs is not None
                else sb.state[:, LEG_QVEL_SLICE].detach().to(device=dev, dtype=dtype)
            )
            if sb.xi_hat is not None:
                xi_c = sb.xi_hat.detach().to(device=dev, dtype=dtype)
            elif obs.shape[-1] == SAMPLER_OBS_STATE_WITH_XI_DIM:
                xi_c = obs[:, SAMPLER_XI_CONTACT_SLICE]
            else:
                xi_c = normalize_contact_xi(sb.xi.detach().to(device=dev, dtype=dtype))

            base_u1 = pack_base_state(core_u1, q_legs, dq_legs, xi_c)
            if k_len >= 2:
                has_u2_1 = exec_f[:, 1]
                u2_1 = torch.stack(
                    [
                        steps[:, 1, 0],
                        steps[:, 1, 1],
                        torch.cos(steps[:, 1, 2]),
                        torch.sin(steps[:, 1, 2]),
                    ],
                    dim=-1,
                )
                stop2_1 = stop_4[:, 1]
            else:
                has_u2_1 = zeros_b
                u2_1 = None
                stop2_1 = torch.ones((bsz,), device=dev, dtype=dtype)

            q_u1 = build_step_query(
                steps[:, 0, 0],
                steps[:, 0, 1],
                steps[:, 0, 2],
                steps[:, 0, 3],
                stop_1=stop_4[:, 0],
                u2=u2_1,
                stop_2=stop2_1,
                has_u2=has_u2_1,
                device=dev,
                dtype=dtype,
            )
            x_u1 = torch.cat([base_u1, q_u1], dim=-1)
            land_dev = landability_head.obs_mean.device
            out_u1 = landability_head(x_u1.to(device=land_dev), apply_xi_aug=False)
            thr = getattr(landability_head, "thresholds", DEFAULT_STEP_OUTCOME_THRESHOLDS)
            score_u1 = _score_landability_output(out_u1, cfg, thr).to(device=dev, dtype=dtype)
            land_p_feas_u1 = out_u1.feasible_prob.to(device=dev, dtype=dtype)
            land_tilt_u1 = out_u1.margins_6[:, 2].to(device=dev, dtype=dtype)
            land_p_fall_u1 = out_u1.p_fall.to(device=dev, dtype=dtype)

            total_land = score_u1 * exec_f[:, 0]

            if k_len >= 2 and float(cfg.land_u2_discount) > 0.0:
                core_u2 = _extrapolate_landability_obs_core_for_u2(
                    core_u1, steps[:, 0, :], steps[:, 1, 3], dt_chain[:, 0]
                )
                base_u2 = pack_base_state(core_u2, q_legs, torch.zeros_like(dq_legs), xi_c)
                if k_len >= 3:
                    has_u3 = exec_f[:, 2]
                    u3 = torch.stack(
                        [
                            steps[:, 2, 0],
                            steps[:, 2, 1],
                            torch.cos(steps[:, 2, 2]),
                            torch.sin(steps[:, 2, 2]),
                        ],
                        dim=-1,
                    )
                    stop3 = stop_4[:, 2]
                else:
                    has_u3 = zeros_b
                    u3 = None
                    stop3 = torch.ones((bsz,), device=dev, dtype=dtype)
                q_u2 = build_step_query(
                    steps[:, 1, 0],
                    steps[:, 1, 1],
                    steps[:, 1, 2],
                    steps[:, 1, 3],
                    stop_1=stop_4[:, 1],
                    u2=u3,
                    stop_2=stop3,
                    has_u2=has_u3,
                    device=dev,
                    dtype=dtype,
                )
                x_u2 = torch.cat([base_u2, q_u2], dim=-1)
                out_u2 = landability_head(x_u2.to(device=land_dev), apply_xi_aug=False)
                score_u2 = _score_landability_output(out_u2, cfg, thr).to(device=dev, dtype=dtype)
                land_p_feas_u2 = out_u2.feasible_prob.to(device=dev, dtype=dtype)
                total_land = total_land + float(cfg.land_u2_discount) * score_u2 * exec_f[:, 1]

            r_landability = float(cfg.w_landability) * total_land

    # ------------------------------------------------------------------
    # Term 7: KL-to-BC trust region penalty (reported always; added if configured)
    # ------------------------------------------------------------------
    w_kl_eff = float(cfg.w_kl_bc if w_kl_bc_override is None else w_kl_bc_override)
    if kl_dict is not None and "kl_total" in kl_dict:
        kl_tot = kl_dict["kl_total"].detach().to(device=dev, dtype=dtype)
        r_kl_bc = -w_kl_eff * kl_tot
    else:
        r_kl_bc = zeros_b

    # ------------------------------------------------------------------
    # Term 8: Multimodal entropy bonus (reported always; added if configured)
    # ------------------------------------------------------------------
    if ent_dict is not None:
        e_pi = ent_dict.get("ent_pi", zeros_b).detach().to(device=dev, dtype=dtype)
        e_cont = ent_dict.get("ent_cont", zeros_b).detach().to(device=dev, dtype=dtype)
        e_stop = ent_dict.get("ent_stop", zeros_b).detach().to(device=dev, dtype=dtype)
        e_fs = ent_dict.get("ent_first_swing", zeros_b).detach().to(device=dev, dtype=dtype)
        r_entropy = (
            float(cfg.w_ent_pi) * e_pi
            + float(cfg.w_ent_cont) * e_cont
            + float(cfg.w_ent_stop) * e_stop
            + float(cfg.w_ent_first_swing) * e_fs
        )
    else:
        r_entropy = zeros_b

    r_env_base = r_progress + r_tracking + r_wm + r_v_h + r_far_analytic + r_landability
    r_total = r_env_base
    if bool(cfg.include_kl_in_reward):
        r_total = r_total + r_kl_bc
    if bool(cfg.include_entropy_in_reward):
        r_total = r_total + r_entropy
    r_total_with_reg = r_env_base + r_kl_bc + r_entropy

    mean_stride_m = torch.where(
        exec_count > 0.5,
        (stride_chain * exec_f).sum(dim=-1) / exec_count.clamp_min(1.0),
        zeros_b,
    )

    breakdown: dict[str, torch.Tensor] = {
        # 8 canonical composite step-level reward terms
        "r_progress": r_progress,
        "r_tracking": r_tracking,
        "r_wm": r_wm,
        "r_v_h": r_v_h,
        "r_far_analytic": r_far_analytic,
        "r_landability": r_landability,
        "r_kl_bc": r_kl_bc,
        "r_entropy": r_entropy,
        "r_total": r_total,
        "r_total_with_reg": r_total_with_reg,
        # Sub-metrics & diagnostics
        "progress_m": progress_raw,
        "delta_s_m": delta_s,
        "v_exec_mps": v_exec,
        "v_ref_mps": v_ref_mean,
        "v_ref_score": v_ref_score,
        "lat_err_m": mean_lat_m,
        "yaw_chord_err": mean_yaw_err,
        "terminal_stop_score": term_score,
        "far_path_cost": far_path_cost,
        "far_dcm_cost": far_dcm_cost,
        "far_obs_dcbf_cost": far_obs_cost,
        "near_obs_dcbf_cost": near_obs_cost,
        "obs_dcbf_cost": obs_dcbf_cost,
        "far_kin_cost": far_kin_cost,
        "kin_cost_all": kin_cost_all,
        "land_p_feasible_u1": land_p_feas_u1,
        "land_peak_tilt_u1": land_tilt_u1,
        "land_p_fall_u1": land_p_fall_u1,
        "land_p_feasible_u2": land_p_feas_u2,
        "exec_step_count": exec_count,
        "mean_stride_m": mean_stride_m,
    }
    return r_total, breakdown


# ---------------------------------------------------------------------------
# 6. Training-Only Asymmetric Privileged Critic (196-D Privileged Tuple)
# ---------------------------------------------------------------------------


class AsymmetricSamplerCritic(nn.Module):
    """Training-only asymmetric value critic ``V(obs, path, tubes, s, xi, e_step_priv) -> scalar``.

    Encodes onboard inputs ``(obs_state, path_waypoints, obs_tubes)`` with strict ``torch.where``
    sanitization on invalid ``obs_tubes`` slots (immune to ``nan / ±inf / ±1e6``), then
    concatenates the full privileged tuple **`s(71) + xi(41) + e_step_priv(84)` (196-D)**.
    Never instantiated or exported at deployment; Actor ``FootstepSamplerNet`` never touches
    privileged tensors.
    """

    obs_mean: torch.Tensor
    obs_std: torch.Tensor

    def __init__(
        self,
        *,
        obs_dim: int = SAMPLER_OBS_STATE_WITH_XI_DIM,
        num_waypoints: int = SAMPLER_DEFAULT_NUM_WAYPOINTS,
        num_obs_slots: int = SAMPLER_DEFAULT_NUM_OBS_SLOTS,
        obs_hidden_dim: int = 64,
        path_conv_channels: int = 24,
        path_conv_kernel: int = 3,
        path_hidden_dim: int = 64,
        tube_hidden_dim: int = 32,
        priv_state_dim: int = PRIV_STATE_DIM,
        priv_xi_dim: int = PRIV_XI_DIM,
        priv_err_dim: int = PRIV_ERR_DIM,
        hidden_dims: Sequence[int] = (512, 256),
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        if obs_dim not in (SAMPLER_OBS_STATE_DIM, SAMPLER_OBS_STATE_WITH_XI_DIM):
            raise ValueError(
                f"obs_dim must be {SAMPLER_OBS_STATE_DIM} or {SAMPLER_OBS_STATE_WITH_XI_DIM}, "
                f"got {obs_dim}."
            )
        if (int(path_conv_kernel) % 2) != 1 or int(path_conv_kernel) < 1:
            raise ValueError(f"path_conv_kernel must be odd >= 1, got {path_conv_kernel}.")
        h_dims = tuple(int(h) for h in hidden_dims)
        if not h_dims or any(h < 1 for h in h_dims):
            raise ValueError(f"hidden_dims must be non-empty positive ints, got {h_dims}.")

        self.obs_dim = int(obs_dim)
        self.num_waypoints = int(num_waypoints)
        self.num_obs_slots = int(num_obs_slots)
        self.obs_hidden_dim = int(obs_hidden_dim)
        self.path_conv_channels = int(path_conv_channels)
        self.path_conv_kernel = int(path_conv_kernel)
        self.path_hidden_dim = int(path_hidden_dim)
        self.tube_hidden_dim = int(tube_hidden_dim)
        self.priv_state_dim = int(priv_state_dim)
        self.priv_xi_dim = int(priv_xi_dim)
        self.priv_err_dim = int(priv_err_dim)
        self.priv_dim = self.priv_state_dim + self.priv_xi_dim + self.priv_err_dim
        self.hidden_dims = h_dims
        self.use_layernorm = bool(use_layernorm)

        assert self.priv_dim == self.priv_state_dim + self.priv_xi_dim + self.priv_err_dim

        # Onboard encoders (mirrors FootstepSamplerNet layout; independent trainable weights).
        self.obs_fc = nn.Linear(self.obs_dim, self.obs_hidden_dim)
        self.obs_act = nn.SiLU()

        self.path_conv = nn.Conv1d(
            in_channels=SAMPLER_WAYPOINT_DIM,
            out_channels=self.path_conv_channels,
            kernel_size=self.path_conv_kernel,
            padding=self.path_conv_kernel // 2,
        )
        self.path_conv_act = nn.SiLU()
        self.path_fc = nn.Linear(self.path_conv_channels * self.num_waypoints, self.path_hidden_dim)
        self.path_fc_act = nn.SiLU()

        self.tube_fc1 = nn.Linear(SAMPLER_OBS_TUBE_FEAT_DIM, self.tube_hidden_dim)
        self.tube_act1 = nn.SiLU()
        self.tube_fc2 = nn.Linear(self.tube_hidden_dim, self.tube_hidden_dim)
        self.tube_act2 = nn.SiLU()

        self.onboard_emb_dim = self.obs_hidden_dim + self.path_hidden_dim + 2 * self.tube_hidden_dim
        self.total_in_dim = self.onboard_emb_dim + self.priv_dim

        self.priv_norm: nn.Module = nn.LayerNorm(self.priv_dim) if self.use_layernorm else nn.Identity()

        mods: list[nn.Module] = []
        in_d = self.total_in_dim
        for h in self.hidden_dims:
            mods.append(nn.Linear(in_d, h))
            if self.use_layernorm:
                mods.append(nn.LayerNorm(h))
            mods.append(nn.SiLU())
            in_d = h
        mods.append(nn.Linear(in_d, 1))
        self.mlp = nn.Sequential(*mods)

        self.register_buffer("obs_mean", torch.zeros(self.obs_dim, dtype=torch.float32))
        self.register_buffer("obs_std", torch.ones(self.obs_dim, dtype=torch.float32))

    @classmethod
    def from_sampler_cfg(
        cls,
        sampler_cfg: FootstepSamplerNetCfg,
        rl_cfg: FootstepSamplerRLCfg,
    ) -> AsymmetricSamplerCritic:
        """Instantiate critic matching ``sampler_cfg`` onboard shapes and ``rl_cfg`` critic dims."""
        return cls(
            obs_dim=sampler_cfg.obs_dim,
            num_waypoints=sampler_cfg.num_waypoints,
            num_obs_slots=sampler_cfg.num_obs_slots,
            obs_hidden_dim=rl_cfg.critic_obs_hidden_dim,
            path_conv_channels=rl_cfg.critic_path_conv_channels,
            path_conv_kernel=rl_cfg.critic_path_conv_kernel,
            path_hidden_dim=rl_cfg.critic_path_hidden_dim,
            tube_hidden_dim=rl_cfg.critic_tube_hidden_dim,
            priv_state_dim=rl_cfg.priv_state_dim,
            priv_xi_dim=rl_cfg.priv_xi_dim,
            priv_err_dim=rl_cfg.priv_err_dim,
            hidden_dims=rl_cfg.critic_hidden,
            use_layernorm=rl_cfg.critic_use_layernorm,
        )

    def get_config(self) -> dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "num_waypoints": self.num_waypoints,
            "num_obs_slots": self.num_obs_slots,
            "obs_hidden_dim": self.obs_hidden_dim,
            "path_conv_channels": self.path_conv_channels,
            "path_conv_kernel": self.path_conv_kernel,
            "path_hidden_dim": self.path_hidden_dim,
            "tube_hidden_dim": self.tube_hidden_dim,
            "priv_state_dim": self.priv_state_dim,
            "priv_xi_dim": self.priv_xi_dim,
            "priv_err_dim": self.priv_err_dim,
            "hidden_dims": list(self.hidden_dims),
            "use_layernorm": self.use_layernorm,
        }

    @torch.no_grad()
    def copy_obs_normalizer_from(self, actor: FootstepSamplerNet) -> None:
        if actor.obs_mean.shape != self.obs_mean.shape:
            raise ValueError(
                f"Cannot copy obs normalizer: actor {tuple(actor.obs_mean.shape)} "
                f"vs critic {tuple(self.obs_mean.shape)}."
            )
        self.obs_mean.copy_(actor.obs_mean.to(device=self.obs_mean.device, dtype=self.obs_mean.dtype))
        self.obs_std.copy_(
            actor.obs_std.to(device=self.obs_std.device, dtype=self.obs_std.dtype).clamp_min(1.0e-6)
        )

    def forward(
        self,
        obs_state: torch.Tensor,
        path_waypoints: torch.Tensor,
        obs_tubes: torch.Tensor,
        priv_state: torch.Tensor,
        priv_xi: torch.Tensor,
        priv_err: torch.Tensor,
    ) -> torch.Tensor:
        """Compute scalar value estimate ``(...,)``."""
        dtype = self.obs_mean.dtype
        obs = obs_state.to(dtype=dtype)
        path = path_waypoints.to(dtype=dtype)
        tubes = obs_tubes.to(dtype=dtype)
        s = priv_state.to(dtype=dtype)
        xi = priv_xi.to(dtype=dtype)
        err = priv_err.to(dtype=dtype)

        if obs.ndim < 1 or obs.shape[-1] != self.obs_dim:
            raise ValueError(f"Expected obs_state trailing dim {self.obs_dim}, got {tuple(obs.shape)}.")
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
        if tuple(s.shape) != (*lead, self.priv_state_dim):
            raise ValueError(
                f"Expected priv_state shape {(*lead, self.priv_state_dim)}, got {tuple(s.shape)}."
            )
        if tuple(xi.shape) != (*lead, self.priv_xi_dim):
            raise ValueError(
                f"Expected priv_xi shape {(*lead, self.priv_xi_dim)}, got {tuple(xi.shape)}."
            )
        if tuple(err.shape) != (*lead, self.priv_err_dim):
            raise ValueError(
                f"Expected priv_err shape {(*lead, self.priv_err_dim)}, got {tuple(err.shape)}."
            )

        bsz = int(math.prod(lead)) if lead else 1
        if bsz == 0:
            return obs.new_empty(lead)

        obs_b = obs.reshape(bsz, self.obs_dim)
        path_b = path.reshape(bsz, self.num_waypoints, SAMPLER_WAYPOINT_DIM)
        tubes_b = tubes.reshape(bsz, self.num_obs_slots, SAMPLER_OBS_TUBE_DIM)
        priv_b = torch.cat(
            [
                s.reshape(bsz, self.priv_state_dim),
                xi.reshape(bsz, self.priv_xi_dim),
                err.reshape(bsz, self.priv_err_dim),
            ],
            dim=-1,
        )

        # 1. Onboard obs encoder.
        obs_norm = (obs_b - self.obs_mean) / self.obs_std.clamp_min(1.0e-6)
        obs_emb = self.obs_act(self.obs_fc(obs_norm))

        # 2. Waypoint 1D-Conv encoder.
        pc = self.path_conv_act(self.path_conv(path_b.transpose(1, 2)))
        path_emb = self.path_fc_act(
            self.path_fc(pc.reshape(bsz, self.path_conv_channels * self.num_waypoints))
        )

        # 3. Masked obstacle Set encoder (strict torch.where sanitization for nan/±inf/±1e6).
        raw_v = tubes_b[:, :, SAMPLER_OBS_TUBE_VALID_IDX : SAMPLER_OBS_TUBE_VALID_IDX + 1]
        valid = torch.isfinite(raw_v) & (raw_v > 0.5)
        raw_f = tubes_b[:, :, :SAMPLER_OBS_TUBE_FEAT_DIM]
        safe_f = torch.where(valid, raw_f, torch.zeros_like(raw_f))
        h = self.tube_act1(self.tube_fc1(safe_f))
        h = self.tube_act2(self.tube_fc2(h))
        h_masked = torch.where(valid, h, torch.zeros_like(h))
        cnt = valid.to(dtype=dtype).sum(dim=1)
        h_mean = h_masked.sum(dim=1) / cnt.clamp_min(1.0)
        h_for_max = torch.where(valid, h_masked, torch.full_like(h_masked, _TUBE_MAX_SENTINEL))
        h_max = torch.where(cnt > 0.5, h_for_max.amax(dim=1), torch.zeros_like(h_mean))
        tube_emb = torch.cat([h_mean, h_max], dim=-1)

        # 4. Concatenate onboard embedding + normalized 196-D privileged tuple.
        priv_emb = self.priv_norm(priv_b)
        fused = torch.cat([obs_emb, path_emb, tube_emb, priv_emb], dim=-1)
        val = self.mlp(fused).squeeze(-1)
        return val.reshape(lead)


# ---------------------------------------------------------------------------
# 7. Replan Trigger, GAE, Batch Containers & Anti-Collapse Diagnostics
# ---------------------------------------------------------------------------


def should_replan(
    phi: torch.Tensor,
    tick_since_replan: torch.Tensor,
    *,
    cfg: FootstepSamplerRLCfg | None = None,
    replan_period_s: float | None = None,
    dt: float | None = None,
    td_eps: float = 1.0e-6,
) -> torch.Tensor:
    """Return boolean mask encoding ``phi == 0`` (touchdown) OR ``tick_since_replan >= period``."""
    period_s = 0.08 if (cfg is None and replan_period_s is None) else float(
        replan_period_s if replan_period_s is not None else cfg.replan_period_s  # type: ignore[union-attr]
    )
    dt_val = 0.02 if (cfg is None and dt is None) else float(
        dt if dt is not None else cfg.dt  # type: ignore[union-attr]
    )
    period_ticks = max(1, round(period_s / dt_val))
    return (phi <= float(td_eps)) | (tick_since_replan >= period_ticks)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor | None = None,
    next_value: torch.Tensor | None = None,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(advantages, returns)`` for either 1-D ``(B,)`` single-step or 2-D ``(T, B)`` rollouts."""
    if rewards.shape != values.shape:
        raise ValueError(
            f"rewards shape {tuple(rewards.shape)} != values shape {tuple(values.shape)}."
        )
    if rewards.ndim == 1:
        if next_value is None:
            returns = rewards
        else:
            not_done = (
                torch.ones_like(rewards)
                if dones is None
                else (1.0 - dones.to(device=rewards.device, dtype=rewards.dtype).clamp(0.0, 1.0))
            )
            returns = rewards + float(gamma) * not_done * next_value.to(
                device=rewards.device, dtype=rewards.dtype
            )
        advantages = returns - values
        return advantages, returns

    if rewards.ndim != 2:
        raise ValueError(f"Expected 1-D (B,) or 2-D (T, B) rewards, got shape {tuple(rewards.shape)}.")

    t_len, bsz = rewards.shape
    dev = rewards.device
    dtype = rewards.dtype
    if dones is None:
        not_done_seq = torch.ones((t_len, bsz), device=dev, dtype=dtype)
    else:
        not_done_seq = 1.0 - dones.to(device=dev, dtype=dtype).clamp(0.0, 1.0)
    nv = (
        torch.zeros((bsz,), device=dev, dtype=dtype)
        if next_value is None
        else next_value.to(device=dev, dtype=dtype)
    )

    adv = torch.zeros_like(rewards)
    last_gae = torch.zeros((bsz,), device=dev, dtype=dtype)
    g = float(gamma)
    lam = float(gae_lambda)
    for t in range(t_len - 1, -1, -1):
        v_next = nv if t == t_len - 1 else values[t + 1]
        nd = not_done_seq[t]
        delta = rewards[t] + g * nd * v_next - values[t]
        last_gae = delta + g * lam * nd * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


@torch.no_grad()
def _compute_multimodal_diagnostics(
    actor_raw: torch.Tensor,
    obs_state: torch.Tensor,
    path_waypoints: torch.Tensor,
    obs_tubes: torch.Tensor,
    cfg: FootstepSamplerRLCfg,
    *,
    num_modes: int = SAMPLER_NUM_MODES,
    horizon_steps: int = SAMPLER_HORIZON_STEPS,
) -> dict[str, float]:
    """Compute effective mode perplexity and bilateral obstacle bifurcation rate."""
    params = decode_sampler_dist_params(
        actor_raw, cfg, num_modes=int(num_modes), horizon_steps=int(horizon_steps)
    )
    pi_probs = torch.softmax(params.pi_logits, dim=-1)  # (B, M)
    log_pi = F.log_softmax(params.pi_logits, dim=-1)
    pi_ent_mean = float((-(pi_probs * log_pi).sum(dim=-1)).mean().item())
    p_bar = pi_probs.mean(dim=0)
    eff_modes_batch = float(
        math.exp(float((-(p_bar * p_bar.clamp_min(1.0e-12).log()).sum()).item()))
    )
    eff_modes_sample = float(math.exp(max(0.0, pi_ent_mean)))

    # Lightweight bilateral bifurcation rate across rows with >= 1 valid obstacle.
    bsz, n_modes, k_len, _ = params.mu.shape
    raw_v = obs_tubes[:, :, SAMPLER_OBS_TUBE_VALID_IDX]
    has_obs = (torch.isfinite(raw_v) & (raw_v > 0.5)).any(dim=-1)
    bif_rate = 0.0
    if n_modes >= 2 and k_len >= 1 and bool(has_obs.any().item()):
        mode = infer_mode_from_emode_torch(obs_state[:, SAMPLER_EMODE_SLICE])
        fs_left = torch.where(
            mode == MODE_LEFT_SWING,
            torch.ones((bsz,), device=actor_raw.device, dtype=torch.bool),
            torch.where(
                mode == MODE_RIGHT_SWING,
                torch.zeros((bsz,), device=actor_raw.device, dtype=torch.bool),
                params.first_swing_logit >= 0.0,
            ),
        )
        sy = compute_swing_sign_schedule_torch(mode, fs_left, horizon_steps=k_len, dtype=actor_raw.dtype)
        mu_phys = pretanh_to_physical_torch(params.mu, sign_y=sy.unsqueeze(1))  # (B, M, K, 4)
        p_st_xy, psi_st, _ = _effective_stance_anchor_torch(obs_state, mode, fs_left)
        px = p_st_xy[:, 0:1].expand(bsz, n_modes)
        py = p_st_xy[:, 1:2].expand(bsz, n_modes)
        psi = psi_st.unsqueeze(1).expand(bsz, n_modes)
        mid_ys = []
        mid_xs = []
        for k in range(k_len):
            c_p, s_p = torch.cos(psi), torch.sin(psi)
            nx = px + c_p * mu_phys[:, :, k, 0] - s_p * mu_phys[:, :, k, 1]
            ny = py + s_p * mu_phys[:, :, k, 0] + c_p * mu_phys[:, :, k, 1]
            mid_xs.append(0.5 * (px + nx))
            mid_ys.append(0.5 * (py + ny))
            px, py, psi = nx, ny, psi + mu_phys[:, :, k, 2]
        # Compare final midpoint signed lateral offset vs path tangent.
        end_xy = torch.stack([mid_xs[-1], mid_ys[-1]], dim=-1)  # (B, M, 2)
        seg = path_waypoints[:, -1, 0:2] - path_waypoints[:, 0, 0:2]
        seg_n = seg.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
        tan = seg / seg_n
        nrm = torch.stack([-tan[:, 1], tan[:, 0]], dim=-1)  # (B, 2)
        rel = end_xy - path_waypoints[:, 0:1, 0:2]
        lat_signed = (rel * nrm.unsqueeze(1)).sum(dim=-1)  # (B, M)
        lat_min = lat_signed.amin(dim=-1)
        lat_max = lat_signed.amax(dim=-1)
        is_bif = (
            has_obs
            & (lat_max > _BIFURCATION_SIDE_EPS_M)
            & (lat_min < -_BIFURCATION_SIDE_EPS_M)
            & ((lat_max - lat_min) >= _BIFURCATION_MIN_SPREAD_M)
        )
        bif_rate = float(is_bif.to(dtype=torch.float32).sum().item()) / float(
            has_obs.to(dtype=torch.float32).sum().clamp_min(1.0).item()
        )

    return {
        "eff_modes_pi": eff_modes_batch,
        "eff_modes_sample": eff_modes_sample,
        "pi_entropy_mean": pi_ent_mean,
        "bilateral_bifurcation_rate": bif_rate,
    }


@dataclass
class RolloutStepBatch:
    """Single-step ``(B,)`` or trajectory ``(T, B)`` collected RL batch ready for ``update()``."""

    obs_state: torch.Tensor  # (B, D_obs) or (T, B, D_obs)
    path_waypoints: torch.Tensor  # (..., N, 6)
    obs_tubes: torch.Tensor  # (..., M, 7)
    state: torch.Tensor  # (..., 71)
    xi: torch.Tensor  # (..., 41)
    e_step_priv: torch.Tensor  # (..., 84)
    action: HybridActionSample
    old_log_prob: torch.Tensor  # (...,)
    ref_raw: torch.Tensor  # (..., 112) detached Sampler_0 logits/params
    reward: torch.Tensor  # (...,)
    value: torch.Tensor  # (...,)
    done: torch.Tensor | None = None  # (...,) optional float/bool done flags
    next_value: torch.Tensor | None = None  # (B,) optional bootstrap value for GAE
    active_stop_1: torch.Tensor | None = None  # (...,) optional locked active stop_1
    replan_mask: torch.Tensor | None = None  # (...,) optional bool mask for actor update
    reward_breakdown: dict[str, torch.Tensor] | None = None
    rollout_out: dict[str, Any] | None = None
    diagnostics: dict[str, float] | None = None


def stack_rollout_steps(
    steps: Sequence[RolloutStepBatch],
    *,
    next_value: torch.Tensor | None = None,
) -> RolloutStepBatch:
    """Stack ``T`` single-step ``(B,)`` :class:`RolloutStepBatch` objects into a ``(T, B)`` batch."""
    if not steps:
        raise ValueError("steps must contain at least one RolloutStepBatch.")
    s0 = steps[0]

    def _stack_opt(getter: Callable[[RolloutStepBatch], torch.Tensor | None]) -> torch.Tensor | None:
        vals = [getter(st) for st in steps]
        if all(v is None for v in vals):
            return None
        ref = next(v for v in vals if v is not None)
        return torch.stack(
            [torch.zeros_like(ref) if v is None else v for v in vals], dim=0
        )

    act_stacked = HybridActionSample(
        mode_idx=torch.stack([st.action.mode_idx for st in steps], dim=0),
        z=torch.stack([st.action.z for st in steps], dim=0),
        stop_mono=torch.stack([st.action.stop_mono for st in steps], dim=0),
        first_swing_is_left=torch.stack([st.action.first_swing_is_left for st in steps], dim=0),
        steps_4=torch.stack([st.action.steps_4 for st in steps], dim=0),
        raw_steps_4=torch.stack([st.action.raw_steps_4 for st in steps], dim=0),
        sign_y=torch.stack([st.action.sign_y for st in steps], dim=0),
        u1_locked=torch.stack([st.action.u1_locked for st in steps], dim=0),
        mode=torch.stack([st.action.mode for st in steps], dim=0),
        phi=torch.stack([st.action.phi for st in steps], dim=0),
        log_prob=torch.stack([st.action.log_prob for st in steps], dim=0),
        log_prob_pi=torch.stack([st.action.log_prob_pi for st in steps], dim=0),
        log_prob_cont=torch.stack([st.action.log_prob_cont for st in steps], dim=0),
        log_prob_stop=torch.stack([st.action.log_prob_stop for st in steps], dim=0),
        log_prob_first_swing=torch.stack([st.action.log_prob_first_swing for st in steps], dim=0),
        ent_pi=torch.stack([st.action.ent_pi for st in steps], dim=0),
        ent_cont=torch.stack([st.action.ent_cont for st in steps], dim=0),
        ent_stop=torch.stack([st.action.ent_stop for st in steps], dim=0),
        ent_first_swing=torch.stack([st.action.ent_first_swing for st in steps], dim=0),
        cont_mask=torch.stack([st.action.cont_mask for st in steps], dim=0),
        stop_mask=torch.stack([st.action.stop_mask for st in steps], dim=0),
        first_swing_mask=torch.stack([st.action.first_swing_mask for st in steps], dim=0),
    )

    rb: dict[str, torch.Tensor] | None = None
    if all(st.reward_breakdown is not None for st in steps):
        assert s0.reward_breakdown is not None
        rb = {
            k: torch.stack([st.reward_breakdown[k] for st in steps if st.reward_breakdown is not None], dim=0)
            for k in s0.reward_breakdown
        }

    return RolloutStepBatch(
        obs_state=torch.stack([st.obs_state for st in steps], dim=0),
        path_waypoints=torch.stack([st.path_waypoints for st in steps], dim=0),
        obs_tubes=torch.stack([st.obs_tubes for st in steps], dim=0),
        state=torch.stack([st.state for st in steps], dim=0),
        xi=torch.stack([st.xi for st in steps], dim=0),
        e_step_priv=torch.stack([st.e_step_priv for st in steps], dim=0),
        action=act_stacked,
        old_log_prob=torch.stack([st.old_log_prob for st in steps], dim=0),
        ref_raw=torch.stack([st.ref_raw for st in steps], dim=0),
        reward=torch.stack([st.reward for st in steps], dim=0),
        value=torch.stack([st.value for st in steps], dim=0),
        done=_stack_opt(lambda st: st.done),
        next_value=next_value,
        active_stop_1=_stack_opt(lambda st: st.active_stop_1),
        replan_mask=_stack_opt(lambda st: st.replan_mask),
        reward_breakdown=rb,
        rollout_out=None,
        diagnostics=s0.diagnostics,
    )


def _make_adamw_two_group(
    model: nn.Module, *, lr: float, weight_decay: float
) -> torch.optim.AdamW:
    wd = float(weight_decay)
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": wd})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=float(lr))


# ---------------------------------------------------------------------------
# 8. SamplerRLTrainer (PPO & Baseline REINFORCE)
# ---------------------------------------------------------------------------


class SamplerRLTrainer:
    """Derivative-free Stage 2 RL trainer for multimodal ``FootstepSamplerNet`` (M3).

    Freezes ``ref_actor`` (Stage 1 ``Sampler_0``), optional ``landability_head`` (pure ``real_sim``
    with optional ``policy_ckpt_sha`` audit), and rollout backend modules (``wm``, ``policy``,
    ``heads``, ``target_critic``). Trains only ``actor`` (onboard inputs) and ``critic``
    (training-only asymmetric privileged critic with ``s(71) + xi(41) + e_step_priv(84)``).
    """

    def __init__(
        self,
        actor: FootstepSamplerNet,
        rollout_backend: RolloutBackend,
        cfg: FootstepSamplerRLCfg | None = None,
        *,
        critic: AsymmetricSamplerCritic | None = None,
        ref_actor: FootstepSamplerNet | None = None,
        landability_head: LandabilityHead | None = None,
        sim_backend: RolloutBackend | None = None,
        policy_ckpt_sha: str = "",
        landability_ckpt_sha: str = "",
        bc_ckpt_sha: str = "",
        device: str | torch.device | None = None,
    ) -> None:
        self.cfg: FootstepSamplerRLCfg = FootstepSamplerRLCfg() if cfg is None else copy.deepcopy(cfg)
        self.device: torch.device = (
            next(actor.parameters()).device if device is None else torch.device(device)
        )
        self.policy_ckpt_sha: str = str(policy_ckpt_sha)
        self.landability_ckpt_sha: str = str(landability_ckpt_sha)
        self.bc_ckpt_sha: str = str(bc_ckpt_sha)

        # Trainable onboard actor.
        self.actor: FootstepSamplerNet = actor.to(self.device)
        self.actor.requires_grad_(True)

        # Frozen reference BC actor (Sampler_0) for KL-to-BC trust region.
        if ref_actor is None:
            ref_copy = copy.deepcopy(self.actor)
        else:
            ref_copy = ref_actor
        self.ref_actor: FootstepSamplerNet = ref_copy.to(self.device)
        freeze_module(self.ref_actor)

        # Training-only asymmetric privileged critic.
        if critic is None:
            self.critic: AsymmetricSamplerCritic = AsymmetricSamplerCritic.from_sampler_cfg(
                self.actor.cfg, self.cfg
            ).to(self.device)
            self.critic.copy_obs_normalizer_from(self.actor)
        else:
            self.critic = critic.to(self.device)
        self.critic.requires_grad_(True)

        # Optional frozen pure real_sim LandabilityHead.
        self.landability_head: LandabilityHead | None = None
        if landability_head is not None:
            validate_landability_checkpoint(
                landability_head,
                expected_policy_ckpt_sha=self.policy_ckpt_sha if self.policy_ckpt_sha else None,
                require_sha_match=bool(self.cfg.require_sha_match),
            )
            self.landability_head = landability_head.to(self.device)
            freeze_module(self.landability_head)

        # Rollout backends (verify frozen contracts).
        self.rollout_backend: RolloutBackend = rollout_backend
        self.rollout_backend.assert_frozen()
        self.sim_backend: RolloutBackend | None = sim_backend
        if self.sim_backend is not None:
            self.sim_backend.assert_frozen()

        # Snapshots for strict bit-exact zero-drift auditing of frozen weights & buffers.
        self._ref_actor_snapshot: dict[str, str] = snapshot_module_checksums(self.ref_actor)
        self._landability_snapshot: dict[str, str] | None = (
            snapshot_module_checksums(self.landability_head)
            if self.landability_head is not None
            else None
        )

        # Two-group AdamW optimizers (decay only ndim >= 2 weights).
        self.actor_opt: torch.optim.AdamW = _make_adamw_two_group(
            self.actor, lr=self.cfg.lr_actor, weight_decay=self.cfg.weight_decay
        )
        self.critic_opt: torch.optim.AdamW = _make_adamw_two_group(
            self.critic, lr=self.cfg.lr_critic, weight_decay=self.cfg.weight_decay
        )

        self.w_kl_bc: float = float(self.cfg.w_kl_bc)
        self.step: int = 0

    def assert_frozen_contracts(self) -> None:
        """Verify ``ref_actor``, ``landability_head``, and rollout backends remain frozen."""
        assert_module_frozen(self.ref_actor, name="SamplerRLTrainer.ref_actor")
        if self.landability_head is not None:
            assert_module_frozen(self.landability_head, name="SamplerRLTrainer.landability_head")
        self.rollout_backend.assert_frozen()
        if self.sim_backend is not None:
            self.sim_backend.assert_frozen()

    def verify_frozen_unchanged(self, *, raise_on_diff: bool = True) -> dict[str, list[str]]:
        """Check bit-exact SHA-256 parity of all parameters AND buffers on frozen modules."""
        res: dict[str, list[str]] = {
            "ref_actor": verify_module_unchanged(
                self.ref_actor,
                self._ref_actor_snapshot,
                name="SamplerRLTrainer.ref_actor",
                raise_on_diff=raise_on_diff,
            )
        }
        if self.landability_head is not None and self._landability_snapshot is not None:
            res["landability_head"] = verify_module_unchanged(
                self.landability_head,
                self._landability_snapshot,
                name="SamplerRLTrainer.landability_head",
                raise_on_diff=raise_on_diff,
            )
        return res

    @torch.no_grad()
    def collect_step(
        self,
        start_batch: RolloutStartBatch | Mapping[str, Any],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
        horizon: int | None = None,
    ) -> RolloutStepBatch:
        """Sample hybrid action, run ``@torch.no_grad()`` rollout, and compute 8-term reward."""
        self.assert_frozen_contracts()
        sb = _coerce_start_batch(start_batch).to(self.device)
        h = int(self.cfg.horizon if horizon is None else horizon)

        obs = sb.obs_state
        path = sb.path_waypoints
        tubes = sb.obs_tubes

        was_actor_train = self.actor.training
        was_critic_train = self.critic.training
        self.actor.eval()
        self.critic.eval()
        try:
            actor_raw = self.actor.forward_raw(obs, path, tubes, apply_xi_aug=False)
            ref_raw = self.ref_actor.forward_raw(obs, path, tubes, apply_xi_aug=False)

            eff_t1, eff_s1 = _resolve_active_u1_meta(sb)
            action = sample_hybrid_action(
                actor_raw,
                obs,
                deterministic=deterministic,
                cfg=self.cfg,
                active_u1_t_dur=eff_t1,
                active_stop_1=eff_s1,
                phi_lock_threshold=self.cfg.phi_lock_threshold,
                generator=generator,
                num_modes=self.actor.num_modes,
                horizon_steps=self.actor.horizon_steps,
            )
            plan_4step = action.to_plan_4step(relative=True)

            rollout_out = self.rollout_backend.evaluate(sb, plan_4step, horizon=h)
            kl_dict = compute_kl_to_bc(
                actor_raw,
                ref_raw,
                obs,
                cfg=self.cfg,
                phi=action.phi,
                active_stop_1=eff_s1,
                phi_lock_threshold=self.cfg.phi_lock_threshold,
                stop_mask_mode=self.cfg.kl_stop_mask_mode,
                num_modes=self.actor.num_modes,
                horizon_steps=self.actor.horizon_steps,
            )
            ent_dict = {
                "ent_pi": action.ent_pi,
                "ent_cont": action.ent_cont,
                "ent_stop": action.ent_stop,
                "ent_first_swing": action.ent_first_swing,
            }
            reward, breakdown = compute_composite_step_reward(
                sb,
                plan_4step,
                rollout_out,
                self.cfg,
                landability_head=self.landability_head,
                kl_dict=kl_dict,
                ent_dict=ent_dict,
                w_kl_bc_override=self.w_kl_bc,
                raw_steps_4=action.raw_steps_4,
                horizon=h,
            )
            value = self.critic(obs, path, tubes, sb.state, sb.xi, sb.e_step_priv)

            # Anti-collapse & safety diagnostics.
            mm_diag = _compute_multimodal_diagnostics(
                actor_raw,
                obs,
                path,
                tubes,
                self.cfg,
                num_modes=self.actor.num_modes,
                horizon_steps=self.actor.horizon_steps,
            )
            tilt_thr_rad = math.radians(float(self.cfg.max_tilt_warn_deg))
            peak_tilt = rollout_out["peak_tilt_rad"].to(dtype=torch.float32)
            fall_prob = rollout_out["fall_prob"].to(dtype=torch.float32)
            surv_mean = rollout_out["survival_mean"].to(dtype=torch.float32)
            mean_stride = float(breakdown["mean_stride_m"].mean().item())
            tilt_gt_rate = float((peak_tilt > tilt_thr_rad).to(dtype=torch.float32).mean().item())
            fall_rate = float((fall_prob > 0.5).to(dtype=torch.float32).mean().item())

            diagnostics: dict[str, float] = {
                **mm_diag,
                "mean_stride_m": mean_stride,
                "tilt_gt_20deg_rate": tilt_gt_rate,
                "peak_tilt_mean_deg": float(math.degrees(float(peak_tilt.mean().item()))),
                "fall_rate": fall_rate,
                "fall_prob_mean": float(fall_prob.mean().item()),
                "survival_mean": float(surv_mean.mean().item()),
                "u1_locked_frac": float(action.u1_locked.to(dtype=torch.float32).mean().item()),
                "stride_collapse_warn": 1.0 if mean_stride < float(self.cfg.min_mean_stride_m) else 0.0,
                "mode_collapse_warn": (
                    1.0 if mm_diag["eff_modes_pi"] < float(self.cfg.min_eff_modes_warn) else 0.0
                ),
                "tilt_warn": 1.0 if tilt_gt_rate > 0.05 else 0.0,
            }
        finally:
            self.actor.train(was_actor_train)
            self.critic.train(was_critic_train)

        return RolloutStepBatch(
            obs_state=obs.detach(),
            path_waypoints=path.detach(),
            obs_tubes=tubes.detach(),
            state=sb.state.detach(),
            xi=sb.xi.detach(),
            e_step_priv=sb.e_step_priv.detach(),
            action=action,
            old_log_prob=action.log_prob.detach(),
            ref_raw=ref_raw.detach(),
            reward=reward.detach(),
            value=value.detach(),
            done=None,
            next_value=None,
            active_stop_1=None if eff_s1 is None else eff_s1.detach(),
            replan_mask=None if sb.replan_mask is None else sb.replan_mask.detach(),
            reward_breakdown=breakdown,
            rollout_out=rollout_out,
            diagnostics=diagnostics,
        )

    def _adapt_kl_weight(self, mean_kl_bc: float) -> None:
        if not bool(self.cfg.kl_bc_adaptive) or self.w_kl_bc <= 0.0:
            return
        if not math.isfinite(mean_kl_bc):
            return
        target = float(self.cfg.kl_bc_target)
        fac = float(self.cfg.kl_bc_adapt_factor)
        if mean_kl_bc > 1.5 * target:
            self.w_kl_bc = float(min(float(self.cfg.kl_bc_max), self.w_kl_bc * fac))
        elif mean_kl_bc < target / 1.5:
            self.w_kl_bc = float(max(float(self.cfg.kl_bc_min), self.w_kl_bc / fac))

    def _critic_loss(
        self,
        v_pred: torch.Tensor,
        returns: torch.Tensor,
        old_values: torch.Tensor,
    ) -> torch.Tensor:
        beta = float(self.cfg.smooth_l1_beta)
        unclipped = F.smooth_l1_loss(v_pred, returns, beta=beta, reduction="none")
        if self.cfg.value_clip is not None:
            vc = float(self.cfg.value_clip)
            v_clipped = old_values + (v_pred - old_values).clamp(-vc, vc)
            clipped = F.smooth_l1_loss(v_clipped, returns, beta=beta, reduction="none")
            return torch.maximum(unclipped, clipped).mean()
        return unclipped.mean()

    def update(
        self,
        batch: RolloutStepBatch,
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, float]:
        """Run one PPO or baseline-REINFORCE update on a ``(B,)`` or ``(T, B)`` batch."""
        self.assert_frozen_contracts()
        dev = self.device

        rewards = batch.reward.to(device=dev, dtype=torch.float32).detach()
        old_values = batch.value.to(device=dev, dtype=torch.float32).detach()
        adv_raw, returns_raw = compute_gae(
            rewards,
            old_values,
            dones=batch.done,
            next_value=batch.next_value,
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
        )

        # Flatten (T, B) or (B,) -> (N,).
        lead_shape = rewards.shape
        n_total = int(math.prod(lead_shape))
        if n_total == 0:
            raise ValueError("Cannot run SamplerRLTrainer.update on an empty batch.")

        obs = batch.obs_state.to(device=dev, dtype=torch.float32).reshape(n_total, -1).detach()
        path = batch.path_waypoints.to(device=dev, dtype=torch.float32).reshape(
            n_total, self.actor.num_waypoints, SAMPLER_WAYPOINT_DIM
        ).detach()
        tubes = batch.obs_tubes.to(device=dev, dtype=torch.float32).reshape(
            n_total, self.actor.num_obs_slots, SAMPLER_OBS_TUBE_DIM
        ).detach()
        state = batch.state.to(device=dev, dtype=torch.float32).reshape(n_total, -1).detach()
        xi = batch.xi.to(device=dev, dtype=torch.float32).reshape(n_total, -1).detach()
        e_priv = batch.e_step_priv.to(device=dev, dtype=torch.float32).reshape(n_total, -1).detach()
        ref_raw = batch.ref_raw.to(device=dev, dtype=torch.float32).reshape(
            n_total, self.actor.raw_output_dim
        ).detach()
        old_lp = batch.old_log_prob.to(device=dev, dtype=torch.float32).reshape(n_total).detach()
        returns = returns_raw.reshape(n_total).detach()
        old_v_flat = old_values.reshape(n_total).detach()
        adv = adv_raw.reshape(n_total).detach()

        act = batch.action
        k_len = self.actor.horizon_steps
        act_mode_idx = act.mode_idx.to(device=dev, dtype=torch.long).reshape(n_total).detach()
        act_z = act.z.to(device=dev, dtype=torch.float32).reshape(n_total, k_len, 4).detach()
        act_stop = act.stop_mono.to(device=dev, dtype=torch.float32).reshape(n_total, k_len).detach()
        act_fs = act.first_swing_is_left.to(device=dev, dtype=torch.bool).reshape(n_total).detach()
        act_phi = act.phi.to(device=dev, dtype=torch.float32).reshape(n_total).detach()
        active_s1 = (
            None
            if batch.active_stop_1 is None
            else batch.active_stop_1.to(device=dev, dtype=torch.float32).reshape(n_total).detach()
        )
        if batch.replan_mask is None:
            rmask = torch.ones((n_total,), device=dev, dtype=torch.float32)
        else:
            rm = batch.replan_mask.to(device=dev).reshape(n_total)
            rmask = (rm.to(dtype=torch.bool) if rm.dtype == torch.bool else (rm > 0.5)).to(
                dtype=torch.float32
            )

        active_count = float(rmask.sum().item())
        if bool(self.cfg.normalize_advantages) and active_count > 1.5:
            m_sum = rmask.sum().clamp_min(1.0)
            a_mean = (adv * rmask).sum() / m_sum
            a_var = (((adv - a_mean) ** 2) * rmask).sum() / m_sum
            adv = (adv - a_mean) / torch.sqrt(a_var + 1.0e-8)

        self.actor.train()
        self.critic.train()

        # Accumulators over executed minibatch updates.
        acc_keys = (
            "actor_loss",
            "policy_loss",
            "kl_loss",
            "ent_loss",
            "critic_loss",
            "approx_kl",
            "clip_frac",
            "kl_bc_total",
            "kl_pi",
            "kl_cont",
            "kl_stop",
            "kl_first_swing",
            "ent_pi",
            "ent_cont",
            "ent_stop",
            "ent_first_swing",
            "actor_grad_norm",
            "critic_grad_norm",
        )
        acc = {k: 0.0 for k in acc_keys}
        critic_metric_keys = frozenset(("critic_loss", "critic_grad_norm"))
        n_actor_updates = 0
        n_critic_updates = 0
        epochs_ran = 0
        early_stopped = False

        if self.cfg.algo == "ppo":
            n_epochs = int(self.cfg.ppo_epochs)
            n_mb = max(1, min(int(self.cfg.num_minibatches), n_total))
        else:
            n_epochs = 1
            n_mb = 1

        mb_size = (n_total + n_mb - 1) // n_mb
        w_kl_cur = float(self.w_kl_bc)

        for _ep in range(n_epochs):
            if n_mb > 1:
                gen_dev = dev if generator is None else generator.device
                perm = torch.randperm(n_total, generator=generator, device=gen_dev).to(device=dev)
            else:
                perm = torch.arange(n_total, device=dev)

            ep_kl_sum = 0.0
            ep_mb_cnt = 0
            for start in range(0, n_total, mb_size):
                idx = perm[start : start + mb_size]
                if idx.numel() == 0:
                    continue

                obs_m = obs[idx]
                path_m = path[idx]
                tubes_m = tubes[idx]
                s_m = state[idx]
                xi_m = xi[idx]
                ep_m = e_priv[idx]
                ref_m = ref_raw[idx]
                old_lp_m = old_lp[idx]
                adv_m = adv[idx]
                ret_m = returns[idx]
                old_v_m = old_v_flat[idx]
                rm_m = rmask[idx]
                rm_sum = rm_m.sum()
                has_act = bool((rm_sum > 0.5).item())
                denom = rm_sum.clamp_min(1.0)
                s1_m = None if active_s1 is None else active_s1[idx]

                # ---- Actor update (onboard inputs ONLY; never sees state/xi/e_step_priv) ----
                self.actor_opt.zero_grad(set_to_none=True)
                actor_raw_m = self.actor.forward_raw(
                    obs_m, path_m, tubes_m, apply_xi_aug=bool(self.cfg.apply_xi_aug_in_rl)
                )
                ev = evaluate_hybrid_action(
                    actor_raw_m,
                    obs_m,
                    {
                        "mode_idx": act_mode_idx[idx],
                        "z": act_z[idx],
                        "stop_mono": act_stop[idx],
                        "first_swing_is_left": act_fs[idx],
                    },
                    cfg=self.cfg,
                    phi=act_phi[idx],
                    phi_lock_threshold=self.cfg.phi_lock_threshold,
                    num_modes=self.actor.num_modes,
                    horizon_steps=self.actor.horizon_steps,
                )
                kl_d = compute_kl_to_bc(
                    actor_raw_m,
                    ref_m,
                    obs_m,
                    cfg=self.cfg,
                    phi=act_phi[idx],
                    active_stop_1=s1_m,
                    phi_lock_threshold=self.cfg.phi_lock_threshold,
                    stop_mask_mode=self.cfg.kl_stop_mask_mode,
                    num_modes=self.actor.num_modes,
                    horizon_steps=self.actor.horizon_steps,
                )

                log_ratio = (ev.log_prob - old_lp_m).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                approx_kl_t = ((ratio - 1.0) - log_ratio) * rm_m
                approx_kl_val = float((approx_kl_t.sum() / denom).detach().item())

                if self.cfg.algo == "ppo":
                    clip_eps = float(self.cfg.ppo_clip)
                    surr1 = ratio * adv_m
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_m
                    pol_loss = -(torch.minimum(surr1, surr2) * rm_m).sum() / denom
                    clip_frac_val = float(
                        (((ratio - 1.0).abs() > clip_eps).to(dtype=torch.float32) * rm_m).sum().item()
                        / float(denom.item())
                    )
                else:
                    pol_loss = -(ev.log_prob * adv_m * rm_m).sum() / denom
                    clip_frac_val = 0.0

                kl_mean = (kl_d["kl_total"] * rm_m).sum() / denom
                kl_loss = (
                    actor_raw_m.new_zeros(())
                    if bool(self.cfg.include_kl_in_reward)
                    else (w_kl_cur * kl_mean)
                )
                ent_weighted = (
                    float(self.cfg.w_ent_pi) * ev.ent_pi
                    + float(self.cfg.w_ent_cont) * ev.ent_cont
                    + float(self.cfg.w_ent_stop) * ev.ent_stop
                    + float(self.cfg.w_ent_first_swing) * ev.ent_first_swing
                )
                ent_loss = (
                    actor_raw_m.new_zeros(())
                    if bool(self.cfg.include_entropy_in_reward)
                    else (-(ent_weighted * rm_m).sum() / denom)
                )
                actor_loss = pol_loss + kl_loss + ent_loss

                if not bool(torch.isfinite(actor_loss).item()):
                    raise RuntimeError(f"Non-finite actor_loss={actor_loss.item()!r} at step {self.step}.")

                if has_act:
                    actor_loss.backward()
                    if float(self.cfg.grad_clip) > 0.0:
                        ag_norm = float(
                            torch.nn.utils.clip_grad_norm_(
                                self.actor.parameters(), float(self.cfg.grad_clip)
                            ).item()
                        )
                    else:
                        ag_norm = 0.0
                    self.actor_opt.step()
                else:
                    ag_norm = 0.0

                # ---- Privileged Critic update (Smooth-L1) ----
                self.critic_opt.zero_grad(set_to_none=True)
                v_pred = self.critic(obs_m, path_m, tubes_m, s_m, xi_m, ep_m)
                c_loss_raw = self._critic_loss(v_pred, ret_m, old_v_m)
                c_loss = float(self.cfg.value_loss_coef) * c_loss_raw
                if not bool(torch.isfinite(c_loss).item()):
                    raise RuntimeError(f"Non-finite critic_loss={c_loss.item()!r} at step {self.step}.")
                c_loss.backward()
                if float(self.cfg.grad_clip) > 0.0:
                    cg_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            self.critic.parameters(), float(self.cfg.grad_clip)
                        ).item()
                    )
                else:
                    cg_norm = 0.0
                self.critic_opt.step()

                acc["critic_loss"] += float(c_loss_raw.detach().item())
                acc["critic_grad_norm"] += cg_norm
                n_critic_updates += 1
                if has_act:
                    acc["actor_loss"] += float(actor_loss.detach().item())
                    acc["policy_loss"] += float(pol_loss.detach().item())
                    acc["kl_loss"] += float(kl_loss.detach().item())
                    acc["ent_loss"] += float(ent_loss.detach().item())
                    acc["approx_kl"] += approx_kl_val
                    acc["clip_frac"] += clip_frac_val
                    acc["kl_bc_total"] += float(kl_mean.detach().item())
                    acc["kl_pi"] += float(((kl_d["kl_pi"] * rm_m).sum() / denom).detach().item())
                    acc["kl_cont"] += float(((kl_d["kl_cont"] * rm_m).sum() / denom).detach().item())
                    acc["kl_stop"] += float(((kl_d["kl_stop"] * rm_m).sum() / denom).detach().item())
                    acc["kl_first_swing"] += float(
                        ((kl_d["kl_first_swing"] * rm_m).sum() / denom).detach().item()
                    )
                    acc["ent_pi"] += float(((ev.ent_pi * rm_m).sum() / denom).detach().item())
                    acc["ent_cont"] += float(((ev.ent_cont * rm_m).sum() / denom).detach().item())
                    acc["ent_stop"] += float(((ev.ent_stop * rm_m).sum() / denom).detach().item())
                    acc["ent_first_swing"] += float(
                        ((ev.ent_first_swing * rm_m).sum() / denom).detach().item()
                    )
                    acc["actor_grad_norm"] += ag_norm
                    n_actor_updates += 1
                    ep_kl_sum += approx_kl_val
                    ep_mb_cnt += 1

            epochs_ran += 1
            if (
                self.cfg.algo == "ppo"
                and self.cfg.target_kl is not None
                and ep_mb_cnt > 0
                and (ep_kl_sum / float(ep_mb_cnt)) > float(self.cfg.target_kl)
            ):
                early_stopped = True
                break

        denom_actor = float(max(1, n_actor_updates))
        denom_critic = float(max(1, n_critic_updates))
        metrics = {
            k: v / (denom_critic if k in critic_metric_keys else denom_actor)
            for k, v in acc.items()
        }
        metrics["step"] = float(self.step + 1)
        metrics["epochs_ran"] = float(epochs_ran)
        metrics["early_stopped_kl"] = 1.0 if early_stopped else 0.0
        metrics["w_kl_bc_before"] = w_kl_cur
        metrics["reward_mean"] = float(rewards.mean().item())
        metrics["return_mean"] = float(returns.mean().item())
        metrics["value_mean"] = float(old_v_flat.mean().item())
        metrics["adv_mean"] = float(adv_raw.mean().item())
        metrics["adv_std"] = float(adv_raw.std(unbiased=False).item()) if n_total > 1 else 0.0
        metrics["active_frac"] = active_count / float(n_total)

        self.step += 1
        if n_actor_updates > 0:
            self._adapt_kl_weight(metrics["kl_bc_total"])
        metrics["w_kl_bc"] = float(self.w_kl_bc)
        return metrics

    def train_step(
        self,
        start_batch: RolloutStartBatch | Mapping[str, Any],
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
        horizon: int | None = None,
    ) -> dict[str, float]:
        """Collect one batch under ``@torch.no_grad()``, update actor & critic, and return metrics."""
        batch = self.collect_step(
            start_batch, deterministic=deterministic, generator=generator, horizon=horizon
        )
        metrics = self.update(batch, generator=generator)
        if batch.reward_breakdown is not None:
            for k, v in batch.reward_breakdown.items():
                metrics[k] = float(v.mean().item())
        if batch.diagnostics is not None:
            metrics.update(batch.diagnostics)
        return metrics

    @torch.no_grad()
    def run_sim_correlation_check(
        self,
        start_batch: RolloutStartBatch | Mapping[str, Any],
        *,
        num_candidates: int = SAMPLER_NUM_MODES,
        deterministic_modes: bool = True,
        horizon: int | None = None,
        score_key: str = "total_return",
        generator: torch.Generator | None = None,
        apply_kl_tighten: bool = True,
    ) -> dict[str, Any]:
        """Evaluate identical ``(start_batch, plan_4step)`` on WM vs real sim and check rank corr.

        Automatically tightens ``self.w_kl_bc`` by ``cfg.sim_corr_kl_boost`` (capped at
        ``cfg.kl_bc_max``) when ``apply_kl_tighten=True`` and correlation/top-1 falls below gate.
        """
        if self.sim_backend is None:
            raise ValueError(
                "run_sim_correlation_check requires sim_backend to be configured on SamplerRLTrainer."
            )
        self.assert_frozen_contracts()

        sb = _coerce_start_batch(start_batch).to(self.device)
        m_cand = int(num_candidates)
        if m_cand < 2:
            raise ValueError(f"num_candidates must be >= 2 for rank correlation, got {num_candidates}.")

        max_n = int(self.cfg.sim_corr_num_samples)
        if sb.batch_size > max_n:
            idx = torch.arange(max_n, device=self.device)
            sb = sb.slice(idx)
        bsz = sb.batch_size
        h = int(self.cfg.horizon if horizon is None else horizon)

        was_train = self.actor.training
        self.actor.eval()
        try:
            actor_raw = self.actor.forward_raw(
                sb.obs_state, sb.path_waypoints, sb.obs_tubes, apply_xi_aug=False
            )
        finally:
            self.actor.train(was_train)

        wm_mat: list[torch.Tensor] = []
        sim_mat: list[torch.Tensor] = []
        wm_ret_mat: list[torch.Tensor] = []
        sim_ret_mat: list[torch.Tensor] = []

        eff_t1, eff_s1 = _resolve_active_u1_meta(sb)
        use_det_modes = bool(deterministic_modes) and (m_cand == self.actor.num_modes)
        for c_idx in range(m_cand):
            act_c = sample_hybrid_action(
                actor_raw,
                sb.obs_state,
                deterministic=use_det_modes,
                forced_mode_idx=c_idx if use_det_modes else None,
                cfg=self.cfg,
                active_u1_t_dur=eff_t1,
                active_stop_1=eff_s1,
                phi_lock_threshold=self.cfg.phi_lock_threshold,
                generator=generator,
                num_modes=self.actor.num_modes,
                horizon_steps=self.actor.horizon_steps,
            )
            p4 = act_c.to_plan_4step(relative=True)
            wm_out = self.rollout_backend.evaluate(sb, p4, horizon=h)
            sim_out = self.sim_backend.evaluate(sb, p4, horizon=h)

            wm_s = wm_out.get(score_key, wm_out["wm_return"]).detach().to(dtype=torch.float32)
            sim_s = sim_out.get(score_key, sim_out["wm_return"]).detach().to(dtype=torch.float32)
            wm_mat.append(wm_s)
            sim_mat.append(sim_s)
            wm_ret_mat.append(wm_out["wm_return"].detach().to(dtype=torch.float32))
            sim_ret_mat.append(sim_out["wm_return"].detach().to(dtype=torch.float32))

        wm_scores = torch.stack(wm_mat, dim=1)  # (B, M)
        sim_scores = torch.stack(sim_mat, dim=1)  # (B, M)
        wm_rets = torch.stack(wm_ret_mat, dim=1)
        sim_rets = torch.stack(sim_ret_mat, dim=1)

        w_before = float(self.w_kl_bc)
        corr = compute_wm_vs_sim_rank_correlation(
            wm_scores,
            sim_scores,
            min_spearman=self.cfg.sim_corr_min_spearman,
            min_top1=self.cfg.sim_corr_min_top1,
            current_w_kl_bc=w_before,
            kl_boost=self.cfg.sim_corr_kl_boost,
            kl_bc_max=self.cfg.kl_bc_max,
        )
        ret_corr = compute_wm_vs_sim_rank_correlation(
            wm_rets,
            sim_rets,
            min_spearman=self.cfg.sim_corr_min_spearman,
            min_top1=self.cfg.sim_corr_min_top1,
        )

        if bool(apply_kl_tighten) and bool(corr["kl_tighten_recommended"]):
            self.w_kl_bc = float(corr["suggested_w_kl_bc"])

        return {
            **corr,
            "score_key": score_key,
            "num_states": bsz,
            "num_candidates": m_cand,
            "horizon": h,
            "wm_return_spearman": float(ret_corr["spearman"]),
            "wm_return_top1_agreement": float(ret_corr["top1_agreement"]),
            "w_kl_bc_before": w_before,
            "w_kl_bc_after": float(self.w_kl_bc),
            "step": int(self.step),
        }

    # ------------------------------------------------------------------ serialization

    def checkpoint_dict(self, *, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build M2-compatible checkpoint dict directly loadable by ``FootstepSamplerNet.from_checkpoint``.

        Contains canonical M2 keys (``schema_version``, ``cfg``, ``metadata``, ``state_dict`` —
        including ``obs_mean``, ``obs_std``, ``normalizer_fitted``) so exported checkpoints pass
        straight into M2 ONNX/NumPy export, alongside RL training state (``critic_state_dict``,
        ``ref_actor_state_dict``, optimizers, ``rl_cfg``, ``step``, ``w_kl_bc``, provenance SHAs).
        """
        extra: dict[str, Any] = {
            "stage": "stage2_rl",
            "rl_schema_version": SAMPLER_RL_SCHEMA_VERSION,
            "step": int(self.step),
            "w_kl_bc": float(self.w_kl_bc),
            "policy_ckpt_sha": self.policy_ckpt_sha,
            "landability_ckpt_sha": self.landability_ckpt_sha,
            "bc_ckpt_sha": self.bc_ckpt_sha,
        }
        if extra_meta is not None:
            extra.update(extra_meta)

        payload = self.actor.checkpoint_dict(extra=extra)
        payload.update(
            {
                "rl_schema_version": SAMPLER_RL_SCHEMA_VERSION,
                "rl_cfg": asdict(self.cfg),
                "critic_cfg": self.critic.get_config(),
                "critic_state_dict": {
                    k: v.detach().cpu().clone() for k, v in self.critic.state_dict().items()
                },
                "ref_actor_state_dict": {
                    k: v.detach().cpu().clone() for k, v in self.ref_actor.state_dict().items()
                },
                "actor_opt_state_dict": copy.deepcopy(self.actor_opt.state_dict()),
                "critic_opt_state_dict": copy.deepcopy(self.critic_opt.state_dict()),
                "step": int(self.step),
                "w_kl_bc": float(self.w_kl_bc),
                "policy_ckpt_sha": self.policy_ckpt_sha,
                "landability_ckpt_sha": self.landability_ckpt_sha,
                "bc_ckpt_sha": self.bc_ckpt_sha,
            }
        )
        return payload

    def save_checkpoint(
        self, path: str | os.PathLike[str], *, extra_meta: dict[str, Any] | None = None
    ) -> Path:
        """Save M2-compatible actor + full RL trainer state ``.pt`` checkpoint."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint_dict(extra_meta=extra_meta), out_path)
        return out_path

    def load_checkpoint(
        self,
        path_or_dict: str | os.PathLike[str] | Mapping[str, Any],
        *,
        load_optimizers: bool = True,
        map_location: str | torch.device | None = None,
    ) -> dict[str, Any]:
        """Restore actor, critic, frozen ``ref_actor``, adaptive ``w_kl_bc``, and optimizers."""
        loc = self.device if map_location is None else map_location
        if isinstance(path_or_dict, Mapping):
            payload = dict(path_or_dict)
        else:
            payload = torch.load(os.fspath(path_or_dict), map_location=loc, weights_only=False)
        if not isinstance(payload, dict):
            raise TypeError(f"Expected checkpoint dict, got {type(payload).__name__}.")
        if "schema_version" in payload and int(payload["schema_version"]) != SAMPLER_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported sampler schema_version={payload['schema_version']}; "
                f"expected {SAMPLER_SCHEMA_VERSION}."
            )

        if "state_dict" not in payload:
            raise ValueError("Checkpoint missing required actor 'state_dict'.")
        actor_sd = payload["state_dict"]
        if not isinstance(actor_sd, Mapping):
            raise TypeError(
                f"Expected checkpoint 'state_dict' to be a mapping, got {type(actor_sd).__name__}."
            )
        self.actor.load_state_dict(actor_sd, strict=True)
        self.actor.to(self.device)
        self.actor.requires_grad_(True)

        if isinstance(payload.get("critic_state_dict"), Mapping):
            self.critic.load_state_dict(payload["critic_state_dict"], strict=True)
            self.critic.to(self.device)
            self.critic.requires_grad_(True)

        if isinstance(payload.get("ref_actor_state_dict"), Mapping):
            self.ref_actor.load_state_dict(payload["ref_actor_state_dict"], strict=True)
            self.ref_actor.to(self.device)
            freeze_module(self.ref_actor)
            self._ref_actor_snapshot = snapshot_module_checksums(self.ref_actor)

        if load_optimizers:
            if isinstance(payload.get("actor_opt_state_dict"), Mapping):
                self.actor_opt.load_state_dict(dict(payload["actor_opt_state_dict"]))
            if isinstance(payload.get("critic_opt_state_dict"), Mapping):
                self.critic_opt.load_state_dict(dict(payload["critic_opt_state_dict"]))

        if "step" in payload:
            self.step = int(payload["step"])
        if "w_kl_bc" in payload:
            self.w_kl_bc = float(payload["w_kl_bc"])
        if "policy_ckpt_sha" in payload:
            self.policy_ckpt_sha = str(payload["policy_ckpt_sha"])
        if "landability_ckpt_sha" in payload:
            self.landability_ckpt_sha = str(payload["landability_ckpt_sha"])
        if "bc_ckpt_sha" in payload:
            self.bc_ckpt_sha = str(payload["bc_ckpt_sha"])

        self.assert_frozen_contracts()
        return payload


__all__ = [
    "PRIV_ERR_DIM",
    "PRIV_STATE_DIM",
    "PRIV_TOTAL_DIM",
    "PRIV_XI_DIM",
    "ROLLOUT_OUTPUT_KEYS",
    "SAMPLER_RL_SCHEMA_VERSION",
    "V3_CRITIC_IN_DIM",
    "AsymmetricSamplerCritic",
    "FootstepSamplerRLCfg",
    "HybridActionEval",
    "HybridActionSample",
    "Plan4Step",
    "RealSimRolloutBackend",
    "RolloutBackend",
    "RolloutStartBatch",
    "RolloutStepBatch",
    "SamplerDistParams",
    "SamplerRLTrainer",
    "WorldModelRolloutBackend",
    "assert_module_frozen",
    "compute_composite_step_reward",
    "compute_file_sha256",
    "compute_gae",
    "compute_kl_to_bc",
    "compute_wm_vs_sim_rank_correlation",
    "decode_sampler_dist_params",
    "evaluate_footstep_candidates",
    "evaluate_hybrid_action",
    "freeze_module",
    "sample_hybrid_action",
    "should_replan",
    "snapshot_module_checksums",
    "stack_rollout_steps",
    "validate_landability_checkpoint",
    "validate_v3_checkpoint",
    "verify_module_unchanged",
]
