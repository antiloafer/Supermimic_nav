"""Unit, integration, parity, latency, CLI, and isolation tests for Milestone M3.

Covers Stage 2 derivative-free RL fine-tuning (Gen 1) of ``FootstepSamplerNet`` across:
  1. Config & preset invariants (``FootstepSamplerRLCfg`` validation/defaults, ``config.py``
     re-export & ``TrainConfig.footstep_sampler_rl``, untouched ``170-D WorldModelCfg`` &
     ``apply_footstep_walk_preset()``, ``tyro.cli`` override preservation).
  2. External ``K = 4`` closed-loop queue SE(2) re-anchoring (live predicted sole detach &
     re-anchor vs drifted open-loop pose, sequential ``u_1..u_4`` consumption & exhaustion
     holding canonical ``MODE_DS_STOP``, ``DS-stop`` stay/exit + M2 ``17-D g_step`` parity,
     ``phi > 0.65`` zero-drift lock, ``T_k`` tick quantization & B4 kinematics across ``4-D``,
     ``5-D``, ``relative=False``, ``K=1``, end-to-end ``rollout_footstep_queue_closed_loop``
     with CPU stub WM/Policy/Heads/TwinCritic, ``WorldModelRolloutBackend`` integration, and
     ``evaluate_footstep_candidates`` dispatch).
  3. Structured hybrid action distribution, exact ``log_prob`` parity (with/without ``tanh``
     Jacobian), entropy, analytical ``KL-to-BC`` (exact ``0.0`` identity across all 3
     ``stop_mask_mode``s), ``phi > 0.65`` exact zero gradient on ``k = 0``, ``DS-stop``
     ``first_swing_logit`` gradient isolation, monotone ``stop_4`` masking & exact discrete
     normalization.
  4. 8-term composite step-level reward (presence, finiteness, directionality, no double-count
     between ``r_wm`` and ``r_v_h``, ``use_landability=False`` ablation, ``obs_tubes``
     ``nan / ±inf / ±1e6`` exact ``0.0`` diff & zero NaN grads in reward and critic, and
     ``MODE_DS_STOP`` + ``first_swing_is_left == True`` right-foot SE(2) equivalence ``< 1e-5``).
  5. Training-only ``196-D`` asymmetric privileged critic (``s(71) + xi(41) + e_step_priv(84)``)
     dimension checks, sensitivity to privileged channels, and onboard actor isolation.
  6. Freeze invariance (bit-exact params + buffers on all 5 frozen modules across PPO &
     REINFORCE + single-buffer tamper detection) and provenance / SHA audits
     (``validate_landability_checkpoint`` & ``validate_v3_checkpoint``, incl. read-only check on
     ``logs/footstep_walk_v3_2gpu/ckpt_0060000.pt`` when present on disk).
  7. Short-step PPO & REINFORCE training smoke tests (finite grads, reward improvement on a
     directional stub backend, no stride collapse, ``KL-to-BC`` drift control, multi-step
     ``(T=3, B=8)`` GAE + ``replan_mask`` + ``should_replan``, checkpoint save/resume & M2
     ``FootstepSamplerNet.from_checkpoint`` compatibility).
  8. WM vs real-sim tie-aware rank correlation & adaptive KL tightening.
  9. Fine-tuned ``Sampler_1`` ONNX (``opset=17``, ``ir_version <= 9``, zero external data) &
     pure-NumPy ``.npz`` export parity (``< 1e-5``, zero ``RuntimeWarning``) + single-thread CPU
     joint latency (``Sampler B=1 + LandabilityHead B=3``, hard gate ``< 1.5 ms``).
 10. CLI smoke tests (``test_cli_*`` prefix, zero silent skip on missing script).
 11. Subprocess zero-dependency isolation tests.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import subprocess
import sys
import warnings
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx
import pytest
import torch
import torch.nn.functional as F
import tyro
from torch import nn

from supermimic.data.step_outcome_buffer import LABEL_SOURCE_REAL_SIM
from supermimic.imagination.sampler_rl_trainer import (
    PRIV_ERR_DIM,
    PRIV_STATE_DIM,
    PRIV_TOTAL_DIM,
    PRIV_XI_DIM,
    ROLLOUT_OUTPUT_KEYS,
    SAMPLER_RL_SCHEMA_VERSION,
    V3_CRITIC_IN_DIM,
    AsymmetricSamplerCritic,
    FootstepSamplerRLCfg,
    Plan4Step,
    RealSimRolloutBackend,
    RolloutBackend,
    RolloutStartBatch,
    SamplerRLTrainer,
    WorldModelRolloutBackend,
    compute_composite_step_reward,
    compute_gae,
    compute_kl_to_bc,
    compute_wm_vs_sim_rank_correlation,
    decode_sampler_dist_params,
    evaluate_footstep_candidates,
    evaluate_hybrid_action,
    sample_hybrid_action,
    should_replan,
    snapshot_module_checksums,
    stack_rollout_steps,
    validate_landability_checkpoint,
    validate_v3_checkpoint,
    verify_module_unchanged,
)
from supermimic.planner.footstep_sampler_np import (
    SAMPLER_DEFAULT_NUM_OBS_SLOTS,
    SAMPLER_DEFAULT_NUM_WAYPOINTS,
    SAMPLER_HORIZON_STEPS,
    SAMPLER_OBS_STATE_DIM,
    SAMPLER_OBS_STATE_WITH_XI_DIM,
    SAMPLER_OBS_TUBE_DIM,
    SAMPLER_RAW_OUTPUT_DIM,
    SAMPLER_WAYPOINT_DIM,
    NumpyFootstepSampler,
    decode_sampler_output_np,
)
from supermimic.planner.landability_np import check_step_kinematics_batch_np
from supermimic.planner.types import (
    G1_COM_HEIGHT,
    G1_NOMINAL_STANCE_WIDTH,
    G1_OMEGA_0,
    G1_RETARGET_PHI_MAX,
    G1_STEP_T_MIN,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    SOLE_CENTER_OFFSET,
)
from supermimic.policy.footstep_planner_net import (
    FootstepSamplerNet,
    FootstepSamplerNetCfg,
    decode_sampler_output_torch,
    encode_sampler_mode_to_g_step_torch,
    export_footstep_sampler_numpy,
    export_footstep_sampler_onnx,
    run_onnx_footstep_sampler,
)
from supermimic.policy.footstep_planner_net import (
    quantize_step_duration_torch as m2_quantize_step_duration_torch,
)
from supermimic.world_model.dynamics import DynamicsMLP
from supermimic.world_model.landability import (
    LandabilityCfg,
    LandabilityHead,
    export_landability_numpy,
)
from supermimic.world_model.state_spec import StateSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
TRAIN_RL_SCRIPT = REPO_ROOT / "scripts/train/train_footstep_sampler_rl.py"
V3_CKPT = REPO_ROOT / "logs/footstep_walk_v3_2gpu/ckpt_0060000.pt"

SHA_V3_A = "a" * 64
SHA_V3_B = "b" * 64

EIGHT_REWARD_KEYS: tuple[str, ...] = (
    "r_progress",
    "r_tracking",
    "r_wm",
    "r_v_h",
    "r_far_analytic",
    "r_landability",
    "r_kl_bc",
    "r_entropy",
)


# ---------------------------------------------------------------------------
# Shared Helpers & Lightweight Deterministic Stubs
# ---------------------------------------------------------------------------


def _clean_subprocess_env(*, single_thread: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("MUJOCO_GL", None)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)
    if single_thread:
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            env[key] = "1"
    return env


def _run_isolated_python(
    code: str,
    *,
    timeout: float = 60.0,
    single_thread: bool = False,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=_clean_subprocess_env(single_thread=single_thread),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc


def _yaw_to_quat_wxyz(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    zeros = torch.zeros_like(yaw)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


def _ankle_from_desired_sole(
    sole_pos: torch.Tensor, yaw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert ``sole_center_and_heading_from_ankle`` for flat yaw-only ankle links."""
    quat = _yaw_to_quat_wxyz(yaw)
    ox, oy, oz = SOLE_CENTER_OFFSET
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    rx = c * ox - s * oy
    ry = s * ox + c * oy
    rz = torch.full_like(yaw, oz)
    ankle_pos = sole_pos - torch.stack([rx, ry, rz], dim=-1)
    return ankle_pos, quat


def _make_plan_dict(
    batch_size: int,
    *,
    mode: int | list[int] = MODE_LEFT_SWING,
    phi: float | list[float] = 0.25,
    t1_dur: float | list[float] = 0.40,
    t2_dur: float = 0.40,
    stop_flag_1: float | list[float] = 0.0,
    stop_flag_2: float = 0.0,
    p0_xy: tuple[float, float] = (0.0, 0.0),
    psi0: float = 0.0,
    dx1: float = 0.20,
    dy1: float | None = None,
    dpsi1: float = 0.0,
    ground_z: float = 0.0,
    ds_hold_rem: float = 0.50,
) -> dict[str, torch.Tensor]:
    mode_t = (
        torch.full((batch_size,), mode, dtype=torch.long)
        if isinstance(mode, int)
        else torch.tensor(mode, dtype=torch.long)
    )
    phi_t = (
        torch.full((batch_size,), float(phi), dtype=torch.float32)
        if isinstance(phi, (int, float))
        else torch.tensor(phi, dtype=torch.float32)
    )
    t1_t = (
        torch.full((batch_size,), float(t1_dur), dtype=torch.float32)
        if isinstance(t1_dur, (int, float))
        else torch.tensor(t1_dur, dtype=torch.float32)
    )
    sf1_t = (
        torch.full((batch_size,), float(stop_flag_1), dtype=torch.float32)
        if isinstance(stop_flag_1, (int, float))
        else torch.tensor(stop_flag_1, dtype=torch.float32)
    )
    p0_w = torch.zeros((batch_size, 3), dtype=torch.float32)
    p0_w[:, 0] = p0_xy[0]
    p0_w[:, 1] = p0_xy[1]
    p0_w[:, 2] = ground_z
    psi0_w = torch.full((batch_size,), float(psi0), dtype=torch.float32)

    sign_y = torch.where(mode_t == MODE_LEFT_SWING, 1.0, -1.0)
    dy1_t = (
        sign_y * G1_NOMINAL_STANCE_WIDTH
        if dy1 is None
        else torch.full((batch_size,), float(dy1), dtype=torch.float32)
    )
    c0, s0 = torch.cos(psi0_w), torch.sin(psi0_w)
    p1_w = torch.stack(
        [
            p0_w[:, 0] + c0 * dx1 - s0 * dy1_t,
            p0_w[:, 1] + s0 * dx1 + c0 * dy1_t,
            torch.full((batch_size,), float(ground_z), dtype=torch.float32),
        ],
        dim=-1,
    )
    psi1_w = psi0_w + float(dpsi1)
    c1, s1 = torch.cos(psi1_w), torch.sin(psi1_w)
    dy2_t = -sign_y * G1_NOMINAL_STANCE_WIDTH
    p2_w = torch.stack(
        [
            p1_w[:, 0] + c1 * 0.20 - s1 * dy2_t,
            p1_w[:, 1] + s1 * 0.20 + c1 * dy2_t,
            torch.full((batch_size,), float(ground_z), dtype=torch.float32),
        ],
        dim=-1,
    )
    psi2_w = psi1_w.clone()

    return {
        "mode": mode_t,
        "p0_w": p0_w,
        "psi0_w": psi0_w,
        "p1_w": p1_w,
        "psi1_w": psi1_w,
        "p2_w": p2_w,
        "psi2_w": psi2_w,
        "phi": phi_t,
        "t1_dur": t1_t,
        "t2_dur": torch.full((batch_size,), float(t2_dur), dtype=torch.float32),
        "stop_flag_1": sf1_t,
        "stop_flag_2": torch.full((batch_size,), float(stop_flag_2), dtype=torch.float32),
        "ds_hold_rem": torch.full((batch_size,), float(ds_hold_rem), dtype=torch.float32),
        "retarget_done": torch.zeros((batch_size,), dtype=torch.bool),
        "bout_type": torch.zeros((batch_size,), dtype=torch.long),
        "bout_rem": torch.zeros((batch_size,), dtype=torch.long),
        "bout_cmd": torch.zeros((batch_size, 4), dtype=torch.float32),
    }


def _make_obs_state(
    batch_size: int,
    *,
    mode: int | torch.Tensor = MODE_LEFT_SWING,
    phi: float | torch.Tensor = 0.20,
    active_t1: float = 0.40,
    use_contact_xi: bool = True,
    seed: int = 0,
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    dim = SAMPLER_OBS_STATE_WITH_XI_DIM if use_contact_xi else SAMPLER_OBS_STATE_DIM
    obs = torch.zeros((batch_size, dim), dtype=torch.float32)

    m_t = (
        torch.full((batch_size,), int(mode), dtype=torch.long)
        if isinstance(mode, int)
        else mode.to(dtype=torch.long).reshape(batch_size)
    )
    p_t = (
        torch.full((batch_size,), float(phi), dtype=torch.float32)
        if isinstance(phi, (int, float))
        else phi.to(dtype=torch.float32).reshape(batch_size)
    )
    is_ds = m_t == MODE_DS_STOP
    phi_eff = torch.where(is_ds, torch.ones_like(p_t), p_t)

    obs[:, 0] = (m_t == MODE_LEFT_SWING).float()
    obs[:, 1] = (m_t == MODE_RIGHT_SWING).float()
    obs[:, 2] = is_ds.float()
    obs[:, 3] = torch.sin(math.pi * phi_eff)
    obs[:, 4] = torch.cos(math.pi * phi_eff)
    obs[:, 5] = torch.where(is_ds, torch.zeros_like(phi_eff), (1.0 - phi_eff) * float(active_t1))

    sign_y = torch.where(m_t == MODE_LEFT_SWING, 1.0, -1.0)
    # sw_pose [6:11]: in DS-stop, left foot is origin and right foot sits at y = -0.24.
    obs[:, 6] = 0.02 * torch.randn(batch_size, generator=gen)
    obs[:, 7] = sign_y * G1_NOMINAL_STANCE_WIDTH
    obs[:, 8] = torch.where(is_ds, torch.zeros_like(phi_eff), 0.04 * torch.sin(math.pi * phi_eff))
    obs[:, 9] = 1.0
    obs[:, 10] = 0.0
    # sw_vel [11:14]
    obs[:, 11:14] = 0.05 * torch.randn(batch_size, 3, generator=gen)
    # active_u1 [14:19]
    obs[:, 14] = torch.where(is_ds, torch.zeros_like(phi_eff), torch.full_like(phi_eff, 0.22))
    obs[:, 15] = sign_y * G1_NOMINAL_STANCE_WIDTH
    obs[:, 16] = 0.0
    obs[:, 17] = 1.0
    obs[:, 18] = 0.0
    # pel_pose [19:24]
    obs[:, 19] = 0.04
    obs[:, 20] = 0.5 * sign_y * G1_NOMINAL_STANCE_WIDTH
    obs[:, 21] = G1_COM_HEIGHT
    obs[:, 22] = 1.0
    obs[:, 23] = 0.0
    # v_com_xy [24:26] & xi_dcm_xy [26:28]
    v_com = torch.zeros((batch_size, 2), dtype=torch.float32)
    v_com[:, 0] = 0.35 + 0.05 * torch.randn(batch_size, generator=gen)
    v_com[:, 1] = 0.02 * torch.randn(batch_size, generator=gen)
    obs[:, 24:26] = v_com
    obs[:, 26:28] = obs[:, 19:21] + v_com / G1_OMEGA_0
    # proj_grav [28:31] & ang_vel_b [31:34]
    obs[:, 30] = -1.0
    obs[:, 31:34] = 0.03 * torch.randn(batch_size, 3, generator=gen)
    if use_contact_xi:
        obs[:, 34:40] = 0.4 * torch.randn(batch_size, 6, generator=gen)
    return obs


def _make_straight_path_and_tubes(
    batch_size: int,
    *,
    num_waypoints: int = SAMPLER_DEFAULT_NUM_WAYPOINTS,
    num_obs_slots: int = SAMPLER_DEFAULT_NUM_OBS_SLOTS,
    num_valid_obs: int = 2,
    y_offset: float | torch.Tensor = 0.12,
    v_ref: float = 0.65,
    obs_far: bool = True,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    xs = torch.linspace(0.0, 2.5, num_waypoints, dtype=torch.float32)
    path = torch.zeros((batch_size, num_waypoints, SAMPLER_WAYPOINT_DIM), dtype=torch.float32)
    path[:, :, 0] = xs.unsqueeze(0)
    if isinstance(y_offset, torch.Tensor):
        path[:, :, 1] = y_offset.reshape(batch_size, 1)
    else:
        path[:, :, 1] = float(y_offset)
    path[:, :, 2] = 1.0
    path[:, :, 4] = float(v_ref)

    tubes = torch.zeros((batch_size, num_obs_slots, SAMPLER_OBS_TUBE_DIM), dtype=torch.float32)
    nv = max(0, min(int(num_valid_obs), num_obs_slots))
    if nv > 0:
        tubes[:, :nv, 0] = (3.5 if obs_far else 0.9) + 0.1 * torch.rand(
            (batch_size, nv), generator=gen
        )
        tubes[:, :nv, 1] = (2.0 if obs_far else 0.12) + 0.05 * torch.randn(
            (batch_size, nv), generator=gen
        )
        tubes[:, :nv, 2:4] = 0.02 * torch.randn((batch_size, nv, 2), generator=gen)
        tubes[:, :nv, 4] = 0.16
        tubes[:, :nv, 5] = 0.02
        tubes[:, :nv, 6] = 1.0
    return path, tubes


def _make_start_batch(
    batch_size: int,
    *,
    mode: int | torch.Tensor = MODE_LEFT_SWING,
    phi: float | torch.Tensor = 0.20,
    active_t1: float = 0.40,
    use_contact_xi: bool = True,
    num_valid_obs: int = 2,
    obs_far: bool = True,
    v_ref: float = 0.65,
    hist_len: int = 2,
    seed: int = 0,
) -> RolloutStartBatch:
    gen = torch.Generator().manual_seed(seed)
    obs = _make_obs_state(
        batch_size,
        mode=mode,
        phi=phi,
        active_t1=active_t1,
        use_contact_xi=use_contact_xi,
        seed=seed,
    )
    m_t = (
        torch.full((batch_size,), int(mode), dtype=torch.long)
        if isinstance(mode, int)
        else mode.to(dtype=torch.long)
    )
    sign_y = torch.where(m_t == MODE_LEFT_SWING, 1.0, -1.0)
    path, tubes = _make_straight_path_and_tubes(
        batch_size,
        num_valid_obs=num_valid_obs,
        y_offset=0.5 * sign_y * G1_NOMINAL_STANCE_WIDTH,
        v_ref=v_ref,
        obs_far=obs_far,
        seed=seed + 101,
    )
    state = torch.zeros((batch_size, PRIV_STATE_DIM), dtype=torch.float32)
    state[:, 2] = G1_COM_HEIGHT
    state[:, 3] = 1.0
    state[:, 7:36] = 0.05 * torch.randn((batch_size, 29), generator=gen)
    state[:, 36] = 0.35
    state[:, 42:71] = 0.05 * torch.randn((batch_size, 29), generator=gen)

    xi = torch.zeros((batch_size, PRIV_XI_DIM), dtype=torch.float32)
    xi[:, 0:2] = 0.85
    xi[:, 6:] = 0.2 * torch.randn((batch_size, PRIV_XI_DIM - 6), generator=gen)
    e_step_priv = 0.1 * torch.randn((batch_size, PRIV_ERR_DIM), generator=gen)
    obs_hist = 0.05 * torch.randn((batch_size, hist_len * 93), generator=gen)
    prev_action = torch.zeros((batch_size, 29), dtype=torch.float32)
    plan = _make_plan_dict(
        batch_size,
        mode=m_t.tolist(),
        phi=phi.tolist() if isinstance(phi, torch.Tensor) else float(phi),
        t1_dur=active_t1,
    )
    return RolloutStartBatch(
        obs_state=obs,
        path_waypoints=path,
        obs_tubes=tubes,
        state=state,
        xi=xi,
        e_step_priv=e_step_priv,
        obs_hist=obs_hist,
        prev_action=prev_action,
        plan=plan,
        active_u1_t_dur=torch.full((batch_size,), float(active_t1), dtype=torch.float32),
        active_stop_1=torch.zeros((batch_size,), dtype=torch.float32),
    )


class _DirectionalStubBackend(RolloutBackend):
    """Fast deterministic CPU backend rewarding forward progress around ``target_dx``."""

    def __init__(
        self,
        *,
        target_dx: float = 0.28,
        reward_scale: float = 6.0,
        sign: float = 1.0,
        tilt_rad: float = 0.08,
        gamma: float = 0.99,
    ) -> None:
        self.target_dx = float(target_dx)
        self.reward_scale = float(reward_scale)
        self.sign = float(sign)
        self.tilt_rad = float(tilt_rad)
        self.gamma = float(gamma)

    @torch.no_grad()
    def evaluate(
        self,
        start_batch: RolloutStartBatch | Mapping[str, Any],
        plan_4step: Plan4Step | Mapping[str, Any],
        *,
        horizon: int = 36,
    ) -> dict[str, Any]:
        sb = (
            start_batch
            if isinstance(start_batch, RolloutStartBatch)
            else RolloutStartBatch.from_mapping(start_batch)
        )
        p4 = (
            plan_4step
            if isinstance(plan_4step, Plan4Step)
            else Plan4Step.from_mapping(plan_4step)
        )
        bsz = sb.batch_size
        dev = sb.state.device
        steps = p4.steps_4.to(device=dev, dtype=torch.float32)
        stop = p4.stop_4.to(device=dev, dtype=torch.float32)
        dx_err = ((steps[:, :, 0] - self.target_dx) ** 2).mean(dim=-1)
        dy_err = ((steps[:, :, 1].abs() - G1_NOMINAL_STANCE_WIDTH) ** 2).mean(dim=-1)
        yaw_err = (steps[:, :, 2] ** 2).mean(dim=-1)
        stop_pen = 0.8 * stop.mean(dim=-1)
        score = self.sign * self.reward_scale * (1.0 - 4.0 * dx_err - 2.0 * dy_err - yaw_err - stop_pen)
        surv = torch.full((bsz,), 0.98, device=dev, dtype=torch.float32)
        v_h = 0.25 * score
        disc_v_h = (self.gamma ** int(horizon)) * surv * v_h
        zeros_b = torch.zeros((bsz,), device=dev, dtype=torch.float32)
        return {
            "wm_return": score,
            "survival_final": surv,
            "survival_mean": surv,
            "v_h": v_h,
            "discounted_v_h": disc_v_h,
            "total_return": score + disc_v_h,
            "rew_mean": score / float(max(1, int(horizon))),
            "fall_prob": (1.0 - surv).clamp(0.0, 1.0),
            "e_land_xy": torch.full((bsz,), 0.02, device=dev, dtype=torch.float32),
            "e_land_yaw": torch.full((bsz,), 0.03, device=dev, dtype=torch.float32),
            "has_td": torch.ones((bsz,), device=dev, dtype=torch.bool),
            "touchdown_count": torch.ones((bsz,), device=dev, dtype=torch.long),
            "peak_tilt_rad": torch.full((bsz,), self.tilt_rad, device=dev, dtype=torch.float32),
            "max_slip": torch.full((bsz,), 0.01, device=dev, dtype=torch.float32),
            "max_torque_ratio": torch.full((bsz,), 0.45, device=dev, dtype=torch.float32),
            "e_dcm_mean": torch.full((bsz,), 0.04, device=dev, dtype=torch.float32),
            "e_dcm_td": torch.full((bsz,), 0.03, device=dev, dtype=torch.float32),
            "final_queue_len": torch.full((bsz,), 2, device=dev, dtype=torch.long),
            "final_state": sb.state.detach(),
            "final_e_step_priv": sb.e_step_priv.detach(),
            "start_e_step_priv": sb.e_step_priv.detach(),
            "final_sole_l_xy": torch.zeros((bsz, 2), device=dev, dtype=torch.float32),
            "final_sole_r_xy": torch.zeros((bsz, 2), device=dev, dtype=torch.float32),
            "final_sole_l_yaw": zeros_b,
            "final_sole_r_yaw": zeros_b,
            "final_plan": {k: v.detach() for k, v in sb.plan.items()},
        }


def _make_stub_wm_bundle(
    *,
    left_sole_target: torch.Tensor,
    left_yaw_target: torch.Tensor,
    right_sole_target: torch.Tensor,
    right_yaw_target: torch.Tensor,
    per_tick_reward: float = 0.5,
    base_term_logit: float = -3.0,
    v1_vals: torch.Tensor | None = None,
    v2_vals: torch.Tensor | None = None,
    use_real_h1_term: bool = True,
    body_z_height: float = 0.50,
) -> tuple[nn.Module, nn.Module, nn.Module, nn.Module, dict[str, int]]:
    """Build lightweight CPU stub ``(wm, policy, heads, target_critic, counters)`` ``nn.Module``s."""
    from supermimic.envs.mdp.rewards import FOOTSTEP_WALK_REWARD_NAMES
    from supermimic.world_model.heads import AnalyticHeads

    counters = {"fk_calls": 0, "wm_steps": 0}

    class _StubSpec:
        dt = 0.02
        locked_joints: tuple[int, ...] = ()
        cfg = SimpleNamespace(soft_clamp_vel=False)

        @staticmethod
        def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
            return xi

        @staticmethod
        def canonical(s: torch.Tensor) -> torch.Tensor:
            return s

    class _StubHeads(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ankle_indices = (0, 1)
            self.undesirable_body_indices = (2,)
            self.fk = None
            self.reward_cfg = SimpleNamespace(stand_pelvis_z=G1_COM_HEIGHT)
            self.register_buffer("default_joint_pos", torch.zeros(29, dtype=torch.float32))
            self.register_buffer("l_sole", left_sole_target.clone())
            self.register_buffer("l_yaw", left_yaw_target.clone())
            self.register_buffer("r_sole", right_sole_target.clone())
            self.register_buffer("r_yaw", right_yaw_target.clone())
            self.pd = {
                "kp": torch.full((29,), 40.0),
                "kd": torch.full((29,), 2.0),
                "q0": torch.zeros(29),
                "scale": torch.full((29,), 0.25),
                "effort": torch.full((29,), 80.0),
            }

        def robot_bodies(self, s: torch.Tensor) -> dict[str, torch.Tensor]:
            counters["fk_calls"] += 1
            bsz = s.shape[0]
            # Encode step-index shift inside s[:, 0] (0 at t=0, advances with wm.step).
            al_pos, al_quat = _ankle_from_desired_sole(self.l_sole[:bsz], self.l_yaw[:bsz])
            ar_pos, ar_quat = _ankle_from_desired_sole(self.r_sole[:bsz], self.r_yaw[:bsz])
            torso_pos = torch.zeros((bsz, 3), device=s.device, dtype=s.dtype)
            torso_pos[:, 2] = float(body_z_height)
            torso_quat = torch.zeros((bsz, 4), device=s.device, dtype=s.dtype)
            torso_quat[:, 0] = 1.0
            pos = torch.stack([al_pos, ar_pos, torso_pos], dim=1).to(device=s.device, dtype=s.dtype)
            quat = torch.stack([al_quat, ar_quat, torso_quat], dim=1).to(
                device=s.device, dtype=s.dtype
            )
            return {"pos": pos, "quat": quat}

        def footstep_walk_reward(
            self,
            s_next: torch.Tensor,
            a: torch.Tensor,
            a_prev: torch.Tensor,
            bodies: dict[str, torch.Tensor],
            **kwargs: Any,
        ) -> dict[str, torch.Tensor]:
            _ = (a, a_prev, bodies, kwargs)
            bsz = s_next.shape[0]
            zero = torch.zeros((bsz,), device=s_next.device, dtype=s_next.dtype)
            out = dict.fromkeys(FOOTSTEP_WALK_REWARD_NAMES, zero)
            out["total"] = torch.full(
                (bsz,), float(per_tick_reward), device=s_next.device, dtype=s_next.dtype
            )
            return out

        def free_walk_termination_features(
            self, s_next: torch.Tensor, *, stand_pelvis_z: float
        ) -> torch.Tensor:
            _ = stand_pelvis_z
            return torch.zeros((s_next.shape[0], 2), device=s_next.device, dtype=s_next.dtype)

        def footstep_termination_logits(
            self, base_logits: torch.Tensor, bodies: dict[str, torch.Tensor], **kwargs: Any
        ) -> torch.Tensor:
            if use_real_h1_term:
                return AnalyticHeads.footstep_termination_logits(self, base_logits, bodies, **kwargs)
            return base_logits

        def footstep_error_features(
            self, s: torch.Tensor, targets_t: Any, **kwargs: Any
        ) -> torch.Tensor:
            _ = (targets_t, kwargs)
            return torch.zeros(
                (s.shape[0], PRIV_ERR_DIM), device=s.device, dtype=s.dtype
            )

    class _StubTermHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias_param = nn.Parameter(torch.tensor(float(base_term_logit)))

        def forward(self, feat: torch.Tensor) -> torch.Tensor:
            return self.bias_param.expand(feat.shape[0]).to(device=feat.device, dtype=feat.dtype)

    class _StubWM(nn.Module):
        def __init__(self, h_mod: _StubHeads) -> None:
            super().__init__()
            self.cfg = SimpleNamespace(omni_walk=True)
            self.spec = _StubSpec()
            self.heads = h_mod
            self.term_head = _StubTermHead()
            self.dyn_weight = nn.Parameter(torch.zeros(1))
            self.bn = nn.BatchNorm1d(4)
            self.register_buffer("norm_running_scale", torch.ones(4, dtype=torch.float32))

        def step(
            self,
            s: torch.Tensor,
            a: torch.Tensor,
            xi: torch.Tensor,
            prev_action: torch.Tensor | None = None,
            clamp_vel: bool = False,
        ) -> torch.Tensor:
            _ = (a, xi, prev_action, clamp_vel)
            counters["wm_steps"] += 1
            _ = self.bn(s[:, 0:4])
            s_next = s.clone()
            s_next[:, 0] = s_next[:, 0] + 0.005 + 0.0 * self.dyn_weight
            return s_next

    class _StubPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(17, 29, bias=False)
            nn.init.zeros_(self.lin.weight)
            self.register_buffer("obs_scale", torch.ones(93, dtype=torch.float32))

        def forward(self, obs_flat: torch.Tensor, g_step: torch.Tensor) -> torch.Tensor:
            _ = obs_flat
            return self.lin(g_step)

    class _StubTwinCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.zeros(1))
            self.w2 = nn.Parameter(torch.zeros(1))
            v1_buf = torch.tensor([2.0, 5.0]) if v1_vals is None else v1_vals.clone()
            v2_buf = torch.tensor([4.0, 1.5]) if v2_vals is None else v2_vals.clone()
            self.register_buffer("v1_buf", v1_buf.to(dtype=torch.float32))
            self.register_buffer("v2_buf", v2_buf.to(dtype=torch.float32))

        def forward_both(
            self,
            feat: torch.Tensor,
            g_t: torch.Tensor,
            xi_norm: torch.Tensor,
            e_priv: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _ = (g_t, xi_norm, e_priv)
            bsz = feat.shape[0]
            return (
                self.v1_buf[:bsz] + 0.0 * self.w1,
                self.v2_buf[:bsz] + 0.0 * self.w2,
            )

    heads = _StubHeads()
    wm = _StubWM(heads)
    policy = _StubPolicy()
    target_critic = _StubTwinCritic()
    return wm, policy, heads, target_critic, counters


def _make_synthetic_v3_ckpt_dict() -> dict[str, Any]:
    return {
        "iteration": 60000,
        "config": {
            "footstep_walk": True,
            "policy": {"footstep_walk": True, "goal_dim": 17},
            "env": {"footstep_walk": True},
            "critic": {"err_dim": 84},
        },
        "policy": {
            "cmd_scale": torch.ones(17, dtype=torch.float32),
            "net.0.weight": torch.zeros(16, 17, dtype=torch.float32),
        },
        "wm": {
            "dynamics.mlp.net.0.weight": torch.zeros(16, 170, dtype=torch.float32),
            "contact_head.net.0.weight": torch.zeros(2, 16, dtype=torch.float32),
        },
        "critic": {
            "mlp.net.0.weight": torch.zeros(16, V3_CRITIC_IN_DIM, dtype=torch.float32),
            "mlp.net.1.weight": torch.ones(16, dtype=torch.float32),
            "mlp2.net.0.weight": torch.zeros(16, V3_CRITIC_IN_DIM, dtype=torch.float32),
        },
        "target_critic": {
            "mlp.net.0.weight": torch.zeros(16, V3_CRITIC_IN_DIM, dtype=torch.float32),
            "mlp2.net.0.weight": torch.zeros(16, V3_CRITIC_IN_DIM, dtype=torch.float32),
        },
        "footstep_curriculum": {"step_scale": 1.0},
    }


def _make_compact_sampler(
    *,
    use_contact_xi: bool = True,
    seed: int = 0,
    hidden: tuple[int, ...] = (64, 64),
) -> FootstepSamplerNet:
    torch.manual_seed(seed)
    cfg = FootstepSamplerNetCfg(
        use_contact_xi=use_contact_xi,
        trunk_hidden_dims=hidden,
    )
    return FootstepSamplerNet(cfg)


# ---------------------------------------------------------------------------
# 1. Config & Preset Invariants
# ---------------------------------------------------------------------------


def test_rl_cfg_defaults_config_reexport_and_170d_wm_invariant() -> None:
    """FootstepSamplerRLCfg defaults, config.py re-export, and untouched 170-D WM preset."""
    from supermimic.config import FootstepSamplerRLCfg as CfgRLCfg
    from supermimic.config import TrainConfig

    assert CfgRLCfg is FootstepSamplerRLCfg
    assert SAMPLER_RL_SCHEMA_VERSION == 1
    assert PRIV_STATE_DIM == 71
    assert PRIV_XI_DIM == 41
    assert PRIV_ERR_DIM == 84
    assert PRIV_TOTAL_DIM == 196
    assert V3_CRITIC_IN_DIM == 213
    assert len(ROLLOUT_OUTPUT_KEYS) == 26

    tc = TrainConfig()
    rl = tc.footstep_sampler_rl
    assert isinstance(rl, FootstepSamplerRLCfg)
    assert rl == FootstepSamplerRLCfg()
    assert rl.algo == "ppo"
    assert rl.horizon == 36
    assert rl.dt == pytest.approx(0.02)
    assert rl.replan_period_s == pytest.approx(0.08)
    assert rl.replan_period_ticks == 4
    assert rl.priv_dim == 196
    assert rl.gamma == pytest.approx(0.99)
    assert rl.gae_lambda == pytest.approx(0.95)
    assert rl.phi_lock_threshold == pytest.approx(G1_RETARGET_PHI_MAX)
    assert rl.use_landability is True
    assert rl.include_kl_in_reward is False
    assert rl.include_entropy_in_reward is False
    assert rl.kl_stop_mask_mode == "ref_expected"
    assert rl.require_strict_v3 is True
    assert rl.require_sha_match is True

    # Shared 170-D WorldModelCfg and apply_footstep_walk_preset() remain untouched.
    fs_cfg = TrainConfig(footstep_walk=True)
    fs_cfg.apply_footstep_walk_preset()
    assert fs_cfg.world_model.omni_walk is True
    assert fs_cfg.world_model.use_contact_head is True
    assert fs_cfg.world_model.fk_foot_loss_weight == pytest.approx(2.0)
    assert fs_cfg.wm_trainer.window == 12
    assert fs_cfg.policy_trainer.horizon == 36
    assert fs_cfg.env.obs_history == 15
    assert fs_cfg.footstep_sampler_rl == FootstepSamplerRLCfg()

    spec = StateSpec(fs_cfg.world_model.state_spec, device="cpu")
    assert spec.xi_dim == 41
    dyn = DynamicsMLP(
        xi_dim=spec.xi_dim, hidden=(16,), use_prev_action=fs_cfg.world_model.omni_walk
    )
    assert dyn.mlp.net[0].in_features == 170


def test_rl_cfg_post_init_validation() -> None:
    """FootstepSamplerRLCfg.__post_init__ rejects invalid hyperparameters and normalizes strings."""
    assert FootstepSamplerRLCfg(algo="PPO", w_kl_bc=0.0).algo == "ppo"  # type: ignore[arg-type]
    assert FootstepSamplerRLCfg(algo="REINFORCE").algo == "reinforce"  # type: ignore[arg-type]

    invalid_kwargs: list[dict[str, Any]] = [
        {"algo": "sac"},
        {"kl_stop_mask_mode": "invalid"},
        {"horizon": 0},
        {"horizon": -4},
        {"dt": 0.0},
        {"dt": -0.02},
        {"dt": float("nan")},
        {"replan_period_s": 0.0},
        {"ppo_epochs": 0},
        {"num_minibatches": 0},
        {"ppo_clip": 0.0},
        {"value_clip": 0.0},
        {"target_kl": -0.01},
        {"lr_actor": 0.0},
        {"lr_critic": float("inf")},
        {"gamma": -0.1},
        {"gamma": 1.05},
        {"gae_lambda": 1.2},
        {"phi_lock_threshold": -0.05},
        {"phi_lock_threshold": 1.1},
        {"dcbf_alpha": 1.5},
        {"sim_corr_min_top1": 1.1},
        {"sim_corr_min_spearman": -1.5},
        {"sim_corr_min_spearman": 1.5},
        {"w_path_progress": -1.0},
        {"w_kl_bc": -0.1},
        {"w_ent_pi": -0.01},
        {"grad_clip": -0.5},
        {"kl_bc_min": 2.0, "kl_bc_max": 1.0},
        {"kl_bc_adapt_factor": 0.9},
        {"sim_corr_kl_boost": 0.5},
        {"min_eff_modes_warn": 0.8},
        {"log_std_min": 1.0, "log_std_max": 0.5},
        {"log_std_min": float("-inf")},
        {"tanh_eps": 0.0},
        {"tanh_eps": 0.2},
        {"critic_path_conv_kernel": 4},
        {"critic_hidden": (64, 0)},
        {"priv_state_dim": 0},
        {"priv_xi_dim": 0},
        {"priv_err_dim": 0},
        {"sim_corr_interval": 0},
        {"sim_corr_num_samples": 0},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(ValueError):
            FootstepSamplerRLCfg(**kwargs)


def test_tyro_footstep_sampler_rl_and_preset_overrides() -> None:
    """tyro.cli preserves --footstep-sampler-rl.* and --world-model.* ablation overrides."""
    from supermimic.config import TrainConfig

    argv = [
        "--footstep-walk",
        "--footstep-sampler-rl.algo",
        "reinforce",
        "--footstep-sampler-rl.horizon",
        "24",
        "--footstep-sampler-rl.w-kl-bc",
        "0.45",
        "--footstep-sampler-rl.no-use-landability",
        "--world-model.no-use-contact-head",
    ]
    cfg = tyro.cli(TrainConfig, args=argv)
    assert cfg.footstep_walk is True
    assert cfg.footstep_sampler_rl.algo == "reinforce"
    assert cfg.footstep_sampler_rl.horizon == 24
    assert cfg.footstep_sampler_rl.w_kl_bc == pytest.approx(0.45)
    assert cfg.footstep_sampler_rl.use_landability is False
    assert cfg.world_model.use_contact_head is False
    # Non-overridden preset fields remain applied.
    assert cfg.world_model.omni_walk is True
    assert cfg.policy_trainer.horizon == 36
    assert cfg.env.obs_history == 15


# ---------------------------------------------------------------------------
# 2. External K = 4 Closed-Loop Queue SE(2) Re-Anchoring & Rollout
# ---------------------------------------------------------------------------


def test_queue_touchdown_se2_reanchoring_and_detach_vs_open_loop() -> None:
    """Touchdown re-anchors on detached live soles with SE(2) drift, differing from open-loop."""
    from supermimic.envs.footstep_sampler import (
        apply_world_rel_step,
        init_footstep_plan_from_queue,
        step_footstep_plan_queue_closed_loop,
    )

    dt = 0.02
    t1 = 0.40  # 20 ticks
    start_plan = _make_plan_dict(
        2,
        mode=MODE_LEFT_SWING,
        phi=18.0 / 20.0,  # 2 ticks until TD (first tick non-TD, second tick TD)
        t1_dur=t1,
        ground_z=0.02,
    )
    start_plan_copy = {k: v.clone() for k, v in start_plan.items()}

    steps_4 = torch.tensor(
        [
            [
                [0.20, 0.24, 0.05, 0.40],
                [0.24, -0.24, -0.10, 0.36],
                [0.22, 0.24, 0.08, 0.38],
                [0.18, -0.24, 0.00, 0.34],
            ]
        ],
        dtype=torch.float32,
    ).repeat(2, 1, 1)
    stop_4 = torch.zeros((2, 4), dtype=torch.float32)
    fs_left = torch.ones((2,), dtype=torch.bool)

    p_l_init = torch.tensor([[0.18, 0.23, 0.04], [0.19, 0.25, 0.03]], requires_grad=True)
    psi_l_init = torch.tensor([0.04, -0.02], requires_grad=True)
    p_r_init = torch.tensor([[0.01, -0.01, 0.02], [0.02, 0.01, 0.02]], requires_grad=True)
    psi_r_init = torch.tensor([0.01, -0.01], requires_grad=True)

    q_plan = init_footstep_plan_from_queue(
        start_plan,
        steps_4,
        stop_4,
        fs_left,
        p_l_w=p_l_init,
        psi_l_w=psi_l_init,
        p_r_w=p_r_init,
        psi_r_w=psi_r_init,
        dt=dt,
    )
    assert len(q_plan) == 21
    for k, v in q_plan.items():
        assert not v.requires_grad, f"Gradient leaked into q_plan[{k!r}] during init"
    for k, v in start_plan_copy.items():
        assert torch.equal(start_plan[k], v), f"init mutated start_plan[{k!r}]"

    # Tick 1 (non-TD: phi 0.90 -> 0.95): plan poses and queue untouched bit-for-bit.
    q_mid = step_footstep_plan_queue_closed_loop(
        q_plan, p_l_init, psi_l_init, p_r_init, psi_r_init, dt=dt
    )
    for k in (
        "mode",
        "p0_w",
        "psi0_w",
        "p1_w",
        "psi1_w",
        "p2_w",
        "psi2_w",
        "t1_dur",
        "t2_dur",
        "stop_flag_1",
        "stop_flag_2",
        "queue_rel",
        "queue_stop",
        "queue_len",
    ):
        assert torch.equal(q_mid[k], q_plan[k]), f"non-TD tick mutated {k!r}"
    assert torch.allclose(q_mid["phi"], torch.full((2,), 0.95), atol=1e-6)

    # Tick 2 (TD: phi 0.95 -> 1.00): inject SE(2) translation + yaw drift on live landed left sole.
    planned_p1 = q_mid["p1_w"].clone()
    planned_psi1 = q_mid["psi1_w"].clone()
    drift_xy = torch.tensor([[0.07, -0.05], [-0.04, 0.06]], dtype=torch.float32)
    drift_yaw = torch.tensor([0.22, -0.19], dtype=torch.float32)
    p_l_td = torch.stack(
        [
            planned_p1[:, 0] + drift_xy[:, 0],
            planned_p1[:, 1] + drift_xy[:, 1],
            torch.full((2,), 0.09),  # elevated sensor/WM z must preserve ground z
        ],
        dim=-1,
    ).requires_grad_(True)
    psi_l_td = (planned_psi1 + drift_yaw).detach().requires_grad_(True)
    p_r_td = p_r_init.detach().clone().requires_grad_(True)
    psi_r_td = psi_r_init.detach().clone().requires_grad_(True)

    q_td = step_footstep_plan_queue_closed_loop(q_mid, p_l_td, psi_l_td, p_r_td, psi_r_td, dt=dt)
    for k, v in q_td.items():
        assert not v.requires_grad, f"Gradient leaked into q_td[{k!r}] on touchdown"

    assert torch.equal(q_td["mode"], torch.full((2,), MODE_RIGHT_SWING, dtype=torch.long))
    assert torch.equal(q_td["queue_len"], torch.full((2,), 2, dtype=torch.long))
    assert torch.allclose(q_td["phi"], torch.zeros(2), atol=1e-6)
    assert torch.allclose(q_td["p0_w"][:, :2], p_l_td.detach()[:, :2], atol=1e-6)
    assert torch.allclose(q_td["p0_w"][:, 2], planned_p1[:, 2], atol=1e-6)
    assert torch.allclose(q_td["psi0_w"], psi_l_td.detach(), atol=1e-6)

    u2 = q_mid["queue_rel"][:, 0, :]
    exp_p1, exp_psi1 = apply_world_rel_step(
        q_td["p0_w"], q_td["psi0_w"], u2[:, 0], u2[:, 1], torch.zeros(2), u2[:, 2]
    )
    open_p1, open_psi1 = apply_world_rel_step(
        planned_p1, planned_psi1, u2[:, 0], u2[:, 1], torch.zeros(2), u2[:, 2]
    )
    assert torch.allclose(q_td["p1_w"], exp_p1, atol=1e-6)
    assert torch.allclose(q_td["psi1_w"], exp_psi1, atol=1e-6)
    # Must explicitly differ from drifted open-loop pose in both translation and yaw.
    assert float((q_td["p1_w"][:, :2] - open_p1[:, :2]).norm(dim=-1).min().item()) > 0.05
    assert float((q_td["psi1_w"] - open_psi1).abs().min().item()) > 0.15


def test_queue_sequential_consumption_and_exhaustion_holds_ds_stop() -> None:
    """u_1->u_2->u_3->u_4 consume sequentially, enter canonical MODE_DS_STOP, and hold past timer."""
    from supermimic.envs.footstep_sampler import (
        init_footstep_plan_from_queue,
        step_footstep_plan_queue_closed_loop,
    )

    dt = 0.02
    start_plan = _make_plan_dict(1, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.30, ground_z=0.01)
    # Tick counts: 15, 17, 16, 18 (total 66 ticks).
    steps_4 = torch.tensor(
        [
            [
                [0.18, 0.24, 0.00, 0.30],
                [0.20, -0.24, 0.05, 0.34],
                [0.22, 0.24, -0.05, 0.32],
                [0.16, -0.24, 0.02, 0.36],
            ]
        ],
        dtype=torch.float32,
    )
    stop_4 = torch.zeros((1, 4), dtype=torch.float32)
    fs_left = torch.tensor([True])

    p_l = torch.tensor([[0.0, 0.24, 0.01]])
    psi_l = torch.tensor([0.0])
    p_r = torch.tensor([[0.0, 0.0, 0.01]])
    psi_r = torch.tensor([0.0])

    q = init_footstep_plan_from_queue(
        start_plan,
        steps_4,
        stop_4,
        fs_left,
        p_l_w=p_l,
        psi_l_w=psi_l,
        p_r_w=p_r,
        psi_r_w=psi_r,
        dt=dt,
        default_ds_hold_s=0.20,
    )
    assert int(q["mode"].item()) == MODE_LEFT_SWING
    assert int(q["queue_len"].item()) == 3

    expected_transitions = [
        (15, MODE_RIGHT_SWING, 2),
        (17, MODE_LEFT_SWING, 1),
        (16, MODE_RIGHT_SWING, 0),
        (18, MODE_DS_STOP, 0),
    ]
    for n_ticks, exp_mode, exp_qlen in expected_transitions:
        for tick in range(n_ticks):
            is_last = tick == n_ticks - 1
            if is_last:
                # Move active swing foot near planned p1 with tiny live drift.
                if int(q["mode"].item()) == MODE_LEFT_SWING:
                    p_l = q["p1_w"] + torch.tensor([[0.01, -0.005, 0.0]])
                    psi_l = q["psi1_w"] + 0.02
                else:
                    p_r = q["p1_w"] + torch.tensor([[-0.008, 0.006, 0.0]])
                    psi_r = q["psi1_w"] - 0.015
            q = step_footstep_plan_queue_closed_loop(
                q, p_l, psi_l, p_r, psi_r, dt=dt, default_ds_hold_s=0.20
            )
        assert int(q["mode"].item()) == exp_mode
        assert int(q["queue_len"].item()) == exp_qlen
        if exp_mode == MODE_RIGHT_SWING and exp_qlen == 0:
            # Closing fallback lookahead when u_4 is active and queue is empty.
            assert float(q["stop_flag_1"].item()) == pytest.approx(0.0)
            assert float(q["stop_flag_2"].item()) == pytest.approx(1.0)
            assert float(q["t2_dur"].item()) == pytest.approx(0.42, abs=1e-6)

    assert float(q["phi"].item()) == pytest.approx(1.0)
    assert float(q["stop_flag_1"].item()) == pytest.approx(1.0)
    assert float(q["stop_flag_2"].item()) == pytest.approx(1.0)
    assert float(q["ds_hold_rem"].item()) == pytest.approx(0.20, abs=1e-6)
    assert torch.allclose(q["p0_w"][:, :2], p_l[:, :2], atol=1e-6)
    assert torch.allclose(q["p1_w"][:, :2], p_r[:, :2], atol=1e-6)

    # Step well past ds_hold_rem (0.20 s = 10 ticks -> run 40 extra ticks).
    for _ in range(40):
        q = step_footstep_plan_queue_closed_loop(
            q, p_l, psi_l, p_r, psi_r, dt=dt, default_ds_hold_s=0.20
        )
    assert int(q["mode"].item()) == MODE_DS_STOP
    assert int(q["queue_len"].item()) == 0
    assert float(q["ds_hold_rem"].item()) == pytest.approx(0.0)
    assert float(q["phi"].item()) == pytest.approx(1.0)
    assert float(q["stop_flag_1"].item()) == pytest.approx(1.0)

    # Swinging closing stop (stop_4[:, 0] == 1, phi <= 0.65): executes u_1 then enters DS-stop.
    stop_close = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    q_close = init_footstep_plan_from_queue(
        start_plan,
        steps_4,
        stop_close,
        fs_left,
        p_l_w=p_l,
        psi_l_w=psi_l,
        p_r_w=p_r,
        psi_r_w=psi_r,
        dt=dt,
    )
    assert int(q_close["mode"].item()) == MODE_LEFT_SWING
    assert float(q_close["stop_flag_1"].item()) == pytest.approx(1.0)
    assert float(q_close["stop_flag_2"].item()) == pytest.approx(1.0)
    assert torch.allclose(q_close["p2_w"], q_close["p0_w"], atol=1e-6)
    assert float(q_close["t2_dur"].item()) == pytest.approx(G1_STEP_T_MIN, abs=1e-6)
    for _ in range(15):
        q_close = step_footstep_plan_queue_closed_loop(q_close, p_l, psi_l, p_r, psi_r, dt=dt)
    assert int(q_close["mode"].item()) == MODE_DS_STOP
    assert int(q_close["queue_len"].item()) == 0


def test_queue_ds_stop_stay_exit_and_m2_g_step_parity() -> None:
    """DS-stop stay/exit anchoring (right sole for L-exit, left sole for R-exit) & 17-D g_step."""
    from supermimic.envs.footstep_sampler import (
        encode_g_step_torch,
        footstep_plan_to_targets,
        init_footstep_plan_from_queue,
    )

    start_plan = _make_plan_dict(
        3, mode=MODE_DS_STOP, phi=1.0, stop_flag_1=1.0, stop_flag_2=1.0, ground_z=0.0
    )
    p_l = torch.tensor(
        [[0.40, 0.25, 0.0], [0.10, 0.30, 0.0], [-0.20, 0.50, 0.0]], dtype=torch.float32
    )
    psi_l = torch.tensor([0.30, -0.25, 0.45], dtype=torch.float32)
    p_r = torch.tensor(
        [[0.48, 0.02, 0.0], [0.22, 0.05, 0.0], [-0.10, 0.24, 0.0]], dtype=torch.float32
    )
    psi_r = torch.tensor([0.32, -0.18, 0.40], dtype=torch.float32)

    steps_4 = torch.tensor(
        [
            [[0.00, 0.24, 0.00, 0.40], [0.00, -0.24, 0.00, 0.40], [0.0, 0.24, 0.0, 0.40], [0.0, -0.24, 0.0, 0.40]],
            [[0.22, 0.26, 0.12, 0.42], [0.18, -0.22, -0.08, 0.38], [0.20, 0.24, 0.0, 0.40], [0.16, -0.24, 0.0, 0.40]],
            [[0.19, -0.25, -0.14, 0.36], [0.21, 0.23, 0.10, 0.44], [0.18, -0.24, 0.0, 0.40], [0.15, 0.24, 0.0, 0.40]],
        ],
        dtype=torch.float32,
    )
    stop_4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],  # row 0: stay in MODE_DS_STOP
            [0.0, 0.0, 0.0, 1.0],  # row 1: exit -> MODE_LEFT_SWING (right sole anchor)
            [0.0, 1.0, 1.0, 1.0],  # row 2: exit -> MODE_RIGHT_SWING (left sole anchor)
        ],
        dtype=torch.float32,
    )
    fs_left = torch.tensor([True, True, False], dtype=torch.bool)

    q = init_footstep_plan_from_queue(
        start_plan, steps_4, stop_4, fs_left, p_l_w=p_l, psi_l_w=psi_l, p_r_w=p_r, psi_r_w=psi_r
    )
    # Row 0: stay in canonical MODE_DS_STOP.
    assert int(q["mode"][0].item()) == MODE_DS_STOP
    assert int(q["queue_len"][0].item()) == 0
    assert float(q["phi"][0].item()) == pytest.approx(1.0)
    assert torch.allclose(q["p0_w"][0], p_l[0], atol=1e-6)
    assert torch.allclose(q["p1_w"][0], p_r[0], atol=1e-6)

    # Row 1: exit with first_swing_is_left=True -> MODE_LEFT_SWING anchored on RIGHT sole.
    assert int(q["mode"][1].item()) == MODE_LEFT_SWING
    assert int(q["queue_len"][1].item()) == 3
    assert float(q["phi"][1].item()) == pytest.approx(0.0)
    assert torch.allclose(q["p0_w"][1], p_r[1], atol=1e-6)
    assert float(q["psi0_w"][1].item()) == pytest.approx(float(psi_r[1].item()), abs=1e-6)

    # Row 2: exit with first_swing_is_left=False -> MODE_RIGHT_SWING anchored on LEFT sole.
    assert int(q["mode"][2].item()) == MODE_RIGHT_SWING
    assert int(q["queue_len"][2].item()) == 3
    assert float(q["phi"][2].item()) == pytest.approx(0.0)
    assert torch.allclose(q["p0_w"][2], p_l[2], atol=1e-6)
    assert float(q["psi0_w"][2].item()) == pytest.approx(float(psi_l[2].item()), abs=1e-6)

    # Exact 17-D g_step parity vs M2 encode_sampler_mode_to_g_step_torch(..., exit_ds=True).
    targets = footstep_plan_to_targets(q)
    is_l_sw = targets.mode == MODE_LEFT_SWING
    p_st_live = torch.where(is_l_sw.unsqueeze(-1), p_r, p_l)
    psi_st_live = torch.where(is_l_sw, psi_r, psi_l)
    g_queue = encode_g_step_torch(
        mode=targets.mode,
        p_stance_w=p_st_live,
        psi_stance_w=psi_st_live,
        p1_w=targets.p1_w,
        psi1_w=targets.psi1_w,
        phi=targets.phi,
        t_rem=targets.t_rem,
        p2_w=targets.p2_w,
        psi2_w=targets.psi2_w,
        stop_flag_2=targets.stop_flag_2,
        dz1_override=targets.p1_w[:, 2] - targets.p0_w[:, 2],
    )
    assert g_queue.shape == (3, 17)

    # Build M2 6-D step tensor [dx, dy, cos(dpsi), sin(dpsi), T_k, stop_k] for exit rows 1 & 2.
    steps_exit = steps_4[1:]
    stop_exit = stop_4[1:]
    steps_se2 = torch.stack(
        [
            steps_exit[:, :, 0],
            steps_exit[:, :, 1],
            torch.cos(steps_exit[:, :, 2]),
            torch.sin(steps_exit[:, :, 2]),
            steps_exit[:, :, 3],
            stop_exit,
        ],
        dim=-1,
    )
    obs_ds = _make_obs_state(2, mode=MODE_DS_STOP, phi=1.0, seed=5)
    g_m2 = encode_sampler_mode_to_g_step_torch(steps_se2, obs_ds, exit_ds=True)
    assert torch.allclose(g_queue[1:], g_m2, atol=1e-6), (
        f"max diff={(g_queue[1:] - g_m2).abs().max().item():.3e}"
    )


def test_queue_phi_lock_zero_drift_quantization_b4_and_variants() -> None:
    """phi > 0.65 hard lock (0.0 diff), T_k quantization, B4 fuzz, 5-D, relative=False, K=1."""
    from supermimic.envs.footstep_sampler import (
        _project_queue_step_b4,
        apply_world_rel_step,
        init_footstep_plan_from_queue,
        quantize_step_duration_torch,
        step_footstep_plan_queue_closed_loop,
    )

    # 1) phi > 0.65 exact zero drift (including off-grid t1_dur = 0.43 and both stop_flag_1 values).
    start_plan = _make_plan_dict(
        3,
        mode=[MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_LEFT_SWING],
        phi=[0.66, 0.85, 0.72],
        t1_dur=[0.43, 0.39, 0.47],
        stop_flag_1=[0.0, 0.0, 1.0],
        dx1=0.17,
        dpsi1=0.09,
        psi0=0.35,
    )
    start_plan["retarget_done"] = torch.tensor([True, False, True])

    wild_steps = torch.tensor(
        [
            [[0.39, 0.36, 0.45, 0.30], [0.21, -0.25, -0.10, 0.36], [0.18, 0.24, 0.04, 0.38], [0.15, -0.24, 0.0, 0.40]],
            [[-0.25, -0.35, -0.45, 0.54], [0.22, 0.25, 0.12, 0.34], [0.19, -0.24, -0.05, 0.36], [0.14, 0.24, 0.0, 0.42]],
            [[0.30, 0.32, 0.20, 0.30], [0.24, -0.22, 0.00, 0.40], [0.20, 0.24, 0.0, 0.40], [0.20, -0.24, 0.0, 0.40]],
        ],
        dtype=torch.float32,
    )
    wild_stop = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],  # tries to override locked stop_flag_1=0 -> must stay 0!
            [1.0, 0.0, 1.0, 1.0],  # tries to override locked stop_flag_1=0 -> must stay 0!
            [0.0, 0.0, 0.0, 0.0],  # tries to override locked stop_flag_1=1 -> must force tail to 1!
        ],
        dtype=torch.float32,
    )
    zeros3 = torch.zeros((3, 3))
    zeros1 = torch.zeros((3,))
    q_lock = init_footstep_plan_from_queue(
        start_plan,
        wild_steps,
        wild_stop,
        torch.tensor([True, False, True]),
        p_l_w=zeros3,
        psi_l_w=zeros1,
        p_r_w=zeros3,
        psi_r_w=zeros1,
    )
    for key in ("p0_w", "psi0_w", "p1_w", "psi1_w", "t1_dur", "stop_flag_1", "phi", "retarget_done"):
        diff = (q_lock[key].float() - start_plan[key].float()).abs().max().item()
        assert diff == 0.0, f"phi > 0.65 drifted on {key!r}: max_diff={diff}"

    # Unlocked tail u_2..u_4 updated relative to locked (p1_w, psi1_w) for rows 0 & 1.
    exp_p2_0, exp_psi2_0 = apply_world_rel_step(
        start_plan["p1_w"][:2],
        start_plan["psi1_w"][:2],
        wild_steps[:2, 1, 0],
        wild_steps[:2, 1, 1],
        torch.zeros(2),
        wild_steps[:2, 1, 2],
    )
    assert torch.allclose(q_lock["p2_w"][:2], exp_p2_0, atol=1e-6)
    assert torch.allclose(q_lock["psi2_w"][:2], exp_psi2_0, atol=1e-6)
    # Row 2 had locked stop_flag_1 == 1 -> tail forced to stop & canonical p2_w == p0_w.
    assert torch.all(q_lock["queue_stop"][2] == 1.0)
    assert torch.allclose(q_lock["p2_w"][2], start_plan["p0_w"][2], atol=1e-6)
    assert float(q_lock["t2_dur"][2].item()) == pytest.approx(G1_STEP_T_MIN, abs=1e-6)

    # 2) T_k quantization bit-exact with M2 & exact tick TD across N = 15..27.
    t_grid = torch.linspace(0.05, 0.90, 500, dtype=torch.float32)
    tq_env = quantize_step_duration_torch(t_grid, dt=0.02)
    tq_m2 = m2_quantize_step_duration_torch(t_grid, dt=0.02)
    assert torch.equal(tq_env, tq_m2)
    ticks = torch.round(tq_env.double() / 0.02).long()
    assert int(ticks.min().item()) == 15
    assert int(ticks.max().item()) == 27
    assert float(tq_env.min().item()) == pytest.approx(0.30, abs=1e-7)
    assert float(tq_env.max().item()) == pytest.approx(0.54, abs=1e-7)
    for n_tick in range(15, 28):
        dur = n_tick * 0.02
        sp = _make_plan_dict(1, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=dur)
        st = torch.tensor([[[0.15, 0.24, 0.0, dur]]], dtype=torch.float32)
        qp = init_footstep_plan_from_queue(
            sp, st, torch.ones((1, 1)), torch.tensor([True]),
            p_l_w=torch.zeros((1, 3)), psi_l_w=torch.zeros(1),
            p_r_w=torch.zeros((1, 3)), psi_r_w=torch.zeros(1),
            dt=0.02,
        )
        for _ in range(n_tick - 1):
            qp = step_footstep_plan_queue_closed_loop(
                qp, torch.zeros((1, 3)), torch.zeros(1), torch.zeros((1, 3)), torch.zeros(1), dt=0.02
            )
            assert int(qp["mode"].item()) == MODE_LEFT_SWING
        qp = step_footstep_plan_queue_closed_loop(
            qp, torch.zeros((1, 3)), torch.zeros(1), torch.zeros((1, 3)), torch.zeros(1), dt=0.02
        )
        assert int(qp["mode"].item()) == MODE_DS_STOP

    # 3) B4 bidirectional 0.15 m anti-crossover + asymmetric dpsi + 1.35 ellipsoid feasibility.
    gen = torch.Generator().manual_seed(2026)
    n_fuzz = 2000
    dx_raw = (torch.rand(n_fuzz, generator=gen) * 1.6) - 0.8
    dy_raw = (torch.rand(n_fuzz, generator=gen) * 1.2) - 0.6
    dpsi_raw = (torch.rand(n_fuzz, generator=gen) * 2.4) - 1.2
    sy = torch.where(torch.arange(n_fuzz) % 2 == 0, 1.0, -1.0)
    dx_p, dy_p, dpsi_p = _project_queue_step_b4(dx_raw, dy_raw, dpsi_raw, sy)
    legal = check_step_kinematics_batch_np(
        dx_p.numpy(), dy_p.numpy(), dpsi_p.numpy(), sy.numpy()
    )
    assert bool(np.all(legal)), f"Illegal projected steps: {int((~legal).sum())} / {n_fuzz}"

    # 4) Input shape variants: (B, 4, 5) cos/sin == (B, 4, 4), relative=False, and K=1.
    sp2 = _make_plan_dict(2, mode=MODE_LEFT_SWING, phi=0.20, t1_dur=0.40, p0_xy=(0.5, -0.3), psi0=0.4)
    st4 = torch.tensor(
        [[[0.20, 0.24, 0.10, 0.40], [0.18, -0.24, -0.08, 0.36], [0.16, 0.24, 0.05, 0.38], [0.12, -0.24, 0.0, 0.34]]]
    ).repeat(2, 1, 1)
    st5 = torch.stack(
        [st4[..., 0], st4[..., 1], torch.cos(st4[..., 2]), torch.sin(st4[..., 2]), st4[..., 3]],
        dim=-1,
    )
    z3, z1 = torch.zeros((2, 3)), torch.zeros(2)
    q4 = init_footstep_plan_from_queue(
        sp2, st4, torch.zeros((2, 4)), torch.ones(2, dtype=torch.bool),
        p_l_w=z3, psi_l_w=z1, p_r_w=z3, psi_r_w=z1, relative=True,
    )
    q5 = init_footstep_plan_from_queue(
        sp2, st5, torch.zeros((2, 4)), torch.ones(2, dtype=torch.bool),
        p_l_w=z3, psi_l_w=z1, p_r_w=z3, psi_r_w=z1, relative=True,
    )
    for k in ("p1_w", "psi1_w", "p2_w", "psi2_w", "queue_rel"):
        assert torch.allclose(q4[k], q5[k], atol=1e-6)

    # Convert st4 to world coordinates and verify relative=False matches relative=True.
    world_steps = []
    cur_p, cur_psi = sp2["p0_w"], sp2["psi0_w"]
    for k_idx in range(4):
        np_k, npsi_k = apply_world_rel_step(
            cur_p, cur_psi, st4[:, k_idx, 0], st4[:, k_idx, 1], torch.zeros(2), st4[:, k_idx, 2]
        )
        world_steps.append(torch.stack([np_k[:, 0], np_k[:, 1], npsi_k, st4[:, k_idx, 3]], dim=-1))
        cur_p, cur_psi = np_k, npsi_k
    q_world = init_footstep_plan_from_queue(
        sp2, torch.stack(world_steps, dim=1), torch.zeros((2, 4)), torch.ones(2, dtype=torch.bool),
        p_l_w=z3, psi_l_w=z1, p_r_w=z3, psi_r_w=z1, relative=False,
    )
    assert torch.allclose(q_world["p1_w"], q4["p1_w"], atol=1e-5)
    assert torch.allclose(q_world["p2_w"], q4["p2_w"], atol=1e-5)
    assert torch.allclose(q_world["queue_rel"], q4["queue_rel"], atol=1e-5)

    # K = 1 queue yields queue_len = 0 and symmetric closing lookahead.
    qk1 = init_footstep_plan_from_queue(
        sp2, st4[:, :1, :], torch.zeros((2, 1)), torch.ones(2, dtype=torch.bool),
        p_l_w=z3, psi_l_w=z1, p_r_w=z3, psi_r_w=z1,
    )
    assert torch.equal(qk1["queue_len"], torch.zeros(2, dtype=torch.long))
    assert torch.all(qk1["stop_flag_2"] == 1.0)


def test_rollout_footstep_queue_closed_loop_stub_wm_and_backend_dispatch() -> None:
    """End-to-end rollout_footstep_queue_closed_loop, H1 term, WorldModelRolloutBackend & dispatch."""
    from supermimic.imagination.rollout import rollout_footstep_queue_closed_loop

    bsz = 2
    horizon = 6
    gamma = 0.95
    dt = 0.02
    rew_tick = 0.4
    base_logit = -2.5

    # Row 0: lands at planned p1 + small SE(2) drift (0.04, -0.03), dyaw=0.10.
    # Row 1: lands with exact zero drift -> later compared against drifted variant.
    start_plan = _make_plan_dict(
        bsz, mode=MODE_LEFT_SWING, phi=18.0 / 20.0, t1_dur=0.40, dx1=0.20, dpsi1=0.0
    )
    steps_4 = torch.tensor(
        [
            [
                [0.20, 0.24, 0.00, 0.40],
                [0.22, -0.24, 0.00, 0.40],
                [0.20, 0.24, 0.00, 0.40],
                [0.18, -0.24, 0.00, 0.40],
            ]
        ],
        dtype=torch.float32,
    ).repeat(bsz, 1, 1)
    stop_4 = torch.zeros((bsz, 4), dtype=torch.float32)
    fs_left = torch.ones((bsz,), dtype=torch.bool)

    l_sole_clean = torch.tensor([[0.20, 0.24, 0.0], [0.20, 0.24, 0.0]])
    l_yaw_clean = torch.tensor([0.0, 0.0])
    l_sole_drift = torch.tensor([[0.24, 0.21, 0.0], [0.20, 0.24, 0.0]])
    l_yaw_drift = torch.tensor([0.12, 0.0])
    r_sole = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    r_yaw = torch.tensor([0.0, 0.0])

    v1 = torch.tensor([3.0, 7.0])
    v2 = torch.tensor([6.0, 2.5])  # min(v1, v2) == [3.0, 2.5]

    wm_d, pol_d, heads_d, tc_d, cnt_d = _make_stub_wm_bundle(
        left_sole_target=l_sole_drift,
        left_yaw_target=l_yaw_drift,
        right_sole_target=r_sole,
        right_yaw_target=r_yaw,
        per_tick_reward=rew_tick,
        base_term_logit=base_logit,
        v1_vals=v1,
        v2_vals=v2,
        use_real_h1_term=False,
    )
    wm_c, pol_c, heads_c, tc_c, _ = _make_stub_wm_bundle(
        left_sole_target=l_sole_clean,
        left_yaw_target=l_yaw_clean,
        right_sole_target=r_sole,
        right_yaw_target=r_yaw,
        per_tick_reward=rew_tick,
        base_term_logit=base_logit,
        v1_vals=v1,
        v2_vals=v2,
        use_real_h1_term=False,
    )

    start_state = torch.zeros((bsz, PRIV_STATE_DIM), dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        start_state[:, 2] = G1_COM_HEIGHT
        start_state[:, 3] = 1.0
    obs_hist = torch.zeros((bsz, 2 * 93), dtype=torch.float32)
    prev_action = torch.zeros((bsz, 29), dtype=torch.float32)
    xi = torch.zeros((bsz, PRIV_XI_DIM), dtype=torch.float32)

    out_d = rollout_footstep_queue_closed_loop(
        wm_d, pol_d, heads_d, tc_d, start_state, obs_hist, prev_action, xi,
        start_plan, steps_4, stop_4, fs_left,
        horizon=horizon, gamma=gamma, dt=dt, return_trajectories=True,
    )
    out_c = rollout_footstep_queue_closed_loop(
        wm_c, pol_c, heads_c, tc_c, start_state.detach(), obs_hist, prev_action, xi,
        start_plan, steps_4, stop_4, fs_left,
        horizon=horizon, gamma=gamma, dt=dt, return_trajectories=True,
    )

    assert cnt_d["fk_calls"] == 1 + horizon
    assert cnt_d["wm_steps"] == horizon
    for k in ROLLOUT_OUTPUT_KEYS:
        assert k in out_d, f"Missing rollout key {k!r}"
    for tk in (
        "step_rewards",
        "step_survival",
        "step_modes",
        "step_phis",
        "step_sole_l_xy",
        "step_sole_r_xy",
        "step_p1_xy",
    ):
        assert tk in out_d, f"Missing trajectory key {tk!r}"
    assert out_d["step_rewards"].shape == (horizon, bsz)
    assert out_d["step_sole_l_xy"].shape == (horizon + 1, bsz, 2)
    assert not out_d["wm_return"].requires_grad
    assert not out_d["total_return"].requires_grad

    # Exact min(v1, v2) twin target_critic truncation.
    exp_vh = torch.minimum(v1, v2)
    assert torch.allclose(out_d["v_h"], exp_vh, atol=1e-6)

    # Exact discounted survival sum: sum_{t=0}^{H-1} gamma^t c_t r_{t+1} + gamma^H c_H V_H.
    d_prob = 1.0 / (1.0 + math.exp(-base_logit))
    c_val = 1.0
    exp_ret = 0.0
    for t in range(horizon):
        exp_ret += (gamma**t) * c_val * rew_tick
        c_val *= 1.0 - d_prob
    exp_disc_vh = (gamma**horizon) * c_val * exp_vh
    assert torch.allclose(out_d["survival_final"], torch.full((bsz,), c_val), atol=1e-6)
    assert torch.allclose(out_d["wm_return"], torch.full((bsz,), exp_ret), atol=1e-6)
    assert torch.allclose(out_d["discounted_v_h"], exp_disc_vh, atol=1e-6)
    assert torch.allclose(out_d["total_return"], out_d["wm_return"] + exp_disc_vh, atol=1e-6)

    # Exact pre-pop touchdown error accuracy (TD occurs on tick 2: phi 0.95 -> 1.00).
    assert torch.equal(out_d["has_td"], torch.tensor([True, True]))
    assert torch.equal(out_d["touchdown_count"], torch.tensor([1, 1], dtype=torch.long))
    assert float(out_d["e_land_xy"][0].item()) == pytest.approx(math.hypot(0.04, -0.03), abs=1e-5)
    assert float(out_d["e_land_yaw"][0].item()) == pytest.approx(0.12, abs=1e-5)
    assert float(out_d["e_land_xy"][1].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(out_d["e_land_yaw"][1].item()) == pytest.approx(0.0, abs=1e-6)

    # Closed-loop sole feedback changes future p1_w on drifted row 0, unchanged on clean row 1.
    assert float((out_d["step_p1_xy"][-1, 0] - out_c["step_p1_xy"][-1, 0]).norm().item()) > 0.05
    assert torch.allclose(out_d["step_p1_xy"][-1, 1], out_c["step_p1_xy"][-1, 1], atol=1e-6)

    # H1 termination integration: row 0 with huge TD miss (0.50 m > 0.30 m) collapses survival.
    l_sole_miss = torch.tensor([[0.70, 0.24, 0.0], [0.20, 0.24, 0.0]])
    wm_h1, pol_h1, heads_h1, tc_h1, _ = _make_stub_wm_bundle(
        left_sole_target=l_sole_miss,
        left_yaw_target=l_yaw_clean,
        right_sole_target=r_sole,
        right_yaw_target=r_yaw,
        per_tick_reward=rew_tick,
        base_term_logit=-5.0,
        use_real_h1_term=True,
    )
    out_h1 = rollout_footstep_queue_closed_loop(
        wm_h1, pol_h1, heads_h1, tc_h1, start_state.detach(), obs_hist, prev_action, xi,
        start_plan, steps_4, stop_4, fs_left, horizon=4, gamma=gamma, dt=dt,
    )
    assert float(out_h1["survival_final"][0].item()) < 0.01
    assert float(out_h1["survival_final"][1].item()) > 0.95

    # Integration with WorldModelRolloutBackend (real lazy import) & evaluate_footstep_candidates.
    sb = _make_start_batch(bsz, mode=MODE_LEFT_SWING, phi=18.0 / 20.0, active_t1=0.40, hist_len=2)
    sb.plan = start_plan
    p4 = Plan4Step(steps_4=steps_4, stop_4=stop_4, first_swing_is_left=fs_left)
    wm_backend = WorldModelRolloutBackend(wm_d, pol_d, heads_d, tc_d, gamma=gamma, dt=dt)
    sim_backend = RealSimRolloutBackend(
        sim_step_fn=lambda batch, plan, horizon: {"sim_return": torch.zeros(batch.batch_size)},
        gamma=gamma,
        dt=dt,
    )
    res_wm = evaluate_footstep_candidates(sb, p4, horizon=4, backend="wm", wm_backend=wm_backend)
    res_sim = evaluate_footstep_candidates(sb, p4, horizon=4, backend="sim", sim_backend=sim_backend)
    res_rsim = evaluate_footstep_candidates(
        sb, p4, horizon=4, backend="real_sim", sim_backend=sim_backend
    )
    assert set(ROLLOUT_OUTPUT_KEYS).issubset(res_wm.keys())
    assert set(ROLLOUT_OUTPUT_KEYS).issubset(res_sim.keys())
    assert set(res_sim.keys()) == set(res_rsim.keys())
    assert torch.allclose(res_wm["v_h"], exp_vh, atol=1e-6)
    with pytest.raises(ValueError):
        evaluate_footstep_candidates(sb, p4, horizon=4, backend="unknown")


# ---------------------------------------------------------------------------
# 3. Structured Hybrid Action Distribution, log_prob, Entropy & KL-to-BC
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_tanh_jac", [True, False])
@pytest.mark.parametrize("deterministic", [False, True])
def test_hybrid_action_sample_eval_log_prob_exact_match(
    use_tanh_jac: bool, deterministic: bool
) -> None:
    """sample_hybrid_action and evaluate_hybrid_action match exactly across modes & locks."""
    gen = torch.Generator().manual_seed(42)
    modes = torch.tensor(
        [MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP, MODE_LEFT_SWING, MODE_DS_STOP, MODE_RIGHT_SWING]
    )
    phis = torch.tensor([0.15, 0.72, 1.0, 0.80, 1.0, 0.40])
    obs = _make_obs_state(6, mode=modes, phi=phis, seed=9)
    raw = 0.5 * torch.randn((6, SAMPLER_RAW_OUTPUT_DIM), generator=gen)
    cfg = FootstepSamplerRLCfg(use_tanh_jacobian=use_tanh_jac)

    sample = sample_hybrid_action(
        raw, obs, deterministic=deterministic, cfg=cfg, active_u1_t_dur=0.42,
        active_stop_1=torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        generator=torch.Generator().manual_seed(77),
    )
    ev = evaluate_hybrid_action(raw, obs, sample, cfg=cfg, phi=sample.phi)

    assert torch.allclose(sample.log_prob, ev.log_prob, atol=1e-6)
    assert torch.allclose(sample.log_prob_pi, ev.log_prob_pi, atol=1e-6)
    assert torch.allclose(sample.log_prob_cont, ev.log_prob_cont, atol=1e-6)
    assert torch.allclose(sample.log_prob_stop, ev.log_prob_stop, atol=1e-6)
    assert torch.allclose(sample.log_prob_first_swing, ev.log_prob_first_swing, atol=1e-6)
    assert torch.allclose(sample.ent_pi, ev.ent_pi, atol=1e-6)
    assert torch.allclose(sample.ent_cont, ev.ent_cont, atol=1e-6)
    assert torch.allclose(sample.ent_stop, ev.ent_stop, atol=1e-6)
    assert torch.allclose(sample.ent_first_swing, ev.ent_first_swing, atol=1e-6)
    assert torch.all(torch.isfinite(sample.log_prob))


def test_tanh_jacobian_delta_matches_analytical_formula() -> None:
    """use_tanh_jacobian=True subtracts exact smoothed log(sech^2(z)) over active cont_mask."""
    gen = torch.Generator().manual_seed(13)
    obs = _make_obs_state(4, mode=MODE_LEFT_SWING, phi=0.25, seed=13)
    raw = 0.4 * torch.randn((4, SAMPLER_RAW_OUTPUT_DIM), generator=gen)
    cfg_jac = FootstepSamplerRLCfg(use_tanh_jacobian=True, tanh_eps=1e-6)
    cfg_no = FootstepSamplerRLCfg(use_tanh_jacobian=False, tanh_eps=1e-6)

    samp = sample_hybrid_action(
        raw, obs, cfg=cfg_jac, generator=torch.Generator().manual_seed(14)
    )
    ev_no = evaluate_hybrid_action(raw, obs, samp, cfg=cfg_no, phi=samp.phi)
    z = samp.z
    log_sech2 = 2.0 * (math.log(2.0) - z - F.softplus(-2.0 * z))
    log_det = torch.logaddexp(log_sech2, z.new_tensor(math.log(1e-6))).sum(dim=-1)
    expected_delta = (log_det * samp.cont_mask).sum(dim=-1)
    assert torch.allclose(ev_no.log_prob_cont - samp.log_prob_cont, expected_delta, atol=1e-6)


@pytest.mark.parametrize("stop_mask_mode", ["ref_expected", "actor_expected", "none"])
def test_kl_to_bc_identity_zero_and_branch_positivity(stop_mask_mode: str) -> None:
    """Exact KL(p || p) == 0.0 and strictly positive branch KLs under perturbations."""
    gen = torch.Generator().manual_seed(31)
    modes = torch.tensor([MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP, MODE_DS_STOP])
    phis = torch.tensor([0.20, 0.75, 1.0, 1.0])
    obs = _make_obs_state(4, mode=modes, phi=phis, seed=31)
    raw = 0.4 * torch.randn((4, SAMPLER_RAW_OUTPUT_DIM), generator=gen)

    kl_same = compute_kl_to_bc(raw, raw.clone(), obs, stop_mask_mode=stop_mask_mode)  # type: ignore[arg-type]
    for k, v in kl_same.items():
        assert torch.all(v == 0.0), f"{stop_mask_mode}: KL(p||p)[{k!r}] != 0 ({v})"

    # Perturb entire raw output: all terms >= 0 and total > 0.
    raw_pert = raw + 0.3 * torch.randn((4, SAMPLER_RAW_OUTPUT_DIM), generator=gen)
    kl_p = compute_kl_to_bc(raw_pert, raw, obs, stop_mask_mode=stop_mask_mode)  # type: ignore[arg-type]
    for k, v in kl_p.items():
        assert torch.all(torch.isfinite(v))
        assert torch.all(v >= 0.0), f"Negative KL in {k!r}: {v}"
    assert torch.all(kl_p["kl_pi"] > 0.0)
    assert torch.all(kl_p["kl_cont"] > 0.0)
    assert torch.all(kl_p["kl_stop"] > 0.0)
    # first_swing strictly 0 on swing rows (0, 1) and > 0 on DS-stop rows (2, 3).
    assert torch.all(kl_p["kl_first_swing"][:2] == 0.0)
    assert torch.all(kl_p["kl_first_swing"][2:] > 0.0)

    with pytest.raises(ValueError):
        compute_kl_to_bc(raw, raw, obs, stop_mask_mode="bogus")  # type: ignore[arg-type]


def test_hybrid_action_phi_lock_and_first_swing_exact_zero_gradients() -> None:
    """phi > 0.65 gives exact zero grad to k=0 cont/stop; first_swing active only in DS-stop."""
    gen = torch.Generator().manual_seed(55)
    obs_lock = _make_obs_state(2, mode=torch.tensor([MODE_LEFT_SWING, MODE_RIGHT_SWING]), phi=0.72, seed=55)
    base_raw = 0.25 * torch.randn((2, SAMPLER_RAW_OUTPUT_DIM), generator=gen)
    ref_raw = base_raw + 0.25 * torch.randn((2, SAMPLER_RAW_OUTPUT_DIM), generator=gen)

    action = {
        "mode_idx": torch.tensor([0, 1], dtype=torch.long),
        "z": 0.2 * torch.randn((2, SAMPLER_HORIZON_STEPS, 4), generator=gen),
        "stop_mono": torch.zeros((2, SAMPLER_HORIZON_STEPS), dtype=torch.float32),
        "first_swing_is_left": torch.tensor([True, False]),
    }

    # Check log_prob, ent_cont, ent_stop, and kl_total across all 3 stop_mask_modes.
    for target_name in ("log_prob", "ent_cont", "ent_stop", "kl_ref", "kl_act", "kl_none"):
        raw = base_raw.clone().detach().requires_grad_(True)
        ev = evaluate_hybrid_action(raw, obs_lock, action)
        if target_name == "log_prob":
            loss = ev.log_prob.sum()
        elif target_name == "ent_cont":
            loss = ev.ent_cont.sum()
        elif target_name == "ent_stop":
            loss = ev.ent_stop.sum()
        elif target_name == "kl_ref":
            loss = compute_kl_to_bc(raw, ref_raw, obs_lock, stop_mask_mode="ref_expected")["kl_total"].sum()
        elif target_name == "kl_act":
            loss = compute_kl_to_bc(raw, ref_raw, obs_lock, stop_mask_mode="actor_expected")["kl_total"].sum()
        else:
            loss = compute_kl_to_bc(raw, ref_raw, obs_lock, stop_mask_mode="none")["kl_total"].sum()
        loss.backward()
        assert raw.grad is not None
        g = decode_sampler_dist_params(raw.grad, log_std_min=-1e9, log_std_max=1e9)
        assert float(g.mu[:, :, 0, :].abs().max().item()) == 0.0, f"{target_name}: k=0 mu grad != 0"
        assert float(g.log_std[:, :, 0, :].abs().max().item()) == 0.0, f"{target_name}: k=0 log_std grad != 0"
        assert float(g.stop_logits[:, :, 0].abs().max().item()) == 0.0, f"{target_name}: k=0 stop grad != 0"
        assert float(g.first_swing_logit.abs().max().item()) == 0.0, f"{target_name}: swing fs grad != 0"
        # k = 1..3 remain active for the relevant branch.
        if target_name in ("log_prob", "ent_cont", "kl_ref", "kl_act", "kl_none"):
            assert float(g.log_std[:, :, 1:, :].abs().max().item()) > 0.0
        if target_name in ("log_prob", "ent_stop", "kl_ref", "kl_act", "kl_none"):
            assert float(g.stop_logits[:, :, 1:].abs().max().item()) > 0.0

    # MODE_DS_STOP gives non-zero gradient to first_swing_logit (vs exact 0.0 during swing).
    obs_mix = _make_obs_state(3, mode=torch.tensor([MODE_DS_STOP, MODE_LEFT_SWING, MODE_RIGHT_SWING]), phi=torch.tensor([1.0, 0.2, 0.2]))
    raw_m = (0.3 * torch.randn((3, SAMPLER_RAW_OUTPUT_DIM), generator=gen)).requires_grad_(True)
    ref_m = raw_m.detach() + 0.4
    act_m = {
        "mode_idx": torch.zeros(3, dtype=torch.long),
        "z": torch.zeros((3, 4, 4)),
        "stop_mono": torch.zeros((3, 4)),
        "first_swing_is_left": torch.tensor([True, True, False]),
    }
    ev_m = evaluate_hybrid_action(raw_m, obs_mix, act_m)
    kl_m = compute_kl_to_bc(raw_m, ref_m, obs_mix)
    (ev_m.log_prob + ev_m.ent_first_swing + kl_m["kl_first_swing"]).sum().backward()
    assert raw_m.grad is not None
    fs_grad = raw_m.grad[:, -1]
    assert float(fs_grad[0].abs().item()) > 0.0
    assert float(fs_grad[1].abs().item()) == 0.0
    assert float(fs_grad[2].abs().item()) == 0.0


def test_monotone_stop_masking_and_exact_discrete_normalization() -> None:
    """Post-first-stop exact zero grad, DS stay vs swing closing stop, and stop_4 sums to 1.0."""
    gen = torch.Generator().manual_seed(66)
    base_raw = 0.4 * torch.randn((3, SAMPLER_RAW_OUTPUT_DIM), generator=gen)
    obs = _make_obs_state(
        3,
        mode=torch.tensor([MODE_LEFT_SWING, MODE_DS_STOP, MODE_LEFT_SWING]),
        phi=torch.tensor([0.20, 1.0, 0.20]),
    )
    stop_mono = torch.tensor(
        [
            [0.0, 1.0, 1.0, 1.0],  # row 0: swing stopping at k=1 -> j in {2,3} masked
            [1.0, 1.0, 1.0, 1.0],  # row 1: DS-stop staying stopped -> cont k>=0 masked, stop_0 active
            [1.0, 1.0, 1.0, 1.0],  # row 2: swing closing stop -> cont k=0 active, k>=1 masked
        ],
        dtype=torch.float32,
    )
    raw = base_raw.clone().requires_grad_(True)
    ev = evaluate_hybrid_action(
        raw,
        obs,
        {
            "mode_idx": torch.zeros(3, dtype=torch.long),
            "z": 0.25 * torch.randn((3, 4, 4), generator=gen),
            "stop_mono": stop_mono,
            "first_swing_is_left": torch.tensor([True, True, True]),
        },
    )
    assert torch.equal(ev.cont_mask[0], torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert torch.equal(ev.stop_mask[0], torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert torch.equal(ev.cont_mask[1], torch.tensor([0.0, 0.0, 0.0, 0.0]))
    assert torch.equal(ev.stop_mask[1], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.equal(ev.cont_mask[2], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.equal(ev.stop_mask[2], torch.tensor([1.0, 0.0, 0.0, 0.0]))

    (ev.log_prob + ev.ent_cont + ev.ent_stop).sum().backward()
    assert raw.grad is not None
    g = decode_sampler_dist_params(raw.grad, log_std_min=-1e9, log_std_max=1e9)
    # Row 0: k=0,1 active; k=2,3 exact zero.
    assert float(g.mu[0, 0, :2].abs().min().item()) > 0.0
    assert float(g.mu[0, 0, 2:].abs().max().item()) == 0.0
    assert float(g.stop_logits[0, 0, 2:].abs().max().item()) == 0.0
    # Row 1: DS-stop stay -> all continuous exact zero, stop_0 active, stop_{1..3} exact zero.
    assert float(g.mu[1, 0, :].abs().max().item()) == 0.0
    assert float(g.log_std[1, 0, :].abs().max().item()) == 0.0
    assert float(g.stop_logits[1, 0, 0].abs().item()) > 0.0
    assert float(g.stop_logits[1, 0, 1:].abs().max().item()) == 0.0
    # Row 2: swing closing stop -> cont k=0 active, cont k>=1 exact zero.
    assert float(g.mu[2, 0, 0].abs().min().item()) > 0.0
    assert float(g.mu[2, 0, 1:].abs().max().item()) == 0.0
    assert float(g.stop_logits[2, 0, 1:].abs().max().item()) == 0.0

    # Exact discrete normalization: all K+1 = 5 monotone stop_4 outcomes sum to 1.0.
    monotone_seqs = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    raw_u = torch.randn((4, SAMPLER_RAW_OUTPUT_DIM), generator=gen)
    obs_u = _make_obs_state(4, mode=MODE_LEFT_SWING, phi=0.25)
    prob_sum = torch.zeros(4)
    for s_vec in monotone_seqs:
        ev_s = evaluate_hybrid_action(
            raw_u,
            obs_u,
            {
                "mode_idx": torch.ones(4, dtype=torch.long),
                "z": torch.zeros((4, 4, 4)),
                "stop_mono": s_vec.unsqueeze(0).expand(4, 4),
                "first_swing_is_left": torch.ones(4, dtype=torch.bool),
            },
        )
        prob_sum = prob_sum + ev_s.log_prob_stop.exp()
    assert torch.allclose(prob_sum, torch.ones(4), atol=1e-6)

    # Locked swing (phi > 0.65, fixed stop_0 = 0): remaining 4 monotone tails sum to 1.0.
    obs_l = _make_obs_state(4, mode=MODE_LEFT_SWING, phi=0.80)
    prob_sum_l = torch.zeros(4)
    for s_vec in monotone_seqs[:4]:
        ev_l = evaluate_hybrid_action(
            raw_u,
            obs_l,
            {
                "mode_idx": torch.ones(4, dtype=torch.long),
                "z": torch.zeros((4, 4, 4)),
                "stop_mono": s_vec.unsqueeze(0).expand(4, 4),
                "first_swing_is_left": torch.ones(4, dtype=torch.bool),
            },
        )
        prob_sum_l = prob_sum_l + ev_l.log_prob_stop.exp()
    assert torch.allclose(prob_sum_l, torch.ones(4), atol=1e-6)


# ---------------------------------------------------------------------------
# 4. 8-Term Composite Reward & Garbage Immunity
# ---------------------------------------------------------------------------


def test_composite_reward_8_terms_directionality_no_double_count_and_ablation() -> None:
    """All 8 reward terms are finite, directional, non-double-counted, and support ablation."""
    cfg = FootstepSamplerRLCfg(use_landability=True)
    sb = _make_start_batch(2, mode=MODE_LEFT_SWING, phi=0.0, active_t1=0.40, obs_far=True, v_ref=0.60)
    # Row 0: crisp forward aligned gait; Row 1: small lateral-drifting gait.
    steps = torch.tensor(
        [
            [[0.24, 0.24, 0.0, 0.40], [0.24, -0.24, 0.0, 0.40], [0.24, 0.24, 0.0, 0.40], [0.24, -0.24, 0.0, 0.40]],
            [[0.02, 0.36, 0.25, 0.40], [0.02, -0.15, 0.25, 0.40], [0.02, 0.36, 0.25, 0.40], [0.02, -0.15, 0.25, 0.40]],
        ],
        dtype=torch.float32,
    )
    p4 = Plan4Step(steps_4=steps, stop_4=torch.zeros((2, 4)), first_swing_is_left=torch.ones(2, dtype=torch.bool))
    ro = {
        "wm_return": torch.tensor([5.0, 1.0]),
        "survival_final": torch.tensor([0.99, 0.60]),
        "v_h": torch.tensor([4.0, 1.0]),
        "discounted_v_h": torch.tensor([2.5, 0.5]),
    }
    kl_d = {"kl_total": torch.tensor([0.1, 0.5])}
    ent_d = {
        "ent_pi": torch.tensor([0.8, 0.2]),
        "ent_cont": torch.tensor([1.0, 0.5]),
        "ent_stop": torch.tensor([0.4, 0.1]),
        "ent_first_swing": torch.tensor([0.0, 0.0]),
    }

    torch.manual_seed(0)
    land = LandabilityHead(LandabilityCfg()).eval()
    r_tot, bd = compute_composite_step_reward(
        sb, p4, ro, cfg, landability_head=land, kl_dict=kl_d, ent_dict=ent_d
    )
    for k in (*EIGHT_REWARD_KEYS, "r_total", "r_total_with_reg"):
        assert k in bd, f"Missing reward term {k!r}"
        assert torch.all(torch.isfinite(bd[k])), f"Non-finite reward term {k!r}: {bd[k]}"

    assert float(bd["r_progress"][0].item()) > float(bd["r_progress"][1].item())
    assert float(bd["r_tracking"][0].item()) > float(bd["r_tracking"][1].item())
    assert float(bd["r_wm"][0].item()) > float(bd["r_wm"][1].item())
    assert float(bd["r_v_h"][0].item()) > float(bd["r_v_h"][1].item())
    assert float(bd["r_kl_bc"][0].item()) > float(bd["r_kl_bc"][1].item())
    assert float(bd["r_entropy"][0].item()) > float(bd["r_entropy"][1].item())
    assert float(bd["r_landability"].abs().sum().item()) > 0.0

    # Obstacle sitting directly on row 0's path lowers r_far_analytic.
    sb_obs = _make_start_batch(2, mode=MODE_LEFT_SWING, phi=0.0, active_t1=0.40, obs_far=False, v_ref=0.60)
    _, bd_obs = compute_composite_step_reward(sb_obs, p4, ro, cfg, landability_head=land)
    assert float(bd_obs["r_far_analytic"][0].item()) < float(bd["r_far_analytic"][0].item())

    # Safer landability head output -> strictly higher r_landability.
    class _FixedLandStub:
        obs_mean = torch.zeros(1)

        def __init__(self, p_feas: float, tilt: float, p_fall: float) -> None:
            self._pf, self._tilt, self._pfall = p_feas, tilt, p_fall

        def __call__(self, x: torch.Tensor, apply_xi_aug: bool = False) -> Any:
            _ = apply_xi_aug
            n = x.shape[0]
            m6 = torch.full((n, 6), 0.02)
            m6[:, 2] = self._tilt
            return SimpleNamespace(
                feasible_prob=torch.full((n,), self._pf),
                margins_6=m6,
                p_fall=torch.full((n,), self._pfall),
            )

    _, bd_safe = compute_composite_step_reward(
        sb, p4, ro, cfg, landability_head=_FixedLandStub(0.98, 0.05, 0.01)  # type: ignore[arg-type]
    )
    _, bd_risky = compute_composite_step_reward(
        sb, p4, ro, cfg, landability_head=_FixedLandStub(0.15, 0.45, 0.70)  # type: ignore[arg-type]
    )
    assert torch.all(bd_safe["r_landability"] > bd_risky["r_landability"])

    # No double-counting between r_wm (wm_return) and r_v_h (discounted_v_h).
    delta = 1.75
    ro_bump = {**ro, "discounted_v_h": ro["discounted_v_h"] + delta, "total_return": ro["wm_return"] + ro["discounted_v_h"] + delta}
    r_bump, bd_bump = compute_composite_step_reward(
        sb, p4, ro_bump, cfg, landability_head=land, kl_dict=kl_d, ent_dict=ent_d
    )
    assert torch.equal(bd_bump["r_wm"], bd["r_wm"])
    assert torch.allclose(bd_bump["r_v_h"] - bd["r_v_h"], torch.full((2,), cfg.w_v_h * delta), atol=1e-6)
    assert torch.allclose(r_bump - r_tot, torch.full((2,), cfg.w_v_h * delta), atol=1e-6)

    # include_kl_in_reward / include_entropy_in_reward default False (no actor-objective double-count).
    assert torch.allclose(
        bd["r_total_with_reg"], bd["r_total"] + bd["r_kl_bc"] + bd["r_entropy"], atol=1e-6
    )

    # use_landability=False ablation zeroes r_landability even with landability_head passed.
    cfg_noland = FootstepSamplerRLCfg(use_landability=False)
    _, bd_nl = compute_composite_step_reward(sb, p4, ro, cfg_noland, landability_head=land)
    assert torch.all(bd_nl["r_landability"] == 0.0)


def test_obs_tubes_garbage_immunity_reward_and_critic() -> None:
    """Empty obs_tubes slots filled with nan/±inf/±1e6 yield exact 0.0 diff & zero NaN grads."""
    cfg = FootstepSamplerRLCfg(use_landability=False)
    sb_clean = _make_start_batch(4, num_valid_obs=2, obs_far=False, seed=19)
    # Row 3 has ALL 6 slots invalid.
    sb_clean.obs_tubes[3, :, :] = 0.0

    sb_dirty = _make_start_batch(4, num_valid_obs=2, obs_far=False, seed=19)
    sb_dirty.obs_tubes[3, :, :] = 0.0
    garbage_vals = [float("nan"), float("inf"), float("-inf"), 1.0e6, -1.0e6, float("nan")]
    for slot in range(2, SAMPLER_DEFAULT_NUM_OBS_SLOTS):
        for f_idx, gv in enumerate(garbage_vals):
            sb_dirty.obs_tubes[:3, slot, f_idx] = gv
        sb_dirty.obs_tubes[:3, slot, 6] = 0.0
    # Also test non-finite valid_mask=nan treated as invalid on row 3.
    sb_dirty.obs_tubes[3, :, :6] = float("nan")
    sb_dirty.obs_tubes[3, 0:2, 6] = float("nan")
    sb_dirty.obs_tubes[3, 2:4, 6] = float("-inf")
    sb_dirty.obs_tubes[3, 4:6, 6] = 0.0

    steps = torch.tensor(
        [[[0.22, 0.24, 0.0, 0.40], [0.22, -0.24, 0.0, 0.40], [0.22, 0.24, 0.0, 0.40], [0.22, -0.24, 0.0, 0.40]]]
    ).repeat(4, 1, 1)
    p4 = Plan4Step(steps_4=steps, stop_4=torch.zeros((4, 4)), first_swing_is_left=torch.ones(4, dtype=torch.bool))
    ro = {"wm_return": torch.ones(4), "survival_final": torch.ones(4), "discounted_v_h": torch.zeros(4)}

    r_c, bd_c = compute_composite_step_reward(sb_clean, p4, ro, cfg)
    r_d, bd_d = compute_composite_step_reward(sb_dirty, p4, ro, cfg)
    assert float((r_c - r_d).abs().max().item()) == 0.0
    for k in EIGHT_REWARD_KEYS:
        assert torch.all(torch.isfinite(bd_d[k]))
        assert float((bd_c[k] - bd_d[k]).abs().max().item()) == 0.0

    torch.manual_seed(19)
    critic = AsymmetricSamplerCritic(obs_dim=SAMPLER_OBS_STATE_WITH_XI_DIM, hidden_dims=(64, 32))
    v_c = critic(
        sb_clean.obs_state, sb_clean.path_waypoints, sb_clean.obs_tubes,
        sb_clean.state, sb_clean.xi, sb_clean.e_step_priv,
    )
    tubes_dirty = sb_dirty.obs_tubes.clone().requires_grad_(True)
    v_d = critic(
        sb_dirty.obs_state, sb_dirty.path_waypoints, tubes_dirty,
        sb_dirty.state, sb_dirty.xi, sb_dirty.e_step_priv,
    )
    assert torch.all(torch.isfinite(v_d))
    assert float((v_c - v_d).abs().max().item()) == 0.0
    v_d.sum().backward()
    for name, p in critic.named_parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"Bad grad in {name}"
    assert tubes_dirty.grad is not None
    assert torch.all(torch.isfinite(tubes_dirty.grad))
    assert float(tubes_dirty.grad[:3, 2:, :].abs().max().item()) == 0.0
    assert float(tubes_dirty.grad[3, :, :].abs().max().item()) == 0.0


def test_ds_stop_right_foot_anchor_equivalence() -> None:
    """MODE_DS_STOP + first_swing_is_left=True matches explicit right-stance MODE_LEFT_SWING < 1e-5."""
    # Right foot pose expressed in F_L (Left foot at origin (0, 0, 0)).
    xr, yr, zr = 0.08, -0.25, 0.01
    psi_r = 0.24
    cr, sr = math.cos(psi_r), math.sin(psi_r)

    def _to_fr_xy(xy: torch.Tensor) -> torch.Tensor:
        dx = xy[..., 0] - xr
        dy = xy[..., 1] - yr
        return torch.stack([cr * dx + sr * dy, -sr * dx + cr * dy], dim=-1)

    def _rot_fr(v: torch.Tensor) -> torch.Tensor:
        return torch.stack([cr * v[..., 0] + sr * v[..., 1], -sr * v[..., 0] + cr * v[..., 1]], dim=-1)

    t1 = 0.42
    # Build DS-stop obs in F_L.
    obs_ds = torch.zeros((1, SAMPLER_OBS_STATE_WITH_XI_DIM), dtype=torch.float32)
    obs_ds[0, 2] = 1.0  # MODE_DS_STOP
    obs_ds[0, 3] = math.sin(math.pi * 1.0)
    obs_ds[0, 4] = math.cos(math.pi * 1.0)
    obs_ds[0, 5] = 0.0
    obs_ds[0, 6:11] = torch.tensor([xr, yr, zr, cr, sr])
    obs_ds[0, 11:14] = 0.0
    pel_xy_l = torch.tensor([[0.05, -0.11]])
    pel_z_l = 0.76
    psi_p_l = 0.14
    obs_ds[0, 19:24] = torch.tensor([0.05, -0.11, pel_z_l, math.cos(psi_p_l), math.sin(psi_p_l)])
    v_com_l = torch.tensor([[0.28, -0.06]])
    xi_dcm_l = pel_xy_l + v_com_l / G1_OMEGA_0
    obs_ds[0, 24:26] = v_com_l[0]
    obs_ds[0, 26:28] = xi_dcm_l[0]
    obs_ds[0, 28:31] = torch.tensor([0.02, -0.01, -0.9997])
    obs_ds[0, 31:34] = torch.tensor([0.04, -0.03, 0.05])
    obs_ds[0, 34:40] = torch.tensor([0.2, -0.1, 0.3, -0.2, 0.1, 0.05])

    # Build path & obstacles in F_L.
    wp_s = torch.linspace(0.0, 2.4, SAMPLER_DEFAULT_NUM_WAYPOINTS)
    path_l = torch.zeros((1, SAMPLER_DEFAULT_NUM_WAYPOINTS, SAMPLER_WAYPOINT_DIM))
    path_l[0, :, 0] = wp_s * math.cos(0.18) + 0.04
    path_l[0, :, 1] = wp_s * math.sin(0.18) - 0.12
    path_l[0, :, 2] = math.cos(0.18)
    path_l[0, :, 3] = math.sin(0.18)
    path_l[0, :, 4] = 0.62
    path_l[0, -1, 5] = 1.0

    tubes_l = torch.zeros((1, SAMPLER_DEFAULT_NUM_OBS_SLOTS, SAMPLER_OBS_TUBE_DIM))
    tubes_l[0, 0] = torch.tensor([0.95, 0.05, -0.10, 0.06, 0.18, 0.03, 1.0])
    tubes_l[0, 1] = torch.tensor([1.55, -0.20, 0.05, -0.04, 0.15, 0.02, 1.0])

    # Rigidly transform exact same physical scene into F_R as MODE_LEFT_SWING (phi = 0, t_rem = t1).
    obs_ls = obs_ds.clone()
    obs_ls[0, 0:3] = torch.tensor([1.0, 0.0, 0.0])
    obs_ls[0, 3:6] = torch.tensor([0.0, 1.0, t1])
    l_in_r = _to_fr_xy(torch.zeros((1, 2)))[0]
    obs_ls[0, 6:11] = torch.tensor([l_in_r[0].item(), l_in_r[1].item(), -zr, cr, -sr])
    pel_in_r = _to_fr_xy(pel_xy_l)[0]
    obs_ls[0, 19:24] = torch.tensor(
        [pel_in_r[0].item(), pel_in_r[1].item(), pel_z_l - zr, math.cos(psi_p_l - psi_r), math.sin(psi_p_l - psi_r)]
    )
    obs_ls[0, 24:26] = _rot_fr(v_com_l)[0]
    obs_ls[0, 26:28] = _to_fr_xy(xi_dcm_l)[0]

    path_r = path_l.clone()
    path_r[0, :, 0:2] = _to_fr_xy(path_l[0, :, 0:2])
    path_r[0, :, 2] = math.cos(0.18 - psi_r)
    path_r[0, :, 3] = math.sin(0.18 - psi_r)

    tubes_r = tubes_l.clone()
    tubes_r[0, :2, 0:2] = _to_fr_xy(tubes_l[0, :2, 0:2])
    tubes_r[0, :2, 2:4] = _rot_fr(tubes_l[0, :2, 2:4])

    base_sb = _make_start_batch(1, seed=7)
    sb_ds = RolloutStartBatch(
        obs_state=obs_ds, path_waypoints=path_l, obs_tubes=tubes_l,
        state=base_sb.state, xi=base_sb.xi, e_step_priv=base_sb.e_step_priv,
        obs_hist=base_sb.obs_hist, prev_action=base_sb.prev_action, plan=base_sb.plan,
    )
    sb_ls = RolloutStartBatch(
        obs_state=obs_ls, path_waypoints=path_r, obs_tubes=tubes_r,
        state=base_sb.state, xi=base_sb.xi, e_step_priv=base_sb.e_step_priv,
        obs_hist=base_sb.obs_hist, prev_action=base_sb.prev_action, plan=base_sb.plan,
    )

    steps = torch.tensor(
        [[[0.22, 0.25, 0.08, t1], [0.24, -0.23, -0.06, 0.38], [0.20, 0.24, 0.04, 0.40], [0.18, -0.24, -0.02, 0.36]]],
        dtype=torch.float32,
    )
    p4 = Plan4Step(steps_4=steps, stop_4=torch.zeros((1, 4)), first_swing_is_left=torch.tensor([True]))
    ro = {"wm_return": torch.tensor([2.3]), "survival_final": torch.tensor([0.96]), "discounted_v_h": torch.tensor([1.1])}

    torch.manual_seed(12)
    land = LandabilityHead(LandabilityCfg()).eval()
    cfg = FootstepSamplerRLCfg(use_landability=True)
    r_ds, bd_ds = compute_composite_step_reward(sb_ds, p4, ro, cfg, landability_head=land)
    r_ls, bd_ls = compute_composite_step_reward(sb_ls, p4, ro, cfg, landability_head=land)

    for key in (
        "r_total",
        "r_progress",
        "r_tracking",
        "r_far_analytic",
        "far_path_cost",
        "far_dcm_cost",
        "obs_dcbf_cost",
        "far_kin_cost",
        "r_landability",
        "land_p_feasible_u1",
        "land_p_feasible_u2",
    ):
        diff = float((bd_ds[key] - bd_ls[key]).abs().max().item())
        assert diff < 1e-5, f"DS-stop right-foot anchor mismatch on {key!r}: diff={diff:.3e}"
    assert float((r_ds - r_ls).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 5. Asymmetric Privileged Critic & Actor Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_contact_xi", [True, False])
def test_asymmetric_critic_196d_and_actor_isolation(use_contact_xi: bool) -> None:
    """Critic consumes 196-D (71+41+84) privileged state; Actor takes strictly onboard tensors."""
    obs_dim = SAMPLER_OBS_STATE_WITH_XI_DIM if use_contact_xi else SAMPLER_OBS_STATE_DIM
    actor = _make_compact_sampler(use_contact_xi=use_contact_xi, seed=3).eval()
    rl_cfg = FootstepSamplerRLCfg(critic_hidden=(64, 32))
    critic = AsymmetricSamplerCritic.from_sampler_cfg(actor.cfg, rl_cfg)
    assert critic.priv_dim == 196
    assert critic.priv_state_dim == 71
    assert critic.priv_xi_dim == 41
    assert critic.priv_err_dim == 84

    sb = _make_start_batch(4, use_contact_xi=use_contact_xi, seed=3)
    # Shapes: (B,), (T, B), (), (0,)
    assert critic(sb.obs_state, sb.path_waypoints, sb.obs_tubes, sb.state, sb.xi, sb.e_step_priv).shape == (4,)
    assert (
        critic(
            sb.obs_state.unsqueeze(0).expand(3, 4, obs_dim),
            sb.path_waypoints.unsqueeze(0).expand(3, 4, SAMPLER_DEFAULT_NUM_WAYPOINTS, 6),
            sb.obs_tubes.unsqueeze(0).expand(3, 4, SAMPLER_DEFAULT_NUM_OBS_SLOTS, 7),
            sb.state.unsqueeze(0).expand(3, 4, 71),
            sb.xi.unsqueeze(0).expand(3, 4, 41),
            sb.e_step_priv.unsqueeze(0).expand(3, 4, 84),
        ).shape
        == (3, 4)
    )
    assert (
        critic(
            sb.obs_state[0], sb.path_waypoints[0], sb.obs_tubes[0],
            sb.state[0], sb.xi[0], sb.e_step_priv[0],
        ).shape
        == ()
    )
    assert (
        critic(
            sb.obs_state[:0], sb.path_waypoints[:0], sb.obs_tubes[:0],
            sb.state[:0], sb.xi[:0], sb.e_step_priv[:0],
        ).shape
        == (0,)
    )

    # Reject wrong dimensions with ValueError.
    with pytest.raises(ValueError):
        critic(torch.zeros(4, obs_dim + 1), sb.path_waypoints, sb.obs_tubes, sb.state, sb.xi, sb.e_step_priv)
    with pytest.raises(ValueError):
        critic(sb.obs_state, torch.zeros(4, 9, 6), sb.obs_tubes, sb.state, sb.xi, sb.e_step_priv)
    with pytest.raises(ValueError):
        critic(sb.obs_state, sb.path_waypoints, torch.zeros(4, 5, 7), sb.state, sb.xi, sb.e_step_priv)
    with pytest.raises(ValueError):
        critic(sb.obs_state, sb.path_waypoints, sb.obs_tubes, torch.zeros(4, 70), sb.xi, sb.e_step_priv)
    with pytest.raises(ValueError):
        critic(sb.obs_state, sb.path_waypoints, sb.obs_tubes, sb.state, torch.zeros(4, 6), sb.e_step_priv)
    with pytest.raises(ValueError):
        critic(sb.obs_state, sb.path_waypoints, sb.obs_tubes, sb.state, sb.xi, torch.zeros(4, 12))

    # Critic responds to perturbations in s, xi[:, 6:41], and e_step_priv with non-zero grads.
    s_in = sb.state.clone().requires_grad_(True)
    xi_in = sb.xi.clone().requires_grad_(True)
    err_in = sb.e_step_priv.clone().requires_grad_(True)
    v0 = critic(sb.obs_state, sb.path_waypoints, sb.obs_tubes, s_in, xi_in, err_in)
    v0.sum().backward()
    assert s_in.grad is not None and float(s_in.grad.abs().max().item()) > 0.0
    assert xi_in.grad is not None and float(xi_in.grad[:, 6:41].abs().max().item()) > 0.0
    assert err_in.grad is not None and float(err_in.grad.abs().max().item()) > 0.0

    with torch.no_grad():
        v_s = critic(sb.obs_state, sb.path_waypoints, sb.obs_tubes, sb.state + 0.5, sb.xi, sb.e_step_priv)
        xi_p = sb.xi.clone()
        xi_p[:, 6:41] += 0.5
        v_xi = critic(sb.obs_state, sb.path_waypoints, sb.obs_tubes, sb.state, xi_p, sb.e_step_priv)
        v_err = critic(sb.obs_state, sb.path_waypoints, sb.obs_tubes, sb.state, sb.xi, sb.e_step_priv + 0.5)
        assert float((v_s - v0.detach()).abs().max().item()) > 0.0
        assert float((v_xi - v0.detach()).abs().max().item()) > 0.0
        assert float((v_err - v0.detach()).abs().max().item()) > 0.0

        # Actor takes strictly onboard inputs (no state/xi/e_step_priv parameter at all).
        actor_params = set(inspect.signature(actor.forward_raw).parameters.keys())
        assert {"state", "priv_state", "e_step_priv", "priv_err"}.isdisjoint(actor_params)
        y1 = actor.forward_raw(sb.obs_state, sb.path_waypoints, sb.obs_tubes, apply_xi_aug=False)
        y2 = actor.forward_raw(sb.obs_state, sb.path_waypoints, sb.obs_tubes, apply_xi_aug=False)
        assert torch.equal(y1, y2)


# ---------------------------------------------------------------------------
# 6. Freeze Invariance & Provenance / SHA Audits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("algo", ["ppo", "reinforce"])
def test_freeze_invariance_and_buffer_tamper_detection(algo: str) -> None:
    """All params & buffers of Policy_0, WM_0, target_critic_0, LandabilityHead_0, ref_actor stay bit-exact."""
    bsz = 4
    l_sole = torch.tensor([[0.20, 0.24, 0.0]]).repeat(bsz, 1)
    r_sole = torch.zeros((bsz, 3))
    wm, pol, heads, tc, _ = _make_stub_wm_bundle(
        left_sole_target=l_sole,
        left_yaw_target=torch.zeros(bsz),
        right_sole_target=r_sole,
        right_yaw_target=torch.zeros(bsz),
        v1_vals=torch.ones(bsz),
        v2_vals=torch.full((bsz,), 2.0),
        use_real_h1_term=False,
    )
    wm_backend = WorldModelRolloutBackend(wm, pol, heads, tc, gamma=0.99, dt=0.02)
    backend_snaps = wm_backend.snapshot_checksums()

    torch.manual_seed(4)
    land = LandabilityHead(LandabilityCfg(), policy_ckpt_sha=SHA_V3_A, label_source=LABEL_SOURCE_REAL_SIM)
    actor = _make_compact_sampler(seed=4)
    actor_init_snap = snapshot_module_checksums(actor)

    cfg = FootstepSamplerRLCfg(
        algo=algo,  # type: ignore[arg-type]
        horizon=3,
        ppo_epochs=2,
        num_minibatches=2,
        lr_actor=5e-3,
        lr_critic=5e-3,
        critic_hidden=(64, 32),
        use_landability=True,
    )
    trainer = SamplerRLTrainer(
        actor,
        wm_backend,
        cfg,
        landability_head=land,
        policy_ckpt_sha=SHA_V3_A,
    )
    critic_init_snap = snapshot_module_checksums(trainer.critic)
    sb = _make_start_batch(bsz, mode=MODE_LEFT_SWING, phi=0.2, hist_len=2, seed=4)
    gen = torch.Generator().manual_seed(100)
    for _ in range(3):
        m = trainer.train_step(sb, generator=gen)
        assert math.isfinite(m["actor_loss"]) and math.isfinite(m["critic_loss"])

    # Actor and critic actually updated.
    assert len(verify_module_unchanged(trainer.actor, actor_init_snap, raise_on_diff=False)) > 0
    assert len(verify_module_unchanged(trainer.critic, critic_init_snap, raise_on_diff=False)) > 0

    # All 5 frozen modules bit-for-bit unchanged (params + buffers incl. temperature & BN stats).
    diffs_trainer = trainer.verify_frozen_unchanged(raise_on_diff=True)
    assert diffs_trainer["ref_actor"] == []
    assert diffs_trainer["landability_head"] == []
    diffs_backend = wm_backend.verify_unchanged(backend_snaps, raise_on_diff=True)
    for mod_name in ("wm", "policy", "heads", "target_critic"):
        assert diffs_backend[mod_name] == []

    # Single-buffer tamper checks raise RuntimeError.
    with torch.no_grad():
        land.temperature.add_(1.0e-5)
    with pytest.raises(RuntimeError, match="mutated"):
        trainer.verify_frozen_unchanged(raise_on_diff=True)
    with torch.no_grad():
        land.temperature.sub_(1.0e-5)

    with torch.no_grad():
        trainer.ref_actor.obs_mean[0] += 1.0e-5
    with pytest.raises(RuntimeError, match="mutated"):
        trainer.verify_frozen_unchanged(raise_on_diff=True)
    with torch.no_grad():
        trainer.ref_actor.obs_mean[0] -= 1.0e-5

    with torch.no_grad():
        wm.bn.running_mean[0] += 1.0e-5
    with pytest.raises(RuntimeError, match="mutated"):
        wm_backend.verify_unchanged(backend_snaps, raise_on_diff=True)

    # Switching a frozen module to train() triggers assert_frozen_contracts.
    trainer.ref_actor.train()
    with pytest.raises(RuntimeError, match="training=True"):
        trainer.assert_frozen_contracts()


def test_validate_landability_checkpoint_provenance_and_sha(tmp_path: Path) -> None:
    """Enforces label_source == 'real_sim' and policy_ckpt_sha match under require_sha_match."""
    land_ok = LandabilityHead(LandabilityCfg(), policy_ckpt_sha=SHA_V3_A, label_source=LABEL_SOURCE_REAL_SIM)
    info = validate_landability_checkpoint(land_ok, expected_policy_ckpt_sha=SHA_V3_A, require_sha_match=True)
    assert info["label_source"] == LABEL_SOURCE_REAL_SIM
    assert info["sha_matched"] is True

    ckpt_path = tmp_path / "land_ok.pt"
    torch.save(
        {
            "schema_version": land_ok.schema_version,
            "label_source": LABEL_SOURCE_REAL_SIM,
            "policy_ckpt_sha": SHA_V3_A,
            "metadata": {"label_source": LABEL_SOURCE_REAL_SIM, "policy_ckpt_sha": SHA_V3_A},
        },
        ckpt_path,
    )
    info_f = validate_landability_checkpoint(ckpt_path, expected_policy_ckpt_sha=SHA_V3_A, require_sha_match=True)
    assert info_f["sha_matched"] is True and info_f["landability_ckpt_sha"]

    # Reject non-real_sim label_source (top-level, metadata, missing).
    for bad_src in ("world_model", "mixed", "imagination", ""):
        with pytest.raises(ValueError, match="label_source"):
            validate_landability_checkpoint({"label_source": bad_src, "policy_ckpt_sha": SHA_V3_A})
    with pytest.raises(ValueError, match="label_source"):
        validate_landability_checkpoint(
            {"label_source": LABEL_SOURCE_REAL_SIM, "metadata": {"label_source": "world_model"}}
        )
    with pytest.raises(ValueError, match="label_source"):
        validate_landability_checkpoint({"policy_ckpt_sha": SHA_V3_A})

    # Reject mismatched / empty policy_ckpt_sha when require_sha_match=True.
    with pytest.raises(ValueError, match="mismatch"):
        validate_landability_checkpoint(land_ok, expected_policy_ckpt_sha=SHA_V3_B, require_sha_match=True)
    land_empty = LandabilityHead(LandabilityCfg(), policy_ckpt_sha="", label_source=LABEL_SOURCE_REAL_SIM)
    with pytest.raises(ValueError, match="empty policy_ckpt_sha"):
        validate_landability_checkpoint(land_empty, expected_policy_ckpt_sha=SHA_V3_A, require_sha_match=True)

    # Internal top vs metadata SHA conflict rejected even if expected_policy_ckpt_sha is None.
    with pytest.raises(ValueError, match="internal policy_ckpt_sha mismatch"):
        validate_landability_checkpoint(
            {
                "label_source": LABEL_SOURCE_REAL_SIM,
                "policy_ckpt_sha": SHA_V3_A,
                "metadata": {"policy_ckpt_sha": SHA_V3_B},
            }
        )

    # require_sha_match=False allows mismatch (still rejects bad label_source).
    info_relaxed = validate_landability_checkpoint(
        land_ok, expected_policy_ckpt_sha=SHA_V3_B, require_sha_match=False
    )
    assert info_relaxed["sha_matched"] is False


def test_validate_v3_checkpoint_synthetic_and_readonly_disk() -> None:
    """Rejects legacy v2 / incomplete v3 under strict_v3=True; passes valid v3 & read-only disk ckpt."""
    valid = _make_synthetic_v3_ckpt_dict()
    rep = validate_v3_checkpoint(valid, strict_v3=True)
    assert rep["is_v3"] is True
    assert rep["generation"] == "footstep_walk_v3"
    assert rep["critic_in_dim"] == V3_CRITIC_IN_DIM
    assert rep["has_contact_head"] is True
    assert rep["has_twin_critic"] is True
    assert rep["has_target_critic"] is True
    assert rep["failures"] == []

    # 1) Legacy v2 single-head 141-D critic.
    v2 = {
        "config": {"footstep_walk": True, "critic": {"err_dim": 12}},
        "policy": {"cmd_scale": torch.ones(17)},
        "wm": {"dynamics.mlp.net.0.weight": torch.zeros(16, 170)},
        "critic": {"mlp.net.0.weight": torch.zeros(16, 141)},
    }
    with pytest.raises(ValueError, match="Strict footstep_walk_v3"):
        validate_v3_checkpoint(v2, strict_v3=True)
    rep_v2 = validate_v3_checkpoint(v2, strict_v3=False)
    assert rep_v2["is_v3"] is False
    assert rep_v2["generation"] == "footstep_walk_v2"
    assert len(rep_v2["failures"]) >= 3

    # 2) Missing critic.mlp2.*
    no_mlp2 = _make_synthetic_v3_ckpt_dict()
    del no_mlp2["critic"]["mlp2.net.0.weight"]
    with pytest.raises(ValueError, match="mlp2"):
        validate_v3_checkpoint(no_mlp2, strict_v3=True)

    # 3) Missing target_critic
    no_tc = _make_synthetic_v3_ckpt_dict()
    del no_tc["target_critic"]
    with pytest.raises(ValueError, match="target_critic"):
        validate_v3_checkpoint(no_tc, strict_v3=True)

    # 4) Missing wm.contact_head.*
    no_ch = _make_synthetic_v3_ckpt_dict()
    del no_ch["wm"]["contact_head.net.0.weight"]
    with pytest.raises(ValueError, match="contact_head"):
        validate_v3_checkpoint(no_ch, strict_v3=True)

    # 5) Non-footstep checkpoint
    with pytest.raises(ValueError, match="17-D footstep_walk"):
        validate_v3_checkpoint({"config": {"policy": {"goal_dim": 680}}, "policy": {}})

    # Read-only validation against real v3 checkpoint when present on disk (never modify!).
    if V3_CKPT.is_file():
        mtime_before = V3_CKPT.stat().st_mtime_ns
        disk_rep = validate_v3_checkpoint(V3_CKPT, strict_v3=True)
        assert disk_rep["is_v3"] is True
        assert disk_rep["generation"] == "footstep_walk_v3"
        assert disk_rep["critic_in_dim"] == 213
        assert disk_rep["has_contact_head"] is True
        assert disk_rep["has_twin_critic"] is True
        assert disk_rep["has_target_critic"] is True
        assert disk_rep["policy_ckpt_sha"] is not None and len(disk_rep["policy_ckpt_sha"]) == 64
        assert V3_CKPT.stat().st_mtime_ns == mtime_before


# ---------------------------------------------------------------------------
# 7. Short-Step PPO & REINFORCE Training Smoke Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("algo", ["ppo", "reinforce"])
def test_ppo_and_reinforce_short_training_improves_reward_no_collapse(algo: str) -> None:
    """Both PPO and REINFORCE improve reward with finite grads and no stride collapse."""
    actor = _make_compact_sampler(seed=21)
    backend = _DirectionalStubBackend(target_dx=0.28, reward_scale=8.0)
    cfg = FootstepSamplerRLCfg(
        algo=algo,  # type: ignore[arg-type]
        horizon=8,
        ppo_epochs=3 if algo == "ppo" else 1,
        num_minibatches=2 if algo == "ppo" else 1,
        lr_actor=4e-3 if algo == "ppo" else 6e-3,
        lr_critic=5e-3,
        w_kl_bc=0.02,
        kl_bc_adaptive=False,
        target_kl=None,
        w_ent_pi=0.01,
        w_ent_cont=0.002,
        critic_hidden=(64, 32),
        use_landability=False,
    )
    trainer = SamplerRLTrainer(actor, backend, cfg)
    sb = _make_start_batch(32, mode=MODE_LEFT_SWING, phi=0.10, active_t1=0.40, v_ref=0.70, seed=21)
    gen = torch.Generator().manual_seed(21)

    det_before = trainer.collect_step(sb, deterministic=True).reward.mean().item()
    strides: list[float] = []
    for _ in range(14):
        m = trainer.train_step(sb, generator=gen)
        assert math.isfinite(m["actor_loss"])
        assert math.isfinite(m["critic_loss"])
        assert math.isfinite(m["actor_grad_norm"])
        assert math.isfinite(m["critic_grad_norm"])
        strides.append(m["mean_stride_m"])
    det_after = trainer.collect_step(sb, deterministic=True).reward.mean().item()

    assert det_after > det_before + 0.5, f"{algo}: reward did not improve ({det_before:.3f} -> {det_after:.3f})"
    assert strides[-1] >= cfg.min_mean_stride_m, f"{algo}: stride collapsed ({strides[-1]:.4f})"
    trainer.verify_frozen_unchanged(raise_on_diff=True)


def test_kl_to_bc_weight_controls_drift() -> None:
    """Larger w_kl_bc keeps fine-tuned Sampler_1 strictly closer to frozen Sampler_0."""
    backend = _DirectionalStubBackend(target_dx=0.34, reward_scale=10.0)
    sb = _make_start_batch(24, mode=MODE_LEFT_SWING, phi=0.15, seed=33)

    final_kls: dict[float, float] = {}
    for w_kl in (0.0, 3.0):
        actor = _make_compact_sampler(seed=33)
        cfg = FootstepSamplerRLCfg(
            algo="ppo",
            horizon=8,
            ppo_epochs=3,
            num_minibatches=2,
            lr_actor=5e-3,
            lr_critic=5e-3,
            w_kl_bc=w_kl,
            kl_bc_adaptive=False,
            target_kl=None,
            w_ent_pi=0.0,
            w_ent_cont=0.0,
            w_ent_stop=0.0,
            w_ent_first_swing=0.0,
            critic_hidden=(64, 32),
            use_landability=False,
        )
        trainer = SamplerRLTrainer(actor, backend, cfg)
        gen = torch.Generator().manual_seed(33)
        for _ in range(8):
            trainer.train_step(sb, generator=gen)
        with torch.no_grad():
            a_raw = trainer.actor.forward_raw(sb.obs_state, sb.path_waypoints, sb.obs_tubes, apply_xi_aug=False)
            r_raw = trainer.ref_actor.forward_raw(sb.obs_state, sb.path_waypoints, sb.obs_tubes, apply_xi_aug=False)
            final_kls[w_kl] = float(compute_kl_to_bc(a_raw, r_raw, sb.obs_state, cfg=cfg)["kl_total"].mean().item())

    assert final_kls[3.0] < final_kls[0.0] * 0.5, f"Expected KL(3.0) << KL(0.0), got {final_kls}"


def test_multistep_gae_replan_mask_and_should_replan() -> None:
    """should_replan cadence, exact 1-D/2-D GAE, and (T=3, B=8) replan_mask updates."""
    cfg = FootstepSamplerRLCfg(
        horizon=6, replan_period_s=0.08, dt=0.02, ppo_epochs=2, num_minibatches=2,
        critic_hidden=(64, 32), use_landability=False,
    )
    phi = torch.tensor([0.0, 1e-7, 0.25, 0.25, 0.50])
    ticks = torch.tensor([1, 0, 3, 4, 5])
    assert torch.equal(should_replan(phi, ticks, cfg=cfg), torch.tensor([True, True, False, True, True]))

    # Exact 1-D GAE.
    r1 = torch.tensor([1.0, 2.0])
    v1 = torch.tensor([0.5, 1.5])
    nv1 = torch.tensor([2.0, 2.0])
    d1 = torch.tensor([0.0, 1.0])
    adv1, ret1 = compute_gae(r1, v1, dones=d1, next_value=nv1, gamma=0.9, gae_lambda=0.95)
    assert torch.allclose(ret1, torch.tensor([1.0 + 0.9 * 2.0, 2.0]), atol=1e-6)
    assert torch.allclose(adv1, ret1 - v1, atol=1e-6)

    # Exact 2-D (T=3, B=2) GAE verified against manual recursion.
    r2 = torch.tensor([[1.0, 0.5], [2.0, -1.0], [0.5, 3.0]])
    v2 = torch.tensor([[0.2, 0.1], [0.4, 0.3], [0.6, 0.2]])
    d2 = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    nv2 = torch.tensor([1.0, 0.5])
    g, lam = 0.95, 0.90
    adv2, ret2 = compute_gae(r2, v2, dones=d2, next_value=nv2, gamma=g, gae_lambda=lam)
    exp_adv = torch.zeros_like(r2)
    lg = torch.zeros(2)
    for t in (2, 1, 0):
        vn = nv2 if t == 2 else v2[t + 1]
        nd = 1.0 - d2[t]
        delta = r2[t] + g * nd * vn - v2[t]
        lg = delta + g * lam * nd * lg
        exp_adv[t] = lg
    assert torch.allclose(adv2, exp_adv, atol=1e-6)
    assert torch.allclose(ret2, exp_adv + v2, atol=1e-6)

    # Stacked (T=3, B=8) rollout batch with partial replan_mask under PPO and REINFORCE.
    backend = _DirectionalStubBackend()
    for algo in ("ppo", "reinforce"):
        c_algo = FootstepSamplerRLCfg(
            algo=algo,  # type: ignore[arg-type]
            horizon=6, ppo_epochs=2, num_minibatches=2, critic_hidden=(64, 32), use_landability=False,
        )
        trainer = SamplerRLTrainer(_make_compact_sampler(seed=8), backend, c_algo)
        gen = torch.Generator().manual_seed(8)
        steps = []
        for t in range(3):
            sb_t = _make_start_batch(8, seed=80 + t)
            sb_t.replan_mask = torch.tensor([t % 2 == 0 or (i % 2 == 0) for i in range(8)])
            step_b = trainer.collect_step(sb_t, generator=gen)
            step_b.done = torch.zeros(8)
            steps.append(step_b)
        stacked = stack_rollout_steps(steps, next_value=torch.zeros(8))
        assert stacked.reward.shape == (3, 8)
        m = trainer.update(stacked, generator=gen)
        assert math.isfinite(m["actor_loss"]) and math.isfinite(m["critic_loss"])
        exp_frac = float(stacked.replan_mask.float().mean().item())  # type: ignore[union-attr]
        assert m["active_frac"] == pytest.approx(exp_frac, abs=1e-6)

    # All-False replan_mask keeps actor weights untouched while critic still updates.
    trainer_idle = SamplerRLTrainer(_make_compact_sampler(seed=9), backend, cfg)
    a_snap = snapshot_module_checksums(trainer_idle.actor)
    c_snap = snapshot_module_checksums(trainer_idle.critic)
    sb_idle = _make_start_batch(8, seed=9)
    sb_idle.replan_mask = torch.zeros(8, dtype=torch.bool)
    b_idle = trainer_idle.collect_step(sb_idle, generator=torch.Generator().manual_seed(9))
    m_idle = trainer_idle.update(b_idle)
    assert m_idle["active_frac"] == 0.0
    assert verify_module_unchanged(trainer_idle.actor, a_snap, raise_on_diff=False) == []
    assert len(verify_module_unchanged(trainer_idle.critic, c_snap, raise_on_diff=False)) > 0


def test_trainer_checkpoint_save_resume_and_m2_compatibility(tmp_path: Path) -> None:
    """Save -> resume yields continuous training and loads directly via FootstepSamplerNet.from_checkpoint."""
    backend = _DirectionalStubBackend()
    cfg = FootstepSamplerRLCfg(
        algo="ppo", horizon=6, ppo_epochs=2, num_minibatches=2, critic_hidden=(64, 32),
        use_landability=False, kl_bc_adaptive=True,
    )
    trainer_a = SamplerRLTrainer(
        _make_compact_sampler(seed=50),
        backend,
        cfg,
        policy_ckpt_sha=SHA_V3_A,
        bc_ckpt_sha=SHA_V3_B,
    )
    sb = _make_start_batch(16, seed=50)
    gen_init = torch.Generator().manual_seed(50)
    for _ in range(2):
        trainer_a.train_step(sb, generator=gen_init)

    ckpt_path = trainer_a.save_checkpoint(tmp_path / "sampler_rl_ckpt.pt", extra_meta={"tag": "m3"})
    assert ckpt_path.is_file()

    # M2 compatibility: FootstepSamplerNet.from_checkpoint loads directly with bit-exact outputs.
    loaded_m2 = FootstepSamplerNet.from_checkpoint(ckpt_path).eval()
    trainer_a.actor.eval()
    with torch.no_grad():
        y_a = trainer_a.actor.forward_raw(sb.obs_state, sb.path_waypoints, sb.obs_tubes, apply_xi_aug=False)
        y_m2 = loaded_m2.forward_raw(sb.obs_state, sb.path_waypoints, sb.obs_tubes, apply_xi_aug=False)
    assert torch.equal(y_a, y_m2)

    # Resume into a fresh trainer with different initial weights -> exact parity after 2 more steps.
    trainer_b = SamplerRLTrainer(_make_compact_sampler(seed=999), backend, cfg)
    trainer_b.load_checkpoint(ckpt_path, load_optimizers=True)
    assert trainer_b.step == trainer_a.step == 2
    assert trainer_b.w_kl_bc == pytest.approx(trainer_a.w_kl_bc)
    assert trainer_b.policy_ckpt_sha == SHA_V3_A
    assert trainer_b.bc_ckpt_sha == SHA_V3_B

    gen_a = torch.Generator().manual_seed(777)
    gen_b = torch.Generator().manual_seed(777)
    for _ in range(2):
        trainer_a.train_step(sb, generator=gen_a)
        trainer_b.train_step(sb, generator=gen_b)

    for (ka, pa), (kb, pb) in zip(
        trainer_a.actor.state_dict().items(), trainer_b.actor.state_dict().items(), strict=True
    ):
        assert ka == kb
        assert torch.allclose(pa, pb, atol=1e-6), f"Resume drift in actor.{ka}"


# ---------------------------------------------------------------------------
# 8. WM vs Real-Sim Rank Correlation & Adaptive KL Tightening
# ---------------------------------------------------------------------------


def test_compute_wm_vs_sim_rank_correlation_cases() -> None:
    """Tie-aware Spearman, top-1, KL boost/cap, and (N, M) vs 1-D group parity with 0 warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Perfect monotonic positive correlation.
        wm_pos = np.array([[1.0, 2.0, 4.0], [10.0, 30.0, 20.0], [-5.0, 0.0, 2.0]])
        sim_pos = np.exp(wm_pos * 0.05) + 3.0
        r_pos = compute_wm_vs_sim_rank_correlation(
            wm_pos, sim_pos, min_spearman=0.60, min_top1=0.50, current_w_kl_bc=0.2, kl_boost=1.5, kl_bc_max=5.0
        )
        assert r_pos["spearman"] == pytest.approx(1.0, abs=1e-12)
        assert r_pos["top1_agreement"] == pytest.approx(1.0, abs=1e-12)
        assert r_pos["passed"] is True
        assert r_pos["kl_tighten_recommended"] is False
        assert r_pos["suggested_w_kl_bc"] == pytest.approx(0.2)

        # Reversed correlation -> tighten recommended, capped at kl_bc_max.
        r_rev = compute_wm_vs_sim_rank_correlation(
            wm_pos, -wm_pos, current_w_kl_bc=0.4, kl_boost=2.0, kl_bc_max=5.0
        )
        assert r_rev["spearman"] == pytest.approx(-1.0, abs=1e-12)
        assert r_rev["top1_agreement"] == pytest.approx(0.0, abs=1e-12)
        assert r_rev["passed"] is False
        assert r_rev["kl_tighten_recommended"] is True
        assert r_rev["suggested_w_kl_bc"] == pytest.approx(0.8)

        r_cap = compute_wm_vs_sim_rank_correlation(
            wm_pos, -wm_pos, current_w_kl_bc=4.0, kl_boost=2.0, kl_bc_max=5.0
        )
        assert r_cap["suggested_w_kl_bc"] == pytest.approx(5.0)

        # Ties handled cleanly via average ranks (no NaN).
        wm_tie = torch.tensor([1.0, 2.0, 2.0, 4.0, 4.0, 4.0])
        sim_tie = torch.tensor([10.0, 20.0, 20.0, 40.0, 40.0, 40.0])
        r_tie = compute_wm_vs_sim_rank_correlation(wm_tie, sim_tie)
        assert r_tie["spearman"] == pytest.approx(1.0, abs=1e-12)
        assert math.isfinite(float(r_tie["pearson"]))

        # 2-D (N, M) vs 1-D with int candidate_groups vs 1-D with explicit group IDs match exactly.
        rng = np.random.default_rng(7)
        w2 = rng.normal(size=(8, 3))
        s2 = w2 + 0.3 * rng.normal(size=(8, 3))
        g_ids = np.repeat(np.arange(8), 3)
        c_2d = compute_wm_vs_sim_rank_correlation(w2, s2)
        c_int = compute_wm_vs_sim_rank_correlation(w2.reshape(-1), s2.reshape(-1), candidate_groups=3)
        c_ids = compute_wm_vs_sim_rank_correlation(w2.reshape(-1), s2.reshape(-1), candidate_groups=g_ids)
        for key in ("spearman", "group_spearman", "top1_agreement", "num_groups"):
            assert c_2d[key] == pytest.approx(c_int[key], abs=1e-12)
            assert c_2d[key] == pytest.approx(c_ids[key], abs=1e-12)

        # Empty input & constant input fail cleanly without RuntimeWarning.
        r_empty = compute_wm_vs_sim_rank_correlation([], [], current_w_kl_bc=0.3)
        assert r_empty["passed"] is False and r_empty["num_valid"] == 0
        r_const = compute_wm_vs_sim_rank_correlation([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
        assert r_const["passed"] is False

    with pytest.raises(ValueError):
        compute_wm_vs_sim_rank_correlation(np.zeros((2, 3)), np.zeros((3, 2)))


def test_trainer_run_sim_correlation_check_auto_tightens_kl() -> None:
    """SamplerRLTrainer.run_sim_correlation_check auto-tightens w_kl_bc when correlation drops."""
    wm_be = _DirectionalStubBackend(target_dx=0.25, reward_scale=5.0, sign=1.0)
    sim_good = _DirectionalStubBackend(target_dx=0.25, reward_scale=7.0, sign=1.0)
    sim_bad = _DirectionalStubBackend(target_dx=0.25, reward_scale=5.0, sign=-1.0)

    cfg = FootstepSamplerRLCfg(
        horizon=6, w_kl_bc=0.2, sim_corr_kl_boost=2.0, kl_bc_max=0.6,
        critic_hidden=(64, 32), use_landability=False,
    )
    sb = _make_start_batch(12, seed=61)

    t_good = SamplerRLTrainer(_make_compact_sampler(seed=61), wm_be, cfg, sim_backend=sim_good)
    res_g = t_good.run_sim_correlation_check(sb, num_candidates=3)
    assert res_g["passed"] is True
    assert t_good.w_kl_bc == pytest.approx(0.2)

    t_bad = SamplerRLTrainer(_make_compact_sampler(seed=61), wm_be, cfg, sim_backend=sim_bad)
    res_no_apply = t_bad.run_sim_correlation_check(sb, num_candidates=3, apply_kl_tighten=False)
    assert res_no_apply["passed"] is False
    assert t_bad.w_kl_bc == pytest.approx(0.2)

    res_b1 = t_bad.run_sim_correlation_check(sb, num_candidates=3, apply_kl_tighten=True)
    assert res_b1["passed"] is False
    assert res_b1["kl_tighten_recommended"] is True
    assert t_bad.w_kl_bc == pytest.approx(0.4)

    t_bad.run_sim_correlation_check(sb, num_candidates=3, apply_kl_tighten=True)
    assert t_bad.w_kl_bc == pytest.approx(0.6)  # capped at kl_bc_max


# ---------------------------------------------------------------------------
# 9. Fine-Tuned Sampler_1 ONNX & NumPy Export Parity + Joint CPU Latency
# ---------------------------------------------------------------------------


def test_finetuned_sampler_onnx_and_numpy_export_parity(tmp_path: Path) -> None:
    """Fine-tuned Sampler_1 exports to ONNX (opset=17, IR<=9, no external data) & NumPy < 1e-5."""
    actor = _make_compact_sampler(use_contact_xi=True, seed=88)
    sb = _make_start_batch(16, seed=88)
    actor.fit_obs_normalizer(sb.obs_state)
    snap_before = snapshot_module_checksums(actor)

    cfg = FootstepSamplerRLCfg(
        algo="ppo", horizon=6, ppo_epochs=2, num_minibatches=2, lr_actor=3e-3,
        critic_hidden=(64, 32), use_landability=False,
    )
    trainer = SamplerRLTrainer(actor, _DirectionalStubBackend(), cfg)
    gen = torch.Generator().manual_seed(88)
    for _ in range(3):
        trainer.train_step(sb, generator=gen)
    assert len(verify_module_unchanged(trainer.actor, snap_before, raise_on_diff=False)) > 0

    onnx_path = tmp_path / "sampler_1.onnx"
    npz_path = tmp_path / "sampler_1_np.npz"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        export_footstep_sampler_onnx(
            trainer.actor, onnx_path, opset=17, max_ir_version=9,
            verify=True, atol=1e-5, allow_reference_fallback=True,
        )
        export_footstep_sampler_numpy(trainer.actor, npz_path, verify=True, atol=1e-5)

    assert onnx_path.is_file() and npz_path.is_file()
    assert not Path(f"{onnx_path}.data").exists()

    proto = onnx.load(str(onnx_path))
    assert proto.ir_version <= 9
    assert any(op.version == 17 for op in proto.opset_import if op.domain in ("", "ai.onnx"))
    onnx.checker.check_model(proto)
    for init in proto.graph.initializer:
        assert init.data_location != onnx.TensorProto.EXTERNAL

    sampler_np = NumpyFootstepSampler.load(npz_path)
    trainer.actor.eval()
    for bsz in (1, 3, 8):
        b_test = _make_start_batch(bsz, num_valid_obs=2, seed=900 + bsz)
        obs_np = b_test.obs_state.numpy()
        path_np = b_test.path_waypoints.numpy()
        tubes_np = b_test.obs_tubes.numpy()
        with torch.no_grad():
            pt_raw = trainer.actor.forward_raw(
                b_test.obs_state, b_test.path_waypoints, b_test.obs_tubes, apply_xi_aug=False
            )
            pt_dec = decode_sampler_output_torch(pt_raw, b_test.obs_state, quantize_duration=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            onnx_raw, backend_used = run_onnx_footstep_sampler(
                onnx_path, obs_np, path_np, tubes_np, allow_reference_fallback=True
            )
            np_raw = sampler_np.forward_raw(obs_np, path_np, tubes_np)
            np_dec = decode_sampler_output_np(np_raw, obs_np, quantize_duration=True)
        assert backend_used in ("onnxruntime", "onnx.reference")
        assert float(np.max(np.abs(pt_raw.numpy() - onnx_raw))) < 1e-5
        assert float(np.max(np.abs(pt_raw.numpy() - np_raw))) < 1e-5
        assert float(np.max(np.abs(pt_dec.steps_se2.numpy() - np_dec.steps_se2))) < 1e-5


def test_finetuned_sampler_joint_single_thread_cpu_latency(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Single-thread CPU latency (no torch) for fine-tuned Sampler(B=1) + Landability(B=3) < 1.5 ms."""
    torch.manual_seed(0)
    # Use full default production architecture so latency reflects real deployment weights.
    actor = FootstepSamplerNet(FootstepSamplerNetCfg())
    cfg = FootstepSamplerRLCfg(
        algo="ppo", horizon=4, ppo_epochs=1, num_minibatches=1, critic_hidden=(64, 32), use_landability=False
    )
    trainer = SamplerRLTrainer(actor, _DirectionalStubBackend(), cfg)
    trainer.train_step(_make_start_batch(8, seed=0), generator=torch.Generator().manual_seed(0))

    sampler_npz = tmp_path / "sampler_rl_bench.npz"
    land_npz = tmp_path / "land_bench.npz"
    export_footstep_sampler_numpy(trainer.actor, sampler_npz, verify=False)
    export_landability_numpy(LandabilityHead(LandabilityCfg()).eval(), land_npz, verify=False)

    code = f"""
import json, sys
from supermimic.planner.footstep_sampler_np import (
    NumpyFootstepSampler,
    benchmark_footstep_sampler_np,
)
from supermimic.planner.landability_np import NumpyLandabilityHead

assert "torch" not in sys.modules
sampler_np = NumpyFootstepSampler.load({str(sampler_npz)!r})
land_np = NumpyLandabilityHead.load_npz({str(land_npz)!r})
res = benchmark_footstep_sampler_np(
    sampler_np,
    batch_size=1,
    warmup=60,
    iters=300,
    seed=0,
    quantize_duration=True,
    num_valid_obstacles=3,
    landability_head=land_np,
)
print(json.dumps(res))
"""
    proc = _run_isolated_python(code, timeout=60.0, single_thread=True)
    stats = json.loads(proc.stdout.strip().splitlines()[-1])

    pred_med = float(stats["predict_median_ms"])
    pred_p99 = float(stats["predict_p99_ms"])
    land_med = float(stats["landability_b3_median_ms"])
    land_p99 = float(stats["landability_b3_p99_ms"])
    comb_med = float(stats["combined_median_ms"])
    comb_p99 = float(stats["combined_p99_ms"])

    with capsys.disabled():
        stretch_tag = "PASS" if comb_med < 0.85 else "ABOVE_STRETCH"
        print(
            f"\n[M3 single-thread CPU latency] "
            f"Sampler(B=1 predict+post)={pred_med:.4f}/{pred_p99:.4f} ms | "
            f"Landability(B=3)={land_med:.4f}/{land_p99:.4f} ms | "
            f"joint={comb_med:.4f}/{comb_p99:.4f} ms (med/p99; hard < 1.50 ms, stretch < 0.85 ms [{stretch_tag}])"
        )
    assert comb_med < 1.5, f"Joint median latency {comb_med:.4f} ms >= 1.5 ms hard gate"


# ---------------------------------------------------------------------------
# 10. CLI Smoke Tests (NO silent pytest.skip on missing script)
# ---------------------------------------------------------------------------


def test_cli_help_all_subcommands() -> None:
    """Root and train/eval/check-corr/export --help all exit 0."""
    assert TRAIN_RL_SCRIPT.is_file(), f"Missing CLI script: {TRAIN_RL_SCRIPT}"
    env = _clean_subprocess_env()
    for args in (
        ["--help"],
        ["train", "--help"],
        ["eval", "--help"],
        ["check-corr", "--help"],
        ["export", "--help"],
    ):
        proc = subprocess.run(
            [sys.executable, str(TRAIN_RL_SCRIPT), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc.returncode == 0, f"args={args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_cli_train_eval_check_corr_export_stub_e2e(tmp_path: Path) -> None:
    """Full stub E2E: train (PPO) -> eval -> check-corr -> export + ONNX/NumPy alignment < 1e-5."""
    assert TRAIN_RL_SCRIPT.is_file(), f"Missing CLI script: {TRAIN_RL_SCRIPT}"
    env = _clean_subprocess_env(single_thread=True)

    out_dir = tmp_path / "rl_ppo_run"
    train_cmd = [
        sys.executable,
        str(TRAIN_RL_SCRIPT),
        "train",
        "--out-dir",
        str(out_dir),
        "--backend",
        "stub",
        "--init-fresh",
        "--algo",
        "ppo",
        "--steps",
        "3",
        "--batch-size",
        "16",
        "--horizon",
        "8",
        "--replan-period-s",
        "0.08",
        "--ppo-epochs",
        "2",
        "--num-minibatches",
        "2",
        "--sim-corr-interval",
        "0",
        "--save-every",
        "2",
        "--device",
        "cpu",
        "--seed",
        "7",
    ]
    mtime_before: int | None = None
    if V3_CKPT.is_file():
        mtime_before = V3_CKPT.stat().st_mtime_ns
        train_cmd.extend(["--policy-ckpt", str(V3_CKPT), "--strict-v3"])

    p_train = subprocess.run(
        train_cmd, env=env, capture_output=True, text=True, check=False, timeout=180
    )
    assert p_train.returncode == 0, f"STDOUT:\n{p_train.stdout}\nSTDERR:\n{p_train.stderr}"
    if mtime_before is not None:
        assert V3_CKPT.stat().st_mtime_ns == mtime_before

    ckpt_path = out_dir / "sampler_rl_ckpt.pt"
    best_path = out_dir / "sampler_rl_best.pt"
    metrics_path = out_dir / "train_metrics.jsonl"
    summary_path = out_dir / "train_summary.json"
    onnx_path = out_dir / "sampler_rl.onnx"
    npz_path = out_dir / "sampler_rl_np.npz"
    for art in (ckpt_path, best_path, metrics_path, summary_path, onnx_path, npz_path):
        assert art.is_file(), f"Missing train artifact: {art}"
    assert not Path(f"{onnx_path}.data").exists()

    lines = [ln for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3
    for ln in lines:
        assert isinstance(json.loads(ln), dict)

    summary_obj = json.loads(summary_path.read_text(encoding="utf-8"))
    assert isinstance(summary_obj, dict)
    if "frozen_verified" in summary_obj:
        assert summary_obj["frozen_verified"] is True

    m_onnx = onnx.load(str(onnx_path))
    assert m_onnx.ir_version <= 9
    onnx.checker.check_model(m_onnx)
    for init in m_onnx.graph.initializer:
        assert init.data_location != onnx.TensorProto.EXTERNAL

    # Eval subcommand.
    eval_json = tmp_path / "eval_out.json"
    p_eval = subprocess.run(
        [
            sys.executable,
            str(TRAIN_RL_SCRIPT),
            "eval",
            "--ckpt",
            str(ckpt_path),
            "--backend",
            "stub",
            "--num-samples",
            "16",
            "--batch-size",
            "8",
            "--horizon",
            "8",
            "--deterministic",
            "--device",
            "cpu",
            "--seed",
            "123",
            "--out-json",
            str(eval_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert p_eval.returncode == 0, f"STDOUT:\n{p_eval.stdout}\nSTDERR:\n{p_eval.stderr}"
    assert eval_json.is_file()
    eval_obj = json.loads(eval_json.read_text(encoding="utf-8"))
    assert isinstance(eval_obj, dict) and len(eval_obj) > 0

    # check-corr subcommand.
    corr_json = tmp_path / "corr_out.json"
    p_corr = subprocess.run(
        [
            sys.executable,
            str(TRAIN_RL_SCRIPT),
            "check-corr",
            "--ckpt",
            str(ckpt_path),
            "--stub",
            "--stub-noise-std",
            "0.01",
            "--num-samples",
            "16",
            "--num-candidates",
            "3",
            "--horizon",
            "8",
            "--min-spearman",
            "0.50",
            "--min-top1",
            "0.40",
            "--current-w-kl-bc",
            "0.2",
            "--kl-boost",
            "1.5",
            "--kl-bc-max",
            "5.0",
            "--device",
            "cpu",
            "--seed",
            "456",
            "--out-json",
            str(corr_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert p_corr.returncode == 0, f"STDOUT:\n{p_corr.stdout}\nSTDERR:\n{p_corr.stderr}"
    assert corr_json.is_file()
    corr_obj = json.loads(corr_json.read_text(encoding="utf-8"))
    assert isinstance(corr_obj, dict) and len(corr_obj) > 0

    # Standalone export subcommand with --benchmark-iters 20.
    exp_onnx = tmp_path / "exported_sampler.onnx"
    exp_npz = tmp_path / "exported_sampler.npz"
    exp_json = tmp_path / "export_report.json"
    p_exp = subprocess.run(
        [
            sys.executable,
            str(TRAIN_RL_SCRIPT),
            "export",
            "--ckpt",
            str(ckpt_path),
            "--onnx-out",
            str(exp_onnx),
            "--numpy-out",
            str(exp_npz),
            "--opset",
            "17",
            "--max-ir-version",
            "9",
            "--atol",
            "1e-5",
            "--benchmark-iters",
            "20",
            "--warmup-iters",
            "5",
            "--num-obstacles",
            "3",
            "--out-json",
            str(exp_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_exp.returncode == 0, f"STDOUT:\n{p_exp.stdout}\nSTDERR:\n{p_exp.stderr}"
    for art in (exp_onnx, exp_npz, exp_json):
        assert art.is_file(), f"Missing export artifact: {art}"
    assert not Path(f"{exp_onnx}.data").exists()

    proto_exp = onnx.load(str(exp_onnx))
    assert proto_exp.ir_version <= 9
    onnx.checker.check_model(proto_exp)
    for init in proto_exp.graph.initializer:
        assert init.data_location != onnx.TensorProto.EXTERNAL
    assert isinstance(json.loads(exp_json.read_text(encoding="utf-8")), dict)

    # Verify numerical alignment < 1e-5 across PyTorch, ONNX, and pure NumPy.
    pt_model = FootstepSamplerNet.from_checkpoint(ckpt_path).eval()
    np_model = NumpyFootstepSampler.load(exp_npz)
    sb_v = _make_start_batch(4, use_contact_xi=pt_model.cfg.use_contact_xi, seed=321)
    with torch.no_grad():
        y_pt = pt_model.forward_raw(
            sb_v.obs_state, sb_v.path_waypoints, sb_v.obs_tubes, apply_xi_aug=False
        ).numpy()
    y_onnx, _ = run_onnx_footstep_sampler(
        exp_onnx,
        sb_v.obs_state.numpy(),
        sb_v.path_waypoints.numpy(),
        sb_v.obs_tubes.numpy(),
        allow_reference_fallback=True,
    )
    y_np = np_model.forward_raw(
        sb_v.obs_state.numpy(), sb_v.path_waypoints.numpy(), sb_v.obs_tubes.numpy()
    )
    assert float(np.max(np.abs(y_pt - y_onnx))) < 1e-5
    assert float(np.max(np.abs(y_pt - y_np))) < 1e-5


def test_cli_reinforce_and_check_corr_fail_exit(tmp_path: Path) -> None:
    """REINFORCE 2-step --no-export smoke and check-corr --fail-on-threshold exits code 2."""
    assert TRAIN_RL_SCRIPT.is_file(), f"Missing CLI script: {TRAIN_RL_SCRIPT}"
    env = _clean_subprocess_env(single_thread=True)

    out_rf = tmp_path / "rl_reinforce_run"
    p_rf = subprocess.run(
        [
            sys.executable,
            str(TRAIN_RL_SCRIPT),
            "train",
            "--out-dir",
            str(out_rf),
            "--backend",
            "stub",
            "--init-fresh",
            "--algo",
            "reinforce",
            "--steps",
            "2",
            "--batch-size",
            "16",
            "--horizon",
            "8",
            "--no-landability",
            "--no-adaptive-kl",
            "--sim-corr-interval",
            "0",
            "--no-export",
            "--device",
            "cpu",
            "--seed",
            "11",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_rf.returncode == 0, f"STDOUT:\n{p_rf.stdout}\nSTDERR:\n{p_rf.stderr}"
    ckpt_rf = out_rf / "sampler_rl_ckpt.pt"
    assert ckpt_rf.is_file()
    assert (out_rf / "sampler_rl_best.pt").is_file()
    assert (out_rf / "train_metrics.jsonl").is_file()
    assert (out_rf / "train_summary.json").is_file()
    assert not (out_rf / "sampler_rl.onnx").exists()
    assert not (out_rf / "sampler_rl_np.npz").exists()

    fail_json = tmp_path / "corr_fail.json"
    p_fail = subprocess.run(
        [
            sys.executable,
            str(TRAIN_RL_SCRIPT),
            "check-corr",
            "--ckpt",
            str(ckpt_rf),
            "--stub",
            "--min-spearman",
            "0.9999",
            "--stub-noise-std",
            "5.0",
            "--num-samples",
            "16",
            "--num-candidates",
            "3",
            "--horizon",
            "8",
            "--fail-on-threshold",
            "--device",
            "cpu",
            "--seed",
            "99",
            "--out-json",
            str(fail_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert p_fail.returncode == 2, (
        f"Expected exit code 2 on failed check-corr gate, got {p_fail.returncode}\n"
        f"STDOUT:\n{p_fail.stdout}\nSTDERR:\n{p_fail.stderr}"
    )


# ---------------------------------------------------------------------------
# 11. Subprocess Zero-Dependency Isolation Tests
# ---------------------------------------------------------------------------


def test_subprocess_zero_dep_isolation_planner_and_deploy() -> None:
    """supermimic.planner, deploy.core, and deploy.stance_estimator import ZERO torch/mjlab/mujoco."""
    _run_isolated_python(
        "import sys\n"
        "import supermimic.planner\n"
        "import supermimic.planner.footstep_sampler_np\n"
        "import supermimic.planner.landability_np\n"
        "import supermimic.deploy.core\n"
        "import supermimic.deploy.stance_estimator\n"
        "for bad in ('torch', 'mjlab', 'mujoco'):\n"
        "    assert bad not in sys.modules, f'forbidden import leaked into deploy/planner: {bad}'\n"
    )


def test_subprocess_zero_dep_isolation_sampler_rl_trainer() -> None:
    """supermimic.imagination.sampler_rl_trainer imports ZERO mjlab/mujoco/supermimic.envs/rollout."""
    _run_isolated_python(
        "import sys\n"
        "import supermimic.imagination.sampler_rl_trainer as srt\n"
        "for bad in ('mjlab', 'mujoco', 'supermimic.envs', 'supermimic.imagination.rollout'):\n"
        "    assert bad not in sys.modules, f'forbidden import leaked into sampler_rl_trainer: {bad}'\n"
        "assert srt.FootstepSamplerRLCfg().priv_dim == 196\n"
    )


def test_cli_top_level_import_isolation() -> None:
    """Loading scripts/train/train_footstep_sampler_rl.py top-level imports ZERO mjlab/mujoco."""
    assert TRAIN_RL_SCRIPT.is_file(), f"Missing CLI script: {TRAIN_RL_SCRIPT}"
    _run_isolated_python(
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('train_rl', {str(TRAIN_RL_SCRIPT)!r})\n"
        "assert spec is not None and spec.loader is not None\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['train_rl'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "for bad in ('mjlab', 'mujoco'):\n"
        "    assert bad not in sys.modules, f'forbidden eager import in train RL CLI: {bad}'\n"
    )


# ---------------------------------------------------------------------------
# 12. Regression Tests for M3 Audit Fixes (#13)
# ---------------------------------------------------------------------------


def _load_rl_cli_module_for_test() -> Any:
    import importlib.util

    assert TRAIN_RL_SCRIPT.is_file(), f"Missing CLI script: {TRAIN_RL_SCRIPT}"
    mod_name = "_sm_test_train_footstep_sampler_rl"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, TRAIN_RL_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _pack_obs_hist_term_major(frames: torch.Tensor) -> torch.Tensor:
    """Pack time-first ``(H, B, 93)`` frames into term-major ``(B, H * 93)`` layout."""
    term_dims = (29, 29, 3, 3, 29)
    h_len, bsz, _ = frames.shape
    chunks: list[torch.Tensor] = []
    off = 0
    for dim in term_dims:
        blk = frames[:, :, off : off + dim].permute(1, 0, 2).reshape(bsz, h_len * dim)
        chunks.append(blk)
        off += dim
    return torch.cat(chunks, dim=-1)


def _bias_sampler_stop_logits_negative(actor: FootstepSamplerNet, val: float = -8.0) -> None:
    """Set final linear head weights to 0 and ``stop_logits`` bias entries to ``val``."""
    last_lin = [m for m in actor.modules() if isinstance(m, nn.Linear)][-1]
    assert last_lin.out_features == actor.raw_output_dim
    m_cnt = actor.num_modes
    k_cnt = actor.horizon_steps
    stop_start = m_cnt + 2 * m_cnt * k_cnt * 4
    stop_end = stop_start + m_cnt * k_cnt
    with torch.no_grad():
        last_lin.weight.zero_()
        last_lin.bias.zero_()
        last_lin.bias[stop_start:stop_end] = float(val)


def test_real_sim_backend_live_scene_obs_hist_target_critic_and_metrics() -> None:
    """Regression (#13): __getitem__-only Scene, 8-tuple soles, cache clear, obs_hist shift, v_h & metrics."""
    num_envs = 4
    bsz = 2
    horizon = 3
    h_hist = 3
    gamma = 0.8

    def _roll_state(tilt_vals: list[float]) -> torch.Tensor:
        s = torch.zeros((num_envs, PRIV_STATE_DIM), dtype=torch.float32)
        s[:, 2] = G1_COM_HEIGHT
        for i, th in enumerate(tilt_vals):
            s[i, 3] = math.cos(0.5 * th)
            s[i, 4] = math.sin(0.5 * th)
        return s

    class _GetItemOnlyScene:
        """Mimics mjlab.Scene: supports scene['robot'] only; NO __contains__ or __iter__."""

        def __init__(self, robot_obj: Any) -> None:
            self._entities = {"robot": robot_obj}
            self.env_origins = torch.zeros((num_envs, 3), dtype=torch.float32)

        def __getitem__(self, key: Any) -> Any:
            if key in self._entities:
                return self._entities[key]
            raise KeyError(key)

    eff_lim = torch.full((num_envs, 29), 80.0, dtype=torch.float32)
    bpos = torch.zeros((num_envs, 3, 3), dtype=torch.float32)
    bpos[:, 1, 1] = 0.24
    bquat = torch.zeros((num_envs, 3, 4), dtype=torch.float32)
    bquat[:, :, 0] = 1.0
    robot_data = SimpleNamespace(
        actuator_force=torch.zeros((num_envs, 29), dtype=torch.float32),
        applied_torque=torch.zeros((num_envs, 29), dtype=torch.float32),
        joint_effort_limits=eff_lim,
        body_link_pos_w=bpos,
        body_link_quat_w=bquat,
    )
    robot = SimpleNamespace(
        data=robot_data,
        body_names=["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"],
    )
    scene = _GetItemOnlyScene(robot)
    # Confirm Python's `in` operator raises KeyError on this __getitem__-only mock.
    with pytest.raises(KeyError):
        _ = "robot" in scene

    clear_calls = {"count": 0}
    sole_state = {
        "p_l": torch.tensor(
            [[0.10, 0.24, 0.0], [0.15, 0.26, 0.0], [9.0, 9.0, 0.0], [8.0, 8.0, 0.0]],
            dtype=torch.float32,
        ),
        "psi_l": torch.tensor([0.11, -0.09, 2.0, -2.0], dtype=torch.float32),
        "p_r": torch.tensor(
            [[0.02, -0.01, 0.0], [0.05, 0.01, 0.0], [7.0, 7.0, 0.0], [6.0, 6.0, 0.0]],
            dtype=torch.float32,
        ),
        "psi_r": torch.tensor([0.04, -0.03, 1.5, -1.5], dtype=torch.float32),
    }

    class _MockCmdTerm:
        def __init__(self) -> None:
            self.plan = _make_plan_dict(num_envs, mode=MODE_LEFT_SWING, phi=0.20, t1_dur=0.40)

        def _clear_step_caches(self) -> None:
            clear_calls["count"] += 1

        def _live_sole_poses_local_w(self) -> tuple[torch.Tensor, ...]:
            p_l = sole_state["p_l"].clone().requires_grad_(True)
            psi_l = sole_state["psi_l"].clone().requires_grad_(True)
            p_r = sole_state["p_r"].clone().requires_grad_(True)
            psi_r = sole_state["psi_r"].clone().requires_grad_(True)
            return (
                p_l,
                torch.cos(psi_l),
                torch.sin(psi_l),
                psi_l,
                p_r,
                torch.cos(psi_r),
                torch.sin(psi_r),
                psi_r,
            )

    cmd_term = _MockCmdTerm()
    state_holder = {"s": _roll_state([0.05, 0.05, 0.0, 0.0])}

    class _MockStateIO:
        def write(self, env_ids: torch.Tensor, state_b: torch.Tensor, *, forward: bool = True) -> None:
            _ = forward
            state_holder["s"][env_ids] = state_b

        def read(self) -> torch.Tensor:
            return state_holder["s"]

    # Per-tick script:
    # tick 0: alive=[1,1], rew=[1.0, 1.0], term=[F, F], tilt=[0.12, 0.14], act_force_ratio=0.60 (applied=0.20)
    # tick 1: row 1 terminates! rew=[2.0, 2.0], term=[F, T], tilt=[0.20, 1.40], act_force_ratio=0.75 (applied=0.25)
    # tick 2: row 0 alive, row 1 dead. rew=[3.0, 9.0], term=[F, T], tilt=[0.10, 1.45], act_force_ratio=0.50 (applied=0.95)
    tick_script = [
        ([1.0, 1.0, 0.0, 0.0], [False, False, False, False], [0.12, 0.14, 0.0, 0.0], 0.60, 0.20),
        ([2.0, 2.0, 0.0, 0.0], [False, True, False, False], [0.20, 1.40, 0.0, 0.0], 0.75, 0.25),
        ([3.0, 9.0, 0.0, 0.0], [False, True, False, False], [0.10, 1.45, 0.0, 0.0], 0.50, 0.95),
    ]
    step_idx = {"t": 0}

    class _MockEnv:
        device = "cpu"

        def __init__(self) -> None:
            self.num_envs = num_envs
            self.scene = scene
            self.command_manager = SimpleNamespace(get_term=lambda name: cmd_term)

        def step(self, action: torch.Tensor) -> tuple[Any, ...]:
            _ = action
            t = step_idx["t"]
            rew_l, term_l, tilt_l, af_ratio, at_ratio = tick_script[t]
            state_holder["s"] = _roll_state(tilt_l)
            robot_data.actuator_force.zero_()
            robot_data.actuator_force[:, 0] = af_ratio * 80.0
            robot_data.applied_torque.zero_()
            robot_data.applied_torque[:, 0] = at_ratio * 80.0
            # Poison prior history frames [0, 1] with 999.0; only newest frame [2] holds 10.0 + t.
            stale = torch.full((h_hist, num_envs, 93), 999.0, dtype=torch.float32)
            stale[-1] = float(10.0 + t)
            obs_dict = {"policy": _pack_obs_hist_term_major(stale)}
            step_idx["t"] += 1
            return (
                obs_dict,
                torch.tensor(rew_l, dtype=torch.float32),
                torch.tensor(term_l, dtype=torch.bool),
                torch.zeros(num_envs, dtype=torch.bool),
                {},
            )

    seen_obs_hists: list[torch.Tensor] = []

    class _RecPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, obs_h: torch.Tensor, g_step: torch.Tensor) -> torch.Tensor:
            _ = g_step
            seen_obs_hists.append(obs_h.clone())
            return torch.full((obs_h.shape[0], 29), float(len(seen_obs_hists)), dtype=torch.float32)

    heads_calls: list[tuple[float, float]] = []

    class _MockHeads(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("default_joint_pos", torch.zeros(29, dtype=torch.float32))
            self.w = nn.Parameter(torch.ones(1))

        def footstep_error_features(
            self,
            s: torch.Tensor,
            targets_t: Any,
            *,
            stand_pelvis_z: float,
            prev_action: torch.Tensor,
            prev_prev_action: torch.Tensor,
            roughness_amp: torch.Tensor,
        ) -> torch.Tensor:
            _ = (targets_t, stand_pelvis_z, roughness_amp)
            pa = float(prev_action[0, 0].item())
            ppa = float(prev_prev_action[0, 0].item())
            heads_calls.append((pa, ppa))
            return torch.full((s.shape[0], PRIV_ERR_DIM), 100.0 * pa + ppa, dtype=torch.float32)

    class _MockStateSpec:
        @staticmethod
        def canonical(s: torch.Tensor) -> torch.Tensor:
            return s + 1.0

        @staticmethod
        def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
            return xi * 0.5

    tc_received_err: list[torch.Tensor] = []

    class _MockTwinCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward_both(
            self,
            feat: torch.Tensor,
            g_t: torch.Tensor,
            xi_norm: torch.Tensor,
            e_priv: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _ = (feat, g_t, xi_norm)
            tc_received_err.append(e_priv.clone())
            return torch.tensor([4.0, 1.2]), torch.tensor([1.8, 6.0])

    pol = _RecPolicy()
    heads = _MockHeads()
    tc = _MockTwinCritic()
    backend = RealSimRolloutBackend(
        env=_MockEnv(),
        policy=pol,
        target_critic=tc,
        heads=heads,
        state_spec=_MockStateSpec(),
        gamma=gamma,
        dt=0.02,
        state_io=_MockStateIO(),
    )

    # Also check _read_live_soles scene['robot'] fallback works on __getitem__-only Scene.
    pl_fb, psil_fb, pr_fb, psir_fb = backend._read_live_soles(
        None, torch.arange(bsz), _make_plan_dict(bsz)
    )
    assert pl_fb.shape == (bsz, 3) and pr_fb.shape == (bsz, 3)
    assert not pl_fb.requires_grad and not psil_fb.requires_grad and not psir_fb.requires_grad

    sb = _make_start_batch(bsz, mode=MODE_LEFT_SWING, phi=0.20, active_t1=0.40, hist_len=h_hist)
    sb.state = _roll_state([0.05, 0.05, 0.0, 0.0])[:bsz]
    init_frames = torch.stack(
        [
            torch.full((bsz, 93), 1.0),
            torch.full((bsz, 93), 2.0),
            torch.full((bsz, 93), 3.0),
        ],
        dim=0,
    )
    sb.obs_hist = _pack_obs_hist_term_major(init_frames)
    sb.prev_action = torch.full((bsz, 29), 0.5)
    sb.prev_prev_action = torch.full((bsz, 29), 0.25)
    sb.e_step_priv = torch.full((bsz, PRIV_ERR_DIM), -777.0)

    steps_4 = torch.tensor(
        [[[0.20, 0.24, 0.0, 0.40], [0.20, -0.24, 0.0, 0.40], [0.20, 0.24, 0.0, 0.40], [0.20, -0.24, 0.0, 0.40]]]
    ).repeat(bsz, 1, 1)
    p4 = Plan4Step(steps_4=steps_4, stop_4=torch.zeros((bsz, 4)), first_swing_is_left=torch.ones(bsz, dtype=torch.bool))

    out = backend.evaluate(sb, p4, horizon=horizon)

    # 1) _clear_step_caches called on init + each tick (1 + horizon = 4).
    assert clear_calls["count"] == 1 + horizon

    # 2) 8-tuple _live_sole_poses_local_w sliced to env_ids=[0,1] and detached.
    assert torch.allclose(out["final_sole_l_xy"], sole_state["p_l"][:bsz, :2], atol=1e-6)
    assert torch.allclose(out["final_sole_r_xy"], sole_state["p_r"][:bsz, :2], atol=1e-6)
    assert torch.allclose(out["final_sole_l_yaw"], sole_state["psi_l"][:bsz], atol=1e-6)
    assert torch.allclose(out["final_sole_r_yaw"], sole_state["psi_r"][:bsz], atol=1e-6)
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            assert not v.requires_grad, f"out[{k!r}] leaked gradient"
    for k, v in out["final_plan"].items():
        if isinstance(v, torch.Tensor):
            assert not v.requires_grad, f"final_plan[{k!r}] leaked gradient"

    # 3) obs_hist incremental 93-D shift immune to stale 999.0 frames.
    assert len(seen_obs_hists) == horizon
    exp_h0 = _pack_obs_hist_term_major(
        torch.stack([torch.full((bsz, 93), v) for v in (1.0, 2.0, 3.0)], dim=0)
    )
    exp_h1 = _pack_obs_hist_term_major(
        torch.stack([torch.full((bsz, 93), v) for v in (2.0, 3.0, 10.0)], dim=0)
    )
    exp_h2 = _pack_obs_hist_term_major(
        torch.stack([torch.full((bsz, 93), v) for v in (3.0, 10.0, 11.0)], dim=0)
    )
    assert torch.equal(seen_obs_hists[0], exp_h0)
    assert torch.equal(seen_obs_hists[1], exp_h1)
    assert torch.equal(seen_obs_hists[2], exp_h2)

    # 4) heads computed start & final e_step_priv with tracked (a_prev, a_prev_prev) and twin min(v1, v2).
    assert heads_calls == [(0.5, 0.25), (3.0, 2.0)]
    assert torch.allclose(out["start_e_step_priv"], torch.full((bsz, PRIV_ERR_DIM), 50.25))
    assert torch.allclose(out["final_e_step_priv"], torch.full((bsz, PRIV_ERR_DIM), 302.0))
    assert len(tc_received_err) == 1 and torch.equal(tc_received_err[0], out["final_e_step_priv"])
    assert torch.allclose(out["v_h"], torch.tensor([1.8, 1.2]), atol=1e-6)
    assert torch.allclose(
        out["discounted_v_h"], torch.tensor([(gamma**horizon) * 1.0 * 1.8, 0.0]), atol=1e-6
    )

    # 5) Undiscounted rew_mean = rew_sum / horizon vs discounted wm_return.
    assert torch.allclose(
        out["wm_return"],
        torch.tensor([1.0 + 0.8 * 2.0 + 0.64 * 3.0, 1.0 + 0.8 * 2.0]),
        atol=1e-6,
    )
    assert torch.allclose(out["rew_mean"], torch.tensor([6.0 / 3.0, 3.0 / 3.0]), atol=1e-6)
    assert torch.allclose(out["survival_final"], torch.tensor([1.0, 0.0]), atol=1e-6)

    # 6) alive-gated peak_tilt (row 1 ignores post-termination 1.40 / 1.45 rad tilts).
    assert torch.allclose(out["peak_tilt_rad"], torch.tensor([0.20, 0.14]), atol=1e-5)

    # 7) actuator_force priority over applied_torque + alive gating.
    assert torch.allclose(out["max_torque_ratio"], torch.tensor([0.75, 0.60]), atol=1e-6)
    backend.assert_frozen()


def test_active_u1_plan_fallback_at_phi_locked_in_trainer() -> None:
    """Regression (#13): collect_step & run_sim_correlation_check fall back to sb.plan when active_* is None."""
    bsz = 4
    actor = _make_compact_sampler(seed=17)
    _bias_sampler_stop_logits_negative(actor, val=-8.0)

    recorded_wm: list[Plan4Step] = []
    recorded_sim: list[Plan4Step] = []

    class _RecordingBackend(_DirectionalStubBackend):
        def __init__(self, sink: list[Plan4Step]) -> None:
            super().__init__()
            self._sink = sink

        @torch.no_grad()
        def evaluate(
            self,
            start_batch: RolloutStartBatch | Mapping[str, Any],
            plan_4step: Plan4Step | Mapping[str, Any],
            *,
            horizon: int = 36,
        ) -> dict[str, Any]:
            p4 = plan_4step if isinstance(plan_4step, Plan4Step) else Plan4Step.from_mapping(plan_4step)
            self._sink.append(p4)
            return super().evaluate(start_batch, p4, horizon=horizon)

    wm_be = _RecordingBackend(recorded_wm)
    sim_be = _RecordingBackend(recorded_sim)
    cfg = FootstepSamplerRLCfg(horizon=6, critic_hidden=(64, 32), use_landability=False)
    trainer = SamplerRLTrainer(actor, wm_be, cfg, sim_backend=sim_be)

    sb = _make_start_batch(bsz, mode=MODE_LEFT_SWING, phi=0.80, active_t1=0.40, seed=17)
    sb.active_stop_1 = None
    sb.active_u1_t_dur = None
    sb.plan["stop_flag_1"] = torch.ones(bsz, dtype=torch.float32)
    sb.plan["t1_dur"] = torch.full((bsz,), 0.47, dtype=torch.float32)

    with torch.no_grad():
        raw_chk = actor.forward_raw(sb.obs_state, sb.path_waypoints, sb.obs_tubes, apply_xi_aug=False)
        assert torch.all(decode_sampler_dist_params(raw_chk, cfg).stop_logits == -8.0)

    step_b = trainer.collect_step(sb, deterministic=True)
    assert torch.all(step_b.action.u1_locked)
    assert torch.all(step_b.action.stop_mono[:, 0] == 1.0)
    assert torch.all(step_b.action.stop_mono == 1.0)
    assert torch.allclose(step_b.action.steps_4[:, 0, 3], torch.full((bsz,), 0.47), atol=1e-6)
    assert step_b.active_stop_1 is not None
    assert torch.all(step_b.active_stop_1 == 1.0)
    assert len(recorded_wm) == 1
    assert torch.all(recorded_wm[0].stop_4[:, 0] == 1.0)

    recorded_wm.clear()
    recorded_sim.clear()
    trainer.run_sim_correlation_check(sb, num_candidates=3, deterministic_modes=True)
    assert len(recorded_wm) == 3 and len(recorded_sim) == 3
    for p4 in (*recorded_wm, *recorded_sim):
        assert torch.all(p4.stop_4[:, 0] == 1.0)
        assert torch.allclose(p4.steps_4[:, 0, 3], torch.full((bsz,), 0.47), atol=1e-6)


def test_cli_evaluate_actor_batches_active_stop1_fallback() -> None:
    """Regression (#13): CLI _evaluate_actor_batches falls back to sb.plan & supports non-default M/K."""
    mod = _load_rl_cli_module_for_test()
    bsz = 4
    recorded: list[Plan4Step] = []

    class _RecStub(_DirectionalStubBackend):
        @torch.no_grad()
        def evaluate(
            self,
            start_batch: RolloutStartBatch | Mapping[str, Any],
            plan_4step: Plan4Step | Mapping[str, Any],
            *,
            horizon: int = 36,
        ) -> dict[str, Any]:
            p4 = plan_4step if isinstance(plan_4step, Plan4Step) else Plan4Step.from_mapping(plan_4step)
            recorded.append(p4)
            return super().evaluate(start_batch, p4, horizon=horizon)

    torch.manual_seed(29)
    actor = FootstepSamplerNet(
        FootstepSamplerNetCfg(
            num_modes=2,
            horizon_steps=3,
            step_weights=(1.5, 1.2, 1.0),
            trunk_hidden_dims=(32,),
        )
    ).eval()
    _bias_sampler_stop_logits_negative(actor, val=-8.0)

    sb = _make_start_batch(bsz, mode=MODE_LEFT_SWING, phi=0.80, active_t1=0.40, seed=29)
    sb.active_stop_1 = None
    sb.active_u1_t_dur = None
    sb.plan["stop_flag_1"] = torch.ones(bsz, dtype=torch.float32)
    sb.plan["t1_dur"] = torch.full((bsz,), 0.47, dtype=torch.float32)

    cfg = FootstepSamplerRLCfg(horizon=6, use_landability=False)
    rep = mod._evaluate_actor_batches(
        actor,
        [sb],
        _RecStub(),
        cfg,
        ref_actor=None,
        landability_head=None,
        horizon=6,
        deterministic=True,
        seed=29,
    )
    assert len(recorded) == 1
    assert recorded[0].stop_4.shape == (bsz, 3)
    assert torch.all(recorded[0].stop_4[:, 0] == 1.0)
    assert torch.allclose(recorded[0].steps_4[:, 0, 3], torch.full((bsz,), 0.47), atol=1e-6)
    assert 1.0 - 1e-5 <= float(rep["eff_modes_pi"]) <= 2.0 + 1e-5


def test_multimodal_diagnostics_non_default_modes_and_horizon() -> None:
    """Regression (#13): _compute_multimodal_diagnostics supports num_modes=2, horizon_steps=3 (57-D)."""
    from supermimic.imagination.sampler_rl_trainer import _compute_multimodal_diagnostics

    torch.manual_seed(41)
    s_cfg = FootstepSamplerNetCfg(
        num_modes=2,
        horizon_steps=3,
        step_weights=(1.5, 1.2, 1.0),
        trunk_hidden_dims=(32,),
    )
    assert s_cfg.raw_output_dim == 57
    actor = FootstepSamplerNet(s_cfg)
    sb = _make_start_batch(6, num_valid_obs=2, obs_far=False, seed=41)
    rl_cfg = FootstepSamplerRLCfg(
        horizon=4, ppo_epochs=1, num_minibatches=2, critic_hidden=(32,), use_landability=False
    )

    with torch.no_grad():
        raw = actor.forward_raw(sb.obs_state, sb.path_waypoints, sb.obs_tubes, apply_xi_aug=False)
    assert raw.shape == (6, 57)
    diag = _compute_multimodal_diagnostics(
        raw, sb.obs_state, sb.path_waypoints, sb.obs_tubes, rl_cfg, num_modes=2, horizon_steps=3
    )
    assert 1.0 - 1e-5 <= diag["eff_modes_pi"] <= 2.0 + 1e-5
    assert 1.0 - 1e-5 <= diag["eff_modes_sample"] <= 2.0 + 1e-5
    assert 0.0 <= diag["bilateral_bifurcation_rate"] <= 1.0

    trainer = SamplerRLTrainer(actor, _DirectionalStubBackend(), rl_cfg)
    m = trainer.train_step(sb, generator=torch.Generator().manual_seed(41))
    assert math.isfinite(m["actor_loss"]) and math.isfinite(m["eff_modes_pi"])
    assert 1.0 - 1e-5 <= m["eff_modes_pi"] <= 2.0 + 1e-5


def test_all_zero_replan_mask_no_metric_dilution_or_kl_decay() -> None:
    """Regression (#13): all-zero replan_mask minibatches neither dilute actor metrics nor decay w_kl_bc."""
    backend = _DirectionalStubBackend()

    # Case A: completely masked batch -> w_kl_bc is NOT decayed by adaptive KL.
    cfg_a = FootstepSamplerRLCfg(
        algo="ppo",
        horizon=6,
        ppo_epochs=2,
        num_minibatches=2,
        w_kl_bc=0.40,
        kl_bc_target=0.15,
        kl_bc_min=0.02,
        kl_bc_adaptive=True,
        kl_bc_adapt_factor=2.0,
        critic_hidden=(64, 32),
        use_landability=False,
    )
    t_zero = SamplerRLTrainer(_make_compact_sampler(seed=71), backend, cfg_a)
    a_snap = snapshot_module_checksums(t_zero.actor)
    c_snap = snapshot_module_checksums(t_zero.critic)
    sb_zero = _make_start_batch(8, seed=71)
    sb_zero.replan_mask = torch.zeros(8, dtype=torch.bool)
    b_zero = t_zero.collect_step(sb_zero, generator=torch.Generator().manual_seed(71))
    m_zero = t_zero.update(b_zero, generator=torch.Generator().manual_seed(72))
    assert m_zero["active_frac"] == 0.0
    assert t_zero.w_kl_bc == pytest.approx(0.40, abs=1e-12)
    assert m_zero["w_kl_bc"] == pytest.approx(0.40, abs=1e-12)
    assert verify_module_unchanged(t_zero.actor, a_snap, raise_on_diff=False) == []
    assert len(verify_module_unchanged(t_zero.critic, c_snap, raise_on_diff=False)) > 0

    # Case B: 1 active minibatch (4 rows) + 1 all-zero minibatch (4 rows) matches 4-row-only metrics.
    perm_seed = 1234
    perm = torch.randperm(8, generator=torch.Generator().manual_seed(perm_seed))
    active_idx = perm[:4]
    mask_8 = torch.zeros(8, dtype=torch.bool)
    mask_8[active_idx] = True

    def _make_perturbed_trainer(num_mb: int) -> SamplerRLTrainer:
        ref = _make_compact_sampler(seed=73)
        act = _make_compact_sampler(seed=73)
        with torch.no_grad():
            for p in act.parameters():
                p.add_(0.05)
        cfg_b = FootstepSamplerRLCfg(
            algo="ppo",
            horizon=6,
            ppo_epochs=1,
            num_minibatches=num_mb,
            target_kl=None,
            w_kl_bc=0.40,
            kl_bc_target=0.15,
            kl_bc_adaptive=True,
            kl_bc_adapt_factor=1.5,
            critic_hidden=(64, 32),
            use_landability=False,
        )
        return SamplerRLTrainer(act, backend, cfg_b, ref_actor=ref)

    t_mixed = _make_perturbed_trainer(num_mb=2)
    t_only = _make_perturbed_trainer(num_mb=1)
    # Match initial critic weights so value baselines and advantages agree identically.
    t_only.critic.load_state_dict(t_mixed.critic.state_dict())

    sb_8 = _make_start_batch(8, seed=73)
    sb_8.replan_mask = mask_8
    b_8 = t_mixed.collect_step(sb_8, generator=torch.Generator().manual_seed(73))

    from supermimic.imagination.sampler_rl_trainer import RolloutStepBatch

    b_4 = RolloutStepBatch(
        obs_state=b_8.obs_state[active_idx],
        path_waypoints=b_8.path_waypoints[active_idx],
        obs_tubes=b_8.obs_tubes[active_idx],
        state=b_8.state[active_idx],
        xi=b_8.xi[active_idx],
        e_step_priv=b_8.e_step_priv[active_idx],
        action=b_8.action.slice(active_idx),
        old_log_prob=b_8.old_log_prob[active_idx],
        ref_raw=b_8.ref_raw[active_idx],
        reward=b_8.reward[active_idx],
        value=b_8.value[active_idx],
        active_stop_1=None if b_8.active_stop_1 is None else b_8.active_stop_1[active_idx],
        replan_mask=torch.ones(4, dtype=torch.bool),
    )

    m_mixed = t_mixed.update(b_8, generator=torch.Generator().manual_seed(perm_seed))
    m_only = t_only.update(b_4)
    assert m_mixed["active_frac"] == pytest.approx(0.5)
    assert m_only["kl_bc_total"] > 0.0
    for key in ("kl_bc_total", "ent_pi", "ent_cont", "actor_loss", "policy_loss", "actor_grad_norm"):
        assert m_mixed[key] == pytest.approx(m_only[key], rel=1e-5, abs=1e-5), (
            f"All-zero minibatch diluted {key!r}: mixed={m_mixed[key]} vs only={m_only[key]}"
        )
    assert t_mixed.w_kl_bc == pytest.approx(t_only.w_kl_bc, abs=1e-12)


def test_cli_v3_bundle_imag_reward_min_and_load_heads() -> None:
    """Regression (#13): load_v3_models_from_checkpoint wires imag_reward_min=-0.25 & load_heads=True."""
    mod = _load_rl_cli_module_for_test()
    if V3_CKPT.is_file():
        mtime_before = V3_CKPT.stat().st_mtime_ns
        b_wm = mod.load_v3_models_from_checkpoint(
            V3_CKPT, device="cpu", strict_v3=True, load_wm=True
        )
        assert b_wm["wm"] is not None
        assert b_wm["heads"] is not None
        assert b_wm["state_spec"] is b_wm["wm"].spec
        assert b_wm["imag_step"] is not None
        assert b_wm["imag_step"].footstep_walk is True
        assert b_wm["imag_step"].imag_reward_min == pytest.approx(-0.25)
        assert b_wm["imag_reward_min"] == pytest.approx(-0.25)
        assert b_wm["imag_step"].td_miss_threshold == pytest.approx(0.30)
        assert b_wm["imag_step"].body_contact_min_height == pytest.approx(0.12)

        b_sim = mod.load_v3_models_from_checkpoint(
            V3_CKPT, device="cpu", strict_v3=True, load_wm=False, load_heads=True
        )
        assert b_sim["wm"] is None
        assert b_sim["imag_step"] is None
        assert b_sim["heads"] is not None
        assert b_sim["state_spec"] is not None
        assert b_sim["state_spec"].xi_dim == 41
        assert b_sim["policy"] is not None
        assert b_sim["target_critic"] is not None
        assert b_sim["q0_full_np"] is not None and b_sim["q0_full_np"].shape == (29,)
        assert V3_CKPT.stat().st_mtime_ns == mtime_before


def test_cli_v3_bundle_footstep_termination_threshold_keys(tmp_path: Path) -> None:
    """Regression (#23): load_v3_models_from_checkpoint reads PolicyTrainerCfg threshold keys.

    Verifies:
      1. Canonical ``footstep_td_miss_threshold`` / ``footstep_body_contact_min_height`` keys
         flow into ``ImagStep`` and take precedence over legacy aliases.
      2. Explicit ``0.0`` values (disabling termination) are preserved rather than falling back.
      3. Legacy aliases ``td_miss_threshold`` / ``body_contact_min_height`` remain supported
         when canonical keys are absent or ``None`` (including ``0.0``).
      4. Omitted keys fall back to defaults ``(0.30, 0.12)``.
    """
    import dataclasses

    from supermimic.data.motion_convert import G1_JOINT_NAMES, load_g1_model
    from supermimic.deploy.export import constants_from_mjlab
    from supermimic.envs.mdp.rewards import TrackingRewardCfg
    from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
    from supermimic.kinematics.g1_fk import G1Kinematics
    from supermimic.policy.nets import Critic, CriticCfg, FootstepWalkPolicy, PolicyCfg
    from supermimic.world_model.heads import AnalyticHeads
    from supermimic.world_model.state_spec import StateSpecCfg
    from supermimic.world_model.world_model import WorldModel, WorldModelCfg

    mod = _load_rl_cli_module_for_test()

    pcfg = PolicyCfg(
        encoder_hidden=(16,),
        decoder_hidden=(16,),
        latent_dim=8,
        history=15,
        goal_dim=17,
        cmd_dim=17,
        footstep_walk=True,
        omni_walk=False,
        free_walk=False,
        adapt_hidden=(16,),
        adapt_dim=8,
        aux_xi_dim=6,
    )
    ccfg = CriticCfg(
        hidden=(16,),
        footstep_walk=True,
        omni_walk=False,
        free_walk=False,
        err_dim=84,
        xi_dim=41,
        twin=True,
        use_layernorm=True,
        ema_tau=0.01,
    )
    ss_cfg = StateSpecCfg(omni_walk=True)
    wm_cfg = WorldModelCfg(
        hidden=(16,),
        term_hidden=(8,),
        state_spec=ss_cfg,
        omni_walk=True,
        use_contact_head=True,
        contact_hidden=(8,),
    )

    c = constants_from_mjlab(list(G1_JOINT_NAMES))
    q0_full = torch.as_tensor(c["default_joint_pos"], dtype=torch.float32)
    g1_model = load_g1_model()
    jnt_rng = torch.as_tensor(g1_model.jnt_range[1:], dtype=torch.float32)
    mid, half = jnt_rng.mean(-1), 0.5 * (jnt_rng[:, 1] - jnt_rng[:, 0])
    soft_full = torch.stack([mid - 0.9 * half, mid + 0.9 * half], dim=-1)
    heads = AnalyticHeads(
        G1Kinematics(g1_model, device="cpu"),
        TRACKED_BODIES,
        ANCHOR_BODY,
        ROOT_BODY,
        soft_full,
        q0_full,
        TrackingRewardCfg(footstep_walk=True, stand_pelvis_z=0.757),
    )

    policy_sd = FootstepWalkPolicy(pcfg).state_dict()
    critic_sd = Critic(ccfg, pcfg=pcfg).state_dict()
    wm_sd = WorldModel(wm_cfg, heads, "cpu").state_dict()

    base_cfg = {
        "footstep_walk": True,
        "env": {"obs_history": 15, "stand_pelvis_z": 0.757, "lock_waist": False},
        "policy": dataclasses.asdict(pcfg),
        "critic": dataclasses.asdict(ccfg),
        "world_model": dataclasses.asdict(wm_cfg),
    }

    cases: list[tuple[str, dict[str, Any], float, float, float]] = [
        (
            "canonical_non_default",
            {
                "imag_reward_min": -0.40,
                "footstep_td_miss_threshold": 0.42,
                "footstep_body_contact_min_height": 0.18,
                "td_miss_threshold": 0.99,
                "body_contact_min_height": 0.88,
            },
            0.42,
            0.18,
            -0.40,
        ),
        (
            "explicit_zero",
            {
                "imag_reward_min": 0.0,
                "footstep_td_miss_threshold": 0.0,
                "footstep_body_contact_min_height": 0.0,
                "td_miss_threshold": 0.55,
                "body_contact_min_height": 0.25,
            },
            0.0,
            0.0,
            0.0,
        ),
        (
            "legacy_alias_fallback",
            {
                "footstep_td_miss_threshold": None,
                "td_miss_threshold": 0.37,
                "body_contact_min_height": 0.0,
            },
            0.37,
            0.0,
            -0.25,
        ),
        (
            "defaults_when_missing",
            {},
            0.30,
            0.12,
            -0.25,
        ),
    ]

    for name, pt_cfg, exp_td, exp_bc, exp_irm in cases:
        ckpt_path = tmp_path / f"v3_{name}.pt"
        ck = {
            "config": {**base_cfg, "policy_trainer": pt_cfg},
            "policy": policy_sd,
            "critic": critic_sd,
            "target_critic": critic_sd,
            "wm": wm_sd,
        }
        torch.save(ck, ckpt_path)
        bundle = mod.load_v3_models_from_checkpoint(
            ckpt_path, device="cpu", strict_v3=True, load_wm=True
        )
        imag_step = bundle["imag_step"]
        assert imag_step is not None
        assert imag_step.footstep_walk is True
        assert imag_step.td_miss_threshold == pytest.approx(exp_td), name
        assert imag_step.body_contact_min_height == pytest.approx(exp_bc), name
        assert imag_step.imag_reward_min == pytest.approx(exp_irm), name
        assert bundle["imag_reward_min"] == pytest.approx(exp_irm), name


def test_cuda_generator_device_compatibility_in_sampler_rl() -> None:
    """sample_hybrid_action and SamplerRLTrainer.train_step accept both CPU and CUDA generators."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from supermimic.imagination.sampler_rl_trainer import (
        FootstepSamplerRLCfg,
        SamplerRLTrainer,
        sample_hybrid_action,
    )
    from supermimic.policy.footstep_planner_net import FootstepSamplerNet, FootstepSamplerNetCfg

    dev = torch.device("cuda:0")
    net_cfg = FootstepSamplerNetCfg(use_contact_xi=True)
    actor = FootstepSamplerNet(net_cfg).to(dev)
    bsz = 4
    sb_cpu = _make_start_batch(bsz, seed=11)

    for gen_device in ("cpu", "cuda:0"):
        gen = torch.Generator(device=gen_device).manual_seed(123)
        raw = actor.forward_raw(
            sb_cpu.obs_state.to(dev),
            sb_cpu.path_waypoints.to(dev),
            sb_cpu.obs_tubes.to(dev),
            apply_xi_aug=False,
        )
        act = sample_hybrid_action(
            raw,
            sb_cpu.obs_state.to(dev),
            deterministic=False,
            generator=gen,
        )
        assert act.steps_4.device.type == "cuda"
        assert torch.isfinite(act.log_prob).all()

        rl_cfg = FootstepSamplerRLCfg(
            algo="ppo",
            horizon=4,
            ppo_epochs=2,
            num_minibatches=2,
            use_landability=False,
        )
        trainer = SamplerRLTrainer(
            FootstepSamplerNet(net_cfg),
            _DirectionalStubBackend(gamma=rl_cfg.gamma),
            cfg=rl_cfg,
            device=dev,
        )
        metrics = trainer.train_step(sb_cpu, generator=gen, horizon=4)
        assert math.isfinite(metrics["reward_mean"])
        assert math.isfinite(metrics["actor_loss"])
        assert math.isfinite(metrics["critic_loss"])


def test_train_cli_export_atol_arg_parse() -> None:
    """train subcommand exposes --export-atol and reward/KL/LR tuning flags with backward-compatible defaults."""
    mod = _load_rl_cli_module_for_test()
    parser = mod.build_arg_parser()
    ns_def = parser.parse_args(["train", "--out-dir", "/tmp/unused_rl_out"])
    assert ns_def.export_atol == pytest.approx(1.0e-5)
    assert ns_def.lr_schedule == "constant"
    assert ns_def.w_landability == pytest.approx(2.0)
    assert ns_def.w_far_obs_dcbf == pytest.approx(3.0)
    assert ns_def.w_wm_return == pytest.approx(1.0)
    assert ns_def.w_v_h == pytest.approx(1.0)
    assert ns_def.kl_bc_target == pytest.approx(0.15)
    assert ns_def.best_ema_alpha == pytest.approx(1.0)
    ns_custom = parser.parse_args(
        [
            "train",
            "--out-dir",
            "/tmp/unused_rl_out",
            "--export-atol",
            "1e-4",
            "--lr-schedule",
            "cosine",
            "--min-lr-ratio",
            "0.15",
            "--w-landability",
            "0.25",
            "--w-far-obs-dcbf",
            "30.0",
            "--w-wm-return",
            "4.0",
            "--w-v-h",
            "3.0",
            "--kl-bc-target",
            "0.30",
            "--kl-bc-min",
            "0.01",
            "--best-ema-alpha",
            "0.1",
        ]
    )
    assert ns_custom.export_atol == pytest.approx(1.0e-4)
    assert ns_custom.lr_schedule == "cosine"
    assert ns_custom.w_landability == pytest.approx(0.25)
    assert ns_custom.w_far_obs_dcbf == pytest.approx(30.0)
    assert ns_custom.w_wm_return == pytest.approx(4.0)
    assert ns_custom.w_v_h == pytest.approx(3.0)
    assert ns_custom.kl_bc_target == pytest.approx(0.30)
    assert ns_custom.kl_bc_min == pytest.approx(0.01)
    assert ns_custom.best_ema_alpha == pytest.approx(0.1)
