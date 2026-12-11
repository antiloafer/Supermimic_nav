"""Unit and integration tests for Milestone M1 (``LandabilityHead``).

Covers spec §5.2.5, §5.2.6, §5.4 and Decisions C1–C4, D2, E1 across:
  1. Config & preset invariants (``LandabilityCfg``, 170-D ``WorldModelCfg``,
     ``tyro.cli`` explicit ablation override preservation, ``ReplayRecorder`` default OFF).
  2. ``LandabilityHead`` 71->8 forward shapes (1-D / 2-D / 3-D), shared dimension constants,
     strict non-negativity (``softplus``), probability bounds, smooth differentiability w.r.t.
     ``(dx_1, dy_1, dpsi_1, T_1)``, ``has_u2_mask=0`` invariance & zero grad into ``u_2/stop_2``,
     constant-column normalizer safety, temperature scaling, and ``DynamicsMLP``/``FootContactHead``
     decoupling.
  3. ``25 x 25`` grid heatmap (``query_grid``), PyTorch vs batched ``predict_tensor`` vs pure
     NumPy parity, and bidirectional ``0.15 m`` anti-crossover + asymmetric yaw + ``1.35``
     ellipsoid mask exact parity with ``spatiotemporal_astar.check_step_kinematics``.
  4. ``xi_hat[0:6]`` training-only augmentation (Gaussian noise + full 6-D modality dropout).
  5. Pure real-sim provenance gate (``label_source == "real_sim"``) and strict cross-checkpoint
     ``policy_ckpt_sha`` anti-mixing (``footstep_walk_v2`` vs ``footstep_walk_v3``), plus
     lossless multi-buffer merge.
  6. ``pushed_in_step`` filtering (weights & normalizer immune to corrupted pushed labels),
     grouped train/val split without ``phi=0``/``mid_swing`` leakage, and 6-bucket evaluation.
  7. End-to-end synthetic separable overfitting (``AUROC >= 0.88``), temperature calibration
     (``fit_temperature``), tie-aware & single-class safe AUROC, exact ``compute_high_risk_fpr``,
     online ``StepOutcomeThresholds`` switching without retraining, and gate report formatting.
  8. ONNX export (``ir_version <= 9``, no external data, dynamic batch ``B=1, 3, 625``), PyTorch
     vs ONNX & pure NumPy ``.npz`` alignment (``< 1e-5`` across all activations), checkpoint
     roundtrip, and CPU latency sanity check.
  9. CLI smoke tests for ``scripts/train/train_landability.py`` (``--help``, end-to-end
     ``train -> eval -> export``, cross-SHA rejection in ``train`` & ``eval``).
 10. Subprocess zero-dependency isolation tests for ``planner.landability_np``,
     ``world_model.landability``, ``world_model.landability_trainer``, and ``train_landability.py``.
"""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import tyro

from supermimic.data.landability_collect_mix import (
    BUCKET_BOUNDARY,
    BUCKET_MOMENTUM,
    BUCKET_NATURAL,
    BUCKET_UNIFORM,
    BUCKET_UNKNOWN,
    SRC_BOUNDARY,
    SRC_MOMENTUM_BREAK,
    SRC_NATURAL_BOUT,
    SRC_NATURAL_IID,
    SRC_UNIFORM,
    SRC_UNKNOWN,
)
from supermimic.data.step_outcome_buffer import (
    CONTACT_XI_DIM,
    DEFAULT_STEP_OUTCOME_THRESHOLDS,
    LABEL_SOURCE_REAL_SIM,
    LANDABILITY_INPUT_DIM,
    LANDABILITY_MARGIN_DIM,
    LEG_JOINT_DIM,
    OBS_STATE_CORE_DIM,
    STEP_QUERY_DIM,
    StepOutcomeBuffer,
    StepOutcomeThresholds,
)
from supermimic.planner import (
    FOOT_LEFT,
    FOOT_RIGHT,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_LATERAL_Y,
    LANDABILITY_BASE_STATE_DIM,
    LANDABILITY_CONTACT_XI_DIM,
    LANDABILITY_LABEL_SOURCE_REAL_SIM,
    LANDABILITY_LEG_JOINT_DIM,
    LANDABILITY_MARGIN_NAMES,
    LANDABILITY_OBS_CORE_DIM,
    LANDABILITY_OUTPUT_DIM,
    LANDABILITY_QUERY_DIM,
    LANDABILITY_SCHEMA_VERSION,
    NumpyLandabilityHead,
    check_step_kinematics,
    compute_step_grid_valid_mask_np,
)
from supermimic.planner import (
    LANDABILITY_INPUT_DIM as NP_LANDABILITY_INPUT_DIM,
)
from supermimic.planner import (
    LANDABILITY_MARGIN_DIM as NP_LANDABILITY_MARGIN_DIM,
)
from supermimic.world_model.dynamics import DynamicsMLP
from supermimic.world_model.landability import (
    LandabilityCfg,
    LandabilityHead,
    LandabilityOutput,
    export_landability_numpy,
    export_landability_onnx,
    run_onnx_landability,
)
from supermimic.world_model.landability_trainer import (
    LandabilityDataset,
    LandabilityTrainer,
    _concat_datasets,
    _select_val_groups,
    calib_bucket_mask,
    compute_auroc,
    compute_brier,
    compute_ece,
    compute_high_risk_fpr,
    dataset_from_step_outcome_buffer,
    evaluate_landability,
    fit_temperature,
    format_gate_report,
    load_and_merge_step_outcome_buffers,
    load_step_outcome_payload,
    parse_calib_buckets,
    predicted_feasible_from_margins,
    recompute_feasible_labels,
    split_train_val_dataset,
)
from supermimic.world_model.state_spec import StateSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
CLI_SCRIPT = REPO_ROOT / "scripts/train/train_landability.py"

SHA_V2 = "v2_" + "a" * 61
SHA_V3 = "v3_" + "b" * 61


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _make_base_state_np(*, left_swing: bool = True, seed: int = 0) -> np.ndarray:
    """Create a realistic 59-D onboard-observable base state vector."""
    rng = np.random.default_rng(seed)
    base = np.zeros(LANDABILITY_BASE_STATE_DIM, dtype=np.float32)
    base[0] = 1.0 if left_swing else 0.0
    base[1] = 0.0 if left_swing else 1.0
    base[2] = 0.0
    phi = 0.15
    t_dur = 0.42
    base[3] = math.sin(math.pi * phi)
    base[4] = math.cos(math.pi * phi)
    base[5] = (1.0 - phi) * t_dur
    sign_y = 1.0 if left_swing else -1.0
    # sw_pose [6:11]: [x, y, z, cos, sin]
    base[6:11] = [0.02, sign_y * 0.24, 0.04, 1.0, 0.0]
    # sw_vel [11:14]
    base[11:14] = [0.35, 0.0, 0.12]
    # pel_pose [14:19]
    base[14:19] = [0.05, sign_y * 0.11, 0.75, 1.0, 0.0]
    # v_com_xy [19:21] & xi_dcm_xy [21:23]
    base[19:21] = [0.30, 0.02 * sign_y]
    base[21:23] = [0.13, sign_y * 0.115]
    # proj_grav [23:26] & ang_vel_b [26:29]
    base[23:26] = [0.01, -0.01, -0.9999]
    base[26:29] = rng.normal(scale=0.05, size=3).astype(np.float32)
    # q_legs [29:41], dq_legs [41:53], xi_contact [53:59]
    base[29:41] = rng.normal(scale=0.25, size=12).astype(np.float32)
    base[41:53] = rng.normal(scale=0.40, size=12).astype(np.float32)
    base[53:59] = rng.normal(scale=0.35, size=6).astype(np.float32)
    return base


def _make_random_inputs(
    *lead_shape: int,
    seed: int = 0,
    has_u2_prob: float = 0.7,
) -> torch.Tensor:
    """Create random 71-D query inputs with valid cos/sin yaw entries and binary has_u2."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((*lead_shape, LANDABILITY_INPUT_DIM), generator=gen, dtype=torch.float32) * 0.5
    # One-hot mode
    mode_is_left = torch.rand(lead_shape, generator=gen) > 0.5
    x[..., 0:3] = 0.0
    x[..., 0] = mode_is_left.float()
    x[..., 1] = (~mode_is_left).float()
    # Query u1 = [dx1, dy1, cos(dpsi1), sin(dpsi1)], t1_dur, stop_1
    dpsi1 = (torch.rand(lead_shape, generator=gen) - 0.5) * 0.6
    x[..., 59] = torch.rand(lead_shape, generator=gen) * 0.55 - 0.20
    sign_y = torch.where(mode_is_left, 1.0, -1.0)
    x[..., 60] = sign_y * (0.15 + 0.20 * torch.rand(lead_shape, generator=gen))
    x[..., 61] = torch.cos(dpsi1)
    x[..., 62] = torch.sin(dpsi1)
    x[..., 63] = 0.30 + 0.25 * torch.rand(lead_shape, generator=gen)
    x[..., 64] = (torch.rand(lead_shape, generator=gen) < 0.1).float()
    # u2, stop_2, has_u2
    dpsi2 = (torch.rand(lead_shape, generator=gen) - 0.5) * 0.6
    x[..., 65] = torch.rand(lead_shape, generator=gen) * 0.40 - 0.10
    x[..., 66] = -sign_y * (0.15 + 0.20 * torch.rand(lead_shape, generator=gen))
    x[..., 67] = torch.cos(dpsi2)
    x[..., 68] = torch.sin(dpsi2)
    x[..., 69] = (torch.rand(lead_shape, generator=gen) < 0.15).float()
    x[..., 70] = (torch.rand(lead_shape, generator=gen) < has_u2_prob).float()
    return x


def _make_synthetic_step_outcome_buffer(
    num_steps: int = 400,
    *,
    seed: int = 123,
    policy_ckpt_sha: str = SHA_V3,
    capacity: int | None = None,
    mid_valid_frac: float = 0.85,
    pushed_frac: float = 0.15,
    retarget_frac: float = 0.20,
    corrupt_pushed: bool = False,
    noise_scale: float = 0.08,
    thresholds: StepOutcomeThresholds = DEFAULT_STEP_OUTCOME_THRESHOLDS,
    cmd_source_u1: torch.Tensor | None = None,
    cmd_source_u2: torch.Tensor | None = None,
    env_bucket: torch.Tensor | None = None,
) -> StepOutcomeBuffer:
    """Build a deterministic, physically separable pure real-sim ``StepOutcomeBuffer``."""
    gen = torch.Generator().manual_seed(seed)
    n = int(num_steps)
    cap = n if capacity is None else int(capacity)
    buf = StepOutcomeBuffer(cap, "cpu", policy_ckpt_sha=policy_ckpt_sha, thresholds=thresholds)

    modes = (torch.arange(n) % 2).to(torch.int8)
    sign_y = torch.where(modes == 0, 1.0, -1.0)
    t1_dur = 0.32 + 0.22 * torch.rand(n, generator=gen)
    dx1 = -0.20 + 0.58 * torch.rand(n, generator=gen)
    dy_out = 0.15 + 0.21 * torch.rand(n, generator=gen)
    dy1 = sign_y * dy_out
    dpsi1 = sign_y * (-0.20 + 0.64 * torch.rand(n, generator=gen))
    stop1 = (torch.rand(n, generator=gen) < 0.10).float()

    has_u2 = (torch.rand(n, generator=gen) < 0.80).float()
    dx2 = (-0.12 + 0.42 * torch.rand(n, generator=gen)) * has_u2
    dy2 = (-sign_y * (0.16 + 0.18 * torch.rand(n, generator=gen))) * has_u2
    dpsi2 = (-sign_y * (-0.15 + 0.45 * torch.rand(n, generator=gen)))
    c2 = torch.cos(dpsi2) * has_u2
    s2 = torch.sin(dpsi2) * has_u2
    stop2 = torch.where(has_u2 > 0.5, (torch.rand(n, generator=gen) < 0.15).float(), torch.ones(n))

    start_query = torch.stack(
        [dx1, dy1, torch.cos(dpsi1), torch.sin(dpsi1), t1_dur, stop1, dx2, dy2, c2, s2, stop2, has_u2],
        dim=-1,
    )

    v_com_x = -0.2 + 0.9 * torch.rand(n, generator=gen)
    v_com_y = (torch.rand(n, generator=gen) - 0.5) * 0.4
    tilt_init = torch.rand(n, generator=gen) * 0.22

    start_core = torch.zeros(n, OBS_STATE_CORE_DIM, dtype=torch.float32)
    start_core[:, 0] = (modes == 0).float()
    start_core[:, 1] = (modes == 1).float()
    start_core[:, 3] = 0.0  # sin(0)
    start_core[:, 4] = 1.0  # cos(0)
    start_core[:, 5] = t1_dur
    start_core[:, 6] = 0.02 * torch.randn(n, generator=gen)
    start_core[:, 7] = sign_y * 0.24
    start_core[:, 9] = 1.0
    start_core[:, 15] = sign_y * 0.12
    start_core[:, 16] = 0.75
    start_core[:, 17] = 1.0
    start_core[:, 19] = v_com_x
    start_core[:, 20] = v_com_y
    start_core[:, 21] = start_core[:, 14] + v_com_x / 3.6
    start_core[:, 22] = start_core[:, 15] + v_com_y / 3.6
    start_core[:, 23] = torch.sin(tilt_init)
    start_core[:, 25] = -torch.cos(tilt_init)
    start_core[:, 26:29] = 0.10 * torch.randn(n, 3, generator=gen)

    start_q = 0.08 * torch.randn(n, LEG_JOINT_DIM, generator=gen)
    start_q[:, 0] += 0.6 * dx1
    start_q[:, 1] += 0.5 * (dy1 - sign_y * 0.24)
    start_q[:, 2] += 0.4 * dpsi1
    start_q[:, 3] += 0.5 * dx1.abs()
    start_q[:, 6] -= 0.4 * dx1
    start_dq = 0.08 * torch.randn(n, LEG_JOINT_DIM, generator=gen)
    start_dq[:, 0] += 0.5 * v_com_x
    start_dq[:, 1] += 0.5 * v_com_y
    start_xi = 0.35 * torch.randn(n, CONTACT_XI_DIM, generator=gen)
    mu_mean = 0.5 * (start_xi[:, 0] + start_xi[:, 1])

    # Smooth physical risk score correlated with step reach, speed, tilt, duration & friction.
    step_reach = torch.sqrt((dx1 / 0.35) ** 2 + ((dy_out - 0.24) / 0.14) ** 2 + (dpsi1 / 0.45) ** 2)
    speed_mismatch = torch.abs(dx1 / t1_dur - v_com_x)
    raw_risk = (
        1.45 * (step_reach - 0.72)
        + 0.75 * (speed_mismatch - 0.45)
        + 3.20 * (tilt_init - 0.11)
        + 0.55 * (0.43 - t1_dur) / 0.10
        - 0.18 * mu_mean
    )
    risk = raw_risk + noise_scale * torch.randn(n, generator=gen)

    # Map risk smoothly to realistic non-negative 6-D margins & fall label (~50% feasible).
    sig_r = torch.sigmoid(3.5 * risk)
    e_land_xy = (0.012 + 0.085 * sig_r + 0.002 * torch.rand(n, generator=gen)).clamp_min(1e-4)
    e_land_yaw = (0.030 + 0.220 * sig_r + 0.005 * torch.rand(n, generator=gen)).clamp_min(1e-4)
    peak_tilt = (
        0.080 + 0.280 * sig_r + 0.250 * torch.relu(risk - 0.25) + 0.005 * torch.rand(n, generator=gen)
    ).clamp_min(1e-4)
    max_slip = (0.006 + 0.065 * sig_r + 0.002 * torch.rand(n, generator=gen)).clamp_min(1e-4)
    max_torque_ratio = (0.42 + 0.72 * sig_r + 0.01 * torch.rand(n, generator=gen)).clamp_min(1e-4)
    e_dcm = (0.020 + 0.140 * sig_r + 0.004 * torch.rand(n, generator=gen)).clamp_min(1e-4)
    fell = risk > 0.60

    # Mid-swing snapshot shares same underlying step kinematics + phase progression.
    mid_phi = 0.15 + 0.45 * torch.rand(n, generator=gen)
    mid_core = start_core.clone()
    mid_core[:, 3] = torch.sin(math.pi * mid_phi)
    mid_core[:, 4] = torch.cos(math.pi * mid_phi)
    mid_core[:, 5] = (1.0 - mid_phi) * t1_dur
    mid_core[:, 6] = start_core[:, 6] + mid_phi * dx1 * 0.5
    mid_core[:, 8] = 0.06 * torch.sin(math.pi * mid_phi)
    mid_q = start_q + 0.05 * torch.randn(n, LEG_JOINT_DIM, generator=gen)
    mid_dq = start_dq + 0.05 * torch.randn(n, LEG_JOINT_DIM, generator=gen)
    mid_xi = start_xi.clone()
    mid_query = start_query.clone()
    mid_valid = torch.rand(n, generator=gen) < mid_valid_frac

    pushed = torch.rand(n, generator=gen) < pushed_frac
    retargeted = torch.rand(n, generator=gen) < retarget_frac
    # Guarantee at least one entry in each bucket when n >= 16 and frac > 0.
    if n >= 16:
        if pushed_frac > 0.0 and not pushed.any():
            pushed[0] = True
        if pushed_frac < 1.0 and pushed.all():
            pushed[-1] = False
        if retarget_frac > 0.0 and not retargeted.any():
            retargeted[1] = True
        if retarget_frac < 1.0 and retargeted.all():
            retargeted[-2] = False
        if mid_valid_frac > 0.0 and not mid_valid.any():
            mid_valid[2] = True
        if mid_valid_frac < 1.0 and mid_valid.all():
            mid_valid[-3] = False

    if corrupt_pushed and pushed.any():
        start_core[pushed] = start_core[pushed] + 500.0
        mid_core[pushed] = mid_core[pushed] - 500.0
        e_land_xy[pushed] = 9.5
        e_land_yaw[pushed] = 3.0
        peak_tilt[pushed] = 1.45
        max_slip[pushed] = 4.2
        max_torque_ratio[pushed] = 7.5
        e_dcm[pushed] = 6.0
        fell[pushed] = ~fell[pushed]

    contacts = torch.stack([(modes == 1).float(), (modes == 0).float()], dim=-1)
    buf.write_masked(
        torch.ones(n, dtype=torch.bool),
        start_obs_state_core=start_core,
        start_q_legs=start_q,
        start_dq_legs=start_dq,
        start_xi_contact=start_xi,
        start_query=start_query,
        start_mode=modes,
        start_phi=torch.zeros(n, dtype=torch.float32),
        start_contacts=contacts,
        mid_obs_state_core=mid_core,
        mid_q_legs=mid_q,
        mid_dq_legs=mid_dq,
        mid_xi_contact=mid_xi,
        mid_query=mid_query,
        mid_mode=modes,
        mid_phi=mid_phi,
        mid_contacts=contacts,
        mid_valid=mid_valid,
        retargeted_before_mid=retargeted & (mid_phi > 0.35),
        retargeted_after_mid=retargeted & (mid_phi <= 0.35),
        e_land_xy=e_land_xy,
        e_land_yaw=e_land_yaw,
        e_dcm=e_dcm,
        peak_tilt=peak_tilt,
        max_slip=max_slip,
        max_torque_ratio=max_torque_ratio,
        fell=fell,
        end_phi=torch.where(fell, torch.full((n,), 0.6), torch.ones(n)),
        step_ticks=torch.full((n,), 20, dtype=torch.int32),
        pushed_in_step=pushed,
        retargeted_in_step=retargeted,
        end_contacts=torch.ones(n, 2, dtype=torch.float32),
        contacts_valid=torch.ones(n, dtype=torch.bool),
        stance_contact_frac=torch.ones(n, dtype=torch.float32),
        swing_contact_frac=torch.full((n,), 0.05, dtype=torch.float32),
        cmd_source_u1=cmd_source_u1,
        cmd_source_u2=cmd_source_u2,
        env_bucket=env_bucket,
    )
    return buf


def _clean_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("MUJOCO_GL", None)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)
    return env


def _run_isolated_python(code: str, *, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=_clean_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc


# ---------------------------------------------------------------------------
# 1. Config & Preset Invariants (config.py & ReplayRecorder)
# ---------------------------------------------------------------------------


def test_landability_cfg_defaults_and_footstep_preset_170d_invariant() -> None:
    """LandabilityCfg defaults match spec, and footstep_walk preset keeps 170-D WM layout."""
    from supermimic.config import LandabilityCfg as CfgLandabilityCfg
    from supermimic.config import TrainConfig

    assert CfgLandabilityCfg is LandabilityCfg
    base_cfg = TrainConfig()
    lc = base_cfg.landability
    assert isinstance(lc, LandabilityCfg)
    assert lc.hidden_dims == (128, 128)
    assert lc.activation == "silu"
    assert lc.dropout == pytest.approx(0.0)
    assert lc.softplus_beta == pytest.approx(1.0)
    assert lc.xi_noise_std == pytest.approx(0.05)
    assert lc.xi_dropout_prob == pytest.approx(0.15)
    assert lc.w_feasible_bce == pytest.approx(1.0)
    assert lc.w_margin_huber == pytest.approx(1.0)
    assert lc.margin_weights == (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    assert lc.margin_huber_beta == pytest.approx(0.1)
    assert lc.w_fall_bce == pytest.approx(1.0)
    assert lc.auto_pos_weight is True
    assert lc.pos_weight_max == pytest.approx(10.0)
    assert lc.lr == pytest.approx(1.0e-3)
    assert lc.min_lr_ratio == pytest.approx(0.05)
    assert lc.weight_decay == pytest.approx(1.0e-4)
    assert lc.grad_clip == pytest.approx(1.0)
    assert lc.batch_size == 512
    assert lc.epochs == 30
    assert lc.val_fraction == pytest.approx(0.15)
    assert lc.seed == 42
    assert lc.exclude_pushed is True
    assert lc.include_mid_swing is True
    assert lc.calibrate_temperature is True
    assert lc.ece_num_bins == 15
    assert lc.high_risk_tilt_deg == pytest.approx(20.0)
    assert lc.decision_threshold == pytest.approx(0.5)
    assert lc.gate_auroc_min == pytest.approx(0.88)
    assert lc.gate_ece_max == pytest.approx(0.05)
    assert lc.gate_high_risk_fpr_max == pytest.approx(0.05)
    assert lc.buffer_capacity == 262144
    assert lc.boundary_explore_ratio == pytest.approx(0.20)
    assert lc.collect_step_scale == pytest.approx(1.0)
    assert lc.collect_boundary_step_scale == pytest.approx(1.0)
    assert lc.collect_retarget_prob == pytest.approx(0.25)

    # Footstep preset keeps shared 170-D DynamicsMLP input layout untouched.
    fs_cfg = TrainConfig(footstep_walk=True)
    fs_cfg.apply_footstep_walk_preset()
    assert fs_cfg.world_model.omni_walk is True
    spec = StateSpec(fs_cfg.world_model.state_spec, device="cpu")
    assert spec.xi_dim == 41
    dyn = DynamicsMLP(xi_dim=spec.xi_dim, hidden=(16,), use_prev_action=fs_cfg.world_model.omni_walk)
    assert dyn.mlp.net[0].in_features == 170
    assert fs_cfg.wm_trainer.window == 12
    assert fs_cfg.landability == LandabilityCfg()


def test_tyro_cli_explicit_ablation_and_landability_overrides() -> None:
    """tyro.cli keeps footstep_walk ablation overrides and landability.* flag overrides intact."""
    from supermimic.config import TrainConfig

    argv = [
        "--footstep-walk",
        "--world-model.no-use-contact-head",
        "--world-model.fk-foot-loss-weight",
        "0.0",
        "--wm-trainer.window",
        "8",
        "--policy-trainer.critic-loss-type",
        "mse",
        "--landability.hidden-dims",
        "64",
        "32",
        "--landability.activation",
        "gelu",
        "--landability.no-exclude-pushed",
        "--landability.epochs",
        "12",
        "--landability.lr",
        "5e-4",
    ]
    cfg = tyro.cli(TrainConfig, args=argv)
    # Re-applying preset must stay idempotent and keep explicit CLI overrides.
    cfg.apply_footstep_walk_preset(argv=argv)
    assert cfg.footstep_walk is True
    assert cfg.world_model.use_contact_head is False
    assert cfg.world_model.fk_foot_loss_weight == pytest.approx(0.0)
    assert cfg.wm_trainer.window == 8
    assert cfg.policy_trainer.critic_loss_type == "mse"
    assert cfg.landability.hidden_dims == (64, 32)
    assert cfg.landability.activation == "gelu"
    assert cfg.landability.exclude_pushed is False
    assert cfg.landability.epochs == 12
    assert cfg.landability.lr == pytest.approx(5e-4)
    spec = StateSpec(cfg.world_model.state_spec, device="cpu")
    assert 71 + 29 + 29 + spec.xi_dim == 170


def test_replay_recorder_default_record_step_outcomes_is_false() -> None:
    """ReplayRecorder keeps record_step_outcomes=False by default (zero extra VRAM)."""
    # Import supermimic.envs before recorder (pre-existing recorder <-> tracking_env_cfg cycle).
    import supermimic.envs  # noqa: F401
    from supermimic.data.recorder import ReplayRecorderCfg

    cfg = ReplayRecorderCfg()
    assert bool(cfg.params.get("record_step_outcomes", False)) is False
    assert int(cfg.params.get("step_outcome_capacity", 0)) == 0


# ---------------------------------------------------------------------------
# 2. Model Forward, Shapes, Non-negativity, Differentiability & has_u2_mask=0
# ---------------------------------------------------------------------------


def test_dimension_constants_shared_and_consistent() -> None:
    """Dimension constants match StepOutcomeBuffer (29+12+12+6+12=71, 7 margins, 8 outputs)."""
    assert OBS_STATE_CORE_DIM == 29 == LANDABILITY_OBS_CORE_DIM
    assert LEG_JOINT_DIM == 12 == LANDABILITY_LEG_JOINT_DIM
    assert CONTACT_XI_DIM == 6 == LANDABILITY_CONTACT_XI_DIM
    assert STEP_QUERY_DIM == 12 == LANDABILITY_QUERY_DIM
    assert (
        OBS_STATE_CORE_DIM + LEG_JOINT_DIM + LEG_JOINT_DIM + CONTACT_XI_DIM
        == 59
        == LANDABILITY_BASE_STATE_DIM
    )
    assert LANDABILITY_BASE_STATE_DIM + STEP_QUERY_DIM == 71
    assert LANDABILITY_INPUT_DIM == 71 == NP_LANDABILITY_INPUT_DIM
    assert LANDABILITY_MARGIN_DIM == 7 == NP_LANDABILITY_MARGIN_DIM
    assert LANDABILITY_OUTPUT_DIM == 8
    assert LABEL_SOURCE_REAL_SIM == "real_sim" == LANDABILITY_LABEL_SOURCE_REAL_SIM
    assert LANDABILITY_MARGIN_NAMES == (
        "e_land_xy",
        "e_land_yaw",
        "peak_tilt",
        "max_slip",
        "torque_ratio",
        "e_dcm",
        "p_fall",
    )


def test_forward_shapes_non_negativity_and_probability_bounds() -> None:
    """Supports 1-D (71,), 2-D (B, 71), and 3-D (B, M, 71) with softplus >= 0 & probs in (0, 1)."""
    torch.manual_seed(0)
    model = LandabilityHead(LandabilityCfg(hidden_dims=(64, 64), activation="silu")).eval()
    np_head, _ = export_landability_numpy(model, verify=False)

    for lead in ((), (5,), (3, 4)):
        x = _make_random_inputs(*lead, seed=len(lead) + 1)
        out = model(x)
        assert isinstance(out, LandabilityOutput)
        assert out.feasible_logit.shape == lead
        assert out.feasible_prob.shape == lead
        assert out.raw_margins_6.shape == (*lead, 6)
        assert out.margins_6.shape == (*lead, 6)
        assert out.p_fall_logit.shape == lead
        assert out.p_fall.shape == lead
        assert out.margins.shape == (*lead, 7)
        assert out.predictions.shape == (*lead, 8)
        assert out.raw_output.shape == (*lead, 8)
        assert model.forward_raw(x).shape == (*lead, 8)
        assert model.predict_tensor(x).shape == (*lead, 8)

        assert torch.all(out.margins_6 >= 0.0)
        assert torch.all((out.feasible_prob > 0.0) & (out.feasible_prob < 1.0))
        assert torch.all((out.p_fall > 0.0) & (out.p_fall < 1.0))
        torch.testing.assert_close(
            out.predictions,
            torch.cat(
                [out.feasible_prob.unsqueeze(-1), out.margins_6, out.p_fall.unsqueeze(-1)], dim=-1
            ),
            atol=1e-7,
            rtol=0.0,
        )

        # Pure NumPy matching shapes.
        x_np = x.numpy()
        assert np_head.forward_raw(x_np).shape == (*lead, 8)
        assert np_head.predict(x_np).shape == (*lead, 8)

    # Large negative bias forces strongly negative raw margins -> softplus stays >= 0 & finite.
    with torch.no_grad():
        for m in reversed(list(model.modules())):
            if isinstance(m, torch.nn.Linear):
                m.bias.fill_(-50.0)
                break
    out_neg = model(_make_random_inputs(8, seed=9))
    assert torch.isfinite(out_neg.predictions).all()
    assert torch.all(out_neg.margins_6 >= 0.0)


def test_smooth_differentiability_wrt_u1_and_t1() -> None:
    """Gradients w.r.t. continuous (dx_1, dy_1, dpsi_1, T_1) are finite & non-zero."""
    torch.manual_seed(11)
    model = LandabilityHead(LandabilityCfg(hidden_dims=(64, 64), activation="silu")).eval()
    base = torch.from_numpy(_make_base_state_np(left_swing=True, seed=3)).unsqueeze(0).repeat(4, 1)

    for target_name in ("feasible_logit", "margins_6", "p_fall_logit"):
        dx1 = torch.tensor([0.10, 0.22, -0.05, 0.30], requires_grad=True)
        dy1 = torch.tensor([0.22, 0.24, 0.18, 0.28], requires_grad=True)
        dpsi1 = torch.tensor([0.05, -0.10, 0.20, 0.12], requires_grad=True)
        t1 = torch.tensor([0.36, 0.42, 0.48, 0.40], requires_grad=True)
        stop1 = torch.zeros(4)
        u2 = torch.tensor([[0.15, -0.24, 1.0, 0.0]]).repeat(4, 1)
        stop2 = torch.zeros(4)
        has_u2 = torch.ones(4)
        query = torch.cat(
            [
                dx1.unsqueeze(-1),
                dy1.unsqueeze(-1),
                torch.cos(dpsi1).unsqueeze(-1),
                torch.sin(dpsi1).unsqueeze(-1),
                t1.unsqueeze(-1),
                stop1.unsqueeze(-1),
                u2,
                stop2.unsqueeze(-1),
                has_u2.unsqueeze(-1),
            ],
            dim=-1,
        )
        out = model(torch.cat([base, query], dim=-1))
        if target_name == "feasible_logit":
            loss = out.feasible_logit.sum()
        elif target_name == "margins_6":
            loss = out.margins_6.sum()
        else:
            loss = out.p_fall_logit.sum()
        loss.backward()
        for name, param in (("dx1", dx1), ("dy1", dy1), ("dpsi1", dpsi1), ("t1", t1)):
            assert param.grad is not None, f"missing grad for {name} on {target_name}"
            assert torch.isfinite(param.grad).all(), f"non-finite grad for {name} on {target_name}"
            assert param.grad.abs().max().item() > 0.0, f"zero grad for {name} on {target_name}"


def test_has_u2_mask_zero_invariance_and_zero_grad() -> None:
    """When has_u2_mask=0, arbitrary garbage in u2/stop_2 produces 0.0 diff and 0.0 grad."""
    torch.manual_seed(21)
    model = LandabilityHead(LandabilityCfg(hidden_dims=(64, 64), activation="silu")).eval()
    model.fit_normalizer(_make_random_inputs(64, seed=22))
    np_head, _ = export_landability_numpy(model, verify=False)

    x_clean = _make_random_inputs(8, seed=23, has_u2_prob=0.0)
    x_clean[:, 65:69] = 0.0
    x_clean[:, 69] = 1.0
    x_clean[:, 70] = 0.0

    x_garbage = x_clean.clone()
    x_garbage[:, 65:69] = torch.tensor([1.23e6, -9.87e5, 42424.0, -77777.0])
    x_garbage[:, 69] = -5.5e4
    x_garbage[:, 70] = 0.0

    out_clean = model(x_clean)
    out_garbage = model(x_garbage)
    assert torch.equal(out_clean.raw_output, out_garbage.raw_output)
    assert torch.equal(out_clean.predictions, out_garbage.predictions)

    # Pure NumPy invariance too.
    np.testing.assert_array_equal(
        np_head.predict(x_clean.numpy()),
        np_head.predict(x_garbage.numpy()),
    )

    # Also verify non-finite garbage (inf / -inf / nan) in u2/stop_2 is cleanly masked out.
    x_nonfinite = x_clean.clone()
    x_nonfinite[:, 65:69] = torch.tensor([float("inf"), float("-inf"), float("nan"), 1.0e20])
    x_nonfinite[:, 69] = float("nan")
    x_nonfinite[:, 70] = 0.0
    assert torch.equal(out_clean.predictions, model(x_nonfinite).predictions)
    np.testing.assert_array_equal(
        np_head.predict(x_clean.numpy()),
        np_head.predict(x_nonfinite.numpy()),
    )

    # Autograd: zero grad into u2 [65:69] and stop_2 [69], non-zero finite grad into u1 & T_1.
    x_req = x_garbage.clone().detach().requires_grad_(True)
    out_req = model(x_req)
    (out_req.feasible_logit.sum() + out_req.margins_6.sum()).backward()
    assert x_req.grad is not None
    assert torch.isfinite(x_req.grad).all()
    assert torch.equal(x_req.grad[:, 65:70], torch.zeros(8, 5))
    assert x_req.grad[:, 59:64].abs().max().item() > 0.0

    # Sanity check: when has_u2_mask=1, changing u2 DOES change output and gets non-zero grad.
    x_u2_on = x_clean.clone()
    x_u2_on[:, 70] = 1.0
    x_u2_alt = x_u2_on.clone()
    x_u2_alt[:, 65:69] = torch.tensor([0.30, -0.24, 0.95, 0.31])
    assert not torch.allclose(model(x_u2_on).raw_output, model(x_u2_alt).raw_output)
    x_u2_req = x_u2_alt.detach().requires_grad_(True)
    model(x_u2_req).feasible_logit.sum().backward()
    assert x_u2_req.grad is not None
    assert x_u2_req.grad[:, 65:69].abs().max().item() > 0.0


def test_fit_normalizer_constant_columns_and_temperature_scaling() -> None:
    """fit_normalizer guards zero-variance columns; temperature scales only feasible_prob."""
    torch.manual_seed(31)
    model = LandabilityHead(LandabilityCfg(hidden_dims=(32, 32))).eval()
    x = _make_random_inputs(32, seed=32)
    x[:, 2] = 0.0  # constant zero column
    x[:, 70] = 1.0  # constant one column
    x[:, 16] = 0.75  # constant positive column
    model.fit_normalizer(x)

    assert bool(model.normalizer_fitted.item()) is True
    assert torch.isfinite(model.obs_mean).all()
    assert torch.isfinite(model.obs_std).all()
    assert (model.obs_std >= 1.0e-6).all()
    # Constant columns should stay at safe scale ~1.0 (not blow up by 1e6).
    for col in (2, 16, 70):
        assert model.obs_std[col].item() == pytest.approx(1.0)
    out = model(x)
    assert torch.isfinite(out.predictions).all()

    # Temperature scaling affects feasible_prob only, leaving logits and margins untouched.
    model.set_temperature(1.0)
    out_t1 = model(x)
    model.set_temperature(2.5)
    out_t2 = model(x)
    torch.testing.assert_close(out_t2.feasible_logit, out_t1.feasible_logit, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_t2.margins_6, out_t1.margins_6, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_t2.p_fall_logit, out_t1.p_fall_logit, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_t2.p_fall, out_t1.p_fall, atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        out_t2.feasible_prob,
        torch.sigmoid(out_t1.feasible_logit / 2.5),
        atol=1e-6,
        rtol=0.0,
    )
    assert not torch.allclose(out_t2.feasible_prob, out_t1.feasible_prob)

    for bad_t in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            model.set_temperature(bad_t)


def test_decoupled_from_dynamics_mlp_and_foot_contact_head() -> None:
    """LandabilityHead modules contain zero references to DynamicsMLP or FootContactHead."""
    forbidden = {"DynamicsMLP", "FootContactHead", "WorldModel"}
    for rel in (
        "supermimic/planner/landability_np.py",
        "supermimic/world_model/landability.py",
        "supermimic/world_model/landability_trainer.py",
    ):
        src = (SRC_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    names.add(alias.name)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
        leaked = names & forbidden
        assert not leaked, f"{rel} references forbidden world-model symbols: {sorted(leaked)}"

    # Runtime check: instantiate and run a train step standalone.
    head = LandabilityHead()
    x = _make_random_inputs(4, seed=4)
    head(x).raw_output.sum().backward()


# ---------------------------------------------------------------------------
# 3. 25 x 25 Grid Heatmap (query_grid) & Bidirectional Kinematic Mask
# ---------------------------------------------------------------------------


def test_query_grid_25x25_shapes_batched_and_numpy_parity() -> None:
    """25x25 query_grid matches direct predict_tensor (<=1e-6) and NumpyLandabilityHead (<=1e-5)."""
    torch.manual_seed(41)
    model = LandabilityHead(LandabilityCfg(hidden_dims=(64, 64), activation="silu")).eval()
    model.fit_normalizer(_make_random_inputs(48, seed=42))
    model.set_temperature(1.7)
    np_head, _ = export_landability_numpy(model, verify=False)

    dx_grid = np.linspace(-0.25, 0.42, 25, dtype=np.float32)
    dy_grid = np.linspace(-0.40, 0.40, 25, dtype=np.float32)

    for left_swing, dpsi, has_u2 in ((True, 0.0, False), (False, -0.18, True)):
        base_np = _make_base_state_np(left_swing=left_swing, seed=5)
        u2_np = np.array([0.15, -0.24 if left_swing else 0.24, 1.0, 0.0], dtype=np.float32)
        g_th = model.query_grid(
            torch.from_numpy(base_np),
            dx_grid,
            dy_grid,
            dpsi=dpsi,
            T_1=0.42,
            stop_1=0.0,
            u2=torch.from_numpy(u2_np) if has_u2 else None,
            stop_2=0.0 if has_u2 else 1.0,
            has_u2=has_u2,
            apply_kinematic_mask=True,
        )
        g_np = np_head.query_grid(
            base_np,
            dx_grid,
            dy_grid,
            dpsi=dpsi,
            T_1=0.42,
            stop_1=0.0,
            u2=u2_np if has_u2 else None,
            stop_2=0.0 if has_u2 else 1.0,
            has_u2=has_u2,
            apply_kinematic_mask=True,
        )

        # Shape assertions for all required keys.
        assert g_th["feasible_prob"].shape == (25, 25)
        assert g_th["feasible_logit"].shape == (25, 25)
        assert g_th["valid_mask"].shape == (25, 25)
        assert g_th["valid_mask"].dtype == torch.bool
        assert g_th["masked_feasible_prob"].shape == (25, 25)
        assert g_th["margins"].shape == (25, 25, 7)
        assert g_th["predictions"].shape == (25, 25, 8)
        for mname in LANDABILITY_MARGIN_NAMES:
            assert g_th[mname].shape == (25, 25)
            assert g_np[mname].shape == (25, 25)

        # Masked probability is zero strictly outside valid_mask and matches inside.
        vm = g_th["valid_mask"]
        assert vm.any() and (~vm).any()
        assert torch.all(g_th["masked_feasible_prob"][~vm] == 0.0)
        torch.testing.assert_close(
            g_th["masked_feasible_prob"][vm], g_th["feasible_prob"][vm], atol=0.0, rtol=0.0
        )

        # Direct batched predict_tensor consistency (atol=1e-6).
        dx_m, dy_m = np.meshgrid(dx_grid, dy_grid, indexing="ij")
        x_flat = np.zeros((625, LANDABILITY_INPUT_DIM), dtype=np.float32)
        x_flat[:, :59] = base_np[None, :]
        x_flat[:, 59] = dx_m.reshape(-1)
        x_flat[:, 60] = dy_m.reshape(-1)
        x_flat[:, 61] = math.cos(dpsi)
        x_flat[:, 62] = math.sin(dpsi)
        x_flat[:, 63] = 0.42
        x_flat[:, 64] = 0.0
        if has_u2:
            x_flat[:, 65:69] = u2_np[None, :]
            x_flat[:, 69] = 0.0
            x_flat[:, 70] = 1.0
        else:
            x_flat[:, 65:69] = 0.0
            x_flat[:, 69] = 1.0
            x_flat[:, 70] = 0.0
        pred_direct = model.predict_tensor(torch.from_numpy(x_flat)).reshape(25, 25, 8)
        torch.testing.assert_close(g_th["predictions"], pred_direct, atol=1e-6, rtol=0.0)

        # PyTorch vs pure NumPy query_grid parity (atol=1e-5).
        np.testing.assert_array_equal(g_th["valid_mask"].detach().numpy(), g_np["valid_mask"])
        np.testing.assert_allclose(
            g_th["predictions"].detach().numpy(), g_np["predictions"], atol=1e-5, rtol=0.0
        )
        np.testing.assert_allclose(
            g_th["feasible_prob"].detach().numpy(), g_np["feasible_prob"], atol=1e-5, rtol=0.0
        )
        np.testing.assert_allclose(
            g_th["masked_feasible_prob"].detach().numpy(),
            g_np["masked_feasible_prob"],
            atol=1e-5,
            rtol=0.0,
        )

    # Also accepts (71,) full input vector taking [:59], and rejects DS mode without swing_sign_y.
    full_71 = _make_random_inputs(seed=7)
    full_71[0:3] = torch.tensor([1.0, 0.0, 0.0])
    g_71 = model.query_grid(full_71, dx_grid[:5], dy_grid[:5])
    assert g_71["predictions"].shape == (5, 5, 8)

    ds_base = _make_base_state_np(left_swing=True)
    ds_base[0:3] = [0.0, 0.0, 1.0]
    with pytest.raises(ValueError):
        np_head.query_grid(ds_base, dx_grid[:5], dy_grid[:5], apply_kinematic_mask=True)
    with pytest.raises(ValueError):
        model.query_grid(
            torch.from_numpy(ds_base), dx_grid[:5], dy_grid[:5], apply_kinematic_mask=True
        )


def test_bidirectional_anti_crossover_and_ellipsoid_mask_parity() -> None:
    """Grid valid_mask matches known edge cases and spatiotemporal_astar.check_step_kinematics."""
    def _mask_single(dx: float, dy: float, *, swing_sign_y: float, dpsi: float) -> bool:
        m = compute_step_grid_valid_mask_np(
            np.array([dx], dtype=np.float64),
            np.array([dy], dtype=np.float64),
            swing_sign_y=swing_sign_y,
            dpsi=dpsi,
        )
        assert m.shape == (1, 1) and m.dtype == np.bool_
        return bool(m[0, 0])

    # Known cases from spec & brief:
    # 1. Nominal forward left-swing -> VALID; wrong-side lateral -> INVALID.
    assert _mask_single(0.20, +0.24, swing_sign_y=+1.0, dpsi=0.0) is True
    assert _mask_single(0.20, -0.24, swing_sign_y=+1.0, dpsi=0.0) is False
    assert _mask_single(0.20, -0.24, swing_sign_y=-1.0, dpsi=0.0) is True
    assert _mask_single(0.20, +0.24, swing_sign_y=-1.0, dpsi=0.0) is False
    # 2. Forward box edge crossing in reverse F_land -> INVALID.
    assert _mask_single(0.38, 0.15, swing_sign_y=+1.0, dpsi=+0.45) is False
    # 3. Isolated reverse F_land crossover (inside box & ellipsoid <= 1.35, fails ONLY reverse y).
    assert _mask_single(0.22, 0.15, swing_sign_y=+1.0, dpsi=+0.30) is False
    assert _mask_single(0.22, -0.15, swing_sign_y=-1.0, dpsi=-0.30) is False
    # 4. Forward anti-crossover violation (0.14 m < 0.15 m unified threshold) -> INVALID.
    assert _mask_single(0.0, G1_MIN_LATERAL_Y - 0.01, swing_sign_y=+1.0, dpsi=0.0) is False
    assert _mask_single(0.0, G1_MIN_LATERAL_Y, swing_sign_y=+1.0, dpsi=0.0) is True
    # 5. Extreme ellipsoid corner (passes box & anti-crossover, ell = 1 + (0.12/0.16)^2 = 1.5625 > 1.35).
    assert _mask_single(G1_MAX_DX_FWD, G1_MAX_LATERAL_Y, swing_sign_y=+1.0, dpsi=0.0) is False
    assert _mask_single(-G1_MAX_DX_BWD, G1_MAX_LATERAL_Y, swing_sign_y=+1.0, dpsi=0.0) is False
    # 6. Asymmetric hip-yaw bounds: sign_y * dpsi in [-0.22, +0.45].
    assert _mask_single(0.0, +0.24, swing_sign_y=+1.0, dpsi=+0.35) is True
    assert _mask_single(0.0, +0.24, swing_sign_y=+1.0, dpsi=-0.35) is False
    assert _mask_single(0.0, -0.24, swing_sign_y=-1.0, dpsi=-0.35) is True
    assert _mask_single(0.0, -0.24, swing_sign_y=-1.0, dpsi=+0.35) is False

    # Exhaustive 25x25 grid parity against spatiotemporal_astar.check_step_kinematics.
    dx_grid = np.linspace(-0.26, 0.42, 25, dtype=np.float64)
    dy_grid = np.linspace(-0.40, 0.40, 25, dtype=np.float64)
    for swing_sign_y, f_stance, f_land in (
        (+1.0, FOOT_RIGHT, FOOT_LEFT),
        (-1.0, FOOT_LEFT, FOOT_RIGHT),
    ):
        for dpsi in (-0.30, -0.18, 0.0, 0.22, 0.40):
            mask = compute_step_grid_valid_mask_np(
                dx_grid, dy_grid, swing_sign_y=swing_sign_y, dpsi=dpsi
            )
            ref = np.zeros((25, 25), dtype=np.bool_)
            for i, dx in enumerate(dx_grid):
                for j, dy in enumerate(dy_grid):
                    ref[i, j] = check_step_kinematics(
                        0.0, 0.0, 0.0, f_stance, float(dx), float(dy), float(dpsi), f_land
                    )
            np.testing.assert_array_equal(mask, ref)


# ---------------------------------------------------------------------------
# 4. xi_hat[0:6] Augmentation (Noise + Modality Dropout)
# ---------------------------------------------------------------------------


def test_xi_augmentation_train_vs_eval_and_slice_isolation() -> None:
    """xi_noise_std and xi_dropout_prob act only on [53:59] during train(), off in eval()."""
    torch.manual_seed(51)
    x = _make_random_inputs(64, seed=52)
    x[:, 53:59] = torch.linspace(0.5, 2.0, 6).unsqueeze(0).expand(64, 6)

    # Noise active in train() -> repeated forward calls differ.
    m_noise = LandabilityHead(
        LandabilityCfg(hidden_dims=(32, 32), xi_noise_std=0.25, xi_dropout_prob=0.0)
    )
    m_noise.train()
    y1 = m_noise(x).raw_output
    y2 = m_noise(x).raw_output
    assert not torch.allclose(y1, y2)

    # Non-xi slices [0:53] and [59:71] strictly untouched by augment_xi.
    gen = torch.Generator().manual_seed(53)
    x_aug = m_noise.augment_xi(x, generator=gen)
    assert torch.equal(x_aug[:, :53], x[:, :53])
    assert torch.equal(x_aug[:, 59:], x[:, 59:])
    assert not torch.allclose(x_aug[:, 53:59], x[:, 53:59])

    # Full modality dropout (prob=1.0) zeroes [53:59] and matches zeroed xi in eval().
    m_drop = LandabilityHead(
        LandabilityCfg(hidden_dims=(32, 32), xi_noise_std=0.30, xi_dropout_prob=1.0)
    )
    m_drop.train()
    x_zero_xi = x.clone()
    x_zero_xi[:, 53:59] = 0.0
    x_dropped = m_drop.augment_xi(x)
    assert torch.equal(x_dropped[:, 53:59], torch.zeros(64, 6))
    assert torch.equal(x_dropped[:, :53], x[:, :53])
    assert torch.equal(x_dropped[:, 59:], x[:, 59:])
    y_train_drop = m_drop(x).raw_output
    m_drop.eval()
    y_eval_zero = m_drop(x_zero_xi).raw_output
    torch.testing.assert_close(y_train_drop, y_eval_zero, atol=0.0, rtol=0.0)

    # Partial modality dropout (prob=0.5) drops entire 6-D vector per sample (all-or-nothing).
    m_half = LandabilityHead(
        LandabilityCfg(hidden_dims=(32, 32), xi_noise_std=0.0, xi_dropout_prob=0.5)
    )
    m_half.train()
    x_half = m_half.augment_xi(x, generator=torch.Generator().manual_seed(54))
    is_zero = x_half[:, 53:59] == 0.0
    row_all_zero = is_zero.all(dim=-1)
    row_any_zero = is_zero.any(dim=-1)
    assert torch.equal(row_all_zero, row_any_zero)
    assert row_all_zero.any() and (~row_all_zero).any()

    # Eval mode: bit-exact deterministic and ignores xi_noise_std / xi_dropout_prob.
    m_both = LandabilityHead(
        LandabilityCfg(hidden_dims=(32, 32), xi_noise_std=0.5, xi_dropout_prob=0.8)
    )
    m_both.eval()
    e1 = m_both(x).raw_output
    e2 = m_both(x).raw_output
    assert torch.equal(e1, e2)
    assert not torch.allclose(e1, m_both(x_zero_xi).raw_output)
    # predict_tensor never applies xi augmentation even if called while model.training is True.
    m_both.train()
    assert torch.equal(m_both.predict_tensor(x), m_both.predict_tensor(x))


# ---------------------------------------------------------------------------
# 5. Pure Real-Sim Provenance Gate & Anti-Mixing (C3 / D2)
# ---------------------------------------------------------------------------


def test_provenance_gate_rejects_non_real_sim_and_mismatched_sha(tmp_path: Path) -> None:
    """Enforces label_source=='real_sim' everywhere and rejects cross-policy v2/v3 mixing."""
    for bad_src in ("wm_counterfactual", "imagination", "world_model", ""):
        with pytest.raises(ValueError, match="real_sim"):
            LandabilityHead(label_source=bad_src)

    # Checkpoint tampering (bad label_source and bad schema_version).
    head = LandabilityHead(policy_ckpt_sha=SHA_V3)
    ckpt_dict = head.checkpoint_dict()
    bad_ckpt = dict(ckpt_dict)
    bad_ckpt["label_source"] = "wm_counterfactual"
    if isinstance(bad_ckpt.get("metadata"), dict):
        bad_ckpt["metadata"] = dict(bad_ckpt["metadata"], label_source="wm_counterfactual")
    with pytest.raises(ValueError, match="real_sim"):
        LandabilityHead.from_checkpoint(bad_ckpt)

    bad_ckpt_path = tmp_path / "bad_ckpt.pt"
    torch.save(bad_ckpt, bad_ckpt_path)
    with pytest.raises(ValueError, match="real_sim"):
        LandabilityHead.from_checkpoint(bad_ckpt_path)

    bad_ver = dict(ckpt_dict)
    bad_ver["schema_version"] = LANDABILITY_SCHEMA_VERSION + 99
    if isinstance(bad_ver.get("metadata"), dict):
        bad_ver["metadata"] = dict(
            bad_ver["metadata"], schema_version=LANDABILITY_SCHEMA_VERSION + 99
        )
    with pytest.raises(ValueError):
        LandabilityHead.from_checkpoint(bad_ver)

    # Pure NumPy .npz tampering (bad label_source and bad schema_version).
    npz_path = tmp_path / "good.npz"
    np_head, _ = export_landability_numpy(head, npz_path, verify=False)
    with np.load(npz_path, allow_pickle=False) as data:
        npz_dict = {k: data[k] for k in data.files}
    meta_key = "metadata_json" if "metadata_json" in npz_dict else "metadata"
    meta_obj = json.loads(str(npz_dict[meta_key].item()))
    bad_npz_src = dict(npz_dict)
    bad_npz_src[meta_key] = np.asarray(json.dumps({**meta_obj, "label_source": "imagination"}))
    bad_npz_path = tmp_path / "bad_src.npz"
    np.savez(bad_npz_path, **bad_npz_src)
    with pytest.raises(ValueError, match="real_sim"):
        NumpyLandabilityHead.load_npz(bad_npz_path)

    bad_npz_ver = dict(npz_dict)
    bad_npz_ver[meta_key] = np.asarray(
        json.dumps({**meta_obj, "schema_version": LANDABILITY_SCHEMA_VERSION + 99})
    )
    bad_ver_npz = tmp_path / "bad_ver.npz"
    np.savez(bad_ver_npz, **bad_npz_ver)
    with pytest.raises(ValueError):
        NumpyLandabilityHead.load_npz(bad_ver_npz)
    # Top-level label_source / schema_version tampering also rejected on .npz.
    bad_top_src = dict(npz_dict, label_source=np.asarray("wm_counterfactual"))
    bad_top_src_path = tmp_path / "bad_top_src.npz"
    np.savez(bad_top_src_path, **bad_top_src)
    with pytest.raises(ValueError, match="real_sim"):
        NumpyLandabilityHead.load_npz(bad_top_src_path)

    bad_top_ver = dict(
        npz_dict, schema_version=np.asarray(LANDABILITY_SCHEMA_VERSION + 99, dtype=np.int64)
    )
    bad_top_ver_path = tmp_path / "bad_top_ver.npz"
    np.savez(bad_top_ver_path, **bad_top_ver)
    with pytest.raises(ValueError):
        NumpyLandabilityHead.load_npz(bad_top_ver_path)
    assert np_head.metadata["label_source"] == "real_sim"

    # Buffer payload tampering (raw state_dict and wrapper dict).
    buf_v3_a = _make_synthetic_step_outcome_buffer(20, seed=1, policy_ckpt_sha=SHA_V3)
    buf_v3_b = _make_synthetic_step_outcome_buffer(25, seed=2, policy_ckpt_sha=SHA_V3)
    buf_v2 = _make_synthetic_step_outcome_buffer(20, seed=3, policy_ckpt_sha=SHA_V2)
    buf_empty_sha = _make_synthetic_step_outcome_buffer(10, seed=4, policy_ckpt_sha="")

    raw_bad = tmp_path / "raw_bad.pt"
    torch.save(dict(buf_v3_a.state_dict(), label_source="wm_counterfactual"), raw_bad)
    with pytest.raises(ValueError, match="real_sim"):
        load_step_outcome_payload(raw_bad)

    wrap_bad_src = tmp_path / "wrap_bad_src.pt"
    torch.save(
        {
            "schema_version": 1,
            "label_source": "imagination",
            "policy_ckpt_sha": SHA_V3,
            "buffer": buf_v3_a.state_dict(),
        },
        wrap_bad_src,
    )
    with pytest.raises(ValueError, match="real_sim"):
        load_step_outcome_payload(wrap_bad_src)

    # Wrapper vs inner buffer SHA mismatch rejected.
    wrap_bad_sha = tmp_path / "wrap_bad_sha.pt"
    torch.save(
        {
            "schema_version": 1,
            "label_source": "real_sim",
            "policy_ckpt_sha": SHA_V2,
            "buffer": buf_v3_a.state_dict(),
        },
        wrap_bad_sha,
    )
    with pytest.raises(ValueError, match="sha|policy_ckpt_sha"):
        load_step_outcome_payload(wrap_bad_sha)

    # In-memory tampered label_source rejected in merge and trainer.fit.
    buf_tampered = _make_synthetic_step_outcome_buffer(16, seed=5, policy_ckpt_sha=SHA_V3)
    buf_tampered.label_source = "wm_counterfactual"
    with pytest.raises(ValueError, match="real_sim"):
        load_and_merge_step_outcome_buffers([buf_tampered])
    trainer = LandabilityTrainer(LandabilityHead(), LandabilityCfg(epochs=2, batch_size=8))
    with pytest.raises(ValueError, match="real_sim"):
        trainer.fit(buf_tampered)

    ds_tampered = dataset_from_step_outcome_buffer(buf_v3_a)
    ds_tampered.label_source = "imagination"
    with pytest.raises(ValueError, match="real_sim"):
        trainer.fit(ds_tampered)

    # Cross-policy SHA mismatch (footstep_walk_v2 vs footstep_walk_v3) strictly rejected!
    p_v2 = tmp_path / "buf_v2.pt"
    p_v3_a = tmp_path / "buf_v3_a.pt"
    p_v3_b = tmp_path / "buf_v3_b.pt"
    torch.save(buf_v2.state_dict(), p_v2)
    torch.save(buf_v3_a.state_dict(), p_v3_a)
    torch.save(
        {
            "schema_version": 1,
            "label_source": "real_sim",
            "policy_ckpt_sha": SHA_V3,
            "buffer": buf_v3_b.state_dict(),
        },
        p_v3_b,
    )
    with pytest.raises(ValueError):
        load_and_merge_step_outcome_buffers([buf_v2, buf_v3_a])
    with pytest.raises(ValueError):
        load_and_merge_step_outcome_buffers([p_v2, p_v3_a])
    with pytest.raises(ValueError):
        load_and_merge_step_outcome_buffers([buf_empty_sha, buf_v3_a])
    with pytest.raises(ValueError):
        trainer.fit([p_v2, p_v3_a])
    with pytest.raises(ValueError):
        load_and_merge_step_outcome_buffers([])

    # Merging two same-SHA buffers preserves ALL rows without ring-buffer truncation
    # even though len(a) + len(b) = 45 > buf_v3_a.capacity (20).
    merged = load_and_merge_step_outcome_buffers([p_v3_a, p_v3_b])
    assert merged.size == 45
    assert merged.capacity >= 45
    assert merged.policy_ckpt_sha == SHA_V3
    assert merged.label_source == "real_sim"

    # Existing non-empty model.policy_ckpt_sha differing from dataset SHA is rejected.
    head_v2 = LandabilityHead(policy_ckpt_sha=SHA_V2)
    with pytest.raises(ValueError):
        LandabilityTrainer(head_v2, LandabilityCfg(epochs=1, batch_size=8)).fit(buf_v3_a)

    # Wrapped ring buffer (50 written into capacity=20) extracts exact 20 start rows cleanly.
    buf_wrap = _make_synthetic_step_outcome_buffer(50, seed=6, policy_ckpt_sha=SHA_V3, capacity=20)
    ds_wrap = dataset_from_step_outcome_buffer(buf_wrap, include_mid_swing=False)
    assert len(ds_wrap) == 20


# ---------------------------------------------------------------------------
# 6. pushed_in_step Filtering, Grouped Split & Independent Bucket Evaluation
# ---------------------------------------------------------------------------


def test_pushed_filtering_no_label_pollution_and_grouped_split() -> None:
    """exclude_pushed=True keeps pushed rows out of train & prevents weight/normalizer pollution."""
    buf_clean = _make_synthetic_step_outcome_buffer(
        180, seed=61, pushed_frac=0.25, corrupt_pushed=False
    )
    buf_corrupt = _make_synthetic_step_outcome_buffer(
        180, seed=61, pushed_frac=0.25, corrupt_pushed=True
    )

    ds_clean = dataset_from_step_outcome_buffer(buf_clean, include_mid_swing=True)
    assert isinstance(ds_clean, LandabilityDataset)
    assert len(ds_clean.subset(torch.arange(5))) == 5
    splits = split_train_val_dataset(ds_clean, val_fraction=0.2, seed=42, exclude_pushed_train=True)
    assert set(splits.keys()) >= {"train", "val", "val_all", "pushed"}
    assert len(splits["train"]) > 0
    assert len(splits["val"]) > 0
    assert len(splits["pushed"]) > 0
    assert not bool(splits["train"].pushed_in_step.any().item())
    assert not bool(splits["val"].pushed_in_step.any().item())
    assert bool(splits["pushed"].pushed_in_step.all().item())
    assert len(splits["pushed"]) == int(ds_clean.pushed_in_step.sum().item())

    # Verify grouped split: no step_group_id overlaps between train and val_all.
    if splits["train"].step_group_id is not None and splits["val_all"].step_group_id is not None:
        g_tr = set(splits["train"].step_group_id.tolist())
        g_va = set(splits["val_all"].step_group_id.tolist())
        assert g_tr.isdisjoint(g_va), "step_group_id leaked across train and val_all"

    # Train two identical-seed models: one on clean pushed rows, one on heavily corrupted pushed rows.
    cfg = LandabilityCfg(
        hidden_dims=(32, 32),
        epochs=6,
        batch_size=32,
        val_fraction=0.2,
        seed=77,
        exclude_pushed=True,
        xi_noise_std=0.0,
        xi_dropout_prob=0.0,
        calibrate_temperature=True,
    )
    torch.manual_seed(999)
    m_clean = LandabilityHead(cfg)
    torch.manual_seed(999)
    m_corrupt = LandabilityHead(cfg)

    LandabilityTrainer(m_clean, cfg, device="cpu").fit(buf_clean)
    LandabilityTrainer(m_corrupt, cfg, device="cpu").fit(buf_corrupt)

    torch.testing.assert_close(m_clean.obs_mean, m_corrupt.obs_mean, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(m_clean.obs_std, m_corrupt.obs_std, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(m_clean.temperature, m_corrupt.temperature, atol=1e-6, rtol=0.0)
    for (n1, p1), (n2, p2) in zip(m_clean.named_parameters(), m_corrupt.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p1, p2, atol=1e-6, rtol=0.0)


def test_evaluate_landability_reports_all_six_buckets() -> None:
    """evaluate_landability accurately populates unpushed/pushed/retargeted/not/mid/start buckets."""
    buf = _make_synthetic_step_outcome_buffer(
        120, seed=62, mid_valid_frac=0.6, pushed_frac=0.25, retarget_frac=0.30
    )
    ds = dataset_from_step_outcome_buffer(buf, include_mid_swing=True)
    torch.manual_seed(63)
    model = LandabilityHead(LandabilityCfg(hidden_dims=(32, 32))).eval()
    model.fit_normalizer(ds.features)

    # Confirm model training flag is restored after evaluate_landability.
    model.train()
    metrics = evaluate_landability(model, ds, include_buckets=True, device="cpu")
    assert model.training is True

    buckets = metrics["buckets"]
    expected = ("unpushed", "pushed", "retargeted", "not_retargeted", "mid_swing", "step_start")
    for name in expected:
        assert name in buckets, f"missing bucket {name!r}"
        assert buckets[name]["count"] > 0

    n = len(ds)
    assert metrics["count"] == n
    assert buckets["unpushed"]["count"] == int((~ds.pushed_in_step).sum().item())
    assert buckets["pushed"]["count"] == int(ds.pushed_in_step.sum().item())
    assert buckets["unpushed"]["count"] + buckets["pushed"]["count"] == n
    assert buckets["retargeted"]["count"] == int(ds.retargeted_in_step.sum().item())
    assert buckets["not_retargeted"]["count"] == int((~ds.retargeted_in_step).sum().item())
    assert buckets["retargeted"]["count"] + buckets["not_retargeted"]["count"] == n
    assert buckets["mid_swing"]["count"] == int(ds.is_mid_swing.sum().item())
    assert buckets["step_start"]["count"] == int((~ds.is_mid_swing).sum().item())
    assert buckets["mid_swing"]["count"] + buckets["step_start"]["count"] == n

    # Verify bucket positive rates & margin_mae keys match direct slices.
    pushed_pos_rate = float(ds.feasible[ds.pushed_in_step].mean().item())
    assert buckets["pushed"]["pos_rate"] == pytest.approx(pushed_pos_rate, abs=1e-6)
    assert set(metrics["margin_mae"].keys()) == set(LANDABILITY_MARGIN_NAMES[:6])
    assert set(metrics["margin_rmse"].keys()) == set(LANDABILITY_MARGIN_NAMES[:6])


# ---------------------------------------------------------------------------
# 7. Synthetic Separable Overfitting, Calibration, High-Risk FPR & Thresholds
# ---------------------------------------------------------------------------


def test_end_to_end_synthetic_training_auroc_calibration_and_thresholds() -> None:
    """Trains LandabilityHead on synthetic StepOutcomeBuffer: AUROC/ECE/HR-FPR & online thr."""
    buf = _make_synthetic_step_outcome_buffer(
        2000,
        seed=71,
        policy_ckpt_sha=SHA_V3,
        mid_valid_frac=0.80,
        pushed_frac=0.12,
        retarget_frac=0.20,
        noise_scale=0.05,
    )
    cfg = LandabilityCfg(
        hidden_dims=(64, 64),
        activation="silu",
        xi_noise_std=0.05,
        xi_dropout_prob=0.15,
        lr=3.0e-3,
        weight_decay=1.0e-3,
        batch_size=256,
        epochs=25,
        val_fraction=0.20,
        seed=42,
        exclude_pushed=True,
        include_mid_swing=True,
        calibrate_temperature=True,
    )
    torch.manual_seed(42)
    model = LandabilityHead(cfg)
    trainer = LandabilityTrainer(model, cfg, device="cpu")
    summary = trainer.fit(buf)
    # Summary dict must be JSON-serializable.
    assert len(json.dumps(summary)) > 100

    val_m = summary["val_metrics"]
    assert val_m["auroc"] >= 0.88, f"Expected val AUROC >= 0.88, got {val_m['auroc']:.4f}"
    assert val_m["ece"] <= 0.05, f"Expected val ECE <= 0.05, got {val_m['ece']:.4f}"
    assert val_m["high_risk_fpr"] <= 0.05, (
        f"Expected val high_risk_fpr <= 0.05, got {val_m['high_risk_fpr']:.4f}"
    )
    assert summary["calibration"]["nll_after"] <= summary["calibration"]["nll_before"] + 1e-7
    assert model.metadata["policy_ckpt_sha"] == SHA_V3
    assert model.metadata["label_source"] == "real_sim"
    assert summary["pushed_metrics"] is not None
    assert summary["pushed_metrics"]["count"] > 0

    report_str, gate_dict = format_gate_report(
        val_m, cfg, pushed_metrics=summary["pushed_metrics"]
    )
    assert isinstance(report_str, str) and len(report_str) > 20
    assert gate_dict["all_pass"] is True

    # Online StepOutcomeThresholds tightening / relaxing changes pos_rate without retraining.
    ds_eval = dataset_from_step_outcome_buffer(buf, include_mid_swing=True)
    weights_before = [p.detach().clone() for p in model.parameters()]
    tight_thr = StepOutcomeThresholds(
        max_peak_tilt_rad=math.radians(8.0),
        max_e_land_xy_m=0.02,
        max_e_land_yaw_rad=0.06,
        max_slip_m=0.015,
        max_torque_ratio=0.55,
    )
    loose_thr = StepOutcomeThresholds(
        max_peak_tilt_rad=math.radians(28.0),
        max_e_land_xy_m=0.09,
        max_e_land_yaw_rad=0.24,
        max_slip_m=0.07,
        max_torque_ratio=1.10,
    )
    m_tight = evaluate_landability(model, ds_eval, thresholds=tight_thr, include_buckets=False)
    m_default = evaluate_landability(
        model, ds_eval, thresholds=DEFAULT_STEP_OUTCOME_THRESHOLDS, include_buckets=False
    )
    m_loose = evaluate_landability(model, ds_eval, thresholds=loose_thr, include_buckets=False)
    assert m_tight["pos_rate"] < m_default["pos_rate"] < m_loose["pos_rate"]
    for p_before, p_after in zip(weights_before, model.parameters()):
        assert torch.equal(p_before, p_after)

    # recompute_feasible_labels, with_thresholds, and predicted_feasible_from_margins parity.
    y_tight = recompute_feasible_labels(ds_eval.margins, fell=ds_eval.fell, thresholds=tight_thr)
    y_loose = recompute_feasible_labels(ds_eval.margins, fell=ds_eval.fell, thresholds=loose_thr)
    assert float(y_tight.float().mean().item()) == pytest.approx(m_tight["pos_rate"], abs=1e-6)
    assert float(y_loose.float().mean().item()) == pytest.approx(m_loose["pos_rate"], abs=1e-6)
    torch.testing.assert_close(ds_eval.with_thresholds(tight_thr).feasible, y_tight)
    pred_m_tight = predicted_feasible_from_margins(
        ds_eval.margins[:, :6], ds_eval.margins[:, 6], thresholds=tight_thr
    )
    torch.testing.assert_close(pred_m_tight, y_tight)


def test_metrics_fit_temperature_auroc_and_high_risk_fpr_edge_cases() -> None:
    """Checks overconfident fit_temperature, tie-aware/single-class AUROC, and high-risk FPR."""
    # Deliberately overconfident logits: true_logits sampled from N(0, 1.5), observed = 5 * true.
    gen = torch.Generator().manual_seed(2026)
    true_logits = torch.randn(4000, generator=gen, dtype=torch.float32) * 1.5
    true_probs = torch.sigmoid(true_logits)
    labels = (torch.rand(4000, generator=gen) < true_probs).float()
    overconf_logits = true_logits * 5.0

    cal = fit_temperature(overconf_logits, labels)
    assert cal["temperature"] > 3.0
    assert cal["nll_after"] < cal["nll_before"]
    assert cal["ece_after"] < cal["ece_before"]
    assert cal["ece_after"] <= 0.05

    # Single-class & empty safe fallbacks for fit_temperature and compute_auroc / compute_ece.
    cal_one = fit_temperature(torch.tensor([1.0, -1.0, 2.0]), torch.ones(3))
    assert cal_one["temperature"] == pytest.approx(1.0)
    cal_empty = fit_temperature(torch.empty(0), torch.empty(0))
    assert cal_empty["temperature"] == pytest.approx(1.0)

    assert math.isnan(compute_auroc(torch.tensor([0.2, 0.8]), torch.zeros(2)))
    assert math.isnan(compute_auroc(torch.tensor([0.2, 0.8]), torch.ones(2)))
    assert math.isnan(compute_auroc(torch.empty(0), torch.empty(0)))
    assert math.isnan(compute_ece(torch.empty(0), torch.empty(0)))
    assert compute_brier(torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0])) == pytest.approx(0.0)

    # Tie-aware exact AUROC: two pos [0.5, 0.8], two neg [0.2, 0.5] -> pairs: (0.5>0.2)=1,
    # (0.5==0.5)=0.5, (0.8>0.2)=1, (0.8>0.5)=1 -> 3.5 / 4 = 0.875.
    probs_tie = torch.tensor([0.2, 0.5, 0.5, 0.8])
    labels_tie = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert compute_auroc(probs_tie, labels_tie) == pytest.approx(0.875, abs=1e-7)

    # Exact high-risk FPR edge cases:
    # idx 0: tilt=19.9 deg, fell=False -> NOT high risk (even if prob=0.9)
    # idx 1: tilt=20.0 deg, fell=False -> NOT high risk (strict `>` 20 deg)
    # idx 2: tilt=20.1 deg, fell=False, prob=0.8 >= 0.5 -> HIGH RISK, FP
    # idx 3: tilt=20.1 deg, fell=False, prob=0.2 <  0.5 -> HIGH RISK, TN
    # idx 4: tilt=5.0  deg, fell=True,  prob=0.9 >= 0.5 -> HIGH RISK, FP
    # idx 5: tilt=5.0  deg, fell=True,  prob=0.1 <  0.5 -> HIGH RISK, TN
    probs_hr = torch.tensor([0.9, 0.9, 0.8, 0.2, 0.9, 0.1])
    tilts_hr = torch.tensor([math.radians(d) for d in (19.9, 20.0, 20.1, 20.1, 5.0, 5.0)])
    fell_hr = torch.tensor([False, False, False, False, True, True])
    res_hr = compute_high_risk_fpr(
        probs_hr, tilts_hr, fell_hr, high_risk_tilt_deg=20.0, decision_threshold=0.5
    )
    assert res_hr["num_high_risk"] == pytest.approx(4.0)
    assert res_hr["num_false_positive"] == pytest.approx(2.0)
    assert res_hr["fpr"] == pytest.approx(0.5, abs=1e-7)

    # Zero high-risk samples -> fpr is NaN.
    res_none = compute_high_risk_fpr(
        torch.tensor([0.9, 0.2]),
        torch.tensor([math.radians(10.0), math.radians(19.9)]),
        torch.tensor([False, False]),
    )
    assert res_none["num_high_risk"] == pytest.approx(0.0)
    assert math.isnan(res_none["fpr"])


# ---------------------------------------------------------------------------
# 8. ONNX (IR <= 9), Pure NumPy Export Alignment, Checkpoint & CPU Latency
# ---------------------------------------------------------------------------


def test_onnx_export_ir_le_9_dynamic_batch_and_alignment(tmp_path: Path) -> None:
    """ONNX export has ir_version <= 9, no external data, dynamic batch 1/3/625, diff < 1e-5."""
    torch.manual_seed(81)
    model = LandabilityHead(
        LandabilityCfg(hidden_dims=(128, 128), activation="silu"),
        policy_ckpt_sha=SHA_V3,
    ).eval()
    model.fit_normalizer(_make_random_inputs(128, seed=82))
    model.set_temperature(1.45)

    onnx_path = tmp_path / "landability.onnx"
    info = export_landability_onnx(model, onnx_path, opset=17, max_ir_version=9, verify=True)
    assert onnx_path.is_file()
    assert info["ir_version"] <= 9
    assert info["max_abs_diff"] < 1e-5

    loaded = onnx.load(str(onnx_path))
    assert loaded.ir_version <= 9
    onnx.checker.check_model(loaded)
    for init in loaded.graph.initializer:
        assert init.data_location != onnx.TensorProto.EXTERNAL, f"external tensor: {init.name}"

    # Verify dynamic batch axis for B=1, B=3 (M_mode=3), and B=625 (25x25 grid) + has_u2=0 garbage.
    for batch_size in (1, 3, 625):
        x = _make_random_inputs(batch_size, seed=800 + batch_size, has_u2_prob=0.5)
        if batch_size >= 3:
            x[0, 65:69] = torch.tensor([1e5, -2e5, 9999.0, -8888.0])
            x[0, 69] = -1234.0
            x[0, 70] = 0.0
        y_th = model.predict_tensor(x).detach().numpy()
        y_onnx, _backend = run_onnx_landability(onnx_path, x.numpy())
        assert y_onnx.shape == (batch_size, 8)
        max_diff = float(np.max(np.abs(y_th - y_onnx)))
        assert max_diff < 1e-5, f"B={batch_size} ONNX max_abs_diff={max_diff:.3e} >= 1e-5"


@pytest.mark.parametrize("activation", ["silu", "gelu", "tanh", "relu"])
def test_numpy_export_alignment_all_activations(tmp_path: Path, activation: str) -> None:
    """Saved & reloaded NumpyLandabilityHead matches PyTorch < 1e-5 across all 4 activations."""
    torch.manual_seed(91)
    model = LandabilityHead(
        LandabilityCfg(hidden_dims=(64, 64), activation=activation, softplus_beta=1.5),
        policy_ckpt_sha=SHA_V3,
    ).eval()
    model.fit_normalizer(_make_random_inputs(96, seed=92))
    model.set_temperature(1.85)

    npz_path = tmp_path / f"landability_{activation}.npz"
    _np_head, export_diff = export_landability_numpy(model, npz_path, verify=True, atol=1e-5)
    assert npz_path.is_file()
    assert export_diff < 1e-5

    reloaded = NumpyLandabilityHead.load_npz(npz_path)
    x = _make_random_inputs(128, seed=93, has_u2_prob=0.5)
    # Inject extreme garbage into has_u2 == 0 rows.
    zero_u2 = x[:, 70] == 0.0
    x[zero_u2, 65:69] = 5.0e4
    x[zero_u2, 69] = -999.0
    y_th = model.predict_tensor(x).detach().numpy()
    y_np = reloaded.predict(x.numpy())
    max_diff = float(np.max(np.abs(y_th - y_np)))
    assert max_diff < 1e-5, f"{activation} NumPy max_abs_diff={max_diff:.3e} >= 1e-5"


def test_checkpoint_roundtrip_bit_exact_and_metadata(tmp_path: Path) -> None:
    """Checkpoint save/reload preserves normalizer, temperature, metadata, and predictions."""
    torch.manual_seed(101)
    custom_thr = StepOutcomeThresholds(
        max_peak_tilt_rad=math.radians(16.0),
        max_e_land_xy_m=0.045,
        max_e_land_yaw_rad=0.14,
        max_slip_m=0.035,
        max_torque_ratio=0.90,
    )
    model = LandabilityHead(
        LandabilityCfg(hidden_dims=(64, 48), activation="gelu", softplus_beta=1.2),
        policy_ckpt_sha=SHA_V3,
        thresholds=custom_thr,
    ).eval()
    model.fit_normalizer(_make_random_inputs(64, seed=102))
    model.set_temperature(2.15)

    ckpt_path = tmp_path / "landability_ckpt.pt"
    model.save_checkpoint(ckpt_path, extra={"note": "roundtrip"})
    restored = LandabilityHead.from_checkpoint(ckpt_path, map_location="cpu").eval()

    torch.testing.assert_close(restored.obs_mean, model.obs_mean, atol=0.0, rtol=0.0)
    torch.testing.assert_close(restored.obs_std, model.obs_std, atol=0.0, rtol=0.0)
    torch.testing.assert_close(restored.temperature, model.temperature, atol=0.0, rtol=0.0)
    assert bool(restored.normalizer_fitted.item()) is True

    meta = restored.metadata
    assert meta["policy_ckpt_sha"] == SHA_V3
    assert meta["label_source"] == "real_sim"
    assert meta["schema_version"] == LANDABILITY_SCHEMA_VERSION
    assert StepOutcomeThresholds.from_dict(meta["thresholds"]) == custom_thr

    x = _make_random_inputs(32, seed=103)
    torch.testing.assert_close(
        restored.predict_tensor(x), model.predict_tensor(x), atol=1e-7, rtol=0.0
    )


def test_numpy_cpu_latency_sanity_check() -> None:
    """Pure NumPy CPU latency: warmed median B=1 < 0.5 ms and 25x25 grid (B=625) < 20 ms."""
    torch.manual_seed(111)
    model = LandabilityHead(LandabilityCfg(hidden_dims=(128, 128), activation="silu")).eval()
    model.fit_normalizer(_make_random_inputs(64, seed=112))
    np_head, _ = export_landability_numpy(model, verify=False)

    x1 = _make_random_inputs(1, seed=113).numpy()
    x625 = _make_random_inputs(625, seed=114).numpy()

    for _ in range(30):
        np_head.predict(x1)
    t1_samples = []
    for _ in range(200):
        t0 = time.perf_counter()
        np_head.predict(x1)
        t1_samples.append((time.perf_counter() - t0) * 1e3)
    med_b1_ms = float(np.median(t1_samples))

    for _ in range(10):
        np_head.predict(x625)
    t625_samples = []
    for _ in range(50):
        t0 = time.perf_counter()
        np_head.predict(x625)
        t625_samples.append((time.perf_counter() - t0) * 1e3)
    med_b625_ms = float(np.median(t625_samples))

    assert med_b1_ms < 0.5, f"NumPy B=1 median latency too slow: {med_b1_ms:.4f} ms >= 0.5 ms"
    assert med_b625_ms < 20.0, f"NumPy B=625 median latency too slow: {med_b625_ms:.4f} ms >= 20 ms"


# ---------------------------------------------------------------------------
# 9. CLI Smoke Tests (scripts/train/train_landability.py)
# ---------------------------------------------------------------------------


def test_cli_help_and_subcommands() -> None:
    """CLI top-level --help and subcommand --help exit 0 cleanly."""
    env = _clean_subprocess_env()
    for args in (
        ["--help"],
        ["collect", "--help"],
        ["train", "--help"],
        ["eval", "--help"],
        ["export", "--help"],
    ):
        proc = subprocess.run(
            [sys.executable, str(CLI_SCRIPT), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc.returncode == 0, f"args={args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_cli_train_eval_export_smoke_and_sha_rejection(tmp_path: Path) -> None:
    """Subprocess train -> eval -> export produces valid artifacts & rejects cross-SHA mixing."""
    env = _clean_subprocess_env()
    buf_v3 = _make_synthetic_step_outcome_buffer(160, seed=121, policy_ckpt_sha=SHA_V3)
    buf_v2 = _make_synthetic_step_outcome_buffer(60, seed=122, policy_ckpt_sha=SHA_V2)

    data_v3 = tmp_path / "outcomes_v3.pt"
    data_v2 = tmp_path / "outcomes_v2.pt"
    torch.save(
        {
            "schema_version": 1,
            "label_source": "real_sim",
            "policy_ckpt_sha": SHA_V3,
            "buffer": buf_v3.state_dict(),
        },
        data_v3,
    )
    torch.save(buf_v2.state_dict(), data_v2)

    out_dir = tmp_path / "run_out"
    p_train = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "train",
            "--data",
            str(data_v3),
            "--out-dir",
            str(out_dir),
            "--hidden-dims",
            "32,32",
            "--epochs",
            "4",
            "--batch-size",
            "32",
            "--device",
            "cpu",
            "--export-heatmap",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_train.returncode == 0, f"STDOUT:\n{p_train.stdout}\nSTDERR:\n{p_train.stderr}"

    ckpt_path = out_dir / "landability_ckpt.pt"
    onnx_path = out_dir / "landability.onnx"
    npz_path = out_dir / "landability_np.npz"
    metrics_path = out_dir / "metrics.json"
    heatmap_path = out_dir / "heatmap_25x25.npz"
    for path in (ckpt_path, onnx_path, npz_path, metrics_path, heatmap_path):
        assert path.is_file(), f"expected output artifact missing: {path}"

    m_onnx = onnx.load(str(onnx_path))
    assert m_onnx.ir_version <= 9
    onnx.checker.check_model(m_onnx)

    metrics_obj = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "val_metrics" in metrics_obj

    with np.load(heatmap_path, allow_pickle=False) as hm:
        assert hm["feasible_prob"].shape == (25, 25)
        assert hm["valid_mask"].shape == (25, 25)
        assert hm["predictions"].shape == (25, 25, 8)

    # eval subcommand on matching SHA succeeds and writes JSON.
    eval_json = tmp_path / "eval_metrics.json"
    p_eval = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "eval",
            "--ckpt",
            str(ckpt_path),
            "--data",
            str(data_v3),
            "--device",
            "cpu",
            "--out-json",
            str(eval_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert p_eval.returncode == 0, f"STDOUT:\n{p_eval.stdout}\nSTDERR:\n{p_eval.stderr}"
    assert eval_json.is_file()

    # eval with mismatched v2 data SHA fails unless --allow-cross-policy-eval is given.
    p_eval_bad = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "eval",
            "--ckpt",
            str(ckpt_path),
            "--data",
            str(data_v2),
            "--device",
            "cpu",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert p_eval_bad.returncode != 0

    p_eval_allow = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "eval",
            "--ckpt",
            str(ckpt_path),
            "--data",
            str(data_v2),
            "--device",
            "cpu",
            "--allow-cross-policy-eval",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert p_eval_allow.returncode == 0, (
        f"STDOUT:\n{p_eval_allow.stdout}\nSTDERR:\n{p_eval_allow.stderr}"
    )

    # Standalone export subcommand.
    exp_onnx = tmp_path / "exp.onnx"
    exp_npz = tmp_path / "exp.npz"
    exp_hm = tmp_path / "exp_hm.npz"
    p_exp = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "export",
            "--ckpt",
            str(ckpt_path),
            "--onnx-out",
            str(exp_onnx),
            "--numpy-out",
            str(exp_npz),
            "--heatmap-out",
            str(exp_hm),
            "--grid-size",
            "25",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert p_exp.returncode == 0, f"STDOUT:\n{p_exp.stdout}\nSTDERR:\n{p_exp.stderr}"
    assert exp_onnx.is_file() and onnx.load(str(exp_onnx)).ir_version <= 9
    assert exp_npz.is_file()
    assert NumpyLandabilityHead.load_npz(exp_npz).metadata["policy_ckpt_sha"] == SHA_V3
    with np.load(exp_hm, allow_pickle=False) as hm2:
        assert hm2["feasible_prob"].shape == (25, 25)

    # train with mismatched policy_ckpt_sha (v2 + v3) MUST exit non-zero with clear message!
    p_mix = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "train",
            "--data",
            str(data_v2),
            str(data_v3),
            "--out-dir",
            str(tmp_path / "bad_mix"),
            "--epochs",
            "2",
            "--device",
            "cpu",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert p_mix.returncode != 0
    combined = (p_mix.stdout + "\n" + p_mix.stderr).lower()
    assert "sha" in combined or "mismatch" in combined, f"unclear error:\n{combined}"


# ---------------------------------------------------------------------------
# 10. Subprocess Zero-Dependency Isolation Tests
# ---------------------------------------------------------------------------


def test_subprocess_zero_dependency_import_isolation() -> None:
    """Verifies strict zero-dep isolation across planner, world_model, and CLI script."""
    # 1) supermimic.planner & planner.landability_np: ZERO torch, mjlab, mujoco.
    _run_isolated_python(
        "import sys, numpy as np\n"
        "import supermimic.planner as pl\n"
        "import supermimic.planner.landability_np as lnp\n"
        "for mod in ('torch', 'mjlab', 'mujoco'):\n"
        "    assert mod not in sys.modules, f'forbidden import leaked into planner: {mod}'\n"
        "mask = lnp.compute_step_grid_valid_mask_np(\n"
        "    np.linspace(-0.2, 0.35, 5), np.linspace(0.1, 0.35, 5), swing_sign_y=1.0\n"
        ")\n"
        "assert mask.shape == (5, 5) and mask.dtype == np.bool_\n"
        "assert hasattr(pl, 'NumpyLandabilityHead')\n"
    )

    # 2) world_model.landability & world_model.landability_trainer: ZERO mjlab, mujoco.
    _run_isolated_python(
        "import sys\n"
        "import supermimic.world_model.landability as wl\n"
        "import supermimic.world_model.landability_trainer as wlt\n"
        "for mod in ('mjlab', 'mujoco'):\n"
        "    assert mod not in sys.modules, f'forbidden import leaked into world_model: {mod}'\n"
        "head = wl.LandabilityHead()\n"
        "assert wlt.LandabilityTrainer is not None and head is not None\n"
    )

    # 3) Importing scripts/train/train_landability.py: ZERO mjlab, mujoco.
    _run_isolated_python(
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('train_landability', {str(CLI_SCRIPT)!r})\n"
        "assert spec is not None and spec.loader is not None\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "for bad in ('mjlab', 'mujoco'):\n"
        "    assert bad not in sys.modules, f'forbidden eager import in CLI: {bad}'\n"
    )


# ---------------------------------------------------------------------------
# 11. M1.1 Collection Mix v2: Provenance Fields, Stratified Split, Calib Subset & Slices
# ---------------------------------------------------------------------------


def test_dataset_provenance_fields_defaults_propagation_and_mid_swing_sharing() -> None:
    """LandabilityDataset fills 255 by default, propagates in subset/concat/to/with_thresholds,
    and shares cmd_source_u1/cmd_source_u2/env_bucket across step-start & mid-swing snapshots.
    """
    n_steps = 40
    src_u1 = torch.tensor(
        [
            SRC_NATURAL_BOUT,
            SRC_NATURAL_IID,
            SRC_MOMENTUM_BREAK,
            SRC_UNIFORM,
            SRC_BOUNDARY,
        ]
        * (n_steps // 5),
        dtype=torch.uint8,
    )
    src_u2 = torch.roll(src_u1, shifts=1)
    buckets = torch.tensor(
        [BUCKET_NATURAL, BUCKET_NATURAL, BUCKET_MOMENTUM, BUCKET_UNIFORM, BUCKET_BOUNDARY]
        * (n_steps // 5),
        dtype=torch.uint8,
    )

    buf_v2 = _make_synthetic_step_outcome_buffer(
        n_steps,
        seed=201,
        policy_ckpt_sha=SHA_V3,
        mid_valid_frac=0.75,
        cmd_source_u1=src_u1,
        cmd_source_u2=src_u2,
        env_bucket=buckets,
    )
    ds_v2 = dataset_from_step_outcome_buffer(buf_v2, include_mid_swing=True)
    assert ds_v2.cmd_source_u1 is not None and ds_v2.cmd_source_u1.dtype == torch.uint8
    assert ds_v2.cmd_source_u2 is not None and ds_v2.cmd_source_u2.dtype == torch.uint8
    assert ds_v2.env_bucket is not None and ds_v2.env_bucket.dtype == torch.uint8

    # Step-start and mid-swing snapshots with identical step_group_id share identical provenance tags.
    assert ds_v2.step_group_id is not None
    start_mask = ~ds_v2.is_mid_swing
    mid_mask = ds_v2.is_mid_swing
    assert int(start_mask.sum().item()) == n_steps
    assert int(mid_mask.sum().item()) > 0
    assert torch.equal(ds_v2.cmd_source_u1[start_mask], src_u1)
    assert torch.equal(ds_v2.cmd_source_u2[start_mask], src_u2)
    assert torch.equal(ds_v2.env_bucket[start_mask], buckets)
    mid_gids = ds_v2.step_group_id[mid_mask]
    assert torch.equal(ds_v2.cmd_source_u1[mid_mask], src_u1[mid_gids])
    assert torch.equal(ds_v2.cmd_source_u2[mid_mask], src_u2[mid_gids])
    assert torch.equal(ds_v2.env_bucket[mid_mask], buckets[mid_gids])

    # Legacy dataset constructed without explicit source tensors fills all-255 uint8.
    ds_legacy = LandabilityDataset(
        features=ds_v2.features[:10].clone(),
        margins=ds_v2.margins[:10].clone(),
        feasible=ds_v2.feasible[:10].clone(),
        fell=ds_v2.fell[:10].clone(),
        pushed_in_step=ds_v2.pushed_in_step[:10].clone(),
        retargeted_in_step=ds_v2.retargeted_in_step[:10].clone(),
        is_mid_swing=ds_v2.is_mid_swing[:10].clone(),
        policy_ckpt_sha=SHA_V3,
    )
    for attr in ("cmd_source_u1", "cmd_source_u2", "env_bucket"):
        t = getattr(ds_legacy, attr)
        assert t is not None and t.dtype == torch.uint8 and tuple(t.shape) == (10,)
        assert torch.all(t == BUCKET_UNKNOWN)

    # Shape validation rejects mismatched provenance length.
    with pytest.raises(ValueError, match="env_bucket"):
        LandabilityDataset(
            features=ds_v2.features[:10].clone(),
            margins=ds_v2.margins[:10].clone(),
            feasible=ds_v2.feasible[:10].clone(),
            fell=ds_v2.fell[:10].clone(),
            pushed_in_step=ds_v2.pushed_in_step[:10].clone(),
            retargeted_in_step=ds_v2.retargeted_in_step[:10].clone(),
            is_mid_swing=ds_v2.is_mid_swing[:10].clone(),
            env_bucket=torch.zeros(4, dtype=torch.uint8),
            policy_ckpt_sha=SHA_V3,
        )

    # Propagates across subset (int, bool, slice), with_thresholds, to, and _concat_datasets.
    sub_int = ds_v2.subset(torch.tensor([0, 3, 7]))
    assert torch.equal(sub_int.env_bucket, ds_v2.env_bucket[[0, 3, 7]])
    assert torch.equal(sub_int.cmd_source_u1, ds_v2.cmd_source_u1[[0, 3, 7]])
    assert torch.equal(sub_int.cmd_source_u2, ds_v2.cmd_source_u2[[0, 3, 7]])

    sub_sl = ds_v2.subset(slice(2, 9))
    assert torch.equal(sub_sl.env_bucket, ds_v2.env_bucket[2:9])

    thr_ds = ds_v2.with_thresholds(StepOutcomeThresholds(max_e_land_xy_m=0.02))
    assert torch.equal(thr_ds.env_bucket, ds_v2.env_bucket)
    assert torch.equal(thr_ds.cmd_source_u1, ds_v2.cmd_source_u1)
    assert torch.equal(thr_ds.cmd_source_u2, ds_v2.cmd_source_u2)

    cpu_ds = ds_v2.to("cpu")
    assert torch.equal(cpu_ds.env_bucket, ds_v2.env_bucket)

    cat_ds = _concat_datasets([ds_v2, ds_legacy])
    assert len(cat_ds) == len(ds_v2) + len(ds_legacy)
    assert torch.equal(cat_ds.env_bucket[: len(ds_v2)], ds_v2.env_bucket)
    assert torch.all(cat_ds.env_bucket[len(ds_v2) :] == BUCKET_UNKNOWN)
    assert torch.all(cat_ds.cmd_source_u1[len(ds_v2) :] == SRC_UNKNOWN)
    assert torch.all(cat_ds.cmd_source_u2[len(ds_v2) :] == SRC_UNKNOWN)


def test_split_train_val_stratifies_by_env_bucket_and_is_bit_exact_on_legacy() -> None:
    """split_train_val_dataset stratifies by env_bucket (including 255), prevents step_group_id
    leakage, handles singleton buckets cleanly, and stays bit-exact on legacy all-255 datasets.
    """
    # 1) Bit-exact legacy all-255 regression against pre-change unpushed/pushed RNG order.
    buf_leg = _make_synthetic_step_outcome_buffer(
        150, seed=211, mid_valid_frac=0.8, pushed_frac=0.2
    )
    ds_leg = dataset_from_step_outcome_buffer(buf_leg, include_mid_swing=True)
    assert torch.all(ds_leg.env_bucket == BUCKET_UNKNOWN)

    splits_leg = split_train_val_dataset(ds_leg, val_fraction=0.15, seed=42, exclude_pushed_train=True)
    assert set(splits_leg.keys()) == {"train", "val", "val_all", "pushed"}

    # Reproduce pre-change reference split directly using _select_val_groups on unpushed then pushed.
    pushed_cpu = ds_leg.pushed_in_step.cpu()
    unique_gids, inverse = torch.unique(ds_leg.step_group_id.cpu(), sorted=True, return_inverse=True)
    has_unp = torch.zeros(unique_gids.shape[0], dtype=torch.bool)
    has_unp[inverse[(~pushed_cpu).nonzero(as_tuple=False).squeeze(-1)]] = True
    gen_ref = torch.Generator(device="cpu").manual_seed(42)
    is_val_ref = torch.zeros(unique_gids.shape[0], dtype=torch.bool)
    val_u = _select_val_groups(has_unp.nonzero(as_tuple=False).squeeze(-1), 0.15, gen_ref)
    val_p = _select_val_groups((~has_unp).nonzero(as_tuple=False).squeeze(-1), 0.15, gen_ref)
    is_val_ref[val_u] = True
    is_val_ref[val_p] = True
    val_mask_ref = is_val_ref[inverse]
    assert torch.equal(splits_leg["val"].features, ds_leg.subset(val_mask_ref & (~pushed_cpu)).features)
    assert torch.equal(
        splits_leg["train"].features, ds_leg.subset((~val_mask_ref) & (~pushed_cpu)).features
    )
    assert torch.equal(splits_leg["val_all"].features, ds_leg.subset(val_mask_ref).features)

    # 2) Multi-bucket stratification across all 5 bucket codes (0, 1, 2, 3, 255) + group integrity.
    # Include a small bucket (4 steps) to verify every non-empty bucket with g >= 2 reaches val.
    counts = [40, 20, 16, 4, 10]
    codes = [BUCKET_NATURAL, BUCKET_MOMENTUM, BUCKET_UNIFORM, BUCKET_BOUNDARY, BUCKET_UNKNOWN]
    env_b = torch.cat([torch.full((c,), code, dtype=torch.uint8) for c, code in zip(counts, codes)])
    n_tot = int(env_b.shape[0])
    buf_mix = _make_synthetic_step_outcome_buffer(
        n_tot,
        seed=212,
        mid_valid_frac=0.85,
        pushed_frac=0.0,
        env_bucket=env_b,
    )
    ds_mix = dataset_from_step_outcome_buffer(buf_mix, include_mid_swing=True)
    splits_mix = split_train_val_dataset(ds_mix, val_fraction=0.15, seed=7, exclude_pushed_train=True)
    assert set(splits_mix.keys()) == {"train", "val", "val_all", "pushed"}

    g_tr = set(splits_mix["train"].step_group_id.tolist())
    g_va = set(splits_mix["val_all"].step_group_id.tolist())
    assert g_tr.isdisjoint(g_va), "step_group_id leaked across train and val_all"

    for code in codes:
        n_tr_b = int((splits_mix["train"].env_bucket == code).sum().item())
        n_va_b = int((splits_mix["val"].env_bucket == code).sum().item())
        assert n_tr_b > 0, f"bucket {code} missing from train"
        assert n_va_b > 0, f"bucket {code} missing from val"

    # 3) Singleton bucket (g == 1 group) stays safely in train without error.
    env_single = torch.cat(
        [torch.full((20,), BUCKET_NATURAL, dtype=torch.uint8), torch.tensor([BUCKET_BOUNDARY], dtype=torch.uint8)]
    )
    buf_single = _make_synthetic_step_outcome_buffer(
        21, seed=213, mid_valid_frac=0.5, pushed_frac=0.0, env_bucket=env_single
    )
    ds_single = dataset_from_step_outcome_buffer(buf_single, include_mid_swing=True)
    splits_single = split_train_val_dataset(ds_single, val_fraction=0.2, seed=3)
    assert int((splits_single["train"].env_bucket == BUCKET_BOUNDARY).sum().item()) >= 1
    assert int((splits_single["val"].env_bucket == BUCKET_BOUNDARY).sum().item()) == 0
    assert int((splits_single["val"].env_bucket == BUCKET_NATURAL).sum().item()) >= 1


def test_fit_temperature_and_trainer_calibration_subset_isolation_and_fallback() -> None:
    """fit_temperature & LandabilityTrainer calibrate strictly on calib_buckets, match legacy
    bit-for-bit on all-255 data, and warn + fall back cleanly when 0 rows match calib_buckets.
    """
    # 1) Direct fit_temperature isolation: natural logits are well-calibrated (T ~ 1.0), while
    #    boundary logits are 6x overconfident (which would drag unfiltered T far above 1.0).
    gen = torch.Generator().manual_seed(221)
    true_nat = torch.randn(1200, generator=gen) * 1.5
    y_nat = (torch.rand(1200, generator=gen) < torch.sigmoid(true_nat)).float()
    z_nat = true_nat

    true_bnd = torch.randn(1200, generator=gen) * 1.5
    y_bnd = (torch.rand(1200, generator=gen) < torch.sigmoid(true_bnd)).float()
    z_bnd = true_bnd * 6.0

    z_all = torch.cat([z_nat, z_bnd])
    y_all = torch.cat([y_nat, y_bnd])
    eb_all = torch.cat(
        [
            torch.full((1200,), BUCKET_NATURAL, dtype=torch.uint8),
            torch.full((1200,), BUCKET_BOUNDARY, dtype=torch.uint8),
        ]
    )

    cal_nat_direct = fit_temperature(z_nat, y_nat)
    cal_nat_filtered = fit_temperature(
        z_all, y_all, env_bucket=eb_all, calib_buckets=("natural", "unknown")
    )
    cal_unfiltered = fit_temperature(z_all, y_all)

    assert cal_nat_filtered["temperature"] == pytest.approx(cal_nat_direct["temperature"], abs=1e-12)
    assert cal_nat_filtered["nll_after"] == pytest.approx(cal_nat_direct["nll_after"], abs=1e-12)
    assert cal_nat_filtered["calib_count"] == 1200
    assert cal_nat_filtered["calib_fallback"] is False
    assert abs(cal_nat_filtered["temperature"] - cal_unfiltered["temperature"]) > 1.5

    # Legacy all-255 env_bucket yields bit-exact identical temperature & metrics.
    eb_leg = torch.full((z_all.shape[0],), BUCKET_UNKNOWN, dtype=torch.uint8)
    cal_leg = fit_temperature(z_all, y_all, env_bucket=eb_leg, calib_buckets=("natural", "unknown"))
    for key in ("temperature", "nll_before", "nll_after", "ece_before", "ece_after"):
        assert cal_leg[key] == pytest.approx(cal_unfiltered[key], abs=0.0)
    assert cal_leg["calib_fallback"] is False

    # Zero matching rows in fit_temperature warns & falls back to all rows.
    with pytest.warns(RuntimeWarning, match="calib_buckets"):
        cal_fb = fit_temperature(z_all, y_all, env_bucket=eb_all, calib_buckets=("uniform",))
    assert cal_fb["calib_fallback"] is True
    assert cal_fb["calib_count"] == int(z_all.shape[0])
    assert cal_fb["temperature"] == pytest.approx(cal_unfiltered["temperature"], abs=1e-12)

    # Parser validation edge cases.
    assert parse_calib_buckets(None) == ("natural", "unknown")
    assert parse_calib_buckets("natural, unknown, natural") == ("natural", "unknown")
    assert parse_calib_buckets([BUCKET_NATURAL, "boundary"]) == ("natural", "boundary")
    assert calib_bucket_mask(torch.tensor([0, 1, 2, 3, 255]), "natural,unknown").tolist() == [
        True,
        False,
        False,
        False,
        True,
    ]
    with pytest.raises(ValueError):
        parse_calib_buckets("nonexistent")
    with pytest.raises(ValueError):
        parse_calib_buckets("")
    with pytest.raises(TypeError):
        parse_calib_buckets([True])
    with pytest.raises(ValueError, match="env_bucket"):
        fit_temperature(z_nat, y_nat, calib_buckets=("natural",))

    # 2) End-to-end LandabilityTrainer: verify temperature is fitted strictly on calib_buckets
    #    and main E1 gate evaluates val_calib_metrics while report prints all buckets.
    n_steps = 400
    eb_v2 = torch.tensor(
        [BUCKET_NATURAL] * 160
        + [BUCKET_MOMENTUM] * 100
        + [BUCKET_UNIFORM] * 80
        + [BUCKET_BOUNDARY] * 60,
        dtype=torch.uint8,
    )
    src_v2 = torch.tensor(
        [SRC_NATURAL_BOUT] * 120
        + [SRC_NATURAL_IID] * 40
        + [SRC_MOMENTUM_BREAK] * 100
        + [SRC_UNIFORM] * 80
        + [SRC_BOUNDARY] * 60,
        dtype=torch.uint8,
    )
    buf_v2 = _make_synthetic_step_outcome_buffer(
        n_steps,
        seed=222,
        policy_ckpt_sha=SHA_V3,
        mid_valid_frac=0.80,
        pushed_frac=0.10,
        cmd_source_u1=src_v2,
        cmd_source_u2=src_v2,
        env_bucket=eb_v2,
    )
    ds_v2 = dataset_from_step_outcome_buffer(buf_v2, include_mid_swing=True)
    cfg = LandabilityCfg(
        hidden_dims=(32, 32),
        epochs=4,
        batch_size=64,
        val_fraction=0.20,
        seed=42,
        exclude_pushed=True,
        xi_noise_std=0.0,
        xi_dropout_prob=0.0,
        calibrate_temperature=True,
    )
    torch.manual_seed(1234)
    model = LandabilityHead(cfg)
    trainer = LandabilityTrainer(model, cfg, device="cpu", calib_buckets=("natural", "unknown"))
    summary = trainer.fit(ds_v2)

    assert summary["calib_buckets"] == ["natural", "unknown"]
    assert summary["calibration"]["calib_fallback"] is False
    assert 0 < summary["splits"]["val_calib"] < summary["splits"]["val"]
    assert summary["val_calib_metrics"]["count"] == summary["splits"]["val_calib"]

    # Recompute logits on val natural rows and confirm exact temperature match.
    splits = split_train_val_dataset(ds_v2, val_fraction=0.20, seed=42, exclude_pushed_train=True)
    val_nat = splits["val"].subset(splits["val"].env_bucket == BUCKET_NATURAL)
    assert len(val_nat) == summary["splits"]["val_calib"]
    with torch.no_grad():
        nat_logits = model.eval()(val_nat.features, apply_xi_aug=False).feasible_logit
    expected_cal = fit_temperature(nat_logits, val_nat.feasible, ece_num_bins=cfg.ece_num_bins)
    assert float(model.temperature.item()) == pytest.approx(expected_cal["temperature"], abs=1e-6)

    # Gate report main E1 numbers reflect val_calib_metrics, while bucket table contains all buckets.
    report = summary["gate_report"]
    assert "calib_buckets" in report
    assert "#### Per-Bucket & Command Source Breakdown" in report
    for slice_lbl in ("`bucket=natural`", "`bucket=momentum`", "`bucket=uniform`", "`bucket=boundary`"):
        assert slice_lbl in report
    # Count-0 unknown bucket is omitted from the Markdown table.
    assert "`bucket=unknown`" not in report

    # Fit-level calib_buckets override with 0 matching rows triggers warning + fallback.
    torch.manual_seed(1234)
    model_fb = LandabilityHead(cfg)
    trainer_fb = LandabilityTrainer(model_fb, cfg, device="cpu")
    with pytest.warns(RuntimeWarning, match="calib_buckets"):
        summary_fb = trainer_fb.fit(ds_v2, calib_buckets="unknown")
    assert summary_fb["calibration"]["calib_fallback"] is True
    assert summary_fb["splits"]["val_calib"] == summary_fb["splits"]["val"]


def test_evaluate_landability_bucket_source_slices_min_samples_single_class_and_gate_report() -> None:
    """evaluate_landability reports bucket=* & src_u1=* slices with feasible_rate alias, masks
    provenance slices < min_slice_samples to NaN (N/A) while keeping core 6 slices intact, handles
    single-class and empty slices without error, and formats gate reports cleanly.
    """
    # Construct 4 provenance regimes:
    # - natural (80 steps, two classes, 50 natural_bout + 30 natural_iid -> bout >= 50, iid < 50)
    # - momentum (20 steps < 50, two classes)
    # - uniform (60 steps >= 50, forced single-class all-feasible)
    # - boundary (0 steps -> count=0 in dict, omitted from Markdown table)
    n_nat_bout, n_nat_iid, n_mom, n_uni = 55, 25, 20, 60
    n_tot = n_nat_bout + n_nat_iid + n_mom + n_uni
    env_b = torch.tensor(
        [BUCKET_NATURAL] * (n_nat_bout + n_nat_iid)
        + [BUCKET_MOMENTUM] * n_mom
        + [BUCKET_UNIFORM] * n_uni,
        dtype=torch.uint8,
    )
    src_u1 = torch.tensor(
        [SRC_NATURAL_BOUT] * n_nat_bout
        + [SRC_NATURAL_IID] * n_nat_iid
        + [SRC_MOMENTUM_BREAK] * n_mom
        + [SRC_UNIFORM] * n_uni,
        dtype=torch.uint8,
    )
    buf = _make_synthetic_step_outcome_buffer(
        n_tot,
        seed=231,
        policy_ckpt_sha=SHA_V3,
        mid_valid_frac=0.0,
        pushed_frac=0.15,
        cmd_source_u1=src_u1,
        cmd_source_u2=src_u1,
        env_bucket=env_b,
    )
    ds = dataset_from_step_outcome_buffer(buf, include_mid_swing=False)
    # Force uniform slice to single-class (all feasible=1.0, fell=False, low tilt) to test N/A safety.
    uni_mask = ds.env_bucket == BUCKET_UNIFORM
    ds.feasible[uni_mask] = 1.0
    ds.fell[uni_mask] = False
    ds.margins[uni_mask, 2] = 0.05
    ds.margins[uni_mask, 6] = 0.0
    # Ensure momentum slice has both classes despite < 50 count.
    mom_idx = (ds.env_bucket == BUCKET_MOMENTUM).nonzero(as_tuple=False).squeeze(-1)
    ds.feasible[mom_idx[:10]] = 1.0
    ds.feasible[mom_idx[10:]] = 0.0

    torch.manual_seed(232)
    cfg = LandabilityCfg(hidden_dims=(32, 32))
    model = LandabilityHead(cfg).eval()
    model.fit_normalizer(ds.features)

    metrics = evaluate_landability(model, ds, include_buckets=True, min_slice_samples=50, device="cpu")
    buckets = metrics["buckets"]

    # Top-level & every slice expose feasible_rate == pos_rate.
    assert metrics["feasible_rate"] == pytest.approx(metrics["pos_rate"], abs=0.0)
    for bname, bm in buckets.items():
        if math.isnan(bm["pos_rate"]):
            assert math.isnan(bm["feasible_rate"]), f"{bname} feasible_rate mismatch"
        else:
            assert bm["feasible_rate"] == pytest.approx(bm["pos_rate"], abs=0.0)

    # Existing 6 core buckets remain unmasked even when pushed count < 50.
    assert 0 < buckets["pushed"]["count"] < 50
    assert math.isfinite(buckets["pushed"]["ece"])
    assert math.isfinite(buckets["pushed"]["brier"])

    # Provenance bucket=* slices:
    # - natural (80 >= 50, two classes) -> finite stats
    b_nat = buckets["bucket=natural"]
    assert b_nat["count"] == n_nat_bout + n_nat_iid
    assert math.isfinite(b_nat["auroc"]) and math.isfinite(b_nat["ece"]) and math.isfinite(b_nat["brier"])

    # - momentum (20 < 50, two classes) -> count & feasible_rate populated, stats masked to NaN
    b_mom = buckets["bucket=momentum"]
    assert b_mom["count"] == n_mom
    assert b_mom["feasible_rate"] == pytest.approx(0.5, abs=1e-6)
    for stat_k in ("auroc", "ece", "brier", "high_risk_fpr"):
        assert math.isnan(b_mom[stat_k]), f"expected NaN for small slice bucket=momentum[{stat_k}]"

    # - uniform (60 >= 50, single class) -> AUROC & HR_FPR are NaN without error, ECE/Brier finite
    b_uni = buckets["bucket=uniform"]
    assert b_uni["count"] == n_uni
    assert b_uni["feasible_rate"] == pytest.approx(1.0, abs=1e-6)
    assert math.isnan(b_uni["auroc"])
    assert math.isnan(b_uni["high_risk_fpr"])
    assert math.isfinite(b_uni["ece"]) and math.isfinite(b_uni["brier"])

    # - boundary & unknown (count == 0) -> present in dict with count=0 and NaN metrics
    for empty_key in ("bucket=boundary", "bucket=unknown", "src_u1=boundary", "src_u1=unknown"):
        assert empty_key in buckets
        assert buckets[empty_key]["count"] == 0
        assert math.isnan(buckets[empty_key]["auroc"])
        assert math.isnan(buckets[empty_key]["feasible_rate"])

    # - src_u1=* counts partition total dataset; natural_bout (55) finite, natural_iid (25) masked NaN.
    assert buckets["src_u1=natural_bout"]["count"] == n_nat_bout
    assert math.isfinite(buckets["src_u1=natural_bout"]["auroc"])
    assert buckets["src_u1=natural_iid"]["count"] == n_nat_iid
    assert math.isnan(buckets["src_u1=natural_iid"]["auroc"])
    assert math.isnan(buckets["src_u1=natural_iid"]["ece"])
    assert sum(buckets[k]["count"] for k in buckets if k.startswith("bucket=")) == n_tot
    assert sum(buckets[k]["count"] for k in buckets if k.startswith("src_u1=")) == n_tot

    # format_gate_report omits count==0 rows and renders N/A for small/single-class slices.
    nat_only_metrics = evaluate_landability(
        model, ds.subset(ds.env_bucket == BUCKET_NATURAL), include_buckets=True, device="cpu"
    )
    report, gates = format_gate_report(
        nat_only_metrics,
        cfg,
        bucket_metrics=metrics,
        calib_buckets=("natural", "unknown"),
    )
    assert set(gates.keys()) == {"auroc", "ece", "high_risk_fpr", "all_pass"}
    assert "`bucket=natural`" in report
    assert "`bucket=momentum`" in report
    assert "`bucket=uniform`" in report
    assert "`src_u1=natural_bout`" in report
    assert "`src_u1=natural_iid`" in report
    assert "`bucket=boundary`" not in report
    assert "`bucket=unknown`" not in report
    assert "`src_u1=boundary`" not in report
    assert "N/A" in report

    # Empty dataset produces canonical bucket=* and src_u1=* keys safely.
    empty_ds = ds.subset(torch.empty(0, dtype=torch.int64))
    empty_m = evaluate_landability(model, empty_ds, include_buckets=True, device="cpu")
    assert empty_m["count"] == 0
    assert math.isnan(empty_m["feasible_rate"])
    assert "bucket=natural" in empty_m["buckets"]
    assert "src_u1=uniform" in empty_m["buckets"]
    assert empty_m["buckets"]["bucket=natural"]["margin_mae"] is not empty_m["buckets"]["bucket=uniform"]["margin_mae"]

