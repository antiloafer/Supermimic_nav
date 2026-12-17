"""Unit tests for shared PyTorch footstep kinematics primitives, NumPy sampler utilities, and WM backend."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from supermimic.imagination.footstep_wm_backend import (
    Plan4Step,
    RolloutStartBatch,
    WorldModelRolloutBackend,
    assert_module_frozen,
    freeze_module,
    snapshot_module_checksums,
    verify_module_unchanged,
)
from supermimic.planner.footstep_sampler_np import (
    SAMPLER_HORIZON_STEPS,
    SAMPLER_NUM_MODES,
    SAMPLER_OBS_STATE_DIM,
    SAMPLER_OBS_STATE_WITH_XI_DIM,
    compute_sampler_raw_output_dim,
    compute_swing_sign_schedule_np,
    extract_landability_obs_core_np,
    physical_to_pretanh_np,
    pretanh_to_physical_np,
    project_steps_kinematics_np,
    quantize_step_duration_np,
)
from supermimic.planner.types import (
    G1_ELLIPSOID_LIMIT,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
)
from supermimic.policy.footstep_kinematics_torch import (
    compute_swing_sign_schedule_torch,
    extract_landability_obs_core_torch,
    infer_mode_from_emode_torch,
    infer_phi_from_timing_torch,
    physical_to_pretanh_torch,
    pretanh_to_physical_torch,
    project_steps_kinematics_torch,
    quantize_step_duration_torch,
    split_raw_sampler_output_torch,
)


def test_pretanh_roundtrip_and_numpy_parity() -> None:
    rng = np.random.default_rng(7)
    z_np = rng.uniform(-2.5, 2.5, size=(16, 6, 4)).astype(np.float32)
    sy_np = rng.choice([-1.0, 1.0], size=(16, 6)).astype(np.float32)

    phys_np = pretanh_to_physical_np(z_np, sign_y=sy_np)
    phys_t = pretanh_to_physical_torch(torch.from_numpy(z_np), sign_y=torch.from_numpy(sy_np))
    np.testing.assert_allclose(phys_t.numpy(), phys_np, atol=1e-6)

    z_back_np = physical_to_pretanh_np(phys_np, sign_y=sy_np)
    z_back_t = physical_to_pretanh_torch(phys_t, sign_y=torch.from_numpy(sy_np))
    np.testing.assert_allclose(z_back_t.numpy(), z_back_np, atol=1e-5)
    np.testing.assert_allclose(z_back_t.numpy(), z_np, atol=1e-4)


def test_project_steps_kinematics_torch_matches_numpy_and_bounds() -> None:
    rng = np.random.default_rng(19)
    dx_np = rng.uniform(-0.6, 0.7, size=(512,)).astype(np.float32)
    dy_np = rng.uniform(-0.6, 0.6, size=(512,)).astype(np.float32)
    dpsi_np = rng.uniform(-1.2, 1.2, size=(512,)).astype(np.float32)
    sy_np = rng.choice([-1.0, 1.0], size=(512,)).astype(np.float32)

    px_n, py_n, pa_n = project_steps_kinematics_np(dx_np, dy_np, dpsi_np, sy_np)
    px_t, py_t, pa_t = project_steps_kinematics_torch(
        torch.from_numpy(dx_np),
        torch.from_numpy(dy_np),
        torch.from_numpy(dpsi_np),
        torch.from_numpy(sy_np),
    )

    np.testing.assert_allclose(px_t.numpy(), px_n, atol=1e-6)
    np.testing.assert_allclose(py_t.numpy(), py_n, atol=1e-6)
    np.testing.assert_allclose(pa_t.numpy(), pa_n, atol=1e-6)

    assert np.all(px_n >= -G1_MAX_DX_BWD - 1e-6) and np.all(px_n <= G1_MAX_DX_FWD + 1e-6)
    dy_out = sy_np * py_n
    assert np.all(dy_out >= G1_MIN_LATERAL_Y - 1e-6) and np.all(dy_out <= G1_MAX_LATERAL_Y + 1e-6)
    yaw_out = sy_np * pa_n
    assert np.all(yaw_out >= -G1_MAX_DPSI_INWARD - 1e-6) and np.all(yaw_out <= G1_MAX_DPSI_OUTWARD + 1e-6)
    lat_rev = np.cos(pa_n) * dy_out - sy_np * np.sin(pa_n) * px_n
    assert np.all(lat_rev >= G1_MIN_ANTI_CROSSOVER_Y - 1e-5)
    dx_lim = np.where(px_n >= 0.0, G1_MAX_DX_FWD, G1_MAX_DX_BWD)
    ell = (px_n / dx_lim) ** 2 + ((dy_out - G1_NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (pa_n / 0.52) ** 2
    assert np.all(ell <= G1_ELLIPSOID_LIMIT + 1e-5)


def test_duration_quantization_swing_schedule_and_split() -> None:
    t_vals = np.array([0.25, 0.30, 0.311, 0.42, 0.539, 0.60], dtype=np.float32)
    q_np = quantize_step_duration_np(t_vals)
    q_t = quantize_step_duration_torch(torch.from_numpy(t_vals))
    np.testing.assert_allclose(q_t.numpy(), q_np, atol=1e-7)

    modes = np.array([MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP, MODE_DS_STOP], dtype=np.int64)
    first_l = np.array([True, False, True, False], dtype=bool)
    sched_np = compute_swing_sign_schedule_np(modes, first_l, horizon_steps=6)
    sched_t = compute_swing_sign_schedule_torch(
        torch.from_numpy(modes), torch.from_numpy(first_l), horizon_steps=6
    )
    np.testing.assert_allclose(sched_t.numpy(), sched_np, atol=0.0)

    for k in (SAMPLER_HORIZON_STEPS, 6):
        dim = compute_sampler_raw_output_dim(SAMPLER_NUM_MODES, k)
        raw = torch.randn(4, dim)
        pi_l, mu, log_std, stop_l, fs_l = split_raw_sampler_output_torch(raw, horizon_steps=k)
        assert pi_l.shape == (4, SAMPLER_NUM_MODES)
        assert mu.shape == (4, SAMPLER_NUM_MODES, k, 4)
        assert log_std.shape == (4, SAMPLER_NUM_MODES, k, 4)
        assert stop_l.shape == (4, SAMPLER_NUM_MODES, k, 1)
        assert fs_l.shape == (4, 1)


def test_obs_core_and_timing_helpers() -> None:
    obs40 = np.arange(SAMPLER_OBS_STATE_WITH_XI_DIM, dtype=np.float32)[None, :]
    core_np = extract_landability_obs_core_np(obs40)
    core_t = extract_landability_obs_core_torch(torch.from_numpy(obs40))
    np.testing.assert_allclose(core_t.numpy(), core_np, atol=0.0)
    assert core_t.shape == (1, 29)
    assert extract_landability_obs_core_torch(torch.from_numpy(obs40[:, :SAMPLER_OBS_STATE_DIM])).shape == (1, 29)

    phi = torch.tensor([0.0, 0.35, 0.72, 1.0], dtype=torch.float32)
    timing = torch.stack([torch.sin(np.pi * phi), torch.cos(np.pi * phi), 0.4 * (1.0 - phi)], dim=-1)
    torch.testing.assert_close(infer_phi_from_timing_torch(timing), phi, atol=1e-5, rtol=0.0)
    emode = torch.eye(3, dtype=torch.float32)
    assert infer_mode_from_emode_torch(emode).tolist() == [0, 1, 2]


def test_wm_backend_freeze_checksum_and_stub_rollout() -> None:
    mod = nn.Linear(4, 2)
    freeze_module(mod)
    assert_module_frozen(mod, name="lin")
    snap = snapshot_module_checksums(mod)
    assert verify_module_unchanged(mod, snap, name="lin") == []

    with torch.no_grad():
        mod.weight.add_(1.0)
    with pytest.raises(RuntimeError, match="mutated"):
        verify_module_unchanged(mod, snap, name="lin")

    mod2 = freeze_module(nn.Linear(4, 2))
    backend = WorldModelRolloutBackend(
        wm=mod2,
        policy=None,
        heads=None,
        rollout_fn=lambda *args, **kwargs: {"wm_return": torch.ones(2), "survival_final": torch.ones(2)},
    )
    sb = RolloutStartBatch(
        obs_state=torch.zeros(2, 40),
        path_waypoints=torch.zeros(2, 10, 6),
        obs_tubes=torch.zeros(2, 6, 7),
        state=torch.zeros(2, 71),
        xi=torch.zeros(2, 41),
        e_step_priv=torch.zeros(2, 84),
        obs_hist=torch.zeros(2, 1395),
        prev_action=torch.zeros(2, 29),
        plan={"mode": torch.zeros(2, dtype=torch.long)},
    )
    p4 = Plan4Step(
        steps_4=torch.zeros(2, 4, 4),
        stop_4=torch.zeros(2, 4),
        first_swing_is_left=torch.ones(2, dtype=torch.bool),
    )
    out = backend.evaluate(sb, p4, horizon=10)
    assert out["wm_return"].shape == (2,)
    assert torch.allclose(out["survival_final"], torch.ones(2))
