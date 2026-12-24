"""Comprehensive GPU Ego-Vision Teacher Unit, Parity, Zero-Sync & Integration Tests.

Includes generator determinism, reference parity, sensor, rollout, PPO and export checks.
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from supermimic.envs.ego_clutter_generator import (
    INTENT_NODES,
    N_CYLINDERS,
    cylinder_rays,
    sample_unified_se2_scenario,
)
from supermimic.envs.ego_grid_torch import (
    BatchedTorchEgoGrid,
    batched_esdf_2d_torch,
    project_se2_cursor_torch,
    sample_path_point_at_s_torch,
    shift_ego_grid_torch,
    shift_ref_path_torch,
    slice_ref_path_5d_torch,
)
from supermimic.envs.ego_training_sensors import BatchedGpuCylinderSensors, CylinderSensors
from supermimic.imagination.footstep_wm_backend import (
    snapshot_module_checksums,
    verify_module_unchanged,
)
from supermimic.kinematics.ego_sensor_geometry import (
    G1HeadSensorMountCfg,
    d435_unit_rays,
    mid360_unit_rays,
    rpy_extrinsic_xyz_to_mat,
)
from supermimic.planner.ego_esdf import DualESDF
from supermimic.planner.ego_grid import (
    EGO_GRID_CHANNELS,
    EGO_GRID_NX,
    EGO_GRID_NY,
    EGO_GRID_RES_M,
    LocalEgoGridBuilder,
    compute_esdf_2d_np,
)
from supermimic.planner.ego_sampler_np import (
    EGO_HIDDEN_DIM,
    EGO_HORIZON,
    EGO_INPUT_NAMES,
    EGO_PATH_NUM_WAYPOINTS,
    EGO_PATH_WAYPOINT_DIM,
    NumpyEgoFootstepSampler,
    shift_ego_grid,
    shift_ref_path_np,
)
from supermimic.planner.path_utils import SE2Path, compute_se2_progress_np, resample_ref_path_5d_np
from supermimic.policy.ego_footstep_net import EgoFootstepSamplerNet, export_ego_teacher
from supermimic.training.ego_imitation import collect_demonstrations, imitation_loss
from supermimic.training.ego_physical_rollout import (
    LayoutPrefetcher,
    _physical_clearances,
    interpolate_curriculum_ranges,
    query_geodesic_torch,
)
from supermimic.training.ego_ppo import (
    EGO_PRIV_STATE_DIM,
    EgoAsymmetricCritic,
    EgoPPOConfig,
    EgoRolloutBatch,
    _encode_ego_features,
    compute_masked_gae,
    evaluate_ego_action_torch,
    forward_ego_step_torch,
    ppo_update_batched,
    sample_ego_action_torch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_DEPLOY = REPO_ROOT / "scripts" / "deploy"


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Stage 1 Multiprocess Collect Determinism & BC Augmentations
# ---------------------------------------------------------------------------


def test_collect_demonstrations_workers_bit_identical() -> None:
    """``workers=4`` must produce exact bit-identical arrays to ``workers=1`` on CPU."""
    ref = collect_demonstrations(
        seed=19,
        sequences=4,
        obs_dim=40,
        device="cpu",
        min_steps=8,
        max_steps=10,
        workers=1,
    )
    par = collect_demonstrations(
        seed=19,
        sequences=4,
        obs_dim=40,
        device="cpu",
        min_steps=8,
        max_steps=10,
        workers=4,
    )
    assert set(ref.keys()) == set(par.keys())
    assert "ego_intent" not in ref
    expected_keys = {
        "local_grid",
        "obs_state",
        "local_ref_path",
        "step_delta",
        "prev_plan_shifted",
        "steps",
        "step_mask",
        "first_left",
        "blind",
        "event",
        "mask",
        "seed",
        "validation",
    }
    assert expected_keys.issubset(set(ref.keys()))
    assert ref["local_ref_path"].shape[2:] == (EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM)
    assert ref["local_ref_path"].dtype == np.float32
    for key in sorted(ref.keys()):
        assert ref[key].dtype == par[key].dtype, f"dtype mismatch on {key}"
        assert ref[key].shape == par[key].shape, f"shape mismatch on {key}"
        assert np.array_equal(ref[key], par[key]), f"non-identical values on {key}"


def test_imitation_loss_augmentations_non_mutating() -> None:
    """BC ``imitation_loss`` noise/dropout preserves input tensors and respects ``augment=False``."""
    torch.manual_seed(11)
    dev = _device()
    model = EgoFootstepSamplerNet(obs_dim=40).to(dev)
    # 32 steps plus six mid-swing decisions, alongside a padded short sequence.
    t_len, bsz = 38, 3
    obs = torch.zeros((t_len, bsz, 40), device=dev, dtype=torch.float32)
    obs[..., 0] = 1.0  # one-hot mode
    obs[..., 3] = 1.0  # cos(phi)
    obs[..., 9] = 1.0  # cos(sw_yaw)
    obs[..., 17] = 1.0  # cos(u1_yaw)
    obs[..., 22] = 1.0  # cos(pel_yaw)
    obs[..., 34:40] = 0.75  # xi_contact
    obs_orig = obs.clone()

    steps = torch.zeros((t_len, bsz, EGO_HORIZON, 5), device=dev, dtype=torch.float32)
    steps[..., 0] = 0.20
    steps[..., 1] = 0.24
    steps[..., 3] = 0.42

    local_ref = torch.zeros((t_len, bsz, EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM), device=dev)
    local_ref[..., 0] = torch.linspace(0.0, 2.5, EGO_PATH_NUM_WAYPOINTS, device=dev)
    local_ref[..., 2] = 1.0
    ref_orig = local_ref.clone()

    data = {
        "local_grid": torch.rand((t_len, bsz, EGO_GRID_CHANNELS, 64, 64), device=dev),
        "obs_state": obs,
        "local_ref_path": local_ref,
        "step_delta": torch.zeros((t_len, bsz, 3), device=dev),
        "prev_plan_shifted": torch.zeros((t_len, bsz, 28), device=dev),
        "steps": steps,
        "step_mask": torch.ones((t_len, bsz, EGO_HORIZON), device=dev, dtype=torch.bool),
        "first_left": torch.ones((t_len, bsz), device=dev, dtype=torch.bool),
        "blind": torch.zeros((t_len, bsz, 2, 64, 64), device=dev, dtype=torch.bool),
        "mask": torch.ones((t_len, bsz), device=dev, dtype=torch.bool),
    }

    data["mask"][12:, 1] = False
    data["obs_state"].requires_grad_()
    with torch.no_grad():
        loss_eval_a = imitation_loss(
            model, data, augment=False, obs_noise_std=0.2, xi_noise_std=0.2, xi_dropout_prob=0.5
        )
        loss_eval_b = imitation_loss(model, data, augment=False)
    torch.testing.assert_close(loss_eval_a, loss_eval_b, atol=0.0, rtol=0.0)
    assert torch.isfinite(loss_eval_a)

    loss_train = imitation_loss(
        model, data, augment=True, obs_noise_std=0.05, xi_noise_std=0.05, xi_dropout_prob=0.5
    )
    assert torch.isfinite(loss_train)
    loss_train.backward()
    assert obs.grad[-1, 0].abs().sum() > 0
    assert obs.grad[12:, 1].count_nonzero() == 0
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())
    torch.testing.assert_close(data["obs_state"], obs_orig, atol=0.0, rtol=0.0)
    torch.testing.assert_close(data["local_ref_path"], ref_orig, atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. Batched GPU ESDF, Shift Ops & BatchedTorchEgoGrid Parity
# ---------------------------------------------------------------------------


def test_batched_esdf_2d_torch_parity() -> None:
    """Exact match vs ``compute_esdf_2d_np`` on random, empty, full, single-cell, and vis masks."""
    rng = np.random.default_rng(2026)
    dev = _device()

    masks: list[np.ndarray] = []
    vis_list: list[np.ndarray] = []

    # Empty, full, single-cell (interior & corners), dense interior blob, random masks
    masks.append(np.zeros((EGO_GRID_NX, EGO_GRID_NY), dtype=bool))
    vis_list.append(np.ones((EGO_GRID_NX, EGO_GRID_NY), dtype=np.float32))

    masks.append(np.ones((EGO_GRID_NX, EGO_GRID_NY), dtype=bool))
    vis_list.append(np.ones((EGO_GRID_NX, EGO_GRID_NY), dtype=np.float32))

    # Full occ but zero visibility -> treated as empty (+1.0 m)
    masks.append(np.ones((EGO_GRID_NX, EGO_GRID_NY), dtype=bool))
    vis_list.append(np.zeros((EGO_GRID_NX, EGO_GRID_NY), dtype=np.float32))

    for cx, cy in ((0, 0), (31, 32), (63, 63)):
        m = np.zeros((EGO_GRID_NX, EGO_GRID_NY), dtype=bool)
        m[cx, cy] = True
        masks.append(m)
        vis_list.append(np.ones((EGO_GRID_NX, EGO_GRID_NY), dtype=np.float32))

    blob = np.zeros((EGO_GRID_NX, EGO_GRID_NY), dtype=bool)
    blob[12:28, 20:38] = True
    blob[0:8, 0:8] = True  # touches grid border (tests deep_occ border handling)
    masks.append(blob)
    vis_list.append(np.ones((EGO_GRID_NX, EGO_GRID_NY), dtype=np.float32))

    for p in (0.02, 0.12, 0.45, 0.85):
        masks.append(rng.random((EGO_GRID_NX, EGO_GRID_NY)) < p)
        vis_list.append((rng.random((EGO_GRID_NX, EGO_GRID_NY)) > 0.15).astype(np.float32))

    occ_np = np.stack(masks, axis=0)
    vis_np = np.stack(vis_list, axis=0)

    ref = np.stack(
        [
            compute_esdf_2d_np(occ_np[b], vis_np[b], resolution=EGO_GRID_RES_M)
            for b in range(occ_np.shape[0])
        ],
        axis=0,
    )
    got = batched_esdf_2d_torch(
        torch.as_tensor(occ_np, device=dev),
        torch.as_tensor(vis_np, device=dev),
        resolution=EGO_GRID_RES_M,
    )
    np.testing.assert_allclose(got.cpu().numpy(), ref, atol=1e-5, rtol=0.0)


def test_shift_ego_grid_and_ref_path_torch_parity() -> None:
    """Exact match of ``shift_ego_grid_torch``, ``shift_ref_path_torch``, and ``slice_ref_path_5d_torch`` vs NumPy refs."""
    rng = np.random.default_rng(77)
    dev = _device()
    bsz = 6
    grids_np = rng.random((bsz, EGO_GRID_CHANNELS, EGO_GRID_NX, EGO_GRID_NY)).astype(np.float32)
    grids_np[:, 10:12] = rng.uniform(-1.0, 1.0, (bsz, 2, EGO_GRID_NX, EGO_GRID_NY)).astype(
        np.float32
    )
    angles_np = rng.uniform(-math.pi, math.pi, (bsz, EGO_PATH_NUM_WAYPOINTS))
    refs_np = np.stack(
        [
            rng.uniform(-2.0, 4.0, (bsz, EGO_PATH_NUM_WAYPOINTS)),
            rng.uniform(-2.0, 2.0, (bsz, EGO_PATH_NUM_WAYPOINTS)),
            np.cos(angles_np),
            np.sin(angles_np),
            (rng.random((bsz, EGO_PATH_NUM_WAYPOINTS)) < 0.25).astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    deltas_np = rng.uniform((-0.3, -0.3, -0.4), (0.3, 0.3, 0.4), (bsz, 3)).astype(np.float32)

    ref_grids = np.stack([shift_ego_grid(grids_np[b], deltas_np[b]) for b in range(bsz)], axis=0)
    ref_paths = np.stack([shift_ref_path_np(refs_np[b], deltas_np[b]) for b in range(bsz)], axis=0)

    got_grids = shift_ego_grid_torch(
        torch.as_tensor(grids_np, device=dev), torch.as_tensor(deltas_np, device=dev)
    )
    got_paths = shift_ref_path_torch(
        torch.as_tensor(refs_np, device=dev), torch.as_tensor(deltas_np, device=dev)
    )
    np.testing.assert_allclose(got_grids.cpu().numpy(), ref_grids, atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(got_paths.cpu().numpy(), ref_paths, atol=1e-6, rtol=0.0)

    # Parity for slice_ref_path_5d_torch vs resample_ref_path_5d_np across padded paths (K <= 64)
    k_max = INTENT_NODES
    path_xy_b = np.zeros((bsz, k_max, 2), dtype=np.float32)
    path_psi_b = np.zeros((bsz, k_max), dtype=np.float32)
    path_s_b = np.zeros((bsz, k_max), dtype=np.float32)
    path_len_b = np.zeros((bsz,), dtype=np.int64)
    p_td_b = np.zeros((bsz, 2), dtype=np.float32)
    psi_td_b = np.zeros((bsz,), dtype=np.float32)
    p_mid_b = np.zeros((bsz, 2), dtype=np.float32)
    mid_yaw_b = np.zeros((bsz,), dtype=np.float32)
    s_cur_b = np.zeros((bsz,), dtype=np.float32)
    is_term_b = np.array([True, False, True, False, True, True], dtype=bool)
    stop_req_b = np.array([False, False, False, False, True, False], dtype=bool)
    ref_slices = []

    for b in range(bsz):
        if b == 5:
            # 12-knot stationary turn in place
            k = 12
            psi_k = np.linspace(-0.2, 1.4, k)
            xy_k = np.repeat(np.array([[1.0, 0.0]], dtype=np.float64), k, axis=0)
            s_k = compute_se2_progress_np(xy_k, psi_k, stationary_yaw_scale=0.5)
        else:
            k = int(4 + b * 5)
            ts = np.linspace(0.0, 1.0, k)
            xy_k = np.stack((1.0 + 4.5 * ts, 0.7 * np.sin(2.5 * ts) + 0.1 * b), axis=-1)
            dxy = np.gradient(xy_k, axis=0)
            psi_k = np.arctan2(dxy[:, 1], dxy[:, 0])
            s_k = compute_se2_progress_np(xy_k, psi_k, stationary_yaw_scale=0.5)
        se2 = SE2Path(xy=xy_k, psi=psi_k, v_ref=np.full(k, 0.5), s=s_k)
        s_cur_b[b] = float(0.35 * s_k[-1])
        p_td_b[b] = xy_k[min(k - 1, k // 3)] + rng.uniform(-0.1, 0.1, 2)
        psi_td_b[b] = float(psi_k[min(k - 1, k // 3)] + rng.uniform(-0.15, 0.15))
        p_mid_b[b] = p_td_b[b] + rng.uniform(-0.1, 0.1, 2)
        mid_yaw_b[b] = float(psi_td_b[b] + rng.uniform(-0.1, 0.1))

        path_xy_b[b, :k] = xy_k.astype(np.float32)
        path_xy_b[b, k:] = xy_k[-1].astype(np.float32)
        path_psi_b[b, :k] = psi_k.astype(np.float32)
        path_psi_b[b, k:] = psi_k[-1]
        path_s_b[b, :k] = s_k.astype(np.float32)
        path_s_b[b, k:] = s_k[-1]
        path_len_b[b] = k

        ref_slices.append(
            resample_ref_path_5d_np(
                se2,
                p_td_b[b],
                float(psi_td_b[b]),
                s_cursor=float(s_cur_b[b]),
                stop_req=bool(stop_req_b[b]),
                p_mid_xy=p_mid_b[b],
                mid_yaw=float(mid_yaw_b[b]),
                is_terminal=bool(is_term_b[b]),
            )
        )

    got_slices = slice_ref_path_5d_torch(
        torch.as_tensor(path_xy_b, device=dev),
        torch.as_tensor(path_psi_b, device=dev),
        torch.as_tensor(path_s_b, device=dev),
        torch.as_tensor(path_len_b, device=dev),
        torch.as_tensor(p_td_b, device=dev),
        torch.as_tensor(psi_td_b, device=dev),
        torch.as_tensor(s_cur_b, device=dev),
        is_terminal=torch.as_tensor(is_term_b, device=dev),
        stop_req=torch.as_tensor(stop_req_b, device=dev),
        p_mid_xy=torch.as_tensor(p_mid_b, device=dev),
        mid_yaw=torch.as_tensor(mid_yaw_b, device=dev),
    )
    np.testing.assert_allclose(got_slices.cpu().numpy(), np.stack(ref_slices, axis=0), atol=1e-5, rtol=0.0)

    # Zero-sync cursor projection & sliced ref construction check (CUDA strict sync mode if available)
    path_xy_t = torch.as_tensor(path_xy_b, device=dev)
    path_psi_t = torch.as_tensor(path_psi_b, device=dev)
    path_s_t = torch.as_tensor(path_s_b, device=dev)
    path_len_t = torch.as_tensor(path_len_b, device=dev)
    s_cur_t = torch.as_tensor(s_cur_b, device=dev)
    p_td_t = torch.as_tensor(p_td_b, device=dev)
    psi_td_t = torch.as_tensor(psi_td_b, device=dev)
    is_term_t = torch.as_tensor(is_term_b, device=dev)
    stop_req_t = torch.as_tensor(stop_req_b, device=dev)
    p_mid_t = torch.as_tensor(p_mid_b, device=dev)
    mid_yaw_t = torch.as_tensor(mid_yaw_b, device=dev)
    if dev.type == "cuda":
        torch.cuda.set_sync_debug_mode("error")
    try:
        s_new, e_lat, e_psi, tgt_psi = project_se2_cursor_torch(
            p_td_t, psi_td_t, path_xy_t, path_psi_t, path_s_t, path_len_t, s_cur_t
        )
        sampled_xy, sampled_psi = sample_path_point_at_s_torch(
            path_xy_t, path_psi_t, path_s_t, path_len_t, s_new
        )
        sliced = slice_ref_path_5d_torch(
            path_xy_t,
            path_psi_t,
            path_s_t,
            path_len_t,
            p_td_t,
            psi_td_t,
            s_new,
            is_terminal=is_term_t,
            stop_req=stop_req_t,
            p_mid_xy=p_mid_t,
            mid_yaw=mid_yaw_t,
        )
    finally:
        if dev.type == "cuda":
            torch.cuda.set_sync_debug_mode("default")
    assert sampled_xy.shape == (bsz, 2) and sampled_psi.shape == (bsz,)
    assert torch.isfinite(e_lat).all() and torch.isfinite(e_psi).all() and torch.isfinite(tgt_psi).all()
    assert sliced.shape == (bsz, EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM)
    assert torch.isfinite(sliced).all()


def test_batched_torch_ego_grid_matches_local_builder() -> None:
    """Exact parity vs ``LocalEgoGridBuilder`` on D435i & Mid-360 scans, roll, decay & ESDF query."""
    dev = _device()
    bsz = 3
    mount = G1HeadSensorMountCfg()
    d435_rays = d435_unit_rays(*mount.d435_res_wh, mount.d435_fov_h_deg, mount.d435_fov_v_deg)
    d435_rays = d435_rays @ rpy_extrinsic_xyz_to_mat(*mount.d435_rpy).T
    mid_rays = mid360_unit_rays(*mount.mid360_rings_az, *mount.mid360_sensor_el_deg)
    mid_rays = mid_rays @ rpy_extrinsic_xyz_to_mat(*mount.mid360_rpy).T

    # Distinct cylinder scenes per batch item (tall + low obstacles)
    columns = torch.tensor(
        [
            [[1.15, -0.30, 0.14, 1.20, 0.0, 0.0], [0.85, 0.30, 0.16, 0.16, 0.0, 0.0]],
            [[1.50, 0.25, 0.18, 1.40, 0.0, 0.0], [1.05, -0.45, 0.15, 0.15, 0.0, 0.0]],
            [[0.95, 0.05, 0.12, 0.17, 0.0, 0.0], [1.90, -0.20, 0.22, 1.60, 0.0, 0.0]],
        ],
        device=dev,
        dtype=torch.float32,
    )
    d435_orig = torch.tensor([[0.055, 0.018, 1.23]] * bsz, device=dev, dtype=torch.float32)
    mid_orig = torch.tensor([[0.010, 0.000, 1.26]] * bsz, device=dev, dtype=torch.float32)

    d435_dirs = torch.as_tensor(d435_rays, device=dev, dtype=torch.float32).unsqueeze(0).expand(
        bsz, -1, -1
    )
    mid_dirs = torch.as_tensor(mid_rays, device=dev, dtype=torch.float32).unsqueeze(0).expand(
        bsz, -1, -1
    )

    d_dist, d_geom = cylinder_rays(d435_orig, d435_dirs, columns, mount.d435_range_m[1])
    d_pts = d435_orig.unsqueeze(1) + d_dist.unsqueeze(-1) * d435_dirs
    d_hits = d_geom != -1
    d_valid = d_dist >= mount.d435_range_m[0]

    m_dist, m_geom = cylinder_rays(mid_orig, mid_dirs, columns, mount.mid360_range_m[1])
    m_pts = mid_orig.unsqueeze(1) + m_dist.unsqueeze(-1) * mid_dirs
    m_hits = m_geom != -1
    m_valid = m_dist >= mount.mid360_range_m[0]

    cpu_grids = [LocalEgoGridBuilder() for _ in range(bsz)]
    gpu_grid = BatchedTorchEgoGrid(bsz, dev)

    # 1. Integrate D435i x 2 + Mid-360 x 1
    for _ in range(2):
        gpu_grid.integrate_scan_torch(d435_orig, d_pts, d_hits, d_valid, sensor="d435")
        for b in range(bsz):
            v = d_valid[b].cpu().numpy()
            cpu_grids[b].integrate_scan(
                d435_orig[b].cpu().numpy(),
                d_pts[b].cpu().numpy()[v],
                d_hits[b].cpu().numpy()[v],
                sensor="d435",
            )

    gpu_grid.integrate_scan_torch(mid_orig, m_pts, m_hits, m_valid, sensor="mid360")
    for b in range(bsz):
        v = m_valid[b].cpu().numpy()
        cpu_grids[b].integrate_scan(
            mid_orig[b].cpu().numpy(),
            m_pts[b].cpu().numpy()[v],
            m_hits[b].cpu().numpy()[v],
            sensor="mid360",
        )

    ref_grid = np.stack([g.get_local_grid() for g in cpu_grids], axis=0)
    np.testing.assert_allclose(gpu_grid.get_local_grid().cpu().numpy(), ref_grid, atol=1e-5, rtol=0.0)

    ref_low_esdf = np.stack([g.get_dual_esdf_m()[0] for g in cpu_grids], axis=0)
    ref_body_esdf = np.stack([g.get_dual_esdf_m()[1] for g in cpu_grids], axis=0)
    got_low_esdf, got_body_esdf = gpu_grid.get_dual_esdf_m()
    np.testing.assert_allclose(got_low_esdf.cpu().numpy(), ref_low_esdf, atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(got_body_esdf.cpu().numpy(), ref_body_esdf, atol=1e-5, rtol=0.0)

    # 2. sample_dual_esdf_torch parity vs DualESDF.sample (in-bounds + OOB -> 1.0)
    q_xy_np = np.array(
        [
            [[0.50, 0.10], [1.15, -0.30], [5.00, 0.00]],
            [[1.45, 0.20], [0.00, 0.00], [-2.50, 1.00]],
            [[0.90, 0.05], [1.85, -0.15], [0.20, 4.00]],
        ],
        dtype=np.float32,
    )
    q_xy = torch.as_tensor(q_xy_np, device=dev)
    for body_flag in (False, True):
        got_q = gpu_grid.sample_dual_esdf_torch(q_xy, body=body_flag).cpu().numpy()
        for b in range(bsz):
            dual = DualESDF(*cpu_grids[b].get_dual_esdf_m())
            for k in range(q_xy_np.shape[1]):
                ref_d, _ = dual.sample(q_xy_np[b, k], np.zeros(2), 0.0, body=body_flag)
                assert abs(float(got_q[b, k]) - ref_d) < 1e-5

    # 3. Selective roll_on_stance_switch (env 0 & 2 switch, env 1 does NOT)
    deltas_xy_np = np.array([[0.25, -0.22], [0.30, 0.18], [0.18, 0.24]], dtype=np.float32)
    deltas_yaw_np = np.array([0.12, -0.15, -0.08], dtype=np.float32)
    switched_np = np.array([True, False, True], dtype=bool)
    gpu_grid.roll_on_stance_switch_torch(
        torch.as_tensor(deltas_xy_np, device=dev),
        torch.as_tensor(deltas_yaw_np, device=dev),
        torch.as_tensor(switched_np, device=dev),
    )
    for b in range(bsz):
        if switched_np[b]:
            cpu_grids[b].roll_on_stance_switch(deltas_xy_np[b], float(deltas_yaw_np[b]))
    ref_after_roll = np.stack([g.get_local_grid() for g in cpu_grids], axis=0)
    np.testing.assert_allclose(
        gpu_grid.get_local_grid().cpu().numpy(), ref_after_roll, atol=1e-5, rtol=0.0
    )

    # 4. Partial decay + stale-cell eviction (vis_conf < 0.15 -> zeroed)
    gpu_grid.decay(0.5)
    for g in cpu_grids:
        g.decay_step(0.5)
    ref_after_decay = np.stack([g.get_local_grid() for g in cpu_grids], axis=0)
    np.testing.assert_allclose(
        gpu_grid.get_local_grid().cpu().numpy(), ref_after_decay, atol=1e-5, rtol=0.0
    )

    gpu_grid.decay(3.5)
    for g in cpu_grids:
        g.decay_step(3.5)
    ref_evicted = np.stack([g.get_local_grid() for g in cpu_grids], axis=0)
    got_evicted = gpu_grid.get_local_grid().cpu().numpy()
    np.testing.assert_allclose(got_evicted, ref_evicted, atol=1e-5, rtol=0.0)
    assert float(got_evicted[:, 0].max()) == 0.0
    assert float(got_evicted[:, 1].max()) == 0.0
    assert float(got_evicted[:, 3].max()) == 0.0


# ---------------------------------------------------------------------------
# 3. BatchedGpuCylinderSensors Zero-Sync Verification on CUDA
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for sync debug check")
def test_batched_gpu_cylinder_sensors_zero_sync_cuda() -> None:
    """``BatchedGpuCylinderSensors`` with ``degradation=True`` has ZERO GPU->CPU syncs on CUDA."""
    dev = torch.device("cuda")
    bsz = 16
    sensors = BatchedGpuCylinderSensors(bsz, dev, seed=13, degradation=True, dt=0.02)

    columns = torch.zeros((bsz, 4, 6), device=dev, dtype=torch.float32)
    columns[:, 0] = torch.tensor([1.3, 0.25, 0.16, 1.5, 0.0, 0.0], device=dev)
    columns[:, 1] = torch.tensor([0.9, -0.35, 0.14, 0.16, 0.0, 0.0], device=dev)
    columns[:, 2] = torch.tensor([2.1, 0.00, 0.035, 1.2, 0.0, -0.1], device=dev)  # thin pillar
    columns[:, 3] = torch.tensor([1.8, -0.60, 0.20, 1.4, -0.1, 0.0], device=dev)

    eye = torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0).expand(bsz, 3, 3).contiguous()
    torso_pos = torch.tensor([0.0, 0.0, 1.15], device=dev).unsqueeze(0).expand(bsz, 3).contiguous()
    stance_pos = torch.zeros((bsz, 3), device=dev, dtype=torch.float32)
    stance_yaw = torch.zeros((bsz,), device=dev, dtype=torch.float32)
    deltas_xy = torch.full((bsz, 2), 0.20, device=dev, dtype=torch.float32)
    deltas_yaw = torch.full((bsz,), 0.05, device=dev, dtype=torch.float32)
    switched_true = (torch.arange(bsz, device=dev) % 2) == 0
    switched_false = torch.zeros((bsz,), device=dev, dtype=torch.bool)
    reset_mask = (torch.arange(bsz, device=dev) % 4) == 0
    query_xy = torch.zeros((bsz, 6, 2), device=dev, dtype=torch.float32)
    query_xy[..., 0] = 1.0

    # Warm up lazy caches (EDT tables) once before turning on strict error mode
    sensors.update(
        columns,
        0.0,
        0.02,
        (torso_pos, eye),
        (torso_pos, eye),
        stance_pos,
        stance_yaw,
        deltas_xy,
        deltas_yaw,
        switched_false,
        tick=0,
    )
    _ = sensors.get_local_grid()
    _ = sensors.sample_dual_esdf_torch(query_xy, body=True)
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        for tick in range(1, 25):
            t_now = 0.02 * tick
            sw = switched_true if tick % 8 == 0 else switched_false
            sensors.update(
                columns,
                t_now,
                0.02,
                (torso_pos, eye),
                (torso_pos, eye),
                stance_pos,
                stance_yaw,
                deltas_xy,
                deltas_yaw,
                sw,
                tick=tick,
            )
            if tick == 15:
                sensors.reset(reset_mask)
            grid = sensors.get_local_grid()
            esdf_low, esdf_body = sensors.get_dual_esdf_m()
            _ = sensors.sample_dual_esdf_torch(query_xy, body=False)
            _ = sensors.sample_dual_esdf_torch(query_xy, body=True)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert grid.shape == (bsz, EGO_GRID_CHANNELS, EGO_GRID_NX, EGO_GRID_NY)
    assert esdf_low.shape == (bsz, EGO_GRID_NX, EGO_GRID_NY)
    assert esdf_body.shape == (bsz, EGO_GRID_NX, EGO_GRID_NY)
    assert torch.isfinite(grid).all()
    assert float(grid[:, 3].max().item()) > 0.5


def test_batched_gpu_sensors_clean_parity_vs_cpu_cylinder_sensors() -> None:
    """With ``degradation=False``, ``BatchedGpuCylinderSensors`` matches legacy ``CylinderSensors``."""
    dev = _device()
    bsz = 2
    columns = torch.tensor(
        [
            [[1.25, -0.25, 0.15, 1.30, 0.0, 0.0], [0.90, 0.30, 0.15, 0.16, 0.0, 0.0]],
            [[1.40, 0.30, 0.18, 1.20, 0.0, 0.0], [1.05, -0.30, 0.14, 0.15, 0.0, 0.0]],
        ],
        device=dev,
        dtype=torch.float32,
    )
    gpu_s = BatchedGpuCylinderSensors(bsz, dev, seed=5, degradation=False, dt=0.02)
    cpu_s = CylinderSensors(bsz, str(dev), seed=5, degradation=False)

    t_pos = np.array([[0.0, 0.0, 1.15], [0.1, -0.05, 1.15]], dtype=np.float32)
    t_rot = np.stack([rpy_extrinsic_xyz_to_mat(0.0, 0.0, 0.0), rpy_extrinsic_xyz_to_mat(0.0, 0.0, 0.15)])
    s_pos = np.array([[0.0, 0.12, 0.0], [0.1, 0.07, 0.0]], dtype=np.float32)
    s_yaw = np.array([0.0, 0.15], dtype=np.float32)

    t_pos_t = torch.as_tensor(t_pos, device=dev)
    t_rot_t = torch.as_tensor(t_rot, device=dev, dtype=torch.float32)
    s_pos_t = torch.as_tensor(s_pos, device=dev)
    s_yaw_t = torch.as_tensor(s_yaw, device=dev)

    for tick in range(6):
        t_now = 0.02 * tick
        gpu_s.update(
            columns, t_now, 0.02, (t_pos_t, t_rot_t), (t_pos_t, t_rot_t), s_pos_t, s_yaw_t, tick=tick
        )
        cpu_s.update(columns, t_now, 0.02, (t_pos, t_rot), (t_pos, t_rot), s_pos, s_yaw)

    ref = np.stack([g.get_local_grid() for g in cpu_s.grids], axis=0)
    got = gpu_s.get_local_grid().cpu().numpy()
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=0.0)


# ---------------------------------------------------------------------------
# 4. Batched (T_max, B) Recurrent PPO: Gradients, Exact Masks, KL-to-BC & GAE
# ---------------------------------------------------------------------------


def _make_synthetic_rollout_batch(
    model: EgoFootstepSamplerNet,
    critic: EgoAsymmetricCritic,
    *,
    t_len: int = 6,
    bsz: int = 8,
    device: torch.device,
    seed: int = 42,
) -> EgoRolloutBatch:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    obs_dim = model.obs_dim

    local_grid = torch.rand((t_len, bsz, EGO_GRID_CHANNELS, 64, 64), device=device, generator=gen)
    obs_state = torch.randn((t_len, bsz, obs_dim), device=device, generator=gen) * 0.2
    local_ref_path = torch.zeros(
        (t_len, bsz, EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM), device=device
    )
    local_ref_path[..., 0] = torch.linspace(0.0, 2.5, EGO_PATH_NUM_WAYPOINTS, device=device)
    local_ref_path[..., 2] = 1.0
    step_delta = torch.randn((t_len, bsz, 3), device=device, generator=gen) * 0.1
    prev_plan = torch.zeros((t_len, bsz, 28), device=device)
    priv_state = torch.randn((t_len, bsz, EGO_PRIV_STATE_DIM), device=device, generator=gen) * 0.3

    valid_mask = torch.ones((t_len, bsz), device=device, dtype=torch.bool)
    valid_mask[-2:, -2:] = False  # variable-length tail padding
    done_mask = torch.zeros((t_len, bsz), device=device, dtype=torch.bool)
    done_mask[2, 0] = True  # mid-sequence episode reset
    done_mask[-1, :] = True

    first_swing_mask = torch.zeros((t_len, bsz), device=device, dtype=torch.bool)
    first_swing_mask[0, :] = True
    first_swing_mask[3, 0] = True  # new episode after done_mask[2, 0]

    u1_locked_mask = torch.zeros((t_len, bsz), device=device, dtype=torch.bool)
    u1_locked_mask[1, ::2] = True
    u1_locked_mask[2, 1::2] = True

    mode = torch.zeros((t_len, bsz), device=device, dtype=torch.int64)
    latent = torch.zeros((t_len, bsz, EGO_HORIZON, 4), device=device)
    stops = torch.zeros((t_len, bsz, EGO_HORIZON), device=device)
    first_foot = torch.zeros((t_len, bsz), device=device, dtype=torch.int64)
    old_log_prob = torch.zeros((t_len, bsz), device=device)
    old_value = torch.zeros((t_len, bsz), device=device)
    rewards = torch.randn((t_len, bsz), device=device, generator=gen) * 0.5 + 0.2
    bootstrap_value = torch.randn((bsz,), device=device, generator=gen) * 0.1

    h = torch.zeros((bsz, EGO_HIDDEN_DIM), device=device)
    with torch.no_grad():
        for t in range(t_len):
            raw_t, h_next, fs_logit_t, ff_t = forward_ego_step_torch(
                model,
                local_grid[t],
                obs_state[t],
                local_ref_path[t],
                step_delta[t],
                prev_plan[t],
                h,
                first_swing_mask[t],
                sample_first_foot=True,
                generator=gen,
            )
            samp = sample_ego_action_torch(
                raw_t,
                fs_logit_t,
                first_swing_mask[t],
                u1_locked_mask[t],
                first_foot=ff_t,
                generator=gen,
            )
            h_step = torch.where(valid_mask[t, :, None], h_next, h)
            val_t = critic(h_step, priv_state[t])
            mode[t] = samp["mode"]
            latent[t] = samp["latent"]
            stops[t] = samp["stops"]
            first_foot[t] = samp["first_foot"]
            old_log_prob[t] = samp["log_prob"]
            old_value[t] = val_t
            h = torch.where((valid_mask[t] & done_mask[t])[:, None], torch.zeros_like(h), h_step)

    return EgoRolloutBatch(
        local_grid=local_grid,
        obs_state=obs_state,
        local_ref_path=local_ref_path,
        step_delta=step_delta,
        prev_plan_shifted=prev_plan,
        priv_state=priv_state,
        mode=mode,
        latent=latent,
        stops=stops,
        first_foot=first_foot,
        valid_mask=valid_mask,
        done_mask=done_mask,
        u1_locked_mask=u1_locked_mask,
        first_swing_mask=first_swing_mask,
        old_log_prob=old_log_prob,
        old_value=old_value,
        rewards=rewards,
        bootstrap_value=bootstrap_value,
    )


def test_ppo_exact_u1_lock_and_post_stop_zero_gradients() -> None:
    """Verify exact 0.0 gradient on ``u_1`` when ``u1_locked`` and on all post-stop steps."""
    dev = _device()
    torch.manual_seed(101)
    bsz = 4
    # Layout of raw_chosen (166), matching split_raw_sampler_output_torch:
    #   [0:3]     pi_logits (3)
    #   [3:147]   cont (3, 6, 4, 2) where [..., 0] = mu, [..., 1] = log_std
    #   [147:165] stop_logits (3, 6)
    #   [165]     first_swing_logit

    # Case A: u1_locked_mask=True (phi > 0.65) and no stops -> k=0 MUST have exact 0.0 grad!
    raw = (torch.randn((bsz, 166), device=dev) * 0.3).requires_grad_(True)
    ref_raw = torch.randn((bsz, 166), device=dev) * 0.3
    fs_logit = (torch.randn((bsz,), device=dev) * 0.3).requires_grad_(True)
    ref_fs = torch.randn((bsz,), device=dev) * 0.3
    mode = torch.tensor([0, 1, 2, 1], device=dev, dtype=torch.int64)
    latent = torch.randn((bsz, EGO_HORIZON, 4), device=dev) * 0.2
    stops = torch.zeros((bsz, EGO_HORIZON), device=dev)
    first_foot = torch.zeros((bsz,), device=dev, dtype=torch.int64)
    first_swing_mask = torch.zeros((bsz,), device=dev, dtype=torch.bool)
    u1_locked_mask = torch.ones((bsz,), device=dev, dtype=torch.bool)

    out = evaluate_ego_action_torch(
        raw,
        fs_logit,
        mode,
        latent,
        stops,
        first_foot,
        first_swing_mask,
        u1_locked_mask,
        ref_raw_chosen=ref_raw,
        ref_first_swing_logit=ref_fs,
    )
    total = (
        out["log_prob"].sum()
        + 0.1 * out["entropy_discrete"].sum()
        + 0.1 * out["entropy_continuous"].sum()
        - 0.2 * out["kl_bc"].sum()
    )
    total.backward()
    assert raw.grad is not None and fs_logit.grad is not None
    # k=0 across ALL modes (both chosen and KL-expected) must be strictly zero!
    cont_g = raw.grad[:, 3:147].reshape(bsz, 3, EGO_HORIZON, 4, 2)
    mu_g = cont_g[..., 0]
    ls_g = cont_g[..., 1]
    st_g = raw.grad[:, 147:165].reshape(bsz, 3, EGO_HORIZON)
    assert float(mu_g[:, :, 0, :].abs().max().item()) == 0.0
    assert float(ls_g[:, :, 0, :].abs().max().item()) == 0.0
    assert float(st_g[:, :, 0].abs().max().item()) == 0.0
    assert float(fs_logit.grad.abs().max().item()) == 0.0
    # Active steps k=1..5 MUST have non-zero gradients
    assert float(mu_g[:, :, 1:, :].abs().max().item()) > 0.0
    assert float(ls_g[:, :, 1:, :].abs().max().item()) > 0.0
    assert float(st_g[:, :, 1:].abs().max().item()) > 0.0

    # Case B: monotone stop at k=1 -> stops=[0, 1, 1, 1, 1, 1]; post-stop k=2..5 MUST be exact 0.0!
    raw_b = (torch.randn((bsz, 166), device=dev) * 0.3).requires_grad_(True)
    fs_b = (torch.randn((bsz,), device=dev) * 0.3).requires_grad_(True)
    stops_b = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 1.0]] * bsz, device=dev)
    u1_unlocked = torch.zeros((bsz,), device=dev, dtype=torch.bool)
    out_b = evaluate_ego_action_torch(
        raw_b,
        fs_b,
        mode,
        latent,
        stops_b,
        first_foot,
        first_swing_mask,
        u1_unlocked,
        ref_raw_chosen=ref_raw,
        ref_first_swing_logit=ref_fs,
    )
    total_b = (
        out_b["log_prob"].sum()
        + 0.1 * out_b["entropy"].sum()
        - 0.2 * out_b["kl_bc"].sum()
    )
    total_b.backward()
    assert raw_b.grad is not None
    cont_gb = raw_b.grad[:, 3:147].reshape(bsz, 3, EGO_HORIZON, 4, 2)
    mu_gb = cont_gb[..., 0]
    ls_gb = cont_gb[..., 1]
    st_gb = raw_b.grad[:, 147:165].reshape(bsz, 3, EGO_HORIZON)
    assert float(mu_gb[:, :, 2:, :].abs().max().item()) == 0.0
    assert float(ls_gb[:, :, 2:, :].abs().max().item()) == 0.0
    assert float(st_gb[:, :, 2:].abs().max().item()) == 0.0
    # k=0 and stopping step k=1 remain active
    assert float(mu_gb[:, :, :2, :].abs().max().item()) > 0.0
    assert float(st_gb[:, :, :2].abs().max().item()) > 0.0

    # Case C: DS-exit staying stopped (first_swing_mask=True, stops=[1,1,1,1,1,1]) ->
    # zero continuous grad on all k=0..5, active stop_0 and first_swing_logit!
    raw_c = (torch.randn((bsz, 166), device=dev) * 0.3).requires_grad_(True)
    fs_c = (torch.randn((bsz,), device=dev) * 0.3).requires_grad_(True)
    stops_c = torch.ones((bsz, EGO_HORIZON), device=dev)
    fs_active = torch.ones((bsz,), device=dev, dtype=torch.bool)
    out_c = evaluate_ego_action_torch(
        raw_c,
        fs_c,
        mode,
        latent,
        stops_c,
        first_foot,
        fs_active,
        u1_unlocked,
        ref_raw_chosen=ref_raw,
        ref_first_swing_logit=ref_fs,
    )
    (out_c["log_prob"].sum() + 0.1 * out_c["entropy"].sum() - 0.2 * out_c["kl_bc"].sum()).backward()
    assert raw_c.grad is not None and fs_c.grad is not None
    assert float(raw_c.grad[:, 3:147].abs().max().item()) == 0.0
    assert float(raw_c.grad[:, 147:165].reshape(bsz, 3, EGO_HORIZON)[:, :, 1:].abs().max().item()) == 0.0
    assert float(raw_c.grad[:, 147:165].reshape(bsz, 3, EGO_HORIZON)[:, :, 0].abs().max().item()) > 0.0
    assert float(fs_c.grad.abs().max().item()) > 0.0


def test_encode_ego_features_matches_forward_step() -> None:
    """Fast-path ``_encode_ego_features`` matches ``forward_ego_step_torch`` slow path (< 1e-5)."""
    dev = _device()
    torch.manual_seed(111)
    model = EgoFootstepSamplerNet(obs_dim=40).to(dev).eval()
    t_len, bsz = 3, 4
    local_grid = torch.rand((t_len, bsz, EGO_GRID_CHANNELS, 64, 64), device=dev)
    obs_state = torch.randn((t_len, bsz, 40), device=dev) * 0.2
    local_ref_path = torch.zeros((t_len, bsz, EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM), device=dev)
    local_ref_path[..., 0] = torch.linspace(0.0, 2.5, EGO_PATH_NUM_WAYPOINTS, device=dev)
    local_ref_path[..., 2] = 1.0
    step_delta = torch.randn((t_len, bsz, 3), device=dev) * 0.1
    prev_plan = torch.randn((t_len, bsz, 28), device=dev) * 0.1
    fs_mask = torch.zeros((bsz,), device=dev, dtype=torch.bool)
    with torch.inference_mode():
        fused = _encode_ego_features(model, local_grid, obs_state, local_ref_path, step_delta, prev_plan)
        for t in range(t_len):
            h0 = torch.zeros((bsz, EGO_HIDDEN_DIM), device=dev)
            h_fast = model.gru(fused[t], h0)
            raw_fast = model.head_out(torch.nn.functional.silu(model.head_fc(h_fast)))
            raw_slow, h_slow, _, _ = forward_ego_step_torch(
                model,
                local_grid[t],
                obs_state[t],
                local_ref_path[t],
                step_delta[t],
                prev_plan[t],
                h0,
                fs_mask,
                check_ds_exit=False,
            )
            torch.testing.assert_close(h_fast, h_slow, atol=1e-5, rtol=0.0)
            torch.testing.assert_close(raw_fast, raw_slow, atol=1e-5, rtol=0.0)


def test_ppo_batched_kl_bc_and_active_gradients() -> None:
    """Verify exact zero/positive ``kl_bc``, frozen ``ref_actor``, and active batched PPO updates."""
    dev = _device()
    torch.manual_seed(202)
    model = EgoFootstepSamplerNet(obs_dim=40).to(dev)
    ref_actor = copy.deepcopy(model).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)
    ref_snap = snapshot_module_checksums(ref_actor)

    critic = EgoAsymmetricCritic(hidden_dim=EGO_HIDDEN_DIM, priv_dim=EGO_PRIV_STATE_DIM).to(dev)
    batch = _make_synthetic_rollout_batch(model, critic, t_len=6, bsz=8, device=dev)

    # 1. Exact zero kl_bc when model == ref_actor (using 0-lr optimizer to inspect initial kl_bc)
    opt_zero = torch.optim.SGD([*model.parameters(), *critic.parameters()], lr=0.0)
    cfg_check = EgoPPOConfig(epochs=1, num_minibatches=2, w_kl_bc=0.2, kl_bc_target=None)
    m_eq = ppo_update_batched(model, critic, opt_zero, batch, ref_actor=ref_actor, cfg=cfg_check)
    assert abs(m_eq["kl_bc"]) < 1e-7, f"Expected exact zero kl_bc when equal, got {m_eq['kl_bc']}"
    assert math.isfinite(m_eq["loss"]) and m_eq["valid_decisions"] == float(batch.valid_mask.sum())

    # 2. Real optimization step -> active gradients, weights move, kl_bc becomes strictly positive
    optimizer = torch.optim.AdamW([*model.parameters(), *critic.parameters()], lr=3e-3)
    cfg_train = EgoPPOConfig(epochs=2, num_minibatches=2, w_kl_bc=0.15, kl_bc_target=0.08)
    before_head = model.head_out.weight.detach().clone()
    before_critic = critic.mlp[-1].weight.detach().clone()

    m_upd = ppo_update_batched(model, critic, optimizer, batch, ref_actor=ref_actor, cfg=cfg_train)
    assert math.isfinite(m_upd["loss"])
    assert (model.head_out.weight.detach() - before_head).abs().max().item() > 0.0
    assert (critic.mlp[-1].weight.detach() - before_critic).abs().max().item() > 0.0

    # After perturbing model away from ref_actor, kl_bc MUST be strictly positive
    m_pert = ppo_update_batched(model, critic, opt_zero, batch, ref_actor=ref_actor, cfg=cfg_check)
    assert m_pert["kl_bc"] > 1e-6, f"Expected positive kl_bc after update, got {m_pert['kl_bc']}"

    # Frozen ref_actor MUST remain bit-for-bit unchanged
    verify_module_unchanged(ref_actor, ref_snap, name="ref_actor")


def test_compute_masked_gae_padding_and_resets() -> None:
    """Verify ``compute_masked_gae`` passes bootstrap through tail padding and resets on done."""
    dev = _device()
    rewards = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 99.0]], device=dev)
    values = torch.tensor([[0.5, 1.0], [1.5, 2.0], [2.5, 99.0]], device=dev)
    valid = torch.tensor([[True, True], [True, True], [True, False]], device=dev)
    done = torch.tensor([[False, False], [True, False], [False, False]], device=dev)
    boot = torch.tensor([10.0, 20.0], device=dev)

    adv, ret = compute_masked_gae(rewards, values, valid, done, boot, gamma=0.9, gae_lambda=0.5)
    # Env 1 padded slot t=2 must be 0.0, while t=1 bootstraps from boot[1]=20.0!
    assert float(adv[2, 1].item()) == 0.0
    assert float(ret[2, 1].item()) == 0.0
    exp_adv_1_1 = 4.0 + 0.9 * 20.0 - 2.0
    assert abs(float(adv[1, 1].item()) - exp_adv_1_1) < 1e-5
    # Env 0 done at t=1 does NOT bootstrap from t=2
    exp_adv_1_0 = 3.0 - 1.5
    assert abs(float(adv[1, 0].item()) - exp_adv_1_0) < 1e-5


# ---------------------------------------------------------------------------
# 5. Export Parity (ONNX IR <= 9 & NumPy .npz, obs_dim=34 & 40)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("obs_dim", [34, 40])
def test_export_parity_onnx_and_numpy(tmp_path: Path, obs_dim: int) -> None:
    """Exported ONNX (``ir_version <= 9``) and ``.npz`` match PyTorch within ``< 1e-5``."""
    pytest.importorskip("onnx")
    torch.manual_seed(obs_dim + 7)
    model = EgoFootstepSamplerNet(obs_dim=obs_dim)
    report = export_ego_teacher(model, tmp_path / f"obs_{obs_dim}", verify=True)
    assert int(report["ir_version"]) <= 9
    assert float(report["numpy_max_abs_error"]) < 1e-5
    assert float(report["onnx_max_abs_error"]) < 1e-5
    with np.load(tmp_path / f"obs_{obs_dim}" / "teacher.npz", allow_pickle=False) as z:
        assert int(z["obs_dim"]) == obs_dim
        assert not any("critic" in k or "blind_occ" in k for k in z.files)


# ---------------------------------------------------------------------------
# 6. Strict Import Isolation (planner/ & deploy/ zero torch/mjlab/mujoco)
# ---------------------------------------------------------------------------


def test_strict_onboard_import_isolation() -> None:
    """``supermimic.planner`` and ``supermimic.deploy`` import zero ``torch``/``mjlab``/``mujoco``."""
    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)

    code_onboard = """
import sys
sys.modules["scipy.ndimage"] = None
import supermimic.planner
import supermimic.planner.ego_grid
import supermimic.planner.ego_esdf
import supermimic.planner.ego_sampler_np
import supermimic.planner.hybrid_planner
import supermimic.deploy
import supermimic.deploy.core
import supermimic.deploy.stance_estimator

forbidden = ("torch", "mjlab", "mujoco", "scipy.ndimage")
leaked = [
    m for m, mod in sys.modules.items()
    if mod is not None and any(m == f or m.startswith(f + ".") for f in forbidden)
]
assert not leaked, f"Forbidden modules leaked into planner/deploy: {leaked}"
"""
    p1 = subprocess.run(
        [sys.executable, "-c", code_onboard],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, f"Onboard isolation failed:\n{p1.stdout}\n{p1.stderr}"

    code_sim = f"""
import sys
sys.path.insert(0, {str(SCRIPTS_DEPLOY)!r})
import sim_sensors
import sim2sim

forbidden = ("torch", "mjlab")
leaked = [m for m in sys.modules if any(m == f or m.startswith(f + ".") for f in forbidden)]
assert not leaked, f"Forbidden modules leaked into sim2sim: {{leaked}}"
"""
    p2 = subprocess.run(
        [sys.executable, "-c", code_sim],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, f"sim2sim isolation failed:\n{p2.stdout}\n{p2.stderr}"


# ---------------------------------------------------------------------------
# 7. Real GPU Physical Rollout Zero-Sync & Frozen Asset Checksums
# ---------------------------------------------------------------------------


def _resolve_policy_and_landability_ckpts() -> tuple[Path, Path]:
    v3_p = REPO_ROOT / "logs" / "footstep_walk_v3_2gpu" / "ckpt_0060000.pt"
    v3_l = REPO_ROOT / "logs" / "landability_v3_mix2_merged_nopw" / "landability_ckpt.pt"
    if v3_p.is_file() and v3_l.is_file():
        return v3_p, v3_l
    g2_p = REPO_ROOT / "logs" / "footstep_walk_gen2_stable_2gpu" / "ckpt_0060000.pt"
    g2_l = REPO_ROOT / "logs" / "landability_gen2_stable_nopw" / "landability_ckpt.pt"
    return g2_p, g2_l


def test_collect_physics_tick_has_no_host_reads():
    from supermimic.training.ego_physical_rollout import collect_physics_gpu

    tree = ast.parse(inspect.getsource(collect_physics_gpu))
    (loop,) = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "tick"
    ]
    assert not [
        ast.unparse(call) for call in ast.walk(loop)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        and call.func.attr in {"cpu", "numpy", "item"}
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU physical rollout")
def test_collect_physics_gpu_zero_sync_and_frozen_assets() -> None:
    """``collect_physics_gpu`` passes strict zero-sync mode & keeps frozen assets bit-identical."""
    policy_ckpt, land_ckpt = _resolve_policy_and_landability_ckpts()
    if not policy_ckpt.is_file() or not land_ckpt.is_file():
        pytest.skip("Frozen v3 policy or landability checkpoint missing")

    from supermimic.imagination.footstep_wm_backend import (
        WorldModelRolloutBackend,
        build_live_footstep_env,
        load_v3_models_from_checkpoint,
        load_validated_landability_head,
    )
    from supermimic.planner.footstep_sampler_np import physical_to_pretanh_np
    from supermimic.training.ego_physical_rollout import collect_physics_gpu

    dev = "cuda"
    assets = load_v3_models_from_checkpoint(policy_ckpt, device=dev)
    landability, _, _ = load_validated_landability_head(
        str(land_ckpt),
        no_landability=False,
        expected_policy_ckpt_sha=assets["policy_ckpt_sha"],
        require_sha_match=True,
        device=dev,
    )
    world = WorldModelRolloutBackend(
        assets["wm"],
        assets["policy"],
        assets["heads"],
        assets["target_critic"],
        imag_step=assets["imag_step"],
    )
    world_snap = world.snapshot_checksums()
    policy_snap = snapshot_module_checksums(assets["policy"])
    land_snap = snapshot_module_checksums(landability)

    # Seed teacher with stable forward-cruising bias so the G1 actually takes steps cleanly
    teacher = EgoFootstepSamplerNet(obs_dim=40).to(dev)
    with torch.no_grad():
        for p in teacher.parameters():
            p.zero_()
        bias = teacher.head_out.bias
        bias[:3] = torch.tensor([0.4, 0.3, 0.3], device=dev)
        cont_b = bias[3:147].view(3, EGO_HORIZON, 4, 2)
        for m_idx, yaw in enumerate((0.0, 0.10, -0.10)):
            mu_val = torch.as_tensor(
                physical_to_pretanh_np(np.array((0.20, 0.24, yaw, 0.42), dtype=np.float32), sign_y=1.0),
                device=dev,
            )
            cont_b[m_idx, :, :, 0] = mu_val
            cont_b[m_idx, :, :, 1] = -2.2
        bias[147:165] = -6.0
        bias[-1] = 0.2
    ref_actor = copy.deepcopy(teacher).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)
    ref_snap = snapshot_module_checksums(ref_actor)

    critic = EgoAsymmetricCritic(hidden_dim=EGO_HIDDEN_DIM, priv_dim=EGO_PRIV_STATE_DIM).to(dev)
    env = build_live_footstep_env(
        assets["config"], num_envs=8, device=dev, seed=19, ego_clutter=True
    )
    try:
        batch, report = collect_physics_gpu(
            env,
            assets["policy"],
            world,
            landability,
            teacher,
            critic,
            seed=19,
            steps=4,
            sensor_dr=True,
            w_wm=0.0,
            w_landability=0.10,
            w_clearance=1.5,
            sync_debug=True,
            layout_workers=1,
        )
    finally:
        env.close()

    assert isinstance(batch, EgoRolloutBatch)
    assert batch.executed_stops.shape == batch.stops.shape
    assert not batch.executed_stops[batch.local_ref_path[..., -1, 4] < 0.5].any()
    assert math.isfinite(report["reward_components"]["terminal_plan"])
    assert report["reward_components"]["terminal_plan"] <= 1 + 0.20 * EGO_HORIZON + 1e-6
    assert "goal_approach" not in report["reward_components"]
    assert report["total_touchdowns"] > 0
    assert report["total_decisions"] > 0
    assert report["fall_rate"] < 0.5
    assert batch.priv_state.shape[-1] == EGO_PRIV_STATE_DIM
    assert torch.isfinite(batch.priv_state).all()
    assert torch.isfinite(batch.rewards).all()

    # Run a real batched PPO update on the physically collected batch
    opt = torch.optim.AdamW([*teacher.parameters(), *critic.parameters()], lr=3e-5)
    ppo_metrics = ppo_update_batched(
        teacher,
        critic,
        opt,
        batch,
        ref_actor=ref_actor,
        cfg=EgoPPOConfig(epochs=2, num_minibatches=2, w_kl_bc=0.15),
    )
    assert math.isfinite(ppo_metrics["loss"])
    assert ppo_metrics["valid_decisions"] > 0

    # Frozen assets MUST remain bit-for-bit unchanged
    world.verify_unchanged(world_snap)
    verify_module_unchanged(assets["policy"], policy_snap, name="policy")
    verify_module_unchanged(landability, land_snap, name="LandabilityHead_0")
    verify_module_unchanged(ref_actor, ref_snap, name="ref_actor")


# ---------------------------------------------------------------------------
# 8. Checkpoint --resume Round-Trip (Unit + Real CLI on GPU)
# ---------------------------------------------------------------------------


def test_rl_checkpoint_save_load_roundtrip(tmp_path: Path) -> None:
    """``save_rl_checkpoint`` -> ``load_rl_checkpoint`` restores step, optimizer, critic, w_kl_bc & ref_actor."""
    scripts_train = str(REPO_ROOT / "scripts" / "train")
    if scripts_train not in sys.path:
        sys.path.insert(0, scripts_train)
    from train_ego_footstep_teacher import (
        _make_rl_lr_scheduler,
        load_rl_checkpoint,
        save_rl_checkpoint,
    )

    dev = _device()
    torch.manual_seed(303)
    model = EgoFootstepSamplerNet(obs_dim=40).to(dev)
    ref_actor = copy.deepcopy(model).eval()
    for p in ref_actor.parameters():
        p.requires_grad_(False)
    critic = EgoAsymmetricCritic(hidden_dim=EGO_HIDDEN_DIM, priv_dim=EGO_PRIV_STATE_DIM).to(dev)

    opt = torch.optim.AdamW(
        [
            {"params": list(model.parameters()), "lr": 3e-5},
            {"params": list(critic.parameters()), "lr": 1e-4},
        ]
    )
    sched = _make_rl_lr_scheduler(opt, schedule="cosine", total_updates=10, min_lr_ratio=0.1)

    batch = _make_synthetic_rollout_batch(model, critic, t_len=4, bsz=4, device=dev, seed=7)
    metrics = ppo_update_batched(
        model,
        critic,
        opt,
        batch,
        ref_actor=ref_actor,
        cfg=EgoPPOConfig(epochs=1, num_minibatches=2, w_kl_bc=0.22, kl_bc_target=0.05),
    )
    sched.step()
    sched.step()

    ckpt_path = tmp_path / "stage2_step0002.pt"
    saved_w_kl = float(metrics["w_kl_bc"])
    save_rl_checkpoint(
        ckpt_path,
        model=model,
        critic=critic,
        ref_actor=ref_actor,
        optimizer=opt,
        scheduler=sched,
        update=2,
        w_kl_bc=saved_w_kl,
        best_score=1.75,
        best_update=2,
        ema_return=1.65,
    )

    loaded = load_rl_checkpoint(
        ckpt_path,
        device=str(dev),
        lr_actor=3e-5,
        lr_critic=1e-4,
        lr_schedule="cosine",
        total_updates=10,
        min_lr_ratio=0.1,
    )
    assert loaded["start_update"] == 2
    assert loaded["w_kl_bc"] == pytest.approx(saved_w_kl, abs=1e-12)
    assert loaded["best_score"] == pytest.approx(1.75, abs=1e-12)
    assert loaded["best_update"] == 2
    assert loaded["ema_return"] == pytest.approx(1.65, abs=1e-12)
    assert loaded["scheduler"].last_epoch == sched.last_epoch
    assert loaded["optimizer"].param_groups[0]["lr"] == pytest.approx(
        opt.param_groups[0]["lr"], rel=1e-6
    )
    assert loaded["optimizer"].param_groups[1]["lr"] == pytest.approx(
        opt.param_groups[1]["lr"], rel=1e-6
    )

    # Verify exact parameter restoration for model, critic, and frozen ref_actor
    for name, ref_mod, got_mod in (
        ("model", model, loaded["model"]),
        ("critic", critic, loaded["critic"]),
        ("ref_actor", ref_actor, loaded["ref_actor"]),
    ):
        for k, v in ref_mod.state_dict().items():
            torch.testing.assert_close(got_mod.state_dict()[k], v, atol=0.0, rtol=0.0, msg=f"{name}.{k}")
    assert all(not p.requires_grad for p in loaded["ref_actor"].parameters())

    # Verify AdamW optimizer state (step, exp_avg, exp_avg_sq) restored and steppable
    orig_opt_state = opt.state_dict()["state"]
    load_opt_state = loaded["optimizer"].state_dict()["state"]
    assert set(orig_opt_state.keys()) == set(load_opt_state.keys())
    assert len(orig_opt_state) > 0
    for pid in orig_opt_state:
        for sk in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                load_opt_state[pid][sk].cpu(), orig_opt_state[pid][sk].cpu(), atol=0.0, rtol=0.0
            )
    resumed_metrics = ppo_update_batched(
        loaded["model"],
        loaded["critic"],
        loaded["optimizer"],
        batch,
        ref_actor=loaded["ref_actor"],
        cfg=EgoPPOConfig(epochs=1, num_minibatches=2, w_kl_bc=loaded["w_kl_bc"]),
    )
    assert math.isfinite(resumed_metrics["loss"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CLI GPU resume test")
def test_rl_cli_resume_roundtrip_gpu(tmp_path: Path) -> None:
    """End-to-end CLI ``train_ego_footstep_teacher.py rl`` -> ``--resume`` restores state cleanly."""
    policy_ckpt = REPO_ROOT / "logs" / "footstep_walk_gen2_stable_2gpu" / "ckpt_0060000.pt"
    land_ckpt = REPO_ROOT / "logs" / "landability_gen2_stable_nopw" / "landability_ckpt.pt"
    deploy_cfg = REPO_ROOT / "deploy_artifacts" / "footstep_walk_gen2_stable_60k" / "deploy_config.json"
    if not policy_ckpt.is_file() or not land_ckpt.is_file() or not deploy_cfg.is_file():
        pytest.skip("Frozen gen2_stable policy, deploy config, or landability checkpoint missing")

    scripts_train = str(REPO_ROOT / "scripts" / "train")
    if scripts_train not in sys.path:
        sys.path.insert(0, scripts_train)
    from train_ego_footstep_teacher import save_teacher

    from supermimic.planner.footstep_sampler_np import physical_to_pretanh_np

    # Create a clean Stage 1 BC fixture checkpoint
    bc_model = EgoFootstepSamplerNet(obs_dim=40)
    with torch.no_grad():
        for p in bc_model.parameters():
            p.zero_()
        bias = bc_model.head_out.bias
        bias[:3] = torch.tensor([0.4, 0.3, 0.3])
        cont_b = bias[3:147].view(3, EGO_HORIZON, 4, 2)
        for m_idx, yaw in enumerate((0.0, 0.10, -0.10)):
            cont_b[m_idx, :, :, 0] = torch.as_tensor(
                physical_to_pretanh_np(np.array((0.20, 0.24, yaw, 0.42), dtype=np.float32), sign_y=1.0)
            )
            cont_b[m_idx, :, :, 1] = -2.2
        bias[147:165] = -6.0
        bias[-1] = 0.2
    bc_path = tmp_path / "stage1.pt"
    save_teacher(bc_model, bc_path, stage="bc")

    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    cli_py = str(REPO_ROOT / "scripts" / "train" / "train_ego_footstep_teacher.py")

    # Run 1: update 1 with --save-every 1 --sync-debug
    cmd1 = [
        sys.executable,
        cli_py,
        "rl",
        "--out",
        str(tmp_path),
        "--device",
        "cuda",
        "--seed",
        "19",
        "--checkpoint",
        str(bc_path),
        "--steps",
        "4",
        "--batch",
        "8",
        "--updates",
        "1",
        "--epochs",
        "2",
        "--num-minibatches",
        "2",
        "--save-every",
        "1",
        "--sync-debug",
        "--export",
    ]
    p1 = subprocess.run(cmd1, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert p1.returncode == 0, f"CLI RL run 1 failed:\nSTDOUT:\n{p1.stdout}\nSTDERR:\n{p1.stderr}"

    ckpt_step1 = tmp_path / "stage2_step0001.pt"
    assert ckpt_step1.is_file()
    rl_json_1 = json.loads((tmp_path / "rl.json").read_text())
    assert rl_json_1["updates_completed"] == 1
    assert rl_json_1["frozen_verified"] is True

    # Run 2: resume from stage2_step0001.pt -> update 2
    cmd2 = [
        sys.executable,
        cli_py,
        "rl",
        "--out",
        str(tmp_path),
        "--device",
        "cuda",
        "--seed",
        "19",
        "--resume",
        str(ckpt_step1),
        "--steps",
        "4",
        "--batch",
        "8",
        "--updates",
        "2",
        "--epochs",
        "2",
        "--num-minibatches",
        "2",
        "--save-every",
        "1",
        "--sync-debug",
        "--export",
    ]
    p2 = subprocess.run(cmd2, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert p2.returncode == 0, f"CLI RL resume failed:\nSTDOUT:\n{p2.stdout}\nSTDERR:\n{p2.stderr}"

    rl_json_2 = json.loads((tmp_path / "rl.json").read_text())
    assert rl_json_2["start_update"] == 1
    assert rl_json_2["updates_ran"] == 1
    assert rl_json_2["updates_completed"] == 2
    assert rl_json_2["frozen_verified"] is True
    assert (
        rl_json_2["frozen_asset_tensor_sha256"]["ref_actor"]
        == rl_json_1["frozen_asset_tensor_sha256"]["ref_actor"]
    )
    assert (tmp_path / "teacher.npz").is_file()
    assert (tmp_path / "teacher_best.npz").is_file()
    assert rl_json_2["export"]["ir_version"] <= 9
    assert rl_json_2["export"]["numpy_max_abs_error"] < 1e-5
    assert rl_json_2["export"]["onnx_max_abs_error"] < 1e-5
    lines = [ln for ln in (tmp_path / "rl_metrics.jsonl").read_text().splitlines() if ln.strip()]
    assert len(lines) == 2
    assert json.loads(lines[0])["update"] == 1
    assert json.loads(lines[1])["update"] == 2


# ---------------------------------------------------------------------------
# 9. Geodesic guidance, unified collection, density curriculum and DDP
# ---------------------------------------------------------------------------


def test_geodesic_invalid_queries_and_boundary_neighbors():
    dev = _device()
    xy = torch.tensor(
        [
            [0.5, 1.5],
            [math.nan, 1],
            [1, math.nan],
            [-math.inf, math.inf],
            [1e9, -1e9],
            [0, 0],
            [1, 2],
            [1, 1],
        ],
        device=dev,
    )
    field = (
        torch.arange(6, device=dev, dtype=torch.float32).reshape(1, 2, 3).expand(len(xy), -1, -1)
    )
    res = torch.ones(len(xy), device=dev)
    res[-1] = 0
    value, grad = query_geodesic_torch(field, torch.zeros_like(xy), res, xy)
    torch.testing.assert_close(value, xy.new_tensor([3, 0, 0, 0, 3, 0, 5, 0]))
    assert torch.isfinite(grad).all()
    assert not grad[1:5].any() and not grad[-1].any()
    torch.testing.assert_close(grad[0], xy.new_tensor([-1.5, -0.75]))


def test_rollout_isolates_nonfinite_and_finished_worlds(monkeypatch):
    """Inject independent failures before/after a terminal transition in a real Warp batch."""
    from supermimic.imagination.footstep_wm_backend import build_live_footstep_env
    from supermimic.training import ego_physical_rollout as rollout

    dev = _device()
    n = 7
    teacher = EgoFootstepSamplerNet().to(dev)
    with torch.no_grad():
        for param in teacher.parameters():
            param.zero_()
        teacher.head_out.bias[147:165] = -100.0
    critic = EgoAsymmetricCritic().to(dev)
    env = build_live_footstep_env({}, num_envs=n, device=str(dev), seed=19, ego_clutter=True)
    step = rollout._step_physics_nosync
    penalty = rollout._plan_dual_envelope_penalty_torch
    inputs, commands, positions = [], [], []

    def policy(obs, goal):
        inputs.append(obs.clone())
        actions = goal.new_zeros((n, 29))
        if len(inputs) == 8:
            actions[4, 0].fill_(math.nan)
        return actions

    def inject_step(env, actions, inactive, env_ids):
        tick = len(commands)
        commands.append(actions.clone())
        data = env.sim.data
        positions.append(data.qpos[:].clone())
        obs = step(env, actions, inactive, env_ids)
        if tick == 6:
            data.qpos[:][1, 2].fill_(-100.0)  # ordinary fall
        if tick == 7:
            data.qpos[:][1, 1].fill_(math.nan)  # already done
            data.qvel[:][2, 0].fill_(math.inf)
            obs[3].fill_(math.nan)
            data.qpos[:][5, 1].fill_(math.nan)
        return obs

    def inject_penalty(*args):
        result = penalty(*args)
        result[6].fill_(math.nan)  # reject the first decision, no valid slot to terminate
        return result

    monkeypatch.setattr(rollout, "_step_physics_nosync", inject_step)
    monkeypatch.setattr(rollout, "_plan_dual_envelope_penalty_torch", inject_penalty)
    try:
        batch, report = rollout.collect_physics_gpu(
            env,
            policy,
            None,
            None,
            teacher,
            critic,
            seed=110096,
            steps=32,
            max_time_s=10 * env.step_dt,
            layout_workers=1,
            sync_debug=True,
        )
        for buf in (env.sim.data.qvel, env.sim.data.qacc_warmstart, env.sim.data.ctrl):
            assert not buf[:][1:].any()
        torch.testing.assert_close(env.sim.data.qpos[:][1:], positions[0][1:])
    finally:
        env.close()

    assert torch.isfinite(torch.stack(inputs)).all()
    assert torch.isfinite(torch.stack(commands)).all()
    torch.testing.assert_close(positions[8][1:], positions[0][1:])
    assert not torch.equal(positions[8][0], positions[0][0])
    assert report["nonfinite_envs"] == 5
    assert report["reward_components"]["fall"] == pytest.approx(-2 * 6 / n)
    assert all(math.isfinite(x) for x in report["reward_components"].values())
    assert all(torch.isfinite(t).all() for t in vars(batch).values())
    assert batch.valid_mask[0, :6].all() and not batch.valid_mask[:, 6].any()
    assert batch.done_mask[:, 1:6].sum(0).tolist() == [1] * 5
    assert not batch.done_mask[:, [0, 6]].any()
    assert not batch.bootstrap_value[1:].any()


def test_geodesic_gradient_and_swing_clearance():
    from supermimic.planner.types import MODE_LEFT_SWING

    dev = _device()
    x, y = torch.meshgrid(torch.arange(6, device=dev), torch.arange(8, device=dev), indexing="ij")
    field = ((2 * x + 3 * y) * 0.2)[None]
    origin = torch.tensor([[1.0, -1.0]], device=dev)
    res = torch.tensor([0.2], device=dev)
    xy = torch.tensor([[1.45, -0.35]], device=dev)
    columns = torch.tensor([[[0.3, 0.0, 0.05, 0.18, 0.0, 0.0]]], device=dev)
    left = torch.zeros(1, 3, device=dev)
    right = torch.tensor([[0.0, -0.25, 0.0]], device=dev)
    target = torch.tensor([[0.4, 0.0, 0.0]], device=dev)
    mode = torch.tensor([MODE_LEFT_SWING], device=dev)
    if dev.type == "cuda":
        torch.cuda.set_sync_debug_mode("error")
    try:
        val, grad = query_geodesic_torch(field, origin, res, xy)
        body, foot, arc = _physical_clearances(columns, left, left, right, mode, target)
    finally:
        if dev.type == "cuda":
            torch.cuda.set_sync_debug_mode("default")
    torch.testing.assert_close(val, torch.tensor([2.85], device=dev))
    torch.testing.assert_close(grad, torch.tensor([[-2.0, -3.0]], device=dev))
    assert body.item() > 1 and foot.item() > 0 and arc.item() < -0.12


def test_collect_demonstrations_intent_determinism() -> None:
    """``collect_demonstrations(..., workers=4)`` matches ``workers=1`` across unified paths."""
    ref = collect_demonstrations(
        seed=23,
        sequences=12,
        obs_dim=40,
        device="cpu",
        min_steps=8,
        max_steps=10,
        workers=1,
    )
    par = collect_demonstrations(
        seed=23,
        sequences=12,
        obs_dim=40,
        device="cpu",
        min_steps=8,
        max_steps=10,
        workers=4,
    )
    assert set(ref.keys()) == set(par.keys())
    assert "ego_intent" not in ref
    assert ref["mask"].shape[1] == 12
    assert ref["local_ref_path"].shape[2:] == (EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM)
    assert ref["local_ref_path"].dtype == np.float32
    for key in sorted(ref.keys()):
        assert ref[key].dtype == par[key].dtype, f"dtype mismatch on {key}"
        assert ref[key].shape == par[key].shape, f"shape mismatch on {key}"
        assert np.array_equal(ref[key], par[key]), f"non-identical values on {key}"

    valid = ref["mask"]
    assert valid.any()
    term_flags = ref["local_ref_path"][..., 4][valid]
    assert np.all(np.isfinite(ref["local_ref_path"][valid]))
    assert bool(np.any(term_flags > 0.5))
    assert bool(np.any(term_flags < 0.5))


def test_curriculum_interpolation_and_layout_prefetcher() -> None:
    """Verify density-only curriculum, distance maps, and ``LayoutPrefetcher``."""
    p_lo, d_lo = interpolate_curriculum_ranges(
        -0.5,
        density_range_start=(0.08, 0.30),
        density_range_end=(0.15, 0.42),
    )
    assert p_lo == 0.0
    assert d_lo == pytest.approx((0.08, 0.30))

    p_mid, d_mid = interpolate_curriculum_ranges(
        0.5,
        density_range_start=(0.08, 0.30),
        density_range_end=(0.15, 0.42),
    )
    assert p_mid == 0.5
    assert d_mid == pytest.approx((0.115, 0.36))

    p_hi, d_hi = interpolate_curriculum_ranges(
        1.7,
        density_range_start=(0.08, 0.30),
        density_range_end=(0.15, 0.42),
    )
    assert p_hi == 1.0
    assert d_hi == pytest.approx((0.15, 0.42))

    # Dict-keyed prefetcher must overlap two submitted batches without clobbering
    with LayoutPrefetcher(layout_workers=2) as prefetcher:
        prefetcher.submit(101, 20, density_range=(0.08, 0.30))
        prefetcher.submit(202, 20, density_range=(0.15, 0.42))
        cols_a, scen_a = prefetcher.get(101, 20, density_range=(0.08, 0.30))
        cols_b, scen_b = prefetcher.get(202, 20, density_range=(0.15, 0.42))
        assert prefetcher.hits == 2
        assert prefetcher.misses == 0
        assert cols_a.shape == (20, N_CYLINDERS, 6)
        assert cols_b.shape == (20, N_CYLINDERS, 6)
        assert not np.array_equal(cols_a, cols_b)
        for scen in (scen_a, scen_b):
            assert scen["path_xy"].shape == (20, INTENT_NODES, 2)
            assert scen["path_psi"].shape == (20, INTENT_NODES)
            assert scen["path_s"].shape == (20, INTENT_NODES)
            assert scen["path_len"].shape == (20,)
            assert np.all((1 <= scen["path_len"]) & (scen["path_len"] <= INTENT_NODES))
            assert scen["geo_dist_map"].shape == (20,96,46)
            assert np.isfinite(scen["geo_dist_map"]).all()
            assert np.all(scen["geo_res"] == np.float32(0.2))
            assert "guide_path_xy" not in scen
        expected = sample_unified_se2_scenario(101000, 0.18)
        np.testing.assert_allclose(expected["intent_path"].xy,scen_a["path_xy"][0], atol=1e-6)

        # Unsubmitted key counts as a miss and still returns exact deterministic layout
        cols_miss, scen_miss = prefetcher.get(
            101, 20, density_range=(0.08, 0.30)
        )
        assert prefetcher.misses == 1
        assert np.array_equal(cols_miss, cols_a)
        for sk in scen_a:
            assert np.array_equal(scen_miss[sk], scen_a[sk])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU curriculum rollout")
def test_collect_physics_gpu_curriculum_and_prefetch_zero_sync() -> None:
    """``collect_physics_gpu`` honors density curriculum + ``LayoutPrefetcher`` with zero syncs."""
    policy_ckpt, land_ckpt = _resolve_policy_and_landability_ckpts()
    if not policy_ckpt.is_file() or not land_ckpt.is_file():
        pytest.skip("Frozen policy or landability checkpoint missing")

    from supermimic.imagination.footstep_wm_backend import (
        WorldModelRolloutBackend,
        build_live_footstep_env,
        load_v3_models_from_checkpoint,
        load_validated_landability_head,
    )
    from supermimic.planner.footstep_sampler_np import physical_to_pretanh_np
    from supermimic.training.ego_physical_rollout import collect_physics_gpu

    dev = "cuda"
    assets = load_v3_models_from_checkpoint(policy_ckpt, device=dev)
    landability, _, _ = load_validated_landability_head(
        str(land_ckpt),
        no_landability=False,
        expected_policy_ckpt_sha=assets["policy_ckpt_sha"],
        require_sha_match=True,
        device=dev,
    )
    world = WorldModelRolloutBackend(
        assets["wm"],
        assets["policy"],
        assets["heads"],
        assets["target_critic"],
        imag_step=assets["imag_step"],
    )

    teacher = EgoFootstepSamplerNet(obs_dim=40).to(dev)
    with torch.no_grad():
        for p in teacher.parameters():
            p.zero_()
        bias = teacher.head_out.bias
        bias[:3] = torch.tensor([0.4, 0.3, 0.3], device=dev)
        cont_b = bias[3:147].view(3, EGO_HORIZON, 4, 2)
        for m_idx, yaw in enumerate((0.0, 0.10, -0.10)):
            cont_b[m_idx, :, :, 0] = torch.as_tensor(
                physical_to_pretanh_np(
                    np.array((0.20, 0.24, yaw, 0.42), dtype=np.float32), sign_y=1.0
                ),
                device=dev,
            )
            cont_b[m_idx, :, :, 1] = -2.2
        bias[147:165] = -6.0
        bias[-1] = 0.2
    critic = EgoAsymmetricCritic(hidden_dim=EGO_HIDDEN_DIM, priv_dim=EGO_PRIV_STATE_DIM).to(dev)

    density_start = (0.08, 0.30)
    density_end = (0.15, 0.42)

    env = build_live_footstep_env(
        assets["config"], num_envs=12, device=dev, seed=41, ego_clutter=True
    )
    try:
        with LayoutPrefetcher(layout_workers=2) as prefetcher:
            prefetcher.submit(41, 12, density_range=density_start)
            prefetcher.submit(42, 12, density_range=density_end)

            batch_0, rep_0 = collect_physics_gpu(
                env,
                assets["policy"],
                world,
                landability,
                teacher,
                critic,
                seed=41,
                steps=4,
                sensor_dr=True,
                w_wm=0.0,
                w_landability=0.10,
                w_clearance=1.5,
                sync_debug=True,
                curriculum_progress=0.0,
                density_range_start=density_start,
                density_range_end=density_end,
                layout_prefetch=prefetcher,
            )
            batch_1, rep_1 = collect_physics_gpu(
                env,
                assets["policy"],
                world,
                landability,
                teacher,
                critic,
                seed=42,
                steps=4,
                sensor_dr=True,
                w_wm=0.0,
                w_landability=0.10,
                w_clearance=1.5,
                sync_debug=True,
                curriculum_progress=1.0,
                density_range_start=density_start,
                density_range_end=density_end,
                layout_prefetch=prefetcher,
            )
            assert prefetcher.hits == 2
            assert prefetcher.misses == 0
    finally:
        env.close()

    assert rep_0["curriculum_progress"] == pytest.approx(0.0)
    assert rep_1["curriculum_progress"] == pytest.approx(1.0)
    assert "speed_target_mean" not in rep_0
    assert density_start[0] <= rep_0["density_target_mean"] <= density_start[1]
    assert density_end[0] <= rep_1["density_target_mean"] <= density_end[1]
    assert "clearance_phys" in rep_0["reward_components"]
    assert batch_0.local_ref_path.shape[-2:] == (EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM)
    assert torch.isfinite(batch_0.local_ref_path).all()
    assert "progress" in rep_0["reward_components"]
    assert "track" in rep_0["reward_components"]
    for legacy_key in ("vel_track", "corridor_lat", "heading_align"):
        assert legacy_key not in rep_0["reward_components"]
    assert math.isfinite(rep_0["reward_components"]["track"])
    assert rep_0["reward_components"]["track"] <= 0.0
    assert rep_0["total_touchdowns"] > 0 and rep_1["total_touchdowns"] > 0
    assert torch.isfinite(batch_0.rewards).all() and torch.isfinite(batch_1.rewards).all()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for physics_dr GPU rollout test"
)
def test_build_live_footstep_env_physics_dr_toggle_and_zero_sync() -> None:
    """``build_live_footstep_env`` preserves default behavior and enables ``_sm_tribology`` cleanly under DR."""
    policy_ckpt = REPO_ROOT / "logs" / "footstep_walk_gen2_stable_2gpu" / "ckpt_0060000.pt"
    land_ckpt = REPO_ROOT / "logs" / "landability_gen2_stable_nopw" / "landability_ckpt.pt"
    deploy_cfg = REPO_ROOT / "deploy_artifacts" / "footstep_walk_gen2_stable_60k" / "deploy_config.json"
    if not policy_ckpt.is_file() or not land_ckpt.is_file() or not deploy_cfg.is_file():
        pytest.skip("Frozen gen2_stable policy, deploy config, or landability checkpoint missing")

    from supermimic.imagination.footstep_wm_backend import (
        WorldModelRolloutBackend,
        build_live_footstep_env,
        load_v3_models_from_checkpoint,
        load_validated_landability_head,
    )
    from supermimic.planner.footstep_sampler_np import physical_to_pretanh_np
    from supermimic.training.ego_physical_rollout import collect_physics_gpu

    dev = "cuda"
    assets = load_v3_models_from_checkpoint(policy_ckpt, device=dev)
    landability, _, _ = load_validated_landability_head(
        str(land_ckpt),
        no_landability=False,
        expected_policy_ckpt_sha=assets["policy_ckpt_sha"],
        require_sha_match=True,
        device=dev,
    )
    world = WorldModelRolloutBackend(
        assets["wm"],
        assets["policy"],
        assets["heads"],
        assets["target_critic"],
        imag_step=assets["imag_step"],
    )

    # 1. Default args remain backward-compatible (domain_randomization=False -> no tribology)
    env_default = build_live_footstep_env(
        assets["config"], num_envs=4, device=dev, seed=7, ego_clutter=True
    )
    try:
        assert getattr(env_default, "_sm_tribology", None) is None
    finally:
        env_default.close()

    # 2. Physics DR enabled attaches SpatialFootTribology, omits velocity pushes, runs zero-sync
    teacher = EgoFootstepSamplerNet(obs_dim=40).to(dev)
    with torch.no_grad():
        for p in teacher.parameters():
            p.zero_()
        bias = teacher.head_out.bias
        bias[:3] = torch.tensor([0.4, 0.3, 0.3], device=dev)
        cont_b = bias[3:147].view(3, EGO_HORIZON, 4, 2)
        for m_idx, yaw in enumerate((0.0, 0.10, -0.10)):
            cont_b[m_idx, :, :, 0] = torch.as_tensor(
                physical_to_pretanh_np(
                    np.array((0.20, 0.24, yaw, 0.42), dtype=np.float32), sign_y=1.0
                ),
                device=dev,
            )
            cont_b[m_idx, :, :, 1] = -2.2
        bias[147:165] = -6.0
        bias[-1] = 0.2
    critic = EgoAsymmetricCritic(hidden_dim=EGO_HIDDEN_DIM, priv_dim=EGO_PRIV_STATE_DIM).to(dev)

    env_dr = build_live_footstep_env(
        assets["config"],
        num_envs=8,
        device=dev,
        seed=7,
        ego_clutter=True,
        domain_randomization=True,
        obs_noise=True,
    )
    try:
        assert getattr(env_dr, "_sm_tribology", None) is not None
        assert "random_velocity_impulse" not in env_dr.cfg.events
        assert "random_velocity_impulse" not in env_dr.event_manager.active_terms
        batch, report = collect_physics_gpu(
            env_dr,
            assets["policy"],
            world,
            landability,
            teacher,
            critic,
            seed=7,
            steps=4,
            sensor_dr=True,
            w_wm=0.0,
            w_landability=0.10,
            w_clearance=1.5,
            sync_debug=True,
            checkpoint_config=deploy_cfg,
            layout_workers=1,
        )
    finally:
        env_dr.close()

    assert report["total_touchdowns"] > 0
    assert torch.isfinite(batch.rewards).all()
    assert "progress" in report["reward_components"]
    assert "track" in report["reward_components"]
    for legacy_key in ("vel_track", "corridor_lat", "heading_align"):
        assert legacy_key not in report["reward_components"]
    assert math.isfinite(report["reward_components"]["track"])
    assert report["reward_components"]["track"] <= 0.0


@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="Dual CUDA GPUs required for 2-GPU DDP integration test"
)
def test_rl_cli_ddp_2gpu_and_resume(tmp_path: Path) -> None:
    """2-GPU ``torchrun`` DDP ``rl`` (updates 1..2) + ``--resume`` (update 3) with export parity."""
    onnx = pytest.importorskip("onnx")
    from onnx.reference import ReferenceEvaluator

    policy_ckpt = REPO_ROOT / "logs" / "footstep_walk_gen2_stable_2gpu" / "ckpt_0060000.pt"
    land_ckpt = REPO_ROOT / "logs" / "landability_gen2_stable_nopw" / "landability_ckpt.pt"
    deploy_cfg = REPO_ROOT / "deploy_artifacts" / "footstep_walk_gen2_stable_60k" / "deploy_config.json"
    if not policy_ckpt.is_file() or not land_ckpt.is_file() or not deploy_cfg.is_file():
        pytest.skip("Frozen gen2_stable policy, deploy config, or landability checkpoint missing")

    scripts_train = str(REPO_ROOT / "scripts" / "train")
    if scripts_train not in sys.path:
        sys.path.insert(0, scripts_train)
    from train_ego_footstep_teacher import load_teacher, save_teacher

    from supermimic.planner.footstep_sampler_np import physical_to_pretanh_np

    bc_model = EgoFootstepSamplerNet(obs_dim=40)
    with torch.no_grad():
        for p in bc_model.parameters():
            p.zero_()
        bias = bc_model.head_out.bias
        bias[:3] = torch.tensor([0.4, 0.3, 0.3])
        cont_b = bias[3:147].view(3, EGO_HORIZON, 4, 2)
        for m_idx, yaw in enumerate((0.0, 0.10, -0.10)):
            cont_b[m_idx, :, :, 0] = torch.as_tensor(
                physical_to_pretanh_np(
                    np.array((0.20, 0.24, yaw, 0.42), dtype=np.float32), sign_y=1.0
                )
            )
            cont_b[m_idx, :, :, 1] = -2.2
        bias[147:165] = -6.0
        bias[-1] = 0.2
    bc_path = tmp_path / "stage1.pt"
    save_teacher(bc_model, bc_path, stage="bc")

    torchrun_bin = Path(sys.executable).with_name("torchrun")
    assert torchrun_bin.is_file(), f"torchrun not found next to {sys.executable}"

    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    env["NCCL_P2P_DISABLE"] = "1"
    env["NCCL_SOCKET_IFNAME"] = "lo"
    env.setdefault("TRITON_CACHE_DIR", str(tmp_path / "triton_cache"))
    cli_py = str(REPO_ROOT / "scripts" / "train" / "train_ego_footstep_teacher.py")
    base_torchrun = [
        str(torchrun_bin),
        "--standalone",
        "--local-addr=127.0.0.1",
        "--nproc_per_node=2",
        cli_py,
        "rl",
    ]

    # Run 1: 2-GPU DDP updates 1..2 with --save-every 1 --sync-debug --export
    cmd1 = [
        *base_torchrun,
        "--out",
        str(tmp_path),
        "--device",
        "cuda",
        "--seed",
        "19",
        "--checkpoint",
        str(bc_path),
        "--batch",
        "16",
        "--steps",
        "8",
        "--updates",
        "2",
        "--epochs",
        "2",
        "--num-minibatches",
        "2",
        "--save-every",
        "1",
        "--sync-debug",
        "--export",
    ]
    p1 = subprocess.run(cmd1, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert p1.returncode == 0, f"2-GPU DDP run 1 failed:\nSTDOUT:\n{p1.stdout}\nSTDERR:\n{p1.stderr}"

    ckpt_step2 = tmp_path / "stage2_step0002.pt"
    best_ckpt = tmp_path / "stage2_best.pt"
    assert ckpt_step2.is_file()
    assert best_ckpt.is_file()
    assert (tmp_path / "teacher_best.onnx").is_file()
    assert (tmp_path / "teacher_best.npz").is_file()

    rl_json_1 = json.loads((tmp_path / "rl.json").read_text())
    assert rl_json_1["world_size"] == 2
    assert rl_json_1["global_batch"] == 16
    assert rl_json_1["local_batch"] == 8
    assert rl_json_1["updates_completed"] == 2
    assert rl_json_1["frozen_verified"] is True
    assert rl_json_1["layout_prefetch"]["hits"] >= 2
    assert rl_json_1["layout_prefetch"]["misses"] == 0
    assert rl_json_1["best_export"]["ir_version"] <= 9
    assert rl_json_1["best_export"]["numpy_max_abs_error"] < 1e-5
    assert rl_json_1["best_export"]["onnx_max_abs_error"] < 1e-5

    # Run 2: 2-GPU DDP --resume from stage2_step0002.pt -> update 3
    cmd2 = [
        *base_torchrun,
        "--out",
        str(tmp_path),
        "--device",
        "cuda",
        "--seed",
        "19",
        "--resume",
        str(ckpt_step2),
        "--batch",
        "16",
        "--steps",
        "8",
        "--updates",
        "3",
        "--epochs",
        "2",
        "--num-minibatches",
        "2",
        "--save-every",
        "1",
        "--sync-debug",
        "--export",
    ]
    p2 = subprocess.run(cmd2, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert p2.returncode == 0, f"2-GPU DDP resume failed:\nSTDOUT:\n{p2.stdout}\nSTDERR:\n{p2.stderr}"

    rl_json_2 = json.loads((tmp_path / "rl.json").read_text())
    assert rl_json_2["world_size"] == 2
    assert rl_json_2["global_batch"] == 16
    assert rl_json_2["local_batch"] == 8
    assert rl_json_2["start_update"] == 2
    assert rl_json_2["updates_ran"] == 1
    assert rl_json_2["updates_completed"] == 3
    assert rl_json_2["frozen_verified"] is True
    for key in ("policy", "landability", "ref_actor"):
        assert (
            rl_json_2["frozen_asset_tensor_sha256"][key]
            == rl_json_1["frozen_asset_tensor_sha256"][key]
        )
    assert rl_json_2["export"]["ir_version"] <= 9
    assert rl_json_2["export"]["numpy_max_abs_error"] < 1e-5
    assert rl_json_2["export"]["onnx_max_abs_error"] < 1e-5

    lines = [
        json.loads(ln)
        for ln in (tmp_path / "rl_metrics.jsonl").read_text().splitlines()
        if ln.strip()
    ]
    assert [row["update"] for row in lines] == [1, 2, 3]
    for row in lines:
        assert row["world_size"] == 2
        assert row["global_batch"] == 16
        assert row["local_batch"] == 8
        assert row["total_decisions"] > 0

    # Directly validate stage2_best.pt against exported teacher_best.{onnx,npz} (< 1e-5)
    best_model, best_payload = load_teacher(best_ckpt, "cpu")
    assert best_payload["stage"] == "rl"
    best_model.eval()

    best_npz = NumpyEgoFootstepSampler.load_npz(tmp_path / "teacher_best.npz")
    best_graph = onnx.load(tmp_path / "teacher_best.onnx")
    assert best_graph.ir_version <= 9
    onnx.checker.check_model(best_graph)
    evaluator = ReferenceEvaluator(best_graph)

    rng = np.random.default_rng(77)
    h_ref = h_np = h_onnx = np.zeros((2, EGO_HIDDEN_DIM), dtype=np.float32)
    for _ in range(3):
        inputs = tuple(
            rng.normal(0.0, 0.5, (2, *s)).astype(np.float32) for s in best_model.input_shapes[:-1]
        )
        with torch.inference_mode():
            out_ref, h_ref = (
                v.numpy() for v in best_model(*(torch.from_numpy(v) for v in (*inputs, h_ref)))
            )
        out_np, h_np = best_npz.forward_raw(*inputs, h_np)
        out_onnx, h_onnx = evaluator.run(
            None, dict(zip(EGO_INPUT_NAMES, (*inputs, h_onnx), strict=True))
        )
        assert float(np.max(np.abs(out_np - out_ref))) < 1e-5
        assert float(np.max(np.abs(h_np - h_ref))) < 1e-5
        assert float(np.max(np.abs(out_onnx - out_ref))) < 1e-5
        assert float(np.max(np.abs(h_onnx - h_ref))) < 1e-5


def test_teacher_step_budgets(monkeypatch, tmp_path):
    from inspect import signature

    from supermimic.training.ego_imitation import collect_demonstrations
    from supermimic.training.ego_physical_rollout import collect_physics_gpu

    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts/train"))
    from train_ego_footstep_teacher import build_parser

    parser = build_parser()
    args = ["rl", "--out", str(tmp_path)]
    assert parser.parse_args(args).steps == 32
    assert parser.parse_args(args).kl_bc_target == pytest.approx(0.40)
    assert parser.parse_args(args).w_kl_bc == pytest.approx(0.015)
    assert parser.parse_args(args).terminal_kl_boost == 6.0
    assert parser.parse_args(args).terminal_kl_radius_m == 0.75
    assert signature(collect_physics_gpu).parameters["steps"].default == 32
    for steps in (4, 14, 24, 32):
        assert parser.parse_args([*args, "--steps", str(steps)]).steps == steps
    for steps in (3, 33):
        with pytest.raises(SystemExit):
            parser.parse_args([*args, "--steps", str(steps)])
    collect = ["collect", "--out", str(tmp_path)]
    demos = parser.parse_args(collect)
    assert (demos.min_steps, demos.max_steps) == (12, 32)
    assert signature(collect_demonstrations).parameters["max_steps"].default == 32
    for option in ("--min-steps", "--max-steps"):
        parser.parse_args([*collect, option, "32"])
        with pytest.raises(SystemExit):
            parser.parse_args([*collect, option, "33"])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unified_teacher_end_to_end(tmp_path, device):
    """Exercise the real data handoff between all four CLI stages."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("onnx")
    assets = (
        "logs/footstep_walk_gen2_stable_2gpu/ckpt_0060000.pt",
        "logs/landability_gen2_stable_nopw/landability_ckpt.pt",
        "deploy_artifacts/footstep_walk_gen2_stable_60k/deploy_config.json",
    )
    if not all((REPO_ROOT / name).exists() for name in assets):
        pytest.skip("Frozen gen2_stable checkpoint or deploy config missing")
    cli = REPO_ROOT / "scripts/train/train_ego_footstep_teacher.py"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def stage(name, *args):
        cmd = [sys.executable, cli, name, "--out", tmp_path, "--device", device, *args]
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)
        report = "collection" if name == "collect" else name
        return json.loads((tmp_path / f"{report}.json").read_text())

    # The first two scenes have long paths. Short terminal scenes remain valid.
    result = stage(
        "collect", "--seed", "42", "--sequences", "4", "--workers", "4", "--min-steps", "32"
    )
    assert result["max_demo_steps"] == 32 and result["max_demo_decisions"] > 32
    bc = stage(
        "bc",
        "--dataset",
        tmp_path / "demonstrations.npz",
        "--updates",
        "1",
        "--batch",
        "2",
        "--eval-every",
        "1",
    )
    assert bc["max_demo_steps"] == 32
    assert bc["max_demo_decisions"] == result["max_demo_decisions"]
    assert math.isfinite(bc["validation_loss"]) and math.isfinite(bc["bc_losses"][0])
    report = stage(
        "rl",
        "--checkpoint",
        tmp_path / "stage1.pt",
        "--updates",
        "1",
        "--epochs",
        "1",
        "--batch",
        "2",
        "--num-minibatches",
        "1",
        "--sync-debug",
        "--no-export",
        *(("--steps", "4") if device == "cpu" else ()),
    )
    target = 4 if device == "cpu" else 32
    assert report["args"]["steps"] == report["final_metrics"]["steps_target"] == target
    assert report["final_metrics"]["max_touchdowns"] <= target
    assert report["final_metrics"]["decision_capacity"] >= 2 * target + 1
    assert report["args"]["w_kl_bc"] == pytest.approx(0.015)
    assert report["updates_completed"] == 1 and report["frozen_verified"]
    exported = stage("export", "--checkpoint", tmp_path / "stage2_best.pt")
    assert max(exported["numpy_max_abs_error"], exported["onnx_max_abs_error"]) < 1e-5
    assert (tmp_path / "teacher.onnx").is_file()
    NumpyEgoFootstepSampler.load_npz(tmp_path / "teacher.npz")


def test_critic_geodesic_in_locked_frame_and_angular_potential():
    from supermimic.training.ego_physical_rollout import (
        _build_priv_state_torch,
        _geo_features,
        _potential,
    )

    dev = _device()
    field = torch.arange(8, device=dev).float()[None, :, None].expand(2, 8, 8)
    origin = torch.zeros(2, 2, device=dev)
    resolution = torch.ones(2, device=dev)
    pos = torch.full_like(origin, 2.5)
    yaw = torch.zeros(2, device=dev)
    goal_yaw = torch.full_like(yaw, math.pi / 2)
    weight = torch.tensor([1.0, 0.0], device=dev)
    remaining, downhill = _geo_features(field, origin, resolution, pos, yaw, goal_yaw, weight)
    state = torch.zeros(2, 42, device=dev)
    state[:, 3] = 1.0
    columns = torch.zeros(2, 40, 6, device=dev)
    priv = _build_priv_state_torch(state, pos, goal_yaw, columns, remaining / 5, downhill)
    assert priv.shape == (2, 32)
    torch.testing.assert_close(
        priv[:, 5:8], torch.tensor([[0.5, 0.0, 1.0], [math.pi / 20, 1.0, 0.0]], device=dev)
    )
    errors = torch.tensor([[2.5, 2.5], [0.20, 0.30]], device=dev)
    headings = goal_yaw[:, None].expand(-1, 2)
    psi = _potential(remaining, errors, headings, torch.ones_like(weight, dtype=torch.bool))
    torch.testing.assert_close(psi, torch.tensor([2.5, 0.25 + math.pi / 4], device=dev))
    # Pelvis-only motion cannot earn progress at a stationary, off-target pair.
    drift = _potential(remaining - 0.15, errors, headings, torch.ones_like(weight, dtype=torch.bool))
    torch.testing.assert_close(drift[1], psi[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for sync debug")
def test_terminal_plan_swing_chords_and_retarget_zero_sync():
    from supermimic.planner.types import MODE_DS_STOP, MODE_LEFT_SWING
    from supermimic.training.ego_physical_rollout import (
        _foot_errors,
        _goal_reached_and_bonus,
        _plan_dual_envelope_penalty_torch,
        _retarget_u1,
        _terminal_plan,
        _terminal_slots,
    )

    dev = "cuda"
    n = 5
    z = torch.zeros(n, device=dev)
    stance = torch.zeros(n, 3, device=dev)
    stance[:, 1] = -0.12
    stance[1, 0] = -0.24
    feet = torch.arange(6, device=dev)[None].expand(n, 6) % 2
    poses = torch.zeros(n, 6, 3, device=dev)
    poses[:, :, 1] = 0.12 - 0.24 * feet
    poses[2, :, 0] = 0.24
    headings = torch.zeros_like(poses[..., 0])
    headings[3, 0] = math.radians(7)
    visible = torch.tensor([True, True, True, True, False], device=dev)
    proposals = torch.zeros_like(headings)
    proposals[:, 0] = 1
    swing_local = torch.tensor([[0.0, 0.24]] * n, device=dev)
    dt = torch.tensor([0.3, 0.11, 0.3, 0.3, 0.3], device=dev)
    modes = torch.full((n,), MODE_DS_STOP, device=dev)
    modes[2] = MODE_LEFT_SWING
    measured = poses[:, :2].clone()
    measured[1, 1, 0] = 0.03
    measured[2, :, 0] = 0.0

    # Only one landing is active. Each column is clear at touchdown. Row 2's
    # cylinder crosses the 50% sample at t=0.2 s but has moved away by touchdown.
    columns = torch.zeros(n, 1, 6, device=dev)
    columns[:3, 0, 0] = torch.tensor([0.5, 0.75, 0.5], device=dev)
    columns[:3, 0, 2:4] = torch.tensor([0.08, 0.15], device=dev)
    columns[2, 0, 1], columns[2, 0, 5] = -0.12, 0.60
    targets = torch.zeros_like(poses)
    targets[:, :, 0] = 1.0
    k = torch.arange(6, device=dev)

    class Sensor:
        def sample_dual_esdf_torch(self, xy, *, body):
            clear = torch.ones_like(xy[..., 0])
            if not body:
                clear[3] = (xy[3, :, 0] - 0.75).abs() + 0.12
            return clear

    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        slots = _terminal_slots(stance[:, :2] * 0, z)
        xy, _, hit = _foot_errors(measured, headings[:, :2], slots, z)
        reached, bonus = _goal_reached_and_bonus(modes, visible, xy, hit)
        stops, reward = _terminal_plan(
            stance, z, poses, headings, feet, slots, z, visible, proposals
        )
        dx, dy, _ = _retarget_u1(z + 0.35, z + 0.24, z, z + 1, swing_local, dt, visible)
        penalty = _plan_dual_envelope_penalty_torch(
            stance, z, targets, headings * 0 + 0.4, proposals, z, z.bool(), z.bool(),
            columns, Sensor(), torch.zeros_like(stance), z, torch.ones_like(k), k,
            torch.zeros_like(stance),
        )
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert reached.tolist() == [True, True, False, False, False]
    torch.testing.assert_close(bonus, z.new_tensor([6.0, 4.5, 0.0, 0.0, 0.0]))
    assert stops[:, :2].tolist() == [[1, 1], [0, 1], [0, 0], [0, 0], [0, 0]]
    assert reward[0].item() == pytest.approx(1.20)
    assert reward[1] < reward[0] and reward[2] < reward[1] and reward[4] == 0
    torch.testing.assert_close(dx, z.new_tensor([0.14, 0.121, 0.14, 0.14, 0.35]))
    torch.testing.assert_close(dy, z + 0.24)
    torch.testing.assert_close(penalty, z.new_tensor([0.36, 0.36, 0.36, 0.16, 0.0]))


def test_geometry_gated_ppo_replays_raw_stop_actions():
    dev = _device()
    raw = torch.zeros(1, 166, device=dev, requires_grad=True)
    fs = torch.ones(1, device=dev)
    first, locked = fs.bool(), ~fs.bool()
    action = sample_ego_action_torch(
        raw, fs, first, locked, deterministic=True, geometric_stops=True
    )
    assert action["stops"].all()
    replay = evaluate_ego_action_torch(
        raw, fs, action["mode"], action["latent"], action["stops"], action["first_foot"],
        first, locked, geometric_stops=True,
    )
    torch.testing.assert_close(action["log_prob"], replay["log_prob"])
    replay["log_prob"].sum().backward()
    # A premature sampled stop cannot suppress the first landing or any scored tail step.
    assert raw.grad[0, 3:51].reshape(6, 4, 2)[..., 1].abs().sum(1).min() > 0
    assert raw.grad[0, 147:153].abs().min() > 0


def test_terminal_plan_credit_and_precise_stop_dominate_hover():
    from supermimic.planner.types import MODE_DS_STOP
    from supermimic.training.ego_physical_rollout import (
        _goal_reached_and_bonus,
        _terminal_plan,
        _terminal_slots,
    )

    dev = _device()
    z = torch.zeros(3, device=dev)
    slots = _terminal_slots(z[:, None].expand(-1, 2), z)
    stance = slots[:, 1].clone()
    feet = torch.arange(EGO_HORIZON, device=dev)[None].expand(3, -1) % 2
    poses = slots.repeat(1, EGO_HORIZON // 2, 1)
    angles = torch.zeros_like(poses[..., 0])
    proposals = torch.zeros_like(angles)
    visible = torch.ones_like(z, dtype=torch.bool)
    # Direct hit, overshoot followed by perfect future pairs, and stationary 8 cm miss.
    poses[1, 0, 0] = 0.08
    poses[2, :, 0] = stance[2, 0] = 0.08
    history = torch.zeros_like(slots[:, 0])

    def plan(mask):
        return _terminal_plan(
            stance, z, poses, angles, feet, slots, z, mask, proposals, best_scores=history
        )[1]

    torch.testing.assert_close(plan(~visible), z)
    first = plan(visible)
    assert first[0] == 1 and first[1] < 0.85 and first[2] > 0
    torch.testing.assert_close(plan(visible), z)
    proposals[:, 0] = 1
    torch.testing.assert_close(plan(visible), z.new_tensor([0.20, -0.05, -0.05]))
    torch.testing.assert_close(plan(visible), z.new_tensor([0.0, -0.05, -0.05]))
    proposals.zero_()
    poses[1, 0, 0] = 0.16
    torch.testing.assert_close(plan(visible), z)
    poses[1, 0, 0] = 0.08
    torch.testing.assert_close(plan(visible), z)
    # An accurate tail cannot use up the entire budget from a distant stance.
    history.zero_()
    stance[0, 0] = 1.2
    stance[1, 0] = 0.08
    poses[1, 0, 0] = 0
    poses[1, 1, 0] = 0.08
    distant, missed_u2, _ = plan(visible)
    assert distant < 1 and missed_u2 < 1
    stance[0, 0] = poses[1, 1, 0] = 0
    improved = plan(visible)
    assert improved[0] > 0 and improved[1] > 0

    # Compare every possible completion step against a hover collecting maximum
    # landability, the entire shaping budget and even all K stop confirmations.
    remaining = torch.arange(32, device=dev)[:, None].expand(-1, 3).reshape(-1)
    xy = z.new_tensor([0.01, 0.02, 0.055]).repeat(32)[:, None].expand(-1, 2)
    _, bonus = _goal_reached_and_bonus(
        torch.full_like(remaining, MODE_DS_STOP), torch.ones_like(remaining, dtype=torch.bool),
        xy, torch.ones_like(xy, dtype=torch.bool), remaining_steps=remaining, step_credit=0.10,
    )
    bonus = bonus.view(32, 3)
    hover = 0.10 * remaining.view(32, 3)[:, 0] + 1 + 0.20 * EGO_HORIZON
    assert (bonus[:, 1] > hover + 4).all()
    assert (bonus[:, 0] > bonus[:, 2] + 4).all()
    torch.testing.assert_close(bonus[-1] - bonus[0], z + 3.1)


def test_terminal_progress_charges_overshoot_without_penalizing_cruise():
    from supermimic.training.ego_physical_rollout import _progress_reward

    dev = _device()
    xy = torch.tensor([0.08, 0.4, 0.7, 1.0, 1.1, 0.08], device=dev)[:, None].expand(-1, 2)
    terminal = torch.arange(6, device=dev) < 5
    delta = torch.full_like(xy[:, 0], -0.03)
    loss = _progress_reward(delta, xy, terminal, 0.02)
    torch.testing.assert_close(loss, delta * 4.5 * delta.new_tensor([1, 1, 0.5, 0, 0, 0]))
    gain = _progress_reward(-delta, xy, terminal, 0.02)
    torch.testing.assert_close(gain, torch.full_like(delta, 4.5 * 0.015))
    assert loss[0] + 2 * gain[0] <= 0


def test_terminal_kl_gate_uses_selected_stance():
    from supermimic.training.ego_ppo import _terminal_kl_multiplier

    for key, value in (
        ("terminal_kl_boost", 0.99),
        ("terminal_kl_radius_m", 0),
        ("terminal_kl_boost", math.inf),
        ("terminal_kl_radius_m", math.nan),
    ):
        with pytest.raises(ValueError, match=key):
            EgoPPOConfig(**{key: value})
    path = torch.zeros(1, 6, 12, 5)
    path[..., -1, 4] = 1
    path[0, -1, -1, 4] = 0
    path[..., -1, 0] = torch.tensor([0.3, 0.525, 0.75, 0.5, 0.5, 0.1])
    delta = torch.tensor([0.25, 0.0, 0.7]).expand(1, 6, 3)
    fs = torch.tensor([[False, False, False, True, True, True]])
    foot = torch.tensor([[1, 1, 1, 1, 0, 1]])
    mult = _terminal_kl_multiplier(path, delta, fs, foot, EgoPPOConfig())
    torch.testing.assert_close(mult[0, :4], torch.tensor([6.0, 3.5, 1.0, 6.0]))
    assert 1 < mult[0, 4] < 6 and mult[0, 5] == 1


def test_terminal_kl_actor_gradient_and_unweighted_controller():
    dev = _device()
    model = EgoFootstepSamplerNet(obs_dim=40).to(dev)
    with torch.no_grad():
        model.head_out.weight.zero_()
        model.head_out.bias.zero_()
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    critic = EgoAsymmetricCritic().to(dev)
    batch = _make_synthetic_rollout_batch(model, critic, device=dev)
    # Zero advantages and entropy isolate the actor's KL gradient.
    batch.rewards.zero_()
    batch.old_value.zero_()
    batch.bootstrap_value.zero_()
    batch.u1_locked_mask.zero_()
    batch.executed_stops = torch.zeros_like(batch.stops)  # Physical geometry-gated replay.
    batch.step_delta.zero_()
    batch.local_ref_path[..., -1, 4] = 1
    opt = torch.optim.SGD([*model.parameters(), *critic.parameters()], lr=0)
    cfg = EgoPPOConfig(
        epochs=1, num_minibatches=1, ent_coef_discrete=0, ent_coef_continuous=0,
        value_loss_coef=0, w_kl_bc=0.15, target_kl=None,
    )

    def update(distance):
        batch.local_ref_path[..., -1, 0] = distance
        metrics = ppo_update_batched(model, critic, opt, batch, ref_actor=ref, cfg=cfg)
        return metrics, model.head_out.bias.grad[3].item()

    equal, _ = update(0.15)
    assert equal["kl_bc"] == equal["kl_bc_weighted"] == 0
    with torch.no_grad():
        model.head_out.bias[3:147].view(3, EGO_HORIZON, 4, 2)[:, 0, 0, 0] = 0.6
    far, grad_far = update(2.0)
    near, grad_near = update(0.15)
    assert grad_far > 0 and grad_near == pytest.approx(6 * grad_far)
    for metrics in (near, far):
        assert metrics["kl_bc"] == pytest.approx(0.18)
        assert metrics["w_kl_bc"] == pytest.approx(0.10)
    assert near["kl_bc_weighted"] == pytest.approx(1.08)
    assert far["kl_bc_weighted"] == pytest.approx(0.18)


def test_batched_gpu_10ch_multiframe_zero_sync_dr_roll_and_cpu_parity() -> None:
    """Verify 10-ch GPU pure-physics multi-frame BEV: 0.25 s bins, roll, zero sync, & CPU parity."""
    dev = _device()
    bsz = 2
    dt = 0.05
    vx_w, vy_w = 0.60, -0.48
    # Column 0 moves across 0.25 s scan bins; Column 1 stays static.
    cols_t0 = torch.tensor(
        [
            [[1.10, -0.05, 0.20, 1.35, vx_w, vy_w], [1.20, 0.65, 0.18, 1.35, 0.0, 0.0]],
            [[1.10, -0.05, 0.20, 1.35, vx_w, vy_w], [1.20, 0.65, 0.18, 1.35, 0.0, 0.0]],
        ],
        device=dev,
        dtype=torch.float32,
    )
    gpu_clean = BatchedGpuCylinderSensors(bsz, dev, seed=19, degradation=False, dt=dt)
    gpu_dr = BatchedGpuCylinderSensors(bsz, dev, seed=23, degradation=True, dt=dt)

    s_yaw = torch.tensor([0.0, 0.35], device=dev, dtype=torch.float32)
    s_pos = torch.zeros((bsz, 3), device=dev, dtype=torch.float32)
    t_pos = torch.tensor([[0.0, 0.0, 1.15], [0.0, 0.0, 1.15]], device=dev, dtype=torch.float32)
    t_rot_0 = torch.as_tensor(rpy_extrinsic_xyz_to_mat(0.0, 0.0, 0.0), device=dev)
    t_rot_1 = torch.as_tensor(rpy_extrinsic_xyz_to_mat(0.0, 0.0, 0.35), device=dev)
    t_rot = torch.stack([t_rot_0, t_rot_1], dim=0).to(dtype=torch.float32)

    rot_grid = BatchedTorchEgoGrid(bsz, dev)
    dyaw = torch.tensor([0.40, -0.55], device=dev, dtype=torch.float32)
    zero_dxy = torch.zeros((bsz, 2), device=dev, dtype=torch.float32)

    # CPU-GPU scan + roll parity fixtures (identical synthetic scan sequence + stance switch)
    cpu_ref = LocalEgoGridBuilder()
    gpu_par = BatchedTorchEgoGrid(bsz, dev)
    scan_orig = np.array([0.0, 0.0, 1.15], dtype=np.float32)
    angs = np.linspace(-0.8, 0.8, 25, dtype=np.float32)
    par_scans_cpu: list[tuple[np.ndarray, np.ndarray]] = []
    par_scans_gpu: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    orig_t = torch.from_numpy(scan_orig).to(dev).unsqueeze(0).expand(bsz, -1)
    for k in range(12):
        cx_k = 1.40 - 0.08 * k
        cy_k = -0.30 + 0.08 * k
        pts_k = np.column_stack(
            [cx_k + 0.14 * np.cos(angs), cy_k + 0.14 * np.sin(angs), np.full_like(angs, 0.90)]
        ).astype(np.float32)
        hits_k = np.ones((pts_k.shape[0],), dtype=bool)
        par_scans_cpu.append((pts_k, hits_k))
        par_scans_gpu.append(
            (
                orig_t,
                torch.from_numpy(pts_k).to(dev).unsqueeze(0).expand(bsz, -1, -1),
                torch.from_numpy(hits_k).to(dev).unsqueeze(0).expand(bsz, -1),
            )
        )
    sw_dxy_t = torch.full((bsz, 2), 0.14, device=dev) * torch.tensor([[1.0, -1.0]], device=dev)
    sw_dyaw_t = torch.full((bsz,), 0.15, device=dev)

    if dev.type == "cuda":
        torch.cuda.set_sync_debug_mode("error")
    try:
        for tick in range(13):
            t_now = tick * dt  # spans t=0.0..0.60 s (> 2 * 0.25 s bin shifts)
            cols = cols_t0.clone()
            cols[..., 0] = cols_t0[..., 0] + cols_t0[..., 4] * t_now
            cols[..., 1] = cols_t0[..., 1] + cols_t0[..., 5] * t_now
            gpu_clean.update(
                cols, t_now, dt, (t_pos, t_rot), (t_pos, t_rot), s_pos, s_yaw, tick=tick
            )
            gpu_dr.update(cols, t_now, dt, (t_pos, t_rot), (t_pos, t_rot), s_pos, s_yaw, tick=tick)

        grid_clean = gpu_clean.get_local_grid().clone()
        grid_dr = gpu_dr.get_local_grid().clone()

        # Pure GPU BatchedTorchEgoGrid 10-ch scalar warp check (zero rotation distortion).
        rot_grid.l_low.fill_(2.0)
        rot_grid.vis_conf.fill_(1.0)
        rot_grid._scan_bins[0].fill_(1.0)
        rot_grid._scan_bins[3].fill_(0.5)
        rot_grid._occ_dirty = True
        rot_grid._esdf_dirty = True
        rot_grid._scan_bins_dirty = True
        rot_grid.roll_on_stance_switch_torch(zero_dxy, dyaw)
        rotated = rot_grid.get_local_grid()

        # CPU vs GPU BatchedTorchEgoGrid numerical equivalence across scans, decays, & stance switch.
        for k in range(12):
            pts_k, hits_k = par_scans_cpu[k]
            orig_k, pts_t, hits_t = par_scans_gpu[k]
            if k == 6:
                cpu_ref.roll_on_stance_switch((0.14, -0.14), 0.15)
                gpu_par.roll_on_stance_switch_torch(sw_dxy_t, sw_dyaw_t)
            cpu_ref.decay(dt)
            gpu_par.decay(dt)
            cpu_ref.integrate_scan(scan_orig, pts_k, hits_k, sensor="mid360")
            gpu_par.integrate_scan_torch(orig_k, pts_t, hits_t, sensor="mid360")
        par_gpu_t = gpu_par.get_local_grid()[0].clone()
        par_cpu_np = cpu_ref.get_local_grid()
    finally:
        if dev.type == "cuda":
            torch.cuda.set_sync_debug_mode("default")

    par_gpu_np = par_gpu_t.cpu().numpy()

    grid_np = grid_clean.cpu().numpy()
    assert grid_np.shape == (bsz, 10, EGO_GRID_NX, EGO_GRID_NY)
    # Bins t0 (ch 5), t1 (ch 7), and t2 (ch 9) all carry crisp non-empty body hits and distinct centers.
    for ch in (5, 7, 9):
        assert np.any(grid_np[0, ch] > 0.5), f"expected body scan hits in bin ch={ch}"
    y0_idx = np.flatnonzero(grid_np[0, 5] > 0.5)
    y2_idx = np.flatnonzero(grid_np[0, 9] > 0.5)
    assert y0_idx.size > 0 and y2_idx.size > 0

    rot_np = rotated.cpu().numpy()
    np.testing.assert_allclose(rot_np[:, 4, 24:40, 24:40], 1.0, atol=1e-5)
    np.testing.assert_allclose(rot_np[:, 7, 24:40, 24:40], 0.5, atol=1e-5)

    dr_np = grid_dr.cpu().numpy()
    assert np.all(np.isfinite(dr_np)) and dr_np.shape == (bsz, 10, EGO_GRID_NX, EGO_GRID_NY)

    # All 10 channels align numerically between CPU LocalEgoGridBuilder and GPU BatchedTorchEgoGrid (< 1e-4)
    for ch in range(EGO_GRID_CHANNELS):
        max_diff = float(np.max(np.abs(par_gpu_np[ch] - par_cpu_np[ch])))
        assert max_diff < 1e-4, f"CPU-GPU parity failed on ch {ch}: max_diff={max_diff:.3e}"


def test_hwm_progress_blocks_oscillation_and_keeps_near_goal_penalty() -> None:
    """Verify HWM r_progress stops far-field oscillation farming & retains near-goal regression."""
    from supermimic.training.ego_physical_rollout import _progress_reward

    dev = _device()
    dt = 0.50
    speed_cap = 0.70  # cap per tick = 0.35 m so 0.30 m steps are unclipped
    terminal = torch.tensor([True], device=dev)

    # Far field (>= 1.0 m): +0.30 m -> -0.30 m -> +0.30 m earns reward ONLY on the first advance.
    xy_far = torch.full((1, 2), 2.5, device=dev)
    pot = torch.tensor([5.0], device=dev)
    best = pot.clone()
    rewards = []
    for next_val in (4.7, 5.0, 4.7, 4.4):
        nxt = torch.tensor([next_val], device=dev)
        d_psi = pot - nxt
        d_hwm = (best - nxt).clamp_min(0.0)
        best = torch.minimum(best, nxt)
        pot = nxt
        rewards.append(
            float(
                _progress_reward(
                    d_psi, xy_far, terminal, dt, speed_cap_mps=speed_cap, delta_hwm=d_hwm
                ).item()
            )
        )
    assert math.isclose(rewards[0], 4.5 * 0.30, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(rewards[1], 0.0, abs_tol=1e-6)
    assert math.isclose(rewards[2], 0.0, abs_tol=1e-6)
    assert math.isclose(rewards[3], 4.5 * 0.30, rel_tol=1e-5, abs_tol=1e-5)

    # Near goal (< 1.0 m, weight == 1.0 at dist=0.25 m): regression stays fully charged.
    xy_near = torch.full((1, 2), 0.25, device=dev)
    pot_n = torch.tensor([0.50], device=dev)
    best_n = pot_n.clone()
    nxt_out = torch.tensor([0.80], device=dev)
    r_out = float(
        _progress_reward(
            pot_n - nxt_out,
            xy_near,
            terminal,
            dt,
            speed_cap_mps=speed_cap,
            delta_hwm=(best_n - nxt_out).clamp_min(0.0),
        ).item()
    )
    best_n = torch.minimum(best_n, nxt_out)
    r_back = float(
        _progress_reward(
            nxt_out - pot_n,
            xy_near,
            terminal,
            dt,
            speed_cap_mps=speed_cap,
            delta_hwm=(best_n - pot_n).clamp_min(0.0),
        ).item()
    )
    assert math.isclose(r_out, -4.5 * 0.30, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(r_back, 0.0, abs_tol=1e-6)


def test_hesitation_and_window_stall_defaults_and_cli_flags() -> None:
    """Verify strengthened hesitation/stall-window defaults and p1_dyn_trigger removal."""
    import importlib.util
    import inspect

    from supermimic.training.ego_physical_rollout import collect_physics_gpu

    sig = inspect.signature(collect_physics_gpu)
    assert "p1_dyn_trigger" not in sig.parameters
    assert sig.parameters["use_hwm_progress"].default is True
    assert math.isclose(sig.parameters["w_hesitation"].default, 0.80, rel_tol=1e-6)
    assert math.isclose(sig.parameters["hesitation_speed_thresh_mps"].default, 0.14, rel_tol=1e-6)
    assert math.isclose(sig.parameters["w_stall_window"].default, 0.50, rel_tol=1e-6)
    assert math.isclose(sig.parameters["stall_window_s"].default, 2.0, rel_tol=1e-6)

    spec = importlib.util.spec_from_file_location(
        "train_ego_footstep_teacher",
        REPO_ROOT / "scripts" / "train" / "train_ego_footstep_teacher.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parser = mod.build_parser()
    args = parser.parse_args(["rl", "--out", "/tmp/unused", "--finetune-from", "/tmp/src.pt"])
    assert args.use_hwm_progress is True
    assert not hasattr(args, "p1_dyn_trigger")
    assert math.isclose(args.w_hesitation, 0.80, rel_tol=1e-6)
    assert math.isclose(args.hesitation_speed_thresh_mps, 0.14, rel_tol=1e-6)
    assert math.isclose(args.w_stall_window, 0.50, rel_tol=1e-6)
    assert math.isclose(args.stall_window_s, 2.0, rel_tol=1e-6)
    args_off = parser.parse_args(
        ["rl", "--out", "/tmp/unused", "--no-use-hwm-progress", "--w-stall-window", "0"]
    )
    assert args_off.use_hwm_progress is False
    assert math.isclose(args_off.w_stall_window, 0.0, abs_tol=1e-9)


def test_p2b_scenario_focus_and_actor_warmup_scheduler() -> None:
    """P2-B: scenario hard-negative knobs preserve intent/passability & actor warmup scales only group 0."""
    import importlib.util

    # 1. Default kwargs match positional defaults bit-for-bit; P2-B raises low & dynamic counts cleanly.
    n_low_def = n_dyn_def = n_low_p2b = n_dyn_p2b = 0
    for s in range(100, 124):
        sc0 = sample_unified_se2_scenario(s, 0.25)
        sc0_eq = sample_unified_se2_scenario(
            s, 0.25, low_frac=0.30, dyn_frac=0.16, corridor_dyn_prob=0.35, path_low_pillar_prob=0.0
        )
        np.testing.assert_array_equal(sc0["columns"], sc0_eq["columns"])
        sc1 = sample_unified_se2_scenario(
            s, 0.25, low_frac=0.40, dyn_frac=0.24, corridor_dyn_prob=0.65, path_low_pillar_prob=0.45
        )
        np.testing.assert_array_equal(sc0["intent_path"].xy, sc1["intent_path"].xy)
        assert np.isfinite(sc1["geo_dist_map"]).all()
        c0, c1 = sc0["columns"], sc1["columns"]
        act0, act1 = c0[:, 2] > 0.0, c1[:, 2] > 0.0
        n_low_def += int(np.sum(act0 & (c0[:, 3] <= 0.20)))
        n_low_p2b += int(np.sum(act1 & (c1[:, 3] <= 0.20)))
        n_dyn_def += int(np.sum(act0 & ((c0[:, 4] ** 2 + c0[:, 5] ** 2) > 1e-6)))
        n_dyn_p2b += int(np.sum(act1 & ((c1[:, 4] ** 2 + c1[:, 5] ** 2) > 1e-6)))
    assert n_low_p2b > n_low_def, f"Expected more low pillars: {n_low_p2b} vs {n_low_def}"
    assert n_dyn_p2b > n_dyn_def, f"Expected more dynamic obstacles: {n_dyn_p2b} vs {n_dyn_def}"

    # 2. Actor warmup scheduler ramps group 0 (actor) while keeping group 1 (critic) at full schedule.
    spec = importlib.util.spec_from_file_location(
        "train_ego_footstep_teacher", REPO_ROOT / "scripts" / "train" / "train_ego_footstep_teacher.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p_a = torch.nn.Parameter(torch.zeros(2))
    p_c = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.AdamW([{"params": [p_a], "lr": 1e-4}, {"params": [p_c], "lr": 5e-4}])
    sched = mod._make_rl_lr_scheduler(
        opt, schedule="constant", total_updates=20, min_lr_ratio=0.2, actor_warmup_updates=5
    )
    assert math.isclose(opt.param_groups[0]["lr"], 1e-5, rel_tol=1e-6)
    assert math.isclose(opt.param_groups[1]["lr"], 5e-4, rel_tol=1e-6)
    for _ in range(5):
        opt.step()
        sched.step()
    assert math.isclose(opt.param_groups[0]["lr"], 1e-4, rel_tol=1e-6)
    assert math.isclose(opt.param_groups[1]["lr"], 5e-4, rel_tol=1e-6)
