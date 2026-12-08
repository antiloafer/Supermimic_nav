"""Unit and integration tests for Milestone M2 (``FootstepSamplerNet`` & Stage 1 WTA BC).

Covers spec §5.2.1–§5.2.4, §5.3 Stage 1, §5.4 M2, §5.5 and Decisions B1–B4, D1, D4, E1 across:
  1. Config, preset, ``170-D`` ``WorldModelCfg``, ``tyro.cli`` override preservation, and
     ``supermimic.planner`` M2 re-exports & shared constant consistency.
  2. Forward shapes (``use_contact_xi=True`` 40-D / 34-D+6-D and ``use_contact_xi=False`` 34-D,
     batched & unbatched), masked empty obstacle slots (exact ``0.0`` output diff & ``0.0`` grad
     with ``±1e6``/``nan``/``±inf``, all-6-empty rows, permutation invariance), train-only
     ``xi_hat[0:6]`` noise + full 6-D modality dropout, and constant-column normalizer safety.
  3. Output head ``tanh`` squashing into ``planner/types.py`` asymmetric bounds, ``atanh``
     round-trip, exact ``0.02 s`` integer tick ``T_k`` quantization (``{15..27}`` -> ``[0.30, 0.54]``),
     monotone ``stop_flag_k`` + canonical post-stop DS hold, and ``DS-stop`` ``first_swing_logit``
     vs swing-phase fixed alternation.
  4. ``phi > 0.65`` hard lock of ``u_1`` (100% exact ``0.0`` drift on ``u_1``, ``T_1``,
     ``stop_flag_1`` across all ``M_mode = 3`` modes, incl. off-grid ``active_t1 = 0.43`` and
     ``active_stop1 in {0, 1}``, both NumPy and PyTorch) while still updating ``u_2..u_4``.
  5. Bidirectional ``0.15 m`` anti-crossover + ``1.35`` ellipsoid projection (2,000-sample fuzz
     + diagonal traps, exact NumPy/PyTorch parity, ``clamp_u1_local_np`` parity) and locked
     ``17-D g_step`` compatibility (``encode_sampler_mode_to_g_step_{np,torch}`` + round-trip).
  6. Pure-NumPy lookahead target-pair adapter, near-field obstacle blocking detection, bilateral
     bypass seed generation, multimodal ``HOMOTOPY_LEFT`` + ``HOMOTOPY_RIGHT`` planning (opposite
     sides, dual-envelope collision-free, 100% kinematically legal), and offline scenario sampler
     across all 8 path families & 4 phase buckets (``proj_grav ~ [0, 0, -1]``).
  7. Stage 1 WTA BC dataset loader (schema v1 & bounds verification), ``compute_wta_bc_loss``
     (empty-slot non-finite masking + zero-``DS-stop`` batch safety), and synthetic bimodal
     obstacle-bypass WTA overfitting (``bilateral_bifurcation_rate >= 0.85``,
     ``obstacle_collision_rate_best < 0.15``, ``dead_mode_count == 0``,
     ``effective_num_modes_pi > 1.8``).
  8. ONNX export (``ir_version <= 9``, ``opset == 17``, zero external data, dynamic batch
     ``B in {1, 3, 8}`` via ``onnxruntime`` or ``onnx.reference.ReferenceEvaluator``), pure-NumPy
     ``.npz`` export alignment (``max_abs_diff < 1e-5`` across all 4 activations and
     ``use_contact_xi in {True, False}``), and ``.pt`` checkpoint round-trip.
  9. Joint single-thread CPU latency benchmark (``Sampler (B=1) + LandabilityHead (B=3)`` in a
     clean ``OMP/OPENBLAS/MKL_NUM_THREADS=1`` subprocess, hard gate ``< 1.5 ms``).
 10. CLI ``--help`` and end-to-end ``gen -> train -> eval -> export`` smoke test in ``tmp_path``.
 11. Subprocess zero-dependency isolation checks (``planner`` / ``gen_footstep_path_labels.py``
     zero ``torch``/``mjlab``/``mujoco``; ``footstep_planner_net`` / ``train_footstep_sampler_bc.py``
     zero ``mjlab``/``mujoco``).
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import onnx
import pytest
import torch
import tyro

from supermimic.planner.footstep_sampler_np import (
    SAMPLER_CONT_LOWER,
    SAMPLER_CONT_UPPER,
    SAMPLER_CONTACT_XI_DIM,
    SAMPLER_DEFAULT_NUM_OBS_SLOTS,
    SAMPLER_DEFAULT_NUM_WAYPOINTS,
    SAMPLER_HORIZON_STEPS,
    SAMPLER_NUM_MODES,
    SAMPLER_OBS_STATE_DIM,
    SAMPLER_OBS_STATE_WITH_XI_DIM,
    SAMPLER_OBS_TUBE_DIM,
    SAMPLER_RAW_OUTPUT_DIM,
    SAMPLER_SCHEMA_VERSION,
    SAMPLER_STEP_DT,
    SAMPLER_T_TICK_MAX,
    SAMPLER_T_TICK_MIN,
    SAMPLER_WAYPOINT_DIM,
    DecodedSamplerOutput,
    NumpyFootstepSampler,
    compute_sampler_raw_output_dim,
    compute_swing_sign_schedule_np,
    decode_sampler_output_np,
    encode_sampler_mode_to_g_step_np,
    extract_landability_obs_core_np,
    pack_sampler_obs_state_np,
    physical_to_pretanh_np,
    pretanh_to_physical_np,
    project_steps_kinematics_np,
    quantize_step_duration_np,
)
from supermimic.planner.landability_np import (
    LANDABILITY_CONTACT_XI_DIM,
    LANDABILITY_OBS_CORE_DIM,
    check_step_kinematics_batch_np,
)
from supermimic.planner.path_label_adapter import (
    DEFAULT_PATH_FAMILY_WEIGHTS,
    HOMOTOPY_INVALID,
    HOMOTOPY_LEFT,
    HOMOTOPY_RIGHT,
    NUM_PATH_FAMILIES,
    PATH_FAMILY_NAMES,
    PATH_STRAIGHT,
    PHASE_BUCKET_NAMES,
    SAMPLER_LABEL_SCHEMA_VERSION,
    SAMPLER_MAX_REFS,
    BlockingObstacleInfo,
    LookaheadGoalPair,
    MultimodalPlanResult,
    OfflineScenario,
    PathFamily,
    choose_ds_first_swing_is_left_np,
    decode_obs_tubes_local_np,
    detect_blocking_obstacles_np,
    expand_pose_to_foot_pair_np,
    extract_lookahead_goal_pair_np,
    generate_bypass_goal_pairs_np,
    get_planner_bounds_dict,
    plan_multimodal_path_references_np,
    sample_offline_scenario_np,
)
from supermimic.planner.path_label_adapter import (
    SAMPLER_CONTACT_XI_DIM as ADAPTER_CONTACT_XI_DIM,
)
from supermimic.planner.path_label_adapter import (
    SAMPLER_HORIZON_STEPS as ADAPTER_HORIZON_STEPS,
)
from supermimic.planner.path_label_adapter import (
    SAMPLER_OBS_STATE_DIM as ADAPTER_OBS_STATE_DIM,
)
from supermimic.planner.spatiotemporal_astar import (
    check_dual_envelope_collision,
    check_step_kinematics,
)
from supermimic.planner.terminal_stance import check_hip_roll_stance_feasible
from supermimic.planner.types import (
    DS_CANONICAL_U2,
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
    G1_OMEGA_0,
    G1_RETARGET_PHI_MAX,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    DynamicObstacleTube,
    clamp_u1_local_np,
    decode_g_step_np,
    encode_g_step_local_np,
    wrap_to_pi_np,
)
from supermimic.policy.footstep_planner_net import (
    FootstepSamplerNet,
    FootstepSamplerNetCfg,
    compute_swing_sign_schedule_torch,
    decode_sampler_output_torch,
    encode_sampler_mode_to_g_step_torch,
    export_footstep_sampler_numpy,
    export_footstep_sampler_onnx,
    extract_landability_obs_core_torch,
    physical_to_pretanh_torch,
    pretanh_to_physical_torch,
    project_steps_kinematics_torch,
    quantize_step_duration_torch,
    run_onnx_footstep_sampler,
)
from supermimic.world_model.dynamics import DynamicsMLP
from supermimic.world_model.state_spec import StateSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
GEN_LABELS_SCRIPT = REPO_ROOT / "scripts/data/gen_footstep_path_labels.py"
TRAIN_BC_SCRIPT = REPO_ROOT / "scripts/train/train_footstep_sampler_bc.py"

EXPECTED_WTA_LOSS_KEYS: tuple[str, ...] = (
    "loss_total",
    "loss_wta_nll",
    "loss_wta_l1",
    "loss_wta_compete",
    "loss_pi_ce",
    "loss_pi_entropy",
    "loss_stop_bce",
    "loss_first_swing_bce",
    "loss_reg_path_xy",
    "loss_reg_path_yaw",
    "loss_reg_anticross",
    "loss_reg_ellipsoid",
    "loss_reg_dcm",
    "loss_reg_obstacle",
)


# ---------------------------------------------------------------------------
# Shared Helpers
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


@functools.lru_cache(maxsize=4)
def _load_script_module(script_path: str, module_name: str) -> ModuleType:
    path = Path(script_path)
    assert path.is_file(), f"Expected script file missing: {path}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_bc_module() -> ModuleType:
    return _load_script_module(str(TRAIN_BC_SCRIPT), "_sm_test_train_footstep_sampler_bc")


def _load_gen_module() -> ModuleType:
    return _load_script_module(str(GEN_LABELS_SCRIPT), "_sm_test_gen_footstep_path_labels")


def _make_sampler_obs_np(
    *lead_shape: int,
    mode: int | np.ndarray = MODE_LEFT_SWING,
    phi: float | np.ndarray = 0.25,
    active_t1: float | np.ndarray = 0.42,
    active_u1: np.ndarray | None = None,
    use_contact_xi: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Create realistic onboard-observable 34-D or 40-D ``obs_state`` in ``F_stance``."""
    rng = np.random.default_rng(seed)
    dim = SAMPLER_OBS_STATE_WITH_XI_DIM if use_contact_xi else SAMPLER_OBS_STATE_DIM
    obs = np.zeros((*lead_shape, dim), dtype=np.float32)
    m_arr = np.broadcast_to(np.asarray(mode, dtype=np.int64), lead_shape)
    p_arr = np.broadcast_to(np.asarray(phi, dtype=np.float32), lead_shape)
    t_arr = np.broadcast_to(np.asarray(active_t1, dtype=np.float32), lead_shape)

    obs[..., 0] = (m_arr == MODE_LEFT_SWING).astype(np.float32)
    obs[..., 1] = (m_arr == MODE_RIGHT_SWING).astype(np.float32)
    obs[..., 2] = (m_arr == MODE_DS_STOP).astype(np.float32)

    is_ds = m_arr == MODE_DS_STOP
    phi_eff = np.where(is_ds, np.float32(1.0), p_arr)
    obs[..., 3] = np.sin(np.pi * phi_eff).astype(np.float32)
    obs[..., 4] = np.cos(np.pi * phi_eff).astype(np.float32)
    obs[..., 5] = np.where(is_ds, np.float32(0.0), (1.0 - phi_eff) * t_arr).astype(np.float32)

    sign_y = np.where(m_arr == MODE_LEFT_SWING, np.float32(1.0), np.float32(-1.0))
    # sw_pose [6:11]
    obs[..., 6] = rng.normal(0.0, 0.03, size=lead_shape).astype(np.float32)
    obs[..., 7] = sign_y * np.float32(G1_NOMINAL_STANCE_WIDTH)
    obs[..., 8] = np.where(is_ds, np.float32(0.0), np.float32(0.05) * np.sin(np.pi * phi_eff))
    obs[..., 9] = 1.0
    obs[..., 10] = 0.0
    # sw_vel [11:14]
    obs[..., 11:14] = rng.normal(0.0, 0.15, size=(*lead_shape, 3)).astype(np.float32)
    # active_u1 [14:19]: [dx1, dy1, dz1, cos_dpsi1, sin_dpsi1]
    if active_u1 is not None:
        obs[..., 14:19] = np.broadcast_to(
            np.asarray(active_u1, dtype=np.float32), (*lead_shape, 5)
        )
    else:
        obs[..., 14] = np.where(is_ds, np.float32(0.0), np.float32(0.18))
        obs[..., 15] = sign_y * np.float32(G1_NOMINAL_STANCE_WIDTH)
        obs[..., 16] = 0.0
        obs[..., 17] = 1.0
        obs[..., 18] = 0.0
    # pel_pose [19:24]
    obs[..., 19] = 0.04
    obs[..., 20] = 0.5 * sign_y * np.float32(G1_NOMINAL_STANCE_WIDTH)
    obs[..., 21] = 0.757
    obs[..., 22] = 1.0
    obs[..., 23] = 0.0
    # v_com_xy [24:26] & xi_dcm_xy [26:28]
    v_com = rng.normal(0.15, 0.10, size=(*lead_shape, 2)).astype(np.float32)
    obs[..., 24:26] = v_com
    obs[..., 26:28] = obs[..., 19:21] + v_com / np.float32(G1_OMEGA_0)
    # proj_grav [28:31] (upright [0, 0, -1]) & ang_vel_b [31:34]
    obs[..., 28] = 0.0
    obs[..., 29] = 0.0
    obs[..., 30] = -1.0
    obs[..., 31:34] = rng.normal(0.0, 0.05, size=(*lead_shape, 3)).astype(np.float32)
    if use_contact_xi:
        obs[..., 34:40] = rng.uniform(-0.8, 0.8, size=(*lead_shape, 6)).astype(np.float32)
    return obs


def _make_random_path_and_tubes_np(
    *lead_shape: int,
    num_waypoints: int = SAMPLER_DEFAULT_NUM_WAYPOINTS,
    num_obs_slots: int = SAMPLER_DEFAULT_NUM_OBS_SLOTS,
    num_valid_obs: int = 3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create random local ``path_waypoints (..., N, 6)`` and ``obs_tubes (..., M, 7)``."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 2.25, num_waypoints, dtype=np.float32)
    path = np.zeros((*lead_shape, num_waypoints, SAMPLER_WAYPOINT_DIM), dtype=np.float32)
    path[..., :, 0] = xs + rng.normal(0.0, 0.02, size=(*lead_shape, num_waypoints)).astype(
        np.float32
    )
    path[..., :, 1] = rng.normal(0.0, 0.12, size=(*lead_shape, num_waypoints)).astype(np.float32)
    yaw = rng.uniform(-0.4, 0.4, size=(*lead_shape, num_waypoints)).astype(np.float32)
    path[..., :, 2] = np.cos(yaw)
    path[..., :, 3] = np.sin(yaw)
    path[..., :, 4] = rng.uniform(0.3, 0.8, size=(*lead_shape, num_waypoints)).astype(np.float32)
    path[..., :, 5] = 0.0

    tubes = np.zeros((*lead_shape, num_obs_slots, SAMPLER_OBS_TUBE_DIM), dtype=np.float32)
    nv = max(0, min(int(num_valid_obs), num_obs_slots))
    if nv > 0:
        tubes[..., :nv, 0] = rng.uniform(0.6, 2.1, size=(*lead_shape, nv)).astype(np.float32)
        tubes[..., :nv, 1] = rng.uniform(-0.8, 0.8, size=(*lead_shape, nv)).astype(np.float32)
        tubes[..., :nv, 2:4] = rng.uniform(-0.25, 0.25, size=(*lead_shape, nv, 2)).astype(
            np.float32
        )
        tubes[..., :nv, 4] = rng.uniform(0.12, 0.28, size=(*lead_shape, nv)).astype(np.float32)
        tubes[..., :nv, 5] = rng.uniform(0.0, 0.08, size=(*lead_shape, nv)).astype(np.float32)
        tubes[..., :nv, 6] = 1.0
    return path, tubes


def _make_straight_path_wp(
    *,
    length_m: float = 2.25,
    y_const: float = 0.12,
    yaw: float = 0.0,
    v_ref: float = 0.65,
    terminal_from: int | None = None,
    num_waypoints: int = SAMPLER_DEFAULT_NUM_WAYPOINTS,
) -> np.ndarray:
    wp = np.zeros((num_waypoints, SAMPLER_WAYPOINT_DIM), dtype=np.float32)
    xs = np.linspace(0.0, float(length_m), num_waypoints, dtype=np.float32)
    if terminal_from is not None:
        xs[terminal_from:] = xs[terminal_from]
        wp[terminal_from:, 5] = 1.0
    wp[:, 0] = xs
    wp[:, 1] = float(y_const)
    wp[:, 2] = math.cos(float(yaw))
    wp[:, 3] = math.sin(float(yaw))
    wp[:, 4] = float(v_ref)
    if terminal_from is not None:
        wp[terminal_from:, 4] = 0.0
    return wp


def _chain_relative_steps_np(
    steps_raw: np.ndarray,
    *,
    p0: tuple[float, float] = (0.0, 0.0),
    psi0: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chain ``(K, 4)`` ``[dx, dy, dpsi, T_k]`` -> ``(foot_xy (K+1, 2), yaw (K+1,), mid_xy (K, 2))``."""
    k_len = int(steps_raw.shape[0])
    pts = np.zeros((k_len + 1, 2), dtype=np.float64)
    yaws = np.zeros((k_len + 1,), dtype=np.float64)
    mids = np.zeros((k_len, 2), dtype=np.float64)
    pts[0] = p0
    yaws[0] = psi0
    for k in range(k_len):
        dx, dy, dpsi = float(steps_raw[k, 0]), float(steps_raw[k, 1]), float(steps_raw[k, 2])
        c, s = math.cos(yaws[k]), math.sin(yaws[k])
        pts[k + 1, 0] = pts[k, 0] + c * dx - s * dy
        pts[k + 1, 1] = pts[k, 1] + s * dx + c * dy
        yaws[k + 1] = float(wrap_to_pi_np(yaws[k] + dpsi))
        mids[k] = 0.5 * (pts[k] + pts[k + 1])
    return pts, yaws, mids


def _make_synthetic_bimodal_dataset(num_samples: int = 40, *, seed: int = 7) -> dict[str, Any]:
    """Build deterministic bimodal obstacle-bypass dataset (schema v1 dict).

    Every sample is a straight path along ``+x`` with a centered near-field static obstacle at
    ``(cx ~ 0.96, cy = 0.12 * sign_y, r = 0.14)`` and two strictly valid, wide-clearance
    ``K = 4`` trajectories (``HOMOTOPY_LEFT`` and ``HOMOTOPY_RIGHT``) whose straight average
    collides directly through the obstacle.
    """
    rng = np.random.default_rng(seed)
    n = int(num_samples)

    # Verified 100% check_step_kinematics_batch_np legal & wide dual-envelope clearance (> 0.09 m),
    # while 0.5 * (left + right) collides straight through (0.96, 0.12, r=0.14).
    left_base_lsw = np.array(
        [
            [0.20, 0.34, 0.34, 0.42],
            [0.24, -0.17, 0.14, 0.42],
            [0.24, 0.34, 0.14, 0.42],
            [0.24, -0.18, 0.00, 0.42],
        ],
        dtype=np.float32,
    )
    right_base_lsw = np.array(
        [
            [0.18, 0.17, -0.16, 0.42],
            [0.22, -0.34, -0.34, 0.42],
            [0.24, 0.17, -0.14, 0.42],
            [0.24, -0.34, -0.14, 0.42],
        ],
        dtype=np.float32,
    )
    # Exact mirror for MODE_RIGHT_SWING (negate dy & dpsi, swap L/R so ref 0 stays HOMOTOPY_LEFT).
    left_base_rsw = right_base_lsw.copy()
    left_base_rsw[:, 1] *= -1.0
    left_base_rsw[:, 2] *= -1.0
    right_base_rsw = left_base_lsw.copy()
    right_base_rsw[:, 1] *= -1.0
    right_base_rsw[:, 2] *= -1.0

    obs_state = np.zeros((n, SAMPLER_OBS_STATE_DIM), dtype=np.float32)
    xi_contact = rng.uniform(-0.25, 0.25, size=(n, SAMPLER_CONTACT_XI_DIM)).astype(np.float32)
    path_waypoints = np.zeros(
        (n, SAMPLER_DEFAULT_NUM_WAYPOINTS, SAMPLER_WAYPOINT_DIM), dtype=np.float32
    )
    obs_tubes = np.zeros((n, SAMPLER_DEFAULT_NUM_OBS_SLOTS, SAMPLER_OBS_TUBE_DIM), dtype=np.float32)
    mode = np.zeros((n,), dtype=np.int32)
    phi = np.zeros((n,), dtype=np.float32)
    active_t1 = np.full((n,), 0.42, dtype=np.float32)
    active_stop1 = np.zeros((n,), dtype=np.float32)
    first_swing_is_left = np.zeros((n,), dtype=np.float32)
    ref_steps = np.zeros((n, SAMPLER_MAX_REFS, SAMPLER_HORIZON_STEPS, 4), dtype=np.float32)
    ref_stop = np.zeros((n, SAMPLER_MAX_REFS, SAMPLER_HORIZON_STEPS), dtype=np.float32)
    ref_valid = np.zeros((n, SAMPLER_MAX_REFS), dtype=np.uint8)
    ref_homotopy = np.full((n, SAMPLER_MAX_REFS), HOMOTOPY_INVALID, dtype=np.int8)
    ref_weights = np.zeros((n, SAMPLER_MAX_REFS), dtype=np.float32)
    path_family = np.full((n,), PATH_STRAIGHT, dtype=np.int32)
    is_blocking_obstacle = np.ones((n,), dtype=np.uint8)
    is_bilateral = np.ones((n,), dtype=np.uint8)

    xs = np.linspace(0.0, 2.25, SAMPLER_DEFAULT_NUM_WAYPOINTS, dtype=np.float32)
    for i in range(n):
        m_i = MODE_LEFT_SWING if (i % 2 == 0) else MODE_RIGHT_SWING
        sy0 = 1.0 if m_i == MODE_LEFT_SWING else -1.0
        oy = 0.12 * sy0
        ox = float(0.96 + rng.uniform(-0.02, 0.02))
        mode[i] = m_i
        first_swing_is_left[i] = 1.0 if m_i == MODE_LEFT_SWING else 0.0

        obs_state[i] = _make_sampler_obs_np(
            mode=m_i,
            phi=0.0,
            active_t1=0.42,
            use_contact_xi=False,
            seed=seed * 1000 + i,
        )
        # Keep DCM capture-friendly near stance foot.
        obs_state[i, 24:26] = np.array([0.22, 0.02 * sy0], dtype=np.float32)
        obs_state[i, 26:28] = np.array([0.06, 0.05 * sy0], dtype=np.float32)

        path_waypoints[i, :, 0] = xs
        path_waypoints[i, :, 1] = oy
        path_waypoints[i, :, 2] = 1.0
        path_waypoints[i, :, 4] = 0.65

        obs_tubes[i, 0] = np.array([ox, oy, 0.0, 0.0, 0.14, 0.0, 1.0], dtype=np.float32)

        l_st = (left_base_lsw if m_i == MODE_LEFT_SWING else left_base_rsw).copy()
        r_st = (right_base_lsw if m_i == MODE_LEFT_SWING else right_base_rsw).copy()
        jitter = rng.uniform(-0.004, 0.004, size=(4, 3)).astype(np.float32)
        sy_sched = np.array([sy0, -sy0, sy0, -sy0], dtype=np.float32)
        for st in (l_st, r_st):
            dx_p, dy_p, dp_p = project_steps_kinematics_np(
                st[:, 0] + jitter[:, 0],
                st[:, 1] + jitter[:, 1],
                st[:, 2] + jitter[:, 2],
                sy_sched,
            )
            st[:, 0], st[:, 1], st[:, 2] = dx_p, dy_p, dp_p

        ref_steps[i, 0] = l_st
        ref_steps[i, 1] = r_st
        ref_valid[i, 0] = 1
        ref_valid[i, 1] = 1
        ref_homotopy[i, 0] = HOMOTOPY_LEFT
        ref_homotopy[i, 1] = HOMOTOPY_RIGHT
        ref_weights[i, 0] = 0.5
        ref_weights[i, 1] = 0.5

    return {
        "obs_state": obs_state,
        "xi_contact": xi_contact,
        "path_waypoints": path_waypoints,
        "obs_tubes": obs_tubes,
        "mode": mode,
        "phi": phi,
        "active_t1": active_t1,
        "active_stop1": active_stop1,
        "first_swing_is_left": first_swing_is_left,
        "ref_steps": ref_steps,
        "ref_stop": ref_stop,
        "ref_valid": ref_valid,
        "ref_homotopy": ref_homotopy,
        "ref_weights": ref_weights,
        "path_family": path_family,
        "is_blocking_obstacle": is_blocking_obstacle,
        "is_bilateral": is_bilateral,
        "num_samples": n,
        "metadata": {"schema_version": SAMPLER_LABEL_SCHEMA_VERSION, "num_samples": n},
    }


def _extract_metrics_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract evaluation metrics dict whether serialized at top-level or under a wrapper key."""
    if "kinematic_legal_rate_projected" in payload:
        return payload
    for key in ("val_metrics", "metrics", "eval_metrics"):
        sub = payload.get(key)
        if isinstance(sub, dict) and "kinematic_legal_rate_projected" in sub:
            return sub
    raise AssertionError(
        f"Could not find evaluation metrics keys in JSON payload: {sorted(payload.keys())}"
    )


def _assert_label_archive_invariants(npz_path: Path, *, expected_samples: int) -> dict[str, Any]:
    """Validate schema v1, bounds metadata, 100% kinematics, phi>0.65 lock & monotone stop."""
    with np.load(str(npz_path), allow_pickle=False) as d:
        assert int(d["schema_version"].item()) == SAMPLER_LABEL_SCHEMA_VERSION
        meta = json.loads(str(d["metadata_json"].item()))
        assert meta["schema_version"] == SAMPLER_LABEL_SCHEMA_VERSION
        assert meta["horizon_steps"] == SAMPLER_HORIZON_STEPS == 4
        assert meta["max_refs"] == SAMPLER_MAX_REFS == 3
        expected_bounds = get_planner_bounds_dict()
        for k, v in expected_bounds.items():
            assert k in meta["bounds"], f"missing bound {k} in metadata_json"
            assert float(meta["bounds"][k]) == pytest.approx(float(v), abs=1e-6)

        n = int(d["obs_state"].shape[0])
        assert n == expected_samples
        assert meta["num_samples"] == n
        assert d["obs_state"].shape == (n, SAMPLER_OBS_STATE_DIM)
        assert d["xi_contact"].shape == (n, SAMPLER_CONTACT_XI_DIM)
        assert d["path_waypoints"].shape == (
            n,
            SAMPLER_DEFAULT_NUM_WAYPOINTS,
            SAMPLER_WAYPOINT_DIM,
        )
        assert d["obs_tubes"].shape == (n, SAMPLER_DEFAULT_NUM_OBS_SLOTS, SAMPLER_OBS_TUBE_DIM)
        assert d["ref_steps"].shape == (n, SAMPLER_MAX_REFS, SAMPLER_HORIZON_STEPS, 4)
        assert d["ref_stop"].shape == (n, SAMPLER_MAX_REFS, SAMPLER_HORIZON_STEPS)
        assert d["ref_valid"].shape == (n, SAMPLER_MAX_REFS)
        assert d["ref_homotopy"].shape == (n, SAMPLER_MAX_REFS)
        assert d["ref_weights"].shape == (n, SAMPLER_MAX_REFS)

        obs = d["obs_state"]
        mode = d["mode"]
        phi = d["phi"]
        act_t1 = d["active_t1"]
        act_stop1 = d["active_stop1"]
        fs_left = d["first_swing_is_left"]
        ref_steps = d["ref_steps"]
        ref_stop = d["ref_stop"]
        ref_valid = d["ref_valid"]
        ref_weights = d["ref_weights"]

        assert np.all(np.isfinite(obs))
        assert np.all(np.isfinite(d["xi_contact"]))
        assert np.all(np.isfinite(d["path_waypoints"]))
        assert np.all(np.isfinite(d["obs_tubes"]))

        for i in range(n):
            val_mask = ref_valid[i] > 0
            assert np.any(val_mask), f"row {i} has zero valid refs"
            w_sum = float(np.sum(ref_weights[i, val_mask]))
            assert w_sum == pytest.approx(1.0, abs=1e-5)
            assert np.all(ref_weights[i, val_mask] >= 0.0)

            sy = compute_swing_sign_schedule_np(int(mode[i]), bool(fs_left[i] >= 0.5))
            is_locked = (int(mode[i]) != MODE_DS_STOP) and (float(phi[i]) > G1_RETARGET_PHI_MAX)
            act_dx = float(obs[i, 14])
            act_dy = float(obs[i, 15])
            act_dpsi = math.atan2(float(obs[i, 18]), float(obs[i, 17]))

            for r in np.flatnonzero(val_mask):
                st = ref_steps[i, r]
                sf = ref_stop[i, r]
                assert np.all(np.isfinite(st))
                # 100% check_step_kinematics legality & duration bounds
                legal = check_step_kinematics_batch_np(st[:, 0], st[:, 1], st[:, 2], sy)
                assert np.all(legal), f"row={i} ref={r} illegal steps: {st}"
                assert np.all(st[:, 3] >= G1_STEP_T_MIN - 1e-6)
                assert np.all(st[:, 3] <= G1_STEP_T_MAX + 1e-6)
                # Monotone stop flag + canonical post-stop DS hold
                assert np.all((sf == 0.0) | (sf == 1.0))
                assert np.all(np.diff(sf) >= -1e-6), f"row={i} ref={r} non-monotone stop {sf}"
                for k in range(1, SAMPLER_HORIZON_STEPS):
                    if sf[k - 1] >= 0.5:
                        assert sf[k] == pytest.approx(1.0)
                        assert st[k, 0] == pytest.approx(0.0, abs=1e-5)
                        assert st[k, 1] == pytest.approx(
                            float(sy[k]) * G1_NOMINAL_STANCE_WIDTH, abs=1e-5
                        )
                        assert st[k, 2] == pytest.approx(0.0, abs=1e-5)
                        assert st[k, 3] == pytest.approx(G1_STEP_T_MIN, abs=1e-5)
                # Strict phi > 0.65 lock on step 0
                if is_locked:
                    assert float(st[0, 0]) == pytest.approx(act_dx, abs=1e-5)
                    assert float(st[0, 1]) == pytest.approx(act_dy, abs=1e-5)
                    assert float(wrap_to_pi_np(float(st[0, 2]) - act_dpsi)) == pytest.approx(
                        0.0, abs=1e-5
                    )
                    assert float(st[0, 3]) == pytest.approx(float(act_t1[i]), abs=1e-5)
                    assert float(sf[0]) == pytest.approx(float(act_stop1[i]), abs=1e-5)
        return meta


# ---------------------------------------------------------------------------
# 1. Config, Preset, 170-D WM, tyro.cli & planner.__init__ Re-exports
# ---------------------------------------------------------------------------


def test_sampler_cfg_defaults_config_reexport_and_170d_wm_invariant() -> None:
    """FootstepSamplerNetCfg is re-exported on TrainConfig and leaves 170-D WM preset untouched."""
    from supermimic.config import FootstepSamplerNetCfg as CfgSamplerCfg
    from supermimic.config import TrainConfig

    assert CfgSamplerCfg is FootstepSamplerNetCfg
    base = TrainConfig()
    sc = base.footstep_sampler
    assert isinstance(sc, FootstepSamplerNetCfg)
    assert sc.num_waypoints == 10
    assert sc.num_obs_slots == 6
    assert sc.horizon_steps == 4
    assert sc.num_modes == 3
    assert sc.use_contact_xi is True
    assert sc.obs_dim == 40
    assert sc.raw_output_dim == 112
    assert sc.activation == "silu"
    assert sc.xi_noise_std == pytest.approx(0.05)
    assert sc.xi_dropout_prob == pytest.approx(0.15)
    assert sc.gate_latency_hard_ms == pytest.approx(1.5)
    assert sc.gate_latency_stretch_ms == pytest.approx(0.85)
    assert FootstepSamplerNetCfg(use_contact_xi=False).obs_dim == 34

    # Shared dimension constants match across path_label_adapter, footstep_sampler_np & landability.
    assert SAMPLER_OBS_STATE_DIM == ADAPTER_OBS_STATE_DIM == 34
    assert SAMPLER_CONTACT_XI_DIM == ADAPTER_CONTACT_XI_DIM == LANDABILITY_CONTACT_XI_DIM == 6
    assert SAMPLER_HORIZON_STEPS == ADAPTER_HORIZON_STEPS == 4
    assert LANDABILITY_OBS_CORE_DIM == 29
    assert compute_sampler_raw_output_dim(3, 4) == SAMPLER_RAW_OUTPUT_DIM == 112

    # Footstep preset keeps shared 170-D DynamicsMLP input layout untouched.
    fs_cfg = TrainConfig(footstep_walk=True)
    fs_cfg.apply_footstep_walk_preset()
    assert fs_cfg.world_model.omni_walk is True
    spec = StateSpec(fs_cfg.world_model.state_spec, device="cpu")
    assert spec.xi_dim == 41
    dyn = DynamicsMLP(
        xi_dim=spec.xi_dim, hidden=(16,), use_prev_action=fs_cfg.world_model.omni_walk
    )
    assert dyn.mlp.net[0].in_features == 170
    assert fs_cfg.wm_trainer.window == 12
    assert fs_cfg.footstep_sampler == FootstepSamplerNetCfg()


def test_sampler_cfg_post_init_validation() -> None:
    """FootstepSamplerNetCfg.__post_init__ rejects invalid hyperparameters."""
    invalid_kwargs: list[dict[str, Any]] = [
        {"num_waypoints": 0},
        {"num_obs_slots": 0},
        {"horizon_steps": 0},
        {"num_modes": 0},
        {"path_conv_kernel": 4},  # must be odd
        {"trunk_hidden_dims": (64, 0)},
        {"activation": "leaky_relu"},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"log_std_min": 1.5, "log_std_max": 0.5},
        {"xi_noise_std": -0.01},
        {"xi_dropout_prob": 1.2},
        {"w_wta_l1": -1.0},
        {"step_weights": (1.0, 1.0)},  # length != horizon_steps
        {"dim_weights": (1.0, 1.0, 1.0)},  # length != 4
        {"smooth_l1_beta": 0.0},
        {"lr": 0.0},
        {"min_lr_ratio": 1.5},
        {"epochs": -1},
        {"val_fraction": 1.0},
        {"gate_latency_stretch_ms": 2.0, "gate_latency_hard_ms": 1.5},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(ValueError):
            FootstepSamplerNetCfg(**kwargs)


def test_tyro_cli_footstep_sampler_and_preset_ablation_overrides() -> None:
    """tyro.cli preserves explicit --footstep-sampler.* and footstep_walk preset ablation flags."""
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
        "--footstep-sampler.no-use-contact-xi",
        "--footstep-sampler.activation",
        "gelu",
        "--footstep-sampler.trunk-hidden-dims",
        "96",
        "64",
        "--footstep-sampler.epochs",
        "15",
        "--footstep-sampler.lr",
        "5e-4",
    ]
    cfg = tyro.cli(TrainConfig, args=argv)
    cfg.apply_footstep_walk_preset(argv=argv)
    assert cfg.footstep_walk is True
    assert cfg.world_model.use_contact_head is False
    assert cfg.world_model.fk_foot_loss_weight == pytest.approx(0.0)
    assert cfg.wm_trainer.window == 8
    assert cfg.policy_trainer.critic_loss_type == "mse"
    assert cfg.footstep_sampler.use_contact_xi is False
    assert cfg.footstep_sampler.obs_dim == 34
    assert cfg.footstep_sampler.activation == "gelu"
    assert cfg.footstep_sampler.trunk_hidden_dims == (96, 64)
    assert cfg.footstep_sampler.epochs == 15
    assert cfg.footstep_sampler.lr == pytest.approx(5e-4)
    spec = StateSpec(cfg.world_model.state_spec, device="cpu")
    assert 71 + 29 + 29 + spec.xi_dim == 170


def test_planner_init_exports_m2_symbols() -> None:
    """supermimic.planner re-exports M2 path_label_adapter and footstep_sampler_np symbols."""
    import supermimic.planner as pl

    assert len(pl.__all__) == len(set(pl.__all__)), "duplicate entries in planner.__all__"
    assert pl.SAMPLER_OBS_STATE_DIM == 34 == ADAPTER_OBS_STATE_DIM == SAMPLER_OBS_STATE_DIM
    assert pl.SAMPLER_CONTACT_XI_DIM == 6 == ADAPTER_CONTACT_XI_DIM == SAMPLER_CONTACT_XI_DIM
    assert pl.SAMPLER_HORIZON_STEPS == 4 == ADAPTER_HORIZON_STEPS == SAMPLER_HORIZON_STEPS

    expected_adapter_symbols = (
        "DEFAULT_PATH_FAMILY_WEIGHTS",
        "HOMOTOPY_INVALID",
        "HOMOTOPY_LEFT",
        "HOMOTOPY_NOMINAL",
        "HOMOTOPY_RIGHT",
        "HOMOTOPY_STOP",
        "NUM_PATH_FAMILIES",
        "PATH_FAMILY_NAMES",
        "PHASE_BUCKET_NAMES",
        "SAMPLER_LABEL_SCHEMA_VERSION",
        "SAMPLER_MAX_REFS",
        "BlockingObstacleInfo",
        "LookaheadGoalPair",
        "MultimodalPlanResult",
        "OfflineScenario",
        "PathFamily",
        "choose_ds_first_swing_is_left_np",
        "decode_obs_tubes_local_np",
        "detect_blocking_obstacles_np",
        "expand_pose_to_foot_pair_np",
        "extract_lookahead_goal_pair_np",
        "generate_bypass_goal_pairs_np",
        "get_planner_bounds_dict",
        "plan_multimodal_path_references_np",
        "sample_offline_scenario_np",
    )
    expected_sampler_symbols = (
        "SAMPLER_NUM_MODES",
        "SAMPLER_OBS_STATE_WITH_XI_DIM",
        "SAMPLER_RAW_OUTPUT_DIM",
        "SAMPLER_SCHEMA_VERSION",
        "SAMPLER_STEP_DT",
        "SAMPLER_T_TICK_MAX",
        "SAMPLER_T_TICK_MIN",
        "DecodedSamplerOutput",
        "NumpyFootstepSampler",
        "benchmark_footstep_sampler_np",
        "compute_sampler_raw_output_dim",
        "compute_swing_sign_schedule_np",
        "decode_sampler_output_np",
        "encode_sampler_mode_to_g_step_np",
        "extract_landability_obs_core_np",
        "infer_mode_from_emode_np",
        "infer_phi_from_timing_np",
        "pack_sampler_obs_state_np",
        "physical_to_pretanh_np",
        "pretanh_to_physical_np",
        "project_steps_kinematics_np",
        "quantize_step_duration_np",
        "split_raw_sampler_output_np",
    )
    for name in (*expected_adapter_symbols, *expected_sampler_symbols):
        assert hasattr(pl, name), f"supermimic.planner missing symbol {name!r}"
        assert name in pl.__all__, f"supermimic.planner.__all__ missing {name!r}"

    assert pl.NumpyFootstepSampler is NumpyFootstepSampler
    assert pl.DecodedSamplerOutput is DecodedSamplerOutput
    assert pl.plan_multimodal_path_references_np is plan_multimodal_path_references_np
    assert pl.extract_lookahead_goal_pair_np is extract_lookahead_goal_pair_np


# ---------------------------------------------------------------------------
# 2. Forward Shapes, Masked Empty Obstacle Slots, xi_hat[0:6] Aug & Normalizer
# ---------------------------------------------------------------------------


def test_forward_shapes_with_and_without_contact_xi_and_unbatched() -> None:
    """Verifies (B, 112), unbatched (112,), 34-D+6-D convenience call, and use_contact_xi=False."""
    torch.manual_seed(10)
    m_xi = FootstepSamplerNet(FootstepSamplerNetCfg(use_contact_xi=True)).eval()
    np_xi = m_xi.to_numpy()

    for lead in ((), (1,), (5,), (2, 3)):
        obs40 = _make_sampler_obs_np(*lead, use_contact_xi=True, seed=11 + len(lead))
        obs34 = obs40[..., :34]
        xi6 = obs40[..., 34:40]
        path, tubes = _make_random_path_and_tubes_np(*lead, seed=21 + len(lead))

        out40_t = m_xi(torch.from_numpy(obs40), torch.from_numpy(path), torch.from_numpy(tubes))
        out34_t = m_xi(
            torch.from_numpy(obs34),
            torch.from_numpy(path),
            torch.from_numpy(tubes),
            xi_contact=torch.from_numpy(xi6),
        )
        assert out40_t.shape == (*lead, SAMPLER_RAW_OUTPUT_DIM)
        assert torch.equal(out40_t, out34_t)

        fd = m_xi.forward_dict(
            torch.from_numpy(obs40), torch.from_numpy(path), torch.from_numpy(tubes)
        )
        assert fd["pi_logits"].shape == (*lead, 3)
        assert fd["mu"].shape == (*lead, 3, 4, 4)
        assert fd["log_std"].shape == (*lead, 3, 4, 4)
        assert fd["stop_logits"].shape == (*lead, 3, 4, 1)
        assert fd["first_swing_logit"].shape == (*lead, 1)

        out40_np = np_xi.forward_raw(obs40, path, tubes)
        out34_np = np_xi.forward_raw(obs34, path, tubes, xi_contact=xi6)
        assert out40_np.shape == (*lead, SAMPLER_RAW_OUTPUT_DIM)
        np.testing.assert_array_equal(out40_np, out34_np)
        assert float(np.max(np.abs(out40_t.detach().numpy() - out40_np))) < 1e-5

    # Missing xi_contact when passing 34-D to use_contact_xi=True raises ValueError.
    with pytest.raises(ValueError):
        m_xi(
            torch.zeros(2, 34),
            torch.zeros(2, 10, 6),
            torch.zeros(2, 6, 7),
        )

    # use_contact_xi=False expects 34-D and rejects xi_contact.
    m_no_xi = FootstepSamplerNet(FootstepSamplerNetCfg(use_contact_xi=False)).eval()
    np_no_xi = m_no_xi.to_numpy()
    for lead in ((), (4,)):
        obs34 = _make_sampler_obs_np(*lead, use_contact_xi=False, seed=31 + len(lead))
        path, tubes = _make_random_path_and_tubes_np(*lead, seed=41 + len(lead))
        y_t = m_no_xi(torch.from_numpy(obs34), torch.from_numpy(path), torch.from_numpy(tubes))
        y_n = np_no_xi.forward_raw(obs34, path, tubes)
        assert y_t.shape == (*lead, SAMPLER_RAW_OUTPUT_DIM)
        assert y_n.shape == (*lead, SAMPLER_RAW_OUTPUT_DIM)
        assert float(np.max(np.abs(y_t.detach().numpy() - y_n))) < 1e-5

    with pytest.raises(ValueError):
        m_no_xi(
            torch.zeros(2, 34),
            torch.zeros(2, 10, 6),
            torch.zeros(2, 6, 7),
            xi_contact=torch.zeros(2, 6),
        )


def test_masked_empty_obstacle_slots_zero_diff_zero_grad_and_permutation_invariance() -> None:
    """Invalid obstacle slots (valid_mask==0) give exact 0.0 diff & 0.0 grad even with nan/inf."""
    torch.manual_seed(20)
    model = FootstepSamplerNet().eval()
    model.fit_obs_normalizer(_make_sampler_obs_np(32, seed=21))
    np_sampler = model.to_numpy()

    obs_np = _make_sampler_obs_np(4, seed=22)
    path_np, tubes_clean = _make_random_path_and_tubes_np(4, num_valid_obs=2, seed=23)
    # Row 0: all 6 slots empty; Row 1: 1 valid; Row 2: 2 valid; Row 3: 3 valid (non-contiguous).
    tubes_clean[0] = 0.0
    tubes_clean[1, 1:] = 0.0
    tubes_clean[3] = 0.0
    tubes_clean[3, [1, 3, 5], :6] = np.array(
        [
            [1.1, 0.2, 0.1, -0.1, 0.20, 0.02],
            [1.5, -0.4, 0.0, 0.2, 0.18, 0.01],
            [0.8, 0.5, -0.1, 0.0, 0.15, 0.03],
        ],
        dtype=np.float32,
    )
    tubes_clean[3, [1, 3, 5], 6] = 1.0

    tubes_dirty = tubes_clean.copy()
    garbage_vals = [1.0e6, -1.0e6, float("nan"), float("inf"), float("-inf"), 9.9e5]
    for b in range(4):
        inv = np.flatnonzero(tubes_dirty[b, :, 6] <= 0.5)
        for j, slot in enumerate(inv):
            tubes_dirty[b, slot, :6] = np.float32(garbage_vals[(b + j) % len(garbage_vals)])

    obs_t = torch.from_numpy(obs_np)
    path_t = torch.from_numpy(path_np)
    tc_t = torch.from_numpy(tubes_clean)
    td_t = torch.from_numpy(tubes_dirty)

    out_c_t = model(obs_t, path_t, tc_t)
    out_d_t = model(obs_t, path_t, td_t)
    assert torch.isfinite(out_c_t).all()
    assert torch.equal(out_c_t, out_d_t)

    # Pure NumPy batched & single-sample fast paths match cleanly with exact 0.0 diff.
    out_c_np = np_sampler.forward_raw(obs_np, path_np, tubes_clean)
    out_d_np = np_sampler.forward_raw(obs_np, path_np, tubes_dirty)
    assert np.all(np.isfinite(out_c_np))
    np.testing.assert_array_equal(out_c_np, out_d_np)
    for b in range(4):
        np.testing.assert_array_equal(
            np_sampler.forward_raw(obs_np[b], path_np[b], tubes_clean[b]),
            np_sampler.forward_raw(obs_np[b], path_np[b], tubes_dirty[b]),
        )

    # Exact 0.0 gradient on all invalid slots (even containing nan/±inf/±1e6), nonzero on valid.
    td_req = td_t.clone().detach().requires_grad_(True)
    model(obs_t, path_t, td_req).sum().backward()
    assert td_req.grad is not None
    assert torch.isfinite(td_req.grad).all()
    inv_mask = td_t[..., 6] <= 0.5
    assert torch.equal(td_req.grad[inv_mask, :6], torch.zeros_like(td_req.grad[inv_mask, :6]))
    assert td_req.grad[0].abs().max().item() == 0.0
    assert td_req.grad[1, 0, :6].abs().max().item() > 0.0
    assert td_req.grad[2, :2, :6].abs().max().item() > 0.0
    assert td_req.grad[3, [1, 3, 5], :6].abs().max().item() > 0.0

    # Changing a valid obstacle slot DOES change the output.
    tubes_moved = tubes_clean.copy()
    tubes_moved[2, 0, 0] += 0.65
    assert not torch.allclose(model(obs_t, path_t, torch.from_numpy(tubes_moved)), out_c_t)

    # Obstacle slot permutation invariance (both PyTorch and NumPy).
    perm = [4, 1, 5, 0, 3, 2]
    out_perm_t = model(obs_t, path_t, tc_t[:, perm, :])
    torch.testing.assert_close(out_perm_t, out_c_t, atol=1e-6, rtol=0.0)
    out_perm_np = np_sampler.forward_raw(obs_np, path_np, tubes_clean[:, perm, :])
    np.testing.assert_allclose(out_perm_np, out_c_np, atol=1e-6, rtol=0.0)


def test_xi_contact_augmentation_train_only_and_dropout_behavior() -> None:
    """xi_hat[0:6] noise & modality dropout run only in train(), leaving obs[:34] untouched."""
    torch.manual_seed(30)
    cfg = FootstepSamplerNetCfg(xi_noise_std=0.20, xi_dropout_prob=0.50, dropout=0.0)
    model = FootstepSamplerNet(cfg)
    obs = torch.from_numpy(_make_sampler_obs_np(64, use_contact_xi=True, seed=31))
    path_np, tubes_np = _make_random_path_and_tubes_np(64, seed=32)
    path, tubes = torch.from_numpy(path_np), torch.from_numpy(tubes_np)

    # augment_xi strictly preserves obs[..., :34] and changes [34:40].
    gen = torch.Generator().manual_seed(33)
    aug = model.augment_xi(obs, generator=gen)
    assert torch.equal(aug[:, :34], obs[:, :34])
    assert not torch.allclose(aug[:, 34:40], obs[:, 34:40])
    dropped = (aug[:, 34:40] == 0.0).all(dim=-1)
    assert dropped.any() and (~dropped).any()

    # xi_dropout_prob=1.0 zeros the entire 6-D xi slice while preserving obs[:34].
    m_drop_all = FootstepSamplerNet(
        FootstepSamplerNetCfg(xi_noise_std=0.15, xi_dropout_prob=1.0)
    ).train()
    aug_zero = m_drop_all.augment_xi(obs)
    assert torch.equal(aug_zero[:, :34], obs[:, :34])
    assert torch.equal(aug_zero[:, 34:40], torch.zeros(64, 6))
    obs_zero_xi = obs.clone()
    obs_zero_xi[:, 34:40] = 0.0
    assert torch.equal(
        m_drop_all(obs, path, tubes),
        m_drop_all(obs_zero_xi, path, tubes, apply_xi_aug=False),
    )

    # train() forward is stochastic across repeated calls; eval() forward is exact 0.0 diff.
    model.train()
    y_tr_1 = model(obs, path, tubes)
    y_tr_2 = model(obs, path, tubes)
    assert not torch.allclose(y_tr_1, y_tr_2)

    model.eval()
    y_ev_1 = model(obs, path, tubes)
    y_ev_2 = model(obs, path, tubes)
    assert torch.equal(y_ev_1, y_ev_2)

    # predict() disables xi augmentation even if model is currently in train() mode.
    model.train()
    p1 = model.predict(obs, path, tubes)
    p2 = model.predict(obs, path, tubes)
    assert torch.equal(p1.raw_output, y_ev_1)
    assert torch.equal(p1.raw_output, p2.raw_output)


def test_fit_obs_normalizer_constant_columns_and_serialization(tmp_path: Path) -> None:
    """fit_obs_normalizer maps constant columns (std < 1e-6) to std == 1.0 and serializes cleanly."""
    torch.manual_seed(40)
    model = FootstepSamplerNet().eval()
    obs = _make_sampler_obs_np(48, mode=MODE_LEFT_SWING, use_contact_xi=True, seed=41)
    # Columns 0 (=1.0), 1 (=0.0), 2 (=0.0), 21 (=0.757), 30 (=-1.0), 35 (constant custom)
    obs[:, 35] = 0.42
    mean, std = model.fit_obs_normalizer(obs)

    assert bool(model.normalizer_fitted.item()) is True
    assert torch.isfinite(mean).all() and torch.isfinite(std).all()
    for col in (0, 1, 2, 21, 30, 35):
        assert std[col].item() == pytest.approx(1.0, abs=0.0)

    # state_dict roundtrip
    sd = model.state_dict()
    assert "obs_mean" in sd and "obs_std" in sd and "normalizer_fitted" in sd

    # Checkpoint roundtrip
    ckpt = tmp_path / "norm_ckpt.pt"
    model.save_checkpoint(ckpt)
    restored = FootstepSamplerNet.from_checkpoint(ckpt)
    assert torch.equal(restored.obs_mean, model.obs_mean)
    assert torch.equal(restored.obs_std, model.obs_std)
    assert bool(restored.normalizer_fitted.item()) is True

    # NumPy .npz & ONNX export preserve constant-column normalizer identically.
    npz_path = tmp_path / "norm_np.npz"
    np_s, np_diff = export_footstep_sampler_numpy(model, npz_path, verify=True, atol=1e-5)
    assert np_diff < 1e-5
    np.testing.assert_array_equal(np_s.obs_mean, model.obs_mean.numpy())
    np.testing.assert_array_equal(np_s.obs_std, model.obs_std.numpy())

    onnx_path = tmp_path / "norm.onnx"
    info = export_footstep_sampler_onnx(model, onnx_path, verify=False)
    assert info["ir_version"] <= 9
    obs_chk = _make_sampler_obs_np(2, use_contact_xi=True, seed=42)
    path_chk, tubes_chk = _make_random_path_and_tubes_np(2, seed=43)
    with torch.no_grad():
        ref_chk = model.forward_raw(
            torch.from_numpy(obs_chk), torch.from_numpy(path_chk), torch.from_numpy(tubes_chk)
        ).numpy()
    got_chk, _ = run_onnx_footstep_sampler(onnx_path, obs_chk, path_chk, tubes_chk)
    assert float(np.max(np.abs(got_chk - ref_chk))) < 1e-5


# ---------------------------------------------------------------------------
# 3. Output Head Squashing, T_k Quantization, Monotone Stop & Swing Alternation
# ---------------------------------------------------------------------------


def test_pretanh_squashing_bounds_and_roundtrip() -> None:
    """tanh squashing stays inside planner/types.py bounds for z=±100 and round-trips via atanh."""
    z_huge = np.array(
        [
            [-100.0, -100.0, -100.0, -100.0],
            [100.0, 100.0, 100.0, 100.0],
            [-100.0, 100.0, -100.0, 100.0],
            [100.0, -100.0, 100.0, -100.0],
        ],
        dtype=np.float32,
    )
    for sy in (1.0, -1.0):
        phys_np = pretanh_to_physical_np(z_huge, sign_y=sy)
        phys_th = pretanh_to_physical_torch(torch.from_numpy(z_huge), sign_y=sy).numpy()
        np.testing.assert_allclose(phys_np, phys_th, atol=1e-7, rtol=0.0)
        assert np.all(phys_np[:, 0] >= -G1_MAX_DX_BWD - 1e-7)
        assert np.all(phys_np[:, 0] <= G1_MAX_DX_FWD + 1e-7)
        assert np.all(sy * phys_np[:, 1] >= G1_MIN_LATERAL_Y - 1e-7)
        assert np.all(sy * phys_np[:, 1] <= G1_MAX_LATERAL_Y + 1e-7)
        assert np.all(sy * phys_np[:, 2] >= -G1_MAX_DPSI_INWARD - 1e-7)
        assert np.all(sy * phys_np[:, 2] <= G1_MAX_DPSI_OUTWARD + 1e-7)
        assert np.all(phys_np[:, 3] >= G1_STEP_T_MIN - 1e-7)
        assert np.all(phys_np[:, 3] <= G1_STEP_T_MAX + 1e-7)

    # Interior round-trip accuracy (physical -> pre-tanh -> physical).
    rng = np.random.default_rng(50)
    lo = np.asarray(SAMPLER_CONT_LOWER, dtype=np.float32) + 1e-3
    hi = np.asarray(SAMPLER_CONT_UPPER, dtype=np.float32) - 1e-3
    signed = rng.uniform(lo, hi, size=(128, 4)).astype(np.float32)
    sy_arr = np.where(rng.random(128) > 0.5, 1.0, -1.0).astype(np.float32)
    phys = signed.copy()
    phys[:, 1] *= sy_arr
    phys[:, 2] *= sy_arr

    z_np = physical_to_pretanh_np(phys, sign_y=sy_arr)
    rec_np = pretanh_to_physical_np(z_np, sign_y=sy_arr)
    np.testing.assert_allclose(rec_np, phys, atol=1e-5, rtol=0.0)

    z_th = physical_to_pretanh_torch(torch.from_numpy(phys), sign_y=torch.from_numpy(sy_arr))
    rec_th = pretanh_to_physical_torch(z_th, sign_y=torch.from_numpy(sy_arr))
    np.testing.assert_allclose(rec_th.numpy(), phys, atol=1e-5, rtol=0.0)
    np.testing.assert_allclose(z_th.numpy(), z_np, atol=1e-6, rtol=0.0)


def test_step_duration_quantization_exact_20ms_ticks() -> None:
    """quantize_step_duration_{np,torch} maps onto exact 0.02 s integer ticks {15..27}."""
    vals = np.linspace(0.10, 0.80, 351, dtype=np.float32)
    q_np = quantize_step_duration_np(vals)
    q_th = quantize_step_duration_torch(torch.from_numpy(vals)).numpy()
    np.testing.assert_array_equal(q_np, q_th)

    ticks_f = q_np.astype(np.float64) / SAMPLER_STEP_DT
    ticks_i = np.rint(ticks_f).astype(np.int64)
    np.testing.assert_allclose(ticks_f, ticks_i, atol=1e-5, rtol=0.0)
    assert int(ticks_i.min()) == SAMPLER_T_TICK_MIN == 15
    assert int(ticks_i.max()) == SAMPLER_T_TICK_MAX == 27
    assert set(ticks_i.tolist()) == set(range(15, 28))
    assert float(q_np.min()) == pytest.approx(0.30, abs=1e-6)
    assert float(q_np.max()) == pytest.approx(0.54, abs=1e-6)
    # 0.55 s clamps down to tick 27 (0.54 s).
    assert float(quantize_step_duration_np(0.55)) == pytest.approx(0.54, abs=1e-6)


def test_monotone_stop_flags_and_canonical_ds_hold() -> None:
    """Once stop_flag_k == 1, all j > k are 1 and hold canonical DS (0, sign_y_j*0.24, 0, 0.30)."""
    obs = _make_sampler_obs_np(2, mode=[MODE_LEFT_SWING, MODE_RIGHT_SWING], phi=0.20, seed=60)
    raw = np.zeros((2, SAMPLER_RAW_OUTPUT_DIM), dtype=np.float32)
    # Non-zero continuous means so canonical hold visibly overwrites tail steps.
    raw[:, 3:99] = 0.8
    # Set stop_logits (slice 99:111 -> shape (2, 3, 4)):
    #   mode 0: [1, 0, 0, 0] -> expects [1, 1, 1, 1] (k=1,2,3 held)
    #   mode 1: [0, 1, 0, 0] -> expects [0, 1, 1, 1] (k=2,3 held)
    #   mode 2: [0, 0, 1, 0] -> expects [0, 0, 1, 1] (k=3 held)
    stop_l = np.full((2, 3, 4), -10.0, dtype=np.float32)
    stop_l[:, 0, 0] = 10.0
    stop_l[:, 1, 1] = 10.0
    stop_l[:, 2, 2] = 10.0
    raw[:, 99:111] = stop_l.reshape(2, 12)

    dec_np = decode_sampler_output_np(raw, obs, quantize_duration=True, project_kinematics=True)
    dec_th = decode_sampler_output_torch(
        torch.from_numpy(raw), torch.from_numpy(obs), quantize_duration=True, project_kinematics=True
    )
    np.testing.assert_allclose(dec_np.steps_se2, dec_th.steps_se2.numpy(), atol=1e-6, rtol=0.0)
    np.testing.assert_array_equal(dec_np.stop_flags, dec_th.stop_flags.numpy())

    expected_stops = np.array(
        [[1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1]], dtype=np.float32
    )
    for b in range(2):
        np.testing.assert_array_equal(dec_np.stop_flags[b], expected_stops)
        for m_idx in range(3):
            first_stop = m_idx
            # Step k == first_stop itself is NOT overwritten by hold (it is the closing step).
            assert abs(float(dec_np.steps_raw[b, m_idx, first_stop, 0])) > 0.05
            for j in range(first_stop + 1, 4):
                sy_j = float(dec_np.sign_y[b, j])
                assert float(dec_np.stop_flags[b, m_idx, j]) == 1.0
                assert float(dec_np.steps_raw[b, m_idx, j, 0]) == pytest.approx(0.0, abs=0.0)
                assert float(dec_np.steps_raw[b, m_idx, j, 1]) == pytest.approx(
                    sy_j * G1_NOMINAL_STANCE_WIDTH, abs=1e-7
                )
                assert float(dec_np.steps_raw[b, m_idx, j, 2]) == pytest.approx(0.0, abs=0.0)
                assert float(dec_np.steps_raw[b, m_idx, j, 3]) == pytest.approx(
                    G1_STEP_T_MIN, abs=1e-7
                )
                assert float(dec_np.steps_se2[b, m_idx, j, 2]) == pytest.approx(1.0, abs=0.0)
                assert float(dec_np.steps_se2[b, m_idx, j, 3]) == pytest.approx(0.0, abs=0.0)


def test_first_swing_logit_ds_stop_vs_swing_alternation() -> None:
    """DS-stop honors first_swing_logit (>0 L, <0 R); swing modes strictly ignore ±50 logit."""
    left_sched = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
    right_sched = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float32)

    for mode_val, logit_val, expected_sched, expected_is_left in (
        (MODE_DS_STOP, 5.0, left_sched, True),
        (MODE_DS_STOP, -5.0, right_sched, False),
        (MODE_LEFT_SWING, -50.0, left_sched, True),
        (MODE_LEFT_SWING, 50.0, left_sched, True),
        (MODE_RIGHT_SWING, 50.0, right_sched, False),
        (MODE_RIGHT_SWING, -50.0, right_sched, False),
    ):
        obs = _make_sampler_obs_np(1, mode=mode_val, phi=0.2, seed=70)
        raw = np.zeros((1, SAMPLER_RAW_OUTPUT_DIM), dtype=np.float32)
        raw[0, 111] = logit_val

        dec_np = decode_sampler_output_np(raw, obs)
        dec_th = decode_sampler_output_torch(torch.from_numpy(raw), torch.from_numpy(obs))

        assert bool(dec_np.first_swing_is_left[0]) is expected_is_left
        assert bool(dec_th.first_swing_is_left[0].item()) is expected_is_left
        np.testing.assert_array_equal(dec_np.sign_y[0], expected_sched)
        np.testing.assert_array_equal(dec_th.sign_y[0].numpy(), expected_sched)
        # Resulting decoded dy signs match schedule strictly across all 3 modes & 4 steps.
        assert np.all(np.sign(dec_np.steps_raw[0, :, :, 1]) == expected_sched[None, :])
        assert np.all(np.sign(dec_th.steps_raw[0, :, :, 1].numpy()) == expected_sched[None, :])

    # Direct schedule helper parity check.
    modes_t = torch.tensor([MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP, MODE_DS_STOP])
    fs_t = torch.tensor([False, True, True, False])
    np.testing.assert_array_equal(
        compute_swing_sign_schedule_np(modes_t.numpy(), fs_t.numpy()),
        compute_swing_sign_schedule_torch(modes_t, fs_t).numpy(),
    )


# ---------------------------------------------------------------------------
# 4. phi > 0.65 Hard Lock of u_1 (100% Zero Drift)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phi_val", [0.651, 0.70, 0.85, 0.98])
@pytest.mark.parametrize("mode_val", [MODE_LEFT_SWING, MODE_RIGHT_SWING])
@pytest.mark.parametrize("active_stop1", [0.0, 1.0])
@pytest.mark.parametrize("quantize_dur", [True, False])
def test_u1_hard_lock_above_065_exact_zero_drift_np_and_torch(
    phi_val: float,
    mode_val: int,
    active_stop1: float,
    quantize_dur: bool,
) -> None:
    """phi > 0.65 locks (dx_1, dy_1, cos/sin dpsi_1, T_1, stop_1) with exact 0.0 drift."""
    sy = 1.0 if mode_val == MODE_LEFT_SWING else -1.0
    dpsi_act = sy * 0.17
    act_u1 = np.array(
        [0.23, sy * 0.27, 0.015, math.cos(dpsi_act), math.sin(dpsi_act)], dtype=np.float32
    )
    act_t1 = np.float32(0.43)  # deliberately off the 0.02 s quantization grid!

    obs = _make_sampler_obs_np(
        1,
        mode=mode_val,
        phi=phi_val,
        active_t1=float(act_t1),
        active_u1=act_u1,
        seed=80,
    )
    # Wild raw logits trying to move u_1 away and flip stop_1 opposite of active_stop1.
    rng = np.random.default_rng(81)
    raw = (rng.standard_normal((1, SAMPLER_RAW_OUTPUT_DIM)) * 4.0).astype(np.float32)
    raw[:, 99:111] = -20.0 if active_stop1 >= 0.5 else 20.0

    dec_np = decode_sampler_output_np(
        raw,
        obs,
        quantize_duration=quantize_dur,
        project_kinematics=True,
        enforce_u1_lock=True,
        phi=phi_val,
        active_t1=float(act_t1),
        active_stop1=active_stop1,
    )
    dec_th = decode_sampler_output_torch(
        torch.from_numpy(raw),
        torch.from_numpy(obs),
        quantize_duration=quantize_dur,
        project_kinematics=True,
        enforce_u1_lock=True,
        phi=phi_val,
        active_t1=float(act_t1),
        active_stop1=active_stop1,
    )

    assert bool(dec_np.u1_locked[0]) is True
    assert bool(dec_th.u1_locked[0].item()) is True

    for label, se2 in (("np", dec_np.steps_se2[0]), ("torch", dec_th.steps_se2[0].numpy())):
        for m_idx in range(SAMPLER_NUM_MODES):
            assert float(se2[m_idx, 0, 0]) == float(act_u1[0]), f"{label} dx1 drift"
            assert float(se2[m_idx, 0, 1]) == float(act_u1[1]), f"{label} dy1 drift"
            assert float(se2[m_idx, 0, 2]) == float(act_u1[3]), f"{label} cos1 drift"
            assert float(se2[m_idx, 0, 3]) == float(act_u1[4]), f"{label} sin1 drift"
            assert float(se2[m_idx, 0, 4]) == float(act_t1), f"{label} T1 drift"
            assert float(se2[m_idx, 0, 5]) == float(active_stop1), f"{label} stop1 drift"
            if active_stop1 >= 0.5:
                for k in range(1, SAMPLER_HORIZON_STEPS):
                    sy_k = float(dec_np.sign_y[0, k])
                    assert float(se2[m_idx, k, 0]) == 0.0
                    assert float(se2[m_idx, k, 1]) == pytest.approx(
                        sy_k * G1_NOMINAL_STANCE_WIDTH, abs=1e-7
                    )
                    assert float(se2[m_idx, k, 4]) == pytest.approx(G1_STEP_T_MIN, abs=1e-7)
                    assert float(se2[m_idx, k, 5]) == 1.0


def test_u1_unlocked_at_or_below_065_and_path_obs_still_update_tail() -> None:
    """When phi > 0.65, changing path/obs updates u_2..u_4 while u_1 stays exact 0.0 drift; phi <= 0.65 unlocks."""
    torch.manual_seed(90)
    model = FootstepSamplerNet().eval()
    np_sampler = model.to_numpy()

    act_u1 = np.array([0.19, 0.26, 0.0, math.cos(0.11), math.sin(0.11)], dtype=np.float32)
    obs_locked = _make_sampler_obs_np(
        1, mode=MODE_LEFT_SWING, phi=0.82, active_t1=0.43, active_u1=act_u1, seed=91
    )
    path_a, tubes_a = _make_random_path_and_tubes_np(1, num_valid_obs=2, seed=92)
    path_b, tubes_b = _make_random_path_and_tubes_np(1, num_valid_obs=4, seed=93)
    path_b *= 2.0

    # Ensure stop logits bias negative so u_2..u_4 aren't held stopped.
    with torch.no_grad():
        last_lin = model.trunk_linear_layers()[-1]
        last_lin.bias[99:111].fill_(-6.0)
    np_sampler = model.to_numpy()

    pa_t = model.predict(
        torch.from_numpy(obs_locked),
        torch.from_numpy(path_a),
        torch.from_numpy(tubes_a),
        active_t1=0.43,
        active_stop1=0.0,
    )
    pb_t = model.predict(
        torch.from_numpy(obs_locked),
        torch.from_numpy(path_b),
        torch.from_numpy(tubes_b),
        active_t1=0.43,
        active_stop1=0.0,
    )
    assert bool(pa_t.u1_locked[0].item()) and bool(pb_t.u1_locked[0].item())
    assert torch.equal(pa_t.steps_se2[:, :, 0, :], pb_t.steps_se2[:, :, 0, :])
    assert not torch.allclose(pa_t.steps_se2[:, :, 1:, :4], pb_t.steps_se2[:, :, 1:, :4])

    pa_n = np_sampler.predict(obs_locked, path_a, tubes_a, active_t1=0.43, active_stop1=0.0)
    pb_n = np_sampler.predict(obs_locked, path_b, tubes_b, active_t1=0.43, active_stop1=0.0)
    assert bool(pa_n.u1_locked[0]) and bool(pb_n.u1_locked[0])
    np.testing.assert_array_equal(pa_n.steps_se2[:, :, 0, :], pb_n.steps_se2[:, :, 0, :])
    assert not np.allclose(pa_n.steps_se2[:, :, 1:, :4], pb_n.steps_se2[:, :, 1:, :4])

    # Unlocked for phi in {0.0, 0.30, 0.65} and for MODE_DS_STOP (phi=1.0).
    for mode_v, phi_v in (
        (MODE_LEFT_SWING, 0.0),
        (MODE_LEFT_SWING, 0.30),
        (MODE_RIGHT_SWING, 0.65),
        (MODE_DS_STOP, 1.0),
    ):
        obs_u = _make_sampler_obs_np(1, mode=mode_v, phi=phi_v, active_u1=act_u1, seed=94)
        da = model.predict(
            torch.from_numpy(obs_u), torch.from_numpy(path_a), torch.from_numpy(tubes_a), phi=phi_v
        )
        db = model.predict(
            torch.from_numpy(obs_u), torch.from_numpy(path_b), torch.from_numpy(tubes_b), phi=phi_v
        )
        assert bool(da.u1_locked[0].item()) is False
        assert bool(np_sampler.predict(obs_u, path_a, tubes_a, phi=phi_v).u1_locked[0]) is False
        assert not torch.allclose(da.steps_se2[:, :, 0, :4], db.steps_se2[:, :, 0, :4])


# ---------------------------------------------------------------------------
# 5. Bidirectional 0.15 m Anti-Crossover + 1.35 Ellipsoid Projection & 17-D g_step
# ---------------------------------------------------------------------------


def test_kinematics_projection_fuzz_2000_np_torch_and_clamp_parity() -> None:
    """2,000 random extreme steps + diagonal traps: 100% legal, NP==PT exact, matches clamp_u1."""
    rng = np.random.default_rng(100)
    n_rand = 2000
    dx_r = rng.uniform(-1.2, 1.2, size=n_rand)
    dy_r = rng.uniform(-1.0, 1.0, size=n_rand)
    dpsi_r = rng.uniform(-math.pi, math.pi, size=n_rand)
    sy_r = np.where(rng.random(n_rand) > 0.5, 1.0, -1.0)

    # Known diagonal reverse-crossover & ellipsoid corner traps (both L and R swing).
    traps = np.array(
        [
            [0.38, 0.15, 0.45, 1.0],
            [0.38, -0.15, -0.45, -1.0],
            [-0.22, 0.15, -0.22, 1.0],
            [-0.22, -0.15, 0.22, -1.0],
            [0.38, 0.36, 0.45, 1.0],
            [-0.22, 0.36, -0.22, 1.0],
            [0.38, 0.15, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dx = np.concatenate([dx_r, traps[:, 0]])
    dy = np.concatenate([dy_r, traps[:, 1]])
    dpsi = np.concatenate([dpsi_r, traps[:, 2]])
    sy = np.concatenate([sy_r, traps[:, 3]])

    px_n, py_n, pyaw_n = project_steps_kinematics_np(dx, dy, dpsi, sy)
    px_t, py_t, pyaw_t = project_steps_kinematics_torch(
        torch.from_numpy(dx.astype(np.float32)),
        torch.from_numpy(dy.astype(np.float32)),
        torch.from_numpy(dpsi.astype(np.float32)),
        torch.from_numpy(sy.astype(np.float32)),
    )
    # Exact parity when given identical float32 inputs.
    px_n32, py_n32, pyaw_n32 = project_steps_kinematics_np(
        dx.astype(np.float32), dy.astype(np.float32), dpsi.astype(np.float32), sy.astype(np.float32)
    )
    np.testing.assert_array_equal(px_n32, px_t.numpy())
    np.testing.assert_array_equal(py_n32, py_t.numpy())
    np.testing.assert_array_equal(pyaw_n32, pyaw_t.numpy())

    # 100% pass check_step_kinematics_batch_np (bidirectional 0.15 m + asymmetric yaw + 1.35 ell).
    legal = check_step_kinematics_batch_np(px_n, py_n, pyaw_n, sy)
    assert bool(np.all(legal)), f"{int(np.sum(~legal))} projected steps failed kinematics!"
    # Explicit reverse F_land >= 0.15 and ellipsoid <= 1.35 check.
    lat_rev = np.cos(pyaw_n) * (sy * py_n) - (sy * np.sin(pyaw_n)) * px_n
    assert float(lat_rev.min()) >= G1_MIN_ANTI_CROSSOVER_Y - 1e-6
    dx_lim = np.where(px_n >= 0.0, G1_MAX_DX_FWD, G1_MAX_DX_BWD)
    ell = (px_n / dx_lim) ** 2 + ((sy * py_n - G1_NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (pyaw_n / 0.52) ** 2
    assert float(ell.max()) <= G1_ELLIPSOID_LIMIT + 1e-6

    # Parity with planner.types.clamp_u1_local_np across a 200-sample subset + all traps.
    check_idxs = list(range(200)) + list(range(n_rand, n_rand + len(traps)))
    for i in check_idxs:
        m_i = MODE_LEFT_SWING if sy[i] > 0.0 else MODE_RIGHT_SWING
        c_pos, c_yaw = clamp_u1_local_np(m_i, np.array([dx[i], dy[i], 0.0]), float(dpsi[i]))
        assert abs(float(px_n[i]) - float(c_pos[0])) < 1e-5
        assert abs(float(py_n[i]) - float(c_pos[1])) < 1e-5
        assert abs(float(wrap_to_pi_np(float(pyaw_n[i]) - float(c_yaw)))) < 1e-5


def test_projection_adversarial_ellipsoid_boundary_fp32_roundtrip() -> None:
    """Adversarial steps on ell = 1.35 - 1e-8 pass zero-tolerance kinematics after fp32 roundtrip."""
    rng = np.random.default_rng(2026)
    dx_parts: list[np.ndarray] = []
    dy_parts: list[np.ndarray] = []
    yaw_parts: list[np.ndarray] = []
    sy_parts: list[np.ndarray] = []

    for n_draw, ell_target in ((16000, G1_ELLIPSOID_LIMIT - 1.0e-8), (4000, G1_ELLIPSOID_LIMIT)):
        sy_c = np.where(rng.random(n_draw) > 0.5, 1.0, -1.0)
        u_dir = rng.standard_normal((n_draw, 3))
        u_dir /= np.linalg.norm(u_dir, axis=1, keepdims=True)
        u_pts = u_dir * math.sqrt(ell_target)
        dx_lim = np.where(u_pts[:, 0] >= 0.0, G1_MAX_DX_FWD, G1_MAX_DX_BWD)
        dx_c = u_pts[:, 0] * dx_lim
        dy_out = G1_NOMINAL_STANCE_WIDTH + u_pts[:, 1] * 0.16
        yaw_c = u_pts[:, 2] * 0.52
        in_box = (
            (dx_c >= -G1_MAX_DX_BWD)
            & (dx_c <= G1_MAX_DX_FWD)
            & (dy_out >= G1_MIN_LATERAL_Y)
            & (dy_out <= G1_MAX_LATERAL_Y)
            & (sy_c * yaw_c >= -G1_MAX_DPSI_INWARD)
            & (sy_c * yaw_c <= G1_MAX_DPSI_OUTWARD)
            & ((np.cos(yaw_c) * dy_out - sy_c * np.sin(yaw_c) * dx_c) >= 0.151)
        )
        dx_parts.append(dx_c[in_box])
        dy_parts.append((sy_c * dy_out)[in_box])
        yaw_parts.append(yaw_c[in_box])
        sy_parts.append(sy_c[in_box])

    dx64 = np.concatenate(dx_parts)
    dy64 = np.concatenate(dy_parts)
    yaw64 = np.concatenate(yaw_parts)
    sy64 = np.concatenate(sy_parts)
    assert dx64.shape[0] >= 1000

    # 1) float64 inputs projected to float32 (NumPy & PyTorch) + cos/sin -> atan2 roundtrip.
    px64_n, py64_n, pw64_n = project_steps_kinematics_np(dx64, dy64, yaw64, sy64)
    px64_t, py64_t, pw64_t = project_steps_kinematics_torch(
        torch.from_numpy(dx64),
        torch.from_numpy(dy64),
        torch.from_numpy(yaw64),
        torch.from_numpy(sy64),
    )
    px64_t32 = px64_t.to(torch.float32).numpy()
    py64_t32 = py64_t.to(torch.float32).numpy()
    pw64_t32 = pw64_t.to(torch.float32).numpy()
    np.testing.assert_allclose(px64_n, px64_t32, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(py64_n, py64_t32, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(pw64_n, pw64_t32, atol=1e-6, rtol=0.0)

    for tag, px, py, pw in (
        ("np f64", px64_n, py64_n, pw64_n),
        ("torch f64", px64_t32, py64_t32, pw64_t32),
    ):
        ok = check_step_kinematics_batch_np(px, py, pw, sy64)
        assert bool(np.all(ok)), f"{tag} boundary failures: {int(np.sum(~ok))}/{dx64.shape[0]}"
        pw_rt = np.arctan2(np.sin(pw), np.cos(pw)).astype(np.float32)
        ok_rt = check_step_kinematics_batch_np(px, py, pw_rt, sy64)
        assert bool(np.all(ok_rt)), (
            f"{tag} cos/sin->atan2 boundary failures: {int(np.sum(~ok_rt))}/{dx64.shape[0]}"
        )

    # 2) float32 inputs projected in NumPy & PyTorch + cos/sin -> atan2 roundtrip.
    dx32 = dx64.astype(np.float32)
    dy32 = dy64.astype(np.float32)
    yaw32 = yaw64.astype(np.float32)
    sy32 = sy64.astype(np.float32)
    px32_n, py32_n, pw32_n = project_steps_kinematics_np(dx32, dy32, yaw32, sy32)
    px32_t, py32_t, pw32_t = project_steps_kinematics_torch(
        torch.from_numpy(dx32),
        torch.from_numpy(dy32),
        torch.from_numpy(yaw32),
        torch.from_numpy(sy32),
    )
    px32_tn, py32_tn, pw32_tn = px32_t.numpy(), py32_t.numpy(), pw32_t.numpy()
    np.testing.assert_allclose(px32_n, px32_tn, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(py32_n, py32_tn, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(pw32_n, pw32_tn, atol=1e-6, rtol=0.0)

    for tag, px, py, pw in (
        ("np f32", px32_n, py32_n, pw32_n),
        ("torch f32", px32_tn, py32_tn, pw32_tn),
    ):
        ok = check_step_kinematics_batch_np(px, py, pw, sy32)
        assert bool(np.all(ok)), f"{tag} boundary failures: {int(np.sum(~ok))}/{dx32.shape[0]}"
        pw_rt = np.arctan2(np.sin(pw), np.cos(pw)).astype(np.float32)
        ok_rt = check_step_kinematics_batch_np(px, py, pw_rt, sy32)
        assert bool(np.all(ok_rt)), (
            f"{tag} cos/sin->atan2 boundary failures: {int(np.sum(~ok_rt))}/{dx32.shape[0]}"
        )

    # 3) Stay within < 1e-5 of clamp_u1_local_np on the boundary shell.
    for i in range(100):
        m_i = MODE_LEFT_SWING if sy64[i] > 0.0 else MODE_RIGHT_SWING
        c_pos, c_yaw = clamp_u1_local_np(m_i, np.array([dx64[i], dy64[i], 0.0]), float(yaw64[i]))
        assert abs(float(px64_n[i]) - float(c_pos[0])) < 1e-5
        assert abs(float(py64_n[i]) - float(c_pos[1])) < 1e-5
        assert abs(float(wrap_to_pi_np(float(pw64_n[i]) - float(c_yaw)))) < 1e-5


def test_encode_sampler_mode_to_g_step_17d_parity_and_roundtrip() -> None:
    """encode_sampler_mode_to_g_step_{np,torch} matches canonical 17-D g_step encoders & round-trips."""
    from supermimic.envs.footstep_sampler import encode_g_step_torch

    assert FOOTSTEP_CMD_DIM == 17

    modes = np.array(
        [MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_LEFT_SWING, MODE_DS_STOP, MODE_DS_STOP],
        dtype=np.int64,
    )
    phis = np.array([0.0, 0.35, 0.80, 1.0, 1.0], dtype=np.float32)
    act_u1 = np.array(
        [
            [0.20, 0.24, 0.0, 1.0, 0.0],
            [0.16, -0.22, 0.0, math.cos(-0.10), math.sin(-0.10)],
            [0.22, 0.26, 0.02, math.cos(0.12), math.sin(0.12)],
            [0.0, -0.24, 0.0, 1.0, 0.0],
            [0.0, -0.24, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    obs = _make_sampler_obs_np(5, mode=modes, phi=phis, active_t1=0.42, active_u1=act_u1, seed=110)

    rng = np.random.default_rng(111)
    raw = (rng.standard_normal((5, SAMPLER_RAW_OUTPUT_DIM)) * 0.5).astype(np.float32)
    raw[:, 99:111] = -4.0  # keep moving unless overridden
    raw[3, 111] = 4.0  # DS-stop exit LEFT
    raw[4, 111] = -4.0  # DS-stop exit RIGHT

    dec_np = decode_sampler_output_np(raw, obs, phi=phis, active_t1=0.42, active_stop1=0.0)
    dec_th = decode_sampler_output_torch(
        torch.from_numpy(raw),
        torch.from_numpy(obs),
        phi=torch.from_numpy(phis),
        active_t1=0.42,
        active_stop1=0.0,
    )
    mode_idx = np.array([0, 1, 2, 0, 2], dtype=np.int64)

    for exit_ds in (False, True):
        g_np = encode_sampler_mode_to_g_step_np(dec_np, obs, mode_idx=mode_idx, exit_ds=exit_ds)
        g_th = encode_sampler_mode_to_g_step_torch(
            dec_th,
            torch.from_numpy(obs),
            mode_idx=torch.from_numpy(mode_idx),
            exit_ds=exit_ds,
        )
        assert g_np.shape == (5, 17)
        assert tuple(g_th.shape) == (5, 17)
        np.testing.assert_allclose(g_np, g_th.detach().numpy(), atol=1e-5, rtol=0.0)

        # Direct comparison vs encode_g_step_local_np and decode_g_step_np round-trip.
        for i in range(5):
            sel = dec_np.steps_se2[i, mode_idx[i]]
            s1, s2 = sel[0], sel[1]
            dpsi1 = math.atan2(float(s1[3]), float(s1[2]))
            dpsi2 = math.atan2(float(s2[3]), float(s2[2]))
            is_locked = (int(modes[i]) != MODE_DS_STOP) and (float(phis[i]) > G1_RETARGET_PHI_MAX)
            dz1 = float(obs[i, 16]) if is_locked else 0.0
            if int(modes[i]) == MODE_DS_STOP and not exit_ds:
                ref = encode_g_step_local_np(
                    MODE_DS_STOP,
                    np.array([float(s1[0]), float(s1[1]), 0.0]),
                    dpsi1,
                    phi=1.0,
                    T_1=0.0,
                    u2_pos=None,
                    stop_flag_2=1.0,
                    T_rem=0.0,
                    dtype=np.float32,
                )
                np.testing.assert_allclose(g_np[i, 11:17], DS_CANONICAL_U2, atol=1e-5)
            else:
                m_out = (
                    (MODE_LEFT_SWING if bool(dec_np.first_swing_is_left[i]) else MODE_RIGHT_SWING)
                    if int(modes[i]) == MODE_DS_STOP
                    else int(modes[i])
                )
                phi_out = 0.0 if int(modes[i]) == MODE_DS_STOP else float(phis[i])
                trem_out = (
                    float(obs[i, 5]) if is_locked else (1.0 - phi_out) * float(s1[4])
                )
                ref = encode_g_step_local_np(
                    m_out,
                    np.array([float(s1[0]), float(s1[1]), dz1]),
                    dpsi1,
                    phi=phi_out,
                    T_1=float(s1[4]),
                    u2_pos=np.array([float(s2[0]), float(s2[1]), 0.0]),
                    u2_yaw=dpsi2,
                    stop_flag_2=float(s2[5] >= 0.5),
                    T_rem=trem_out,
                    dtype=np.float32,
                )
            np.testing.assert_allclose(g_np[i], ref, atol=1e-6, rtol=0.0)
            decoded = decode_g_step_np(g_np[i])
            assert int(decoded["mode"]) == int(np.argmax(ref[:3]))
            np.testing.assert_allclose(
                np.asarray(decoded["u1_pos_local"], dtype=np.float32),
                np.array([float(s1[0]), float(s1[1]), dz1], dtype=np.float32),
                atol=1e-5,
            )

    # Also cross-check row 0 directly against encode_g_step_torch.
    s1_0 = dec_th.steps_se2[0, 0, 0]
    s2_0 = dec_th.steps_se2[0, 0, 1]
    dp1 = torch.atan2(s1_0[3], s1_0[2])
    dp2 = torch.atan2(s2_0[3], s2_0[2])
    p2_x = s1_0[0] + torch.cos(dp1) * s2_0[0] - torch.sin(dp1) * s2_0[1]
    p2_y = s1_0[1] + torch.sin(dp1) * s2_0[0] + torch.cos(dp1) * s2_0[1]
    direct_th = encode_g_step_torch(
        mode=torch.tensor(MODE_LEFT_SWING),
        p_stance_w=torch.zeros(3),
        psi_stance_w=torch.tensor(0.0),
        p1_w=torch.stack([s1_0[0], s1_0[1], torch.tensor(0.0)]),
        psi1_w=dp1,
        phi=torch.tensor(0.0),
        t_rem=s1_0[4],
        p2_w=torch.stack([p2_x, p2_y, torch.tensor(0.0)]),
        psi2_w=dp1 + dp2,
        stop_flag_2=(s2_0[5] >= 0.5).float(),
    )
    got_0 = encode_sampler_mode_to_g_step_torch(dec_th.steps_se2[0], torch.from_numpy(obs[0]), 0)
    torch.testing.assert_close(got_0, direct_th, atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# 6. Lookahead Target-Pair Adapter & Bilateral Bypass Seeds
# ---------------------------------------------------------------------------


def test_expand_pose_to_foot_pair_rotated_and_width_clamping() -> None:
    """expand_pose_to_foot_pair_np yields exact 0.24 m width and valid hip-roll across rotations."""
    for yaw in (-2.5, -math.pi / 2.0, -0.4, 0.0, 0.75, math.pi / 2.0, 2.8):
        center = np.array([1.2, -0.7], dtype=np.float64)
        p_l, psi_l, p_r, psi_r = expand_pose_to_foot_pair_np(center, yaw, z=0.03)
        assert p_l.shape == (3,) and p_r.shape == (3,)
        assert p_l[2] == pytest.approx(0.03) and p_r[2] == pytest.approx(0.03)
        assert psi_l == pytest.approx(float(wrap_to_pi_np(yaw)), abs=1e-9)
        assert psi_r == pytest.approx(float(wrap_to_pi_np(yaw)), abs=1e-9)
        np.testing.assert_allclose(0.5 * (p_l[:2] + p_r[:2]), center, atol=1e-9)
        assert float(np.linalg.norm(p_l[:2] - p_r[:2])) == pytest.approx(
            G1_NOMINAL_STANCE_WIDTH, abs=1e-9
        )
        # Left foot sits strictly on +left normal of heading yaw.
        left_n = np.array([-math.sin(yaw), math.cos(yaw)])
        assert float(np.dot(p_l[:2] - p_r[:2], left_n)) == pytest.approx(
            G1_NOMINAL_STANCE_WIDTH, abs=1e-9
        )
        assert check_hip_roll_stance_feasible(p_l[:2], psi_l, p_r[:2], psi_r)
        assert check_step_kinematics(
            p_r[0], p_r[1], psi_r, FOOT_RIGHT, p_l[0], p_l[1], psi_l, FOOT_LEFT
        )

    # Too-narrow stance width clamps when clamp_to_feasible=True, raises when False.
    p_lc, _, p_rc, _ = expand_pose_to_foot_pair_np((0.0, 0.0), 0.0, stance_width=0.05)
    assert float(np.linalg.norm(p_lc[:2] - p_rc[:2])) > G1_MIN_ANTI_CROSSOVER_Y
    with pytest.raises(ValueError):
        expand_pose_to_foot_pair_np((0.0, 0.0), 0.0, stance_width=0.05, clamp_to_feasible=False)


def test_extract_lookahead_goal_pair_all_key_path_types() -> None:
    """extract_lookahead_goal_pair_np handles straight, arc, strafe, backward, inplace turn, stop, and offset."""
    # Straight + lateral bypass offset
    wp_str = _make_straight_path_wp(length_m=2.25, y_const=0.0, yaw=0.0, v_ref=0.70)
    g_nom = extract_lookahead_goal_pair_np(wp_str, lookahead_dist_m=1.0)
    assert isinstance(g_nom, LookaheadGoalPair)
    assert g_nom.center_xy[0] == pytest.approx(1.0, abs=0.05)
    assert g_nom.center_xy[1] == pytest.approx(0.0, abs=1e-4)
    assert g_nom.yaw == pytest.approx(0.0, abs=1e-4)
    assert not g_nom.is_stop_goal and not g_nom.is_terminal

    g_lat = extract_lookahead_goal_pair_np(wp_str, lookahead_dist_m=1.0, lateral_offset_m=0.55)
    assert g_lat.center_xy[1] == pytest.approx(0.55, abs=1e-4)

    # Arc turning left (radius 2.0 m)
    theta = np.linspace(0.0, 1.0, 10, dtype=np.float32)
    wp_arc = np.zeros((10, 6), dtype=np.float32)
    wp_arc[:, 0] = 2.0 * np.sin(theta)
    wp_arc[:, 1] = 2.0 * (1.0 - np.cos(theta))
    wp_arc[:, 2] = np.cos(theta)
    wp_arc[:, 3] = np.sin(theta)
    wp_arc[:, 4] = 0.6
    g_arc = extract_lookahead_goal_pair_np(wp_arc, lookahead_dist_m=1.0)
    assert g_arc.center_xy[1] > 0.15 and g_arc.yaw > 0.35

    # Pure lateral strafe (motion along +y, decoupled heading yaw == 0!)
    wp_strafe = np.zeros((10, 6), dtype=np.float32)
    wp_strafe[:, 1] = np.linspace(0.0, 2.0, 10, dtype=np.float32)
    wp_strafe[:, 2] = 1.0  # cos(0) -> facing +x while moving +y
    wp_strafe[:, 4] = 0.45
    g_strafe = extract_lookahead_goal_pair_np(wp_strafe, lookahead_dist_m=0.9)
    assert g_strafe.center_xy[1] == pytest.approx(0.9, abs=0.05)
    assert g_strafe.yaw == pytest.approx(0.0, abs=1e-4)

    # Backward walk (motion along -x, decoupled heading yaw == 0!)
    wp_bwd = np.zeros((10, 6), dtype=np.float32)
    wp_bwd[:, 0] = np.linspace(0.0, -1.8, 10, dtype=np.float32)
    wp_bwd[:, 2] = 1.0
    wp_bwd[:, 4] = 0.40
    g_bwd = extract_lookahead_goal_pair_np(wp_bwd, lookahead_dist_m=0.8)
    assert g_bwd.center_xy[0] == pytest.approx(-0.8, abs=0.05)
    assert g_bwd.yaw == pytest.approx(0.0, abs=1e-4)

    # Stationary in-place turn (xy constant, yaw rotates CCW)
    psi_turn = np.linspace(0.0, 1.2, 10, dtype=np.float32)
    wp_turn = np.zeros((10, 6), dtype=np.float32)
    wp_turn[:, 2] = np.cos(psi_turn)
    wp_turn[:, 3] = np.sin(psi_turn)
    wp_turn[:, 4] = 0.0
    g_turn = extract_lookahead_goal_pair_np(wp_turn, lookahead_dist_m=0.9)
    assert g_turn.is_inplace_turn is True
    assert float(np.linalg.norm(g_turn.center_xy)) < 1e-6
    assert g_turn.yaw > 0.4

    # Terminal closing stop (is_terminal == 1)
    wp_term = _make_straight_path_wp(length_m=1.6, y_const=0.0, v_ref=0.5, terminal_from=4)
    g_term = extract_lookahead_goal_pair_np(wp_term, lookahead_dist_m=1.2)
    assert g_term.is_terminal is True and g_term.is_stop_goal is True
    assert g_term.center_xy[0] == pytest.approx(float(wp_term[4, 0]), abs=1e-4)


def test_blocking_obstacle_detection_and_bilateral_bypass_planning() -> None:
    """Near-field blocking obstacle triggers L/R bypass seeds & valid opposite-side K=4 refs."""
    wp = _make_straight_path_wp(length_m=2.25, y_const=0.12, yaw=0.0, v_ref=0.65)
    obs = DynamicObstacleTube(
        pos_xy=np.array([1.15, 0.12]), vel_xy=np.zeros(2), radius=0.18, sigma_v=0.0
    )

    blocking = detect_blocking_obstacles_np(wp, [obs])
    assert len(blocking) == 1
    assert isinstance(blocking[0], BlockingObstacleInfo)
    assert blocking[0].min_clearance_m < 0.0

    seeds = generate_bypass_goal_pairs_np(wp, [obs])
    seed_homotopies = {s.homotopy for s in seeds}
    assert HOMOTOPY_LEFT in seed_homotopies and HOMOTOPY_RIGHT in seed_homotopies
    left_seed = next(s for s in seeds if s.homotopy == HOMOTOPY_LEFT)
    right_seed = next(s for s in seeds if s.homotopy == HOMOTOPY_RIGHT)
    assert left_seed.lateral_offset_m > 0.0 and right_seed.lateral_offset_m < 0.0

    res = plan_multimodal_path_references_np(
        mode=MODE_LEFT_SWING,
        phi=0.0,
        p_swing_local=np.array([0.0, G1_NOMINAL_STANCE_WIDTH, 0.0]),
        psi_swing_local=0.0,
        xi_dcm_local=np.array([0.06, 0.05]),
        path_waypoints=wp,
        obs_tubes=[obs],
        astar_time_budget_ms=15.0,
        rng=np.random.default_rng(7),
    )
    assert isinstance(res, MultimodalPlanResult)
    assert res.is_blocking_obstacle is True
    assert res.is_bilateral is True

    val_idxs = np.flatnonzero(res.ref_valid > 0)
    h_map = {int(res.ref_homotopy[r]): int(r) for r in val_idxs}
    assert HOMOTOPY_LEFT in h_map and HOMOTOPY_RIGHT in h_map
    r_left, r_right = h_map[HOMOTOPY_LEFT], h_map[HOMOTOPY_RIGHT]
    assert res.per_ref_signed_lateral[r_left] > 0.0
    assert res.per_ref_signed_lateral[r_right] < 0.0

    # Verify both left and right trajectories are 100% check_step_kinematics legal & collision-free.
    sy = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
    for r_idx in (r_left, r_right):
        st = res.ref_steps[r_idx]
        assert np.all(check_step_kinematics_batch_np(st[:, 0], st[:, 1], st[:, 2], sy))
        pts, yaws, _ = _chain_relative_steps_np(st)
        sw_prev = np.array([0.0, G1_NOMINAL_STANCE_WIDTH], dtype=np.float64)
        st_cur = pts[0]
        foot_st = FOOT_RIGHT
        t_cur = 0.0
        for k in range(SAMPLER_HORIZON_STEPS):
            foot_land = FOOT_LEFT if foot_st == FOOT_RIGHT else FOOT_RIGHT
            assert check_step_kinematics(
                float(st_cur[0]),
                float(st_cur[1]),
                float(yaws[k]),
                foot_st,
                float(pts[k + 1, 0]),
                float(pts[k + 1, 1]),
                float(yaws[k + 1]),
                foot_land,
            )
            free, clr = check_dual_envelope_collision(
                float(st_cur[0]),
                float(st_cur[1]),
                float(sw_prev[0]),
                float(sw_prev[1]),
                float(pts[k + 1, 0]),
                float(pts[k + 1, 1]),
                t_cur,
                float(st[k, 3]),
                0.0,
                [obs],
            )
            assert free, f"ref {r_idx} step {k} collides with obstacle (clr={clr:.4f})"
            sw_prev = st_cur
            st_cur = pts[k + 1]
            foot_st = foot_land
            t_cur += float(st[k, 3])


def test_offline_scenario_sampler_families_phases_and_obs_layout() -> None:
    """Offline scenario sampler covers all 8 path families & 4 phase buckets with valid 34-D layout."""
    assert NUM_PATH_FAMILIES == 8 and len(PATH_FAMILY_NAMES) == 8
    assert len(DEFAULT_PATH_FAMILY_WEIGHTS) == 8
    assert sum(DEFAULT_PATH_FAMILY_WEIGHTS) == pytest.approx(1.0, abs=1e-9)
    assert len(PHASE_BUCKET_NAMES) == 4
    assert int(PathFamily.STRAIGHT) == 0 and int(PathFamily.TERMINAL_STOP) == 7

    rng = np.random.default_rng(120)
    seen_families: set[int] = set()
    seen_buckets: set[str] = set()
    for fam in range(NUM_PATH_FAMILIES):
        for bkt in PHASE_BUCKET_NAMES:
            sc = sample_offline_scenario_np(rng, family=fam, phase_bucket=bkt)
            assert isinstance(sc, OfflineScenario)
            assert sc.obs_state.shape == (34,) and sc.obs_state.dtype == np.float32
            assert sc.xi_contact.shape == (6,) and sc.xi_contact.dtype == np.float32
            assert sc.path_waypoints.shape == (10, 6)
            assert sc.obs_tubes.shape == (6, 7)
            assert np.all(np.isfinite(sc.obs_state))
            assert np.all(sc.xi_contact >= -1.0 - 1e-6) and np.all(sc.xi_contact <= 1.0 + 1e-6)

            # One-hot mode & timing consistency with phase bucket.
            assert float(np.sum(sc.obs_state[0:3])) == pytest.approx(1.0)
            if bkt == "phi_zero":
                assert sc.mode in (MODE_LEFT_SWING, MODE_RIGHT_SWING) and sc.phi == pytest.approx(
                    0.0
                )
            elif bkt == "mid_swing":
                assert sc.mode in (MODE_LEFT_SWING, MODE_RIGHT_SWING)
                assert 0.0 < sc.phi <= G1_RETARGET_PHI_MAX + 1e-6
            elif bkt == "locked_late_swing":
                assert sc.mode in (MODE_LEFT_SWING, MODE_RIGHT_SWING)
                assert sc.phi > G1_RETARGET_PHI_MAX
            else:
                assert sc.mode == MODE_DS_STOP and sc.phi == pytest.approx(1.0)
                assert float(sc.obs_state[5]) == pytest.approx(0.0)

            # Upright proj_grav points toward (0, 0, -1) with unit norm.
            grav = sc.obs_state[28:31]
            assert float(np.linalg.norm(grav)) == pytest.approx(1.0, abs=1e-4)
            assert float(grav[2]) < -0.85

            # Stripping active_u1 [14:19] yields 29-D LandabilityHead obs_state_core layout.
            core_np = extract_landability_obs_core_np(sc.obs_state)
            core_th = extract_landability_obs_core_torch(torch.from_numpy(sc.obs_state)).numpy()
            assert core_np.shape == (LANDABILITY_OBS_CORE_DIM,) == (29,)
            np.testing.assert_array_equal(core_np, core_th)
            np.testing.assert_array_equal(core_np[23:26], sc.obs_state[28:31])  # proj_grav
            np.testing.assert_array_equal(core_np[26:29], sc.obs_state[31:34])  # ang_vel_b
            # Verify xi_dcm_xy == pel_xy + v_com_xy / G1_OMEGA_0
            np.testing.assert_allclose(
                sc.obs_state[26:28],
                sc.obs_state[19:21] + sc.obs_state[24:26] / np.float32(G1_OMEGA_0),
                atol=1e-4,
            )

            # decode_obs_tubes_local_np matches count of valid_mask > 0.5 slots.
            decoded_tubes = decode_obs_tubes_local_np(sc.obs_tubes)
            assert len(decoded_tubes) == int(np.sum(sc.obs_tubes[:, 6] > 0.5))

            seen_families.add(sc.path_family)
            seen_buckets.add(sc.phase_bucket)

    assert seen_families == set(range(NUM_PATH_FAMILIES))
    assert seen_buckets == set(PHASE_BUCKET_NAMES)
    # DS-stop first-swing selector prefers Left on leftward path and Right on rightward path.
    wp_l = _make_straight_path_wp(y_const=0.40)
    wp_r = _make_straight_path_wp(y_const=-0.60)
    assert choose_ds_first_swing_is_left_np(wp_l) == 1.0
    assert choose_ds_first_swing_is_left_np(wp_r) == 0.0


# ---------------------------------------------------------------------------
# 7. Stage 1 WTA BC Loss, Dataset Loader & Synthetic Bimodal Overfitting
# ---------------------------------------------------------------------------


def test_bc_load_label_dataset_and_bounds_verification(tmp_path: Path) -> None:
    """load_label_dataset merges schema-v1 .npz shards and rejects bad schema / tampered bounds."""
    gen_mod = _load_gen_module()
    bc_mod = _load_bc_module()

    p1 = tmp_path / "shard1.npz"
    p2 = tmp_path / "shard2.npz"
    gen_mod.generate_dataset(num_samples=6, out=p1, workers=1, seed=1, quiet=True)
    gen_mod.generate_dataset(num_samples=6, out=p2, workers=1, seed=2, quiet=True)

    ds = bc_mod.load_label_dataset([p1, p2], verify_bounds=True)
    assert ds["num_samples"] == 12
    assert isinstance(ds["metadata"], (list, dict))
    for key in (
        "obs_state",
        "xi_contact",
        "path_waypoints",
        "obs_tubes",
        "mode",
        "phi",
        "active_t1",
        "active_stop1",
        "first_swing_is_left",
        "ref_steps",
        "ref_stop",
        "ref_valid",
        "ref_homotopy",
        "ref_weights",
        "path_family",
        "is_blocking_obstacle",
        "is_bilateral",
    ):
        assert key in ds, f"missing key {key!r} from load_label_dataset"
        assert ds[key].shape[0] == 12

    # Tampered schema_version rejected.
    bad_schema = tmp_path / "bad_schema.npz"
    with np.load(p1, allow_pickle=False) as orig:
        payload = {k: orig[k] for k in orig.files}
    payload["schema_version"] = np.asarray(99, dtype=np.int32)
    np.savez(bad_schema, **payload)
    with pytest.raises((ValueError, AssertionError)):
        bc_mod.load_label_dataset(bad_schema)

    # Tampered bounds rejected when verify_bounds=True, accepted when False.
    bad_bounds = tmp_path / "bad_bounds.npz"
    with np.load(p1, allow_pickle=False) as orig:
        payload_b = {k: orig[k] for k in orig.files}
    meta_b = json.loads(str(payload_b["metadata_json"].item()))
    meta_b["bounds"]["G1_MAX_DX_FWD"] = 0.99
    payload_b["metadata_json"] = np.asarray(json.dumps(meta_b), dtype=np.str_)
    np.savez(bad_bounds, **payload_b)
    with pytest.raises((ValueError, AssertionError)):
        bc_mod.load_label_dataset(bad_bounds, verify_bounds=True)
    ds_unverified = bc_mod.load_label_dataset(bad_bounds, verify_bounds=False)
    assert ds_unverified["num_samples"] == 6


def test_bc_wta_loss_masked_garbage_and_no_ds_samples() -> None:
    """compute_wta_bc_loss ignores nan/±inf/±1e6 invalid obstacle slots and zero-DS batches."""
    bc_mod = _load_bc_module()
    torch.manual_seed(130)
    cfg = FootstepSamplerNetCfg(use_contact_xi=True, xi_noise_std=0.0, xi_dropout_prob=0.0)
    model = FootstepSamplerNet(cfg).eval()

    ds = _make_synthetic_bimodal_dataset(8, seed=131)
    # Include two locked late-swing samples (zero DS-stop samples in entire batch!).
    ds["phi"][6:] = 0.85
    ds["obs_state"][6:, 3] = math.sin(math.pi * 0.85)
    ds["obs_state"][6:, 4] = math.cos(math.pi * 0.85)
    ds["obs_state"][6:, 5] = (1.0 - 0.85) * 0.42
    # Make row 0 all-empty obstacles to cover zero-valid-obstacle reg_obstacle branch.
    ds["obs_tubes"][0] = 0.0

    obs40 = pack_sampler_obs_state_np(ds["obs_state"], ds["xi_contact"], use_contact_xi=True)
    tubes_clean = ds["obs_tubes"].copy()
    tubes_dirty = tubes_clean.copy()
    garbage = [float("nan"), float("inf"), float("-inf"), 1.0e6, -1.0e6]
    for b in range(8):
        for j, slot in enumerate(np.flatnonzero(tubes_dirty[b, :, 6] <= 0.5)):
            tubes_dirty[b, slot, :6] = np.float32(garbage[(b + j) % len(garbage)])

    def _to_batch(tubes_t: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "obs_state": torch.from_numpy(obs40),
            "path_waypoints": torch.from_numpy(ds["path_waypoints"]),
            "obs_tubes": tubes_t,
            "mode": torch.from_numpy(ds["mode"]),
            "phi": torch.from_numpy(ds["phi"]),
            "active_t1": torch.from_numpy(ds["active_t1"]),
            "active_stop1": torch.from_numpy(ds["active_stop1"]),
            "first_swing_is_left": torch.from_numpy(ds["first_swing_is_left"]),
            "ref_steps": torch.from_numpy(ds["ref_steps"]),
            "ref_stop": torch.from_numpy(ds["ref_stop"]),
            "ref_valid": torch.from_numpy(ds["ref_valid"]),
            "ref_homotopy": torch.from_numpy(ds["ref_homotopy"]),
            "ref_weights": torch.from_numpy(ds["ref_weights"]),
            "is_blocking_obstacle": torch.from_numpy(ds["is_blocking_obstacle"]),
            "is_bilateral": torch.from_numpy(ds["is_bilateral"]),
        }

    tc = torch.from_numpy(tubes_clean)
    td = torch.from_numpy(tubes_dirty).detach().requires_grad_(True)
    raw_c = model.forward_raw(torch.from_numpy(obs40), torch.from_numpy(ds["path_waypoints"]), tc)
    raw_d = model.forward_raw(torch.from_numpy(obs40), torch.from_numpy(ds["path_waypoints"]), td)

    loss_c, info_c = bc_mod.compute_wta_bc_loss(raw_c, _to_batch(tc), cfg)
    loss_d, info_d = bc_mod.compute_wta_bc_loss(raw_d, _to_batch(td), cfg)

    assert torch.isfinite(loss_c) and torch.isfinite(loss_d)
    assert torch.equal(loss_c, loss_d)
    for k in EXPECTED_WTA_LOSS_KEYS:
        assert k in info_c and k in info_d, f"missing WTA loss key {k!r}"
        assert math.isfinite(info_d[k]), f"non-finite {k}={info_d[k]}"
        assert info_d[k] == pytest.approx(info_c[k], abs=0.0)
    # Zero DS-stop samples -> exact 0.0 first_swing_bce (never NaN).
    assert info_d["loss_first_swing_bce"] == pytest.approx(0.0, abs=0.0)

    model.zero_grad(set_to_none=True)
    loss_d.backward()
    assert td.grad is not None and torch.isfinite(td.grad).all()
    inv_mask = td[..., 6] <= 0.5
    assert torch.equal(td.grad[inv_mask, :6], torch.zeros_like(td.grad[inv_mask, :6]))
    assert td.grad[0].abs().max().item() == 0.0
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad on {name}"


def test_bc_synthetic_bimodal_obstacle_bypass_overfit() -> None:
    """Stage 1 WTA BC overfits synthetic bimodal obstacle-bypass without mode collapse/averaging."""
    bc_mod = _load_bc_module()
    ds = _make_synthetic_bimodal_dataset(40, seed=140)
    cfg = FootstepSamplerNetCfg(
        obs_hidden_dim=64,
        path_conv_channels=16,
        path_hidden_dim=48,
        tube_hidden_dim=24,
        trunk_hidden_dims=(96, 96),
        xi_noise_std=0.0,
        xi_dropout_prob=0.0,
        lr=3.0e-3,
        batch_size=40,
        epochs=90,
        val_fraction=0.0,
        seed=141,
    )

    # Measure initial loss on an untrained model with the same seed/config for relative drop check.
    torch.manual_seed(cfg.seed)
    init_model = FootstepSamplerNet(cfg).eval()
    init_model.fit_obs_normalizer(ds["obs_state"], ds["xi_contact"])
    init_metrics = bc_mod.evaluate_sampler_bc(init_model, ds, cfg, device="cpu")

    result = bc_mod.train_sampler_bc(
        ds,
        cfg,
        device="cpu",
        val_data=ds,
        export_artifacts=False,
        verbose=False,
    )
    model = result["model"]
    metrics = bc_mod.evaluate_sampler_bc(model, ds, cfg, device="cpu")

    assert metrics["wta_loss"] < 0.35 * init_metrics["wta_loss"], (
        f"loss failed to drop sharply: init={init_metrics['wta_loss']:.4f}, "
        f"final={metrics['wta_loss']:.4f}"
    )
    assert metrics["kinematic_legal_rate_projected"] == pytest.approx(1.0, abs=1e-9)
    assert metrics["bilateral_bifurcation_rate"] >= 0.85, (
        f"expected bilateral_bifurcation_rate >= 0.85, got {metrics['bilateral_bifurcation_rate']:.3f}"
    )
    assert metrics["obstacle_collision_rate_best"] < 0.15, (
        f"modes collapsed/averaged into obstacle: "
        f"obstacle_collision_rate_best={metrics['obstacle_collision_rate_best']:.3f}"
    )
    assert int(metrics["dead_mode_count"]) == 0, (
        f"detected dead mode(s): count={metrics['dead_mode_count']}, "
        f"pi_means={metrics['mode_pi_means']}, winner_shares={metrics['mode_winner_shares']}"
    )
    assert metrics["effective_num_modes_pi"] > 1.8, (
        f"expected effective_num_modes_pi > 1.8, got {metrics['effective_num_modes_pi']:.3f}"
    )


def test_bc_ds_stop_left_first_frame_anchor_parity() -> None:
    """DS-stop with first_swing_is_left==1 anchors chaining/DCM/obstacles at Right foot obs[6:11]."""
    bc_mod = _load_bc_module()
    cfg = FootstepSamplerNetCfg(use_contact_xi=True, xi_noise_std=0.0, xi_dropout_prob=0.0)

    def _build_gt_raw(ds: dict[str, Any]) -> np.ndarray:
        n = int(ds["num_samples"])
        raw = np.zeros((n, SAMPLER_RAW_OUTPUT_DIM), dtype=np.float32)
        for i in range(n):
            fs_l = bool(float(ds["first_swing_is_left"][i]) >= 0.5)
            sy = compute_swing_sign_schedule_np(int(ds["mode"][i]), fs_l)
            cont = np.zeros((SAMPLER_NUM_MODES, SAMPLER_HORIZON_STEPS, 4, 2), dtype=np.float32)
            cont[:, :, :, 1] = -2.0
            st_l = np.zeros((SAMPLER_NUM_MODES, SAMPLER_HORIZON_STEPS), dtype=np.float32)
            n_refs = int(ds["ref_valid"].shape[1])
            for m_idx in range(SAMPLER_NUM_MODES):
                r_src = m_idx if (m_idx < n_refs and int(ds["ref_valid"][i, m_idx]) > 0) else 0
                cont[m_idx, :, :, 0] = physical_to_pretanh_np(
                    ds["ref_steps"][i, r_src], sign_y=sy, eps=1.0e-6
                )
                st_l[m_idx] = np.where(
                    ds["ref_stop"][i, r_src] >= 0.5, 12.0, -12.0
                ).astype(np.float32)
            raw[i, 3:99] = cont.reshape(-1)
            raw[i, 99:111] = st_l.reshape(-1)
            raw[i, 111] = 12.0 if fs_l else -12.0
        return raw

    class _ExactGTSampler(FootstepSamplerNet):
        def __init__(self, raw_gt: np.ndarray) -> None:
            super().__init__(cfg)
            self.register_buffer("_raw_gt", torch.from_numpy(raw_gt.astype(np.float32, copy=True)))

        def forward_raw(
            self,
            obs_state: torch.Tensor,
            path_waypoints: torch.Tensor,
            obs_tubes: torch.Tensor,
            *,
            xi_contact: torch.Tensor | None = None,
            apply_xi_aug: bool | None = None,
        ) -> torch.Tensor:
            del path_waypoints, obs_tubes, xi_contact, apply_xi_aug
            return self._raw_gt[: obs_state.shape[0]].to(
                device=obs_state.device, dtype=obs_state.dtype
            )

    def _pack_batch_t(ds: dict[str, Any]) -> dict[str, torch.Tensor]:
        obs40 = pack_sampler_obs_state_np(ds["obs_state"], ds["xi_contact"], use_contact_xi=True)
        return {
            "obs_state": torch.from_numpy(obs40),
            "path_waypoints": torch.from_numpy(ds["path_waypoints"]),
            "obs_tubes": torch.from_numpy(ds["obs_tubes"]),
            "mode": torch.from_numpy(ds["mode"]),
            "phi": torch.from_numpy(ds["phi"]),
            "active_t1": torch.from_numpy(ds["active_t1"]),
            "active_stop1": torch.from_numpy(ds["active_stop1"]),
            "first_swing_is_left": torch.from_numpy(ds["first_swing_is_left"]),
            "ref_steps": torch.from_numpy(ds["ref_steps"]),
            "ref_stop": torch.from_numpy(ds["ref_stop"]),
            "ref_valid": torch.from_numpy(ds["ref_valid"]),
            "ref_homotopy": torch.from_numpy(ds["ref_homotopy"]),
            "ref_weights": torch.from_numpy(ds["ref_weights"]),
            "is_blocking_obstacle": torch.from_numpy(ds["is_blocking_obstacle"]),
            "is_bilateral": torch.from_numpy(ds["is_bilateral"]),
        }

    def _make_analytic_ds(
        *,
        fs_left: bool,
        p_right: tuple[float, float] = (0.0, -G1_NOMINAL_STANCE_WIDTH),
        psi_right: float = 0.0,
        include_obstacle: bool = True,
    ) -> dict[str, Any]:
        dt_step = 0.34
        dx_step = 0.18
        sy = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
        if not fs_left:
            sy = -sy
        steps = np.zeros((4, 4), dtype=np.float32)
        steps[:, 0] = dx_step
        steps[:, 1] = sy * G1_NOMINAL_STANCE_WIDTH
        steps[:, 3] = dt_step

        xr, yr = float(p_right[0]), float(p_right[1])
        p_st = (xr, yr) if fs_left else (0.0, 0.0)
        psi_st = float(psi_right) if fs_left else 0.0
        pts, _, mids = _chain_relative_steps_np(steps, p0=p_st, psi0=psi_st)

        # Place waypoints right through the true anchored midpoints (y=-0.12 when unrotated).
        wp = np.zeros((1, SAMPLER_DEFAULT_NUM_WAYPOINTS, SAMPLER_WAYPOINT_DIM), dtype=np.float32)
        c_st, s_st = math.cos(psi_st), math.sin(psi_st)
        mid0 = (
            np.array([xr - 0.12 * s_st, yr + 0.12 * c_st])
            if fs_left
            else np.array([0.0, -0.12])
        )
        for j in range(SAMPLER_DEFAULT_NUM_WAYPOINTS):
            s_val = 0.09 * float(j)
            wp[0, j, 0] = float(mid0[0] + s_val * c_st)
            wp[0, j, 1] = float(mid0[1] + s_val * s_st)
            wp[0, j, 2] = float(c_st)
            wp[0, j, 3] = float(s_st)
            wp[0, j, 4] = dx_step / dt_step
        # Sanity check: true anchored midpoints lie exactly on waypoints 1, 3, 5, 7.
        np.testing.assert_allclose(mids, wp[0, [1, 3, 5, 7], :2], atol=1e-5)

        obs = _make_sampler_obs_np(1, mode=MODE_DS_STOP, phi=1.0, use_contact_xi=False, seed=501)
        obs[0, 6:11] = np.array(
            [xr, yr, 0.0, math.cos(psi_right), math.sin(psi_right)], dtype=np.float32
        )
        obs[0, 14:19] = obs[0, 6:11]
        a1 = math.exp(-G1_OMEGA_0 * dt_step)
        xi_x = p_st[0] + a1 * (float(pts[1, 0]) - p_st[0])
        xi_y = p_st[1] + a1 * (float(pts[1, 1]) - p_st[1])
        obs[0, 26:28] = np.array([xi_x, xi_y], dtype=np.float32)

        tubes = np.zeros((1, SAMPLER_DEFAULT_NUM_OBS_SLOTS, SAMPLER_OBS_TUBE_DIM), dtype=np.float32)
        if include_obstacle:
            # At +0.60 m left of y=-0.12: free of body+r+margin (0.58 m), collides if shifted +0.24 m.
            tubes[0, 0] = np.array([0.45, 0.48, 0.0, 0.0, 0.14, 0.0, 1.0], dtype=np.float32)

        ref_steps = np.zeros((1, SAMPLER_MAX_REFS, SAMPLER_HORIZON_STEPS, 4), dtype=np.float32)
        ref_steps[0, 0] = steps
        ref_valid = np.array([[1, 0, 0]], dtype=np.uint8)
        ref_hom = np.array([[0, HOMOTOPY_INVALID, HOMOTOPY_INVALID]], dtype=np.int8)
        ref_w = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        return {
            "obs_state": obs,
            "xi_contact": np.zeros((1, SAMPLER_CONTACT_XI_DIM), dtype=np.float32),
            "path_waypoints": wp,
            "obs_tubes": tubes,
            "mode": np.array([MODE_DS_STOP], dtype=np.int32),
            "phi": np.array([1.0], dtype=np.float32),
            "active_t1": np.array([dt_step], dtype=np.float32),
            "active_stop1": np.array([0.0], dtype=np.float32),
            "first_swing_is_left": np.array([1.0 if fs_left else 0.0], dtype=np.float32),
            "ref_steps": ref_steps,
            "ref_stop": np.zeros((1, SAMPLER_MAX_REFS, SAMPLER_HORIZON_STEPS), dtype=np.float32),
            "ref_valid": ref_valid,
            "ref_homotopy": ref_hom,
            "ref_weights": ref_w,
            "path_family": np.array([PATH_STRAIGHT], dtype=np.int32),
            "is_blocking_obstacle": np.array([0], dtype=np.uint8),
            "is_bilateral": np.array([0], dtype=np.uint8),
            "num_samples": 1,
            "metadata": {"schema_version": SAMPLER_LABEL_SCHEMA_VERSION, "num_samples": 1},
        }

    # (A) Symmetric analytic DS-stop pair: fs_left=1 vs fs_left=0 must agree without +0.24 m shift.
    ds_l = _make_analytic_ds(fs_left=True)
    ds_r = _make_analytic_ds(fs_left=False)
    raw_l, raw_r = _build_gt_raw(ds_l), _build_gt_raw(ds_r)

    _, info_l = bc_mod.compute_wta_bc_loss(torch.from_numpy(raw_l), _pack_batch_t(ds_l), cfg)
    _, info_r = bc_mod.compute_wta_bc_loss(torch.from_numpy(raw_r), _pack_batch_t(ds_r), cfg)
    assert info_l["loss_reg_path_xy"] < 1e-4
    assert info_l["loss_reg_path_xy"] == pytest.approx(info_r["loss_reg_path_xy"], abs=1e-4)
    assert info_l["loss_reg_obstacle"] == pytest.approx(0.0, abs=1e-5)
    assert info_r["loss_reg_obstacle"] == pytest.approx(0.0, abs=1e-5)
    assert info_l["loss_reg_dcm"] < 5e-3

    eval_l = bc_mod.evaluate_sampler_bc(
        _ExactGTSampler(raw_l), ds_l, cfg, device="cpu", batch_size=64, quantize_duration=False
    )
    eval_r = bc_mod.evaluate_sampler_bc(
        _ExactGTSampler(raw_r), ds_r, cfg, device="cpu", batch_size=64, quantize_duration=False
    )
    for tag, ev in (("fs_left=1", eval_l), ("fs_left=0", eval_r)):
        assert ev["min_ade_xy_m"] < 1e-3, f"{tag} min_ade_xy_m={ev['min_ade_xy_m']}"
        assert ev["path_pos_err_mean_m"] < 1e-2, f"{tag} shifted err={ev['path_pos_err_mean_m']}"
        assert ev["dcm_feasible_rate"] == pytest.approx(1.0, abs=1e-9), f"{tag} DCM failed"
        assert ev["obstacle_collision_rate_best"] == pytest.approx(0.0, abs=1e-9), f"{tag} col"
        assert ev["obstacle_collision_rate_top1"] == pytest.approx(0.0, abs=1e-9), f"{tag} col"
        assert ev["obstacle_collision_rate_all_modes"] == pytest.approx(0.0, abs=1e-9), f"{tag} col"

    # (B) Rotated Right-foot anchor (x_r=0.04, y_r=-0.24, psi_r=0.15) verifies yaw rotation too.
    ds_rot = _make_analytic_ds(
        fs_left=True, p_right=(0.04, -0.24), psi_right=0.15, include_obstacle=False
    )
    raw_rot = _build_gt_raw(ds_rot)
    _, info_rot = bc_mod.compute_wta_bc_loss(torch.from_numpy(raw_rot), _pack_batch_t(ds_rot), cfg)
    assert info_rot["loss_reg_path_xy"] < 1e-4
    eval_rot = bc_mod.evaluate_sampler_bc(
        _ExactGTSampler(raw_rot), ds_rot, cfg, device="cpu", batch_size=64, quantize_duration=False
    )
    assert eval_rot["path_pos_err_mean_m"] < 1e-2
    assert eval_rot["dcm_feasible_rate"] == pytest.approx(1.0, abs=1e-9)

    # (C) Real generated moving MODE_DS_STOP scenarios (8 fs_left==1 vs 8 fs_left==0).
    rng = np.random.default_rng(77)
    rows_l: list[tuple[OfflineScenario, MultimodalPlanResult]] = []
    rows_r: list[tuple[OfflineScenario, MultimodalPlanResult]] = []
    for _ in range(80):
        if len(rows_l) >= 8 and len(rows_r) >= 8:
            break
        sc = sample_offline_scenario_np(
            rng, phase_bucket="ds_stop", obstacle_prob=0.8, blocking_obstacle_prob=0.5
        )
        plan = plan_multimodal_path_references_np(
            mode=sc.mode,
            phi=sc.phi,
            p_swing_local=sc.p_swing_local,
            psi_swing_local=sc.psi_swing_local,
            xi_dcm_local=sc.xi_dcm_local,
            path_waypoints=sc.path_waypoints,
            obs_tubes=sc.obstacles,
            active_u1_local=sc.active_u1_local,
            active_u1_yaw=sc.active_u1_yaw,
            active_t1=sc.active_t1,
            active_stop1=sc.active_stop1,
            first_swing_is_left=sc.first_swing_is_left,
            p_swing_start_local=sc.p_swing_start_local,
            astar_time_budget_ms=8.0,
            rng=rng,
        )
        if plan.ref_valid[0] == 0 or plan.ref_stop[0, 0] >= 0.5:
            continue
        if plan.first_swing_is_left >= 0.5 and len(rows_l) < 8:
            assert float(sc.obs_state[7]) < -0.15
            rows_l.append((sc, plan))
        elif plan.first_swing_is_left < 0.5 and len(rows_r) < 8:
            rows_r.append((sc, plan))
    assert len(rows_l) == 8 and len(rows_r) == 8

    def _collate(items: list[tuple[OfflineScenario, MultimodalPlanResult]]) -> dict[str, Any]:
        return {
            "obs_state": np.stack([s.obs_state for s, _ in items], axis=0),
            "xi_contact": np.stack([s.xi_contact for s, _ in items], axis=0),
            "path_waypoints": np.stack([s.path_waypoints for s, _ in items], axis=0),
            "obs_tubes": np.stack([s.obs_tubes for s, _ in items], axis=0),
            "mode": np.array([s.mode for s, _ in items], dtype=np.int32),
            "phi": np.array([s.phi for s, _ in items], dtype=np.float32),
            "active_t1": np.array([s.active_t1 for s, _ in items], dtype=np.float32),
            "active_stop1": np.array([s.active_stop1 for s, _ in items], dtype=np.float32),
            "first_swing_is_left": np.array(
                [p.first_swing_is_left for _, p in items], dtype=np.float32
            ),
            "ref_steps": np.stack([p.ref_steps for _, p in items], axis=0),
            "ref_stop": np.stack([p.ref_stop for _, p in items], axis=0),
            "ref_valid": np.stack([p.ref_valid for _, p in items], axis=0),
            "ref_homotopy": np.stack([p.ref_homotopy for _, p in items], axis=0),
            "ref_weights": np.stack([p.ref_weights for _, p in items], axis=0),
            "path_family": np.array([s.path_family for s, _ in items], dtype=np.int32),
            "is_blocking_obstacle": np.array(
                [1 if p.is_blocking_obstacle else 0 for _, p in items], dtype=np.uint8
            ),
            "is_bilateral": np.array(
                [1 if p.is_bilateral else 0 for _, p in items], dtype=np.uint8
            ),
            "num_samples": len(items),
            "metadata": {"schema_version": SAMPLER_LABEL_SCHEMA_VERSION, "num_samples": len(items)},
        }

    real_l, real_r = _collate(rows_l), _collate(rows_r)
    raw_rl, raw_rr = _build_gt_raw(real_l), _build_gt_raw(real_r)
    _, info_rl = bc_mod.compute_wta_bc_loss(torch.from_numpy(raw_rl), _pack_batch_t(real_l), cfg)
    _, info_rr = bc_mod.compute_wta_bc_loss(torch.from_numpy(raw_rr), _pack_batch_t(real_r), cfg)
    assert info_rl["loss_reg_path_xy"] < 0.03
    assert info_rl["loss_reg_path_xy"] <= 2.0 * max(info_rr["loss_reg_path_xy"], 0.01)
    assert info_rl["loss_reg_dcm"] <= 2.0 * max(info_rr["loss_reg_dcm"], 0.02)

    ev_rl = bc_mod.evaluate_sampler_bc(
        _ExactGTSampler(raw_rl), real_l, cfg, device="cpu", batch_size=64, quantize_duration=False
    )
    ev_rr = bc_mod.evaluate_sampler_bc(
        _ExactGTSampler(raw_rr), real_r, cfg, device="cpu", batch_size=64, quantize_duration=False
    )
    for tag, ev in (("real fs_left=1", ev_rl), ("real fs_left=0", ev_rr)):
        assert ev["min_ade_xy_m"] < 1e-3, f"{tag} min_ade_xy_m={ev['min_ade_xy_m']}"
        assert ev["dcm_feasible_rate"] == pytest.approx(1.0, abs=1e-9), f"{tag} DCM failed"
        assert ev["obstacle_collision_rate_best"] == pytest.approx(0.0, abs=1e-9), f"{tag} col"
        assert ev["obstacle_collision_rate_top1"] == pytest.approx(0.0, abs=1e-9), f"{tag} col"
    assert ev_rl["path_pos_err_mean_m"] < 0.15
    assert ev_rl["path_pos_err_mean_m"] <= 1.8 * max(ev_rr["path_pos_err_mean_m"], 0.08)


# ---------------------------------------------------------------------------
# 8. ONNX (IR <= 9, Zero External Data, Dynamic Batch) & Pure NumPy Export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("activation", ["silu", "gelu", "tanh", "relu"])
@pytest.mark.parametrize("use_contact_xi", [True, False])
def test_onnx_and_numpy_export_parity_all_activations_and_xi(
    tmp_path: Path,
    activation: str,
    use_contact_xi: bool,
) -> None:
    """ONNX (IR<=9, opset 17, 0 external data, dynamic B) & NumPy .npz match PyTorch < 1e-5."""
    torch.manual_seed(150)
    cfg = FootstepSamplerNetCfg(
        activation=activation,
        use_contact_xi=use_contact_xi,
        obs_hidden_dim=32,
        path_conv_channels=12,
        path_hidden_dim=32,
        tube_hidden_dim=16,
        trunk_hidden_dims=(48, 48),
    )
    model = FootstepSamplerNet(cfg).eval()
    fit_obs = _make_sampler_obs_np(32, use_contact_xi=use_contact_xi, seed=151)
    fit_obs[:, 2] = 0.0  # constant column
    model.fit_obs_normalizer(fit_obs)

    tag = f"{activation}_xi{int(use_contact_xi)}"
    onnx_path = tmp_path / f"sampler_{tag}.onnx"
    npz_path = tmp_path / f"sampler_{tag}.npz"

    # Exercise built-in ONNX verifier on default (silu, True); every combo is verified below on B=1,3,8.
    use_builtin_verify = activation == "silu" and use_contact_xi
    info = export_footstep_sampler_onnx(
        model,
        onnx_path,
        opset=17,
        max_ir_version=9,
        verify=use_builtin_verify,
        n_verify=8,
        atol=1e-5,
    )
    assert onnx_path.is_file()
    assert not Path(f"{onnx_path}.data").exists()
    assert info["ir_version"] <= 9
    assert info["opset"] == 17
    if use_builtin_verify:
        assert info["max_abs_diff"] < 1e-5

    proto = onnx.load(str(onnx_path))
    assert proto.ir_version <= 9
    assert int(proto.opset_import[0].version) == 17
    onnx.checker.check_model(proto)
    for init in proto.graph.initializer:
        assert init.data_location != onnx.TensorProto.EXTERNAL, f"external tensor: {init.name}"
    # Dynamic batch axis check across all 3 inputs and 1 output.
    for inp in proto.graph.input:
        dim0 = inp.type.tensor_type.shape.dim[0]
        assert dim0.dim_param != "" and dim0.dim_value == 0
    out_dim0 = proto.graph.output[0].type.tensor_type.shape.dim[0]
    assert out_dim0.dim_param != "" and out_dim0.dim_value == 0

    _np_s, np_export_diff = export_footstep_sampler_numpy(
        model, npz_path, verify=True, n_verify=8, atol=1e-5
    )
    assert npz_path.is_file()
    assert np_export_diff < 1e-5
    reloaded = NumpyFootstepSampler.load(npz_path)

    # Confirm no external data sidecars leaked into tmp_path.
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([onnx_path.name, npz_path.name])

    for bsz in (1, 3, 8):
        obs_v = _make_sampler_obs_np(bsz, use_contact_xi=use_contact_xi, seed=160 + bsz)
        path_v, tubes_v = _make_random_path_and_tubes_np(bsz, num_valid_obs=2, seed=170 + bsz)
        # Row 0: all invalid slots stuffed with nan / ±inf / ±1e6.
        tubes_v[0, :, 6] = 0.0
        tubes_v[0, 0, :6] = np.nan
        tubes_v[0, 1, :6] = np.inf
        tubes_v[0, 2, :6] = -np.inf
        tubes_v[0, 3, :6] = 1.0e6
        tubes_v[0, 4, :6] = -1.0e6
        if bsz >= 3:
            tubes_v[1, 2, :6] = np.nan
            tubes_v[1, 3, :6] = np.inf
            tubes_v[1, 4, :6] = -1.0e6

        with torch.no_grad():
            ref = model.forward_raw(
                torch.from_numpy(obs_v),
                torch.from_numpy(path_v),
                torch.from_numpy(tubes_v),
                apply_xi_aug=False,
            ).numpy()
        got_onnx, backend = run_onnx_footstep_sampler(onnx_path, obs_v, path_v, tubes_v)
        assert backend in ("onnxruntime", "onnx.reference")
        got_np = reloaded.forward_raw(obs_v, path_v, tubes_v)

        assert got_onnx.shape == (bsz, SAMPLER_RAW_OUTPUT_DIM)
        assert got_np.shape == (bsz, SAMPLER_RAW_OUTPUT_DIM)
        assert np.all(np.isfinite(ref)) and np.all(np.isfinite(got_onnx)) and np.all(
            np.isfinite(got_np)
        )
        assert float(np.max(np.abs(got_onnx - ref))) < 1e-5
        assert float(np.max(np.abs(got_np - ref))) < 1e-5


def test_checkpoint_save_load_roundtrip_and_schema_guard(tmp_path: Path) -> None:
    """save_checkpoint / from_checkpoint round-trips weights, normalizer, cfg, metadata bit-exact."""
    torch.manual_seed(180)
    cfg = FootstepSamplerNetCfg(
        activation="gelu",
        use_contact_xi=False,
        trunk_hidden_dims=(64, 48),
        quantize_duration_eval=False,
    )
    model = FootstepSamplerNet(cfg).eval()
    model.fit_obs_normalizer(_make_sampler_obs_np(32, use_contact_xi=False, seed=181))

    ckpt_path = tmp_path / "sampler_ckpt.pt"
    model.save_checkpoint(ckpt_path, extra={"tag": "unit-test"})
    restored = FootstepSamplerNet.from_checkpoint(ckpt_path, map_location="cpu")

    assert restored.schema_version == SAMPLER_SCHEMA_VERSION
    assert restored.activation == "gelu"
    assert restored.use_contact_xi is False
    assert restored.trunk_hidden_dims == (64, 48)
    assert restored.quantize_duration_eval is False
    assert torch.equal(restored.obs_mean, model.obs_mean)
    assert torch.equal(restored.obs_std, model.obs_std)

    obs = torch.from_numpy(_make_sampler_obs_np(6, use_contact_xi=False, seed=182))
    path_np, tubes_np = _make_random_path_and_tubes_np(6, seed=183)
    y_orig = model(obs, torch.from_numpy(path_np), torch.from_numpy(tubes_np))
    y_rest = restored(obs, torch.from_numpy(path_np), torch.from_numpy(tubes_np))
    assert torch.equal(y_orig, y_rest)

    # Unsupported schema_version raises ValueError.
    bad_payload = model.checkpoint_dict()
    bad_payload["schema_version"] = 999
    with pytest.raises(ValueError):
        FootstepSamplerNet.from_checkpoint(bad_payload)


# ---------------------------------------------------------------------------
# 9. Joint Single-Thread CPU Latency Benchmark (Sampler B=1 + LandabilityHead B=3)
# ---------------------------------------------------------------------------


def test_joint_single_thread_cpu_latency_subprocess(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Clean pure-NumPy single-thread subprocess: Sampler(B=1) + LandabilityHead(B=3) < 1.5 ms."""
    from supermimic.world_model.landability import (
        LandabilityCfg,
        LandabilityHead,
        export_landability_numpy,
    )

    torch.manual_seed(0)
    sampler_npz = tmp_path / "sampler_bench.npz"
    land_npz = tmp_path / "land_bench.npz"
    FootstepSamplerNet(FootstepSamplerNetCfg()).eval().to_numpy().save_npz(sampler_npz)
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

    raw_med = float(stats["raw_median_ms"])
    raw_p99 = float(stats["raw_p99_ms"])
    pred_med = float(stats["predict_median_ms"])
    pred_p99 = float(stats["predict_p99_ms"])
    land_med = float(stats["landability_b3_median_ms"])
    land_p99 = float(stats["landability_b3_p99_ms"])
    comb_med = float(stats["combined_median_ms"])
    comb_p99 = float(stats["combined_p99_ms"])

    with capsys.disabled():
        stretch_tag = "PASS" if comb_med < 0.85 else "ABOVE_STRETCH"
        print(
            f"\n[M2 single-thread CPU latency] "
            f"raw(B=1)={raw_med:.4f}/{raw_p99:.4f} ms | "
            f"predict(B=1)={pred_med:.4f}/{pred_p99:.4f} ms | "
            f"landability(B=3)={land_med:.4f}/{land_p99:.4f} ms | "
            f"combined={comb_med:.4f}/{comb_p99:.4f} ms "
            f"(hard < 1.50 ms, stretch < 0.85 ms [{stretch_tag}])"
        )
    assert comb_med < 1.5, f"Combined median latency {comb_med:.4f} ms >= 1.5 ms hard gate!"


def test_bc_benchmark_joint_cpu_latency_contract() -> None:
    """train_footstep_sampler_bc.benchmark_joint_cpu_latency follows locked schema & < 1.5 ms."""
    code = f"""
import importlib.util, json, sys
import torch
spec = importlib.util.spec_from_file_location("_bc_bench", {str(TRAIN_BC_SCRIPT)!r})
mod = importlib.util.module_from_spec(spec)
sys.modules["_bc_bench"] = mod
spec.loader.exec_module(mod)
from supermimic.policy.footstep_planner_net import FootstepSamplerNet, FootstepSamplerNetCfg
torch.set_num_threads(1)
sampler_np = FootstepSamplerNet(FootstepSamplerNetCfg()).eval().to_numpy()
rep = mod.benchmark_joint_cpu_latency(sampler_np, iters=120, warmup=30, n_active_obs=3, seed=0)
print(json.dumps(rep))
"""
    proc = _run_isolated_python(code, timeout=60.0, single_thread=True)
    rep = json.loads(proc.stdout.strip().splitlines()[-1])
    for key in (
        "sampler_raw_b1_ms",
        "sampler_predict_b1_ms",
        "landability_b3_ms",
        "joint_raw_plus_landability_b3_ms",
        "joint_predict_plus_landability_b3_ms",
    ):
        assert key in rep, f"missing benchmark key {key!r}"
        for stat_k in ("median", "p99", "mean"):
            assert stat_k in rep[key] and float(rep[key][stat_k]) > 0.0
    assert isinstance(rep["passes_hard_gate_1_5ms"], bool)
    assert isinstance(rep["passes_stretch_gate_0_85ms"], bool)
    assert rep["passes_hard_gate_1_5ms"] is True
    assert float(rep["joint_predict_plus_landability_b3_ms"]["median"]) < 1.5


# ---------------------------------------------------------------------------
# 10. CLI --help & End-to-End gen -> train -> eval -> export Smoke Tests
# ---------------------------------------------------------------------------


def test_gen_labels_cli_help_and_schema_v1_invariants(tmp_path: Path) -> None:
    """gen_footstep_path_labels.py --help, --workers 1 (24) and --workers 2 (12) pass schema v1."""
    env = _clean_subprocess_env()
    p_help = subprocess.run(
        [sys.executable, str(GEN_LABELS_SCRIPT), "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert p_help.returncode == 0, f"STDOUT:\n{p_help.stdout}\nSTDERR:\n{p_help.stderr}"

    out_w1 = tmp_path / "labels_w1_24.npz"
    p_w1 = subprocess.run(
        [
            sys.executable,
            str(GEN_LABELS_SCRIPT),
            "--out",
            str(out_w1),
            "--num-samples",
            "24",
            "--workers",
            "1",
            "--seed",
            "123",
            "--quiet",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_w1.returncode == 0, f"STDOUT:\n{p_w1.stdout}\nSTDERR:\n{p_w1.stderr}"
    assert out_w1.is_file()
    meta_w1 = _assert_label_archive_invariants(out_w1, expected_samples=24)
    # Stratified assignment across 24 samples populates all 8 path families & all 4 phase buckets.
    assert all(int(meta_w1["family_counts"][name]) >= 1 for name in PATH_FAMILY_NAMES)
    assert all(int(meta_w1["phase_bucket_counts"][name]) >= 1 for name in PHASE_BUCKET_NAMES)

    # Quick multiprocessing (--workers 2) check with 12 samples.
    out_w2 = tmp_path / "labels_w2_12.npz"
    p_w2 = subprocess.run(
        [
            sys.executable,
            str(GEN_LABELS_SCRIPT),
            "--out",
            str(out_w2),
            "--num-samples",
            "12",
            "--workers",
            "2",
            "--seed",
            "456",
            "--quiet",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_w2.returncode == 0, f"STDOUT:\n{p_w2.stdout}\nSTDERR:\n{p_w2.stderr}"
    assert out_w2.is_file()
    _assert_label_archive_invariants(out_w2, expected_samples=12)


def test_train_cli_help_and_end_to_end_gen_train_eval_export_smoke(tmp_path: Path) -> None:
    """train_footstep_sampler_bc.py --help and full gen -> train -> eval -> export smoke test."""
    env = _clean_subprocess_env(single_thread=True)

    for args in (["--help"], ["train", "--help"], ["eval", "--help"], ["export", "--help"]):
        proc = subprocess.run(
            [sys.executable, str(TRAIN_BC_SCRIPT), *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc.returncode == 0, f"args={args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # 1) Generate 24 schema-v1 labels (--workers 1, seed 123).
    labels_path = tmp_path / "labels_24.npz"
    p_gen = subprocess.run(
        [
            sys.executable,
            str(GEN_LABELS_SCRIPT),
            "--out",
            str(labels_path),
            "--num-samples",
            "24",
            "--workers",
            "1",
            "--seed",
            "123",
            "--quiet",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_gen.returncode == 0, f"STDOUT:\n{p_gen.stdout}\nSTDERR:\n{p_gen.stderr}"
    assert labels_path.is_file()

    # 2) Train (3 epochs -> writes sampler_ckpt.pt, eval_report.json, sampler.onnx, sampler_np.npz).
    out_dir = tmp_path / "bc_run"
    p_train = subprocess.run(
        [
            sys.executable,
            str(TRAIN_BC_SCRIPT),
            "train",
            "--data",
            str(labels_path),
            "--out-dir",
            str(out_dir),
            "--epochs",
            "3",
            "--batch-size",
            "12",
            "--trunk-hidden-dims",
            "64",
            "64",
            "--device",
            "cpu",
            "--seed",
            "7",
            "--quiet",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert p_train.returncode == 0, f"STDOUT:\n{p_train.stdout}\nSTDERR:\n{p_train.stderr}"

    ckpt_path = out_dir / "sampler_ckpt.pt"
    report_path = out_dir / "eval_report.json"
    onnx_path = out_dir / "sampler.onnx"
    npz_path = out_dir / "sampler_np.npz"
    for art in (ckpt_path, report_path, onnx_path, npz_path):
        assert art.is_file(), f"missing train output artifact: {art}"
    assert not Path(f"{onnx_path}.data").exists()

    m_onnx = onnx.load(str(onnx_path))
    assert m_onnx.ir_version <= 9
    onnx.checker.check_model(m_onnx)
    for init in m_onnx.graph.initializer:
        assert init.data_location != onnx.TensorProto.EXTERNAL

    report_obj = json.loads(report_path.read_text(encoding="utf-8"))
    assert isinstance(report_obj, dict)

    # 3) Eval subcommand over the full 24-sample archive (guaranteed >= 1 locked sample).
    eval_json = tmp_path / "eval_out.json"
    p_eval = subprocess.run(
        [
            sys.executable,
            str(TRAIN_BC_SCRIPT),
            "eval",
            "--ckpt",
            str(ckpt_path),
            "--data",
            str(labels_path),
            "--device",
            "cpu",
            "--out-json",
            str(eval_json),
            "--quiet",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert p_eval.returncode == 0, f"STDOUT:\n{p_eval.stdout}\nSTDERR:\n{p_eval.stderr}"
    assert eval_json.is_file()
    eval_metrics = _extract_metrics_dict(json.loads(eval_json.read_text(encoding="utf-8")))
    assert int(eval_metrics["locked_sample_count"]) >= 1
    assert float(eval_metrics["u1_lock_consistency_rate"]) == pytest.approx(1.0, abs=1e-9)
    assert float(eval_metrics["kinematic_legal_rate_projected"]) == pytest.approx(1.0, abs=1e-9)

    # 4) Standalone export subcommand with --benchmark-iters 20 and --out-json.
    exp_onnx = tmp_path / "exp_sampler.onnx"
    exp_npz = tmp_path / "exp_sampler.npz"
    exp_json = tmp_path / "exp_report.json"
    p_exp = subprocess.run(
        [
            sys.executable,
            str(TRAIN_BC_SCRIPT),
            "export",
            "--ckpt",
            str(ckpt_path),
            "--onnx-out",
            str(exp_onnx),
            "--numpy-out",
            str(exp_npz),
            "--benchmark-iters",
            "20",
            "--out-json",
            str(exp_json),
            "--quiet",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=90,
    )
    assert p_exp.returncode == 0, f"STDOUT:\n{p_exp.stdout}\nSTDERR:\n{p_exp.stderr}"
    for art in (exp_onnx, exp_npz, exp_json):
        assert art.is_file(), f"missing export artifact: {art}"
    assert not Path(f"{exp_onnx}.data").exists()
    proto_exp = onnx.load(str(exp_onnx))
    assert proto_exp.ir_version <= 9
    onnx.checker.check_model(proto_exp)
    for init in proto_exp.graph.initializer:
        assert init.data_location != onnx.TensorProto.EXTERNAL
    assert isinstance(NumpyFootstepSampler.load(exp_npz), NumpyFootstepSampler)
    assert isinstance(json.loads(exp_json.read_text(encoding="utf-8")), dict)


# ---------------------------------------------------------------------------
# 11. Subprocess Zero-Dependency Isolation
# ---------------------------------------------------------------------------


def test_subprocess_zero_dep_isolation_planner_and_policy() -> None:
    """planner/* & gen_footstep_path_labels have 0 torch/mjlab/mujoco; footstep_planner_net has 0 mjlab/mujoco."""
    _run_isolated_python(
        "import importlib.util, sys\n"
        "import supermimic.planner\n"
        "import supermimic.planner.path_label_adapter\n"
        "import supermimic.planner.footstep_sampler_np\n"
        f"spec = importlib.util.spec_from_file_location('gen_lbl', {str(GEN_LABELS_SCRIPT)!r})\n"
        "assert spec is not None and spec.loader is not None\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['gen_lbl'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "for bad in ('torch', 'mjlab', 'mujoco'):\n"
        "    assert bad not in sys.modules, f'forbidden import leaked into pure-NumPy stack: {bad}'\n"
    )

    _run_isolated_python(
        "import sys\n"
        "import supermimic.policy.footstep_planner_net as fpn\n"
        "for bad in ('mjlab', 'mujoco'):\n"
        "    assert bad not in sys.modules, f'forbidden import leaked into footstep_planner_net: {bad}'\n"
        "assert fpn.FootstepSamplerNetCfg().raw_output_dim == 112\n"
    )


def test_train_cli_subprocess_zero_dep_isolation() -> None:
    """Loading scripts/train/train_footstep_sampler_bc.py top-level imports ZERO mjlab/mujoco."""
    _run_isolated_python(
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('train_bc', {str(TRAIN_BC_SCRIPT)!r})\n"
        "assert spec is not None and spec.loader is not None\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['train_bc'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "for bad in ('mjlab', 'mujoco'):\n"
        "    assert bad not in sys.modules, f'forbidden eager import in train CLI: {bad}'\n"
    )
