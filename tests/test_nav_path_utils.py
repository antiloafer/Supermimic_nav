"""Unit tests and AST import isolation checks for M-Path-0 planner contracts."""

from __future__ import annotations

import ast
import math
import time
from pathlib import Path

import numpy as np
import pytest

import supermimic.planner as planner_pkg
from supermimic.deploy.stance_estimator import (
    DEFAULT_JOINT_POS_29,
    FOOT_LEFT,
    GRAVITY,
    MODE_R_SWING,
    FootImuReading,
    StanceStateEstimator,
    compute_static_leg_torque_np,
    g1_leg_fk_np,
    quat_from_angle_axis_np,
)
from supermimic.planner.ego_sampler_np import (
    EGO_HIDDEN_DIM,
    EGO_HORIZON,
    EGO_INPUT_NAMES,
    EGO_OUTPUT_NAMES,
    EGO_PATH_HEATMAP_SIGMA_M,
    EGO_PATH_LOOKAHEAD_M,
    EGO_PATH_NUM_WAYPOINTS,
    EGO_PATH_WAYPOINT_DIM,
    EGO_RAW_DIM,
    EGO_WEIGHT_SCHEMA,
    NumpyEgoFootstepSampler,
    ego_input_shapes,
    grid_cell_centers,
    shift_ref_path_np,
    splat_ref_path_heatmap_np,
)
from supermimic.planner.path_utils import (
    DEFAULT_PATH_LOOKAHEAD_M,
    DEFAULT_PATH_NUM_WAYPOINTS,
    PATH_WAYPOINT_DIM,
    SE2Path,
    local_trajectory_to_se2_path_np,
    resample_ref_path_5d_np,
)
from supermimic.planner.types import wrap_to_pi_np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _collect_imported_modules(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod:
                mods.append(mod)
            for alias in node.names:
                if mod:
                    mods.append(f"{mod}.{alias.name}")
                else:
                    mods.append(alias.name)
    return mods


def test_ast_import_isolation():
    """Verify strict zero heavy-dependency imports in onboard planner/deploy modules."""
    strict_zero_all = (
        REPO_ROOT / "src" / "supermimic" / "planner" / "ego_sampler_np.py",
        REPO_ROOT / "src" / "supermimic" / "planner" / "ego_grid.py",
        REPO_ROOT / "src" / "supermimic" / "planner" / "path_utils.py",
        REPO_ROOT / "src" / "supermimic" / "deploy" / "stance_estimator.py",
    )
    forbidden_roots = {"torch", "mjlab", "mujoco", "scipy"}
    for path in strict_zero_all:
        mods = _collect_imported_modules(path)
        bad = [m for m in mods if m.split(".")[0] in forbidden_roots]
        assert not bad, f"{path} has forbidden imports: {bad}"

    planner_dir = REPO_ROOT / "src" / "supermimic" / "planner"
    for path in sorted(planner_dir.glob("*.py")):
        mods = _collect_imported_modules(path)
        bad = [
            m
            for m in mods
            if m.split(".")[0] in {"torch", "mjlab", "mujoco"}
            or m == "scipy.ndimage"
            or m.startswith("scipy.ndimage.")
        ]
        assert not bad, f"{path} has forbidden planner imports: {bad}"


def test_planner_contracts_and_exports():
    """Verify locked schema-v2 constants, input shapes, v1.1 preservation, and exports."""
    assert EGO_PATH_NUM_WAYPOINTS == 12
    assert EGO_PATH_WAYPOINT_DIM == 5
    assert EGO_PATH_LOOKAHEAD_M == 3.0
    assert EGO_PATH_HEATMAP_SIGMA_M == 0.12
    assert EGO_HORIZON == 6
    assert EGO_HIDDEN_DIM == 128
    assert EGO_RAW_DIM == 166
    assert EGO_WEIGHT_SCHEMA == 5
    assert EGO_INPUT_NAMES == (
        "local_grid",
        "obs_state",
        "local_ref_path",
        "step_delta",
        "prev_plan_shifted",
        "h_prev",
    )
    assert EGO_OUTPUT_NAMES == ("raw_output", "h_next")

    assert ego_input_shapes(34) == ((12, 64, 64), (34,), (12, 5), (3,), (28,), (128,))
    assert ego_input_shapes(40) == ((12, 64, 64), (40,), (12, 5), (3,), (28,), (128,))
    with pytest.raises(ValueError, match="34 or 40"):
        ego_input_shapes(32)

    # v1.1 path_utils constants remain untouched.
    assert DEFAULT_PATH_NUM_WAYPOINTS == 10
    assert PATH_WAYPOINT_DIM == 6
    assert DEFAULT_PATH_LOOKAHEAD_M == 2.25

    # M-Path-1 exports on supermimic.planner (and legacy ego_intent symbols removed).
    for name in (
        "EGO_PATH_NUM_WAYPOINTS",
        "EGO_PATH_WAYPOINT_DIM",
        "EGO_PATH_LOOKAHEAD_M",
        "EGO_PATH_HEATMAP_SIGMA_M",
        "EGO_WEIGHT_SCHEMA",
        "EGO_INPUT_NAMES",
        "EGO_OUTPUT_NAMES",
        "ego_input_shapes",
        "grid_cell_centers",
        "splat_ref_path_heatmap_np",
        "shift_ref_path_np",
        "local_trajectory_to_se2_path_np",
        "resample_ref_path_5d_np",
    ):
        assert hasattr(planner_pkg, name), f"Missing export {name} on supermimic.planner"

    for legacy_name in (
        "EGO_INTENT_DIM",
        "EGO_INTENT_MODE_LOCAL_GOAL",
        "EGO_INTENT_MODE_VEL_HEADING",
        "make_ego_intent_np",
        "sanitize_ego_intent_np",
        "shift_ego_intent",
    ):
        assert not hasattr(planner_pkg, legacy_name), f"Legacy export {legacy_name} still present"


def test_local_trajectory_to_se2_path_np_2d_tangents_and_fallbacks():
    """Verify 2D chord-difference tangents, < 0.05 m inheritance, leading lookahead, and fallback."""
    # Middle short chord (< 0.05 m) inherits previous valid tangent; trailing knot inherits prior.
    wp_mid_short = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.01, 0.02],  # length ~0.0224 m < 0.05 m -> inherits 0.0
            [1.01, 1.02],  # length 1.0 m -> +pi/2
        ],
        dtype=np.float64,
    )
    path = local_trajectory_to_se2_path_np(wp_mid_short, np.zeros(2), 0.0)
    assert isinstance(path, SE2Path)
    np.testing.assert_allclose(path.v_ref, 0.0)
    np.testing.assert_allclose(path.psi, [0.0, 0.0, math.pi / 2.0, math.pi / 2.0], atol=1e-12)

    # Leading short chords (< 0.05 m) look ahead for first >= 0.05 m chord.
    wp_lead_short = np.array(
        [
            [0.0, 0.0],
            [0.01, -0.02],  # < 0.05 m
            [0.02, -0.02],  # < 0.05 m
            [0.02, 0.98],   # length 1.0 m -> +pi/2
        ],
        dtype=np.float64,
    )
    path_lead = local_trajectory_to_se2_path_np(wp_lead_short, np.zeros(2), 0.0)
    np.testing.assert_allclose(path_lead.psi, math.pi / 2.0, atol=1e-12)

    # All chords < 0.05 m (and M=1) use fallback_yaw (default 0.0), rotated by base_yaw_odom.
    wp_tiny = np.array([[0.0, 0.0], [0.01, 0.01], [0.02, 0.0]], dtype=np.float64)
    path_fb_none = local_trajectory_to_se2_path_np(wp_tiny, np.array([1.0, 2.0]), 0.35)
    np.testing.assert_allclose(path_fb_none.psi, 0.35, atol=1e-12)

    path_fb_set = local_trajectory_to_se2_path_np(
        np.array([[0.2, -0.1]], dtype=np.float64),
        np.array([1.0, 2.0]),
        2.8,
        fallback_yaw=0.6,
    )
    np.testing.assert_allclose(
        path_fb_set.psi, [float(wrap_to_pi_np(2.8 + 0.6))], atol=1e-12
    )
    np.testing.assert_allclose(path_fb_set.v_ref, [0.0])

    # Validation errors on bad inputs.
    with pytest.raises(ValueError):
        local_trajectory_to_se2_path_np(np.zeros((0, 2)), np.zeros(2), 0.0)
    with pytest.raises(ValueError):
        local_trajectory_to_se2_path_np(np.zeros((3, 4)), np.zeros(2), 0.0)
    with pytest.raises(ValueError):
        local_trajectory_to_se2_path_np(np.array([[0.0, np.nan]]), np.zeros(2), 0.0)


def test_local_trajectory_to_se2_path_np_se2_and_rigid_transform():
    """Verify (M, 3) decoupled SE(2) strafe/backward and F_base -> odom accuracy < 1e-12."""
    p_base = np.array([3.25, -1.75], dtype=np.float64)
    psi_base = 2.45

    # Strafe (+y motion with decoupled local yaw = -0.3) and backward (-x motion with psi_loc = 0.1).
    wp_strafe = np.array(
        [
            [0.0, 0.0, -0.3],
            [0.0, 0.6, -0.3],
            [0.0, 1.2, -0.3],
        ],
        dtype=np.float64,
    )
    wp_bwd = np.array(
        [
            [0.0, 0.0, 0.1],
            [-0.5, 0.1, 0.1],
            [-1.1, 0.2, 0.1],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(psi_base), math.sin(psi_base)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)

    for wp in (wp_strafe, wp_bwd):
        path = local_trajectory_to_se2_path_np(wp, p_base, psi_base)
        expected_xy = p_base[None, :] + wp[:, :2] @ rot.T
        expected_psi = np.asarray(wrap_to_pi_np(psi_base + wp[:, 2]), dtype=np.float64)
        np.testing.assert_allclose(path.xy, expected_xy, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(path.psi, expected_psi, atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(path.v_ref, 0.0, atol=0.0)


def test_resample_ref_path_5d_np_contracts():
    """Verify [0, 3.0] m resampling, tail repeat, is_terminal, stop_req, and stationary turns."""
    # 1. Long curve >= 3.0 m: equal arc length [0, 3.0], unit (cos, sin), is_terminal == 0.
    xy_long = np.stack([np.linspace(0.0, 5.0, 21), np.zeros(21)], axis=1)
    psi_long = np.linspace(0.0, 0.5, 21)
    path_long = SE2Path(xy=xy_long, psi=psi_long, v_ref=np.zeros(21))
    ref = resample_ref_path_5d_np(path_long, np.array([1.0, 0.0]), 0.0, s_cursor=1.0)
    assert ref.shape == (12, 5) and ref.dtype == np.float32
    np.testing.assert_allclose(ref[:, 0], np.linspace(0.0, 3.0, 12), atol=1e-5)
    np.testing.assert_allclose(ref[:, 1], 0.0, atol=1e-6)
    np.testing.assert_allclose(np.hypot(ref[:, 2], ref[:, 3]), 1.0, atol=1e-6)
    np.testing.assert_allclose(ref[:, 4], 0.0, atol=0.0)

    # 2. Short path < 3.0 m: tail repeats final knot with is_terminal=1.0 when is_terminal=True.
    xy_short = np.array([[0.0, 0.0], [1.5, 0.0]], dtype=np.float64)
    path_short = SE2Path(xy=xy_short, psi=np.array([0.0, 0.4]), v_ref=np.zeros(2))
    ref_term = resample_ref_path_5d_np(path_short, np.zeros(2), 0.0, is_terminal=True)
    # s_q = 3.0 * k / 11; k=0..5 (< 1.5 m -> 0.0), k=6..11 (>= 1.5 m -> 1.0).
    expected_term = np.array([0.0] * 6 + [1.0] * 6, dtype=np.float32)
    np.testing.assert_allclose(ref_term[:, 4], expected_term, atol=0.0)
    np.testing.assert_allclose(ref_term[6:, 0], 1.5, atol=1e-6)
    np.testing.assert_allclose(np.arctan2(ref_term[6:, 3], ref_term[6:, 2]), 0.4, atol=1e-6)

    # 3. is_terminal=False clears col 4 even on short path.
    ref_nonterm = resample_ref_path_5d_np(path_short, np.zeros(2), 0.0, is_terminal=False)
    np.testing.assert_allclose(ref_nonterm[:, 4], 0.0, atol=0.0)
    np.testing.assert_allclose(ref_nonterm[:, :4], ref_term[:, :4], atol=1e-6)

    # 4. stop_req=True and path=None encode all 12 rows at stop pose with is_terminal=1.0.
    p_td = np.array([1.0, 2.0])
    psi_td = math.pi / 2.0
    p_mid = np.array([1.0, 2.12])
    mid_yaw = math.pi / 2.0 + 0.25
    for call_kwargs in (
        {"path": path_long, "stop_req": True, "is_terminal": False},
        {"path": None, "stop_req": False},
    ):
        stop_ref = resample_ref_path_5d_np(
            p_td_xy=p_td,
            psi_td=psi_td,
            p_mid_xy=p_mid,
            mid_yaw=mid_yaw,
            **call_kwargs,
        )
        assert stop_ref.shape == (12, 5) and stop_ref.dtype == np.float32
        # p_mid - p_td = [0, 0.12] in world -> in frame rotated by +pi/2: x_s=0.12, y_s=0.0.
        np.testing.assert_allclose(stop_ref[:, 0], 0.12, atol=1e-6)
        np.testing.assert_allclose(stop_ref[:, 1], 0.0, atol=1e-6)
        np.testing.assert_allclose(stop_ref[:, 2], math.cos(0.25), atol=1e-6)
        np.testing.assert_allclose(stop_ref[:, 3], math.sin(0.25), atol=1e-6)
        np.testing.assert_allclose(stop_ref[:, 4], 1.0, atol=0.0)

    stop_default = resample_ref_path_5d_np(None, p_td, psi_td)
    np.testing.assert_allclose(
        stop_default, np.tile(np.array([0.0, 0.0, 1.0, 0.0, 1.0], np.float32), (12, 1)), atol=1e-6
    )

    # 5. Stationary in-place turn parameterized at 0.5 m/rad.
    turn_psi_loc = np.linspace(0.0, math.pi, 5, dtype=np.float64)
    turn_wp = np.column_stack([np.zeros(5), np.zeros(5), turn_psi_loc])
    turn_path = local_trajectory_to_se2_path_np(turn_wp, np.array([2.0, -1.0]), 0.5)
    assert turn_path.is_stationary
    assert turn_path.total_length == pytest.approx(0.5 * math.pi, abs=1e-12)
    ref_turn = resample_ref_path_5d_np(turn_path, np.array([2.0, -1.0]), 0.5, s_cursor=0.0)
    ang = np.arctan2(ref_turn[:, 3], ref_turn[:, 2])
    # Offsets s_q = 3.0 * k / 11; s_end = 0.5 * pi ~ 1.5708 -> k=0..5 rotating at 2 rad/m.
    for k in range(6):
        s_k = 3.0 * k / 11.0
        assert ang[k] == pytest.approx(2.0 * s_k, abs=1e-5)
        assert ref_turn[k, 4] == 0.0
    for k in range(6, 12):
        assert abs(ang[k]) == pytest.approx(math.pi, abs=1e-5)
        assert ref_turn[k, 4] == 1.0


def test_shift_ref_path_np_se2_invariance():
    """Verify F_L -> F_R shift matches direct resampling in F_R within < 1e-6."""
    s_grid = np.linspace(0.0, 6.0, 31)
    xy = np.stack([s_grid, 0.6 * np.sin(0.8 * s_grid)], axis=1)
    psi = np.cos(0.5 * s_grid) * 0.7
    path = SE2Path(xy=xy, psi=psi, v_ref=np.zeros_like(s_grid))

    p_l = np.array([1.2, -0.35], dtype=np.float64)
    psi_l = 0.42
    p_r = np.array([1.45, -0.58], dtype=np.float64)
    psi_r = -0.18

    # delta = F_R expressed in F_L (left_to_right).
    dp = p_r - p_l
    c_l, s_l = math.cos(psi_l), math.sin(psi_l)
    delta = np.array(
        [
            c_l * dp[0] + s_l * dp[1],
            -s_l * dp[0] + c_l * dp[1],
            wrap_to_pi_np(psi_r - psi_l),
        ],
        dtype=np.float32,
    )

    ref_l = resample_ref_path_5d_np(path, p_l, psi_l, s_cursor=1.0)
    ref_r = resample_ref_path_5d_np(path, p_r, psi_r, s_cursor=1.0)
    shifted = shift_ref_path_np(ref_l, delta)
    assert shifted.dtype == np.float32 and shifted.shape == (12, 5)
    np.testing.assert_allclose(shifted, ref_r, atol=1e-6, rtol=0.0)

    # Batched shift with per-batch deltas.
    ref_batch = np.stack([ref_l, ref_r], axis=0)
    deltas = np.stack([delta, np.zeros(3, dtype=np.float32)], axis=0)
    shifted_batch = shift_ref_path_np(ref_batch, deltas)
    assert shifted_batch.shape == (2, 12, 5) and shifted_batch.dtype == np.float32
    np.testing.assert_allclose(shifted_batch[0], ref_r, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(shifted_batch[1], ref_r, atol=1e-6, rtol=0.0)


def test_grid_cell_centers_and_splat_ref_path_heatmap_np():
    """Verify cell centers, Gaussian peak=1.0, sigma=0.12 decay, unclipped exterior segments, and speed."""
    centers = grid_cell_centers()
    assert centers.shape == (1, 64, 64, 2) and centers.dtype == np.float32
    np.testing.assert_allclose(centers[0, 0, 0], [-0.965, -2.205], atol=1e-6)
    np.testing.assert_allclose(centers[0, 63, 63], [3.445, 2.205], atol=1e-6)
    np.testing.assert_allclose(centers[0, 10, 20], [-1.0 + 0.07 * 10.5, -2.24 + 0.07 * 20.5], atol=1e-6)

    # Straight segment aligned exactly along a cell-center row (y = cell_y).
    ix, iy = 20, 32
    cx, cy = float(centers[0, ix, iy, 0]), float(centers[0, ix, iy, 1])
    ref = np.zeros((12, 5), dtype=np.float32)
    ref[:, 0] = np.linspace(cx - 0.5, cx + 1.5, 12)
    ref[:, 1] = cy
    ref[:, 2] = 1.0
    heat = splat_ref_path_heatmap_np(ref)
    assert heat.shape == (1, 64, 64) and heat.dtype == np.float32
    assert heat[0, ix, iy] == pytest.approx(1.0, abs=1e-6)

    # Transverse Gaussian decay: evaluate at cell (ix, iy + 2) -> dy = 0.14 m.
    dy = float(centers[0, ix, iy + 2, 1]) - cy
    expected_decay = math.exp(-(dy * dy) / (2.0 * EGO_PATH_HEATMAP_SIGMA_M**2))
    assert heat[0, ix, iy + 2] == pytest.approx(expected_decay, abs=1e-5)

    # Unclipped exterior segment check: diagonal (0, 0) -> (6.0, 3.0) passes through (3.0, 1.5).
    # If clipped to [3.48, 2.24], the line slope would shift and miss (3.0, 1.5).
    ref_ext = np.zeros((12, 5), dtype=np.float32)
    t_vals = np.linspace(0.0, 1.0, 12, dtype=np.float32)
    ref_ext[:, 0] = 6.0 * t_vals
    ref_ext[:, 1] = 3.0 * t_vals
    ref_ext[:, 2] = math.cos(math.atan2(3.0, 6.0))
    ref_ext[:, 3] = math.sin(math.atan2(3.0, 6.0))
    heat_ext = splat_ref_path_heatmap_np(ref_ext)

    # Nearest cell to (3.0, 1.5) is i=57 (x=3.025), j=53 (y=1.505).
    q_pt = centers[0, 57, 53]
    u = np.array([6.0, 3.0], dtype=np.float64)
    proj = np.dot(q_pt, u) / np.dot(u, u) * u
    d2_true = float(np.sum((q_pt - proj) ** 2))
    expected_ext = math.exp(-d2_true / (2.0 * EGO_PATH_HEATMAP_SIGMA_M**2))
    assert heat_ext[0, 57, 53] == pytest.approx(expected_ext, abs=1e-5)
    assert heat_ext[0, 57, 53] > 0.99

    # Batched parity check.
    heat_batch = splat_ref_path_heatmap_np(np.stack([ref, ref_ext], axis=0))
    assert heat_batch.shape == (2, 1, 64, 64) and heat_batch.dtype == np.float32
    np.testing.assert_allclose(heat_batch[0], heat, atol=1e-6)
    np.testing.assert_allclose(heat_batch[1], heat_ext, atol=1e-6)

    # Runtime check (single sample with cached cell_xy).
    for _ in range(10):
        splat_ref_path_heatmap_np(ref, cell_xy=centers)
    t0 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        splat_ref_path_heatmap_np(ref, cell_xy=centers)
    ms_per_call = (time.perf_counter() - t0) * 1000.0 / iters
    assert ms_per_call < 2.5, f"splat_ref_path_heatmap_np took {ms_per_call:.3f} ms/call"


def _make_v5_weights(obs_dim: int, seed: int = 13) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    layout = {
        "convs.0": (16, 13, 3, 3),
        "convs.1": (32, 16, 3, 3),
        "convs.2": (48, 32, 3, 3),
        "convs.3": (64, 48, 3, 3),
        "bottleneck": (24, 66, 1, 1),
        "grid_proj": (128, 384),
        "path_fc": (64, 60),
        "state_fc1": (64, obs_dim + 31),
        "state_fc2": (64, 64),
        "head_fc": (128, 128),
        "head_out": (EGO_RAW_DIM, 128),
    }
    weights: dict[str, np.ndarray] = {}
    for key, shape in layout.items():
        weights[f"{key}.weight"] = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        weights[f"{key}.bias"] = rng.normal(0.0, 0.02, size=(shape[0],)).astype(np.float32)
    weights["gru.weight_ih"] = rng.normal(0.0, 0.05, size=(384, 256)).astype(np.float32)
    weights["gru.weight_hh"] = rng.normal(0.0, 0.05, size=(384, 128)).astype(np.float32)
    weights["gru.bias_ih"] = rng.normal(0.0, 0.02, size=(384,)).astype(np.float32)
    weights["gru.bias_hh"] = rng.normal(0.0, 0.02, size=(384,)).astype(np.float32)
    return weights


@pytest.mark.parametrize("obs_dim", [34, 40])
def test_numpy_ego_footstep_sampler_schema_v5(tmp_path: Path, obs_dim: int):
    """Verify schema-v5 forward_raw, parameter count, npz round-trip, and schema-v1..v4 rejection."""
    weights = _make_v5_weights(obs_dim)
    total_params = sum(arr.size for arr in weights.values())
    assert total_params == (297_822 if obs_dim == 40 else 297_438)

    sampler = NumpyEgoFootstepSampler(obs_dim, weights)
    rng = np.random.default_rng(7)
    batch = 3
    inputs_b = tuple(
        rng.normal(0.0, 0.3, size=(batch, *s)).astype(np.float32) for s in sampler.input_shapes
    )
    raw_b, h_b = sampler.forward_raw(*inputs_b)
    assert raw_b.shape == (batch, EGO_RAW_DIM) and raw_b.dtype == np.float32
    assert h_b.shape == (batch, EGO_HIDDEN_DIM) and h_b.dtype == np.float32
    assert np.all(np.isfinite(raw_b)) and np.all(np.isfinite(h_b))

    # Single-sample parity against batched call.
    inputs_0 = tuple(x[0] for x in inputs_b)
    raw_0, h_0 = sampler.forward_raw(*inputs_0)
    assert raw_0.shape == (EGO_RAW_DIM,) and h_0.shape == (EGO_HIDDEN_DIM,)
    np.testing.assert_allclose(raw_0, raw_b[0], atol=1e-5)
    np.testing.assert_allclose(h_0, h_b[0], atol=1e-5)

    # Save & load schema v5 round-trip.
    v5_path = sampler.save_npz(tmp_path / "teacher_v5.npz")
    loaded = NumpyEgoFootstepSampler.load_npz(v5_path)
    raw_loaded, h_loaded = loaded.forward_raw(*inputs_b)
    np.testing.assert_allclose(raw_loaded, raw_b, atol=0.0)
    np.testing.assert_allclose(h_loaded, h_b, atol=0.0)

    # Reject schema v1, v2, v3, v4, and missing version.
    for bad_ver in (1, 2, 3, 4):
        bad_path = tmp_path / f"teacher_v{bad_ver}.npz"
        np.savez_compressed(bad_path, version=bad_ver, obs_dim=obs_dim, **weights)
        with pytest.raises(ValueError, match="Unsupported Teacher weight schema"):
            NumpyEgoFootstepSampler.load_npz(bad_path)

    no_ver_path = tmp_path / "teacher_nover.npz"
    np.savez_compressed(no_ver_path, obs_dim=obs_dim, **weights)
    with pytest.raises(ValueError, match="Unsupported Teacher weight schema"):
        NumpyEgoFootstepSampler.load_npz(no_ver_path)


def test_stance_estimator_ring_lookup_to_ref_path_5d_integration():
    """Verify StanceStateEstimator ring lookup + local_trajectory_to_se2_path_np + 5D resampling."""
    est = StanceStateEstimator()
    td_xy = (1.1, -0.45)
    td_yaw = 0.65
    est.reset(stance_foot=FOOT_LEFT, stance_pos_xy=td_xy, stance_yaw=td_yaw)

    dq = np.zeros(29, dtype=np.float64)
    dt = 0.002  # 500 Hz control loop

    def _q_at(t: float) -> np.ndarray:
        q = DEFAULT_JOINT_POS_29.copy()
        s = min(t, 0.50) / 0.50
        q[0] = -0.32 + 0.16 * s
        q[2] = 0.10 - 0.24 * s
        return q

    def _true_base_pose_no_slip(t: float) -> tuple[np.ndarray, float]:
        q = _q_at(t)
        fk = g1_leg_fk_np(q[:12])
        p_l = fk["left_sole_pos"]
        psi_l = float(fk["left_yaw"])
        yaw_b = float(wrap_to_pi_np(td_yaw - psi_l))
        c, s = math.cos(yaw_b), math.sin(yaw_b)
        px = td_xy[0] - (c * float(p_l[0]) - s * float(p_l[1]))
        py = td_xy[1] - (s * float(p_l[0]) + c * float(p_l[1]))
        return np.array([px, py], dtype=np.float64), yaw_b

    # Phase 1: t in [0.0, 0.50] s at 500 Hz with clean stance (zero slip).
    l_rest = FootImuReading(np.zeros(3), np.array([0.0, 0.0, GRAVITY]), seq=1, valid=True, t_rx=0.0)
    for k in range(251):
        t = k * dt
        q = _q_at(t)
        _, yaw_b = _true_base_pose_no_slip(t)
        q_root = quat_from_angle_axis_np(yaw_b, np.array([0.0, 0.0, 1.0]))
        tau = compute_static_leg_torque_np(
            q[:12], np.array([0.0, 0.0, 343.0]), np.zeros(3), root_quat=q_root
        )
        est.update(
            q, dq, tau, quat_wxyz=q_root, dt=dt, t_now=t,
            left_foot_imu=l_rest, mode=MODE_R_SWING, phi=0.2, allow_stance_switch=False,
        )

    # Phase 2: inject +0.20 rad foot slip after t=0.50 s while planner receives stale t_obs=0.251 s.
    for k in range(1, 101):
        est.ingest_foot_imu(
            FOOT_LEFT,
            gyro=np.array([0.0, 0.0, 1.0]),
            acc=np.array([0.0, 0.0, GRAVITY]),
            dt=0.002,
            t_rx=0.50 + 0.002 * k,
            timestamp_ns=500_000_000 + k * 2_000_000,
            seq=10 + k,
        )
    q_end = _q_at(0.70)
    _, yaw_end_pre_slip = _true_base_pose_no_slip(0.70)
    q_root_end = quat_from_angle_axis_np(yaw_end_pre_slip, np.array([0.0, 0.0, 1.0]))
    tau_end = compute_static_leg_torque_np(
        q_end[:12], np.array([0.0, 0.0, 343.0]), np.zeros(3), root_quat=q_root_end
    )
    out_slip = est.update(
        q_end, dq, tau_end, quat_wxyz=q_root_end, dt=dt, t_now=0.70,
        mode=MODE_R_SWING, phi=0.5, allow_stance_switch=False,
    )
    assert est.dpsi_slip > 0.15
    assert abs(float(wrap_to_pi_np(out_slip.stance_yaw_odom - td_yaw)) - est.dpsi_slip) < 1e-6

    # Look up historical base pose at asynchronous t_obs = 0.251 s (between 50 Hz slots).
    t_obs = 0.251
    base_pos_obs, base_yaw_obs, ok = est.lookup_base_pose(t_obs, t_now=0.70)
    assert ok
    true_pos_obs, true_yaw_obs = _true_base_pose_no_slip(t_obs)
    assert float(np.linalg.norm(base_pos_obs - true_pos_obs)) < 1e-4

    # Straight 3.6 m trajectory in F_base(t_obs) transformed to odom SE2Path and locked F_td (12, 5).
    wp_local = np.stack([np.linspace(0.0, 3.6, 13), np.zeros(13)], axis=1)
    se2_odom = local_trajectory_to_se2_path_np(wp_local, base_pos_obs, base_yaw_obs)
    ref_td = resample_ref_path_5d_np(
        se2_odom,
        est.stance_pos_odom[:2],
        est.stance_yaw_odom,
        s_cursor=0.0,
        is_terminal=False,
    )
    # Compare against exact F_base(t_obs) -> odom -> locked F_td analytical transform.
    s_q = np.linspace(0.0, 3.0, 12)
    c_obs, s_obs = math.cos(true_yaw_obs), math.sin(true_yaw_obs)
    p_odom_ref = true_pos_obs[None, :] + np.stack([s_q * c_obs, s_q * s_obs], axis=1)
    dp_td = p_odom_ref - np.array(td_xy)[None, :]
    c_td, s_td = math.cos(td_yaw), math.sin(td_yaw)
    xy_td_ref = np.stack(
        [c_td * dp_td[:, 0] + s_td * dp_td[:, 1], -s_td * dp_td[:, 0] + c_td * dp_td[:, 1]],
        axis=1,
    )
    psi_td_ref = float(wrap_to_pi_np(true_yaw_obs - td_yaw))
    np.testing.assert_allclose(ref_td[:, :2], xy_td_ref, atol=2e-4)
    np.testing.assert_allclose(ref_td[:, 2], math.cos(psi_td_ref), atol=2e-4)
    np.testing.assert_allclose(ref_td[:, 3], math.sin(psi_td_ref), atol=2e-4)
    np.testing.assert_allclose(ref_td[:, 4], 0.0, atol=0.0)


def test_shift_ego_grid_12ch_scalar_warp_vel_rotation_and_zeros_oob():
    """Verify shift_ego_grid keeps ch[0..9] scalar, rotates ch[10:12] vel by R(-dpsi), and zeroes OOB."""
    from supermimic.planner.ego_sampler_np import shift_ego_grid

    grid = np.zeros((12, 64, 64), dtype=np.float32)
    grid[0, :, :] = 1.0
    grid[2, :, :] = 0.25
    grid[4, :, :] = 1.0
    grid[5, :, :] = 0.5
    grid[6, :, :] = 0.75
    grid[8, :, :] = 0.25
    grid[10, :, :] = 0.60
    grid[11, :, :] = -0.20

    delta = np.array([0.0, 0.0, math.pi / 2.0], dtype=np.float32)
    shifted = shift_ego_grid(grid, delta)
    # Pure scalar fields retain exact values without vector rotation on channels 4..9.
    np.testing.assert_allclose(shifted[4, 24:40, 24:40], 1.0, atol=1e-5)
    np.testing.assert_allclose(shifted[5, 24:40, 24:40], 0.5, atol=1e-5)
    np.testing.assert_allclose(shifted[6, 24:40, 24:40], 0.75, atol=1e-5)
    np.testing.assert_allclose(shifted[8, 24:40, 24:40], 0.25, atol=1e-5)
    # Velocity vector rotates by R(-pi/2): (vx, vy) -> (vy, -vx).
    np.testing.assert_allclose(shifted[10, 24:40, 24:40], -0.20, atol=1e-5)
    np.testing.assert_allclose(shifted[11, 24:40, 24:40], -0.60, atol=1e-5)

    # Large translation exposes OOB region near x_max (row -1): scalar/vel channels = 0.0, esdf [2] = 1.0.
    shifted_t = shift_ego_grid(grid, np.array([1.5, 0.0, 0.35], dtype=np.float32))
    oob_slice = (slice(-3, None), slice(None))
    for ch in (0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        np.testing.assert_allclose(shifted_t[ch][oob_slice], 0.0, atol=1e-6)
    np.testing.assert_allclose(shifted_t[2][oob_slice], 1.0, atol=1e-6)

