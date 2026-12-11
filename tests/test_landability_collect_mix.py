"""Unit tests for pure-PyTorch ``supermimic.data.landability_collect_mix`` (M1.1 collection mix v2).

Covers:
  1. Pure-torch import isolation (zero ``mjlab``, ``mujoco``, ``supermimic.envs``) & constants parity.
  2. ``CollectMixCfg``, ``COLLECT_MIX_PRESETS``, and ``parse_collect_mix`` validation / serialization.
  3. ``assign_env_buckets`` contiguous slice layout, legacy ``round(n * ratio)`` parity, largest-remainder rounding.
  4. ``rel_step_kinematic_mask_torch`` parity with ``planner.landability_np.check_step_kinematics_batch_np``.
  5. ``sample_uniform_feasible_rel_step`` 100k-sample feasibility, swing-speed bound, extreme-start fallback,
     determinism, empty/ND shapes.
  6. ``natural_source_code`` & ``update_source_slots`` state transitions (scalar & tensor ``rep_code``).
  7. CUDA zero-sync (``torch.cuda.set_sync_debug_mode("error")``) & deterministic mode.
  7b. Trainer integration: dataset field propagation, stratified split, ``calib_buckets`` & legacy
      all-255 bit-exact temperature regression, and ``< 50`` bucket N/A slicing.
  8. GPU mixed-collection end-to-end smoke tests (``v2`` & ``legacy``).
"""

from __future__ import annotations

import ast
import importlib.util
import math
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
import torch

from supermimic.data.landability_collect_mix import (
    BOUT_MIXED_RANDOM_ID,
    BUCKET_BOUNDARY,
    BUCKET_MOMENTUM,
    BUCKET_NAME_TO_ID,
    BUCKET_NAMES,
    BUCKET_NATURAL,
    BUCKET_UNIFORM,
    BUCKET_UNKNOWN,
    COLLECT_MIX_PRESETS,
    SRC_BOUNDARY,
    SRC_MOMENTUM_BREAK,
    SRC_NAME_TO_ID,
    SRC_NAMES,
    SRC_NATURAL_BOUT,
    SRC_NATURAL_IID,
    SRC_UNIFORM,
    SRC_UNKNOWN,
    CollectMixCfg,
    assign_env_buckets,
    natural_source_code,
    parse_collect_mix,
    rel_step_kinematic_mask_torch,
    sample_uniform_feasible_rel_step,
    update_source_slots,
)
from supermimic.planner.landability_np import check_step_kinematics_batch_np
from supermimic.planner.types import (
    G1_ELLIPSOID_LIMIT,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_LATERAL_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    G1_V_SWING_MAX,
)
from supermimic.world_model.landability import LandabilityCfg, LandabilityHead
from supermimic.world_model.landability_trainer import (
    LandabilityDataset,
    LandabilityTrainer,
    _concat_datasets,
    evaluate_landability,
    fit_temperature,
    format_gate_report,
    split_train_val_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
CLI_SCRIPT = REPO_ROOT / "scripts/train/train_landability.py"
V3_POLICY_CKPT = REPO_ROOT / "logs/footstep_walk_v3_2gpu/ckpt_0060000.pt"
CUDA_AVAILABLE = torch.cuda.is_available()
MJLAB_AVAILABLE = importlib.util.find_spec("mjlab") is not None
GPU_COLLECT_AVAILABLE = CUDA_AVAILABLE and MJLAB_AVAILABLE and V3_POLICY_CKPT.is_file()


# ---------------------------------------------------------------------------
# 1. Pure-Torch Import Isolation & Constants Parity
# ---------------------------------------------------------------------------


def test_import_isolation_and_constants_parity():
    """landability_collect_mix has zero mjlab/mujoco/envs imports and matches footstep_sampler constants."""
    env = dict(os.environ)
    env.pop("MUJOCO_GL", None)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)
    code = (
        "import sys, torch\n"
        "import supermimic.data.landability_collect_mix as m\n"
        "for mod in ('mjlab', 'mujoco', 'supermimic.envs'):\n"
        "    assert mod not in sys.modules, f'unexpected import: {mod}'\n"
        "cfg = m.parse_collect_mix('v2')\n"
        "b = m.assign_env_buckets(20, cfg)\n"
        "assert b.shape == (20,) and b.dtype == torch.uint8\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    # AST check guarantees no lazy/hidden imports of forbidden packages either.
    src_path = SRC_ROOT / "supermimic/data/landability_collect_mix.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in ("mjlab", "mujoco")
                assert not alias.name.startswith("supermimic.envs")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in ("mjlab", "mujoco")
            assert not node.module.startswith("supermimic.envs")

    # Verify BOUT_MIXED_RANDOM_ID against footstep_sampler (in test only).
    from supermimic.envs.footstep_sampler import BOUT_MIXED_RANDOM

    assert BOUT_MIXED_RANDOM_ID == BOUT_MIXED_RANDOM == 7

    # Canonical numeric IDs and bijective name maps.
    assert (BUCKET_NATURAL, BUCKET_MOMENTUM, BUCKET_UNIFORM, BUCKET_BOUNDARY, BUCKET_UNKNOWN) == (
        0,
        1,
        2,
        3,
        255,
    )
    assert (
        SRC_NATURAL_BOUT,
        SRC_NATURAL_IID,
        SRC_MOMENTUM_BREAK,
        SRC_UNIFORM,
        SRC_BOUNDARY,
        SRC_UNKNOWN,
    ) == (0, 1, 2, 3, 4, 255)
    assert BUCKET_NAMES == {
        0: "natural",
        1: "momentum",
        2: "uniform",
        3: "boundary",
        255: "unknown",
    }
    assert BUCKET_NAME_TO_ID == {v: k for k, v in BUCKET_NAMES.items()}
    assert SRC_NAMES == {
        0: "natural_bout",
        1: "natural_iid",
        2: "momentum_break",
        3: "uniform",
        4: "boundary",
        255: "unknown",
    }
    assert SRC_NAME_TO_ID == {v: k for k, v in SRC_NAMES.items()}


# ---------------------------------------------------------------------------
# 2. CollectMixCfg, Presets & parse_collect_mix
# ---------------------------------------------------------------------------


def test_collect_mix_cfg_presets_and_parser():
    """Validates presets, k=v CSV, 4-float CSV, round-trip dict, and error rejection."""
    v2 = COLLECT_MIX_PRESETS["v2"]
    assert (v2.natural, v2.momentum, v2.uniform, v2.boundary) == pytest.approx((0.40, 0.25, 0.20, 0.15))
    assert not v2.is_legacy_compatible
    assert v2.break_prob_fast == pytest.approx(0.40)
    assert v2.break_prob_slow == pytest.approx(0.10)
    assert v2.break_speed_thresh == pytest.approx(0.25)
    assert v2.break_abrupt_u1_prob == pytest.approx(0.50)
    assert v2.break_stop_prob == pytest.approx(0.15)
    assert v2.uniform_abrupt_u1_prob == pytest.approx(0.25)
    assert v2.uniform_stop_prob == pytest.approx(0.12)
    assert v2.uniform_rejection_k == 16

    # Frozen dataclass immutability & dict round-trip.
    with pytest.raises(FrozenInstanceError):
        v2.natural = 0.5  # type: ignore[misc]
    assert CollectMixCfg.from_dict(v2.to_dict()) == v2

    # Legacy preset / None / "" use legacy_boundary_ratio.
    for spec in (None, "", "  ", "legacy", "LEGACY"):
        cfg_leg = parse_collect_mix(spec, legacy_boundary_ratio=0.20)
        assert cfg_leg == CollectMixCfg(natural=0.80, momentum=0.0, uniform=0.0, boundary=0.20)
        assert cfg_leg.is_legacy_compatible
    assert parse_collect_mix("legacy", legacy_boundary_ratio=0.0) == COLLECT_MIX_PRESETS["legacy"]
    assert parse_collect_mix("legacy", legacy_boundary_ratio=1.0).boundary == pytest.approx(1.0)

    # Named preset & custom formats produce identical CollectMixCfg.
    assert parse_collect_mix("v2", legacy_boundary_ratio=0.99) == v2
    assert parse_collect_mix("V2") == v2
    assert parse_collect_mix("natural=0.40,momentum=0.25,uniform=0.20,boundary=0.15") == v2
    assert parse_collect_mix("0.40, 0.25, 0.20, 0.15") == v2

    # Subset k=v defaults omitted ratios to 0.0 and supports B/C param overrides.
    sub = parse_collect_mix("natural=0.6,uniform=0.4,uniform_stop_prob=0.2,uniform_rejection_k=8")
    assert (sub.natural, sub.momentum, sub.uniform, sub.boundary) == pytest.approx((0.6, 0.0, 0.4, 0.0))
    assert sub.uniform_stop_prob == pytest.approx(0.2)
    assert sub.uniform_rejection_k == 8

    # Invalid configs / specs raise ValueError / TypeError.
    with pytest.raises(ValueError, match="sum to 1.0"):
        CollectMixCfg(natural=0.5, momentum=0.3, uniform=0.1, boundary=0.05)
    with pytest.raises(ValueError):
        CollectMixCfg(natural=1.1, momentum=-0.1, uniform=0.0, boundary=0.0)
    with pytest.raises(ValueError):
        CollectMixCfg(natural=1.0, break_prob_fast=1.2)
    with pytest.raises(ValueError):
        CollectMixCfg(natural=1.0, break_speed_thresh=-0.1)
    with pytest.raises(ValueError):
        CollectMixCfg(natural=1.0, uniform_rejection_k=0)
    with pytest.raises(TypeError):
        CollectMixCfg(natural=1.0, uniform_rejection_k=True)  # type: ignore[arg-type]

    for bad_spec in (
        "unknown_preset",
        "natural=0.5,",
        "natural=0.5,natural=0.5",
        "natural=0.5,foo=0.5",
        "natural=0.5,0.5",
        "0.5,0.5,0.0",
        "0.5,abc,0.25,0.25",
        "natural=abc,boundary=1.0",
        "natural=1.0,uniform_rejection_k=abc",
    ):
        with pytest.raises(ValueError):
            parse_collect_mix(bad_spec)
    with pytest.raises(ValueError):
        parse_collect_mix("legacy", legacy_boundary_ratio=1.5)


# ---------------------------------------------------------------------------
# 3. assign_env_buckets
# ---------------------------------------------------------------------------


def test_assign_env_buckets_order_rounding_and_legacy_parity():
    """Checks contiguous [boundary|uniform|momentum|natural] order, legacy round parity, and largest-remainder."""
    v2 = COLLECT_MIX_PRESETS["v2"]

    # Empty batch.
    b0 = assign_env_buckets(0, v2)
    assert b0.shape == (0,) and b0.dtype == torch.uint8

    with pytest.raises(ValueError):
        assign_env_buckets(-1, v2)
    with pytest.raises(ValueError):
        assign_env_buckets(True, v2)  # type: ignore[arg-type]

    # Exact integer split for n=20 with v2 (0.15/0.20/0.25/0.40 -> 3/4/5/8).
    b20 = assign_env_buckets(20, v2)
    assert b20.dtype == torch.uint8
    assert b20.tolist() == (
        [BUCKET_BOUNDARY] * 3
        + [BUCKET_UNIFORM] * 4
        + [BUCKET_MOMENTUM] * 5
        + [BUCKET_NATURAL] * 8
    )

    # Large n=4096 with v2: raw = [614.4, 819.2, 1024.0, 1638.4] -> floors 614, 819, 1024, 1638 (sum 4095);
    # rem = [0.4, 0.2, 0.0, 0.4]; tie-break favors larger ratio (natural=0.40 > boundary=0.15) -> +1 to natural.
    b4096 = assign_env_buckets(4096, v2)
    assert b4096.shape == (4096,)
    assert int((b4096 == BUCKET_BOUNDARY).sum()) == 614
    assert int((b4096 == BUCKET_UNIFORM).sum()) == 819
    assert int((b4096 == BUCKET_MOMENTUM).sum()) == 1024
    assert int((b4096 == BUCKET_NATURAL).sum()) == 1639
    # Strictly contiguous slices in fixed order [boundary | uniform | momentum | natural].
    assert (b4096[:614] == BUCKET_BOUNDARY).all()
    assert (b4096[614 : 614 + 819] == BUCKET_UNIFORM).all()
    assert (b4096[614 + 819 : 614 + 819 + 1024] == BUCKET_MOMENTUM).all()
    assert (b4096[614 + 819 + 1024 :] == BUCKET_NATURAL).all()

    # Zero-ratio buckets ALWAYS receive 0 envs, even for small n=1..15.
    cfg_no_bnd = CollectMixCfg(natural=0.5, momentum=0.3, uniform=0.2, boundary=0.0)
    for n in range(1, 16):
        bn = assign_env_buckets(n, cfg_no_bnd)
        assert bn.shape == (n,)
        assert int((bn == BUCKET_BOUNDARY).sum()) == 0
        # Verify monotonicity in slice order [boundary=3 -> uniform=2 -> momentum=1 -> natural=0]: non-increasing!
        if n > 1:
            assert bool((bn[1:] <= bn[:-1]).all().item())

    # Legacy 2-bucket exact parity with Python round(n * boundary), including .5 half-integers.
    for ratio in (0.0, 0.15, 0.20, 0.25, 0.50, 1.0):
        cfg_leg = parse_collect_mix("legacy", legacy_boundary_ratio=ratio)
        for n in (1, 2, 5, 6, 10, 11, 64, 256):
            bl = assign_env_buckets(n, cfg_leg)
            exp_nb = min(n, max(0, round(n * ratio)))
            assert int((bl == BUCKET_BOUNDARY).sum()) == exp_nb
            assert int((bl == BUCKET_NATURAL).sum()) == n - exp_nb
            assert int((bl == BUCKET_UNIFORM).sum()) == 0
            assert int((bl == BUCKET_MOMENTUM).sum()) == 0
            assert (bl[:exp_nb] == BUCKET_BOUNDARY).all()
            assert (bl[exp_nb:] == BUCKET_NATURAL).all()


# ---------------------------------------------------------------------------
# 4. rel_step_kinematic_mask_torch Parity with check_step_kinematics_batch_np
# ---------------------------------------------------------------------------


def test_rel_step_kinematic_mask_torch_parity_with_numpy():
    """Bit-exact float64 parity and high-precision float32 parity with check_step_kinematics_batch_np."""
    rng = np.random.default_rng(2026)
    n_near = 160_000
    n_wide = 40_000
    n = n_near + n_wide
    sign_near = rng.choice(np.array([-1.0, 1.0]), size=n_near)
    dx_near = rng.uniform(-0.28, 0.44, size=n_near)
    dy_near = sign_near * rng.uniform(0.10, 0.40, size=n_near)
    dpsi_near = sign_near * rng.uniform(-0.30, 0.55, size=n_near)

    # Also test wrap-to-pi past ±pi and opposite-sign dy rejection.
    sign_wide = rng.choice(np.array([-1.0, 1.0]), size=n_wide)
    dx_wide = rng.uniform(-0.32, 0.48, size=n_wide)
    dy_wide = rng.uniform(-0.46, 0.46, size=n_wide)
    dpsi_wide = sign_wide * rng.uniform(-0.30, 0.55, size=n_wide) + rng.choice(
        np.array([-2.0 * np.pi, 0.0, 2.0 * np.pi]), size=n_wide
    )

    dx_np = np.concatenate([dx_near, dx_wide])
    dy_np = np.concatenate([dy_near, dy_wide])
    dpsi_np = np.concatenate([dpsi_near, dpsi_wide])
    sign_np = np.concatenate([sign_near, sign_wide])

    ref_mask = check_step_kinematics_batch_np(dx_np, dy_np, dpsi_np, sign_np)
    assert 0.20 < ref_mask.mean() < 0.70  # sanity: exercises both True and False thoroughly

    # Float64 torch matches NumPy float64 bit-for-bit on all 200k points.
    mask_f64 = rel_step_kinematic_mask_torch(
        torch.from_numpy(dx_np),
        torch.from_numpy(dy_np),
        torch.from_numpy(dpsi_np),
        torch.from_numpy(sign_np),
    ).numpy()
    assert np.array_equal(mask_f64, ref_mask)

    # Float32 torch agrees with float64 NumPy to >99.99% (only measure-zero fp32 rounding on boundary).
    mask_f32 = rel_step_kinematic_mask_torch(
        torch.from_numpy(dx_np.astype(np.float32)),
        torch.from_numpy(dy_np.astype(np.float32)),
        torch.from_numpy(dpsi_np.astype(np.float32)),
        torch.from_numpy(sign_np.astype(np.float32)),
    ).numpy()
    mismatch = int(np.sum(mask_f32 != ref_mask))
    assert mismatch <= 20, f"unexpected fp32 vs fp64 mismatch count: {mismatch}/{n}"

    # Verify exact ellipsoid boundary (<= 1.35, no +1e-6) and neutral stance acceptance.
    sign_t = torch.tensor([1.0, -1.0], dtype=torch.float64)
    z = torch.zeros(2, dtype=torch.float64)
    assert bool(rel_step_kinematic_mask_torch(z, sign_t * G1_NOMINAL_STANCE_WIDTH, z, sign_t).all())

    # Construct a point with ell == G1_ELLIPSOID_LIMIT + 5e-7 (inside box, outside ellipsoid).
    # Choose dy = 0.24 + 0.16 * sqrt(0.5) (within [0.15, 0.36] since 0.24 + 0.1131 = 0.3531), dpsi = 0,
    # and dx = G1_MAX_DX_FWD * sqrt(G1_ELLIPSOID_LIMIT - 0.5 + 5e-7) = 0.38 * 0.92195... = 0.3503 (inside box).
    dy_ell = G1_NOMINAL_STANCE_WIDTH + 0.16 * np.sqrt(0.5)
    dx_in = G1_MAX_DX_FWD * np.sqrt(G1_ELLIPSOID_LIMIT - 0.5 - 5.0e-7)
    dx_out = G1_MAX_DX_FWD * np.sqrt(G1_ELLIPSOID_LIMIT - 0.5 + 5.0e-7)
    for dx_val, exp in ((dx_in, True), (dx_out, False)):
        m_np = bool(check_step_kinematics_batch_np(dx_val, dy_ell, 0.0, 1.0))
        m_th = bool(
            rel_step_kinematic_mask_torch(
                torch.tensor(dx_val, dtype=torch.float64),
                torch.tensor(dy_ell, dtype=torch.float64),
                torch.tensor(0.0, dtype=torch.float64),
                torch.tensor(1.0, dtype=torch.float64),
            ).item()
        )
        assert m_np is exp and m_th is exp

    # Reverse F_land anti-crossover corner rejected even when stance-frame box holds.
    # sign_y=+1, dx=+0.35, dy=+0.155, dpsi=+0.44 -> sin(0.44)*0.35 - cos(0.44)*0.155 = +0.008 > -0.15 -> False.
    assert not bool(
        rel_step_kinematic_mask_torch(
            torch.tensor(0.35), torch.tensor(0.155), torch.tensor(0.44), torch.tensor(1.0)
        ).item()
    )


# ---------------------------------------------------------------------------
# 5. sample_uniform_feasible_rel_step (100k samples + edge cases)
# ---------------------------------------------------------------------------


def test_sample_uniform_feasible_rel_step_100k_constraints_and_edge_cases():
    """100k uniform samples pass kinematics & swing-speed limits; extreme starts fall back cleanly."""
    n = 100_000
    gen = torch.Generator().manual_seed(12345)
    sign_y = torch.where(
        torch.rand(n, generator=gen) < 0.5,
        torch.ones(n, dtype=torch.float32),
        -torch.ones(n, dtype=torch.float32),
    )
    # Realistic swinging-foot start positions in target stance frame (behind/beside stance foot).
    sw_x = -0.28 + 0.36 * torch.rand(n, generator=gen)  # [-0.28, +0.08]
    sw_y = sign_y * (0.16 + 0.16 * torch.rand(n, generator=gen))  # same side as swing foot
    sw_xy = torch.stack([sw_x, sw_y], dim=-1)

    dx, dy, dpsi, t_dur = sample_uniform_feasible_rel_step(sign_y, sw_xy, k=16, generator=gen)
    assert dx.shape == (n,) and dy.shape == (n,) and dpsi.shape == (n,) and t_dur.shape == (n,)
    assert torch.isfinite(dx).all() and torch.isfinite(dy).all()
    assert torch.isfinite(dpsi).all() and torch.isfinite(t_dur).all()

    # 100% pass NumPy canonical kinematic mask.
    kin_np = check_step_kinematics_batch_np(
        dx.numpy(), dy.numpy(), dpsi.numpy(), sign_y.numpy()
    )
    assert bool(kin_np.all()), f"{int((~kin_np).sum())} / {n} samples failed check_step_kinematics_batch_np"

    # 100% obey timing range [G1_STEP_T_MIN, G1_STEP_T_MAX].
    assert bool(((t_dur >= G1_STEP_T_MIN - 1e-6) & (t_dur <= G1_STEP_T_MAX + 1e-6)).all().item())

    # Identify exact neutral fallback rows (measure-zero for continuous uniform draws).
    is_neutral_fb = (dx == 0.0) & (dy == sign_y * G1_NOMINAL_STANCE_WIDTH) & (dpsi == 0.0)
    fb_rate = float(is_neutral_fb.float().mean().item())
    assert fb_rate < 1.0e-3, f"unexpectedly high neutral fallback rate: {fb_rate:.4%}"

    # All non-fallback rows obey swing-speed limit chord / t_dur <= G1_V_SWING_MAX.
    chord = torch.hypot(dx - sw_xy[:, 0], dy - sw_xy[:, 1])
    speed = chord / t_dur
    non_fb = ~is_neutral_fb
    assert float(speed[non_fb].max().item()) <= G1_V_SWING_MAX + 1.0e-5

    # Coverage & uniformity checks: |dy| outside 0.24 ± 0.05 >= 40% and 10-bin dx / signed dpsi histograms non-empty.
    abs_dy = dy.abs()
    outside_nominal_frac = float(((abs_dy - G1_NOMINAL_STANCE_WIDTH).abs() > 0.05).float().mean().item())
    assert outside_nominal_frac >= 0.40, (
        f"expected >= 40% samples with |dy| outside 0.24 +/- 0.05, got {outside_nominal_frac:.3%}"
    )

    hist_dx, _ = np.histogram(dx.numpy(), bins=10, range=(-G1_MAX_DX_BWD, G1_MAX_DX_FWD))
    assert bool((hist_dx > 0).all()), f"empty dx histogram bin(s): {hist_dx.tolist()}"

    yaw_s = sign_y * dpsi
    hist_yaw, _ = np.histogram(
        yaw_s.numpy(), bins=10, range=(-G1_MAX_DPSI_INWARD, G1_MAX_DPSI_OUTWARD)
    )
    assert bool((hist_yaw > 0).all()), f"empty signed dpsi histogram bin(s): {hist_yaw.tolist()}"

    assert float(dx.min().item()) < -G1_MAX_DX_BWD + 0.02
    assert float(dx.max().item()) > G1_MAX_DX_FWD - 0.02
    lat = sign_y * dy
    assert float(lat.min().item()) < G1_MIN_LATERAL_Y + 0.01
    assert float(lat.max().item()) > G1_MAX_LATERAL_Y - 0.01
    assert float(yaw_s.min().item()) < -G1_MAX_DPSI_INWARD + 0.02
    assert float(yaw_s.max().item()) > G1_MAX_DPSI_OUTWARD - 0.02
    assert float(t_dur.min().item()) < G1_STEP_T_MIN + 0.01
    assert float(t_dur.max().item()) > G1_STEP_T_MAX - 0.01

    # Extreme unreachable swing_start_xy -> clean neutral fallback with t_dur == G1_STEP_T_MAX.
    ext_sign = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32)
    ext_sw = torch.tensor([[-5.0, 0.24], [4.0, -0.24], [0.0, -3.0], [2.5, 2.5]], dtype=torch.float32)
    dx_e, dy_e, dpsi_e, t_e = sample_uniform_feasible_rel_step(
        ext_sign, ext_sw, k=16, generator=torch.Generator().manual_seed(7)
    )
    torch.testing.assert_close(dx_e, torch.zeros(4))
    torch.testing.assert_close(dy_e, ext_sign * G1_NOMINAL_STANCE_WIDTH)
    torch.testing.assert_close(dpsi_e, torch.zeros(4))
    torch.testing.assert_close(t_e, torch.full((4,), G1_STEP_T_MAX))

    # Empty batch (N=0), 2-D batch shape, k=1, and bad inputs.
    dx0, dy0, dpsi0, t0 = sample_uniform_feasible_rel_step(
        torch.empty(0), torch.empty(0, 2), k=16
    )
    assert dx0.shape == (0,) and dy0.shape == (0,) and dpsi0.shape == (0,) and t0.shape == (0,)

    s2d = torch.ones(4, 8)
    sw2d = torch.zeros(4, 8, 2)
    sw2d[..., 1] = 0.24
    dx2, dy2, dpsi2, t2 = sample_uniform_feasible_rel_step(s2d, sw2d, k=1)
    assert dx2.shape == (4, 8) and dy2.shape == (4, 8) and dpsi2.shape == (4, 8) and t2.shape == (4, 8)

    with pytest.raises(ValueError):
        sample_uniform_feasible_rel_step(torch.ones(2), torch.zeros(2, 2), k=0)
    with pytest.raises(ValueError):
        sample_uniform_feasible_rel_step(torch.ones(2), torch.zeros(2, 3), k=4)


def test_sample_uniform_feasible_rel_step_deterministic_reproducibility():
    """Deterministic mode + seeded generator yields identical draws."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        sign_y = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        sw_xy = torch.tensor([
            [-0.1, 0.24], [-0.15, -0.22], [0.0, 0.26], [-0.2, -0.24], [-0.05, 0.20], [0.05, -0.24]
        ])
        out_a = sample_uniform_feasible_rel_step(sign_y, sw_xy, k=16, generator=torch.Generator().manual_seed(99))
        out_b = sample_uniform_feasible_rel_step(sign_y, sw_xy, k=16, generator=torch.Generator().manual_seed(99))
        for ta, tb in zip(out_a, out_b, strict=True):
            assert torch.equal(ta, tb)
    finally:
        torch.use_deterministic_algorithms(prev_det)


# ---------------------------------------------------------------------------
# 6. natural_source_code & update_source_slots
# ---------------------------------------------------------------------------


def test_natural_source_code_and_update_source_slots():
    """Verifies bout->source mapping and all update_source_slots state transitions (scalar & tensor rep_code)."""
    bouts = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    nat = natural_source_code(bouts)
    assert nat.dtype == torch.uint8
    assert nat.tolist() == [SRC_NATURAL_BOUT] * 7 + [SRC_NATURAL_IID]

    # 6 envs exercising distinct transitions simultaneously with per-env tensor rep_code:
    # env 0: mid-swing (no cont, no exit, no rep) -> unchanged
    # env 1: natural cont_step -> u2 shifts to u1, fresh nat -> u2
    # env 2: DS exit (no rep) -> fresh nat -> both u1 & u2
    # env 3: Bucket B cont_step (break u2 only) -> prior u2 (SRC_MOMENTUM_BREAK) -> u1, rep -> u2
    # env 4: Bucket C cont_step (abrupt u1 + u2) -> both SRC_UNIFORM
    # env 5: Bucket D DS exit (rep u1 + u2) -> both SRC_BOUNDARY
    src_u1 = torch.tensor(
        [SRC_NATURAL_BOUT, SRC_NATURAL_BOUT, SRC_UNKNOWN, SRC_NATURAL_BOUT, SRC_NATURAL_IID, SRC_UNKNOWN],
        dtype=torch.uint8,
    )
    src_u2 = torch.tensor(
        [SRC_NATURAL_IID, SRC_MOMENTUM_BREAK, SRC_UNKNOWN, SRC_MOMENTUM_BREAK, SRC_UNIFORM, SRC_UNKNOWN],
        dtype=torch.uint8,
    )
    did_cont = torch.tensor([False, True, False, True, True, False])
    did_exit = torch.tensor([False, False, True, False, False, True])
    nat_u2 = torch.tensor(
        [SRC_NATURAL_BOUT, SRC_NATURAL_IID, SRC_NATURAL_BOUT, SRC_NATURAL_BOUT, SRC_NATURAL_BOUT, SRC_NATURAL_IID],
        dtype=torch.uint8,
    )
    rep_u1 = torch.tensor([False, False, False, False, True, True])
    rep_u2 = torch.tensor([False, False, False, True, True, True])
    rep_code_vec = torch.tensor(
        [SRC_UNKNOWN, SRC_UNKNOWN, SRC_UNKNOWN, SRC_MOMENTUM_BREAK, SRC_UNIFORM, SRC_BOUNDARY],
        dtype=torch.uint8,
    )

    out_u1, out_u2 = update_source_slots(
        src_u1,
        src_u2,
        did_cont=did_cont,
        did_exit_ds=did_exit,
        natural_u2_code=nat_u2,
        rep_u1=rep_u1,
        rep_u2=rep_u2,
        rep_code=rep_code_vec,
    )
    assert out_u1.dtype == torch.uint8 and out_u2.dtype == torch.uint8
    assert out_u1.tolist() == [
        SRC_NATURAL_BOUT,    # env 0 unchanged
        SRC_MOMENTUM_BREAK,  # env 1 shifted from prior u2
        SRC_NATURAL_BOUT,    # env 2 DS exit -> natural
        SRC_MOMENTUM_BREAK,  # env 3 shifted from prior u2
        SRC_UNIFORM,         # env 4 abrupt u1 override
        SRC_BOUNDARY,        # env 5 DS exit + override
    ]
    assert out_u2.tolist() == [
        SRC_NATURAL_IID,     # env 0 unchanged
        SRC_NATURAL_IID,     # env 1 fresh natural u2
        SRC_NATURAL_BOUT,    # env 2 DS exit -> natural
        SRC_MOMENTUM_BREAK,  # env 3 u2 override
        SRC_UNIFORM,         # env 4 u2 override
        SRC_BOUNDARY,        # env 5 u2 override
    ]

    # Scalar int rep_code + closing-stop promotion (did_cont=True, rep_u1=False, rep_u2=False).
    s1, s2 = update_source_slots(
        torch.tensor([SRC_NATURAL_BOUT, SRC_UNIFORM], dtype=torch.uint8),
        torch.tensor([SRC_MOMENTUM_BREAK, SRC_BOUNDARY], dtype=torch.uint8),
        did_cont=torch.tensor([True, True]),
        did_exit_ds=torch.tensor([False, False]),
        natural_u2_code=torch.tensor([SRC_NATURAL_BOUT, SRC_NATURAL_IID], dtype=torch.uint8),
        rep_u1=torch.tensor([False, True]),
        rep_u2=torch.tensor([False, True]),
        rep_code=SRC_BOUNDARY,
    )
    assert s1.tolist() == [SRC_MOMENTUM_BREAK, SRC_BOUNDARY]
    assert s2.tolist() == [SRC_NATURAL_BOUT, SRC_BOUNDARY]


# ---------------------------------------------------------------------------
# 7. CUDA Zero-Sync & Determinism
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA unavailable")
def test_collect_mix_cuda_zero_sync_and_deterministic():
    """All hot-path helpers perform zero GPU->CPU syncs on CUDA under deterministic mode."""
    dev = torch.device("cuda")
    n = 64
    gen = torch.Generator(device=dev).manual_seed(42)

    buckets = assign_env_buckets(n, COLLECT_MIX_PRESETS["v2"], device=dev)
    assert buckets.device.type == "cuda" and buckets.dtype == torch.uint8

    sign_y = torch.where(torch.arange(n, device=dev) % 2 == 0, torch.ones(n, device=dev), -torch.ones(n, device=dev))
    sw_xy = torch.stack([torch.full((n,), -0.1, device=dev), sign_y * 0.24], dim=-1)
    bouts = torch.arange(n, device=dev) % 8
    src_u1 = torch.full((n,), SRC_NATURAL_BOUT, dtype=torch.uint8, device=dev)
    src_u2 = torch.full((n,), SRC_NATURAL_IID, dtype=torch.uint8, device=dev)
    did_cont = (torch.arange(n, device=dev) % 3) == 0
    did_exit = (torch.arange(n, device=dev) % 5) == 0
    rep_u1 = (torch.arange(n, device=dev) % 7) == 0
    rep_u2 = did_cont | did_exit
    rep_code = torch.full((n,), SRC_UNIFORM, dtype=torch.uint8, device=dev)

    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_sync = torch.cuda.get_sync_debug_mode()
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_sync_debug_mode("error")
    try:
        dx, dy, dpsi, t_dur = sample_uniform_feasible_rel_step(sign_y, sw_xy, k=16, generator=gen)
        mask = rel_step_kinematic_mask_torch(dx, dy, dpsi, sign_y)
        nat = natural_source_code(bouts)
        nu1, nu2 = update_source_slots(
            src_u1,
            src_u2,
            did_cont=did_cont,
            did_exit_ds=did_exit,
            natural_u2_code=nat,
            rep_u1=rep_u1,
            rep_u2=rep_u2,
            rep_code=rep_code,
        )
        _ = update_source_slots(
            nu1,
            nu2,
            did_cont=did_cont,
            did_exit_ds=did_exit,
            natural_u2_code=nat,
            rep_u1=rep_u1,
            rep_u2=rep_u2,
            rep_code=SRC_MOMENTUM_BREAK,
        )
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync)
        torch.use_deterministic_algorithms(prev_det)

    assert bool(mask.all().item())
    assert bool(((t_dur >= G1_STEP_T_MIN - 1e-6) & (t_dur <= G1_STEP_T_MAX + 1e-6)).all().item())


# ---------------------------------------------------------------------------
# 7b. Trainer Integration: Dataset Fields, Stratified Split, Calib & Slicing
# ---------------------------------------------------------------------------


def _make_synthetic_landability_dataset(
    n_groups: int,
    *,
    env_bucket: torch.Tensor | None = None,
    cmd_source_u1: torch.Tensor | None = None,
    cmd_source_u2: torch.Tensor | None = None,
    pushed_frac: float = 0.15,
    with_mid_swing: bool = True,
    seed: int = 101,
    sha: str = "v3_" + "c" * 61,
) -> LandabilityDataset:
    """Build a deterministic synthetic ``LandabilityDataset`` with grouped start/mid snapshots."""
    gen = torch.Generator().manual_seed(seed)
    g = int(n_groups)
    feats_start = torch.randn((g, 71), generator=gen, dtype=torch.float32) * 0.5
    feats_start[:, 0] = 1.0
    feats_start[:, 1:3] = 0.0
    feats_start[:, 70] = 1.0

    score = 1.5 * feats_start[:, 59] - 1.2 * feats_start[:, 60] + 0.3 * torch.randn(g, generator=gen)
    feas_g = (score > 0.0).to(dtype=torch.float32)
    fell_g = score < -1.0
    margins_g = torch.full((g, 7), 0.02, dtype=torch.float32)
    margins_g[:, 2] = torch.where(fell_g, torch.full((g,), 0.45), torch.full((g,), 0.12))
    margins_g[:, 6] = fell_g.to(dtype=torch.float32)

    pushed_g = torch.rand(g, generator=gen) < pushed_frac
    retargeted_g = torch.rand(g, generator=gen) < 0.2
    gid_g = torch.arange(g, dtype=torch.int64)

    if with_mid_swing:
        feats_mid = feats_start + 0.05 * torch.randn((g, 71), generator=gen, dtype=torch.float32)
        features = torch.cat([feats_start, feats_mid], dim=0)
        margins = torch.cat([margins_g, margins_g], dim=0)
        feasible = torch.cat([feas_g, feas_g], dim=0)
        fell = torch.cat([fell_g, fell_g], dim=0)
        pushed = torch.cat([pushed_g, pushed_g], dim=0)
        retargeted = torch.cat([retargeted_g, retargeted_g], dim=0)
        is_mid = torch.cat([torch.zeros(g, dtype=torch.bool), torch.ones(g, dtype=torch.bool)], dim=0)
        step_group_id = torch.cat([gid_g, gid_g], dim=0)
        eb = None if env_bucket is None else torch.cat([env_bucket, env_bucket], dim=0)
        su1 = None if cmd_source_u1 is None else torch.cat([cmd_source_u1, cmd_source_u1], dim=0)
        su2 = None if cmd_source_u2 is None else torch.cat([cmd_source_u2, cmd_source_u2], dim=0)
    else:
        features = feats_start
        margins = margins_g
        feasible = feas_g
        fell = fell_g
        pushed = pushed_g
        retargeted = retargeted_g
        is_mid = torch.zeros(g, dtype=torch.bool)
        step_group_id = gid_g
        eb = env_bucket
        su1 = cmd_source_u1
        su2 = cmd_source_u2

    return LandabilityDataset(
        features=features,
        margins=margins,
        feasible=feasible,
        fell=fell,
        pushed_in_step=pushed,
        retargeted_in_step=retargeted,
        is_mid_swing=is_mid,
        step_group_id=step_group_id,
        cmd_source_u1=su1,
        cmd_source_u2=su2,
        env_bucket=eb,
        policy_ckpt_sha=sha,
    )


def test_trainer_dataset_propagation_and_stratified_split() -> None:
    """Dataset defaults to 255, propagates fields in subset/_concat_datasets, and stratifies split."""
    n_g = 100
    eb_g = torch.tensor(
        [BUCKET_NATURAL] * 40
        + [BUCKET_MOMENTUM] * 25
        + [BUCKET_UNIFORM] * 20
        + [BUCKET_BOUNDARY] * 10
        + [BUCKET_UNKNOWN] * 5,
        dtype=torch.uint8,
    )
    su1_g = torch.tensor(
        [SRC_NATURAL_BOUT] * 30
        + [SRC_NATURAL_IID] * 10
        + [SRC_MOMENTUM_BREAK] * 25
        + [SRC_UNIFORM] * 20
        + [SRC_BOUNDARY] * 10
        + [SRC_UNKNOWN] * 5,
        dtype=torch.uint8,
    )
    su2_g = torch.roll(su1_g, shifts=1)

    ds_v2 = _make_synthetic_landability_dataset(
        n_g, env_bucket=eb_g, cmd_source_u1=su1_g, cmd_source_u2=su2_g, pushed_frac=0.10, seed=701
    )
    ds_leg = _make_synthetic_landability_dataset(20, pushed_frac=0.0, with_mid_swing=False, seed=702)

    # Legacy defaults to all-255 uint8.
    for attr in ("cmd_source_u1", "cmd_source_u2", "env_bucket"):
        t = getattr(ds_leg, attr)
        assert t is not None and t.dtype == torch.uint8 and torch.all(t == BUCKET_UNKNOWN)

    # subset and _concat_datasets preserve provenance tensors exactly.
    idx = torch.tensor([0, 41, 66, 86, 96, 100])
    sub = ds_v2.subset(idx)
    assert torch.equal(sub.env_bucket, ds_v2.env_bucket[idx])
    assert torch.equal(sub.cmd_source_u1, ds_v2.cmd_source_u1[idx])
    assert torch.equal(sub.cmd_source_u2, ds_v2.cmd_source_u2[idx])

    cat = _concat_datasets([ds_v2, ds_leg])
    assert len(cat) == len(ds_v2) + len(ds_leg)
    assert torch.equal(cat.env_bucket[: len(ds_v2)], ds_v2.env_bucket)
    assert torch.all(cat.env_bucket[len(ds_v2) :] == BUCKET_UNKNOWN)
    assert torch.all(cat.cmd_source_u1[len(ds_v2) :] == SRC_UNKNOWN)
    assert torch.all(cat.cmd_source_u2[len(ds_v2) :] == SRC_UNKNOWN)

    # Stratified split: every non-empty bucket appears in val & train, zero step_group_id leakage.
    splits = split_train_val_dataset(ds_v2, val_fraction=0.20, seed=42, exclude_pushed_train=True)
    assert set(splits.keys()) == {"train", "val", "val_all", "pushed"}
    assert set(splits["train"].step_group_id.tolist()).isdisjoint(
        set(splits["val_all"].step_group_id.tolist())
    )
    for code in (BUCKET_NATURAL, BUCKET_MOMENTUM, BUCKET_UNIFORM, BUCKET_BOUNDARY, BUCKET_UNKNOWN):
        assert int((splits["val"].env_bucket == code).sum().item()) > 0
        assert int((splits["train"].env_bucket == code).sum().item()) > 0


def test_trainer_calib_buckets_legacy_bit_exact_and_small_slice_na() -> None:
    """Verifies calib_buckets isolation, fixed-seed all-255 legacy bit-exact temperature, and <50 N/A."""
    # 1) Fixed-seed all-255 legacy bit-exact temperature regression.
    ds_leg = _make_synthetic_landability_dataset(120, pushed_frac=0.15, seed=711)
    assert torch.all(ds_leg.env_bucket == BUCKET_UNKNOWN)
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
    torch.manual_seed(777)
    m_leg = LandabilityHead(cfg)
    summary_leg = LandabilityTrainer(m_leg, cfg, device="cpu").fit(ds_leg)
    assert summary_leg["calibration"]["calib_fallback"] is False
    assert summary_leg["splits"]["val_calib"] == summary_leg["splits"]["val"]
    assert summary_leg["val_calib_metrics"]["auroc"] == summary_leg["val_metrics"]["auroc"]

    splits_leg = split_train_val_dataset(ds_leg, val_fraction=0.20, seed=42, exclude_pushed_train=True)
    with torch.no_grad():
        val_logits = m_leg.eval()(splits_leg["val"].features, apply_xi_aug=False).feasible_logit
    ref_cal = fit_temperature(val_logits, splits_leg["val"].feasible, ece_num_bins=cfg.ece_num_bins)
    leg_cal = fit_temperature(
        val_logits,
        splits_leg["val"].feasible,
        ece_num_bins=cfg.ece_num_bins,
        env_bucket=splits_leg["val"].env_bucket,
        calib_buckets=("natural", "unknown"),
    )
    assert summary_leg["calibration"]["temperature"] == ref_cal["temperature"]
    assert leg_cal["temperature"] == ref_cal["temperature"]

    # 2) Multi-bucket calib_buckets filtering: only natural rows calibrate T; boundary rows excluded.
    eb_v2 = torch.tensor(
        [BUCKET_NATURAL] * 80
        + [BUCKET_MOMENTUM] * 40
        + [BUCKET_UNIFORM] * 30
        + [BUCKET_BOUNDARY] * 30,
        dtype=torch.uint8,
    )
    su1_v2 = torch.tensor(
        [SRC_NATURAL_BOUT] * 60
        + [SRC_NATURAL_IID] * 20
        + [SRC_MOMENTUM_BREAK] * 40
        + [SRC_UNIFORM] * 30
        + [SRC_BOUNDARY] * 30,
        dtype=torch.uint8,
    )
    ds_v2 = _make_synthetic_landability_dataset(
        180, env_bucket=eb_v2, cmd_source_u1=su1_v2, cmd_source_u2=su1_v2, pushed_frac=0.0, seed=712
    )
    torch.manual_seed(777)
    m_v2 = LandabilityHead(cfg)
    summary_v2 = LandabilityTrainer(m_v2, cfg, device="cpu", calib_buckets=("natural", "unknown")).fit(
        ds_v2
    )
    assert summary_v2["calibration"]["calib_fallback"] is False
    assert 0 < summary_v2["splits"]["val_calib"] < summary_v2["splits"]["val"]
    splits_v2 = split_train_val_dataset(ds_v2, val_fraction=0.20, seed=42, exclude_pushed_train=True)
    val_nat = splits_v2["val"].subset(splits_v2["val"].env_bucket == BUCKET_NATURAL)
    with torch.no_grad():
        nat_logits = m_v2.eval()(val_nat.features, apply_xi_aug=False).feasible_logit
    nat_cal = fit_temperature(nat_logits, val_nat.feasible, ece_num_bins=cfg.ece_num_bins)
    assert float(m_v2.temperature.item()) == pytest.approx(nat_cal["temperature"], abs=1e-6)

    # 3) Small-sample (< 50) provenance slice reports NaN stats / "N/A" in gate report without error.
    eb_small = torch.tensor([BUCKET_NATURAL] * 60 + [BUCKET_MOMENTUM] * 20, dtype=torch.uint8)
    su1_small = torch.tensor([SRC_NATURAL_BOUT] * 60 + [SRC_MOMENTUM_BREAK] * 20, dtype=torch.uint8)
    ds_small = _make_synthetic_landability_dataset(
        80,
        env_bucket=eb_small,
        cmd_source_u1=su1_small,
        cmd_source_u2=su1_small,
        pushed_frac=0.0,
        with_mid_swing=False,
        seed=713,
    )
    ev = evaluate_landability(m_v2, ds_small, include_buckets=True, min_slice_samples=50, device="cpu")
    b_nat = ev["buckets"]["bucket=natural"]
    b_mom = ev["buckets"]["bucket=momentum"]
    assert b_nat["count"] == 60 and math.isfinite(b_nat["auroc"]) and math.isfinite(b_nat["ece"])
    assert b_mom["count"] == 20 and math.isfinite(b_mom["feasible_rate"])
    assert math.isnan(b_mom["auroc"]) and math.isnan(b_mom["ece"]) and math.isnan(b_mom["brier"])
    assert math.isnan(ev["buckets"]["src_u1=momentum_break"]["auroc"])
    report, _ = format_gate_report(ev, cfg, bucket_metrics=ev, calib_buckets=("natural", "unknown"))
    assert "`bucket=natural`" in report and "`bucket=momentum`" in report
    assert "`bucket=boundary`" not in report and "N/A" in report


# ---------------------------------------------------------------------------
# 8. GPU Mixed-Collection End-to-End Smoke Tests (Reserved for collect-eng)
# ---------------------------------------------------------------------------

_V1_BUFFER_TENSOR_KEYS: tuple[str, ...] = (
    "start_obs_state_core",
    "start_q_legs",
    "start_dq_legs",
    "start_xi_contact",
    "start_query",
    "start_mode",
    "start_phi",
    "start_contacts",
    "mid_obs_state_core",
    "mid_q_legs",
    "mid_dq_legs",
    "mid_xi_contact",
    "mid_query",
    "mid_mode",
    "mid_phi",
    "mid_contacts",
    "mid_valid",
    "retargeted_before_mid",
    "retargeted_after_mid",
    "e_land_xy",
    "e_land_yaw",
    "e_dcm",
    "peak_tilt",
    "max_slip",
    "max_torque_ratio",
    "fell",
    "feasible",
    "end_phi",
    "step_ticks",
    "pushed_in_step",
    "retargeted_in_step",
    "end_contacts",
    "contacts_valid",
    "stance_contact_frac",
    "swing_contact_frac",
    "valid",
)


def _run_collect_cli(out_path: Path, extra_args: list[str]) -> dict:
    """Invoke ``scripts/train/train_landability.py collect`` in an isolated subprocess."""
    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    cmd = [
        sys.executable,
        str(CLI_SCRIPT),
        "collect",
        "--policy-ckpt",
        str(V3_POLICY_CKPT),
        "--out",
        str(out_path),
        "--device",
        "cuda:0",
        "--log-interval",
        "0",
        *extra_args,
    ]
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert proc.returncode == 0, (
        f"collect CLI failed (rc={proc.returncode})\n"
        f"CMD: {cmd}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert out_path.is_file(), f"expected output .pt not written: {out_path}"
    return torch.load(out_path, map_location="cpu", weights_only=False)


@pytest.mark.skipif(
    not GPU_COLLECT_AVAILABLE,
    reason="Requires CUDA, mjlab, and logs/footstep_walk_v3_2gpu/ckpt_0060000.pt",
)
def test_gpu_collect_mix_v2_smoke(tmp_path: Path) -> None:
    """End-to-end GPU collect with --collect-mix v2 populates all 4 buckets and provenance stats."""
    out_pt = tmp_path / "v2_smoke.pt"
    payload = _run_collect_cli(
        out_pt,
        ["--collect-mix", "v2", "--num-envs", "64", "--num-steps", "120", "--seed", "42"],
    )

    assert payload["schema_version"] == 1
    assert payload["label_source"] == "real_sim"
    buf_sd = payload["buffer"]
    assert buf_sd["version"] == 2
    assert payload["collect_args"]["collect_mix_spec"] == "v2"

    tensors = buf_sd["tensors"]
    cap = int(buf_sd["capacity"])
    valid = tensors["valid"][:cap].to(dtype=torch.bool)
    n_valid = int(valid.sum().item())
    assert n_valid > 0

    eb = tensors["env_bucket"][:cap][valid]
    su1 = tensors["cmd_source_u1"][:cap][valid]
    su2 = tensors["cmd_source_u2"][:cap][valid]

    assert not bool((eb == BUCKET_UNKNOWN).any().item()), "found env_bucket == 255 in v2 collect"
    assert not bool((su1 == SRC_UNKNOWN).any().item()), "found cmd_source_u1 == 255 in v2 collect"
    assert not bool((su2 == SRC_UNKNOWN).any().item()), "found cmd_source_u2 == 255 in v2 collect"

    for bid, bname in (
        (BUCKET_NATURAL, "natural"),
        (BUCKET_MOMENTUM, "momentum"),
        (BUCKET_UNIFORM, "uniform"),
        (BUCKET_BOUNDARY, "boundary"),
    ):
        cnt = int((eb == bid).sum().item())
        assert cnt > 0, f"bucket {bname!r} had 0 valid rows in v2 collect smoke"

    stats = payload["stats"]
    for key in (
        "bucket_env_counts",
        "env_bucket_counts",
        "env_bucket_feasible_rate",
        "env_bucket_fell_rate",
        "cmd_source_u1_counts",
        "steps_injected_by_bucket",
        "boundary_env_count",
        "boundary_steps_injected",
        "momentum_steps_injected",
        "uniform_steps_injected",
    ):
        assert key in stats, f"missing expected stats key: {key}"

    for bname in ("natural", "momentum", "uniform", "boundary"):
        assert stats["bucket_env_counts"][bname] > 0
        assert stats["env_bucket_counts"][bname] > 0
        assert bname in stats["env_bucket_feasible_rate"]
        assert bname in stats["env_bucket_fell_rate"]

    assert sum(stats["env_bucket_counts"].values()) == n_valid
    assert sum(stats["cmd_source_u1_counts"].values()) == n_valid
    assert stats["momentum_steps_injected"] > 0
    assert stats["uniform_steps_injected"] > 0
    assert stats["boundary_steps_injected"] > 0


@pytest.mark.skipif(
    not GPU_COLLECT_AVAILABLE,
    reason="Requires CUDA, mjlab, and logs/footstep_walk_v3_2gpu/ckpt_0060000.pt",
)
def test_gpu_collect_legacy_buckets_and_bit_exact_rng(tmp_path: Path) -> None:
    """Legacy GPU collect tags only natural/boundary and preserves bit-exact RNG & plan state."""
    payload = _run_collect_cli(
        tmp_path / "legacy_smoke.pt",
        [
            "--collect-mix",
            "legacy",
            "--boundary-explore-ratio",
            "0.2",
            "--num-envs",
            "64",
            "--num-steps",
            "120",
            "--seed",
            "42",
        ],
    )

    expected_nb = round(64 * 0.2)
    assert expected_nb == 13
    stats = payload["stats"]
    assert stats["boundary_env_count"] == expected_nb
    assert stats["bucket_env_counts"] == {
        "natural": 64 - expected_nb,
        "momentum": 0,
        "uniform": 0,
        "boundary": expected_nb,
    }
    assert stats["momentum_steps_injected"] == 0
    assert stats["uniform_steps_injected"] == 0
    assert stats["boundary_steps_injected"] > 0

    buf_sd = payload["buffer"]
    assert buf_sd["version"] == 2
    cap = int(buf_sd["capacity"])
    tensors = buf_sd["tensors"]
    for k in (*_V1_BUFFER_TENSOR_KEYS, "cmd_source_u1", "cmd_source_u2", "env_bucket"):
        assert k in tensors, f"missing buffer tensor key: {k}"

    valid = tensors["valid"][:cap].to(dtype=torch.bool)
    assert int(valid.sum().item()) > 0
    eb = tensors["env_bucket"][:cap][valid]
    su1 = tensors["cmd_source_u1"][:cap][valid]
    assert bool(((eb == BUCKET_NATURAL) | (eb == BUCKET_BOUNDARY)).all().item())
    assert bool((eb == BUCKET_NATURAL).any().item())
    assert bool((eb == BUCKET_BOUNDARY).any().item())
    assert not bool((su1 == SRC_UNKNOWN).any().item())
    assert bool(
        ((su1 == SRC_NATURAL_BOUT) | (su1 == SRC_NATURAL_IID) | (su1 == SRC_BOUNDARY))
        .all()
        .item()
    )

    # Bit-exact command-level RNG & plan reproducibility (isolated subprocess so mjlab stays lazy).
    # Isolates command RNG from MuJoCo Warp's GPU contact-solver floating-point nondeterminism:
    #   (a) legacy ratio=0.2 is bit-exact across same-seed runs (all 17 plan tensors, counters, RNG);
    #   (b) legacy ratio=0.0 is bit-exact vs unwrapped FootstepWalkCommand (0 extra RNG calls).
    rng_code = f"""
import importlib.util, torch
from mjlab.envs import ManagerBasedRlEnv
from supermimic.data.landability_collect_mix import parse_collect_mix
from supermimic.envs import SuperMimicEnvCfgArgs, make_env_cfg

spec = importlib.util.spec_from_file_location("train_landability_cli", {str(CLI_SCRIPT)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def run_trace(wrap_fn):
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    env_args = SuperMimicEnvCfgArgs(
        npz_files=[], num_envs=64, footstep_walk=True, seed=42, record_transitions=False
    )
    env_cfg = make_env_cfg(env_args)
    env_cfg.commands["motion"] = wrap_fn(env_cfg.commands["motion"])
    env = ManagerBasedRlEnv(env_cfg, device="cuda:0")
    try:
        env.reset()
        cmd = env.command_manager.get_term("motion")
        cmd.set_curriculum(1.0, 0.25)
        torch.manual_seed(12345)
        torch.cuda.manual_seed_all(12345)
        ids = torch.arange(64, device="cuda:0")
        cmd._resample_command(ids)
        env.sim.forward()
        for _ in range(120):
            cmd._update_command(None)
        plan = {{k: v.detach().cpu().clone() for k, v in cmd.plan.items()}}
        inj = int(cmd.boundary_steps_injected.item()) if hasattr(cmd, "boundary_steps_injected") else 0
        src = (
            {{k: v.detach().cpu().clone() for k, v in cmd.collect_step_source.items()}}
            if hasattr(cmd, "collect_step_source")
            else None
        )
        return plan, inj, src, torch.get_rng_state().clone(), torch.cuda.get_rng_state(0).clone()
    finally:
        env.close()

# (a) legacy ratio=0.2 same-seed bit-exactness
w20 = lambda c: mod._make_mixed_collect_command_cfg(
    c, mix_cfg=parse_collect_mix("legacy", legacy_boundary_ratio=0.2), boundary_step_scale=1.0
)
p1, i1, s1, rc1, rg1 = run_trace(w20)
p2, i2, s2, rc2, rg2 = run_trace(w20)
assert i1 == i2 and i1 > 0, (i1, i2)
assert torch.equal(rc1, rc2) and torch.equal(rg1, rg2)
for k in p1:
    assert torch.equal(p1[k], p2[k]), f"legacy 0.2 plan mismatch on {{k}}"
for k in s1:
    assert torch.equal(s1[k], s2[k]), f"legacy 0.2 source mismatch on {{k}}"

# (b) legacy ratio=0.0 bit-exact vs unwrapped FootstepWalkCommand (0 extra RNG calls)
w0 = lambda c: mod._make_mixed_collect_command_cfg(
    c, mix_cfg=parse_collect_mix("legacy", legacy_boundary_ratio=0.0), boundary_step_scale=1.0
)
pu, _, _, rcu, rgu = run_trace(lambda c: c)
p0, i0, s0, rc0, rg0 = run_trace(w0)
assert i0 == 0
assert torch.equal(rcu, rc0) and torch.equal(rgu, rg0)
for k in pu:
    assert torch.equal(pu[k], p0[k]), f"legacy 0.0 plan mismatch vs unwrapped on {{k}}"
"""
    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    proc = subprocess.run(
        [sys.executable, "-c", rng_code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=240,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
