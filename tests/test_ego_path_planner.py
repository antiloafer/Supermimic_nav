"""Comprehensive verification tests for the Ego-Path Thin Planner refactor (Phase R0 + R1 + A/B).

Covers:
  1. Strict AST & subprocess zero-heavy-dependency isolation (``ego_path_planner.py``,
     ``ego_grid.py``, ``ego_sampler_np.py``, ``ego_esdf.py``, ``path_utils.py``, ``core.py``,
     ``sim_sensors.py``, ``sim2sim.py``).
  2. True O(1) ``HOLD_STEP`` fast-path: 0.0% mid-step u1 jitter, zero perception provider calls
     during ``HOLD_STEP``, single-core wall time < 0.05 ms (median/P95 over >= 200 calls),
     immunity to DCM perturbations, and Trigger 1/2 correctness.
  3. Atomic stop lock: once the neural landing pair is committed, subsequent ticks
     stay in ``HOLD_STEP`` straight to ``MODE_DS_STOP`` without replanning;
     loading a new non-stop path via ``set_path(..., reset_state=False)`` clears
     ``_stop_committed`` and executes an in-place turn before stopping again; early/late
     ``stop_req`` respects ``phi > 0.65`` lock on ``u_1``.
  4. Analytic ESDF push guardrail: pushes ``u_1``/``u_2`` along ESDF gradient + clamps kinematics
     when all 3 modes have ``clr_m < 0.0`` without falling back to ``capture_stop``, respects
     ``phi > 0.65`` lock on ``u_1``, and reserves ``capture_stop`` strictly for all-3-modes
     ``p_feasible < 0.35``.
  5. Omnidirectional zero false-veto: in-place turn, lateral strafe,
     and backward ``SE2Path`` all emit valid non-stop walking steps.
  6. Phase R1 ``ego_grid``: azimuth-folded 2.5D ray clearing (D435i 48x36 low/body height-band
     gating, no clearing behind hits, moving obstacle wake clearing with zero blind stripes) and
     10 Hz ``extract_dynamic_obstacle_tubes`` (skips static walls, tracks moving pillar
     ``|v| > 0.08 m/s``, O(1) cache on non-10 Hz ticks, rigid warp on ``roll_on_stance_switch``).
  7. Phase R1 ``ego_sampler_np``: numerical equivalence of optimized ``splat_ref_path_heatmap_np``
     (``max_abs_err < 1e-5`` vs brute-force reference) and ``NumpyEgoFootstepSampler.forward_raw``
     (``max_abs_err < 1e-6`` vs reference & PyTorch).
  8. Dual-mode ``thin`` vs ``legacy`` smoke tests via ``FootstepGoalSource`` and ``sim2sim.py``.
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

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

import supermimic.planner as planner_pkg
from supermimic.deploy.core import DeployConfig, DeployCore, FootstepGoalSource
from supermimic.planner import (
    EGO_PATH_HEATMAP_SIGMA_M,
    EGO_RAW_DIM,
    FOOT_LEFT,
    FOOT_RIGHT,
    HYBRID_TIER_HOLD_STEP,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    DualESDF,
    DynamicObstacleTube,
    EgoPathFootstepPlanner,
    EgoPathPlannerCfg,
    FootstepTarget,
    HybridFootstepPlanner,
    LocalEgoGridBuilder,
    LocalEgoGridCfg,
    NumpyEgoFootstepSampler,
    SE2Path,
    check_step_kinematics_batch_np,
    grid_cell_centers,
    grid_coordinates,
    local_trajectory_to_se2_path_np,
    splat_ref_path_heatmap_np,
    world_to_local_pose_np,
    wrap_to_pi_np,
)
from supermimic.planner.footstep_sampler_np import physical_to_pretanh_np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DEPLOY = REPO_ROOT / "scripts" / "deploy"
if str(SCRIPTS_DEPLOY) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DEPLOY))

TEACHER_BEST_NPZ = REPO_ROOT / "logs" / "ego_teacher_v4_vel6ch" / "teacher_best.npz"
LANDABILITY_GEN2_NPZ = REPO_ROOT / "logs" / "landability_gen2_stable_nopw" / "landability_np.npz"
WALK_GEN2_BUNDLE = REPO_ROOT / "deploy_artifacts" / "footstep_walk_gen2_stable_60k" / "deploy_config.json"
WALK_V3_BUNDLE = REPO_ROOT / "deploy_artifacts" / "footstep_walk_v3_60k" / "deploy_config.json"


# ---------------------------------------------------------------------------
# Helpers & Mock Teachers / Landability Heads
# ---------------------------------------------------------------------------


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
                mods.append(f"{mod}.{alias.name}" if mod else alias.name)
    return mods


class _DeterministicMockTeacher:
    """Minimal mock teacher emitting configurable per-mode 6-step local sequences."""

    obs_dim = 40

    def __init__(
        self,
        *,
        dx: float = 0.24,
        dy_mag: float = 0.24,
        dpsi: float = 0.0,
        step_t: float = 0.42,
        first_left: bool = True,
        mode_steps: list[tuple[float, float, float, float]] | None = None,
        pi_logits: tuple[float, float, float] = (2.0, 0.5, 0.0),
    ) -> None:
        self.stop_logit = -10.0
        self.dx = float(dx)
        self.dy_mag = float(dy_mag)
        self.dpsi = float(dpsi)
        self.step_t = float(step_t)
        self.first_left = bool(first_left)
        self.mode_steps = mode_steps
        self.pi_logits = tuple(float(v) for v in pi_logits)
        self.call_count = 0

    def forward_raw(self, *inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.call_count += 1
        grid, obs = inputs[0], inputs[1]
        h_prev = inputs[-1]
        batched = grid.ndim == 4
        b = int(grid.shape[0]) if batched else 1
        obs_b = obs if batched else obs[None]
        raw = np.zeros((b, EGO_RAW_DIM), dtype=np.float32)
        raw[:, 0:3] = np.asarray(self.pi_logits, dtype=np.float32)
        raw[:, 147:165] = self.stop_logit
        raw[:, -1] = 1.0 if self.first_left else -1.0

        for bi in range(b):
            # Determine initial swing sign (+1 left swing, -1 right swing) from obs e_mode
            is_l = bool(obs_b[bi, 0] > 0.5)
            is_r = bool(obs_b[bi, 1] > 0.5)
            if is_l:
                sign0 = 1.0
            elif is_r:
                sign0 = -1.0
            else:
                sign0 = 1.0 if self.first_left else -1.0
            for m in range(3):
                if self.mode_steps is not None:
                    mdx, mdy_mag, mdpsi, mt = self.mode_steps[m]
                else:
                    mdx, mdy_mag, mdpsi, mt = self.dx, self.dy_mag, self.dpsi, self.step_t
                for k in range(6):
                    s_k = sign0 if (k % 2 == 0) else -sign0
                    # For non-stationary modes, alternate lateral sign cleanly
                    dy_k = s_k * abs(mdy_mag)
                    # Alternate yaw sign on in-place turn only if requested; otherwise apply mdpsi
                    pre = physical_to_pretanh_np(np.array([mdx, dy_k, mdpsi, mt], dtype=np.float64), sign_y=s_k)
                    base = 3 + (m * 6 + k) * 8
                    raw[bi, base : base + 8 : 2] = pre.astype(np.float32)
        h_next = h_prev.astype(np.float32, copy=True)
        return (raw, h_next) if batched else (raw[0], h_next)


class _ConstantLandability:
    """Stub landability head returning fixed feasibility probabilities for testing fall fuse."""

    def __init__(self, probs: tuple[float, float, float]) -> None:
        self.probs = np.asarray(probs, dtype=np.float32)

    def predict(self, x: np.ndarray) -> np.ndarray:
        n = int(x.shape[0])
        out = np.zeros((n, 8), dtype=np.float32)
        out[:, 0] = self.probs[:n]
        return out


def _make_straight_path(length_m: float = 4.0, n_pts: int = 21) -> SE2Path:
    xs = np.linspace(0.0, length_m, n_pts, dtype=np.float64)
    return SE2Path(xy=np.column_stack([xs, np.zeros_like(xs)]), psi=np.zeros_like(xs), v_ref=np.zeros_like(xs))


def _make_stationary_turn_path(
    pos_xy: tuple[float, float],
    yaw_start: float,
    yaw_end: float,
    n_pts: int = 16,
    stationary_yaw_scale: float = 0.5,
) -> SE2Path:
    dyaw = float(wrap_to_pi_np(yaw_end - yaw_start))
    u = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    psi = np.asarray(wrap_to_pi_np(yaw_start + u * dyaw), dtype=np.float64)
    xy = np.tile(np.asarray(pos_xy, dtype=np.float64)[None, :], (n_pts, 1))
    s = u * (stationary_yaw_scale * abs(dyaw))
    return SE2Path(xy=xy, psi=psi, v_ref=np.zeros(n_pts, dtype=np.float64), s=s)


def _splat_bruteforce_ref(
    local_ref_path: np.ndarray,
    *,
    cell_xy: np.ndarray | None = None,
    sigma_m: float = EGO_PATH_HEATMAP_SIGMA_M,
) -> np.ndarray:
    """Independent brute-force exact polyline heatmap splat reference."""
    ref = np.asarray(local_ref_path, dtype=np.float32)
    single = ref.ndim == 2
    if single:
        ref = ref[None]
    q = grid_cell_centers() if cell_xy is None else np.asarray(cell_xy, dtype=np.float32)
    if q.ndim == 3:
        q = q[None]
    pts = ref[..., :2]
    a = pts[:, :-1, :]
    v = pts[:, 1:, :] - a
    l2 = v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1] + np.float32(1e-8)
    batch, h, w = pts.shape[0], q.shape[1], q.shape[2]
    qx, qy = q[..., 0], q[..., 1]
    d2_min = np.full((batch, h, w), np.float32(np.inf), dtype=np.float32)
    for k in range(a.shape[1]):
        vx_k = v[:, k, 0][:, None, None]
        vy_k = v[:, k, 1][:, None, None]
        dx = qx - a[:, k, 0][:, None, None]
        dy = qy - a[:, k, 1][:, None, None]
        alpha = np.clip((dx * vx_k + dy * vy_k) / l2[:, k][:, None, None], np.float32(0.0), np.float32(1.0))
        ex = dx - alpha * vx_k
        ey = dy - alpha * vy_k
        np.minimum(d2_min, ex * ex + ey * ey, out=d2_min)
    heat = np.exp(d2_min * np.float32(-1.0 / (2.0 * sigma_m * sigma_m)))[:, None, :, :]
    return heat[0] if single else heat


def _sampler_bruteforce_ref(sampler: NumpyEgoFootstepSampler, *inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent baseline reference matching pre-R1 ``NumpyEgoFootstepSampler.forward_raw``."""
    single = inputs[0].ndim == 3
    arrays = [np.asarray(x, dtype=np.float32)[None] if single else np.asarray(x, dtype=np.float32) for x in inputs]
    grid, obs, local_ref_path, delta, prev, h_prev = arrays
    batch = grid.shape[0]
    w = sampler.weights

    def _sig(x: np.ndarray) -> np.ndarray:
        return (1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))).astype(np.float32)

    def _silu_ref(x: np.ndarray) -> np.ndarray:
        return (x * _sig(x)).astype(np.float32)

    def _lin(x: np.ndarray, name: str) -> np.ndarray:
        return (x @ w[f"{name}.weight"].T + w[f"{name}.bias"]).astype(np.float32)

    path_heat = _splat_bruteforce_ref(local_ref_path)
    g = np.concatenate((grid, path_heat), axis=1)
    for i in range(4):
        weight = w[f"convs.{i}.weight"]
        bias = w[f"convs.{i}.bias"]
        padded = np.pad(g, ((0, 0), (0, 0), (1, 1), (1, 1)))
        windows = sliding_window_view(padded, (3, 3), axis=(2, 3))[:, :, ::2, ::2]
        cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(batch, windows.shape[2], windows.shape[3], -1)
        g = _silu_ref(cols @ weight.reshape(weight.shape[0], -1).T + bias).transpose(0, 3, 1, 2)
    g = np.concatenate((g, np.broadcast_to(grid_coordinates(), (batch, 2, 4, 4))), axis=1)
    g = np.einsum("bchw,oc->bohw", g, w["bottleneck.weight"][:, :, 0, 0])
    g = g + w["bottleneck.bias"][None, :, None, None]
    grid_feat = _lin(_silu_ref(g).reshape(batch, 384), "grid_proj")
    path_feat = _silu_ref(_lin(local_ref_path.reshape(batch, 60), "path_fc"))
    state = np.concatenate((obs, delta, prev), axis=-1)
    state = _silu_ref(_lin(_silu_ref(_lin(state, "state_fc1")), "state_fc2"))
    feat = np.concatenate((grid_feat, path_feat, state), axis=-1)
    ir, iz, inn = np.split(feat @ w["gru.weight_ih"].T + w["gru.bias_ih"], 3, axis=-1)
    hr, hz, hn = np.split(h_prev @ w["gru.weight_hh"].T + w["gru.bias_hh"], 3, axis=-1)
    z = _sig(iz + hz)
    n = np.tanh(inn + _sig(ir + hr) * hn).astype(np.float32)
    h_next = (n + z * (h_prev - n)).astype(np.float32)
    raw = _lin(_silu_ref(_lin(h_next, "head_fc")), "head_out")
    return (raw[0], h_next[0]) if single else (raw, h_next)


# ---------------------------------------------------------------------------
# 1. Strict AST & Subprocess Zero-Heavy-Dependency Isolation
# ---------------------------------------------------------------------------


def test_ast_and_subprocess_zero_heavy_dependency_isolation() -> None:
    """Verify strict AST zero-heavy-dependency isolation & runtime import with blocked modules."""
    root = REPO_ROOT / "src" / "supermimic"
    strict_zero_all = [
        path for package in ("planner", "deploy") for path in (root / package).rglob("*.py")
    ]
    assert len((root / "planner/ego_path_planner.py").read_text().splitlines()) <= 1000
    forbidden_onboard = {"torch", "mjlab", "mujoco", "scipy"}
    for path in strict_zero_all:
        assert path.exists(), f"Expected file missing: {path}"
        mods = _collect_imported_modules(path)
        bad = [m for m in mods if m.split(".")[0] in forbidden_onboard]
        assert not bad, f"{path} has forbidden heavy imports: {bad}"

    # Verify ego_path_planner does NOT import hybrid_planner or dcm_dcbf_qp (which pulls scipy)
    epp_mods = _collect_imported_modules(REPO_ROOT / "src" / "supermimic" / "planner" / "ego_path_planner.py")
    assert not any("hybrid_planner" in m or "dcm_dcbf_qp" in m for m in epp_mods), (
        f"ego_path_planner.py must not import hybrid_planner or dcm_dcbf_qp: {epp_mods}"
    )

    # Verify sim2sim.py and sim_sensors.py have zero torch / mjlab imports
    for sim_path in (SCRIPTS_DEPLOY / "sim2sim.py", SCRIPTS_DEPLOY / "sim_sensors.py"):
        mods = _collect_imported_modules(sim_path)
        bad_sim = [m for m in mods if m.split(".")[0] in {"torch", "mjlab"}]
        assert not bad_sim, f"{sim_path} has forbidden training imports: {bad_sim}"

    # Verify public exports on supermimic.planner
    for sym in ("EgoPathFootstepPlanner", "EgoPathPlanDiagnostics", "EgoPathPlannerCfg"):
        assert hasattr(planner_pkg, sym), f"Missing export {sym} in supermimic.planner"

    # Runtime subprocess isolation: explicitly block torch, mjlab, mujoco, AND scipy
    code_runtime = f"""
import sys
sys.path.insert(0, {str(REPO_ROOT / "src")!r})
for mod_name in ("torch", "mjlab", "mujoco", "scipy", "scipy.ndimage", "scipy.optimize", "scipy.special"):
    sys.modules[mod_name] = None

import supermimic.deploy.export
import supermimic.deploy.waist_coupling
import supermimic.deploy.waist_roll
import supermimic.planner.types
import supermimic.planner.path_utils
import supermimic.planner.ego_esdf
import supermimic.planner.ego_grid as eg
import supermimic.planner.footstep_sampler_np
import supermimic.planner.ego_sampler_np
import supermimic.planner.landability_np
import supermimic.planner.ego_path_planner as epp
import supermimic.deploy.core

assert epp.EgoPathFootstepPlanner.accepts_hybrid_state is True
gb = eg.LocalEgoGridBuilder(eg.LocalEgoGridCfg(azimuth_fold_clearing=True))
assert gb.get_local_grid().shape == (6, 64, 64)
assert gb.extract_dynamic_obstacle_tubes(t_now=0.0) == []

forbidden = ("torch", "mjlab", "mujoco", "scipy")
leaked = [
    m for m, mod in sys.modules.items()
    if mod is not None and any(m == f or m.startswith(f + ".") for f in forbidden)
]
assert not leaked, f"Leaked forbidden modules at runtime: {{leaked}}"
"""
    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    proc = subprocess.run(
        [sys.executable, "-c", code_runtime],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Runtime isolation failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Pure HOLD_STEP Fast-Path (0% jitter, zero perception calls, <0.05 ms, DCM-immune)
# ---------------------------------------------------------------------------


def test_hold_step_zero_jitter_zero_perception_dcm_immune_and_single_core_latency() -> None:
    """Verify O(1) HOLD_STEP invariants: 0% jitter, no perception pull, DCM immunity, <0.05 ms."""
    teacher = _DeterministicMockTeacher(dx=0.24, dy_mag=0.24)
    planner = EgoPathFootstepPlanner(teacher=teacher, cfg=EgoPathPlannerCfg())
    planner.set_path(_make_straight_path(length_m=6.0))

    perc_calls = 0

    def _counting_provider() -> tuple[np.ndarray, DualESDF]:
        nonlocal perc_calls
        perc_calls += 1
        g = np.zeros((6, 64, 64), dtype=np.float32)
        g[2] = 1.0
        return g, DualESDF(np.ones((64, 64), dtype=np.float32), np.ones((64, 64), dtype=np.float32))

    planner.set_perception_provider(_counting_provider)

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi_0 = np.array([0.08, -0.02], dtype=np.float64)

    # Touchdown plan (phi=0.0): pulls perception once & calls teacher once
    p0 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_0, t_now=0.0, step_id=1)
    assert p0.diagnostics.replanned is True
    assert p0.diagnostics.fallback_tier == "sampler_qp"
    assert perc_calls == 1
    assert teacher.call_count == 1
    u1_ref = p0.steps[0].pos.copy()
    g_u1_ref = p0.g_step[3:8].copy()
    g_u2_ref = p0.g_step[11:17].copy()

    # 20 mid-step ticks with HUGE DCM perturbations (would break legacy dcm_deadband!),
    # lagging p_swing_est, AND static obstacle tubes: MUST all hit HOLD_STEP with 0.0% jitter!
    planner.set_obstacles(
        [DynamicObstacleTube(pos_xy=u1_ref[:2].copy(), vel_xy=np.zeros(2), radius=0.16, height=1.70)]
    )
    lagging_swing = np.array([-0.20, 0.12, 0.03], dtype=np.float64)
    for k in range(1, 21):
        phi_k = min(0.95, 0.045 * k)
        xi_perturbed = xi_0 + np.array([0.25 * ((-1) ** k), 0.30], dtype=np.float64)
        pk = planner.plan_step(
            MODE_LEFT_SWING,
            p_L,
            0.0,
            p_R,
            0.0,
            phi=phi_k,
            xi_dcm=xi_perturbed,
            p_swing_est=lagging_swing,
            t_now=0.02 * k,
            step_id=1,
        )
        assert pk.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP
        assert pk.diagnostics.replanned is False
        # Strictly 0.0% mid-step u1/u2 jitter
        np.testing.assert_allclose(pk.steps[0].pos, u1_ref, atol=0.0)
        np.testing.assert_allclose(pk.g_step[3:8], g_u1_ref, atol=0.0)
        np.testing.assert_allclose(pk.g_step[11:17], g_u2_ref, atol=0.0)
        # Phase timing updated cleanly
        np.testing.assert_allclose(pk.g_step[8], math.sin(math.pi * phi_k), atol=1e-12)
        np.testing.assert_allclose(pk.g_step[9], math.cos(math.pi * phi_k), atol=1e-12)

    assert perc_calls == 1, f"Perception provider illegally called during HOLD_STEP ({perc_calls} times)"
    assert teacher.call_count == 1
    assert planner.get_diagnostics()["tier_counts"][HYBRID_TIER_HOLD_STEP] == 20

    # Trigger 2: Moving dynamic obstacle (|v| > 0.08 m/s) hard intrusion at phi < 0.65 DOES break HOLD_STEP
    moving_intruder = DynamicObstacleTube(
        pos_xy=u1_ref[:2] - np.array([0.0, 0.08]),
        vel_xy=np.array([0.0, 0.40]),
        radius=0.18,
        t0=0.20,
        height=1.70,
    )
    planner.set_obstacles([moving_intruder])
    p_dyn_late = planner.plan_step(
        MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.72, xi_dcm=xi_0, t_now=0.35, step_id=1
    )
    assert p_dyn_late.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP  # phi >= 0.65 stays held!
    p_dyn_early = planner.plan_step(
        MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.50, xi_dcm=xi_0, t_now=0.20, step_id=1
    )
    assert p_dyn_early.diagnostics.replanned is True
    assert p_dyn_early.diagnostics.fallback_tier != HYBRID_TIER_HOLD_STEP
    assert perc_calls == 2

    # Single-core HOLD_STEP latency micro-benchmark (>= 200 calls with OMP/OPENBLAS=1): median & P95 < 0.05 ms
    bench_code = """
import json, time
import numpy as np
from supermimic.planner.ego_path_planner import EgoPathFootstepPlanner, EgoPathPlannerCfg
from supermimic.planner.footstep_sampler_np import physical_to_pretanh_np
from supermimic.planner.path_utils import SE2Path
from supermimic.planner.types import MODE_LEFT_SWING

class _T:
    obs_dim = 40
    def forward_raw(self, *inputs):
        raw = np.zeros((*inputs[0].shape[:-3], 166), dtype=np.float32)
        raw[..., 3:75] = np.tile(physical_to_pretanh_np(np.array([0.24, 0.24, 0.0, 0.42])), 18)
        raw[..., 147:165] = -10.0
        raw[..., -1] = 1.0
        return raw, inputs[-1]

pl = EgoPathFootstepPlanner(teacher=_T(), cfg=EgoPathPlannerCfg())
xs = np.linspace(0.0, 6.0, 31)
pl.set_path(SE2Path(xy=np.column_stack([xs, np.zeros_like(xs)]), psi=np.zeros_like(xs), v_ref=np.zeros_like(xs)))
pL = np.array([0.0, 0.12, 0.0])
pR = np.array([0.0, -0.12, 0.0])
xi = np.array([0.06, -0.02])
pl.plan_step(MODE_LEFT_SWING, pL, 0.0, pR, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)

# Warmup
for i in range(30):
    pl.plan_step(MODE_LEFT_SWING, pL, 0.0, pR, 0.0, phi=0.1 + 0.001 * i, xi_dcm=xi, t_now=0.04, step_id=1)

times = []
for i in range(300):
    phi = 0.20 + 0.002 * i
    t0 = time.perf_counter()
    out = pl.plan_step(MODE_LEFT_SWING, pL, 0.0, pR, 0.0, phi=phi, xi_dcm=xi, t_now=0.08 + 0.001 * i, step_id=1)
    times.append((time.perf_counter() - t0) * 1e3)
    assert out.diagnostics.fallback_tier == "hold_step"

arr = np.asarray(times, dtype=np.float64)
print(json.dumps({"median": float(np.median(arr)), "p95": float(np.percentile(arr, 95)), "max": float(np.max(arr))}))
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", bench_code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    stats = json.loads(proc.stdout.strip())
    assert stats["median"] < 0.05, f"HOLD_STEP median {stats['median']:.4f} ms >= 0.05 ms"
    assert stats["p95"] < 0.05, f"HOLD_STEP P95 {stats['p95']:.4f} ms >= 0.05 ms"


# ---------------------------------------------------------------------------
# 3. Atomic Stop Lock, Early/Late stop_req, Watchdog & New Intent Unlock
# ---------------------------------------------------------------------------


def test_neural_terminal_pair_realign_and_touchdown():
    teacher = _DeterministicMockTeacher(dx=0.24)
    teacher.stop_logit = 40.0
    planner = EgoPathFootstepPlanner(teacher)
    path = _make_straight_path(4.0)
    planner.set_path(path, s_cursor=3.5)
    left, right = np.array([3.76, 0.12, 0.0]), np.array([3.76, -0.12, 0.0])

    # A saturated stop logit cannot replace the network's second 24 cm step.
    early = planner.plan_step(MODE_LEFT_SWING, left, 0, right, 0)
    assert not early.steps[0].is_stop and early.steps[0].ds_duration == 0.05
    assert not early.steps[1].is_stop and early.g_step[16] == 0
    np.testing.assert_allclose(early.steps[1].xy, [4.24, -0.12], atol=1e-6)
    assert not planner._stop_committed

    # The network predicts two exact targets from one stride away.
    forward = teacher.forward_raw

    def dock(*args):
        raw, h = forward(*args)
        raw[3:147].reshape(3, 6, 4, 2)[:, 1:, 0, 0] = physical_to_pretanh_np(
            np.array([0.0, 0.24, 0.0, 0.42])
        )[0]
        return raw, h

    teacher.forward_raw = dock
    approach = planner.plan_step(MODE_LEFT_SWING, left, 0, right, 0)
    assert not approach.steps[0].is_stop and approach.steps[1].is_stop
    assert approach.g_step[16] == 1
    left = approach.steps[0].pos
    teacher.dx = 0.0
    teacher.stop_logit = -40.0
    last = planner.plan_step(MODE_RIGHT_SWING, left, 0, right, 0, step_id=2)
    assert last.steps[0].is_stop and last.steps[0].ds_duration == 0.40
    assert last.steps[1].is_stop and last.g_step.shape == (17,)
    np.testing.assert_allclose(last.steps[0].xy, [4, -0.12], atol=1e-6)

    cursor = planner.path_s_cursor
    aligned = SE2Path(path.xy + (0.012, 0.0), path.psi, path.v_ref)
    planner.set_path(aligned, s_cursor=None, reset_state=False, is_terminal=True)
    assert planner._stop_committed and planner.path_s_cursor == cursor > 3.5
    hold = planner.plan_step(MODE_RIGHT_SWING, left, 0, right, 0, phi=0.5, step_id=2)
    assert hold.diagnostics.fallback_tier == "hold_step"
    assert teacher.call_count == 3
    right = hold.steps[0].pos
    stopped = planner.plan_step(MODE_LEFT_SWING, left, 0, right, 0, step_id=3,
                                com_vel_xy=np.array([0.4, 0.0]))
    assert stopped.mode == MODE_DS_STOP and planner.in_ds_stop
    planner.set_path(path, reset_state=False)
    assert planner._stop_committed and planner.in_ds_stop
    assert planner.get_diagnostics()["tier_counts"]["closing_snap"] == 0

    # An exact midpoint cannot excuse a wrong yaw on either sole.
    teacher.forward_raw = forward
    missed = planner.plan_step(MODE_DS_STOP, left, math.radians(7), right, 0)
    assert missed.mode != MODE_DS_STOP and not planner.in_ds_stop


def test_terminal_pair_window_velocity_and_swing_retarget_limits():
    planner = EgoPathFootstepPlanner(_DeterministicMockTeacher(dx=0.32, step_t=0.30))
    left, right = np.array([0.0, 0.12, 0.0]), np.array([0.0, -0.12, 0.0])
    loop = SE2Path(np.array([[0, 0], [3, 0], [0, 0]]), 0.0, 0.0)
    planner.set_path(loop)
    assert planner.plan_step(MODE_LEFT_SWING, left, 0, right, 0).mode != MODE_DS_STOP
    planner.set_path(loop, s_cursor=loop.s_end)
    fast = planner.plan_step(MODE_LEFT_SWING, left, 0, right, 0, com_vel_xy=np.array([0.37, 0]))
    assert fast.mode != MODE_DS_STOP
    for phi in (0.30, 0.65):
        swing = left + [0.03, 0, 0]
        plan = planner.plan_step(MODE_LEFT_SWING, left, 0, right, 0, phi=phi,
                                 p_swing_est=swing, force_replan=True)
        distance = np.linalg.norm(plan.steps[0].xy - swing[:2])
        assert distance == pytest.approx(min(0.14, 1.10 * (1 - phi) * plan.steps[0].step_duration))


def test_yaw_continuity_breaks_position_tie_and_fuse_is_strict():
    teacher = _DeterministicMockTeacher(dx=0.20, pi_logits=(0.002, 0.0, -1.0))
    planner = EgoPathFootstepPlanner(teacher, landability=_ConstantLandability((0.35,) * 3))
    planner.set_path(_make_straight_path())
    args = MODE_LEFT_SWING, [0, 0.12, 0], 0, [0, -0.12, 0], 0
    first = planner.plan_step(*args)
    assert first.diagnostics.selected_mode == 0 and not first.used_capture_stop
    forward = teacher.forward_raw

    def turn_on_fourth(*args):
        raw, h = forward(*args)
        raw[3:147].reshape(3, 6, 4, 2)[0, 3, 2, 0] = physical_to_pretanh_np(
            np.array([0.20, -0.24, 0.25, 0.42]), sign_y=-1.0
        )[2]
        return raw, h

    teacher.forward_raw = turn_on_fourth
    next_plan = planner.plan_step(*args, phi=0.04, force_replan=True)
    assert next_plan.diagnostics.selected_mode == 1


def test_default_static_margin_and_capture_projection():
    # A planar wall at x=0.38 leaves 12 cm at the nominal step, inside the new margin.
    field = np.broadcast_to((0.38 + 1 - 0.07 * (np.arange(64) + 0.5))[:, None], (64, 64))
    body = np.ones_like(field)
    esdf = DualESDF(field, body)
    assert esdf.margin == EgoPathPlannerCfg().obs_safety_margin_m == 0.05
    assert esdf.radius(False) == pytest.approx(0.15)
    assert esdf.radius(True) == pytest.approx(0.37)

    class Wall:
        def get_static_dual_esdf_m(self):
            return field, body

        def get_local_grid(self):
            return np.zeros((6, 64, 64), np.float32)

    for low in (False, True):
        head = _ConstantLandability((0.1, 0.2, 0.3)) if low else None
        planner = EgoPathFootstepPlanner(_DeterministicMockTeacher(dx=0.26), landability=head)
        planner.set_path(_make_straight_path())
        planner.set_perception_provider(Wall())
        plan = planner.plan_step(MODE_LEFT_SWING, [0, 0.12, 0], 0, [0, -0.12, 0], 0,
                                 xi_dcm=np.array([0.08, -0.05]))
        assert plan.used_capture_stop == low
        assert plan.steps[0].pos[0] <= 0.23 + 1e-6


def test_atomic_stop_lock_watchdog_and_new_intent_unlock() -> None:
    """Verify neural stop lock -> HOLD_STEP -> DS_STOP, Watchdog, and turn unlock."""
    teacher = _DeterministicMockTeacher(dx=0.0, dy_mag=0.24, dpsi=0.0)
    planner = EgoPathFootstepPlanner(teacher=teacher, cfg=EgoPathPlannerCfg())
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.06, -0.02], dtype=np.float64)

    # 1. Start walking with local trajectory + Watchdog timeout = 1.0 s
    traj = np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]], dtype=np.float64)
    planner.set_local_trajectory(traj, t_obs=0.0, base_pos_odom=np.zeros(2), base_yaw_odom=0.0, timeout_s=1.0)
    p0 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    assert p0.diagnostics.fallback_tier == "sampler_qp"
    assert planner._stop_committed is False

    # Watchdog expires at t_now = 1.20 > 1.0 at mid-step phi = 0.30 <= 0.65 -> neural stop on the new anchor.
    p_wd = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.30, xi_dcm=xi, t_now=1.20, step_id=1)
    assert planner.path is not None and len(planner.path) == 2 and planner.path.total_length == 0.0
    assert planner._path_expire_t is None and planner._path_is_terminal
    np.testing.assert_allclose(planner.path.xy, 0.0)
    np.testing.assert_allclose(planner._committed_ref[:, 4], 1.0)
    assert planner._stop_committed is True
    assert p_wd.diagnostics.fallback_tier == "sampler_qp"
    assert p_wd.steps[0].is_stop is True
    assert float(p_wd.g_step[16]) == 1.0
    close_u1 = p_wd.steps[0].pos.copy()

    # Subsequent mid-step ticks stay strictly in HOLD_STEP without re-triggering closing_snap
    # (even if a dynamic obstacle or path dirty flag happens!)
    planner.set_obstacles(
        [DynamicObstacleTube(pos_xy=close_u1[:2].copy(), vel_xy=np.array([0.0, 0.30]), radius=0.15, t0=1.25)]
    )
    for k, phi_k in enumerate((0.45, 0.60, 0.75, 0.90), start=1):
        pk = planner.plan_step(
            MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=phi_k, xi_dcm=xi, t_now=1.20 + 0.04 * k, step_id=1
        )
        assert pk.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP
        assert pk.diagnostics.replanned is False
        np.testing.assert_allclose(pk.steps[0].pos, close_u1, atol=0.0)
    assert planner.get_diagnostics()["tier_counts"]["closing_snap"] == 0

    # Touchdown of closing step -> straight into MODE_DS_STOP
    p_L_td = close_u1.copy()
    p_ds = planner.plan_step(
        MODE_RIGHT_SWING, p_L_td, p_wd.steps[0].yaw, p_R, 0.0, phi=0.0, xi_dcm=0.5 * (p_L_td[:2] + p_R[:2]), t_now=1.50, step_id=2
    )
    assert p_ds.mode == MODE_DS_STOP
    assert p_ds.diagnostics.fallback_tier == "ds_stop"
    assert planner.in_ds_stop is True

    # 2. Load a new non-stop terminal in-place turn path via set_path(..., reset_state=False)
    planner.set_obstacles([])
    mid_now = 0.5 * (p_L_td[:2] + p_R[:2])
    turn_path = _make_stationary_turn_path((float(mid_now[0]), float(mid_now[1])), 0.0, math.radians(95.0))
    planner.set_path(turn_path, reset_state=False, is_terminal=True)
    assert planner._stop_committed is False
    assert planner.in_ds_stop is False
    assert planner.path is turn_path

    # Exit DS-stop and execute turning steps
    init_mode = planner.choose_initial_swing_mode(p_L_td, 0.0, p_R, 0.0, t_now=1.60)
    assert init_mode in (MODE_LEFT_SWING, MODE_RIGHT_SWING)
    p_turn1 = planner.plan_step(init_mode, p_L_td, 0.0, p_R, 0.0, phi=0.0, xi_dcm=mid_now, t_now=1.60, step_id=3)
    assert p_turn1.mode == init_mode
    assert p_turn1.diagnostics.fallback_tier == "sampler_qp"
    assert p_turn1.steps[0].is_stop is False

    # Once robot yaw aligns within foot_stop_yaw_tol_rad (6 deg) of goal_yaw (95 deg), stops cleanly!
    goal_yaw = math.radians(95.0)
    c_g, s_g = math.cos(goal_yaw), math.sin(goal_yaw)
    p_L_al = np.array([mid_now[0] - 0.12 * s_g, mid_now[1] + 0.12 * c_g, 0.0])
    p_R_al = np.array([mid_now[0] + 0.12 * s_g, mid_now[1] - 0.12 * c_g, 0.0])
    p_stop_turn = planner.plan_step(
        MODE_LEFT_SWING,
        p_L_al,
        goal_yaw - math.radians(2.0),
        p_R_al,
        goal_yaw - math.radians(2.0),
        phi=0.0,
        xi_dcm=mid_now,
        v_com_local=np.zeros(2),
        t_now=3.0,
        step_id=8,
    )
    assert p_stop_turn.mode == MODE_DS_STOP
    assert p_stop_turn.diagnostics.fallback_tier == "ds_stop"

    # 3. Late-swing stop_req (phi > 0.65): step 0 (u1) MUST stay strictly locked exact and an off-target pair must keep walking.
    planner_late = EgoPathFootstepPlanner(teacher=_DeterministicMockTeacher(dx=0.24, dy_mag=0.24))
    planner_late.set_local_trajectory(traj, t_obs=0.0, base_pos_odom=np.zeros(2), base_yaw_odom=0.0, timeout_s=2.0)
    ps0 = planner_late.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    u1_orig = ps0.steps[0].pos.copy()
    planner_late.set_local_trajectory(
        traj, t_obs=0.32, base_pos_odom=np.array([0.04, 0.0]), base_yaw_odom=0.0, stop_req=True, timeout_s=2.0
    )
    ps_late = planner_late.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.78, xi_dcm=xi, t_now=0.32, step_id=1)
    assert ps_late.mode == MODE_LEFT_SWING
    assert ps_late.diagnostics.fallback_tier == "sampler_qp"
    assert ps_late.diagnostics.u1_locked is True
    np.testing.assert_allclose(ps_late.steps[0].pos, u1_orig, atol=1e-9)
    assert len(ps_late.steps) >= 2 and ps_late.steps[1].is_stop is False
    assert float(ps_late.g_step[16]) == 0.0


# ---------------------------------------------------------------------------
# 4. Analytic ESDF Push Guardrail (No capture_stop, kinematics clamped, phi>0.65 lock)
# ---------------------------------------------------------------------------


def test_analytic_esdf_push_guardrail_and_fall_fuse() -> None:
    """Verify 4-iter analytic ESDF push resolves negative clearance without capture_stop & honors u1 lock."""
    # All 3 modes nominate identical nominal forward steps right onto a static pillar at (0.26, 0.14)
    teacher = _DeterministicMockTeacher(dx=0.26, dy_mag=0.24, dpsi=0.0)
    planner = EgoPathFootstepPlanner(teacher=teacher, cfg=EgoPathPlannerCfg(esdf_push_iters=4))
    planner.set_path(_make_straight_path(length_m=4.0))

    # Build a realistic DualESDF with a low obstacle pillar centered at (0.26, 0.20) in F_stance_td
    # (stance is Right foot at (0, -0.12), so world (0.26, 0.08) -> local (0.26, 0.20), right near u1 at (0.26, 0.24)!)
    gb = LocalEgoGridBuilder()
    origin = np.array([0.0, 0.0, 1.2], dtype=np.float32)
    angs = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False, dtype=np.float32)
    pillar_pts = np.stack(
        [0.26 + 0.07 * np.cos(angs), 0.20 + 0.07 * np.sin(angs), np.full_like(angs, 0.16)],
        axis=1,
    )
    gb.integrate_scan(origin, pillar_pts, np.ones(len(angs), dtype=bool), sensor="mid360")
    gb.integrate_scan(origin, pillar_pts, np.ones(len(angs), dtype=bool), sensor="mid360")
    esdf = DualESDF(*gb.get_static_dual_esdf_m(), margin=planner.cfg.obs_safety_margin_m)
    planner.set_teacher_perception(gb.get_local_grid(), esdf)

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.06, -0.02], dtype=np.float64)

    # Verify nominal u1 world pos (0.26, 0.12) indeed has negative clearance before push
    nom_u1_w = np.array([0.26, 0.12], dtype=np.float64)
    nom_clr = esdf.clearance(nom_u1_w[None, :], p_R[:2], 0.0)
    assert nom_clr < 0.0, f"Test setup expected negative nominal clearance, got {nom_clr:.4f}"

    plan = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    assert plan.diagnostics.fallback_tier == "sampler_qp", "Must NEVER fall back to capture_stop on ESDF negative clr!"
    assert plan.used_capture_stop is False
    assert all(c < 0.0 for c in plan.diagnostics.mode_min_clearance_m)

    # Pushed u1 must move away from obstacle along ESDF gradient, improve clearance, and satisfy kinematics!
    pushed_u1_w = plan.steps[0].pos[:2]
    assert float(np.linalg.norm(pushed_u1_w - nom_u1_w)) > 0.02, "ESDF push did not move u1 away from obstacle"
    pushed_clr = esdf.clearance(pushed_u1_w[None, :], p_R[:2], 0.0)
    assert pushed_clr > nom_clr + 0.02, f"ESDF push did not improve clearance: {nom_clr:.4f} -> {pushed_clr:.4f}"

    loc1, yaw1 = world_to_local_pose_np(plan.steps[0].pos, plan.steps[0].yaw, p_R, 0.0)
    assert bool(check_step_kinematics_batch_np(loc1[0], loc1[1], yaw1, +1.0)), "Pushed u1 violated G1 kinematics!"
    loc2, yaw2 = world_to_local_pose_np(plan.steps[1].pos, plan.steps[1].yaw, plan.steps[0].pos, plan.steps[0].yaw)
    assert bool(check_step_kinematics_batch_np(loc2[0], loc2[1], yaw2, -1.0)), "Pushed u2 violated G1 kinematics!"

    # Verify phi > 0.65 lock: u1 MUST remain bit-exact locked even when ESDF push runs on u2!
    locked_u1_ref = plan.steps[0].pos.copy()
    # Place obstacle directly on u2 as well (around x ~ 0.52, y ~ 0.0 in stance frame)
    pillar2_pts = np.stack(
        [0.52 + 0.09 * np.cos(angs), 0.00 + 0.09 * np.sin(angs), np.full_like(angs, 0.16)],
        axis=1,
    )
    gb.integrate_scan(origin, pillar2_pts, np.ones(len(angs), dtype=bool), sensor="mid360")
    gb.integrate_scan(origin, pillar2_pts, np.ones(len(angs), dtype=bool), sensor="mid360")
    esdf2 = DualESDF(*gb.get_static_dual_esdf_m(), margin=planner.cfg.obs_safety_margin_m)
    planner.set_teacher_perception(gb.get_local_grid(), esdf2)

    plan_locked = planner.plan_step(
        MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.72, xi_dcm=xi, t_now=0.30, step_id=1, force_replan=True
    )
    assert plan_locked.diagnostics.u1_locked is True
    assert plan_locked.diagnostics.fallback_tier == "sampler_qp"
    np.testing.assert_allclose(plan_locked.steps[0].pos, locked_u1_ref, atol=1e-9)

    # Extreme fall fuse ONLY: all 3 modes p_feasible < 0.35 -> emits true LIPM capture step (not +-0.08 stagger clamp!)
    planner_fall = EgoPathFootstepPlanner(
        teacher=_DeterministicMockTeacher(dx=0.24, dy_mag=0.24),
        landability=_ConstantLandability((0.10, 0.20, 0.30)),
    )
    planner_fall.set_path(_make_straight_path(length_m=4.0))
    xi_fast_fwd = np.array([0.08, -0.02], dtype=np.float64)
    plan_fb = planner_fall.plan_step(
        MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_fast_fwd, t_now=0.0, step_id=1
    )
    assert plan_fb.diagnostics.fallback_tier == "capture_stop"
    assert plan_fb.used_capture_stop is True
    assert plan_fb.mode == MODE_LEFT_SWING
    # Forward momentum xi_x = +0.08 -> xi_td1_x = 0.08 * exp(3.6 * 0.34) ~ 0.27 m > 0.12 m (proves no +-0.08 clamp!)
    assert float(plan_fb.steps[0].pos[0] - p_R[0]) > 0.12, (
        f"LIPM capture fall fuse failed to catch forward momentum: dx={plan_fb.steps[0].pos[0] - p_R[0]:.3f}"
    )


# ---------------------------------------------------------------------------
# 5. Omnidirectional Zero False-Veto (In-Place Turn, Strafe, Backward)
# ---------------------------------------------------------------------------


def test_omnidirectional_zero_false_veto() -> None:
    """In-place turn, lateral strafe, and backward SE2Paths emit valid non-stop steps with zero veto."""
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.0, 0.0], dtype=np.float64)

    scenarios = [
        (
            "inplace_turn",
            _make_stationary_turn_path((0.0, 0.0), 0.0, math.radians(110.0)),
            _DeterministicMockTeacher(dx=-0.02, dy_mag=0.24, dpsi=0.22),
        ),
        (
            "lateral_strafe",
            local_trajectory_to_se2_path_np(
                np.array([[0.0, 0.0, 0.0], [0.0, 0.7, 0.0], [0.0, 1.4, 0.0]], dtype=np.float64),
                np.zeros(2),
                0.0,
            ),
            _DeterministicMockTeacher(dx=0.0, dy_mag=0.32, dpsi=0.0),
        ),
        (
            "backward_walk",
            local_trajectory_to_se2_path_np(
                np.array([[0.0, 0.0, 0.0], [-0.7, 0.0, 0.0], [-1.4, 0.0, 0.0]], dtype=np.float64),
                np.zeros(2),
                0.0,
            ),
            _DeterministicMockTeacher(dx=-0.16, dy_mag=0.24, dpsi=0.0),
        ),
    ]

    for name, path, mock_t in scenarios:
        pl = EgoPathFootstepPlanner(teacher=mock_t, cfg=EgoPathPlannerCfg())
        pl.set_path(path, is_terminal=True)
        mode0 = pl.choose_initial_swing_mode(p_L, 0.0, p_R, 0.0)
        assert mode0 in (MODE_LEFT_SWING, MODE_RIGHT_SWING), f"{name}: stuck in DS-stop at startup"
        out = pl.plan_step(mode0, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
        assert out.mode == mode0, f"{name}: unexpectedly cut to {out.mode}"
        assert out.diagnostics.fallback_tier == "sampler_qp", f"{name}: unexpected tier {out.diagnostics.fallback_tier}"
        assert out.used_capture_stop is False
        assert out.steps[0].is_stop is False
        assert len(out.steps) == 6
        assert "nonprogress_modes" not in pl.teacher_trace[-1]

    # Also verify with real schema=3 teacher_best.npz if available
    if TEACHER_BEST_NPZ.exists():
        land_arg = LANDABILITY_GEN2_NPZ if LANDABILITY_GEN2_NPZ.exists() else None
        pl_real = EgoPathFootstepPlanner.from_npz(TEACHER_BEST_NPZ, landability_npz=land_arg)
        for name, path, _ in scenarios:
            pl_real.set_path(path, reset_state=True, is_terminal=True)
            m0 = pl_real.choose_initial_swing_mode(p_L, 0.0, p_R, 0.0)
            assert m0 in (MODE_LEFT_SWING, MODE_RIGHT_SWING), f"real {name}: stuck in DS-stop"
            out_r = pl_real.plan_step(m0, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
            assert out_r.mode == m0
            assert out_r.diagnostics.fallback_tier == "sampler_qp", (
                f"real {name}: unexpected fallback tier {out_r.diagnostics.fallback_tier}"
            )
            assert out_r.steps[0].is_stop is False


# ---------------------------------------------------------------------------
# 6. Phase R1 ego_grid: Azimuth-Folded 2.5D Clearing & 10 Hz Dynamic Tracker
# ---------------------------------------------------------------------------


def _make_d435_synthetic_scan(
    origin: np.ndarray,
    *,
    pillars: list[tuple[float, float, float, float]] = (),
    max_range: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic 48x36 D435i ray scan hitting ground z=0 and optional cylinders (cx, cy, r, h)."""
    from supermimic.kinematics.ego_sensor_geometry import d435_unit_rays, rpy_extrinsic_xyz_to_mat

    rays = (d435_unit_rays(48, 36, 87.0, 58.0) @ rpy_extrinsic_xyz_to_mat(0.0, 0.83, 0.0).T).astype(np.float64)
    n = rays.shape[0]
    best_t = np.full(n, max_range, dtype=np.float64)
    hits = np.zeros(n, dtype=bool)

    # Intersect ground plane z = 0
    oz = float(origin[2])
    down = rays[:, 2] < -1e-6
    t_g = np.where(down, -oz / np.where(down, rays[:, 2], -1.0), max_range + 1.0)
    g_hit = down & (t_g > 0.05) & (t_g < best_t)
    best_t = np.where(g_hit, t_g, best_t)
    hits |= g_hit

    # Intersect finite vertical cylinders (cx, cy, r, h)
    ox, oy = float(origin[0]), float(origin[1])
    for cx, cy, rad, h_cyl in pillars:
        dx = ox - cx
        dy = oy - cy
        a = rays[:, 0] ** 2 + rays[:, 1] ** 2
        b = 2.0 * (dx * rays[:, 0] + dy * rays[:, 1])
        c = dx * dx + dy * dy - rad * rad
        disc = b * b - 4.0 * a * c
        valid_c = (a > 1e-10) & (disc >= 0.0)
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_c = np.where(valid_c, (-b - sq) / np.where(valid_c, 2.0 * a, 1.0), max_range + 1.0)
        z_c = oz + t_c * rays[:, 2]
        c_hit = valid_c & (t_c > 0.05) & (t_c < best_t) & (z_c >= 0.0) & (z_c <= h_cyl)
        best_t = np.where(c_hit, t_c, best_t)
        hits |= c_hit

    endpoints = (origin[None, :].astype(np.float64) + best_t[:, None] * rays).astype(np.float32)
    return endpoints, hits


def test_ego_grid_azimuth_folded_clearing_height_bands_no_behind_clear_and_wake() -> None:
    """Verify azimuth-folded D435i 48x36 clearing: height bands, behind-hit protection, wake clearing."""
    origin = np.array([0.055, 0.0, 1.23], dtype=np.float32)
    gb = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))

    # 1. Place a low obstacle (h=0.16 m) at (1.35, 0.0) AND a body ghost right above it,
    #    plus a hidden low obstacle behind a tall pillar at (1.55, -0.55) -> behind at (2.15, -0.76).
    ep1, hit1 = _make_d435_synthetic_scan(
        origin,
        pillars=[
            (1.35, 0.0, 0.14, 0.16),      # low cylinder
            (1.55, -0.55, 0.18, 1.60),    # tall front pillar
        ],
    )
    for _ in range(3):
        gb.integrate_scan(origin, ep1, hit1, sensor="d435", azimuth_fold_clearing=True)

    # Visible front face of low cylinder (1.35 - 0.14 = 1.21, 0.0) and occluded cell behind tall front pillar
    ix_low, iy_low = gb.xy_to_indices(np.array([1.21]), np.array([0.0]))
    ix_beh, iy_beh = gb.xy_to_indices(np.array([2.15]), np.array([-0.76]))
    # Verify front face of low cylinder was detected
    assert gb.get_local_grid()[0, int(ix_low[0]), int(iy_low[0])] > 0.50
    # Manually seed a body ghost above the low cylinder front face AND an occluded body obstacle behind the tall pillar
    gb._l_body[int(ix_low[0]), int(iy_low[0])] = 3.0
    gb._vis_conf[int(ix_low[0]), int(iy_low[0])] = 1.0
    gb._l_body[int(ix_beh[0]), int(iy_beh[0])] = 3.0
    gb._vis_conf[int(ix_beh[0]), int(iy_beh[0])] = 1.0
    gb._occ_dirty = True

    # Integrate 7 D435i frames (l_free = -0.45/frame -> 7 * 0.45 = 3.15 > 3.0 clears body ghost completely):
    # - Body ghost above the low cylinder MUST be cleared (rays pass over z=0.16 in body band!)
    # - Low obstacle itself MUST remain occupied (low-band hit protects it)
    # - Occluded obstacle BEHIND the tall pillar MUST NOT be cleared!
    for _ in range(7):
        gb.integrate_scan(origin, ep1, hit1, sensor="d435", azimuth_fold_clearing=True)
    g_mid = gb.get_local_grid()
    assert g_mid[0, int(ix_low[0]), int(iy_low[0])] > 0.50, "Azimuth-folded clearing erased low obstacle!"
    assert g_mid[1, int(ix_low[0]), int(iy_low[0])] < 0.05, "High rays failed to clear body ghost over low obstacle!"
    assert g_mid[1, int(ix_beh[0]), int(iy_beh[0])] > 0.50, "Azimuth-folded clearing illegally cleared behind tall hit!"

    # 2. Moving obstacle wake clearing across FOV with zero blind stripes:
    #    Sweep a pillar across y in [-0.6, +0.6] at x=1.50, then scan empty ground and check full wake cleared!
    gb_wake = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))
    for y_pos in (-0.50, -0.25, 0.0, 0.25, 0.50):
        ep_m, hit_m = _make_d435_synthetic_scan(origin, pillars=[(1.50, y_pos, 0.14, 1.50)])
        gb_wake.integrate_scan(origin, ep_m, hit_m, sensor="d435", azimuth_fold_clearing=True)
        gb_wake.integrate_scan(origin, ep_m, hit_m, sensor="d435", azimuth_fold_clearing=True)
    assert float(np.max(gb_wake.get_local_grid()[1])) > 0.50

    # Now obstacle has left -> 7 empty ground D435i scans (7 * 0.45 = 3.15 > l_max=3.0) must clear entire wake!
    ep_empty, hit_empty = _make_d435_synthetic_scan(origin, pillars=[])
    for _ in range(7):
        gb_wake.integrate_scan(origin, ep_empty, hit_empty, sensor="d435", azimuth_fold_clearing=True)
    g_cleared = gb_wake.get_local_grid()
    ix_band = slice(int(gb_wake.xy_to_indices(np.array([1.25]), np.array([0.0]))[0][0]), int(gb_wake.xy_to_indices(np.array([1.75]), np.array([0.0]))[0][0]) + 1)
    iy_band = slice(int(gb_wake.xy_to_indices(np.array([1.50]), np.array([-0.65]))[1][0]), int(gb_wake.xy_to_indices(np.array([1.50]), np.array([0.65]))[1][0]) + 1)
    assert float(np.max(g_cleared[1, ix_band, iy_band])) == 0.0, "Blind stripe left uncleared body wake!"
    assert float(np.max(g_cleared[0, ix_band, iy_band])) == 0.0, "Blind stripe left uncleared low wake!"


def test_ego_grid_10hz_dynamic_tracker_cache_static_skip_and_stance_warp() -> None:
    """Verify 10 Hz extract_dynamic_obstacle_tubes: skips walls, tracks moving pillar, O(1) cache, stance warp."""
    gb = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))
    origin = np.array([0.0, 0.0, 1.20], dtype=np.float32)

    wall_xs = np.arange(0.60, 2.61, 0.035, dtype=np.float32)
    static_wall = np.stack([wall_xs, np.full_like(wall_xs, 0.95), np.full_like(wall_xs, 0.90)], axis=1)
    angs = np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False, dtype=np.float32)
    static_pillar = np.stack(
        [1.10 + 0.14 * np.cos(angs), -0.80 + 0.14 * np.sin(angs), np.full_like(angs, 0.90)],
        axis=1,
    )

    # Run 4 frames at 10 Hz (0.0, 0.12, 0.24, 0.36 s) with a moving pillar at x=1.60, vy=+0.45 m/s
    tubes_10hz: list[DynamicObstacleTube] = []
    for k in range(4):
        t_k = 0.12 * k
        gb._l_low.fill(0.0)
        gb._l_body.fill(0.0)
        gb._vis_conf.fill(0.5)
        cy = -0.45 + 0.45 * t_k
        dyn_pillar = np.stack(
            [1.60 + 0.14 * np.cos(angs), cy + 0.14 * np.sin(angs), np.full_like(angs, 0.90)],
            axis=1,
        )
        pts = np.concatenate([static_wall, static_pillar, dyn_pillar], axis=0)
        gb.integrate_scan(origin, pts, np.ones(pts.shape[0], dtype=bool), sensor="mid360")
        tubes_10hz = gb.extract_dynamic_obstacle_tubes(t_now=t_k)

    # Static wall AND static pillar must be excluded; ONLY moving pillar (|v| > 0.08) emitted!
    assert len(tubes_10hz) == 1, f"Expected exactly 1 dynamic tube, got {tubes_10hz}"
    tb = tubes_10hz[0]
    assert math.hypot(float(tb.vel_xy[0]), float(tb.vel_xy[1])) > 0.08
    assert 0.20 < float(tb.vel_xy[1]) <= 1.20

    # Static dual ESDF must exclude the moving pillar while keeping static wall & static pillar perimeter!
    _stat_foot, stat_body = gb.get_static_dual_esdf_m()
    ix_dyn, iy_dyn = gb.xy_to_indices(np.array([tb.pos_xy[0]]), np.array([tb.pos_xy[1]]))
    ix_sp, iy_sp = gb.xy_to_indices(np.array([1.10 + 0.14]), np.array([-0.80]))
    ix_wall, iy_wall = gb.xy_to_indices(np.array([1.60]), np.array([0.95]))
    assert stat_body[int(ix_dyn[0]), int(iy_dyn[0])] > 0.0, "Dynamic pillar leaked into static ESDF!"
    assert stat_body[int(ix_sp[0]), int(iy_sp[0])] < 0.0, "Static pillar missing from static ESDF!"
    assert stat_body[int(ix_wall[0]), int(iy_wall[0])] < 0.0, "Static wall missing from static ESDF!"

    # Intermediate non-10 Hz tick (t = 0.38 s, dt = 0.02 < 0.10) returns cached tubes in O(1)
    t_c0 = time.perf_counter()
    for _ in range(100):
        tubes_cached = gb.extract_dynamic_obstacle_tubes(t_now=0.38)
    cache_ms = (time.perf_counter() - t_c0) * 1e3 / 100.0
    assert len(tubes_cached) == 1
    np.testing.assert_allclose(tubes_cached[0].pos_xy, tb.pos_xy, atol=1e-12)
    np.testing.assert_allclose(tubes_cached[0].vel_xy, tb.vel_xy, atol=1e-12)
    assert cache_ms < 0.05, f"Non-10Hz cached dynamic tube return took {cache_ms:.4f} ms"

    # roll_on_stance_switch must rigidly transform cached tubes (pos_xy & vel_xy) and _moving_cells
    dx_sw, dy_sw, dyaw_sw = 0.25, -0.24, 0.18
    c_r, s_r = math.cos(dyaw_sw), math.sin(dyaw_sw)
    px_r = float(tb.pos_xy[0]) - dx_sw
    py_r = float(tb.pos_xy[1]) - dy_sw
    exp_pos = np.array([c_r * px_r + s_r * py_r, -s_r * px_r + c_r * py_r], dtype=np.float64)
    exp_vel = np.array(
        [c_r * float(tb.vel_xy[0]) + s_r * float(tb.vel_xy[1]), -s_r * float(tb.vel_xy[0]) + c_r * float(tb.vel_xy[1])],
        dtype=np.float64,
    )
    gb.roll_on_stance_switch((dx_sw, dy_sw), dyaw_sw)
    tubes_warped = gb.extract_dynamic_obstacle_tubes(t_now=0.40)
    assert len(tubes_warped) == 1
    np.testing.assert_allclose(tubes_warped[0].pos_xy, exp_pos, atol=1e-6)
    np.testing.assert_allclose(tubes_warped[0].vel_xy, exp_vel, atol=1e-6)

    # Reset clears cached tubes
    gb.reset()
    assert gb.extract_dynamic_obstacle_tubes(t_now=0.42) == []


# ---------------------------------------------------------------------------
# 7. Phase R1 ego_sampler_np Numerical Equivalence
# ---------------------------------------------------------------------------


def test_ego_sampler_np_splat_and_forward_raw_numerical_equivalence(tmp_path: Path) -> None:
    """Verify splat_ref_path_heatmap_np (< 1e-5) & NumpyEgoFootstepSampler.forward_raw (< 1e-6)."""
    rng = np.random.default_rng(2026)

    # Build diverse test paths: normal straight, S-curve, out-of-grid diagonal, stop/degenerate,
    # partially degenerate trailing repeat, and micro-segment.
    t12 = np.linspace(0.0, 1.0, 12, dtype=np.float32)
    p_straight = np.zeros((12, 5), dtype=np.float32)
    p_straight[:, 0] = 3.0 * t12
    p_straight[:, 2] = 1.0

    p_curve = np.zeros((12, 5), dtype=np.float32)
    p_curve[:, 0] = -0.3 + 3.2 * t12
    p_curve[:, 1] = 0.85 * np.sin(2.5 * t12)
    p_curve[:, 2] = np.cos(0.4 * t12)
    p_curve[:, 3] = np.sin(0.4 * t12)

    p_out = np.zeros((12, 5), dtype=np.float32)
    p_out[:, 0] = -2.0 + 9.0 * t12
    p_out[:, 1] = -3.5 + 7.5 * t12
    p_out[:, 2] = 1.0

    p_stop = np.tile(np.array([0.15, -0.10, 1.0, 0.0, 1.0], dtype=np.float32), (12, 1))

    p_tail_deg = p_curve.copy()
    p_tail_deg[6:, :2] = p_tail_deg[5, :2]
    p_tail_deg[6:, 4] = 1.0

    p_micro = p_stop.copy()
    p_micro[1:, 0] += 1e-4

    all_paths = [p_straight, p_curve, p_out, p_stop, p_tail_deg, p_micro]
    for idx, p in enumerate(all_paths):
        got = splat_ref_path_heatmap_np(p)
        ref = _splat_bruteforce_ref(p)
        err = float(np.max(np.abs(got - ref)))
        assert err < 1e-5, f"splat_ref_path_heatmap_np case {idx} max_abs_err={err:.3e} >= 1e-5"

    # Batched equivalence
    batch_p = np.stack(all_paths, axis=0)
    got_b = splat_ref_path_heatmap_np(batch_p)
    ref_b = _splat_bruteforce_ref(batch_p)
    assert float(np.max(np.abs(got_b - ref_b))) < 1e-5

    # Custom cell_xy equivalence
    custom_x, custom_y = np.meshgrid(np.linspace(-0.5, 2.5, 32), np.linspace(-1.5, 1.5, 32), indexing="ij")
    custom_cell = np.stack((custom_x, custom_y), axis=-1)[None].astype(np.float32)
    got_c = splat_ref_path_heatmap_np(batch_p, cell_xy=custom_cell, sigma_m=0.15)
    ref_c = _splat_bruteforce_ref(batch_p, cell_xy=custom_cell, sigma_m=0.15)
    assert float(np.max(np.abs(got_c - ref_c))) < 1e-5

    # NumpyEgoFootstepSampler.forward_raw equivalence vs brute-force baseline (and PyTorch if available)
    samplers_to_check: list[tuple[str, NumpyEgoFootstepSampler]] = []
    if TEACHER_BEST_NPZ.exists():
        samplers_to_check.append(("teacher_best", NumpyEgoFootstepSampler.load_npz(TEACHER_BEST_NPZ)))
    else:
        # Fallback synthetic schema=3 weights
        for obs_dim in (34, 40):
            layout = {
                "convs.0": (16, 7, 3, 3),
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
            w = {}
            for k, sh in layout.items():
                w[f"{k}.weight"] = rng.normal(0.0, 0.05, size=sh).astype(np.float32)
                w[f"{k}.bias"] = rng.normal(0.0, 0.02, size=(sh[0],)).astype(np.float32)
            w["gru.weight_ih"] = rng.normal(0.0, 0.05, size=(384, 256)).astype(np.float32)
            w["gru.weight_hh"] = rng.normal(0.0, 0.05, size=(384, 128)).astype(np.float32)
            w["gru.bias_ih"] = rng.normal(0.0, 0.02, size=(384,)).astype(np.float32)
            w["gru.bias_hh"] = rng.normal(0.0, 0.02, size=(384,)).astype(np.float32)
            samplers_to_check.append((f"synth_{obs_dim}", NumpyEgoFootstepSampler(obs_dim, w)))

    for label, sampler in samplers_to_check:
        # Test single sample (B=1 unbatched) and batched (B=2, B=3)
        for batch in (None, 2, 3):
            if batch is None:
                inps = tuple(rng.normal(0.0, 0.25, size=s).astype(np.float32) for s in sampler.input_shapes)
                inps = (inps[0], inps[1], p_curve, inps[3], inps[4], inps[5])
            else:
                inps = tuple(rng.normal(0.0, 0.25, size=(batch, *s)).astype(np.float32) for s in sampler.input_shapes)
                inps = (inps[0], inps[1], np.stack(all_paths[:batch], axis=0), inps[3], inps[4], inps[5])
            raw_opt, h_opt = sampler.forward_raw(*inps)
            raw_ref, h_ref = _sampler_bruteforce_ref(sampler, *inps)
            err_h = float(np.max(np.abs(h_opt - h_ref)))
            # Float32 GEMM accumulation differs by at most ~2 ULPs on large stop logits (|raw| ~ 5..12)
            np.testing.assert_allclose(raw_opt, raw_ref, atol=1e-6, rtol=1e-6)
            assert err_h < 1e-6, f"{label} batch={batch} h_next err={err_h:.3e} >= 1e-6"

        # Save/load bit-exact roundtrip
        saved = sampler.save_npz(tmp_path / f"{label}.npz")
        reloaded = NumpyEgoFootstepSampler.load_npz(saved)
        inps_rt = tuple(rng.normal(0.0, 0.25, size=s).astype(np.float32) for s in sampler.input_shapes)
        r1, h1 = sampler.forward_raw(*inps_rt)
        r2, h2 = reloaded.forward_raw(*inps_rt)
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(h1, h2)

    # Cross-check against PyTorch EgoFootstepSamplerNet if torch is installed
    try:
        import torch

        from supermimic.policy.ego_footstep_net import EgoFootstepSamplerNet
    except ImportError:
        torch = None

    if torch is not None and samplers_to_check:
        sampler = samplers_to_check[-1][1]
        model = EgoFootstepSamplerNet(obs_dim=sampler.obs_dim)
        sd = model.state_dict()
        for k, v in sampler.weights.items():
            if k in sd:
                sd[k] = torch.from_numpy(v.copy())
        model.load_state_dict(sd, strict=False)
        model.eval()
        inps_pt = tuple(rng.normal(0.0, 0.25, size=(2, *s)).astype(np.float32) for s in sampler.input_shapes)
        inps_pt = (inps_pt[0], inps_pt[1], np.stack([p_straight, p_curve], axis=0), inps_pt[3], inps_pt[4], inps_pt[5])
        raw_np, h_np = sampler.forward_raw(*inps_pt)
        with torch.no_grad():
            raw_t, h_t = model(*(torch.from_numpy(x) for x in inps_pt))
        # Within 1e-6 atol & 1e-6 rtol (<= 4 ULPs on |logit| ~ 7 in float32) and strict < 1e-6 on h_next
        np.testing.assert_allclose(raw_np, raw_t.numpy(), atol=1e-6, rtol=1e-6)
        assert float(np.max(np.abs(h_np - h_t.numpy()))) < 1e-6

        # Also verify fast single-sample decode_ego_output matches decode_sampler_output_np (< 1e-6)
        from supermimic.planner import decode_ego_output
        from supermimic.planner.footstep_sampler_np import decode_sampler_output_np

        obs_sample = np.zeros(sampler.obs_dim, dtype=np.float32)
        obs_sample[0] = 1.0  # L-swing
        obs_sample[14:19] = (0.15, 0.24, 0.0, 1.0, 0.0)
        dec_fast = decode_ego_output(raw_np[0], obs_sample, phi=0.2)
        dec_ref = decode_sampler_output_np(raw_np[0], obs_sample, horizon_steps=6, num_modes=3, phi=0.2)
        assert float(np.max(np.abs(dec_fast.steps_se2 - dec_ref.steps_se2))) < 1e-6
        assert float(np.max(np.abs(dec_fast.pi_logits - dec_ref.pi_logits))) < 1e-6


# ---------------------------------------------------------------------------
# 8. Dual-Mode thin vs legacy Smoke Test (FootstepGoalSource & sim2sim.py)
# ---------------------------------------------------------------------------


def test_dual_mode_thin_vs_legacy_goal_source_and_sim2sim_smoke(tmp_path: Path) -> None:
    """Verify ego_planner_mode=('thin'|'legacy') on FootstepGoalSource and sim2sim.footstep_gate."""
    teacher_npz = TEACHER_BEST_NPZ
    if not teacher_npz.exists():
        warm_src = next(
            (
                p
                for p in (
                    REPO_ROOT / "logs" / "ego_teacher_v3_rl_termfix" / "teacher_best.npz",
                    REPO_ROOT / "logs" / "ego_teacher_v2_path_v1" / "teacher_best.npz",
                )
                if p.exists()
            ),
            None,
        )
        if warm_src is None:
            pytest.skip(f"Missing {TEACHER_BEST_NPZ}")
        try:
            from supermimic.policy.ego_footstep_net import warmstart_ego_teacher_from_npz
        except ImportError:
            pytest.skip(f"Missing {TEACHER_BEST_NPZ} and torch unavailable for warmstart")
        teacher_npz = warmstart_ego_teacher_from_npz(warm_src).to_numpy().save_npz(
            tmp_path / "teacher_warm_v3.npz"
        )
    bundle_path = WALK_GEN2_BUNDLE if WALK_GEN2_BUNDLE.exists() else WALK_V3_BUNDLE
    dcfg = DeployConfig.load(bundle_path)
    land_arg = LANDABILITY_GEN2_NPZ if LANDABILITY_GEN2_NPZ.exists() else None

    with pytest.raises(ValueError, match="ego_planner_mode"):
        FootstepGoalSource(dcfg, hybrid_teacher_npz=teacher_npz, ego_planner_mode="invalid")

    # FootstepGoalSource builds EgoPathFootstepPlanner for thin and HybridFootstepPlanner for legacy
    src_thin = FootstepGoalSource(
        dcfg,
        use_hybrid_planner=True,
        hybrid_teacher_npz=teacher_npz,
        hybrid_landability_npz=land_arg,
        ego_planner_mode="thin",
    )
    pl_thin = src_thin._ensure_planner()
    assert isinstance(pl_thin, EgoPathFootstepPlanner)
    assert isinstance(pl_thin.cfg, EgoPathPlannerCfg)

    src_legacy = FootstepGoalSource(
        dcfg,
        use_hybrid_planner=True,
        hybrid_teacher_npz=teacher_npz,
        hybrid_landability_npz=land_arg,
        ego_planner_mode="legacy",
    )
    pl_legacy = src_legacy._ensure_planner()
    assert isinstance(pl_legacy, HybridFootstepPlanner)

    # DeployCore step smoke on thin mode (including emergency stop fallback without set_terminal_stance)
    dummy_pol = lambda obs, g: np.zeros(29, dtype=np.float64)
    core_thin = DeployCore(dcfg, dummy_pol, src_thin)
    q0 = dcfg.default_joint_pos.copy()
    dq0 = np.zeros(29, dtype=np.float64)
    gyro0 = np.zeros(3, dtype=np.float64)
    quat0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    core_thin.step(q0, dq0, gyro0, quat0, advance=False, t_now=0.0)
    src_thin.set_local_trajectory(np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]]), t_obs=0.0, is_terminal=False)
    sr1 = core_thin.step(q0, dq0, gyro0, quat0, advance=True, t_now=0.02)
    assert sr1.abort is None
    assert src_thin.active_mode in (MODE_LEFT_SWING, MODE_RIGHT_SWING)
    src_thin._plan_emergency_stop_goal(src_thin.last_estimate)
    assert len(pl_thin.path) == 2 and pl_thin.path.total_length == 0.0 and pl_thin._path_is_terminal

    # Short closed-loop 1 kHz sim2sim.py smoke for BOTH thin and legacy
    import sim2sim

    ckpt_name = "footstep_walk_gen2_stable_60k" if WALK_GEN2_BUNDLE.exists() else "footstep_walk_v3_60k"
    for mode_name in ("thin", "legacy"):
        res = sim2sim.footstep_gate(
            ckpt_name,
            ego_suite=True,
            path_duration_s=2.0,
            planner="hybrid",
            teacher_npz=str(teacher_npz),
            landability_npz=str(land_arg) if land_arg is not None else None,
            ego_planner=mode_name,
            trials=1,
            workers=1,
        )
        assert res["ego_planner"] == mode_name
        assert res["survived_all"] is True
        row = res["trial_rows"][0]
        assert row["ego_planner"] == mode_name
        assert row["fall"] is False
        assert row["n_aborts"] == 0
        assert row["tier_counts"]["hold_step"] > 0
        assert "hold_step_ms" in row["planner_timing_ms"]
        if mode_name == "thin":
            assert row["planner_timing_ms"]["qp_ms"]["count"] == 0
            assert row["planner_timing_ms"]["astar_ms"]["count"] == 0
            assert row["planner_timing_ms"]["hold_step_ms"]["count"] > 0


# ---------------------------------------------------------------------------
# 9. 10 Hz Instantaneous Foreground Separation, Vacated Closure & Continuous CPA
# ---------------------------------------------------------------------------


def _make_mid360_synthetic_scan(
    origin: np.ndarray,
    *,
    pillars: list[tuple[float, float, float, float]] = (),
    walls_y: list[tuple[float, float, float, float]] = (),
    max_range: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate single-sided 360-ray horizontal+ground Mid-360 scan against pillars and walls."""
    az = np.linspace(-math.pi, math.pi, 360, endpoint=False, dtype=np.float64)
    # Two elevation rings: ground-grazing downward ring (-0.38 rad) + body-height ring (-0.08 rad)
    rays_list = []
    for el in (-0.38, -0.08):
        ce, se = math.cos(el), math.sin(el)
        rays_list.append(np.column_stack([ce * np.cos(az), ce * np.sin(az), np.full_like(az, se)]))
    rays = np.concatenate(rays_list, axis=0)
    n = rays.shape[0]
    best_t = np.full(n, max_range, dtype=np.float64)
    hits = np.zeros(n, dtype=bool)
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])

    # Ground plane z = 0
    down = rays[:, 2] < -1e-6
    t_g = np.where(down, -oz / np.where(down, rays[:, 2], -1.0), max_range + 1.0)
    g_hit = down & (t_g > 0.05) & (t_g < best_t)
    best_t = np.where(g_hit, t_g, best_t)
    hits |= g_hit

    # Vertical cylinders (cx, cy, r, h)
    for cx, cy, rad, h_cyl in pillars:
        dx, dy = ox - cx, oy - cy
        a = rays[:, 0] ** 2 + rays[:, 1] ** 2
        b = 2.0 * (dx * rays[:, 0] + dy * rays[:, 1])
        c = dx * dx + dy * dy - rad * rad
        disc = b * b - 4.0 * a * c
        ok = (a > 1e-10) & (disc >= 0.0)
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_c = np.where(ok, (-b - sq) / np.where(ok, 2.0 * a, 1.0), max_range + 1.0)
        z_c = oz + t_c * rays[:, 2]
        c_hit = ok & (t_c > 0.05) & (t_c < best_t) & (z_c >= 0.0) & (z_c <= h_cyl)
        best_t = np.where(c_hit, t_c, best_t)
        hits |= c_hit

    # Axis-aligned side walls (y_wall, x0, x1, h)
    for y_w, x0_w, x1_w, h_w in walls_y:
        vy = rays[:, 1]
        ok_w = np.abs(vy) > 1e-6
        t_w = np.where(ok_w, (y_w - oy) / np.where(ok_w, vy, 1.0), max_range + 1.0)
        x_w = ox + t_w * rays[:, 0]
        z_w = oz + t_w * rays[:, 2]
        w_hit = ok_w & (t_w > 0.05) & (t_w < best_t) & (x_w >= x0_w) & (x_w <= x1_w) & (z_w >= 0.0) & (z_w <= h_w)
        best_t = np.where(w_hit, t_w, best_t)
        hits |= w_hit

    endpoints = (origin[None, :].astype(np.float64) + best_t[:, None] * rays).astype(np.float32)
    return endpoints, hits


def test_ego_grid_10hz_non_cleared_single_sided_tracking_vacated_closure_and_stale_sensor() -> None:
    """Verify 10 Hz single-sided r=0.26 m tracking without manual clear, vacated static closure, and stale sensor drop."""
    origin = np.array([0.0, 0.0, 1.20], dtype=np.float32)
    gb = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))

    static_wall = (1.15, 0.50, 2.50, 1.40)
    real_static_pillar = (2.05, -0.45, 0.16, 1.40)  # behind moving pillar mid-pass, re-exposed afterward

    tubes_final: list[DynamicObstacleTube] = []
    tracked_vys: list[float] = []
    # Simulate realistic 50 Hz decay(0.02) + 10 Hz integrate_scan without manually zeroing _l_low/_l_body
    for step_50 in range(81):
        t_k = 0.02 * step_50
        if step_50 > 0:
            gb.decay(0.02)
        if step_50 % 5 == 0:
            cy_dyn = -0.85 + 0.50 * t_k
            pts, hits = _make_mid360_synthetic_scan(
                origin,
                pillars=[real_static_pillar, (1.40, cy_dyn, 0.26, 1.40)],
                walls_y=[static_wall],
            )
            gb.integrate_scan(origin, pts, hits, sensor="mid360", azimuth_fold_clearing=True)
            tubes_final = gb.extract_dynamic_obstacle_tubes(t_now=t_k)
            if t_k >= 0.20 - 1e-9:
                dyn_matches = [
                    tb for tb in tubes_final if float(tb.pos_xy[0]) < 1.50 and float(tb.vel_xy[1]) > 0.25
                ]
                assert len(dyn_matches) == 1, f"Lost moving pillar lock at t={t_k:.2f}: {tubes_final}"
                tracked_vys.append(float(dyn_matches[0].vel_xy[1]))

    # Verify accurate 10 Hz velocity tracking on single-sided r=0.26 m moving cylinder (static wall & pillar excluded)
    assert len(tubes_final) == 1, f"Expected only moving pillar at t=1.60, got {tubes_final}"
    tb = tubes_final[0]
    assert abs(float(np.mean(tracked_vys)) - 0.50) < 0.08, f"Bad mean tracked vy: {tracked_vys}"
    assert 0.30 < float(tb.vel_xy[1]) < 0.70, f"Bad final tracked vy: {tb.vel_xy}"
    assert abs(float(tb.vel_xy[0])) < 0.10, f"Bad tracked vx: {tb.vel_xy}"

    # Verify static memory grid & static dual ESDF have zero phantom trail at early vacated front-face cells,
    # while preserving both the real static pillar behind it and the static wall.
    grid = gb.get_local_grid()
    _stat_low, stat_body = gb.get_static_dual_esdf_m()
    ix_vac, iy_vac = gb.xy_to_indices(np.array([1.14, 1.18]), np.array([-0.85, -0.80]))
    for ix_v, iy_v in zip(ix_vac.tolist(), iy_vac.tolist(), strict=True):
        assert grid[0, ix_v, iy_v] == 0.0 and grid[1, ix_v, iy_v] == 0.0, "Phantom trail left in occ_union!"
        assert stat_body[ix_v, iy_v] > 0.0, "Phantom trail leaked into static_dual_esdf_m!"

    ix_sp, iy_sp = gb.xy_to_indices(np.array([2.05 - 0.16]), np.array([-0.45]))
    ix_w, iy_w = gb.xy_to_indices(np.array([1.50]), np.array([1.15]))
    assert stat_body[int(ix_sp[0]), int(iy_sp[0])] < 0.0, "Real static pillar behind moving pillar was deleted!"
    assert stat_body[int(ix_w[0]), int(iy_w[0])] < 0.0, "Static wall was deleted!"

    # Verify stale sensor deactivation (> 0.25 s without new packets):
    # Inject a D435i hit at (1.70, -0.95) so D435i buffer has a compact obstacle, then let D435i go stale
    # for 0.30 s while Mid-360 reports empty ground. Frozen D435i buffer must NOT emit a track!
    ep_d435, hit_d435 = _make_d435_synthetic_scan(origin, pillars=[(1.70, -0.95, 0.14, 1.40)])
    gb.integrate_scan(origin, ep_d435, hit_d435, sensor="d435", azimuth_fold_clearing=True)
    gb.integrate_scan(origin, ep_d435, hit_d435, sensor="d435", azimuth_fold_clearing=True)
    assert gb._scan_d435_age_s == 0.0
    for s in range(1, 31):
        gb.decay(0.02)
        if s % 5 == 0:
            pts_e, hits_e = _make_mid360_synthetic_scan(origin)
            gb.integrate_scan(origin, pts_e, hits_e, sensor="mid360", azimuth_fold_clearing=True)
            gb.extract_dynamic_obstacle_tubes(t_now=1.6 + 0.02 * s)
            if 0.02 * s > gb.cfg.scan_active_timeout_s + 1e-6:
                assert all(tr.last_t <= 1.80 + 1e-6 for tr in gb._tracks)
    assert gb._scan_d435_age_s > gb.cfg.scan_active_timeout_s
    assert gb._tracks == [], f"Stale D435i hits leaked into 10 Hz tracks after timeout: {gb._tracks}"

    # Verify jittering static pillar (+-0.03 m) and 1-cell speckle do not emit fake moving tubes or get erased
    gb_jit = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))
    for k in range(8):
        t_j = 0.10 * k
        gb_jit.decay(0.10)
        dy_j = 0.03 * ((-1) ** k)
        pts_j, hits_j = _make_mid360_synthetic_scan(origin, pillars=[(1.50, 0.25 + dy_j, 0.16, 1.40)])
        # Append an isolated 1-cell moving speckle far away
        speckle = np.array([[2.60, -1.20 + 0.07 * (k % 2), 0.90]], dtype=np.float32)
        pts_all = np.concatenate([pts_j, speckle], axis=0)
        hits_all = np.concatenate([hits_j, np.array([True], dtype=bool)], axis=0)
        gb_jit.integrate_scan(origin, pts_all, hits_all, sensor="mid360", azimuth_fold_clearing=True)
        tubes_j = gb_jit.extract_dynamic_obstacle_tubes(t_now=t_j)
        assert tubes_j == [], f"Jittering static pillar or 1-cell speckle triggered fake dynamic tube: {tubes_j}"
    _, sb_j = gb_jit.get_static_dual_esdf_m()
    ix_j, iy_j = gb_jit.xy_to_indices(np.array([1.50 - 0.16]), np.array([0.25]))
    assert sb_j[int(ix_j[0]), int(iy_j[0])] < 0.0, "Jittering static pillar was falsely erased from static ESDF!"


def test_cpa_midstep_trunk_cut_push_direction_and_receding_behind_immunity() -> None:
    """Verify continuous CPA catches s*=0.35*dt mid-step trunk cut missed at t=dt, and ignores receding rear obs."""
    planner = EgoPathFootstepPlanner(teacher=_DeterministicMockTeacher(dx=0.24, dy_mag=0.24))
    frame = FootstepTarget(FOOT_RIGHT, np.array([0.0, -0.12, 0.0]), 0.0, 0.0, 0.05)
    swing = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    step = FootstepTarget(FOOT_LEFT, np.array([0.24, 0.12, 0.0]), 0.0, 0.40, 0.05, False, 0.0, 0.45)

    # Trunk sweeps b0=(0,0) -> b1=(0.12,0) over dt=0.40 (v_trunk=(0.30, 0)).
    # Tall pillar moves along y=-0.25 with vx=-2.00 from x0=0.322: s*=0.322/2.30=0.14=0.35*dt,
    # b(0.14)=(0.042, 0), o(0.14)=(0.042, -0.25) -> gap = 0.25 - 0.14 - 0.32 - 0.05 = -0.26 < 0,
    # while at t=0.40 o=( -0.478, -0.25) is strictly clear (+0.118 > 0) and swing foot stays >= 0.37 m away!
    cut_obs = DynamicObstacleTube(
        pos_xy=np.array([0.322, -0.25]),
        vel_xy=np.array([-2.00, 0.0]),
        radius=0.14,
        sigma_v=0.0,
        t0=0.0,
        height=1.70,
    )
    planner.set_obstacles([cut_obs])
    gap, dx, dy = planner._envelope(frame.pos, swing, step, frame, 0, 0.0, 0.40)
    assert gap == pytest.approx(-0.26, abs=1e-6)
    assert abs(dx) < 1e-6 and dy == pytest.approx(0.25, abs=1e-6)

    # Guardrail pushes step away in +Y direction (outward from o(0.14) at y=-0.25)
    orig_y = float(step.pos[1])
    planner._guard(frame, swing, [step, step.copy()], 0.0, locked=False)
    assert step.pos[1] > orig_y + 0.01

    # Receding tall obstacle behind robot (gap < 0 at s=0, clear for s >= 0.15*dt=0.06) must NOT trigger!
    receding = DynamicObstacleTube(
        pos_xy=np.array([-0.44, 0.0]),
        vel_xy=np.array([-1.60, 0.0]),
        radius=0.14,
        sigma_v=0.0,
        t0=0.0,
        height=1.70,
    )
    planner.set_obstacles([receding])
    gap_rec, _, _ = planner._envelope(frame.pos, swing, step, frame, 0, 0.0, 0.40)
    assert gap_rec > 0.0, f"Receding rear obstacle falsely triggered negative CPA clearance: {gap_rec}"


def test_multistep_swing_recurrence_and_unified_5cm_dyn_intrusion() -> None:
    """Verify step-1 swing starts from stance (frame.pos) and dynamic_only enforces 5 cm margin."""
    teacher = _DeterministicMockTeacher(dx=0.24, dy_mag=0.24, step_t=0.40)
    planner = EgoPathFootstepPlanner(teacher=teacher, cfg=EgoPathPlannerCfg())
    planner.set_path(_make_straight_path(length_m=4.0))

    # Static low obstacle centered at local (0.24, -0.02) -> world (0.24, -0.14) in F_stance_td (frame=(0, -0.12)).
    # Step 0 u1=(0.24, +0.12) & swing along y=+0.12 are clear, step 1 u2=(0.48, -0.12) is clear,
    # and the buggy midpoint (u1+u2)/2=(0.36, 0.0) is clear, ONLY step 1's true swing midpoint
    # (p_R + u2)/2 = (0.24, -0.12) hits the obstacle!
    centers = grid_cell_centers().reshape(64, 64, 2)
    cx, cy = centers[..., 0], centers[..., 1]
    foot_m = (np.hypot(cx - 0.24, cy + 0.02) - 0.02).astype(np.float32)
    body_m = np.ones_like(foot_m)
    esdf = DualESDF(foot_m, body_m, margin=planner.cfg.obs_safety_margin_m)
    grid = np.zeros((6, 64, 64), dtype=np.float32)
    grid[2] = 1.0
    planner.set_teacher_perception(grid, esdf)

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.06, -0.02], dtype=np.float64)
    plan = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    assert plan.diagnostics.mode_min_clearance_m[0] < -0.05, (
        f"Multi-step swing recurrence missed obstacle on step-1 true swing midpoint: {plan.diagnostics.mode_min_clearance_m}"
    )
    assert plan.steps[1].pos[1] > -0.12 + 0.01, f"Guard failed to push u2 in +Y: u2={plan.steps[1].pos}"

    # Verify unified 5 cm margin in dynamic_only HOLD_STEP intrusion check:
    # Low moving obstacle leaving +0.025 m raw clearance (> 0 without margin, -0.025 < 0 with 0.05 m margin).
    planner2 = EgoPathFootstepPlanner(teacher=_DeterministicMockTeacher(dx=0.24, dy_mag=0.24, step_t=0.40))
    planner2.set_path(_make_straight_path(length_m=4.0))
    p0 = planner2.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    u1 = p0.steps[0].pos[:2]
    # At phi=0.35, dt_rem = 0.65 * 0.40 = 0.26 s; obstacle at u1 + (0, 0.275) at t_now + 0.26 s
    dt_rem = 0.26
    obs_5cm = DynamicObstacleTube(
        pos_xy=np.array([float(u1[0]) - 0.12 * dt_rem, float(u1[1]) + 0.275]),
        vel_xy=np.array([0.12, 0.0]),
        radius=0.15,
        sigma_v=0.0,
        t0=0.20,
        height=0.16,
    )
    planner2.set_obstacles([obs_5cm])
    p_mid = planner2.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.35, xi_dcm=xi, t_now=0.20, step_id=1)
    assert p_mid.diagnostics.replanned is True
    assert p_mid.diagnostics.fallback_tier != HYBRID_TIER_HOLD_STEP


def test_ego_grid_6ch_velocity_write_roll_rotation_and_clear() -> None:
    """Verify LocalEgoGridBuilder populates [4,5] on confirmed moving segments, zeroes static, and rotates on switch."""
    from supermimic.planner.ego_grid import EGO_VEL_NORM_MPS, LocalEgoGridBuilder, LocalEgoGridCfg

    gb = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))
    origin = np.array([0.0, 0.0, 1.20], dtype=np.float32)
    angs = np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False, dtype=np.float32)
    static_pillar = np.stack(
        [1.10 + 0.14 * np.cos(angs), -0.90 + 0.14 * np.sin(angs), np.full_like(angs, 0.90)],
        axis=1,
    )

    tubes = []
    for k in range(4):
        t_k = 0.12 * k
        gb._l_low.fill(0.0)
        gb._l_body.fill(0.0)
        gb._vis_conf.fill(0.5)
        cx = 1.65 - 0.15 * t_k
        cy = -0.30 + 0.45 * t_k
        dyn_pillar = np.stack(
            [cx + 0.14 * np.cos(angs), cy + 0.14 * np.sin(angs), np.full_like(angs, 0.90)],
            axis=1,
        )
        pts = np.concatenate([static_pillar, dyn_pillar], axis=0)
        gb.integrate_scan(origin, pts, np.ones(pts.shape[0], dtype=bool), sensor="mid360")
        tubes = gb.extract_dynamic_obstacle_tubes(t_now=t_k)

    assert len(tubes) == 1
    tb = tubes[0]
    grid = gb.get_local_grid()
    assert grid.shape == (6, 64, 64)

    # Static obstacle cell must stay strictly zero in velocity channels [4, 5].
    ix_st, iy_st = gb.xy_to_indices(np.array([1.10 + 0.14]), np.array([-0.90]))
    assert grid[4, int(ix_st[0]), int(iy_st[0])] == 0.0
    assert grid[5, int(ix_st[0]), int(iy_st[0])] == 0.0

    # Moving tube center/cells carry normalized velocity matching clip(tb.vel_xy / EGO_VEL_NORM_MPS, -1, 1).
    vx_exp = float(np.clip(tb.vel_xy[0] / EGO_VEL_NORM_MPS, -1.0, 1.0))
    vy_exp = float(np.clip(tb.vel_xy[1] / EGO_VEL_NORM_MPS, -1.0, 1.0))
    nz_mask = (np.abs(grid[4]) > 1e-6) | (np.abs(grid[5]) > 1e-6)
    assert np.any(nz_mask)
    np.testing.assert_allclose(grid[4, nz_mask], vx_exp, atol=1e-5)
    np.testing.assert_allclose(grid[5, nz_mask], vy_exp, atol=1e-5)

    # Stance switch warp must rotate velocity vectors by R_z(-dpsi) and keep OOB cells at 0.0.
    dyaw = 0.35
    c_r, s_r = math.cos(dyaw), math.sin(dyaw)
    vx_rot = c_r * vx_exp + s_r * vy_exp
    vy_rot = -s_r * vx_exp + c_r * vy_exp
    gb.roll_on_stance_switch((0.14, -0.14), dyaw)
    grid_rot = gb.get_local_grid()
    nz_rot = (np.abs(grid_rot[4]) > 1e-6) | (np.abs(grid_rot[5]) > 1e-6)
    assert np.any(nz_rot)
    np.testing.assert_allclose(grid_rot[4, nz_rot], vx_rot, atol=1e-4)
    np.testing.assert_allclose(grid_rot[5, nz_rot], vy_rot, atol=1e-4)

    # Reset clears velocity channels completely.
    gb.reset()
    grid_rst = gb.get_local_grid()
    np.testing.assert_array_equal(grid_rst[4:6], 0.0)


def test_guard_head_on_dynamic_evades_laterally_not_backward() -> None:
    """Head-on moving cylinder must trigger lateral evasion that raises d_perp, not backward retreat."""
    planner = EgoPathFootstepPlanner(
        teacher=_DeterministicMockTeacher(dx=0.24, dy_mag=0.24, step_t=0.42),
        enable_dynamic_evade=True,
    )
    frame = FootstepTarget(FOOT_RIGHT, np.array([0.0, -0.12, 0.0]), 0.0, 0.0, 0.05)
    swing = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    step = FootstepTarget(FOOT_LEFT, np.array([0.24, 0.12, 0.0]), 0.0, 0.42, 0.05, False, 0.0, 0.47)
    base_pos = step.pos.copy()

    # Tall head-on cylinder (dyn_05-like): r=0.16, h=0.80, v=(-0.30, 0.0) aimed directly at b1=(0.12, 0.0).
    head_on = DynamicObstacleTube(
        pos_xy=np.array([0.62, 0.0]),
        vel_xy=np.array([-0.30, 0.0]),
        radius=0.16,
        sigma_v=0.06,
        t0=0.0,
        height=0.80,
        obs_id=5,
    )
    planner.set_obstacles([head_on])
    ref = np.column_stack([np.linspace(0.0, 2.2, 12), np.zeros(12), np.ones(12), np.zeros(12), np.zeros(12)]).astype(np.float32)
    b1_before = 0.5 * (base_pos[:2] + frame.pos[:2])
    planner._guard(frame, swing, [step, step.copy()], 0.0, locked=False, ref=ref, t_now=0.0)
    b1_after = 0.5 * (step.pos[:2] + frame.pos[:2])

    assert abs(float(b1_after[1])) > abs(float(b1_before[1])) + 0.05, f"Expected lateral d_perp gain: {b1_before} -> {b1_after}"
    # Head-on deep threat must never rush forward, and stays forward of stance (at most -0.06 m stride trim).
    assert float(step.pos[0] - base_pos[0]) <= 1e-6, f"Unexpected forward rush into head-on threat: {base_pos} -> {step.pos}"
    assert float(step.pos[0] - base_pos[0]) >= -0.06 - 1e-6, f"Unexpected full backward retreat: {base_pos} -> {step.pos}"
    assert 5 in planner._evade_side

    # Mild head-on threat (-0.05 <= gap < 0): keeps pure lateral evasion with zero stride trim.
    mild_head_on = DynamicObstacleTube(
        pos_xy=np.array([0.78, 0.0]),
        vel_xy=np.array([-0.30, 0.0]),
        radius=0.16,
        sigma_v=0.06,
        t0=0.0,
        height=0.80,
        obs_id=6,
    )
    planner.set_obstacles([mild_head_on])
    step_mild = FootstepTarget(FOOT_LEFT, base_pos.copy(), 0.0, 0.42, 0.05, False, 0.0, 0.47)
    planner._guard(frame, swing, [step_mild, step_mild.copy()], 0.0, locked=False, ref=ref, t_now=0.0)
    assert abs(float(0.5 * (step_mild.pos[1] + frame.pos[1]))) > abs(float(b1_before[1])) + 0.05
    assert float(step_mild.pos[0] - base_pos[0]) >= -1e-6


def test_evade_side_sticky_and_flips_when_static_blocked() -> None:
    """_evade_side stays sticky across steps, then flips automatically if static ESDF blocks that side."""
    planner = EgoPathFootstepPlanner(
        teacher=_DeterministicMockTeacher(dx=0.24, dy_mag=0.24, step_t=0.42),
        enable_dynamic_evade=True,
    )
    frame = FootstepTarget(FOOT_RIGHT, np.array([0.0, -0.12, 0.0]), 0.0, 0.0, 0.05)
    swing = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    ref = np.column_stack([np.linspace(0.0, 2.2, 12), np.zeros(12), np.ones(12), np.zeros(12), np.zeros(12)]).astype(np.float32)

    # First encounter: threat slightly at y=-0.02 so +Y side (n_hat=(0,-1), side=-1) is selected.
    obs_a = DynamicObstacleTube(
        pos_xy=np.array([0.62, -0.02]),
        vel_xy=np.array([-0.30, 0.0]),
        radius=0.16,
        sigma_v=0.06,
        t0=0.0,
        height=0.80,
        obs_id=7,
    )
    planner.set_obstacles([obs_a])
    step1 = FootstepTarget(FOOT_LEFT, np.array([0.24, 0.12, 0.0]), 0.0, 0.42, 0.05, False, 0.0, 0.47)
    planner._guard(frame, swing, [step1, step1.copy()], 0.0, locked=False, ref=ref, t_now=0.0)
    side_0 = planner._evade_side[7][0]
    assert side_0 == -1  # moved toward +Y (since v=(-0.3, 0) -> n_hat=(0, -1))
    assert step1.pos[1] > 0.12 + 0.05

    # Next step (0.2 s later): shift threat slightly across centerline to y=+0.03 without static blockage -> stick to +Y!
    obs_b = DynamicObstacleTube(
        pos_xy=np.array([0.56, 0.03]),
        vel_xy=np.array([-0.30, 0.0]),
        radius=0.16,
        sigma_v=0.06,
        t0=0.20,
        height=0.80,
        obs_id=7,
    )
    planner.set_obstacles([obs_b])
    step2 = FootstepTarget(FOOT_LEFT, np.array([0.24, 0.12, 0.0]), 0.0, 0.42, 0.05, False, 0.20, 0.67)
    planner._guard(frame, swing, [step2, step2.copy()], 0.0, locked=False, ref=ref, t_now=0.20)
    assert planner._evade_side[7][0] == side_0
    assert step2.pos[1] > 0.12 + 0.05

    # Now place a static pillar blocking the +Y side (local y=+0.72 relative to frame=(0,-0.12) => world y=+0.60).
    centers = grid_cell_centers().reshape(64, 64, 2)
    cx, cy = centers[..., 0], centers[..., 1]
    body_m = (np.hypot(cx - 0.24, cy - 0.72) - 0.20).astype(np.float32)
    esdf = DualESDF(body_m, body_m, margin=planner.cfg.obs_safety_margin_m)
    grid = np.zeros((6, 64, 64), dtype=np.float32)
    grid[2] = 1.0
    planner.set_teacher_perception(grid, esdf)
    step3 = FootstepTarget(FOOT_LEFT, np.array([0.24, 0.12, 0.0]), 0.0, 0.42, 0.05, False, 0.40, 0.87)
    planner._guard(frame, swing, [step3, step3.copy()], 0.0, locked=False, ref=ref, t_now=0.40)
    assert planner._evade_side[7][0] == -side_0
    # Must remain strictly clear of static pillar on +Y side!
    gap_stat = planner._static_envelope(frame.pos, swing, step3, frame, 0)[0]
    assert gap_stat >= 0.0, f"Evaded into static ESDF: gap_stat={gap_stat}"

    # reset() clears _evade_side memory.
    planner.reset()
    assert planner._evade_side == {}


def test_dyn_intrusion_hysteresis_phi_cap_and_step_limit() -> None:
    """Two-tier dyn_intrusion: mild (-0.05<=gap<0) caps at phi<0.55/1x; deep (gap<-0.05 or drop>0.10) allows phi<0.62/2x."""
    planner = EgoPathFootstepPlanner(teacher=_DeterministicMockTeacher(dx=0.24, dy_mag=0.24, step_t=0.50))
    planner.set_path(_make_straight_path(length_m=4.0))
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.06, -0.02], dtype=np.float64)
    from supermimic.planner import types as ft_types

    def _obs_exact(cur_u1: np.ndarray, target_gap: float, t_now: float, phi: float) -> DynamicObstacleTube:
        dt_rem = (1.0 - phi) * 0.50
        dist_y = target_gap + 0.18 + ft_types.G1_FOOT_COLLISION_RADIUS + 0.05
        return DynamicObstacleTube(
            pos_xy=np.array([float(cur_u1[0]) - 0.10 * dt_rem, float(cur_u1[1]) + dist_y]),
            vel_xy=np.array([0.10, 0.0]),
            radius=0.18,
            sigma_v=0.0,
            t0=t_now,
            height=0.16,
            obs_id=3,
        )

    # Step 1 (Tier 1 mild intrusion): start clean (gap > 0), then intrude mildly (-0.03 in [-0.05, 0)).
    p0 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    assert p0.diagnostics.replanned is True
    cur_u1 = p0.steps[0].pos[:2]

    # Mild intrusion at phi=0.20 triggers 1st replan.
    planner.set_obstacles([_obs_exact(cur_u1, -0.03, 0.10, 0.20)])
    p_mild1 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.20, xi_dcm=xi, t_now=0.10, step_id=1)
    assert p_mild1.diagnostics.replanned is True
    assert planner._dyn_replan_count_step == 1

    # Small worsening (< hyst=0.05) relative to _dyn_gap stays in hold_step even if deep.
    cur_u1 = p_mild1.steps[0].pos[:2]
    obs_hyst = _obs_exact(cur_u1, -0.04, 0.20, 0.40)
    planner.set_obstacles([obs_hyst])
    actual_gap_h = planner._clearance(p_mild1.stance_foot, p_L, p_mild1.steps, 0.20, 0.40, dynamic_only=True)
    planner._dyn_gap = actual_gap_h + 0.03  # worsened by only 0.03 < 0.05 hyst
    p_hyst = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.40, xi_dcm=xi, t_now=0.20, step_id=1)
    assert p_hyst.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP

    # Second MILD intrusion (actual_gap in [-0.05, 0), drop < 0.10) blocked by soft max_per_step=1!
    obs_mild2 = _obs_exact(cur_u1, -0.02, 0.20, 0.40)
    planner.set_obstacles([obs_mild2])
    actual_gap_m2 = planner._clearance(p_mild1.stance_foot, p_L, p_mild1.steps, 0.20, 0.40, dynamic_only=True)
    assert -0.05 <= actual_gap_m2 < 0.0
    planner._dyn_gap = 0.02  # worsened from +0.02 -> ~-0.02 (drop < 0.10, mild band)
    p_soft_cap = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.40, xi_dcm=xi, t_now=0.20, step_id=1)
    assert p_soft_cap.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP

    # Deep physical penetration (gap = -0.18 < -0.05) at phi=0.58 (< 0.62): Tier 2 escape hatch fires 2nd replan!
    planner.set_obstacles([_obs_exact(cur_u1, -0.18, 0.29, 0.58)])
    p_hard2 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.58, xi_dcm=xi, t_now=0.29, step_id=1)
    assert p_hard2.diagnostics.replanned is True
    assert p_hard2.diagnostics.fallback_tier != HYBRID_TIER_HOLD_STEP
    assert planner._dyn_replan_count_step == 2

    # Third trigger in the same step is blocked by hard_max_per_step=2!
    cur_u1 = p_hard2.steps[0].pos[:2]
    planner.set_obstacles([_obs_exact(cur_u1, planner._dyn_gap - 0.25, 0.38, 0.60)])
    p_hard_cap = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.60, xi_dcm=xi, t_now=0.38, step_id=1)
    assert p_hard_cap.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP

    # Next step resets budget cleanly.
    planner.plan_step(MODE_RIGHT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.55, step_id=2)
    assert planner._dyn_replan_count_step == 0

    # Fresh step: mild intrusion at phi=0.56 (>= 0.55) stays in hold_step; deep intrusion at phi=0.63 (>= 0.62) stays in hold_step!
    planner.set_obstacles([])
    p_s3 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=1.0, step_id=3)
    cur_u1 = p_s3.steps[0].pos[:2]
    planner.set_obstacles([_obs_exact(cur_u1, -0.03, 1.28, 0.56)])
    p_phi_mild = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.56, xi_dcm=xi, t_now=1.28, step_id=3)
    assert p_phi_mild.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP
    planner.set_obstacles([_obs_exact(cur_u1, -0.20, 1.32, 0.63)])
    p_phi_hard = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.63, xi_dcm=xi, t_now=1.32, step_id=3)
    assert p_phi_hard.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP
    assert planner._dyn_replan_count_step == 0


def test_evade_respects_terminal_alignment_without_real_collision() -> None:
    """In terminal gate zone, pure margin violation (-0.05 <= gap < 0) skips lateral evasion override."""
    from supermimic.planner import types as ft_types

    planner = EgoPathFootstepPlanner(
        teacher=_DeterministicMockTeacher(dx=0.24, dy_mag=0.24, step_t=0.42),
        enable_dynamic_evade=True,
    )
    frame = FootstepTarget(FOOT_RIGHT, np.array([0.0, -0.12, 0.0]), 0.0, 0.0, 0.05)
    swing = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    ref = np.column_stack([np.linspace(0.0, 0.5, 12), np.zeros(12), np.ones(12), np.zeros(12), np.ones(12)]).astype(np.float32)

    # Low obstacle leaving +0.02 m physical clearance (gap = -0.03 m within 0.05 m margin).
    dist_y = 0.02 + 0.15 + ft_types.G1_FOOT_COLLISION_RADIUS
    margin_obs = DynamicObstacleTube(
        pos_xy=np.array([0.24 - 0.10 * 0.42, 0.12 + dist_y]),
        vel_xy=np.array([0.10, 0.0]),
        radius=0.15,
        sigma_v=0.0,
        t0=0.0,
        height=0.16,
        obs_id=9,
    )
    planner.set_obstacles([margin_obs])
    step_term = FootstepTarget(FOOT_LEFT, np.array([0.24, 0.12, 0.0]), 0.0, 0.42, 0.05, False, 0.0, 0.47)
    orig = step_term.pos.copy()
    planner._guard(frame, swing, [step_term, step_term.copy()], 0.0, locked=False, ref=ref, in_terminal=True, t_now=0.0)
    np.testing.assert_allclose(step_term.pos, orig, atol=1e-6)

    # Real collision hazard (physical overlap -0.04 m => gap = -0.09 m < -0.05): evasion MUST fire.
    dist_y_col = -0.04 + 0.15 + ft_types.G1_FOOT_COLLISION_RADIUS
    col_obs = DynamicObstacleTube(
        pos_xy=np.array([0.24 - 0.10 * 0.42, 0.12 + dist_y_col]),
        vel_xy=np.array([0.10, 0.0]),
        radius=0.15,
        sigma_v=0.0,
        t0=0.0,
        height=0.16,
        obs_id=9,
    )
    planner.set_obstacles([col_obs])
    step_col = FootstepTarget(FOOT_LEFT, np.array([0.24, 0.12, 0.0]), 0.0, 0.42, 0.05, False, 0.0, 0.47)
    planner._guard(frame, swing, [step_col, step_col.copy()], 0.0, locked=False, ref=ref, in_terminal=True, t_now=0.0)
    assert np.linalg.norm(step_col.pos[:2] - orig[:2]) > 0.05


def test_ego_grid_1cell_gap_bridge_large_low_rear_cylinder_and_wall_safety() -> None:
    """1-cell opposite-neighbor bridge tracks fragmented r=0.29 m low rear cylinder without wall/static leak."""
    # Sample two parallel arcs on a rear r=0.29 m, h=0.135 m cylinder separated by a 1-cell (0.07-0.14 m) gap
    # (mirrors Mid-360 low-ring splits in S1 t0 dyn_14 where raw clusters either split or hit aspect >= 2.5).
    origin = np.array([0.0, 0.0, 1.20], dtype=np.float32)

    def _run_sequence(*, bridge: bool) -> tuple[list[DynamicObstacleTube], LocalEgoGridBuilder]:
        gb = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True, scan_bridge_1cell_gaps=bridge))
        # Static long wall (1.4 m) with a 1-cell gap near x=2.0 m
        wall_y = np.linspace(-0.70, 0.70, 19, dtype=np.float32)
        wall_y = wall_y[np.abs(wall_y) > 0.04]
        wall_pts = np.stack([np.full_like(wall_y, 2.00), wall_y, np.full_like(wall_y, 0.90)], axis=1)
        # Static pillar behind/beside cylinder path at (-0.65, -0.85), >= 0.18 m gap from cylinder surface
        sp_ang = np.linspace(0.0, math.tau, 12, endpoint=False, dtype=np.float32)
        stat_pillar = np.stack([-0.65 + 0.14 * np.cos(sp_ang), -0.85 + 0.14 * np.sin(sp_ang), np.full_like(sp_ang, 0.15)], axis=1)

        out: list[DynamicObstacleTube] = []
        for k in range(5):
            t_k = 0.10 * k
            cx = -0.60 + 0.04 * k
            cy = 0.55 - 0.12 * k
            # Two facing 1-cell-thin chords along X separated by exactly 1 empty grid row (0.14 m = 2*res).
            xs = np.array([-0.24, -0.17, -0.10, -0.03, 0.04, 0.11, 0.18, 0.25], dtype=np.float32)
            row_a = np.stack([cx + xs, np.full_like(xs, cy + 0.07), np.full_like(xs, 0.135)], axis=1)
            row_b = np.stack([cx + xs, np.full_like(xs, cy - 0.07), np.full_like(xs, 0.135)], axis=1)
            pts = np.concatenate([wall_pts, stat_pillar, row_a, row_b], axis=0)
            gb.integrate_scan(origin, pts, np.ones(pts.shape[0], dtype=bool), sensor="mid360", dt=0.10 if k > 0 else 0.0)
            # Track instantaneous occupancy & ensure _occ_low is unmutated by bridge
            out = gb.extract_dynamic_obstacle_tubes(t_now=t_k)
        return out, gb

    tubes_off, _ = _run_sequence(bridge=False)
    tubes_on, gb_on = _run_sequence(bridge=True)

    # Without gap bridging, each 1-cell-thin row has aspect >= 2.5 and is discarded!
    assert len(tubes_off) == 0, f"Expected raw fragmented chords to be rejected, got {tubes_off}"

    # With gap bridging, the cylinder merges into ONE compact low moving tube with correct velocity direction.
    assert len(tubes_on) == 1, f"Expected exactly 1 dynamic tube (wall+static skipped), got {tubes_on}"
    tb = tubes_on[0]
    assert tb.height < 0.20
    assert 0.22 <= tb.radius <= 0.40
    assert tb.vel_xy[1] < -0.10 and tb.vel_xy[0] > 0.0

    # Synthetic empty bridged gap cells (y = cy) must stay strictly free in occ_low, _moving_cells, and vel channels!
    grid = gb_on.get_local_grid()
    cx_last = -0.60 + 0.04 * 4
    cy_last = 0.55 - 0.12 * 4
    ix_gap, iy_gap = gb_on.xy_to_indices(np.array([cx_last]), np.array([cy_last]))
    ig, jg = int(ix_gap[0]), int(iy_gap[0])
    assert grid[0, ig, jg] < 0.5
    assert not bool(gb_on._moving_cells[ig, jg])
    assert grid[4, ig, jg] == 0.0 and grid[5, ig, jg] == 0.0

    # Static pillar behind/beside path and long static wall remain strictly occupied and zero-velocity.
    ix_sp, iy_sp = gb_on.xy_to_indices(np.array([-0.65 + 0.14]), np.array([-0.85]))
    assert grid[0, int(ix_sp[0]), int(iy_sp[0])] > 0.5
    assert grid[4, int(ix_sp[0]), int(iy_sp[0])] == 0.0 and grid[5, int(ix_sp[0]), int(iy_sp[0])] == 0.0
    ix_w, iy_w = gb_on.xy_to_indices(np.array([2.00]), np.array([0.40]))
    assert grid[1, int(ix_w[0]), int(iy_w[0])] > 0.5
    assert grid[4, int(ix_w[0]), int(iy_w[0])] == 0.0 and grid[5, int(ix_w[0]), int(iy_w[0])] == 0.0

    # Low-only non-body-adjacent bridge must NEVER weld a moving tall cylinder to a static low pillar 1 cell away.
    gb_sep = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True, scan_bridge_1cell_gaps=True))
    low_stat_pts = np.array(
        [[1.40, 0.00, 0.16], [1.47, 0.00, 0.16], [1.40, -0.07, 0.16], [1.47, -0.07, 0.16]],
        dtype=np.float32,
    )
    tall_tubes: list[DynamicObstacleTube] = []
    for k in range(5):
        tx = 1.40 + 0.06 * k
        ty = 0.21  # 2 cells (0.14 m = 1 empty cell gap at y=0.07..0.14) away from static low pillar at y=0.00
        tall_pts = np.array(
            [[tx, ty, 0.90], [tx + 0.07, ty, 0.90], [tx, ty + 0.07, 0.90], [tx + 0.07, ty + 0.07, 0.90]],
            dtype=np.float32,
        )
        pts_s = np.concatenate((low_stat_pts, tall_pts), axis=0)
        gb_sep.integrate_scan(origin, pts_s, np.ones(pts_s.shape[0], dtype=bool), sensor="mid360", dt=0.10 if k > 0 else 0.0)
        tall_tubes = gb_sep.extract_dynamic_obstacle_tubes(t_now=0.10 * k)
    assert len(tall_tubes) == 1, f"Expected tall moving pillar tracked cleanly without welding to low static: {tall_tubes}"
    assert tall_tubes[0].height > 0.50 and tall_tubes[0].vel_xy[0] > 0.20
    esdf_sep, _ = gb_sep.get_static_dual_esdf_m()
    ix_ls, iy_ls = gb_sep.xy_to_indices(np.array([1.43]), np.array([-0.03]))
    assert float(esdf_sep[int(ix_ls[0]), int(iy_ls[0])]) < 0.0


def test_enable_dynamic_evade_false_restores_gradient_push() -> None:
    """enable_dynamic_evade defaults to False (P1 A/B winner) and falls back to baseline gradient push."""
    assert EgoPathPlannerCfg().enable_dynamic_evade is False
    planner = EgoPathFootstepPlanner(
        teacher=_DeterministicMockTeacher(dx=0.24, dy_mag=0.24, step_t=0.42),
        enable_dynamic_evade=False,
    )
    frame = FootstepTarget(FOOT_RIGHT, np.array([0.0, -0.12, 0.0]), 0.0, 0.0, 0.05)
    swing = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    base_pos = np.array([0.24, 0.12, 0.0], dtype=np.float64)
    step = FootstepTarget(FOOT_LEFT, base_pos.copy(), 0.0, 0.42, 0.05, False, 0.0, 0.47)
    head_on = DynamicObstacleTube(
        pos_xy=np.array([0.62, 0.0]),
        vel_xy=np.array([-0.30, 0.0]),
        radius=0.16,
        sigma_v=0.06,
        t0=0.0,
        height=0.80,
        obs_id=5,
    )
    planner.set_obstacles([head_on])
    ref = np.column_stack(
        [np.linspace(0.0, 2.2, 12), np.zeros(12), np.ones(12), np.zeros(12), np.zeros(12)]
    ).astype(np.float32)
    planner._guard(frame, swing, [step, step.copy()], 0.0, locked=False, ref=ref, t_now=0.0)
    assert planner._evade_side == {}
    # Pure head-on threat along -X pushes backward via gradient push instead of lateral evasion
    assert float(step.pos[0] - base_pos[0]) < -0.02


def test_p1_1_near_field_truncation_no_stat_fp_and_blind_cone_vacated_guard() -> None:
    """P1-1: near-field FOV clipping of a static low pillar never false-promotes; blind-cone vacated cells stay intact."""
    # (1) Near-field truncation of a static low pillar (d ~ 0.35-0.45 m): near-side cells disappear so
    #     centroid shifts +0.10 m while remaining inside the original footprint.
    gb = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))
    # Dense disk of low obstacle points centered at (0.45, 0.00), radius 0.18 m, height 0.16 m
    gx, gy = np.meshgrid(np.linspace(0.28, 0.62, 6), np.linspace(-0.18, 0.18, 6), indexing="ij")
    disk_mask = (gx - 0.45) ** 2 + gy ** 2 <= 0.18 ** 2
    disk_xy = np.column_stack((gx[disk_mask], gy[disk_mask])).astype(np.float32)
    disk_pts = np.column_stack((disk_xy, np.full(disk_xy.shape[0], 0.16, dtype=np.float32)))

    # Add forward-downward D435i ground rays around (0.35..2.0, -0.6..0.6) so FOV/origin are realistic.
    gnd_x, gnd_y = np.meshgrid(np.linspace(0.45, 1.80, 12), np.linspace(-0.70, 0.70, 12), indexing="ij")
    gnd_pts = np.column_stack((gnd_x.ravel(), gnd_y.ravel(), np.zeros(gnd_x.size))).astype(np.float32)
    d435_orig = np.array([0.05, 0.0, 1.22], dtype=np.float32)

    # First 3 ticks: observe full static pillar (stationary)
    for k in range(3):
        pts = np.concatenate((gnd_pts, disk_pts), axis=0)
        gb.integrate_scan(d435_orig, pts, np.ones(pts.shape[0], dtype=bool), sensor="d435", dt=0.10 if k > 0 else 0.0)
        assert gb.extract_dynamic_obstacle_tubes(t_now=0.10 * k) == []

    # Roll across a small footstep switch to verify ref_pts_xy & sensor origins warp cleanly.
    gb.roll_on_stance_switch((0.08, 0.0), 0.0)
    d435_orig_w = d435_orig - np.array([0.08, 0.0, 0.0], dtype=np.float32)
    disk_pts_w = disk_pts.copy()
    disk_pts_w[:, 0] -= 0.08
    gnd_pts_w = gnd_pts.copy()
    gnd_pts_w[:, 0] -= 0.08

    # Next 4 ticks: progressively clip near edge (x_cut increases from 0.24 -> 0.41 -> 0.45) so centroid drifts +9 cm
    for step_i, x_cut in enumerate((0.30, 0.36, 0.41, 0.45), start=3):
        sub = disk_pts_w[disk_pts_w[:, 0] >= x_cut]
        pts = np.concatenate((gnd_pts_w, sub), axis=0)
        gb.integrate_scan(d435_orig_w, pts, np.ones(pts.shape[0], dtype=bool), sensor="d435", dt=0.10)
        tubes = gb.extract_dynamic_obstacle_tubes(t_now=0.10 * step_i)
        assert tubes == [], f"Near-field truncated static low pillar falsely promoted at step {step_i}: {tubes}"

    # Verify the static pillar remained occupied (esdf < 0) in static dual ESDF!
    esdf_low_s, _ = gb.get_static_dual_esdf_m()
    ix_c, iy_c = gb.xy_to_indices(np.array([0.45 - 0.08]), np.array([0.0]))
    assert float(esdf_low_s[int(ix_c[0]), int(iy_c[0])]) < 0.0

    # (2) Blind-cone vacated protection vs open-view vacated trail clearing:
    #     Build realistic inverted Mid-360 rays (-52..+7 deg, 12 rings x 90 az = 1080 rays) from oz=1.20 m.
    gb2 = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))
    mid_orig = np.array([0.0, 0.0, 1.20], dtype=np.float32)
    els = np.radians(np.linspace(-52.0, 7.0, 12, dtype=np.float64))
    azs = np.linspace(-math.pi, math.pi, 90, endpoint=False, dtype=np.float64)
    ee, aa = np.meshgrid(els, azs, indexing="ij")
    mid_dirs = np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], axis=-1).reshape(-1, 3)

    def _cast_mid360_low(cyl_xy: tuple[float, float] | None, rad: float = 0.16, h: float = 0.16) -> tuple[np.ndarray, np.ndarray]:
        n = mid_dirs.shape[0]
        best_t = np.full(n, 4.0, dtype=np.float64)
        hits = np.zeros(n, dtype=bool)
        down = mid_dirs[:, 2] < -1e-6
        t_g = np.where(down, -1.20 / np.where(down, mid_dirs[:, 2], -1.0), 5.0)
        g_hit = down & (t_g > 0.15) & (t_g < best_t)
        best_t = np.where(g_hit, t_g, best_t)
        hits |= g_hit
        if cyl_xy is not None:
            cx_c, cy_c = cyl_xy
            a = mid_dirs[:, 0] ** 2 + mid_dirs[:, 1] ** 2
            b = 2.0 * (-cx_c * mid_dirs[:, 0] - cy_c * mid_dirs[:, 1])
            c = cx_c * cx_c + cy_c * cy_c - rad * rad
            disc = b * b - 4.0 * a * c
            ok = (a > 1e-10) & (disc >= 0.0)
            t_c = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0.0))) / np.where(ok, 2.0 * a, 1.0), 5.0)
            z_c = 1.20 + t_c * mid_dirs[:, 2]
            c_hit = ok & (t_c > 0.15) & (t_c < best_t) & (z_c >= 0.0) & (z_c <= h)
            best_t = np.where(c_hit, t_c, best_t)
            hits |= c_hit
            # Top cap z = h of the low cylinder (matches MuJoCo mj_multiRay solid cylinder intersection)
            t_top = np.where(down, (h - 1.20) / np.where(down, mid_dirs[:, 2], -1.0), 5.0)
            tx_c = t_top * mid_dirs[:, 0] - cx_c
            ty_c = t_top * mid_dirs[:, 1] - cy_c
            top_hit = down & (t_top > 0.15) & (t_top < best_t) & ((tx_c * tx_c + ty_c * ty_c) <= rad * rad)
            best_t = np.where(top_hit, t_top, best_t)
            hits |= top_hit
        ep = (mid_orig[None, :].astype(np.float64) + best_t[:, None] * mid_dirs).astype(np.float32)
        return ep, hits

    # Track moving low pillar in open view tangentially along X (x = -0.25 -> +0.20 at y = 1.35, r > 1.3 m > r_blind)
    for k in range(6):
        cx_k = -0.25 + 0.09 * k
        ep, ht = _cast_mid360_low((cx_k, 1.35), rad=0.20, h=0.18)
        gb2.integrate_scan(mid_orig, ep, ht, sensor="mid360", dt=0.10 if k > 0 else 0.0)
        tubes_k = gb2.extract_dynamic_obstacle_tubes(t_now=0.10 * k)
    assert len(tubes_k) == 1, f"Expected moving low pillar tracked in open view, got {tubes_k}"
    # Open-view vacated trail behind (x = -0.25, y = 1.15..1.45) MUST be cleared cleanly!
    ix_tr, iy_tr = gb2.xy_to_indices(np.array([-0.25]), np.array([1.25]))
    assert float(gb2.l_low[int(ix_tr[0]), int(iy_tr[0])]) == 0.0

    # Now manually place confirmed moving low cells inside rear blind cone (-0.50, 0.0) (r = 0.50 < r_blind ~ 0.87)
    # and run a Mid-360 scan that sees nothing there (pillar is below -52 deg cone).
    # Vanished track (tid=999 not in active dyn_tubes): vacated MUST NOT wipe its blind-cone low cells!
    ix_bl, iy_bl = gb2.xy_to_indices(np.array([-0.50]), np.array([0.0]))
    ib, jb = int(ix_bl[0]), int(iy_bl[0])
    gb2._l_low[ib, jb] = np.float32(3.0)
    gb2._vis_conf[ib, jb] = np.float32(1.0)
    gb2._moving_cells[ib, jb] = True
    gb2._moving_tid[ib, jb] = 999
    gb2._occ_dirty = True
    ep_empty, ht_empty = _cast_mid360_low(None)
    gb2.integrate_scan(mid_orig, ep_empty, ht_empty, sensor="mid360", dt=0.10)
    gb2.extract_dynamic_obstacle_tubes(t_now=0.60)
    assert float(gb2.l_low[ib, jb]) > 1.5, f"Blind-cone vanished low cell was wiped: {gb2.l_low[ib, jb]}"

    # Conversely, if a moving track IS STILL ACTIVE (e.g., tall obstacle tracked by body band while passing at r < r_blind),
    # its vacated _l_low trail cells owned by that active track MUST be cleared (no static low ghost wall!).
    gb3 = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))
    for k in range(5):
        ep_t, ht_t = _cast_mid360_low((-0.25 + 0.09 * k, 1.35), rad=0.20, h=0.18)
        gb3.integrate_scan(mid_orig, ep_t, ht_t, sensor="mid360", dt=0.10 if k > 0 else 0.0)
        tb_act = gb3.extract_dynamic_obstacle_tubes(t_now=0.10 * k)
    assert len(tb_act) == 1
    act_tid = int(tb_act[0].obs_id)
    ix_g, iy_g = gb3.xy_to_indices(np.array([-0.50]), np.array([0.0]))
    ig, jg = int(ix_g[0]), int(iy_g[0])
    gb3._l_low[ig, jg] = np.float32(3.0)
    gb3._vis_conf[ig, jg] = np.float32(1.0)
    gb3._moving_cells[ig, jg] = True
    gb3._moving_tid[ig, jg] = act_tid
    gb3._occ_dirty = True
    ep_t5, ht_t5 = _cast_mid360_low((-0.25 + 0.09 * 5, 1.35), rad=0.20, h=0.18)
    gb3.integrate_scan(mid_orig, ep_t5, ht_t5, sensor="mid360", dt=0.10)
    gb3.extract_dynamic_obstacle_tubes(t_now=0.50)
    assert float(gb3.l_low[ig, jg]) == 0.0, f"Active-track low trail cell stuck as ghost: {gb3.l_low[ig, jg]}"


def test_p1_3_evade_gap_dyn_floor_and_head_on_no_forward_rush() -> None:
    """P1-3: _evade_dynamic enforces gap_dyn >= gap_dyn_base - 0.01 and forbids forward rush on head-on threats."""
    planner = EgoPathFootstepPlanner(
        teacher=_DeterministicMockTeacher(dx=0.24, dy_mag=0.24, step_t=0.42),
        enable_dynamic_evade=True,
    )
    frame = FootstepTarget(FOOT_RIGHT, np.array([0.0, -0.12, 0.0]), 0.0, 0.0, 0.05)
    swing = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    ref = np.column_stack([np.linspace(0.0, 2.2, 12), np.zeros(12), np.ones(12), np.zeros(12), np.zeros(12)]).astype(np.float32)

    # (1) Pinch between two dynamic threats on both lateral sides (+Y and -Y) plus main threat ahead:
    #     Moving laterally would increase d_perp vs obs_main but slam into obs_left / obs_right (lowering gap_dyn).
    obs_main = DynamicObstacleTube(np.array([0.65, 0.02]), np.array([-0.30, 0.0]), 0.16, 0.06, 0.0, 0.80, obs_id=11)
    obs_left = DynamicObstacleTube(np.array([0.36, 0.56]), np.array([-0.15, 0.0]), 0.18, 0.06, 0.0, 0.80, obs_id=12)
    obs_right = DynamicObstacleTube(np.array([0.36, -0.52]), np.array([-0.15, 0.0]), 0.18, 0.06, 0.0, 0.80, obs_id=13)
    planner.set_obstacles([obs_main, obs_left, obs_right])

    step = FootstepTarget(FOOT_LEFT, np.array([0.24, 0.12, 0.0]), 0.0, 0.42, 0.05, False, 0.0, 0.47)
    base_pos = step.pos.copy()
    gap_dyn_before = planner._envelope_detail(frame.pos, swing, step, frame, 0, 0.0, 0.42, dynamic_only=True)[0]
    planner._guard(frame, swing, [step, step.copy()], 0.0, locked=False, ref=ref, t_now=0.0)
    gap_dyn_after = planner._envelope_detail(frame.pos, swing, step, frame, 0, 0.0, 0.42, dynamic_only=True)[0]

    assert gap_dyn_after >= gap_dyn_before - planner.cfg.evade_gap_dyn_drop_tol_m - 1e-6, (
        f"_evade_dynamic degraded gap_dyn beyond 1 cm floor: {gap_dyn_before:.4f} -> {gap_dyn_after:.4f}"
    )
    assert float(step.pos[0] - base_pos[0]) <= 1e-6, f"Head-on threat rushed forward: {base_pos} -> {step.pos}"


def test_p2_a_low_dynamic_blind_cone_coasting_and_observable_kill() -> None:
    """P2-A: opt-in blind-cone coasting tracks low movers into -52 deg cone, warps on stance switch, and kills in open space."""
    # Default keeps blind_coast_enable=False to preserve locked Gate-1 P1-Opt1 baseline.
    assert LocalEgoGridCfg().blind_coast_enable is False

    mid_orig = np.array([0.0, 0.0, 1.20], dtype=np.float32)
    els = np.radians(np.linspace(-52.0, 7.0, 12, dtype=np.float64))
    azs = np.linspace(-math.pi, math.pi, 90, endpoint=False, dtype=np.float64)
    ee, aa = np.meshgrid(els, azs, indexing="ij")
    mid_dirs = np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], axis=-1).reshape(-1, 3)

    def _cast(cyls: list[tuple[float, float, float, float]]) -> tuple[np.ndarray, np.ndarray]:
        n = mid_dirs.shape[0]
        best_t = np.full(n, 4.0, dtype=np.float64)
        hits = np.zeros(n, dtype=bool)
        down = mid_dirs[:, 2] < -1e-6
        t_g = np.where(down, -1.20 / np.where(down, mid_dirs[:, 2], -1.0), 5.0)
        g_hit = down & (t_g > 0.15) & (t_g < best_t)
        best_t = np.where(g_hit, t_g, best_t)
        hits |= g_hit
        for cx_c, cy_c, rad, h in cyls:
            a = mid_dirs[:, 0] ** 2 + mid_dirs[:, 1] ** 2
            b = 2.0 * (-cx_c * mid_dirs[:, 0] - cy_c * mid_dirs[:, 1])
            c = cx_c * cx_c + cy_c * cy_c - rad * rad
            disc = b * b - 4.0 * a * c
            ok = (a > 1e-10) & (disc >= 0.0)
            t_c = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0.0))) / np.where(ok, 2.0 * a, 1.0), 5.0)
            z_c = 1.20 + t_c * mid_dirs[:, 2]
            c_hit = ok & (t_c > 0.15) & (t_c < best_t) & (z_c >= 0.0) & (z_c <= h)
            best_t = np.where(c_hit, t_c, best_t)
            hits |= c_hit
            t_top = np.where(down, (h - 1.20) / np.where(down, mid_dirs[:, 2], -1.0), 5.0)
            tx_c = t_top * mid_dirs[:, 0] - cx_c
            ty_c = t_top * mid_dirs[:, 1] - cy_c
            top_hit = down & (t_top > 0.15) & (t_top < best_t) & ((tx_c * tx_c + ty_c * ty_c) <= rad * rad)
            best_t = np.where(top_hit, t_top, best_t)
            hits |= top_hit
        ep = (mid_orig[None, :].astype(np.float64) + best_t[:, None] * mid_dirs).astype(np.float32)
        return ep, hits

    gb = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True, blind_coast_enable=True, blind_coast_max_s=0.75))

    # 1. Track a low cylinder moving radially inward from y=+1.45 -> +0.43 at vy=-0.60 m/s
    #    (plus a static low pillar at x=+1.5, y=-0.8). Real -52 deg Mid-360 raycasting naturally
    #    loses all hits once the cylinder crosses inside the blind cone (r < ~0.87 m).
    vy_true = -0.60
    tubes: list[DynamicObstacleTube] = []
    coasted_ks: list[int] = []
    for k in range(18):
        t_k = 0.10 * k
        cy_k = 1.45 + vy_true * t_k
        ep, ht = _cast([(0.10, cy_k, 0.18, 0.16), (1.50, -0.80, 0.16, 0.16)])
        gb.integrate_scan(mid_orig, ep, ht, sensor="mid360", dt=0.10 if k > 0 else 0.0)
        tubes = gb.extract_dynamic_obstacle_tubes(t_now=t_k)
        if k >= 6:
            assert len(tubes) == 1, f"Expected tracked/coasted low tube at k={k} (y={cy_k:.2f}), got {tubes}"
            assert tubes[0].height < 0.20
            if any(tr.coast_active for tr in gb._tracks):
                coasted_ks.append(k)
                err = math.hypot(float(tubes[0].pos_xy[0]) - 0.10, float(tubes[0].pos_xy[1]) - cy_k)
                assert err < 0.22, f"Blind-cone coasting error too large at k={k}: {err:.3f} m"
                assert float(tubes[0].vel_xy[1]) < -0.30, f"Expected preserved clean vy < -0.30, got {tubes[0].vel_xy}"
    assert len(coasted_ks) >= 3, f"Expected >= 3 blind-cone coasting ticks, got {coasted_ks}"

    # 2. Rigid stance switch while coasting transforms coast_pos_xy & vel_clean_xy accurately.
    prev_pos = tubes[0].pos_xy.copy()
    prev_vel = tubes[0].vel_xy.copy()
    dx_s, dy_s, dpsi_s = 0.12, -0.10, 0.15
    c_s, s_s = math.cos(dpsi_s), math.sin(dpsi_s)
    gb.roll_on_stance_switch((dx_s, dy_s), dpsi_s)
    tr_c = next(tr for tr in gb._tracks if tr.coast_active)
    exp_p = np.array([c_s * (prev_pos[0] - dx_s) + s_s * (prev_pos[1] - dy_s), -s_s * (prev_pos[0] - dx_s) + c_s * (prev_pos[1] - dy_s)])
    exp_v = np.array([c_s * prev_vel[0] + s_s * prev_vel[1], -s_s * prev_vel[0] + c_s * prev_vel[1]])
    np.testing.assert_allclose(tr_c.coast_pos_xy, exp_p, atol=1e-6)
    np.testing.assert_allclose(tr_c.vel_clean_xy, exp_v, atol=1e-6)

    # 3. Open-view single-frame drop NEVER demotes confirmed_moving & emits 0 phantom open-view tubes.
    gb_open = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True, blind_coast_enable=True, blind_coast_max_s=0.75))
    for k in range(6):
        ep_o, ht_o = _cast([(-0.20 + 0.08 * k, 1.40, 0.18, 0.16)])
        gb_open.integrate_scan(mid_orig, ep_o, ht_o, sensor="mid360", dt=0.10 if k > 0 else 0.0)
        tb_o = gb_open.extract_dynamic_obstacle_tubes(t_now=0.10 * k)
    assert len(tb_o) >= 1
    # 1-frame open-view drop: must emit 0 tubes (no phantom open-view coast!) AND keep tr.confirmed_moving=True!
    ep_e, ht_e = _cast([])
    gb_open.integrate_scan(mid_orig, ep_e, ht_e, sensor="mid360", dt=0.10)
    assert gb_open.extract_dynamic_obstacle_tubes(t_now=0.60) == []
    assert any(tr.confirmed_moving and not tr.coast_active for tr in gb_open._tracks)
    assert all(not tr.coast_active for tr in gb_open._tracks)


