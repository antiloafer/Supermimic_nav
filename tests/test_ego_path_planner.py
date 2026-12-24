"""Comprehensive verification tests for the Ego-Path Thin Planner (v6 Pure-Physics BEV).

Covers:
  1. Strict AST & subprocess zero-heavy-dependency isolation (``ego_path_planner.py``,
     ``ego_grid.py``, ``ego_sampler_np.py``, ``ego_esdf.py``, ``path_utils.py``, ``core.py``,
     ``sim_sensors.py``, ``sim2sim.py``).
  2. True O(1) ``HOLD_STEP`` fast-path: 0.0% mid-step u1 jitter, bounded periodic check
     only in ``0 < phi <= 0.60``, single-core wall time < 0.05 ms (median/P95), immunity to DCM
     perturbations, and ``occ_intrusion`` replanning.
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
  6. Phase R1 & v6 ``ego_grid``: azimuth-folded 2.5D ray clearing (D435i 48x36 low/body
     height-band gating, no clearing behind hits, moving obstacle wake clearing), full union
     DualESDF without dynamic carving, 3-window 0.25 s scan bins, and 9-layer SE(2) warp.
  7. Phase R1 ``ego_sampler_np``: numerical equivalence of optimized ``splat_ref_path_heatmap_np``
     (``max_abs_err < 1e-5`` vs brute-force reference) and ``NumpyEgoFootstepSampler.forward_raw``
     (``max_abs_err < 1e-6`` vs reference & PyTorch).
  8. Dual-mode ``thin`` vs ``legacy`` smoke tests via ``FootstepGoalSource`` and ``sim2sim.py``.
  9. Pure-physics blind-cone retention, near-field FOV truncation immunity, 3-bin motion cues,
     and pure-occupancy mid-step replan hysteresis + slim-file bounds.
"""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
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
    EGO_WEIGHT_SCHEMA,
    HYBRID_TIER_HOLD_STEP,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    DualESDF,
    EgoPathFootstepPlanner,
    EgoPathPlannerCfg,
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

TEACHER_BEST_NPZ = REPO_ROOT / "logs" / "ego_teacher_v6_multiframe" / "teacher_best.npz"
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
assert not hasattr(epp.EgoPathFootstepPlanner, "_evade_dynamic")
gb = eg.LocalEgoGridBuilder(eg.LocalEgoGridCfg(azimuth_fold_clearing=True))
assert gb.get_local_grid().shape == (12, 64, 64)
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
    """Verify O(1) HOLD_STEP invariants: 0% jitter, bounded periodic check, DCM immunity, <0.05 ms."""
    teacher = _DeterministicMockTeacher(
        mode_steps=[
            (0.24, 0.24, 0.0, 0.42),
            (0.06, 0.36, 0.0, 0.42),
            (-0.10, 0.24, 0.0, 0.42),
        ],
    )
    planner = EgoPathFootstepPlanner(teacher=teacher, cfg=EgoPathPlannerCfg())
    planner.set_path(_make_straight_path(length_m=6.0))

    perc_calls = 0
    perc_state = {"intrude_xy": None}

    def _counting_provider() -> tuple[np.ndarray, DualESDF]:
        nonlocal perc_calls
        perc_calls += 1
        g = np.zeros((12, 64, 64), dtype=np.float32)
        g[2] = 1.0
        foot_m = np.ones((64, 64), dtype=np.float32)
        body_m = np.ones((64, 64), dtype=np.float32)
        if perc_state["intrude_xy"] is not None:
            ix, iy = perc_state["intrude_xy"]
            c = grid_cell_centers().reshape(64, 64, 2)
            foot_m = (np.hypot(c[..., 0] - ix, c[..., 1] - iy) - 0.03).astype(np.float32)
            ci = max(0, min(63, math.floor((ix - (-1.00)) / 0.07)))
            cj = max(0, min(63, math.floor((iy - (-2.24)) / 0.07)))
            g[4, ci, cj] = 1.0
        return g, DualESDF(foot_m, body_m, margin=planner.cfg.obs_safety_margin_m)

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

    # 20 mid-step ticks with HUGE DCM perturbations and lagging p_swing_est:
    # MUST all hit HOLD_STEP with 0.0% jitter and at most 0.10 s periodic pulls in phi <= 0.60!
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
        np.testing.assert_allclose(pk.steps[0].pos, u1_ref, atol=0.0)
        np.testing.assert_allclose(pk.g_step[3:8], g_u1_ref, atol=0.0)
        np.testing.assert_allclose(pk.g_step[11:17], g_u2_ref, atol=0.0)
        np.testing.assert_allclose(pk.g_step[8], math.sin(math.pi * phi_k), atol=1e-12)
        np.testing.assert_allclose(pk.g_step[9], math.cos(math.pi * phi_k), atol=1e-12)

    assert perc_calls == 3, f"Expected 1 TD + 2 periodic (t=0.10, 0.20) pulls, got {perc_calls}"
    assert teacher.call_count == 1
    assert planner.get_diagnostics()["tier_counts"][HYBRID_TIER_HOLD_STEP] == 20

    # Late phi (> 0.60) MUST stay in HOLD_STEP with ZERO perception pulls even when intruder appears!
    perc_state["intrude_xy"] = (float(u1_ref[0]), float(u1_ref[1] - p_R[1]))
    p_late = planner.plan_step(
        MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.72, xi_dcm=xi_0, t_now=0.45, step_id=1
    )
    assert p_late.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP
    assert perc_calls == 3

    # Fresh clear step at phi=0.0 -> then new intruder at phi=0.35 (<= 0.60) DOES trigger occ_intrusion!
    perc_state["intrude_xy"] = None
    p1 = planner.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_0, t_now=0.50, step_id=2)
    assert perc_calls == 4
    perc_state["intrude_xy"] = (float(p1.steps[0].pos[0]), float(p1.steps[0].pos[1] - p_R[1]))
    p_dyn_early = planner.plan_step(
        MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.35, xi_dcm=xi_0, t_now=0.60, step_id=2
    )
    assert p_dyn_early.diagnostics.replanned is True
    assert p_dyn_early.diagnostics.fallback_tier != HYBRID_TIER_HOLD_STEP
    assert p_dyn_early.diagnostics.selected_mode in (1, 2)
    assert p_dyn_early.diagnostics.selected_mode != 0
    assert perc_calls == 5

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
        def get_dual_esdf_m(self):
            return field, body

        def get_local_grid(self):
            return np.zeros((12, 64, 64), np.float32)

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
    # (even if new obstacles or path dirty flags occur!)
    g_blk = np.zeros((12, 64, 64), dtype=np.float32)
    g_blk[2], g_blk[5] = -0.2, 1.0
    planner.set_teacher_perception(g_blk, DualESDF(np.full((64, 64), -0.2, np.float32), np.full((64, 64), -0.2, np.float32)))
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
    planner._manual = False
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
    esdf = DualESDF(*gb.get_dual_esdf_m(), margin=planner.cfg.obs_safety_margin_m)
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
    esdf2 = DualESDF(*gb.get_dual_esdf_m(), margin=planner.cfg.obs_safety_margin_m)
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

    # Also verify with real schema=5 teacher weights if available (or warmstarted from legacy v4)
    if TEACHER_BEST_NPZ.exists():
        land_arg = LANDABILITY_GEN2_NPZ if LANDABILITY_GEN2_NPZ.exists() else None
        with np.load(TEACHER_BEST_NPZ, allow_pickle=False) as _d:
            _ver = int(_d["version"]) if "version" in _d else None
        if _ver == EGO_WEIGHT_SCHEMA:
            pl_real = EgoPathFootstepPlanner.from_npz(TEACHER_BEST_NPZ, landability_npz=land_arg)
        else:
            try:
                from supermimic.policy.ego_footstep_net import warmstart_ego_teacher_from_npz
            except ImportError:
                pl_real = None
            else:
                from supermimic.planner.landability_np import NumpyLandabilityHead

                _head = NumpyLandabilityHead.load_npz(land_arg) if land_arg is not None else None
                pl_real = EgoPathFootstepPlanner(
                    warmstart_ego_teacher_from_npz(TEACHER_BEST_NPZ).to_numpy(),
                    landability=_head,
                )
        if pl_real is not None:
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


def test_ego_grid_10ch_union_esdf_bins_and_stance_warp() -> None:
    """Verify 10-ch pure-physics BEV: no dynamic carving, 0.25 s 3-bin motion, and 9-layer SE(2) warp."""
    gb = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))
    origin = np.array([0.0, 0.0, 1.20], dtype=np.float32)

    wall_xs = np.arange(0.60, 2.61, 0.035, dtype=np.float32)
    static_wall = np.stack([wall_xs, np.full_like(wall_xs, 0.95), np.full_like(wall_xs, 0.90)], axis=1)
    angs = np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False, dtype=np.float32)
    static_pillar = np.stack(
        [1.10 + 0.14 * np.cos(angs), -0.80 + 0.14 * np.sin(angs), np.full_like(angs, 0.90)],
        axis=1,
    )

    for k, dt_step in enumerate((0.0, 0.25, 0.25)):
        cy = -0.45 + 0.45 * (0.25 * k)
        dyn_pillar = np.stack(
            [1.60 + 0.14 * np.cos(angs), cy + 0.14 * np.sin(angs), np.full_like(angs, 0.90)],
            axis=1,
        )
        pts = np.concatenate([static_wall, static_pillar, dyn_pillar], axis=0)
        gb.integrate_scan(origin, pts, np.ones(pts.shape[0], dtype=bool), sensor="mid360", dt=dt_step)
        if k == 0:
            gb.integrate_scan(origin, pts, np.ones(pts.shape[0], dtype=bool), sensor="mid360", dt=0.0)

    grid = gb.get_local_grid()
    assert grid.shape == (12, 64, 64)
    assert gb.extract_dynamic_obstacle_tubes(t_now=0.50) == []

    # DualESDF reflects ALL occupied cells (no fragile dynamic carving).
    _union_foot, union_body = gb.get_dual_esdf_m()
    np.testing.assert_allclose(gb.get_static_dual_esdf_m()[1], union_body, atol=0.0)
    ix_dyn, iy_dyn = gb.xy_to_indices(np.array([1.60 - 0.14]), np.array([-0.45 + 0.45 * 0.50]))
    ix_sp, iy_sp = gb.xy_to_indices(np.array([1.10 + 0.14]), np.array([-0.80]))
    ix_wall, iy_wall = gb.xy_to_indices(np.array([1.60]), np.array([0.95]))
    assert union_body[int(ix_dyn[0]), int(iy_dyn[0])] < 0.0
    assert union_body[int(ix_sp[0]), int(iy_sp[0])] < 0.0
    assert union_body[int(ix_wall[0]), int(iy_wall[0])] < 0.0

    # Temporal bins reflect disjoint moving pillar positions: ch 5 (t0), ch 7 (t1), ch 9 (t2).
    ix_t0, iy_t0 = gb.xy_to_indices(
        np.array([1.60 - 0.14] * 3),
        np.array([-0.45 + 0.45 * 0.50, -0.45 + 0.45 * 0.25, -0.45]),
    )
    assert float(grid[5, int(ix_t0[0]), int(iy_t0[0])]) == 1.0
    assert float(grid[7, int(ix_t0[1]), int(iy_t0[1])]) == 1.0
    assert float(grid[9, int(ix_t0[2]), int(iy_t0[2])]) == 1.0

    # roll_on_stance_switch transforms all 3 temporal bins rigidly into new F_stance_td.
    dx_sw, dy_sw, dyaw_sw = 0.25, -0.24, 0.18
    c_r, s_r = math.cos(dyaw_sw), math.sin(dyaw_sw)
    px_r, py_r = (1.60 - 0.14) - dx_sw, (-0.45 + 0.45 * 0.50) - dy_sw
    exp_x, exp_y = c_r * px_r + s_r * py_r, -s_r * px_r + c_r * py_r
    gb.roll_on_stance_switch((dx_sw, dy_sw), dyaw_sw)
    grid_w = gb.get_local_grid()
    ix_w, iy_w = gb.xy_to_indices(np.array([exp_x]), np.array([exp_y]))
    assert float(grid_w[5, int(ix_w[0]), int(iy_w[0])]) == 1.0
    assert float(grid_w[7].max()) == 1.0 and float(grid_w[9].max()) == 1.0

    gb.reset()
    g_rst = gb.get_local_grid()
    np.testing.assert_array_equal(g_rst[4:10], 0.0)
    np.testing.assert_array_equal(g_rst[2], 1.0)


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
        with np.load(TEACHER_BEST_NPZ, allow_pickle=False) as _d:
            _ver = int(_d["version"]) if "version" in _d else None
        if _ver == EGO_WEIGHT_SCHEMA:
            samplers_to_check.append(("teacher_best", NumpyEgoFootstepSampler.load_npz(TEACHER_BEST_NPZ)))
        else:
            try:
                from supermimic.policy.ego_footstep_net import warmstart_ego_teacher_from_npz
            except ImportError:
                pass
            else:
                samplers_to_check.append(
                    ("teacher_best_warm", warmstart_ego_teacher_from_npz(TEACHER_BEST_NPZ).to_numpy())
                )
    if not samplers_to_check:
        # Fallback synthetic schema=5 weights
        for obs_dim in (34, 40):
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
            # Float32 GEMM accumulation order differs by up to ~2e-6 (1 ULP/layer) vs naive brute-force
            np.testing.assert_allclose(raw_opt, raw_ref, atol=2e-6, rtol=1e-6)
            assert err_h < 2e-6, f"{label} batch={batch} h_next err={err_h:.3e} >= 2e-6"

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
    _needs_warm = not teacher_npz.exists()
    if not _needs_warm:
        with np.load(teacher_npz, allow_pickle=False) as _d:
            _needs_warm = ("version" not in _d) or (int(_d["version"]) != EGO_WEIGHT_SCHEMA)
    if _needs_warm:
        warm_src = next(
            (
                p
                for p in (
                    TEACHER_BEST_NPZ,
                    REPO_ROOT / "logs" / "ego_teacher_v5_p2b_r2" / "teacher_best.npz",
                    REPO_ROOT / "logs" / "ego_teacher_v5_p2b" / "teacher_best.npz",
                    REPO_ROOT / "logs" / "ego_teacher_v4_vel6ch" / "teacher_best.npz",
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
            pytest.skip(f"Missing schema={EGO_WEIGHT_SCHEMA} {TEACHER_BEST_NPZ} and torch unavailable")
        teacher_npz = warmstart_ego_teacher_from_npz(warm_src).to_numpy().save_npz(
            tmp_path / "teacher_warm_v5.npz"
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


def test_multistep_swing_recurrence_enforces_5cm_esdf_margin() -> None:
    """Verify step-1 swing starts from stance (frame.pos) and guardrail enforces 5 cm margin."""
    teacher = _DeterministicMockTeacher(dx=0.24, dy_mag=0.24, step_t=0.40)
    planner = EgoPathFootstepPlanner(teacher=teacher, cfg=EgoPathPlannerCfg())
    planner.set_path(_make_straight_path(length_m=4.0))

    centers = grid_cell_centers().reshape(64, 64, 2)
    cx, cy = centers[..., 0], centers[..., 1]
    foot_m = (np.hypot(cx - 0.24, cy + 0.02) - 0.02).astype(np.float32)
    body_m = np.ones_like(foot_m)
    esdf = DualESDF(foot_m, body_m, margin=planner.cfg.obs_safety_margin_m)
    grid = np.zeros((12, 64, 64), dtype=np.float32)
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


def test_ego_grid_pure_ray_clearing_blind_cone_retention_and_fov_truncation() -> None:
    """Verify v6 pure-physics Bayesian grid: free-ray clearing, blind-cone non-erasure, FOV truncation."""
    gb = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))
    gx, gy = np.meshgrid(np.linspace(0.28, 0.62, 6), np.linspace(-0.18, 0.18, 6), indexing="ij")
    disk_mask = (gx - 0.45) ** 2 + gy ** 2 <= 0.18 ** 2
    disk_xy = np.column_stack((gx[disk_mask], gy[disk_mask])).astype(np.float32)
    disk_pts = np.column_stack((disk_xy, np.full(disk_xy.shape[0], 0.16, dtype=np.float32)))
    gnd_x, gnd_y = np.meshgrid(np.linspace(0.45, 1.80, 12), np.linspace(-0.70, 0.70, 12), indexing="ij")
    gnd_pts = np.column_stack((gnd_x.ravel(), gnd_y.ravel(), np.zeros(gnd_x.size))).astype(np.float32)
    d435_orig = np.array([0.05, 0.0, 1.22], dtype=np.float32)

    for k in range(3):
        pts = np.concatenate((gnd_pts, disk_pts), axis=0)
        gb.integrate_scan(d435_orig, pts, np.ones(pts.shape[0], dtype=bool), sensor="d435", dt=0.10 if k > 0 else 0.0)
        assert gb.extract_dynamic_obstacle_tubes(t_now=0.10 * k) == []

    # Roll on small stance switch then progressively clip near edge under D435i FOV truncation
    gb.roll_on_stance_switch((0.08, 0.0), 0.0)
    d435_orig_w = d435_orig - np.array([0.08, 0.0, 0.0], dtype=np.float32)
    disk_pts_w = disk_pts.copy()
    disk_pts_w[:, 0] -= 0.08
    gnd_pts_w = gnd_pts.copy()
    gnd_pts_w[:, 0] -= 0.08
    for x_cut in (0.30, 0.36, 0.41, 0.45):
        sub = disk_pts_w[disk_pts_w[:, 0] >= x_cut]
        pts = np.concatenate((gnd_pts_w, sub), axis=0)
        gb.integrate_scan(d435_orig_w, pts, np.ones(pts.shape[0], dtype=bool), sensor="d435", dt=0.10)

    esdf_low_s, _ = gb.get_dual_esdf_m()
    ix_c, iy_c = gb.xy_to_indices(np.array([0.45 - 0.08]), np.array([0.0]))
    assert float(esdf_low_s[int(ix_c[0]), int(iy_c[0])]) < 0.0
    assert gb.get_local_grid().shape == (12, 64, 64)

    # Inverted Mid-360 (-52..+7 deg) raycasting: open-view wakes clear cleanly, while blind-cone cells (-0.50, 0.0)
    # stay occupied without vacated erasure and decay strictly via tau_mem!
    gb2 = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))
    mid_orig = np.array([0.0, 0.0, 1.20], dtype=np.float32)
    els = np.radians(np.linspace(-52.0, 7.0, 12, dtype=np.float64))
    azs = np.linspace(-math.pi, math.pi, 90, endpoint=False, dtype=np.float64)
    ee, aa = np.meshgrid(els, azs, indexing="ij")
    mid_dirs = np.stack([np.cos(ee) * np.cos(aa), np.cos(ee) * np.sin(aa), np.sin(ee)], axis=-1).reshape(-1, 3)

    def _cast_mid360_low(cyl_xy: tuple[float, float] | None, rad: float = 0.20, h: float = 0.18) -> tuple[np.ndarray, np.ndarray]:
        n = mid_dirs.shape[0]
        best_t = np.full(n, 4.0, dtype=np.float64)
        hits = np.zeros(n, dtype=bool)
        down = mid_dirs[:, 2] < -1e-6
        t_g = np.where(down, -1.20 / np.where(down, mid_dirs[:, 2], -1.0), 5.0)
        g_hit = down & (t_g > 0.15) & (t_g < best_t)
        best_t, hits = np.where(g_hit, t_g, best_t), hits | g_hit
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
            best_t, hits = np.where(c_hit, t_c, best_t), hits | c_hit
            t_top = np.where(down, (h - 1.20) / np.where(down, mid_dirs[:, 2], -1.0), 5.0)
            tx_c, ty_c = t_top * mid_dirs[:, 0] - cx_c, t_top * mid_dirs[:, 1] - cy_c
            top_hit = down & (t_top > 0.15) & (t_top < best_t) & ((tx_c * tx_c + ty_c * ty_c) <= rad * rad)
            best_t, hits = np.where(top_hit, t_top, best_t), hits | top_hit
        return (mid_orig[None, :].astype(np.float64) + best_t[:, None] * mid_dirs).astype(np.float32), hits

    for k in range(6):
        ep, ht = _cast_mid360_low((-0.25 + 0.09 * k, 1.35))
        gb2.integrate_scan(mid_orig, ep, ht, sensor="mid360", dt=0.10 if k > 0 else 0.0)
    # After 7 empty Mid-360 scans in open view, open-view vacated trail clears by pure free-ray traversal!
    ep_empty, ht_empty = _cast_mid360_low(None)
    for _ in range(7):
        gb2.integrate_scan(mid_orig, ep_empty, ht_empty, sensor="mid360", dt=0.10)
    ix_tr, iy_tr = gb2.xy_to_indices(np.array([-0.25]), np.array([1.25]))
    assert float(gb2.l_low[int(ix_tr[0]), int(iy_tr[0])]) == 0.0

    # Inside -52 deg rear blind cone (-0.50, 0.0) (no rays pass through), occupancy is preserved across empty scans
    # and decays naturally when vis_conf falls below stale_vis_thresh under tau_mem!
    ix_bl, iy_bl = gb2.xy_to_indices(np.array([-0.50]), np.array([0.0]))
    ib, jb = int(ix_bl[0]), int(iy_bl[0])
    gb2._l_low[ib, jb] = np.float32(3.0)
    gb2._vis_conf[ib, jb] = np.float32(1.0)
    gb2._occ_dirty = True
    gb2.integrate_scan(mid_orig, ep_empty, ht_empty, sensor="mid360", dt=0.10)
    assert float(gb2.l_low[ib, jb]) == pytest.approx(3.0, abs=1e-5)
    assert float(gb2.get_local_grid()[0, ib, jb]) > 0.85
    # After > 3.0 s without observation (exp(-3.2 / 1.5) < stale_vis_thresh=0.15), blind-cone memory evicts cleanly
    for _ in range(16):
        gb2.decay(0.20)
    assert float(gb2.l_low[ib, jb]) == 0.0


def test_ego_grid_10ch_moving_pillar_3_bins_slow_and_medium_motion() -> None:
    """Verify ch 4..9 capture crisp 0.25 s displacement for slow (0.16 m/s) & medium (0.50 m/s) pillars."""
    origin = np.array([0.0, 0.0, 1.20], dtype=np.float32)
    angs = np.linspace(0.0, math.tau, 18, endpoint=False, dtype=np.float32)
    for vel_y, min_disp_cells in ((0.16, 1.0), (0.50, 3.0)):
        gb = LocalEgoGridBuilder(LocalEgoGridCfg(azimuth_fold_clearing=True))
        wall_xs = np.linspace(0.80, 2.20, 16, dtype=np.float32)
        static_wall = np.stack([wall_xs, np.full_like(wall_xs, 1.00), np.full_like(wall_xs, 0.90)], axis=1)
        # Step 8 frames at dt=0.10 s (t = 0.0..0.70 s): t2=[0.0,0.1,0.2], t1=[0.3,0.4], t0=[0.5,0.6,0.7] -> exact 0.50 s span
        for k in range(8):
            t_k = 0.10 * k
            cy = -0.35 + vel_y * t_k
            dyn = np.stack([1.55 + 0.10 * np.cos(angs), cy + 0.10 * np.sin(angs), np.full_like(angs, 0.90)], axis=1)
            pts = np.concatenate([static_wall, dyn], axis=0)
            gb.integrate_scan(origin, pts, np.ones(pts.shape[0], dtype=bool), sensor="mid360", dt=0.10 if k > 0 else 0.0)
        grid = gb.get_local_grid()
        assert grid.shape == (12, 64, 64)
        # Static wall overlaps identically in t0 (ch 5), t1 (ch 7), t2 (ch 9)
        ix_w, iy_w = gb.xy_to_indices(np.array([1.50]), np.array([1.00]))
        assert grid[5, int(ix_w[0]), int(iy_w[0])] == 1.0
        assert grid[7, int(ix_w[0]), int(iy_w[0])] == 1.0
        assert grid[9, int(ix_w[0]), int(iy_w[0])] == 1.0
        # Moving pillar y-centroid shifts cleanly from t2 (oldest, ch 9) -> t0 (newest, ch 5) in robot body region (y < 0.7)
        y_coords = gb._cell_y_1d[None, :]
        mask_dyn = np.abs(gb._cell_y_1d) < 0.65
        m_t2 = grid[9][:, mask_dyn] > 0.5
        m_t0 = grid[5][:, mask_dyn] > 0.5
        assert m_t2.any() and m_t0.any()
        cy_t2 = float(np.mean(np.broadcast_to(y_coords[:, mask_dyn], m_t2.shape)[m_t2]))
        cy_t0 = float(np.mean(np.broadcast_to(y_coords[:, mask_dyn], m_t0.shape)[m_t0]))
        assert (cy_t0 - cy_t2) / gb.cfg.resolution >= min_disp_cells, (
            f"v={vel_y}: expected >= {min_disp_cells} cell displacement across 0.50 s bins, got {(cy_t0 - cy_t2) / gb.cfg.resolution:.2f}"
        )


def test_planner_pure_occupancy_midstep_replan_hysteresis_and_slim_bounds() -> None:
    """Verify slim <=780-line planner, removed _evade_dynamic, periodic max-2 trigger, new-hit mask, and hysteresis."""
    planner_src = REPO_ROOT / "src" / "supermimic" / "planner" / "ego_path_planner.py"
    assert len(planner_src.read_text(encoding="utf-8").splitlines()) <= 780
    for dead_sym in ("_evade_dynamic", "_pick_evade_side", "_probe_side_static_clearance"):
        assert not hasattr(EgoPathFootstepPlanner, dead_sym), f"Dead heuristic {dead_sym} still present!"
    assert not hasattr(EgoPathPlannerCfg, "enable_dynamic_evade")

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.06, -0.02], dtype=np.float64)

    # 1. Hysteresis HOLD + _hidden restore when replanned mode neither improves score > 0.15 nor gap > mid_old_gap + 0.02
    teacher_same = _DeterministicMockTeacher(dx=0.24, dy_mag=0.24, step_t=0.50)
    pl_hyst = EgoPathFootstepPlanner(teacher=teacher_same, cfg=EgoPathPlannerCfg())
    pl_hyst.set_path(_make_straight_path(length_m=4.0))
    state_h = {"hit_xy": None}

    def _prov_hyst() -> tuple[np.ndarray, DualESDF]:
        g = np.zeros((12, 64, 64), dtype=np.float32)
        g[2] = 1.0
        body_m = np.ones((64, 64), dtype=np.float32)
        if state_h["hit_xy"] is not None:
            ix, iy = state_h["hit_xy"]
            ci = max(0, min(63, math.floor((ix - (-1.00)) / 0.07)))
            cj = max(0, min(63, math.floor((iy - (-2.24)) / 0.07)))
            g[5, ci, cj] = 1.0
        return g, DualESDF(body_m, body_m, margin=pl_hyst.cfg.obs_safety_margin_m)

    pl_hyst.set_perception_provider(_prov_hyst)
    p0_h = pl_hyst.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    pl_hyst._hidden[:] = 0.75
    state_h["hit_xy"] = (float(p0_h.steps[0].pos[0]), float(p0_h.steps[0].pos[1] - p_R[1]))
    # All 3 modes score identically -> hysteresis holds p0_h AND restores _hidden == 0.75!
    p_hold_h = pl_hyst.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.25, xi_dcm=xi, t_now=0.12, step_id=1)
    assert p_hold_h.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP
    np.testing.assert_allclose(pl_hyst._hidden, 0.75, atol=1e-6)

    # 2. Pure scan_*_t0 new-hit intrusion + max_per_step=2 + phi <= 0.60 cap + step reset
    teacher_alt = _DeterministicMockTeacher(
        mode_steps=[(0.28, 0.24, 0.0, 0.50), (0.02, 0.38, 0.0, 0.50), (-0.18, 0.24, 0.0, 0.50)],
        pi_logits=(2.0, 1.0, 0.0),
    )
    pl = EgoPathFootstepPlanner(teacher=teacher_alt, cfg=EgoPathPlannerCfg())
    pl.set_path(_make_straight_path(length_m=4.0))
    scan_hits: dict[str, list[tuple[float, float]]] = {"pts": []}

    def _prov_scan() -> tuple[np.ndarray, DualESDF]:
        g = np.zeros((12, 64, 64), dtype=np.float32)
        g[2] = 1.0
        foot_m = np.ones((64, 64), dtype=np.float32)
        body_m = np.ones((64, 64), dtype=np.float32)
        c = grid_cell_centers().reshape(64, 64, 2)
        for ix, iy in scan_hits["pts"]:
            d_pt = (np.hypot(c[..., 0] - ix, c[..., 1] - iy) - 0.03).astype(np.float32)
            foot_m = np.minimum(foot_m, d_pt)
            ci = max(0, min(63, math.floor((ix - (-1.00)) / 0.07)))
            cj = max(0, min(63, math.floor((iy - (-2.24)) / 0.07)))
            g[4, ci, cj] = 1.0
        return g, DualESDF(foot_m, body_m, margin=pl.cfg.obs_safety_margin_m)

    pl.set_perception_provider(_prov_scan)
    ps0 = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    assert ps0.diagnostics.selected_mode == 0

    # Intrude mode 0 u1 at t=0.10, phi=0.20 -> triggers 1st occ_intrusion switch to mode 1
    scan_hits["pts"].append((float(ps0.steps[0].pos[0]), float(ps0.steps[0].pos[1] - p_R[1])))
    ps1 = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.20, xi_dcm=xi, t_now=0.10, step_id=1)
    assert ps1.diagnostics.replanned is True and ps1.diagnostics.selected_mode == 1
    assert pl._mid_replan_count_step == 1

    # Before 0.10 s period elapses (t=0.15 < 0.20): stays held!
    scan_hits["pts"].append((float(ps1.steps[0].pos[0]), float(ps1.steps[0].pos[1] - p_R[1])))
    ps_wait = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.30, xi_dcm=xi, t_now=0.15, step_id=1)
    assert ps_wait.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP

    # After 0.10 s period (t=0.22): mode 0 & mode 1 intruded -> triggers 2nd occ_intrusion switch to mode 2!
    ps2 = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.44, xi_dcm=xi, t_now=0.22, step_id=1)
    assert ps2.diagnostics.replanned is True and ps2.diagnostics.selected_mode == 2
    assert pl._mid_replan_count_step == 2

    # 3rd trigger in the same step is blocked by mid_replan_max_per_step=2!
    scan_hits["pts"].append((float(ps2.steps[0].pos[0]), float(ps2.steps[0].pos[1] - p_R[1])))
    ps_cap = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.58, xi_dcm=xi, t_now=0.35, step_id=1)
    assert ps_cap.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP

    # Touchdown of next step resets _mid_replan_count_step cleanly!
    scan_hits["pts"].clear()
    pl.plan_step(MODE_RIGHT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.60, step_id=2)
    assert pl._mid_replan_count_step == 0


def test_capture_clamps_distorted_xi_radius() -> None:
    """Verify _capture clamps extreme impact-distorted xi to 0.45 m before exp(omega_0 * dt)."""
    from supermimic.planner import types as ft

    planner = EgoPathFootstepPlanner(teacher=_DeterministicMockTeacher(), cfg=EgoPathPlannerCfg())
    frame = ft.FootstepTarget(ft.FOOT_LEFT, np.array([1.0, -0.5, 0.0], dtype=np.float64), 0.3)
    xi_extreme = frame.pos[:2] + np.array([0.0, 2.0], dtype=np.float64)
    steps_ext = planner._capture(frame, xi_extreme, phi=0.5, now=0.0, duration=0.34, locked=None)
    f = math.exp(planner.cfg.omega_0 * max(0.02, 0.34 * 0.5))
    disp_ext = float(np.hypot(*(steps_ext[0].pos[:2] - frame.pos[:2])))
    assert math.isclose(disp_ext, f * 0.45, rel_tol=1e-6, abs_tol=1e-6)
    # Normal xi inside 0.45 m stays exact and unclipped.
    xi_small = frame.pos[:2] + np.array([0.12, -0.16], dtype=np.float64)
    steps_small = planner._capture(frame, xi_small, phi=0.5, now=0.0, duration=0.34, locked=None)
    disp_small = float(np.hypot(*(steps_small[0].pos[:2] - frame.pos[:2])))
    assert math.isclose(disp_small, f * 0.20, rel_tol=1e-6, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 6. v5.5-occ-flow Pure-Occupancy Temporal Lookahead & Consecutive Capture Damping
# ---------------------------------------------------------------------------


def _build_cylinder_bins_grid(
    centers_fn,
    radius: float,
    *,
    jitter_m: float = 0.0,
    dt_s: float = 0.095,
    steps: int = 8,
    height_m: float = 0.80,
) -> tuple[np.ndarray, DualESDF]:
    gb = LocalEgoGridBuilder()
    orig = np.array([0.0, 0.0, 0.8], dtype=np.float32)
    angs = np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False)
    for k in range(steps):
        rng = np.random.default_rng(100 + k)
        pts_list = []
        for cx, cy in centers_fn(k * dt_s):
            px = cx + radius * np.cos(angs) + (rng.normal(0.0, jitter_m, angs.size) if jitter_m else 0.0)
            py = cy + radius * np.sin(angs) + (rng.normal(0.0, jitter_m, angs.size) if jitter_m else 0.0)
            keep = (-px) * np.cos(angs) + (-py) * np.sin(angs) > 0.0
            pts_list.append(
                np.stack([px[keep], py[keep], np.full(int(keep.sum()), height_m)], axis=1).astype(np.float32)
            )
        if pts_list:
            gb.ingest_sensor_scan(orig, np.vstack(pts_list), sensor_type="mid360", dt=(0.0 if k == 0 else dt_s))
    return gb.get_local_grid(), DualESDF(*gb.get_dual_esdf_m(), margin=0.05)


def test_occ_flow_static_zero_fp_and_dynamic_early_replan() -> None:
    """Static jitter/occlusion yields zero future_occ; crossing obstacle triggers occ_flow_intrusion & mode switch."""
    from time import perf_counter

    from supermimic.planner.ego_occ_flow import compute_future_occ_masks_np

    # 1. Static pillar + 1-2 cm jitter -> zero future_occ masks
    for jitter in (0.0, 0.01, 0.02):
        g_s, _ = _build_cylinder_bins_grid(lambda _t: [(1.5, 0.0)], 0.16, jitter_m=jitter)
        fl, fb = compute_future_occ_masks_np(g_s)
        assert not fl.any() and not fb.any(), f"Unexpected static FP at jitter={jitter}"

    # 1b. Body-only default ignores noisy scan_low_* layers completely
    g_low_dyn, _ = _build_cylinder_bins_grid(
        lambda t: [(0.42, -0.42 + 0.55 * t)], 0.12, jitter_m=0.0, height_m=0.16
    )
    fl_def, fb_def = compute_future_occ_masks_np(g_low_dyn)
    assert not fl_def.any() and not fb_def.any()
    fl_on, _ = compute_future_occ_masks_np(g_low_dyn, body_only=False)
    assert fl_on.any()

    # 2. Static pillar disappearing + different static pillar appearing 1 m away -> zero future_occ
    gb_occ = LocalEgoGridBuilder()
    orig = np.array([0.0, 0.0, 0.8], dtype=np.float32)
    angs = np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False)

    def _arc(cx: float, cy: float, r: float = 0.15) -> np.ndarray:
        px = cx + r * np.cos(angs)
        py = cy + r * np.sin(angs)
        keep = (-px) * np.cos(angs) + (-py) * np.sin(angs) > 0.0
        return np.stack([px[keep], py[keep], np.full(int(keep.sum()), 0.8)], axis=1).astype(np.float32)

    for k in range(8):
        gb_occ.ingest_sensor_scan(
            orig, _arc(1.5, -0.5) if k < 5 else _arc(1.5, 0.5), sensor_type="mid360", dt=(0.0 if k == 0 else 0.095)
        )
    fl_o, fb_o = compute_future_occ_masks_np(gb_occ.get_local_grid())
    assert not fl_o.any() and not fb_o.any()

    # 3. Opposing crossing pillars + static pillar in between -> both moving predicted accurately, static untouched
    g_2, _ = _build_cylinder_bins_grid(
        lambda t: [(1.5, -0.8 + 0.45 * t), (2.5, 0.8 - 0.45 * t), (2.0, 0.0)], 0.18, jitter_m=0.01
    )
    _, fb_2 = compute_future_occ_masks_np(g_2)
    assert fb_2.any()
    fx, fy = np.nonzero(fb_2)
    cx = -1.0 + 0.07 * (fx + 0.5)
    cy = -2.24 + 0.07 * (fy + 0.5)
    assert np.any((cx < 1.8) & (cy > -0.40) & (cy < 0.0))  # p1 heading toward +y
    assert not np.any((cx >= 1.85) & (cx <= 2.15) & (np.abs(cy) < 0.25))  # static untouched
    assert np.any((cx > 2.2) & (cy < 0.40) & (cy > 0.0))  # p2 heading toward -y

    # 4. Mid-step early trigger & mode selection avoiding future_occ BEFORE static ESDF collides!
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.06, -0.02], dtype=np.float64)
    teacher = _DeterministicMockTeacher(
        mode_steps=[
            (0.28, 0.22, 0.0, 0.50),   # mode 0: right into predicted future_occ at (0.30, ~0.05-0.15)
            (-0.18, 0.24, 0.0, 0.50),  # mode 1: retreats safely
            (0.28, 0.36, 0.0, 0.50),   # mode 2: steps wide around crossing pillar
        ],
        pi_logits=(2.0, 1.0, 0.5),
    )
    g_empty = np.zeros((12, 64, 64), dtype=np.float32)
    g_empty[2] = 1.0
    esdf_clear = DualESDF(np.ones((64, 64), np.float32), np.ones((64, 64), np.float32), margin=0.05)
    # Build crossing tall obstacle currently at (0.42, -0.07) moving +Y at 0.55 m/s in F_stance_td (static ESDF clear!)
    g_dyn, _ = _build_cylinder_bins_grid(
        lambda t: [(0.42, -0.42 + 0.55 * t)], 0.12, jitter_m=0.0, height_m=0.80
    )
    # Verify static ESDF at world (0.28, 0.10) [local (0.28, 0.22)] is STILL CLEAR (>= 0) while future_occ hits it!
    state = {"g": g_empty, "e": esdf_clear}
    pl = EgoPathFootstepPlanner(teacher=teacher, cfg=EgoPathPlannerCfg(enable_occ_flow=True))
    pl.set_path(_make_straight_path(length_m=4.0))
    pl.set_perception_provider(lambda: (state["g"], state["e"]))

    p0 = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    assert p0.diagnostics.selected_mode == 0

    # Hold tick outside mid-check period remains true O(1) (< 0.05 ms median)
    t_s = perf_counter()
    for k in range(20):
        ph = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.02 + 0.002 * k, xi_dcm=xi, t_now=0.01 + 0.002 * k, step_id=1)
        assert ph.diagnostics.fallback_tier == HYBRID_TIER_HOLD_STEP
    assert (perf_counter() - t_s) * 1e3 / 20.0 < 0.05

    # Inject dynamic grid with CLEAR static DualESDF -> must fire occ_flow_intrusion & switch away from mode 0!
    state["g"] = g_dyn
    p_trig = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.24, xi_dcm=xi, t_now=0.12, step_id=1)
    assert p_trig.diagnostics.replanned is True
    assert pl.teacher_trace[-1]["trigger"] == "occ_flow_intrusion"
    assert p_trig.diagnostics.selected_mode != 0
    assert pl._mid_replan_count_step == 1

    # Fresh step with enable_occ_flow=False still picks mode 0 (confirming A/B switch works cleanly)
    pl_off = EgoPathFootstepPlanner(teacher=teacher, cfg=EgoPathPlannerCfg(enable_occ_flow=False))
    pl_off.set_path(_make_straight_path(length_m=4.0))
    pl_off.set_perception_provider(lambda: (g_dyn, esdf_clear))
    p_off = pl_off.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    assert p_off.diagnostics.selected_mode == 0


def test_capture_stop_consecutive_damping_and_reset() -> None:
    """First capture_stop stays exact LIPM; 3rd+ consecutive capture_stop damps xi cap & marks u2 is_stop."""
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi_big = np.array([0.60, 0.0], dtype=np.float64)
    land = _ConstantLandability((0.10, 0.10, 0.10))
    pl = EgoPathFootstepPlanner(teacher=_DeterministicMockTeacher(dx=0.24, dy_mag=0.24), landability=land)
    pl.set_path(_make_straight_path(length_m=4.0))

    p1 = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_big, t_now=0.0, step_id=1)
    assert p1.diagnostics.fallback_tier == "capture_stop" and p1.steps[1].is_stop is False
    p2 = pl.plan_step(MODE_RIGHT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_big, t_now=0.35, step_id=2)
    assert p2.diagnostics.fallback_tier == "capture_stop" and p2.steps[1].is_stop is False
    p3 = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_big, t_now=0.70, step_id=3)
    assert p3.diagnostics.fallback_tier == "capture_stop" and p3.steps[1].is_stop is True
    assert pl._consecutive_cs == 3

    # Verify damping reduced _capture raw displacement on call 3+ relative to call 1
    from supermimic.planner import types as ft

    frame = ft.FootstepTarget(ft.FOOT_LEFT, np.zeros(3, dtype=np.float64), 0.0)
    d3 = float(np.hypot(*pl._capture(frame, xi_big, phi=0.0, now=0.0, duration=0.34, locked=None)[0].pos[:2]))
    pl._consecutive_cs = 0
    d0 = float(np.hypot(*pl._capture(frame, xi_big, phi=0.0, now=0.0, duration=0.34, locked=None)[0].pos[:2]))
    assert d3 < d0 * 0.65

    # Successful sampler_qp resets consecutive counter
    pl.landability = _ConstantLandability((0.90, 0.90, 0.90))
    pl._consecutive_cs = 4
    p_ok = pl.plan_step(MODE_RIGHT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi_big, t_now=1.05, step_id=4)
    assert p_ok.diagnostics.fallback_tier == "sampler_qp" and pl._consecutive_cs == 0


# ---------------------------------------------------------------------------
# 7. Option B: External Minimal Dynamic CPA Guardrail (Zero Network Change)
# ---------------------------------------------------------------------------


def test_external_cpa_tracker_tall_low_static_and_planner_guard() -> None:
    """Option B tracker detects tall + low moving pillars (even 0.22 m/s), rejects static jitter,
    survives stance-switch rigid warp, and drives backend dyn_intrusion + mode selection cleanly.
    """
    from supermimic.planner.ego_cpa_guard import ExternalDynamicCPATracker
    from supermimic.planner.types import DynamicObstacleTube

    gb = LocalEgoGridBuilder()
    tracker = ExternalDynamicCPATracker()
    orig = np.array([0.0, 0.0, 0.8], dtype=np.float32)
    angs = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)

    def _arc(cx: float, cy: float, r: float, h: float, jitter: float = 0.0, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        px = cx + r * np.cos(angs) + (rng.normal(0.0, jitter, angs.size) if jitter else 0.0)
        py = cy + r * np.sin(angs) + (rng.normal(0.0, jitter, angs.size) if jitter else 0.0)
        keep = (-px) * np.cos(angs) + (-py) * np.sin(angs) > 0.0
        return np.stack([px[keep], py[keep], np.full(int(keep.sum()), h)], axis=1).astype(np.float32)

    tubes = []
    for k in range(7):
        t = k * 0.10
        # 1) Static pillar + 1.5 cm jitter, 2) Slow LOW dynamic (0.22 m/s), 3) Tall crossing (0.45 m/s)
        pts = np.vstack([
            _arc(1.2, 0.8, 0.16, 0.80, jitter=0.015, seed=10 + k),
            _arc(1.5, -0.60 + 0.22 * t, 0.14, 0.16, jitter=0.005, seed=30 + k),
            _arc(2.1, 0.60 - 0.45 * t, 0.18, 0.90, jitter=0.005, seed=50 + k),
        ])
        if k > 0:
            gb.decay(0.10)
            tracker.decay(0.10)
        gb.ingest_sensor_scan(orig, pts, sensor_type="mid360", enable_ground_tilt_comp=False)
        tracker.observe_scan(orig, pts, sensor="mid360")
        tubes = tracker.get_dynamic_tubes(gb, t_now=t)

    assert len(tubes) == 2, f"Expected exactly 2 moving tubes (slow low + tall), got {tubes}"
    low_tb = min(tubes, key=lambda o: o.height)
    tall_tb = max(tubes, key=lambda o: o.height)
    assert low_tb.height <= 0.22 and 0.14 <= low_tb.vel_xy[1] <= 0.30
    assert tall_tb.height > 0.22 and -0.58 <= tall_tb.vel_xy[1] <= -0.32

    # Rigid stance-switch warp preserves both tracked velocities and rotates into new frame (+90 deg)
    tracker.roll_on_stance_switch((0.25, -0.10), math.pi / 2.0)
    # Check exact rotation of cached tubes: rotate((vx, vy), -pi/2) = (vy, -vx)
    c_low = min(tracker._cached_tubes, key=lambda o: o.height)
    c_tall = max(tracker._cached_tubes, key=lambda o: o.height)
    assert math.isclose(c_low.vel_xy[0], low_tb.vel_xy[1], abs_tol=1e-6)
    assert math.isclose(c_low.vel_xy[1], -low_tb.vel_xy[0], abs_tol=1e-6)
    assert math.isclose(c_tall.vel_xy[0], tall_tb.vel_xy[1], abs_tol=1e-6)
    assert math.isclose(c_tall.vel_xy[1], -tall_tb.vel_xy[0], abs_tol=1e-6)

    # Backend dyn_intrusion trigger + mode selection (zero neural input change, zero evade override!)
    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.06, -0.02], dtype=np.float64)
    teacher = _DeterministicMockTeacher(
        mode_steps=[
            (0.28, 0.22, 0.0, 0.50),   # mode 0: intersects low crossing obstacle
            (-0.18, 0.24, 0.0, 0.50),  # mode 1: retreats safely
            (0.28, 0.38, 0.0, 0.50),   # mode 2: steps wide around obstacle
        ],
        pi_logits=(2.0, 1.0, 0.5),
    )
    pl = EgoPathFootstepPlanner(teacher=teacher, cfg=EgoPathPlannerCfg(enable_cpa_guard=True, enable_occ_flow=False))
    pl.set_path(_make_straight_path(length_m=4.0))
    p0 = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    assert p0.diagnostics.selected_mode == 0

    # Inject a slow low crossing obstacle headed straight for mode 0 u1 at world (0.28, 0.10)
    pl.set_local_obstacles(
        [DynamicObstacleTube(pos_xy=np.array([0.28, 0.02]), vel_xy=np.array([0.0, 0.45]), radius=0.14, sigma_v=0.04, t0=0.10, height=0.16, obs_id=7)],
        p_R, 0.0, t_now=0.10,
    )
    p1 = pl.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.20, xi_dcm=xi, t_now=0.10, step_id=1)
    assert p1.diagnostics.replanned is True
    assert pl.teacher_trace[-1]["trigger"] == "dyn_intrusion"
    assert p1.diagnostics.selected_mode != 0

    # When ALL 3 modes hit the moving obstacle, 4-step analytic CPA gradient push moves u1 away (zero evade_dynamic!)
    teacher_all_hit = _DeterministicMockTeacher(dx=0.28, dy_mag=0.22, step_t=0.50)
    pl_push = EgoPathFootstepPlanner(teacher=teacher_all_hit, cfg=EgoPathPlannerCfg(enable_cpa_guard=True, enable_occ_flow=False))
    pl_push.set_path(_make_straight_path(length_m=4.0))
    pl_push.set_local_obstacles(
        [DynamicObstacleTube(pos_xy=np.array([0.28, -0.04]), vel_xy=np.array([0.0, 0.30]), radius=0.14, sigma_v=0.04, t0=0.0, height=0.16, obs_id=9)],
        p_R, 0.0, t_now=0.0,
    )
    p_push = pl_push.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    assert p_push.diagnostics.fallback_tier == "sampler_qp"
    assert math.hypot(p_push.steps[0].pos[0] - 0.28, p_push.steps[0].pos[1] - 0.10) > 0.04


def test_cpa_soft_hard_dyn_intrusion_gate_and_line_budget() -> None:
    """Verify soft (1x, phi<0.55) vs hard (2x, phi<0.62) dyn_intrusion gating and <=780 line cap."""
    from supermimic.planner.ego_cpa_guard import cpa_step0_and_plan_clearance_m, is_hard_cpa_trigger
    from supermimic.planner.types import DynamicObstacleTube

    planner_src = REPO_ROOT / "src" / "supermimic" / "planner" / "ego_path_planner.py"
    n_lines = len(planner_src.read_text(encoding="utf-8").splitlines())
    assert n_lines <= 780, f"ego_path_planner.py exceeded 780-line cap: {n_lines}"

    p_L = np.array([0.0, 0.12, 0.0], dtype=np.float64)
    p_R = np.array([0.0, -0.12, 0.0], dtype=np.float64)
    xi = np.array([0.06, -0.02], dtype=np.float64)

    # Pure helper checks: step-0 breach vs rapid drop vs mild step-1 threat.
    assert is_hard_cpa_trigger(gap_all=-0.06, gap_0=-0.055, commit_cpa_gap=-0.01) is True
    assert is_hard_cpa_trigger(gap_all=-0.13, gap_0=-0.02, commit_cpa_gap=-0.02) is True
    assert is_hard_cpa_trigger(gap_all=-0.09, gap_0=-0.02, commit_cpa_gap=-0.02) is False
    assert is_hard_cpa_trigger(gap_all=-0.15, gap_0=0.20, commit_cpa_gap=-0.01) is False

    # Case 1: Mild step-1-only negative gap (gap0 > 0, gap_all < 0): soft fires 1x at phi<0.55, blocks 2nd & phi>=0.55.
    teacher_mild = _DeterministicMockTeacher(dx=0.26, dy_mag=0.24, step_t=0.50)
    pl_mild = EgoPathFootstepPlanner(
        teacher=teacher_mild,
        cfg=EgoPathPlannerCfg(enable_cpa_guard=True, enable_occ_flow=False, dyn_intrusion_soft_hard_gate=True),
    )
    pl_mild.set_path(_make_straight_path(length_m=4.0))
    pl_mild.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    # Place obstacle crossing step-1 (world x=0.52, y=-0.12) while far from step-0 (x=0.26, y=0.12).
    tb_step1 = [DynamicObstacleTube(pos_xy=np.array([0.52, -0.45]), vel_xy=np.array([0.0, 0.35]), radius=0.12, sigma_v=0.04, t0=0.0, height=0.16, obs_id=11)]
    pl_mild.set_local_obstacles(tb_step1, p_R, 0.0, t_now=0.10)
    g_all, g_0 = cpa_step0_and_plan_clearance_m(pl_mild._moving, p_R, p_L, pl_mild._plan.steps, 0.10, 0.20)
    assert g_all < 0.0 and g_0 > 0.0, f"Expected step-1-only threat, got gap_all={g_all:.3f}, gap_0={g_0:.3f}"
    # Soft trigger fires at phi=0.20 (count 0 -> 1).
    p_s1 = pl_mild.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.20, xi_dcm=xi, t_now=0.10, step_id=1)
    assert p_s1.diagnostics.replanned is True and pl_mild.teacher_trace[-1]["trigger"] == "dyn_intrusion"
    # Second trigger on same step with mild step-1 deterioration (still gap_0 > 0) MUST be blocked by soft cap=1!
    pl_mild._commit_cpa_gap = -0.01
    tb_step1_worse = [DynamicObstacleTube(pos_xy=np.array([0.52, -0.40]), vel_xy=np.array([0.0, 0.38]), radius=0.16, sigma_v=0.04, t0=0.20, height=0.16, obs_id=11)]
    pl_mild.set_local_obstacles(tb_step1_worse, p_R, 0.0, t_now=0.20)
    g_all2, g_02 = cpa_step0_and_plan_clearance_m(pl_mild._moving, p_R, p_L, pl_mild._plan.steps, 0.20, 0.35)
    assert g_all2 < -0.11 and g_02 > 0.0
    p_s2 = pl_mild.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.35, xi_dcm=xi, t_now=0.20, step_id=1)
    assert p_s2.diagnostics.fallback_tier == "hold_step"

    # Case 2: Fresh step at phi=0.57 rejects soft-only trigger, allows hard trigger (phi<0.62) and 2nd replan on hard!
    pl_phi = EgoPathFootstepPlanner(
        teacher=teacher_mild,
        cfg=EgoPathPlannerCfg(enable_cpa_guard=True, enable_occ_flow=False, dyn_intrusion_soft_hard_gate=True),
    )
    pl_phi.set_path(_make_straight_path(length_m=4.0))
    pl_phi.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    pl_phi.set_local_obstacles(tb_step1, p_R, 0.0, t_now=0.25)
    p_blk = pl_phi.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.57, xi_dcm=xi, t_now=0.25, step_id=1)
    assert p_blk.diagnostics.fallback_tier == "hold_step"

    # Now hard trigger (gap0 < -0.05) passes at phi=0.58 even when count == 1!
    pl_phi._mid_replan_count_step = 1
    pl_phi._commit_cpa_gap = -0.01
    tb_hard = [DynamicObstacleTube(pos_xy=np.array([0.26, 0.12]), vel_xy=np.array([0.0, 0.25]), radius=0.14, sigma_v=0.04, t0=0.35, height=0.16, obs_id=12)]
    pl_phi.set_local_obstacles(tb_hard, p_R, 0.0, t_now=0.35)
    _, g_0h = cpa_step0_and_plan_clearance_m(pl_phi._moving, p_R, p_L, pl_phi._plan.steps, 0.35, 0.58)
    assert g_0h < -0.05
    p_hard = pl_phi.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.58, xi_dcm=xi, t_now=0.35, step_id=1)
    assert p_hard.diagnostics.replanned is True and pl_phi.teacher_trace[-1]["trigger"] == "dyn_intrusion"

    # Case 3: Rapid drop (>0.10 m) with gap0 < 0 (even when gap0 >= -0.05) triggers 2nd hard replan!
    from supermimic.planner.types import G1_FOOT_COLLISION_RADIUS

    pl_drop = EgoPathFootstepPlanner(
        teacher=teacher_mild,
        cfg=EgoPathPlannerCfg(enable_cpa_guard=True, enable_occ_flow=False, dyn_intrusion_soft_hard_gate=True),
    )
    pl_drop.set_path(_make_straight_path(length_m=4.0))
    pl_drop.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    pl_drop._mid_replan_count_step = 1
    pl_drop._commit_cpa_gap = -0.01
    # Place low cylinder just beyond step-0 landing in +X moving in +X so closest point is at t=dt0 with gap0=-0.025,
    # plus a strong step-1 breach (< -0.11).
    dt0 = (1.0 - 0.30) * 0.50
    r_obs0 = 0.08
    d_end = r_obs0 + 0.04 * dt0 + G1_FOOT_COLLISION_RADIUS + 0.05 - 0.025
    obs0_x_t0 = 0.26 + d_end - 0.12 * dt0
    tb_drop = [
        DynamicObstacleTube(pos_xy=np.array([obs0_x_t0, 0.24]), vel_xy=np.array([0.12, 0.0]), radius=r_obs0, sigma_v=0.04, t0=0.10, height=0.16, obs_id=13),
        DynamicObstacleTube(pos_xy=np.array([0.52, 0.00]), vel_xy=np.array([0.0, 0.15]), radius=0.14, sigma_v=0.04, t0=0.10, height=0.16, obs_id=14),
    ]
    pl_drop.set_local_obstacles(tb_drop, p_R, 0.0, t_now=0.10)
    g_ad, g_0d = cpa_step0_and_plan_clearance_m(pl_drop._moving, p_R, p_L, pl_drop._plan.steps, 0.10, 0.30)
    assert -0.05 <= g_0d < 0.0 and g_ad < -0.11, f"Bad Case 3 setup: gap_all={g_ad:.4f}, gap_0={g_0d:.4f}"
    p_drop = pl_drop.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.30, xi_dcm=xi, t_now=0.10, step_id=1)
    assert p_drop.diagnostics.replanned is True and pl_drop.teacher_trace[-1]["trigger"] == "dyn_intrusion"

    # Case 4: Legacy single-tier toggle (dyn_intrusion_soft_hard_gate=False) preserves old behavior (blocks phi=0.59, allows 2nd at phi=0.35).
    pl_leg = EgoPathFootstepPlanner(
        teacher=teacher_mild,
        cfg=EgoPathPlannerCfg(enable_cpa_guard=True, enable_occ_flow=False, dyn_intrusion_soft_hard_gate=False),
    )
    pl_leg.set_path(_make_straight_path(length_m=4.0))
    pl_leg.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    pl_leg.set_local_obstacles(tb_hard, p_R, 0.0, t_now=0.25)
    p_leg_blk = pl_leg.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.59, xi_dcm=xi, t_now=0.25, step_id=1)
    assert p_leg_blk.diagnostics.fallback_tier == "hold_step"
    pl_leg._mid_replan_count_step = 1
    pl_leg._commit_cpa_gap = -0.01
    tb_step1_leg = [DynamicObstacleTube(pos_xy=np.array([0.52, -0.40]), vel_xy=np.array([0.0, 0.38]), radius=0.16, sigma_v=0.04, t0=0.35, height=0.16, obs_id=11)]
    pl_leg.set_local_obstacles(tb_step1_leg, p_R, 0.0, t_now=0.35)
    p_leg = pl_leg.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.35, xi_dcm=xi, t_now=0.35, step_id=1)
    assert p_leg.diagnostics.replanned is True and pl_leg.teacher_trace[-1]["trigger"] == "dyn_intrusion"

    # Case 5: Decoupled _last_cpa_time — a static ESDF check at t=0.25 must NOT mask a dyn_intrusion trigger at t=0.26!
    pl_dec = EgoPathFootstepPlanner(
        teacher=teacher_mild,
        cfg=EgoPathPlannerCfg(enable_cpa_guard=True, enable_occ_flow=False, dyn_intrusion_soft_hard_gate=True),
    )
    pl_dec.set_path(_make_straight_path(length_m=4.0))
    pl_dec.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.0, xi_dcm=xi, t_now=0.0, step_id=1)
    # At t=0.25 with no moving obstacles, static ESDF check executes and updates _last_mid_check_time=0.25 only.
    p_esdf = pl_dec.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.30, xi_dcm=xi, t_now=0.25, step_id=1)
    assert p_esdf.diagnostics.fallback_tier == "hold_step"
    assert math.isclose(pl_dec._last_mid_check_time, 0.25, abs_tol=1e-9)
    assert math.isclose(pl_dec._last_cpa_time, 0.0, abs_tol=1e-9)
    # At t=0.26 (only 0.01 s after static check, but 0.26 s >= 0.08 s after _last_cpa_time), CPA MUST fire!
    tb_now = [DynamicObstacleTube(pos_xy=np.array([0.26, 0.24]), vel_xy=np.array([0.0, 0.25]), radius=0.14, sigma_v=0.04, t0=0.26, height=0.16, obs_id=21)]
    pl_dec.set_local_obstacles(tb_now, p_R, 0.0, t_now=0.26)
    p_cpa = pl_dec.plan_step(MODE_LEFT_SWING, p_L, 0.0, p_R, 0.0, phi=0.32, xi_dcm=xi, t_now=0.26, step_id=1)
    assert p_cpa.diagnostics.replanned is True and pl_dec.teacher_trace[-1]["trigger"] == "dyn_intrusion"
    assert math.isclose(pl_dec._last_cpa_time, 0.26, abs_tol=1e-9)


def test_rasterize_confirmed_vel_channels_and_cpa_provider() -> None:
    """Verify ch[10:12] writes only confirmed moving disks without editing DualESDF or base grid."""
    from supermimic.planner.ego_cpa_guard import (
        CPAGridPerceptionProvider,
        ExternalDynamicCPATracker,
        rasterize_confirmed_vel_channels,
    )
    from supermimic.planner.ego_grid import EGO_VEL_NORM_MPS
    from supermimic.planner.types import DynamicObstacleTube

    # 1. Normalization, [-1, 1] clipping, static rejection, frame rotation, vis_conf mask, closest-center overlap.
    tubes_world = [
        DynamicObstacleTube(np.array([1.0, 0.0]), np.array([0.0, 0.0]), 0.30, 0.04, 0.0, 1.0, 1),   # static
        DynamicObstacleTube(np.array([1.0, 0.0]), np.array([0.05, 0.02]), 0.30, 0.04, 0.0, 1.0, 2), # slow
        DynamicObstacleTube(np.array([1.0, 0.0]), np.array([0.60, 1.80]), 0.22, 0.04, 0.0, 1.0, 3), # fast (+Y clipped)
        DynamicObstacleTube(np.array([1.28, 0.0]), np.array([-0.60, 0.0]), 0.22, 0.04, 0.0, 1.0, 4), # overlaps #3
    ]
    vis = np.ones((64, 64), dtype=np.float32)
    vis[:, :30] = 0.0  # mask out y < ~-0.14 m
    vx, vy = rasterize_confirmed_vel_channels(
        tubes_world, p_td=(0.0, 0.0), psi_td=0.0, vis_conf=vis
    )
    assert vx.shape == (64, 64) and vy.shape == (64, 64)
    assert float(np.abs(vx[:, :30]).max()) == 0.0 and float(np.abs(vy[:, :30]).max()) == 0.0
    ix3, iy3 = LocalEgoGridBuilder().xy_to_indices(1.0, 0.0)
    ix4, iy4 = LocalEgoGridBuilder().xy_to_indices(1.28, 0.0)
    assert math.isclose(float(vx[ix3, iy3]), 0.60 / EGO_VEL_NORM_MPS, abs_tol=1e-5)
    assert math.isclose(float(vy[ix3, iy3]), 1.0, abs_tol=1e-5)  # clipped at +1.0
    assert math.isclose(float(vx[ix4, iy4]), -0.60 / EGO_VEL_NORM_MPS, abs_tol=1e-5)
    assert math.isclose(float(vy[ix4, iy4]), 0.0, abs_tol=1e-5)
    # Midpoint cell closer to tube 3 vs tube 4 picks closer center.
    gb_ref = LocalEgoGridBuilder()
    ix_m, iy_m = gb_ref.xy_to_indices(1.13, 0.0)
    assert math.isclose(float(vx[ix_m, iy_m]), 0.60 / EGO_VEL_NORM_MPS, abs_tol=1e-5)

    # Frame rotation (+pi/2): world (1.0, 0.0) -> local (0.0, -1.0); world v=(0.6, 0.0) -> local (0.0, -0.6)
    vx_r, vy_r = rasterize_confirmed_vel_channels(
        [DynamicObstacleTube(np.array([1.0, 0.0]), np.array([0.60, 0.0]), 0.22, 0.04, 0.0, 1.0, 5)],
        p_td=(0.0, 0.0), psi_td=math.pi / 2.0,
    )
    ix_r, iy_r = gb_ref.xy_to_indices(0.0, -1.0)
    assert math.isclose(float(vx_r[ix_r, iy_r]), 0.0, abs_tol=1e-5)
    assert math.isclose(float(vy_r[ix_r, iy_r]), -0.60 / EGO_VEL_NORM_MPS, abs_tol=1e-5)

    # 2. CPAGridPerceptionProvider keeps pure-physics grid_builder[10:12] == 0 and DualESDF unchanged.
    gb = LocalEgoGridBuilder()
    tracker = ExternalDynamicCPATracker()
    orig = np.array([0.0, 0.0, 0.8], dtype=np.float32)
    angs = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    for k in range(7):
        t = k * 0.10
        px = 1.6 + 0.18 * np.cos(angs)
        py = -0.5 + 0.45 * t + 0.18 * np.sin(angs)
        keep = (-px) * np.cos(angs) + (-py) * np.sin(angs) > 0.0
        pts = np.stack([px[keep], py[keep], np.full(int(keep.sum()), 0.9)], axis=1).astype(np.float32)
        if k > 0:
            gb.decay(0.10)
            tracker.decay(0.10)
        gb.ingest_sensor_scan(orig, pts, sensor_type="mid360", enable_ground_tilt_comp=False)
        tracker.observe_scan(orig, pts, sensor="mid360")
        tracker.get_dynamic_tubes(gb, t_now=t)
    assert len(tracker.cached_tubes) == 1
    esdf_before = tuple(x.copy() for x in gb.get_dual_esdf_m())
    prov = CPAGridPerceptionProvider(gb, tracker, margin=0.05)
    grid12, dual_esdf = prov()
    assert grid12.shape == (12, 64, 64)
    assert float(np.abs(grid12[11]).max()) > 0.15
    assert float(np.abs(gb.get_local_grid()[10:12]).max()) == 0.0
    np.testing.assert_array_equal(dual_esdf.foot_m, esdf_before[0])
    np.testing.assert_array_equal(dual_esdf.body_m, esdf_before[1])






