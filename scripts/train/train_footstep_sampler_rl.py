#!/usr/bin/env python3
"""Stage 2 derivative-free RL fine-tuning, eval, rank-corr check & export CLI (Milestone M3, Gen 1).

Subcommands:
  train       Fine-tune ``FootstepSamplerNet`` (``K=4, M_mode=3``, ``112-D`` raw output) with
              derivative-free PPO or baseline-REINFORCE against a frozen closed-loop rollout
              backend (``wm`` = 170-D ``footstep_walk_v3`` WorldModel + ``FootstepWalkPolicy`` +
              EMA Twin ``target_critic``, ``sim`` = live MuJoCo Warp env, ``stub`` = deterministic
              CPU-fast synthetic backend), exact analytical ``KL-to-BC`` trust region, 8-term
              composite reward, and training-only 196-D asymmetric privileged critic.
              Writes ``sampler_rl_ckpt.pt``, ``sampler_rl_best.pt``, ``train_metrics.jsonl``,
              ``train_summary.json``, plus ``sampler_rl.onnx`` and ``sampler_rl_np.npz`` unless
              ``--no-export``.
  eval        Evaluate a sampler checkpoint (optionally paired against ``--ref-ckpt``) under the
              selected backend and emit full reward, rollout, KL, and multimodal diagnostics.
  check-corr  Evaluate identical ``(start_batch, plan_4step)`` candidates on WM vs real sim
              (or noisy ``--stub``) to measure tie-aware Spearman & top-1 rank correlation and
              adaptive ``w_kl_bc`` tightening recommendation (exits ``2`` with
              ``--fail-on-threshold`` when below gate).
  export      Export a fine-tuned checkpoint via M2 ``FootstepSamplerNet.from_checkpoint()``,
              ``export_footstep_sampler_onnx()``, and ``export_footstep_sampler_numpy()`` (``opset
              17``, ``ir_version <= max_ir_version``, zero external data, ``onnxruntime`` preferred
              with ``onnx.reference.ReferenceEvaluator`` fallback, parity ``< atol``), plus
              optional single-thread pure-NumPy joint CPU latency benchmark
              (``Sampler B=1 predict+post + NumpyLandabilityHead B=3``).

Hard isolation invariants:
  * **ZERO top-level ``mjlab`` or ``mujoco`` imports** (and delayed ``torch`` /
    ``supermimic.envs`` / ``supermimic.imagination`` imports inside handlers) so ``importlib``
    loading and ``--help`` never initialize MuJoCo, Warp, or PyTorch.
  * Strict read-only loading of ``--policy-ckpt`` with ``validate_v3_checkpoint`` (rejects legacy
    v2 single-head ``141-D`` critics or missing ``wm.contact_head`` / ``target_critic`` under
    ``--strict-v3``) and ``validate_landability_checkpoint`` (enforces ``label_source ==
    'real_sim'`` and matching ``policy_ckpt_sha`` under ``--require-sha-match``).
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import itertools
import json
import math
import os
import random
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

    from supermimic.imagination.sampler_rl_trainer import RolloutBackend, RolloutStartBatch
    from supermimic.planner.footstep_sampler_np import NumpyFootstepSampler
    from supermimic.planner.landability_np import NumpyLandabilityHead
    from supermimic.policy.footstep_planner_net import FootstepSamplerNet

# ---------------------------------------------------------------------------
# Local Scalar Constants (mirrored so top-level import avoids torch / mjlab)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"

_GATE_LATENCY_HARD_MS: float = 1.5
_GATE_LATENCY_STRETCH_MS: float = 0.85
_DEFAULT_STAND_PELVIS_Z: float = 0.757
_DEFAULT_STANCE_WIDTH: float = 0.24
_DEFAULT_STEP_DT: float = 0.02
_DEFAULT_STEP_T_NOM: float = 0.42
_DEFAULT_DS_HOLD_S: float = 0.60
_DEFAULT_OBS_HISTORY: int = 15
_OBS_FRAME_DIM: int = 93
_ACT_DIM: int = 29
_STATE_DIM: int = 71
_XI_DIM: int = 41
_ERR_PRIV_DIM: int = 84
_SAMPLER_OBS_DIM_NO_XI: int = 34
_SAMPLER_OBS_DIM_WITH_XI: int = 40
_SAMPLER_CONTACT_XI_DIM: int = 6
_SAMPLER_WAYPOINT_DIM: int = 6
_SAMPLER_OBS_TUBE_DIM: int = 7
_SAMPLER_DEFAULT_WAYPOINTS: int = 10
_SAMPLER_DEFAULT_OBS_SLOTS: int = 6
_MODE_LEFT_SWING: int = 0
_MODE_RIGHT_SWING: int = 1
_MODE_DS_STOP: int = 2
_G1_LEG_NOMINAL_6: tuple[float, ...] = (-0.312, 0.0, 0.0, 0.669, -0.363, 0.0)
_CONTACT_XI_OFFSET: tuple[float, ...] = (0.75, 0.75, 0.02, 0.02, 0.022, 0.004)
_CONTACT_XI_SCALE: tuple[float, ...] = (0.5, 0.5, 0.015, 0.015, 0.01, 0.004)
_CONTACT_XI_MIN: tuple[float, ...] = (0.05, 0.05, 0.0005, 0.0005, 0.005, 0.0)
_CONTACT_XI_MAX: tuple[float, ...] = (2.0, 2.0, 0.08, 0.08, 0.08, 0.03)
_CHECK_CORR_FAIL_EXIT_CODE: int = 2


# ---------------------------------------------------------------------------
# Generic Utilities (zero torch / mjlab / mujoco)
# ---------------------------------------------------------------------------


def _ensure_repo_src_on_path() -> None:
    """Add repository ``src/`` to ``sys.path`` when executed outside an editable install."""
    if _SRC_DIR.is_dir():
        src_str = str(_SRC_DIR)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)


def _to_tuples_recursive(obj: Any) -> Any:
    """Recursively convert nested JSON lists to tuples for frozen/typed dataclass configs."""
    if isinstance(obj, list):
        return tuple(_to_tuples_recursive(v) for v in obj)
    if isinstance(obj, dict):
        return {k: _to_tuples_recursive(v) for k, v in obj.items()}
    return obj


def _opt_tuple2(val: Any) -> tuple[float, float] | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return (float(val[0]), float(val[1]))
    raise ValueError(f"Expected 2-element range or None, got {val!r}.")


def _json_safe(obj: Any) -> Any:
    """Recursively convert tensors, NumPy scalars/arrays, Paths, and dataclasses for JSON."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    mod = type(obj).__module__
    if mod.startswith("numpy"):
        if hasattr(obj, "ndim") and obj.ndim == 0:
            return _json_safe(obj.item())
        if hasattr(obj, "tolist"):
            return _json_safe(obj.tolist())
        if hasattr(obj, "item"):
            return _json_safe(obj.item())
    if mod.startswith("torch") and hasattr(obj, "detach"):
        t = obj.detach().cpu()
        return _json_safe(t.item() if t.ndim == 0 else t.tolist())
    return str(obj)


def _write_json(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(_json_safe(payload), fh, indent=2, sort_keys=True)
        fh.write("\n")
    return out_path


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_json_safe(record), sort_keys=True))
        fh.write("\n")


def _fmt_float(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "n/a"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fv):
        return "nan"
    return format(fv, fmt)


def _resolve_device(device_arg: str) -> str:
    import torch

    if str(device_arg).strip().lower() == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(device_arg)


def _seed_everything(seed: int) -> None:
    import torch

    s = int(seed)
    random.seed(s)
    np.random.seed(s % (2**32))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _default_g1_q0_np() -> np.ndarray:
    q0 = np.zeros((_ACT_DIM,), dtype=np.float32)
    q0[0:6] = np.asarray(_G1_LEG_NOMINAL_6, dtype=np.float32)
    q0[6:12] = np.asarray(_G1_LEG_NOMINAL_6, dtype=np.float32)
    return q0


def _quat_wxyz_from_rpy_np(
    roll: np.ndarray, pitch: np.ndarray, yaw: np.ndarray
) -> np.ndarray:
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    q = np.stack([w, x, y, z], axis=-1).astype(np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(norm, 1.0e-8)


def _denormalize_contact_xi_np(xi_contact: np.ndarray) -> np.ndarray:
    off = np.asarray(_CONTACT_XI_OFFSET, dtype=np.float32)
    scl = np.asarray(_CONTACT_XI_SCALE, dtype=np.float32)
    lo = np.asarray(_CONTACT_XI_MIN, dtype=np.float32)
    hi = np.asarray(_CONTACT_XI_MAX, dtype=np.float32)
    return np.clip(off + scl * xi_contact.astype(np.float32, copy=False), lo, hi)


def _flatten_single_obs_to_term_major_np(obs_93: np.ndarray, obs_history: int) -> np.ndarray:
    """Repeat ``(B, 93)`` proprioceptive frame into mjlab term-major ``(B, H * 93)`` layout."""
    bsz = int(obs_93.shape[0])
    h = max(1, int(obs_history))
    chunks: list[np.ndarray] = []
    start = 0
    for dim in (29, 29, 3, 3, 29):
        term = obs_93[:, start : start + dim]
        chunks.append(np.broadcast_to(term[:, None, :], (bsz, h, dim)).reshape(bsz, h * dim))
        start += dim
    return np.ascontiguousarray(np.concatenate(chunks, axis=-1), dtype=np.float32)


def _build_start_batch_from_onboard_np(
    obs_34: np.ndarray,
    xi_contact: np.ndarray,
    path_waypoints: np.ndarray,
    obs_tubes: np.ndarray,
    *,
    mode: np.ndarray,
    phi: np.ndarray,
    active_t1: np.ndarray,
    active_stop1: np.ndarray,
    use_contact_xi: bool,
    obs_history: int,
    device: str | torch.device,
    q0_full: np.ndarray | None = None,
    stand_pelvis_z: float = _DEFAULT_STAND_PELVIS_Z,
    raw_state: np.ndarray | None = None,
    raw_xi: np.ndarray | None = None,
    raw_q_legs: np.ndarray | None = None,
    raw_dq_legs: np.ndarray | None = None,
    raw_plan: Mapping[str, np.ndarray] | None = None,
    rng: np.random.Generator | None = None,
) -> RolloutStartBatch:
    """Construct a physically consistent :class:`RolloutStartBatch` (zero ``mjlab``/``mujoco``)."""
    import torch

    from supermimic.imagination.sampler_rl_trainer import RolloutStartBatch

    obs_34_f = np.ascontiguousarray(obs_34, dtype=np.float32)
    xi_c_f = np.ascontiguousarray(xi_contact, dtype=np.float32)
    path_f = np.ascontiguousarray(path_waypoints, dtype=np.float32)
    tubes_f = np.ascontiguousarray(obs_tubes, dtype=np.float32)
    bsz = int(obs_34_f.shape[0])

    if use_contact_xi:
        obs_packed = np.concatenate([obs_34_f, xi_c_f], axis=-1).astype(np.float32, copy=False)
    else:
        obs_packed = obs_34_f

    mode_i = np.asarray(mode, dtype=np.int64).reshape(bsz)
    phi_f = np.clip(np.asarray(phi, dtype=np.float32).reshape(bsz), 0.0, 1.0)
    t1_f = np.clip(np.asarray(active_t1, dtype=np.float32).reshape(bsz), 0.30, 0.54)
    stop1_f = (np.asarray(active_stop1, dtype=np.float32).reshape(bsz) > 0.5).astype(np.float32)

    q0 = _default_g1_q0_np() if q0_full is None else np.asarray(q0_full, dtype=np.float32).reshape(
        _ACT_DIM
    )

    if raw_state is not None:
        state_np = np.ascontiguousarray(raw_state, dtype=np.float32)
    else:
        state_np = np.zeros((bsz, _STATE_DIM), dtype=np.float32)
        pel_xy = obs_34_f[:, 19:21]
        pel_z = np.where(
            np.isfinite(obs_34_f[:, 21]) & (obs_34_f[:, 21] > 0.3),
            obs_34_f[:, 21],
            np.float32(stand_pelvis_z),
        )
        state_np[:, 0:2] = pel_xy
        state_np[:, 2] = pel_z

        pg = obs_34_f[:, 28:31]
        pitch = np.clip(np.arcsin(np.clip(pg[:, 0], -0.5, 0.5)), -0.35, 0.35)
        roll = np.clip(np.arctan2(-pg[:, 1], np.maximum(-pg[:, 2], 0.2)), -0.35, 0.35)
        pel_yaw = np.arctan2(obs_34_f[:, 23], obs_34_f[:, 22])
        state_np[:, 3:7] = _quat_wxyz_from_rpy_np(roll, pitch, pel_yaw)
        state_np[:, 7:36] = q0[None, :]
        if raw_q_legs is not None:
            state_np[:, 7:19] = np.asarray(raw_q_legs, dtype=np.float32)
        state_np[:, 36:38] = obs_34_f[:, 24:26]
        state_np[:, 39:42] = obs_34_f[:, 31:34]
        if raw_dq_legs is not None:
            state_np[:, 42:54] = np.asarray(raw_dq_legs, dtype=np.float32)
        elif rng is not None:
            is_sw = (mode_i != _MODE_DS_STOP).astype(np.float32)[:, None]
            state_np[:, 42:54] = (
                rng.normal(0.0, 0.15, size=(bsz, 12)).astype(np.float32) * is_sw
            )

    if raw_xi is not None:
        xi_np = np.ascontiguousarray(raw_xi, dtype=np.float32)
    else:
        xi_np = np.zeros((bsz, _XI_DIM), dtype=np.float32)
        xi_np[:, 0:6] = _denormalize_contact_xi_np(xi_c_f)
        xi_np[:, 6] = 1.0  # nominal kp scale
        xi_np[:, 7] = 0.0  # nominal action delay
        if rng is not None:
            xi_np[:, 6] = np.clip(1.0 + rng.normal(0.0, 0.05, size=bsz), 0.85, 1.15).astype(
                np.float32
            )
            xi_np[:, 8:37] = np.clip(rng.normal(0.0, 0.003, size=(bsz, 29)), -0.01, 0.01).astype(
                np.float32
            )
            xi_np[:, 37:40] = np.clip(rng.normal(0.0, 0.01, size=(bsz, 3)), -0.04, 0.04).astype(
                np.float32
            )
            xi_np[:, 40] = np.clip(rng.uniform(0.0, 1.0, size=bsz), 0.0, 1.8).astype(np.float32)

    # Informative privileged error tensor (84-D) encoding onboard-hidden tracking & contact terms.
    e_priv_np = np.zeros((bsz, _ERR_PRIV_DIM), dtype=np.float32)
    e_priv_np[:, 0:34] = obs_34_f
    e_priv_np[:, 34:40] = xi_c_f
    e_priv_np[:, 40:43] = obs_34_f[:, 14:17] - obs_34_f[:, 6:9]  # active_u1 - sw_pos
    e_priv_np[:, 43:45] = obs_34_f[:, 26:28] - obs_34_f[:, 14:16]  # dcm - u1_xy
    e_priv_np[:, 45:47] = path_f[:, 0, 0:2] - obs_34_f[:, 19:21]
    e_priv_np[:, 47:49] = path_f[:, -1, 0:2] - obs_34_f[:, 19:21]
    e_priv_np[:, 49:61] = state_np[:, 7:19] - q0[None, 0:12]
    e_priv_np[:, 61:73] = state_np[:, 42:54]
    e_priv_np[:, 73:76] = state_np[:, 36:39]
    e_priv_np[:, 76:79] = state_np[:, 39:42]
    e_priv_np[:, 79:84] = xi_np[:, [0, 1, 4, 6, 40]]

    # Term-major 93-D proprioception history matching analytic_observation layout.
    prev_act_np = np.zeros((bsz, _ACT_DIM), dtype=np.float32)
    obs_93 = np.concatenate(
        [
            state_np[:, 7:36] + xi_np[:, 8:37] - q0[None, :],
            state_np[:, 42:71],
            state_np[:, 39:42],
            obs_34_f[:, 28:31],
            prev_act_np,
        ],
        axis=-1,
    ).astype(np.float32, copy=False)
    obs_hist_np = _flatten_single_obs_to_term_major_np(obs_93, obs_history)

    if raw_plan is not None:
        plan_t = {k: torch.as_tensor(v, device=device) for k, v in raw_plan.items()}
    else:
        p0_w = np.zeros((bsz, 3), dtype=np.float32)
        psi0_w = np.zeros((bsz,), dtype=np.float32)
        p1_w = obs_34_f[:, 14:17].copy()
        p1_w[:, 2] = 0.0
        psi1_w = np.arctan2(obs_34_f[:, 18], obs_34_f[:, 17]).astype(np.float32)
        # Nominal alternating step-2 chained from u_1.
        sign_y2 = np.where(mode_i == _MODE_LEFT_SWING, -1.0, 1.0).astype(np.float32)
        c1, s1 = np.cos(psi1_w), np.sin(psi1_w)
        lat2 = sign_y2 * np.float32(_DEFAULT_STANCE_WIDTH)
        is_ds = mode_i == _MODE_DS_STOP
        p2_w = np.stack(
            [
                np.where(is_ds, p0_w[:, 0], p1_w[:, 0] - s1 * lat2),
                np.where(is_ds, p0_w[:, 1], p1_w[:, 1] + c1 * lat2),
                np.zeros((bsz,), dtype=np.float32),
            ],
            axis=-1,
        ).astype(np.float32)
        psi2_w = np.where(is_ds, psi0_w, psi1_w).astype(np.float32)
        t2_f = np.full((bsz,), _DEFAULT_STEP_T_NOM, dtype=np.float32)
        plan_t = {
            "mode": torch.from_numpy(mode_i).to(device=device, dtype=torch.long),
            "p0_w": torch.from_numpy(p0_w).to(device=device),
            "psi0_w": torch.from_numpy(psi0_w).to(device=device),
            "p1_w": torch.from_numpy(p1_w).to(device=device),
            "psi1_w": torch.from_numpy(psi1_w).to(device=device),
            "p2_w": torch.from_numpy(p2_w).to(device=device),
            "psi2_w": torch.from_numpy(psi2_w).to(device=device),
            "phi": torch.from_numpy(phi_f).to(device=device),
            "t1_dur": torch.from_numpy(t1_f).to(device=device),
            "t2_dur": torch.from_numpy(t2_f).to(device=device),
            "stop_flag_1": torch.from_numpy(stop1_f).to(device=device),
            "stop_flag_2": torch.from_numpy(stop1_f.copy()).to(device=device),
            "ds_hold_rem": torch.full(
                (bsz,), _DEFAULT_DS_HOLD_S, device=device, dtype=torch.float32
            ),
            "retarget_done": torch.zeros((bsz,), device=device, dtype=torch.bool),
            "bout_type": torch.zeros((bsz,), device=device, dtype=torch.long),
            "bout_rem": torch.full((bsz,), 6, device=device, dtype=torch.long),
            "bout_cmd": torch.zeros((bsz, 4), device=device, dtype=torch.float32),
        }

    q_legs_t = torch.from_numpy(state_np[:, 7:19].copy()).to(device=device)
    dq_legs_t = torch.from_numpy(state_np[:, 42:54].copy()).to(device=device)
    prev_act_t = torch.from_numpy(prev_act_np).to(device=device)

    return RolloutStartBatch(
        obs_state=torch.from_numpy(obs_packed).to(device=device),
        path_waypoints=torch.from_numpy(path_f).to(device=device),
        obs_tubes=torch.from_numpy(tubes_f).to(device=device),
        state=torch.from_numpy(state_np).to(device=device),
        xi=torch.from_numpy(xi_np).to(device=device),
        e_step_priv=torch.from_numpy(e_priv_np).to(device=device),
        obs_hist=torch.from_numpy(obs_hist_np).to(device=device),
        prev_action=prev_act_t,
        plan=plan_t,
        prev_prev_action=prev_act_t.clone(),
        xi_hat=torch.from_numpy(xi_c_f).to(device=device),
        q_legs=q_legs_t,
        dq_legs=dq_legs_t,
        active_u1_t_dur=torch.from_numpy(t1_f).to(device=device),
        active_stop_1=torch.from_numpy(stop1_f).to(device=device),
    )


# ---------------------------------------------------------------------------
# 1. Pure-NumPy / PyTorch Synthetic Start-Batch & Stub Rollout Backend
# ---------------------------------------------------------------------------


def generate_synthetic_start_batch(
    batch_size: int,
    *,
    seed: int = 0,
    use_contact_xi: bool = True,
    num_waypoints: int = _SAMPLER_DEFAULT_WAYPOINTS,
    num_obs_slots: int = _SAMPLER_DEFAULT_OBS_SLOTS,
    obs_history: int = _DEFAULT_OBS_HISTORY,
    device: str | torch.device = "cpu",
    q0_full: np.ndarray | None = None,
    stand_pelvis_z: float = _DEFAULT_STAND_PELVIS_Z,
    obstacle_prob: float = 0.55,
    difficulty: float = 0.75,
) -> RolloutStartBatch:
    """Generate a deterministic, realistic ``RolloutStartBatch`` with zero ``mjlab``/``mujoco``.

    Reuses the pure-NumPy 8-family SE(2) scenario generator
    :func:`supermimic.planner.path_label_adapter.sample_offline_scenario_np` biased slightly toward
    forward/arc/s-curve locomotion so short-step stub smoke training produces a strong forward
    progress & obstacle-clearance reward signal without stride collapse.
    """
    _ensure_repo_src_on_path()
    from supermimic.planner.path_label_adapter import sample_offline_scenario_np

    bsz = int(batch_size)
    if bsz < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    rng = np.random.default_rng(int(seed))

    # Cover all 8 canonical families while emphasizing moving trajectories for smoke signal.
    fam_weights = np.array([0.34, 0.22, 0.16, 0.06, 0.05, 0.05, 0.06, 0.06], dtype=np.float64)
    bucket_weights = np.array([0.35, 0.35, 0.15, 0.15], dtype=np.float64)

    obs_34 = np.empty((bsz, _SAMPLER_OBS_DIM_NO_XI), dtype=np.float32)
    xi_c = np.empty((bsz, _SAMPLER_CONTACT_XI_DIM), dtype=np.float32)
    path_wp = np.empty((bsz, int(num_waypoints), _SAMPLER_WAYPOINT_DIM), dtype=np.float32)
    obs_tubes = np.empty((bsz, int(num_obs_slots), _SAMPLER_OBS_TUBE_DIM), dtype=np.float32)
    mode = np.empty((bsz,), dtype=np.int64)
    phi = np.empty((bsz,), dtype=np.float32)
    active_t1 = np.empty((bsz,), dtype=np.float32)
    active_stop1 = np.empty((bsz,), dtype=np.float32)

    for i in range(bsz):
        sc = sample_offline_scenario_np(
            rng,
            family_weights=fam_weights,
            phase_bucket_weights=bucket_weights,
            num_waypoints=int(num_waypoints),
            num_obs_slots=int(num_obs_slots),
            obstacle_prob=float(obstacle_prob),
            blocking_obstacle_prob=0.45,
            dynamic_frac=0.35,
            difficulty=float(difficulty),
        )
        obs_34[i] = sc.obs_state
        xi_c[i] = sc.xi_contact
        path_wp[i] = sc.path_waypoints
        obs_tubes[i] = sc.obs_tubes
        mode[i] = sc.mode
        phi[i] = sc.phi
        active_t1[i] = sc.active_t1
        active_stop1[i] = sc.active_stop1

    return _build_start_batch_from_onboard_np(
        obs_34,
        xi_c,
        path_wp,
        obs_tubes,
        mode=mode,
        phi=phi,
        active_t1=active_t1,
        active_stop1=active_stop1,
        use_contact_xi=bool(use_contact_xi),
        obs_history=int(obs_history),
        device=device,
        q0_full=q0_full,
        stand_pelvis_z=float(stand_pelvis_z),
        rng=rng,
    )


def load_start_source(
    data_path: str | os.PathLike[str] | None,
    *,
    use_contact_xi: bool,
    num_waypoints: int,
    num_obs_slots: int,
    obs_history: int,
    device: str | torch.device,
    base_seed: int,
    q0_full: np.ndarray | None = None,
    stand_pelvis_z: float = _DEFAULT_STAND_PELVIS_Z,
) -> Callable[[int, int], RolloutStartBatch]:
    """Return a deterministic ``sample_batch(batch_size, step_idx) -> RolloutStartBatch`` callable.

    Supports:
      * ``None``: fast pure-NumPy synthetic SE(2) scenario generator (zero ``mjlab``).
      * ``.npz``: Stage 1 BC pseudo-label dataset (schema-v1 or minimal onboard arrays).
      * ``.pt``: saved ``RolloutStartBatch`` dict, ``StepOutcomeBuffer``, or raw replay dict.
    """
    if data_path is None:
        def _sample_synth(batch_size: int, step_idx: int) -> RolloutStartBatch:
            return generate_synthetic_start_batch(
                batch_size,
                seed=int(base_seed) + 1009 * int(step_idx),
                use_contact_xi=use_contact_xi,
                num_waypoints=num_waypoints,
                num_obs_slots=num_obs_slots,
                obs_history=obs_history,
                device=device,
                q0_full=q0_full,
                stand_pelvis_z=stand_pelvis_z,
            )

        return _sample_synth

    src = Path(data_path)
    if not src.is_file():
        raise FileNotFoundError(f"Start-state data file not found: {src}")

    suffix = src.suffix.lower()
    if suffix == ".npz":
        _ensure_repo_src_on_path()
        from supermimic.planner.footstep_sampler_np import (
            SAMPLER_EMODE_SLICE,
            SAMPLER_TIMING_SLICE,
            infer_mode_from_emode_np,
            infer_phi_from_timing_np,
        )

        with np.load(str(src), allow_pickle=False) as npz:
            for req in ("obs_state", "path_waypoints", "obs_tubes"):
                if req not in npz:
                    raise ValueError(f"Dataset {src} missing required key {req!r}.")
            obs_raw = np.array(npz["obs_state"], dtype=np.float32, copy=True)
            path_all = np.array(npz["path_waypoints"], dtype=np.float32, copy=True)
            tubes_all = np.array(npz["obs_tubes"], dtype=np.float32, copy=True)
            n_rows = int(obs_raw.shape[0])
            if n_rows < 1:
                raise ValueError(f"Dataset {src} contains 0 samples.")
            if obs_raw.ndim != 2 or obs_raw.shape[1] not in (
                _SAMPLER_OBS_DIM_NO_XI,
                _SAMPLER_OBS_DIM_WITH_XI,
            ):
                raise ValueError(
                    f"Dataset {src} obs_state expected (N, 34|40), got {obs_raw.shape}."
                )
            if path_all.shape[1:] != (num_waypoints, _SAMPLER_WAYPOINT_DIM):
                raise ValueError(
                    f"Dataset {src} path_waypoints trailing shape {path_all.shape[1:]} != "
                    f"{(num_waypoints, _SAMPLER_WAYPOINT_DIM)}."
                )
            if tubes_all.shape[1:] != (num_obs_slots, _SAMPLER_OBS_TUBE_DIM):
                raise ValueError(
                    f"Dataset {src} obs_tubes trailing shape {tubes_all.shape[1:]} != "
                    f"{(num_obs_slots, _SAMPLER_OBS_TUBE_DIM)}."
                )
            obs_34_all = obs_raw[:, :_SAMPLER_OBS_DIM_NO_XI]
            if "xi_contact" in npz:
                xi_c_all = np.array(npz["xi_contact"], dtype=np.float32, copy=True)
            elif obs_raw.shape[1] == _SAMPLER_OBS_DIM_WITH_XI:
                xi_c_all = obs_raw[:, _SAMPLER_OBS_DIM_NO_XI:_SAMPLER_OBS_DIM_WITH_XI]
            else:
                xi_c_all = np.zeros((n_rows, _SAMPLER_CONTACT_XI_DIM), dtype=np.float32)

            mode_all = (
                np.array(npz["mode"], dtype=np.int64, copy=True)
                if "mode" in npz
                else infer_mode_from_emode_np(obs_34_all[:, SAMPLER_EMODE_SLICE]).astype(np.int64)
            )
            phi_all = (
                np.array(npz["phi"], dtype=np.float32, copy=True)
                if "phi" in npz
                else infer_phi_from_timing_np(obs_34_all[:, SAMPLER_TIMING_SLICE]).astype(
                    np.float32
                )
            )
            if "active_t1" in npz:
                t1_all = np.array(npz["active_t1"], dtype=np.float32, copy=True)
            else:
                denom = np.maximum(1.0 - phi_all.astype(np.float64), 1.0e-6)
                t1_all = np.clip(obs_34_all[:, 5].astype(np.float64) / denom, 0.30, 0.54).astype(
                    np.float32
                )
            s1_all = (
                np.array(npz["active_stop1"], dtype=np.float32, copy=True)
                if "active_stop1" in npz
                else (mode_all == _MODE_DS_STOP).astype(np.float32)
            )

        def _sample_npz(batch_size: int, step_idx: int) -> RolloutStartBatch:
            rng = np.random.default_rng(int(base_seed) + 1009 * int(step_idx))
            replace = int(batch_size) > n_rows
            idx = rng.choice(n_rows, size=int(batch_size), replace=replace)
            return _build_start_batch_from_onboard_np(
                obs_34_all[idx],
                xi_c_all[idx],
                path_all[idx],
                tubes_all[idx],
                mode=mode_all[idx],
                phi=phi_all[idx],
                active_t1=t1_all[idx],
                active_stop1=s1_all[idx],
                use_contact_xi=use_contact_xi,
                obs_history=obs_history,
                device=device,
                q0_full=q0_full,
                stand_pelvis_z=stand_pelvis_z,
                rng=rng,
            )

        return _sample_npz

    if suffix in (".pt", ".pth"):
        import torch

        from supermimic.imagination.sampler_rl_trainer import RolloutStartBatch

        raw = torch.load(os.fspath(src), map_location="cpu", weights_only=False)
        if not isinstance(raw, Mapping):
            raise TypeError(f"Expected mapping in {src}, got {type(raw).__name__}.")

        # Case A: Full RolloutStartBatch dictionary.
        sb_keys = {
            "obs_state",
            "path_waypoints",
            "obs_tubes",
            "state",
            "xi",
            "e_step_priv",
            "obs_hist",
            "prev_action",
            "plan",
        }
        if sb_keys <= set(raw.keys()):
            full_sb = RolloutStartBatch.from_mapping(raw)
            n_rows = full_sb.batch_size
            if n_rows < 1:
                raise ValueError(f"Start batch file {src} is empty.")

            def _sample_sb(batch_size: int, step_idx: int) -> RolloutStartBatch:
                rng = np.random.default_rng(int(base_seed) + 1009 * int(step_idx))
                idx = torch.as_tensor(
                    rng.choice(n_rows, size=int(batch_size), replace=int(batch_size) > n_rows),
                    dtype=torch.long,
                )
                return full_sb.slice(idx).to(device)

            return _sample_sb

        # Case B: ReplayBuffer / StepOutcomeBuffer dict containing 71-D states or 71-D queries.
        inner: Mapping[str, Any] = (
            raw["buffer"] if isinstance(raw.get("buffer"), Mapping) else raw
        )
        state_arr: np.ndarray | None = None
        xi_arr: np.ndarray | None = None
        for sk in ("states", "state", "s"):
            val = inner.get(sk)
            if isinstance(val, torch.Tensor) and val.ndim >= 2 and val.shape[-1] == _STATE_DIM:
                state_arr = val.detach().cpu().reshape(-1, _STATE_DIM).numpy().astype(np.float32)
                break
        for xk in ("xi", "xis", "sim_context"):
            val = inner.get(xk)
            if isinstance(val, torch.Tensor) and val.ndim >= 2 and val.shape[-1] == _XI_DIM:
                xi_arr = val.detach().cpu().reshape(-1, _XI_DIM).numpy().astype(np.float32)
                break
        if state_arr is None:
            raise ValueError(
                f"Unsupported .pt start-state file {src}: expected RolloutStartBatch keys or "
                f"71-D 'state'/'states' tensor; got keys {sorted(inner.keys())[:16]}."
            )
        valid_mask = np.isfinite(state_arr).all(axis=-1) & (state_arr[:, 2] > 0.35)
        if np.any(valid_mask):
            state_arr = state_arr[valid_mask]
            if xi_arr is not None and xi_arr.shape[0] == valid_mask.shape[0]:
                xi_arr = xi_arr[valid_mask]
        n_rows = int(state_arr.shape[0])
        if n_rows < 1:
            raise ValueError(f"Replay file {src} contains zero valid upright states.")

        def _sample_replay(batch_size: int, step_idx: int) -> RolloutStartBatch:
            seed_i = int(base_seed) + 1009 * int(step_idx)
            rng = np.random.default_rng(seed_i)
            idx = rng.choice(n_rows, size=int(batch_size), replace=int(batch_size) > n_rows)
            sb = generate_synthetic_start_batch(
                batch_size,
                seed=seed_i,
                use_contact_xi=use_contact_xi,
                num_waypoints=num_waypoints,
                num_obs_slots=num_obs_slots,
                obs_history=obs_history,
                device=device,
                q0_full=q0_full,
                stand_pelvis_z=stand_pelvis_z,
            )
            st_sub = torch.from_numpy(state_arr[idx].copy()).to(device=device)
            sb.state = st_sub
            sb.q_legs = st_sub[:, 7:19].clone()
            sb.dq_legs = st_sub[:, 42:54].clone()
            if xi_arr is not None and xi_arr.shape[0] == n_rows:
                xi_sub = torch.from_numpy(xi_arr[idx].copy()).to(device=device)
                sb.xi = xi_sub
            return sb

        return _sample_replay

    raise ValueError(
        f"Unsupported --data extension {src.suffix!r} for {src}; expected '.npz' or '.pt'."
    )


def make_stub_rollout_backend(
    *,
    gamma: float = 0.99,
    dt: float = _DEFAULT_STEP_DT,
    noise_std: float = 0.0,
    seed: int = 0,
) -> RolloutBackend:
    """Create a deterministic, CPU-fast synthetic :class:`RolloutBackend` (zero ``mjlab``).

    Returns strongly correlate with forward path progress, small lateral/yaw tracking error,
    safe non-collapsing stride, contact friction margin (via ``xi[:, 0:2]``), and obstacle-tube
    clearance (strictly ``torch.where``-scrubbed against ``nan/inf/±1e6`` in invalid slots).
    """
    _ensure_repo_src_on_path()
    import torch

    from supermimic.imagination.sampler_rl_trainer import (
        RolloutBackend,
        _coerce_plan_4step,
        _coerce_start_batch,
        _fill_default_rollout_schema,
    )
    from supermimic.planner.types import (
        G1_FOOT_COLLISION_RADIUS,
        G1_MIN_ANTI_CROSSOVER_Y,
        G1_NOMINAL_STANCE_WIDTH,
        G1_UPPER_BODY_RADIUS,
        MODE_DS_STOP,
        MODE_LEFT_SWING,
    )
    from supermimic.policy.footstep_planner_net import infer_mode_from_emode_torch

    class _SyntheticStubRolloutBackend(RolloutBackend):
        def __init__(
            self,
            *,
            b_gamma: float,
            b_dt: float,
            b_noise_std: float,
            b_seed: int,
        ) -> None:
            self.gamma = float(b_gamma)
            self.dt = float(b_dt)
            self.noise_std = float(b_noise_std)
            self.seed = int(b_seed)
            self._call_count = 0

        @torch.no_grad()
        def evaluate(
            self,
            start_batch: Any,
            plan_4step: Any,
            *,
            horizon: int = 36,
        ) -> dict[str, Any]:
            h = int(horizon)
            if h < 1:
                raise ValueError(f"horizon must be >= 1, got {horizon}.")
            sb = _coerce_start_batch(start_batch)
            p4 = _coerce_plan_4step(plan_4step)

            dev = sb.obs_state.device
            dtype = torch.float32
            obs = sb.obs_state.to(device=dev, dtype=dtype)
            path = sb.path_waypoints.to(device=dev, dtype=dtype)
            tubes = sb.obs_tubes.to(device=dev, dtype=dtype)
            xi = sb.xi.to(device=dev, dtype=dtype)
            steps = p4.steps_4.to(device=dev, dtype=dtype)  # (B, K, 4)
            stop_4 = p4.stop_4.to(device=dev, dtype=dtype)  # (B, K)
            fs_left = p4.first_swing_is_left.to(device=dev)
            fs_left_b = fs_left.to(dtype=torch.bool) if fs_left.dtype == torch.bool else (
                fs_left > 0.5
            )

            bsz, k_len, _ = steps.shape
            mode = infer_mode_from_emode_torch(obs[:, 0:3])
            is_ds = mode == MODE_DS_STOP

            # Match M2 M1 right-foot effective stance anchor when exiting DS-stop with left swing.
            ds_exit_left = is_ds & fs_left_b
            px = torch.where(ds_exit_left, obs[:, 6], torch.zeros((bsz,), device=dev, dtype=dtype))
            py = torch.where(ds_exit_left, obs[:, 7], torch.zeros((bsz,), device=dev, dtype=dtype))
            psi = torch.where(
                ds_exit_left,
                torch.atan2(obs[:, 10], obs[:, 9]),
                torch.zeros((bsz,), device=dev, dtype=dtype),
            )
            start_mid_x = obs[:, 19]
            start_mid_y = obs[:, 20]

            # Valid obstacle tubes scrubbed with torch.where before any arithmetic.
            v_raw = tubes[:, :, 6]
            t_valid = torch.isfinite(v_raw) & (v_raw > 0.5)
            t_feat = torch.where(
                t_valid.unsqueeze(-1),
                torch.nan_to_num(tubes[:, :, :6], nan=0.0, posinf=0.0, neginf=0.0),
                torch.zeros_like(tubes[:, :, :6]),
            )

            # Determine active executed steps (stop_0=1 in DS-stop means stay stationary).
            prev_stop = torch.zeros((bsz,), device=dev, dtype=torch.bool)
            exec_masks: list[torch.Tensor] = []
            mid_xy_list: list[torch.Tensor] = []
            foot_xy_list: list[torch.Tensor] = []
            yaw_list: list[torch.Tensor] = []
            stride_list: list[torch.Tensor] = []
            t_acc = torch.zeros((bsz,), device=dev, dtype=dtype)
            obs_pen_sum = torch.zeros((bsz,), device=dev, dtype=dtype)
            kin_pen_sum = torch.zeros((bsz,), device=dev, dtype=dtype)
            dur_pen_sum = torch.zeros((bsz,), device=dev, dtype=dtype)

            for k in range(k_len):
                sk = stop_4[:, k] > 0.5
                if k == 0:
                    exec_k = ~(is_ds & sk)
                else:
                    exec_k = ~prev_stop
                ef = exec_k.to(dtype=dtype)
                dx_k = steps[:, k, 0]
                dy_k = steps[:, k, 1]
                dpsi_k = steps[:, k, 2]
                tk = steps[:, k, 3].clamp(0.25, 0.65)

                cp, sp = torch.cos(psi), torch.sin(psi)
                nx = px + cp * dx_k - sp * dy_k
                ny = py + sp * dx_k + cp * dy_k
                npsi = psi + dpsi_k

                mx = 0.5 * (px + nx)
                my = 0.5 * (py + ny)
                stride_k = torch.sqrt(
                    dx_k * dx_k + (dy_k.abs() - G1_NOMINAL_STANCE_WIDTH) ** 2 + 1.0e-8
                )

                # Kinematic smoothness & clearance penalties.
                ac_viol = torch.relu(G1_MIN_ANTI_CROSSOVER_Y + 0.015 - dy_k.abs())
                fwd_excess = torch.relu(dx_k - 0.36) + torch.relu(-dx_k - 0.22)
                yaw_excess = torch.relu(dpsi_k.abs() - 0.32)
                kin_pen_sum = kin_pen_sum + ef * (
                    12.0 * ac_viol + 6.0 * fwd_excess + 3.0 * yaw_excess
                )
                dur_pen_sum = dur_pen_sum + ef * ((tk - _DEFAULT_STEP_T_NOM) ** 2)

                # Dynamic obstacle tube clearance penalty at predicted touchdown time.
                t_acc = t_acc + ef * tk
                if tubes.shape[1] > 0:
                    ocx = t_feat[:, :, 0] + t_feat[:, :, 2] * t_acc.unsqueeze(1)
                    ocy = t_feat[:, :, 1] + t_feat[:, :, 3] * t_acc.unsqueeze(1)
                    orad = t_feat[:, :, 4] + t_feat[:, :, 5] * t_acc.unsqueeze(1)
                    d_foot = torch.sqrt(
                        (nx.unsqueeze(1) - ocx) ** 2 + (ny.unsqueeze(1) - ocy) ** 2 + 1.0e-8
                    )
                    d_body = torch.sqrt(
                        (mx.unsqueeze(1) - ocx) ** 2 + (my.unsqueeze(1) - ocy) ** 2 + 1.0e-8
                    )
                    p_foot = torch.relu(orad + G1_FOOT_COLLISION_RADIUS + 0.06 - d_foot)
                    p_body = torch.relu(orad + G1_UPPER_BODY_RADIUS + 0.05 - d_body)
                    p_slot = torch.where(t_valid, p_foot + 0.7 * p_body, torch.zeros_like(p_foot))
                    obs_pen_sum = obs_pen_sum + ef * p_slot.sum(dim=-1)

                exec_masks.append(ef)
                mid_xy_list.append(torch.stack([mx, my], dim=-1))
                foot_xy_list.append(torch.stack([nx, ny], dim=-1))
                yaw_list.append(npsi)
                stride_list.append(stride_k)

                px = torch.where(exec_k, nx, px)
                py = torch.where(exec_k, ny, py)
                psi = torch.where(exec_k, npsi, psi)
                prev_stop = prev_stop | sk

            exec_stack = torch.stack(exec_masks, dim=1)  # (B, K)
            exec_cnt = exec_stack.sum(dim=1)
            mid_xy = torch.stack(mid_xy_list, dim=1)  # (B, K, 2)
            yaw_k = torch.stack(yaw_list, dim=1)  # (B, K)
            stride_k_all = torch.stack(stride_list, dim=1)  # (B, K)

            # Path tangent & progress alignment (handles straight, arc, s-curve, strafe, backward).
            wp_xy = path[:, :, 0:2]  # (B, N, 2)
            wp_cos = path[:, :, 2]
            wp_sin = path[:, :, 3]
            wp_vref = path[:, :, 4].clamp_min(0.0)
            wp_term = path[:, :, 5] > 0.5

            # Nearest waypoint for each step midpoint -> lateral & heading error.
            d2 = ((mid_xy.unsqueeze(2) - wp_xy.unsqueeze(1)) ** 2).sum(dim=-1)  # (B, K, N)
            nn_idx = d2.argmin(dim=-1)  # (B, K)
            nn_dist = torch.sqrt(d2.gather(2, nn_idx.unsqueeze(-1)).squeeze(-1) + 1.0e-8)
            nn_cos = wp_cos.gather(1, nn_idx)
            nn_sin = wp_sin.gather(1, nn_idx)
            yaw_err_k = 1.0 - (torch.cos(yaw_k) * nn_cos + torch.sin(yaw_k) * nn_sin)

            # Projected displacement along local path vector from wp[0] -> wp[-1].
            path_vec = wp_xy[:, -1, :] - wp_xy[:, 0, :]
            path_len = path_vec.norm(dim=-1, keepdim=True).clamp_min(1.0e-4)
            path_dir = path_vec / path_len
            last_idx = (exec_cnt.clamp_min(1.0).to(dtype=torch.long) - 1).clamp(0, k_len - 1)
            end_mid = mid_xy.gather(1, last_idx.view(bsz, 1, 1).expand(bsz, 1, 2)).squeeze(1)
            start_mid = torch.stack([start_mid_x, start_mid_y], dim=-1)
            has_exec = exec_cnt > 0.5
            disp = torch.where(has_exec.unsqueeze(-1), end_mid - start_mid, torch.zeros_like(end_mid))
            prog_m = (disp * path_dir).sum(dim=-1)

            v_ref_mean = wp_vref[:, : max(1, min(6, wp_vref.shape[1]))].mean(dim=-1)
            wants_move = v_ref_mean > 0.10
            mean_lat = (nn_dist * exec_stack).sum(dim=-1) / exec_cnt.clamp_min(1.0)
            mean_yaw_err = (yaw_err_k * exec_stack).sum(dim=-1) / exec_cnt.clamp_min(1.0)
            mean_stride = (stride_k_all * exec_stack).sum(dim=-1) / exec_cnt.clamp_min(1.0)
            first_step_dx = steps[:, 0, 0]

            # Contact friction modulation from privileged xi[:, 0:2].
            mu_min = torch.minimum(xi[:, 0], xi[:, 1]).clamp(0.15, 1.5)
            slip_risk = torch.relu(mean_stride / mu_min - 0.38)

            # Strong, smooth candidate-discriminative per-tick reward.
            prog_score = torch.where(
                wants_move,
                4.2 * prog_m + 1.8 * first_step_dx * path_dir[:, 0] - 2.5 * torch.relu(0.12 - mean_stride),
                -2.0 * disp.norm(dim=-1) + 0.6 * (stop_4[:, 0] > 0.5).to(dtype=dtype),
            )
            term_near = wp_term.any(dim=-1) & (path_len.squeeze(-1) < 0.8)
            stop_bonus = torch.where(term_near, 1.0 * stop_4[:, -1], torch.zeros_like(prog_m))
            step_score = (
                1.0
                + prog_score
                + stop_bonus
                - 3.8 * mean_lat
                - 2.2 * mean_yaw_err
                - 4.5 * obs_pen_sum
                - 1.8 * kin_pen_sum
                - 1.5 * dur_pen_sum
                - 1.2 * slip_risk
            )

            # Discounted geometric sum factor (scaled so wm_return has realistic O(1..10) scale).
            disc_sum = (
                float(h)
                if abs(1.0 - self.gamma) < 1.0e-9
                else (1.0 - (self.gamma**h)) / (1.0 - self.gamma)
            )
            risk_logit = -3.6 + 2.4 * obs_pen_sum + 0.9 * kin_pen_sum + 2.0 * slip_risk
            fall_prob = torch.sigmoid(risk_logit).clamp(0.0, 0.95)
            surv_final = (1.0 - fall_prob).clamp(0.05, 1.0)
            surv_mean = 0.5 * (1.0 + surv_final)

            wm_return = (step_score * surv_mean * (disc_sum * 0.45)).to(dtype=dtype)
            v_h = (0.8 * step_score * surv_final).to(dtype=dtype)

            if self.noise_std > 0.0:
                gen = torch.Generator(device="cpu").manual_seed(
                    self.seed + 7919 * self._call_count
                )
                self._call_count += 1
                noise_w = (
                    torch.randn((bsz,), generator=gen, dtype=dtype).to(device=dev)
                    * self.noise_std
                )
                noise_v = (
                    torch.randn((bsz,), generator=gen, dtype=dtype).to(device=dev)
                    * (0.5 * self.noise_std)
                )
                wm_return = wm_return + noise_w
                v_h = v_h + noise_v

            disc_v_h = (self.gamma**h) * surv_final * v_h
            total_return = wm_return + disc_v_h

            # Touchdown / safety diagnostics.
            phi_0 = sb.plan["phi"].to(device=dev, dtype=dtype)
            t1_0 = sb.plan["t1_dur"].to(device=dev, dtype=dtype).clamp_min(0.30)
            horizon_s = float(h) * self.dt
            rem_s = (1.0 - phi_0) * t1_0
            has_td = has_exec & (horizon_s >= rem_s - 1.0e-6)
            td_count = torch.where(
                has_td,
                (1.0 + torch.floor((horizon_s - rem_s).clamp_min(0.0) / 0.40)).clamp(1.0, float(k_len)),
                torch.zeros((bsz,), device=dev, dtype=dtype),
            )
            e_land_xy = torch.where(
                has_td,
                (0.015 + 0.04 * kin_pen_sum.clamp(0.0, 2.0) + 0.05 * slip_risk).clamp(0.0, 0.4),
                torch.zeros((bsz,), device=dev, dtype=dtype),
            )
            e_land_yaw = torch.where(
                has_td,
                (0.02 + 0.05 * mean_yaw_err.clamp(0.0, 2.0)).clamp(0.0, 0.6),
                torch.zeros((bsz,), device=dev, dtype=dtype),
            )
            peak_tilt = (
                0.05 + 0.08 * slip_risk + 0.06 * kin_pen_sum.clamp(0.0, 3.0) + 0.12 * fall_prob
            ).clamp(0.0, 0.85)
            max_slip = (0.004 + 0.03 * slip_risk).clamp(0.0, 0.25)
            max_torque = (0.35 + 0.22 * mean_stride + 0.15 * kin_pen_sum.clamp(0.0, 2.0)).clamp(
                0.0, 1.5
            )
            e_dcm = (0.025 + 0.08 * mean_lat.clamp(0.0, 1.0)).clamp(0.0, 0.6)

            is_l_sw = mode == MODE_LEFT_SWING
            final_foot = foot_xy_list[0]
            sole_l = torch.where(is_l_sw.unsqueeze(-1), final_foot, torch.zeros_like(final_foot))
            sole_r = torch.where(is_l_sw.unsqueeze(-1), torch.zeros_like(final_foot), final_foot)
            final_state = sb.state.detach().clone()
            final_state[:, 0:2] = final_state[:, 0:2] + disp

            raw = {
                "wm_return": wm_return,
                "sim_return": wm_return,
                "return": wm_return,
                "survival_final": surv_final,
                "survival_mean": surv_mean,
                "v_h": v_h,
                "discounted_v_h": disc_v_h,
                "total_return": total_return,
                "rew_mean": wm_return / float(h),
                "fall_prob": fall_prob,
                "e_land_xy": e_land_xy,
                "e_land_yaw": e_land_yaw,
                "has_td": has_td,
                "touchdown_count": td_count,
                "peak_tilt_rad": peak_tilt,
                "max_slip": max_slip,
                "max_torque_ratio": max_torque,
                "e_dcm_mean": e_dcm,
                "e_dcm_td": torch.where(has_td, e_dcm, torch.zeros_like(e_dcm)),
                "final_queue_len": (exec_cnt - td_count).clamp_min(0.0).to(dtype=torch.int64),
                "final_state": final_state,
                "final_e_step_priv": sb.e_step_priv.detach(),
                "start_e_step_priv": sb.e_step_priv.detach(),
                "final_sole_l_xy": sole_l,
                "final_sole_r_xy": sole_r,
                "final_sole_l_yaw": torch.where(is_l_sw, yaw_k[:, 0], torch.zeros_like(psi)),
                "final_sole_r_yaw": torch.where(is_l_sw, torch.zeros_like(psi), yaw_k[:, 0]),
                "final_plan": {k: v.detach().clone() for k, v in sb.plan.items()},
            }
            return _fill_default_rollout_schema(raw, sb, horizon=h, gamma=self.gamma)

    return _SyntheticStubRolloutBackend(
        b_gamma=gamma, b_dt=dt, b_noise_std=noise_std, b_seed=seed
    )


# ---------------------------------------------------------------------------
# 2. Lazy Read-Only v3 Checkpoint Validation & Model / Env Reconstruction
# ---------------------------------------------------------------------------


def validate_policy_ckpt_readonly(
    ckpt_path: str | os.PathLike[str],
    *,
    strict_v3: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Load ``ckpt_path`` strictly read-only on CPU, compute SHA-256, and run v3 validation."""
    _ensure_repo_src_on_path()
    import torch

    from supermimic.imagination.sampler_rl_trainer import (
        compute_file_sha256,
        validate_v3_checkpoint,
    )

    src = Path(ckpt_path)
    if not src.is_file():
        raise FileNotFoundError(f"Policy checkpoint not found: {src}")
    sha = compute_file_sha256(src)
    ck = torch.load(os.fspath(src), map_location="cpu", weights_only=False)
    v3_info = validate_v3_checkpoint(ck, strict_v3=bool(strict_v3))
    v3_info["policy_ckpt_sha"] = sha
    return ck, v3_info, sha


def load_v3_models_from_checkpoint(
    ckpt_path: str | os.PathLike[str],
    *,
    device: str = "cpu",
    strict_v3: bool = True,
    load_wm: bool = True,
    load_heads: bool | None = None,
) -> dict[str, Any]:
    """Lazily reconstruct frozen v3 ``FootstepWalkPolicy``, ``WorldModel``, ``AnalyticHeads``,
    and EMA Twin ``target_critic`` strictly read-only from ``ckpt_path``.

    All ``mujoco`` / ``mjlab`` / ``supermimic.envs`` imports stay strictly inside this function
    so module import and ``--backend stub`` never touch MuJoCo.
    """
    _ensure_repo_src_on_path()
    import torch

    from supermimic.imagination.sampler_rl_trainer import freeze_module
    from supermimic.policy.nets import Critic, CriticCfg, FootstepWalkPolicy, PolicyCfg

    ck, v3_info, sha = validate_policy_ckpt_readonly(ckpt_path, strict_v3=strict_v3)
    cfg = ck.get("config") if isinstance(ck.get("config"), Mapping) else {}
    env_cfg = cfg.get("env") if isinstance(cfg.get("env"), Mapping) else {}
    pol_cfg_raw = dict(cfg.get("policy", {})) if isinstance(cfg.get("policy"), Mapping) else {}

    obs_history = int(pol_cfg_raw.get("history", env_cfg.get("obs_history", _DEFAULT_OBS_HISTORY)))
    stand_pelvis_z = float(env_cfg.get("stand_pelvis_z", _DEFAULT_STAND_PELVIS_Z))
    lock_waist = bool(env_cfg.get("lock_waist", False))

    # Reconstruct frozen FootstepWalkPolicy (17-D discrete g_step).
    pol_cfg_raw["footstep_walk"] = True
    pol_cfg_raw["omni_walk"] = False
    pol_cfg_raw["free_walk"] = False
    pol_cfg_raw.setdefault("history", obs_history)
    pol_cfg_raw.setdefault("goal_dim", 17)
    pol_cfg_raw.setdefault("cmd_dim", 17)
    valid_pfields = {f.name for f in dataclasses.fields(PolicyCfg)}
    pcfg = PolicyCfg(
        **{k: _to_tuples_recursive(v) for k, v in pol_cfg_raw.items() if k in valid_pfields}
    )
    policy = FootstepWalkPolicy(pcfg).to(device)
    policy.load_state_dict(ck["policy"], strict=True)
    freeze_module(policy)

    # Reconstruct frozen EMA Twin target_critic (213-D in v3).
    target_critic: Any = None
    tc_sd = ck.get("target_critic")
    if not isinstance(tc_sd, Mapping) and not strict_v3:
        tc_sd = ck.get("critic")
    if isinstance(tc_sd, Mapping):
        cri_cfg_raw = dict(cfg.get("critic", {})) if isinstance(cfg.get("critic"), Mapping) else {}
        cri_cfg_raw.setdefault("footstep_walk", True)
        cri_cfg_raw.setdefault("omni_walk", False)
        cri_cfg_raw.setdefault("free_walk", False)
        if not any(str(k).startswith("mlp2.") for k in tc_sd):
            cri_cfg_raw["twin"] = False
        valid_cfields = {f.name for f in dataclasses.fields(CriticCfg)}
        ccfg = CriticCfg(
            **{k: _to_tuples_recursive(v) for k, v in cri_cfg_raw.items() if k in valid_cfields}
        )
        target_critic = Critic(ccfg, pcfg=pcfg).to(device)
        target_critic.load_state_dict(tc_sd, strict=True)
        freeze_module(target_critic)

    wm: Any = None
    heads: Any = None
    state_spec: Any = None
    imag_step: Any = None
    pt_cfg = cfg.get("policy_trainer") if isinstance(cfg.get("policy_trainer"), Mapping) else {}
    raw_irm = pt_cfg.get("imag_reward_min", -0.25)
    imag_reward_min = -0.25 if raw_irm is None else float(raw_irm)
    q0_full_np: np.ndarray | None = None
    dt = _DEFAULT_STEP_DT
    want_heads = bool(load_wm) if load_heads is None else bool(load_heads or load_wm)

    if load_wm:
        if "wm" not in ck or not isinstance(ck["wm"], Mapping):
            raise ValueError(f"Checkpoint {ckpt_path} missing 'wm' state_dict required for WM.")
        if "world_model" not in cfg or not isinstance(cfg["world_model"], Mapping):
            raise ValueError(
                f"Checkpoint {ckpt_path} missing 'config.world_model' required to build WorldModel."
            )

    if want_heads:
        from supermimic.data.motion_convert import G1_JOINT_NAMES, load_g1_model
        from supermimic.deploy.export import constants_from_mjlab
        from supermimic.envs.mdp.rewards import TrackingRewardCfg, joint_torque_constants
        from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
        from supermimic.kinematics.g1_fk import G1Kinematics
        from supermimic.world_model.heads import AnalyticHeads
        from supermimic.world_model.state_spec import StateSpec, StateSpecCfg

        # Joint defaults & soft limits without spinning up a MuJoCo Warp env.
        c = constants_from_mjlab(list(G1_JOINT_NAMES))
        q0_full = torch.as_tensor(c["default_joint_pos"], dtype=torch.float32, device=device)
        if lock_waist:
            from supermimic.envs.lock_waist import LOCKED_JOINT_IDS

            q0_full[list(LOCKED_JOINT_IDS)] = 0.0
        q0_full_np = q0_full.detach().cpu().numpy().astype(np.float32, copy=True)

        g1_model = load_g1_model()
        jnt_rng = torch.as_tensor(g1_model.jnt_range[1:], dtype=torch.float32, device=device)
        mid, half = jnt_rng.mean(-1), 0.5 * (jnt_rng[:, 1] - jnt_rng[:, 0])
        soft_full = torch.stack([mid - 0.9 * half, mid + 0.9 * half], dim=-1)
        elbow_cap = env_cfg.get("elbow_soft_upper", 1.30)
        if elbow_cap is not None:
            ec = float(elbow_cap)
            soft_full[18, 1] = min(float(soft_full[18, 1].item()), ec)
            soft_full[25, 1] = min(float(soft_full[25, 1].item()), ec)

        # Reconstruct TrackingRewardCfg exactly from checkpoint reward_cfg when present.
        raw_rc = ck.get("reward_cfg")
        valid_rfields = {f.name for f in dataclasses.fields(TrackingRewardCfg)}
        if isinstance(raw_rc, Mapping):
            rc_kw = {
                k: _to_tuples_recursive(v) for k, v in raw_rc.items() if k in valid_rfields
            }
            rc_kw.setdefault("footstep_walk", True)
            rc_kw.setdefault("stand_pelvis_z", stand_pelvis_z)
            reward_cfg = TrackingRewardCfg(**rc_kw)
        else:
            reward_cfg = TrackingRewardCfg(footstep_walk=True, stand_pelvis_z=stand_pelvis_z)

        pd = None
        if float(getattr(reward_cfg, "w_joint_torque", 0.0)) != 0.0:
            jt_params = frozenset(inspect.signature(joint_torque_constants).parameters)
            jt_kw = {"unitree_hip_roll_effort": True} if "unitree_hip_roll_effort" in jt_params else {}
            jw = _to_tuples_recursive(env_cfg.get("joint_torque_jw", ()))
            jw_def = float(env_cfg.get("joint_torque_jw_default", 0.1))
            pd = joint_torque_constants(jw, jw_def, device, **jt_kw)

        fk = G1Kinematics(g1_model, device=device)
        heads = AnalyticHeads(
            fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft_full, q0_full, reward_cfg, pd=pd
        )

        wmc_raw = (
            dict(cfg["world_model"])
            if isinstance(cfg.get("world_model"), Mapping)
            else {}
        )
        ssc_raw = dict(wmc_raw.pop("state_spec", {}))
        valid_sfields = {f.name for f in dataclasses.fields(StateSpecCfg)}
        ss_kw = {k: _to_tuples_recursive(v) for k, v in ssc_raw.items() if k in valid_sfields}
        if not load_wm:
            ss_kw.setdefault("omni_walk", True)
        ss_cfg = StateSpecCfg(**ss_kw)
        dt = float(ss_cfg.dt)

        if load_wm:
            from supermimic.imagination.compiled import ImagStep
            from supermimic.world_model.world_model import WorldModel, WorldModelCfg

            valid_wfields = {f.name for f in dataclasses.fields(WorldModelCfg)}
            wm_cfg = WorldModelCfg(
                **{k: _to_tuples_recursive(v) for k, v in wmc_raw.items() if k in valid_wfields},
                state_spec=ss_cfg,
            )
            wm = WorldModel(wm_cfg, heads, device)
            wm.load_state_dict(ck["wm"], strict=True)
            freeze_module(wm)
            state_spec = wm.spec
            raw_td_thr = pt_cfg.get("footstep_td_miss_threshold")
            if raw_td_thr is None:
                raw_td_thr = pt_cfg.get("td_miss_threshold")
            raw_bc_h = pt_cfg.get("footstep_body_contact_min_height")
            if raw_bc_h is None:
                raw_bc_h = pt_cfg.get("body_contact_min_height")
            imag_step = ImagStep(
                wm,
                q0_full,
                compile_mode=None,
                footstep_walk=True,
                stand_pelvis_z=stand_pelvis_z,
                imag_reward_min=imag_reward_min,
                td_miss_threshold=0.30 if raw_td_thr is None else float(raw_td_thr),
                body_contact_min_height=0.12 if raw_bc_h is None else float(raw_bc_h),
            )
        else:
            state_spec = StateSpec(ss_cfg, device)

    # Free CPU checkpoint copy promptly after moving reconstructed modules to target device.
    cfg_copy = dict(cfg)
    del ck

    return {
        "wm": wm,
        "policy": policy,
        "heads": heads,
        "state_spec": state_spec,
        "imag_step": imag_step,
        "imag_reward_min": imag_reward_min,
        "target_critic": target_critic,
        "config": cfg_copy,
        "v3_info": v3_info,
        "policy_ckpt_sha": sha,
        "obs_history": obs_history,
        "stand_pelvis_z": stand_pelvis_z,
        "q0_full_np": q0_full_np,
        "dt": dt,
    }


def build_live_footstep_env(
    ck_cfg: Mapping[str, Any],
    *,
    num_envs: int,
    device: str,
    seed: int,
    ego_clutter: bool = False,
    domain_randomization: bool = False,
    obs_noise: bool = False,
    reset_noise: bool = False,
) -> Any:
    """Lazily build a live MuJoCo Warp ``footstep_walk`` ``ManagerBasedRlEnv``."""
    _ensure_repo_src_on_path()
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends

    from supermimic.envs import (
        SuperMimicEnvCfgArgs,
        apply_elbow_soft_upper_limit,
        make_default_footstep_walk_reward_cfg,
        make_env_cfg,
    )
    from supermimic.envs.tracking_env_cfg import keep_nominal_waist_roll_soft_limits

    ck_env = ck_cfg.get("env", {}) if isinstance(ck_cfg.get("env"), Mapping) else {}
    ck_pol = ck_cfg.get("policy", {}) if isinstance(ck_cfg.get("policy"), Mapping) else {}
    obs_hist = int(ck_pol.get("history", ck_env.get("obs_history", _DEFAULT_OBS_HISTORY)))
    lock_waist = bool(ck_env.get("lock_waist", False))
    locked_ids: tuple[int, ...] = ()
    if lock_waist:
        from supermimic.envs.lock_waist import LOCKED_JOINT_IDS

        locked_ids = tuple(LOCKED_JOINT_IDS)

    waist_kw: dict[str, Any] = {}
    if not lock_waist:
        wr = ck_env.get("waist_roll_range", 0.72)
        waist_kw = {
            "waist_coupling": bool(ck_env.get("waist_coupling", True)),
            "waist_coupling_k": float(ck_env.get("waist_coupling_k", 1.4)),
            "waist_coupling_c": float(ck_env.get("waist_coupling_c", 0.95)),
            "waist_roll_range": None if wr is None else float(wr),
            "waist_roll_model_soft_limits": bool(
                ck_env.get("waist_roll_model_soft_limits", False)
            ),
            "dr_waist_roll_damping": _opt_tuple2(ck_env.get("dr_waist_roll_damping", (0.0, 3.6))),
            "dr_waist_roll_friction": _opt_tuple2(
                ck_env.get("dr_waist_roll_friction", (0.0, 2.0))
            ),
        }

    dr_kw: dict[str, Any] = {}
    if domain_randomization:
        dr_kw = {
            "dr_kp_range": _opt_tuple2(ck_env.get("dr_kp_range", (0.85, 1.15))),
            "dr_torso_mass_add": _opt_tuple2(ck_env.get("dr_torso_mass_add", (0.0, 1.8))),
            "dr_action_delay_substeps": int(ck_env.get("dr_action_delay_substeps", 4)),
            "dr_knee_effort_scale": _opt_tuple2(ck_env.get("dr_knee_effort_scale", None)),
        }

    env_args = SuperMimicEnvCfgArgs(
        npz_files=[],
        num_envs=max(1, int(num_envs)),
        history_length=obs_hist,
        obs_history=obs_hist,
        episode_length_s=20.0,
        action_noise_std=0.0,
        obs_noise=bool(obs_noise),
        reset_noise=bool(reset_noise),
        domain_randomization=bool(domain_randomization),
        replay_capacity=4,
        record_transitions=False,
        seed=int(seed),
        lock_waist=lock_waist,
        lock_waist_refs=str(ck_env.get("lock_waist_refs", "feasible")),
        locked_action_weight=float(ck_env.get("locked_action_weight", -0.1)),
        rough_flat=bool(ck_env.get("rough_flat", True)),
        max_roughness_m=float(ck_env.get("max_roughness_m", 0.008)),
        stand_pelvis_z=float(ck_env.get("stand_pelvis_z", _DEFAULT_STAND_PELVIS_Z)),
        elbow_soft_upper=float(ck_env.get("elbow_soft_upper", 1.30)),
        tilt_hinge_weight=float(ck_env.get("tilt_hinge_weight", -20.0)),
        tilt_hinge_knee=float(ck_env.get("tilt_hinge_knee", 0.21)),
        joint_torque_weight=float(ck_env.get("joint_torque_weight", -0.02)),
        joint_vel_hinge_weight=float(ck_env.get("joint_vel_hinge_weight", -0.05)),
        joint_vel_hinge_thr=float(ck_env.get("joint_vel_hinge_thr", 12.0)),
        unitree_hip_roll_effort=True,
        footstep_walk=True,
        **dr_kw,
        **waist_kw,
    )
    env_args.footstep_walk_reward_cfg = make_default_footstep_walk_reward_cfg(env_args, locked_ids)
    env_cfg = make_env_cfg(env_args)
    if ego_clutter:
        from supermimic.envs.ego_clutter_generator import add_collision_slots

        previous_editor = env_cfg.scene.spec_fn

        def edit_spec(spec):
            if previous_editor is not None:
                previous_editor(spec)
            add_collision_slots(spec)

        env_cfg.scene.spec_fn = edit_spec
        env_cfg.events.pop("random_velocity_impulse", None)
    configure_torch_backends()
    env = ManagerBasedRlEnv(env_cfg, device=device)
    if env_args.waist_roll_range is not None and not env_args.waist_roll_model_soft_limits:
        keep_nominal_waist_roll_soft_limits(env)
    apply_elbow_soft_upper_limit(env, env_args.elbow_soft_upper)
    env.reset()
    return env


def _load_validated_landability_head(
    landability_ckpt: str | None,
    *,
    no_landability: bool,
    expected_policy_ckpt_sha: str | None,
    require_sha_match: bool,
    device: str,
) -> tuple[Any | None, dict[str, Any] | None, str]:
    """Optionally validate and load a frozen pure ``real_sim`` ``LandabilityHead``."""
    if no_landability or landability_ckpt is None:
        return None, None, ""
    _ensure_repo_src_on_path()
    from supermimic.imagination.sampler_rl_trainer import (
        freeze_module,
        validate_landability_checkpoint,
    )
    from supermimic.world_model.landability import LandabilityHead

    info = validate_landability_checkpoint(
        landability_ckpt,
        expected_policy_ckpt_sha=expected_policy_ckpt_sha if expected_policy_ckpt_sha else None,
        require_sha_match=bool(require_sha_match),
    )
    head = LandabilityHead.from_checkpoint(landability_ckpt, map_location=device)
    freeze_module(head)
    land_sha = str(info.get("landability_ckpt_sha") or "")
    return head, info, land_sha


def _snapshot_backend_frozen(backend: Any) -> dict[str, dict[str, str]]:
    """Capture SHA-256 checksums for all frozen modules attached to a rollout backend."""
    if hasattr(backend, "snapshot_checksums") and callable(backend.snapshot_checksums):
        return dict(backend.snapshot_checksums())
    mods = getattr(backend, "_frozen_modules", None)
    if not mods:
        return {}
    from supermimic.imagination.sampler_rl_trainer import snapshot_module_checksums

    return {str(name): snapshot_module_checksums(mod) for name, mod in mods}


def _verify_backend_frozen(
    backend: Any,
    snapshots: Mapping[str, Mapping[str, str]],
) -> list[str]:
    """Verify every frozen module on ``backend`` is bit-exact unchanged vs ``snapshots``."""
    if not snapshots:
        return []
    if hasattr(backend, "verify_unchanged") and callable(backend.verify_unchanged):
        backend.verify_unchanged(snapshots, raise_on_diff=True)
        return sorted(snapshots.keys())
    mods = getattr(backend, "_frozen_modules", None)
    if not mods:
        return []
    from supermimic.imagination.sampler_rl_trainer import verify_module_unchanged

    checked: list[str] = []
    for name, mod in mods:
        if name in snapshots:
            verify_module_unchanged(mod, snapshots[name], name=f"backend.{name}", raise_on_diff=True)
            checked.append(str(name))
    return sorted(checked)


# ---------------------------------------------------------------------------
# 3. Export (Reuses M2 footstep_planner_net directly) & Joint CPU Benchmark
# ---------------------------------------------------------------------------


def _make_default_landability_np(seed: int = 0) -> NumpyLandabilityHead:
    """Build a fresh default in-memory ``(128, 128) silu`` ``NumpyLandabilityHead`` (zero torch)."""
    _ensure_repo_src_on_path()
    from supermimic.planner.landability_np import (
        LANDABILITY_INPUT_DIM,
        LANDABILITY_OUTPUT_DIM,
        NumpyLandabilityHead,
    )

    rng = np.random.default_rng(int(seed))
    dims = (LANDABILITY_INPUT_DIM, 128, 128, LANDABILITY_OUTPUT_DIM)
    weights: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    for d_in, d_out in itertools.pairwise(dims):
        scale = math.sqrt(2.0 / float(d_in))
        weights.append((rng.standard_normal((d_out, d_in)) * scale).astype(np.float32))
        biases.append(np.zeros((d_out,), dtype=np.float32))
    return NumpyLandabilityHead(
        weights=weights,
        biases=biases,
        obs_mean=np.zeros((LANDABILITY_INPUT_DIM,), dtype=np.float32),
        obs_std=np.ones((LANDABILITY_INPUT_DIM,), dtype=np.float32),
        temperature=1.0,
        activation="silu",
        softplus_beta=1.0,
    )


def _summarize_ns_ms(samples_ns: np.ndarray) -> dict[str, float]:
    ms = samples_ns.astype(np.float64) * 1.0e-6
    return {
        "med_ms": float(np.median(ms)),
        "p99_ms": float(np.percentile(ms, 99.0)),
        "mean_ms": float(np.mean(ms)),
    }


def benchmark_joint_cpu_latency(
    sampler_np: NumpyFootstepSampler,
    *,
    landability_np: NumpyLandabilityHead | None = None,
    landability_source: str = "synthetic_default",
    iters: int = 200,
    warmup: int = 50,
    num_obstacles: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Benchmark pure-NumPy ``Sampler B=1 predict+post + NumpyLandabilityHead B=3`` CPU latency."""
    _ensure_repo_src_on_path()
    from supermimic.planner.footstep_sampler_np import extract_landability_obs_core_np
    from supermimic.planner.landability_np import LANDABILITY_INPUT_DIM

    n_iter = max(1, int(iters))
    n_warm = max(0, int(warmup))
    n_obs = max(0, min(int(num_obstacles), int(sampler_np.num_obs_slots)))
    rng = np.random.default_rng(int(seed))

    land_head = (
        _make_default_landability_np(seed=int(seed) + 1009)
        if landability_np is None
        else landability_np
    )

    obs = np.zeros((1, int(sampler_np.obs_dim)), dtype=np.float32)
    obs[0, _MODE_LEFT_SWING] = 1.0
    phi0 = 0.25
    obs[0, 3] = math.sin(math.pi * phi0)
    obs[0, 4] = math.cos(math.pi * phi0)
    obs[0, 5] = (1.0 - phi0) * _DEFAULT_STEP_T_NOM
    obs[0, 6:14] = (rng.standard_normal(8) * 0.1).astype(np.float32)
    obs[0, 14:19] = np.asarray([0.20, _DEFAULT_STANCE_WIDTH, 0.0, 1.0, 0.0], dtype=np.float32)
    obs[0, 19:24] = np.asarray(
        [0.05, 0.5 * _DEFAULT_STANCE_WIDTH, _DEFAULT_STAND_PELVIS_Z, 1.0, 0.0], dtype=np.float32
    )
    obs[0, 24:28] = (rng.standard_normal(4) * 0.12).astype(np.float32)
    obs[0, 28:31] = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
    obs[0, 31:34] = (rng.standard_normal(3) * 0.05).astype(np.float32)
    if sampler_np.use_contact_xi:
        obs[0, 34:40] = rng.uniform(-0.5, 0.5, size=6).astype(np.float32)

    path = (
        rng.standard_normal((1, int(sampler_np.num_waypoints), _SAMPLER_WAYPOINT_DIM)) * 0.5
    ).astype(np.float32)
    tubes = np.zeros((1, int(sampler_np.num_obs_slots), _SAMPLER_OBS_TUBE_DIM), dtype=np.float32)
    if n_obs > 0:
        tubes[0, :n_obs, :6] = (rng.standard_normal((n_obs, 6)) * 0.5).astype(np.float32)
        tubes[0, :n_obs, 4] = np.abs(tubes[0, :n_obs, 4]) + 0.25
        tubes[0, :n_obs, 5] = np.abs(tubes[0, :n_obs, 5]) * 0.1
        tubes[0, :n_obs, 6] = 1.0

    m_modes = int(sampler_np.num_modes)
    has_u2 = int(sampler_np.horizon_steps) >= 2
    land_x = np.zeros((m_modes, LANDABILITY_INPUT_DIM), dtype=np.float32)
    land_x[:, :29] = extract_landability_obs_core_np(obs[0])
    if sampler_np.use_contact_xi:
        land_x[:, 53:59] = obs[0, 34:40]
    land_x[:, 70] = 1.0 if has_u2 else 0.0

    def _fill_queries(dec: Any) -> None:
        land_x[:, 59:65] = dec.steps_se2[0, :, 0, :]
        if has_u2:
            land_x[:, 65:69] = dec.steps_se2[0, :, 1, :4]
            land_x[:, 69] = dec.steps_se2[0, :, 1, 5]
        else:
            land_x[:, 65:69] = 0.0
            land_x[:, 69] = 1.0

    def _time_loop(fn: Callable[[], Any]) -> np.ndarray:
        for _ in range(n_warm):
            fn()
        buf = np.empty(n_iter, dtype=np.int64)
        for i in range(n_iter):
            t0 = time.perf_counter_ns()
            fn()
            buf[i] = time.perf_counter_ns() - t0
        return buf

    def _run_bench() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_raw = _time_loop(lambda: sampler_np.forward_raw(obs, path, tubes))
        dec_last = sampler_np.predict(obs, path, tubes)
        t_pred = _time_loop(lambda: sampler_np.predict(obs, path, tubes))
        _fill_queries(dec_last)
        t_land = _time_loop(lambda: land_head.predict(land_x))

        def _joint() -> Any:
            dec = sampler_np.predict(obs, path, tubes)
            _fill_queries(dec)
            return land_head.predict(land_x)

        t_joint = _time_loop(_joint)
        return t_raw, t_pred, t_land, t_joint

    # Pin BLAS/OpenMP pools to 1 thread when threadpoolctl is available.
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import-not-found]
    except ImportError:
        t_raw, t_pred, t_land, t_joint = _run_bench()
        threadpool_limited = False
    else:
        with threadpool_limits(limits=1):
            t_raw, t_pred, t_land, t_joint = _run_bench()
        threadpool_limited = True

    raw_stats = _summarize_ns_ms(t_raw)
    pred_stats = _summarize_ns_ms(t_pred)
    land_stats = _summarize_ns_ms(t_land)
    joint_stats = _summarize_ns_ms(t_joint)

    thread_env = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    single_thread_env = all(v == "1" for v in thread_env.values())

    return {
        "med_ms": float(joint_stats["med_ms"]),
        "p99_ms": float(joint_stats["p99_ms"]),
        "mean_ms": float(joint_stats["mean_ms"]),
        "pass_hard_1_5ms": bool(joint_stats["med_ms"] < _GATE_LATENCY_HARD_MS),
        "pass_stretch_0_85ms": bool(joint_stats["med_ms"] < _GATE_LATENCY_STRETCH_MS),
        "sampler_raw_b1_ms": raw_stats,
        "sampler_predict_b1_ms": pred_stats,
        "landability_b3_ms": land_stats,
        "joint_predict_plus_landability_b3_ms": joint_stats,
        "landability_source": landability_source,
        "iters": n_iter,
        "warmup": n_warm,
        "num_obstacles": n_obs,
        "num_modes": m_modes,
        "thread_env": thread_env,
        "single_thread_env": bool(single_thread_env or threadpool_limited),
        "threadpool_limited": threadpool_limited,
    }


def _extract_ckpt_provenance(payload: Mapping[str, Any]) -> dict[str, Any]:
    extra = payload.get("extra") if isinstance(payload.get("extra"), Mapping) else {}
    return {
        "stage": str(extra.get("stage", "stage2_rl" if "rl_schema_version" in payload else "unknown")),
        "rl_schema_version": payload.get("rl_schema_version", extra.get("rl_schema_version")),
        "step": payload.get("step", extra.get("step")),
        "w_kl_bc": payload.get("w_kl_bc", extra.get("w_kl_bc")),
        "policy_ckpt_sha": str(payload.get("policy_ckpt_sha", extra.get("policy_ckpt_sha", ""))),
        "landability_ckpt_sha": str(
            payload.get("landability_ckpt_sha", extra.get("landability_ckpt_sha", ""))
        ),
        "bc_ckpt_sha": str(payload.get("bc_ckpt_sha", extra.get("bc_ckpt_sha", ""))),
    }


def export_sampler_artifacts(
    model: FootstepSamplerNet,
    *,
    onnx_out: str | os.PathLike[str],
    numpy_out: str | os.PathLike[str],
    opset: int = 17,
    max_ir_version: int = 9,
    atol: float = 1.0e-5,
    seed: int = 0,
    landability_npz: str | os.PathLike[str] | None = None,
    benchmark_iters: int = 0,
    warmup_iters: int = 50,
    num_obstacles: int = 3,
    ckpt_label: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Export ``FootstepSamplerNet`` reusing exact M2 ``export_footstep_sampler_{onnx,numpy}``."""
    _ensure_repo_src_on_path()
    from supermimic.planner.landability_np import NumpyLandabilityHead
    from supermimic.policy.footstep_planner_net import (
        export_footstep_sampler_numpy,
        export_footstep_sampler_onnx,
    )

    opset_i = int(opset)
    max_ir_i = int(max_ir_version)
    atol_f = float(atol)
    if opset_i < 1:
        raise ValueError(f"--opset must be >= 1, got {opset}.")
    if max_ir_i < 1:
        raise ValueError(f"--max-ir-version must be >= 1, got {max_ir_version}.")
    if not (math.isfinite(atol_f) and atol_f > 0.0):
        raise ValueError(f"--atol must be finite and > 0, got {atol}.")

    onnx_path = Path(onnx_out)
    numpy_path = Path(numpy_out)

    # Delegate directly to canonical M2 exporter (onnxruntime preferred, ReferenceEvaluator fallback).
    onnx_info = export_footstep_sampler_onnx(
        model,
        onnx_path,
        opset=opset_i,
        max_ir_version=max_ir_i,
        verify=True,
        atol=atol_f,
        seed=int(seed),
        allow_reference_fallback=True,
    )
    if int(onnx_info["ir_version"]) > max_ir_i:
        raise AssertionError(
            f"Exported ONNX ir_version={onnx_info['ir_version']} exceeds max_ir_version={max_ir_i}."
        )
    if int(onnx_info["opset"]) != opset_i:
        raise AssertionError(
            f"Exported ONNX opset={onnx_info['opset']} != requested opset={opset_i}."
        )
    sidecar = Path(f"{onnx_path}.data")
    if sidecar.exists():
        raise AssertionError(f"Unexpected ONNX external data file written: {sidecar}.")
    if not (
        math.isfinite(float(onnx_info["max_abs_diff"]))
        and float(onnx_info["max_abs_diff"]) < atol_f
    ):
        raise AssertionError(
            f"ONNX max_abs_diff={onnx_info['max_abs_diff']} >= atol={atol_f}."
        )

    np_sampler, np_diff = export_footstep_sampler_numpy(
        model,
        numpy_path,
        verify=True,
        atol=atol_f,
        seed=int(seed),
    )
    if not (math.isfinite(float(np_diff)) and float(np_diff) < atol_f):
        raise AssertionError(f"NumPy max_abs_diff={np_diff} >= atol={atol_f}.")

    bench: dict[str, Any] | None = None
    if int(benchmark_iters) > 0:
        land_np = (
            NumpyLandabilityHead.load_npz(landability_npz)
            if landability_npz is not None
            else None
        )
        bench = benchmark_joint_cpu_latency(
            np_sampler,
            landability_np=land_np,
            landability_source=(
                str(landability_npz) if landability_npz is not None else "synthetic_default"
            ),
            iters=int(benchmark_iters),
            warmup=int(warmup_iters),
            num_obstacles=int(num_obstacles),
            seed=int(seed),
        )

    report: dict[str, Any] = {
        "ckpt": ckpt_label,
        "metadata": model.get_metadata(),
        "provenance": dict(provenance) if provenance is not None else {},
        "onnx": {
            "path": str(onnx_path),
            "bytes": int(onnx_info["bytes"]),
            "ir_version": int(onnx_info["ir_version"]),
            "max_ir_version": max_ir_i,
            "opset": int(onnx_info["opset"]),
            "backend": str(onnx_info["backend"]),
            "max_abs_diff": float(onnx_info["max_abs_diff"]),
            "atol": atol_f,
            "has_external_data": False,
            "n_verify": int(onnx_info["n_verify"]),
        },
        "numpy": {
            "path": str(numpy_path),
            "bytes": int(numpy_path.stat().st_size),
            "max_abs_diff": float(np_diff),
            "atol": atol_f,
        },
        "benchmark": bench,
    }
    if bench is not None:
        report["med_ms"] = bench["med_ms"]
        report["p99_ms"] = bench["p99_ms"]
        report["pass_hard_1_5ms"] = bench["pass_hard_1_5ms"]
        report["pass_stretch_0_85ms"] = bench["pass_stretch_0_85ms"]
    return report


def _print_export_summary(tag: str, report: Mapping[str, Any]) -> None:
    oi = report["onnx"]
    ni = report["numpy"]
    print(
        f"[{tag}] ONNX -> {oi['path']} ({oi['bytes'] / 1024.0:.1f} KiB, "
        f"ir_version={oi['ir_version']}<={oi['max_ir_version']}, opset={oi['opset']}, "
        f"backend={oi['backend']}, external_data=False, max|d|={oi['max_abs_diff']:.2e})",
        flush=True,
    )
    print(
        f"[{tag}] NumPy -> {ni['path']} ({ni['bytes'] / 1024.0:.1f} KiB, "
        f"max|d|={ni['max_abs_diff']:.2e})",
        flush=True,
    )
    bench = report.get("benchmark")
    if isinstance(bench, Mapping):
        _print_benchmark_summary(bench)


def _print_benchmark_summary(bench: Mapping[str, Any]) -> None:
    print(
        f"[benchmark] joint Sampler(B=1 predict+post)+Landability(B=3) "
        f"iters={bench['iters']} warmup={bench['warmup']} obs={bench['num_obstacles']} "
        f"med_ms={bench['med_ms']:.4f} p99_ms={bench['p99_ms']:.4f} "
        f"pass_hard_1_5ms={bench['pass_hard_1_5ms']} "
        f"pass_stretch_0_85ms={bench['pass_stretch_0_85ms']} "
        f"(single_thread={bench['single_thread_env']})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 4. Subcommand: train
# ---------------------------------------------------------------------------


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 2 derivative-free RL fine-tuning (PPO or REINFORCE)."""
    _ensure_repo_src_on_path()
    t_start = time.perf_counter()

    backend_name = str(args.backend).lower()
    steps_req = int(args.steps)
    batch_size = int(args.batch_size)
    horizon = int(args.horizon)
    save_every = int(args.save_every)
    sim_corr_interval_cli = int(args.sim_corr_interval)
    sim_corr_num_samples = int(args.sim_corr_num_samples)
    num_envs = int(args.num_envs)
    bench_iters = int(args.benchmark_iters)

    if steps_req < 1:
        raise ValueError(f"--steps must be >= 1, got {args.steps}.")
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}.")
    if horizon < 1:
        raise ValueError(f"--horizon must be >= 1, got {args.horizon}.")
    if save_every < 0:
        raise ValueError(f"--save-every must be >= 0, got {args.save_every}.")
    if sim_corr_interval_cli < 0:
        raise ValueError(f"--sim-corr-interval must be >= 0, got {args.sim_corr_interval}.")
    if sim_corr_num_samples < 1:
        raise ValueError(f"--sim-corr-num-samples must be >= 1, got {args.sim_corr_num_samples}.")
    if num_envs < 1:
        raise ValueError(f"--num-envs must be >= 1, got {args.num_envs}.")
    if bench_iters < 0:
        raise ValueError(f"--benchmark-iters must be >= 0, got {args.benchmark_iters}.")

    if backend_name in ("wm", "sim"):
        if args.policy_ckpt is None:
            raise ValueError(f"--backend {backend_name!r} requires --policy-ckpt.")
        if args.bc_ckpt is None and args.resume is None and not bool(args.init_fresh):
            raise ValueError(
                f"--backend {backend_name!r} requires --bc-ckpt (or pass --init-fresh / --resume)."
            )

    import torch

    from supermimic.imagination.sampler_rl_trainer import (
        FootstepSamplerRLCfg,
        RealSimRolloutBackend,
        SamplerRLTrainer,
        WorldModelRolloutBackend,
        compute_file_sha256,
    )
    from supermimic.policy.footstep_planner_net import FootstepSamplerNet, FootstepSamplerNetCfg

    device = _resolve_device(str(args.device))
    _seed_everything(int(args.seed))
    gen = torch.Generator(device=device).manual_seed(int(args.seed))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "sampler_rl_ckpt.pt"
    best_ckpt_path = out_dir / "sampler_rl_best.pt"
    metrics_jsonl_path = out_dir / "train_metrics.jsonl"
    summary_json_path = out_dir / "train_summary.json"
    if args.resume is None and metrics_jsonl_path.exists():
        metrics_jsonl_path.unlink()

    # Validate / load frozen v3 checkpoint strictly read-only.
    v3_info: dict[str, Any] | None = None
    policy_ckpt_sha = ""
    obs_history = _DEFAULT_OBS_HISTORY
    stand_pelvis_z = _DEFAULT_STAND_PELVIS_Z
    q0_full_np: np.ndarray | None = None
    dt = _DEFAULT_STEP_DT
    v3_bundle: dict[str, Any] | None = None
    live_env: Any = None
    corr_live_env: Any = None

    try:
        if backend_name == "stub":
            if args.policy_ckpt is not None:
                _ck_tmp, v3_info, policy_ckpt_sha = validate_policy_ckpt_readonly(
                    args.policy_ckpt, strict_v3=bool(args.strict_v3)
                )
                ck_cfg_tmp = (
                    _ck_tmp.get("config") if isinstance(_ck_tmp.get("config"), Mapping) else {}
                )
                pol_tmp = (
                    ck_cfg_tmp.get("policy")
                    if isinstance(ck_cfg_tmp.get("policy"), Mapping)
                    else {}
                )
                env_tmp = (
                    ck_cfg_tmp.get("env") if isinstance(ck_cfg_tmp.get("env"), Mapping) else {}
                )
                obs_history = int(
                    pol_tmp.get("history", env_tmp.get("obs_history", _DEFAULT_OBS_HISTORY))
                )
                stand_pelvis_z = float(env_tmp.get("stand_pelvis_z", _DEFAULT_STAND_PELVIS_Z))
                del _ck_tmp
            rollout_backend: Any = make_stub_rollout_backend(
                gamma=float(args.gamma), dt=dt, noise_std=0.0, seed=int(args.seed)
            )
            sim_backend_for_corr: Any = (
                make_stub_rollout_backend(
                    gamma=float(args.gamma), dt=dt, noise_std=0.05, seed=int(args.seed) + 17
                )
                if sim_corr_interval_cli > 0
                else None
            )
        elif backend_name == "wm":
            v3_bundle = load_v3_models_from_checkpoint(
                args.policy_ckpt,
                device=device,
                strict_v3=bool(args.strict_v3),
                load_wm=True,
            )
            v3_info = v3_bundle["v3_info"]
            policy_ckpt_sha = v3_bundle["policy_ckpt_sha"]
            obs_history = int(v3_bundle["obs_history"])
            stand_pelvis_z = float(v3_bundle["stand_pelvis_z"])
            q0_full_np = v3_bundle["q0_full_np"]
            dt = float(v3_bundle["dt"])
            rollout_backend = WorldModelRolloutBackend(
                v3_bundle["wm"],
                v3_bundle["policy"],
                v3_bundle["heads"],
                v3_bundle["target_critic"],
                gamma=float(args.gamma),
                dt=dt,
                default_ds_hold_s=_DEFAULT_DS_HOLD_S,
                imag_step=v3_bundle["imag_step"],
            )
            sim_backend_for_corr = None  # created lazily only if sim_corr_interval triggers
        else:  # sim
            v3_bundle = load_v3_models_from_checkpoint(
                args.policy_ckpt,
                device=device,
                strict_v3=bool(args.strict_v3),
                load_wm=False,
                load_heads=True,
            )
            v3_info = v3_bundle["v3_info"]
            policy_ckpt_sha = v3_bundle["policy_ckpt_sha"]
            obs_history = int(v3_bundle["obs_history"])
            stand_pelvis_z = float(v3_bundle["stand_pelvis_z"])
            q0_full_np = v3_bundle["q0_full_np"]
            dt = float(v3_bundle["dt"])
            live_env = build_live_footstep_env(
                v3_bundle["config"], num_envs=num_envs, device=device, seed=int(args.seed)
            )
            rollout_backend = RealSimRolloutBackend(
                env=live_env,
                policy=v3_bundle["policy"],
                target_critic=v3_bundle["target_critic"],
                heads=v3_bundle["heads"],
                state_spec=v3_bundle["state_spec"],
                gamma=float(args.gamma),
                dt=dt,
                default_ds_hold_s=_DEFAULT_DS_HOLD_S,
                stand_pelvis_z=stand_pelvis_z,
                command_name="motion",
            )
            sim_backend_for_corr = None

        # Validate & load optional pure real_sim LandabilityHead.
        land_head, land_info, land_sha = _load_validated_landability_head(
            args.landability_ckpt,
            no_landability=bool(args.no_landability),
            expected_policy_ckpt_sha=policy_ckpt_sha or None,
            require_sha_match=bool(args.require_sha_match),
            device=device,
        )

        # Initialize or load FootstepSamplerNet actor.
        bc_ckpt_sha = ""
        if args.resume is not None:
            resume_path = Path(args.resume)
            if not resume_path.is_file():
                raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
            actor = FootstepSamplerNet.from_checkpoint(resume_path, map_location=device)
        elif args.bc_ckpt is not None:
            bc_path = Path(args.bc_ckpt)
            if not bc_path.is_file():
                raise FileNotFoundError(f"BC checkpoint not found: {bc_path}")
            bc_ckpt_sha = compute_file_sha256(bc_path)
            actor = FootstepSamplerNet.from_checkpoint(bc_path, map_location=device)
        else:
            scfg_kw: dict[str, Any] = {"use_contact_xi": bool(args.use_contact_xi)}
            if args.data is not None and Path(args.data).suffix.lower() == ".npz":
                src_npz = Path(args.data)
                if not src_npz.is_file():
                    raise FileNotFoundError(f"Start-state data file not found: {src_npz}")
                with np.load(str(src_npz), allow_pickle=False) as peek:
                    if "path_waypoints" in peek and peek["path_waypoints"].ndim == 3:
                        scfg_kw["num_waypoints"] = int(peek["path_waypoints"].shape[1])
                    if "obs_tubes" in peek and peek["obs_tubes"].ndim == 3:
                        scfg_kw["num_obs_slots"] = int(peek["obs_tubes"].shape[1])
            scfg = FootstepSamplerNetCfg(**scfg_kw)
            actor = FootstepSamplerNet(cfg=scfg).to(device)

        rl_cfg = FootstepSamplerRLCfg(
            algo=str(args.algo),  # type: ignore[arg-type]
            horizon=horizon,
            dt=dt,
            replan_period_s=float(args.replan_period_s),
            gamma=float(args.gamma),
            gae_lambda=float(args.gae_lambda),
            ppo_clip=float(args.ppo_clip),
            ppo_epochs=int(args.ppo_epochs),
            num_minibatches=int(args.num_minibatches),
            lr_actor=float(args.lr_actor),
            lr_critic=float(args.lr_critic),
            target_kl=None if float(args.target_kl) <= 0.0 else float(args.target_kl),
            w_path_progress=float(args.w_path_progress),
            w_path_lat=float(args.w_path_lat),
            w_wm_return=float(args.w_wm_return),
            w_v_h=float(args.w_v_h),
            w_far_obs_dcbf=float(args.w_far_obs_dcbf),
            use_landability=not bool(args.no_landability),
            w_landability=float(args.w_landability),
            w_kl_bc=float(args.w_kl_bc),
            kl_bc_min=float(args.kl_bc_min),
            kl_bc_target=float(args.kl_bc_target),
            kl_bc_adaptive=not bool(args.no_adaptive_kl),
            w_ent_pi=float(args.w_ent_pi),
            w_ent_cont=float(args.w_ent_cont),
            # FootstepSamplerRLCfg enforces sim_corr_interval >= 1; 0 is disabled in loop below.
            sim_corr_interval=max(1, sim_corr_interval_cli),
            sim_corr_num_samples=sim_corr_num_samples,
            require_strict_v3=bool(args.strict_v3),
            require_sha_match=bool(args.require_sha_match),
        )

        trainer = SamplerRLTrainer(
            actor,
            rollout_backend,
            cfg=rl_cfg,
            landability_head=land_head,
            sim_backend=sim_backend_for_corr,
            policy_ckpt_sha=policy_ckpt_sha,
            landability_ckpt_sha=land_sha,
            bc_ckpt_sha=bc_ckpt_sha,
            device=device,
        )
        if args.resume is not None:
            trainer.load_checkpoint(args.resume, load_optimizers=True, map_location=device)
            if policy_ckpt_sha and not trainer.policy_ckpt_sha:
                trainer.policy_ckpt_sha = policy_ckpt_sha

        backend_snapshots = _snapshot_backend_frozen(rollout_backend)

        sample_batch = load_start_source(
            args.data,
            use_contact_xi=actor.use_contact_xi,
            num_waypoints=actor.num_waypoints,
            num_obs_slots=actor.num_obs_slots,
            obs_history=obs_history,
            device=device,
            base_seed=int(args.seed),
            q0_full=q0_full_np,
            stand_pelvis_z=stand_pelvis_z,
        )

        initial_w_kl_bc = float(trainer.w_kl_bc)
        best_ema_alpha = float(getattr(args, "best_ema_alpha", 1.0))
        if not (0.0 < best_ema_alpha <= 1.0):
            raise ValueError(f"--best-ema-alpha must be in (0, 1], got {best_ema_alpha}.")
        lr_schedule = str(getattr(args, "lr_schedule", "constant"))
        min_lr_ratio = float(getattr(args, "min_lr_ratio", 0.15))
        if not (0.0 < min_lr_ratio <= 1.0):
            raise ValueError(f"--min-lr-ratio must be in (0, 1], got {min_lr_ratio}.")
        base_lr_actor = float(rl_cfg.lr_actor)
        base_lr_critic = float(rl_cfg.lr_critic)
        ema_reward: float | None = None
        best_reward = float("-inf")
        best_step = int(trainer.step)
        initial_reward: float | None = None
        last_metrics: dict[str, float] = {}
        sim_corr_history: list[dict[str, Any]] = []
        frozen_checks_count = 0
        frozen_modules_checked: set[str] = set()
        freeze_check_every = max(1, min(10, save_every if save_every > 0 else 10))
        log_every = max(1, steps_req // 10)

        for local_i in range(1, steps_req + 1):
            t_step = time.perf_counter()
            if lr_schedule == "cosine" and steps_req > 1:
                prog = float(local_i - 1) / float(steps_req - 1)
                lr_mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
                for pg in trainer.actor_opt.param_groups:
                    pg["lr"] = base_lr_actor * lr_mult
                for pg in trainer.critic_opt.param_groups:
                    pg["lr"] = base_lr_critic * lr_mult
            sb = sample_batch(batch_size, int(trainer.step))
            metrics = trainer.train_step(sb, generator=gen, horizon=horizon)
            cur_step = int(trainer.step)
            rew_mean = float(metrics["reward_mean"])
            if initial_reward is None:
                initial_reward = rew_mean
            ema_reward = (
                rew_mean
                if ema_reward is None
                else (1.0 - best_ema_alpha) * ema_reward + best_ema_alpha * rew_mean
            )
            metrics["reward_ema"] = float(ema_reward)
            metrics["lr_actor_cur"] = float(trainer.actor_opt.param_groups[0]["lr"])
            last_metrics = dict(metrics)

            corr_rec: dict[str, Any] | None = None
            if sim_corr_interval_cli > 0 and (cur_step % sim_corr_interval_cli) == 0:
                if backend_name == "wm" and trainer.sim_backend is None and v3_bundle is not None:
                    corr_live_env = build_live_footstep_env(
                        v3_bundle["config"],
                        num_envs=min(num_envs, sim_corr_num_samples),
                        device=device,
                        seed=int(args.seed) + cur_step,
                    )
                    trainer.sim_backend = RealSimRolloutBackend(
                        env=corr_live_env,
                        policy=v3_bundle["policy"],
                        target_critic=v3_bundle["target_critic"],
                        heads=v3_bundle["heads"],
                        state_spec=v3_bundle["state_spec"],
                        gamma=float(args.gamma),
                        dt=dt,
                        default_ds_hold_s=_DEFAULT_DS_HOLD_S,
                        stand_pelvis_z=stand_pelvis_z,
                        command_name="motion",
                    )
                if trainer.sim_backend is not None:
                    corr_sb = sample_batch(sim_corr_num_samples, cur_step + 100_003)
                    corr_rec = trainer.run_sim_correlation_check(
                        corr_sb,
                        num_candidates=actor.num_modes,
                        horizon=horizon,
                        generator=gen,
                        apply_kl_tighten=True,
                    )
                    sim_corr_history.append(corr_rec)
                    metrics["w_kl_bc"] = float(trainer.w_kl_bc)

            best_metric = float(ema_reward) if best_ema_alpha < 1.0 else rew_mean
            ema_warmup_ok = (best_ema_alpha >= 1.0) or (local_i >= min(20, max(1, steps_req // 10)))
            if ema_warmup_ok and best_metric >= best_reward:
                best_reward = best_metric
                best_step = cur_step
                trainer.save_checkpoint(
                    best_ckpt_path,
                    extra_meta={
                        "is_best": True,
                        "best_step": best_step,
                        "best_reward_mean": best_reward,
                        "backend": backend_name,
                        "algo": rl_cfg.algo,
                    },
                )

            if (local_i % freeze_check_every) == 0 or local_i == steps_req:
                trainer_res = trainer.verify_frozen_unchanged(raise_on_diff=True)
                frozen_modules_checked.update(trainer_res.keys())
                b_checked = _verify_backend_frozen(rollout_backend, backend_snapshots)
                frozen_modules_checked.update(f"backend.{k}" for k in b_checked)
                frozen_checks_count += 1

            if save_every > 0 and (cur_step % save_every) == 0:
                trainer.save_checkpoint(
                    ckpt_path,
                    extra_meta={
                        "best_step": best_step,
                        "best_reward_mean": best_reward,
                        "backend": backend_name,
                        "algo": rl_cfg.algo,
                    },
                )

            step_elapsed = time.perf_counter() - t_step
            row: dict[str, Any] = {
                "step": cur_step,
                "elapsed_s": step_elapsed,
                **metrics,
            }
            if corr_rec is not None:
                row["sim_corr"] = corr_rec
            _append_jsonl(metrics_jsonl_path, row)

            if local_i == 1 or local_i == steps_req or (local_i % log_every) == 0:
                print(
                    f"[train step {cur_step:04d} ({local_i}/{steps_req})] "
                    f"algo={rl_cfg.algo} backend={backend_name} "
                    f"rew={rew_mean:.4f} best={best_reward:.4f}@{best_step} "
                    f"kl_bc={metrics.get('kl_bc_total', 0.0):.4f} "
                    f"w_kl={trainer.w_kl_bc:.4f} "
                    f"stride={metrics.get('mean_stride_m', 0.0):.3f}m "
                    f"eff_m={metrics.get('eff_modes_pi', 0.0):.2f} "
                    f"aloss={metrics.get('actor_loss', 0.0):.4f} "
                    f"closs={metrics.get('critic_loss', 0.0):.4f} "
                    f"dt={step_elapsed:.2f}s",
                    flush=True,
                )

        # Always save final latest checkpoint.
        trainer.save_checkpoint(
            ckpt_path,
            extra_meta={
                "best_step": best_step,
                "best_reward_mean": best_reward,
                "backend": backend_name,
                "algo": rl_cfg.algo,
            },
        )
        if not best_ckpt_path.is_file():
            trainer.save_checkpoint(
                best_ckpt_path,
                extra_meta={
                    "is_best": True,
                    "best_step": best_step,
                    "best_reward_mean": best_reward,
                    "backend": backend_name,
                    "algo": rl_cfg.algo,
                },
            )

        export_report: dict[str, Any] | None = None
        bench_report: dict[str, Any] | None = None
        onnx_out_path: str | None = None
        numpy_out_path: str | None = None
        provenance = {
            "stage": "stage2_rl",
            "step": int(trainer.step),
            "w_kl_bc": float(trainer.w_kl_bc),
            "policy_ckpt_sha": trainer.policy_ckpt_sha,
            "landability_ckpt_sha": trainer.landability_ckpt_sha,
            "bc_ckpt_sha": trainer.bc_ckpt_sha,
        }

        if not bool(args.no_export):
            onnx_file = out_dir / "sampler_rl.onnx"
            numpy_file = out_dir / "sampler_rl_np.npz"
            export_report = export_sampler_artifacts(
                trainer.actor,
                onnx_out=onnx_file,
                numpy_out=numpy_file,
                opset=17,
                max_ir_version=9,
                atol=float(getattr(args, "export_atol", 1.0e-5)),
                seed=int(args.seed),
                benchmark_iters=bench_iters,
                warmup_iters=min(50, max(5, bench_iters // 4)) if bench_iters > 0 else 50,
                num_obstacles=3,
                ckpt_label=str(ckpt_path),
                provenance=provenance,
            )
            onnx_out_path = str(onnx_file)
            numpy_out_path = str(numpy_file)
            bench_report = export_report.get("benchmark")
            _print_export_summary("train/export", export_report)
        elif bench_iters > 0:
            np_sampler = trainer.actor.to_numpy()
            bench_report = benchmark_joint_cpu_latency(
                np_sampler,
                iters=bench_iters,
                warmup=min(50, max(5, bench_iters // 4)),
                num_obstacles=3,
                seed=int(args.seed),
            )
            _print_benchmark_summary(bench_report)

        final_reward = float(last_metrics.get("reward_mean", 0.0))
        init_rew_val = final_reward if initial_reward is None else float(initial_reward)
        summary: dict[str, Any] = {
            "command": "train",
            "algo": rl_cfg.algo,
            "backend": backend_name,
            "device": device,
            "seed": int(args.seed),
            "steps_requested": steps_req,
            "steps_completed": steps_req,
            "final_step": int(trainer.step),
            "batch_size": batch_size,
            "horizon": horizon,
            "initial_reward_mean": init_rew_val,
            "final_reward_mean": final_reward,
            "reward_delta": float(final_reward - init_rew_val),
            "best_step": int(best_step),
            "best_reward_mean": float(best_reward),
            "initial_w_kl_bc": initial_w_kl_bc,
            "final_w_kl_bc": float(trainer.w_kl_bc),
            "frozen_verified": True,
            "frozen_checks_count": int(frozen_checks_count),
            "frozen_modules_checked": sorted(frozen_modules_checked),
            "policy_ckpt": str(args.policy_ckpt) if args.policy_ckpt is not None else None,
            "policy_ckpt_sha": trainer.policy_ckpt_sha,
            "v3_validation": v3_info,
            "bc_ckpt": str(args.bc_ckpt) if args.bc_ckpt is not None else None,
            "bc_ckpt_sha": trainer.bc_ckpt_sha,
            "landability_ckpt": (
                str(args.landability_ckpt) if args.landability_ckpt is not None else None
            ),
            "landability_ckpt_sha": trainer.landability_ckpt_sha,
            "landability_enabled": bool(land_head is not None),
            "landability_validation": land_info,
            "sim_corr_interval": sim_corr_interval_cli,
            "sim_corr_history": sim_corr_history,
            "final_metrics": last_metrics,
            "rl_cfg": dataclasses.asdict(rl_cfg),
            "sampler_cfg": dataclasses.asdict(trainer.actor.cfg),
            "artifacts": {
                "out_dir": str(out_dir),
                "ckpt": str(ckpt_path),
                "best_ckpt": str(best_ckpt_path),
                "metrics_jsonl": str(metrics_jsonl_path),
                "summary_json": str(summary_json_path),
                "onnx": onnx_out_path,
                "numpy": numpy_out_path,
            },
            "export": export_report,
            "benchmark": bench_report,
            "elapsed_s": float(time.perf_counter() - t_start),
        }
        _write_json(summary_json_path, summary)
        print(
            f"[train] summary -> {summary_json_path} "
            f"(frozen_verified={summary['frozen_verified']}, "
            f"checks={frozen_checks_count}, elapsed={summary['elapsed_s']:.2f}s)",
            flush=True,
        )
        return summary
    finally:
        if live_env is not None and hasattr(live_env, "close"):
            live_env.close()
        if corr_live_env is not None and hasattr(corr_live_env, "close"):
            corr_live_env.close()


# ---------------------------------------------------------------------------
# 5. Subcommand: eval
# ---------------------------------------------------------------------------


def _evaluate_actor_batches(
    actor: FootstepSamplerNet,
    batches: Sequence[RolloutStartBatch],
    backend: RolloutBackend,
    rl_cfg: Any,
    *,
    ref_actor: FootstepSamplerNet | None,
    landability_head: Any | None,
    horizon: int,
    deterministic: bool,
    seed: int,
) -> dict[str, Any]:
    import torch

    from supermimic.imagination.sampler_rl_trainer import (
        _compute_multimodal_diagnostics,
        compute_composite_step_reward,
        compute_kl_to_bc,
        evaluate_footstep_candidates,
        sample_hybrid_action,
    )
    from supermimic.policy.footstep_planner_net import split_raw_sampler_output_torch

    actor_dev = next(actor.parameters()).device
    gen = torch.Generator(device=actor_dev).manual_seed(int(seed))
    total_n = 0
    sums: dict[str, float] = {}
    rewards_all: list[np.ndarray] = []
    pi_sum: np.ndarray | None = None
    tilt_thr = math.radians(float(rl_cfg.max_tilt_warn_deg))

    def _add(key: str, val: float, weight: int) -> None:
        sums[key] = sums.get(key, 0.0) + float(val) * float(weight)

    actor.eval()
    if ref_actor is not None:
        ref_actor.eval()

    with torch.no_grad():
        for sb in batches:
            n_b = sb.batch_size
            actor_raw = actor.forward_raw(
                sb.obs_state, sb.path_waypoints, sb.obs_tubes, apply_xi_aug=False
            )
            ref_raw = (
                actor_raw
                if ref_actor is None
                else ref_actor.forward_raw(
                    sb.obs_state, sb.path_waypoints, sb.obs_tubes, apply_xi_aug=False
                )
            )
            eff_t1 = (
                sb.active_u1_t_dur
                if sb.active_u1_t_dur is not None
                else sb.plan.get("t1_dur")
            )
            eff_s1 = (
                sb.active_stop_1
                if sb.active_stop_1 is not None
                else sb.plan.get("stop_flag_1")
            )
            action = sample_hybrid_action(
                actor_raw,
                sb.obs_state,
                deterministic=bool(deterministic),
                cfg=rl_cfg,
                active_u1_t_dur=eff_t1,
                active_stop_1=eff_s1,
                phi_lock_threshold=rl_cfg.phi_lock_threshold,
                generator=gen,
                num_modes=actor.num_modes,
                horizon_steps=actor.horizon_steps,
            )
            p4 = action.to_plan_4step(relative=True)
            rout = evaluate_footstep_candidates(sb, p4, horizon=int(horizon), backend=backend)
            kl_d = compute_kl_to_bc(
                actor_raw,
                ref_raw,
                sb.obs_state,
                cfg=rl_cfg,
                phi=action.phi,
                active_stop_1=eff_s1,
                phi_lock_threshold=rl_cfg.phi_lock_threshold,
                stop_mask_mode=rl_cfg.kl_stop_mask_mode,
                num_modes=actor.num_modes,
                horizon_steps=actor.horizon_steps,
            )
            ent_d = {
                "ent_pi": action.ent_pi,
                "ent_cont": action.ent_cont,
                "ent_stop": action.ent_stop,
                "ent_first_swing": action.ent_first_swing,
            }
            rew, bd = compute_composite_step_reward(
                sb,
                p4,
                rout,
                rl_cfg,
                landability_head=landability_head,
                kl_dict=kl_d,
                ent_dict=ent_d,
                raw_steps_4=action.raw_steps_4,
                horizon=int(horizon),
            )
            rewards_all.append(rew.detach().cpu().numpy().astype(np.float64))

            for k, v in bd.items():
                _add(k, float(v.mean().item()), n_b)

            _add("wm_return_mean", float(rout["wm_return"].mean().item()), n_b)
            _add("v_h_mean", float(rout["v_h"].mean().item()), n_b)
            _add("discounted_v_h_mean", float(rout["discounted_v_h"].mean().item()), n_b)
            _add("total_return_mean", float(rout["total_return"].mean().item()), n_b)
            _add("survival_final_mean", float(rout["survival_final"].mean().item()), n_b)
            _add("survival_mean", float(rout["survival_mean"].mean().item()), n_b)
            fp = rout["fall_prob"].to(dtype=torch.float32)
            _add("fall_prob_mean", float(fp.mean().item()), n_b)
            _add("fall_rate", float((fp > 0.5).to(dtype=torch.float32).mean().item()), n_b)
            pt = rout["peak_tilt_rad"].to(dtype=torch.float32)
            _add("peak_tilt_mean_deg", math.degrees(float(pt.mean().item())), n_b)
            _add(
                "tilt_gt_20deg_rate",
                float((pt > tilt_thr).to(dtype=torch.float32).mean().item()),
                n_b,
            )
            _add("max_slip_mean", float(rout["max_slip"].mean().item()), n_b)
            _add("max_torque_ratio_mean", float(rout["max_torque_ratio"].mean().item()), n_b)
            _add("e_land_xy_mean", float(rout["e_land_xy"].mean().item()), n_b)
            _add("e_land_yaw_mean", float(rout["e_land_yaw"].mean().item()), n_b)
            _add(
                "touchdown_rate",
                float(rout["has_td"].to(dtype=torch.float32).mean().item()),
                n_b,
            )
            _add("e_dcm_mean", float(rout["e_dcm_mean"].mean().item()), n_b)
            _add(
                "u1_locked_frac",
                float(action.u1_locked.to(dtype=torch.float32).mean().item()),
                n_b,
            )

            _add("kl_bc_total", float(kl_d["kl_total"].mean().item()), n_b)
            _add("kl_pi", float(kl_d["kl_pi"].mean().item()), n_b)
            _add("kl_cont", float(kl_d["kl_cont"].mean().item()), n_b)
            _add("kl_stop", float(kl_d["kl_stop"].mean().item()), n_b)
            _add("kl_first_swing", float(kl_d["kl_first_swing"].mean().item()), n_b)
            _add("ent_pi", float(action.ent_pi.mean().item()), n_b)
            _add("ent_cont", float(action.ent_cont.mean().item()), n_b)
            _add("ent_stop", float(action.ent_stop.mean().item()), n_b)
            _add("ent_first_swing", float(action.ent_first_swing.mean().item()), n_b)

            mm = _compute_multimodal_diagnostics(
                actor_raw,
                sb.obs_state,
                sb.path_waypoints,
                sb.obs_tubes,
                rl_cfg,
                num_modes=actor.cfg.num_modes,
                horizon_steps=actor.cfg.horizon_steps,
            )
            for mk, mv in mm.items():
                _add(mk, float(mv), n_b)

            pi_logits, *_ = split_raw_sampler_output_torch(
                actor_raw,
                num_modes=actor.num_modes,
                horizon_steps=actor.horizon_steps,
                log_std_min=actor.log_std_min,
                log_std_max=actor.log_std_max,
            )
            pi_b = torch.softmax(pi_logits, dim=-1).sum(dim=0).detach().cpu().numpy().astype(
                np.float64
            )
            pi_sum = pi_b if pi_sum is None else (pi_sum + pi_b)
            total_n += n_b

    denom = float(max(1, total_n))
    out: dict[str, Any] = {k: float(v / denom) for k, v in sums.items()}
    rew_cat = np.concatenate(rewards_all, axis=0) if rewards_all else np.zeros((1,), dtype=np.float64)
    out["reward_mean"] = float(np.mean(rew_cat))
    out["reward_std"] = float(np.std(rew_cat))
    out["mode_pi_means"] = (
        [float(x / denom) for x in pi_sum.tolist()] if pi_sum is not None else []
    )
    out["num_evaluated"] = int(total_n)
    return out


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate a fine-tuned or BC ``FootstepSamplerNet`` checkpoint on ``wm``/``sim``/``stub``."""
    _ensure_repo_src_on_path()
    t_start = time.perf_counter()

    backend_name = str(args.backend).lower()
    num_samples = int(args.num_samples)
    batch_size = int(args.batch_size)
    horizon = int(args.horizon)
    if num_samples < 1:
        raise ValueError(f"--num-samples must be >= 1, got {args.num_samples}.")
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}.")
    if horizon < 1:
        raise ValueError(f"--horizon must be >= 1, got {args.horizon}.")
    if backend_name in ("wm", "sim") and args.policy_ckpt is None:
        raise ValueError(f"--backend {backend_name!r} requires --policy-ckpt.")

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Sampler checkpoint not found: {ckpt_path}")

    import torch

    from supermimic.imagination.sampler_rl_trainer import (
        FootstepSamplerRLCfg,
        RealSimRolloutBackend,
        WorldModelRolloutBackend,
        freeze_module,
    )
    from supermimic.policy.footstep_planner_net import FootstepSamplerNet

    device = _resolve_device(str(args.device))
    _seed_everything(int(args.seed))

    raw_ckpt = torch.load(os.fspath(ckpt_path), map_location="cpu", weights_only=False)
    actor = FootstepSamplerNet.from_checkpoint(raw_ckpt, map_location=device).eval()
    freeze_module(actor)

    ref_actor: FootstepSamplerNet | None = None
    ref_source = "none"
    if args.ref_ckpt is not None:
        ref_path = Path(args.ref_ckpt)
        if not ref_path.is_file():
            raise FileNotFoundError(f"Reference checkpoint not found: {ref_path}")
        ref_actor = FootstepSamplerNet.from_checkpoint(ref_path, map_location=device).eval()
        freeze_module(ref_actor)
        ref_source = f"file:{ref_path}"
    elif isinstance(raw_ckpt, Mapping) and isinstance(raw_ckpt.get("ref_actor_state_dict"), Mapping):
        ref_actor = FootstepSamplerNet(cfg=actor.cfg).to(device)
        ref_actor.load_state_dict(raw_ckpt["ref_actor_state_dict"], strict=True)
        freeze_module(ref_actor)
        ref_source = "embedded_ref_actor"

    rl_cfg_dict = raw_ckpt.get("rl_cfg") if isinstance(raw_ckpt, Mapping) else None
    valid_rl_fields = {f.name for f in dataclasses.fields(FootstepSamplerRLCfg)}
    if isinstance(rl_cfg_dict, Mapping):
        rc_kw = {
            k: _to_tuples_recursive(v) for k, v in rl_cfg_dict.items() if k in valid_rl_fields
        }
        rc_kw["horizon"] = horizon
        rc_kw["use_landability"] = not bool(args.no_landability)
        rc_kw["require_strict_v3"] = bool(args.strict_v3)
        rc_kw["require_sha_match"] = bool(args.require_sha_match)
        rl_cfg = FootstepSamplerRLCfg(**rc_kw)
    else:
        rl_cfg = FootstepSamplerRLCfg(
            horizon=horizon,
            use_landability=not bool(args.no_landability),
            require_strict_v3=bool(args.strict_v3),
            require_sha_match=bool(args.require_sha_match),
        )

    v3_info: dict[str, Any] | None = None
    policy_ckpt_sha = ""
    obs_history = _DEFAULT_OBS_HISTORY
    stand_pelvis_z = _DEFAULT_STAND_PELVIS_Z
    q0_full_np: np.ndarray | None = None
    dt = float(rl_cfg.dt)
    live_env: Any = None

    try:
        if backend_name == "stub":
            if args.policy_ckpt is not None:
                _ck_tmp, v3_info, policy_ckpt_sha = validate_policy_ckpt_readonly(
                    args.policy_ckpt, strict_v3=bool(args.strict_v3)
                )
                del _ck_tmp
            backend: Any = make_stub_rollout_backend(
                gamma=float(rl_cfg.gamma), dt=dt, noise_std=0.0, seed=int(args.seed)
            )
        elif backend_name == "wm":
            bundle = load_v3_models_from_checkpoint(
                args.policy_ckpt, device=device, strict_v3=bool(args.strict_v3), load_wm=True
            )
            v3_info = bundle["v3_info"]
            policy_ckpt_sha = bundle["policy_ckpt_sha"]
            obs_history = int(bundle["obs_history"])
            stand_pelvis_z = float(bundle["stand_pelvis_z"])
            q0_full_np = bundle["q0_full_np"]
            dt = float(bundle["dt"])
            backend = WorldModelRolloutBackend(
                bundle["wm"],
                bundle["policy"],
                bundle["heads"],
                bundle["target_critic"],
                gamma=float(rl_cfg.gamma),
                dt=dt,
                default_ds_hold_s=_DEFAULT_DS_HOLD_S,
                imag_step=bundle["imag_step"],
            )
        else:
            bundle = load_v3_models_from_checkpoint(
                args.policy_ckpt,
                device=device,
                strict_v3=bool(args.strict_v3),
                load_wm=False,
                load_heads=True,
            )
            v3_info = bundle["v3_info"]
            policy_ckpt_sha = bundle["policy_ckpt_sha"]
            obs_history = int(bundle["obs_history"])
            stand_pelvis_z = float(bundle["stand_pelvis_z"])
            q0_full_np = bundle["q0_full_np"]
            dt = float(bundle["dt"])
            live_env = build_live_footstep_env(
                bundle["config"],
                num_envs=min(64, batch_size),
                device=device,
                seed=int(args.seed),
            )
            backend = RealSimRolloutBackend(
                env=live_env,
                policy=bundle["policy"],
                target_critic=bundle["target_critic"],
                heads=bundle["heads"],
                state_spec=bundle["state_spec"],
                gamma=float(rl_cfg.gamma),
                dt=dt,
                default_ds_hold_s=_DEFAULT_DS_HOLD_S,
                stand_pelvis_z=stand_pelvis_z,
                command_name="motion",
            )

        land_head, land_info, land_sha = _load_validated_landability_head(
            args.landability_ckpt,
            no_landability=bool(args.no_landability),
            expected_policy_ckpt_sha=policy_ckpt_sha or None,
            require_sha_match=bool(args.require_sha_match),
            device=device,
        )

        sample_batch = load_start_source(
            args.data,
            use_contact_xi=actor.use_contact_xi,
            num_waypoints=actor.num_waypoints,
            num_obs_slots=actor.num_obs_slots,
            obs_history=obs_history,
            device=device,
            base_seed=int(args.seed),
            q0_full=q0_full_np,
            stand_pelvis_z=stand_pelvis_z,
        )

        batches: list[RolloutStartBatch] = []
        rem = num_samples
        chunk_idx = 0
        while rem > 0:
            cur_b = min(batch_size, rem)
            batches.append(sample_batch(cur_b, chunk_idx))
            rem -= cur_b
            chunk_idx += 1

        metrics = _evaluate_actor_batches(
            actor,
            batches,
            backend,
            rl_cfg,
            ref_actor=ref_actor,
            landability_head=land_head,
            horizon=horizon,
            deterministic=bool(args.deterministic),
            seed=int(args.seed),
        )

        ref_comparison: dict[str, Any] | None = None
        if args.ref_ckpt is not None and ref_actor is not None:
            ref_m = _evaluate_actor_batches(
                ref_actor,
                batches,
                backend,
                rl_cfg,
                ref_actor=ref_actor,
                landability_head=land_head,
                horizon=horizon,
                deterministic=bool(args.deterministic),
                seed=int(args.seed),
            )
            ref_comparison = {
                "ref_reward_mean": ref_m["reward_mean"],
                "reward_delta": float(metrics["reward_mean"] - ref_m["reward_mean"]),
                "ref_wm_return_mean": ref_m["wm_return_mean"],
                "wm_return_delta": float(metrics["wm_return_mean"] - ref_m["wm_return_mean"]),
                "ref_total_return_mean": ref_m["total_return_mean"],
                "total_return_delta": float(
                    metrics["total_return_mean"] - ref_m["total_return_mean"]
                ),
                "ref_mean_stride_m": ref_m["mean_stride_m"],
                "ref_fall_rate": ref_m["fall_rate"],
            }

        report: dict[str, Any] = {
            "command": "eval",
            "ckpt": str(ckpt_path),
            "ref_ckpt": str(args.ref_ckpt) if args.ref_ckpt is not None else None,
            "ref_source": ref_source,
            "backend": backend_name,
            "num_samples": num_samples,
            "batch_size": batch_size,
            "horizon": horizon,
            "deterministic": bool(args.deterministic),
            "device": device,
            "seed": int(args.seed),
            "policy_ckpt": str(args.policy_ckpt) if args.policy_ckpt is not None else None,
            "policy_ckpt_sha": policy_ckpt_sha,
            "v3_validation": v3_info,
            "landability_ckpt": (
                str(args.landability_ckpt) if args.landability_ckpt is not None else None
            ),
            "landability_ckpt_sha": land_sha,
            "landability_enabled": bool(land_head is not None),
            "landability_validation": land_info,
            "provenance": _extract_ckpt_provenance(raw_ckpt)
            if isinstance(raw_ckpt, Mapping)
            else {},
            **metrics,
            "ref_comparison": ref_comparison,
            "elapsed_s": float(time.perf_counter() - t_start),
        }

        if args.out_json is not None:
            _write_json(args.out_json, report)

        delta_str = ""
        if ref_comparison is not None:
            delta_str = f" delta_vs_ref={ref_comparison['reward_delta']:+.4f}"
        print(
            f"[eval] backend={backend_name} n={num_samples} H={horizon} "
            f"det={bool(args.deterministic)} rew={metrics['reward_mean']:.4f}"
            f"+/-{metrics['reward_std']:.4f}{delta_str} "
            f"wm_ret={metrics['wm_return_mean']:.4f} "
            f"kl_bc={metrics['kl_bc_total']:.4f} "
            f"stride={metrics['mean_stride_m']:.3f}m "
            f"fall={metrics['fall_rate']:.3f} "
            f"eff_m={metrics['eff_modes_pi']:.2f}",
            flush=True,
        )
        if args.out_json is not None:
            print(f"[eval] report -> {args.out_json}", flush=True)
        return report
    finally:
        if live_env is not None and hasattr(live_env, "close"):
            live_env.close()


# ---------------------------------------------------------------------------
# 6. Subcommand: check-corr
# ---------------------------------------------------------------------------


def run_check_corr(args: argparse.Namespace) -> dict[str, Any]:
    """Compute WM vs real-sim (or ``--stub``) rank correlation & KL-tighten recommendation."""
    _ensure_repo_src_on_path()
    t_start = time.perf_counter()

    use_stub = bool(args.stub)
    num_samples = int(args.num_samples)
    num_candidates = int(args.num_candidates)
    horizon = int(args.horizon)
    noise_std = float(args.stub_noise_std)

    if num_samples < 1:
        raise ValueError(f"--num-samples must be >= 1, got {args.num_samples}.")
    if num_candidates < 2:
        raise ValueError(f"--num-candidates must be >= 2, got {args.num_candidates}.")
    if horizon < 1:
        raise ValueError(f"--horizon must be >= 1, got {args.horizon}.")
    if not (math.isfinite(noise_std) and noise_std >= 0.0):
        raise ValueError(f"--stub-noise-std must be finite and >= 0, got {args.stub_noise_std}.")
    if not use_stub and args.policy_ckpt is None:
        raise ValueError("check-corr requires --policy-ckpt unless --stub is specified.")

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Sampler checkpoint not found: {ckpt_path}")

    import torch

    from supermimic.imagination.sampler_rl_trainer import (
        FootstepSamplerRLCfg,
        RealSimRolloutBackend,
        SamplerRLTrainer,
        WorldModelRolloutBackend,
    )
    from supermimic.policy.footstep_planner_net import FootstepSamplerNet

    device = _resolve_device(str(args.device))
    _seed_everything(int(args.seed))
    gen = torch.Generator(device=device).manual_seed(int(args.seed))

    actor = FootstepSamplerNet.from_checkpoint(ckpt_path, map_location=device).eval()

    v3_info: dict[str, Any] | None = None
    policy_ckpt_sha = ""
    obs_history = _DEFAULT_OBS_HISTORY
    stand_pelvis_z = _DEFAULT_STAND_PELVIS_Z
    q0_full_np: np.ndarray | None = None
    dt = _DEFAULT_STEP_DT
    live_env: Any = None

    try:
        if use_stub:
            if args.policy_ckpt is not None:
                _ck_tmp, v3_info, policy_ckpt_sha = validate_policy_ckpt_readonly(
                    args.policy_ckpt, strict_v3=bool(args.strict_v3)
                )
                del _ck_tmp
            wm_backend: Any = make_stub_rollout_backend(
                gamma=0.99, dt=dt, noise_std=0.0, seed=int(args.seed)
            )
            sim_backend: Any = make_stub_rollout_backend(
                gamma=0.99, dt=dt, noise_std=noise_std, seed=int(args.seed) + 31337
            )
        else:
            bundle = load_v3_models_from_checkpoint(
                args.policy_ckpt, device=device, strict_v3=bool(args.strict_v3), load_wm=True
            )
            v3_info = bundle["v3_info"]
            policy_ckpt_sha = bundle["policy_ckpt_sha"]
            obs_history = int(bundle["obs_history"])
            stand_pelvis_z = float(bundle["stand_pelvis_z"])
            q0_full_np = bundle["q0_full_np"]
            dt = float(bundle["dt"])
            wm_backend = WorldModelRolloutBackend(
                bundle["wm"],
                bundle["policy"],
                bundle["heads"],
                bundle["target_critic"],
                gamma=0.99,
                dt=dt,
                default_ds_hold_s=_DEFAULT_DS_HOLD_S,
                imag_step=bundle["imag_step"],
            )
            live_env = build_live_footstep_env(
                bundle["config"],
                num_envs=min(64, num_samples),
                device=device,
                seed=int(args.seed),
            )
            sim_backend = RealSimRolloutBackend(
                env=live_env,
                policy=bundle["policy"],
                target_critic=bundle["target_critic"],
                heads=bundle["heads"],
                state_spec=bundle["state_spec"],
                gamma=0.99,
                dt=dt,
                default_ds_hold_s=_DEFAULT_DS_HOLD_S,
                stand_pelvis_z=stand_pelvis_z,
                command_name="motion",
            )

        kl_max = float(args.kl_bc_max)
        cur_w_kl = float(args.current_w_kl_bc)
        rl_cfg = FootstepSamplerRLCfg(
            horizon=horizon,
            dt=dt,
            w_kl_bc=cur_w_kl,
            kl_bc_min=min(0.02, kl_max),
            kl_bc_max=kl_max,
            sim_corr_num_samples=num_samples,
            sim_corr_min_spearman=float(args.min_spearman),
            sim_corr_min_top1=float(args.min_top1),
            sim_corr_kl_boost=float(args.kl_boost),
            require_strict_v3=bool(args.strict_v3),
        )
        trainer = SamplerRLTrainer(
            actor,
            wm_backend,
            cfg=rl_cfg,
            sim_backend=sim_backend,
            policy_ckpt_sha=policy_ckpt_sha,
            device=device,
        )
        sample_batch = load_start_source(
            args.data,
            use_contact_xi=actor.use_contact_xi,
            num_waypoints=actor.num_waypoints,
            num_obs_slots=actor.num_obs_slots,
            obs_history=obs_history,
            device=device,
            base_seed=int(args.seed),
            q0_full=q0_full_np,
            stand_pelvis_z=stand_pelvis_z,
        )
        sb = sample_batch(num_samples, 0)
        corr = trainer.run_sim_correlation_check(
            sb,
            num_candidates=num_candidates,
            deterministic_modes=True,
            horizon=horizon,
            score_key="total_return",
            generator=gen,
            apply_kl_tighten=False,
        )

        report: dict[str, Any] = {
            "command": "check-corr",
            "ckpt": str(ckpt_path),
            "policy_ckpt": str(args.policy_ckpt) if args.policy_ckpt is not None else None,
            "policy_ckpt_sha": policy_ckpt_sha,
            "v3_validation": v3_info,
            "stub": use_stub,
            "stub_noise_std": noise_std if use_stub else None,
            "min_spearman": float(args.min_spearman),
            "min_top1": float(args.min_top1),
            "current_w_kl_bc": cur_w_kl,
            "kl_boost": float(args.kl_boost),
            "kl_bc_max": kl_max,
            "device": device,
            "seed": int(args.seed),
            **corr,
            "elapsed_s": float(time.perf_counter() - t_start),
        }

        if args.out_json is not None:
            _write_json(args.out_json, report)

        status = "PASS" if bool(report["passed"]) else "FAIL"
        print(
            f"[check-corr] {status} mode={'stub' if use_stub else 'wm_vs_sim'} "
            f"n={num_samples} M={num_candidates} H={horizon} "
            f"spearman={_fmt_float(report['spearman'])} (>={args.min_spearman:.2f}) "
            f"top1={_fmt_float(report['top1_agreement'])} (>={args.min_top1:.2f}) "
            f"pearson={_fmt_float(report['pearson'])} "
            f"kl_tighten={report['kl_tighten_recommended']} "
            f"suggested_w_kl_bc={_fmt_float(report['suggested_w_kl_bc'])}",
            flush=True,
        )
        if args.out_json is not None:
            print(f"[check-corr] report -> {args.out_json}", flush=True)
        return report
    finally:
        if live_env is not None and hasattr(live_env, "close"):
            live_env.close()


# ---------------------------------------------------------------------------
# 7. Subcommand: export
# ---------------------------------------------------------------------------


def run_export(args: argparse.Namespace) -> dict[str, Any]:
    """Export ``FootstepSamplerNet`` checkpoint to verified ONNX + pure NumPy ``.npz``."""
    _ensure_repo_src_on_path()
    t_start = time.perf_counter()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Sampler checkpoint not found: {ckpt_path}")

    import torch

    from supermimic.policy.footstep_planner_net import FootstepSamplerNet

    raw_ckpt = torch.load(os.fspath(ckpt_path), map_location="cpu", weights_only=False)
    model = FootstepSamplerNet.from_checkpoint(raw_ckpt, map_location="cpu").eval()
    provenance = _extract_ckpt_provenance(raw_ckpt) if isinstance(raw_ckpt, Mapping) else {}

    report = export_sampler_artifacts(
        model,
        onnx_out=args.onnx_out,
        numpy_out=args.numpy_out,
        opset=int(args.opset),
        max_ir_version=int(args.max_ir_version),
        atol=float(args.atol),
        seed=0,
        landability_npz=args.landability_npz,
        benchmark_iters=int(args.benchmark_iters),
        warmup_iters=int(args.warmup_iters),
        num_obstacles=int(args.num_obstacles),
        ckpt_label=str(ckpt_path),
        provenance=provenance,
    )
    report["command"] = "export"
    report["elapsed_s"] = float(time.perf_counter() - t_start)

    _print_export_summary("export", report)
    if args.out_json is not None:
        _write_json(args.out_json, report)
        print(f"[export] report -> {args.out_json}", flush=True)
    return report


# ---------------------------------------------------------------------------
# 8. CLI Parser & Entrypoint (Locked M3 Contract)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build top-level parser with ``train``, ``eval``, ``check-corr``, and ``export``."""
    parser = argparse.ArgumentParser(
        prog="train_footstep_sampler_rl.py",
        description="Stage 2 derivative-free RL fine-tuning CLI for FootstepSamplerNet (M3).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- train ----
    p_tr = sub.add_parser(
        "train",
        help="Fine-tune FootstepSamplerNet with PPO or REINFORCE.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_tr.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints & reports.")
    p_tr.add_argument("--backend", choices=("wm", "sim", "stub"), default="wm", help="Closed-loop rollout backend.")
    p_tr.add_argument("--algo", choices=("ppo", "reinforce"), default="ppo", help="RL update algorithm.")
    p_tr.add_argument(
        "--bc-ckpt",
        type=str,
        default=None,
        help="Stage 1 BC FootstepSamplerNet .pt checkpoint (required for wm/sim unless --init-fresh).",
    )
    p_tr.add_argument("--init-fresh", action="store_true", help="Initialize actor randomly instead of from --bc-ckpt.")
    p_tr.add_argument(
        "--policy-ckpt",
        type=str,
        default=None,
        help="Frozen footstep_walk_v3 .pt checkpoint (read-only; validated even under --backend stub).",
    )
    p_tr.add_argument("--landability-ckpt", type=str, default=None, help="Optional frozen real_sim LandabilityHead .pt.")
    p_tr.add_argument("--no-landability", action="store_true", help="Disable LandabilityHead safety reward term.")
    p_tr.add_argument(
        "--strict-v3",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require strict footstep_walk_v3 checkpoint (twin 213-D critic, target_critic, wm.contact_head).",
    )
    p_tr.add_argument(
        "--require-sha-match",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require LandabilityHead policy_ckpt_sha to match --policy-ckpt SHA-256.",
    )
    p_tr.add_argument(
        "--use-contact-xi",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include 6-D normalized contact xi in fresh actor obs_state (40-D vs 34-D).",
    )
    p_tr.add_argument(
        "--no-contact-xi",
        action="store_false",
        dest="use_contact_xi",
        help="Alias for --no-use-contact-xi (use 34-D obs_state).",
    )
    p_tr.add_argument("--data", type=str, default=None, help="Optional BC .npz or replay .pt start-state source.")
    p_tr.add_argument("--steps", type=int, default=200, help="Number of RL training iterations.")
    p_tr.add_argument("--batch-size", type=int, default=256, help="Start-state batch size per step.")
    p_tr.add_argument("--horizon", type=int, default=36, help="Closed-loop rollout horizon in ticks.")
    p_tr.add_argument("--replan-period-s", type=float, default=0.08, help="Mid-swing replan period in seconds.")
    p_tr.add_argument("--gamma", type=float, default=0.99, help="Discount factor.")
    p_tr.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda.")
    p_tr.add_argument("--ppo-epochs", type=int, default=4, help="PPO update epochs per step.")
    p_tr.add_argument("--num-minibatches", type=int, default=4, help="PPO minibatches per epoch.")
    p_tr.add_argument("--ppo-clip", type=float, default=0.2, help="PPO ratio clip epsilon.")
    p_tr.add_argument("--lr-actor", type=float, default=1.0e-4, help="Actor AdamW learning rate.")
    p_tr.add_argument("--lr-critic", type=float, default=3.0e-4, help="Privileged critic AdamW learning rate.")
    p_tr.add_argument(
        "--lr-schedule",
        choices=("constant", "cosine"),
        default="constant",
        help="Learning rate schedule across --steps.",
    )
    p_tr.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.15,
        help="Final LR multiplier under --lr-schedule cosine.",
    )
    p_tr.add_argument(
        "--target-kl",
        type=float,
        default=0.05,
        help="PPO per-epoch approx-KL early-stop threshold (<= 0 disables).",
    )
    p_tr.add_argument("--w-path-progress", type=float, default=2.0, help="Path progress reward weight.")
    p_tr.add_argument("--w-path-lat", type=float, default=2.0, help="Path lateral tracking penalty weight.")
    p_tr.add_argument("--w-wm-return", type=float, default=1.0, help="Closed-loop WM return reward weight.")
    p_tr.add_argument("--w-v-h", type=float, default=1.0, help="Terminal twin target_critic V_H weight.")
    p_tr.add_argument(
        "--w-far-obs-dcbf",
        type=float,
        default=3.0,
        help="Dynamic obstacle tube DCBF penalty weight (u_1..u_4 by default).",
    )
    p_tr.add_argument(
        "--w-landability",
        type=float,
        default=2.0,
        help="Frozen real_sim LandabilityHead safety margin reward weight.",
    )
    p_tr.add_argument("--w-kl-bc", type=float, default=0.2, help="Initial KL-to-BC trust-region weight.")
    p_tr.add_argument("--kl-bc-target", type=float, default=0.15, help="Target KL-to-BC for adaptive scheduling.")
    p_tr.add_argument("--kl-bc-min", type=float, default=0.02, help="Minimum adaptive KL-to-BC weight.")
    p_tr.add_argument("--no-adaptive-kl", action="store_true", help="Disable adaptive w_kl_bc scheduling.")
    p_tr.add_argument("--w-ent-pi", type=float, default=0.05, help="Discrete mode-weight entropy bonus weight.")
    p_tr.add_argument("--w-ent-cont", type=float, default=0.01, help="Continuous Gaussian entropy bonus weight.")
    p_tr.add_argument(
        "--best-ema-alpha",
        type=float,
        default=1.0,
        help="EMA alpha in (0, 1] for best checkpoint tracking (1.0 = single-step reward_mean).",
    )
    p_tr.add_argument(
        "--sim-corr-interval",
        type=int,
        default=50,
        help="Run WM-vs-sim rank correlation check every N steps (0 disables).",
    )
    p_tr.add_argument("--sim-corr-num-samples", type=int, default=64, help="States evaluated per correlation check.")
    p_tr.add_argument("--save-every", type=int, default=50, help="Save sampler_rl_ckpt.pt every N steps (0 = end only).")
    p_tr.add_argument("--resume", type=str, default=None, help="Resume full RL trainer state from .pt checkpoint.")
    p_tr.add_argument("--device", type=str, default="auto", help="PyTorch device ('auto', 'cpu', 'cuda:0').")
    p_tr.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_tr.add_argument("--num-envs", type=int, default=64, help="Parallel MuJoCo Warp env count for --backend sim.")
    p_tr.add_argument("--no-export", action="store_true", help="Skip ONNX and NumPy export after training.")
    p_tr.add_argument(
        "--export-atol",
        type=float,
        default=1.0e-5,
        help="Max abs parity tolerance vs PyTorch for post-training ONNX/NumPy export.",
    )
    p_tr.add_argument(
        "--benchmark-iters",
        type=int,
        default=0,
        help="If > 0, run pure-NumPy joint CPU latency benchmark after training.",
    )

    # ---- eval ----
    p_ev = sub.add_parser(
        "eval",
        help="Evaluate a FootstepSamplerNet checkpoint on wm, sim, or stub backend.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_ev.add_argument("--ckpt", type=str, required=True, help="Path to sampler checkpoint .pt.")
    p_ev.add_argument("--ref-ckpt", type=str, default=None, help="Optional reference BC checkpoint .pt for KL & delta.")
    p_ev.add_argument("--backend", choices=("wm", "sim", "stub"), default="wm", help="Rollout evaluation backend.")
    p_ev.add_argument("--policy-ckpt", type=str, default=None, help="Frozen footstep_walk_v3 .pt checkpoint.")
    p_ev.add_argument("--landability-ckpt", type=str, default=None, help="Optional frozen real_sim LandabilityHead .pt.")
    p_ev.add_argument("--no-landability", action="store_true", help="Disable LandabilityHead scoring.")
    p_ev.add_argument(
        "--strict-v3",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require strict footstep_walk_v3 checkpoint.",
    )
    p_ev.add_argument(
        "--require-sha-match",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require LandabilityHead policy_ckpt_sha match.",
    )
    p_ev.add_argument("--data", type=str, default=None, help="Optional BC .npz or replay .pt start-state source.")
    p_ev.add_argument("--num-samples", type=int, default=256, help="Total start states to evaluate.")
    p_ev.add_argument("--batch-size", type=int, default=128, help="Evaluation chunk batch size.")
    p_ev.add_argument("--horizon", type=int, default=36, help="Closed-loop rollout horizon in ticks.")
    p_ev.add_argument("--deterministic", action="store_true", help="Use deterministic mode/mean action decoding.")
    p_ev.add_argument("--device", type=str, default="auto", help="PyTorch device ('auto', 'cpu', 'cuda:0').")
    p_ev.add_argument("--seed", type=int, default=123, help="Deterministic RNG seed.")
    p_ev.add_argument("--out-json", type=str, default=None, help="Optional output JSON report path.")

    # ---- check-corr ----
    p_cc = sub.add_parser(
        "check-corr",
        help="Measure WM vs real-sim (or --stub) rank correlation and top-1 agreement.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_cc.add_argument("--ckpt", type=str, required=True, help="Path to sampler checkpoint .pt.")
    p_cc.add_argument("--policy-ckpt", type=str, default=None, help="Frozen footstep_walk_v3 .pt checkpoint.")
    p_cc.add_argument("--stub", action="store_true", help="Use deterministic synthetic stub WM vs noisy stub sim.")
    p_cc.add_argument("--stub-noise-std", type=float, default=0.05, help="Gaussian noise std for stub sim scores.")
    p_cc.add_argument(
        "--strict-v3",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require strict footstep_walk_v3 checkpoint.",
    )
    p_cc.add_argument("--data", type=str, default=None, help="Optional BC .npz or replay .pt start-state source.")
    p_cc.add_argument("--num-samples", type=int, default=128, help="Number of start states to evaluate.")
    p_cc.add_argument("--num-candidates", type=int, default=3, help="Candidates evaluated per start state (>= 2).")
    p_cc.add_argument("--horizon", type=int, default=36, help="Closed-loop rollout horizon in ticks.")
    p_cc.add_argument("--min-spearman", type=float, default=0.60, help="Minimum passing Spearman rank correlation.")
    p_cc.add_argument("--min-top1", type=float, default=0.50, help="Minimum passing top-1 candidate agreement.")
    p_cc.add_argument("--current-w-kl-bc", type=float, default=0.2, help="Current KL-to-BC weight for recommendation.")
    p_cc.add_argument("--kl-boost", type=float, default=1.5, help="Multiplicative boost when correlation fails gate.")
    p_cc.add_argument("--kl-bc-max", type=float, default=5.0, help="Upper cap on suggested_w_kl_bc.")
    p_cc.add_argument(
        "--fail-on-threshold",
        action="store_true",
        help="Exit with code 2 when correlation gate fails (not passed).",
    )
    p_cc.add_argument("--device", type=str, default="auto", help="PyTorch device ('auto', 'cpu', 'cuda:0').")
    p_cc.add_argument("--seed", type=int, default=456, help="Deterministic RNG seed.")
    p_cc.add_argument("--out-json", type=str, default=None, help="Optional output JSON report path.")

    # ---- export ----
    p_ex = sub.add_parser(
        "export",
        help="Export sampler checkpoint to ONNX (IR <= 9) and pure-NumPy .npz + CPU benchmark.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_ex.add_argument("--ckpt", type=str, required=True, help="Path to sampler checkpoint .pt.")
    p_ex.add_argument("--onnx-out", type=str, required=True, help="Output ONNX file path.")
    p_ex.add_argument("--numpy-out", type=str, required=True, help="Output pure-NumPy .npz file path.")
    p_ex.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    p_ex.add_argument("--max-ir-version", type=int, default=9, help="Maximum ONNX IR version.")
    p_ex.add_argument("--atol", type=float, default=1.0e-5, help="Max abs parity tolerance vs PyTorch.")
    p_ex.add_argument(
        "--landability-npz",
        type=str,
        default=None,
        help="Optional NumpyLandabilityHead .npz for joint CPU benchmark.",
    )
    p_ex.add_argument(
        "--benchmark-iters",
        type=int,
        default=0,
        help="If > 0, run pure-NumPy joint CPU latency benchmark (Sampler B=1 + Landability B=3).",
    )
    p_ex.add_argument("--warmup-iters", type=int, default=50, help="Warmup iterations for CPU latency benchmark.")
    p_ex.add_argument("--num-obstacles", type=int, default=3, help="Active obstacle slots used in CPU benchmark.")
    p_ex.add_argument("--out-json", type=str, default=None, help="Optional output JSON report path.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning ``0`` on success (or ``2`` for ``check-corr --fail-on-threshold``)."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cmd = str(args.command)
    if cmd == "train":
        run_train(args)
        return 0
    if cmd == "eval":
        run_eval(args)
        return 0
    if cmd == "check-corr":
        report = run_check_corr(args)
        if bool(args.fail_on_threshold) and not bool(report["passed"]):
            return _CHECK_CORR_FAIL_EXIT_CODE
        return 0
    if cmd == "export":
        run_export(args)
        return 0
    raise ValueError(f"Unknown command: {cmd!r}")


__all__ = [
    "benchmark_joint_cpu_latency",
    "build_arg_parser",
    "build_live_footstep_env",
    "export_sampler_artifacts",
    "generate_synthetic_start_batch",
    "load_start_source",
    "load_v3_models_from_checkpoint",
    "main",
    "make_stub_rollout_backend",
    "run_check_corr",
    "run_eval",
    "run_export",
    "run_train",
    "validate_policy_ckpt_readonly",
]


if __name__ == "__main__":
    raise SystemExit(main())
