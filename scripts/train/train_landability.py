#!/usr/bin/env python3
"""Milestone M1 (Gen 0b) CLI for pure real-sim ``LandabilityHead`` collection, training, eval, and export.

Subcommands:
  collect    Roll out a discrete 17-D ``footstep_walk`` policy (default ``footstep_walk_v3``) in
             MuJoCo Warp with ``ReplayRecorder(record_step_outcomes=True)`` and optional boundary
             exploration to save a pure ``label_source == "real_sim"`` ``StepOutcomeBuffer`` ``.pt``.
  train      Train & post-hoc temperature-calibrate ``LandabilityHead`` on one or more ``.pt``
             buffers sharing an identical ``policy_ckpt_sha`` (hard-rejects v2/v3 label mixing and
             non-``real_sim`` provenance), write ``landability_ckpt.pt``, ``metrics.json``,
             ``gate_report.txt``, and optionally export ONNX (IR <= 9), pure NumPy ``.npz``, and a
             ``25 x 25`` heatmap ``.npz`` (+ optional ``.png``).
  eval       Evaluate a trained ``landability_ckpt.pt`` on one or more ``.pt`` buffers with
             bucketed metrics (``unpushed``, ``pushed``, ``retargeted``, ``not_retargeted``,
             ``mid_swing``, ``step_start``), optional online ``StepOutcomeThresholds`` overrides,
             and exit-gate comparison table.
  export     Export a trained ``landability_ckpt.pt`` to ONNX (IR <= 9), pure NumPy ``.npz``,
             and/or a ``25 x 25`` ``query_grid`` heatmap ``.npz`` (+ optional ``.png``), with
             optional CPU latency benchmarking.
  pipeline   Chain ``collect -> train`` (including exports) into ``--out-dir`` (aliases:
             ``collect-and-train``, ``run``).

Hard invariants:
  * ZERO eager ``mjlab``, ``mujoco``, ``supermimic.envs``, ``supermimic.data.recorder``, or
    ``supermimic.config`` imports at module import time or inside ``train`` / ``eval`` / ``export``.
  * Inside ``collect``, ``supermimic.envs`` is always imported before ``supermimic.data.recorder``
    to avoid the pre-existing circular import order.
  * Strict provenance isolation (Decisions C3 / D2): legacy ``footstep_walk_v2`` checkpoints are
    loaded as ``Policy`` weights directly (NEVER via v3 ``Trainer --resume``), emit a prominent
    ``WARNING``, and stamp their own independent ``policy_ckpt_sha`` and
    ``policy_generation="footstep_walk_v2"``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Mirror LandabilityCfg / StepOutcomeThresholds defaults locally so `--help` and module import
# never trigger torch / mjlab / mujoco / supermimic.config initialization.
_DEFAULT_HIDDEN_DIMS = "128,128"
_DEFAULT_ACTIVATION = "silu"
_DEFAULT_DROPOUT = 0.0
_DEFAULT_SOFTPLUS_BETA = 1.0
_DEFAULT_XI_NOISE_STD = 0.05
_DEFAULT_XI_DROPOUT_PROB = 0.15
_DEFAULT_W_FEASIBLE_BCE = 1.0
_DEFAULT_W_MARGIN_HUBER = 1.0
_DEFAULT_MARGIN_WEIGHTS = "1.0,1.0,1.0,1.0,1.0,1.0"
_DEFAULT_MARGIN_HUBER_BETA = 0.1
_DEFAULT_W_FALL_BCE = 1.0
_DEFAULT_POS_WEIGHT_MAX = 10.0
_DEFAULT_LR = 1.0e-3
_DEFAULT_MIN_LR_RATIO = 0.05
_DEFAULT_WEIGHT_DECAY = 1.0e-4
_DEFAULT_GRAD_CLIP = 1.0
_DEFAULT_BATCH_SIZE = 512
_DEFAULT_EPOCHS = 30
_DEFAULT_VAL_FRACTION = 0.15
_DEFAULT_SEED = 42
_DEFAULT_ECE_NUM_BINS = 15
_DEFAULT_HIGH_RISK_TILT_DEG = 20.0
_DEFAULT_DECISION_THRESHOLD = 0.5
_DEFAULT_GATE_AUROC_MIN = 0.88
_DEFAULT_GATE_ECE_MAX = 0.05
_DEFAULT_GATE_HIGH_RISK_FPR_MAX = 0.05
_DEFAULT_BUFFER_CAPACITY = 262144
_DEFAULT_BOUNDARY_EXPLORE_RATIO = 0.20
_DEFAULT_COLLECT_MIX = "legacy"
_DEFAULT_CALIB_BUCKETS = "natural,unknown"
_DEFAULT_STEP_SCALE = 1.0
_DEFAULT_BOUNDARY_STEP_SCALE = 1.0
_DEFAULT_RETARGET_PROB = 0.25
_DEFAULT_ACTION_NOISE_STD = 0.03
_DEFAULT_PUSH_SCALE = 0.85
_DEFAULT_PUSH_DV_XY = 0.45
_DEFAULT_MU_MIN = 0.20
_DEFAULT_MU_MAX = 1.35
_DEFAULT_ONNX_OPSET = 17
_DEFAULT_MAX_IR_VERSION = 9
_DEFAULT_ATOL = 1.0e-5
_DEFAULT_GRID_SIZE = 25
_DEFAULT_STEP_DURATION = 0.42
_DEFAULT_NOMINAL_STAND_Z = 0.757
_DEFAULT_NOMINAL_STANCE_W = 0.24
_SCHEMA_VERSION = 1
_LABEL_SOURCE_REAL_SIM = "real_sim"
_BUCKET_ORDER = (
    "unpushed",
    "pushed",
    "retargeted",
    "not_retargeted",
    "mid_swing",
    "step_start",
)
_PROVENANCE_BUCKET_ORDER = (
    "bucket=natural",
    "bucket=momentum",
    "bucket=uniform",
    "bucket=boundary",
    "bucket=unknown",
    "src_u1=natural_bout",
    "src_u1=natural_iid",
    "src_u1=momentum_break",
    "src_u1=uniform",
    "src_u1=boundary",
    "src_u1=unknown",
)


def _ensure_repo_src_on_path() -> None:
    """Add repository ``src/`` to ``sys.path`` when invoked outside an editable install."""
    src_dir = Path(__file__).resolve().parents[2] / "src"
    if src_dir.is_dir():
        src_str = str(src_dir)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)


def _parse_int_tuple(raw: str, *, name: str) -> tuple[int, ...]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError(f"--{name} must contain at least one positive integer, got {raw!r}")
    vals = tuple(int(p) for p in parts)
    if any(v <= 0 for v in vals):
        raise ValueError(f"--{name} entries must be > 0, got {vals!r}")
    return vals


def _parse_float_tuple(raw: str, *, name: str, expected_len: int) -> tuple[float, ...]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != expected_len:
        raise ValueError(
            f"--{name} expects {expected_len} comma-separated floats, got {len(parts)} ({raw!r})"
        )
    vals = tuple(float(p) for p in parts)
    if any(not math.isfinite(v) for v in vals):
        raise ValueError(f"--{name} entries must be finite floats, got {vals!r}")
    return vals


def _parse_range_pair(raw: str, *, name: str) -> tuple[float, float]:
    lo, hi = _parse_float_tuple(raw, name=name, expected_len=2)
    if not (hi > lo):
        raise ValueError(f"--{name} requires lo < hi, got ({lo}, {hi})")
    return lo, hi


def _opt_tuple2(val: Any) -> tuple[float, float] | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return (float(val[0]), float(val[1]))
    raise ValueError(f"Expected 2-element range or None, got {val!r}")


def _resolve_device(device_arg: str) -> str:
    import torch

    if device_arg == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(device_arg)


def _make_landability_cfg(**kwargs: Any) -> Any:
    """Instantiate ``LandabilityCfg`` from ``world_model.landability`` (zero mjlab/mujoco)."""
    _ensure_repo_src_on_path()
    from supermimic.world_model.landability import LandabilityCfg

    return LandabilityCfg(**kwargs)


def _build_thresholds_override(args: argparse.Namespace, *, base: Any = None) -> Any:
    """Build ``StepOutcomeThresholds`` if any threshold override flag is supplied, else ``None``."""
    _ensure_repo_src_on_path()
    from supermimic.data.step_outcome_buffer import (
        DEFAULT_STEP_OUTCOME_THRESHOLDS,
        StepOutcomeThresholds,
    )

    max_tilt_deg = getattr(args, "max_tilt_deg", None)
    max_land_xy = getattr(args, "max_land_xy", None)
    max_land_yaw = getattr(args, "max_land_yaw", None)
    max_slip = getattr(args, "max_slip", None)
    max_torque = getattr(args, "max_torque_ratio", None)
    if all(v is None for v in (max_tilt_deg, max_land_xy, max_land_yaw, max_slip, max_torque)):
        return None

    for flag_name, val in (
        ("--max-tilt-deg", max_tilt_deg),
        ("--max-land-xy", max_land_xy),
        ("--max-land-yaw", max_land_yaw),
        ("--max-slip", max_slip),
        ("--max-torque-ratio", max_torque),
    ):
        if val is not None and (not math.isfinite(float(val)) or float(val) <= 0.0):
            raise ValueError(f"{flag_name} must be finite and > 0, got {val!r}")

    if isinstance(base, StepOutcomeThresholds):
        ref = base
    elif isinstance(base, dict):
        ref = StepOutcomeThresholds.from_dict(base)
    else:
        ref = DEFAULT_STEP_OUTCOME_THRESHOLDS

    return StepOutcomeThresholds(
        max_peak_tilt_rad=(
            ref.max_peak_tilt_rad if max_tilt_deg is None else math.radians(float(max_tilt_deg))
        ),
        max_e_land_xy_m=ref.max_e_land_xy_m if max_land_xy is None else float(max_land_xy),
        max_e_land_yaw_rad=ref.max_e_land_yaw_rad if max_land_yaw is None else float(max_land_yaw),
        max_slip_m=ref.max_slip_m if max_slip is None else float(max_slip),
        max_torque_ratio=ref.max_torque_ratio if max_torque is None else float(max_torque),
    )


def _json_safe(obj: Any) -> Any:
    """Recursively convert tensors, NumPy scalars/arrays, Paths, and dataclasses for JSON dump."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    # Duck-type NumPy scalars/arrays & PyTorch tensors without forcing eager imports.
    mod = type(obj).__module__
    if mod.startswith("numpy"):
        if hasattr(obj, "ndim") and obj.ndim == 0:
            return obj.item()
        if hasattr(obj, "tolist"):
            return obj.tolist()
        if hasattr(obj, "item"):
            return obj.item()
    if mod.startswith("torch") and hasattr(obj, "detach"):
        t = obj.detach().cpu()
        return t.item() if t.ndim == 0 else t.tolist()
    return str(obj)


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


def _format_bucket_table(metrics: dict[str, Any]) -> str:
    """Format compact ASCII table summarizing overall + bucketed evaluation metrics."""
    rows: list[tuple[str, dict[str, Any]]] = [("all", metrics)]
    buckets = metrics.get("buckets")
    if isinstance(buckets, dict):
        seen: set[str] = set()
        for bname in _BUCKET_ORDER:
            if bname in buckets and isinstance(buckets[bname], dict):
                rows.append((bname, buckets[bname]))
                seen.add(bname)
        for bname in _PROVENANCE_BUCKET_ORDER:
            if bname in buckets and isinstance(buckets[bname], dict):
                if int(buckets[bname].get("count", 0)) > 0:
                    rows.append((bname, buckets[bname]))
                seen.add(bname)
        for bname, bm in sorted(buckets.items()):
            if bname not in seen and isinstance(bm, dict):
                bstr = str(bname)
                is_prov = bstr.startswith(("bucket=", "src_u1="))
                if (not is_prov) or int(bm.get("count", 0)) > 0:
                    rows.append((bstr, bm))

    name_w = max(16, max((len(name) for name, _ in rows), default=16))
    header = (
        f"{'bucket':{name_w}s} {'count':>8s} {'pos_rate':>9s} {'auroc':>8s} {'ece':>8s} "
        f"{'brier':>8s} {'hr_fpr':>8s} {'hr_fp/n':>11s} {'fall_auc':>9s}"
    )
    lines = [header, "-" * len(header)]

    for name, m in rows:
        cnt = int(m.get("count", 0))
        hr_n = int(m.get("num_high_risk", 0))
        hr_fp = int(m.get("num_high_risk_fp", m.get("num_false_positive", 0)))
        hr_frac = f"{hr_fp}/{hr_n}"
        pos_rate = m.get("pos_rate", m.get("feasible_rate"))
        lines.append(
            f"{name:{name_w}s} {cnt:8d} {_fmt_float(pos_rate):>9s} "
            f"{_fmt_float(m.get('auroc')):>8s} {_fmt_float(m.get('ece')):>8s} "
            f"{_fmt_float(m.get('brier')):>8s} {_fmt_float(m.get('high_risk_fpr')):>8s} "
            f"{hr_frac:>11s} {_fmt_float(m.get('fall_auroc')):>9s}"
        )

    return "\n".join(lines)


def _load_buffers_with_wrapper_meta(
    paths: Sequence[Path],
    *,
    require_nonempty_sha: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Single-pass load & merge of ``.pt`` buffers plus optional wrapper provenance tags."""
    import torch

    from supermimic.world_model.landability_trainer import (
        load_and_merge_step_outcome_buffers,
        load_step_outcome_payload,
    )

    buffers = []
    generations: list[str] = []
    ckpt_paths: list[str] = []
    for p in paths:
        raw = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            gen = raw.get("policy_generation")
            if isinstance(gen, str) and gen:
                generations.append(gen)
            cp = raw.get("policy_ckpt_path")
            if isinstance(cp, str) and cp:
                ckpt_paths.append(cp)
        buffers.append(load_step_outcome_payload(raw, map_location="cpu"))

    merged = load_and_merge_step_outcome_buffers(
        buffers,
        require_nonempty_sha=require_nonempty_sha,
    )
    uniq_gen = sorted(set(generations))
    meta = {
        "policy_generation": uniq_gen[0] if len(uniq_gen) == 1 else (",".join(uniq_gen) or ""),
        "policy_generations": uniq_gen,
        "policy_ckpt_paths": sorted(set(ckpt_paths)),
    }
    return merged, meta


def detect_policy_checkpoint_generation(ck: dict[str, Any]) -> dict[str, Any]:
    """Inspect a loaded SuperMimic checkpoint dict and classify ``footstep_walk`` ``v3`` vs ``v2``.

    Raises:
        ValueError: If ``ck`` is not a valid discrete 17-D ``footstep_walk`` policy checkpoint.
    """
    if not isinstance(ck, dict) or not isinstance(ck.get("policy"), dict):
        raise TypeError("Expected checkpoint dict containing a 'policy' state_dict.")

    pol_sd: dict[str, Any] = ck["policy"]
    cfg = ck.get("config") if isinstance(ck.get("config"), dict) else {}
    pol_cfg = cfg.get("policy") if isinstance(cfg.get("policy"), dict) else {}
    env_cfg = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    cri_cfg = cfg.get("critic") if isinstance(cfg.get("critic"), dict) else {}

    cmd_scale = pol_sd.get("cmd_scale")
    cmd_scale_is_17 = cmd_scale is not None and tuple(getattr(cmd_scale, "shape", ())) == (17,)
    is_fs_cfg = bool(
        cfg.get("footstep_walk", False)
        or pol_cfg.get("footstep_walk", False)
        or env_cfg.get("footstep_walk", False)
    )
    if not (is_fs_cfg or cmd_scale_is_17):
        gdim = pol_cfg.get("goal_dim", "unknown")
        raise ValueError(
            "Checkpoint is not a discrete 17-D footstep_walk checkpoint "
            f"(goal_dim={gdim!r}, footstep_walk=False). "
            "Train a v3 checkpoint with `bash scripts/train/train_footstep_walk.sh` first."
        )

    wm_sd = ck.get("wm") if isinstance(ck.get("wm"), dict) else {}
    cri_sd = ck.get("critic") if isinstance(ck.get("critic"), dict) else {}

    has_contact_head = any(str(k).startswith("contact_head.") for k in wm_sd)
    has_twin_critic = any(str(k).startswith("mlp2.") for k in cri_sd)
    has_critic_layernorm = any(
        str(k).startswith("mlp.net.1.") and getattr(v, "ndim", 0) == 1 for k, v in cri_sd.items()
    )
    has_target_critic = isinstance(ck.get("target_critic"), dict)
    has_footstep_curriculum = isinstance(ck.get("footstep_curriculum"), dict)

    cri_w0 = cri_sd.get("mlp.net.0.weight")
    critic_in_dim = (
        int(cri_w0.shape[1])
        if (cri_w0 is not None and getattr(cri_w0, "ndim", 0) == 2)
        else None
    )
    critic_err_dim = int(cri_cfg["err_dim"]) if "err_dim" in cri_cfg else None

    is_v3 = (
        has_contact_head
        or has_twin_critic
        or has_critic_layernorm
        or has_target_critic
        or has_footstep_curriculum
        or (critic_in_dim == 213)
        or (critic_err_dim == 84)
    )
    is_v2 = (not is_v3) and (
        critic_in_dim == 141
        or critic_err_dim == 12
        or (bool(cri_sd) and not has_twin_critic and not has_contact_head)
    )
    if is_v3:
        generation = "footstep_walk_v3"
    elif is_v2:
        generation = "footstep_walk_v2"
    else:
        generation = "footstep_walk_unknown"

    iteration_raw = ck.get("iteration")
    iteration = int(iteration_raw) if isinstance(iteration_raw, (int, float)) else None
    return {
        "generation": generation,
        "has_contact_head": bool(has_contact_head),
        "has_twin_critic": bool(has_twin_critic),
        "has_critic_layernorm": bool(has_critic_layernorm),
        "has_target_critic": bool(has_target_critic),
        "has_footstep_curriculum": bool(has_footstep_curriculum),
        "critic_in_dim": critic_in_dim,
        "critic_err_dim": critic_err_dim,
        "iteration": iteration,
    }


def _load_footstep_policy_from_dict(ck: dict[str, Any], device: str) -> tuple[Any, dict[str, Any]]:
    """Construct and load ``Policy`` weights directly from ``ck['policy']`` (never v3 ``--resume``)."""
    from supermimic.policy.nets import Policy, PolicyCfg

    cfg = ck.get("config") if isinstance(ck.get("config"), dict) else {}
    env_cfg = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    pc = dict(cfg.get("policy", {})) if isinstance(cfg.get("policy"), dict) else {}
    pc["footstep_walk"] = True
    pc.setdefault("history", int(env_cfg.get("obs_history", 15)))
    pc.setdefault("goal_dim", 17)
    valid_fields = {f.name for f in dataclasses.fields(PolicyCfg)}
    kwargs = {
        k: (tuple(v) if isinstance(v, list) else v) for k, v in pc.items() if k in valid_fields
    }
    policy = Policy(PolicyCfg(**kwargs)).to(device)
    policy.load_state_dict(ck["policy"], strict=True)
    policy.eval()
    policy.requires_grad_(False)
    return policy, cfg


def _build_nominal_base_state_np(swing_foot: str, step_duration: float) -> Any:
    """Build a physically realistic nominal 59-D standing/swing-start ``base_state`` in ``F_stance``."""
    import numpy as np

    is_left = swing_foot == "left"
    sign_y = 1.0 if is_left else -1.0
    t1 = max(0.30, float(step_duration))
    base = np.zeros(59, dtype=np.float32)
    # obs_state_core (29):
    # [0:3] e_mode
    base[0 if is_left else 1] = 1.0
    # [3:6] timing = [sin(pi*phi), cos(pi*phi), t_rem] at phi=0
    base[3:6] = (0.0, 1.0, t1)
    # [6:11] sw_pose = [x, y, z, cos, sin] in F_stance
    base[6:11] = (0.0, sign_y * _DEFAULT_NOMINAL_STANCE_W, 0.0, 1.0, 0.0)
    # [11:14] sw_vel = [0, 0, 0]
    # [14:19] pel_pose = [x, y, z, cos, sin] in F_stance
    base[14:19] = (
        0.0,
        0.5 * sign_y * _DEFAULT_NOMINAL_STANCE_W,
        _DEFAULT_NOMINAL_STAND_Z,
        1.0,
        0.0,
    )
    # [19:21] v_com_xy = [0, 0]
    # [21:23] xi_dcm_xy = pel_xy + v_com_xy / omega_0
    base[21:23] = (0.0, 0.5 * sign_y * _DEFAULT_NOMINAL_STANCE_W)
    # [23:26] proj_grav = [0, 0, -1]
    base[23:26] = (0.0, 0.0, -1.0)
    # [26:29] ang_vel_b = [0, 0, 0]
    # [29:41] q_legs (12): nominal G1 knees-bent stance (L 6-DoF, R 6-DoF)
    leg_nom = (-0.312, 0.0, 0.0, 0.669, -0.363, 0.0)
    base[29:41] = leg_nom + leg_nom
    # [41:53] dq_legs (12): zeros
    # [53:59] xi_contact (6): zeros (normalized center of CONTACT_XI_OFFSET)
    return base


def _select_representative_base_state(
    ds: Any,
    *,
    swing_foot: str = "auto",
    sample_index: int = 0,
    step_duration: float = _DEFAULT_STEP_DURATION,
) -> tuple[Any, float, str]:
    """Pick a 59-D ``base_state`` from ``LandabilityDataset`` or fall back to nominal standing."""
    import numpy as np

    if ds is not None and len(ds) > 0:
        feats = ds.features.detach().cpu().numpy()
        is_mid = ds.is_mid_swing.detach().cpu().numpy().astype(bool)
        is_left = feats[:, 0] > 0.5
        is_right = feats[:, 1] > 0.5
        if swing_foot == "left":
            cand = np.flatnonzero(is_left & (~is_mid))
            if cand.size == 0:
                cand = np.flatnonzero(is_left)
        elif swing_foot == "right":
            cand = np.flatnonzero(is_right & (~is_mid))
            if cand.size == 0:
                cand = np.flatnonzero(is_right)
        else:
            cand = np.flatnonzero((is_left | is_right) & (~is_mid))
            if cand.size == 0:
                cand = np.flatnonzero(is_left | is_right)
        if cand.size > 0:
            idx = int(cand[max(0, min(int(sample_index), int(cand.size) - 1))])
            row = feats[idx, :59].astype(np.float32, copy=True)
            sign_y = 1.0 if row[0] >= row[1] else -1.0
            foot_lbl = "left" if sign_y > 0.0 else "right"
            return row, sign_y, f"dataset[{idx}] ({foot_lbl}_swing)"

    eff_foot = "left" if swing_foot == "auto" else swing_foot
    sign_y = 1.0 if eff_foot == "left" else -1.0
    return (
        _build_nominal_base_state_np(eff_foot, step_duration),
        sign_y,
        f"nominal ({eff_foot}_swing)",
    )


def _save_heatmap_artifacts(
    model: Any,
    *,
    base_state_59: Any,
    swing_sign_y: float,
    npz_out: Path | None,
    png_out: Path | None,
    grid_size: int = _DEFAULT_GRID_SIZE,
    dx_range: tuple[float, float] | None = None,
    dy_range: tuple[float, float] | None = None,
    dpsi: float = 0.0,
    step_duration: float = _DEFAULT_STEP_DURATION,
    stop_1: float = 0.0,
    apply_kinematic_mask: bool = True,
    source_desc: str = "",
) -> dict[str, Any]:
    """Evaluate ``model.query_grid`` on a ``grid_size x grid_size`` mesh and save ``.npz`` / ``.png``."""
    import numpy as np
    import torch

    from supermimic.planner.types import (
        G1_MAX_DX_BWD,
        G1_MAX_DX_FWD,
        G1_MAX_LATERAL_Y,
        G1_MIN_LATERAL_Y,
    )

    n = int(grid_size)
    if n < 2:
        raise ValueError(f"--grid-size must be >= 2, got {grid_size}")

    dx_lo, dx_hi = (-float(G1_MAX_DX_BWD), float(G1_MAX_DX_FWD)) if dx_range is None else dx_range
    if dy_range is None:
        inner = max(0.05, float(G1_MIN_LATERAL_Y) - 0.05)
        outer = float(G1_MAX_LATERAL_Y) + 0.02
        dy_lo, dy_hi = (inner, outer) if swing_sign_y > 0.0 else (-outer, -inner)
    else:
        dy_lo, dy_hi = dy_range

    dx_grid = np.linspace(dx_lo, dx_hi, n, dtype=np.float32)
    dy_grid = np.linspace(dy_lo, dy_hi, n, dtype=np.float32)

    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            base_t = torch.as_tensor(base_state_59, dtype=torch.float32, device=dev)
            dx_t = torch.as_tensor(dx_grid, dtype=torch.float32, device=dev)
            dy_t = torch.as_tensor(dy_grid, dtype=torch.float32, device=dev)
            grid_out = model.query_grid(
                base_t,
                dx_t,
                dy_t,
                dpsi=float(dpsi),
                T_1=float(step_duration),
                stop_1=float(stop_1),
                has_u2=False,
                swing_sign_y=float(swing_sign_y),
                apply_kinematic_mask=bool(apply_kinematic_mask),
            )
    finally:
        model.train(was_training)

    meta = model.get_metadata() if hasattr(model, "get_metadata") else {}
    arrays: dict[str, Any] = {}
    for k, v in grid_out.items():
        arrays[k] = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    arrays["base_state"] = np.asarray(base_state_59, dtype=np.float32)
    arrays["dpsi"] = np.float32(dpsi)
    arrays["T_1"] = np.float32(step_duration)
    arrays["stop_1"] = np.float32(stop_1)
    arrays["swing_sign_y"] = np.float32(swing_sign_y)
    arrays["policy_ckpt_sha"] = np.array(str(meta.get("policy_ckpt_sha", "")))
    arrays["label_source"] = np.array(str(meta.get("label_source", _LABEL_SOURCE_REAL_SIM)))
    arrays["source_desc"] = np.array(str(source_desc))

    if npz_out is not None:
        npz_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz_out, **arrays)

    png_saved = False
    if png_out is not None:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print(
                f"[WARN] matplotlib is not installed; skipping heatmap PNG {png_out}",
                file=sys.stderr,
            )
        else:
            png_out.parent.mkdir(parents=True, exist_ok=True)
            valid = arrays["valid_mask"].astype(bool)
            fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
            panels = [
                ("masked_feasible_prob", "P(feasible) [masked]", 0.0, 1.0, "viridis"),
                (
                    "peak_tilt",
                    "Predicted peak_tilt (deg)",
                    0.0,
                    None,
                    "magma_r",
                ),
                ("e_land_xy", "Predicted e_land_xy (m)", 0.0, None, "magma_r"),
                ("p_fall", "Predicted p_fall", 0.0, 1.0, "inferno_r"),
            ]
            extent = [float(dy_grid[0]), float(dy_grid[-1]), float(dx_grid[0]), float(dx_grid[-1])]
            for ax, (key, title, vmin, vmax, cmap) in zip(axes.ravel(), panels, strict=True):
                mat = np.array(arrays[key], dtype=np.float32, copy=True)
                if key == "peak_tilt":
                    mat = np.degrees(mat)
                if key != "masked_feasible_prob":
                    mat = np.where(valid, mat, np.nan)
                im = ax.imshow(
                    mat,
                    origin="lower",
                    aspect="auto",
                    extent=extent,
                    vmin=vmin,
                    vmax=vmax,
                    cmap=cmap,
                )
                ax.set_title(title)
                ax.set_xlabel("dy in F_stance (m)")
                ax.set_ylabel("dx in F_stance (m)")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            foot_str = "L_swing" if swing_sign_y > 0.0 else "R_swing"
            fig.suptitle(
                f"LandabilityHead {n}x{n} ({foot_str}, dpsi={dpsi:.2f} rad, T1={step_duration:.2f} s)"
            )
            fig.savefig(png_out, dpi=150)
            plt.close(fig)
            png_saved = True

    valid_mask = arrays["valid_mask"].astype(bool)
    n_valid = int(valid_mask.sum())
    n_total = int(valid_mask.size)
    valid_p = arrays["feasible_prob"][valid_mask]
    return {
        "npz_path": str(npz_out) if npz_out is not None else None,
        "png_path": str(png_out) if (png_out is not None and png_saved) else None,
        "shape": [n, n],
        "valid_cells": n_valid,
        "total_cells": n_total,
        "valid_frac": float(n_valid / max(n_total, 1)),
        "mean_valid_p_feasible": float(valid_p.mean()) if n_valid > 0 else float("nan"),
        "max_valid_p_feasible": float(valid_p.max()) if n_valid > 0 else float("nan"),
        "dpsi": float(dpsi),
        "T_1": float(step_duration),
        "swing_sign_y": float(swing_sign_y),
        "source_desc": source_desc,
    }


def _make_mixed_collect_command_cfg(
    orig_cfg: Any,
    *,
    mix_cfg: Any,
    boundary_step_scale: float = _DEFAULT_BOUNDARY_STEP_SCALE,
) -> Any:
    """Wrap ``FootstepWalkCommandCfg`` for A/B/C/D mixed-bucket collection with source tracking.

    Executes cleanly inside ``_resample_command`` and ``_update_command`` BEFORE
    ``observation_manager.compute()`` and ``recorder_manager.record_post_{reset,step}()`` so
    the policy goal, ``StepOutcomeAccumulator.start_query``, executed commands, and per-env
    command source labels stay 100% aligned without modifying any file under ``src/supermimic/envs/``.

    In 2-bucket ``legacy`` mode (``momentum == 0`` and ``uniform == 0``), all B and C branches are
    bypassed via cached Python booleans, preserving exact pre-change RNG consumption order and
    Python ``round(num_envs * boundary)`` env slicing while still exposing ``collect_step_source``.
    """
    import torch

    from supermimic.data.landability_collect_mix import (
        BUCKET_BOUNDARY,
        BUCKET_MOMENTUM,
        BUCKET_NATURAL,
        BUCKET_UNIFORM,
        SRC_BOUNDARY,
        SRC_MOMENTUM_BREAK,
        SRC_UNIFORM,
        SRC_UNKNOWN,
        assign_env_buckets,
        natural_source_code,
        sample_uniform_feasible_rel_step,
        update_source_slots,
    )
    from supermimic.envs.footstep_sampler import (
        BOUT_MIXED_RANDOM,
        MAX_LATERAL_REACH,
        MIN_LATERAL_CLEARANCE,
        MODE_DS_STOP,
        MODE_LEFT_SWING,
        NOMINAL_STANCE_WIDTH,
        STEP_DX_BACK_MAX,
        STEP_DX_FWD_MAX,
        STEP_DYAW_INWARD_MAX,
        STEP_DYAW_MAX,
        STEP_T_MAX,
        STEP_T_MIN,
        FootstepWalkCommand,
        FootstepWalkCommandCfg,
        _normalize_dt_tensor,
        _project_rel_step_feasible,
        _rot2d_inv,
        apply_world_rel_step,
        sample_relative_footstep,
    )

    b_scale = float(max(0.0, min(1.0, boundary_step_scale)))
    k_rej = int(mix_cfg.uniform_rejection_k)
    break_prob_fast = float(mix_cfg.break_prob_fast)
    break_prob_slow = float(mix_cfg.break_prob_slow)
    break_speed_thresh = float(mix_cfg.break_speed_thresh)
    break_abrupt_u1_prob = float(mix_cfg.break_abrupt_u1_prob)
    break_stop_prob = float(mix_cfg.break_stop_prob)
    uniform_abrupt_u1_prob = float(mix_cfg.uniform_abrupt_u1_prob)
    uniform_stop_prob = float(mix_cfg.uniform_stop_prob)
    is_legacy_mix = float(mix_cfg.momentum) == 0.0 and float(mix_cfg.uniform) == 0.0
    legacy_boundary_ratio = float(mix_cfg.boundary)

    def _sample_boundary_rel(
        swing_is_left: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = swing_is_left.shape[0]
        dev = swing_is_left.device
        dtype = torch.float32
        sign_y = torch.where(
            swing_is_left,
            torch.ones(m, device=dev, dtype=dtype),
            -torch.ones(m, device=dev, dtype=dtype),
        )
        s = b_scale
        u_fam = torch.rand(m, device=dev, dtype=dtype)
        m_long = u_fam < 0.25
        m_lat = (u_fam >= 0.25) & (u_fam < 0.50)
        m_yaw = (u_fam >= 0.50) & (u_fam < 0.75)

        # 1) Extreme forward / backward reach
        fwd_pick = torch.rand(m, device=dev) < 0.60
        dx_long = torch.where(
            fwd_pick,
            (0.28 + (STEP_DX_FWD_MAX - 0.28) * torch.rand(m, device=dev, dtype=dtype)) * s,
            (STEP_DX_BACK_MAX + 0.07 * torch.rand(m, device=dev, dtype=dtype)) * s,
        )
        lat_long = MIN_LATERAL_CLEARANCE + (
            MAX_LATERAL_REACH - MIN_LATERAL_CLEARANCE
        ) * torch.rand(m, device=dev, dtype=dtype)
        yaw_long = (
            STEP_DYAW_INWARD_MAX
            + (STEP_DYAW_MAX - STEP_DYAW_INWARD_MAX) * torch.rand(m, device=dev, dtype=dtype)
        ) * (0.75 * s)

        # 2) Extreme outward reach / tight inner clearance
        wide_pick = torch.rand(m, device=dev) < 0.55
        lat_ext_hi = NOMINAL_STANCE_WIDTH + (
            (0.30 - NOMINAL_STANCE_WIDTH)
            + (MAX_LATERAL_REACH - 0.30) * torch.rand(m, device=dev, dtype=dtype)
        ) * s
        lat_ext_lo = NOMINAL_STANCE_WIDTH - (
            (NOMINAL_STANCE_WIDTH - 0.19)
            + (0.19 - MIN_LATERAL_CLEARANCE) * torch.rand(m, device=dev, dtype=dtype)
        ) * s
        lat_lat = torch.where(wide_pick, lat_ext_hi, lat_ext_lo)
        dx_lat = (-0.20 + 0.54 * torch.rand(m, device=dev, dtype=dtype)) * s
        yaw_lat = (
            STEP_DYAW_INWARD_MAX
            + (STEP_DYAW_MAX - STEP_DYAW_INWARD_MAX) * torch.rand(m, device=dev, dtype=dtype)
        ) * s

        # 3) Extreme asymmetric yaw (outward near +0.45 rad or inward near -0.22 rad)
        out_yaw = torch.rand(m, device=dev) < 0.55
        yaw_yaw = torch.where(
            out_yaw,
            (0.30 + (STEP_DYAW_MAX - 0.30) * torch.rand(m, device=dev, dtype=dtype)) * s,
            (STEP_DYAW_INWARD_MAX + 0.08 * torch.rand(m, device=dev, dtype=dtype)) * s,
        )
        dx_yaw = (-0.18 + 0.50 * torch.rand(m, device=dev, dtype=dtype)) * s
        lat_yaw = MIN_LATERAL_CLEARANCE + (
            MAX_LATERAL_REACH - MIN_LATERAL_CLEARANCE
        ) * torch.rand(m, device=dev, dtype=dtype)

        # 4) Combined box/ellipsoid corners
        dx_corner = torch.where(
            torch.rand(m, device=dev) < 0.55,
            (0.24 + (STEP_DX_FWD_MAX - 0.24) * torch.rand(m, device=dev, dtype=dtype)) * s,
            (STEP_DX_BACK_MAX + 0.09 * torch.rand(m, device=dev, dtype=dtype)) * s,
        )
        lat_corner = torch.where(
            torch.rand(m, device=dev) < 0.50,
            NOMINAL_STANCE_WIDTH + (MAX_LATERAL_REACH - NOMINAL_STANCE_WIDTH) * s * (
                0.65 + 0.35 * torch.rand(m, device=dev, dtype=dtype)
            ),
            NOMINAL_STANCE_WIDTH - (NOMINAL_STANCE_WIDTH - MIN_LATERAL_CLEARANCE) * s * (
                0.65 + 0.35 * torch.rand(m, device=dev, dtype=dtype)
            ),
        )
        yaw_corner = torch.where(
            torch.rand(m, device=dev) < 0.50,
            STEP_DYAW_MAX * s * (0.65 + 0.35 * torch.rand(m, device=dev, dtype=dtype)),
            STEP_DYAW_INWARD_MAX * s * (0.65 + 0.35 * torch.rand(m, device=dev, dtype=dtype)),
        )

        dx = torch.where(
            m_long, dx_long, torch.where(m_lat, dx_lat, torch.where(m_yaw, dx_yaw, dx_corner))
        )
        lat = torch.where(
            m_long, lat_long, torch.where(m_lat, lat_lat, torch.where(m_yaw, lat_yaw, lat_corner))
        )
        yaw_s = torch.where(
            m_long, yaw_long, torch.where(m_lat, yaw_lat, torch.where(m_yaw, yaw_yaw, yaw_corner))
        )

        ones = torch.ones(m, device=dev, dtype=dtype)
        dx, dy, dpsi = _project_rel_step_feasible(
            dx,
            sign_y * lat,
            sign_y * yaw_s,
            sign_y,
            dx_lo=ones * STEP_DX_BACK_MAX,
            dx_hi=ones * STEP_DX_FWD_MAX,
            lat_lo=ones * MIN_LATERAL_CLEARANCE,
            lat_hi=ones * MAX_LATERAL_REACH,
            dpsi_signed_lo=ones * STEP_DYAW_INWARD_MAX,
            dpsi_signed_hi=ones * STEP_DYAW_MAX,
        )
        dz = torch.zeros(m, device=dev, dtype=dtype)
        # 50% aggressive fast timing [0.30, 0.38] s, 50% full range [0.30, 0.55] s.
        fast = torch.rand(m, device=dev) < 0.50
        t_fast = STEP_T_MIN + (0.38 - STEP_T_MIN) * torch.rand(m, device=dev, dtype=dtype)
        t_full = STEP_T_MIN + (STEP_T_MAX - STEP_T_MIN) * torch.rand(m, device=dev, dtype=dtype)
        t_dur = torch.where(fast, t_fast, t_full).clamp(STEP_T_MIN, STEP_T_MAX)
        return dx, dy, dz, dpsi, t_dur

    class _MixedCollectFootstepCommand(FootstepWalkCommand):
        def __init__(self, cfg: Any, env: Any) -> None:
            super().__init__(cfg, env)
            n = int(self.num_envs)
            dev = self.device
            if is_legacy_mix:
                n_b = min(n, max(0, round(n * legacy_boundary_ratio)))
                eb = torch.full((n,), BUCKET_NATURAL, dtype=torch.uint8, device=dev)
                if n_b > 0:
                    eb[:n_b] = BUCKET_BOUNDARY
            else:
                eb = assign_env_buckets(n, mix_cfg, device=dev)
            self.env_bucket: torch.Tensor = eb
            self.natural_env_mask: torch.Tensor = eb == BUCKET_NATURAL
            self.momentum_env_mask: torch.Tensor = eb == BUCKET_MOMENTUM
            self.uniform_env_mask: torch.Tensor = eb == BUCKET_UNIFORM
            self.boundary_env_mask: torch.Tensor = eb == BUCKET_BOUNDARY

            self.natural_env_count: int = int(self.natural_env_mask.sum().item())
            self.momentum_env_count: int = int(self.momentum_env_mask.sum().item())
            self.uniform_env_count: int = int(self.uniform_env_mask.sum().item())
            self.boundary_env_count: int = int(self.boundary_env_mask.sum().item())
            self.bucket_env_counts: dict[str, int] = {
                "natural": self.natural_env_count,
                "momentum": self.momentum_env_count,
                "uniform": self.uniform_env_count,
                "boundary": self.boundary_env_count,
            }
            self._has_momentum: bool = self.momentum_env_count > 0
            self._has_uniform: bool = self.uniform_env_count > 0
            self._has_boundary: bool = self.boundary_env_count > 0

            self.src_u1: torch.Tensor = torch.full((n,), SRC_UNKNOWN, dtype=torch.uint8, device=dev)
            self.src_u2: torch.Tensor = torch.full((n,), SRC_UNKNOWN, dtype=torch.uint8, device=dev)
            self.momentum_steps_injected: torch.Tensor = torch.zeros((), dtype=torch.int64, device=dev)
            self.uniform_steps_injected: torch.Tensor = torch.zeros((), dtype=torch.int64, device=dev)
            self.boundary_steps_injected: torch.Tensor = torch.zeros((), dtype=torch.int64, device=dev)

        @property
        def collect_step_source(self) -> dict[str, torch.Tensor]:
            return {
                "u1": self.src_u1,
                "u2": self.src_u2,
                "bucket": self.env_bucket,
            }

        def _read_root_lin_vel_xy(self, env_ids: torch.Tensor | None, m: int) -> torch.Tensor:
            rdata = getattr(self.robot, "data", None)
            root_lin = getattr(rdata, "root_link_lin_vel_w", None) if rdata is not None else None
            if root_lin is not None:
                v = root_lin if env_ids is None else root_lin[env_ids]
                return v[:, :2].to(device=self.device, dtype=torch.float32)
            body_lin = getattr(rdata, "body_link_lin_vel_w", None) if rdata is not None else None
            if body_lin is not None:
                v_all = body_lin[:, self.robot_root_body_index, :]
                v = v_all if env_ids is None else v_all[env_ids]
                return v[:, :2].to(device=self.device, dtype=torch.float32)
            return torch.zeros((m, 2), dtype=torch.float32, device=self.device)

        def _apply_uniform_feasible_on_slice(
            self,
            env_ids: torch.Tensor | None,
            replace_u1_mask: torch.Tensor,
            replace_u2_mask: torch.Tensor,
            *,
            stop_prob: float,
            p_sw_xy_w: torch.Tensor,
            counter: torch.Tensor,
        ) -> None:
            """Replace u_1/u_2 with uniform kinematically feasible steps (Buckets B & C).

            Does NOT touch ``bout_type``, ``bout_rem``, or ``bout_cmd`` so Bucket B preserves
            correlated bout momentum after transient breaks.
            """
            if env_ids is None:
                mode = self.plan["mode"]
                p0_w = self.plan["p0_w"]
                psi0_w = self.plan["psi0_w"]
                p1_w = self.plan["p1_w"]
                psi1_w = self.plan["psi1_w"]
                p2_w = self.plan["p2_w"]
                psi2_w = self.plan["psi2_w"]
                t1_dur = self.plan["t1_dur"]
                t2_dur = self.plan["t2_dur"]
                sf1 = self.plan["stop_flag_1"]
                sf2 = self.plan["stop_flag_2"]
            else:
                mode = self.plan["mode"][env_ids]
                p0_w = self.plan["p0_w"][env_ids]
                psi0_w = self.plan["psi0_w"][env_ids]
                p1_w = self.plan["p1_w"][env_ids]
                psi1_w = self.plan["psi1_w"][env_ids]
                p2_w = self.plan["p2_w"][env_ids]
                psi2_w = self.plan["psi2_w"][env_ids]
                t1_dur = self.plan["t1_dur"][env_ids]
                t2_dur = self.plan["t2_dur"][env_ids]
                sf1 = self.plan["stop_flag_1"][env_ids]
                sf2 = self.plan["stop_flag_2"][env_ids]

            m = mode.shape[0]
            dev = mode.device
            dtype = torch.float32
            is_l_sw = mode == MODE_LEFT_SWING
            sign_y_u1 = torch.where(
                is_l_sw,
                torch.ones(m, device=dev, dtype=dtype),
                -torch.ones(m, device=dev, dtype=dtype),
            )

            # u_1 in F_stance = (p0_w, psi0_w)
            swing_start_xy_u1 = _rot2d_inv(
                torch.cos(psi0_w), torch.sin(psi0_w), p_sw_xy_w - p0_w[:, :2]
            )
            dx1, dy1, dpsi1, t1_u = sample_uniform_feasible_rel_step(
                sign_y_u1, swing_start_xy_u1, k=k_rej
            )
            dz1 = torch.zeros_like(dx1)
            p1_u, psi1_u = apply_world_rel_step(p0_w, psi0_w, dx1, dy1, dz1, dpsi1)
            p1_new = torch.where(replace_u1_mask.unsqueeze(-1), p1_u, p1_w)
            psi1_new = torch.where(replace_u1_mask, psi1_u, psi1_w)
            t1_new = torch.where(replace_u1_mask, t1_u.to(dtype=t1_dur.dtype), t1_dur)
            sf1_new = torch.where(replace_u1_mask, torch.zeros_like(sf1), sf1)

            # u_2 in F_{u1} = (p1_new, psi1_new); next swinging foot starts at p0_w.
            upd_u2 = replace_u1_mask | replace_u2_mask
            sign_y_u2 = -sign_y_u1
            swing_start_xy_u2 = _rot2d_inv(
                torch.cos(psi1_new), torch.sin(psi1_new), p0_w[:, :2] - p1_new[:, :2]
            )
            stop2_u = torch.rand(m, device=dev) < float(stop_prob)
            dx2_u, dy2_u, dpsi2_u, t2_u = sample_uniform_feasible_rel_step(
                sign_y_u2, swing_start_xy_u2, k=k_rej
            )
            dz2_u = torch.zeros_like(dx2_u)
            dx2_s, dy2_s, dz2_s, dpsi2_s = sample_relative_footstep(
                ~is_l_sw,
                step_scale=b_scale,
                is_closing_stop=torch.ones(m, dtype=torch.bool, device=dev),
            )
            t2_s = STEP_T_MIN + 0.15 * torch.rand(m, device=dev, dtype=dtype)
            dx2 = torch.where(stop2_u, dx2_s, dx2_u)
            dy2 = torch.where(stop2_u, dy2_s, dy2_u)
            dz2 = torch.where(stop2_u, dz2_s, dz2_u)
            dpsi2 = torch.where(stop2_u, dpsi2_s, dpsi2_u)
            t2_cand = torch.where(stop2_u, t2_s, t2_u).clamp(STEP_T_MIN, STEP_T_MAX)
            p2_u, psi2_u = apply_world_rel_step(p1_new, psi1_new, dx2, dy2, dz2, dpsi2)

            p2_new = torch.where(upd_u2.unsqueeze(-1), p2_u, p2_w)
            psi2_new = torch.where(upd_u2, psi2_u, psi2_w)
            t2_new = torch.where(upd_u2, t2_cand.to(dtype=t2_dur.dtype), t2_dur)
            sf2_new = torch.where(upd_u2, stop2_u.to(dtype=sf2.dtype), sf2)

            if env_ids is None:
                self.plan["p1_w"] = p1_new
                self.plan["psi1_w"] = psi1_new
                self.plan["t1_dur"] = t1_new
                self.plan["stop_flag_1"] = sf1_new
                self.plan["p2_w"] = p2_new
                self.plan["psi2_w"] = psi2_new
                self.plan["t2_dur"] = t2_new
                self.plan["stop_flag_2"] = sf2_new
            else:
                self.plan["p1_w"][env_ids] = p1_new
                self.plan["psi1_w"][env_ids] = psi1_new
                self.plan["t1_dur"][env_ids] = t1_new
                self.plan["stop_flag_1"][env_ids] = sf1_new
                self.plan["p2_w"][env_ids] = p2_new
                self.plan["psi2_w"][env_ids] = psi2_new
                self.plan["t2_dur"][env_ids] = t2_new
                self.plan["stop_flag_2"][env_ids] = sf2_new

            counter.add_(upd_u2.to(dtype=torch.int64).sum())

        def _apply_boundary_on_slice(
            self,
            env_ids: torch.Tensor | None,
            replace_u1_mask: torch.Tensor,
            replace_u2_mask: torch.Tensor,
        ) -> None:
            if not self._has_boundary:
                return
            if env_ids is None:
                mode = self.plan["mode"]
                p0_w = self.plan["p0_w"]
                psi0_w = self.plan["psi0_w"]
                p1_w = self.plan["p1_w"]
                psi1_w = self.plan["psi1_w"]
                p2_w = self.plan["p2_w"]
                psi2_w = self.plan["psi2_w"]
                t1_dur = self.plan["t1_dur"]
                t2_dur = self.plan["t2_dur"]
                sf1 = self.plan["stop_flag_1"]
                sf2 = self.plan["stop_flag_2"]
                bt = self.plan["bout_type"]
            else:
                mode = self.plan["mode"][env_ids]
                p0_w = self.plan["p0_w"][env_ids]
                psi0_w = self.plan["psi0_w"][env_ids]
                p1_w = self.plan["p1_w"][env_ids]
                psi1_w = self.plan["psi1_w"][env_ids]
                p2_w = self.plan["p2_w"][env_ids]
                psi2_w = self.plan["psi2_w"][env_ids]
                t1_dur = self.plan["t1_dur"][env_ids]
                t2_dur = self.plan["t2_dur"][env_ids]
                sf1 = self.plan["stop_flag_1"][env_ids]
                sf2 = self.plan["stop_flag_2"][env_ids]
                bt = self.plan["bout_type"][env_ids]

            is_l_sw = mode == MODE_LEFT_SWING
            dx1, dy1, dz1, dpsi1, t1_b = _sample_boundary_rel(is_l_sw)
            p1_b, psi1_b = apply_world_rel_step(p0_w, psi0_w, dx1, dy1, dz1, dpsi1)
            p1_new = torch.where(replace_u1_mask.unsqueeze(-1), p1_b, p1_w)
            psi1_new = torch.where(replace_u1_mask, psi1_b, psi1_w)
            t1_new = torch.where(replace_u1_mask, t1_b.to(dtype=t1_dur.dtype), t1_dur)
            sf1_new = torch.where(replace_u1_mask, torch.zeros_like(sf1), sf1)

            upd_u2 = replace_u1_mask | replace_u2_mask
            m = mode.shape[0]
            stop2_b = torch.rand(m, device=mode.device) < 0.15
            dx2_b, dy2_b, dz2_b, dpsi2_b, t2_b = _sample_boundary_rel(~is_l_sw)
            dx2_s, dy2_s, dz2_s, dpsi2_s = sample_relative_footstep(
                ~is_l_sw,
                step_scale=b_scale,
                is_closing_stop=torch.ones(m, dtype=torch.bool, device=mode.device),
            )
            t2_s = STEP_T_MIN + 0.15 * torch.rand(m, device=mode.device, dtype=torch.float32)
            dx2 = torch.where(stop2_b, dx2_s, dx2_b)
            dy2 = torch.where(stop2_b, dy2_s, dy2_b)
            dz2 = torch.where(stop2_b, dz2_s, dz2_b)
            dpsi2 = torch.where(stop2_b, dpsi2_s, dpsi2_b)
            t2_cand = torch.where(stop2_b, t2_s, t2_b).clamp(STEP_T_MIN, STEP_T_MAX)
            p2_b, psi2_b = apply_world_rel_step(p1_new, psi1_new, dx2, dy2, dz2, dpsi2)

            p2_new = torch.where(upd_u2.unsqueeze(-1), p2_b, p2_w)
            psi2_new = torch.where(upd_u2, psi2_b, psi2_w)
            t2_new = torch.where(upd_u2, t2_cand.to(dtype=t2_dur.dtype), t2_dur)
            sf2_new = torch.where(upd_u2, stop2_b.to(dtype=sf2.dtype), sf2)
            bt_new = torch.where(upd_u2, torch.full_like(bt, BOUT_MIXED_RANDOM), bt)

            if env_ids is None:
                self.plan["p1_w"] = p1_new
                self.plan["psi1_w"] = psi1_new
                self.plan["t1_dur"] = t1_new
                self.plan["stop_flag_1"] = sf1_new
                self.plan["p2_w"] = p2_new
                self.plan["psi2_w"] = psi2_new
                self.plan["t2_dur"] = t2_new
                self.plan["stop_flag_2"] = sf2_new
                self.plan["bout_type"] = bt_new
            else:
                self.plan["p1_w"][env_ids] = p1_new
                self.plan["psi1_w"][env_ids] = psi1_new
                self.plan["t1_dur"][env_ids] = t1_new
                self.plan["stop_flag_1"][env_ids] = sf1_new
                self.plan["p2_w"][env_ids] = p2_new
                self.plan["psi2_w"][env_ids] = psi2_new
                self.plan["t2_dur"][env_ids] = t2_new
                self.plan["stop_flag_2"][env_ids] = sf2_new
                self.plan["bout_type"][env_ids] = bt_new

            self.boundary_steps_injected.add_(upd_u2.to(dtype=torch.int64).sum())

        def _resample_command(self, env_ids: torch.Tensor) -> None:
            super()._resample_command(env_ids)
            if env_ids.numel() == 0:
                return
            mode = self.plan["mode"][env_ids]
            is_sw = mode != MODE_DS_STOP
            nat_code = natural_source_code(self.plan["bout_type"][env_ids])
            unk = torch.full_like(nat_code, SRC_UNKNOWN)
            u1_src = torch.where(is_sw, nat_code, unk)
            u2_src = torch.where(is_sw, nat_code, unk)

            # Bucket B (momentum) starts natural on reset so the robot builds up momentum first.
            # Bucket C (uniform) replaces u_1 and u_2 on swing resets using exact FK post-reset soles.
            if self._has_uniform:
                rep_c = self.uniform_env_mask[env_ids] & is_sw
                is_l_sw = mode == MODE_LEFT_SWING
                if hasattr(self, "_reset_foot_xy_l") and hasattr(self, "_reset_foot_xy_r"):
                    p_l_xy = self._reset_foot_xy_l[env_ids]
                    p_r_xy = self._reset_foot_xy_r[env_ids]
                else:
                    p_l, _, _, _, p_r, _, _, _ = self._live_sole_poses_local_w()
                    p_l_xy = p_l[env_ids, :2]
                    p_r_xy = p_r[env_ids, :2]
                p_sw_xy = torch.where(is_l_sw.unsqueeze(-1), p_l_xy, p_r_xy)
                self._apply_uniform_feasible_on_slice(
                    env_ids,
                    rep_c,
                    rep_c,
                    stop_prob=uniform_stop_prob,
                    p_sw_xy_w=p_sw_xy,
                    counter=self.uniform_steps_injected,
                )
                uni_t = torch.full_like(u1_src, SRC_UNIFORM)
                u1_src = torch.where(rep_c, uni_t, u1_src)
                u2_src = torch.where(rep_c, uni_t, u2_src)

            # Bucket D (boundary): exact legacy RNG consumption order.
            if self._has_boundary:
                rep_d = self.boundary_env_mask[env_ids] & is_sw
                self._apply_boundary_on_slice(env_ids, rep_d, rep_d)
                bnd_t = torch.full_like(u1_src, SRC_BOUNDARY)
                u1_src = torch.where(rep_d, bnd_t, u1_src)
                u2_src = torch.where(rep_d, bnd_t, u2_src)

            self.src_u1[env_ids] = u1_src
            self.src_u2[env_ids] = u2_src

        def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
            if self.forced_g_step is not None:
                super()._update_command(env_ids)
                return
            if env_ids is not None and env_ids.numel() == 0:
                super()._update_command(env_ids)
                return

            compute_dt = getattr(self, "_compute_dt", None)
            raw_dt = self._env.step_dt if compute_dt is None else compute_dt
            if not isinstance(raw_dt, torch.Tensor) and not (float(raw_dt) > 0.0):
                super()._update_command(env_ids)
                return

            if env_ids is None:
                prev_mode = self.plan["mode"].clone()
                prev_phi = self.plan["phi"].clone()
                prev_t1 = self.plan["t1_dur"].clone()
                prev_sf1 = self.plan["stop_flag_1"].clone()
            else:
                prev_mode = self.plan["mode"][env_ids].clone()
                prev_phi = self.plan["phi"][env_ids].clone()
                prev_t1 = self.plan["t1_dur"][env_ids].clone()
                prev_sf1 = self.plan["stop_flag_1"][env_ids].clone()

            super()._update_command(env_ids)

            if isinstance(raw_dt, torch.Tensor):
                dt_all, dt_pos_all = _normalize_dt_tensor(
                    raw_dt, self.num_envs, self.device, prev_phi.dtype
                )
                dt_step = dt_all if env_ids is None else dt_all[env_ids]
                dt_pos = dt_pos_all if env_ids is None else dt_pos_all[env_ids]
            else:
                dt_step = float(raw_dt)
                dt_pos = None

            if env_ids is None:
                reset_buf = getattr(self._env, "reset_buf", None)
                active = (
                    torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
                    if reset_buf is None
                    else (~reset_buf.to(dtype=torch.bool))
                )
                if dt_pos is not None:
                    active = active & dt_pos
                m_mask = self.momentum_env_mask
                u_mask = self.uniform_env_mask
                b_mask = self.boundary_env_mask
                cur_mode = self.plan["mode"]
                cur_sf1 = self.plan["stop_flag_1"]
                cur_bt = self.plan["bout_type"]
                cur_src_u1 = self.src_u1
                cur_src_u2 = self.src_u2
            else:
                active = (
                    torch.ones(env_ids.shape[0], dtype=torch.bool, device=self.device)
                    if dt_pos is None
                    else dt_pos
                )
                m_mask = self.momentum_env_mask[env_ids]
                u_mask = self.uniform_env_mask[env_ids]
                b_mask = self.boundary_env_mask[env_ids]
                cur_mode = self.plan["mode"][env_ids]
                cur_sf1 = self.plan["stop_flag_1"][env_ids]
                cur_bt = self.plan["bout_type"][env_ids]
                cur_src_u1 = self.src_u1[env_ids]
                cur_src_u2 = self.src_u2[env_ids]

            m = cur_mode.shape[0]
            cur_is_sw = cur_mode != MODE_DS_STOP
            prev_is_ds = prev_mode == MODE_DS_STOP
            phi_next = prev_phi + dt_step / prev_t1.clamp(min=STEP_T_MIN)

            did_exit_ds_any = active & prev_is_ds & cur_is_sw
            # `did_cont_any` omits the `cur_sf1 <= 0.5` gate so a promoted closing-stop `u_2`
            # (entering `u_1` with `stop_flag_1 == 1`) properly shifts `src_u2 -> src_u1`;
            # command injection gates on `cur_sf1 <= 0.5` so closing stops execute unmodified.
            did_cont_any = (
                active
                & (~prev_is_ds)
                & (prev_sf1 <= 0.5)
                & (phi_next >= 1.0 - 1.0e-6)
                & cur_is_sw
            )
            did_cont_inj = did_cont_any & (cur_sf1 <= 0.5)

            p_sw_xy: torch.Tensor | None = None
            if self._has_momentum or self._has_uniform:
                p_l, _, _, _, p_r, _, _, _ = self._live_sole_poses_local_w()
                if env_ids is not None:
                    p_l = p_l[env_ids]
                    p_r = p_r[env_ids]
                is_l_sw = cur_mode == MODE_LEFT_SWING
                p_sw_xy = torch.where(is_l_sw.unsqueeze(-1), p_l[:, :2], p_r[:, :2])

            rep_u1_all = torch.zeros(m, dtype=torch.bool, device=self.device)
            rep_u2_all = torch.zeros(m, dtype=torch.bool, device=self.device)
            rep_code_all = torch.full((m,), SRC_UNKNOWN, dtype=torch.uint8, device=self.device)

            # Bucket B (momentum): velocity-conditioned hazard on step transitions.
            if self._has_momentum:
                assert p_sw_xy is not None
                trans_b = (did_exit_ds_any | did_cont_inj) & m_mask
                v_root_xy = self._read_root_lin_vel_xy(env_ids, m)
                speed_xy = torch.linalg.norm(v_root_xy, dim=-1)
                p_brk = torch.where(
                    speed_xy >= break_speed_thresh,
                    torch.full((m,), break_prob_fast, device=self.device, dtype=torch.float32),
                    torch.full((m,), break_prob_slow, device=self.device, dtype=torch.float32),
                )
                trig_b = trans_b & (torch.rand(m, device=self.device) < p_brk)
                rep_u1_b = trig_b & (torch.rand(m, device=self.device) < break_abrupt_u1_prob)
                rep_u2_b = trig_b
                self._apply_uniform_feasible_on_slice(
                    env_ids,
                    rep_u1_b,
                    rep_u2_b,
                    stop_prob=break_stop_prob,
                    p_sw_xy_w=p_sw_xy,
                    counter=self.momentum_steps_injected,
                )
                rep_u1_all = rep_u1_all | rep_u1_b
                rep_u2_all = rep_u2_all | rep_u2_b
                rep_code_all = torch.where(
                    rep_u1_b | rep_u2_b,
                    torch.full_like(rep_code_all, SRC_MOMENTUM_BREAK),
                    rep_code_all,
                )

            # Bucket C (uniform): replace u_2 every transition; replace u_1 on DS exit or abruptly.
            if self._has_uniform:
                assert p_sw_xy is not None
                did_exit_c = did_exit_ds_any & u_mask
                did_cont_c = did_cont_inj & u_mask
                abrupt_u1_c = did_cont_c & (
                    torch.rand(m, device=self.device) < uniform_abrupt_u1_prob
                )
                rep_u1_c = did_exit_c | abrupt_u1_c
                rep_u2_c = did_exit_c | did_cont_c
                self._apply_uniform_feasible_on_slice(
                    env_ids,
                    rep_u1_c,
                    rep_u2_c,
                    stop_prob=uniform_stop_prob,
                    p_sw_xy_w=p_sw_xy,
                    counter=self.uniform_steps_injected,
                )
                rep_u1_all = rep_u1_all | rep_u1_c
                rep_u2_all = rep_u2_all | rep_u2_c
                rep_code_all = torch.where(
                    rep_u1_c | rep_u2_c,
                    torch.full_like(rep_code_all, SRC_UNIFORM),
                    rep_code_all,
                )

            # Bucket D (boundary): exact legacy logic & RNG consumption order.
            if self._has_boundary:
                did_exit_d = did_exit_ds_any & b_mask
                did_cont_d = did_cont_inj & b_mask
                abrupt_u1_d = did_cont_d & (torch.rand(m, device=self.device) < 0.50)
                rep_u1_d = did_exit_d | abrupt_u1_d
                rep_u2_d = did_exit_d | did_cont_d
                self._apply_boundary_on_slice(env_ids, rep_u1_d, rep_u2_d)
                rep_u1_all = rep_u1_all | rep_u1_d
                rep_u2_all = rep_u2_all | rep_u2_d
                rep_code_all = torch.where(
                    rep_u1_d | rep_u2_d,
                    torch.full_like(rep_code_all, SRC_BOUNDARY),
                    rep_code_all,
                )

            # Deterministic per-env source slot update (zero RNG calls).
            nat_u2_code = natural_source_code(cur_bt)
            new_src_u1, new_src_u2 = update_source_slots(
                cur_src_u1,
                cur_src_u2,
                did_cont=did_cont_any,
                did_exit_ds=did_exit_ds_any,
                natural_u2_code=nat_u2_code,
                rep_u1=rep_u1_all,
                rep_u2=rep_u2_all,
                rep_code=rep_code_all,
            )
            enter_ds = active & (~prev_is_ds) & (~cur_is_sw)
            unk = torch.full_like(new_src_u1, SRC_UNKNOWN)
            new_src_u1 = torch.where(enter_ds, unk, new_src_u1)
            new_src_u2 = torch.where(enter_ds, unk, new_src_u2)
            if env_ids is None:
                self.src_u1.copy_(new_src_u1)
                self.src_u2.copy_(new_src_u2)
            else:
                self.src_u1[env_ids] = new_src_u1
                self.src_u2[env_ids] = new_src_u2

    @dataclass(kw_only=True)
    class _MixedCollectCommandCfg(FootstepWalkCommandCfg):
        def build(self, env: Any) -> FootstepWalkCommand:
            return _MixedCollectFootstepCommand(self, env)

    field_vals = {f.name: getattr(orig_cfg, f.name) for f in dataclasses.fields(FootstepWalkCommandCfg)}
    return _MixedCollectCommandCfg(**field_vals)


def _make_boundary_explore_command_cfg(
    orig_cfg: Any,
    *,
    boundary_explore_ratio: float,
    boundary_step_scale: float,
) -> Any:
    """Backward-compatible legacy A+D wrapper around :func:`_make_mixed_collect_command_cfg`."""
    from supermimic.data.landability_collect_mix import parse_collect_mix

    mix_cfg = parse_collect_mix("legacy", legacy_boundary_ratio=float(boundary_explore_ratio))
    return _make_mixed_collect_command_cfg(
        orig_cfg,
        mix_cfg=mix_cfg,
        boundary_step_scale=float(boundary_step_scale),
    )


# ---------------------------------------------------------------------------
# Subcommand 1: collect (lazy mjlab / mujoco / supermimic.envs / recorder imports)
# ---------------------------------------------------------------------------


def run_collect(args: argparse.Namespace) -> dict[str, Any]:
    """Collect pure ``real_sim`` ``StepOutcomeBuffer`` outcomes using a ``footstep_walk`` policy."""
    _ensure_repo_src_on_path()
    if args.num_envs < 1:
        raise ValueError(f"--num-envs must be >= 1, got {args.num_envs}")
    if args.num_steps < 1:
        raise ValueError(f"--num-steps must be >= 1, got {args.num_steps}")
    if not (math.isfinite(float(args.episode_length_s)) and float(args.episode_length_s) > 0.0):
        raise ValueError(f"--episode-length-s must be finite and > 0, got {args.episode_length_s}")
    if args.capacity < 1:
        raise ValueError(f"--capacity must be >= 1, got {args.capacity}")
    raw_mix = getattr(args, "collect_mix", _DEFAULT_COLLECT_MIX)
    mix_spec = _DEFAULT_COLLECT_MIX if raw_mix is None else str(raw_mix).strip()
    raw_b_ratio = getattr(args, "boundary_explore_ratio", None)
    eff_b_ratio = _DEFAULT_BOUNDARY_EXPLORE_RATIO if raw_b_ratio is None else float(raw_b_ratio)
    if not (0.0 <= eff_b_ratio <= 1.0):
        raise ValueError(f"--boundary-explore-ratio must be in [0, 1], got {eff_b_ratio}")
    is_legacy_spec = mix_spec.lower() == "legacy"
    if (
        not is_legacy_spec
        and raw_b_ratio is not None
        and not math.isclose(
            eff_b_ratio, _DEFAULT_BOUNDARY_EXPLORE_RATIO, rel_tol=0.0, abs_tol=1.0e-9
        )
    ):
        raise ValueError(
            f"--boundary-explore-ratio ({eff_b_ratio}) cannot be combined with non-legacy "
            f"--collect-mix {mix_spec!r}. Specify boundary ratio inside --collect-mix instead."
        )
    if not (0.0 <= float(args.step_scale) <= 1.0):
        raise ValueError(f"--step-scale must be in [0, 1], got {args.step_scale}")
    if not (0.0 <= float(args.boundary_step_scale) <= 1.0):
        raise ValueError(
            f"--boundary-step-scale must be in [0, 1], got {args.boundary_step_scale}"
        )
    if not (0.0 <= float(args.retarget_prob) <= 0.5):
        raise ValueError(f"--retarget-prob must be in [0, 0.5], got {args.retarget_prob}")
    if not (0.0 <= float(args.push_scale) <= 1.0):
        raise ValueError(f"--push-scale must be in [0, 1], got {args.push_scale}")
    if not (math.isfinite(float(args.push_dv_xy)) and float(args.push_dv_xy) >= 0.0):
        raise ValueError(f"--push-dv-xy must be finite and >= 0, got {args.push_dv_xy}")
    if float(args.action_noise_std) < 0.0:
        raise ValueError(f"--action-noise-std must be >= 0, got {args.action_noise_std}")
    if not (0.0 < float(args.mu_min) <= float(args.mu_max)):
        raise ValueError(f"Expected 0 < mu_min <= mu_max, got ({args.mu_min}, {args.mu_max})")

    ckpt_path = Path(args.policy_ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Policy checkpoint not found: {ckpt_path}")

    import torch

    from supermimic.data.landability_collect_mix import (
        BUCKET_NAMES,
        SRC_NAMES,
        parse_collect_mix,
    )
    from supermimic.data.step_outcome_buffer import (
        DEFAULT_STEP_OUTCOME_THRESHOLDS,
        LABEL_SOURCE_REAL_SIM,
    )
    from supermimic.world_model.landability import compute_file_sha256

    mix_cfg = parse_collect_mix(mix_spec, legacy_boundary_ratio=eff_b_ratio)

    policy_ckpt_sha = compute_file_sha256(ckpt_path)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    gen_info = detect_policy_checkpoint_generation(ck)
    gen_tag = str(gen_info["generation"])

    if gen_tag != "footstep_walk_v3":
        if getattr(args, "strict_v3", False):
            raise RuntimeError(
                f"--strict-v3 rejected non-v3 checkpoint {ckpt_path} "
                f"(detected {gen_tag!r}, details={gen_info}). "
                "Train footstep_walk_v3 via `bash scripts/train/train_footstep_walk.sh`."
            )
        print(
            "\n"
            "========================================================================\n"
            f"[WARNING] Non-v3 checkpoint detected: {gen_tag}\n"
            f"  path            : {ckpt_path}\n"
            f"  policy_ckpt_sha : {policy_ckpt_sha}\n"
            f"  signals         : contact_head={gen_info['has_contact_head']}, "
            f"twin_critic={gen_info['has_twin_critic']}, "
            f"critic_in_dim={gen_info['critic_in_dim']}, "
            f"target_critic={gen_info['has_target_critic']}\n"
            "  Per Decision D2, legacy footstep_walk_v2 checkpoints are strictly for\n"
            "  pipeline smoke-testing or historical baseline comparison:\n"
            "    1. Loaded Policy weights directly (NEVER v3 Trainer --resume).\n"
            "    2. Stamping independent policy_ckpt_sha & policy_generation.\n"
            "    3. NEVER mix this dataset with footstep_walk_v3 labels (hard-rejected\n"
            "       by train/eval provenance gates).\n"
            "========================================================================\n",
            file=sys.stderr,
            flush=True,
        )

    device = _resolve_device(args.device)
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    thresholds = _build_thresholds_override(args) or DEFAULT_STEP_OUTCOME_THRESHOLDS

    # IMPORTANT: Always import `supermimic.envs` BEFORE `supermimic.data.recorder` to respect the
    # pre-existing module import graph and avoid circular import errors.
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends

    from supermimic.envs import (
        SuperMimicEnvCfgArgs,
        apply_elbow_soft_upper_limit,
        make_default_footstep_walk_reward_cfg,
        make_env_cfg,
    )
    from supermimic.envs.tracking_env_cfg import keep_nominal_waist_roll_soft_limits

    policy, ck_cfg = _load_footstep_policy_from_dict(ck, device=device)
    del ck  # free CPU copy of WM/critic/optimizer state before allocating GPU sim

    ck_env = ck_cfg.get("env", {}) if isinstance(ck_cfg.get("env"), dict) else {}
    ck_pol = ck_cfg.get("policy", {}) if isinstance(ck_cfg.get("policy"), dict) else {}
    obs_hist = int(ck_pol.get("history", ck_env.get("obs_history", 15)))
    lock_waist = bool(ck_env.get("lock_waist", False))
    locked_ids: tuple[int, ...] = ()
    if lock_waist:
        from supermimic.envs.lock_waist import LOCKED_JOINT_IDS

        locked_ids = tuple(LOCKED_JOINT_IDS)

    push_on = bool(args.enable_push)
    push_dv_xy = max(0.0, float(args.push_dv_xy))
    raw_dw = ck_env.get("footstep_push_dw_max", (0.45, 0.45, 0.60))
    push_dw_max = tuple(max(0.0, float(x)) for x in raw_dw)
    if len(push_dw_max) != 3:
        push_dw_max = (0.45, 0.45, 0.60)

    waist_kw: dict[str, Any] = {}
    if not lock_waist:
        wr = ck_env.get("waist_roll_range", 0.72)
        waist_kw = {
            "waist_coupling": bool(ck_env.get("waist_coupling", True)),
            "waist_coupling_k": float(ck_env.get("waist_coupling_k", 1.4)),
            "waist_coupling_c": float(ck_env.get("waist_coupling_c", 0.95)),
            "waist_roll_range": None if wr is None else float(wr),
            "waist_roll_model_soft_limits": bool(ck_env.get("waist_roll_model_soft_limits", False)),
            "dr_waist_roll_damping": _opt_tuple2(ck_env.get("dr_waist_roll_damping", (0.0, 3.6))),
            "dr_waist_roll_friction": _opt_tuple2(ck_env.get("dr_waist_roll_friction", (0.0, 2.0))),
        }

    env_args = SuperMimicEnvCfgArgs(
        npz_files=[],
        num_envs=int(args.num_envs),
        history_length=obs_hist,
        obs_history=obs_hist,
        episode_length_s=float(args.episode_length_s),
        action_noise_std=float(args.action_noise_std),
        obs_noise=not bool(args.no_obs_noise),
        reset_noise=not bool(args.no_reset_noise),
        domain_randomization=not bool(args.no_domain_randomization),
        # Keep the unused WM transition ReplayBuffer tiny (4 rows/env) to save VRAM while
        # allocating the requested capacity solely in StepOutcomeBuffer.
        replay_capacity=4,
        record_transitions=True,
        seed=int(args.seed),
        lock_waist=lock_waist,
        lock_waist_refs=str(ck_env.get("lock_waist_refs", "feasible")),
        locked_action_weight=float(ck_env.get("locked_action_weight", -0.1)),
        rough_flat=bool(ck_env.get("rough_flat", True)),
        max_roughness_m=float(ck_env.get("max_roughness_m", 0.008)),
        stand_pelvis_z=float(ck_env.get("stand_pelvis_z", _DEFAULT_NOMINAL_STAND_Z)),
        elbow_soft_upper=float(ck_env.get("elbow_soft_upper", 1.30)),
        dr_kp_range=_opt_tuple2(ck_env.get("dr_kp_range", (0.85, 1.15))),
        dr_torso_mass_add=_opt_tuple2(ck_env.get("dr_torso_mass_add", (0.0, 1.8))),
        dr_action_delay_substeps=int(ck_env.get("dr_action_delay_substeps", 4)),
        dr_knee_effort_scale=_opt_tuple2(ck_env.get("dr_knee_effort_scale", None)),
        imu_sat_prob=float(ck_env.get("imu_sat_prob", 0.75)),
        imu_gyro_limit=float(ck_env.get("imu_gyro_limit", 8.727)),
        imu_accel_k_max=float(ck_env.get("imu_accel_k_max", 0.5)),
        tilt_hinge_weight=float(ck_env.get("tilt_hinge_weight", -20.0)),
        tilt_hinge_knee=float(ck_env.get("tilt_hinge_knee", 0.21)),
        joint_torque_weight=float(ck_env.get("joint_torque_weight", -0.02)),
        joint_vel_hinge_weight=float(ck_env.get("joint_vel_hinge_weight", -0.05)),
        joint_vel_hinge_thr=float(ck_env.get("joint_vel_hinge_thr", 12.0)),
        unitree_hip_roll_effort=True,
        footstep_walk=True,
        free_push_enabled=push_on,
        footstep_push_dv_xy=push_dv_xy,
        free_push_dv_xy=push_dv_xy if push_on else 0.0,
        footstep_push_dw_max=push_dw_max,
        free_push_dw=push_dw_max if push_on else (0.0, 0.0, 0.0),
        **waist_kw,
    )
    env_args.footstep_walk_reward_cfg = make_default_footstep_walk_reward_cfg(env_args, locked_ids)

    env_cfg = make_env_cfg(env_args)
    env_cfg.commands["motion"] = _make_mixed_collect_command_cfg(
        env_cfg.commands["motion"],
        mix_cfg=mix_cfg,
        boundary_step_scale=float(args.boundary_step_scale),
    )

    # Enable StepOutcomeBuffer strictly on this collection env instance without altering
    # ReplayRecorder's global default (`record_step_outcomes=False`).
    replay_params = dict(env_cfg.recorders["replay"].params)
    replay_params.update(
        {
            "record_step_outcomes": True,
            "step_outcome_capacity": int(args.capacity),
            "policy_ckpt_sha": policy_ckpt_sha,
            "step_outcome_thresholds": thresholds,
            "stand_pelvis_z": float(env_args.stand_pelvis_z),
        }
    )
    env_cfg.recorders["replay"].params = replay_params

    configure_torch_backends()
    env = ManagerBasedRlEnv(env_cfg, device=device)
    try:
        if env_args.waist_roll_range is not None and not env_args.waist_roll_model_soft_limits:
            keep_nominal_waist_roll_soft_limits(env)
        apply_elbow_soft_upper_limit(env, env_args.elbow_soft_upper)

        cmd = env.command_manager.get_term("motion")
        recorder = env.recorder_manager.get_term("replay")
        buf = recorder.step_outcomes
        if buf is None:
            raise RuntimeError("ReplayRecorder failed to initialize StepOutcomeBuffer.")
        has_contacts = getattr(env, "_sm_foot_contacts", None) is not None
        if not has_contacts:
            print(
                "[WARN] env._sm_foot_contacts is unavailable; contact flags will be marked invalid.",
                file=sys.stderr,
                flush=True,
            )

        if hasattr(cmd, "set_curriculum") and callable(cmd.set_curriculum):
            cmd.set_curriculum(float(args.step_scale), float(args.retarget_prob))

        trib = getattr(env, "_sm_tribology", None)
        if trib is not None and hasattr(trib, "set_mu_range") and callable(trib.set_mu_range):
            trib.set_mu_range(float(args.mu_min), float(args.mu_max))

        eff_push_scale = float(max(0.0, min(1.0, args.push_scale))) if push_on else 0.0
        push_ev = getattr(env, "_sm_velocity_impulse", None)
        if push_ev is not None:
            if hasattr(push_ev, "set_enabled"):
                push_ev.set_enabled(push_on and eff_push_scale > 0.0)
            if hasattr(push_ev, "set_push_scale"):
                push_ev.set_push_scale(eff_push_scale)
        ev_mgr = getattr(env, "event_manager", None)
        if ev_mgr is not None:
            mode_cfgs = getattr(ev_mgr, "_mode_term_cfgs", None)
            if isinstance(mode_cfgs, dict):
                for cfgs in mode_cfgs.values():
                    for term in cfgs:
                        fn = getattr(term, "func", term)
                        if hasattr(fn, "set_push_scale") and callable(fn.set_push_scale):
                            fn.set_push_scale(eff_push_scale)

        boundary_env_count = int(getattr(cmd, "boundary_env_count", 0))
        bucket_env_counts = dict(
            getattr(
                cmd,
                "bucket_env_counts",
                {
                    "natural": int(args.num_envs) - boundary_env_count,
                    "momentum": 0,
                    "uniform": 0,
                    "boundary": boundary_env_count,
                },
            )
        )
        print(
            f"[collect] ckpt={ckpt_path} gen={gen_tag} sha={policy_ckpt_sha[:12]}... "
            f"envs={args.num_envs} mix={mix_spec} "
            f"(nat={bucket_env_counts.get('natural', 0)}, mom={bucket_env_counts.get('momentum', 0)}, "
            f"uni={bucket_env_counts.get('uniform', 0)}, bnd={bucket_env_counts.get('boundary', 0)}) "
            f"steps={args.num_steps} cap={args.capacity} push={'ON' if push_on else 'OFF'} "
            f"(scale={eff_push_scale:.2f}, dv={push_dv_xy:.2f}) "
            f"step_scale={args.step_scale:.2f} retarget={args.retarget_prob:.2f} "
            f"noise={args.action_noise_std:.3f} contacts={'active' if has_contacts else 'missing'} "
            f"device={device}",
            flush=True,
        )

        t0 = time.perf_counter()
        obs, _ = env.reset()
        log_interval = int(args.log_interval)
        with torch.no_grad():
            for step in range(1, int(args.num_steps) + 1):
                action = policy(obs["policy"], obs["goal"])
                obs, _, _, _, _ = env.step(action)
                if log_interval > 0 and (step % log_interval == 0 or step == int(args.num_steps)):
                    elapsed = time.perf_counter() - t0
                    cur_rows = buf.size
                    cur_written = buf.total_written
                    print(
                        f"[collect] step {step:5d}/{args.num_steps} | "
                        f"rows={cur_rows}/{args.capacity} (written={cur_written}) | "
                        f"{(step * int(args.num_envs)) / max(elapsed, 1e-6):.0f} env-steps/s | "
                        f"{elapsed:.1f}s",
                        flush=True,
                    )
        elapsed_total = time.perf_counter() - t0

        buf_stats = buf.stats()
        valid_mask = buf.valid[: buf.capacity]
        n_valid = int(valid_mask.sum().item())
        if n_valid > 0:
            vidx = valid_mask.nonzero(as_tuple=False).squeeze(-1)
            feasible_count = int(buf.feasible[vidx].sum().item())
            fell_count = int(buf.fell[vidx].sum().item())
            pushed_count = int(buf.pushed_in_step[vidx].sum().item())
            mid_swing_count = int(buf.mid_valid[vidx].sum().item())
            retargeted_count = int(buf.retargeted_in_step[vidx].sum().item())
        else:
            vidx = None
            feasible_count = fell_count = pushed_count = mid_swing_count = retargeted_count = 0

        env_bucket_counts: dict[str, int] = dict(buf_stats.get("env_bucket_counts") or {})
        env_bucket_feasible_rate: dict[str, float] = dict(
            buf_stats.get("env_bucket_feasible_rate") or {}
        )
        env_bucket_fell_rate: dict[str, float] = dict(buf_stats.get("env_bucket_fell_rate") or {})
        cmd_source_u1_counts: dict[str, int] = dict(buf_stats.get("cmd_source_u1_counts") or {})

        if vidx is not None and hasattr(buf, "env_bucket") and (
            not env_bucket_counts or not env_bucket_fell_rate
        ):
            eb_v = buf.env_bucket[vidx]
            feas_v = buf.feasible[vidx].float()
            fell_v = buf.fell[vidx].float()
            for code in sorted(BUCKET_NAMES):
                bname = BUCKET_NAMES[code]
                bmask = eb_v == int(code)
                bcnt = int(bmask.sum().item())
                env_bucket_counts[bname] = bcnt
                if bcnt > 0:
                    env_bucket_feasible_rate[bname] = float(feas_v[bmask].mean().item())
                    env_bucket_fell_rate[bname] = float(fell_v[bmask].mean().item())
        if vidx is not None and hasattr(buf, "cmd_source_u1") and not cmd_source_u1_counts:
            su1_v = buf.cmd_source_u1[vidx]
            for code in sorted(SRC_NAMES):
                cmd_source_u1_counts[SRC_NAMES[code]] = int((su1_v == int(code)).sum().item())

        momentum_injected_t = getattr(cmd, "momentum_steps_injected", None)
        uniform_injected_t = getattr(cmd, "uniform_steps_injected", None)
        boundary_injected_t = getattr(cmd, "boundary_steps_injected", None)
        momentum_injected = (
            int(momentum_injected_t.item()) if momentum_injected_t is not None else 0
        )
        uniform_injected = int(uniform_injected_t.item()) if uniform_injected_t is not None else 0
        boundary_injected = (
            int(boundary_injected_t.item()) if boundary_injected_t is not None else 0
        )
        steps_injected_by_bucket = {
            "momentum": momentum_injected,
            "uniform": uniform_injected,
            "boundary": boundary_injected,
        }

        summary_stats: dict[str, Any] = {
            **buf_stats,
            "collect_mix_spec": mix_spec,
            "valid_rows": n_valid,
            "feasible_count": feasible_count,
            "fell_count": fell_count,
            "pushed_count": pushed_count,
            "mid_swing_count": mid_swing_count,
            "retargeted_count": retargeted_count,
            "boundary_env_count": boundary_env_count,
            "boundary_steps_injected": boundary_injected,
            "momentum_steps_injected": momentum_injected,
            "uniform_steps_injected": uniform_injected,
            "bucket_env_counts": bucket_env_counts,
            "steps_injected_by_bucket": steps_injected_by_bucket,
            "env_bucket_counts": env_bucket_counts,
            "env_bucket_feasible_rate": env_bucket_feasible_rate,
            "env_bucket_fell_rate": env_bucket_fell_rate,
            "cmd_source_u1_counts": cmd_source_u1_counts,
            "foot_contacts_active": has_contacts,
            "num_envs": int(args.num_envs),
            "num_steps": int(args.num_steps),
            "env_steps": int(args.num_envs) * int(args.num_steps),
            "elapsed_s": float(elapsed_total),
            "policy_generation": gen_tag,
        }

        collect_args = {
            "policy_ckpt": str(ckpt_path),
            "out": str(args.out),
            "num_envs": int(args.num_envs),
            "num_steps": int(args.num_steps),
            "episode_length_s": float(args.episode_length_s),
            "capacity": int(args.capacity),
            "device": device,
            "seed": int(args.seed),
            "step_scale": float(args.step_scale),
            "boundary_step_scale": float(args.boundary_step_scale),
            "retarget_prob": float(args.retarget_prob),
            "collect_mix_spec": mix_spec,
            "collect_mix": dataclasses.asdict(mix_cfg),
            "boundary_explore_ratio": float(mix_cfg.boundary),
            "enable_push": push_on,
            "push_scale": eff_push_scale,
            "push_dv_xy": push_dv_xy,
            "mu_min": float(args.mu_min),
            "mu_max": float(args.mu_max),
            "action_noise_std": float(args.action_noise_std),
            "obs_noise": not bool(args.no_obs_noise),
            "reset_noise": not bool(args.no_reset_noise),
            "domain_randomization": not bool(args.no_domain_randomization),
        }

        payload = {
            "schema_version": _SCHEMA_VERSION,
            "label_source": LABEL_SOURCE_REAL_SIM,
            "policy_ckpt_sha": policy_ckpt_sha,
            "policy_ckpt_path": str(ckpt_path),
            "policy_generation": gen_tag,
            "policy_checkpoint_info": gen_info,
            "thresholds": thresholds.to_dict(),
            "collect_args": collect_args,
            "stats": summary_stats,
            "buffer": buf.state_dict(),
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_path)
    finally:
        env.close()

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    bucket_lines: list[str] = []
    for bname in ("natural", "momentum", "uniform", "boundary", "unknown"):
        ecnt = bucket_env_counts.get(bname, 0)
        rcnt = env_bucket_counts.get(bname, 0)
        if ecnt > 0 or rcnt > 0:
            fr_s = _fmt_float(env_bucket_feasible_rate.get(bname))
            fl_s = _fmt_float(env_bucket_fell_rate.get(bname))
            inj_s = (
                f", injected={steps_injected_by_bucket[bname]}"
                if bname in steps_injected_by_bucket
                else ""
            )
            bucket_lines.append(
                f"    {bname:10s}: envs={ecnt:4d}, rows={rcnt:7d}, "
                f"feasible={fr_s}, fell={fl_s}{inj_s}"
            )
    src_summary = ", ".join(
        f"{k}={v}" for k, v in cmd_source_u1_counts.items() if int(v) > 0
    )
    bucket_block = ("\n  buckets:\n" + "\n".join(bucket_lines)) if bucket_lines else ""
    src_block = f"\n  cmd_source_u1     : {src_summary}" if src_summary else ""
    print(
        "\n[collect] Summary\n"
        f"  output            : {out_path} ({size_mb:.2f} MiB)\n"
        f"  collect_mix       : {mix_spec}\n"
        f"  label_source      : {LABEL_SOURCE_REAL_SIM}\n"
        f"  policy_generation : {gen_tag}\n"
        f"  policy_ckpt_sha   : {policy_ckpt_sha}\n"
        f"  valid_rows        : {n_valid} / {args.capacity} "
        f"(total_written={summary_stats['total_written']})\n"
        f"  feasible          : {feasible_count} "
        f"({_fmt_float(summary_stats.get('feasible_rate'))})\n"
        f"  fell              : {fell_count} ({_fmt_float(summary_stats.get('fell_rate'))})\n"
        f"  pushed            : {pushed_count} ({_fmt_float(summary_stats.get('pushed_rate'))})\n"
        f"  mid_swing         : {mid_swing_count} "
        f"({_fmt_float(summary_stats.get('mid_valid_rate'))})\n"
        f"  retargeted        : {retargeted_count} "
        f"({_fmt_float(summary_stats.get('retargeted_rate'))})\n"
        f"  contacts_valid    : {_fmt_float(summary_stats.get('contacts_valid_rate'))}\n"
        f"  boundary_injected : {boundary_injected} (across {boundary_env_count} envs)"
        f"{bucket_block}{src_block}\n"
        f"  elapsed_s         : {elapsed_total:.2f}s",
        flush=True,
    )
    return summary_stats


# ---------------------------------------------------------------------------
# Subcommand 2: train (ZERO mjlab / mujoco imports)
# ---------------------------------------------------------------------------


def run_train(args: argparse.Namespace) -> dict[str, Any]:
    """Train, calibrate, evaluate, and export ``LandabilityHead`` on real-sim ``.pt`` buffer(s)."""
    _ensure_repo_src_on_path()
    import torch

    from supermimic.world_model.landability import (
        LandabilityHead,
        export_landability_numpy,
        export_landability_onnx,
    )
    from supermimic.world_model.landability_trainer import (
        LandabilityTrainer,
        dataset_from_step_outcome_buffer,
        parse_calib_buckets,
        split_train_val_dataset,
    )

    hidden_dims = _parse_int_tuple(args.hidden_dims, name="hidden-dims")
    margin_weights = _parse_float_tuple(args.margin_weights, name="margin-weights", expected_len=6)
    calib_buckets = parse_calib_buckets(getattr(args, "calib_buckets", _DEFAULT_CALIB_BUCKETS))
    device = _resolve_device(args.device)

    data_paths = [Path(p) for p in args.data]
    for p in data_paths:
        if not p.is_file():
            raise FileNotFoundError(f"StepOutcomeBuffer dataset not found: {p}")

    # Enforce strict provenance (`label_source == "real_sim"` and identical `policy_ckpt_sha`).
    buf, wrapper_meta = _load_buffers_with_wrapper_meta(
        data_paths,
        require_nonempty_sha=bool(args.require_nonempty_sha),
    )
    thresholds = _build_thresholds_override(args, base=buf.thresholds) or buf.thresholds

    cfg = _make_landability_cfg(
        hidden_dims=hidden_dims,
        activation=str(args.activation),
        dropout=float(args.dropout),
        softplus_beta=float(args.softplus_beta),
        xi_noise_std=float(args.xi_noise_std),
        xi_dropout_prob=float(args.xi_dropout_prob),
        w_feasible_bce=float(args.w_feasible_bce),
        w_margin_huber=float(args.w_margin_huber),
        margin_weights=margin_weights,
        margin_huber_beta=float(args.margin_huber_beta),
        w_fall_bce=float(args.w_fall_bce),
        auto_pos_weight=not bool(args.no_auto_pos_weight),
        pos_weight_max=float(args.pos_weight_max),
        lr=float(args.lr),
        min_lr_ratio=float(args.min_lr_ratio),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        val_fraction=float(args.val_fraction),
        seed=int(args.seed),
        exclude_pushed=not bool(args.include_pushed_in_train),
        include_mid_swing=not bool(args.no_mid_swing),
        calibrate_temperature=not bool(args.no_calibrate_temperature),
        ece_num_bins=int(args.ece_num_bins),
        high_risk_tilt_deg=float(args.high_risk_tilt_deg),
        decision_threshold=float(args.decision_threshold),
        gate_auroc_min=float(args.gate_auroc_min),
        gate_ece_max=float(args.gate_ece_max),
        gate_high_risk_fpr_max=float(args.gate_high_risk_fpr_max),
    )

    if wrapper_meta["policy_generation"] == "footstep_walk_v2":
        print(
            "[WARNING] Training LandabilityHead on legacy footstep_walk_v2 dataset "
            f"(policy_ckpt_sha={buf.policy_ckpt_sha!r}). Strictly for pipeline smoke-testing / "
            "historical comparison; do not deploy with a footstep_walk_v3 policy.",
            file=sys.stderr,
            flush=True,
        )

    print(
        f"[train] files={len(data_paths)} merged_steps={buf.size} "
        f"label_source={buf.label_source} policy_ckpt_sha={buf.policy_ckpt_sha or '<empty>'} "
        f"gen={wrapper_meta['policy_generation'] or 'unspecified'} "
        f"hidden={hidden_dims} act={cfg.activation} epochs={cfg.epochs} "
        f"bs={cfg.batch_size} exclude_pushed={cfg.exclude_pushed} "
        f"include_mid_swing={cfg.include_mid_swing} "
        f"calib_buckets={','.join(calib_buckets)} device={device}",
        flush=True,
    )

    full_ds = dataset_from_step_outcome_buffer(
        buf,
        thresholds=thresholds,
        include_mid_swing=bool(cfg.include_mid_swing),
        exclude_pushed=False,
        source_paths=tuple(str(p) for p in data_paths),
    )
    if len(full_ds) == 0:
        raise ValueError("Merged StepOutcomeBuffer produced 0 samples; nothing to train on.")

    torch.manual_seed(int(cfg.seed))
    model = LandabilityHead(
        cfg=cfg,
        policy_ckpt_sha=buf.policy_ckpt_sha,
        label_source=buf.label_source,
        thresholds=thresholds,
    )
    trainer = LandabilityTrainer(model, cfg=cfg, device=device, calib_buckets=calib_buckets)
    t0 = time.perf_counter()
    summary = trainer.fit(
        full_ds,
        thresholds=thresholds,
        fit_normalizer=True,
        verbose=bool(args.verbose),
        calib_buckets=calib_buckets,
    )
    elapsed_s = time.perf_counter() - t0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_out = out_dir / "landability_ckpt.pt"
    model_cpu = model.to("cpu").eval()
    extra_meta = {
        "cfg": dataclasses.asdict(cfg),
        "calib_buckets": list(calib_buckets),
        "source_paths": [str(p) for p in data_paths],
        "policy_generation": wrapper_meta["policy_generation"],
        "policy_ckpt_paths": wrapper_meta["policy_ckpt_paths"],
        "best_epoch": summary.get("best_epoch"),
        "calibration": _json_safe(summary.get("calibration")),
        "gates": _json_safe(summary.get("gates")),
        "splits": _json_safe(summary.get("splits")),
        "train_elapsed_s": float(elapsed_s),
    }
    model_cpu.save_checkpoint(ckpt_out, extra=extra_meta)

    exports: dict[str, Any] = {"ckpt_path": str(ckpt_out)}
    if bool(args.export_onnx):
        onnx_out = out_dir / "landability.onnx"
        onnx_info = export_landability_onnx(
            model_cpu,
            onnx_out,
            opset=int(args.onnx_opset),
            max_ir_version=int(args.max_ir_version),
            verify=True,
            atol=float(args.onnx_atol),
            seed=int(args.seed),
        )
        exports["onnx"] = _json_safe(onnx_info)
        print(
            f"[train] exported ONNX -> {onnx_out} "
            f"(IR {onnx_info['ir_version']}, opset {onnx_info['opset']}, "
            f"backend={onnx_info['backend']}, max|d|={onnx_info['max_abs_diff']:.2e})",
            flush=True,
        )

    if bool(args.export_numpy):
        np_out = out_dir / "landability_np.npz"
        _, np_diff = export_landability_numpy(
            model_cpu,
            np_out,
            verify=True,
            atol=float(args.onnx_atol),
            seed=int(args.seed),
        )
        exports["numpy"] = {
            "path": str(np_out),
            "bytes": int(np_out.stat().st_size),
            "max_abs_diff": float(np_diff),
        }
        print(
            f"[train] exported NumPy -> {np_out} "
            f"({np_out.stat().st_size / 1024.0:.1f} KiB, max|d|={np_diff:.2e})",
            flush=True,
        )

    want_heatmap = bool(args.export_heatmap) or bool(args.save_heatmap_png)
    if want_heatmap:
        splits_ds = split_train_val_dataset(
            full_ds,
            val_fraction=float(cfg.val_fraction),
            seed=int(cfg.seed),
            exclude_pushed_train=bool(cfg.exclude_pushed),
        )
        rep_ds = splits_ds["val"] if len(splits_ds["val"]) > 0 else splits_ds["train"]
        base_59, sign_y, src_desc = _select_representative_base_state(
            rep_ds,
            swing_foot=str(args.heatmap_swing_foot),
            step_duration=float(args.heatmap_step_duration),
        )
        g_size = int(args.heatmap_grid_size)
        hm_stem = f"heatmap_{g_size}x{g_size}"
        hm_npz = out_dir / f"{hm_stem}.npz"
        hm_png = (out_dir / f"{hm_stem}.png") if bool(args.save_heatmap_png) else None
        hm_info = _save_heatmap_artifacts(
            model_cpu,
            base_state_59=base_59,
            swing_sign_y=sign_y,
            npz_out=hm_npz,
            png_out=hm_png,
            grid_size=g_size,
            dpsi=float(args.heatmap_dpsi),
            step_duration=float(args.heatmap_step_duration),
            source_desc=src_desc,
        )
        exports["heatmap"] = _json_safe(hm_info)
        print(
            f"[train] exported heatmap -> {hm_npz} "
            f"(shape={hm_info['shape']}, valid={hm_info['valid_cells']}/{hm_info['total_cells']}, "
            f"source={src_desc})",
            flush=True,
        )

    gate_report_text = str(summary.get("gate_report", ""))
    val_all = summary.get("val_all_metrics") or summary.get("val_metrics") or {}
    bucket_table = _format_bucket_table(val_all) if isinstance(val_all, dict) and val_all else ""

    header_lines = [
        f"label_source      : {buf.label_source}",
        f"policy_ckpt_sha   : {buf.policy_ckpt_sha or '<empty>'}",
        f"policy_generation : {wrapper_meta['policy_generation'] or 'unspecified'}",
        f"source_files      : {', '.join(str(p) for p in data_paths)}",
        f"merged_step_rows  : {buf.size}",
        f"calib_buckets     : {', '.join(calib_buckets)}",
        f"thresholds        : {json.dumps(thresholds.to_dict())}",
        f"best_epoch        : {summary.get('best_epoch')} / {cfg.epochs}",
        f"temperature       : {float(model_cpu.temperature.item()):.6f}",
        f"train_elapsed_s   : {elapsed_s:.2f}",
    ]
    full_report = "\n".join(
        part
        for part in (
            "\n".join(header_lines),
            "",
            gate_report_text,
            "",
            "Validation Bucket Breakdown (val_all):" if bucket_table else "",
            bucket_table,
        )
        if part is not None
    ).strip() + "\n"

    gate_out = out_dir / "gate_report.txt"
    gate_out.write_text(full_report, encoding="utf-8")

    metrics_payload = {
        "schema_version": _SCHEMA_VERSION,
        "label_source": buf.label_source,
        "policy_ckpt_sha": buf.policy_ckpt_sha,
        "policy_generation": wrapper_meta["policy_generation"],
        "source_paths": [str(p) for p in data_paths],
        "calib_buckets": list(calib_buckets),
        "thresholds": thresholds.to_dict(),
        "cfg": dataclasses.asdict(cfg),
        "best_epoch": summary.get("best_epoch"),
        "temperature": float(model_cpu.temperature.item()),
        "train_elapsed_s": float(elapsed_s),
        "splits": summary.get("splits"),
        "calibration": summary.get("calibration"),
        "train_metrics": summary.get("train_metrics"),
        "val_metrics": summary.get("val_metrics"),
        "val_calib_metrics": summary.get("val_calib_metrics"),
        "val_all_metrics": summary.get("val_all_metrics"),
        "pushed_metrics": summary.get("pushed_metrics"),
        "gates": summary.get("gates"),
        "history": summary.get("history"),
        "exports": exports,
    }
    metrics_out = out_dir / "metrics.json"
    metrics_out.write_text(json.dumps(_json_safe(metrics_payload), indent=2), encoding="utf-8")

    print(f"\n{full_report}", end="", flush=True)
    print(f"[train] wrote {ckpt_out}, {metrics_out}, {gate_out}", flush=True)
    return metrics_payload


# ---------------------------------------------------------------------------
# Subcommand 3: eval (ZERO mjlab / mujoco imports)
# ---------------------------------------------------------------------------


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate ``landability_ckpt.pt`` on real-sim ``.pt`` buffer(s) with provenance & gates."""
    _ensure_repo_src_on_path()
    import torch

    from supermimic.world_model.landability import LandabilityHead
    from supermimic.world_model.landability_trainer import (
        calib_bucket_mask,
        dataset_from_step_outcome_buffer,
        evaluate_landability,
        format_gate_report,
        load_and_merge_step_outcome_buffers,
        parse_calib_buckets,
    )

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Landability checkpoint not found: {ckpt_path}")
    data_paths = [Path(p) for p in args.data]
    for p in data_paths:
        if not p.is_file():
            raise FileNotFoundError(f"StepOutcomeBuffer dataset not found: {p}")

    calib_buckets = parse_calib_buckets(getattr(args, "calib_buckets", _DEFAULT_CALIB_BUCKETS))
    device = _resolve_device(args.device)
    model = LandabilityHead.from_checkpoint(ckpt_path, map_location=device)
    meta = model.get_metadata()
    if meta.get("label_source") != _LABEL_SOURCE_REAL_SIM:
        raise ValueError(
            f"Refusing checkpoint with label_source={meta.get('label_source')!r}; "
            f"expected {_LABEL_SOURCE_REAL_SIM!r}."
        )

    buf = load_and_merge_step_outcome_buffers(data_paths)
    ckpt_sha = str(meta.get("policy_ckpt_sha", ""))
    data_sha = str(buf.policy_ckpt_sha)
    if ckpt_sha != data_sha:
        if not bool(args.allow_cross_policy_eval):
            raise ValueError(
                "Refusing to evaluate LandabilityHead checkpoint on dataset with mismatched "
                f"policy_ckpt_sha (ckpt={ckpt_sha!r} vs data={data_sha!r}). "
                "Decision D2 forbids silent cross-policy evaluation; pass "
                "--allow-cross-policy-eval explicitly for diagnostic cross-checkpoint eval."
            )
        print(
            "[WARNING] Cross-policy diagnostic evaluation enabled "
            f"(ckpt policy_ckpt_sha={ckpt_sha!r} != data policy_ckpt_sha={data_sha!r}).",
            file=sys.stderr,
            flush=True,
        )

    base_thr = meta.get("thresholds") or buf.thresholds
    thresholds_ov = _build_thresholds_override(args, base=base_thr)
    from supermimic.data.step_outcome_buffer import StepOutcomeThresholds

    eff_thresholds = (
        thresholds_ov
        if thresholds_ov is not None
        else (
            StepOutcomeThresholds.from_dict(base_thr)
            if isinstance(base_thr, dict)
            else base_thr
        )
    )

    ds = dataset_from_step_outcome_buffer(
        buf,
        thresholds=eff_thresholds,
        include_mid_swing=not bool(args.no_mid_swing),
        exclude_pushed=bool(args.exclude_pushed),
    )
    if len(ds) == 0:
        raise ValueError("Dataset produced 0 eligible rows after filtering.")

    metrics = evaluate_landability(
        model,
        ds,
        thresholds=eff_thresholds,
        ece_num_bins=int(args.ece_num_bins),
        high_risk_tilt_deg=float(args.high_risk_tilt_deg),
        decision_threshold=float(args.decision_threshold),
        batch_size=int(args.batch_size),
        include_buckets=True,
        device=device,
    )

    buckets = metrics.get("buckets", {}) if isinstance(metrics.get("buckets"), dict) else {}
    unpushed_m = buckets.get("unpushed")
    pushed_m = buckets.get("pushed")
    has_unpushed = isinstance(unpushed_m, dict) and int(unpushed_m.get("count", 0)) > 0
    has_pushed = isinstance(pushed_m, dict) and int(pushed_m.get("count", 0)) > 0
    pushed_for_gate = pushed_m if has_pushed else None

    calib_fallback = False
    if has_unpushed:
        unpushed_mask = ~ds.pushed_in_step.detach().cpu().to(dtype=torch.bool)
        calib_mask = unpushed_mask & calib_bucket_mask(ds.env_bucket, calib_buckets)
        n_calib = int(calib_mask.sum().item())
        n_unpushed = int(unpushed_mask.sum().item())
        if n_calib == 0:
            print(
                f"[WARN] 0 unpushed rows match --calib-buckets={','.join(calib_buckets)}; "
                "falling back to all unpushed rows for E1 gate.",
                file=sys.stderr,
                flush=True,
            )
            calib_fallback = True
            primary_metrics = unpushed_m
            primary_scope = "unpushed"
        elif n_calib == n_unpushed:
            primary_metrics = unpushed_m
            primary_scope = "unpushed"
        else:
            calib_ds = ds.subset(calib_mask)
            primary_metrics = evaluate_landability(
                model,
                calib_ds,
                thresholds=eff_thresholds,
                ece_num_bins=int(args.ece_num_bins),
                high_risk_tilt_deg=float(args.high_risk_tilt_deg),
                decision_threshold=float(args.decision_threshold),
                batch_size=int(args.batch_size),
                include_buckets=False,
                device=device,
            )
            primary_scope = f"unpushed_calib({','.join(calib_buckets)})"
    else:
        primary_metrics = metrics
        primary_scope = "all"

    cfg = _make_landability_cfg(
        ece_num_bins=int(args.ece_num_bins),
        high_risk_tilt_deg=float(args.high_risk_tilt_deg),
        decision_threshold=float(args.decision_threshold),
        gate_auroc_min=float(args.gate_auroc_min),
        gate_ece_max=float(args.gate_ece_max),
        gate_high_risk_fpr_max=float(args.gate_high_risk_fpr_max),
    )
    gate_report_text, gates = format_gate_report(
        primary_metrics,
        cfg,
        pushed_metrics=pushed_for_gate,
        bucket_metrics=metrics,
        calib_buckets=calib_buckets,
    )

    print(
        f"[eval] ckpt={ckpt_path} sha={ckpt_sha or '<empty>'} | "
        f"data={len(data_paths)} file(s) ({len(ds)} snapshots, sha={data_sha or '<empty>'}) | "
        f"calib_buckets={','.join(calib_buckets)} | "
        f"temperature={float(model.temperature.item()):.6f} | "
        f"thresholds={json.dumps(eff_thresholds.to_dict())}",
        flush=True,
    )
    print("\nBucket Metrics:")
    print(_format_bucket_table(metrics))
    print(f"\nExit Gate Report (primary={primary_scope}):")
    print(gate_report_text, flush=True)

    payload = {
        "schema_version": _SCHEMA_VERSION,
        "ckpt": str(ckpt_path),
        "data": [str(p) for p in data_paths],
        "label_source": _LABEL_SOURCE_REAL_SIM,
        "ckpt_policy_ckpt_sha": ckpt_sha,
        "data_policy_ckpt_sha": data_sha,
        "cross_policy_eval": ckpt_sha != data_sha,
        "calib_buckets": list(calib_buckets),
        "calib_fallback": calib_fallback,
        "thresholds": eff_thresholds.to_dict(),
        "temperature": float(model.temperature.item()),
        "primary_scope": primary_scope,
        "calib_metrics": primary_metrics,
        "metrics": metrics,
        "pushed_metrics": pushed_for_gate,
        "gates": gates,
        "gate_report": gate_report_text,
    }
    if args.out_json is not None:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
        print(f"[eval] wrote {out_json}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# Subcommand 4: export (ZERO mjlab / mujoco imports)
# ---------------------------------------------------------------------------


def _benchmark_fn_ms(fn: Any, *, warmup: int, iters: int) -> dict[str, float]:
    import numpy as np

    for _ in range(max(1, warmup)):
        fn()
    times = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        fn()
        times[i] = (time.perf_counter() - t0) * 1000.0
    return {
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "mean_ms": float(np.mean(times)),
        "iters": int(iters),
    }


def run_export(args: argparse.Namespace) -> dict[str, Any]:
    """Export ``landability_ckpt.pt`` to ONNX (IR <= 9), pure NumPy ``.npz``, and/or heatmap."""
    _ensure_repo_src_on_path()
    import numpy as np
    import torch

    from supermimic.world_model.landability import (
        LandabilityHead,
        export_landability_numpy,
        export_landability_onnx,
    )

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Landability checkpoint not found: {ckpt_path}")

    has_action = any(
        [
            args.onnx_out is not None,
            args.numpy_out is not None,
            args.heatmap_out is not None,
            args.heatmap_png is not None,
            int(args.benchmark_iters) > 0,
        ]
    )
    if not has_action:
        raise ValueError(
            "Specify at least one of --onnx-out, --numpy-out, --heatmap-out, --heatmap-png, "
            "or --benchmark-iters > 0."
        )

    model = LandabilityHead.from_checkpoint(ckpt_path, map_location="cpu").eval()
    meta = model.get_metadata()
    result: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "label_source": meta.get("label_source"),
        "policy_ckpt_sha": meta.get("policy_ckpt_sha", ""),
        "temperature": float(model.temperature.item()),
    }

    onnx_path: Path | None = None
    if args.onnx_out is not None:
        onnx_path = Path(args.onnx_out)
        onnx_info = export_landability_onnx(
            model,
            onnx_path,
            opset=int(args.opset),
            max_ir_version=int(args.max_ir_version),
            verify=True,
            atol=float(args.atol),
        )
        result["onnx"] = _json_safe(onnx_info)
        print(
            f"[export] ONNX -> {onnx_path} "
            f"({onnx_path.stat().st_size / 1024.0:.1f} KiB, IR {onnx_info['ir_version']}, "
            f"opset {onnx_info['opset']}, backend={onnx_info['backend']}, "
            f"max|d|={onnx_info['max_abs_diff']:.2e})",
            flush=True,
        )

    np_head = None
    if args.numpy_out is not None:
        np_path = Path(args.numpy_out)
        np_head, np_diff = export_landability_numpy(
            model,
            np_path,
            verify=True,
            atol=float(args.atol),
        )
        result["numpy"] = {
            "path": str(np_path),
            "bytes": int(np_path.stat().st_size),
            "max_abs_diff": float(np_diff),
        }
        print(
            f"[export] NumPy -> {np_path} "
            f"({np_path.stat().st_size / 1024.0:.1f} KiB, max|d|={np_diff:.2e})",
            flush=True,
        )

    if args.heatmap_out is not None or args.heatmap_png is not None:
        ds = None
        if args.data:
            from supermimic.world_model.landability_trainer import (
                dataset_from_step_outcome_buffer,
                load_and_merge_step_outcome_buffers,
            )

            data_paths = [Path(p) for p in args.data]
            buf = load_and_merge_step_outcome_buffers(data_paths)
            ckpt_sha = str(meta.get("policy_ckpt_sha", ""))
            if ckpt_sha != str(buf.policy_ckpt_sha) and not bool(args.allow_cross_policy_eval):
                raise ValueError(
                    "Heatmap --data policy_ckpt_sha mismatch "
                    f"(ckpt={ckpt_sha!r} vs data={buf.policy_ckpt_sha!r}); "
                    "pass --allow-cross-policy-eval to override."
                )
            ds = dataset_from_step_outcome_buffer(buf, include_mid_swing=True, exclude_pushed=False)

        dx_range = (
            _parse_range_pair(args.dx_range, name="dx-range")
            if args.dx_range is not None
            else None
        )
        dy_range = (
            _parse_range_pair(args.dy_range, name="dy-range")
            if args.dy_range is not None
            else None
        )
        base_59, sign_y, src_desc = _select_representative_base_state(
            ds,
            swing_foot=str(args.swing_foot),
            sample_index=int(args.sample_index),
            step_duration=float(args.step_duration),
        )
        hm_info = _save_heatmap_artifacts(
            model,
            base_state_59=base_59,
            swing_sign_y=sign_y,
            npz_out=Path(args.heatmap_out) if args.heatmap_out is not None else None,
            png_out=Path(args.heatmap_png) if args.heatmap_png is not None else None,
            grid_size=int(args.grid_size),
            dx_range=dx_range,
            dy_range=dy_range,
            dpsi=float(args.dpsi),
            step_duration=float(args.step_duration),
            stop_1=float(args.stop_1),
            apply_kinematic_mask=not bool(args.no_kinematic_mask),
            source_desc=src_desc,
        )
        result["heatmap"] = _json_safe(hm_info)
        print(
            f"[export] Heatmap -> npz={hm_info['npz_path']} png={hm_info['png_path']} "
            f"(shape={hm_info['shape']}, valid={hm_info['valid_cells']}/{hm_info['total_cells']}, "
            f"mean_p={_fmt_float(hm_info['mean_valid_p_feasible'])}, source={src_desc})",
            flush=True,
        )

    bench_iters = int(args.benchmark_iters)
    if bench_iters > 0:
        if np_head is None:
            np_head, _ = export_landability_numpy(model, out_path=None, verify=False)
        rng = np.random.default_rng(0)
        g_size = int(args.grid_size)
        g_batch = g_size * g_size
        warmup = min(50, max(5, bench_iters // 5))
        bench: dict[str, Any] = {}
        print(f"\n[export] CPU Latency Benchmark (warmup={warmup}, iters={bench_iters}):")
        for tag, bsz in (("single_B1", 1), ("modes_B3", 3), (f"grid_{g_size}x{g_size}_B{g_batch}", g_batch)):
            x_np = rng.standard_normal((bsz, 71)).astype(np.float32)
            x_np[:, 70] = (rng.random(bsz) > 0.5).astype(np.float32)
            x_t = torch.from_numpy(x_np)
            st_np = _benchmark_fn_ms(lambda arr=x_np: np_head.predict(arr), warmup=warmup, iters=bench_iters)
            with torch.no_grad():
                st_pt = _benchmark_fn_ms(
                    lambda ten=x_t: model.predict_tensor(ten), warmup=warmup, iters=bench_iters
                )
            bench[tag] = {"numpy": st_np, "pytorch_cpu": st_pt}
            msg = (
                f"  {tag:20s} | numpy med={st_np['median_ms']:.4f} ms (p99={st_np['p99_ms']:.4f}) | "
                f"torch med={st_pt['median_ms']:.4f} ms (p99={st_pt['p99_ms']:.4f})"
            )
            if onnx_path is not None:
                try:
                    import onnxruntime as ort

                    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                    in_name = sess.get_inputs()[0].name
                    st_ort = _benchmark_fn_ms(
                        lambda s=sess, n=in_name, arr=x_np: s.run(None, {n: arr}),
                        warmup=warmup,
                        iters=bench_iters,
                    )
                    bench[tag]["onnxruntime_cpu"] = st_ort
                    msg += f" | ort med={st_ort['median_ms']:.4f} ms (p99={st_ort['p99_ms']:.4f})"
                except ImportError:
                    pass
            print(msg, flush=True)
        result["benchmark"] = bench

    return result


# ---------------------------------------------------------------------------
# Subcommand 5: pipeline (chains collect -> train + export)
# ---------------------------------------------------------------------------


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Chain ``collect -> train`` (including ONNX/NumPy/optional heatmap export)."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_out = (
        Path(args.dataset_out) if args.dataset_out is not None else (out_dir / "step_outcomes.pt")
    )

    collect_ns = argparse.Namespace(**vars(args))
    collect_ns.out = str(dataset_out)
    collect_stats = run_collect(collect_ns)

    train_ns = argparse.Namespace(**vars(args))
    train_ns.data = [str(dataset_out)]
    train_ns.out_dir = str(out_dir)
    train_stats = run_train(train_ns)
    return {"collect": collect_stats, "train": train_stats}


# ---------------------------------------------------------------------------
# Argument parser (pure stdlib; zero heavy imports)
# ---------------------------------------------------------------------------


def _add_threshold_args(parser: argparse.ArgumentParser) -> None:
    grp = parser.add_argument_group("online StepOutcomeThresholds overrides (Decision E1)")
    grp.add_argument("--max-tilt-deg", type=float, default=None, help="Max peak tilt [deg] (default 18.0).")
    grp.add_argument("--max-land-xy", type=float, default=None, help="Max landing XY error [m] (default 0.05).")
    grp.add_argument("--max-land-yaw", type=float, default=None, help="Max landing yaw error [rad] (default 0.15).")
    grp.add_argument("--max-slip", type=float, default=None, help="Max stance foot slip [m] (default 0.04).")
    grp.add_argument("--max-torque-ratio", type=float, default=None, help="Max |tau|/tau_limit ratio (default 0.95).")


def _add_collect_args(
    parser: argparse.ArgumentParser,
    *,
    include_out: bool = True,
    include_common: bool = True,
) -> None:
    parser.add_argument(
        "--policy-ckpt",
        required=True,
        help="Path to discrete 17-D footstep_walk checkpoint (.pt; default expectation: footstep_walk_v3).",
    )
    if include_out:
        parser.add_argument(
            "--out",
            required=True,
            help="Output .pt path for collected pure real_sim StepOutcomeBuffer payload.",
        )
    parser.add_argument("--num-envs", type=int, default=512, help="Parallel MuJoCo Warp envs (default 512; e.g. 4096 for full Gen 0b).")
    parser.add_argument("--num-steps", type=int, default=500, help="Environment rollout steps per env (default 500).")
    parser.add_argument("--episode-length-s", type=float, default=10.0, help="Max episode length in seconds (default 10.0).")
    parser.add_argument("--capacity", type=int, default=_DEFAULT_BUFFER_CAPACITY, help=f"StepOutcomeBuffer capacity (default {_DEFAULT_BUFFER_CAPACITY}).")
    if include_common:
        parser.add_argument("--device", type=str, default="auto", help="Torch/sim device ('auto', 'cuda:0', 'cpu').")
        parser.add_argument("--seed", type=int, default=_DEFAULT_SEED, help=f"Random seed (default {_DEFAULT_SEED}).")
    parser.add_argument("--step-scale", type=float, default=_DEFAULT_STEP_SCALE, help="Base curriculum step_scale in [0, 1] (default 1.0).")
    parser.add_argument("--boundary-step-scale", type=float, default=_DEFAULT_BOUNDARY_STEP_SCALE, help="Step scale for boundary-exploration envs in [0, 1] (default 1.0).")
    parser.add_argument("--retarget-prob", type=float, default=_DEFAULT_RETARGET_PROB, help="Mid-swing retarget probability in [0, 0.5] (default 0.25).")
    parser.add_argument(
        "--collect-mix",
        type=str,
        default=_DEFAULT_COLLECT_MIX,
        help=(
            "Per-env collection mix preset ('legacy' or 'v2') or custom ratios "
            "(e.g. 'natural=0.4,momentum=0.25,uniform=0.2,boundary=0.15'; default 'legacy')."
        ),
    )
    parser.add_argument(
        "--boundary-explore-ratio",
        type=float,
        default=None,
        help=(
            "Fraction of envs sampling extreme kinematically feasible boundary steps in "
            "'legacy' mix (default 0.20; error if set to non-default with non-legacy --collect-mix)."
        ),
    )
    parser.add_argument(
        "--enable-push",
        action="store_true",
        help="Enable RandomVelocityImpulse pushes (for collecting pushed calibration subset; default off).",
    )
    parser.add_argument("--push-scale", type=float, default=_DEFAULT_PUSH_SCALE, help="Velocity impulse scale in [0, 1] when --enable-push is set (default 0.85).")
    parser.add_argument("--push-dv-xy", type=float, default=_DEFAULT_PUSH_DV_XY, help="Max linear velocity impulse [m/s] when --enable-push is set (default 0.45).")
    parser.add_argument("--mu-min", type=float, default=_DEFAULT_MU_MIN, help="Minimum sliding friction mu (default 0.20).")
    parser.add_argument("--mu-max", type=float, default=_DEFAULT_MU_MAX, help="Maximum sliding friction mu (default 1.35).")
    parser.add_argument("--action-noise-std", type=float, default=_DEFAULT_ACTION_NOISE_STD, help="Action exploration noise std matching cooled v3 policy (default 0.03).")
    parser.add_argument("--no-obs-noise", action="store_true", help="Disable observation noise during collection.")
    parser.add_argument("--no-reset-noise", action="store_true", help="Disable spawn pose/velocity/joint reset noise.")
    parser.add_argument("--no-domain-randomization", action="store_true", help="Disable domain randomization during collection.")
    parser.add_argument(
        "--strict-v3",
        action="store_true",
        help="Fail instead of warning if --policy-ckpt is not detected as footstep_walk_v3.",
    )
    parser.add_argument("--log-interval", type=int, default=100, help="Progress log interval in env steps (0 disables; default 100).")


def _add_train_args(
    parser: argparse.ArgumentParser,
    *,
    include_data: bool = True,
    include_common: bool = True,
) -> None:
    if include_data:
        parser.add_argument(
            "--data",
            nargs="+",
            required=True,
            help="One or more .pt StepOutcomeBuffer files (must share identical policy_ckpt_sha and label_source='real_sim').",
        )
    parser.add_argument("--out-dir", required=True, help="Output directory for checkpoint, metrics, gate report, and exports.")

    mgrp = parser.add_argument_group("model & trainer hyperparameters (LandabilityCfg)")
    mgrp.add_argument("--hidden-dims", type=str, default=_DEFAULT_HIDDEN_DIMS, help=f"Comma-separated MLP hidden widths (default {_DEFAULT_HIDDEN_DIMS!r}).")
    mgrp.add_argument("--activation", choices=("silu", "gelu", "tanh", "relu"), default=_DEFAULT_ACTIVATION, help=f"MLP activation (default {_DEFAULT_ACTIVATION}).")
    mgrp.add_argument("--dropout", type=float, default=_DEFAULT_DROPOUT, help="Hidden dropout probability (default 0.0).")
    mgrp.add_argument("--softplus-beta", type=float, default=_DEFAULT_SOFTPLUS_BETA, help="Softplus beta for non-negative margins (default 1.0).")
    mgrp.add_argument("--xi-noise-std", type=float, default=_DEFAULT_XI_NOISE_STD, help="Training Gaussian noise std on xi_contact[0:6] (default 0.05).")
    mgrp.add_argument("--xi-dropout-prob", type=float, default=_DEFAULT_XI_DROPOUT_PROB, help="Training full 6-D xi_contact modality dropout prob (default 0.15).")
    mgrp.add_argument("--w-feasible-bce", type=float, default=_DEFAULT_W_FEASIBLE_BCE, help="Weight on feasible BCE loss (default 1.0).")
    mgrp.add_argument("--w-margin-huber", type=float, default=_DEFAULT_W_MARGIN_HUBER, help="Weight on 6-D continuous margin Smooth-L1 loss (default 1.0).")
    mgrp.add_argument("--margin-weights", type=str, default=_DEFAULT_MARGIN_WEIGHTS, help="6 comma-separated weights for [e_land_xy, e_land_yaw, peak_tilt, max_slip, torque_ratio, e_dcm].")
    mgrp.add_argument("--margin-huber-beta", type=float, default=_DEFAULT_MARGIN_HUBER_BETA, help="Smooth-L1 beta for margin regression (default 0.1).")
    mgrp.add_argument("--w-fall-bce", type=float, default=_DEFAULT_W_FALL_BCE, help="Weight on p_fall BCE loss (default 1.0).")
    mgrp.add_argument("--no-auto-pos-weight", action="store_true", help="Disable automatic n_neg/n_pos BCE weighting.")
    mgrp.add_argument("--pos-weight-max", type=float, default=_DEFAULT_POS_WEIGHT_MAX, help="Clamp bound for auto pos_weight (default 10.0).")
    mgrp.add_argument("--lr", type=float, default=_DEFAULT_LR, help="Initial AdamW learning rate (default 1e-3).")
    mgrp.add_argument("--min-lr-ratio", type=float, default=_DEFAULT_MIN_LR_RATIO, help="Cosine final LR ratio (default 0.05).")
    mgrp.add_argument("--weight-decay", type=float, default=_DEFAULT_WEIGHT_DECAY, help="AdamW weight decay on ndim >= 2 weights (default 1e-4).")
    mgrp.add_argument("--grad-clip", type=float, default=_DEFAULT_GRAD_CLIP, help="Global grad-norm clip (default 1.0).")
    mgrp.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE, help=f"Training minibatch size (default {_DEFAULT_BATCH_SIZE}).")
    mgrp.add_argument("--epochs", type=int, default=_DEFAULT_EPOCHS, help=f"Training epochs (default {_DEFAULT_EPOCHS}).")
    mgrp.add_argument("--val-fraction", type=float, default=_DEFAULT_VAL_FRACTION, help=f"Validation split fraction (default {_DEFAULT_VAL_FRACTION}).")
    if include_common:
        mgrp.add_argument("--seed", type=int, default=_DEFAULT_SEED, help=f"Random seed (default {_DEFAULT_SEED}).")
        mgrp.add_argument("--device", type=str, default="auto", help="Torch device ('auto', 'cuda:0', 'cpu').")
    mgrp.add_argument("--include-pushed-in-train", action="store_true", help="Include pushed_in_step rows in training split (default excludes them).")
    mgrp.add_argument("--no-mid-swing", action="store_true", help="Train/eval only on phi=0 step_start snapshots (exclude mid-swing snapshots).")
    mgrp.add_argument("--no-calibrate-temperature", action="store_true", help="Skip post-hoc validation temperature scaling.")
    mgrp.add_argument(
        "--calib-buckets",
        type=str,
        default=_DEFAULT_CALIB_BUCKETS,
        help=(
            "Comma-separated env buckets used for temperature calibration and primary E1 gate "
            f"(default {_DEFAULT_CALIB_BUCKETS!r})."
        ),
    )
    mgrp.add_argument("--ece-num-bins", type=int, default=_DEFAULT_ECE_NUM_BINS, help=f"Number of ECE calibration bins (default {_DEFAULT_ECE_NUM_BINS}).")
    mgrp.add_argument("--decision-threshold", type=float, default=_DEFAULT_DECISION_THRESHOLD, help="Decision threshold on calibrated P(feasible) (default 0.5).")
    mgrp.add_argument("--high-risk-tilt-deg", type=float, default=_DEFAULT_HIGH_RISK_TILT_DEG, help="High-risk tilt cutoff [deg] for FPR gate (default 20.0).")
    mgrp.add_argument("--gate-auroc-min", type=float, default=_DEFAULT_GATE_AUROC_MIN, help="Exit gate minimum AUROC (default 0.88).")
    mgrp.add_argument("--gate-ece-max", type=float, default=_DEFAULT_GATE_ECE_MAX, help="Exit gate maximum ECE (default 0.05).")
    mgrp.add_argument("--gate-high-risk-fpr-max", type=float, default=_DEFAULT_GATE_HIGH_RISK_FPR_MAX, help="Exit gate maximum high-risk tilt/fall FPR (default 0.05).")
    mgrp.add_argument("--require-nonempty-sha", action="store_true", help="Reject buffers with empty policy_ckpt_sha.")
    mgrp.add_argument("--verbose", action="store_true", help="Print per-epoch training losses.")

    egrp = parser.add_argument_group("post-training exports")
    egrp.add_argument("--export-onnx", action=argparse.BooleanOptionalAction, default=True, help="Export landability.onnx (IR <= 9, default True).")
    egrp.add_argument("--export-numpy", action=argparse.BooleanOptionalAction, default=True, help="Export pure NumPy landability_np.npz (default True).")
    egrp.add_argument("--export-heatmap", action="store_true", help="Dump 25x25 query_grid heatmap_25x25.npz from a representative val sample.")
    egrp.add_argument("--save-heatmap-png", action="store_true", help="Also render heatmap_25x25.png if matplotlib is installed (implies --export-heatmap).")
    egrp.add_argument("--heatmap-grid-size", type=int, default=_DEFAULT_GRID_SIZE, help="Heatmap grid resolution N for N x N (default 25).")
    egrp.add_argument("--heatmap-dpsi", type=float, default=0.0, help="Heatmap query dpsi [rad] (default 0.0).")
    egrp.add_argument("--heatmap-step-duration", type=float, default=_DEFAULT_STEP_DURATION, help="Heatmap query T_1 [s] (default 0.42).")
    egrp.add_argument("--heatmap-swing-foot", choices=("auto", "left", "right"), default="auto", help="Swing foot filter for heatmap sample (default auto).")
    egrp.add_argument("--onnx-opset", type=int, default=_DEFAULT_ONNX_OPSET, help=f"ONNX opset version (default {_DEFAULT_ONNX_OPSET}).")
    egrp.add_argument("--max-ir-version", type=int, default=_DEFAULT_MAX_IR_VERSION, help=f"Maximum ONNX IR version (default {_DEFAULT_MAX_IR_VERSION}).")
    egrp.add_argument("--onnx-atol", type=float, default=_DEFAULT_ATOL, help=f"Export verification max_abs_diff tolerance (default {_DEFAULT_ATOL}).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_landability.py",
        description="Milestone M1 (Gen 0b) LandabilityHead pure real-sim collect / train / eval / export CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # collect
    p_col = sub.add_parser("collect", help="Collect pure real_sim StepOutcomeBuffer (.pt) in MuJoCo Warp.")
    _add_collect_args(p_col, include_out=True, include_common=True)
    _add_threshold_args(p_col)
    p_col.set_defaults(func=run_collect)

    # train
    p_tr = sub.add_parser("train", help="Train & calibrate LandabilityHead on real_sim .pt buffer(s).")
    _add_train_args(p_tr, include_data=True, include_common=True)
    _add_threshold_args(p_tr)
    p_tr.set_defaults(func=run_train)

    # eval
    p_ev = sub.add_parser("eval", help="Evaluate LandabilityHead checkpoint on real_sim .pt buffer(s).")
    p_ev.add_argument("--ckpt", required=True, help="Path to landability_ckpt.pt.")
    p_ev.add_argument("--data", nargs="+", required=True, help="One or more .pt StepOutcomeBuffer files.")
    p_ev.add_argument("--no-mid-swing", action="store_true", help="Exclude mid-swing snapshots during evaluation.")
    p_ev.add_argument("--exclude-pushed", action="store_true", help="Exclude pushed_in_step rows during evaluation.")
    p_ev.add_argument(
        "--calib-buckets",
        type=str,
        default=_DEFAULT_CALIB_BUCKETS,
        help=(
            "Comma-separated env buckets used for primary E1 gate on unpushed rows "
            f"(default {_DEFAULT_CALIB_BUCKETS!r})."
        ),
    )
    p_ev.add_argument("--ece-num-bins", type=int, default=_DEFAULT_ECE_NUM_BINS, help=f"ECE bin count (default {_DEFAULT_ECE_NUM_BINS}).")
    p_ev.add_argument("--decision-threshold", type=float, default=_DEFAULT_DECISION_THRESHOLD, help="Decision threshold on calibrated P(feasible) (default 0.5).")
    p_ev.add_argument("--high-risk-tilt-deg", type=float, default=_DEFAULT_HIGH_RISK_TILT_DEG, help="High-risk tilt cutoff [deg] (default 20.0).")
    p_ev.add_argument("--batch-size", type=int, default=2048, help="Evaluation batch size (default 2048).")
    p_ev.add_argument("--gate-auroc-min", type=float, default=_DEFAULT_GATE_AUROC_MIN, help="Exit gate minimum AUROC (default 0.88).")
    p_ev.add_argument("--gate-ece-max", type=float, default=_DEFAULT_GATE_ECE_MAX, help="Exit gate maximum ECE (default 0.05).")
    p_ev.add_argument("--gate-high-risk-fpr-max", type=float, default=_DEFAULT_GATE_HIGH_RISK_FPR_MAX, help="Exit gate maximum high-risk FPR (default 0.05).")
    p_ev.add_argument("--device", type=str, default="auto", help="Torch device ('auto', 'cuda:0', 'cpu').")
    p_ev.add_argument(
        "--allow-cross-policy-eval",
        action="store_true",
        help="Explicitly allow evaluating a checkpoint on data with a different policy_ckpt_sha (diagnostics only).",
    )
    p_ev.add_argument("--out-json", type=str, default=None, help="Optional JSON output path for evaluation report.")
    _add_threshold_args(p_ev)
    p_ev.set_defaults(func=run_eval)

    # export
    p_ex = sub.add_parser("export", help="Export LandabilityHead to ONNX (IR <= 9), NumPy .npz, and/or heatmap.")
    p_ex.add_argument("--ckpt", required=True, help="Path to landability_ckpt.pt.")
    p_ex.add_argument("--onnx-out", type=str, default=None, help="Output path for ONNX model (IR <= 9).")
    p_ex.add_argument("--numpy-out", type=str, default=None, help="Output path for pure NumPy .npz weights.")
    p_ex.add_argument("--heatmap-out", type=str, default=None, help="Output path for N x N query_grid heatmap .npz.")
    p_ex.add_argument("--heatmap-png", type=str, default=None, help="Optional output path for rendered heatmap .png (requires matplotlib).")
    p_ex.add_argument("--data", nargs="*", default=None, help="Optional .pt StepOutcomeBuffer file(s) for selecting a real heatmap base_state.")
    p_ex.add_argument("--sample-index", type=int, default=0, help="Candidate row index when selecting base_state from --data (default 0).")
    p_ex.add_argument("--allow-cross-policy-eval", action="store_true", help="Allow heatmap --data with mismatched policy_ckpt_sha.")
    p_ex.add_argument("--grid-size", type=int, default=_DEFAULT_GRID_SIZE, help=f"Grid resolution N for N x N heatmap (default {_DEFAULT_GRID_SIZE}).")
    p_ex.add_argument("--dx-range", type=str, default=None, help="Optional 'lo,hi' override for dx_grid [m] (default '-0.22,0.38').")
    p_ex.add_argument("--dy-range", type=str, default=None, help="Optional 'lo,hi' override for dy_grid [m] (auto-signed around [0.10, 0.38]).")
    p_ex.add_argument("--dpsi", type=float, default=0.0, help="Query yaw delta dpsi [rad] (default 0.0).")
    p_ex.add_argument("--step-duration", type=float, default=_DEFAULT_STEP_DURATION, help=f"Query step duration T_1 [s] (default {_DEFAULT_STEP_DURATION}).")
    p_ex.add_argument("--stop-1", type=float, default=0.0, help="Query stop_1 flag (default 0.0).")
    p_ex.add_argument("--swing-foot", choices=("left", "right"), default="left", help="Swing foot for heatmap query (default left).")
    p_ex.add_argument("--no-kinematic-mask", action="store_true", help="Disable bidirectional anti-crossover + ellipsoid valid_mask on heatmap.")
    p_ex.add_argument("--opset", type=int, default=_DEFAULT_ONNX_OPSET, help=f"ONNX opset version (default {_DEFAULT_ONNX_OPSET}).")
    p_ex.add_argument("--max-ir-version", type=int, default=_DEFAULT_MAX_IR_VERSION, help=f"Maximum ONNX IR version (default {_DEFAULT_MAX_IR_VERSION}).")
    p_ex.add_argument("--atol", type=float, default=_DEFAULT_ATOL, help=f"Verification max_abs_diff tolerance (default {_DEFAULT_ATOL}).")
    p_ex.add_argument("--benchmark-iters", type=int, default=0, help="If > 0, print warmed-up CPU latency (ms) over this many iterations.")
    p_ex.set_defaults(func=run_export)

    # pipeline (chains collect -> train + exports)
    p_pipe = sub.add_parser(
        "pipeline",
        aliases=("collect-and-train", "run"),
        help="Chain collect -> train (including ONNX, NumPy, and optional heatmap export).",
    )
    p_pipe.add_argument(
        "--dataset-out",
        type=str,
        default=None,
        help="Optional .pt path for collected StepOutcomeBuffer (default: <out-dir>/step_outcomes.pt).",
    )
    _add_collect_args(p_pipe, include_out=False, include_common=True)
    _add_train_args(p_pipe, include_data=False, include_common=False)
    _add_threshold_args(p_pipe)
    p_pipe.set_defaults(func=run_pipeline)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
