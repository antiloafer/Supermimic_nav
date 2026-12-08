#!/usr/bin/env python3
"""Offline CPU multiprocessing pseudo-label generator for Stage 1 Footstep Sampler BC (M2).

Strictly pure NumPy / SciPy / Python standard library (ZERO ``torch``, ``mjlab``, or
``mujoco`` imports). Generates locked schema v1 ``.npz`` datasets containing ``K = 4``-step
multimodal (up to ``R_max = 3``) chained relative footstep trajectories planned with
``SpatiotemporalFootstepAStar`` + backward-normalized ``DCMFootstepQP``.

Example:
    python scripts/data/gen_footstep_path_labels.py \\
        --out data/footstep_sampler/labels_v1.npz \\
        --num-samples 4096 --workers 8 --seed 42
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Prevent BLAS thread oversubscription inside CPU multiprocessing workers before NumPy spawns pools
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import numpy as np

# Allow direct script invocation from repository root without editable install
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from supermimic.planner.dcm_dcbf_qp import DCMFootstepQP
from supermimic.planner.path_label_adapter import (
    DEFAULT_PATH_FAMILY_WEIGHTS,
    DEFAULT_PHASE_BUCKET_WEIGHTS,
    HOMOTOPY_INVALID,
    HOMOTOPY_LEFT,
    HOMOTOPY_NOMINAL,
    HOMOTOPY_RIGHT,
    HOMOTOPY_STOP,
    NUM_PATH_FAMILIES,
    PATH_FAMILY_NAMES,
    PHASE_BUCKET_NAMES,
    SAMPLER_CONTACT_XI_DIM,
    SAMPLER_HORIZON_STEPS,
    SAMPLER_LABEL_SCHEMA_VERSION,
    SAMPLER_MAX_REFS,
    SAMPLER_OBS_STATE_DIM,
    get_planner_bounds_dict,
    plan_multimodal_path_references_np,
    sample_offline_scenario_np,
)
from supermimic.planner.path_utils import (
    DEFAULT_OBS_NUM_SLOTS,
    DEFAULT_PATH_LOOKAHEAD_M,
    DEFAULT_PATH_NUM_WAYPOINTS,
    OBS_TUBE_SLOT_DIM,
    PATH_WAYPOINT_DIM,
)
from supermimic.planner.spatiotemporal_astar import SpatiotemporalFootstepAStar


def _worker_init() -> None:
    """Keep per-worker BLAS threading single-threaded for deterministic throughput."""
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"


def _build_stratified_assignments(
    num_samples: int,
    weights: Sequence[float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Build shuffled class IDs matching ``weights`` with low variance.

    When ``num_samples`` is at least the number of positive-weight classes, guarantees every
    positive-weight class receives at least one slot while preserving expected proportions.
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0 or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError(f"Expected positive-sum non-negative 1-D weights, got {weights!r}.")
    probs = w / float(np.sum(w))
    n_classes = int(probs.size)
    pos_mask = probs > 0.0
    n_pos = int(np.sum(pos_mask))

    if num_samples < n_pos:
        return rng.choice(n_classes, size=num_samples, replace=True, p=probs).astype(np.int32)

    expected = probs * float(num_samples)
    counts = np.floor(expected).astype(np.int64)
    # Ensure every positive-weight bucket gets >= 1 sample when feasible
    zeros_pos = pos_mask & (counts == 0)
    if np.any(zeros_pos):
        counts[zeros_pos] = 1
        excess = int(np.sum(counts)) - num_samples
        while excess > 0:
            # Decrement the class with the largest excess over its floor expectation (keeping >= 1)
            reducible = np.flatnonzero(counts > 1)
            pick = reducible[int(np.argmax(counts[reducible] - expected[reducible]))]
            counts[pick] -= 1
            excess -= 1

    rem = num_samples - int(np.sum(counts))
    if rem > 0:
        frac = np.maximum(0.0, expected - counts)
        frac_sum = float(np.sum(frac))
        rem_probs = frac / frac_sum if frac_sum > 1e-12 else probs
        extra = rng.choice(n_classes, size=rem, replace=True, p=rem_probs)
        for idx in extra:
            counts[int(idx)] += 1

    assignments = np.repeat(np.arange(n_classes, dtype=np.int32), counts)
    rng.shuffle(assignments)
    return assignments


def _generate_chunk(task: dict[str, Any]) -> dict[str, Any]:
    """Generate one deterministic chunk of pseudo-labeled footstep trajectories."""
    chunk_seed = int(task["chunk_seed"])
    target_families = np.asarray(task["families"], dtype=np.int32)
    target_buckets = np.asarray(task["buckets"], dtype=np.int32)
    target_n = int(target_families.shape[0])
    num_waypoints = int(task["num_waypoints"])
    num_obs_slots = int(task["num_obs_slots"])
    lookahead_m = float(task["lookahead_m"])
    plan_lookahead_m = float(task["plan_lookahead_m"])
    astar_budget_ms = float(task["astar_budget_ms"])
    astar_max_expansions = int(task["astar_max_expansions"])
    obstacle_prob = float(task["obstacle_prob"])
    blocking_prob = float(task["blocking_prob"])
    dynamic_frac = float(task["dynamic_frac"])
    difficulty = float(task["difficulty"])
    max_attempts = int(task["max_attempts"])
    family_weights = tuple(float(x) for x in task["family_weights"])
    phase_bucket_weights = tuple(float(x) for x in task["phase_bucket_weights"])

    rng = np.random.default_rng(chunk_seed)
    astar = SpatiotemporalFootstepAStar(
        horizon_steps=max(SAMPLER_HORIZON_STEPS + 1, 5),
        min_expansions=4 if astar_budget_ms <= 1.5 else 16,
        max_expansions=astar_max_expansions,
        time_budget_ms=astar_budget_ms,
        heuristic_weight=1.30,
    )
    qp = DCMFootstepQP(n_steps=SAMPLER_HORIZON_STEPS)

    obs_state = np.empty((target_n, SAMPLER_OBS_STATE_DIM), dtype=np.float32)
    xi_contact = np.empty((target_n, SAMPLER_CONTACT_XI_DIM), dtype=np.float32)
    path_waypoints = np.empty((target_n, num_waypoints, PATH_WAYPOINT_DIM), dtype=np.float32)
    obs_tubes = np.empty((target_n, num_obs_slots, OBS_TUBE_SLOT_DIM), dtype=np.float32)
    mode = np.empty((target_n,), dtype=np.int32)
    phi = np.empty((target_n,), dtype=np.float32)
    active_t1 = np.empty((target_n,), dtype=np.float32)
    active_stop1 = np.empty((target_n,), dtype=np.float32)
    first_swing_is_left = np.empty((target_n,), dtype=np.float32)
    ref_steps = np.empty((target_n, SAMPLER_MAX_REFS, SAMPLER_HORIZON_STEPS, 4), dtype=np.float32)
    ref_stop = np.empty((target_n, SAMPLER_MAX_REFS, SAMPLER_HORIZON_STEPS), dtype=np.float32)
    ref_valid = np.empty((target_n, SAMPLER_MAX_REFS), dtype=np.uint8)
    ref_homotopy = np.empty((target_n, SAMPLER_MAX_REFS), dtype=np.int8)
    ref_weights = np.empty((target_n, SAMPLER_MAX_REFS), dtype=np.float32)
    path_family = np.empty((target_n,), dtype=np.int32)
    is_blocking_obstacle = np.empty((target_n,), dtype=np.uint8)
    is_bilateral = np.empty((target_n,), dtype=np.uint8)
    phase_bucket_idx = np.empty((target_n,), dtype=np.int32)

    attempted = 0
    succeeded = 0
    astar_ok = 0
    qp_ok = 0
    astar_qp_ok = 0
    obs_scenarios = 0
    blocking_scenarios = 0
    bilateral_scenarios = 0

    while succeeded < target_n and attempted < max_attempts:
        attempted += 1
        fam_i = int(target_families[succeeded])
        bkt_i = int(target_buckets[succeeded])
        bkt_name = PHASE_BUCKET_NAMES[bkt_i]

        scen = sample_offline_scenario_np(
            rng,
            family=fam_i,
            phase_bucket=bkt_name,
            family_weights=family_weights,
            phase_bucket_weights=phase_bucket_weights,
            num_waypoints=num_waypoints,
            num_obs_slots=num_obs_slots,
            lookahead_m=lookahead_m,
            obstacle_prob=obstacle_prob,
            blocking_obstacle_prob=blocking_prob,
            dynamic_frac=dynamic_frac,
            difficulty=difficulty,
        )
        plan = plan_multimodal_path_references_np(
            mode=scen.mode,
            phi=scen.phi,
            p_swing_local=scen.p_swing_local,
            psi_swing_local=scen.psi_swing_local,
            xi_dcm_local=scen.xi_dcm_local,
            path_waypoints=scen.path_waypoints,
            obs_tubes=scen.obstacles,
            active_u1_local=scen.active_u1_local,
            active_u1_yaw=scen.active_u1_yaw,
            active_t1=scen.active_t1,
            active_stop1=scen.active_stop1,
            first_swing_is_left=scen.first_swing_is_left,
            p_swing_start_local=scen.p_swing_start_local,
            lookahead_dist_m=plan_lookahead_m,
            astar_time_budget_ms=astar_budget_ms,
            astar_max_expansions=astar_max_expansions,
            max_refs=SAMPLER_MAX_REFS,
            horizon_steps=SAMPLER_HORIZON_STEPS,
            astar=astar,
            qp=qp,
            rng=rng,
        )
        if int(np.sum(plan.ref_valid)) <= 0:
            continue

        row = succeeded
        obs_state[row] = scen.obs_state
        xi_contact[row] = scen.xi_contact
        path_waypoints[row] = scen.path_waypoints
        obs_tubes[row] = scen.obs_tubes
        mode[row] = np.int32(scen.mode)
        phi[row] = np.float32(scen.phi)
        active_t1[row] = np.float32(scen.active_t1)
        active_stop1[row] = np.float32(scen.active_stop1)
        first_swing_is_left[row] = np.float32(plan.first_swing_is_left)
        ref_steps[row] = plan.ref_steps
        ref_stop[row] = plan.ref_stop
        ref_valid[row] = plan.ref_valid
        ref_homotopy[row] = plan.ref_homotopy
        ref_weights[row] = plan.ref_weights
        path_family[row] = np.int32(scen.path_family)
        is_blocking_obstacle[row] = np.uint8(1 if plan.is_blocking_obstacle else 0)
        is_bilateral[row] = np.uint8(1 if plan.is_bilateral else 0)
        phase_bucket_idx[row] = np.int32(bkt_i)

        succeeded += 1
        if plan.used_astar:
            astar_ok += 1
        if plan.used_qp:
            qp_ok += 1
        if plan.used_astar and plan.used_qp:
            astar_qp_ok += 1
        if scen.has_obstacles:
            obs_scenarios += 1
        if plan.is_blocking_obstacle:
            blocking_scenarios += 1
        if plan.is_bilateral:
            bilateral_scenarios += 1

    sl = slice(0, succeeded)
    return {
        "chunk_id": int(task["chunk_id"]),
        "obs_state": obs_state[sl],
        "xi_contact": xi_contact[sl],
        "path_waypoints": path_waypoints[sl],
        "obs_tubes": obs_tubes[sl],
        "mode": mode[sl],
        "phi": phi[sl],
        "active_t1": active_t1[sl],
        "active_stop1": active_stop1[sl],
        "first_swing_is_left": first_swing_is_left[sl],
        "ref_steps": ref_steps[sl],
        "ref_stop": ref_stop[sl],
        "ref_valid": ref_valid[sl],
        "ref_homotopy": ref_homotopy[sl],
        "ref_weights": ref_weights[sl],
        "path_family": path_family[sl],
        "is_blocking_obstacle": is_blocking_obstacle[sl],
        "is_bilateral": is_bilateral[sl],
        "phase_bucket_idx": phase_bucket_idx[sl],
        "attempted": attempted,
        "succeeded": succeeded,
        "astar_ok": astar_ok,
        "qp_ok": qp_ok,
        "astar_qp_ok": astar_qp_ok,
        "obs_scenarios": obs_scenarios,
        "blocking_scenarios": blocking_scenarios,
        "bilateral_scenarios": bilateral_scenarios,
    }


def generate_dataset(
    *,
    num_samples: int,
    out: str | Path | None = None,
    workers: int = 1,
    seed: int = 0,
    astar_budget_ms: float = 8.0,
    astar_max_expansions: int = 450,
    obstacle_prob: float = 0.65,
    blocking_prob: float = 0.55,
    dynamic_frac: float = 0.40,
    difficulty: float = 1.0,
    num_waypoints: int = DEFAULT_PATH_NUM_WAYPOINTS,
    num_obs_slots: int = DEFAULT_OBS_NUM_SLOTS,
    lookahead_m: float = DEFAULT_PATH_LOOKAHEAD_M,
    plan_lookahead_m: float = 1.10,
    max_attempts_factor: float = 3.0,
    chunk_size: int = 64,
    compress: bool = True,
    family_weights: Sequence[float] = DEFAULT_PATH_FAMILY_WEIGHTS,
    phase_bucket_weights: Sequence[float] = DEFAULT_PHASE_BUCKET_WEIGHTS,
    quiet: bool = False,
) -> dict[str, Any]:
    """Generate an offline multimodal footstep path pseudo-label dataset (schema v1).

    When ``out`` is provided, writes the locked ``.npz`` archive to ``out`` atomically
    (creating parent directories as needed). Returns the dictionary containing all
    dataset arrays plus parsed ``"metadata"`` and ``"out_path"`` / ``"file_size_bytes"``.
    """
    n_target = int(num_samples)
    if n_target <= 0:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    n_workers = int(max(1, workers))
    n_wp = int(num_waypoints)
    if n_wp <= 0:
        raise ValueError(f"num_waypoints must be >= 1, got {num_waypoints}.")
    n_obs = int(num_obs_slots)
    if n_obs < 0:
        raise ValueError(f"num_obs_slots must be >= 0, got {num_obs_slots}.")
    lh_m = float(lookahead_m)
    if lh_m <= 0.0:
        raise ValueError(f"lookahead_m must be > 0, got {lookahead_m}.")
    att_factor = float(max(1.0, max_attempts_factor))
    c_size = int(max(1, chunk_size))

    t0 = time.perf_counter()
    master_ss = np.random.SeedSequence(int(seed))
    assign_ss, chunks_root_ss = master_ss.spawn(2)
    assign_rng = np.random.default_rng(assign_ss)

    families_all = _build_stratified_assignments(n_target, family_weights, assign_rng)
    buckets_all = _build_stratified_assignments(n_target, phase_bucket_weights, assign_rng)

    n_chunks = math.ceil(n_target / float(c_size))
    if n_workers > 1 and n_chunks < n_workers and n_target >= n_workers:
        c_size = max(1, math.ceil(n_target / float(n_workers)))
        n_chunks = math.ceil(n_target / float(c_size))

    chunk_seeds = [int(s.generate_state(1, dtype=np.uint64)[0]) for s in chunks_root_ss.spawn(n_chunks)]
    tasks: list[dict[str, Any]] = []
    for cid in range(n_chunks):
        start = cid * c_size
        end = min(n_target, start + c_size)
        sub_n = end - start
        tasks.append(
            {
                "chunk_id": cid,
                "chunk_seed": chunk_seeds[cid],
                "families": families_all[start:end],
                "buckets": buckets_all[start:end],
                "num_waypoints": n_wp,
                "num_obs_slots": n_obs,
                "lookahead_m": lh_m,
                "plan_lookahead_m": float(plan_lookahead_m),
                "astar_budget_ms": float(astar_budget_ms),
                "astar_max_expansions": int(astar_max_expansions),
                "obstacle_prob": float(obstacle_prob),
                "blocking_prob": float(blocking_prob),
                "dynamic_frac": float(dynamic_frac),
                "difficulty": float(difficulty),
                "max_attempts": max(sub_n, math.ceil(sub_n * att_factor)),
                "family_weights": tuple(float(x) for x in family_weights),
                "phase_bucket_weights": tuple(float(x) for x in phase_bucket_weights),
            }
        )

    if n_workers == 1 or len(tasks) == 1:
        chunk_results = [_generate_chunk(t) for t in tasks]
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(n_workers, len(tasks)),
            mp_context=mp_ctx,
            initializer=_worker_init,
        ) as ex:
            chunk_results = list(ex.map(_generate_chunk, tasks))
    chunk_results.sort(key=lambda r: r["chunk_id"])

    array_keys = (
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
    )

    merged: dict[str, np.ndarray] = {
        k: np.concatenate([cr[k] for cr in chunk_results], axis=0) for k in array_keys
    }
    bucket_idx_all = np.concatenate([cr["phase_bucket_idx"] for cr in chunk_results], axis=0)

    attempted = int(sum(cr["attempted"] for cr in chunk_results))
    succeeded = int(sum(cr["succeeded"] for cr in chunk_results))
    astar_ok = int(sum(cr["astar_ok"] for cr in chunk_results))
    qp_ok = int(sum(cr["qp_ok"] for cr in chunk_results))
    astar_qp_ok = int(sum(cr["astar_qp_ok"] for cr in chunk_results))
    obs_scenarios = int(sum(cr["obs_scenarios"] for cr in chunk_results))
    blocking_scenarios = int(sum(cr["blocking_scenarios"] for cr in chunk_results))
    bilateral_scenarios = int(sum(cr["bilateral_scenarios"] for cr in chunk_results))

    # Top-up deterministically in-process if any chunk hit max_attempts before reaching n_target
    global_max_attempts = max(n_target, math.ceil(n_target * att_factor))
    if succeeded < n_target and attempted < global_max_attempts:
        deficit = n_target - succeeded
        topup_ss = np.random.SeedSequence([int(seed), 999_983])
        topup_seed = int(topup_ss.generate_state(1, dtype=np.uint64)[0])
        topup_rng = np.random.default_rng(topup_seed)
        topup_task = dict(tasks[0])
        topup_task.update(
            {
                "chunk_id": len(tasks),
                "chunk_seed": topup_seed,
                "families": _build_stratified_assignments(deficit, family_weights, topup_rng),
                "buckets": _build_stratified_assignments(deficit, phase_bucket_weights, topup_rng),
                "max_attempts": global_max_attempts - attempted,
            }
        )
        tr = _generate_chunk(topup_task)
        if tr["succeeded"] > 0:
            for k in array_keys:
                merged[k] = np.concatenate([merged[k], tr[k]], axis=0)
            bucket_idx_all = np.concatenate([bucket_idx_all, tr["phase_bucket_idx"]], axis=0)
        attempted += int(tr["attempted"])
        succeeded += int(tr["succeeded"])
        astar_ok += int(tr["astar_ok"])
        qp_ok += int(tr["qp_ok"])
        astar_qp_ok += int(tr["astar_qp_ok"])
        obs_scenarios += int(tr["obs_scenarios"])
        blocking_scenarios += int(tr["blocking_scenarios"])
        bilateral_scenarios += int(tr["bilateral_scenarios"])

    elapsed_s = float(time.perf_counter() - t0)
    if succeeded == 0:
        raise RuntimeError(
            f"Failed to generate any valid samples after {attempted} attempts "
            f"(astar_budget_ms={astar_budget_ms}, obstacle_prob={obstacle_prob}, blocking_prob={blocking_prob})."
        )

    fam_counts = {
        PATH_FAMILY_NAMES[i]: int(np.sum(merged["path_family"] == i))
        for i in range(NUM_PATH_FAMILIES)
    }
    phase_bucket_counts = {
        PHASE_BUCKET_NAMES[i]: int(np.sum(bucket_idx_all == i))
        for i in range(len(PHASE_BUCKET_NAMES))
    }

    stats: dict[str, Any] = {
        "attempted": attempted,
        "succeeded": succeeded,
        "success_rate": float(succeeded / max(attempted, 1)),
        "astar_success_rate": float(astar_ok / max(succeeded, 1)),
        "qp_success_rate": float(qp_ok / max(succeeded, 1)),
        "astar_qp_success_rate": float(astar_qp_ok / max(succeeded, 1)),
        "obstacle_scenarios": obs_scenarios,
        "blocking_obstacle_scenarios": blocking_scenarios,
        "bilateral_scenarios": bilateral_scenarios,
        "bilateral_coverage_rate": (
            float(bilateral_scenarios / blocking_scenarios) if blocking_scenarios > 0 else 0.0
        ),
        "elapsed_s": elapsed_s,
    }

    metadata: dict[str, Any] = {
        "schema_version": SAMPLER_LABEL_SCHEMA_VERSION,
        "bounds": get_planner_bounds_dict(),
        "num_samples": succeeded,
        "num_waypoints": n_wp,
        "num_obs_slots": n_obs,
        "horizon_steps": SAMPLER_HORIZON_STEPS,
        "max_refs": SAMPLER_MAX_REFS,
        "obs_state_dim": SAMPLER_OBS_STATE_DIM,
        "xi_contact_dim": SAMPLER_CONTACT_XI_DIM,
        "seed": int(seed),
        "lookahead_m": lh_m,
        "plan_lookahead_m": float(plan_lookahead_m),
        "astar_budget_ms": float(astar_budget_ms),
        "obstacle_prob": float(obstacle_prob),
        "blocking_prob": float(blocking_prob),
        "dynamic_frac": float(dynamic_frac),
        "difficulty": float(difficulty),
        "proj_grav_upright": [0.0, 0.0, -1.0],
        "homotopy_codes": {
            "invalid": HOMOTOPY_INVALID,
            "nominal": HOMOTOPY_NOMINAL,
            "left": HOMOTOPY_LEFT,
            "right": HOMOTOPY_RIGHT,
            "stop": HOMOTOPY_STOP,
        },
        "family_names": list(PATH_FAMILY_NAMES),
        "family_counts": fam_counts,
        "phase_bucket_counts": phase_bucket_counts,
        "stats": stats,
    }

    payload: dict[str, np.ndarray] = {
        "schema_version": np.asarray(SAMPLER_LABEL_SCHEMA_VERSION, dtype=np.int32),
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True), dtype=np.str_),
        **merged,
    }

    out_path_obj: Path | None = None
    file_size = 0
    if out is not None:
        out_path_obj = Path(out)
        out_path_obj.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path_obj.with_name(f".{out_path_obj.name}.tmp.{os.getpid()}")
        try:
            with tmp_path.open("wb") as fh:
                if compress:
                    np.savez_compressed(fh, **payload)
                else:
                    np.savez(fh, **payload)
            os.replace(tmp_path, out_path_obj)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        file_size = int(out_path_obj.stat().st_size)

    if not quiet:
        fam_str = ", ".join(f"{k}={v}" for k, v in fam_counts.items())
        bkt_str = ", ".join(f"{k}={v}" for k, v in phase_bucket_counts.items())
        rate_sps = succeeded / max(elapsed_s, 1e-6)
        print(
            f"[gen_footstep_path_labels] schema=v{SAMPLER_LABEL_SCHEMA_VERSION} "
            f"samples={succeeded}/{attempted} (ok={stats['success_rate']:.1%}, {rate_sps:.1f} samp/s, "
            f"elapsed={elapsed_s:.2f}s, workers={n_workers})"
        )
        print(
            f"  planner: astar={stats['astar_success_rate']:.1%} "
            f"qp={stats['qp_success_rate']:.1%} "
            f"astar+qp={stats['astar_qp_success_rate']:.1%}"
        )
        print(
            f"  obstacles: total={obs_scenarios} blocking={blocking_scenarios} "
            f"bilateral={bilateral_scenarios} "
            f"(coverage={stats['bilateral_coverage_rate']:.1%})"
        )
        print(f"  families: {fam_str}")
        print(f"  phases:   {bkt_str}")
        if out_path_obj is not None:
            print(f"  output:   {out_path_obj} ({file_size / 1024.0:.1f} KiB)")

    return {
        **payload,
        "metadata": metadata,
        "out_path": str(out_path_obj) if out_path_obj is not None else None,
        "file_size_bytes": file_size,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    default_workers = min(8, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(
        description="Generate pure-NumPy/SciPy offline multimodal footstep path pseudo-labels (M2).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--out", type=Path, required=True, help="Output .npz file path.")
    parser.add_argument("--num-samples", type=int, default=4096, help="Number of valid samples to generate.")
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help="CPU worker processes (--workers 1 runs deterministically in-process).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Master random seed.")
    parser.add_argument(
        "--astar-budget-ms",
        type=float,
        default=8.0,
        help="Per-seed SpatiotemporalFootstepAStar wall-clock budget in ms.",
    )
    parser.add_argument(
        "--obstacle-prob",
        type=float,
        default=0.65,
        help="Probability that a sampled scenario contains >= 1 obstacle tube.",
    )
    parser.add_argument(
        "--blocking-prob",
        type=float,
        default=0.55,
        help="Conditional probability of placing a near-field blocking obstacle on moving paths.",
    )
    parser.add_argument(
        "--num-waypoints",
        type=int,
        default=DEFAULT_PATH_NUM_WAYPOINTS,
        help="Number of local equal-arc-length SE(2) path waypoints N.",
    )
    parser.add_argument(
        "--num-obs-slots",
        type=int,
        default=DEFAULT_OBS_NUM_SLOTS,
        help="Number of nearest dynamic obstacle tube slots M.",
    )
    parser.add_argument(
        "--lookahead-m",
        type=float,
        default=DEFAULT_PATH_LOOKAHEAD_M,
        help="Local path resampling lookahead distance in meters.",
    )
    parser.add_argument(
        "--max-attempts-factor",
        type=float,
        default=3.0,
        help="Maximum attempt multiplier relative to --num-samples.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="Samples per multiprocessing chunk.",
    )
    parser.add_argument(
        "--compress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use zlib compression (np.savez_compressed vs np.savez).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress summary stdout logging.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    generate_dataset(
        num_samples=args.num_samples,
        out=args.out,
        workers=args.workers,
        seed=args.seed,
        astar_budget_ms=args.astar_budget_ms,
        obstacle_prob=args.obstacle_prob,
        blocking_prob=args.blocking_prob,
        num_waypoints=args.num_waypoints,
        num_obs_slots=args.num_obs_slots,
        lookahead_m=args.lookahead_m,
        max_attempts_factor=args.max_attempts_factor,
        chunk_size=args.chunk_size,
        compress=args.compress,
        quiet=args.quiet,
    )
    return 0


__all__ = [
    "SAMPLER_LABEL_SCHEMA_VERSION",
    "build_arg_parser",
    "generate_dataset",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
