"""Full-GPU vectorized mjlab physical closed-loop rollout for the Phase 2 Ego Teacher.

Runs the entire closed-loop sensing -> BEV grid -> recurrent Teacher -> projection ->
low-level v3 footstep policy -> MuJoCo Warp physics -> reward/shaping pipeline on GPU
with zero CPU deployment stack dependencies and zero GPU->CPU synchronizations inside
the hot control-tick loop.
"""

from __future__ import annotations

import atexit
import math
import multiprocessing as mp
import os
import threading
import time
import weakref
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
import torch
from torch import nn

from supermimic.envs.ego_clutter_generator import (
    FIELD_MAX,
    FIELD_MIN,
    CylinderCollisionSlots,
    sample_unified_se2_scenario,
)
from supermimic.envs.ego_grid_torch import (
    project_se2_cursor_torch,
    rasterize_dynamic_vel_channels_torch,
    slice_ref_path_5d_torch,
)
from supermimic.envs.ego_training_sensors import BatchedGpuCylinderSensors
from supermimic.envs.footstep_sampler import (
    FootstepStepTargets,
    build_footstep_goal_tensor,
    build_sampler_obs_state_torch,
    fk_sole_centers_and_yaw,
    init_plan_state_from_robot_state,
    sole_center_and_heading_from_ankle,
)
from supermimic.envs.mdp.terminations import FOOTSTEP_UNDESIRABLE_CONTACT_BODIES
from supermimic.envs.sim_context import OMNI_XI_OFFSET, OMNI_XI_SCALE, SimContext
from supermimic.envs.state_io import StateIO
from supermimic.imagination.footstep_wm_backend import Plan4Step, RolloutStartBatch
from supermimic.kinematics.rotations import (
    quat_apply,
    quat_mul,
    quat_normalize,
    safe_atan2,
)
from supermimic.planner.ego_grid import EGO_GRID_CHANNELS, EGO_VEL_NORM_MPS
from supermimic.planner.ego_sampler_np import (
    EGO_HIDDEN_DIM,
    EGO_HORIZON,
    EGO_PATH_LOOKAHEAD_M,
    EGO_PATH_NUM_WAYPOINTS,
    EGO_PATH_WAYPOINT_DIM,
)
from supermimic.planner.footstep_sampler_np import (
    SAMPLER_CONT_HALF,
    SAMPLER_CONT_MID,
    SAMPLER_OBS_STATE_WITH_XI_DIM,
)
from supermimic.planner.types import (
    FOOT_LEFT,
    FOOT_RIGHT,
    G1_COM_HEIGHT,
    G1_DS_MAX_STAGGER_X,
    G1_FOOT_COLLISION_RADIUS,
    G1_LOW_OBS_HEIGHT_MAX,
    G1_NOMINAL_STANCE_WIDTH,
    G1_RETARGET_PERT_CAP,
    G1_RETARGET_PHI_MAX,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    G1_UPPER_BODY_RADIUS,
    G1_V_SWING_MAX,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    SOLE_CENTER_OFFSET,
)
from supermimic.policy.footstep_kinematics_torch import (
    compute_swing_sign_schedule_torch,
    extract_landability_obs_core_torch,
    project_steps_kinematics_torch,
    quantize_step_duration_torch,
)
from supermimic.training.ego_ppo import (
    EGO_PRIV_STATE_DIM,
    EGO_TRAIN_MAX_STEPS,
    EgoRolloutBatch,
    forward_ego_step_torch,
    sample_ego_action_torch,
)
from supermimic.world_model.landability import build_step_query, pack_base_state

_STOP_XY = 0.06
_STOP_YAW = math.radians(6.0)
_PLAN_MARGIN = 0.05
_PLAN_DS_S: float = 0.05  # Prediction interval in EgoPathPlannerCfg.ds_dwell_default_s.
_WARMUP_TICKS_DEFAULT: int = 5
_PLAN_HORIZON_WEIGHTS: tuple[float, ...] = (1.0, 0.85, 0.70, 0.55, 0.45, 0.35)
_PLAN_HORIZON_WEIGHTS_FRONT: tuple[float, ...] = (1.45, 1.05, 0.75, 0.50, 0.35, 0.25)

_LAYOUT_POOL: ProcessPoolExecutor | None = None
_LAYOUT_POOL_WORKERS: int = 0

DEFAULT_DENSITY_RANGE_START: tuple[float, float] = (0.08, 0.30)
DEFAULT_DENSITY_RANGE_END: tuple[float, float] = (0.15, 0.42)
_PrefetchKey = tuple[int, int, float, float, float, float, float, float]
_ScenarioBatch = dict[str, np.ndarray]
_ChunkOutput = tuple[np.ndarray, _ScenarioBatch]


# ---------------------------------------------------------------------------
# Process-pool & Async Prefetcher for fast B=128..512 clutter scenarios
# ---------------------------------------------------------------------------


def _init_layout_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _pack_scenario_batch(items: list[dict[str, Any]]) -> _ChunkOutput:
    paths = [item["intent_path"] for item in items]
    scenarios = {
        "path_xy": np.stack([p.xy for p in paths]).astype(np.float32),
        "path_psi": np.stack([p.psi for p in paths]).astype(np.float32),
        "path_s": np.stack([p.s for p in paths]).astype(np.float32),
        "path_len": np.array([len(p) for p in paths], dtype=np.int64),
        "is_terminal": np.array([item["is_terminal"] for item in items], dtype=bool),
    }
    for name in ("geo_dist_map", "geo_origin", "geo_res"):
        scenarios[name] = np.stack([item[name] for item in items]).astype(np.float32)
    return np.stack([item["columns"] for item in items]), scenarios


def _to_device(columns, scenarios, device):
    def upload(array):
        tensor = torch.from_numpy(array)
        if device.type == "cuda":
            tensor = tensor.pin_memory()
        return tensor.to(device, non_blocking=True)

    return upload(columns), {k: upload(v) for k, v in scenarios.items()}


def _merge_layout_chunks(chunks: list[_ChunkOutput]) -> _ChunkOutput:
    if len(chunks) == 1:
        return chunks[0]
    columns = np.concatenate([chunk[0] for chunk in chunks], axis=0)
    scenarios = {
        key: np.concatenate([chunk[1][key] for chunk in chunks], axis=0) for key in chunks[0][1]
    }
    return columns, scenarios


def _generate_layout_chunk(
    tasks: list[tuple[int, float]],
    *,
    low_frac: float = 0.30,
    dyn_frac: float = 0.16,
    corridor_dyn_prob: float = 0.35,
    path_low_pillar_prob: float = 0.0,
) -> _ChunkOutput:
    return _pack_scenario_batch(
        [
            sample_unified_se2_scenario(
                *t,
                low_frac=low_frac,
                dyn_frac=dyn_frac,
                corridor_dyn_prob=corridor_dyn_prob,
                path_low_pillar_prob=path_low_pillar_prob,
            )
            for t in tasks
        ]
    )


def _shutdown_layout_pool() -> None:
    global _LAYOUT_POOL, _LAYOUT_POOL_WORKERS
    pool = _LAYOUT_POOL
    _LAYOUT_POOL = None
    _LAYOUT_POOL_WORKERS = 0
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


atexit.register(_shutdown_layout_pool)


def _get_layout_pool(workers: int) -> ProcessPoolExecutor:
    global _LAYOUT_POOL, _LAYOUT_POOL_WORKERS
    if _LAYOUT_POOL is not None and _LAYOUT_POOL_WORKERS == workers:
        return _LAYOUT_POOL
    _shutdown_layout_pool()
    ctx = mp.get_context("spawn")
    _LAYOUT_POOL = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_layout_worker,
    )
    _LAYOUT_POOL_WORKERS = workers
    return _LAYOUT_POOL


def _generate_layouts_batch(
    scene_seeds: list[int],
    densities: list[float],
    *,
    layout_workers: int | None = None,
    low_frac: float = 0.30,
    dyn_frac: float = 0.16,
    corridor_dyn_prob: float = 0.35,
    path_low_pillar_prob: float = 0.0,
) -> _ChunkOutput:
    batch = len(scene_seeds)
    tasks = list(zip(scene_seeds, densities, strict=True))
    kw = {
        "low_frac": float(low_frac),
        "dyn_frac": float(dyn_frac),
        "corridor_dyn_prob": float(corridor_dyn_prob),
        "path_low_pillar_prob": float(path_low_pillar_prob),
    }
    if layout_workers is None:
        workers = 1 if batch < 32 else min(8, os.cpu_count() or 1, batch)
    else:
        workers = max(1, min(int(layout_workers), batch))
    if workers <= 1:
        return _generate_layout_chunk(tasks, **kw)
    pool = _get_layout_pool(workers)
    num_chunks = min(batch, max(workers, workers * 2))
    chunk_size = (batch + num_chunks - 1) // num_chunks
    futures = [
        pool.submit(_generate_layout_chunk, tasks[start : start + chunk_size], **kw)
        for start in range(0, batch, chunk_size)
    ]
    return _merge_layout_chunks([f.result() for f in futures])


def interpolate_curriculum_ranges(
    curriculum_progress: float = 0.0,
    *,
    density_range_start: tuple[float, float] = DEFAULT_DENSITY_RANGE_START,
    density_range_end: tuple[float, float] = DEFAULT_DENSITY_RANGE_END,
) -> tuple[float, tuple[float, float]]:
    """Clamp ``curriculum_progress`` to ``[0, 1]`` and interpolate obstacle density range."""
    raw_p = float(curriculum_progress)
    if not math.isfinite(raw_p):
        raise ValueError(f"curriculum_progress must be finite, got {curriculum_progress!r}.")
    p = min(1.0, max(0.0, raw_p))
    d0_lo, d0_hi = float(density_range_start[0]), float(density_range_start[1])
    d1_lo, d1_hi = float(density_range_end[0]), float(density_range_end[1])
    for val in (d0_lo, d0_hi, d1_lo, d1_hi):
        if not math.isfinite(val):
            raise ValueError(f"Curriculum range bounds must be finite, got {val!r}.")
    d_lo = (1.0 - p) * d0_lo + p * d1_lo
    d_hi = (1.0 - p) * d0_hi + p * d1_hi
    if d_hi < d_lo:
        d_lo, d_hi = d_hi, d_lo
    return p, (d_lo, d_hi)


def _sample_layout_spec(seed, batch, density_range):
    d_lo, d_hi = sorted(density_range)
    scene_seeds = [int(seed) * 1000 + i for i in range(int(batch))]
    s_int = int(seed)
    layout_rng = np.random.default_rng([abs(s_int), 1 if s_int >= 0 else 0, 1_000_003])
    densities = [float(x) for x in layout_rng.uniform(d_lo, d_hi, int(batch))]
    return scene_seeds, densities


def _close_prefetcher_ref(ref: weakref.ReferenceType[LayoutPrefetcher]) -> None:
    obj = ref()
    if obj is not None:
        obj.close()


class LayoutPrefetcher:
    """Thread-safe async layout generator overlapping CPU clutter generation with GPU rollout/PPO.

    Pending jobs are keyed by ``(seed, batch, density_range)`` so calling
    ``submit(seed_{u+1}, ...)`` right before ``collect_physics_gpu(..., seed=seed_u)`` never
    clobbers an already-queued batch for update ``u``.
    """

    def __init__(self, layout_workers: int | None = None) -> None:
        self.layout_workers: int | None = (
            None if layout_workers is None else max(1, int(layout_workers))
        )
        self._lock = threading.Lock()
        self._closed = False
        self._proc_pool: ProcessPoolExecutor | None = None
        self._proc_pool_workers: int = 0
        self._thread_pool: ThreadPoolExecutor | None = None
        self._pending: dict[
            _PrefetchKey,
            list[Future[_ChunkOutput]],
        ] = {}
        self.hits: int = 0
        self.misses: int = 0
        atexit.register(_close_prefetcher_ref, weakref.ref(self))

    def _resolve_workers(self, batch: int) -> int:
        if self.layout_workers is None:
            return 1 if batch < 32 else min(8, os.cpu_count() or 1, batch)
        return max(1, min(self.layout_workers, batch))

    def _dispatch_locked(
        self,
        tasks: list[tuple[int, float]],
        *,
        low_frac: float = 0.30,
        dyn_frac: float = 0.16,
        corridor_dyn_prob: float = 0.35,
        path_low_pillar_prob: float = 0.0,
    ) -> list[Future[_ChunkOutput]]:
        batch = len(tasks)
        workers = self._resolve_workers(batch)
        kw = {
            "low_frac": float(low_frac),
            "dyn_frac": float(dyn_frac),
            "corridor_dyn_prob": float(corridor_dyn_prob),
            "path_low_pillar_prob": float(path_low_pillar_prob),
        }
        if workers <= 1:
            if self._thread_pool is None:
                self._thread_pool = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="ego_layout_prefetch"
                )
            return [self._thread_pool.submit(_generate_layout_chunk, tasks, **kw)]
        if self._proc_pool is None or self._proc_pool_workers != workers:
            old_pool = self._proc_pool
            self._proc_pool = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_layout_worker,
            )
            self._proc_pool_workers = workers
            if old_pool is not None:
                old_pool.shutdown(wait=False, cancel_futures=False)
        num_chunks = min(batch, max(workers, workers * 2))
        chunk_size = (batch + num_chunks - 1) // num_chunks
        return [
            self._proc_pool.submit(_generate_layout_chunk, tasks[start : start + chunk_size], **kw)
            for start in range(0, batch, chunk_size)
        ]

    def submit(
        self,
        seed: int,
        batch: int,
        *,
        density_range=DEFAULT_DENSITY_RANGE_START,
        low_frac: float = 0.30,
        dyn_frac: float = 0.16,
        corridor_dyn_prob: float = 0.35,
        path_low_pillar_prob: float = 0.0,
    ):
        key = (
            seed,
            batch,
            *sorted(density_range),
            float(low_frac),
            float(dyn_frac),
            float(corridor_dyn_prob),
            float(path_low_pillar_prob),
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot submit to a closed LayoutPrefetcher.")
            if key not in self._pending:
                tasks = list(zip(*_sample_layout_spec(seed, batch, density_range), strict=True))
                self._pending[key] = self._dispatch_locked(
                    tasks,
                    low_frac=low_frac,
                    dyn_frac=dyn_frac,
                    corridor_dyn_prob=corridor_dyn_prob,
                    path_low_pillar_prob=path_low_pillar_prob,
                )

    def get(
        self,
        seed: int,
        batch: int,
        *,
        density_range=DEFAULT_DENSITY_RANGE_START,
        device=None,
        low_frac: float = 0.30,
        dyn_frac: float = 0.16,
        corridor_dyn_prob: float = 0.35,
        path_low_pillar_prob: float = 0.0,
    ):
        key = (
            seed,
            batch,
            *sorted(density_range),
            float(low_frac),
            float(dyn_frac),
            float(corridor_dyn_prob),
            float(path_low_pillar_prob),
        )
        with self._lock:
            futures = self._pending.pop(key, None)
            if futures is None:
                self.misses += 1
                if self._closed:
                    raise RuntimeError("Cannot get from a closed LayoutPrefetcher.")
                tasks = list(zip(*_sample_layout_spec(seed, batch, density_range), strict=True))
                futures = self._dispatch_locked(
                    tasks,
                    low_frac=low_frac,
                    dyn_frac=dyn_frac,
                    corridor_dyn_prob=corridor_dyn_prob,
                    path_low_pillar_prob=path_low_pillar_prob,
                )
            else:
                self.hits += 1
        arrays = _merge_layout_chunks([f.result() for f in futures])
        return arrays if device is None else _to_device(*arrays, torch.device(device))

    def close(self) -> None:
        """Cancel unstarted futures and cleanly shut down worker pools."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending.values())
            self._pending.clear()
            proc_pool = self._proc_pool
            self._proc_pool = None
            self._proc_pool_workers = 0
            thread_pool = self._thread_pool
            self._thread_pool = None
        for futures in pending:
            for fut in futures:
                fut.cancel()
        if proc_pool is not None:
            proc_pool.shutdown(wait=True, cancel_futures=True)
        if thread_pool is not None:
            thread_pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        return {"layout_workers": self.layout_workers}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(layout_workers=state.get("layout_workers"))


def _get_cylinder_slots(env: Any) -> CylinderCollisionSlots:
    slots = getattr(env, "_ego_cylinder_slots", None)
    if slots is None or getattr(slots, "sim", None) is not env.sim:
        slots = CylinderCollisionSlots(env.sim)
        env._ego_cylinder_slots = slots
    return slots


def _get_undesirable_body_ids(env: Any, device: torch.device) -> torch.Tensor:
    robot = env.scene["robot"]
    cached = getattr(env, "_ego_undesirable_body_ids", None)
    if isinstance(cached, torch.Tensor) and cached.device == device:
        return cached
    short_names = [nm.split("/")[-1] for nm in robot.body_names]
    idx_list = [
        short_names.index(bn) for bn in FOOTSTEP_UNDESIRABLE_CONTACT_BODIES if bn in short_names
    ]
    ids = torch.tensor(idx_list, dtype=torch.long, device=device)
    env._ego_undesirable_body_ids = ids
    return ids


# ---------------------------------------------------------------------------
# Zero-Sync GPU Geometry, Physics, & Perception Helpers
# ---------------------------------------------------------------------------


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _quat_to_rotmat_torch(q_wxyz: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q_wxyz)
    w, x, y, z = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack((r00, r01, r02, r10, r11, r12, r20, r21, r22), dim=-1).reshape(
        *q.shape[:-1], 3, 3
    )


def _projected_gravity_torch(q_wxyz: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q_wxyz)
    w, x, y, z = q.unbind(-1)
    gx = 2.0 * (w * y - x * z)
    gy = -2.0 * (y * z + w * x)
    gz = 2.0 * (x * x + y * y) - 1.0
    return torch.stack((gx, gy, gz), dim=-1)


def _heading_yaw_from_quat_torch(q_wxyz: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q_wxyz)
    w, x, y, z = q.unbind(-1)
    s = 2.0 * (w * z + x * y)
    c = 1.0 - 2.0 * (y * y + z * z)
    return safe_atan2(s, c)


def _rot2d_inv_xy(c: torch.Tensor, s: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (c * xy[..., 0] + s * xy[..., 1], -s * xy[..., 0] + c * xy[..., 1]),
        dim=-1,
    )


def _world_to_local_se2_torch(
    pos_w: torch.Tensor,
    yaw_w: torch.Tensor,
    ref_pos_w: torch.Tensor,
    ref_yaw_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Express world pose ``(pos_w[..., :2], yaw_w)`` in frame ``(ref_pos_w[..., :2], ref_yaw_w)``."""
    c = torch.cos(ref_yaw_w)
    s = torch.sin(ref_yaw_w)
    dx_w = pos_w[..., 0] - ref_pos_w[..., 0]
    dy_w = pos_w[..., 1] - ref_pos_w[..., 1]
    dx = c * dx_w + s * dy_w
    dy = -s * dx_w + c * dy_w
    dyaw = _wrap_angle(yaw_w - ref_yaw_w)
    return dx, dy, dyaw


def _local_to_world_se2_torch(
    dx: torch.Tensor,
    dy: torch.Tensor,
    dyaw: torch.Tensor,
    ref_pos_w: torch.Tensor,
    ref_yaw_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform local step ``(dx, dy, dyaw)`` in ``ref`` frame to world ``(pos_w (..., 3), yaw_w)``."""
    c = torch.cos(ref_yaw_w)
    s = torch.sin(ref_yaw_w)
    wx = ref_pos_w[..., 0] + c * dx - s * dy
    wy = ref_pos_w[..., 1] + s * dx + c * dy
    wz = ref_pos_w[..., 2]
    return torch.stack((wx, wy, wz), dim=-1), _wrap_angle(ref_yaw_w + dyaw)


def _rz_matrix_torch(yaw: torch.Tensor) -> torch.Tensor:
    """Build batched ``(..., 3, 3)`` Z-axis rotation matrix with zero H2D copies."""
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    z = torch.zeros_like(yaw)
    o = torch.ones_like(yaw)
    return torch.stack((c, -s, z, s, c, z, z, z, o), dim=-1).reshape(*yaw.shape, 3, 3)


def _advance_cylinders_nosync(
    columns: torch.Tensor,
    dt: float,
    low_xy: torch.Tensor,
    high_xy: torch.Tensor,
) -> None:
    """Zero-sync GPU equivalent of ``ego_clutter_generator.advance_cylinders``."""
    xy, radius, vel = columns[..., :2], columns[..., 2], columns[..., 4:6]
    moving = vel.square().sum(-1) > 0.0
    proposed = xy + vel * dt
    low = low_xy + radius.unsqueeze(-1)
    high = high_xy - radius.unsqueeze(-1)
    reflect = ((proposed < low) | (proposed > high)) & moving.unsqueeze(-1)
    vel.copy_(torch.where(reflect, -vel, vel))
    proposed = xy + vel * dt

    offset = proposed.unsqueeze(-2) - xy.unsqueeze(-3)
    distances = offset.norm(dim=-1)
    separation = radius.unsqueeze(-1) + radius.unsqueeze(-2) + 0.15
    static = (radius > 0.0) & (~moving)
    blocked = (distances < separation) & static.unsqueeze(-2) & moving.unsqueeze(-1)
    nearest = distances.masked_fill(~blocked, torch.inf).argmin(dim=-1)
    normal = offset.gather(-2, nearest[..., None, None].expand(*nearest.shape, 1, 2)).squeeze(-2)
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
    incoming = (vel * normal).sum(dim=-1, keepdim=True).clamp_max(0.0)
    vel.sub_(2.0 * incoming * normal * blocked.any(dim=-1, keepdim=True))
    xy.copy_(torch.where((moving & ~blocked.any(dim=-1)).unsqueeze(-1), proposed, xy))


def _move_cylinder_slots_nosync(
    env: Any,
    mocap_ids_t: torch.Tensor,
    columns: torch.Tensor,
) -> None:
    """Zero-sync update of mocap cylinder poses in MuJoCo Warp."""
    env.sim.data.mocap_pos[:, mocap_ids_t, :2] = columns[..., :2]
    env.sim.data.mocap_pos[:, mocap_ids_t, 2] = torch.where(
        columns[..., 2] > 0.0, 0.5 * columns[..., 3], -10.0
    )


def _finite_rows(x: torch.Tensor) -> torch.Tensor:
    """One device-side validity bit per world, including stacked observations."""
    return torch.isfinite(x).reshape(x.shape[0], -1).all(dim=1)


def _zero_rows(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return x.masked_fill(mask.view(-1, *([1] * (x.ndim - 1))), 0.0)


def _reset_inactive_worlds(data: Any, reset_qpos: torch.Tensor, inactive: torch.Tensor) -> None:
    """Restore native world-space positions without changing active worlds' warm starts.

    Warp advances the entire batch. Reset at every control boundary so inactive
    worlds never integrate from the previous tick, even after a numerical failure.
    The native qpos snapshot also covers the waist-locked model.
    """
    mask = inactive[:, None]
    qpos = data.qpos[:]
    torch.where(mask, reset_qpos, qpos, out=qpos)
    for field in (data.qvel, data.qacc, data.qacc_warmstart, data.ctrl):
        field[:].masked_fill_(mask, 0.0)


def _step_physics_nosync(
    env: Any, actions: torch.Tensor, inactive: torch.Tensor, env_ids: torch.Tensor | None = None
) -> torch.Tensor:
    """Step MuJoCo Warp physics + policy observation history with zero GPU->CPU syncs.

    Skips unused low-level tracking ``reward_manager``, ``command_manager``, and
    ``termination_manager.nonzero()`` auto-reset so the physical rollout stays strictly
    zero-sync and free of spurious ``FootstepWalkCommand`` ``footstep_td_miss`` resets.
    """
    env.action_manager.process_action(actions)
    for _ in range(env.cfg.decimation):
        env._sim_step_counter += 1
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        # Domain randomization may still apply a delayed command from the last tick.
        env.sim.data.ctrl[:].masked_fill_(inactive[:, None], 0.0)
        env.sim.step()
        env.scene.update(dt=env.physics_dt)
    env.episode_length_buf += 1
    env.common_step_counter += 1
    env.sim.forward()
    trib = getattr(env, "_sm_tribology", None)
    if trib is not None:
        trib(env, env_ids)
    env.sim.sense()
    return env.observation_manager.compute_group("policy", update_history=True)


def _contact_obstacles_nosync(
    sim: Any,
    geom_min: int,
    geom_max: int,
    batch: int,
) -> torch.Tensor:
    """Count active MuJoCo Warp contacts with cylinder obstacle geoms without GPU sync."""
    import warp as wp

    data = sim.wp_data
    contacts = data.contact
    worlds = wp.to_torch(contacts.worldid)
    device = worlds.device
    count = wp.to_torch(data.nacon).reshape(-1)[0]
    geom = wp.to_torch(contacts.geom)
    active = torch.arange(geom.shape[0], device=device) < count
    involved = ((geom >= geom_min) & (geom <= geom_max)).any(dim=-1)
    dist_hit = wp.to_torch(contacts.dist) <= 0.0
    counts = torch.zeros(batch, device=device, dtype=torch.float32)
    counts.scatter_add_(
        0,
        worlds.long().clamp(0, batch - 1),
        (active & involved & dist_hit).float(),
    )
    return counts


def _pretanh_to_physical_nosync(
    z: torch.Tensor,
    sign_y: torch.Tensor,
    cont_mid: torch.Tensor,
    cont_half: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync GPU equivalent of ``pretanh_to_physical_torch`` using preallocated bounds."""
    out = cont_mid + cont_half * torch.tanh(z)
    dx = out[..., 0]
    dy = out[..., 1] * sign_y
    dpsi = out[..., 2] * sign_y
    t_k = out[..., 3]
    return torch.stack((dx, dy, dpsi, t_k), dim=-1)


def _encode_plan_history_torch(
    queue_pos: torch.Tensor,
    queue_yaw: torch.Tensor,
    queue_dur: torch.Tensor,
    queue_stop: torch.Tensor,
    queue_foot: torch.Tensor,
    queue_len: torch.Tensor,
    stance_pos: torch.Tensor,
    stance_yaw: torch.Tensor,
    expected_swing: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync GPU equivalent of ``PlanKStep.encode_history`` returning ``(B, 28)`` float32."""
    bsz = stance_pos.shape[0]
    dev = stance_pos.device
    history = torch.zeros((bsz, 28), device=dev, dtype=torch.float32)

    ref_pos = stance_pos
    ref_yaw = stance_yaw
    chain_ok = torch.ones((bsz,), device=dev, dtype=torch.bool)

    for k in range(4):
        exp_foot_k = expected_swing if (k % 2 == 0) else (1 - expected_swing)
        valid_k = chain_ok & (queue_len > k) & (queue_foot[:, k] == exp_foot_k)
        step_pos = queue_pos[:, k]
        step_yaw = queue_yaw[:, k]
        dx, dy, dyaw = _world_to_local_se2_torch(step_pos, step_yaw, ref_pos, ref_yaw)
        feat_k = torch.stack(
            (dx, dy, torch.cos(dyaw), torch.sin(dyaw), queue_dur[:, k], queue_stop[:, k]),
            dim=-1,
        )
        history[:, 6 * k : 6 * k + 6] = torch.where(
            valid_k.unsqueeze(-1), feat_k, torch.zeros_like(feat_k)
        )
        history[:, 24 + k] = valid_k.float()
        ref_pos = torch.where(valid_k.unsqueeze(-1), step_pos, ref_pos)
        ref_yaw = torch.where(valid_k, step_yaw, ref_yaw)
        chain_ok = valid_k

    return history


def _anchor_landability_obs_core_nosync(
    obs_state: torch.Tensor,
    mode: torch.Tensor,
    fs_left_bool: torch.Tensor,
    t1_dur: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync GPU version of ``sampler_rl_trainer._anchor_landability_obs_core_for_u1``."""
    core = extract_landability_obs_core_torch(obs_state).to(dtype=torch.float32)
    is_ds = mode == MODE_DS_STOP
    ds_left = is_ds & fs_left_bool

    e_mode_exit = torch.stack(
        (fs_left_bool.float(), (~fs_left_bool).float(), torch.zeros_like(t1_dur)),
        dim=-1,
    )
    e_mode = torch.where(is_ds.unsqueeze(-1), e_mode_exit, core[:, 0:3])

    timing_exit = torch.stack(
        (
            torch.zeros_like(t1_dur),
            torch.ones_like(t1_dur),
            t1_dur.clamp(G1_STEP_T_MIN, G1_STEP_T_MAX),
        ),
        dim=-1,
    )
    timing = torch.where(is_ds.unsqueeze(-1), timing_exit, core[:, 3:6])

    p_r_xy = core[:, 6:8]
    p_r_z = core[:, 8:9]
    cs_r = core[:, 9:11]
    cs_r_u = cs_r / torch.sqrt((cs_r * cs_r).sum(dim=-1, keepdim=True).clamp_min(1.0e-8))
    c_r, s_r = cs_r_u[:, 0], cs_r_u[:, 1]

    l_in_r_xy = _rot2d_inv_xy(c_r, s_r, -p_r_xy)
    sw_pose_r = torch.cat((l_in_r_xy, -p_r_z, c_r.unsqueeze(-1), (-s_r).unsqueeze(-1)), dim=-1)
    sw_pose = torch.where(ds_left.unsqueeze(-1), sw_pose_r, core[:, 6:11])
    sw_vel = torch.where(ds_left.unsqueeze(-1), torch.zeros_like(core[:, 11:14]), core[:, 11:14])

    pel_xy_r = _rot2d_inv_xy(c_r, s_r, core[:, 14:16] - p_r_xy)
    pel_z_r = core[:, 16:17] - p_r_z
    c_p, s_p = core[:, 17], core[:, 18]
    pel_pose_r = torch.cat(
        (
            pel_xy_r,
            pel_z_r,
            (c_p * c_r + s_p * s_r).unsqueeze(-1),
            (s_p * c_r - c_p * s_r).unsqueeze(-1),
        ),
        dim=-1,
    )
    pel_pose = torch.where(ds_left.unsqueeze(-1), pel_pose_r, core[:, 14:19])

    v_com = torch.where(
        ds_left.unsqueeze(-1), _rot2d_inv_xy(c_r, s_r, core[:, 19:21]), core[:, 19:21]
    )
    xi_dcm = torch.where(
        ds_left.unsqueeze(-1),
        _rot2d_inv_xy(c_r, s_r, core[:, 21:23] - p_r_xy),
        core[:, 21:23],
    )
    return torch.cat(
        (e_mode, timing, sw_pose, sw_vel, pel_pose, v_com, xi_dcm, core[:, 23:29]), dim=-1
    )


def query_geodesic_torch(field, origin, resolution, xy):
    """Bilinear distance and central differences. Invalid queries contribute zero."""
    b, nx, ny = field.shape
    if nx < 2 or ny < 2:
        raise ValueError("Bilinear geodesic queries require at least a 2 x 2 field")
    valid_res = torch.isfinite(resolution) & (resolution > 0)
    res = torch.where(valid_res, resolution, 1.0)
    coords = (xy - origin) / res[:, None]
    valid = valid_res & _finite_rows(coords)
    # Float clamp preserves NaN, which can become INT64_MIN on conversion.
    x, y = _zero_rows(coords, ~valid).unbind(-1)

    def sample(x, y):
        x, y = x.clamp(0, nx - 1), y.clamp(0, ny - 1)
        ix, iy = x.long().clamp(0, nx - 2), y.long().clamp(0, ny - 2)
        return ix * ny + iy, x - ix, y - iy

    indices, ax, ay = sample(
        torch.stack((x, x - 1, x + 1, x, x), 1), torch.stack((y, y, y, y - 1, y + 1), 1)
    )
    flat = field.reshape(b, -1)
    left = torch.lerp(flat.gather(1, indices), flat.gather(1, indices + 1), ay)
    right = torch.lerp(flat.gather(1, indices + ny), flat.gather(1, indices + ny + 1), ay)
    val, xm, xp, ym, yp = torch.lerp(left, right, ax).unbind(1)
    downhill = torch.stack((xm - xp, ym - yp), 1) / (2 * res[:, None])
    return val.masked_fill(~valid, 0.0), _zero_rows(downhill, ~valid)


def _geo_features(field, origin, res, xy, yaw, goal_yaw, spatial_weight):
    distance, downhill = query_geodesic_torch(field, origin, res, xy)
    angular = 0.5 * _wrap_angle(yaw - goal_yaw).abs()
    distance = torch.lerp(angular, distance, spatial_weight)
    downhill = downhill * spatial_weight[:, None]
    norm = downhill.norm(dim=1, keepdim=True)
    fallback = torch.stack((goal_yaw.cos(), goal_yaw.sin()), 1)
    return distance, torch.where(norm > 1e-6, downhill / norm.clamp_min(1e-6), fallback)


def _terminal_slots(center, yaw):
    offset = (0.5 * G1_NOMINAL_STANCE_WIDTH) * torch.stack((-yaw.sin(), yaw.cos()), -1)
    return torch.stack((center + offset, center - offset), 1)


def _foot_errors(positions, angles, slots, goal_yaw):
    xy = (positions[..., :2] - slots).norm(dim=-1)
    yaw = _wrap_angle(angles - goal_yaw[:, None]).abs()
    hit = (xy <= _STOP_XY) & (yaw <= _STOP_YAW)
    return xy, yaw, hit


def _goal_reached_and_bonus(mode, terminal, xy, hit, *, remaining_steps=None, step_credit=0.0):
    reached = terminal & (mode == MODE_DS_STOP) & hit.all(-1)
    worst = xy.amax(-1)
    bonus = 3.0 + 3.0 * (1 - worst / _STOP_XY).clamp(0, 1)
    if remaining_steps is not None:
        # Prepay the undiscounted upper bound on future per-step feasibility rewards.
        bonus = bonus + 4.0 * torch.exp(-35.0 * worst) + step_credit * remaining_steps.clamp_min(0)
    return reached, bonus * reached


def _potential(remaining, xy, yaw, terminal):
    """Blend the geodesic into sole error, with pure sole guidance in the last 50 cm."""
    distance = xy.mean(-1)
    feet = distance + 0.25 * yaw.sum(-1)
    t = (1.5 - distance).clamp(0.0, 1.0)
    return torch.lerp(remaining, feet, t.square() * (3 - 2 * t) * terminal)


def _near_goal_weight(distance):
    t = ((1.0 - distance) / 0.6).clamp(0.0, 1.0)
    return t.square() * (3 - 2 * t)


def _progress_reward(
    delta_psi,
    xy,
    terminal,
    dt,
    *,
    speed_cap_mps: float = 0.75,
    delta_hwm=None,
):
    weight = _near_goal_weight(xy.mean(-1)) * terminal
    pos_delta = delta_psi if delta_hwm is None else delta_hwm
    # Charge the full regression near the goal. A fast overshoot followed by a
    # slow return must not earn more than the initial loss. When delta_hwm is
    # supplied, positive credit is strictly gated on new best-potential highs.
    return 4.5 * (
        pos_delta.clamp(0.0, float(speed_cap_mps) * dt) + weight * delta_psi.clamp_max(0.0)
    )


def _terminal_plan(
    stance, heading, positions, angles, feet, slots, goal_yaw, visible, proposals,
    *, best_scores=None,
):
    """Score adjacent pairs, optionally updating per-world shaping and confirmation maxima."""
    ids = torch.cat((1 - feet[:, :1], feet), 1)
    targets = slots.gather(1, ids[..., None].expand(-1, -1, 2))
    xy, yaw, hit = _foot_errors(
        torch.cat((stance[:, None], positions), 1),
        torch.cat((heading[:, None], angles), 1),
        targets, goal_yaw,
    )
    paired = hit[:, :-1] & hit[:, 1:]
    # The first on-target pair ends the queue, independently of sampled stop logits.
    stops = ((paired.long().cumsum(-1) > 0) & visible[:, None]).to(proposals.dtype)
    error = 0.5 * xy + 0.25 * yaw
    pair_err = error[:, :-1] + error[:, 1:]
    # Both front pairs contain u1. Ignore the unexecuted u2 once u1 closes the queue.
    front = torch.where(paired[:, 0], pair_err[:, 0], pair_err[:, :2].mean(-1))
    # Keep a small front weight even at long range so a perfect forecast in
    # the tail cannot exhaust the score budget before approaching the goal.
    front_weight = 0.1 + 0.8 * _near_goal_weight(xy[:, 0])
    cost = torch.lerp(pair_err.amin(-1), front, front_weight)
    proposed = proposals > 0.5
    confirmation = 0.20 * (proposed & paired).sum(-1)
    premature = 0.05 * (proposed & ~paired).sum(-1)
    scores = torch.stack((torch.exp(-6.0 * cost), confirmation), -1)
    if best_scores is not None:
        # Bound positive credit by 1 + 0.20*K even if the same tail keeps
        # predicting a stop. Every premature proposal still incurs its penalty.
        improved = torch.where(visible[:, None], torch.maximum(scores, best_scores), best_scores)
        scores = improved - best_scores
        best_scores.copy_(improved)
    return stops, visible * (scores.sum(-1) - premature)


def _retarget_u1(dx, dy, dyaw, sign, swing_local, dt_rem, triggered):
    """Limit free retargets in the pinned frame before reapplying reachability."""
    offset = torch.stack((dx, dy), -1) - swing_local
    radius = (G1_V_SWING_MAX * dt_rem).clamp(0.0, G1_RETARGET_PERT_CAP)
    scale = (radius / offset.norm(dim=-1).clamp_min(1e-9)).clamp_max(1)
    candidate = swing_local + scale[:, None] * offset
    projected = project_steps_kinematics_torch(*candidate.unbind(-1), dyaw, sign)
    return tuple(torch.where(triggered, p, v) for p, v in zip(projected, (dx, dy, dyaw), strict=True))


def _physical_clearances(columns, root, left, right, mode, target):
    centers, radii = columns[..., :2], columns[..., 2]
    active = radii > 0

    def clearance(p, valid):
        d = (p[:, None, :2] - centers).norm(dim=-1) - radii
        return d.masked_fill(~valid, 1e6).amin(-1)

    body = (
        clearance(root, active & (columns[..., 3] > G1_LOW_OBS_HEIGHT_MAX)) - G1_UPPER_BODY_RADIUS
    )
    foot = (
        torch.minimum(clearance(left, active), clearance(right, active)) - G1_FOOT_COLLISION_RADIUS
    )
    swing = torch.where((mode == MODE_LEFT_SWING)[:, None], left, right)
    arc = (
        torch.minimum(
            clearance(torch.lerp(swing, target, 0.50), active),
            clearance(torch.lerp(swing, target, 0.75), active),
        )
        - 0.08
    )
    return body, foot, arc.masked_fill(mode == MODE_DS_STOP, 1e6)


def _build_priv_state_torch(
    state,
    stance_pos,
    stance_yaw,
    columns,
    remaining_fraction,
    downhill,
) -> torch.Tensor:
    """Pack compact 32-D privileged state in ``(stance_pos, stance_yaw)`` for ``EgoAsymmetricCritic``.

    Layout (32-D float32, strictly finite):
      * ``[0]``     : centered root height ``z - G1_COM_HEIGHT``
      * ``[1:3]``   : root linear velocity XY in ``F_stance``
      * ``[3:5]``   : pelvis tilt proxy ``projected_gravity[0:2]``
      * ``[5]``     : normalized remaining geodesic distance
      * ``[6:8]``   : unit geodesic descent direction in ``F_stance``
      * ``[8:32]``  : 4 nearest active cylinders ``(dx, dy, r, h, vx, vy)`` in ``F_stance`` (zero-padded)
    """
    c_st = torch.cos(stance_yaw)
    s_st = torch.sin(stance_yaw)

    z_rel = (state[:, 2] - G1_COM_HEIGHT).clamp(-0.5, 0.5).unsqueeze(-1)
    v_loc_xy = _rot2d_inv_xy(c_st, s_st, state[:, 36:38]).clamp(-3.0, 3.0)
    proj_g = _projected_gravity_torch(state[:, 3:7])[:, 0:2]

    dist_feat = remaining_fraction.unsqueeze(-1)
    bearing = _rot2d_inv_xy(c_st, s_st, downhill)
    robot_8 = torch.cat((z_rel, v_loc_xy, proj_g, dist_feat, bearing), dim=-1)  # (B, 8)

    # Nearest 4 active cylinders in F_stance
    col_xy = columns[..., :2]  # (B, 40, 2)
    col_r = columns[..., 2]  # (B, 40)
    col_h = columns[..., 3]  # (B, 40)
    col_vxy = columns[..., 4:6]  # (B, 40, 2)

    dxy_w = col_xy - stance_pos[:, None, :2]
    dxy_loc = _rot2d_inv_xy(c_st[:, None], s_st[:, None], dxy_w)  # (B, 40, 2)
    vxy_loc = _rot2d_inv_xy(c_st[:, None], s_st[:, None], col_vxy)  # (B, 40, 2)

    active = col_r > 0.0
    dist_col = dxy_loc.norm(dim=-1).masked_fill(~active, 1.0e6)
    _, topk_idx = torch.topk(dist_col, k=4, dim=-1, largest=False)  # (B, 4)

    idx2 = topk_idx.unsqueeze(-1).expand(-1, -1, 2)
    near_xy = torch.gather(dxy_loc, 1, idx2).clamp(-6.0, 6.0)
    near_v = torch.gather(vxy_loc, 1, idx2).clamp(-2.0, 2.0)
    near_r = torch.gather(col_r, 1, topk_idx).unsqueeze(-1)
    near_h = torch.gather(col_h, 1, topk_idx).unsqueeze(-1)
    near_act = (near_r > 0.0).float()

    cyl_feat = torch.cat((near_xy, near_r, near_h, near_v), dim=-1) * near_act  # (B, 4, 6)
    priv = torch.cat((robot_8, cyl_feat.reshape(state.shape[0], 24)), dim=-1)
    assert priv.shape[-1] == EGO_PRIV_STATE_DIM
    return priv


def _cpa_gap_s_torch(
    q0: torch.Tensor,
    q1: torch.Tensor,
    ox_t0: torch.Tensor,
    vel: torch.Tensor,
    dt: torch.Tensor,
    s_min: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized closed-form continuous-time closest point of approach ``(dist, s)``."""
    inv_dt = 1.0 / dt.clamp_min(1e-6)
    rv = (q1 - q0).unsqueeze(-2) * inv_dt[..., None, None] - vel
    r0 = q0.unsqueeze(-2) - ox_t0
    s = (-(r0 * rv).sum(dim=-1) / (rv.square().sum(dim=-1) + 1e-9)).clamp(
        min=s_min.unsqueeze(-1), max=dt.unsqueeze(-1)
    )
    return (r0 + rv * s.unsqueeze(-1)).norm(dim=-1), s


def _cpa_gap_torch(
    q0: torch.Tensor,
    q1: torch.Tensor,
    ox_t0: torch.Tensor,
    vel: torch.Tensor,
    dt: torch.Tensor,
    s_min: torch.Tensor,
) -> torch.Tensor:
    """Vectorized closed-form continuous-time closest point of approach over ``[s_min, dt]``."""
    return _cpa_gap_s_torch(q0, q1, ox_t0, vel, dt, s_min)[0]


def _dynamic_clearance_torch(
    stance: torch.Tensor,
    swing: torch.Tensor,
    queue_pos: torch.Tensor,
    queue_dur: torch.Tensor,
    queue_stop: torch.Tensor,
    queue_len: torch.Tensor,
    phi: torch.Tensor,
    columns: torch.Tensor,
    *,
    sigma_v: float = 0.04,
    speed_thresh: float = 0.10,
    return_step0: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Two-step continuous-time CPA clearance matching ``ego_cpa_guard.cpa_plan_clearance_m``."""
    if columns.shape[1] == 0:
        ten = torch.full_like(phi, 10.0)
        return (ten, ten) if return_step0 else ten
    xy, r, h, vel = columns[..., :2], columns[..., 2], columns[..., 3], columns[..., 4:6]
    moving = (r > 0) & (vel.square().sum(-1) > float(speed_thresh) ** 2)
    sig = float(sigma_v)
    stance_xy = stance[:, :2]
    swing_xy = swing[:, :2]
    result = torch.full_like(phi, 10.0)
    step0_gap = result
    elapsed = torch.zeros_like(phi)
    for k in range(2):
        end = queue_pos[:, k, :2]
        valid = moving & (queue_len[:, None] > k)
        if k:
            valid = valid & (queue_stop[:, :1] < 0.5)
        dt_k = (
            queue_dur[:, k].clamp_min(0.02)
            if k
            else ((1.0 - phi) * queue_dur[:, k]).clamp_min(0.02)
        )
        on_xy = xy + vel * elapsed[:, None, None]

        centers_end = on_xy + vel * dt_k[:, None, None]
        gap_foot = (
            (end[:, None] - centers_end).norm(dim=-1)
            - r
            - sig * (elapsed + dt_k)[:, None]
            - G1_FOOT_COLLISION_RADIUS
            - _PLAN_MARGIN
        )
        result = torch.minimum(result, gap_foot.masked_fill(~valid, 10.0).amin(-1))

        b0 = 0.5 * (stance_xy + swing_xy)
        b1 = 0.5 * (end + stance_xy)
        d_b, s_b = _cpa_gap_s_torch(b0, b1, on_xy, vel, dt_k, 0.15 * dt_k)
        gap_trunk = (
            d_b - r - sig * (elapsed[:, None] + s_b) - G1_UPPER_BODY_RADIUS - _PLAN_MARGIN
        )
        result = torch.minimum(
            result, gap_trunk.masked_fill(~(valid & (h > G1_LOW_OBS_HEIGHT_MAX)), 10.0).amin(-1)
        )

        d_sw, s_sw = _cpa_gap_s_torch(swing_xy, end, on_xy, vel, dt_k, 0.25 * dt_k)
        gap_sw = d_sw - r - sig * (elapsed[:, None] + s_sw) - 0.08 - _PLAN_MARGIN
        result = torch.minimum(result, gap_sw.masked_fill(~valid, 10.0).amin(-1))
        if k == 0:
            step0_gap = result

        swing_xy, stance_xy = stance_xy, end
        elapsed = elapsed + dt_k + _PLAN_DS_S
    return (result, step0_gap) if return_step0 else result


def _plan_dual_envelope_penalty_torch(
    plan_st_pos: torch.Tensor,
    plan_st_yaw: torch.Tensor,
    new_queue_pos: torch.Tensor,
    new_queue_dur: torch.Tensor,
    new_queue_stop: torch.Tensor,
    phi_eff: torch.Tensor,
    u1_locked_mask: torch.Tensor,
    stay_ds_mask: torch.Tensor,
    columns: torch.Tensor,
    sensor: BatchedGpuCylinderSensors,
    grid_st_pos: torch.Tensor,
    grid_st_yaw: torch.Tensor,
    horizon_weights: torch.Tensor,
    k_arange: torch.Tensor,
    p_swing: torch.Tensor,
    *,
    plan_foot_buffer_m: float = 0.0,
) -> torch.Tensor:
    """Vectorized GPU dual-envelope clearance penalty over planned ``u_1..u_6`` (exact cylinders + Dual ESDF)."""
    # Active planned steps (mask out post-stop steps, locked u_1, and stay-in-DS-stop)
    stop_i = (new_queue_stop > 0.5).to(dtype=torch.int64)
    prior_stop = (stop_i.cumsum(dim=-1) - stop_i) > 0
    step_eval = (~prior_stop) & (~stay_ds_mask.unsqueeze(-1))
    step_eval = step_eval & (~(u1_locked_mask.unsqueeze(-1) & (k_arange.unsqueeze(0) == 0)))

    # Predicted landing times relative to t_now
    dt_0 = ((1.0 - phi_eff.clamp(0.0, 1.0)) * new_queue_dur[:, 0]).clamp_min(0.02)
    dt_rest = new_queue_dur[:, 1:] + _PLAN_DS_S
    dt_steps = torch.cat((dt_0.unsqueeze(-1), dt_rest), dim=-1)  # (B, 6)
    t_land = dt_steps.cumsum(dim=-1)  # (B, 6)

    # Foot targets, body midpoints, and swing origins (k=0 live swing, k=1 plan_st_pos, k>=2 foot[k-2])
    p_foot = new_queue_pos[:, :, :2]  # (B, 6, 2)
    p_prev = torch.cat((plan_st_pos[:, None, :2], p_foot[:, :-1, :]), dim=1)  # (B, 6, 2)
    p_body = 0.5 * (p_prev + p_foot)  # (B, 6, 2)
    swing_from = torch.cat((p_swing[:, None, :2], plan_st_pos[:, None, :2], p_foot[:, :-2, :]), dim=1)
    b0 = 0.5 * (p_prev + swing_from)

    duration = torch.cat((dt_0[:, None], new_queue_dur[:, 1:]), 1)
    t_start = t_land - duration
    samples = torch.cat((p_foot, torch.lerp(swing_from, p_foot, 0.5),
                         torch.lerp(swing_from, p_foot, 0.75)), 1)
    times = torch.cat((t_land, t_land - 0.5 * duration, t_land - 0.25 * duration), 1)
    active = columns[:, None, :, 2] > 0
    tall = active & (columns[:, None, :, 3] > G1_LOW_OBS_HEIGHT_MAX)
    moving = active & (columns[:, None, :, 4:6].square().sum(-1) > 0.08**2)
    c_g, s_g = grid_st_yaw.cos()[:, None], grid_st_yaw.sin()[:, None]

    def distance(points, times, body):
        centers = columns[:, None, :, :2] + columns[:, None, :, 4:6] * times[:, :, None, None]
        gap = (points[:, :, None] - centers).norm(dim=-1) - columns[:, None, :, 2]
        exact = gap.masked_fill(~(tall if body else active), 1e6).amin(-1)
        local = _rot2d_inv_xy(c_g, s_g, points - grid_st_pos[:, None, :2])
        observed = sensor.sample_dual_esdf_torch(local, body=body)
        return torch.minimum(exact, observed) - _PLAN_MARGIN

    landing, arc50, arc75 = distance(samples, times, False).chunk(3, dim=1)
    col_start = columns[:, None, :, :2] + columns[:, None, :, 4:6] * t_start[:, :, None, None]
    col_vel = columns[:, None, :, 4:6]
    col_r = columns[:, None, :, 2]
    trunk_cpa = (
        (_cpa_gap_torch(b0, p_body, col_start, col_vel, duration, 0.15 * duration) - col_r)
        .masked_fill(~(moving & tall), 1e6)
        .amin(-1)
        - _PLAN_MARGIN
    )
    swing_cpa = (
        (_cpa_gap_torch(swing_from, p_foot, col_start, col_vel, duration, 0.25 * duration) - col_r)
        .masked_fill(~moving, 1e6)
        .amin(-1)
        - _PLAN_MARGIN
    )
    trunk = torch.minimum(distance(p_body, t_land, True), trunk_cpa)
    arc_clr = torch.minimum(torch.minimum(arc50, arc75), swing_cpa)
    step_pen = (
        (G1_FOOT_COLLISION_RADIUS - landing).clamp_min(0)
        + (G1_UPPER_BODY_RADIUS - trunk).clamp_min(0)
        + (0.08 - arc_clr).clamp_min(0)
    )
    viol_bonus = 0.15 * (step_pen > 0.0).float()
    if plan_foot_buffer_m > 0.0:
        front_mask = (k_arange < 3).to(dtype=step_pen.dtype).unsqueeze(0)
        soft_buf = (
            (G1_FOOT_COLLISION_RADIUS + float(plan_foot_buffer_m) - landing).clamp_min(0.0)
            + (0.08 + 0.8 * float(plan_foot_buffer_m) - arc_clr).clamp_min(0.0)
        ) * (0.5 * front_mask)
        step_pen = step_pen + soft_buf
    return ((step_pen + viol_bonus) * horizon_weights.unsqueeze(0) * step_eval.float()).sum(dim=-1)


_LEG_RADII_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _dev_key(device: torch.device) -> str:
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return f"cuda:{idx}"
    return device.type


def _leg_radii_tensor(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Cached 6-probe leg envelope radii tensor matching ``pts_leg`` ordering (zero sync)."""
    key = (_dev_key(device), dtype)
    cached = _LEG_RADII_CACHE.get(key)
    if cached is not None:
        return cached
    t = torch.tensor(
        (G1_FOOT_COLLISION_RADIUS, 0.08, 0.08, G1_FOOT_COLLISION_RADIUS, 0.08, 0.08),
        device=device,
        dtype=dtype,
    )
    _LEG_RADII_CACHE[key] = t
    return t


def _committed_esdf_gap_torch(
    stance: torch.Tensor,
    swing: torch.Tensor,
    queue_pos: torch.Tensor,
    queue_stop: torch.Tensor,
    sensor: BatchedGpuCylinderSensors,
    grid_st_pos: torch.Tensor,
    grid_st_yaw: torch.Tensor,
) -> torch.Tensor:
    """Pure-physics DualESDF minimum clearance along committed ``u_1 / u_2`` envelopes."""
    st = stance[:, :2]
    sw = swing[:, :2]
    u1 = queue_pos[:, 0, :2]
    u2 = queue_pos[:, 1, :2]
    step1_valid = (queue_stop[:, 0] < 0.5).unsqueeze(-1)

    pts_leg = torch.stack(
        (
            u1,
            0.5 * (sw + u1),
            0.25 * sw + 0.75 * u1,
            u2,
            0.5 * (st + u2),
            0.25 * st + 0.75 * u2,
        ),
        dim=1,
    )
    r_leg = _leg_radii_tensor(stance.device, stance.dtype)
    mask_leg = torch.cat((torch.ones_like(step1_valid).expand(-1, 3), step1_valid.expand(-1, 3)), dim=-1)

    pts_body = torch.stack((0.5 * (st + u1), 0.5 * (u1 + u2)), dim=1)
    mask_body = torch.cat((torch.ones_like(step1_valid), step1_valid), dim=-1)

    c_g = grid_st_yaw.cos().unsqueeze(-1)
    s_g = grid_st_yaw.sin().unsqueeze(-1)
    loc_leg = _rot2d_inv_xy(c_g, s_g, pts_leg - grid_st_pos[:, None, :2])
    loc_body = _rot2d_inv_xy(c_g, s_g, pts_body - grid_st_pos[:, None, :2])

    gap_leg = (
        sensor.grid.sample_dual_esdf_torch(loc_leg, body=False) - r_leg.unsqueeze(0) - _PLAN_MARGIN
    )
    gap_leg = torch.where(mask_leg, gap_leg, 10.0).amin(dim=-1)

    gap_body = sensor.grid.sample_dual_esdf_torch(loc_body, body=True) - G1_UPPER_BODY_RADIUS - _PLAN_MARGIN
    gap_body = torch.where(mask_body, gap_body, 10.0).amin(dim=-1)
    return torch.minimum(gap_leg, gap_body)


@torch.no_grad()
def _shape_with_world_model_gpu(
    world: Any,
    env: Any,
    state: torch.Tensor,
    obs_policy: torch.Tensor,
    prev_actions: torch.Tensor,
    eff_mode: torch.Tensor,
    phi_eff: torch.Tensor,
    plan_st_pos: torch.Tensor,
    plan_st_yaw: torch.Tensor,
    dx_p: torch.Tensor,
    dy_p: torch.Tensor,
    dpsi_p: torch.Tensor,
    t_p: torch.Tensor,
    stops_eff: torch.Tensor,
    new_queue_pos: torch.Tensor,
    new_queue_yaw: torch.Tensor,
    ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Optional batched GPU WorldModel rollout shaping (only called when ``w_wm > 0.0``)."""
    bsz = state.shape[0]
    seq = init_plan_state_from_robot_state(
        state, world.heads.fk, ds_prob=1.0, ankle_poses=ankle_poses
    )
    is_left = eff_mode == MODE_LEFT_SWING
    seq.update(
        mode=eff_mode,
        phi=phi_eff,
        p0_w=plan_st_pos,
        psi0_w=plan_st_yaw,
        p1_w=new_queue_pos[:, 0],
        psi1_w=new_queue_yaw[:, 0],
        t1_dur=t_p[:, 0],
        t2_dur=t_p[:, 1],
        stop_flag_1=stops_eff[:, 0],
    )
    start = RolloutStartBatch(
        obs_state=state.new_zeros((bsz, 40)),
        path_waypoints=state.new_zeros((bsz, 1, 6)),
        obs_tubes=state.new_zeros((bsz, 1, 7)),
        state=state,
        xi=env.ego_sim_context.read(),
        e_step_priv=state.new_zeros((bsz, 84)),
        obs_hist=obs_policy,
        prev_action=prev_actions,
        plan=seq,
    )
    steps_4 = torch.stack((dx_p[:, :4], dy_p[:, :4], dpsi_p[:, :4], t_p[:, :4]), dim=-1)
    queue = Plan4Step(steps_4, stops_eff[:, :4], is_left)
    out = world.evaluate(start, queue, horizon=36)
    return out["total_return"].reshape(bsz).tanh()


# ---------------------------------------------------------------------------
# Main Full-GPU Closed-Loop Physical Rollout Collector
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_physics_gpu(
    env: Any,
    policy: nn.Module,
    world: Any,
    landability: nn.Module | None,
    teacher: nn.Module,
    critic: nn.Module,
    *,
    seed: int,
    steps: int = EGO_TRAIN_MAX_STEPS,
    sensor_dr: bool = True,
    state_est_dr: bool | None = None,
    contact_obstacles: Any = None,
    w_wm: float = 0.0,
    w_landability: float = 0.10,
    w_clearance: float = 1.5,
    w_kinematic_overshoot: float = 0.25,
    w_contact: float = 0.8,
    w_fall: float = 2.0,
    w_clr_phys_body: float = 1.0,
    w_clr_phys_leg: float = 1.5,
    clr_phys_leg_thresh_m: float = 0.08,
    plan_foot_buffer_m: float = 0.0,
    plan_front_emphasis: bool = False,
    plan_rate_normalize: bool = False,
    progress_speed_cap_mps: float = 0.75,
    use_hwm_progress: bool = True,
    w_hesitation: float = 0.80,
    hesitation_speed_thresh_mps: float = 0.14,
    w_stall_window: float = 0.50,
    stall_window_s: float = 2.0,
    w_near_obs_stride: float = 0.0,
    w_crossover_margin: float = 0.0,
    crossover_margin_thresh_m: float = 0.165,
    cpa_midstep_trigger: bool = False,
    cpa_sigma_v: float = 0.04,
    cpa_speed_thresh_mps: float = 0.10,
    vel_noise_std: float = 0.05,
    vel_drop_prob: float = 0.18,
    low_frac: float = 0.30,
    dyn_frac: float = 0.16,
    corridor_dyn_prob: float = 0.35,
    path_low_pillar_prob: float = 0.0,
    corridor_dyn_prob_start: float | None = None,
    path_low_pillar_prob_start: float | None = None,
    include_tanh_jacobian: bool = True,
    max_time_s: float | None = None,
    max_decisions: int | None = None,
    layout_workers: int | None = None,
    sync_debug: bool = False,
    checkpoint_config: str | Path | None = None,
    curriculum_progress: float = 0.0,
    density_range_start: tuple[float, float] = DEFAULT_DENSITY_RANGE_START,
    density_range_end: tuple[float, float] = DEFAULT_DENSITY_RANGE_END,
    layout_prefetch: LayoutPrefetcher | None = None,
) -> tuple[EgoRolloutBatch, dict[str, Any]]:
    """Collect a compact ``(T_max, B)`` GPU rollout batch with zero hot-loop GPU->CPU syncs.

    Returns ``(batch: EgoRolloutBatch, report: dict)`` where ``report`` holds compact scalar
    summary metrics read once after the tick loop completes.
    """
    del checkpoint_config  # unused legacy arg retained for signature compatibility
    t_total_start = time.perf_counter()

    if landability is not None and not isinstance(landability, nn.Module):
        raise TypeError(
            "collect_physics_gpu requires a PyTorch GPU LandabilityHead nn.Module (or None), "
            f"got {type(landability).__name__}."
        )

    dt = float(env.step_dt)
    device = torch.device(env.device)
    batch = int(env.num_envs)
    steps_i = int(steps)
    if steps_i < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")
    obs_dim = int(teacher.obs_dim)
    use_contact_xi = obs_dim == SAMPLER_OBS_STATE_WITH_XI_DIM
    use_state_est_dr = bool(sensor_dr) if state_est_dr is None else bool(state_est_dr)

    eff_max_time = max(3.0, 0.90 + steps_i * 0.62) if max_time_s is None else float(max_time_s)
    max_ticks = max(4, round(eff_max_time / dt))
    warmup_ticks = min(_WARMUP_TICKS_DEFAULT, max(0, max_ticks - 2))
    # Reserve startup plus one extra decision per step for DS waits or mid-swing replans.
    t_cap = max(2 * steps_i + 1, 24) if max_decisions is None else max(2, int(max_decisions))

    # ---- 1. Env reset & path-scenario scene setup (before hot loop) ----
    obs_dict, _ = env.reset(seed=int(seed))
    sio = StateIO(env)
    sim_ctx = getattr(env, "ego_sim_context", None)
    if sim_ctx is None:
        sim_ctx = SimContext(env, omni_walk=True)
        env.ego_sim_context = sim_ctx

    p_cur, density_range = interpolate_curriculum_ranges(
        curriculum_progress,
        density_range_start=density_range_start,
        density_range_end=density_range_end,
    )
    eff_corridor_dyn_prob = (
        float(corridor_dyn_prob)
        if corridor_dyn_prob_start is None
        else (1.0 - p_cur) * float(corridor_dyn_prob_start) + p_cur * float(corridor_dyn_prob)
    )
    eff_path_low_pillar_prob = (
        float(path_low_pillar_prob)
        if path_low_pillar_prob_start is None
        else (1.0 - p_cur) * float(path_low_pillar_prob_start) + p_cur * float(path_low_pillar_prob)
    )
    scene_seeds, densities = _sample_layout_spec(seed, batch, density_range)
    if layout_prefetch is not None:
        columns, scenes = layout_prefetch.get(
            seed,
            batch,
            density_range=density_range,
            device=device,
            low_frac=low_frac,
            dyn_frac=dyn_frac,
            corridor_dyn_prob=eff_corridor_dyn_prob,
            path_low_pillar_prob=eff_path_low_pillar_prob,
        )
    else:
        arrays = _generate_layouts_batch(
            scene_seeds,
            densities,
            layout_workers=layout_workers,
            low_frac=low_frac,
            dyn_frac=dyn_frac,
            corridor_dyn_prob=eff_corridor_dyn_prob,
            path_low_pillar_prob=eff_path_low_pillar_prob,
        )
        columns, scenes = _to_device(*arrays, device)
    path_xy, path_psi, path_s = scenes["path_xy"], scenes["path_psi"], scenes["path_s"]
    path_len, is_terminal = scenes["path_len"], scenes["is_terminal"]
    field = scenes["geo_dist_map"], scenes["geo_origin"], scenes["geo_res"]
    start_state = sio.read()
    nonfinite = ~_finite_rows(start_state)
    # Never use a corrupt reset as the pose to which finished worlds return.
    fallback = torch.zeros_like(start_state)
    fallback[:, 2] = G1_COM_HEIGHT
    fallback[:, 3] = 1.0
    start_state = torch.where(nonfinite[:, None], fallback, start_state)
    init_yaw = _heading_yaw_from_quat_torch(start_state[:, 3:7])
    target_init_yaw = path_psi[:, 0]
    half_neg = 0.5 * (target_init_yaw - init_yaw)
    q_unyaw = torch.stack(
        (
            torch.cos(half_neg),
            torch.zeros_like(half_neg),
            torch.zeros_like(half_neg),
            torch.sin(half_neg),
        ),
        dim=-1,
    )
    start_state[:, 3:7] = quat_normalize(quat_mul(q_unyaw, start_state[:, 3:7]))
    start_state[:, 36:39] = quat_apply(q_unyaw, start_state[:, 36:39])
    start_state[:, :2] = path_xy[:, 0]
    init_env_ids = torch.arange(batch, device=device, dtype=torch.long)
    sio.write(init_env_ids, start_state)
    reset_qpos = env.sim.data.qpos[:].clone()
    rest_state = start_state.clone()
    rest_state[:, 36:] = 0.0
    init_trib = getattr(env, "_sm_tribology", None)
    if init_trib is not None:
        init_trib(env, init_env_ids)
    obs_dict = env.observation_manager.compute()
    obs_policy = obs_dict["policy"]

    slots = _get_cylinder_slots(env)
    slots.configure(columns)
    mocap_ids_t = torch.tensor(slots.mocap_ids, dtype=torch.long, device=device)
    geom_ids_t = torch.tensor(slots.geom_ids, dtype=torch.int32, device=device)
    geom_min = int(min(slots.geom_ids))
    geom_max = int(max(slots.geom_ids))
    undesirable_body_ids = _get_undesirable_body_ids(env, device)

    sensor = BatchedGpuCylinderSensors(batch, device, int(seed), degradation=bool(sensor_dr), dt=dt)
    robot = env.scene["robot"]
    env_origins = env.scene.env_origins
    env_floor_z = env_origins[:, 2:3]
    short_body_names = [nm.split("/")[-1] for nm in robot.body_names]
    left_ankle_idx = short_body_names.index("left_ankle_roll_link")
    right_ankle_idx = short_body_names.index("right_ankle_roll_link")
    torso_idx = short_body_names.index("torso_link")

    # Preallocated GPU constants (zero host-to-device transfers in hot loop)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) * 9973 + 17)
    env_arange = torch.arange(batch, device=device, dtype=torch.long)
    k_arange = torch.arange(EGO_HORIZON, device=device, dtype=torch.long)
    last_idx = (path_len - 1).clamp_min(0)
    path_xy_end = path_xy[env_arange, last_idx]
    path_psi_end = path_psi[env_arange, last_idx]
    target_slots = _terminal_slots(path_xy_end, path_psi_end)
    s_end = path_s[env_arange, last_idx]
    s_cursor = projected_s = torch.zeros((batch,), device=device, dtype=torch.float32)

    zeros_b = torch.zeros((batch,), device=device, dtype=torch.float32)
    ones_b = torch.ones((batch,), device=device, dtype=torch.float32)
    zeros_l = torch.zeros((batch,), device=device, dtype=torch.long)
    full_len_6 = torch.full((batch,), EGO_HORIZON, device=device, dtype=torch.long)
    sole_offset_b = torch.tensor(SOLE_CENTER_OFFSET, device=device, dtype=torch.float32).expand(
        batch, 3
    )
    cyl_low_xy = torch.as_tensor(FIELD_MIN, device=device, dtype=torch.float32)
    cyl_high_xy = torch.as_tensor(FIELD_MAX, device=device, dtype=torch.float32)
    geo_start, _ = query_geodesic_torch(*field, path_xy[:, 0])
    displacement = (path_xy_end - path_xy[:, 0]).norm(dim=-1)
    # Zero displacement has only angular work. Use a continuous spatial weight.
    spatial_weight = (displacement / 1e-3).clamp(max=1.0)
    yaw_start = 0.5 * _wrap_angle(path_psi[:, 0] - path_psi_end).abs()
    normalizer = torch.lerp(yaw_start, geo_start, spatial_weight).clamp_min(1e-3)
    geo_remaining, downhill = _geo_features(
        *field, path_xy[:, 0], target_init_yaw, path_psi_end, spatial_weight
    )
    cont_mid_t = torch.tensor(SAMPLER_CONT_MID, device=device, dtype=torch.float32)
    cont_half_t = torch.tensor(SAMPLER_CONT_HALF, device=device, dtype=torch.float32)
    horizon_weights = torch.tensor(
        _PLAN_HORIZON_WEIGHTS_FRONT if plan_front_emphasis else _PLAN_HORIZON_WEIGHTS,
        device=device,
        dtype=torch.float32,
    )
    xi_offset_6 = torch.tensor(OMNI_XI_OFFSET[:6], device=device, dtype=torch.float32)
    xi_scale_6 = torch.tensor(OMNI_XI_SCALE[:6], device=device, dtype=torch.float32)

    has_aux_contact = hasattr(policy, "predict_contact_xi")
    sim_xi_6_fallback = (
        None if has_aux_contact else (sim_ctx.read()[:, :6] - xi_offset_6) / xi_scale_6
    )

    # Initial robot state & warm up footstep_sampler constant caches before sync-error region
    state = sio.read()
    body_pose = robot.data.body_link_pose_w
    body_vel = robot.data.body_link_vel_w
    nonfinite |= ~(
        _finite_rows(state)
        & _finite_rows(obs_policy)
        & _finite_rows(body_pose)
        & _finite_rows(body_vel)
    )
    state = torch.where(nonfinite[:, None], rest_state, state)
    obs_policy = _zero_rows(obs_policy, nonfinite)
    body_pose = _zero_rows(body_pose, nonfinite)
    body_vel = _zero_rows(body_vel, nonfinite)
    reset_pose = body_pose
    pos_w0, quat_w0 = body_pose[..., :3], body_pose[..., 3:]
    pos_l0 = pos_w0[:, left_ankle_idx, :] - env_origins
    quat_l0 = quat_w0[:, left_ankle_idx, :]
    pos_r0 = pos_w0[:, right_ankle_idx, :] - env_origins
    quat_r0 = quat_w0[:, right_ankle_idx, :]
    p_l0, _, _, psi_l0 = sole_center_and_heading_from_ankle(pos_l0, quat_l0)
    p_r0, _, _, psi_r0 = sole_center_and_heading_from_ankle(pos_r0, quat_r0)
    foot_xy, foot_yaw, feet_hit = _foot_errors(
        torch.stack((p_l0, p_r0), 1), torch.stack((psi_l0, psi_r0), 1), target_slots, path_psi_end
    )
    potential = _potential(geo_remaining, foot_xy, foot_yaw, is_terminal)
    best_potential = potential.clone()
    hwm_stall_ref = potential.clone()
    ticks_no_hwm = torch.zeros((batch,), device=device, dtype=torch.long)
    stall_window_ticks = max(1, round(float(stall_window_s) / dt))
    init_pair_err = foot_xy.mean(-1) + 0.25 * foot_yaw.sum(-1)
    best_plan_scores = torch.stack((torch.exp(-6.0 * init_pair_err), zeros_b), -1)
    step_credit = (max(0.0, w_landability) if landability is not None else 0.0) + (
        max(0.0, w_wm) if world is not None else 0.0
    )
    _ = fk_sole_centers_and_yaw(state, ankle_poses=(pos_l0, quat_l0, pos_r0, quat_r0))
    _warm_targets = FootstepStepTargets(
        mode=torch.full((batch,), MODE_DS_STOP, device=device, dtype=torch.long),
        p0_w=p_l0,
        psi0_w=psi_l0,
        p1_w=p_r0,
        psi1_w=psi_r0,
        phi=ones_b,
        t_rem=zeros_b,
        p2_w=p_l0,
        psi2_w=psi_l0,
        stop_flag_2=ones_b,
        t2_dur=torch.full((batch,), 0.42, device=device, dtype=torch.float32),
    )
    _ = build_footstep_goal_tensor(
        state,
        _warm_targets,
        ankle_poses=(pos_l0, quat_l0, pos_r0, quat_r0),
    )

    # ---- 2. Gait state machine & K=6 world-frame step queue (all GPU) ----
    mode = torch.full((batch,), MODE_DS_STOP, device=device, dtype=torch.long)
    stance_foot = torch.full((batch,), FOOT_LEFT, device=device, dtype=torch.long)
    phi = torch.ones((batch,), device=device, dtype=torch.float32)
    step_count = torch.zeros((batch,), device=device, dtype=torch.long)
    last_intrusion = torch.full_like(zeros_b, -1e6)
    last_clearance = torch.full_like(zeros_b, 10.0)
    last_cpa_time = torch.full_like(zeros_b, -1e6)
    last_cpa_clearance = torch.full_like(zeros_b, 10.0)
    dyn_replan_count_step = torch.zeros((batch,), device=device, dtype=torch.long)
    cpa_midstep_decisions = torch.zeros((batch,), device=device, dtype=torch.long)
    esdf_midstep_decisions = torch.zeros((batch,), device=device, dtype=torch.long)
    done = nonfinite.clone()
    fell = nonfinite.clone()
    reached_goal = torch.zeros((batch,), device=device, dtype=torch.bool)

    stance_pos_td = p_l0.clone()
    stance_yaw_td = psi_l0.clone()
    last_stance_pos_td = p_l0.clone()
    last_stance_yaw_td = psi_l0.clone()

    queue_pos = torch.zeros((batch, EGO_HORIZON, 3), device=device, dtype=torch.float32)
    queue_yaw = torch.zeros((batch, EGO_HORIZON), device=device, dtype=torch.float32)
    queue_dur = torch.full((batch, EGO_HORIZON), 0.42, device=device, dtype=torch.float32)
    queue_stop = torch.zeros((batch, EGO_HORIZON), device=device, dtype=torch.float32)
    queue_foot = torch.zeros((batch, EGO_HORIZON), device=device, dtype=torch.long)
    queue_len = torch.zeros((batch,), device=device, dtype=torch.long)

    h = torch.zeros((batch, EGO_HIDDEN_DIM), device=device, dtype=torch.float32)
    prev_actions = torch.zeros((batch, 29), device=device, dtype=torch.float32)

    # Touchdown yaw oscillation & metrics accumulators (GPU)
    has_prev_td = torch.zeros((batch,), device=device, dtype=torch.bool)
    last_td_yaw = torch.zeros((batch,), device=device, dtype=torch.float32)
    last_td_yaw_step = torch.zeros((batch,), device=device, dtype=torch.float32)
    contact_ticks = torch.zeros((batch,), device=device, dtype=torch.long)
    ever_contact = torch.zeros((batch,), device=device, dtype=torch.bool)
    within_step_decisions = torch.zeros((batch,), device=device, dtype=torch.long)
    plan_viol_decisions = torch.zeros((batch,), device=device, dtype=torch.long)
    vel_env_nz_decisions = torch.zeros((batch,), device=device, dtype=torch.long)
    vel_cell_nz_sum = torch.zeros((batch,), device=device, dtype=torch.float32)
    vel_abs_nz_sum = torch.zeros((batch,), device=device, dtype=torch.float32)
    vel_cnt_nz_sum = torch.zeros((batch,), device=device, dtype=torch.float32)
    local_grid_in = torch.zeros(
        (batch, EGO_GRID_CHANNELS, 64, 64), device=device, dtype=torch.float32
    )

    comp_keys = (
        "progress",
        "track",
        "hesitation",
        "yaw_oscillation",
        "clearance_phys",
        "clearance_plan",
        "terminal_plan",
        "kinematic_overshoot",
        "crossover_margin",
        "contact",
        "goal",
        "wm",
        "landability",
        "fall",
    )
    components = {k: torch.zeros((batch,), device=device, dtype=torch.float32) for k in comp_keys}

    # ---- 3. Preallocated compact (T_max, B) GPU rollout buffers ----
    buf_local_grid = torch.zeros(
        (t_cap, batch, EGO_GRID_CHANNELS, 64, 64), device=device, dtype=torch.float32
    )
    buf_obs_state = torch.zeros((t_cap, batch, obs_dim), device=device, dtype=torch.float32)
    buf_local_ref_path = torch.zeros(
        (t_cap, batch, EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM),
        device=device,
        dtype=torch.float32,
    )
    buf_step_delta = torch.zeros((t_cap, batch, 3), device=device, dtype=torch.float32)
    buf_prev_plan = torch.zeros((t_cap, batch, 28), device=device, dtype=torch.float32)
    buf_priv_state = torch.zeros(
        (t_cap, batch, EGO_PRIV_STATE_DIM), device=device, dtype=torch.float32
    )
    buf_mode = torch.zeros((t_cap, batch), device=device, dtype=torch.int64)
    buf_latent = torch.zeros((t_cap, batch, EGO_HORIZON, 4), device=device, dtype=torch.float32)
    buf_stops = torch.zeros((t_cap, batch, EGO_HORIZON), device=device, dtype=torch.float32)
    buf_executed_stops = torch.zeros_like(buf_stops)
    buf_first_foot = torch.zeros((t_cap, batch), device=device, dtype=torch.int64)
    buf_valid_mask = torch.zeros((t_cap, batch), device=device, dtype=torch.bool)
    buf_done_mask = torch.zeros((t_cap, batch), device=device, dtype=torch.bool)
    buf_u1_locked_mask = torch.zeros((t_cap, batch), device=device, dtype=torch.bool)
    buf_first_swing_mask = torch.zeros((t_cap, batch), device=device, dtype=torch.bool)
    buf_old_log_prob = torch.zeros((t_cap, batch), device=device, dtype=torch.float32)
    buf_old_value = torch.zeros((t_cap, batch), device=device, dtype=torch.float32)
    buf_rewards = torch.zeros((t_cap, batch), device=device, dtype=torch.float32)

    write_idx = torch.zeros((batch,), device=device, dtype=torch.long)
    last_write_idx = torch.zeros((batch,), device=device, dtype=torch.long)
    has_decision = torch.zeros((batch,), device=device, dtype=torch.bool)

    trib = getattr(env, "_sm_tribology", None)
    rough_amp = (
        trib.roughness_amp.to(device=device, dtype=torch.float32).unsqueeze(-1)
        if trib is not None and hasattr(trib, "roughness_amp")
        else None
    )

    teacher_was_training = teacher.training
    critic_was_training = critic.training
    teacher.eval()
    critic.eval()

    setup_time_s = time.perf_counter() - t_total_start
    t_rollout_start = time.perf_counter()

    # Pre-warm cached constant GPU tensors before enabling strict zero-sync debug mode.
    _leg_radii_tensor(device, torch.float32)

    if sync_debug and device.type == "cuda":
        previous_sync_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")

    try:
        # ---- 4. Zero-Sync Full-GPU Control-Tick Hot Loop ----
        for tick in range(max_ticks):
            t_now = tick * dt
            active_now = ~done

            # 4a. Reuse the checked Warp snapshots from the preceding control boundary.
            body_pos_w, body_quat_w = body_pose[..., :3], body_pose[..., 3:]
            body_lin_vel_w, body_ang_vel_w = body_vel[..., :3], body_vel[..., 3:]

            pos_l = body_pos_w[:, left_ankle_idx, :] - env_origins
            quat_l = body_quat_w[:, left_ankle_idx, :]
            pos_r = body_pos_w[:, right_ankle_idx, :] - env_origins
            quat_r = body_quat_w[:, right_ankle_idx, :]
            ankle_poses = (pos_l, quat_l, pos_r, quat_r)

            p_l, _, _, psi_l = sole_center_and_heading_from_ankle(pos_l, quat_l)
            p_r, _, _, psi_r = sole_center_and_heading_from_ankle(pos_r, quat_r)
            v_l = body_lin_vel_w[:, left_ankle_idx, :] + torch.cross(
                body_ang_vel_w[:, left_ankle_idx, :],
                quat_apply(quat_normalize(quat_l), sole_offset_b),
                dim=-1,
            )
            v_r = body_lin_vel_w[:, right_ankle_idx, :] + torch.cross(
                body_ang_vel_w[:, right_ankle_idx, :],
                quat_apply(quat_normalize(quat_r), sole_offset_b),
                dim=-1,
            )
            torso_pos = body_pos_w[:, torso_idx, :] - env_origins
            torso_rot = _quat_to_rotmat_torch(body_quat_w[:, torso_idx, :])

            if has_aux_contact:
                xi_contact = policy.predict_contact_xi(obs_policy)
            else:
                assert sim_xi_6_fallback is not None
                xi_contact = sim_xi_6_fallback
            bad_tick = ~_finite_rows(xi_contact)
            xi_contact = _zero_rows(xi_contact, done | bad_tick)

            # 4b. Advance the swing and transfer the support frame at touchdown.
            switched_mask = torch.zeros((batch,), device=device, dtype=torch.bool)
            grid_switched_mask = torch.zeros((batch,), device=device, dtype=torch.bool)
            step_delta_td = torch.zeros((batch, 3), device=device, dtype=torch.float32)

            in_window = is_terminal & (s_end - projected_s <= EGO_PATH_LOOKAHEAD_M)
            dx_lr, dy_lr, _ = _world_to_local_se2_torch(p_r, psi_r, p_l, psi_l)
            compact = (dx_lr.abs() <= G1_DS_MAX_STAGGER_X + 0.06) & (dy_lr >= -0.38) & (dy_lr <= -0.13)
            settled = compact & (state[:, 36:38].norm(dim=-1) <= 0.36)
            aligned = in_window & feet_hit.all(-1)
            if tick > 0:
                # Advance swing phase
                in_swing = active_now & ~bad_tick & (mode != MODE_DS_STOP)
                t1_cur = queue_dur[:, 0].clamp_min(G1_STEP_T_MIN)
                phi = torch.where(in_swing, phi + (dt / t1_cur), phi)
                td_reached = in_swing & (phi >= 1.0 - 1.0e-6)
                step_count = step_count + td_reached.long()

                # Adjacent touchdown yaw oscillation penalty
                landed_yaw = torch.where(mode == MODE_LEFT_SWING, psi_l, psi_r)
                yaw_delta = _wrap_angle(landed_yaw - last_td_yaw)
                osc = (has_prev_td & (yaw_delta * last_td_yaw_step < 0.0)).float() * torch.minimum(
                    yaw_delta.abs(), last_td_yaw_step.abs()
                )
                r_yaw_osc = torch.where(td_reached, -0.2 * osc, zeros_b)
                components["yaw_oscillation"] = components["yaw_oscillation"] + r_yaw_osc
                buf_rewards[last_write_idx, env_arange] = buf_rewards[
                    last_write_idx, env_arange
                ] + torch.where(has_decision & (~done), r_yaw_osc, zeros_b)
                last_td_yaw_step = torch.where(td_reached, yaw_delta, last_td_yaw_step)
                last_td_yaw = torch.where(td_reached, landed_yaw, last_td_yaw)
                has_prev_td = has_prev_td | td_reached

                # A closing step returns to DS. Other touchdowns change the stance immediately.
                closing_stop = td_reached & aligned & (settled | (queue_stop[:, 0] > 0.5))
                switched_mask = td_reached & ~closing_stop

                # If closing stop landed from MODE_LEFT_SWING (stance was Right), align DS-stop frame to F_L
                stop_to_left = closing_stop & (stance_foot == FOOT_RIGHT)
                dx_sl, dy_sl, dyaw_sl = _world_to_local_se2_torch(
                    p_l, psi_l, stance_pos_td, stance_yaw_td
                )
                delta_sl = torch.stack((dx_sl, dy_sl, dyaw_sl), dim=-1)

                mode = torch.where(closing_stop, MODE_DS_STOP, mode)
                phi = torch.where(closing_stop, ones_b, phi)
                queue_len = torch.where(closing_stop, zeros_l, queue_len)
                last_stance_pos_td = torch.where(
                    stop_to_left.unsqueeze(-1), stance_pos_td, last_stance_pos_td
                )
                last_stance_yaw_td = torch.where(stop_to_left, stance_yaw_td, last_stance_yaw_td)
                stance_pos_td = torch.where(stop_to_left.unsqueeze(-1), p_l, stance_pos_td)
                stance_yaw_td = torch.where(stop_to_left, psi_l, stance_yaw_td)
                stance_foot = torch.where(closing_stop, FOOT_LEFT, stance_foot)

                # The nominal 50 ms in the obstacle forecast is below the deploy
                # source's 150 ms dwell threshold and does not pause the phase clock.
                next_swing_mode = torch.where(
                    mode == MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_LEFT_SWING
                )
                new_st_foot = torch.where(next_swing_mode == MODE_LEFT_SWING, FOOT_RIGHT, FOOT_LEFT)
                new_st_pos_true = torch.where(new_st_foot.unsqueeze(-1) == FOOT_LEFT, p_l, p_r)
                new_st_yaw_true = torch.where(new_st_foot == FOOT_LEFT, psi_l, psi_r)

                if use_state_est_dr:
                    td_xy_n = torch.randn((batch, 2), device=device, generator=gen) * 0.012
                    td_yaw_n = torch.randn((batch,), device=device, generator=gen) * 0.030
                    new_st_pos_est = torch.cat(
                        (new_st_pos_true[:, :2] + td_xy_n, new_st_pos_true[:, 2:3]), dim=-1
                    )
                    new_st_yaw_est = _wrap_angle(new_st_yaw_true + td_yaw_n)
                else:
                    new_st_pos_est = new_st_pos_true
                    new_st_yaw_est = new_st_yaw_true

                dx_sw, dy_sw, dyaw_sw = _world_to_local_se2_torch(
                    new_st_pos_est, new_st_yaw_est, stance_pos_td, stance_yaw_td
                )
                delta_sw = torch.stack((dx_sw, dy_sw, dyaw_sw), dim=-1)

                grid_switched_mask = switched_mask | stop_to_left
                step_delta_td = torch.where(
                    switched_mask.unsqueeze(-1),
                    delta_sw,
                    torch.where(stop_to_left.unsqueeze(-1), delta_sl, step_delta_td),
                )

                mode = torch.where(switched_mask, next_swing_mode, mode)
                phi = torch.where(switched_mask, zeros_b, phi)
                last_stance_pos_td = torch.where(
                    switched_mask.unsqueeze(-1), stance_pos_td, last_stance_pos_td
                )
                last_stance_yaw_td = torch.where(switched_mask, stance_yaw_td, last_stance_yaw_td)
                stance_pos_td = torch.where(
                    switched_mask.unsqueeze(-1), new_st_pos_est, stance_pos_td
                )
                stance_yaw_td = torch.where(switched_mask, new_st_yaw_est, stance_yaw_td)
                stance_foot = torch.where(switched_mask, new_st_foot, stance_foot)

                # Shift committed queue by 1 on stance switch so prev_plan_shifted encodes steps[1:5]
                q_pos_sh = torch.cat((queue_pos[:, 1:], queue_pos[:, -1:]), dim=1)
                q_yaw_sh = torch.cat((queue_yaw[:, 1:], queue_yaw[:, -1:]), dim=1)
                q_dur_sh = torch.cat((queue_dur[:, 1:], queue_dur[:, -1:]), dim=1)
                q_stop_sh = torch.cat((queue_stop[:, 1:], queue_stop[:, -1:]), dim=1)
                q_foot_sh = torch.cat((queue_foot[:, 1:], 1 - queue_foot[:, -1:]), dim=1)
                queue_pos = torch.where(switched_mask[:, None, None], q_pos_sh, queue_pos)
                queue_yaw = torch.where(switched_mask[:, None], q_yaw_sh, queue_yaw)
                queue_dur = torch.where(switched_mask[:, None], q_dur_sh, queue_dur)
                queue_stop = torch.where(switched_mask[:, None], q_stop_sh, queue_stop)
                queue_foot = torch.where(switched_mask[:, None], q_foot_sh, queue_foot)
                queue_len = torch.where(switched_mask, (queue_len - 1).clamp_min(0), queue_len)

            # 4c. State-estimation noise DR & batched GPU sensor update
            # A rotating sole after touchdown must not rotate the BEV, intent or observation.
            if use_state_est_dr:
                st_xy_n = torch.randn((batch, 2), device=device, generator=gen) * 0.012
                st_yaw_n = torch.randn((batch,), device=device, generator=gen) * 0.030
                v_com_n = torch.randn((batch, 2), device=device, generator=gen) * 0.055
                xi_dcm_n = torch.randn((batch, 2), device=device, generator=gen) * 0.030
            else:
                st_xy_n = None
                st_yaw_n = None
                v_com_n = None
                xi_dcm_n = None

            rot_odom_delta = _rz_matrix_torch(zeros_b if st_yaw_n is None else st_yaw_n)
            st_pos_for_odom = stance_pos_td
            if st_xy_n is not None:
                st_pos_for_odom = torch.cat(
                    (stance_pos_td[:, :2] + st_xy_n, stance_pos_td[:, 2:3]), dim=-1
                )
            torso_odom_pos = st_pos_for_odom + torch.bmm(
                rot_odom_delta, (torso_pos - stance_pos_td).unsqueeze(-1)
            ).squeeze(-1)
            torso_odom_rot = torch.bmm(rot_odom_delta, torso_rot)

            sensor.update(
                columns,
                t_now,
                dt,
                (torso_pos, torso_rot),
                (torso_odom_pos, torso_odom_rot),
                stance_pos_td,
                stance_yaw_td,
                deltas_xy=step_delta_td[:, :2],
                deltas_yaw=step_delta_td[:, 2],
                switched_mask=grid_switched_mask,
                tick=tick,
            )

            # 4d. Decision triggering & GPU Teacher planning (skipped during warmup ticks)
            if tick >= warmup_ticks:
                ds_exit_trigger = (mode == MODE_DS_STOP) & ~(aligned & (settled | (queue_stop[:, 0] > 0.5)))
                switch_trigger = switched_mask
                dyn_replan_count_step = torch.where(
                    switch_trigger | ds_exit_trigger, zeros_l, dyn_replan_count_step
                )
                swing = torch.where((mode == MODE_LEFT_SWING)[:, None], p_l, p_r)
                base_grid = sensor.get_local_grid()
                local_grid_in[:, :10].copy_(base_grid[:, :10])
                rasterize_dynamic_vel_channels_torch(
                    columns,
                    stance_pos_td,
                    stance_yaw_td,
                    sensor.grid.vis_conf,
                    sensor.grid.occ_low,
                    sensor.grid.occ_body,
                    out_vel=local_grid_in[:, 10:12],
                    speed_thresh_mps=cpa_speed_thresh_mps,
                    vel_norm_mps=EGO_VEL_NORM_MPS,
                    vel_noise_std=float(vel_noise_std) if sensor_dr else 0.0,
                    vel_drop_prob=float(vel_drop_prob) if sensor_dr else 0.0,
                    generator=gen if sensor_dr else None,
                )
                local_grid = local_grid_in
                check_mask = (
                    (mode != MODE_DS_STOP)
                    & ~switched_mask
                    & (phi > 0.0)
                    & (phi <= min(G1_RETARGET_PHI_MAX, 0.60))
                    & (queue_stop[:, 0] < 0.5)
                    & (dyn_replan_count_step < 2)
                    & (t_now - last_intrusion >= 0.10 - 1e-6)
                )
                last_intrusion = torch.where(check_mask, t_now, last_intrusion)
                gap_esdf = _committed_esdf_gap_torch(
                    stance_pos_td,
                    swing,
                    queue_pos,
                    queue_stop,
                    sensor,
                    stance_pos_td,
                    stance_yaw_td,
                )
                esdf_intr = check_mask & (gap_esdf < 0.0) & (
                    (last_clearance >= 0.0) | (gap_esdf < last_clearance - 0.05)
                )
                if cpa_midstep_trigger:
                    gap_cpa, gap0_cpa = _dynamic_clearance_torch(
                        stance_pos_td,
                        swing,
                        queue_pos,
                        queue_dur,
                        queue_stop,
                        queue_len,
                        phi,
                        columns,
                        sigma_v=cpa_sigma_v,
                        speed_thresh=cpa_speed_thresh_mps,
                        return_step0=True,
                    )
                    cpa_base = (
                        (mode != MODE_DS_STOP)
                        & ~switched_mask
                        & (phi > 0.0)
                        & (queue_stop[:, 0] < 0.5)
                        & (gap_cpa < 0.0)
                        & (
                            (last_cpa_clearance >= 0.0)
                            | (gap_cpa < last_cpa_clearance - 0.05)
                        )
                        & (t_now - last_cpa_time >= 0.08 - 1e-6)
                    )
                    is_hard_cpa = (gap0_cpa < -_PLAN_MARGIN) | (
                        (last_cpa_clearance < 0.0)
                        & (gap0_cpa < 0.0)
                        & (gap_cpa < last_cpa_clearance - 0.10)
                    )
                    cpa_soft = (phi < 0.55) & (dyn_replan_count_step < 1)
                    cpa_hard = (
                        is_hard_cpa
                        & (phi < min(G1_RETARGET_PHI_MAX, 0.62))
                        & (dyn_replan_count_step < 2)
                    )
                    cpa_intr = cpa_base & (cpa_soft | cpa_hard)
                    last_cpa_time = torch.where(cpa_intr, t_now, last_cpa_time)
                    mid_step_trigger = cpa_intr | esdf_intr
                else:
                    cpa_intr = torch.zeros_like(esdf_intr)
                    mid_step_trigger = esdf_intr
                dyn_replan_count_step = dyn_replan_count_step + mid_step_trigger.long()
                cpa_midstep_decisions = cpa_midstep_decisions + (
                    cpa_intr & active_now & ~bad_tick & (write_idx < t_cap)
                ).long()
                esdf_midstep_decisions = esdf_midstep_decisions + (
                    esdf_intr & ~cpa_intr & active_now & ~bad_tick & (write_idx < t_cap)
                ).long()

                need_plan = (
                    (ds_exit_trigger | switch_trigger | mid_step_trigger)
                    & active_now
                    & ~bad_tick
                    & (write_idx < t_cap)
                )
                s_cursor = torch.where(need_plan, projected_s, s_cursor)
                first_swing_mask = ds_exit_trigger & need_plan
                # Only pre-lock intrusions generate actor events. Keep the PPO mask schema.
                u1_locked_mask = torch.zeros_like(need_plan)

                # Build obs_state (34-D or 40-D) matching ego_imitation.py & hybrid_planner.py
                is_ds_obs = mode == MODE_DS_STOP
                is_l_sw_obs = mode == MODE_LEFT_SWING
                nom_lat = torch.where(
                    is_l_sw_obs,
                    torch.full_like(psi_l, G1_NOMINAL_STANCE_WIDTH),
                    torch.full_like(psi_l, -G1_NOMINAL_STANCE_WIDTH),
                )
                p_st_obs, psi_st_obs = stance_pos_td, stance_yaw_td
                p_nom_u1, psi_nom_u1 = _local_to_world_se2_torch(
                    zeros_b, nom_lat, zeros_b, p_st_obs, psi_st_obs
                )
                p1_for_obs = torch.where(
                    is_ds_obs.unsqueeze(-1),
                    p_r,
                    torch.where(switch_trigger.unsqueeze(-1), p_nom_u1, queue_pos[:, 0]),
                )
                psi1_for_obs = torch.where(
                    is_ds_obs,
                    psi_r,
                    torch.where(switch_trigger, psi_nom_u1, queue_yaw[:, 0]),
                )
                p0_for_obs = stance_pos_td
                t1_for_obs = torch.where(
                    is_ds_obs,
                    zeros_b,
                    torch.where((queue_len > 0), queue_dur[:, 0], torch.full_like(psi_l, 0.42)),
                )

                p_l_obs = torch.where(is_l_sw_obs[:, None], p_l, stance_pos_td)
                p_r_obs = torch.where(is_l_sw_obs[:, None], stance_pos_td, p_r)
                psi_l_obs = torch.where(is_l_sw_obs, psi_l, stance_yaw_td)
                psi_r_obs = torch.where(is_l_sw_obs, stance_yaw_td, psi_r)

                obs_state = build_sampler_obs_state_torch(
                    mode=mode,
                    phi=phi,
                    t1_dur=t1_for_obs,
                    p0_w=p0_for_obs,
                    p1_w=p1_for_obs,
                    psi1_w=psi1_for_obs,
                    p_l=p_l_obs,
                    psi_l=psi_l_obs,
                    p_r=p_r_obs,
                    psi_r=psi_r_obs,
                    p_pel_loc=state[:, 0:3],
                    q_pel_w=state[:, 3:7],
                    v_pel_w=state[:, 36:39],
                    ang_vel_b=state[:, 39:42],
                    v_l=v_l,
                    v_r=v_r,
                    xi_contact=xi_contact if use_contact_xi else None,
                    use_contact_xi=use_contact_xi,
                )
                if use_state_est_dr and v_com_n is not None and xi_dcm_n is not None:
                    obs_state = obs_state.clone()
                    obs_state[:, 24:26] = obs_state[:, 24:26] + v_com_n
                    obs_state[:, 26:28] = obs_state[:, 26:28] + xi_dcm_n

                local_ref_path = slice_ref_path_5d_torch(
                    path_xy,
                    path_psi,
                    path_s,
                    path_len,
                    stance_pos_td[:, :2],
                    stance_yaw_td,
                    s_cursor,
                    is_terminal=is_terminal,
                    lookahead_m=EGO_PATH_LOOKAHEAD_M,
                )

                # step_delta: left_to_right for DS-exit, stance delta for switch, 0 for mid-step replan
                dx_lr, dy_lr, dyaw_lr = _world_to_local_se2_torch(
                    p_r, psi_r, stance_pos_td, stance_yaw_td
                )
                left_to_right = torch.stack((dx_lr, dy_lr, dyaw_lr), dim=-1)
                step_delta_in = torch.where(
                    first_swing_mask.unsqueeze(-1),
                    left_to_right,
                    torch.where(
                        switch_trigger.unsqueeze(-1),
                        step_delta_td,
                        torch.zeros_like(step_delta_td),
                    ),
                )

                expected_swing_cur = torch.where(mode == MODE_LEFT_SWING, FOOT_LEFT, FOOT_RIGHT)
                prev_plan_raw = _encode_plan_history_torch(
                    queue_pos,
                    queue_yaw,
                    queue_dur,
                    queue_stop,
                    queue_foot,
                    queue_len,
                    stance_pos_td,
                    stance_yaw_td,
                    expected_swing_cur,
                )
                prev_plan_in = torch.where(
                    first_swing_mask.unsqueeze(-1),
                    torch.zeros_like(prev_plan_raw),
                    prev_plan_raw,
                )

                # Reject an invalid decision before it can enter the recurrent PPO buffer.
                bad_input = ~(
                    _finite_rows(local_grid)
                    & _finite_rows(obs_state)
                    & _finite_rows(local_ref_path)
                    & _finite_rows(step_delta_in)
                    & _finite_rows(prev_plan_in)
                )
                bad_tick |= need_plan & bad_input

                # Run batched zero-sync EgoFootstepSamplerNet + hybrid action sampler
                raw_chosen, h_next, first_swing_logit, chosen_first_foot = forward_ego_step_torch(
                    teacher,
                    _zero_rows(local_grid, bad_input),
                    _zero_rows(obs_state, bad_input),
                    _zero_rows(local_ref_path, bad_input),
                    _zero_rows(step_delta_in, bad_input),
                    _zero_rows(prev_plan_in, bad_input),
                    h,
                    first_swing_mask,
                    generator=gen,
                    sample_first_foot=True,
                    check_ds_exit=True,
                )
                sampled = sample_ego_action_torch(
                    raw_chosen,
                    first_swing_logit,
                    first_swing_mask,
                    u1_locked_mask,
                    first_foot=chosen_first_foot,
                    geometric_stops=True,
                    active_stop_1=queue_stop[:, 0],
                    generator=gen,
                    include_tanh_jacobian=include_tanh_jacobian,
                )

                act_mode = sampled["mode"]  # (B,) int64 in {0, 1, 2}
                act_latent = sampled["latent"]  # (B, 6, 4)
                act_stops = sampled["stops"]  # Raw Bernoulli proposals, retained for PPO replay
                act_first_foot = sampled["first_foot"]  # (B,) int64 in {0, 1}
                act_log_prob = sampled["log_prob"]  # (B,)
                bad_sample = ~(
                    _finite_rows(act_latent)
                    & _finite_rows(act_stops)
                    & _finite_rows(h_next)
                    & torch.isfinite(act_log_prob)
                )
                bad_tick |= need_plan & bad_sample
                need_plan &= ~bad_tick
                first_swing_mask &= need_plan
                # Even masked rows take part in the batched ESDF lookups below.
                act_latent = _zero_rows(act_latent, bad_sample)
                act_stops = _zero_rows(act_stops, bad_sample)

                # Effective swing mode & stance frame for the planned sequence
                ds_go = first_swing_mask.clone()
                ds_go_left = ds_go & (act_first_foot == 1)

                eff_mode = torch.where(
                    ds_go,
                    torch.where(act_first_foot == 1, MODE_LEFT_SWING, MODE_RIGHT_SWING),
                    mode,
                )
                plan_st_foot = torch.where(
                    ds_go,
                    torch.where(act_first_foot == 1, FOOT_RIGHT, FOOT_LEFT),
                    stance_foot,
                )
                plan_st_pos = torch.where(
                    ds_go_left.unsqueeze(-1),
                    p_r,
                    stance_pos_td,
                )
                plan_st_yaw = torch.where(
                    ds_go_left,
                    psi_r,
                    stance_yaw_td,
                )
                phi_eff = torch.where(ds_go | switch_trigger, zeros_b, phi)

                # Decode & project K=6 steps on GPU (no QP)
                sign_sched = compute_swing_sign_schedule_torch(
                    eff_mode, act_first_foot == 1, horizon_steps=EGO_HORIZON
                )
                phys_raw = _pretanh_to_physical_nosync(
                    act_latent, sign_sched, cont_mid_t, cont_half_t
                )
                dx_p, dy_p, dpsi_p = project_steps_kinematics_torch(
                    phys_raw[..., 0], phys_raw[..., 1], phys_raw[..., 2], sign_sched
                )
                t_p = quantize_step_duration_torch(phys_raw[..., 3])
                plan_swing = torch.where((eff_mode == MODE_LEFT_SWING)[:, None], p_l, p_r)
                sw_local = _rot2d_inv_xy(plan_st_yaw.cos(), plan_st_yaw.sin(),
                                         plan_swing[:, :2] - plan_st_pos[:, :2])
                dt_rem = (1 - phi_eff) * queue_dur[:, 0]
                dx_p[:, 0], dy_p[:, 0], dpsi_p[:, 0] = _retarget_u1(
                    dx_p[:, 0], dy_p[:, 0], dpsi_p[:, 0], sign_sched[:, 0],
                    sw_local, dt_rem, mid_step_trigger,
                )

                # Chain the six targets in world coordinates, preserving the active swing clock.
                pos_list: list[torch.Tensor] = []
                yaw_list: list[torch.Tensor] = []
                dur_list: list[torch.Tensor] = []
                foot_list: list[torch.Tensor] = []

                ref_p = plan_st_pos
                ref_y = plan_st_yaw
                cur_foot = 1 - plan_st_foot
                for k in range(EGO_HORIZON):
                    cand_p, cand_y = _local_to_world_se2_torch(
                        dx_p[:, k], dy_p[:, k], dpsi_p[:, k], ref_p, ref_y
                    )
                    duration = t_p[:, k]
                    if k == 0:
                        duration = torch.where(mid_step_trigger, queue_dur[:, 0], duration)
                    pos_list.append(cand_p)
                    yaw_list.append(cand_y)
                    dur_list.append(duration)
                    foot_list.append(cur_foot)
                    ref_p, ref_y = cand_p, cand_y
                    cur_foot = 1 - cur_foot

                new_queue_pos = torch.stack(pos_list, dim=1)
                new_queue_yaw = torch.stack(yaw_list, dim=1)
                new_queue_dur = torch.stack(dur_list, dim=1)
                new_queue_foot = torch.stack(foot_list, dim=1)

                term_visible = is_terminal & (local_ref_path[:, -1, 4] > 0.5)
                stops_eff, r_terminal_plan = _terminal_plan(
                    plan_st_pos, plan_st_yaw, new_queue_pos, new_queue_yaw, new_queue_foot,
                    target_slots, path_psi_end, term_visible & need_plan, act_stops,
                    best_scores=best_plan_scores,
                )

                # Soft penalty for raw unprojected kinematic overshoot (anti-crossover / ellipsoid)
                stop_i_p = (stops_eff > 0.5).to(dtype=torch.int64)
                prior_stop_p = (stop_i_p.cumsum(dim=-1) - stop_i_p) > 0
                kin_mask = ~prior_stop_p
                kin_mask = kin_mask & (
                    ~(u1_locked_mask.unsqueeze(-1) & (k_arange.unsqueeze(0) == 0))
                )
                overshoot_k = torch.sqrt(
                    (phys_raw[..., 0] - dx_p).square()
                    + (phys_raw[..., 1] - dy_p).square()
                    + (0.5 * (phys_raw[..., 2] - dpsi_p)).square()
                    + 1.0e-12
                )
                # Subtract tiny sqrt(1e-12) floor where overshoot is zero
                overshoot_k = (overshoot_k - 1.0e-6).clamp_min(0.0)
                r_kin_over = -float(w_kinematic_overshoot) * (overshoot_k * kin_mask.float()).sum(
                    dim=-1
                )
                if w_crossover_margin > 0.0:
                    xov_def = (
                        ((float(crossover_margin_thresh_m) - sign_sched * dy_p).clamp_min(0.0) / 0.05)
                        .clamp_max(2.5)
                        .square()
                    )
                    r_xov_plan = -float(w_crossover_margin) * (
                        xov_def * horizon_weights.unsqueeze(0) * kin_mask.float()
                    ).mean(dim=-1)
                else:
                    r_xov_plan = zeros_b

                # Privileged 32-D critic state & asymmetric value prediction
                priv_state = _build_priv_state_torch(
                    state,
                    plan_st_pos,
                    plan_st_yaw,
                    columns,
                    geo_remaining / normalizer,
                    downhill,
                )
                val_pred = critic(h_next, priv_state)

                # Decision-time shaping rewards:
                # 1. Analytic dual-envelope clearance penalty (exact dynamic cylinders + Dual ESDF)
                #    Evaluated BEFORE any DS-left grid roll so we reuse cached ESDFs & keep
                #    local_grid strictly pre-shift for buf_local_grid!
                if w_clearance > 0.0:
                    if plan_foot_buffer_m > 0.0:
                        clr_pen = _plan_dual_envelope_penalty_torch(
                            plan_st_pos,
                            plan_st_yaw,
                            new_queue_pos,
                            new_queue_dur,
                            stops_eff,
                            phi_eff,
                            u1_locked_mask,
                            ~need_plan,
                            columns,
                            sensor,
                            stance_pos_td,
                            stance_yaw_td,
                            horizon_weights,
                            k_arange,
                            plan_swing,
                            plan_foot_buffer_m=plan_foot_buffer_m,
                        )
                    else:
                        clr_pen = _plan_dual_envelope_penalty_torch(
                            plan_st_pos,
                            plan_st_yaw,
                            new_queue_pos,
                            new_queue_dur,
                            stops_eff,
                            phi_eff,
                            u1_locked_mask,
                            ~need_plan,
                            columns,
                            sensor,
                            stance_pos_td,
                            stance_yaw_td,
                            horizon_weights,
                            k_arange,
                            plan_swing,
                        )
                    plan_viol_decisions = plan_viol_decisions + (need_plan & (clr_pen > 0.0)).long()
                    if plan_rate_normalize:
                        step_dt0 = (
                            (1.0 - phi_eff.clamp(0.0, 1.0)) * new_queue_dur[:, 0]
                        ).clamp_min(0.05)
                        step_disp0 = torch.hypot(
                            dx_p[:, 0], dy_p[:, 0] - sign_sched[:, 0] * G1_NOMINAL_STANCE_WIDTH
                        )
                        rate_scale = (0.5 * (step_dt0 / 0.42 + step_disp0 / 0.25)).clamp(0.75, 1.80)
                        clr_pen_eff = clr_pen * rate_scale
                    else:
                        clr_pen_eff = clr_pen
                    r_clr_plan = -float(w_clearance) * clr_pen_eff
                    if w_near_obs_stride > 0.0:
                        step_reach0 = torch.hypot(
                            dx_p[:, 0], dy_p[:, 0] - sign_sched[:, 0] * G1_NOMINAL_STANCE_WIDTH
                        )
                        r_clr_plan = r_clr_plan - (
                            float(w_near_obs_stride)
                            * (step_reach0 - 0.28).clamp_min(0.0)
                            * (clr_pen > 0.0).float()
                        )
                else:
                    r_clr_plan = zeros_b

                # 2. Batched GPU LandabilityHead shaping
                if landability is not None and w_landability > 0.0:
                    core_u1 = _anchor_landability_obs_core_nosync(
                        obs_state, mode, act_first_foot == 1, new_queue_dur[:, 0]
                    )
                    base_59 = pack_base_state(core_u1, state[:, 7:19], state[:, 42:54], xi_contact)
                    dx1_q, dy1_q, dpsi1_q = _world_to_local_se2_torch(
                        new_queue_pos[:, 0], new_queue_yaw[:, 0], plan_st_pos, plan_st_yaw
                    )
                    u2_q = torch.stack(
                        (dx_p[:, 1], dy_p[:, 1], torch.cos(dpsi_p[:, 1]), torch.sin(dpsi_p[:, 1])),
                        dim=-1,
                    )
                    has_u2_q = (stops_eff[:, 0] < 0.5).float()
                    query_12 = build_step_query(
                        dx1_q,
                        dy1_q,
                        dpsi_1=dpsi1_q,
                        T_1=new_queue_dur[:, 0].clamp(G1_STEP_T_MIN, G1_STEP_T_MAX),
                        stop_1=stops_eff[:, 0],
                        u2=u2_q,
                        stop_2=stops_eff[:, 1],
                        has_u2=has_u2_q,
                        device=device,
                    )
                    land_out = landability(
                        torch.cat((base_59, query_12), dim=-1), apply_xi_aug=False
                    )
                    land_active = need_plan
                    r_land = torch.where(
                        land_active,
                        float(w_landability) * (land_out.feasible_prob - 0.5 * land_out.p_fall),
                        zeros_b,
                    )
                else:
                    r_land = zeros_b

                # 3. Optional batched GPU WorldModel rollout shaping (skipped when w_wm == 0.0)
                if w_wm > 0.0 and world is not None:
                    wm_score = _shape_with_world_model_gpu(
                        world,
                        env,
                        state,
                        obs_policy,
                        prev_actions,
                        eff_mode,
                        phi_eff,
                        plan_st_pos,
                        plan_st_yaw,
                        dx_p,
                        dy_p,
                        dpsi_p,
                        new_queue_dur,
                        stops_eff,
                        new_queue_pos,
                        new_queue_yaw,
                        ankle_poses,
                    )
                    wm_active = need_plan
                    r_wm = torch.where(wm_active, float(w_wm) * wm_score, zeros_b)
                else:
                    r_wm = zeros_b

                # One positive feasibility payment per remaining step. Replans and
                # the final touchdown's unused next plan can still incur penalties.
                extra_plan = term_visible & (mid_step_trigger | (step_count >= steps_i))
                r_land = torch.where(extra_plan, r_land.clamp_max(0.0), r_land)
                r_wm = torch.where(extra_plan, r_wm.clamp_max(0.0), r_wm)
                dec_shaping = r_clr_plan + r_kin_over + r_xov_plan + r_land + r_wm + r_terminal_plan
                bad_tick |= need_plan & ~(
                    _finite_rows(priv_state)
                    & torch.isfinite(val_pred)
                    & torch.isfinite(dec_shaping)
                )
                need_plan &= ~bad_tick
                ds_go &= need_plan
                ds_go_left &= need_plan
                r_clr_plan = torch.where(need_plan, r_clr_plan, zeros_b)
                r_kin_over = torch.where(need_plan, r_kin_over, zeros_b)
                r_xov_plan = torch.where(need_plan, r_xov_plan, zeros_b)
                r_land = torch.where(need_plan, r_land, zeros_b)
                r_wm = torch.where(need_plan, r_wm, zeros_b)
                components["terminal_plan"] += torch.where(need_plan, r_terminal_plan, zeros_b)
                components["clearance_plan"] = components["clearance_plan"] + r_clr_plan
                components["kinematic_overshoot"] = components["kinematic_overshoot"] + r_kin_over
                components["crossover_margin"] = components["crossover_margin"] + r_xov_plan
                components["landability"] = components["landability"] + r_land
                components["wm"] = components["wm"] + r_wm

                # Scatter decision record into compact (T_max, B) GPU rollout buffers (zero-sync!)
                slot = write_idx.clamp(max=t_cap - 1)
                m_1 = need_plan
                m_2 = m_1.unsqueeze(-1)
                m_3 = m_1[:, None, None]
                m_4 = m_1[:, None, None, None]

                buf_local_grid[slot, env_arange] = torch.where(
                    m_4, local_grid, buf_local_grid[slot, env_arange]
                )
                buf_obs_state[slot, env_arange] = torch.where(
                    m_2, obs_state, buf_obs_state[slot, env_arange]
                )
                buf_local_ref_path[slot, env_arange] = torch.where(
                    m_3, local_ref_path, buf_local_ref_path[slot, env_arange]
                )
                buf_step_delta[slot, env_arange] = torch.where(
                    m_2, step_delta_in, buf_step_delta[slot, env_arange]
                )
                buf_prev_plan[slot, env_arange] = torch.where(
                    m_2, prev_plan_in, buf_prev_plan[slot, env_arange]
                )
                buf_priv_state[slot, env_arange] = torch.where(
                    m_2, priv_state, buf_priv_state[slot, env_arange]
                )
                buf_mode[slot, env_arange] = torch.where(m_1, act_mode, buf_mode[slot, env_arange])
                buf_latent[slot, env_arange] = torch.where(
                    m_3, act_latent, buf_latent[slot, env_arange]
                )
                buf_stops[slot, env_arange] = torch.where(
                    m_2, act_stops, buf_stops[slot, env_arange]
                )
                buf_executed_stops[slot, env_arange] = torch.where(
                    m_2, stops_eff, buf_executed_stops[slot, env_arange]
                )
                buf_first_foot[slot, env_arange] = torch.where(
                    m_1, act_first_foot, buf_first_foot[slot, env_arange]
                )
                buf_valid_mask[slot, env_arange] = buf_valid_mask[slot, env_arange] | m_1
                buf_u1_locked_mask[slot, env_arange] = torch.where(
                    m_1, u1_locked_mask, buf_u1_locked_mask[slot, env_arange]
                )
                buf_first_swing_mask[slot, env_arange] = torch.where(
                    m_1, first_swing_mask, buf_first_swing_mask[slot, env_arange]
                )
                buf_old_log_prob[slot, env_arange] = torch.where(
                    m_1, act_log_prob, buf_old_log_prob[slot, env_arange]
                )
                buf_old_value[slot, env_arange] = torch.where(
                    m_1, val_pred, buf_old_value[slot, env_arange]
                )
                buf_rewards[slot, env_arange] = torch.where(
                    m_1, dec_shaping, buf_rewards[slot, env_arange]
                )

                # Roll sensor grid onto F_R AFTER saving pre-shift local_grid into buf_local_grid
                sensor.grid.roll_on_stance_switch_torch(
                    left_to_right[:, :2], left_to_right[:, 2], ds_go_left
                )
                last_stance_pos_td = torch.where(ds_go_left.unsqueeze(-1), p_l, last_stance_pos_td)
                last_stance_yaw_td = torch.where(ds_go_left, psi_l, last_stance_yaw_td)
                stance_pos_td = torch.where(ds_go.unsqueeze(-1), plan_st_pos, stance_pos_td)
                stance_yaw_td = torch.where(ds_go, plan_st_yaw, stance_yaw_td)
                stance_foot = torch.where(ds_go, plan_st_foot, stance_foot)

                last_write_idx = torch.where(need_plan, slot, last_write_idx)
                has_decision = has_decision | need_plan
                write_idx = write_idx + need_plan.long()
                within_step_decisions = (
                    within_step_decisions + (need_plan & mid_step_trigger).long()
                )
                vel_mag = local_grid[:, 10:12].abs().amax(dim=1)
                vel_nz = vel_mag > 0.0
                vel_nz_cnt = vel_nz.float().sum(dim=(1, 2))
                vel_env_nz_decisions = vel_env_nz_decisions + (need_plan & (vel_nz_cnt > 0.0)).long()
                vel_cell_nz_sum = vel_cell_nz_sum + torch.where(
                    need_plan, vel_nz_cnt / float(64 * 64), zeros_b
                )
                vel_abs_nz_sum = vel_abs_nz_sum + torch.where(
                    need_plan, vel_mag.sum(dim=(1, 2)), zeros_b
                )
                vel_cnt_nz_sum = vel_cnt_nz_sum + torch.where(need_plan, vel_nz_cnt, zeros_b)

                # Commit new plan into gait state & step queue where need_plan
                commit_walk = need_plan
                queue_pos = torch.where(commit_walk[:, None, None], new_queue_pos, queue_pos)
                queue_yaw = torch.where(commit_walk[:, None], new_queue_yaw, queue_yaw)
                queue_dur = torch.where(commit_walk[:, None], new_queue_dur, queue_dur)
                queue_stop = torch.where(commit_walk[:, None], stops_eff, queue_stop)
                queue_foot = torch.where(commit_walk[:, None], new_queue_foot, queue_foot)
                queue_len = torch.where(commit_walk, full_len_6, queue_len)
                mode = torch.where(commit_walk, eff_mode, mode)
                phi = torch.where(ds_go, zeros_b, phi)

                # Hysteresis relative to the new committed trajectory in current F_stance_td.
                swing = torch.where((mode == MODE_LEFT_SWING)[:, None], p_l, p_r)
                committed_gap = _committed_esdf_gap_torch(
                    stance_pos_td,
                    swing,
                    queue_pos,
                    queue_stop,
                    sensor,
                    stance_pos_td,
                    stance_yaw_td,
                )
                last_clearance = torch.where(commit_walk, committed_gap, last_clearance)
                last_intrusion = torch.where(commit_walk, t_now, last_intrusion)
                if cpa_midstep_trigger:
                    committed_cpa_gap = _dynamic_clearance_torch(
                        stance_pos_td,
                        swing,
                        queue_pos,
                        queue_dur,
                        queue_stop,
                        queue_len,
                        phi,
                        columns,
                        sigma_v=cpa_sigma_v,
                        speed_thresh=cpa_speed_thresh_mps,
                        return_step0=False,
                    )
                    last_cpa_clearance = torch.where(
                        commit_walk, committed_cpa_gap, last_cpa_clearance
                    )
                    last_cpa_time = torch.where(commit_walk, t_now, last_cpa_time)
                h = torch.where(need_plan.unsqueeze(-1), h_next, h)

            # 4e. Encode canonical 17-D g_step on GPU & execute frozen low-level policy
            is_ds_cmd = (mode == MODE_DS_STOP) | done
            eff_g_mode = torch.where(is_ds_cmd, MODE_DS_STOP, mode)
            g_p0 = torch.where(is_ds_cmd.unsqueeze(-1), p_l, stance_pos_td)
            g_psi0 = torch.where(is_ds_cmd, psi_l, stance_yaw_td)
            g_p1 = torch.where(is_ds_cmd.unsqueeze(-1), p_r, queue_pos[:, 0])
            g_psi1 = torch.where(is_ds_cmd, psi_r, queue_yaw[:, 0])
            g_phi = torch.where(is_ds_cmd, ones_b, phi.clamp(0.0, 1.0))
            g_t1 = queue_dur[:, 0].clamp_min(G1_STEP_T_MIN)
            g_t_rem = torch.where(is_ds_cmd, zeros_b, ((1.0 - g_phi) * g_t1).clamp_min(0.0))

            targets_t = FootstepStepTargets(
                mode=eff_g_mode,
                p0_w=g_p0,
                psi0_w=g_psi0,
                p1_w=g_p1,
                psi1_w=g_psi1,
                phi=g_phi,
                t_rem=g_t_rem,
                p2_w=queue_pos[:, 1],
                psi2_w=queue_yaw[:, 1],
                stop_flag_2=queue_stop[:, 1],
                t2_dur=queue_dur[:, 1].clamp_min(G1_STEP_T_MIN),
            )
            g_step = build_footstep_goal_tensor(state, targets_t, ankle_poses=ankle_poses)
            bad_tick |= ~_finite_rows(g_step)
            actions = policy(obs_policy, _zero_rows(g_step, done | bad_tick))
            bad_tick |= ~_finite_rows(actions)
            inactive = done | bad_tick
            actions = _zero_rows(actions, inactive)

            # 4f. Advance dynamic cylinders, move mocap geoms, & step MuJoCo Warp physics
            # Remove obstacles from parked worlds, including cylinders moving past spawn.
            columns.masked_fill_(inactive[:, None, None], 0.0)
            _advance_cylinders_nosync(columns, dt, cyl_low_xy, cyl_high_xy)
            _move_cylinder_slots_nosync(env, mocap_ids_t, columns)
            obs_policy = _step_physics_nosync(env, actions, inactive, env_ids=env_arange)

            if contact_obstacles is None:
                contacts = _contact_obstacles_nosync(env.sim, geom_min, geom_max, batch)
            else:
                contacts = contact_obstacles(env.sim, geom_ids_t, batch)

            next_state = sio.read()
            next_pose = robot.data.body_link_pose_w
            next_vel = robot.data.body_link_vel_w
            bad_tick |= ~(
                _finite_rows(next_state)
                & _finite_rows(env.sim.data.qacc[:])
                & _finite_rows(env.sim.data.qacc_warmstart[:])
                & _finite_rows(next_pose)
                & _finite_rows(next_vel)
                & _finite_rows(obs_policy)
                & torch.isfinite(contacts)
            )
            # Select finite data BEFORE geometry and rewards. NaN * 0 is still NaN.
            inactive = done | bad_tick
            next_state = torch.where(inactive[:, None], rest_state, next_state)
            next_pose = torch.where(inactive[:, None, None], reset_pose, next_pose)

            # 4g. Full-GPU physical rewards & termination
            in_contact = contacts > 0.0

            # Physical fall detection (height, tilt, undesirable body contact)
            root_z = next_state[:, 2]
            bad_height = (root_z < 0.50) | (root_z > 1.05)
            bad_tilt = _projected_gravity_torch(next_state[:, 3:7])[:, 2] > -0.35
            z_bodies = next_pose[:, undesirable_body_ids, 2] - env_floor_z
            if rough_amp is not None:
                z_bodies = z_bodies - rough_amp
            bad_contact = (z_bodies < 0.12).any(dim=-1)
            env_done = bad_height | bad_tilt | bad_contact

            next_heading = _heading_yaw_from_quat_torch(next_state[:, 3:7])
            geo_remaining, downhill = _geo_features(
                *field, next_state[:, :2], next_heading, path_psi_end, spatial_weight
            )
            # Dual-height physical clearances (foot vs all obstacles, upper body vs tall)
            pos_l_next = next_pose[:, left_ankle_idx, :3] - env_origins
            quat_l_next = next_pose[:, left_ankle_idx, 3:]
            pos_r_next = next_pose[:, right_ankle_idx, :3] - env_origins
            quat_r_next = next_pose[:, right_ankle_idx, 3:]
            p_l_next, _, _, yaw_l = sole_center_and_heading_from_ankle(pos_l_next, quat_l_next)
            p_r_next, _, _, yaw_r = sole_center_and_heading_from_ankle(pos_r_next, quat_r_next)
            foot_xy, foot_yaw, feet_hit = _foot_errors(
                torch.stack((p_l_next, p_r_next), 1), torch.stack((yaw_l, yaw_r), 1),
                target_slots, path_psi_end,
            )
            next_potential = _potential(geo_remaining, foot_xy, foot_yaw, is_terminal)
            delta_psi = potential - next_potential
            potential = next_potential
            active_finite_pre = active_now & ~bad_tick
            delta_hwm = (best_potential - next_potential).clamp_min(0.0)
            best_potential = torch.where(
                active_finite_pre,
                torch.minimum(best_potential, next_potential),
                best_potential,
            )
            projected_s, e_lat, e_psi, _ = project_se2_cursor_torch(
                (p_l_next[:, :2] + p_r_next[:, :2]) * 0.5,
                yaw_l + 0.5 * _wrap_angle(yaw_r - yaw_l),
                path_xy,
                path_psi,
                path_s,
                path_len,
                s_cursor,
                search_ahead_m=1.8,
            )
            body_clr, foot_clr, swing_arc_clr = _physical_clearances(
                columns, next_state, p_l_next, p_r_next, eff_g_mode, queue_pos[:, 0]
            )
            leg_clr = torch.minimum(foot_clr, swing_arc_clr)
            g_clr = (torch.minimum(leg_clr, body_clr) / 0.25).clamp(0.0, 1.0)
            goal_reached, r_goal_bonus = _goal_reached_and_bonus(
                mode, is_terminal & ~env_done, foot_xy, feet_hit,
                remaining_steps=steps_i - step_count, step_credit=step_credit,
            )
            r_progress = _progress_reward(
                delta_psi,
                foot_xy,
                is_terminal,
                dt,
                speed_cap_mps=progress_speed_cap_mps,
                delta_hwm=delta_hwm if use_hwm_progress else None,
            ) * (~env_done)
            r_track = -0.30 * dt * g_clr * (~is_terminal | (s_end - projected_s > 1.5)) * (1.0 - e_lat / 0.6).clamp_min(0.0) * (1.0 - e_psi.cos())
            stalled = (
                (delta_psi < float(hesitation_speed_thresh_mps) * dt)
                & ~goal_reached
                & (tick >= warmup_ticks)
            )
            r_hesitation = -float(w_hesitation) * dt * stalled.float()
            if w_stall_window > 0.0:
                improved_stall = (hwm_stall_ref - next_potential) >= 0.015
                hwm_stall_ref = torch.where(
                    active_finite_pre & improved_stall, next_potential, hwm_stall_ref
                )
                ticks_no_hwm = torch.where(
                    (tick < warmup_ticks) | goal_reached | improved_stall | ~active_finite_pre,
                    zeros_l,
                    ticks_no_hwm + 1,
                )
                window_stalled = (
                    (ticks_no_hwm >= stall_window_ticks)
                    & ~goal_reached
                    & (tick >= warmup_ticks)
                )
                r_hesitation = r_hesitation - float(w_stall_window) * dt * window_stalled.float()
            r_clr_phys = -dt * (
                float(w_clr_phys_body) * (0.12 - body_clr).clamp_min(0.0)
                + float(w_clr_phys_leg) * (float(clr_phys_leg_thresh_m) - leg_clr).clamp_min(0.0)
            )
            r_contact = -float(w_contact) * in_contact.float()
            if w_crossover_margin > 0.0:
                mid_yaw_next = yaw_l + 0.5 * _wrap_angle(yaw_r - yaw_l)
                lat_sep_exec = mid_yaw_next.cos() * (p_l_next[:, 1] - p_r_next[:, 1]) - mid_yaw_next.sin() * (
                    p_l_next[:, 0] - p_r_next[:, 0]
                )
                r_xov_exec = (
                    -dt
                    * float(w_crossover_margin)
                    * (mode != MODE_DS_STOP).float()
                    * (((float(crossover_margin_thresh_m) - lat_sep_exec).clamp_min(0.0) / 0.05).clamp_max(2.5).square())
                )
            else:
                r_xov_exec = zeros_b
            tick_reward = (
                r_progress + r_track + r_hesitation + r_clr_phys + r_contact + r_xov_exec + r_goal_bonus
            )
            bad_tick |= ~torch.isfinite(tick_reward)
            valid_tick = active_now & ~bad_tick
            nonfinite |= active_now & bad_tick
            env_done |= bad_tick
            goal_reached &= valid_tick
            new_done = env_done | goal_reached | (step_count >= steps_i)
            contact_ticks = contact_ticks + (in_contact & valid_tick).long()
            ever_contact = ever_contact | (in_contact & valid_tick)

            # A numerical failure ends the last valid decision once, with the usual
            # fall penalty. Previously completed worlds retain their original result.
            r_progress = torch.where(valid_tick, r_progress, zeros_b)
            r_track = torch.where(valid_tick, r_track, zeros_b)
            r_hesitation = torch.where(valid_tick, r_hesitation, zeros_b)
            r_clr_phys = torch.where(valid_tick, r_clr_phys, zeros_b)
            r_contact = torch.where(valid_tick, r_contact, zeros_b)
            r_xov_exec = torch.where(valid_tick, r_xov_exec, zeros_b)
            r_goal = torch.where(valid_tick, r_goal_bonus, zeros_b)
            r_fall = -float(w_fall) * (env_done & active_now).float()

            components["progress"] = components["progress"] + r_progress
            components["track"] = components["track"] + r_track
            components["hesitation"] = components["hesitation"] + r_hesitation
            components["clearance_phys"] = components["clearance_phys"] + r_clr_phys
            components["contact"] = components["contact"] + r_contact
            components["crossover_margin"] = components["crossover_margin"] + r_xov_exec
            components["goal"] = components["goal"] + r_goal
            components["fall"] = components["fall"] + r_fall

            tick_reward = torch.where(valid_tick, tick_reward, zeros_b) + r_fall
            rew_mask = has_decision & active_now
            buf_rewards[last_write_idx, env_arange] = buf_rewards[
                last_write_idx, env_arange
            ] + torch.where(rew_mask, tick_reward, zeros_b)

            set_done = new_done & has_decision & active_now
            buf_done_mask[last_write_idx, env_arange] = (
                buf_done_mask[last_write_idx, env_arange] | set_done
            )

            fell = fell | (env_done & active_now)
            reached_goal = reached_goal | (goal_reached & active_now)
            done = done | new_done

            _reset_inactive_worlds(env.sim.data, reset_qpos, done)
            state = torch.where(done[:, None], rest_state, next_state)
            body_pose = torch.where(done[:, None, None], reset_pose, next_pose)
            body_vel = _zero_rows(next_vel, done)
            obs_policy = _zero_rows(obs_policy, done)
            prev_actions = _zero_rows(actions, done)
    finally:
        if sync_debug and device.type == "cuda":
            torch.cuda.set_sync_debug_mode(previous_sync_mode)
        teacher.train(teacher_was_training)
        critic.train(critic_was_training)

    rollout_time_s = time.perf_counter() - t_rollout_start

    # ---- 5. Bootstrap values for non-terminal timeout envs & trim trailing empty slots ----
    final_priv = _build_priv_state_torch(
        state, stance_pos_td, stance_yaw_td, columns, geo_remaining / normalizer, downhill
    )
    final_value = critic(h, final_priv)
    invalid_bootstrap = ~done & ~torch.isfinite(final_value)
    nonfinite |= invalid_bootstrap
    buf_done_mask[last_write_idx, env_arange] |= invalid_bootstrap & has_decision
    bootstrap_value = torch.where(done | invalid_bootstrap, zeros_b, final_value)

    # Single summary read after hot loop ends
    max_used = max(1, int(write_idx.max().item()))
    rollout_batch = EgoRolloutBatch(
        local_grid=buf_local_grid[:max_used],
        obs_state=buf_obs_state[:max_used],
        local_ref_path=buf_local_ref_path[:max_used],
        step_delta=buf_step_delta[:max_used],
        prev_plan_shifted=buf_prev_plan[:max_used],
        priv_state=buf_priv_state[:max_used],
        mode=buf_mode[:max_used],
        latent=buf_latent[:max_used],
        stops=buf_stops[:max_used],
        executed_stops=buf_executed_stops[:max_used],
        first_foot=buf_first_foot[:max_used],
        valid_mask=buf_valid_mask[:max_used],
        done_mask=buf_done_mask[:max_used],
        u1_locked_mask=buf_u1_locked_mask[:max_used],
        first_swing_mask=buf_first_swing_mask[:max_used],
        old_log_prob=buf_old_log_prob[:max_used],
        old_value=buf_old_value[:max_used],
        rewards=buf_rewards[:max_used],
        bootstrap_value=bootstrap_value,
    )

    # Compact scalar report (one batched GPU->CPU transfer for summary scalars)
    total_touchdowns = int(step_count.sum().item())
    total_decisions = int(write_idx.sum().item())
    total_within_step = int(within_step_decisions.sum().item())
    total_cpa_midstep = int(cpa_midstep_decisions.sum().item())
    total_esdf_midstep = int(esdf_midstep_decisions.sum().item())
    total_vel_env_nz = int(vel_env_nz_decisions.sum().item())
    total_vel_cell_nz = float(vel_cell_nz_sum.sum().item())
    total_vel_abs_nz = float(vel_abs_nz_sum.sum().item())
    total_vel_cnt_nz = float(vel_cnt_nz_sum.sum().item())
    n_terminal = int(is_terminal.sum().item())
    goal_reach_rate = (
        float((reached_goal & is_terminal).float().sum().item() / n_terminal)
        if n_terminal > 0
        else 0.0
    )
    completed = (~fell) & (reached_goal | (step_count >= steps_i))
    ep_returns = (rollout_batch.rewards * rollout_batch.valid_mask.float()).sum(dim=0)

    comp_means = {k: float(v.mean().item()) for k, v in components.items()}
    env_steps = batch * max_ticks
    total_time_s = time.perf_counter() - t_total_start

    report: dict[str, Any] = {
        "batch": batch,
        "steps_target": steps_i,
        "curriculum_progress": round(float(p_cur), 6),
        "density_target_mean": float(np.mean(densities)),
        "total_touchdowns": total_touchdowns,
        "mean_touchdowns": float(step_count.float().mean().item()),
        "min_touchdowns": int(step_count.min().item()),
        "max_touchdowns": int(step_count.max().item()),
        "total_decisions": total_decisions,
        "mean_decisions": float(write_idx.float().mean().item()),
        "decision_capacity": t_cap,
        "max_decisions_used": max_used,
        "within_step_decision_frac": (float(total_within_step / max(total_decisions, 1))),
        "cpa_midstep_decision_frac": (float(total_cpa_midstep / max(total_decisions, 1))),
        "esdf_midstep_decision_frac": (float(total_esdf_midstep / max(total_decisions, 1))),
        "vel_env_nonzero_frac": float(total_vel_env_nz / max(total_decisions, 1)),
        "vel_cell_nonzero_frac": float(total_vel_cell_nz / max(total_decisions, 1)),
        "vel_nonzero_abs_mean": float(total_vel_abs_nz / max(total_vel_cnt_nz, 1.0)),
        "vel_abs_nz_sum": total_vel_abs_nz,
        "vel_cnt_nz_sum": total_vel_cnt_nz,
        "plan_viol_rate": float(plan_viol_decisions.sum().item() / max(total_decisions, 1)),
        "contact_rate": float(ever_contact.float().mean().item()),
        "contact_ticks_mean": float(contact_ticks.float().mean().item()),
        "fall_rate": float(fell.float().mean().item()),
        "nonfinite_envs": int(nonfinite.sum().item()),
        "goal_reach_rate": goal_reach_rate,
        "completion_rate": float(completed.float().mean().item()),
        "mean_return": float(ep_returns.mean().item()),
        "reward_components": comp_means,
        "control_ticks": max_ticks,
        "env_steps": env_steps,
        "setup_time_s": round(setup_time_s, 4),
        "rollout_time_s": round(rollout_time_s, 4),
        "total_time_s": round(total_time_s, 4),
        "env_steps_per_s": round(env_steps / max(rollout_time_s, 1.0e-6), 1),
    }
    return rollout_batch, report


# Backward-compatible alias
collect_physics = collect_physics_gpu

__all__ = [
    "DEFAULT_DENSITY_RANGE_END",
    "DEFAULT_DENSITY_RANGE_START",
    "LayoutPrefetcher",
    "collect_physics",
    "collect_physics_gpu",
    "interpolate_curriculum_ranges",
]
