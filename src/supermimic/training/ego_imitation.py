"""Collect cylinder-course demonstrations and train the recurrent Teacher."""

from __future__ import annotations

import concurrent.futures
import math
import multiprocessing
import os

import numpy as np
import torch
import torch.nn.functional as F

from supermimic.envs.ego_clutter_generator import (
    advance_cylinders,
    sample_unified_se2_scenario,
)
from supermimic.envs.ego_grid_torch import (
    rasterize_dynamic_vel_channels_torch,
    shift_ego_grid_torch,
)
from supermimic.envs.ego_training_sensors import CylinderSensors
from supermimic.kinematics.ego_sensor_geometry import rpy_extrinsic_xyz_to_mat
from supermimic.planner.ego_grid import EGO_VEL_NORM_MPS
from supermimic.planner.ego_sampler_np import (
    EGO_HORIZON,
    EGO_INPUT_NAMES,
    EGO_PATH_LOOKAHEAD_M,
    PlanKStep,
)
from supermimic.planner.hybrid_planner import HybridFootstepPlanner
from supermimic.planner.path_utils import (
    SE2Path,
    cache_se2_knots,
    compute_arc_length_np,
    project_se2_cursor_np,
    resample_ref_path_5d_np,
    terminal_foot_pair_np,
    terminal_pose_path,
)
from supermimic.planner.types import (
    FOOT_LEFT,
    FOOT_RIGHT,
    G1_NOMINAL_STANCE_WIDTH,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    DynamicObstacleTube,
    world_to_local_pose_np,
    wrap_to_pi_np,
)
from supermimic.policy.ego_footstep_net import EgoFootstepSamplerNet
from supermimic.policy.footstep_kinematics_torch import (
    physical_to_pretanh_torch,
    pretanh_to_physical_torch,
    split_raw_sampler_output_torch,
)
from supermimic.training.ego_ppo import EGO_TRAIN_MAX_STEPS, forward_ego_step_torch

INPUTS = EGO_INPUT_NAMES[:-1]
_WORKER_THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_OBS_CONTINUOUS_SLICES = (
    slice(5, 9),  # t_rem [5], sw_pos [6:9]
    slice(11, 17),  # sw_vel [11:14], active_u1_pos [14:17]
    slice(19, 22),  # pel_pos [19:22]
    slice(24, 34),  # v_com [24:26], xi_dcm [26:28], proj_grav [28:31], ang_vel [31:34]
)


def _truth_grid(columns: np.ndarray, stance: np.ndarray, yaw: float) -> np.ndarray:
    x, y = np.meshgrid(
        -1.0 + 0.07 * (np.arange(64) + 0.5), -2.24 + 0.07 * (np.arange(64) + 0.5), indexing="ij"
    )
    xy = np.stack((x, y), axis=-1) @ rpy_extrinsic_xyz_to_mat(0, 0, yaw)[:2, :2].T + stance[:2]
    hits = np.linalg.norm(xy[..., None, :] - columns[:, :2], axis=-1) <= columns[:, 2]
    return np.stack(
        [
            (hits & mask).any(axis=-1)
            for mask in (
                (columns[:, 3] > 0) & (columns[:, 3] <= 0.20),
                columns[:, 3] > 0.20,
            )
        ]
    )


def _encode_labels(steps, stance, yaw) -> tuple[np.ndarray, np.ndarray]:
    labels = np.zeros((EGO_HORIZON, 5), dtype=np.float32)
    valid = np.zeros(EGO_HORIZON, dtype=bool)
    for i, step in enumerate(steps[:EGO_HORIZON]):
        dp, dyaw = world_to_local_pose_np(step.pos, step.yaw, stance, yaw)
        labels[i] = (*dp[:2], dyaw, step.step_duration, step.is_stop)
        valid[i] = True
        stance, yaw = step.pos, step.yaw
        if step.is_stop:
            break
    return labels, valid


def _eval_se2_at_s(path_se2: SE2Path, s_query: float) -> tuple[np.ndarray, float]:
    """Interpolate ``(xy, psi)`` along ``path_se2`` at cumulative progress ``s_query``."""
    s_arr = path_se2.s
    assert s_arr is not None
    k = len(path_se2)
    if k == 1 or s_query >= float(s_arr[-1]) - 1e-9:
        return path_se2.xy[-1].copy(), float(path_se2.psi[-1])
    if s_query <= float(s_arr[0]) + 1e-9:
        return path_se2.xy[0].copy(), float(path_se2.psi[0])
    hi = int(np.clip(np.searchsorted(s_arr, s_query, side="right"), 1, k - 1))
    lo = hi - 1
    ds = float(s_arr[hi] - s_arr[lo])
    alpha = float(np.clip((s_query - float(s_arr[lo])) / ds, 0.0, 1.0)) if ds > 1e-12 else 0.0
    xy = (1.0 - alpha) * path_se2.xy[lo] + alpha * path_se2.xy[hi]
    dpsi = float(wrap_to_pi_np(float(path_se2.psi[hi] - path_se2.psi[lo])))
    psi = float(wrap_to_pi_np(float(path_se2.psi[lo]) + alpha * dpsi))
    return xy, psi


def _demo_guide(intent, guide, terminal):
    """Preserve guide corners, interpolating intent headings over normalized arc length."""
    arc = compute_arc_length_np(guide)
    u = np.unique(np.r_[np.linspace(0, 1, len(intent)), arc / max(arc[-1], 1e-9)].round(12))
    xy = np.column_stack([np.interp(u * arc[-1], arc, axis) for axis in guide.T])
    psi = np.interp(u * intent.s_end, intent.s, np.unwrap(intent.psi))
    tangent = np.gradient(xy, axis=0)
    unit = tangent / np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-8)
    alignment = unit[:, 0] * np.cos(psi) + unit[:, 1] * np.sin(psi)
    speed = (0.30 + 0.20 * alignment.clip(0, 1)) * np.linalg.norm(unit, axis=1)
    if terminal:
        speed *= np.clip((1 - u) * arc[-1] / 0.4, 0, 1)
    return SE2Path(xy, psi, speed)


def _clean_plan(plan, feet, yaws, target):
    """Check the actual support and every forecast landing up to the first stop."""
    if plan.used_capture_stop:
        return False
    positions, angles = feet[:, :2].copy(), yaws.copy()
    for step in plan.steps[:EGO_HORIZON]:
        positions[step.foot] = step.pos[:2]
        angles[step.foot] = step.yaw
        if step.is_stop:
            if target is None:
                return False
            left, right, yaw = terminal_foot_pair_np(target)
            return (np.linalg.norm(positions - (left, right), axis=1).max() <= 0.03
                    and np.abs(wrap_to_pi_np(angles - yaw)).max() <= math.radians(3))
    return True


def _demonstrate(seed: int, steps: int, obs_dim: int, device: str, min_steps: int = 12):
    rng = np.random.default_rng(seed)
    scene = sample_unified_se2_scenario(
        seed,
        density=float(rng.uniform(0.05, 0.45)),
        low_frac=0.38,
        dyn_frac=0.26,
        corridor_dyn_prob=0.50,
        path_low_pillar_prob=0.30,
    )
    intent = scene["intent_path"]
    knots = cache_se2_knots(intent)
    cursor = 0.0
    is_terminal = scene["is_terminal"]
    if not is_terminal:
        steps = int(rng.integers(min_steps, steps + 1))
    path_se2 = _demo_guide(intent, scene["guide_path_xy"], is_terminal)
    path = intent.xy
    init_yaw = float(intent.psi[0])
    columns_device = torch.tensor(scene["columns"][None], device=device)

    # Disable the 0.85 ms real-time wall-clock A* cutoff during offline demo collection
    # so search terminates deterministically on max_expansions regardless of CPU load.
    planner = HybridFootstepPlanner(
        use_sampler=False,
        pos_stop_tol=0.03,
        yaw_stop_tol=math.radians(3.0),
        step_triggered_hold=True,
        astar_horizon_steps=6,
        lookahead_m=EGO_PATH_LOOKAHEAD_M,
        astar_lookahead_m=1.95,
        astar_max_expansions=500,
        astar_time_budget_ms=1e6,
    )
    planner.set_path(path_se2, is_terminal=is_terminal)
    sensor = CylinderSensors(1, device, seed, degradation=bool(seed % 2))
    c0, s0 = math.cos(init_yaw), math.sin(init_yaw)
    half_width = 0.5 * G1_NOMINAL_STANCE_WIDTH
    feet = np.array(
        [
            (path[0, 0] - half_width * s0, path[0, 1] + half_width * c0, 0.0),
            (path[0, 0] + half_width * s0, path[0, 1] - half_width * c0, 0.0),
        ]
    )
    yaws = np.array([init_yaw, init_yaw], dtype=np.float64)
    first_mode = planner.choose_initial_swing_mode(feet[0], yaws[0], feet[1], yaws[1])
    stance_foot = FOOT_RIGHT if first_mode == MODE_LEFT_SWING else FOOT_LEFT
    last_stance, last_yaw = feet[FOOT_LEFT].copy(), float(yaws[FOOT_LEFT])
    previous = []
    prev_step_dur = 0.42
    delta = np.zeros(3, dtype=np.float32)
    now = 0.0
    records = []
    event_ids = set(rng.choice(steps, max(1, round(0.15 * steps / 0.85)), replace=False).tolist())
    stop_trigger_k = steps - 2 if steps > min_steps and not is_terminal and rng.random() < 0.5 else -1
    stop_at_start = rng.random() < 0.3
    if stop_trigger_k >= 0 and not stop_at_start:
        event_ids.add(stop_trigger_k)
    stop_active = False
    stop_path = None

    def motion_state_at(s_cur, st_yaw):
        a, heading = _eval_se2_at_s(intent, s_cur)
        b, _ = _eval_se2_at_s(intent, s_cur + 0.25)
        tangent = (b - a) / max(0.25, np.linalg.norm(b - a))
        alignment = np.dot(tangent, (math.cos(heading), math.sin(heading)))
        v = tangent * (0.30 + 0.20 * max(0.0, alignment))
        c, sn = math.cos(st_yaw), math.sin(st_yaw)
        return v, np.array([c * v[0] + sn * v[1], c * v[1] - sn * v[0]])

    def dcm_for_step(phase, stop_req, v_loc):
        c, sn = math.cos(yaw), math.sin(yaw)
        scale = 0.35 if stop_req or (k == 0 and phase == 0) else 1.0
        x, y = scale * v_loc * (0.14, 0.06)
        y += 0.042 if swing == FOOT_LEFT else -0.042
        return stance[:2] + (c * x - sn * y, sn * x + c * y)

    def sense(dt, switched):
        frame = FOOT_LEFT if k == 0 and now == 0 else stance_foot
        advance_cylinders(columns_device, dt)
        torso = (pelvis[None] + (0, 0, 0.044), rpy_extrinsic_xyz_to_mat(0, 0, yaw)[None])
        sensor.update(
            columns_device,
            now,
            dt,
            torso,
            torso,
            feet[frame][None],
            yaws[frame : frame + 1],
            delta[None],
            np.array([switched]),
        )

    def record(
        plan,
        phase,
        past,
        frame_delta,
        *,
        obs_t1_dur: float,
        p_mid_xy: np.ndarray,
        mid_yaw: float,
        obs_active_u1_local: np.ndarray | None = None,
        obs_active_u1_yaw: float | None = None,
        stop_req: bool = False,
    ):
        nonlocal cursor
        if phase > 0:
            cursor, _, _ = project_se2_cursor_np(
                knots, p_mid_xy, mid_yaw, cursor, search_ahead_m=1.80
            )
        # DS observations and first-foot classification always use the left sole.
        is_start = k == 0 and phase == 0
        ref_foot = FOOT_LEFT if is_start else stance_foot
        local_ref_path = resample_ref_path_5d_np(
            stop_path if stop_req else intent,
            feet[ref_foot, :2],
            yaws[ref_foot],
            s_cursor=cursor,
            is_terminal=stop_req or is_terminal,
        )
        v_obs = 0.35 * v_ref_vec if (stop_req and phase == 0.0) else v_ref_vec
        obs = planner._build_obs_state_34(
            MODE_DS_STOP if is_start else mode,
            1.0 if is_start else phase,
            0.0 if is_start else obs_t1_dur,
            feet[ref_foot],
            yaws[ref_foot],
            feet[1 - ref_foot],
            yaws[1 - ref_foot],
            dcm_for_step(phase, stop_req, v_loc_vec),
            com_pos_xy=pelvis[:2],
            com_vel_xy=v_obs,
            active_u1_local=None if is_start else obs_active_u1_local,
            active_u1_yaw=None if is_start else obs_active_u1_yaw,
        )
        if obs_dim == 40:
            obs = np.pad(obs, (0, 6))
        labels, valid = _encode_labels(plan.steps, stance, yaw)
        grid = sensor.grids[0].get_local_grid().copy()
        if grid.shape[0] >= 12:
            vel_t = rasterize_dynamic_vel_channels_torch(
                columns_device.cpu(),
                torch.as_tensor(feet[ref_foot : ref_foot + 1], dtype=torch.float32),
                torch.as_tensor([float(yaws[ref_foot])], dtype=torch.float32),
                torch.from_numpy(grid[3:4]),
                torch.from_numpy(grid[0:1]),
                torch.from_numpy(grid[1:2]),
                speed_thresh_mps=0.10,
                vel_norm_mps=EGO_VEL_NORM_MPS,
                require_occ_visible=True,
            )
            grid[10:12] = vel_t[0].numpy()
        return {
            "local_grid": grid,
            "obs_state": obs,
            "local_ref_path": local_ref_path,
            "step_delta": frame_delta.copy(),
            "prev_plan_shifted": PlanKStep(tuple(past[:6])).encode_history(stance, yaw, swing),
            "steps": labels,
            "step_mask": valid,
            "first_left": swing == FOOT_LEFT,
            "blind": _truth_grid(columns_device[0].cpu().numpy(), stance, yaw),
            "event": phase > 0,
        }

    def plan_at(phase, swing_position, mid_xy, mid_yaw, *, stop_req: bool = False):
        nonlocal stop_path
        if stop_req and stop_path is None:
            stop_path = terminal_pose_path(mid_xy, mid_yaw)
            planner.set_path(stop_path, s_cursor=0.0, reset_state=False, is_terminal=True)
        tubes = [
            DynamicObstacleTube(
                pos_xy=row[:2], vel_xy=row[4:6], radius=row[2], height=row[3], t0=now
            )
            for row in columns_device[0].cpu().numpy()
            if row[2] > 0
        ]
        plan = planner.plan_step(
            mode,
            feet[0],
            yaws[0],
            feet[1],
            yaws[1],
            phi=phase,
            t_now=now,
            xi_dcm=dcm_for_step(phase, stop_req, v_loc_vec),
            p_swing_est=swing_position,
            step_id=k,
            obstacles=tubes,
            force_astar=True,
            force_replan=stop_req and phase > 0,
        )
        target = stop_path if stop_req else (intent if is_terminal else None)
        return plan if _clean_plan(plan, feet, yaws, target) else None

    for k in range(steps):
        swing = 1 - stance_foot
        mode = MODE_LEFT_SWING if swing == FOOT_LEFT else MODE_RIGHT_SWING
        stance, yaw = feet[stance_foot].copy(), yaws[stance_foot]
        mid_xy0 = 0.5 * (feet[0, :2] + feet[1, :2])
        mid_yaw0 = float(yaws[0] + 0.5 * math.remainder(yaws[1] - yaws[0], math.tau))
        pelvis = np.array((*mid_xy0, 0.757))
        cursor, _, _ = project_se2_cursor_np(
            knots, mid_xy0, mid_yaw0, cursor, search_ahead_m=1.80
        )
        v_ref_vec, v_loc_vec = motion_state_at(cursor, yaw)
        # DS startup always passes left-to-right, independent of the demonstration label.
        td = FOOT_RIGHT if k == 0 else stance_foot
        step_pos, step_yaw = world_to_local_pose_np(feet[td], yaws[td], last_stance, last_yaw)
        delta[:] = (*step_pos[:2], step_yaw)
        sense(0.0, k > 0)
        if (not stop_active) and stop_at_start and k == stop_trigger_k:
            stop_active = True
        plan = plan_at(0.0, feet[swing], mid_xy0, mid_yaw0, stop_req=stop_active)
        if plan is None:
            return []
        if plan.mode == MODE_DS_STOP:
            break
        nom_lat = G1_NOMINAL_STANCE_WIDTH if mode == MODE_LEFT_SWING else -G1_NOMINAL_STANCE_WIDTH
        nom_u1_local = np.array((0.0, nom_lat, 0.0), dtype=np.float64)
        records.append(
            record(
                plan,
                0.0,
                previous,
                delta,
                obs_t1_dur=prev_step_dur,
                p_mid_xy=mid_xy0,
                mid_yaw=mid_yaw0,
                obs_active_u1_local=nom_u1_local,
                obs_active_u1_yaw=0.0,
                stop_req=stop_active,
            )
        )
        if k == 0 and stance_foot == FOOT_RIGHT:
            sensor.grids[0].roll_on_stance_switch(delta[:2], delta[2])
        t1 = plan.steps[0].step_duration
        count = round(t1 / 0.02)
        if (not stop_active) and (not stop_at_start) and k == stop_trigger_k:
            stop_phase = rng.uniform(0.71, 0.86) if rng.random() < 0.70 else rng.uniform(0.22, 0.55)
            event_tick = min(max(2, int(count * stop_phase)), max(2, count - 1))
        else:
            event_tick = max(2, int(count * rng.uniform(0.22, 0.60)))
        for tick in range(1, count + 1):
            now += 0.02
            phase = tick / count
            sense(0.02, False)
            if not plan.steps[0].is_stop and (not stop_active) and k in event_ids and tick == event_tick:
                sw = feet[swing] + phase * (plan.steps[0].pos - feet[swing])
                sw_yaw = float(
                    wrap_to_pi_np(
                        yaws[swing] + phase * wrap_to_pi_np(plan.steps[0].yaw - yaws[swing])
                    )
                )
                mid_xy_ev = 0.5 * (stance[:2] + sw[:2])
                mid_yaw_ev = float(wrap_to_pi_np(yaw + 0.5 * wrap_to_pi_np(sw_yaw - yaw)))
                pre_u1_local, pre_u1_yaw = world_to_local_pose_np(
                    plan.steps[0].pos, plan.steps[0].yaw, stance, yaw
                )
                pre_t1_dur = float(plan.steps[0].step_duration)
                stop_active = k == stop_trigger_k
                update = plan_at(phase, sw, mid_xy_ev, mid_yaw_ev, stop_req=stop_active)
                if update is None:
                    return []
                if update.mode != MODE_DS_STOP:
                    records.append(
                        record(
                            update,
                            phase,
                            plan.steps,
                            np.zeros(3, dtype=np.float32),
                            obs_t1_dur=pre_t1_dur,
                            p_mid_xy=mid_xy_ev,
                            mid_yaw=mid_yaw_ev,
                            obs_active_u1_local=pre_u1_local,
                            obs_active_u1_yaw=float(pre_u1_yaw),
                            stop_req=stop_active,
                        )
                    )
                    plan = update
        for _ in range(round(plan.steps[0].ds_duration / 0.02)):
            now += 0.02
            sense(0.02, False)
        feet[swing] = plan.steps[0].pos
        yaws[swing] = plan.steps[0].yaw
        previous = plan.steps[1:]
        prev_step_dur = float(previous[0].step_duration) if previous else 0.42
        last_stance, last_yaw = stance, yaw
        stance_foot = swing
        if plan.steps[0].is_stop:
            break
    return records


def _init_collect_worker() -> None:
    for var in _WORKER_THREAD_ENV_VARS:
        os.environ[var] = "1"
    torch.set_num_threads(1)


def _collect_single_sequence(args):
    i, seed, obs_dim, min_steps, max_steps, device = args
    for attempt in range(32):
        scene_seed = seed + 100 * i + attempt
        records = _demonstrate(scene_seed, max_steps, obs_dim, device, min_steps)
        # Keep natural early terminal sequences, including short rotations.
        if sum(not r["event"] for r in records) >= min_steps or (
            records and records[-1]["steps"][0, 4] and records[-1]["local_ref_path"][-1, 4]
        ):
            return i, scene_seed, records
    raise RuntimeError(f"Failed to collect demo sequence {i}")


def collect_demonstrations(
    seed: int,
    sequences: int,
    obs_dim: int,
    device: str = "cpu",
    *,
    min_steps: int = 12,
    max_steps: int = EGO_TRAIN_MAX_STEPS,
    workers: int | None = None,
) -> dict[str, np.ndarray]:
    if sequences < 4:
        raise ValueError("Use at least 4 sequences for train/validation splits")
    if workers is None:
        workers = min(32, os.cpu_count() or 1)
    if isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be at least 1")
    if workers == 1:
        results = [
            _collect_single_sequence((i, seed, obs_dim, min_steps, max_steps, device))
            for i in range(sequences)
        ]
    else:
        tasks = [(i, seed, obs_dim, min_steps, max_steps, "cpu") for i in range(sequences)]
        max_workers = min(workers, sequences)
        start_method = (
            "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
        )
        mp_ctx = multiprocessing.get_context(start_method)
        if start_method == "forkserver":
            mp_ctx.set_forkserver_preload([__name__])
        prev_env = {var: os.environ.get(var) for var in _WORKER_THREAD_ENV_VARS}
        for var in _WORKER_THREAD_ENV_VARS:
            os.environ[var] = "1"
        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=mp_ctx,
                initializer=_init_collect_worker,
            ) as executor:
                results = list(executor.map(_collect_single_sequence, tasks))
        finally:
            for var, value in prev_env.items():
                if value is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = value
    results.sort(key=lambda item: item[0])
    data = [records for _, _, records in results]
    seeds = [scene_seed for _, scene_seed, _ in results]
    t = max(map(len, data))
    out = {}
    for name, sample in data[0][0].items():
        out[name] = np.zeros((t, sequences, *np.shape(sample)), dtype=np.asarray(sample).dtype)
    out["mask"] = np.zeros((t, sequences), dtype=bool)
    for i, sequence in enumerate(data):
        for j, record in enumerate(sequence):
            for key, value in record.items():
                out[key][j, i] = value
            out["mask"][j, i] = True
    out["seed"] = np.asarray(seeds)
    out["validation"] = np.arange(sequences) >= max(2, sequences - 2 * max(1, sequences // 10))
    return out


def augment_history(history: torch.Tensor) -> torch.Tensor:
    result = history.clone()
    steps = result[..., :24].reshape(*result.shape[:-1], 4, 6)
    valid = result[..., 24:] > 0
    steps[..., :2] += 0.02 * (2 * torch.rand_like(steps[..., :2]) - 1) * valid[..., None]
    yaw = torch.atan2(steps[..., 3], steps[..., 2])
    yaw += 0.05 * (2 * torch.rand_like(yaw) - 1)
    steps[..., 2] = torch.where(valid, yaw.cos(), 0.0)
    steps[..., 3] = torch.where(valid, yaw.sin(), 0.0)
    return result * (torch.rand_like(result[..., :1]) >= 0.20)


def _augment_obs_state(
    obs_state: torch.Tensor,
    *,
    obs_noise_std: float,
    xi_noise_std: float,
    xi_dropout_prob: float,
) -> torch.Tensor:
    has_xi = obs_state.shape[-1] == 40
    apply_obs_noise = obs_noise_std > 0.0
    apply_xi_noise = has_xi and xi_noise_std > 0.0
    apply_xi_dropout = has_xi and xi_dropout_prob > 0.0
    if not (apply_obs_noise or apply_xi_noise or apply_xi_dropout):
        return obs_state
    result = obs_state.clone()
    if apply_obs_noise:
        for sl in _OBS_CONTINUOUS_SLICES:
            result[..., sl] = result[..., sl] + obs_noise_std * torch.randn_like(result[..., sl])
    if apply_xi_noise:
        result[..., 34:40] = result[..., 34:40] + xi_noise_std * torch.randn_like(
            result[..., 34:40]
        )
    if apply_xi_dropout:
        keep = (torch.rand((1, result.shape[1], 1), device=result.device) >= xi_dropout_prob).to(
            result.dtype
        )
        result[..., 34:40] = result[..., 34:40] * keep
    return result


def _augment_local_ref_path(local_ref_path: torch.Tensor) -> torch.Tensor:
    """Apply one small pose perturbation to the whole slice, preserving terminal anchors."""
    x, y, c, sn, end = local_ref_path.unbind(-1)
    dx, dy, da = (2 * torch.rand_like(local_ref_path[..., :1, :3]) - 1).unbind(-1)
    ca, sa = torch.cos(0.03 * da), torch.sin(0.03 * da)
    shifted = torch.stack(
        (
            x * ca - y * sa + 0.015 * dx,
            x * sa + y * ca + 0.015 * dy,
            c * ca - sn * sa,
            c * sa + sn * ca,
            end,
        ),
        dim=-1,
    )
    return torch.where((end >= 0.5)[..., None], local_ref_path, shifted)


def _chain_se2(steps):
    """Integrate relative XY in each preceding foot frame, starting at F_stance_td."""
    dx, dy, dyaw = steps[..., :3].unbind(-1)
    yaw = dyaw.cumsum(-1)
    c, s = (yaw - dyaw).cos(), (yaw - dyaw).sin()
    xy = torch.stack((c * dx - s * dy, s * dx + c * dy), dim=-1).cumsum(-2)
    return xy, yaw


def _chain_alignment_loss(prediction, label, valid):
    xy, yaw = _chain_se2(prediction)
    target_xy, target_yaw = _chain_se2(label)
    xy_loss = F.smooth_l1_loss(xy, target_xy, beta=0.03, reduction="none").sum(-1)
    delta = yaw - target_yaw
    wrapped = torch.atan2(delta.sin(), delta.cos())
    yaw_loss = F.smooth_l1_loss(wrapped, torch.zeros_like(wrapped), beta=0.05, reduction="none")
    # The support of a stop at k is the preceding landing, or the fixed origin at k=0.
    stop = valid * label[..., 4]
    pair = stop + F.pad(stop[..., 1:], (0, 1))
    weighted = (xy_loss + 0.5 * yaw_loss) * valid * (1 + 3 * pair)
    return weighted.sum(-1) / valid.sum(-1).clamp_min(1)


def imitation_loss(
    model: EgoFootstepSamplerNet,
    data: dict[str, torch.Tensor],
    *,
    augment: bool,
    obs_noise_std: float = 0.0,
    xi_noise_std: float = 0.0,
    xi_dropout_prob: float = 0.0,
    grid_feat_norm_cap: float = 2.5,
    grid_feat_reg_weight: float = 0.02,
    seq_history_dropout_prob: float = 0.40,
    train_log_std_min: float = -1.8,
    beta_nll: float = 0.5,
) -> torch.Tensor:
    """Teacher-forced BPTT with WTA mode targets and a masked blind-region head."""
    if obs_noise_std < 0.0 or xi_noise_std < 0.0:
        raise ValueError("Noise standard deviations must be non-negative")
    if not 0.0 <= xi_dropout_prob <= 1.0:
        raise ValueError("xi_dropout_prob must be in [0, 1]")
    if grid_feat_norm_cap < 0.0 or grid_feat_reg_weight < 0.0:
        raise ValueError("grid_feat_norm_cap and grid_feat_reg_weight must be non-negative")
    if not 0.0 <= seq_history_dropout_prob <= 1.0:
        raise ValueError("seq_history_dropout_prob must be in [0, 1]")
    if not math.isfinite(train_log_std_min) or train_log_std_min > 1.0:
        raise ValueError("train_log_std_min must be finite and <= 1.0")
    if beta_nll < 0.0:
        raise ValueError("beta_nll must be non-negative")
    active = data["mask"]
    obs_state = (
        _augment_obs_state(
            data["obs_state"],
            obs_noise_std=obs_noise_std,
            xi_noise_std=xi_noise_std,
            xi_dropout_prob=xi_dropout_prob,
        )
        if augment
        else data["obs_state"]
    )
    local_ref_path = (
        _augment_local_ref_path(data["local_ref_path"]) if augment else data["local_ref_path"]
    )
    hidden = obs_state.new_zeros((active.shape[1], 128))
    if augment:
        history = augment_history(data["prev_plan_shifted"])
        if seq_history_dropout_prob > 0.0:
            keep_seq = (
                torch.rand((1, active.shape[1], 1), device=history.device)
                >= seq_history_dropout_prob
            ).to(history.dtype)
            history = history * keep_seq
    else:
        history = data["prev_plan_shifted"]
    loss = hidden.new_zeros(())
    gf_box: list[torch.Tensor] = []
    hook_handle = (
        model.grid_proj.register_forward_hook(lambda _mod, _inp, out: gf_box.append(out))
        if augment and grid_feat_reg_weight > 0.0 and hasattr(model, "grid_proj")
        else None
    )
    try:
        for t, mask in enumerate(active):
            gf_box.clear()
            local_grid_t = data["local_grid"][t].float()
            inputs = [
                local_grid_t
                if key == "local_grid"
                else (
                    obs_state[t]
                    if key == "obs_state"
                    else (local_ref_path[t] if key == "local_ref_path" else data[key][t])
                )
                for key in INPUTS[:-1]
            ]
            ds = data["obs_state"][t, :, MODE_DS_STOP]
            raw, next_hidden, first_logit, _ = forward_ego_step_torch(
                model,
                *inputs,
                history[t],
                hidden,
                ds.bool(),
                data["first_left"][t],
                check_ds_exit=t == 0,
            )
            hidden = torch.where(mask[:, None], next_hidden, hidden)
            label = data["steps"][t]
            valid = data["step_mask"][t]
            sign = torch.where(label[..., 1] >= 0, 1.0, -1.0)
            target = physical_to_pretanh_torch(label[..., :4], sign_y=sign)
            pi, mean, log_std, stop, _ = split_raw_sampler_output_torch(
                raw,
                horizon_steps=EGO_HORIZON,
                log_std_min=float(train_log_std_min),
            )
            nll = 0.5 * ((target[:, None] - mean) * (-log_std).exp()).square() + log_std
            beta_nll_term = ((2.0 * float(beta_nll) * log_std.detach()).exp() * nll).mean(dim=-1)
            pred_phys_all = pretanh_to_physical_torch(mean, sign_y=sign[:, None])
            phys_l1 = F.smooth_l1_loss(
                pred_phys_all,
                label[:, None, :, :4].expand_as(pred_phys_all),
                beta=0.05,
                reduction="none",
            )
            dim_w = mean.new_tensor([1.0, 1.0, 4.0, 0.5])
            phys_w = (phys_l1 * dim_w).mean(dim=-1)
            stop_loss = F.binary_cross_entropy_with_logits(
                stop[..., 0],
                label[:, None, :, 4].expand_as(stop[..., 0]),
                reduction="none",
            )
            vf = valid.float()
            v_cnt = vf.sum(dim=-1, keepdim=True).clamp_min(1.0)
            mode_loss = ((0.5 * beta_nll_term + 4.0 * phys_w + 0.5 * stop_loss) * vf[:, None]).sum(
                dim=-1
            ) / v_cnt
            winner = mode_loss.detach().argmin(dim=-1)
            chosen = mode_loss.gather(1, winner[:, None])[:, 0]
            win_phys = pred_phys_all.gather(
                1, winner[:, None, None, None].expand(-1, 1, EGO_HORIZON, 4)
            )[:, 0]
            dy_sum_pred = (win_phys[..., 2] * vf).sum(dim=-1)
            dy_sum_true = (label[..., 2] * vf).sum(dim=-1)
            dy_sum_err = F.smooth_l1_loss(dy_sum_pred, dy_sum_true, beta=0.10, reduction="none")
            pi_ce = F.cross_entropy(pi, winner, label_smoothing=0.05, reduction="none")
            chain_loss = _chain_alignment_loss(win_phys, label, vf)
            step_loss = chosen + 0.20 * pi_ce + 3.0 * dy_sum_err + chain_loss
            step_loss = step_loss + 0.5 * ds * F.binary_cross_entropy_with_logits(
                first_logit,
                data["first_left"][t].float(),
                reduction="none",
            )
            if augment:
                grid = local_grid_t
                if t == 0:
                    use_right = ds.bool() & data["first_left"][t].bool()
                    shifted = shift_ego_grid_torch(grid, data["step_delta"][t])
                    grid = torch.where(use_right[:, None, None, None], shifted, grid)
                unseen = F.avg_pool2d(grid[:, 3:4], 4) < 0.15
                target_occ = F.max_pool2d(data["blind"][t].float(), 4)
                errors = F.binary_cross_entropy_with_logits(
                    model.blind_occupancy_logits(hidden), target_occ, reduction="none"
                )
                step_loss = step_loss + 0.1 * (errors * unseen).mean(dim=(1, 2, 3))
                if hook_handle is not None and gf_box:
                    gf_out = gf_box[-1]
                    if t == 0:
                        left, right = gf_out.chunk(2)
                        gf_out = torch.where(use_right[:, None], right, left)
                    gf_norm = torch.sqrt(gf_out.square().sum(dim=-1) + 1.0e-8)
                    gf_excess = (gf_norm - float(grid_feat_norm_cap)).clamp_min(0.0)
                    step_loss = step_loss + float(grid_feat_reg_weight) * gf_excess.square()
            loss = loss + (step_loss * mask).sum()
    finally:
        if hook_handle is not None:
            hook_handle.remove()
    return loss / active.sum().clamp_min(1)
