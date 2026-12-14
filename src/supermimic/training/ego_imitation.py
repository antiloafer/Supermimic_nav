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
    LAYOUTS,
    START_XY,
    advance_cylinders,
    corridor_path,
    cylinder_layout,
)
from supermimic.envs.ego_training_sensors import CylinderSensors
from supermimic.kinematics.ego_sensor_geometry import rpy_extrinsic_xyz_to_mat
from supermimic.planner.ego_grid import make_ego_intent_np
from supermimic.planner.ego_sampler_np import EGO_HORIZON, EGO_INPUT_NAMES, PlanKStep
from supermimic.planner.hybrid_planner import HybridFootstepPlanner
from supermimic.planner.path_utils import SE2Path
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
from supermimic.policy.footstep_planner_net import (
    physical_to_pretanh_torch,
    pretanh_to_physical_torch,
    split_raw_sampler_output_torch,
)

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


DEFAULT_SPEED_RANGE: tuple[float, float] = (0.38, 0.68)


def _validate_speed_range(speed_range: tuple[float, float]) -> tuple[float, float]:
    if len(speed_range) != 2:
        raise ValueError("speed_range must be a (min_speed, max_speed) pair")
    v_min, v_max = float(speed_range[0]), float(speed_range[1])
    if not (math.isfinite(v_min) and math.isfinite(v_max)) or v_min <= 0.0 or v_min > v_max:
        raise ValueError("speed_range must satisfy 0 < speed_min <= speed_max")
    return v_min, v_max


def _demonstrate(
    seed: int,
    family: str,
    local_goal: bool,
    steps: int,
    obs_dim: int,
    device: str,
    speed_range: tuple[float, float] = DEFAULT_SPEED_RANGE,
    min_steps: int = 8,
):
    v_min, v_max = _validate_speed_range(speed_range)
    rng = np.random.default_rng(seed)
    columns, full_corridor = cylinder_layout(seed, family, density=float(rng.uniform(0.05, 0.45)))
    columns_device = torch.tensor(columns[None], device=device)
    if local_goal:
        goal = np.array((3.5, 0.0))
        goal_yaw = float(rng.uniform(-0.25, 0.25))
        path = corridor_path(columns, START_XY, goal)
        init_yaw_vel = 0.0
    else:
        turn_sign = 1.0 if ((seed // 200) % 2 == 0) else -1.0
        u_turn = float(rng.random())
        if u_turn < 0.60:
            goal_y = (
                turn_sign * float(rng.uniform(0.30, 1.35))
                if family != "walled_box_corridor"
                else 0.0
            )
            init_yaw_vel = -turn_sign * float(rng.uniform(0.15, 0.55))
        elif u_turn < 0.80:
            goal_y = 0.0
            init_yaw_vel = -turn_sign * float(rng.uniform(0.25, 0.55))
        else:
            goal_y = 0.0
            init_yaw_vel = 0.0
        goal = np.array((7.0, goal_y))
        goal_yaw = 0.0
        path = corridor_path(columns, START_XY, goal)
        if path is None and abs(goal_y) > 0.0:
            goal = np.array((7.0, 0.0))
            path = corridor_path(columns, START_XY, goal)
    if path is None:
        goal = full_corridor[np.argmin(abs(full_corridor[:, 0] - goal[0]))].copy()
        path = corridor_path(columns, START_XY, goal)
    if path is None:
        return []
    heading = np.arctan2(*np.gradient(path, axis=0)[:, ::-1].T)
    base_speed = float(rng.uniform(v_min, v_max))
    d_heading = (
        np.abs(np.gradient(np.unwrap(heading))) if len(heading) >= 2 else np.zeros_like(heading)
    )
    speed = base_speed * np.clip(1.0 - 0.6 * d_heading, 0.65, 1.0)
    if local_goal:
        n_ramp = min(3, len(heading))
        heading[-n_ramp:] = np.linspace(heading[-n_ramp], goal_yaw, n_ramp)
        speed[-n_ramp:] *= np.linspace(1.0, 0.0, n_ramp)
    path_segs = np.linalg.norm(np.diff(path, axis=0), axis=-1) if len(path) >= 2 else np.zeros(0)
    cum_s = np.concatenate(([0.0], np.cumsum(path_segs))) if len(path) >= 2 else np.zeros(1)
    # Disable the 0.85 ms real-time wall-clock A* cutoff during offline demo collection
    # so search terminates deterministically on max_expansions regardless of CPU load.
    planner = HybridFootstepPlanner(
        use_sampler=False,
        step_triggered_hold=True,
        astar_horizon_steps=6,
        lookahead_m=2.50,
        astar_lookahead_m=1.95,
        astar_max_expansions=500,
        astar_time_budget_ms=1e6,
    )
    if local_goal:
        planner.set_path(SE2Path(xy=path, psi=heading, v_ref=speed))
    sensor = CylinderSensors(1, device, seed, degradation=bool(seed % 2))
    init_yaw = 0.0 if local_goal else init_yaw_vel
    c0, s0 = math.cos(init_yaw), math.sin(init_yaw)
    feet = np.array(
        [
            (START_XY[0] - 0.125 * s0, START_XY[1] + 0.125 * c0, 0.0),
            (START_XY[0] + 0.125 * s0, START_XY[1] - 0.125 * c0, 0.0),
        ]
    )
    yaws = np.array([init_yaw, init_yaw], dtype=np.float64)

    def vel_heading_cmd(st_xy: np.ndarray, cur_yaw: float) -> tuple[float, float]:
        p_idx = int(np.argmin(np.linalg.norm(path - st_xy, axis=-1)))
        s_tgt = min(float(cum_s[-1]), float(cum_s[p_idx]) + 1.60)
        lh_idx = min(len(path) - 1, int(np.searchsorted(cum_s, s_tgt, side="left")))
        dx_lh = float(path[lh_idx, 0] - st_xy[0])
        dy_lh = float(path[lh_idx, 1] - st_xy[1])
        bearing = math.atan2(dy_lh, dx_lh) if math.hypot(dx_lh, dy_lh) > 0.20 else float(heading[lh_idx])
        wz_val = float(np.clip(1.2 * float(wrap_to_pi_np(bearing - cur_yaw)), -0.60, 0.60))
        spd_val = float(base_speed * np.clip(1.0 - 0.35 * abs(wz_val), 0.72, 1.0))
        return spd_val, wz_val

    if not local_goal:
        init_spd, init_wz = vel_heading_cmd(START_XY, init_yaw)
        planner.set_ego_intent(
            make_ego_intent_np(mode=0, v_x=init_spd, v_y=0.0, w_z=init_wz, stop_req=0.0)
        )
    first_mode = planner.choose_initial_swing_mode(feet[0], yaws[0], feet[1], yaws[1])
    stance_foot = FOOT_RIGHT if first_mode == MODE_LEFT_SWING else FOOT_LEFT
    last_stance, last_yaw = feet[FOOT_LEFT].copy(), float(yaws[FOOT_LEFT])
    previous = []
    prev_step_dur = 0.42
    delta = np.zeros(3, dtype=np.float32)
    now = 0.0
    records = []
    event_ids = set(rng.choice(steps, max(1, round(0.15 * steps / 0.85)), replace=False).tolist())
    inject_stop = bool(rng.random() < 0.95)
    stop_at_start = False
    if inject_stop:
        if local_goal:
            hi_k = min(steps - 2, 10) if steps >= min_steps + 1 else (steps - 1)
            stop_trigger_k = (
                int(rng.integers(max(min_steps - 1, hi_k - 1), hi_k + 1))
                if hi_k >= min_steps
                else hi_k
            )
        else:
            stop_trigger_k = (steps - 2) if steps >= min_steps + 1 else (steps - 1)
        stop_at_start = bool(stop_trigger_k >= min_steps and rng.random() < 0.30)
        if not stop_at_start:
            event_ids.add(stop_trigger_k)
    else:
        stop_trigger_k = -1
    stop_active = False

    def build_stop_intent() -> np.ndarray:
        if local_goal:
            torso_goal, angle = world_to_local_pose_np(np.array([*goal, 0.0]), goal_yaw, stance, yaw)
            return make_ego_intent_np(
                mode=1,
                v_x=0.0,
                local_goal_xy=torso_goal[:2],
                local_goal_yaw=angle,
                stop_req=1.0,
            )
        return make_ego_intent_np(mode=0, v_x=0.0, v_y=0.0, w_z=0.0, stop_req=1.0)

    def dcm_for_step(phase: float, stop_req: bool, speed_nom: float) -> np.ndarray:
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        if k == 0 and phase == 0.0:
            xi_lx = 0.025
        elif stop_req and phase == 0.0:
            xi_lx = 0.020
        else:
            xi_lx = float(np.clip(0.14 * speed_nom, 0.03, 0.10))
        xi_ly = 0.042 if swing == FOOT_LEFT else -0.042
        return stance[:2] + np.array((c_y * xi_lx - s_y * xi_ly, s_y * xi_lx + c_y * xi_ly))

    def sense(dt, switched):
        advance_cylinders(columns_device, dt)
        torso = (pelvis[None] + (0, 0, 0.044), rpy_extrinsic_xyz_to_mat(0, 0, yaw)[None])
        sensor.update(
            columns_device,
            now,
            dt,
            torso,
            torso,
            stance[None],
            np.array([yaw]),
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
        obs_active_u1_local: np.ndarray | None = None,
        obs_active_u1_yaw: float | None = None,
        stop_req: bool = False,
        recorded_intent: np.ndarray | None = None,
    ):
        if recorded_intent is not None:
            intent = recorded_intent.copy()
        elif local_goal:
            torso_goal, angle = world_to_local_pose_np(np.array([*goal, 0.0]), goal_yaw, stance, yaw)
            intent = make_ego_intent_np(
                mode=1,
                v_x=0.0 if stop_req else cur_speed,
                local_goal_xy=torso_goal[:2],
                local_goal_yaw=angle,
                stop_req=stop_req,
            )
        elif stop_req:
            intent = make_ego_intent_np(mode=0, v_x=0.0, v_y=0.0, w_z=0.0, stop_req=1.0)
        else:
            intent = make_ego_intent_np(mode=0, v_x=cur_speed, v_y=0.0, w_z=cur_wz, stop_req=0.0)
        is_start = k == 0 and phase == 0
        ref_foot = FOOT_LEFT if is_start else stance_foot
        v_obs = 0.35 * v_ref_vec if (stop_req and phase == 0.0) else v_ref_vec
        obs = planner._build_obs_state_34(
            MODE_DS_STOP if is_start else mode,
            1.0 if is_start else phase,
            0.0 if is_start else obs_t1_dur,
            feet[ref_foot],
            yaws[ref_foot],
            feet[1 - ref_foot],
            yaws[1 - ref_foot],
            dcm_for_step(phase, stop_req, cur_speed_nom),
            com_pos_xy=pelvis[:2],
            com_vel_xy=v_obs,
            active_u1_local=None if is_start else obs_active_u1_local,
            active_u1_yaw=None if is_start else obs_active_u1_yaw,
        )
        if obs_dim == 40:
            obs = np.pad(obs, (0, 6))
        labels, valid = _encode_labels(plan.steps, stance, yaw)
        grid = sensor.grids[0].get_local_grid().copy()
        return {
            "local_grid": grid,
            "obs_state": obs,
            "ego_intent": intent,
            "step_delta": frame_delta.copy(),
            "prev_plan_shifted": PlanKStep(tuple(past[:6])).encode_history(stance, yaw, swing),
            "steps": labels,
            "step_mask": valid,
            "first_left": swing == FOOT_LEFT,
            "blind": _truth_grid(columns_device[0].cpu().numpy(), stance, yaw),
            "event": phase > 0,
        }

    def plan_at(phase, swing_position, *, active_intent: np.ndarray | None = None, stop_req: bool = False):
        if active_intent is not None:
            planner._path = None
            planner._path_terminal_pair = None
            planner.set_ego_intent(active_intent)
        tubes = [
            DynamicObstacleTube(
                pos_xy=row[:2], vel_xy=row[4:6], radius=row[2], height=row[3], t0=now
            )
            for row in columns_device[0].cpu().numpy()
            if row[2] > 0
        ]
        return planner.plan_step(
            mode,
            feet[0],
            yaws[0],
            feet[1],
            yaws[1],
            phi=phase,
            t_now=now,
            xi_dcm=dcm_for_step(phase, stop_req, cur_speed_nom),
            p_swing_est=swing_position,
            step_id=k,
            obstacles=tubes,
            force_astar=True,
        )

    for k in range(steps):
        swing = 1 - stance_foot
        mode = MODE_LEFT_SWING if swing == FOOT_LEFT else MODE_RIGHT_SWING
        stance, yaw = feet[stance_foot].copy(), yaws[stance_foot]
        pelvis = 0.5 * feet.sum(axis=0) + (0, 0, 0.757)
        if local_goal:
            path_idx = int(np.argmin(np.linalg.norm(path - stance[:2], axis=-1)))
            cur_speed_nom = float(speed[path_idx])
            cur_wz = 0.0
        else:
            cur_speed_nom, cur_wz = vel_heading_cmd(stance[:2], yaw)
        cur_speed = 0.0 if stop_active else cur_speed_nom
        v_ref_vec = cur_speed_nom * np.array((math.cos(yaw), math.sin(yaw)))
        step_pos, step_yaw = world_to_local_pose_np(stance, yaw, last_stance, last_yaw)
        delta[:] = (*step_pos[:2], step_yaw)
        stance_changed = k > 0 or stance_foot != FOOT_LEFT

        sense(0.0, stance_changed)
        if (not stop_active) and stop_at_start and k == stop_trigger_k:
            stop_active = True
            cur_speed = 0.0
        if stop_active:
            active_intent_cur: np.ndarray | None = build_stop_intent()
        elif not local_goal:
            active_intent_cur = make_ego_intent_np(
                mode=0, v_x=cur_speed, v_y=0.0, w_z=cur_wz, stop_req=0.0
            )
        else:
            active_intent_cur = None
        plan = plan_at(0.0, feet[swing], active_intent=active_intent_cur, stop_req=stop_active)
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
                obs_active_u1_local=nom_u1_local,
                obs_active_u1_yaw=0.0,
                stop_req=stop_active,
                recorded_intent=active_intent_cur,
            )
        )
        t1 = plan.steps[0].step_duration
        count = round(t1 / 0.02)
        if (not stop_active) and (not stop_at_start) and k == stop_trigger_k:
            stop_phase = rng.uniform(0.71, 0.86) if rng.random() < 0.70 else rng.uniform(0.22, 0.55)
            event_tick = min(max(2, int(count * stop_phase)), max(2, count - 1))
        else:
            event_tick = max(2, int(count * rng.uniform(0.22, 0.80)))
        for tick in range(1, count + 1):
            now += 0.02
            phase = tick / count
            sense(0.02, False)
            if (not stop_active) and k in event_ids and tick == event_tick:
                sw = feet[swing] + phase * (plan.steps[0].pos - feet[swing])
                pre_u1_local, pre_u1_yaw = world_to_local_pose_np(
                    plan.steps[0].pos, plan.steps[0].yaw, stance, yaw
                )
                pre_t1_dur = float(plan.steps[0].step_duration)
                if k == stop_trigger_k:
                    stop_active = True
                    cur_speed = 0.0
                    stop_intent_cur = build_stop_intent()
                    update = plan_at(phase, sw, active_intent=stop_intent_cur, stop_req=True)
                    if update.mode != MODE_DS_STOP:
                        records.append(
                            record(
                                update,
                                phase,
                                plan.steps,
                                np.zeros(3, dtype=np.float32),
                                obs_t1_dur=pre_t1_dur,
                                obs_active_u1_local=pre_u1_local,
                                obs_active_u1_yaw=float(pre_u1_yaw),
                                stop_req=True,
                                recorded_intent=stop_intent_cur,
                            )
                        )
                        plan = update
                else:
                    update = plan_at(phase, sw, active_intent=active_intent_cur, stop_req=False)
                    if update.mode != MODE_DS_STOP:
                        records.append(
                            record(
                                update,
                                phase,
                                plan.steps,
                                np.zeros(3, dtype=np.float32),
                                obs_t1_dur=pre_t1_dur,
                                obs_active_u1_local=pre_u1_local,
                                obs_active_u1_yaw=float(pre_u1_yaw),
                                stop_req=False,
                                recorded_intent=active_intent_cur,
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


def _collect_single_sequence(
    args: tuple[int, int, int, int, int, str, tuple[float, float]],
) -> tuple[int, int, list[dict[str, np.ndarray | bool]]]:
    i, seed, obs_dim, min_steps, max_steps, device, speed_range = args
    for attempt in range(8):
        scene_seed = seed + 100 * i + attempt
        steps = int(np.random.default_rng(scene_seed).integers(min_steps, max_steps + 1))
        records = _demonstrate(
            scene_seed,
            LAYOUTS[(i // 2) % len(LAYOUTS)],
            bool(i % 2),
            steps,
            obs_dim,
            device,
            speed_range=speed_range,
            min_steps=min_steps,
        )
        if sum(not record["event"] for record in records) >= min_steps:
            return i, scene_seed, records
    raise RuntimeError(f"Failed to collect demo sequence for curriculum index {i}")


def collect_demonstrations(
    seed: int,
    sequences: int,
    obs_dim: int,
    device: str = "cpu",
    *,
    min_steps: int = 8,
    max_steps: int = 16,
    workers: int | None = None,
    speed_range: tuple[float, float] = DEFAULT_SPEED_RANGE,
) -> dict[str, np.ndarray]:
    speed_range = _validate_speed_range(speed_range)
    if sequences < 4 or sequences % 2:
        raise ValueError("Use an even number of sequences (at least four) to stratify both splits")
    if workers is None:
        workers = min(32, os.cpu_count() or 1)
    if isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be at least 1")
    if workers == 1:
        results = [
            _collect_single_sequence((i, seed, obs_dim, min_steps, max_steps, device, speed_range))
            for i in range(sequences)
        ]
    else:
        tasks = [
            (i, seed, obs_dim, min_steps, max_steps, "cpu", speed_range) for i in range(sequences)
        ]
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
        keep = (
            torch.rand((1, result.shape[1], 1), device=result.device) >= xi_dropout_prob
        ).to(result.dtype)
        result[..., 34:40] = result[..., 34:40] * keep
    return result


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
    calibrated_loss: bool | None = None,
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
    use_calibrated = bool(augment) if calibrated_loss is None else bool(calibrated_loss)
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
            inputs = [obs_state[t] if key == "obs_state" else data[key][t] for key in INPUTS[:-1]]
            raw, next_hidden = model(*inputs, history[t], hidden)
            hidden = torch.where(mask[:, None], next_hidden, hidden)
            label = data["steps"][t]
            valid = data["step_mask"][t]
            sign = torch.where(label[..., 1] >= 0, 1.0, -1.0)
            target = physical_to_pretanh_torch(label[..., :4], sign_y=sign)
            ds = data["obs_state"][t, :, 2]

            if use_calibrated:
                pi, mean, log_std, stop, first = split_raw_sampler_output_torch(
                    raw,
                    horizon_steps=EGO_HORIZON,
                    log_std_min=float(train_log_std_min),
                )
                nll = 0.5 * ((target[:, None] - mean) * (-log_std).exp()).square() + log_std
                beta_nll_term = ((2.0 * float(beta_nll) * log_std.detach()).exp() * nll).mean(
                    dim=-1
                )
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
                mode_loss = (
                    (0.5 * beta_nll_term + 4.0 * phys_w + 0.5 * stop_loss) * vf[:, None]
                ).sum(dim=-1) / v_cnt
                winner = mode_loss.detach().argmin(dim=-1)
                chosen = mode_loss.gather(1, winner[:, None])[:, 0]
                win_phys = pred_phys_all.gather(
                    1, winner[:, None, None, None].expand(-1, 1, EGO_HORIZON, 4)
                )[:, 0]
                dy_sum_pred = (win_phys[..., 2] * vf).sum(dim=-1)
                dy_sum_true = (label[..., 2] * vf).sum(dim=-1)
                dy_sum_err = F.smooth_l1_loss(dy_sum_pred, dy_sum_true, beta=0.10, reduction="none")
                pi_ce = F.cross_entropy(pi, winner, label_smoothing=0.05, reduction="none")
                step_loss = chosen + 0.20 * pi_ce + 3.0 * dy_sum_err
                step_loss = step_loss + 0.5 * ds * F.binary_cross_entropy_with_logits(
                    first[:, 0],
                    data["first_left"][t].float(),
                    reduction="none",
                )
                if augment:
                    unseen = F.avg_pool2d(data["local_grid"][t, :, 3:4], 4) < 0.15
                    target_occ = F.max_pool2d(data["blind"][t].float(), 4)
                    errors = F.binary_cross_entropy_with_logits(
                        model.blind_occupancy_logits(hidden), target_occ, reduction="none"
                    )
                    step_loss = step_loss + 0.1 * (errors * unseen).mean(dim=(1, 2, 3))
                    if hook_handle is not None and gf_box:
                        gf_out = gf_box[-1]
                        gf_norm = torch.sqrt(gf_out.square().sum(dim=-1) + 1.0e-8)
                        gf_excess = (gf_norm - float(grid_feat_norm_cap)).clamp_min(0.0)
                        step_loss = step_loss + float(grid_feat_reg_weight) * gf_excess.square()
            else:
                pi, mean, log_std, stop, first = split_raw_sampler_output_torch(
                    raw, horizon_steps=EGO_HORIZON
                )
                err = 0.5 * ((target[:, None] - mean) * (-log_std).exp()).square() + log_std
                xy = (err.mean(dim=-1) * valid[:, None]).sum(dim=-1)
                stop_loss = F.binary_cross_entropy_with_logits(
                    stop[..., 0],
                    label[:, None, :, 4].expand_as(stop[..., 0]),
                    reduction="none",
                )
                mode_loss = (xy + (stop_loss * valid[:, None]).sum(dim=-1)) / valid.sum(
                    dim=-1, keepdim=True
                ).clamp_min(1)
                winner = mode_loss.detach().argmin(dim=-1)
                chosen = mode_loss.gather(1, winner[:, None])[:, 0]
                step_loss = chosen + F.cross_entropy(pi, winner, reduction="none")
                step_loss = step_loss + ds * F.binary_cross_entropy_with_logits(
                    first[:, 0],
                    data["first_left"][t].float(),
                    reduction="none",
                )
            loss = loss + (step_loss * mask).sum()
    finally:
        if hook_handle is not None:
            hook_handle.remove()
    return loss / active.sum().clamp_min(1)
