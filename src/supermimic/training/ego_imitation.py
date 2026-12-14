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
    OMNI_LAYOUTS,
    advance_cylinders,
    sample_path_scenario,
)
from supermimic.envs.ego_training_sensors import CylinderSensors
from supermimic.kinematics.ego_sensor_geometry import rpy_extrinsic_xyz_to_mat
from supermimic.planner.ego_sampler_np import (
    EGO_HORIZON,
    EGO_INPUT_NAMES,
    EGO_PATH_LOOKAHEAD_M,
    EGO_PATH_NUM_WAYPOINTS,
    PlanKStep,
)
from supermimic.planner.hybrid_planner import HybridFootstepPlanner
from supermimic.planner.path_utils import SE2Path, resample_ref_path_5d_np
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


def build_decoupled_ref_path_np(
    path_se2: SE2Path,
    p_td_xy: np.ndarray,
    psi_td: float,
    *,
    s_cursor: float,
    rng: np.random.Generator,
    is_omni: bool = False,
    is_stationary: bool = False,
    is_terminal: bool = True,
    stop_req: bool = False,
    p_mid_xy: np.ndarray | None = None,
    mid_yaw: float | None = None,
) -> np.ndarray:
    """Build ``local_ref_path (12, 5)`` using the §5.2 50/50 accurate/coarse decoupled rule."""
    if stop_req:
        return resample_ref_path_5d_np(
            path_se2,
            p_td_xy,
            psi_td,
            s_cursor=s_cursor,
            num_waypoints=EGO_PATH_NUM_WAYPOINTS,
            lookahead_m=EGO_PATH_LOOKAHEAD_M,
            stop_req=True,
            p_mid_xy=p_mid_xy,
            mid_yaw=mid_yaw,
            is_terminal=True,
        )

    if rng.random() < 0.50:
        if is_stationary:
            return resample_ref_path_5d_np(
                path_se2,
                p_td_xy,
                psi_td,
                s_cursor=s_cursor,
                num_waypoints=EGO_PATH_NUM_WAYPOINTS,
                lookahead_m=EGO_PATH_LOOKAHEAD_M,
                stop_req=False,
                is_terminal=is_terminal,
            )
        p_start = np.asarray(p_td_xy if p_mid_xy is None else p_mid_xy, dtype=np.float64)[:2]
        s_anchor = min(float(path_se2.s_end), float(s_cursor) + EGO_PATH_LOOKAHEAD_M)
        p_anchor, psi_anchor = _eval_se2_at_s(path_se2, s_anchor)
        if is_omni:
            psi_coarse = np.array([psi_anchor, psi_anchor], dtype=np.float64)
        else:
            dxy = p_anchor - p_start
            tan_yaw = (
                math.atan2(float(dxy[1]), float(dxy[0]))
                if math.hypot(float(dxy[0]), float(dxy[1])) > 1e-4
                else psi_anchor
            )
            psi_coarse = np.array([tan_yaw, tan_yaw], dtype=np.float64)
        coarse_se2 = SE2Path(
            xy=np.vstack((p_start, p_anchor)),
            psi=psi_coarse,
            v_ref=np.zeros(2, dtype=np.float64),
        )
        coarse_is_terminal = bool(is_terminal and s_anchor >= float(path_se2.s_end) - 1e-5)
        return resample_ref_path_5d_np(
            coarse_se2,
            p_td_xy,
            psi_td,
            s_cursor=0.0,
            num_waypoints=EGO_PATH_NUM_WAYPOINTS,
            lookahead_m=EGO_PATH_LOOKAHEAD_M,
            stop_req=False,
            is_terminal=coarse_is_terminal,
        )

    if is_omni:
        return resample_ref_path_5d_np(
            path_se2,
            p_td_xy,
            psi_td,
            s_cursor=s_cursor,
            num_waypoints=EGO_PATH_NUM_WAYPOINTS,
            lookahead_m=EGO_PATH_LOOKAHEAD_M,
            stop_req=False,
            is_terminal=is_terminal,
        )

    off_x = float(rng.uniform(-0.20, 0.20))
    off_y = float(rng.uniform(-0.20, 0.20))
    c_td, s_td = math.cos(float(psi_td)), math.sin(float(psi_td))
    p_jit = np.asarray(p_td_xy, dtype=np.float64)[:2] + np.array(
        [c_td * off_x - s_td * off_y, s_td * off_x + c_td * off_y],
        dtype=np.float64,
    )
    psi_jit = float(psi_td) + float(rng.uniform(-math.radians(12.0), math.radians(12.0)))
    lh = float(rng.uniform(1.8, EGO_PATH_LOOKAHEAD_M))
    return resample_ref_path_5d_np(
        path_se2,
        p_jit,
        psi_jit,
        s_cursor=s_cursor,
        num_waypoints=EGO_PATH_NUM_WAYPOINTS,
        lookahead_m=lh,
        stop_req=False,
        is_terminal=is_terminal,
    )


def _demonstrate(
    seed: int,
    family: str,
    steps: int,
    obs_dim: int,
    device: str,
    min_steps: int = 8,
):
    rng = np.random.default_rng(seed)
    scenario = sample_path_scenario(seed, family, density=float(rng.uniform(0.05, 0.45)))
    columns = scenario["columns"]
    path = scenario["path_xy"]
    path_psi = scenario["path_psi"]
    path_s = scenario["path_s"]
    is_omni = bool(scenario["is_omni"])
    is_stationary = bool(scenario["is_stationary"])
    is_terminal = bool(scenario["is_terminal"])
    init_yaw = float(scenario["init_yaw"])

    columns_device = torch.tensor(columns[None], device=device)
    if is_stationary:
        nom_v = np.zeros(len(path), dtype=np.float64)
    else:
        nom_v = np.full(len(path), 0.50, dtype=np.float64)
        if is_terminal:
            n_ramp = min(3, len(nom_v))
            nom_v[-n_ramp:] *= np.linspace(1.0, 0.0, n_ramp)
    path_se2 = SE2Path(xy=path, psi=path_psi, v_ref=nom_v, s=path_s)

    # Disable the 0.85 ms real-time wall-clock A* cutoff during offline demo collection
    # so search terminates deterministically on max_expansions regardless of CPU load.
    planner = HybridFootstepPlanner(
        use_sampler=False,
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
    feet = np.array(
        [
            (path[0, 0] - 0.125 * s0, path[0, 1] + 0.125 * c0, 0.0),
            (path[0, 0] + 0.125 * s0, path[0, 1] - 0.125 * c0, 0.0),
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
    inject_stop = (not is_omni) and bool(rng.random() < 0.95)
    stop_at_start = False
    if inject_stop:
        if is_terminal:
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

    def motion_state_at(s_cur: float, st_yaw: float) -> tuple[np.ndarray, np.ndarray]:
        if is_stationary:
            return np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
        s_end = float(path_se2.s_end)
        s_a = max(0.0, min(s_cur, s_end - 0.35))
        s_b = min(s_end, s_a + 0.35)
        p_a, _ = _eval_se2_at_s(path_se2, s_a)
        p_b, _ = _eval_se2_at_s(path_se2, s_b)
        dxy = p_b - p_a
        dist = math.hypot(float(dxy[0]), float(dxy[1]))
        tan_w = dxy / dist if dist > 1e-6 else np.array((math.cos(st_yaw), math.sin(st_yaw)))
        idx = int(np.clip(np.searchsorted(path_se2.s, s_cur, side="left"), 0, len(nom_v) - 1))
        spd = float(nom_v[idx])
        if family == "omni_lateral_strafe":
            spd = min(spd, 0.30)
        elif family == "omni_backward_escape":
            spd = min(spd, 0.35)
        v_w = spd * tan_w
        c_y, s_y = math.cos(st_yaw), math.sin(st_yaw)
        v_loc = np.array((c_y * v_w[0] + s_y * v_w[1], -s_y * v_w[0] + c_y * v_w[1]))
        return v_w, v_loc

    def dcm_for_step(phase: float, stop_req: bool, v_loc: np.ndarray) -> np.ndarray:
        c_y, s_y = math.cos(yaw), math.sin(yaw)
        if is_stationary:
            xi_lx = 0.0
            xi_ly = 0.042 if swing == FOOT_LEFT else -0.042
        elif stop_req and phase == 0.0:
            xi_lx = 0.020 if v_loc[0] >= -0.05 else -0.020
            xi_ly = 0.042 if swing == FOOT_LEFT else -0.042
        elif k == 0 and phase == 0.0:
            if v_loc[0] < -0.10:
                xi_lx = -0.035
            elif abs(v_loc[1]) > abs(v_loc[0]) + 0.05:
                xi_lx = 0.0
            else:
                xi_lx = 0.025
            xi_ly = (0.042 if swing == FOOT_LEFT else -0.042) + float(
                np.clip(0.06 * v_loc[1], -0.025, 0.025)
            )
        else:
            if v_loc[0] < -0.10:
                xi_lx = float(np.clip(0.14 * v_loc[0], -0.055, -0.030))
            elif abs(v_loc[1]) > abs(v_loc[0]) + 0.05:
                xi_lx = float(np.clip(0.10 * v_loc[0], -0.03, 0.03))
            else:
                xi_lx = float(np.clip(0.14 * v_loc[0], 0.03, 0.10))
            xi_ly = (0.042 if swing == FOOT_LEFT else -0.042) + float(
                np.clip(0.06 * v_loc[1], -0.025, 0.025)
            )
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
        p_mid_xy: np.ndarray,
        mid_yaw: float,
        obs_active_u1_local: np.ndarray | None = None,
        obs_active_u1_yaw: float | None = None,
        stop_req: bool = False,
    ):
        local_ref_path = build_decoupled_ref_path_np(
            path_se2,
            stance[:2],
            yaw,
            s_cursor=planner.path_s_cursor,
            rng=rng,
            is_omni=is_omni,
            is_stationary=is_stationary,
            is_terminal=is_terminal,
            stop_req=stop_req,
            p_mid_xy=p_mid_xy,
            mid_yaw=mid_yaw,
        )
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
            "is_omni": is_omni,
        }

    def plan_at(phase, swing_position, *, stop_req: bool = False):
        if stop_req and not planner._stop_req:
            planner._stop_req = True
            planner._stop_req_flipped = True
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
            xi_dcm=dcm_for_step(phase, stop_req, v_loc_vec),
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
        s_est, _, _ = path_se2.project_cursor(
            0.5 * (feet[0, :2] + feet[1, :2]), s_min=planner.path_s_cursor
        )
        v_ref_vec, v_loc_vec = motion_state_at(s_est, yaw)
        step_pos, step_yaw = world_to_local_pose_np(stance, yaw, last_stance, last_yaw)
        delta[:] = (*step_pos[:2], step_yaw)
        stance_changed = k > 0 or stance_foot != FOOT_LEFT

        sense(0.0, stance_changed)
        if (not stop_active) and stop_at_start and k == stop_trigger_k:
            stop_active = True
        plan = plan_at(0.0, feet[swing], stop_req=stop_active)
        if plan.mode == MODE_DS_STOP:
            break
        nom_lat = G1_NOMINAL_STANCE_WIDTH if mode == MODE_LEFT_SWING else -G1_NOMINAL_STANCE_WIDTH
        nom_u1_local = np.array((0.0, nom_lat, 0.0), dtype=np.float64)
        mid_xy0 = 0.5 * (feet[0, :2] + feet[1, :2])
        mid_yaw0 = float(wrap_to_pi_np(yaws[0] + 0.5 * wrap_to_pi_np(yaws[1] - yaws[0])))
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
                if k == stop_trigger_k:
                    stop_active = True
                    update = plan_at(phase, sw, stop_req=True)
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
                                stop_req=True,
                            )
                        )
                        plan = update
                else:
                    update = plan_at(phase, sw, stop_req=False)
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
                                stop_req=False,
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


def _allocate_curriculum_families(sequences: int) -> list[str]:
    """Deterministically stratify sequences as 75% forward (6 layouts) + 25% omni (10/8/7%)."""
    weights = (0.75, 0.10, 0.08, 0.07)
    raw = [sequences * w for w in weights]
    counts = [math.floor(x) for x in raw]
    remainder = sequences - sum(counts)
    if remainder > 0:
        order = sorted(range(len(weights)), key=lambda idx: (raw[idx] - counts[idx], -idx), reverse=True)
        for idx in order[:remainder]:
            counts[idx] += 1

    # Interleave evenly via cumulative-deficit scheduling so train/val splits stay balanced.
    buckets = ("forward", *OMNI_LAYOUTS)
    assigned = [0, 0, 0, 0]
    fwd_cursor = 0
    families: list[str] = []
    for pos in range(sequences):
        frac = (pos + 1) / float(sequences)
        best_b = max(
            (b for b in range(4) if assigned[b] < counts[b]),
            key=lambda b: (counts[b] * frac - assigned[b], -b),
        )
        assigned[best_b] += 1
        if buckets[best_b] == "forward":
            families.append(LAYOUTS[fwd_cursor % len(LAYOUTS)])
            fwd_cursor += 1
        else:
            families.append(buckets[best_b])
    return families


def _collect_single_sequence(
    args: tuple[int, int, str, int, int, int, str],
) -> tuple[int, int, list[dict[str, np.ndarray | bool]]]:
    i, seed, family, obs_dim, min_steps, max_steps, device = args
    min_req = min(2, min_steps) if family in OMNI_LAYOUTS else min_steps
    for attempt in range(8):
        scene_seed = seed + 100 * i + attempt
        steps = int(np.random.default_rng(scene_seed).integers(min_steps, max_steps + 1))
        records = _demonstrate(
            scene_seed,
            family,
            steps,
            obs_dim,
            device,
            min_steps=min_steps,
        )
        if sum(not record["event"] for record in records) >= min_req:
            return i, scene_seed, records
    raise RuntimeError(f"Failed to collect demo sequence for curriculum index {i} ({family})")


def collect_demonstrations(
    seed: int,
    sequences: int,
    obs_dim: int,
    device: str = "cpu",
    *,
    min_steps: int = 8,
    max_steps: int = 16,
    workers: int | None = None,
) -> dict[str, np.ndarray]:
    if sequences < 4:
        raise ValueError("Use at least 4 sequences to stratify forward/omni and train/val splits")
    if workers is None:
        workers = min(32, os.cpu_count() or 1)
    if isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be at least 1")
    families = _allocate_curriculum_families(sequences)
    if workers == 1:
        results = [
            _collect_single_sequence((i, seed, families[i], obs_dim, min_steps, max_steps, device))
            for i in range(sequences)
        ]
    else:
        tasks = [
            (i, seed, families[i], obs_dim, min_steps, max_steps, "cpu")
            for i in range(sequences)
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


def _augment_local_ref_path(
    local_ref_path: torch.Tensor,
    is_omni: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply mild coordinate/yaw jitter to non-omni, non-terminal waypoints only."""
    result = local_ref_path.clone()
    non_term = result[..., 4] < 0.5
    if is_omni is not None:
        omni_mask = is_omni.bool()
        non_omni = (~omni_mask)[None, :, None] if omni_mask.ndim == 1 else (~omni_mask)[..., None]
        wp_mask = non_omni & non_term
    else:
        wp_mask = non_term
    xy_noise = 0.015 * (2.0 * torch.rand_like(result[..., :2]) - 1.0)
    result[..., :2] = result[..., :2] + xy_noise * wp_mask.unsqueeze(-1).to(result.dtype)
    psi = torch.atan2(result[..., 3], result[..., 2])
    psi = psi + 0.03 * (2.0 * torch.rand_like(psi) - 1.0) * wp_mask.to(result.dtype)
    result[..., 2] = torch.where(wp_mask, psi.cos(), result[..., 2])
    result[..., 3] = torch.where(wp_mask, psi.sin(), result[..., 3])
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
    local_ref_path = (
        _augment_local_ref_path(data["local_ref_path"], data.get("is_omni"))
        if augment
        else data["local_ref_path"]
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
            inputs = [
                obs_state[t]
                if key == "obs_state"
                else (local_ref_path[t] if key == "local_ref_path" else data[key][t])
                for key in INPUTS[:-1]
            ]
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
