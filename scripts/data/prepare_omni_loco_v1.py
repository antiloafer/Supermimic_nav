"""Prepare the V1 Omnidirectional Agile Walking motion library and CPU deploy lookup table.

Supports both:
  1. ``--lafan-npz-dir`` (flat-ground deploy-safe sub-clip slicer across LAFAN1 50 Hz ``.npz`` clips);
  2. ``--bones-raw-dir`` (optional streaming BONES-SEED 120 Hz locomotion CSV selector + converter);
  3. Exact grounded ``KNEES_BENT_KEYFRAME`` symmetric quiet-stand clip + damped-least-squares MuJoCo leg IK
     fallback for sparse/empty cardinal backward/sidestep/turn & boundary voxels when BONES-SEED is absent;
  4. Exact sagittal-plane mirroring (``mirror_compact_ref``) guaranteeing ``p(vy, wz) == p(-vy, -wz)``;
  5. Precomputed ``build_omni_index`` saved into ``--out-lib`` (``.pt``) and ``--out-deploy`` (``.npz``).

Example:
  uv run python scripts/data/prepare_omni_loco_v1.py \
      --lafan-npz-dir data/npz/lafan1 \
      --out-lib data/library/loco_v1_compact.pt \
      --out-deploy deploy_artifacts/loco_v1_deploy_table.npz
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import tyro
from scipy.ndimage import binary_erosion, minimum_filter1d, uniform_filter1d
from scipy.spatial.transform import Rotation

from supermimic.data.motion_convert import (
    G1_JOINT_NAMES,
    _so3_derivative,
    forward_kinematics,
    load_csv,
    load_g1_model,
    quat_wxyz_to_xyzw,
    resample_motion,
)
from supermimic.data.omni_mirror import mirror_compact_ref
from supermimic.data.vel_command_filter import project_feasible_vel_numpy
from supermimic.data.vel_synthesizer import (
    build_omni_index,
    build_symmetric_stand_ref71,
    save_deploy_table_npz,
)
from supermimic.envs.mdp.vel_commands import (
    NUM_FEASIBLE_BINS,
    NUM_VOXEL_BINS,
    STAND_BIN_INDEX,
    AdaptiveOmniCommandSampler,
)

FPS: float = 50.0
DT: float = 1.0 / FPS

LOCO_POSITIVE_KEYWORDS: tuple[str, ...] = (
    "walk", "sideway", "sidestep", "strafe", "backward", "retro", "turn", "pivot", "jog", "march", "idle", "stand"
)
BONES_EXCLUDE_KEYWORDS: tuple[str, ...] = (
    "bed", "bike", "chair", "climb", "com_up_50cm", "sitting", "step_on", "seat", "table", "_sit_", "sit_",
    "ladder", "crutch", "_bed_", "_ride_", "scooter", "stepdown", "box", "fall_from", "on_1m", "off_1m",
    "230m", "jump_over", "lift_crate", "stair", "walking_on_edge", "push_obstacle", "acrobatics_",
    "cartwheel", "handstand", "safety_roll", "kozak_dance", "jump_to_shoulder_roll", "monkey_jump",
    "off_50cm", "fence", "look_over",
)


def select_bones_loco_csvs(bones_raw_dir: Path) -> list[Path]:
    """Filter BONES-SEED raw CSV paths to flat-ground locomotion & idle clips."""
    out = []
    for p in sorted(bones_raw_dir.glob("**/*.csv")):
        low = p.stem.lower()
        if any(bad in low for bad in BONES_EXCLUDE_KEYWORDS):
            continue
        if any(good in low for good in LOCO_POSITIVE_KEYWORDS):
            out.append(p)
    return out


def _slice_clean_segments_from_arrays(
    stem: str,
    body_names: list[str],
    body_pos_w: np.ndarray,
    body_quat_w: np.ndarray,
    body_lin_vel_w: np.ndarray,
    body_ang_vel_w: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    q0: np.ndarray,
    jnt_range: np.ndarray,
    min_frames: int = 100,
) -> list[tuple[str, np.ndarray]]:
    """Apply flat-ground deploy-safe locomotion gates and return ``(seg_name, ref_71_fp32)`` slices."""
    pel = body_names.index("pelvis")
    pos = body_pos_w[:, pel].astype(np.float64)
    quat = body_quat_w[:, pel].astype(np.float64)
    quat /= np.maximum(np.linalg.norm(quat, axis=-1, keepdims=True), 1.0e-8)
    lin_w = body_lin_vel_w[:, pel].astype(np.float64)
    ang_w = body_ang_vel_w[:, pel].astype(np.float64)
    jp = joint_pos.astype(np.float64)
    jv = joint_vel.astype(np.float64)

    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    gz = -(1.0 - 2.0 * (x * x + y * y))
    tilt_deg = np.degrees(np.arccos(np.clip(-gz, -1.0, 1.0)))

    zmin = body_pos_w[:, :, 2].min(axis=1)
    zmin_env = minimum_filter1d(zmin, size=30, mode="nearest")

    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    vx = uniform_filter1d(np.cos(yaw) * lin_w[:, 0] + np.sin(yaw) * lin_w[:, 1], size=25, mode="nearest")
    vy = uniform_filter1d(-np.sin(yaw) * lin_w[:, 0] + np.cos(yaw) * lin_w[:, 1], size=25, mode="nearest")
    wz = uniform_filter1d(ang_w[:, 2], size=25, mode="nearest")
    qd_max = np.abs(jv).max(axis=1)

    ok = (
        (pos[:, 2] >= 0.66)
        & (pos[:, 2] <= 0.84)
        & (tilt_deg < 18.0)
        & (zmin >= -0.05)
        & (zmin_env <= 0.05)
        & (qd_max < 14.0)
        & (vx >= -1.00)
        & (vx <= 1.80)
        & (np.abs(vy) <= 1.00)
        & (np.abs(wz) <= 2.50)
    )
    if len(ok) < min_frames:
        return []
    ok_er = binary_erosion(ok, structure=np.ones(21, dtype=bool))
    padded = np.concatenate([[False], ok_er, [False]])
    starts = np.nonzero(padded[1:] & ~padded[:-1])[0]
    ends = np.nonzero(~padded[1:] & padded[:-1])[0]

    neutralize_arms = not stem.lower().startswith(("walk", "run", "idle", "stand", "sideway", "sidestep"))
    segs: list[tuple[str, np.ndarray]] = []
    for k, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        if e - s < min_frames:
            continue
        seg_pos = pos[s:e].copy()
        seg_pos[:, 0:2] -= seg_pos[0, 0:2]
        seg_jp = np.clip(jp[s:e].copy(), jnt_range[:, 0], jnt_range[:, 1])
        seg_jv = jv[s:e].copy()
        if neutralize_arms:
            # Blend expressive dance/fight arms toward nominal posture + gentle anti-phase shoulder swing.
            t_arr = np.arange(e - s, dtype=np.float64) * DT
            amp = np.clip(vx[s:e] / 1.0, -1.0, 1.0) * 0.20
            swing = amp * np.sin(2.0 * math.pi * 1.8 * t_arr)
            arm_target = np.broadcast_to(q0[15:29], (e - s, 14)).copy()
            arm_target[:, 0] += swing  # left_shoulder_pitch
            arm_target[:, 7] -= swing  # right_shoulder_pitch
            seg_jp[:, 15:29] = np.clip(0.20 * seg_jp[:, 15:29] + 0.80 * arm_target, jnt_range[15:29, 0], jnt_range[15:29, 1])
            seg_jv[:, 15:29] = np.gradient(seg_jp[:, 15:29], DT, axis=0)

        ref71 = np.concatenate([seg_pos, quat[s:e], seg_jp, lin_w[s:e], ang_w[s:e], seg_jv], axis=-1).astype(np.float32)
        segs.append((f"{stem}_s{k:02d}", ref71))
    return segs


_WORKER_MODEL = None
_WORKER_Q0 = None


def _init_bones_worker(q0_arr: np.ndarray) -> None:
    global _WORKER_MODEL, _WORKER_Q0
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _WORKER_MODEL = load_g1_model()
    _WORKER_Q0 = q0_arr


def _process_one_bones_csv(args: tuple[str, float]) -> list[tuple[str, np.ndarray]]:
    csv_path, in_fps = args
    try:
        raw = load_csv(csv_path)
        motion = resample_motion(raw, in_fps, FPS)
        if motion.num_frames < 100:
            return []
        bodies = forward_kinematics(_WORKER_MODEL, motion)
        return _slice_clean_segments_from_arrays(
            Path(csv_path).stem,
            bodies.body_names,
            bodies.pos_w,
            bodies.quat_w,
            bodies.lin_vel_w,
            bodies.ang_vel_w,
            motion.joint_pos,
            motion.joint_vel,
            _WORKER_Q0,
            _WORKER_MODEL.jnt_range[1:],
            min_frames=100,
        )
    except Exception:  # noqa: BLE001
        return []


# ----------------------------------------------------------------------------- Damped-LS MuJoCo Leg IK Procedural Gait Fallback


class _ProceduralGaitIK:
    """Fast MuJoCo damped-least-squares 6D foot-pose IK generator for sparse/missing cardinal & boundary bins."""

    def __init__(self, model: mujoco.MjModel, q0: np.ndarray):
        self.m = model
        self.d = mujoco.MjData(model)
        self.q0 = q0.astype(np.float64)
        self.rng = model.jnt_range[1:].copy()
        self.la_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.ra_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

        # Measure exact nominal ankle pose relative to grounded pelvis at KNEES_BENT_KEYFRAME.
        stand_ref, _ = build_symmetric_stand_ref71(self.q0, model=model)
        self.pelvis_z0 = float(stand_ref[2])
        self.d.qpos[:] = 0.0
        self.d.qpos[0:3] = [0.0, 0.0, self.pelvis_z0]
        self.d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.d.qpos[7:36] = self.q0
        mujoco.mj_kinematics(model, self.d)
        self.nom_la_pos = self.d.xpos[self.la_body].copy()  # ~[0, +0.1185, 0.035]
        self.nom_ra_pos = self.d.xpos[self.ra_body].copy()  # ~[0, -0.1185, 0.035]
        self.ankle_z0 = float(0.5 * (self.nom_la_pos[2] + self.nom_ra_pos[2]))
        self.hip_half_y = float(0.5 * (self.nom_la_pos[1] - self.nom_ra_pos[1]))

        # Leg DOF indices in nv: left leg qvel[6:12] (joints 0..5), right leg qvel[12:18] (joints 6..11).
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def _solve_legs(
        self,
        pelvis_pos: np.ndarray,
        pelvis_quat: np.ndarray,
        la_target_pos: np.ndarray,
        la_target_yaw: float,
        ra_target_pos: np.ndarray,
        ra_target_yaw: float,
        q_init: np.ndarray,
        iters: int = 5,
    ) -> np.ndarray:
        q = q_init.copy()
        self.d.qpos[0:3] = pelvis_pos
        self.d.qpos[3:7] = pelvis_quat

        for _ in range(iters):
            self.d.qpos[7:36] = q
            mujoco.mj_kinematics(self.m, self.d)

            for body_id, targ_pos, targ_yaw, j_slice, v_slice in (
                (self.la_body, la_target_pos, la_target_yaw, slice(0, 6), slice(6, 12)),
                (self.ra_body, ra_target_pos, ra_target_yaw, slice(6, 12), slice(12, 18)),
            ):
                cur_pos = self.d.xpos[body_id]
                cur_mat = self.d.xmat[body_id].reshape(3, 3)
                cy, sy = math.cos(targ_yaw), math.sin(targ_yaw)
                des_mat = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
                r_err_mat = des_mat @ cur_mat.T
                rot_err = Rotation.from_matrix(r_err_mat).as_rotvec()
                pos_err = targ_pos - cur_pos
                err6 = np.concatenate([pos_err, 0.5 * rot_err])

                mujoco.mj_jacBody(self.m, self.d, self._jacp, self._jacr, body_id)
                J = np.vstack([self._jacp[:, v_slice], 0.5 * self._jacr[:, v_slice]])  # (6, 6)
                # Damped least-squares with posture regularization toward q0.
                H = J.T @ J + 1.5e-3 * np.eye(6)
                rhs = J.T @ err6 - 5.0e-4 * (q[j_slice] - self.q0[j_slice])
                dq = np.linalg.solve(H, rhs)
                q[j_slice] = np.clip(q[j_slice] + dq, self.rng[j_slice, 0] * 0.94, self.rng[j_slice, 1] * 0.94)
        return q

    def synthesize_clip(self, vx: float, vy: float, wz: float, duration_s: float = 2.6) -> np.ndarray:
        """Generate a smooth 50 Hz ``ref_71 (T, 71)`` clip realizing constantfeasible ``(vx, vy, wz)``."""
        v_proj = project_feasible_vel_numpy(np.array([vx, vy, wz], dtype=np.float64))
        vx, vy, wz = float(v_proj[0]), float(v_proj[1]), float(v_proj[2])
        T = int(round(duration_s * FPS))
        speed_xy = math.hypot(vx, vy)
        cadence = 1.75 + 0.30 * speed_xy  # cycles/s
        T_cycle = 1.0 / cadence
        T_half = 0.5 * T_cycle

        root_pos = np.zeros((T, 3), dtype=np.float64)
        root_quat = np.zeros((T, 4), dtype=np.float64)
        joint_pos = np.zeros((T, 29), dtype=np.float64)

        px, py, yaw = 0.0, 0.0, 0.0
        # Slight crouch at higher speed so knees never hyper-extend on wide strides.
        z_base = self.pelvis_z0 - 0.018 * min(1.0, speed_xy / 1.2)
        q_cur = self.q0.copy()

        # Non-crossing lateral offset: keep feet separated by >= 2 * hip_half_y!
        step_dx = np.clip(vx * T_half, -0.26, 0.34)
        step_dy = np.clip(vy * T_half, -0.18, 0.18)
        step_dyaw = np.clip(wz * T_half, -0.40, 0.40)
        clearance = 0.060 + 0.020 * min(1.0, speed_xy)

        for t in range(T):
            time_s = t * DT
            phi = (2.0 * math.pi * cadence * time_s) % (2.0 * math.pi)
            cy, sy = math.cos(yaw), math.sin(yaw)
            R2 = np.array([[cy, -sy], [sy, cy]])

            # Subtle lateral pelvis CoM shift over stance foot (~1.2 cm) + 2*cadence vertical bounce (~6 mm).
            com_sway_y = -0.012 * math.sin(phi)
            pel_xy = np.array([px, py]) + R2 @ np.array([0.0, com_sway_y])
            pel_z = z_base + 0.005 * math.cos(2.0 * phi)
            p_pel = np.array([pel_xy[0], pel_xy[1], pel_z])
            q_pel = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])

            # Left swings on phi in [pi, 2*pi), stance on [0, pi); Right swings on [0, pi), stance on [pi, 2*pi).
            if phi < math.pi:
                u_st = phi / math.pi  # 0 -> 1 left stance (moves backward from +0.5*step to -0.5*step in heading frame)
                u_sw = phi / math.pi  # 0 -> 1 right swing (moves forward from -0.5*step to +0.5*step)
                la_loc_xy = np.array([(0.5 - u_st) * step_dx, self.hip_half_y + max(0.0, step_dy) * (0.5 - u_st)])
                la_z = self.ankle_z0
                la_yaw = yaw + (0.5 - u_st) * step_dyaw

                s_cyc = u_sw - math.sin(2.0 * math.pi * u_sw) / (2.0 * math.pi)
                ra_loc_xy = np.array([(-0.5 + s_cyc) * step_dx, -self.hip_half_y + min(0.0, step_dy) * (-0.5 + s_cyc)])
                ra_z = self.ankle_z0 + clearance * 0.5 * (1.0 - math.cos(2.0 * math.pi * u_sw))
                ra_yaw = yaw + (-0.5 + s_cyc) * step_dyaw
            else:
                u_sw = (phi - math.pi) / math.pi  # 0 -> 1 left swing
                u_st = (phi - math.pi) / math.pi  # 0 -> 1 right stance
                s_cyc = u_sw - math.sin(2.0 * math.pi * u_sw) / (2.0 * math.pi)
                la_loc_xy = np.array([(-0.5 + s_cyc) * step_dx, self.hip_half_y + max(0.0, step_dy) * (-0.5 + s_cyc)])
                la_z = self.ankle_z0 + clearance * 0.5 * (1.0 - math.cos(2.0 * math.pi * u_sw))
                la_yaw = yaw + (-0.5 + s_cyc) * step_dyaw

                ra_loc_xy = np.array([(0.5 - u_st) * step_dx, -self.hip_half_y + min(0.0, step_dy) * (0.5 - u_st)])
                ra_z = self.ankle_z0
                ra_yaw = yaw + (0.5 - u_st) * step_dyaw

            la_w = np.array([*(np.array([px, py]) + R2 @ la_loc_xy), la_z])
            ra_w = np.array([*(np.array([px, py]) + R2 @ ra_loc_xy), ra_z])

            q_cur = self._solve_legs(p_pel, q_pel, la_w, la_yaw, ra_w, ra_yaw, q_cur, iters=6 if t == 0 else 4)
            # Natural anti-phase shoulder swing
            arm_amp = np.clip(vx / 1.0, -0.8, 1.0) * 0.22
            q_cur[15] = self.q0[15] + arm_amp * math.sin(phi)
            q_cur[22] = self.q0[22] - arm_amp * math.sin(phi)

            root_pos[t] = p_pel
            root_quat[t] = q_pel
            joint_pos[t] = q_cur

            v_w_xy = R2 @ np.array([vx, vy])
            px += DT * float(v_w_xy[0])
            py += DT * float(v_w_xy[1])
            yaw += DT * wz

        root_lin_vel_w = np.gradient(root_pos, DT, axis=0)
        root_ang_vel_w = _so3_derivative(root_quat, DT)
        joint_vel = np.gradient(joint_pos, DT, axis=0)
        joint_vel = np.clip(joint_vel, -13.5, 13.5)
        return np.concatenate([root_pos, root_quat, joint_pos, root_lin_vel_w, root_ang_vel_w, joint_vel], axis=-1).astype(np.float32)


def build_omni_loco_dataset(
    lafan_npz_dir: Path | None = Path("data/npz/lafan1"),
    bones_raw_dir: Path | None = None,
    bones_input_fps: float = 120.0,
    out_lib: Path = Path("data/library/loco_v1_compact.pt"),
    out_deploy: Path = Path("deploy_artifacts/loco_v1_deploy_table.npz"),
    limit_clips: int | None = None,
    procedural_fallback: bool = True,
    mirror: bool = True,
    workers: int = 8,
) -> dict[str, Any]:
    t0 = time.time()
    model = load_g1_model()
    stand_ref_71, q0 = build_symmetric_stand_ref71(model=model)
    jnt_range = model.jnt_range[1:]

    base_clips: list[tuple[str, np.ndarray]] = []

    # 1. Exact symmetric quiet-stand clip (3.0 s = 150 frames; self-symmetric under XZ reflection).
    stand_clip = np.repeat(stand_ref_71[None, :], 150, axis=0)

    # 2. LAFAN1 flat-ground slicing.
    n_lafan_segs = 0
    if lafan_npz_dir is not None and lafan_npz_dir.exists():
        npz_files = sorted(lafan_npz_dir.glob("*.npz"))
        if limit_clips is not None:
            npz_files = npz_files[:limit_clips]
        for p in npz_files:
            with np.load(p) as d:
                segs = _slice_clean_segments_from_arrays(
                    p.stem,
                    [str(x) for x in d["body_names"]],
                    d["body_pos_w"],
                    d["body_quat_w"],
                    d["body_lin_vel_w"],
                    d["body_ang_vel_w"],
                    d["joint_pos"],
                    d["joint_vel"],
                    q0,
                    jnt_range,
                )
            base_clips.extend(segs)
            n_lafan_segs += len(segs)

    # 3. Optional streaming BONES-SEED 120 Hz CSV selector & converter.
    n_bones_segs = 0
    has_bones = False
    if bones_raw_dir is not None and bones_raw_dir.exists():
        csvs = select_bones_loco_csvs(bones_raw_dir)
        if limit_clips is not None:
            csvs = csvs[:limit_clips]
        if csvs:
            has_bones = True
            jobs = [(str(p), bones_input_fps) for p in csvs]
            if workers <= 1 or len(jobs) <= 2:
                _init_bones_worker(q0)
                for j in jobs:
                    seg_list = _process_one_bones_csv(j)
                    base_clips.extend(seg_list)
                    n_bones_segs += len(seg_list)
            else:
                ctx = mp.get_context("spawn")
                with ctx.Pool(min(workers, len(jobs)), initializer=_init_bones_worker, initargs=(q0,)) as pool:
                    for seg_list in pool.imap_unordered(_process_one_bones_csv, jobs, chunksize=8):
                        base_clips.extend(seg_list)
                        n_bones_segs += len(seg_list)

    # 4. Procedural damped-LS IK fallback for sparse/empty cardinal & boundary voxels when BONES-SEED isn't present.
    n_proc_clips = 0
    if procedural_fallback:
        from scipy.ndimage import gaussian_filter1d

        sampler = AdaptiveOmniCommandSampler(device="cpu")
        mirror_map = sampler.mirror_bin_idx.numpy()

        # Estimate current smoothed stride-velocity frame counts per 313-bin (matching build_omni_index's Gaussian filter!).
        counts = np.zeros(NUM_FEASIBLE_BINS, dtype=np.int64)
        counts[STAND_BIN_INDEX] += len(stand_clip)
        for _, r_clip in base_clips:
            q_w = r_clip[:, 3:7].astype(np.float64)
            yaw = np.arctan2(2.0 * (q_w[:, 0] * q_w[:, 3] + q_w[:, 1] * q_w[:, 2]), 1.0 - 2.0 * (q_w[:, 2] ** 2 + q_w[:, 3] ** 2))
            vx_c = np.cos(yaw) * r_clip[:, 36] + np.sin(yaw) * r_clip[:, 37]
            vy_c = -np.sin(yaw) * r_clip[:, 36] + np.cos(yaw) * r_clip[:, 37]
            wz_c = r_clip[:, 41].astype(np.float64)
            sm_c = gaussian_filter1d(np.stack([vx_c, vy_c, wz_c], axis=-1), sigma=0.20 * FPS, axis=0, mode="nearest")
            b_tmp = sampler.bin_of_cmd(torch.from_numpy(sm_c.astype(np.float32))).numpy()
            np.add.at(counts, b_tmp, 1)
            if mirror:
                np.add.at(counts, mirror_map[b_tmp], 1)

        ik_gen = _ProceduralGaitIK(model, q0)
        # Always include crisp cardinal backward, pure lateral sidestep, and pure in-place pivot sweeps if sparse!
        cardinal_targets: list[tuple[str, float, float, float]] = []
        if not has_bones:
            # Tiny 1e-4 off-zero epsilon on pure 1-axis clips prevents IEEE-754 +0.0/-0.0 floor tie on even bin edges!
            for vx_b in (-0.25, -0.45, -0.65, -0.76):
                cardinal_targets.append((f"proc_bwd_{abs(vx_b):.2f}", vx_b, 1.0e-4, 1.0e-4))
            for vy_s in (0.20, 0.38, 0.55):
                cardinal_targets.append((f"proc_side_{vy_s:.2f}", 0.0, vy_s, 1.0e-4))
            for wz_t in (0.45, 0.95, 1.45):
                cardinal_targets.append((f"proc_turn_{wz_t:.2f}", 0.0, 1.0e-4, wz_t))

        for cname, tvx, tvy, twz in cardinal_targets:
            clip_r = ik_gen.synthesize_clip(tvx, tvy, twz, duration_s=2.6)
            base_clips.append((cname, clip_r))
            b_id = int(sampler.bin_of_cmd(torch.tensor([[tvx, tvy, twz]], dtype=torch.float32))[0].item())
            counts[b_id] += len(clip_r)
            if mirror:
                counts[mirror_map[b_id]] += len(clip_r)
            n_proc_clips += 1

        # Helper to pick a point strictly inside BOTH voxel b and Pi_F (avoids boundary projection across bin edges).
        bin_lo_np = sampler.bin_lo.numpy()
        bin_hi_np = sampler.bin_hi.numpy()

        def _voxel_interior_target(b_idx: int) -> tuple[float, float, float]:
            lo, hi = bin_lo_np[b_idx], bin_hi_np[b_idx]
            # Bias 30% from the inner (origin-facing) face of the voxel so Pi_F constraints hold strictly with margin.
            tx = float(lo[0] + 0.35 * (hi[0] - lo[0])) if lo[0] >= 0.0 else float(hi[0] - 0.35 * (hi[0] - lo[0]))
            if lo[0] < 0.0 < hi[0]:
                tx = float(0.5 * (lo[0] + hi[0]))
            ty = float(lo[1] + 0.35 * (hi[1] - lo[1])) if (lo[1] + hi[1]) >= 0.0 else float(hi[1] - 0.35 * (hi[1] - lo[1]))
            tw = float(lo[2] + 0.35 * (hi[2] - lo[2])) if (lo[2] + hi[2]) >= 0.0 else float(hi[2] - 0.35 * (hi[2] - lo[2]))
            p = project_feasible_vel_numpy(np.array([tx, ty, tw], dtype=np.float64))
            return float(p[0]), float(p[1]), float(p[2])

        # Fill any remaining uncovered feasible voxel pairs (< 60 frames) using interior voxel points!
        visited_pair = np.zeros(NUM_VOXEL_BINS, dtype=bool)
        for b in range(NUM_VOXEL_BINS):
            if visited_pair[b]:
                continue
            mb = int(mirror_map[b])
            visited_pair[b] = True
            visited_pair[mb] = True
            if min(counts[b], counts[mb]) < 60:
                tx, ty, tw = _voxel_interior_target(b)
                clip_r = ik_gen.synthesize_clip(tx, ty, tw, duration_s=2.2)
                base_clips.append((f"proc_vox_{b:03d}", clip_r))
                counts[b] += len(clip_r)
                if mirror:
                    counts[mb] += len(clip_r)
                else:
                    clip_m = ik_gen.synthesize_clip(tx, -ty, -tw, duration_s=2.2)
                    base_clips.append((f"proc_vox_{mb:03d}", clip_m))
                    counts[mb] += len(clip_m)
                n_proc_clips += 1

    # 5. Assemble final clip list with exact sagittal mirroring (stand_symmetric is self-symmetric vy=wz=0).
    final_clips: list[tuple[str, np.ndarray]] = [("stand_symmetric", stand_clip)]
    for cname, r71 in base_clips:
        final_clips.append((cname, r71))
        if mirror:
            final_clips.append((f"{cname}_mirror", mirror_compact_ref(r71)))

    names = [n for n, _ in final_clips]
    lengths = [int(r.shape[0]) for _, r in final_clips]
    starts = np.cumsum([0] + lengths[:-1]).tolist()
    ref_all_f32 = np.concatenate([r for _, r in final_clips], axis=0)
    # Strict hard joint-limit safety clamp across the entire library.
    ref_all_f32[:, 7:36] = np.clip(ref_all_f32[:, 7:36], jnt_range[:, 0], jnt_range[:, 1])

    # 6. Precompute omnidirectional index on exact fp32 array (before fp16 storage cast) so L-R symmetry is exact!
    idx_dict = build_omni_index(ref_all_f32, starts, lengths, fps=FPS, default_joint_pos=q0)
    ref_fp16 = torch.from_numpy(ref_all_f32.astype(np.float16))

    out_lib.parent.mkdir(parents=True, exist_ok=True)
    pack = {
        "ref": ref_fp16,
        "names": names,
        "starts": starts,
        "lengths": lengths,
        **{k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in idx_dict.items()},
    }
    torch.save(pack, out_lib)
    deploy_info = save_deploy_table_npz(out_deploy, ref_fp16, idx_dict)

    # 7. Compute 313-bin coverage & L-R symmetry verification report.
    sampler_chk = AdaptiveOmniCommandSampler(device="cpu")
    cmd_v = torch.from_numpy(idx_dict["cmd_vel_ref"])
    bins_all = sampler_chk.bin_of_cmd(cmd_v).numpy()
    bin_hist = np.bincount(bins_all, minlength=NUM_FEASIBLE_BINS)
    occ_bins = int((bin_hist >= 25).sum())
    occ_any = int((bin_hist >= 1).sum())
    mirr_idx = sampler_chk.mirror_bin_idx.numpy()
    sym_hist_diff = int(np.abs(bin_hist - bin_hist[mirr_idx]).max())
    mean_vy = float(idx_dict["cmd_vel_ref"][:, 1].mean())
    mean_wz = float(idx_dict["cmd_vel_ref"][:, 2].mean())
    total_fr = int(ref_fp16.shape[0])
    hours = total_fr / FPS / 3600.0

    summary = {
        "clips": len(final_clips),
        "frames": total_fr,
        "hours": hours,
        "lafan_subclips": n_lafan_segs,
        "bones_subclips": n_bones_segs,
        "procedural_subclips": n_proc_clips,
        "bins_ge_1fr": occ_any,
        "bins_ge_0p5s": occ_bins,
        "total_feasible_bins": NUM_FEASIBLE_BINS,
        "max_mirror_bin_count_diff": sym_hist_diff,
        "mean_vy": mean_vy,
        "mean_wz": mean_wz,
        "out_lib": str(out_lib),
        "out_deploy": deploy_info["path"],
        "deploy_frames": deploy_info["frames"],
        "deploy_size_mb": deploy_info["size_bytes"] / 1.0e6,
        "elapsed_s": time.time() - t0,
    }
    print(
        f"[OK] Saved {out_lib} ({len(final_clips)} clips, {total_fr} fr = {hours:.3f} h) & "
        f"{out_deploy} ({summary['deploy_size_mb']:.2f} MB, {deploy_info['frames']} fr) in {summary['elapsed_s']:.1f}s\n"
        f"     Sources: LAFAN1={n_lafan_segs}, BONES-SEED={n_bones_segs}, ProceduralIK={n_proc_clips}, Mirror={mirror}\n"
        f"     313-Bin Coverage: >=1fr {occ_any}/{NUM_FEASIBLE_BINS}, >=0.5s {occ_bins}/{NUM_FEASIBLE_BINS}; "
        f"L-R Symmetry: max|N_b - N_mirror(b)|={sym_hist_diff}, mean(vy)={mean_vy:+.2e}, mean(wz)={mean_wz:+.2e}"
    )
    return summary


def main(
    lafan_npz_dir: Path | None = Path("data/npz/lafan1"),
    bones_raw_dir: Path | None = None,
    bones_input_fps: float = 120.0,
    out_lib: Path = Path("data/library/loco_v1_compact.pt"),
    out_deploy: Path = Path("deploy_artifacts/loco_v1_deploy_table.npz"),
    limit_clips: int | None = None,
    procedural_fallback: bool = True,
    mirror: bool = True,
    workers: int = 8,
) -> None:
    build_omni_loco_dataset(
        lafan_npz_dir=lafan_npz_dir,
        bones_raw_dir=bones_raw_dir,
        bones_input_fps=bones_input_fps,
        out_lib=out_lib,
        out_deploy=out_deploy,
        limit_clips=limit_clips,
        procedural_fallback=procedural_fallback,
        mirror=mirror,
        workers=workers,
    )


if __name__ == "__main__":
    tyro.cli(main)
