"""Prepare the Lower-Body AMP locomotion expert transition library for Omni-Walk V2 (``free_walk``).

Builds ``data/library/amp_loco_v2.pt`` from:
  1. ``--lafan-npz-dir`` (LAFAN1 50 Hz ``.npz`` clips matching ``walk*`` / ``run*``, excluding ``sprint*``);
  2. ``--bones-raw-dir`` (BONES-SEED 120 Hz locomotion CSV clips filtered by positive/negative keywords);
  3. Exact grounded ``KNEES_BENT_KEYFRAME`` symmetric quiet-stand clip (``stand_symmetric``);
  4. Strict flat-ground upright quality gates (``pelvis_z in [0.68, 0.83] m``, ``tilt < 12 deg``,
     ``max(|dq_legs|) < 12 rad/s``, ``min_frames >= 100``);
  5. Exact sagittal-plane mirroring (``mirror_compact_ref``) guaranteeing exact L-R locomotion symmetry;
  6. World->body angular velocity conversion (so mocap ``ref_71[:, 39:42]`` matches ``StateIO``'s ``root_ang_vel_b``),
     batched ``G1Kinematics`` ankle-height extraction, and fp16 ``(phi_t, phi_tp1)`` transition packing.

Example:
  uv run python scripts/data/prepare_amp_loco.py \
      --lafan-npz-dir data/npz/lafan1 \
      --bones-raw-dir data/raw/bones_seed/g1 \
      --out data/library/amp_loco_v2.pt
"""

from __future__ import annotations

import multiprocessing as mp
import os
import re
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import tyro
from scipy.ndimage import binary_erosion, minimum_filter1d

from supermimic.data.motion_convert import load_csv, load_g1_model, resample_motion
from supermimic.data.omni_mirror import mirror_compact_ref
from supermimic.data.vel_synthesizer import build_symmetric_stand_ref71
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import quat_apply_inverse, quat_normalize
from supermimic.policy.amp import AMP_FEAT_DIM, extract_amp_features

FPS: float = 50.0
PELVIS_Z_MIN: float = 0.68
PELVIS_Z_MAX: float = 0.83
MAX_TILT_DEG: float = 12.0
MAX_LEG_DQ: float = 12.0
ZMIN_FLOOR: float = -0.05
ZMIN_ENV_CEIL: float = 0.06
EROSION_FRAMES: int = 21
DEFAULT_MIN_FRAMES: int = 100

LOCO_POSITIVE_KEYWORDS: tuple[str, ...] = (
    "walk",
    "strafe",
    "sideway",
    "sidestep",
    "backward",
    "retro",
    "turn",
    "pivot",
    "jog",
    "idle",
    "stand",
)

BONES_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    "jump",
    "dance",
    "fight",
    "sitting",
    "climb",
    "fall",
    "stair",
    "box",
    "acrobatics",
    "sprint",
    "bed",
    "bike",
    "chair",
    "seat",
    "table",
    "ladder",
    "crutch",
    "scooter",
    "cartwheel",
    "handstand",
    "safety_roll",
    "crawl",
    "kneel",
    "crouch",
    "fence",
    "look_over",
    "step_on",
    "stepdown",
    "lift_crate",
    "push_obstacle",
    "walking_on_edge",
    "com_up_50cm",
    "on_1m",
    "off_1m",
    "off_50cm",
    "230m",
    "monkey",
    "kick",
    "punch",
)

BONES_EXCLUDE_TOKENS: frozenset[str] = frozenset(
    {
        "sit",
        "lie",
        "lying",
        "prone",
        "ride",
        "roll",
        "flip",
    }
)


def select_lafan_loco_npzs(lafan_npz_dir: Path) -> list[Path]:
    """Select clean locomotion LAFAN1 ``.npz`` clips (``walk*``, ``run*``, excluding ``sprint*``)."""
    out: list[Path] = []
    for p in sorted(lafan_npz_dir.glob("*.npz")):
        low = p.stem.lower()
        if "sprint" in low:
            continue
        if low.startswith(("walk", "run")):
            out.append(p)
    return out


def select_bones_loco_csvs(bones_raw_dir: Path) -> list[Path]:
    """Filter BONES-SEED raw CSV paths to flat-ground locomotion & idle/stand clips."""
    out: list[Path] = []
    for p in sorted(bones_raw_dir.glob("**/*.csv")):
        low = p.stem.lower()
        if any(bad in low for bad in BONES_EXCLUDE_SUBSTRINGS):
            continue
        tokens = set(re.split(r"[^a-z0-9]+", low))
        if tokens & BONES_EXCLUDE_TOKENS:
            continue
        if any(good in low for good in LOCO_POSITIVE_KEYWORDS):
            out.append(p)
    return out


def _pelvis_tilt_deg(quat_wxyz: np.ndarray) -> np.ndarray:
    """Pelvis tilt angle [deg] from world upright ``[0, 0, -1]`` for normalized wxyz quaternions."""
    gz = -(1.0 - 2.0 * (quat_wxyz[:, 1] ** 2 + quat_wxyz[:, 2] ** 2))
    return np.degrees(np.arccos(np.clip(-gz, -1.0, 1.0)))


def _slice_clean_segments(
    stem: str,
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    root_lin_vel_w: np.ndarray,
    root_ang_vel_w: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    zmin: np.ndarray,
    jnt_range: np.ndarray,
    min_frames: int = DEFAULT_MIN_FRAMES,
) -> list[tuple[str, np.ndarray]]:
    """Apply strict flat-ground upright AMP gates and return ``(seg_name, ref_71_fp32)`` slices.

    Note: ``ref_71[:, 39:42]`` holds mocap world-frame ``root_ang_vel_w`` (converted to body frame
    in ``_extract_amp_transitions`` after optional sagittal mirroring).
    """
    pos = np.asarray(root_pos, dtype=np.float64)
    quat = np.asarray(root_quat, dtype=np.float64)
    qnorm = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = quat / np.maximum(qnorm, 1.0e-8)
    lin_w = np.asarray(root_lin_vel_w, dtype=np.float64)
    ang_w = np.asarray(root_ang_vel_w, dtype=np.float64)
    jp = np.asarray(joint_pos, dtype=np.float64)
    jv = np.asarray(joint_vel, dtype=np.float64)
    zmin_arr = np.asarray(zmin, dtype=np.float64)

    T = int(pos.shape[0])
    if T < min_frames:
        return []

    finite = (
        np.isfinite(pos).all(axis=1)
        & np.isfinite(quat).all(axis=1)
        & (qnorm[:, 0] > 1.0e-6)
        & np.isfinite(lin_w).all(axis=1)
        & np.isfinite(ang_w).all(axis=1)
        & np.isfinite(jp).all(axis=1)
        & np.isfinite(jv).all(axis=1)
        & np.isfinite(zmin_arr)
    )
    tilt_deg = _pelvis_tilt_deg(quat)
    dq_legs_max = np.abs(jv[:, :12]).max(axis=1)
    zmin_env = minimum_filter1d(zmin_arr, size=min(30, T), mode="nearest")

    ok = (
        finite
        & (pos[:, 2] >= PELVIS_Z_MIN)
        & (pos[:, 2] <= PELVIS_Z_MAX)
        & (tilt_deg < MAX_TILT_DEG)
        & (dq_legs_max < MAX_LEG_DQ)
        & (zmin_arr >= ZMIN_FLOOR)
        & (zmin_env <= ZMIN_ENV_CEIL)
    )
    if int(ok.sum()) < min_frames:
        return []

    er_len = min(EROSION_FRAMES, max(1, T))
    ok_er = binary_erosion(ok, structure=np.ones(er_len, dtype=bool))
    padded = np.concatenate([[False], ok_er, [False]])
    starts = np.nonzero(padded[1:] & ~padded[:-1])[0]
    ends = np.nonzero(~padded[1:] & padded[:-1])[0]

    segs: list[tuple[str, np.ndarray]] = []
    for k, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        if e - s < min_frames:
            continue
        seg_pos = pos[s:e].copy()
        seg_pos[:, 0:2] -= seg_pos[0, 0:2]
        seg_jp = np.clip(jp[s:e].copy(), jnt_range[:, 0], jnt_range[:, 1])
        ref71 = np.concatenate(
            [seg_pos, quat[s:e], seg_jp, lin_w[s:e], ang_w[s:e], jv[s:e]],
            axis=-1,
        ).astype(np.float32)
        segs.append((f"{stem}_s{k:02d}", ref71))
    return segs


def _compute_zmin_mj_kinematics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    joint_pos: np.ndarray,
) -> np.ndarray:
    """Fast CPU MuJoCo position-only FK returning ``zmin (T,)`` across all non-world bodies."""
    T = int(root_pos.shape[0])
    zmin = np.empty(T, dtype=np.float64)
    qpos = np.zeros(model.nq, dtype=np.float64)
    for t in range(T):
        qpos[0:3] = root_pos[t]
        qpos[3:7] = root_quat[t]
        qpos[7:] = joint_pos[t]
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        zmin[t] = float(data.xpos[1:, 2].min())
    return zmin


_WORKER_MODEL: mujoco.MjModel | None = None
_WORKER_DATA: mujoco.MjData | None = None
_WORKER_MIN_FRAMES: int = DEFAULT_MIN_FRAMES


def _init_bones_worker(min_frames: int) -> None:
    global _WORKER_MODEL, _WORKER_DATA, _WORKER_MIN_FRAMES
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _WORKER_MODEL = load_g1_model()
    _WORKER_DATA = mujoco.MjData(_WORKER_MODEL)
    _WORKER_MIN_FRAMES = int(min_frames)


def _process_one_bones_csv(args: tuple[str, float]) -> list[tuple[str, np.ndarray]]:
    csv_path, in_fps = args
    assert _WORKER_MODEL is not None and _WORKER_DATA is not None
    try:
        raw = load_csv(csv_path)
        motion = resample_motion(raw, in_fps, FPS)
        if motion.num_frames < _WORKER_MIN_FRAMES:
            return []

        # Fast pre-check before running MuJoCo position kinematics.
        quat = motion.root_quat / np.maximum(np.linalg.norm(motion.root_quat, axis=-1, keepdims=True), 1.0e-8)
        pre_ok = (
            (motion.root_pos[:, 2] >= PELVIS_Z_MIN)
            & (motion.root_pos[:, 2] <= PELVIS_Z_MAX)
            & (_pelvis_tilt_deg(quat) < MAX_TILT_DEG)
            & (np.abs(motion.joint_vel[:, :12]).max(axis=1) < MAX_LEG_DQ)
        )
        if int(pre_ok.sum()) < _WORKER_MIN_FRAMES:
            return []

        zmin = _compute_zmin_mj_kinematics(
            _WORKER_MODEL,
            _WORKER_DATA,
            motion.root_pos,
            quat,
            motion.joint_pos,
        )
        return _slice_clean_segments(
            Path(csv_path).stem,
            motion.root_pos,
            quat,
            motion.root_lin_vel_w,
            motion.root_ang_vel_w,
            motion.joint_pos,
            motion.joint_vel,
            zmin,
            _WORKER_MODEL.jnt_range[1:],
            min_frames=_WORKER_MIN_FRAMES,
        )
    except Exception:  # noqa: BLE001
        return []


def _extract_amp_transitions(
    ref_all_f32: np.ndarray,
    starts: list[int],
    lengths: list[int],
    q0: np.ndarray,
    model: mujoco.MjModel,
    device: str = "cpu",
    chunk_size: int = 32768,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Convert mocap ``ref_71`` (with world-frame ``ang_vel_w``) to fp32 AMP transition pairs ``(phi_t, phi_tp1)``."""
    M = int(ref_all_f32.shape[0])
    dev = torch.device(device)
    fk = G1Kinematics(model, device=dev, dtype=torch.float32)
    la_idx = fk.body_index("left_ankle_roll_link")
    ra_idx = fk.body_index("right_ankle_roll_link")
    ankle_pair = [la_idx, ra_idx]
    q0_t = torch.from_numpy(q0.astype(np.float32)).to(device=dev)

    phi_all = torch.empty((M, AMP_FEAT_DIM), dtype=torch.float32, device="cpu")
    with torch.no_grad():
        for st in range(0, M, chunk_size):
            ed = min(st + chunk_size, M)
            s = torch.from_numpy(ref_all_f32[st:ed].copy()).to(device=dev, dtype=torch.float32)
            q = quat_normalize(s[:, 3:7])
            s[:, 3:7] = q
            # Mocap ref_71[:, 39:42] stores world-frame ang vel; StateIO & extract_amp_features expect body-frame w_b!
            s[:, 39:42] = quat_apply_inverse(q, s[:, 39:42])
            pos = fk(s[:, :36])["pos"]
            ankle_z = pos[:, ankle_pair, 2]
            phi_all[st:ed] = extract_amp_features(s, ankle_z, q0_t).cpu()

    # Build consecutive pairs strictly inside each segment (never crossing clip boundaries).
    idx_chunks = [np.arange(st, st + ln - 1, dtype=np.int64) for st, ln in zip(starts, lengths) if ln >= 2]
    if not idx_chunks:
        raise RuntimeError("no valid transitions found (all clips shorter than 2 frames)")
    t_idx = torch.from_numpy(np.concatenate(idx_chunks, axis=0))
    phi_t = phi_all[t_idx]
    phi_tp1 = phi_all[t_idx + 1]
    if not (torch.isfinite(phi_t).all() and torch.isfinite(phi_tp1).all()):
        raise RuntimeError("non-finite values encountered in extracted AMP features")

    stats = {
        "mean_vy": float(phi_t[:, 26].mean().item()),
        "mean_wz_b": float((phi_t[:, 30] * 2.0).mean().item()),
        "mean_ankle_z_diff": float((phi_t[:, 34] - phi_t[:, 35]).mean().abs().item()),
        "pelvis_z_min": float(phi_t[:, 24].min().item()),
        "pelvis_z_max": float(phi_t[:, 24].max().item()),
    }
    return phi_t, phi_tp1, stats


def build_amp_loco_dataset(
    lafan_npz_dir: Path | None = Path("data/npz/lafan1"),
    bones_raw_dir: Path | None = Path("data/raw/bones_seed/g1"),
    bones_input_fps: float = 120.0,
    out: Path = Path("data/library/amp_loco_v2.pt"),
    limit_clips: int | None = None,
    mirror: bool = True,
    min_frames: int = DEFAULT_MIN_FRAMES,
    workers: int = 8,
    device: str = "cpu",
) -> dict[str, Any]:
    """Build and save the compact fp16 lower-body AMP locomotion library ``amp_loco_v2.pt``."""
    t0 = time.time()
    model = load_g1_model()
    stand_ref_71, q0 = build_symmetric_stand_ref71(model=model)
    jnt_range = model.jnt_range[1:]

    base_clips: list[tuple[str, np.ndarray]] = []

    # 1. Exact symmetric grounded quiet-stand clip (self-symmetric under sagittal reflection).
    stand_frames = max(150, int(min_frames))
    stand_clip = np.repeat(stand_ref_71[None, :], stand_frames, axis=0)

    # 2. LAFAN1 clean locomotion clips (walk*, run*, excluding sprint*).
    n_lafan_files = 0
    n_lafan_segs = 0
    if lafan_npz_dir is not None and lafan_npz_dir.exists():
        npz_files = select_lafan_loco_npzs(lafan_npz_dir)
        if limit_clips is not None:
            npz_files = npz_files[:limit_clips]
        n_lafan_files = len(npz_files)
        for p in npz_files:
            with np.load(p) as d:
                body_names = [str(x) for x in d["body_names"]]
                pel = body_names.index("pelvis")
                body_pos_w = d["body_pos_w"]
                zmin = body_pos_w[:, :, 2].min(axis=1)
                segs = _slice_clean_segments(
                    p.stem,
                    body_pos_w[:, pel],
                    d["body_quat_w"][:, pel],
                    d["body_lin_vel_w"][:, pel],
                    d["body_ang_vel_w"][:, pel],
                    d["joint_pos"],
                    d["joint_vel"],
                    zmin,
                    jnt_range,
                    min_frames=min_frames,
                )
            base_clips.extend(segs)
            n_lafan_segs += len(segs)

    # 3. BONES-SEED 120 Hz locomotion CSVs.
    n_bones_files = 0
    n_bones_segs = 0
    if bones_raw_dir is not None and bones_raw_dir.exists():
        csvs = select_bones_loco_csvs(bones_raw_dir)
        if limit_clips is not None:
            csvs = csvs[:limit_clips]
        n_bones_files = len(csvs)
        if csvs:
            jobs = [(str(p), float(bones_input_fps)) for p in csvs]
            if workers <= 1 or len(jobs) <= 2:
                _init_bones_worker(min_frames)
                for j in jobs:
                    seg_list = _process_one_bones_csv(j)
                    base_clips.extend(seg_list)
                    n_bones_segs += len(seg_list)
            else:
                ctx = mp.get_context("spawn")
                with ctx.Pool(min(workers, len(jobs)), initializer=_init_bones_worker, initargs=(min_frames,)) as pool:
                    for seg_list in pool.imap_unordered(_process_one_bones_csv, jobs, chunksize=8):
                        base_clips.extend(seg_list)
                        n_bones_segs += len(seg_list)

    # 4. Assemble final clip list with exact sagittal mirroring (stand_symmetric is self-symmetric).
    final_clips: list[tuple[str, np.ndarray]] = [("stand_symmetric", stand_clip)]
    for cname, r71 in base_clips:
        final_clips.append((cname, r71))
        if mirror:
            m71 = mirror_compact_ref(r71)
            m71[:, 7:36] = np.clip(m71[:, 7:36], jnt_range[:, 0], jnt_range[:, 1])
            final_clips.append((f"{cname}_mirror", m71))

    clip_names = [n for n, _ in final_clips]
    clip_lengths = [int(r.shape[0]) for _, r in final_clips]
    starts = np.cumsum([0] + clip_lengths[:-1]).tolist()
    ref_all_f32 = np.concatenate([r for _, r in final_clips], axis=0)
    ref_all_f32[:, 7:36] = np.clip(ref_all_f32[:, 7:36], jnt_range[:, 0], jnt_range[:, 1])

    # 5. Batched world->body ang_vel conversion, G1Kinematics ankle_z, and AMP 36-D feature extraction.
    phi_t_f32, phi_tp1_f32, stats = _extract_amp_transitions(
        ref_all_f32,
        starts,
        clip_lengths,
        q0,
        model=model,
        device=device,
    )
    phi_t_fp16 = phi_t_f32.to(torch.float16).contiguous()
    phi_tp1_fp16 = phi_tp1_f32.to(torch.float16).contiguous()

    total_frames = int(ref_all_f32.shape[0])
    num_transitions = int(phi_t_fp16.shape[0])
    hours = num_transitions / FPS / 3600.0
    elapsed_s = time.time() - t0

    summary: dict[str, Any] = {
        "out": str(out),
        "feat_dim": AMP_FEAT_DIM,
        "fps": FPS,
        "num_clips": len(final_clips),
        "num_frames": total_frames,
        "num_transitions": num_transitions,
        "hours": hours,
        "lafan_files": n_lafan_files,
        "lafan_subclips": n_lafan_segs,
        "bones_files": n_bones_files,
        "bones_subclips": n_bones_segs,
        "mirror": bool(mirror),
        "min_frames": int(min_frames),
        "stand_pelvis_z": float(stand_ref_71[2]),
        "feature_layout": (
            "q_legs_rel(12)",
            "dq_legs_div5(12)",
            "root_z(1)",
            "v_h(3)",
            "w_b_div2(3)",
            "proj_grav(3)",
            "ankle_z(2)",
        ),
        **stats,
        "elapsed_s": elapsed_s,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    pack = {
        "phi_t": phi_t_fp16,
        "phi_tp1": phi_tp1_fp16,
        "feat_dim": AMP_FEAT_DIM,
        "fps": FPS,
        "default_joint_pos": torch.from_numpy(q0.astype(np.float32)),
        "stand_pelvis_z": float(stand_ref_71[2]),
        "clip_names": clip_names,
        "clip_lengths": clip_lengths,
        "meta": summary,
    }
    torch.save(pack, out)
    size_mb = out.stat().st_size / 1.0e6
    summary["size_mb"] = size_mb

    print(
        f"[OK] Saved {out} ({size_mb:.2f} MB; {len(final_clips)} clips, {num_transitions} transitions = {hours:.3f} h) "
        f"in {elapsed_s:.1f}s\n"
        f"     Sources: LAFAN1={n_lafan_segs} segs ({n_lafan_files} files), "
        f"BONES-SEED={n_bones_segs} segs ({n_bones_files} files), Mirror={mirror}\n"
        f"     Symmetry: mean(vy)={stats['mean_vy']:+.2e}, mean(wz_b)={stats['mean_wz_b']:+.2e}, "
        f"|mean(z_L - z_R)|={stats['mean_ankle_z_diff']:.2e}, pelvis_z=[{stats['pelvis_z_min']:.3f}, {stats['pelvis_z_max']:.3f}]"
    )
    return summary


def main(
    lafan_npz_dir: Path | None = Path("data/npz/lafan1"),
    bones_raw_dir: Path | None = Path("data/raw/bones_seed/g1"),
    bones_input_fps: float = 120.0,
    out: Path = Path("data/library/amp_loco_v2.pt"),
    limit_clips: int | None = None,
    mirror: bool = True,
    min_frames: int = DEFAULT_MIN_FRAMES,
    workers: int = 8,
    device: str = "cpu",
) -> None:
    build_amp_loco_dataset(
        lafan_npz_dir=lafan_npz_dir,
        bones_raw_dir=bones_raw_dir,
        bones_input_fps=bones_input_fps,
        out=out,
        limit_clips=limit_clips,
        mirror=mirror,
        min_frames=min_frames,
        workers=workers,
        device=device,
    )


if __name__ == "__main__":
    tyro.cli(main)
