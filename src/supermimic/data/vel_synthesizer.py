"""Phase-locked omnidirectional velocity motion index and reference synthesizer (Torch GPU & NumPy CPU).

Bridges discrete 50 Hz G1 mocap/procedural clips to arbitrary continuous feasible commands
``c_t = (vx*, vy*, wz*)`` for simulator collection, ``H=32`` World Model imagination, and
``< 0.15 ms`` CPU real-robot ``DeployCore`` execution:

1. ``build_omni_index`` computes per-clip ``0.5 s`` Gaussian-smoothed stride velocity ``cmd_vel_ref (M, 3)``,
   ankle-height analytic ``gait_phase (M,)`` in ``[0, 2*pi)``, exact grounded ``KNEES_BENT_KEYFRAME``
   ``stand_ref_71 (71,)``, and a dense ``(12, 7, 7, 8, K_cand)`` ``(vx, vy, wz, phase)`` lookup table
   with zero empty cells.
2. ``VelocityMotionSynthesizerTorch`` and ``VelocityMotionSynthesizerNumpy`` share identical floating-point
   kinematics math:
     * O(1) phase-locked bucket lookup when ``cmd_vel`` diverges from the active slice or approaches clip end;
     * 12-frame (``0.24 s``) cosine crossfade in heading-invariant local coordinates;
     * Residual root velocity warping preserving natural mocap intra-stride sway while matching ``(vx*, vy*, wz*)``
       in stride mean;
     * Smooth cosine stand <-> walk transition blending;
     * Batched ``rollout_horizon`` producing ``(H+1, n, 692)`` goals and 14-body ``ReferenceFrame``s for ``imagine()``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from supermimic.data.motion_convert import G1_JOINT_NAMES, load_g1_model
from supermimic.data.vel_command_filter import (
    CMD_VEL_DIM,
    VX_MAX,
    VX_MIN,
    VY_MAX,
    WZ_MAX,
    VelCommandFilterTorch,
    VelFilterStateTorch,
)

GOAL_FEAT_DIM: int = 68
FUTURE_FRAMES_DEFAULT: int = 10
G_KIN_DIM: int = GOAL_FEAT_DIM * FUTURE_FRAMES_DEFAULT  # 680
OMNI_GOAL_DIM: int = G_KIN_DIM + CMD_VEL_DIM  # 692

# Index grid dimensions: (vx=12, vy=7, wz=7, phase=8)
N_VX_BINS: int = 12
N_VY_BINS: int = 7
N_WZ_BINS: int = 7
N_PHASE_BINS: int = 8
DEFAULT_BUCKET_CANDIDATES: int = 8

CROSSFADE_FRAMES: int = 12  # 0.24 s @ 50 Hz
MIN_SWITCH_INTERVAL: int = 15  # 0.30 s minimum dwell before re-switching
SWITCH_VEL_DIST_THR: float = 0.55
STOP_BLEND_RATE: float = 1.0 / 20.0  # 0.40 s walk -> stand ramp
START_BLEND_RATE: float = 1.0 / 15.0  # 0.30 s stand -> walk ramp
WARP_DV_MAX: float = 0.35
WARP_DWZ_MAX: float = 0.60


# ----------------------------------------------------------------------------- Shared pure quaternion math (wxyz, matched Torch & NumPy)


def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def _quat_conj_np(q: np.ndarray) -> np.ndarray:
    c = np.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)
    return q * c


def _quat_rot_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[..., 0:1]
    xyz = q[..., 1:4]
    t = 2.0 * np.cross(xyz, v, axis=-1)
    return v + w * t + np.cross(xyz, t, axis=-1)


def _quat_rot_inv_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[..., 0:1]
    xyz = q[..., 1:4]
    t = 2.0 * np.cross(xyz, v, axis=-1)
    return v - w * t + np.cross(xyz, t, axis=-1)


def _heading_yaw_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_from_yaw_np(yaw: np.ndarray) -> np.ndarray:
    half = 0.5 * yaw
    z = np.zeros_like(half)
    return np.stack([np.cos(half), z, z, np.sin(half)], axis=-1)


def _nlerp_np(q0: np.ndarray, q1: np.ndarray, s: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1_aligned = np.where(dot < 0.0, -q1, q1)
    s_exp = s[..., None]
    out = (1.0 - s_exp) * q0 + s_exp * q1_aligned
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1.0e-8)


def _quat_mul_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def _quat_conj_torch(q: torch.Tensor) -> torch.Tensor:
    c = torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q.dtype, device=q.device)
    return q * c


def _quat_rot_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w = q[..., 0:1]
    xyz = q[..., 1:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _quat_rot_inv_torch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w = q[..., 0:1]
    xyz = q[..., 1:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v - w * t + torch.cross(xyz, t, dim=-1)


def _heading_yaw_torch(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_from_yaw_torch(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    z = torch.zeros_like(half)
    return torch.stack([torch.cos(half), z, z, torch.sin(half)], dim=-1)


def _nlerp_torch(q0: torch.Tensor, q1: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1_aligned = torch.where(dot < 0.0, -q1, q1)
    s_exp = s.unsqueeze(-1)
    out = (1.0 - s_exp) * q0 + s_exp * q1_aligned
    return out / out.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)


# ----------------------------------------------------------------------------- Stand reference & offline index builder


def build_symmetric_stand_ref71(
    default_joint_pos: np.ndarray | None = None,
    model=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact grounded ``KNEES_BENT_KEYFRAME`` ``stand_ref_71 (71,)`` and ``default_joint_pos (29,)``."""
    import mujoco
    import re

    if default_joint_pos is None:
        from supermimic.deploy.export import constants_from_mjlab

        default_joint_pos = constants_from_mjlab(list(G1_JOINT_NAMES))["default_joint_pos"]
    q0 = np.asarray(default_joint_pos, dtype=np.float64).reshape(29)
    m = model if model is not None else load_g1_model()
    d = mujoco.MjData(m)
    d.qpos[:] = 0.0
    d.qpos[0:3] = [0.0, 0.0, 0.79]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    d.qpos[7:36] = q0
    mujoco.mj_forward(m, d)

    foot_geoms = [
        g
        for g in range(m.ngeom)
        if re.match(r"^(left|right)_foot[1-7]_collision$", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
    ]
    min_z = np.inf
    for g in foot_geoms:
        c = d.geom_xpos[g]
        ax = d.geom_xmat[g].reshape(3, 3)[:, 2]
        r, hl = m.geom_size[g, 0], m.geom_size[g, 1]
        z_low = float(c[2] - hl * abs(ax[2]) - r)
        if z_low < min_z:
            min_z = z_low
    pelvis_z = 0.79 - (min_z if np.isfinite(min_z) else 0.03298)

    stand_ref = np.zeros(71, dtype=np.float32)
    stand_ref[2] = np.float32(pelvis_z)
    stand_ref[3] = 1.0  # wxyz identity
    stand_ref[7:36] = q0.astype(np.float32)
    return stand_ref, q0.astype(np.float32)


def build_omni_index(
    ref_71: np.ndarray | torch.Tensor,
    starts: list[int] | np.ndarray,
    lengths: list[int] | np.ndarray,
    fps: float = 50.0,
    default_joint_pos: np.ndarray | torch.Tensor | None = None,
    bucket_candidates: int = DEFAULT_BUCKET_CANDIDATES,
    max_pool_frames: int = 40_000,
) -> dict[str, np.ndarray]:
    """Precompute ``cmd_vel_ref``, ``gait_phase``, ``stand_ref_71``, ``clip_last`` and ``(12,7,7,8,K)`` lookup table."""
    from supermimic.kinematics.g1_fk import G1Kinematics

    if isinstance(ref_71, torch.Tensor):
        ref_np = ref_71.detach().cpu().float().numpy()
    else:
        ref_np = np.asarray(ref_71, dtype=np.float32)
    M = int(ref_np.shape[0])
    if ref_np.ndim != 2 or ref_np.shape[1] != 71 or M == 0:
        raise ValueError(f"expected non-empty (M, 71) ref_71, got {ref_np.shape}")

    starts_np = np.asarray(starts, dtype=np.int64)
    lengths_np = np.asarray(lengths, dtype=np.int64)
    if len(starts_np) != len(lengths_np) or int(lengths_np.sum()) != M:
        raise ValueError(f"starts/lengths sum {int(lengths_np.sum())} != M={M}")

    m = load_g1_model()
    q0_in = default_joint_pos.detach().cpu().numpy() if isinstance(default_joint_pos, torch.Tensor) else default_joint_pos
    stand_ref_71, q0_f32 = build_symmetric_stand_ref71(q0_in, model=m)

    # 1. Compute ankle z trajectories in batched G1Kinematics for gait phase extraction.
    fk = G1Kinematics(m, device="cpu", dtype=torch.float32)
    la_idx = fk.body_index("left_ankle_roll_link")
    ra_idx = fk.body_index("right_ankle_roll_link")
    z_left = np.empty(M, dtype=np.float32)
    z_right = np.empty(M, dtype=np.float32)
    chunk = 32768
    with torch.no_grad():
        for st in range(0, M, chunk):
            ed = min(st + chunk, M)
            qpos = torch.from_numpy(ref_np[st:ed, 0:36])
            pos = fk(qpos)["pos"].numpy()
            z_left[st:ed] = pos[:, la_idx, 2]
            z_right[st:ed] = pos[:, ra_idx, 2]

    # 2. Per-frame instantaneous heading lin_vel and world-vertical wz, then 0.5 s Gaussian smooth per clip.
    q_w = ref_np[:, 3:7].astype(np.float64)
    q_w /= np.maximum(np.linalg.norm(q_w, axis=-1, keepdims=True), 1.0e-8)
    yaw = _heading_yaw_np(q_w)
    q_yaw = _quat_from_yaw_np(yaw)
    v_h = _quat_rot_inv_np(q_yaw, ref_np[:, 36:39].astype(np.float64))
    wz_w = ref_np[:, 41].astype(np.float64)  # world-vertical angular rate

    cmd_vel_ref = np.empty((M, 3), dtype=np.float32)
    gait_phase = np.empty(M, dtype=np.float32)
    clip_last = np.empty(M, dtype=np.int32)
    sigma_vel = max(1.0, 0.20 * fps)  # 10 frames @ 50 Hz (~0.5 s full window)
    dt = 1.0 / fps

    for st, ln in zip(starts_np.tolist(), lengths_np.tolist()):
        ed = st + ln
        clip_last[st:ed] = ed - 1
        raw_vel = np.stack([v_h[st:ed, 0], v_h[st:ed, 1], wz_w[st:ed]], axis=-1)
        if ln >= 5:
            sm_vel = gaussian_filter1d(raw_vel, sigma=sigma_vel, axis=0, mode="nearest")
        else:
            sm_vel = raw_vel
        cmd_vel_ref[st:ed] = sm_vel.astype(np.float32)

        # Anti-symmetric ankle height signal s(t) = z_R - z_L -> analytic gait phase in [0, 2*pi).
        diff_z = (z_right[st:ed] - z_left[st:ed]).astype(np.float64)
        if ln >= 5:
            s_sm = gaussian_filter1d(diff_z, sigma=2.0, mode="nearest")
            ds = np.gradient(s_sm, dt) / (2.0 * math.pi * 1.8)
            amp = np.hypot(s_sm, ds)
            phi_hilb = np.mod(np.arctan2(s_sm, ds), 2.0 * math.pi)
            # Fallback monotonic cadence ramp when feet are nearly co-planar (e.g. quiet stand).
            speed = np.hypot(sm_vel[:, 0], sm_vel[:, 1])
            phi_ramp = np.mod(np.cumsum(2.0 * math.pi * dt * (1.7 + 0.35 * speed)), 2.0 * math.pi)
            gait_phase[st:ed] = np.where(amp > 0.004, phi_hilb, phi_ramp).astype(np.float32)
        else:
            gait_phase[st:ed] = 0.0

    # 3. Build dense (12, 7, 7, 8, K_cand) lookup table with zero empty cells.
    vx_edges = np.linspace(VX_MIN, VX_MAX, N_VX_BINS + 1, dtype=np.float32)
    vy_edges = np.linspace(-VY_MAX, VY_MAX, N_VY_BINS + 1, dtype=np.float32)
    wz_edges = np.linspace(-WZ_MAX, WZ_MAX, N_WZ_BINS + 1, dtype=np.float32)
    phase_edges = np.linspace(0.0, 2.0 * math.pi, N_PHASE_BINS + 1, dtype=np.float32)

    max_len = int(lengths_np.max())
    min_lookahead = 25 if max_len >= 30 else max(1, max_len // 3)
    rem = clip_last - np.arange(M, dtype=np.int32)
    active_walk = (np.hypot(cmd_vel_ref[:, 0], cmd_vel_ref[:, 1]) > 0.08) | (np.abs(cmd_vel_ref[:, 2]) > 0.14)
    eligible = np.nonzero((rem >= min_lookahead) & active_walk)[0]
    if eligible.size < bucket_candidates:
        eligible = np.nonzero(rem >= min_lookahead)[0]
    if eligible.size == 0:
        eligible = np.arange(M, dtype=np.int64)

    if eligible.size > max_pool_frames:
        stride = max(1, eligible.size // max_pool_frames)
        pool = eligible[::stride][:max_pool_frames]
    else:
        pool = eligible

    K = min(int(bucket_candidates), int(pool.size))
    p_vx = cmd_vel_ref[pool, 0].astype(np.float32)
    p_vy = cmd_vel_ref[pool, 1].astype(np.float32)
    p_wz = cmd_vel_ref[pool, 2].astype(np.float32)
    p_ph = gait_phase[pool].astype(np.float32)

    cx = 0.5 * (vx_edges[:-1] + vx_edges[1:])
    cy = 0.5 * (vy_edges[:-1] + vy_edges[1:])
    cw = 0.5 * (wz_edges[:-1] + wz_edges[1:])
    cp = 0.5 * (phase_edges[:-1] + phase_edges[1:])

    bucket_table = np.empty((N_VX_BINS, N_VY_BINS, N_WZ_BINS, N_PHASE_BINS, int(bucket_candidates)), dtype=np.int32)
    for ix in range(N_VX_BINS):
        dx2 = ((p_vx - cx[ix]) / 0.35) ** 2
        for iy in range(N_VY_BINS):
            dxy2 = dx2 + ((p_vy - cy[iy]) / 0.25) ** 2
            for iw in range(N_WZ_BINS):
                dvel2 = dxy2 + ((p_wz - cw[iw]) / 0.60) ** 2  # (N_pool,)
                # Vectorized over all 8 phase bins at once:
                dphi = (p_ph[None, :] - cp[:, None] + math.pi) % (2.0 * math.pi) - math.pi
                d2 = dvel2[None, :] + (dphi / 0.65) ** 2  # (8, N_pool)
                if K < pool.size:
                    part = np.argpartition(d2, K - 1, axis=1)[:, :K]
                    row_idx = np.arange(N_PHASE_BINS)[:, None]
                    order = np.argsort(d2[row_idx, part], axis=1)
                    top_local = part[row_idx, order]
                else:
                    top_local = np.argsort(d2, axis=1)[:, :K]
                chosen = pool[top_local].astype(np.int32)
                if K < bucket_candidates:
                    pad = np.repeat(chosen[:, -1:], bucket_candidates - K, axis=1)
                    chosen = np.concatenate([chosen, pad], axis=1)
                bucket_table[ix, iy, iw, :, :] = chosen

    return {
        "cmd_vel_ref": cmd_vel_ref,
        "gait_phase": gait_phase,
        "clip_last": clip_last,
        "stand_ref_71": stand_ref_71,
        "default_joint_pos": q0_f32,
        "bucket_table": bucket_table,
        "vx_edges": vx_edges,
        "vy_edges": vy_edges,
        "wz_edges": wz_edges,
        "phase_edges": phase_edges,
        "fps": np.array([fps], dtype=np.float32),
    }


def save_deploy_table_npz(
    out_path: str | Path,
    ref_71: np.ndarray | torch.Tensor,
    index_dict: dict[str, np.ndarray],
    lookahead_keep: int = 60,
    deploy_candidates: int = 2,
) -> dict[str, Any]:
    """Save a compact self-contained ``.npz`` table for CPU ``VelocityMotionSynthesizerNumpy`` at deploy time.

    Compacts ``ref_71`` to only the contiguous frame windows reachable from the top ``deploy_candidates``
    slots of ``bucket_table`` (up to ``lookahead_keep`` frames per candidate) so multi-hour libraries
    shrink to ~8-12 MB on robot PC2 while keeping ``slot=0`` bit-identical.
    """
    ref_np = ref_71.detach().cpu().to(torch.float16).numpy() if isinstance(ref_71, torch.Tensor) else np.asarray(ref_71, dtype=np.float16)
    M = ref_np.shape[0]
    clip_last_full = np.asarray(index_dict["clip_last"], dtype=np.int32)
    btable_full = np.asarray(index_dict["bucket_table"], dtype=np.int32)[..., : max(1, int(deploy_candidates))]

    keep_mask = np.zeros(M, dtype=bool)
    unique_starts = np.unique(btable_full.reshape(-1))
    for s in unique_starts.tolist():
        end = min(int(clip_last_full[s]) + 1, int(s) + int(lookahead_keep))
        keep_mask[int(s) : end] = True

    if keep_mask.all():
        sub_ref = ref_np
        sub_cmd_vel = np.asarray(index_dict["cmd_vel_ref"], dtype=np.float16)
        sub_phase = np.asarray(index_dict["gait_phase"], dtype=np.float16)
        sub_last = clip_last_full
        sub_btable = btable_full
    else:
        # Pack contiguous kept runs into a compact array and remap indices + clip_last.
        padded = np.concatenate([[False], keep_mask, [False]])
        r_starts = np.nonzero(padded[1:] & ~padded[:-1])[0]
        r_ends = np.nonzero(~padded[1:] & padded[:-1])[0]
        old_to_new = np.full(M, -1, dtype=np.int32)
        ref_parts, vel_parts, ph_parts, last_parts = [], [], [], []
        cur = 0
        for rs, re_ in zip(r_starts.tolist(), r_ends.tolist()):
            # Split further if a run crosses an original clip boundary!
            pos = rs
            while pos < re_:
                seg_end = min(re_, int(clip_last_full[pos]) + 1)
                ln = seg_end - pos
                old_to_new[pos:seg_end] = np.arange(cur, cur + ln, dtype=np.int32)
                ref_parts.append(ref_np[pos:seg_end])
                vel_parts.append(np.asarray(index_dict["cmd_vel_ref"][pos:seg_end], dtype=np.float16))
                ph_parts.append(np.asarray(index_dict["gait_phase"][pos:seg_end], dtype=np.float16))
                last_parts.append(np.full(ln, cur + ln - 1, dtype=np.int32))
                cur += ln
                pos = seg_end
        sub_ref = np.concatenate(ref_parts, axis=0)
        sub_cmd_vel = np.concatenate(vel_parts, axis=0)
        sub_phase = np.concatenate(ph_parts, axis=0)
        sub_last = np.concatenate(last_parts, axis=0)
        sub_btable = old_to_new[btable_full]
        assert (sub_btable >= 0).all(), "remapped bucket_table contains unmapped frame"

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        ref_71=sub_ref,
        cmd_vel_ref=sub_cmd_vel,
        gait_phase=sub_phase,
        clip_last=sub_last,
        stand_ref_71=np.asarray(index_dict["stand_ref_71"], dtype=np.float32),
        default_joint_pos=np.asarray(index_dict["default_joint_pos"], dtype=np.float32),
        bucket_table=sub_btable.astype(np.int32),
        vx_edges=np.asarray(index_dict["vx_edges"], dtype=np.float32),
        vy_edges=np.asarray(index_dict["vy_edges"], dtype=np.float32),
        wz_edges=np.asarray(index_dict["wz_edges"], dtype=np.float32),
        phase_edges=np.asarray(index_dict["phase_edges"], dtype=np.float32),
        fps=np.asarray(index_dict["fps"], dtype=np.float32),
    )
    return {"path": str(out_path), "frames": int(sub_ref.shape[0]), "size_bytes": int(out_path.stat().st_size)}


# ----------------------------------------------------------------------------- Torch Batched Synthesizer


@dataclass
class SynthStateTorch:
    """Per-env state of ``VelocityMotionSynthesizerTorch`` (functional for ``rollout_horizon``)."""

    frame: torch.Tensor  # (N,) int64 active clip frame
    prev_frame: torch.Tensor  # (N,) int64 outgoing clip frame during crossfade
    blend_rem: torch.Tensor  # (N,) int64 remaining crossfade frames (0..12)
    steps_on_clip: torch.Tensor  # (N,) int64 dwell counter since last switch
    stand_alpha: torch.Tensor  # (N,) float32 in [0, 1] (1 = pure stand, 0 = pure walk)
    was_standing: torch.Tensor  # (N,) bool previous m_walk < 0.5
    anchor_xy: torch.Tensor  # (N, 2) float32 virtual reference xy (origin-relative)
    anchor_yaw: torch.Tensor  # (N,) float32 virtual reference heading yaw

    def clone(self) -> "SynthStateTorch":
        return SynthStateTorch(
            frame=self.frame.clone(),
            prev_frame=self.prev_frame.clone(),
            blend_rem=self.blend_rem.clone(),
            steps_on_clip=self.steps_on_clip.clone(),
            stand_alpha=self.stand_alpha.clone(),
            was_standing=self.was_standing.clone(),
            anchor_xy=self.anchor_xy.clone(),
            anchor_yaw=self.anchor_yaw.clone(),
        )


@dataclass
class HorizonSynthRollout:
    """Output of ``VelocityMotionSynthesizerTorch.rollout_horizon`` for ``imagine()``."""

    goals: torch.Tensor  # (H+1, n, 692)
    g_kin: torch.Tensor  # (H+1, n, 680)
    c_cmd: torch.Tensor  # (H+1, n, 12)
    cmd_vel: torch.Tensor  # (H+1, n, 3)
    walk_mask: torch.Tensor  # (H+1, n)
    ref_71: torch.Tensor  # (H+1, n, 71)
    body_pos_w: torch.Tensor  # (H+1, n, B, 3)
    body_quat_w: torch.Tensor  # (H+1, n, B, 4)
    body_lin_vel_w: torch.Tensor  # (H+1, n, B, 3)
    body_ang_vel_w: torch.Tensor  # (H+1, n, B, 3)

    def ref_at(self, t: int):
        """Return ``ReferenceFrame`` at step ``t`` (drop-in match for ``imagination/rollout.py:ref_at``)."""
        from supermimic.world_model.heads import ReferenceFrame

        return ReferenceFrame(
            body_pos_w=self.body_pos_w[t],
            body_quat_w=self.body_quat_w[t],
            body_lin_vel_w=self.body_lin_vel_w[t],
            body_ang_vel_w=self.body_ang_vel_w[t],
            root_pos_w=self.ref_71[t, :, 0:3],
            root_quat_w=self.ref_71[t, :, 3:7],
        )


class VelocityMotionSynthesizerTorch:
    """Batched GPU/CPU Torch velocity-driven kinematic reference synthesizer."""

    def __init__(
        self,
        ref_71: torch.Tensor | np.ndarray,
        index_dict: dict[str, Any],
        num_envs: int,
        tracked_body_names: tuple[str, ...] | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        future_frames: int = FUTURE_FRAMES_DEFAULT,
        store_fp16: bool = True,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_envs = int(num_envs)
        self.future_frames = int(future_frames)
        self.fps = float(np.asarray(index_dict.get("fps", [50.0])).reshape(-1)[0])
        self.dt = 1.0 / self.fps

        store_dt = torch.float16 if store_fp16 else dtype
        if isinstance(ref_71, torch.Tensor):
            self._ref = ref_71.detach().to(device=self.device, dtype=store_dt)
        else:
            self._ref = torch.as_tensor(np.asarray(ref_71), device=self.device, dtype=store_dt)

        t_f32 = lambda k: torch.as_tensor(np.asarray(index_dict[k]), device=self.device, dtype=dtype)  # noqa: E731
        self.cmd_vel_ref = t_f32("cmd_vel_ref")
        self.gait_phase = t_f32("gait_phase")
        self.clip_last = torch.as_tensor(np.asarray(index_dict["clip_last"]), device=self.device, dtype=torch.long)
        self.stand_ref_71 = t_f32("stand_ref_71")
        self.default_joint_pos = t_f32("default_joint_pos")
        self.bucket_table = torch.as_tensor(np.asarray(index_dict["bucket_table"]), device=self.device, dtype=torch.long)
        self.num_candidates = int(self.bucket_table.shape[-1])

        self._offs_k = torch.arange(self.future_frames, device=self.device, dtype=torch.long)
        self._grav_down = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=dtype)
        self._q_ident = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device, dtype=dtype)

        # Optional G1Kinematics for 14-body ReferenceFrame queries.
        if tracked_body_names is None:
            from supermimic.envs.tracking_env_cfg import TRACKED_BODIES

            tracked_body_names = TRACKED_BODIES
        self.tracked_body_names = tuple(tracked_body_names)
        self._fk = None
        self._tracked_idx = None

        n = self.num_envs
        init_f = int(self.bucket_table[0, 0, 0, 0, 0].item())
        self.state = SynthStateTorch(
            frame=torch.full((n,), init_f, dtype=torch.long, device=self.device),
            prev_frame=torch.full((n,), init_f, dtype=torch.long, device=self.device),
            blend_rem=torch.zeros(n, dtype=torch.long, device=self.device),
            steps_on_clip=torch.full((n,), MIN_SWITCH_INTERVAL, dtype=torch.long, device=self.device),
            stand_alpha=torch.ones(n, dtype=dtype, device=self.device),
            was_standing=torch.ones(n, dtype=torch.bool, device=self.device),
            anchor_xy=torch.zeros(n, 2, dtype=dtype, device=self.device),
            anchor_yaw=torch.zeros(n, dtype=dtype, device=self.device),
        )

    @classmethod
    def from_library_pt(
        cls,
        pt_path: str | Path,
        num_envs: int,
        tracked_body_names: tuple[str, ...] | None = None,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
        future_frames: int = FUTURE_FRAMES_DEFAULT,
    ) -> "VelocityMotionSynthesizerTorch":
        pack = torch.load(pt_path, map_location="cpu", weights_only=False)
        if "bucket_table" not in pack:
            idx = build_omni_index(pack["ref"], pack["starts"], pack["lengths"])
        else:
            idx = pack
        return cls(
            pack["ref"],
            idx,
            num_envs=num_envs,
            tracked_body_names=tracked_body_names,
            device=device,
            dtype=dtype,
            future_frames=future_frames,
        )

    @property
    def fk(self):
        if self._fk is None:
            from supermimic.kinematics.g1_fk import G1Kinematics

            self._fk = G1Kinematics(load_g1_model(), device=self.device, dtype=self.dtype)
            self._tracked_idx = self._fk.body_indices(self.tracked_body_names)
        return self._fk

    def get_state(self, env_ids: torch.Tensor | None = None) -> SynthStateTorch:
        s = self.state
        if env_ids is None:
            return s.clone()
        return SynthStateTorch(
            frame=s.frame[env_ids].clone(),
            prev_frame=s.prev_frame[env_ids].clone(),
            blend_rem=s.blend_rem[env_ids].clone(),
            steps_on_clip=s.steps_on_clip[env_ids].clone(),
            stand_alpha=s.stand_alpha[env_ids].clone(),
            was_standing=s.was_standing[env_ids].clone(),
            anchor_xy=s.anchor_xy[env_ids].clone(),
            anchor_yaw=s.anchor_yaw[env_ids].clone(),
        )

    def set_state(self, st: SynthStateTorch, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.state = st.clone()
            return
        self.state.frame[env_ids] = st.frame
        self.state.prev_frame[env_ids] = st.prev_frame
        self.state.blend_rem[env_ids] = st.blend_rem
        self.state.steps_on_clip[env_ids] = st.steps_on_clip
        self.state.stand_alpha[env_ids] = st.stand_alpha
        self.state.was_standing[env_ids] = st.was_standing
        self.state.anchor_xy[env_ids] = st.anchor_xy
        self.state.anchor_yaw[env_ids] = st.anchor_yaw

    def _lookup_bucket(
        self,
        v_star: torch.Tensor,
        phi: torch.Tensor,
        deterministic: bool = True,
    ) -> torch.Tensor:
        vx, vy, wz = v_star[..., 0], v_star[..., 1], v_star[..., 2]
        ix = ((vx - VX_MIN) / (VX_MAX - VX_MIN) * N_VX_BINS).floor().long().clamp(0, N_VX_BINS - 1)
        iy = ((vy + VY_MAX) / (2.0 * VY_MAX) * N_VY_BINS).floor().long().clamp(0, N_VY_BINS - 1)
        iw = ((wz + WZ_MAX) / (2.0 * WZ_MAX) * N_WZ_BINS).floor().long().clamp(0, N_WZ_BINS - 1)
        ip = (torch.remainder(phi, 2.0 * math.pi) / (2.0 * math.pi) * N_PHASE_BINS).floor().long().clamp(0, N_PHASE_BINS - 1)
        if deterministic or self.num_candidates <= 1:
            slot = torch.zeros_like(ix)
        else:
            slot = torch.randint(0, self.num_candidates, ix.shape, device=self.device)
        return self.bucket_table[ix, iy, iw, ip, slot]

    def reset(
        self,
        env_ids: torch.Tensor | None = None,
        c_cmd: torch.Tensor | None = None,
        anchor_xy: torch.Tensor | None = None,
        anchor_yaw: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = env_ids.to(device=self.device, dtype=torch.long)
        m = ids.numel()
        if m == 0:
            return
        if c_cmd is None:
            v_star = torch.zeros(m, 3, dtype=self.dtype, device=self.device)
            phi = torch.zeros(m, dtype=self.dtype, device=self.device)
            m_walk = torch.zeros(m, dtype=self.dtype, device=self.device)
        else:
            cc = c_cmd.to(device=self.device, dtype=self.dtype)
            if cc.shape[0] == self.num_envs and m != self.num_envs:
                cc = cc[ids]
            v_star = cc[:, 0:3]
            phi = torch.remainder(torch.atan2(cc[:, 9], cc[:, 10]), 2.0 * math.pi)
            m_walk = cc[:, 11]

        f0 = self._lookup_bucket(v_star, phi, deterministic=deterministic)
        is_stand = m_walk < 0.5
        self.state.frame[ids] = f0
        self.state.prev_frame[ids] = f0
        self.state.blend_rem[ids] = 0
        self.state.steps_on_clip[ids] = MIN_SWITCH_INTERVAL
        self.state.stand_alpha[ids] = torch.where(is_stand, torch.ones_like(m_walk), torch.zeros_like(m_walk))
        self.state.was_standing[ids] = is_stand
        if anchor_xy is not None:
            axy = anchor_xy.to(device=self.device, dtype=self.dtype)
            self.state.anchor_xy[ids] = axy[ids] if (axy.shape[0] == self.num_envs and m != self.num_envs) else axy
        else:
            self.state.anchor_xy[ids] = 0.0
        if anchor_yaw is not None:
            ay = anchor_yaw.to(device=self.device, dtype=self.dtype)
            self.state.anchor_yaw[ids] = ay[ids] if (ay.shape[0] == self.num_envs and m != self.num_envs) else ay
        else:
            self.state.anchor_yaw[ids] = 0.0

    def _extract_local_features(self, frames: torch.Tensor):
        """Extract heading-invariant pose & velocity components for arbitrary frame indices ``(...)``."""
        r = self._ref[frames].to(self.dtype)
        z = r[..., 2:3]
        q_w = r[..., 3:7]
        q_w = q_w / q_w.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
        jp = r[..., 7:36]
        v_w = r[..., 36:39]
        w_w = r[..., 39:42]
        jv = r[..., 42:71]

        yaw = _heading_yaw_torch(q_w)
        q_yaw = _quat_from_yaw_torch(yaw)
        q_tilt = _quat_mul_torch(_quat_conj_torch(q_yaw), q_w)
        q_tilt = q_tilt / q_tilt.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
        v_h = _quat_rot_inv_torch(q_yaw, v_w)
        w_b = _quat_rot_inv_torch(q_w, w_w)
        wz_m = w_w[..., 2]
        v_bar = self.cmd_vel_ref[frames]
        return z, q_tilt, jp, jv, v_h, w_b, wz_m, v_bar

    def step_functional(
        self,
        st: SynthStateTorch,
        c_cmd: torch.Tensor,
        deterministic: bool = True,
    ) -> tuple[SynthStateTorch, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stateless functional synthesizer step -> ``(next_state, ref_71, g_kin, goal)``."""
        cc = c_cmd.to(device=self.device, dtype=self.dtype)
        v_star = cc[:, 0:3]  # (N, 3)
        phi = torch.remainder(torch.atan2(cc[:, 9], cc[:, 10]), 2.0 * math.pi)
        m_walk = cc[:, 11]  # (N,)
        walking = m_walk >= 0.5

        # 1. Decide whether to trigger a phase-locked clip switch.
        cur_last = self.clip_last[st.frame]
        near_end = (cur_last - st.frame) < CROSSFADE_FRAMES
        cur_vbar = self.cmd_vel_ref[st.frame]
        vel_dist = torch.sqrt(
            ((v_star[:, 0] - cur_vbar[:, 0]) / 0.50) ** 2
            + ((v_star[:, 1] - cur_vbar[:, 1]) / 0.35) ** 2
            + ((v_star[:, 2] - cur_vbar[:, 2]) / 0.80) ** 2
        )
        vel_mismatch = (vel_dist > SWITCH_VEL_DIST_THR) & (st.steps_on_clip >= MIN_SWITCH_INTERVAL)
        waking_up = st.was_standing & walking
        do_switch = walking & (st.blend_rem == 0) & (near_end | vel_mismatch | waking_up)

        # Choose lead swing foot when breaking out of stand so lateral/turn steps never cross legs!
        swing_left_first = (v_star[:, 1] > 0.02) | ((v_star[:, 1].abs() <= 0.02) & (v_star[:, 2] > 0.0))
        phi_wake = torch.where(swing_left_first, torch.full_like(phi, math.pi), torch.zeros_like(phi))
        phi_query = torch.where(waking_up, phi_wake, phi)

        cand_f = self._lookup_bucket(v_star, phi_query, deterministic=deterministic)
        frame = torch.where(do_switch, cand_f, st.frame)
        prev_frame = torch.where(do_switch, st.frame, st.prev_frame)
        blend_rem = torch.where(
            do_switch & ~waking_up,
            torch.full_like(st.blend_rem, CROSSFADE_FRAMES),
            st.blend_rem,
        )
        steps_on_clip = torch.where(do_switch, torch.zeros_like(st.steps_on_clip), st.steps_on_clip)

        # 2. Gather K future frames (offsets 0 .. K-1) for both primary and crossfade-outgoing clips.
        K = self.future_frames
        offs = self._offs_k[None, :]  # (1, K)
        f_last = self.clip_last[frame][:, None]
        p_last = self.clip_last[prev_frame][:, None]
        f_idx = torch.minimum(frame[:, None] + offs, f_last)  # (N, K)
        p_idx = torch.minimum(prev_frame[:, None] + offs, p_last)  # (N, K)

        z, q_tilt, jp, jv, v_h, w_b, wz_m, v_bar = self._extract_local_features(f_idx)

        rem_k = (blend_rem[:, None] - offs).clamp_min(0)  # (N, K)
        if bool((rem_k > 0).any()):
            zp, q_tilt_p, jpp, jvp, v_hp, w_bp, wz_mp, v_bar_p = self._extract_local_features(p_idx)
            u = ((CROSSFADE_FRAMES + 1 - rem_k).to(self.dtype) / float(CROSSFADE_FRAMES)).clamp(0.0, 1.0)
            s_cf = torch.where(rem_k > 0, 0.5 - 0.5 * torch.cos(math.pi * u), torch.ones_like(u))
            s_cf_1 = s_cf.unsqueeze(-1)
            z = (1.0 - s_cf_1) * zp + s_cf_1 * z
            q_tilt = _nlerp_torch(q_tilt_p, q_tilt, s_cf)
            jp = (1.0 - s_cf_1) * jpp + s_cf_1 * jp
            jv = (1.0 - s_cf_1) * jvp + s_cf_1 * jv
            v_h = (1.0 - s_cf_1) * v_hp + s_cf_1 * v_h
            w_b = (1.0 - s_cf_1) * w_bp + s_cf_1 * w_b
            wz_m = (1.0 - s_cf) * wz_mp + s_cf * wz_m
            v_bar = (1.0 - s_cf_1) * v_bar_p + s_cf_1 * v_bar

        # 3. Residual root velocity warping + gentle leg excursion scaling.
        v_star_k = v_star[:, None, :]  # (N, 1, 3)
        dv_xy = (v_star_k[..., 0:2] - v_bar[..., 0:2]).clamp(-WARP_DV_MAX, WARP_DV_MAX)
        dwz = (v_star_k[..., 2] - v_bar[..., 2]).clamp(-WARP_DWZ_MAX, WARP_DWZ_MAX)

        v_h_warp = torch.cat([v_h[..., 0:2] + dv_xy, v_h[..., 2:3]], dim=-1)
        wz_warp = wz_m + dwz
        dw_vec = torch.stack([torch.zeros_like(dwz), torch.zeros_like(dwz), dwz], dim=-1)
        w_b_warp = w_b + _quat_rot_inv_torch(q_tilt, dw_vec)

        spd_star = torch.hypot(v_star_k[..., 0], v_star_k[..., 1])
        spd_bar = torch.hypot(v_bar[..., 0], v_bar[..., 1]).clamp_min(0.15)
        beta = torch.where(
            walking[:, None],
            (spd_star / spd_bar).clamp(0.85, 1.15),
            torch.ones_like(spd_bar),
        ).unsqueeze(-1)
        q0 = self.default_joint_pos
        jp_leg = q0[:12] + beta * (jp[..., :12] - q0[:12])
        jp_warp = torch.cat([jp_leg, jp[..., 12:]], dim=-1)
        jv_warp = torch.cat([beta * jv[..., :12], jv[..., 12:]], dim=-1)

        # 4. Stand <-> Walk cosine blend across the K-step window.
        d_alpha = torch.where(walking, torch.full_like(m_walk, -START_BLEND_RATE), torch.full_like(m_walk, STOP_BLEND_RATE))
        alpha_k = (st.stand_alpha[:, None] + (offs.to(self.dtype) + 1.0) * d_alpha[:, None]).clamp(0.0, 1.0)
        w_st = 0.5 - 0.5 * torch.cos(math.pi * alpha_k)
        w_st_1 = w_st.unsqueeze(-1)

        z_st = self.stand_ref_71[2]
        q_ident = self._q_ident.expand_as(q_tilt)
        z_fin = (1.0 - w_st_1) * z + w_st_1 * z_st
        q_tilt_fin = _nlerp_torch(q_tilt, q_ident, w_st)
        jp_fin = (1.0 - w_st_1) * jp_warp + w_st_1 * q0
        jv_fin = (1.0 - w_st_1) * jv_warp
        v_h_fin = (1.0 - w_st_1) * v_h_warp
        w_b_fin = (1.0 - w_st_1) * w_b_warp
        wz_fin = (1.0 - w_st) * wz_warp

        # 5. Assemble 68-D per-frame goal features -> g_kin (N, K*68) & goal (N, K*68 + 12).
        grav_down = self._grav_down.expand_as(v_h_fin)
        proj_grav = _quat_rot_inv_torch(q_tilt_fin, grav_down)
        feat_k = torch.cat([jp_fin - q0, jv_fin, proj_grav, w_b_fin, v_h_fin, z_fin], dim=-1)  # (N, K, 68)
        g_kin = feat_k.reshape(cc.shape[0], K * GOAL_FEAT_DIM)
        goal = torch.cat([g_kin, cc], dim=-1)

        # 6. Construct world-frame k=0 ref_71 (N, 71) at current (anchor_xy, anchor_yaw) and integrate anchor.
        q_yaw_0 = _quat_from_yaw_torch(st.anchor_yaw)
        q_w_0 = _quat_mul_torch(q_yaw_0, q_tilt_fin[:, 0])
        q_w_0 = q_w_0 / q_w_0.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
        v_w_0 = _quat_rot_torch(q_yaw_0, v_h_fin[:, 0])
        w_w_0 = _quat_rot_torch(q_w_0, w_b_fin[:, 0])
        root_pos_0 = torch.cat([st.anchor_xy, z_fin[:, 0]], dim=-1)
        ref_71 = torch.cat([root_pos_0, q_w_0, jp_fin[:, 0], v_w_0, w_w_0, jv_fin[:, 0]], dim=-1)

        # Advance state for next tick.
        advance_clip = walking | (alpha_k[:, 0] < 1.0 - 1.0e-5)
        next_frame = torch.where(advance_clip, torch.minimum(frame + 1, self.clip_last[frame]), frame)
        next_prev = torch.where(blend_rem > 0, torch.minimum(prev_frame + 1, self.clip_last[prev_frame]), prev_frame)
        next_blend = (blend_rem - 1).clamp_min(0)
        next_steps = steps_on_clip + 1
        next_xy = st.anchor_xy + self.dt * v_w_0[:, 0:2]
        next_yaw = (st.anchor_yaw + self.dt * wz_fin[:, 0] + math.pi) % (2.0 * math.pi) - math.pi

        next_state = SynthStateTorch(
            frame=next_frame,
            prev_frame=next_prev,
            blend_rem=next_blend,
            steps_on_clip=next_steps,
            stand_alpha=alpha_k[:, 0],
            was_standing=~walking,
            anchor_xy=next_xy,
            anchor_yaw=next_yaw,
        )
        return next_state, ref_71, g_kin, goal

    def step(self, c_cmd: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance internal synthesizer state by one 50 Hz step -> ``(ref_71, g_kin, goal)``."""
        nxt, ref_71, g_kin, goal = self.step_functional(self.state, c_cmd, deterministic=deterministic)
        self.state = nxt
        return ref_71, g_kin, goal

    def ref71_to_bodies(self, ref_71: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute tracked-body world poses and velocities ``(..., B, 3/4)`` from ``ref_71 (..., 71)`` via ``G1Kinematics``."""
        fk = self.fk
        q_w = ref_71[..., 3:7]
        w_b = _quat_rot_inv_torch(q_w, ref_71[..., 39:42])
        qpos = ref_71[..., 0:36]
        qvel = torch.cat([ref_71[..., 36:39], w_b, ref_71[..., 42:71]], dim=-1)
        with torch.no_grad():
            out = fk(qpos, qvel)
        idx = self._tracked_idx
        return {
            "pos_w": out["pos"][..., idx, :],
            "quat_w": out["quat"][..., idx, :],
            "lin_vel_w": out["lin_vel"][..., idx, :],
            "ang_vel_w": out["ang_vel"][..., idx, :],
        }

    def ref71_to_reference_frame(self, ref_71: torch.Tensor):
        """Convert ``ref_71 (N, 71)`` into ``world_model.heads.ReferenceFrame``."""
        from supermimic.world_model.heads import ReferenceFrame

        b = self.ref71_to_bodies(ref_71)
        return ReferenceFrame(
            body_pos_w=b["pos_w"],
            body_quat_w=b["quat_w"],
            body_lin_vel_w=b["lin_vel_w"],
            body_ang_vel_w=b["ang_vel_w"],
            root_pos_w=ref_71[..., 0:3],
            root_quat_w=ref_71[..., 3:7],
        )

    @torch.no_grad()
    def rollout_horizon(
        self,
        synth_state: SynthStateTorch,
        filter_state: VelFilterStateTorch,
        c_raw: torch.Tensor,
        cmd_filter: VelCommandFilterTorch | None = None,
        H: int = 32,
        K: int | None = None,
        deterministic: bool = True,
    ) -> HorizonSynthRollout:
        """Roll filter + synthesizer ``H + 1`` steps ahead in one batched GPU call for ``imagine()``.

        ``c_raw`` may be either ``(n, 3)`` (held constant across the horizon, causal) or ``(H+1, n, 3)``.
        All ``(H+1) * n`` 14-body FK evaluations run in a single fused ``G1Kinematics`` batch.
        """
        n = synth_state.frame.shape[0]
        if K is not None and K != self.future_frames:
            raise ValueError(f"requested K={K} differs from synthesizer future_frames={self.future_frames}")
        flt = cmd_filter or VelCommandFilterTorch(n, device=self.device, dtype=self.dtype, dt=self.dt)

        st_s = synth_state.clone()
        st_f = filter_state.clone()
        raw_seq = c_raw.unsqueeze(0).expand(H + 1, n, 3) if c_raw.ndim == 2 else c_raw

        goals, g_kins, c_cmds, refs = [], [], [], []
        for t in range(H + 1):
            st_f, cc = flt.step_functional(st_f, raw_seq[t], step_phase=True)
            st_s, r71, gk, gl = self.step_functional(st_s, cc, deterministic=deterministic)
            goals.append(gl)
            g_kins.append(gk)
            c_cmds.append(cc)
            refs.append(r71)

        goals_t = torch.stack(goals, dim=0)  # (H+1, n, 692)
        g_kin_t = torch.stack(g_kins, dim=0)  # (H+1, n, 680)
        c_cmd_t = torch.stack(c_cmds, dim=0)  # (H+1, n, 12)
        ref_t = torch.stack(refs, dim=0)  # (H+1, n, 71)

        bodies = self.ref71_to_bodies(ref_t.reshape((H + 1) * n, 71))
        B = len(self.tracked_body_names)
        return HorizonSynthRollout(
            goals=goals_t,
            g_kin=g_kin_t,
            c_cmd=c_cmd_t,
            cmd_vel=c_cmd_t[..., 0:3],
            walk_mask=c_cmd_t[..., 11],
            ref_71=ref_t,
            body_pos_w=bodies["pos_w"].reshape(H + 1, n, B, 3),
            body_quat_w=bodies["quat_w"].reshape(H + 1, n, B, 4),
            body_lin_vel_w=bodies["lin_vel_w"].reshape(H + 1, n, B, 3),
            body_ang_vel_w=bodies["ang_vel_w"].reshape(H + 1, n, B, 3),
        )


# ----------------------------------------------------------------------------- Pure-NumPy Single-Env Deploy Synthesizer


class VelocityMotionSynthesizerNumpy:
    """Lightweight pure-NumPy velocity synthesizer (< 0.15 ms/step on CPU, zero torch/mujoco dependency)."""

    def __init__(
        self,
        ref_71: np.ndarray,
        index_dict: dict[str, Any],
        future_frames: int = FUTURE_FRAMES_DEFAULT,
        store_fp16: bool = True,
    ):
        self.future_frames = int(future_frames)
        self.fps = float(np.asarray(index_dict.get("fps", [50.0])).reshape(-1)[0])
        self.dt = 1.0 / self.fps

        arr = np.asarray(ref_71)
        self._ref = arr.astype(np.float16 if store_fp16 else np.float32, copy=False)
        self.cmd_vel_ref = np.asarray(index_dict["cmd_vel_ref"], dtype=np.float32)
        self.gait_phase = np.asarray(index_dict["gait_phase"], dtype=np.float32)
        self.clip_last = np.asarray(index_dict["clip_last"], dtype=np.int64)
        self.stand_ref_71 = np.asarray(index_dict["stand_ref_71"], dtype=np.float32)
        self.default_joint_pos = np.asarray(index_dict["default_joint_pos"], dtype=np.float32)
        self.bucket_table = np.asarray(index_dict["bucket_table"], dtype=np.int64)
        self.num_candidates = int(self.bucket_table.shape[-1])

        self._offs_k = np.arange(self.future_frames, dtype=np.int64)
        self._grav_down = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self._q_ident = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.reset()

    @classmethod
    def from_npz(cls, npz_path: str | Path, future_frames: int = FUTURE_FRAMES_DEFAULT) -> "VelocityMotionSynthesizerNumpy":
        with np.load(npz_path) as z:
            d = {k: z[k] for k in z.files}
        return cls(d["ref_71"], d, future_frames=future_frames, store_fp16=(d["ref_71"].dtype == np.float16))

    def _lookup_bucket(self, v_star: np.ndarray, phi: float) -> int:
        vx, vy, wz = float(v_star[0]), float(v_star[1]), float(v_star[2])
        ix = int(np.clip(math.floor((vx - VX_MIN) / (VX_MAX - VX_MIN) * N_VX_BINS), 0, N_VX_BINS - 1))
        iy = int(np.clip(math.floor((vy + VY_MAX) / (2.0 * VY_MAX) * N_VY_BINS), 0, N_VY_BINS - 1))
        iw = int(np.clip(math.floor((wz + WZ_MAX) / (2.0 * WZ_MAX) * N_WZ_BINS), 0, N_WZ_BINS - 1))
        ip = int(np.clip(math.floor((phi % (2.0 * math.pi)) / (2.0 * math.pi) * N_PHASE_BINS), 0, N_PHASE_BINS - 1))
        return int(self.bucket_table[ix, iy, iw, ip, 0])

    def reset(
        self,
        c_cmd: np.ndarray | None = None,
        anchor_xy: np.ndarray | None = None,
        anchor_yaw: float = 0.0,
    ) -> None:
        if c_cmd is None:
            v_star = np.zeros(3, dtype=np.float32)
            phi = 0.0
            m_walk = 0.0
        else:
            cc = np.asarray(c_cmd, dtype=np.float32).reshape(12)
            v_star = cc[0:3]
            phi = float(math.atan2(float(cc[9]), float(cc[10])) % (2.0 * math.pi))
            m_walk = float(cc[11])
        f0 = self._lookup_bucket(v_star, phi)
        is_stand = m_walk < 0.5
        self.frame: int = f0
        self.prev_frame: int = f0
        self.blend_rem: int = 0
        self.steps_on_clip: int = MIN_SWITCH_INTERVAL
        self.stand_alpha: float = 1.0 if is_stand else 0.0
        self.was_standing: bool = is_stand
        self.anchor_xy = np.zeros(2, dtype=np.float32) if anchor_xy is None else np.asarray(anchor_xy, dtype=np.float32).reshape(2).copy()
        self.anchor_yaw: float = float(anchor_yaw)

    def _extract_local_features(self, frames: np.ndarray):
        r = self._ref[frames].astype(np.float32)
        z = r[:, 2:3]
        q_w = r[:, 3:7]
        q_w = q_w / np.maximum(np.linalg.norm(q_w, axis=-1, keepdims=True), 1.0e-8)
        jp = r[:, 7:36]
        v_w = r[:, 36:39]
        w_w = r[:, 39:42]
        jv = r[:, 42:71]

        yaw = _heading_yaw_np(q_w)
        q_yaw = _quat_from_yaw_np(yaw)
        q_tilt = _quat_mul_np(_quat_conj_np(q_yaw), q_w)
        q_tilt = q_tilt / np.maximum(np.linalg.norm(q_tilt, axis=-1, keepdims=True), 1.0e-8)
        v_h = _quat_rot_inv_np(q_yaw, v_w)
        w_b = _quat_rot_inv_np(q_w, w_w)
        wz_m = w_w[:, 2]
        v_bar = self.cmd_vel_ref[frames]
        return z, q_tilt, jp, jv, v_h, w_b, wz_m, v_bar

    def step(self, c_cmd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance one 50 Hz tick and return float32 ``(ref_71 (71,), g_kin (680,), goal (692,))``."""
        cc = np.asarray(c_cmd, dtype=np.float32).reshape(12)
        v_star = cc[0:3]
        phi = float(math.atan2(float(cc[9]), float(cc[10])) % (2.0 * math.pi))
        m_walk = float(cc[11])
        walking = m_walk >= 0.5

        cur_last = int(self.clip_last[self.frame])
        near_end = (cur_last - self.frame) < CROSSFADE_FRAMES
        cur_vbar = self.cmd_vel_ref[self.frame]
        vel_dist = math.sqrt(
            ((float(v_star[0]) - float(cur_vbar[0])) / 0.50) ** 2
            + ((float(v_star[1]) - float(cur_vbar[1])) / 0.35) ** 2
            + ((float(v_star[2]) - float(cur_vbar[2])) / 0.80) ** 2
        )
        vel_mismatch = (vel_dist > SWITCH_VEL_DIST_THR) and (self.steps_on_clip >= MIN_SWITCH_INTERVAL)
        waking_up = self.was_standing and walking

        if walking and self.blend_rem == 0 and (near_end or vel_mismatch or waking_up):
            if waking_up:
                swing_left = (float(v_star[1]) > 0.02) or (abs(float(v_star[1])) <= 0.02 and float(v_star[2]) > 0.0)
                phi_q = math.pi if swing_left else 0.0
            else:
                phi_q = phi
            cand_f = self._lookup_bucket(v_star, phi_q)
            self.prev_frame = self.frame
            self.frame = cand_f
            if not waking_up:
                self.blend_rem = CROSSFADE_FRAMES
            self.steps_on_clip = 0

        K = self.future_frames
        f_idx = np.minimum(self.frame + self._offs_k, self.clip_last[self.frame])
        z, q_tilt, jp, jv, v_h, w_b, wz_m, v_bar = self._extract_local_features(f_idx)

        if self.blend_rem > 0:
            p_idx = np.minimum(self.prev_frame + self._offs_k, self.clip_last[self.prev_frame])
            zp, q_tilt_p, jpp, jvp, v_hp, w_bp, wz_mp, v_bar_p = self._extract_local_features(p_idx)
            rem_k = np.maximum(self.blend_rem - self._offs_k, 0)
            u = np.clip((CROSSFADE_FRAMES + 1 - rem_k).astype(np.float32) / float(CROSSFADE_FRAMES), 0.0, 1.0)
            s_cf = np.where(rem_k > 0, 0.5 - 0.5 * np.cos(np.float32(math.pi) * u), np.ones_like(u)).astype(np.float32)
            s_cf_1 = s_cf[:, None]
            z = (1.0 - s_cf_1) * zp + s_cf_1 * z
            q_tilt = _nlerp_np(q_tilt_p, q_tilt, s_cf)
            jp = (1.0 - s_cf_1) * jpp + s_cf_1 * jp
            jv = (1.0 - s_cf_1) * jvp + s_cf_1 * jv
            v_h = (1.0 - s_cf_1) * v_hp + s_cf_1 * v_h
            w_b = (1.0 - s_cf_1) * w_bp + s_cf_1 * w_b
            wz_m = (1.0 - s_cf) * wz_mp + s_cf * wz_m
            v_bar = (1.0 - s_cf_1) * v_bar_p + s_cf_1 * v_bar

        dv_xy = np.clip(v_star[None, 0:2] - v_bar[:, 0:2], -WARP_DV_MAX, WARP_DV_MAX).astype(np.float32)
        dwz = np.clip(v_star[2] - v_bar[:, 2], -WARP_DWZ_MAX, WARP_DWZ_MAX).astype(np.float32)
        v_h_warp = np.concatenate([v_h[:, 0:2] + dv_xy, v_h[:, 2:3]], axis=-1)
        wz_warp = wz_m + dwz
        dw_vec = np.stack([np.zeros_like(dwz), np.zeros_like(dwz), dwz], axis=-1)
        w_b_warp = w_b + _quat_rot_inv_np(q_tilt, dw_vec)

        spd_star = math.hypot(float(v_star[0]), float(v_star[1]))
        spd_bar = np.maximum(np.hypot(v_bar[:, 0], v_bar[:, 1]), 0.15)
        if walking:
            beta = np.clip(spd_star / spd_bar, 0.85, 1.15).astype(np.float32)[:, None]
        else:
            beta = np.ones((K, 1), dtype=np.float32)
        q0 = self.default_joint_pos
        jp_leg = q0[:12] + beta * (jp[:, :12] - q0[:12])
        jp_warp = np.concatenate([jp_leg, jp[:, 12:]], axis=-1)
        jv_warp = np.concatenate([beta * jv[:, :12], jv[:, 12:]], axis=-1)

        d_alpha = -START_BLEND_RATE if walking else STOP_BLEND_RATE
        alpha_k = np.clip(self.stand_alpha + (self._offs_k.astype(np.float32) + 1.0) * d_alpha, 0.0, 1.0).astype(np.float32)
        w_st = (0.5 - 0.5 * np.cos(np.float32(math.pi) * alpha_k)).astype(np.float32)
        w_st_1 = w_st[:, None]

        z_st = self.stand_ref_71[2]
        q_ident = np.broadcast_to(self._q_ident, q_tilt.shape)
        z_fin = (1.0 - w_st_1) * z + w_st_1 * z_st
        q_tilt_fin = _nlerp_np(q_tilt, q_ident, w_st)
        jp_fin = (1.0 - w_st_1) * jp_warp + w_st_1 * q0
        jv_fin = (1.0 - w_st_1) * jv_warp
        v_h_fin = (1.0 - w_st_1) * v_h_warp
        w_b_fin = (1.0 - w_st_1) * w_b_warp
        wz_fin = (1.0 - w_st) * wz_warp

        grav_down = np.broadcast_to(self._grav_down, v_h_fin.shape)
        proj_grav = _quat_rot_inv_np(q_tilt_fin, grav_down)
        feat_k = np.concatenate([jp_fin - q0, jv_fin, proj_grav, w_b_fin, v_h_fin, z_fin], axis=-1).astype(np.float32)
        g_kin = feat_k.reshape(K * GOAL_FEAT_DIM)
        goal = np.concatenate([g_kin, cc], axis=-1).astype(np.float32)

        q_yaw_0 = _quat_from_yaw_np(np.array(self.anchor_yaw, dtype=np.float32))
        q_w_0 = _quat_mul_np(q_yaw_0, q_tilt_fin[0])
        q_w_0 = (q_w_0 / max(float(np.linalg.norm(q_w_0)), 1.0e-8)).astype(np.float32)
        v_w_0 = _quat_rot_np(q_yaw_0, v_h_fin[0]).astype(np.float32)
        w_w_0 = _quat_rot_np(q_w_0, w_b_fin[0]).astype(np.float32)
        root_pos_0 = np.array([self.anchor_xy[0], self.anchor_xy[1], z_fin[0, 0]], dtype=np.float32)
        ref_71 = np.concatenate([root_pos_0, q_w_0, jp_fin[0], v_w_0, w_w_0, jv_fin[0]], axis=-1).astype(np.float32)

        if walking or float(alpha_k[0]) < 1.0 - 1.0e-5:
            self.frame = min(self.frame + 1, int(self.clip_last[self.frame]))
        if self.blend_rem > 0:
            self.prev_frame = min(self.prev_frame + 1, int(self.clip_last[self.prev_frame]))
            self.blend_rem -= 1
        self.steps_on_clip += 1
        self.stand_alpha = float(alpha_k[0])
        self.was_standing = not walking
        self.anchor_xy = (self.anchor_xy + self.dt * v_w_0[0:2]).astype(np.float32)
        self.anchor_yaw = float((self.anchor_yaw + self.dt * float(wz_fin[0]) + math.pi) % (2.0 * math.pi) - math.pi)

        return ref_71, g_kin, goal
