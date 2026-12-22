"""Fast GPU-accelerated Studio Video Rerenderer & High-Res Paper Still Exporter.

Reads a ``*.vis.npz`` trajectory recorded by ``scripts/deploy/sim2sim.py`` (zero physics
re-simulation required), executes batched 36-step World Model closed-loop imagination
on GPU (or CPU), and renders publication-grade Studio MP4 / PNG stills with depth-aware
holographic blue ghosts, minimalist architectural obstacles, and anti-aliased HUD.

Usage:
  # Re-render at 1080p with minimal HUD (paper/demo video)
  MUJOCO_GL=egl uv run python scripts/render_footstep_studio.py \\
      logs/videos/footstep__footstep_walk_gen2_stable_60k__ego_random_forest.vis.npz \\
      --out logs/videos/demo_1080p.mp4 --width 1920 --height 1080 --hud minimal

  # Export 4K/2K static paper figures at specific timestamps
  MUJOCO_GL=egl uv run python scripts/render_footstep_studio.py \\
      logs/videos/footstep__footstep_walk_gen2_stable_60k__ego_random_forest.vis.npz \\
      --width 1920 --height 1080 --hud minimal --stills-at 8.0 22.0 45.0 --no-video
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "deploy"))

import sim_sensors as ss
from footstep_vis import (
    BevGroundPadController,
    GhostPoseSpec,
    HolographicGhostCompositor,
    ObstacleOcclusionFader,
    SmartFollowCamera,
    StudioHudRenderer,
    build_studio_models,
    decorate_studio_scene,
    format_profile_title,
    qpos36_to_model_qpos,
    solve_dual_leg_ik_np,
    update_studio_lights,
)
from footstep_wm_np import build_wm_xi_vector

from supermimic.deploy.stance_estimator import (
    _BODY_POS,
    _BODY_QUAT,
    _JNT_AXIS,
    FOOT_LEFT,
    FOOT_RIGHT,
    MODE_DS_STOP,
    MODE_L_SWING,
    MODE_R_SWING,
    SOLE_CENTER_OFFSET,
)
from supermimic.planner.types import (
    G1_NOMINAL_STANCE_WIDTH,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    DynamicObstacleTube,
    FootstepTarget,
)

DEFAULT_UNITREE_XML = REPO / "deploy_artifacts/unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
DEFAULT_WM_NPZ = REPO / "deploy_artifacts/footstep_walk_gen2_stable_60k/world_model.npz"


def _quat_norm_t(q: torch.Tensor) -> torch.Tensor:
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-8)


def _quat_mul_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def _quat_conj_t(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def _quat_apply_t(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_xyz = q[..., 1:4]
    t = 2.0 * torch.linalg.cross(q_xyz, v, dim=-1)
    return v + q[..., :1] * t + torch.linalg.cross(q_xyz, t, dim=-1)


def _quat_apply_inv_t(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_xyz = q[..., 1:4]
    t = 2.0 * torch.linalg.cross(q_xyz, v, dim=-1)
    return v - q[..., :1] * t + torch.linalg.cross(q_xyz, t, dim=-1)


def _quat_from_axis_angle_t(angle: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    half = 0.5 * angle.unsqueeze(-1)
    return torch.cat([torch.cos(half), axis * torch.sin(half)], dim=-1)


def _quat_from_rotvec_t(v: torch.Tensor) -> torch.Tensor:
    a2 = (v * v).sum(-1, keepdim=True)
    a = torch.sqrt(a2.clamp_min(1e-30))
    half = 0.5 * a
    small = a < 1e-4
    k = torch.where(small, 0.5 - a2 / 48.0, torch.sin(half) / a)
    w = torch.where(small, 1.0 - a2 / 8.0, torch.cos(half))
    return torch.cat([w, v * k], dim=-1)


def _heading_yaw_t(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    sy = 2.0 * (w * z + x * y)
    cy = 1.0 - 2.0 * (y * y + z * z)
    r2 = cy * cy + sy * sy
    x_safe = torch.where(r2 < 1e-6, cy + torch.where(cy >= 0.0, 1e-3, -1e-3), cy)
    return torch.atan2(sy, x_safe)


def _heading_quat_t(q: torch.Tensor) -> torch.Tensor:
    half = 0.5 * _heading_yaw_t(q)
    z = torch.zeros_like(half)
    return torch.stack([torch.cos(half), z, z, torch.sin(half)], dim=-1)


def _rot6d_from_quat_t(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        [
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
        ],
        dim=-1,
    )


def _soft_clamp_t(x: torch.Tensor, knee: float, margin: float) -> torch.Tensor:
    ax = x.abs()
    excess = (ax - knee).clamp_min(0.0)
    clamped = torch.sign(x) * (knee + margin * torch.tanh(excess / max(margin, 1e-8)))
    return torch.where(ax <= knee, x, clamped)


class TorchGpuWorldModel:
    """Zero-mjlab batched GPU runner loaded directly from ``world_model.npz``."""

    def __init__(self, npz_path: Path, device: str | torch.device) -> None:
        self.device = torch.device(device)
        with np.load(npz_path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}

        def _t(k: str, dtype=torch.float32) -> torch.Tensor:
            return torch.as_tensor(d[k], dtype=dtype, device=self.device)

        self.dt = float(np.asarray(d["dt"]).reshape(-1)[0])
        self.in_scale = _t("in_scale")
        self.out_scale = _t("out_scale")
        self.xi_offset = _t("xi_offset")
        self.xi_scale = _t("xi_scale")
        self.explicit_integration = bool(int(np.asarray(d["explicit_integration"]).reshape(-1)[0]))
        self.soft_clamp_vel = bool(int(np.asarray(d["soft_clamp_vel"]).reshape(-1)[0]))
        self.max_lin_vel_knee = float(np.asarray(d["max_lin_vel_knee"]).reshape(-1)[0])
        self.max_lin_vel_margin = float(np.asarray(d["max_lin_vel_margin"]).reshape(-1)[0])
        self.max_ang_vel_knee = float(np.asarray(d["max_ang_vel_knee"]).reshape(-1)[0])
        self.max_ang_vel_margin = float(np.asarray(d["max_ang_vel_margin"]).reshape(-1)[0])
        self.max_joint_vel_knee = float(np.asarray(d["max_joint_vel_knee"]).reshape(-1)[0])
        self.max_joint_vel_margin = float(np.asarray(d["max_joint_vel_margin"]).reshape(-1)[0])
        self.omni_walk = bool(int(np.asarray(d["omni_walk"]).reshape(-1)[0]))
        self.stand_pelvis_z = float(np.asarray(d.get("stand_pelvis_z", np.array([0.757]))).reshape(-1)[0])
        self.default_joint_pos = _t("default_joint_pos")

        locked = np.asarray(d.get("locked_joints", np.empty((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
        if locked.size > 0:
            mask = torch.ones(29, dtype=torch.float32, device=self.device)
            mask[locked.tolist()] = 0.0
            self.joint_mask: torch.Tensor | None = mask
        else:
            self.joint_mask = None

        self.dyn_layers = self._load_mlp(d, "dyn")
        self.term_scale = _t("term_scale")
        self.term_layers = self._load_mlp(d, "term")
        self.pol_cmd_scale = _t("pol_cmd_scale")
        self.pol_obs_scale = _t("pol_obs_scale")
        self.pol_adapt_layers = self._load_mlp(d, "pol_adapt")
        self.pol_dec_layers = self._load_mlp(d, "pol_dec")

        self.body_pos = torch.as_tensor(_BODY_POS, dtype=torch.float32, device=self.device)
        self.body_quat = torch.as_tensor(_BODY_QUAT, dtype=torch.float32, device=self.device)
        self.jnt_axis = torch.as_tensor(_JNT_AXIS, dtype=torch.float32, device=self.device)
        self.sole_off = torch.as_tensor(SOLE_CENTER_OFFSET, dtype=torch.float32, device=self.device)

    def _load_mlp(self, d: dict[str, np.ndarray], prefix: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
        layers = []
        i = 0
        while f"{prefix}_w{i}" in d:
            w_t = torch.as_tensor(np.ascontiguousarray(d[f"{prefix}_w{i}"].T), dtype=torch.float32, device=self.device)
            b = torch.as_tensor(d[f"{prefix}_b{i}"], dtype=torch.float32, device=self.device)
            layers.append((w_t, b))
            i += 1
        return layers

    @staticmethod
    def _eval_mlp(x: torch.Tensor, layers: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        h = x
        for i, (w_t, b) in enumerate(layers):
            h = h @ w_t + b
            if i < len(layers) - 1:
                h = F.silu(h)
        return h

    def leg_sole_poses(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = s.shape[0]
        p0 = s[:, 0:3]
        q0 = _quat_norm_t(s[:, 3:7])
        q_legs = s[:, 7:19]
        out_p = []
        out_y = []
        for leg_base_b, j_off in ((1, 0), (7, 6)):
            pp, pq = p0, q0
            for k in range(6):
                bi = leg_base_b + k
                ji = j_off + k
                b_pos = pp + _quat_apply_t(pq, self.body_pos[bi].expand(b, 3))
                b_quat = _quat_mul_t(pq, self.body_quat[bi].expand(b, 4))
                q_loc = _quat_from_axis_angle_t(q_legs[:, ji], self.jnt_axis[bi].expand(b, 3))
                pq = _quat_mul_t(b_quat, q_loc)
                pp = b_pos
            p_sole = pp + _quat_apply_t(pq, self.sole_off.expand(b, 3))
            psi = _heading_yaw_t(pq)
            out_p.append(p_sole)
            out_y.append(psi)
        return out_p[0], out_y[0], out_p[1], out_y[1]

    def policy_batch(self, obs_flat: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        obs_s = obs_flat * self.pol_obs_scale
        cmd_s = goal * self.pol_cmd_scale
        z_adapt = torch.tanh(self._eval_mlp(obs_s, self.pol_adapt_layers))
        return self._eval_mlp(torch.cat([cmd_s, z_adapt, obs_s], dim=-1), self.pol_dec_layers)

    def wm_step(self, s: torch.Tensor, a: torch.Tensor, xi: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        p, q, qj, v, w, qd = s[:, 0:3], _quat_norm_t(s[:, 3:7]), s[:, 7:36], s[:, 36:39], s[:, 39:42], s[:, 42:71]
        hq = _heading_quat_t(q)
        q_loc = _quat_mul_t(_quat_conj_t(hq), q)
        q_loc = torch.where(q_loc[:, :1] < 0.0, -q_loc, q_loc)
        v_h = _quat_apply_inv_t(hq, v)
        feat = torch.cat([p[:, 2:3], _rot6d_from_quat_t(q_loc), v_h, w, qj, qd], dim=-1) / self.in_scale
        am = a if self.joint_mask is None else a * self.joint_mask
        apm = a_prev if self.joint_mask is None else a_prev * self.joint_mask
        xi_n = (xi - self.xi_offset) / self.xi_scale
        inp = torch.cat([feat, am, apm, xi_n], dim=-1) if self.omni_walk else torch.cat([feat, am, xi_n], dim=-1)
        delta = self._eval_mlp(inp, self.dyn_layers) * self.out_scale

        dv_h, dw_b, dqd = delta[:, 0:3], delta[:, 3:6], delta[:, 6:35]
        dp_h, dth_b, dq = delta[:, 35:38], delta[:, 38:41], delta[:, 41:70]
        v_new = v + _quat_apply_t(hq, dv_h)
        w_new = w + dw_b
        qd_new = qd + dqd
        if self.soft_clamp_vel:
            v_new = _soft_clamp_t(v_new, self.max_lin_vel_knee, self.max_lin_vel_margin)
            w_new = _soft_clamp_t(w_new, self.max_ang_vel_knee, self.max_ang_vel_margin)
            qd_new = _soft_clamp_t(qd_new, self.max_joint_vel_knee, self.max_joint_vel_margin)
        dt = self.dt if self.explicit_integration else 0.0
        p_new = p + dt * v_new + _quat_apply_t(hq, dp_h)
        q_new = _quat_norm_t(_quat_mul_t(q, _quat_from_rotvec_t(dt * w_new + dth_b)))
        qj_new = qj + dt * qd_new + dq
        if self.joint_mask is not None:
            qj_new = qj_new * self.joint_mask
            qd_new = qd_new * self.joint_mask
        return torch.cat([p_new, q_new, qj_new, v_new, w_new, qd_new], dim=-1)

    def termination_prob(self, s: torch.Tensor) -> torch.Tensor:
        q_root = _quat_norm_t(s[:, 3:7])
        h_err = self.stand_pelvis_z - s[:, 2]
        g_b = _quat_apply_inv_t(q_root, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(s.shape[0], 3))
        t_err = -1.0 - g_b[:, 2]
        x = torch.stack([h_err, t_err], dim=-1) * self.term_scale
        logits = self._eval_mlp(torch.cat([x, x.abs()], dim=-1), self.term_layers).squeeze(-1)
        return torch.sigmoid(logits)

    def analytic_obs(self, s: torch.Tensor, a: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        q_root = _quat_norm_t(s[:, 3:7])
        g_b = _quat_apply_inv_t(q_root, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(s.shape[0], 3))
        bias = xi[:, 8:37] if xi.shape[-1] == 41 else xi[:, 1:30]
        return torch.cat([s[:, 7:36] + bias - self.default_joint_pos, s[:, 42:71], s[:, 39:42], g_b, a], dim=-1)


def _encode_g_step_batch_t(
    mode: torch.Tensor,
    p_st: torch.Tensor,
    psi_st: torch.Tensor,
    p_u1: torch.Tensor,
    psi_u1: torch.Tensor,
    phi: torch.Tensor,
    t1_dur: torch.Tensor,
    p_u2: torch.Tensor,
    psi_u2: torch.Tensor,
    stop2: torch.Tensor,
) -> torch.Tensor:
    b = mode.shape[0]
    g = torch.zeros((b, 17), dtype=torch.float32, device=mode.device)
    g[torch.arange(b, device=mode.device), mode.clamp(0, 2)] = 1.0

    c_s, s_s = torch.cos(psi_st), torch.sin(psi_st)
    dx1_w = p_u1[:, 0] - p_st[:, 0]
    dy1_w = p_u1[:, 1] - p_st[:, 1]
    g[:, 3] = c_s * dx1_w + s_s * dy1_w
    g[:, 4] = -s_s * dx1_w + c_s * dy1_w
    g[:, 5] = p_u1[:, 2] - p_st[:, 2]
    dpsi1 = torch.atan2(torch.sin(psi_u1 - psi_st), torch.cos(psi_u1 - psi_st))
    g[:, 6] = torch.cos(dpsi1)
    g[:, 7] = torch.sin(dpsi1)

    is_ds = mode == MODE_DS_STOP
    phi_eff = torch.where(is_ds, torch.ones_like(phi), phi.clamp(0.0, 1.0))
    t_rem = torch.where(is_ds, torch.zeros_like(t1_dur), (1.0 - phi_eff) * t1_dur)
    g[:, 8] = torch.sin(math.pi * phi_eff)
    g[:, 9] = torch.cos(math.pi * phi_eff)
    g[:, 10] = t_rem

    c1, s1 = torch.cos(psi_u1), torch.sin(psi_u1)
    dx2_w = p_u2[:, 0] - p_u1[:, 0]
    dy2_w = p_u2[:, 1] - p_u1[:, 1]
    dx2_l = torch.where(is_ds, torch.zeros_like(dx2_w), c1 * dx2_w + s1 * dy2_w)
    dy2_l = torch.where(is_ds, torch.full_like(dy2_w, -G1_NOMINAL_STANCE_WIDTH), -s1 * dx2_w + c1 * dy2_w)
    dz2_l = torch.where(is_ds, torch.zeros_like(dx2_w), p_u2[:, 2] - p_u1[:, 2])
    dpsi2 = torch.where(is_ds, torch.zeros_like(dx2_w), torch.atan2(torch.sin(psi_u2 - psi_u1), torch.cos(psi_u2 - psi_u1)))
    g[:, 11] = dx2_l
    g[:, 12] = dy2_l
    g[:, 13] = dz2_l
    g[:, 14] = torch.cos(dpsi2)
    g[:, 15] = torch.sin(dpsi2)
    g[:, 16] = torch.where(is_ds, torch.ones_like(stop2), stop2)
    return g


def _flatten_hist_term_major_t(hist: torch.Tensor) -> torch.Tensor:
    b, h, _ = hist.shape
    chunks = []
    off = 0
    for dim in (29, 29, 3, 3, 29):
        chunks.append(hist[:, :, off : off + dim].reshape(b, h * dim))
        off += dim
    return torch.cat(chunks, dim=-1)


@torch.no_grad()
def compute_wm_horizon_batched(
    wm_t: TorchGpuWorldModel,
    vis_data: dict[str, np.ndarray],
    xi_41: np.ndarray,
    frame_indices: Sequence[int],
    sample_steps: tuple[int, int],
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched GPU World Model rollout for all requested frames.

    Returns ``(q1_36 (N,36), q2_36 (N,36), d1 (N,), d2 (N,))``.
    """
    dev = wm_t.device
    n_tot = len(frame_indices)
    k1, k2 = int(sample_steps[0]), int(sample_steps[1])
    h_max = max(k1, k2)
    q1_out = np.empty((n_tot, 36), dtype=np.float64)
    q2_out = np.empty((n_tot, 36), dtype=np.float64)
    d1_out = np.empty((n_tot,), dtype=np.float64)
    d2_out = np.empty((n_tot,), dtype=np.float64)

    idx_arr = np.asarray(frame_indices, dtype=np.int64)
    xi_base = torch.as_tensor(xi_41, dtype=torch.float32, device=dev)

    up_arr_all = vis_data["upcoming_arr"]
    up_dur_all = vis_data["upcoming_dur"]
    up_len_all = vis_data["upcoming_len"]

    for start in range(0, n_tot, batch_size):
        sl = idx_arr[start : start + batch_size]
        b = len(sl)
        s = torch.as_tensor(vis_data["s71"][sl], dtype=torch.float32, device=dev)
        hist = torch.as_tensor(vis_data["hist15x93"][sl], dtype=torch.float32, device=dev)
        a_prev = torch.as_tensor(vis_data["a_prev29"][sl], dtype=torch.float32, device=dev)
        xi = xi_base.unsqueeze(0).expand(b, 41)

        mode = torch.as_tensor(vis_data["exec_mode"][sl], dtype=torch.long, device=dev)
        phi = torch.as_tensor(vis_data["phi"][sl], dtype=torch.float32, device=dev)
        t1 = torch.as_tensor(vis_data["t1_dur"][sl], dtype=torch.float32, device=dev).clamp(G1_STEP_T_MIN, G1_STEP_T_MAX)
        u1_p = torch.as_tensor(vis_data["vis_u1_p"][sl], dtype=torch.float32, device=dev)
        u1_y = torch.as_tensor(vis_data["vis_u1_yaw"][sl], dtype=torch.float32, device=dev)
        stop1 = torch.zeros((b,), dtype=torch.bool, device=dev)

        # Build dense queue (b, Q_max, 5) = [x, y, z, yaw, is_stop] & dur (b, Q_max)
        q_max = max(1, int(up_arr_all.shape[1]) + 1)
        q_pose = torch.zeros((b, q_max, 5), dtype=torch.float32, device=dev)
        q_dur = torch.full((b, q_max), 0.42, dtype=torch.float32, device=dev)
        q_len = torch.zeros((b,), dtype=torch.long, device=dev)
        for bi, fi in enumerate(sl):
            off = 0
            if bool(vis_data["has_u2"][fi]):
                q_pose[bi, 0, :3] = torch.as_tensor(vis_data["u2_p"][fi], dtype=torch.float32, device=dev)
                q_pose[bi, 0, 3] = float(vis_data["u2_yaw"][fi])
                q_pose[bi, 0, 4] = float(vis_data["stop2"][fi] > 0.5)
                q_dur[bi, 0] = float(np.clip(vis_data["t2_dur"][fi], G1_STEP_T_MIN, G1_STEP_T_MAX))
                off = 1
            ul = int(up_len_all[fi])
            for j in range(ul):
                if off + j >= q_max:
                    break
                q_pose[bi, off + j, :3] = torch.as_tensor(up_arr_all[fi, j, 1:4], dtype=torch.float32, device=dev)
                q_pose[bi, off + j, 3] = float(up_arr_all[fi, j, 4])
                q_pose[bi, off + j, 4] = float(up_arr_all[fi, j, 5])
                q_dur[bi, off + j] = float(np.clip(up_dur_all[fi, j], G1_STEP_T_MIN, G1_STEP_T_MAX))
            q_len[bi] = min(q_max, off + ul)

        for step_i in range(h_max):
            p_l, y_l, p_r, y_r = wm_t.leg_sole_poses(s)
            is_l = mode == MODE_L_SWING
            p_st = torch.where(is_l.unsqueeze(-1), p_r, p_l)
            y_st = torch.where(is_l, y_r, y_l)

            has_nxt = q_len > 0
            nxt_p = q_pose[:, 0, :3]
            nxt_y = q_pose[:, 0, 3]
            nxt_stp = q_pose[:, 0, 4]

            # Fallback closing step if queue empty
            sign2 = torch.where(is_l, -torch.ones_like(y_l), torch.ones_like(y_l))
            fb_dx = -torch.sin(u1_y) * (sign2 * G1_NOMINAL_STANCE_WIDTH)
            fb_dy = torch.cos(u1_y) * (sign2 * G1_NOMINAL_STANCE_WIDTH)
            fb_p = torch.stack([u1_p[:, 0] + fb_dx, u1_p[:, 1] + fb_dy, u1_p[:, 2]], dim=-1)

            pu2 = torch.where(has_nxt.unsqueeze(-1), nxt_p, fb_p)
            yu2 = torch.where(has_nxt, nxt_y, u1_y)
            sf2 = torch.where(stop1 | (~has_nxt), torch.ones_like(nxt_stp), nxt_stp)

            # In DS_STOP, p_st is Left, p_u1 is Right
            p_st_e = torch.where((mode == MODE_DS_STOP).unsqueeze(-1), p_l, p_st)
            y_st_e = torch.where(mode == MODE_DS_STOP, y_l, y_st)
            u1_p_e = torch.where((mode == MODE_DS_STOP).unsqueeze(-1), p_r, u1_p)
            u1_y_e = torch.where(mode == MODE_DS_STOP, y_r, u1_y)

            g_t = _encode_g_step_batch_t(mode, p_st_e, y_st_e, u1_p_e, u1_y_e, phi.clamp(max=0.99), t1, pu2, yu2, sf2)
            obs_flat = _flatten_hist_term_major_t(hist)
            act = wm_t.policy_batch(obs_flat, g_t)
            s = wm_t.wm_step(s, act, xi, a_prev)
            obs_c = wm_t.analytic_obs(s, act, xi)
            hist = torch.cat([hist[:, 1:], obs_c.unsqueeze(1)], dim=1)
            a_prev = act

            if step_i + 1 == k1:
                q1_out[start : start + b] = s[:, :36].cpu().numpy().astype(np.float64)
                d1_out[start : start + b] = wm_t.termination_prob(s).cpu().numpy().astype(np.float64)
            if step_i + 1 == k2:
                q2_out[start : start + b] = s[:, :36].cpu().numpy().astype(np.float64)
                d2_out[start : start + b] = wm_t.termination_prob(s).cpu().numpy().astype(np.float64)

            # Advance gait phase & pop queue on touchdown
            is_sw = mode != MODE_DS_STOP
            phi_n = phi + wm_t.dt / t1
            landed = is_sw & (phi_n >= 1.0 - 1e-6)
            if bool(torch.any(landed)):
                enter_ds = landed & (stop1 | (q_len <= 0))
                cont = landed & (~enter_ds)
                if bool(torch.any(enter_ds)):
                    mode = torch.where(enter_ds, torch.full_like(mode, MODE_DS_STOP), mode)
                    phi = torch.where(enter_ds, torch.ones_like(phi), phi)
                if bool(torch.any(cont)):
                    new_mode = torch.where(mode == MODE_L_SWING, torch.full_like(mode, MODE_R_SWING), torch.full_like(mode, MODE_L_SWING))
                    mode = torch.where(cont, new_mode, mode)
                    u1_p = torch.where(cont.unsqueeze(-1), q_pose[:, 0, :3], u1_p)
                    u1_y = torch.where(cont, q_pose[:, 0, 3], u1_y)
                    t1 = torch.where(cont, q_dur[:, 0], t1)
                    stop1 = torch.where(cont, q_pose[:, 0, 4] > 0.5, stop1)
                    phi = torch.where(cont, (phi_n - 1.0).clamp(0.0, 0.25), phi)
                    if q_max > 1:
                        shifted_p = torch.cat([q_pose[:, 1:, :], torch.zeros_like(q_pose[:, :1, :])], dim=1)
                        shifted_d = torch.cat([q_dur[:, 1:], torch.full_like(q_dur[:, :1], 0.42)], dim=1)
                        q_pose = torch.where(cont[:, None, None], shifted_p, q_pose)
                        q_dur = torch.where(cont[:, None], shifted_d, q_dur)
                    q_len = torch.where(cont, (q_len - 1).clamp(min=0), q_len)
            phi = torch.where(is_sw & (~landed), phi_n, phi)

    return q1_out, q2_out, d1_out, d2_out


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-accelerated Studio rerenderer & still exporter for .vis.npz")
    ap.add_argument("vis_npz", type=Path, help="Input *.vis.npz trajectory captured by sim2sim.py")
    ap.add_argument("--out", type=Path, default=None, help="Output MP4 path (default: <vis_npz_stem>_studio.mp4)")
    ap.add_argument("--wm-npz", type=Path, default=DEFAULT_WM_NPZ, help="Exported world_model.npz path")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--ghosts", choices=("wm_horizon", "future", "plan_ik", "off"), default="wm_horizon")
    ap.add_argument("--hud", choices=("full", "minimal", "none"), default="full")
    ap.add_argument("--camera", choices=("follow_3q", "fixed"), default="follow_3q")
    ap.add_argument("--wm-steps", type=int, nargs=2, default=[18, 36], help="Two imagination step offsets @ 50 Hz")
    ap.add_argument("--device", type=str, default=("cuda:0" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--end-s", type=float, default=None)
    ap.add_argument("--stills-at", type=float, nargs="*", default=None, help="Export high-res PNG stills at sim timestamps [s]")
    ap.add_argument("--no-video", action="store_true", help="Skip MP4 export (useful with --stills-at)")
    ap.add_argument("--title", type=str, default=None)
    ap.add_argument("--vis-raycast", action=argparse.BooleanOptionalAction, default=True, help="Overlay saved perception visualization")
    ap.add_argument(
        "--vis-raycast-style",
        choices=("contours", "rays", "fov", "dots"),
        default="contours",
        help="3D perception style ('contours'=obstacle surface micro-points+BEV window, 'rays'=head laser rays+BEV window, 'fov'=BEV window+rings, 'dots'=raw point cloud)",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    with np.load(args.vis_npz, allow_pickle=False) as z:
        vis = {k: z[k] for k in z.files}
    meta = json.loads(str(vis["meta_json"][0]))

    sim_t = vis["sim_time"].astype(np.float64)
    mask_t = sim_t >= float(args.start_s)
    if args.end_s is not None:
        mask_t &= sim_t <= float(args.end_s)
    frame_indices = np.nonzero(mask_t)[0].tolist()
    if not frame_indices:
        raise SystemExit(f"No frames matched [{args.start_s}, {args.end_s}]")

    ego_obs = [
        ss.EgoSceneObstacle(
            name=ob["name"],
            shape=ob["shape"],
            pos_xy=tuple(ob["pos_xy"]),
            height=float(ob["height"]),
            radius=float(ob["radius"]),
            half_extents_xy=tuple(ob["half_extents_xy"]),
            yaw=float(ob["yaw"]),
            is_dynamic=bool(ob["is_dynamic"]),
            motion_kind=str(ob["motion_kind"]),
            vel_xy=tuple(ob["vel_xy"]),
            patrol_period_s=float(ob["patrol_period_s"]),
            stop_window_s=tuple(ob["stop_window_s"]),
        )
        for ob in meta.get("ego_obstacles", [])
    ]

    lock = bool(meta.get("lock", False))
    m_vis, m_ghost, key_lid = build_studio_models(
        DEFAULT_UNITREE_XML,
        width=args.width,
        height=args.height,
        lock=lock,
        ego_obstacles=ego_obs if ego_obs else None,
    )
    spot_lid = int(mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_LIGHT, "studio_overhead_spot"))
    d_vis = mujoco.MjData(m_vis)
    cam_ctl = SmartFollowCamera(m_vis, mode=args.camera)
    occ_fader = ObstacleOcclusionFader(m_vis)
    bev_pad = BevGroundPadController(m_vis)
    comp = HolographicGhostCompositor(m_vis, m_ghost, width=args.width, height=args.height)
    title_str = args.title or meta.get("title") or format_profile_title(meta.get("profile_name", "Footstep"))
    hud = StudioHudRenderer(hud_mode=args.hud, title=title_str)

    joint_names = [str(x) for x in vis["joint_names"]]
    qadr = vis["qadr"].astype(np.intp)
    live_mask = vis["live_mask"].astype(bool)
    fq = int(vis["fq"][0])

    # Precompute World Model ghosts in fast GPU batch if wm_horizon
    q1_wm = q2_wm = d1_wm = d2_wm = None
    if args.ghosts == "wm_horizon":
        if not args.wm_npz.exists():
            raise FileNotFoundError(f"Missing world_model.npz: {args.wm_npz}")
        dr = meta.get("dr", {})
        xi_41 = build_wm_xi_vector(
            friction=float(dr.get("model_friction", 0.8)),
            roughness=str(meta.get("roughness", "flat")),
            kp_scale=float(dr.get("kp_scale", 1.0)),
            latency_ms=float(dr.get("latency_ms", 5.0)),
            extra_mass=float(dr.get("extra_mass", 0.0)),
        )
        wm_gpu = TorchGpuWorldModel(args.wm_npz, args.device)
        t_wm0 = time.perf_counter()
        q1_wm, q2_wm, d1_wm, d2_wm = compute_wm_horizon_batched(
            wm_gpu, vis, xi_41, frame_indices, (args.wm_steps[0], args.wm_steps[1])
        )
        print(f"[render_footstep_studio] batched WM rollout ({len(frame_indices)} frames on {args.device}): {(time.perf_counter()-t_wm0)*1e3:.1f} ms")

    fps = int(meta.get("fps", 25))
    out_mp4 = args.out or args.vis_npz.with_name(f"{args.vis_npz.stem.replace('.vis', '')}_studio_{args.width}p.mp4")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    still_targets = sorted({float(x) for x in (args.stills_at or ())})
    still_saved: set[float] = set()

    se2_xy = vis.get("se2_path_xy", None)
    corr_xy = vis.get("ego_corridor_xy", None)
    term_ref = None
    if meta.get("terminal_ref") is not None:
        tr = meta["terminal_ref"]
        term_ref = (np.array(tr[0]), float(tr[1]), np.array(tr[2]), float(tr[3]))
    rf_goal_xy = None if meta.get("rf_goal_xy") is None else np.array(meta["rf_goal_xy"], dtype=np.float64)
    obj_m = None if meta.get("obj_marker") is None else (np.array(meta["obj_marker"][:2]), float(meta["obj_marker"][2]))
    dyn_obs = [ob for ob in ego_obs if ob.is_dynamic]
    has_grid = "grid" in vis
    has_bev_frame = "bev_frame_xy_yaw" in vis
    has_mocap = "mocap_pos" in vis and m_vis.nmocap > 0
    has_m360 = bool(args.vis_raycast) and ("mid360_hits" in vis and "mid360_hits_len" in vis)
    has_d435 = bool(args.vis_raycast) and ("d435_hits" in vis and "d435_hits_len" in vis)
    has_raycast = has_m360 or has_d435

    def _to_ghost_q(q36: np.ndarray) -> np.ndarray:
        if m_ghost.nq == 36:
            return q36
        out = np.zeros(m_ghost.nq, dtype=np.float64)
        out[:7] = q36[:7]
        out[7:] = q36[7:36][live_mask]
        return out

    writer = None if args.no_video else imageio.get_writer(
        out_mp4, fps=fps, codec="libx264", quality=8, macro_block_size=8, pixelformat="yuv420p", ffmpeg_params=["-movflags", "+faststart"]
    )
    try:
        for local_i, fi in enumerate(frame_indices):
            q36 = vis["s71"][fi, :36].astype(np.float64)
            d_vis.qpos[:] = qpos36_to_model_qpos(q36, m_vis, joint_names, qadr, live_mask, fq)
            if has_mocap:
                bev_pad.set_obstacle_mocap(d_vis, vis["mocap_pos"][fi], vis["mocap_quat"][fi])
            d_vis.time = float(vis["sim_time"][fi])
            bev_anchor_fi = (
                (
                    float(vis["bev_frame_xy_yaw"][fi, 0]),
                    float(vis["bev_frame_xy_yaw"][fi, 1]),
                    float(vis["bev_frame_xy_yaw"][fi, 2]),
                )
                if has_bev_frame
                else (float(vis["p_st_now"][fi, 0]), float(vis["p_st_now"][fi, 1]), float(vis["psi_st_now"][fi]))
            )
            show_bev_fi = bool(args.vis_raycast) and str(args.vis_raycast_style).strip().lower() in ("contours", "rays", "fov")
            bev_pad.update(
                d_vis,
                comp.r_base,
                visible=show_bev_fi,
                frame_xy_yaw=bev_anchor_fi,
                grid_64x64=vis["grid"][fi].astype(np.float32) if has_grid else None,
            )
            mujoco.mj_kinematics(m_vis, d_vis)
            mujoco.mj_camlight(m_vis, d_vis)

            pq = q36[3:7]
            pyaw = math.atan2(2.0 * (pq[0] * pq[3] + pq[1] * pq[2]), 1.0 - 2.0 * (pq[2] * pq[2] + pq[3] * pq[3]))
            cam = cam_ctl.update(d_vis, q36[:3], pyaw)
            occ_fader.update(d_vis, cam, sim_time=float(vis["sim_time"][fi]))
            update_studio_lights(m_vis, cam_ctl.cam.lookat, key_light_id=key_lid, spot_light_id=spot_lid)

            ghosts: list[GhostPoseSpec] = []
            wm_dhat = 0.0
            g_lbl = ""
            if args.ghosts == "wm_horizon" and q1_wm is not None:
                assert q2_wm is not None and d1_wm is not None and d2_wm is not None
                disp1 = float(np.linalg.norm(q1_wm[local_i, :2] - q36[:2]))
                disp2 = float(np.linalg.norm(q2_wm[local_i, :2] - q36[:2]))
                f1 = float(np.clip((disp1 - 0.04) / 0.08, 0.0, 1.0))
                f2 = float(np.clip((disp2 - 0.06) / 0.10, 0.0, 1.0))
                if f1 > 0.05:
                    ghosts.append(GhostPoseSpec(_to_ghost_q(q1_wm[local_i]), alpha=0.52 * f1, risk=float(d1_wm[local_i])))
                if f2 > 0.05:
                    ghosts.append(GhostPoseSpec(_to_ghost_q(q2_wm[local_i]), alpha=0.30 * f2, risk=float(d2_wm[local_i])))
                wm_dhat = max(float(d1_wm[local_i]), float(d2_wm[local_i]))
                g_lbl = f"WM +{args.wm_steps[0]*0.02:.2f}s / +{args.wm_steps[1]*0.02:.2f}s"
            elif args.ghosts == "future":
                f1_idx = min(fi + round(args.wm_steps[0] * 0.02 * fps), len(vis["s71"]) - 1)
                f2_idx = min(fi + round(args.wm_steps[1] * 0.02 * fps), len(vis["s71"]) - 1)
                qf1 = vis["s71"][f1_idx, :36].astype(np.float64)
                qf2 = vis["s71"][f2_idx, :36].astype(np.float64)
                if float(np.linalg.norm(qf1[:2] - q36[:2])) > 0.05:
                    ghosts.append(GhostPoseSpec(_to_ghost_q(qf1), alpha=0.46))
                if float(np.linalg.norm(qf2[:2] - q36[:2])) > 0.07:
                    ghosts.append(GhostPoseSpec(_to_ghost_q(qf2), alpha=0.26))
                g_lbl = "Future +0.36s / +0.72s"
            elif args.ghosts == "plan_ik":
                em = int(vis["exec_mode"][fi])
                if em in (MODE_L_SWING, MODE_R_SWING):
                    pst = vis["p_st_now"][fi].astype(np.float64)
                    yst = float(vis["psi_st_now"][fi])
                    u1p = vis["vis_u1_p"][fi].astype(np.float64)
                    u1y = float(vis["vis_u1_yaw"][fi])
                    u2p_ik = vis["u2_p"][fi].astype(np.float64) if bool(vis["has_u2"][fi]) else None
                    u2y_ik = float(vis["u2_yaw"][fi]) if bool(vis["has_u2"][fi]) else None
                    if em == MODE_L_SWING:
                        q_ik1 = solve_dual_leg_ik_np(q36, u1p, u1y, pst, yst, swing_foot=FOOT_RIGHT, swing_lift_m=0.05)
                        ghosts.append(GhostPoseSpec(_to_ghost_q(q_ik1), alpha=0.46))
                        if u2p_ik is not None and u2y_ik is not None:
                            q_ik2 = solve_dual_leg_ik_np(q36, u1p, u1y, u2p_ik, u2y_ik, swing_foot=FOOT_LEFT, swing_lift_m=0.04)
                            ghosts.append(GhostPoseSpec(_to_ghost_q(q_ik2), alpha=0.26))
                    else:
                        q_ik1 = solve_dual_leg_ik_np(q36, pst, yst, u1p, u1y, swing_foot=FOOT_LEFT, swing_lift_m=0.05)
                        ghosts.append(GhostPoseSpec(_to_ghost_q(q_ik1), alpha=0.46))
                        if u2p_ik is not None and u2y_ik is not None:
                            q_ik2 = solve_dual_leg_ik_np(q36, u2p_ik, u2y_ik, u1p, u1y, swing_foot=FOOT_RIGHT, swing_lift_m=0.04)
                            ghosts.append(GhostPoseSpec(_to_ghost_q(q_ik2), alpha=0.26))
                g_lbl = "Plan IK"

            ul = int(vis["upcoming_len"][fi])
            up_world = [(int(vis["upcoming_arr"][fi, j, 0]), vis["upcoming_arr"][fi, j, 1:4], float(vis["upcoming_arr"][fi, j, 4])) for j in range(ul)]
            u2_p_i = vis["u2_p"][fi] if bool(vis["has_u2"][fi]) else None
            u2_y_i = float(vis["u2_yaw"][fi]) if bool(vis["has_u2"][fi]) else None

            ps_l = [FootstepTarget(int(vis["ps_arr"][fi, j, 0]), vis["ps_arr"][fi, j, 1:4], float(vis["ps_arr"][fi, j, 4])) for j in range(int(vis["ps_len"][fi]))]
            tb_l = [DynamicObstacleTube(pos_xy=vis["tb_arr"][fi, j, :2], vel_xy=vis["tb_arr"][fi, j, 2:4], radius=float(vis["tb_arr"][fi, j, 4])) for j in range(int(vis["tb_len"][fi]))]

            dec_fn = partial(
                decorate_studio_scene,
                se2_path_xy=se2_xy,
                ego_corridor_xy=corr_xy,
                exec_mode=int(vis["exec_mode"][fi]),
                p_st_now=vis["p_st_now"][fi],
                psi_st_now=float(vis["psi_st_now"][fi]),
                cur_tier=str(vis["cur_tier"][fi]),
                vis_u1_p=vis["vis_u1_p"][fi],
                vis_u1_yaw=float(vis["vis_u1_yaw"][fi]),
                u2_p=u2_p_i,
                u2_yaw=u2_y_i,
                upcoming_world=up_world,
                terminal_ref=term_ref,
                is_random_forest=bool(meta.get("is_random_forest", False)),
                rf_goal_xy=rf_goal_xy,
                rf_goal_yaw=float(meta.get("rf_goal_yaw", 0.0)),
                obj_marker=obj_m,
                legacy_obstacles=(),
                obs_eval_t=float(vis["obs_eval_t"][fi]),
                dynamic_scene_obs=dyn_obs,
                vis_raycast=has_raycast,
                mid360_hits_w=vis["mid360_hits"][fi, : int(vis["mid360_hits_len"][fi])].astype(np.float64) if has_m360 else None,
                d435_hits_w=vis["d435_hits"][fi, : int(vis["d435_hits_len"][fi])].astype(np.float64) if has_d435 else None,
                raycast_style=str(args.vis_raycast_style),
                sensor_origin_w=np.array(
                    [float(q36[0]) + 0.06 * math.cos(pyaw), float(q36[1]) + 0.06 * math.sin(pyaw), float(q36[2]) + 0.44],
                    dtype=np.float64,
                ),
                pelvis_xy_yaw=(float(q36[0]), float(q36[1]), float(pyaw)),
                bev_frame_xy_yaw=bev_anchor_fi,
                local_tubes=tb_l,
            )

            rgb = comp.render_frame(d_vis, cam, ghosts, decorate_scene_fn=dec_fn)
            rgb = hud.composite(
                rgb,
                time_s=float(vis["sim_time"][fi]),
                dist_m=float(vis["dist_m"][fi]),
                step_id=int(vis["step_id"][fi]),
                tier_name=str(vis["cur_tier"][fi]),
                wm_dhat=wm_dhat,
                ghost_label=g_lbl,
                grid_4x64x64=vis["grid"][fi].astype(np.float32) if has_grid else None,
                local_tubes=tb_l,
                p_td_odom=vis["p_td_odom"][fi] if has_grid else None,
                psi_td_odom=float(vis["psi_td_odom"][fi]) if has_grid else 0.0,
                p_left_odom=vis["p_left_odom"][fi] if has_grid else None,
                p_right_odom=vis["p_right_odom"][fi] if has_grid else None,
                planned_steps_odom=ps_l,
            )

            if writer is not None:
                writer.append_data(rgb)

            t_cur = float(vis["sim_time"][fi])
            for st_t in still_targets:
                if st_t not in still_saved and t_cur >= st_t - 0.5 / fps:
                    still_saved.add(st_t)
                    still_p = out_mp4.with_name(f"{out_mp4.stem}_t{st_t:.2f}s.png")
                    Image.fromarray(rgb).save(still_p)
                    print(f"[render_footstep_studio] saved still -> {still_p}")
    finally:
        if writer is not None:
            writer.close()
        comp.close()

    if not args.no_video:
        print(f"[render_footstep_studio] rendered {len(frame_indices)} frames -> {out_mp4} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
