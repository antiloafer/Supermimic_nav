"""Pure-NumPy 170-D World Model & closed-loop footstep imagination rollout.

Strictly zero ``torch``, ``mjlab``, or ``mujoco`` imports so ``sim2sim.py`` stays
100% isolated under ``test_sim2sim_zero_torch_import_isolation``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from supermimic.deploy.stance_estimator import (
    FOOT_LEFT,
    FOOT_RIGHT,
    MODE_DS_STOP,
    MODE_L_SWING,
    MODE_R_SWING,
    g1_leg_fk_np,
    quat_apply_inverse_np,
    quat_apply_np,
    quat_mul_np,
    quat_normalize_np,
)
from supermimic.planner.types import (
    G1_NOMINAL_STANCE_WIDTH,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    clamp_u1_local_np,
    encode_g_step_np,
    local_to_world_pose_np,
    wrap_to_pi_np,
)

OBS_TERMS_LAYOUT: tuple[tuple[str, int], ...] = (
    ("joint_pos", 29),
    ("joint_vel", 29),
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("actions", 29),
)
OBS_HISTORY_LEN: int = 15
OBS_FRAME_DIM: int = 93
STATE_DIM: int = 71
OMNI_XI_DIM: int = 41


def _silu_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -60.0, 60.0)
    return xc / (1.0 + np.exp(-xc))


def _sigmoid(x: float) -> float:
    xc = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-xc))


def _soft_clamp_np(x: np.ndarray, knee: float, margin: float) -> np.ndarray:
    abs_x = np.abs(x)
    over = abs_x - knee
    excess = np.maximum(over, 0.0)
    clamped = np.sign(x) * (knee + margin * np.tanh(excess / max(margin, 1e-8)))
    return np.where(abs_x <= knee, x, clamped)


def _quat_canonical_np(q: np.ndarray) -> np.ndarray:
    return np.where(q[..., :1] < 0.0, -q, q)


def _heading_yaw_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    r_sq = cosy_cosp * cosy_cosp + siny_cosp * siny_cosp
    x_safe = np.where(r_sq < 1e-6, cosy_cosp + np.where(cosy_cosp >= 0.0, 1e-3, -1e-3), cosy_cosp)
    return np.arctan2(siny_cosp, x_safe)


def _heading_quat_np(q: np.ndarray) -> np.ndarray:
    half = 0.5 * _heading_yaw_np(q)
    out = np.zeros(q.shape, dtype=q.dtype)
    out[..., 0] = np.cos(half)
    out[..., 3] = np.sin(half)
    return out


def _rot6d_from_quat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    # Matches rotations.matrix_from_quat(q)[..., :, :2].reshape(..., 6)
    m00 = 1.0 - 2.0 * (yy + zz)
    m01 = 2.0 * (xy - wz)
    m10 = 2.0 * (xy + wz)
    m11 = 1.0 - 2.0 * (xx + zz)
    m20 = 2.0 * (xz - wy)
    m21 = 2.0 * (yz + wx)
    return np.stack([m00, m01, m10, m11, m20, m21], axis=-1)


def _quat_from_rotvec_np(v: np.ndarray) -> np.ndarray:
    angle_sq = np.sum(v * v, axis=-1, keepdims=True)
    angle = np.sqrt(np.maximum(angle_sq, 1e-30))
    half = 0.5 * angle
    small = angle < 1e-4
    k = np.where(small, 0.5 - angle_sq / 48.0, np.sin(half) / angle)
    w = np.where(small, 1.0 - angle_sq / 8.0, np.cos(half))
    return np.concatenate([w, v * k], axis=-1)


def _projected_gravity_np(q: np.ndarray) -> np.ndarray:
    g = np.zeros(q.shape[:-1] + (3,), dtype=q.dtype)
    g[..., 2] = -1.0
    return quat_apply_inverse_np(q, g)


def _quat_conj_np(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def build_wm_xi_vector(
    *,
    friction: float = 0.8,
    roughness: str = "flat",
    kp_scale: float = 1.0,
    latency_ms: float = 5.0,
    extra_mass: float = 0.0,
) -> np.ndarray:
    """Build 41-D ``xi`` context vector matching ``SimContext(omni_walk=True)``."""
    mu = float(friction)
    mu_t = 0.025 * mu
    r_map = {
        "flat": 0.0,
        "uniform_4mm": 0.004,
        "seams_6mm": 0.006,
        "uniform_8mm": 0.008,
    }
    rough_amp = float(r_map.get(str(roughness or "flat").strip().lower(), 0.0))
    delay_norm = float(np.clip(float(latency_ms) / 20.0, 0.0, 1.0))
    xi = np.zeros(OMNI_XI_DIM, dtype=np.float32)
    xi[0] = mu
    xi[1] = mu
    xi[2] = mu_t
    xi[3] = mu_t
    xi[4] = 0.020
    xi[5] = rough_amp
    xi[6] = float(kp_scale)
    xi[7] = delay_norm
    xi[40] = float(extra_mass)
    return xi


def state_from_mj_arrays(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    q_motor: np.ndarray,
    root_lin_w: np.ndarray,
    root_ang_b: np.ndarray,
    dq_motor: np.ndarray,
) -> np.ndarray:
    """Pack MuJoCo robot state into the 71-D WorldModel state layout."""
    s = np.empty(STATE_DIM, dtype=np.float64)
    s[0:3] = root_pos
    s[3:7] = root_quat_wxyz
    s[7:36] = q_motor
    s[36:39] = root_lin_w
    s[39:42] = root_ang_b
    s[42:71] = dq_motor
    return s


def analytic_observation_np(
    s: np.ndarray,
    prev_action: np.ndarray,
    xi: np.ndarray,
    default_joint_pos: np.ndarray,
) -> np.ndarray:
    """Noise-free 93-D proprioceptive observation matching ``heads.analytic_observation``."""
    q_root = quat_normalize_np(s[..., 3:7])
    q_j = s[..., 7:36]
    ang_b = s[..., 39:42]
    dq_j = s[..., 42:71]
    bias = xi[..., 8:37] if xi.shape[-1] == OMNI_XI_DIM else xi[..., 1:30]
    pg = _projected_gravity_np(q_root)
    return np.concatenate([q_j + bias - default_joint_pos, dq_j, ang_b, pg, prev_action], axis=-1)


def flatten_history_term_major_np(hist: np.ndarray) -> np.ndarray:
    """Flatten ``(H, 93)`` oldest->newest observation history into ``(H*93,)`` term-major layout."""
    parts = []
    off = 0
    for _, dim in OBS_TERMS_LAYOUT:
        parts.append(hist[:, off : off + dim].reshape(-1))
        off += dim
    return np.concatenate(parts, axis=0)


class NumpyFootstepPolicy:
    """Pure-NumPy ``FootstepWalkPolicy`` (history adapter + decoder) bundled with ``world_model.npz``."""

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        self.cmd_scale = np.ascontiguousarray(weights["pol_cmd_scale"], dtype=np.float32)
        self.obs_scale = np.ascontiguousarray(weights["pol_obs_scale"], dtype=np.float32)
        self.adapt_layers = self._extract_mlp(weights, "pol_adapt")
        self.dec_layers = self._extract_mlp(weights, "pol_dec")

    @staticmethod
    def _extract_mlp(weights: dict[str, np.ndarray], prefix: str) -> list[tuple[np.ndarray, np.ndarray]]:
        layers: list[tuple[np.ndarray, np.ndarray]] = []
        idx = 0
        while f"{prefix}_w{idx}" in weights:
            w_t = np.ascontiguousarray(weights[f"{prefix}_w{idx}"].T, dtype=np.float32)
            b = np.ascontiguousarray(weights[f"{prefix}_b{idx}"], dtype=np.float32)
            layers.append((w_t, b))
            idx += 1
        return layers

    @staticmethod
    def _eval_mlp(x: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        h = x
        for i, (w_t, b) in enumerate(layers):
            h = h @ w_t + b
            if i < len(layers) - 1:
                h = _silu_np(h)
        return h

    def __call__(self, obs_flat: np.ndarray, goal: np.ndarray) -> np.ndarray:
        obs_s = np.asarray(obs_flat, dtype=np.float32) * self.obs_scale
        cmd_s = np.asarray(goal, dtype=np.float32) * self.cmd_scale
        z_adapt = np.tanh(self._eval_mlp(obs_s, self.adapt_layers))
        dec_in = np.concatenate([cmd_s, z_adapt, obs_s], axis=-1)
        return self._eval_mlp(dec_in, self.dec_layers).astype(np.float64)


class NumpyWorldModel:
    """Pure-NumPy 170-D World Model (``DynamicsMLP`` + ``StateSpec`` + ``TerminationHead``)."""

    def __init__(self, data: dict[str, np.ndarray]) -> None:
        self.dt = float(np.asarray(data["dt"]).reshape(-1)[0])
        self.in_scale = np.ascontiguousarray(data["in_scale"], dtype=np.float64)
        self.out_scale = np.ascontiguousarray(data["out_scale"], dtype=np.float64)
        self.xi_offset = np.ascontiguousarray(data["xi_offset"], dtype=np.float64)
        self.xi_scale = np.ascontiguousarray(data["xi_scale"], dtype=np.float64)
        self.explicit_integration = bool(int(np.asarray(data["explicit_integration"]).reshape(-1)[0]))
        self.soft_clamp_vel = bool(int(np.asarray(data["soft_clamp_vel"]).reshape(-1)[0]))
        self.max_lin_vel_knee = float(np.asarray(data["max_lin_vel_knee"]).reshape(-1)[0])
        self.max_lin_vel_margin = float(np.asarray(data["max_lin_vel_margin"]).reshape(-1)[0])
        self.max_ang_vel_knee = float(np.asarray(data["max_ang_vel_knee"]).reshape(-1)[0])
        self.max_ang_vel_margin = float(np.asarray(data["max_ang_vel_margin"]).reshape(-1)[0])
        self.max_joint_vel_knee = float(np.asarray(data["max_joint_vel_knee"]).reshape(-1)[0])
        self.max_joint_vel_margin = float(np.asarray(data["max_joint_vel_margin"]).reshape(-1)[0])
        self.omni_walk = bool(int(np.asarray(data["omni_walk"]).reshape(-1)[0]))
        self.stand_pelvis_z = float(np.asarray(data.get("stand_pelvis_z", np.array([0.757]))).reshape(-1)[0])
        self.default_joint_pos = np.ascontiguousarray(data["default_joint_pos"], dtype=np.float64)
        locked = np.asarray(data.get("locked_joints", np.empty((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
        if locked.size > 0:
            mask = np.ones(29, dtype=np.float64)
            mask[locked] = 0.0
            self.joint_mask: np.ndarray | None = mask
        else:
            self.joint_mask = None

        self.dyn_layers: list[tuple[np.ndarray, np.ndarray]] = []
        i = 0
        while f"dyn_w{i}" in data:
            w_t = np.ascontiguousarray(data[f"dyn_w{i}"].T, dtype=np.float32)
            b = np.ascontiguousarray(data[f"dyn_b{i}"], dtype=np.float32)
            self.dyn_layers.append((w_t, b))
            i += 1

        self.term_scale = np.ascontiguousarray(data["term_scale"], dtype=np.float32)
        self.term_layers: list[tuple[np.ndarray, np.ndarray]] = []
        i = 0
        while f"term_w{i}" in data:
            w_t = np.ascontiguousarray(data[f"term_w{i}"].T, dtype=np.float32)
            b = np.ascontiguousarray(data[f"term_b{i}"], dtype=np.float32)
            self.term_layers.append((w_t, b))
            i += 1

        self.policy: NumpyFootstepPolicy | None = (
            NumpyFootstepPolicy(data) if "pol_dec_w0" in data and "pol_adapt_w0" in data else None
        )

    @classmethod
    def load(cls, path: str | Path) -> NumpyWorldModel:
        with np.load(Path(path), allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        return cls(data)

    def canonical(self, s: np.ndarray) -> np.ndarray:
        p = s[..., 0:3]
        q = quat_normalize_np(s[..., 3:7])
        qj = s[..., 7:36]
        v = s[..., 36:39]
        w = s[..., 39:42]
        qd = s[..., 42:71]
        hq = _heading_quat_np(q)
        q_local = _quat_canonical_np(quat_mul_np(_quat_conj_np(hq), q))
        v_h = quat_apply_inverse_np(hq, v)
        feat = np.concatenate([p[..., 2:3], _rot6d_from_quat_np(q_local), v_h, w, qj, qd], axis=-1)
        return feat / self.in_scale

    def normalize_xi(self, xi: np.ndarray) -> np.ndarray:
        return (xi - self.xi_offset) / self.xi_scale

    def step(
        self,
        s: np.ndarray,
        action: np.ndarray,
        xi: np.ndarray,
        prev_action: np.ndarray | None = None,
    ) -> np.ndarray:
        feat = self.canonical(s)
        a_m = action if self.joint_mask is None else action * self.joint_mask
        xi_n = self.normalize_xi(xi)
        if self.omni_walk:
            ap = np.zeros_like(a_m) if prev_action is None else (
                prev_action if self.joint_mask is None else prev_action * self.joint_mask
            )
            inp = np.concatenate([feat, a_m, ap, xi_n], axis=-1).astype(np.float32)
        else:
            inp = np.concatenate([feat, a_m, xi_n], axis=-1).astype(np.float32)

        h = inp
        for idx, (w_t, b) in enumerate(self.dyn_layers):
            h = h @ w_t + b
            if idx < len(self.dyn_layers) - 1:
                h = _silu_np(h)
        delta = h.astype(np.float64) * self.out_scale

        dv_h = delta[..., 0:3]
        dw_b = delta[..., 3:6]
        dqd = delta[..., 6:35]
        dp_h = delta[..., 35:38]
        dth_b = delta[..., 38:41]
        dq = delta[..., 41:70]

        p = s[..., 0:3]
        q = quat_normalize_np(s[..., 3:7])
        qj = s[..., 7:36]
        v = s[..., 36:39]
        w = s[..., 39:42]
        qd = s[..., 42:71]
        hq = _heading_quat_np(q)

        v_new = v + quat_apply_np(hq, dv_h)
        w_new = w + dw_b
        qd_new = qd + dqd
        if self.soft_clamp_vel:
            v_new = _soft_clamp_np(v_new, self.max_lin_vel_knee, self.max_lin_vel_margin)
            w_new = _soft_clamp_np(w_new, self.max_ang_vel_knee, self.max_ang_vel_margin)
            qd_new = _soft_clamp_np(qd_new, self.max_joint_vel_knee, self.max_joint_vel_margin)

        dt = self.dt if self.explicit_integration else 0.0
        p_new = p + dt * v_new + quat_apply_np(hq, dp_h)
        q_new = quat_normalize_np(quat_mul_np(q, _quat_from_rotvec_np(dt * w_new + dth_b)))
        qj_new = qj + dt * qd_new + dq
        if self.joint_mask is not None:
            qj_new = qj_new * self.joint_mask
            qd_new = qd_new * self.joint_mask
        return np.concatenate([p_new, q_new, qj_new, v_new, w_new, qd_new], axis=-1)

    def termination_prob(self, s: np.ndarray, stand_pelvis_z: float | None = None) -> float:
        sz = self.stand_pelvis_z if stand_pelvis_z is None else float(stand_pelvis_z)
        q_root = quat_normalize_np(s[..., 3:7])
        height_err = sz - float(s[..., 2])
        tilt_err = -1.0 - float(_projected_gravity_np(q_root)[..., 2])
        x = np.array([height_err, tilt_err], dtype=np.float32) * self.term_scale
        h = np.concatenate([x, np.abs(x)], axis=-1)
        for idx, (w_t, b) in enumerate(self.term_layers):
            h = h @ w_t + b
            if idx < len(self.term_layers) - 1:
                h = _silu_np(h)
        return _sigmoid(float(h.reshape(-1)[0]))


@dataclass
class PlannedStepItem:
    foot: int
    pos: np.ndarray
    yaw: float
    duration: float
    is_stop: bool = False


def _world_pose_from_sole_fk(s: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, float]:
    fk = g1_leg_fk_np(s[7:36], root_pos=s[0:3], root_quat=s[3:7])
    p_l = fk["left_sole_points"][1]
    p_r = fk["right_sole_points"][1]
    ql = fk["left_ankle_quat"]
    qr = fk["right_ankle_quat"]
    psi_l = math.atan2(2.0 * (ql[0] * ql[3] + ql[1] * ql[2]), 1.0 - 2.0 * (ql[2] * ql[2] + ql[3] * ql[3]))
    psi_r = math.atan2(2.0 * (qr[0] * qr[3] + qr[1] * qr[2]), 1.0 - 2.0 * (qr[2] * qr[2] + qr[3] * qr[3]))
    return p_l, float(psi_l), p_r, float(psi_r)


def _clamp_next_step_world(
    p_st: np.ndarray,
    psi_st: float,
    p_nxt: np.ndarray,
    psi_nxt: float,
    swing_foot: int,
) -> tuple[np.ndarray, float]:
    rel_p, rel_yaw = world_to_local_pose_np_safe(p_nxt, psi_nxt, p_st, psi_st)
    mode = MODE_L_SWING if int(swing_foot) == FOOT_LEFT else MODE_R_SWING
    c_p, c_yaw = clamp_u1_local_np(mode, rel_p, rel_yaw)
    pw, psiw = local_to_world_pose_np(c_p, c_yaw, p_st, psi_st)
    pw[2] = float(p_st[2])
    return pw, float(psiw)


def world_to_local_pose_np_safe(
    p: np.ndarray,
    psi: float,
    p_ref: np.ndarray,
    psi_ref: float,
) -> tuple[np.ndarray, float]:
    dx = float(p[0]) - float(p_ref[0])
    dy = float(p[1]) - float(p_ref[1])
    dz = float(p[2]) - float(p_ref[2])
    c = math.cos(float(psi_ref))
    s = math.sin(float(psi_ref))
    loc = np.array([c * dx + s * dy, -s * dx + c * dy, dz], dtype=np.float64)
    return loc, float(wrap_to_pi_np(float(psi) - float(psi_ref)))


def rollout_wm_footstep_horizon(
    wm: NumpyWorldModel,
    policy: Any,
    *,
    s0: np.ndarray,
    hist0: np.ndarray,
    a_prev0: np.ndarray,
    xi: np.ndarray,
    exec_mode: int,
    phi: float,
    t1_dur: float,
    p_u1_w: np.ndarray,
    psi_u1_w: float,
    p_u2_w: np.ndarray | None,
    psi_u2_w: float | None,
    t2_dur: float = 0.42,
    stop2: float = 0.0,
    upcoming_steps: Sequence[PlannedStepItem] = (),
    sample_steps: tuple[int, ...] = (18, 36),
    horizon: int | None = None,
) -> dict[str, Any]:
    """Closed-loop 170-D World Model imagination rollout tracking the planned footstep queue.

    Returns ``{
        "sample_qpos": [qpos(36) for each step in sample_steps],
        "sample_dhat": [float dhat for each step in sample_steps],
        "max_dhat": float,
        "traj_qpos": (H+1, 36) array,
    }``.
    """
    h_max = int(max(sample_steps)) if horizon is None else int(max(int(horizon), max(sample_steps)))
    s = np.asarray(s0, dtype=np.float64).copy()
    hist = np.asarray(hist0, dtype=np.float64).copy()
    a_prev = np.asarray(a_prev0, dtype=np.float64).copy()
    xi_arr = np.asarray(xi, dtype=np.float64)

    mode = int(exec_mode)
    phi_cur = float(np.clip(phi, 0.0, 1.0))
    t1_cur = float(np.clip(t1_dur, G1_STEP_T_MIN, G1_STEP_T_MAX))
    cur_u1_p = np.array([float(p_u1_w[0]), float(p_u1_w[1]), float(p_u1_w[2]) if len(p_u1_w) > 2 else 0.0], dtype=np.float64)
    cur_u1_yaw = float(psi_u1_w)
    cur_stop1 = False

    queue: list[PlannedStepItem] = list(upcoming_steps)
    if p_u2_w is not None and psi_u2_w is not None:
        u2_foot = FOOT_RIGHT if mode == MODE_L_SWING else FOOT_LEFT
        u2_p = np.array([float(p_u2_w[0]), float(p_u2_w[1]), float(p_u2_w[2]) if len(p_u2_w) > 2 else 0.0], dtype=np.float64)
        queue.insert(0, PlannedStepItem(u2_foot, u2_p, float(psi_u2_w), float(np.clip(t2_dur, G1_STEP_T_MIN, G1_STEP_T_MAX)), bool(stop2 > 0.5)))

    dt = wm.dt
    traj_qpos = np.empty((h_max + 1, 36), dtype=np.float64)
    traj_dhat = np.empty((h_max + 1,), dtype=np.float64)
    traj_qpos[0] = s[:36]
    traj_dhat[0] = wm.termination_prob(s)
    max_dhat = float(traj_dhat[0])

    for step_idx in range(h_max):
        p_l, psi_l, p_r, psi_r = _world_pose_from_sole_fk(s)
        if mode == MODE_L_SWING:
            p_st, psi_st = p_r, psi_r
        else:
            p_st, psi_st = p_l, psi_l

        if mode == MODE_DS_STOP:
            # Canonical DS-stop command in live Left-sole frame
            g_t = encode_g_step_np(
                MODE_DS_STOP,
                p_l,
                psi_l,
                p_r,
                psi_r,
                phi=1.0,
                T_1=0.0,
                ds_canonical_u2=True,
            )
        else:
            if queue:
                nxt = queue[0]
                pu2, psiu2 = nxt.pos, nxt.yaw
                sf2 = 1.0 if (cur_stop1 or nxt.is_stop) else 0.0
            else:
                sign_y2 = -1.0 if mode == MODE_L_SWING else 1.0
                pu2, psiu2 = local_to_world_pose_np(
                    np.array([0.0, sign_y2 * G1_NOMINAL_STANCE_WIDTH, 0.0], dtype=np.float64),
                    0.0,
                    cur_u1_p,
                    cur_u1_yaw,
                )
                sf2 = 1.0
            g_t = encode_g_step_np(
                mode,
                p_st,
                psi_st,
                cur_u1_p,
                cur_u1_yaw,
                phi=min(phi_cur, 0.99),
                T_1=t1_cur,
                p_u2=pu2,
                psi_u2=psiu2,
                stop_flag_2=sf2,
            )

        obs_flat = flatten_history_term_major_np(hist)
        act = np.asarray(policy(obs_flat, g_t), dtype=np.float64)
        s = wm.step(s, act, xi_arr, prev_action=a_prev)
        obs_clean = analytic_observation_np(s, act, xi_arr, wm.default_joint_pos)
        hist[:-1] = hist[1:]
        hist[-1] = obs_clean
        a_prev = act

        dhat = wm.termination_prob(s)
        max_dhat = max(max_dhat, dhat)
        traj_qpos[step_idx + 1] = s[:36]
        traj_dhat[step_idx + 1] = dhat

        if mode != MODE_DS_STOP:
            phi_next = phi_cur + dt / max(t1_cur, G1_STEP_T_MIN)
            if phi_next >= 1.0 - 1e-6:
                if cur_stop1 or not queue:
                    mode = MODE_DS_STOP
                    phi_cur = 1.0
                else:
                    p_l_n, psi_l_n, p_r_n, psi_r_n = _world_pose_from_sole_fk(s)
                    mode = MODE_R_SWING if mode == MODE_L_SWING else MODE_L_SWING
                    nxt = queue.pop(0)
                    p_st_n, psi_st_n = (p_r_n, psi_r_n) if mode == MODE_L_SWING else (p_l_n, psi_l_n)
                    sw_ft = FOOT_LEFT if mode == MODE_L_SWING else FOOT_RIGHT
                    cur_u1_p, cur_u1_yaw = _clamp_next_step_world(p_st_n, psi_st_n, nxt.pos, nxt.yaw, sw_ft)
                    t1_cur = float(np.clip(nxt.duration, G1_STEP_T_MIN, G1_STEP_T_MAX))
                    cur_stop1 = bool(nxt.is_stop)
                    phi_cur = min(max(0.0, phi_next - 1.0), 0.25)
            else:
                phi_cur = phi_next

    sample_qpos = [traj_qpos[min(int(k), h_max)].copy() for k in sample_steps]
    sample_dhat = [float(traj_dhat[min(int(k), h_max)]) for k in sample_steps]
    return {
        "sample_qpos": sample_qpos,
        "sample_dhat": sample_dhat,
        "max_dhat": float(max_dhat),
        "traj_qpos": traj_qpos,
        "traj_dhat": traj_dhat,
    }


__all__ = [
    "NumpyFootstepPolicy",
    "NumpyWorldModel",
    "PlannedStepItem",
    "analytic_observation_np",
    "build_wm_xi_vector",
    "flatten_history_term_major_np",
    "rollout_wm_footstep_horizon",
    "state_from_mj_arrays",
]
