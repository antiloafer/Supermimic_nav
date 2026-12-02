"""Hardware-agnostic policy runtime: the one code path shared by sim2sim and the real-robot runner.

Depends only on numpy (+ onnxruntime for inference) so it runs in the robot-side venv without torch/mjlab.

Supports three modes:
  1. Legacy clip-tracking mode (``Clip``, ``obs_history=10`` -> 930-D, ``goal=680-D``);
  2. V1 Omnidirectional Agile Walking velocity mode (``OmniVelGoalSource``, ``obs_history=15`` -> 1395-D,
     ``goal=692-D`` = ``g_kin(680) + c_cmd(12)``, passive ``mu_min=0.25`` feasible command cone ``Pi_F``,
     causal 2nd-order slew/jerk filter + 5-step preview ``v*_{t+5}``, smooth ``0.8 s`` ramp-to-stand,
     and world-vertical yaw-rate divergence safety guard);
  3. V2 Pure-3D Free-Walk velocity mode (``FreeVelGoalSource``, ``obs_history=15`` -> 1395-D,
     ``goal=3-D`` = raw clipped ``[vx*, vy*, wz*]``, zero motion table / synthesizer, optional smooth
     stop ramp, and world-vertical yaw-rate divergence safety guard).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HISTORY = 10
OMNI_HISTORY = 15
FUTURE = 10
NUM_JOINTS = 29
GOAL_FEAT_DIM = 68
CMD_VEL_DIM = 12
OMNI_GOAL_DIM = FUTURE * GOAL_FEAT_DIM + CMD_VEL_DIM  # 692
FREE_GOAL_DIM = 3
# (name, dim) of the policy observation terms, in training order.
OBS_TERMS = (("joint_pos", 29), ("joint_vel", 29), ("base_ang_vel", 3), ("projected_gravity", 3), ("actions", 29))


def quat_rotate(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """R(q) v for a unit quaternion (w, x, y, z)."""
    w, xyz = q_wxyz[..., 0:1], q_wxyz[..., 1:4]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """R(q)^T v for a unit quaternion (w, x, y, z)."""
    w, xyz = q_wxyz[..., 0:1], q_wxyz[..., 1:4]
    t = 2.0 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


def projected_gravity(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    g = np.zeros_like(q[..., :3])
    g[..., 2] = -1.0
    return quat_rotate_inverse(q, g)


def world_yaw_rate(quat_wxyz: np.ndarray, gyro_b: np.ndarray) -> float:
    """World-vertical yaw rate ``(R(q) gyro_b)_z`` [rad/s], decoupled from body pitch/roll."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n < 0.5:
        return float(gyro_b[2])
    return float(quat_rotate(q / n, np.asarray(gyro_b, dtype=np.float64))[2])


# ------------------------------------------------------------------ Passive mu_min=0.25 Feasible Cone Pi_F (Pure NumPy)


def project_feasible_vel_np(cmd: np.ndarray) -> np.ndarray:
    """Project raw ``(vx, vy, wz)`` onto the passive ``mu_min=0.25`` feasible locomotion manifold ``Pi_F``.

    Enforces:
      * Box bounds: ``vx in [-0.80, +1.40]``, ``vy in [-0.60, +0.60]``, ``wz in [-1.60, +1.60]``;
      * Asymmetric horizontal speed ellipse: ``(vx / vx_lim)^2 + (vy / 0.60)^2 <= 1``;
      * Lateral-twist coupling: ``|vy| / 0.60 + 0.35 * |wz| / 1.60 <= 1.15``;
      * Centripetal friction-cone bound: ``hypot(vx, vy) * |wz| <= 1.20 m/s^2``
        (with ``||dv_xy*|| <= 1.50 m/s^2`` -> worst-case ``a_tot = hypot(1.50, 1.20) = 1.92 < 0.25*g = 2.45 m/s^2``).
    """
    c = np.asarray(cmd, dtype=np.float64).copy()
    if not np.all(np.isfinite(c)):
        return np.zeros(3, dtype=np.float64)
    vx = float(np.clip(c[0], -0.80, 1.40))
    vy = float(np.clip(c[1], -0.60, 0.60))
    wz = float(np.clip(c[2], -1.60, 1.60))

    vx_lim = 1.40 if vx >= 0.0 else 0.80
    ell = (vx / vx_lim) ** 2 + (vy / 0.60) ** 2
    if ell > 1.0:
        s = 1.0 / math.sqrt(ell)
        vx *= s
        vy *= s

    twist = abs(vy) / 0.60 + 0.35 * abs(wz) / 1.60
    if twist > 1.15:
        max_wz_twist = max(0.0, (1.15 - abs(vy) / 0.60) * (1.60 / 0.35))
        wz = math.copysign(min(abs(wz), max_wz_twist), wz)

    v_xy = math.hypot(vx, vy)
    if v_xy * abs(wz) > 1.20:
        wz = math.copysign(min(abs(wz), 1.20 / max(v_xy, 1e-8)), wz)

    return np.array([vx, vy, wz], dtype=np.float64)


class VelCommandFilterDeploy:
    """Self-contained pure-NumPy causal 2nd-order ``Pi_F`` velocity command filter for robot deployment.

    Matches ``VelCommandFilterNumpy`` / ``VelCommandFilterTorch``:
      * Schmitt stand-lock: enter ``m_walk=0`` when ``|vx|<0.06 & |vy|<0.05 & |wz|<0.10`` for 10 steps (0.20 s);
        exit ``m_walk=1`` when ``|vx|>0.10 | |vy|>0.08 | |wz|>0.16``.
      * Critically damped 2nd-order dynamics (``wn=6.0 rad/s``, ``dt=0.02 s``) with jerk limits
        ``(|ddvx|<=8, |ddvy|<=6, |ddwz|<=20)`` and slew limits ``(||dv_xy||<=1.50 m/s^2, |dwz|<=3.0 rad/s^2)``.
      * Causal 5-step (``+0.10 s``) preview ``v*_{t+5}`` rolled forward assuming constant ``c_raw``.
    """

    def __init__(self, dt: float = 0.02, wn: float = 6.0):
        self.dt = float(dt)
        self.wn = float(wn)
        self._jerk_max = np.array([8.0, 6.0, 20.0], dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.v = np.zeros(3, dtype=np.float64)
        self.dv = np.zeros(3, dtype=np.float64)
        self.phi = 0.0
        self.stand_count = 10
        self.stand_locked = True
        self.m_walk = 0.0

    @staticmethod
    def _clamp_slew(dv: np.ndarray) -> np.ndarray:
        out = dv.copy()
        a_xy = math.hypot(float(out[0]), float(out[1]))
        if a_xy > 1.50:
            s = 1.50 / max(a_xy, 1e-12)
            out[0] *= s
            out[1] *= s
        out[2] = float(np.clip(out[2], -3.0, 3.0))
        return out

    @classmethod
    def _dynamics_step(
        cls,
        v: np.ndarray,
        dv: np.ndarray,
        u_target: np.ndarray,
        stand_locked: bool,
        dt: float,
        wn: float,
        jerk_max: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        jerk = (wn * wn) * (u_target - v) - (2.0 * wn) * dv
        jerk = np.clip(jerk, -jerk_max, jerk_max)
        dv_cand = cls._clamp_slew(dv + dt * jerk)
        v_next = project_feasible_vel_np(v + dt * dv_cand)
        dv_next = cls._clamp_slew((v_next - v) / max(dt, 1e-6))
        if stand_locked and math.hypot(float(v_next[0]), float(v_next[1])) < 1e-3 and abs(float(v_next[2])) < 1e-3:
            v_next = np.zeros(3, dtype=np.float64)
            dv_next = np.zeros(3, dtype=np.float64)
        return v_next, dv_next

    def step(self, c_raw: np.ndarray, step_phase: bool = True) -> np.ndarray:
        """Advance one control tick and return unscaled ``c_cmd (12,)`` matching ``VelCommandFilterNumpy``."""
        raw = np.asarray(c_raw, dtype=np.float64).reshape(3)
        in_enter = abs(raw[0]) < 0.06 and abs(raw[1]) < 0.05 and abs(raw[2]) < 0.10
        out_exit = abs(raw[0]) > 0.10 or abs(raw[1]) > 0.08 or abs(raw[2]) > 0.16

        self.stand_count = min(self.stand_count + 1, 10) if in_enter else 0
        if out_exit:
            self.stand_locked = False
        elif self.stand_count >= 10:
            self.stand_locked = True

        u_target = np.zeros(3, dtype=np.float64) if self.stand_locked else project_feasible_vel_np(raw)
        self.v, self.dv = self._dynamics_step(self.v, self.dv, u_target, self.stand_locked, self.dt, self.wn, self._jerk_max)

        settled_stand = (
            self.stand_locked
            and math.hypot(float(self.v[0]), float(self.v[1])) < 0.03
            and abs(float(self.v[2])) < 0.05
        )
        self.m_walk = 0.0 if settled_stand else 1.0

        if step_phase:
            cadence = 1.7 + 0.35 * math.hypot(float(self.v[0]), float(self.v[1]))
            self.phi = (self.phi + self.m_walk * 2.0 * math.pi * cadence * self.dt) % (2.0 * math.pi)

        # Causal 5-step (+0.10 s) preview holding c_raw (hence stand_locked & u_target) constant:
        vp, dvp = self.v.copy(), self.dv.copy()
        for _ in range(5):
            vp, dvp = self._dynamics_step(vp, dvp, u_target, self.stand_locked, self.dt, self.wn, self._jerk_max)

        return np.array(
            [
                self.v[0],
                self.v[1],
                self.v[2],
                vp[0],
                vp[1],
                vp[2],
                self.dv[0],
                self.dv[1],
                self.dv[2],
                math.sin(self.phi),
                math.cos(self.phi),
                self.m_walk,
            ],
            dtype=np.float64,
        )


def _ref71_to_goal68_np(ref_71: np.ndarray, default_joint_pos: np.ndarray, v_xy_warp: np.ndarray | None = None, wz_warp: float | None = None) -> np.ndarray:
    """Convert ``(..., 71)`` compact reference row(s) to ``(..., 68)`` goal features in pure NumPy."""
    r = np.asarray(ref_71, dtype=np.float64)
    p = r[..., 0:3]
    q = r[..., 3:7]
    qn = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(qn > 1e-8, q / np.maximum(qn, 1e-8), np.array([1.0, 0.0, 0.0, 0.0]))
    qj = r[..., 7:36]
    v_w = r[..., 36:39]
    w_w = r[..., 39:42]
    qd = r[..., 42:71]

    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    hq = np.stack([cy, np.zeros_like(cy), np.zeros_like(cy), sy], axis=-1)

    grav = projected_gravity(q)
    ang_b = quat_rotate_inverse(q, w_w)
    lin_h = quat_rotate_inverse(hq, v_w)
    if v_xy_warp is not None:
        lin_h = lin_h.copy()
        lin_h[..., 0] += v_xy_warp[0]
        lin_h[..., 1] += v_xy_warp[1]
    if wz_warp is not None:
        w_warp_w = w_w.copy()
        w_warp_w[..., 2] += wz_warp
        ang_b = quat_rotate_inverse(q, w_warp_w)
    height = p[..., 2:3]
    return np.concatenate([qj - default_joint_pos, qd, grav, ang_b, lin_h, height], axis=-1)


class OmniVelGoalSource:
    """Pure-NumPy online ``goal[692]`` generator for ``DeployCore`` velocity mode (zero torch/mjlab dependency).

    Loads ``loco_v1_deploy_table.npz`` (and delegates to ``VelocityMotionSynthesizerNumpy`` when present in ``src/``
    while keeping a self-contained pure-NumPy fallback so robot PC2 deployment requires only ``numpy``).
    Also supports ``OmniVelGoalSource.from_stand_pose(cfg)`` for unit tests and stand-only bring-up.
    """

    def __init__(
        self,
        cfg: "DeployConfig",
        stand_joint_pos: np.ndarray,
        stand_height: float = 0.757,
        table_data: dict[str, np.ndarray] | None = None,
        external_synth: object | None = None,
        name: str = "omni_vel",
    ):
        self.name = name
        self.cfg = cfg
        self.stand_joint_pos = np.asarray(stand_joint_pos, dtype=np.float64).copy()
        self.stand_height = float(stand_height)
        self.table = table_data
        self.external_synth = external_synth
        self.cmd_filter = VelCommandFilterDeploy(dt=cfg.control_dt)
        self.proj_grav_upright = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.reset()

    @classmethod
    def from_stand_pose(cls, cfg: "DeployConfig", stand_joint_pos: np.ndarray | None = None, height: float = 0.757) -> "OmniVelGoalSource":
        q_stand = cfg.default_joint_pos.copy() if stand_joint_pos is None else np.asarray(stand_joint_pos, dtype=np.float64)
        return cls(cfg=cfg, stand_joint_pos=q_stand, stand_height=height, name="omni_vel_stand")

    @classmethod
    def load(cls, path: str | Path, cfg: "DeployConfig") -> "OmniVelGoalSource":
        p = Path(path)
        with np.load(p, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        ext = None
        try:
            from supermimic.data.vel_synthesizer import VelocityMotionSynthesizerNumpy  # type: ignore[import-not-found]

            if hasattr(VelocityMotionSynthesizerNumpy, "from_npz"):
                ext = VelocityMotionSynthesizerNumpy.from_npz(p)
            else:
                ext = VelocityMotionSynthesizerNumpy(p)
        except Exception:  # noqa: BLE001
            ext = None

        if "stand_ref_71" in data:
            sr = np.asarray(data["stand_ref_71"], dtype=np.float64)
            q_stand, h_stand = sr[7:36], float(sr[2])
        elif "stand_joint_pos" in data:
            q_stand = np.asarray(data["stand_joint_pos"], dtype=np.float64)
            h_stand = float(data.get("stand_height", 0.757))
        else:
            q_stand, h_stand = cfg.default_joint_pos.copy(), 0.757
        return cls(cfg=cfg, stand_joint_pos=q_stand, stand_height=h_stand, table_data=data, external_synth=ext, name=p.stem)

    @property
    def num_frames(self) -> int:
        return 1_000_000_000  # continuous open-ended locomotion stream

    @property
    def joint_pos(self) -> np.ndarray:
        return np.repeat(self.stand_joint_pos[None, :], 2, axis=0)

    @property
    def proj_grav(self) -> np.ndarray:
        return np.repeat(self.proj_grav_upright[None, :], 2, axis=0)

    def reset(self) -> None:
        self.cmd_filter.reset()
        self.last_c_cmd = np.zeros(CMD_VEL_DIM, dtype=np.float64)
        self.last_c_cmd[10] = 1.0  # cos(0) = 1
        self._stop_ramp_rem = -1
        self._stop_ramp_total = 0
        self._stop_ramp_v0 = np.zeros(3, dtype=np.float64)
        self._cur_frame_idx = 0
        if self.external_synth is not None and hasattr(self.external_synth, "reset"):
            try:
                self.external_synth.reset()
            except Exception:  # noqa: BLE001
                pass

    def request_stop_ramp(self, duration_s: float = 0.8) -> None:
        """Start a smooth cosine velocity ramp to ``[0, 0, 0]`` over ``duration_s`` seconds (e.g. ``[R1+Y]``)."""
        steps = max(1, int(round(duration_s / max(self.cfg.control_dt, 1e-6))))
        self._stop_ramp_total = steps
        self._stop_ramp_rem = steps
        self._stop_ramp_v0 = self.last_c_cmd[:3].copy()

    @property
    def stopping(self) -> bool:
        return self._stop_ramp_rem >= 0

    @property
    def stop_done(self) -> bool:
        return self._stop_ramp_rem == 0 and self.last_c_cmd[11] < 0.5 and np.linalg.norm(self.last_c_cmd[:3]) < 1e-3

    def _stand_goal68(self) -> np.ndarray:
        row = np.zeros(GOAL_FEAT_DIM, dtype=np.float64)
        row[0:29] = self.stand_joint_pos - self.cfg.default_joint_pos
        row[58:61] = self.proj_grav_upright
        row[67] = self.stand_height
        return row

    def _synth_g_kin_fallback(self, c_cmd: np.ndarray) -> np.ndarray:
        v_t = c_cmd[0:3]
        m_walk = float(c_cmd[11])
        phi = math.atan2(float(c_cmd[9]), float(c_cmd[10])) % (2.0 * math.pi)
        stand_row = self._stand_goal68()

        if self.table is not None and "ref_71" in self.table and m_walk > 1e-3:
            ref_71 = self.table["ref_71"]
            m_total = len(ref_71)
            if "cmd_vel_ref" in self.table and "gait_phase" in self.table and self._cur_frame_idx == 0:
                cv = self.table["cmd_vel_ref"]
                gp = self.table["gait_phase"]
                d_phase = np.abs((gp - phi + math.pi) % (2.0 * math.pi) - math.pi)
                cost = ((cv[:, 0] - v_t[0]) ** 2) + 1.5 * ((cv[:, 1] - v_t[1]) ** 2) + 0.3 * ((cv[:, 2] - v_t[2]) ** 2) + 0.2 * (d_phase**2)
                self._cur_frame_idx = int(np.argmin(cost))
            idx = np.minimum(self._cur_frame_idx + np.arange(FUTURE), m_total - 1)
            self._cur_frame_idx = int((self._cur_frame_idx + 1) % max(m_total - FUTURE, 1))
            v_bar = self.table["cmd_vel_ref"][idx[0]] if "cmd_vel_ref" in self.table else v_t
            rows = _ref71_to_goal68_np(
                ref_71[idx],
                self.cfg.default_joint_pos,
                v_xy_warp=v_t[:2] - v_bar[:2],
                wz_warp=float(v_t[2] - v_bar[2]),
            )
            if m_walk < 1.0:
                rows = m_walk * rows + (1.0 - m_walk) * stand_row[None, :]
            return rows.reshape(-1)

        # Procedural phase-coherent fallback when running without an .npz motion table (e.g. unit tests / stand mode):
        rows = np.repeat(stand_row[None, :], FUTURE, axis=0)
        if m_walk > 1e-3:
            cadence = 1.7 + 0.35 * math.hypot(float(v_t[0]), float(v_t[1]))
            for k in range(FUTURE):
                pk = phi + 2.0 * math.pi * cadence * (k * self.cfg.control_dt)
                swing_l = math.sin(pk)
                swing_r = -swing_l
                amp_x = 0.25 * float(v_t[0]) * m_walk
                amp_y = 0.20 * float(v_t[1]) * m_walk
                # Subtle hip/knee/ankle anti-phase stride cues + warped root velocity channels:
                rows[k, 0] += -amp_x * swing_l  # left_hip_pitch
                rows[k, 6] += -amp_x * swing_r  # right_hip_pitch
                rows[k, 1] += amp_y * max(0.0, swing_l)  # left_hip_roll
                rows[k, 7] += -amp_y * max(0.0, swing_r)  # right_hip_roll
                rows[k, 3] += 0.30 * m_walk * max(0.0, swing_l)  # left_knee
                rows[k, 9] += 0.30 * m_walk * max(0.0, swing_r)  # right_knee
                rows[k, 63] = float(v_t[2]) * m_walk  # body ang vel z
                rows[k, 64] = float(v_t[0]) * m_walk  # heading lin vel x
                rows[k, 65] = float(v_t[1]) * m_walk  # heading lin vel y
        return rows.reshape(-1)

    def step_goal(self, c_raw: np.ndarray | None, advance: bool = True) -> np.ndarray:
        """Advance command filter + synthesizer and return ``goal (692,)`` fp32."""
        if not advance:
            target = np.zeros(3, dtype=np.float64)
            self.cmd_filter.stand_locked = True
            self.cmd_filter.m_walk = 0.0
            self.cmd_filter.stand_count = 10
        elif self._stop_ramp_rem >= 0:
            if self._stop_ramp_rem > 0:
                u = 1.0 - (self._stop_ramp_rem / max(self._stop_ramp_total, 1))
                s = 0.5 + 0.5 * math.cos(math.pi * u)  # 1 -> 0 smoothly
                target = s * self._stop_ramp_v0
                self._stop_ramp_rem -= 1
            else:
                target = np.zeros(3, dtype=np.float64)
        elif c_raw is None:
            target = np.zeros(3, dtype=np.float64)
        else:
            target = np.asarray(c_raw, dtype=np.float64)

        c_cmd = self.cmd_filter.step(target, step_phase=advance)
        if self._stop_ramp_rem == 0 and c_cmd[11] < 0.5:
            self.cmd_filter.v[:] = 0.0
            self.cmd_filter.dv[:] = 0.0
            c_cmd[0:9] = 0.0
        self.last_c_cmd = c_cmd

        if self.external_synth is not None:
            try:
                if hasattr(self.external_synth, "step"):
                    out = self.external_synth.step(c_cmd)
                    if isinstance(out, tuple) and len(out) == 3:
                        g = np.asarray(out[2], dtype=np.float32).reshape(-1)
                        if g.shape[0] == OMNI_GOAL_DIM:
                            return g
                    elif isinstance(out, dict) and "goal" in out:
                        g = np.asarray(out["goal"], dtype=np.float32).reshape(-1)
                        if g.shape[0] == OMNI_GOAL_DIM:
                            return g
                    elif isinstance(out, np.ndarray) and out.size == OMNI_GOAL_DIM:
                        return out.astype(np.float32).reshape(-1)
            except Exception:  # noqa: BLE001
                pass

        g_kin = self._synth_g_kin_fallback(c_cmd)
        return np.concatenate([g_kin, c_cmd], axis=-1).astype(np.float32)


class FreeVelGoalSource:
    """Pure-NumPy online ``goal[3]`` generator for Omni-Walk V2 (``free_walk``) mode.

    Zero torch/mjlab dependency and zero ``.npz`` motion table: clips raw joystick commands
    to ``([vx_min, vx_max], [-vy_max, vy_max], [-wz_max, wz_max])``, applies a smooth cosine
    stop ramp only when ``request_stop_ramp`` is active, and outputs zeros when ``advance=False``.
    """

    def __init__(
        self,
        cfg: "DeployConfig",
        stand_joint_pos: np.ndarray | None = None,
        max_vel: tuple[float, float, float, float] = (-0.80, 1.40, 0.60, 1.60),
        name: str = "free_vel",
        stand_height: float = 0.757,
    ):
        self.cfg = cfg
        self.name = name
        self.stand_joint_pos = (
            cfg.default_joint_pos.copy()
            if stand_joint_pos is None
            else np.asarray(stand_joint_pos, dtype=np.float64).copy()
        )
        self.stand_height = float(stand_height)
        self.vx_min, self.vx_max, self.vy_max, self.wz_max = (float(x) for x in max_vel)
        self.max_vel = (self.vx_min, self.vx_max, self.vy_max, self.wz_max)
        self.proj_grav_upright = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.reset()

    @classmethod
    def from_stand_pose(
        cls,
        cfg: "DeployConfig",
        stand_joint_pos: np.ndarray | None = None,
        height: float = 0.757,
        max_vel: tuple[float, float, float, float] = (-0.80, 1.40, 0.60, 1.60),
    ) -> "FreeVelGoalSource":
        return cls(cfg=cfg, stand_joint_pos=stand_joint_pos, max_vel=max_vel, name="free_vel_stand", stand_height=height)

    @property
    def num_frames(self) -> int:
        return 1_000_000_000  # continuous open-ended locomotion stream

    @property
    def joint_pos(self) -> np.ndarray:
        return np.repeat(self.stand_joint_pos[None, :], 2, axis=0)

    @property
    def proj_grav(self) -> np.ndarray:
        return np.repeat(self.proj_grav_upright[None, :], 2, axis=0)

    def reset(self) -> None:
        self.last_c_cmd = np.zeros(FREE_GOAL_DIM, dtype=np.float64)
        self._stop_ramp_rem = -1
        self._stop_ramp_total = 0
        self._stop_ramp_v0 = np.zeros(FREE_GOAL_DIM, dtype=np.float64)

    def request_stop_ramp(self, duration_s: float = 0.8) -> None:
        """Start a smooth cosine velocity ramp to ``[0, 0, 0]`` over ``duration_s`` seconds."""
        steps = max(1, int(round(duration_s / max(self.cfg.control_dt, 1e-6))))
        self._stop_ramp_total = steps
        self._stop_ramp_rem = steps
        self._stop_ramp_v0 = self.last_c_cmd[:3].copy()

    @property
    def stopping(self) -> bool:
        return self._stop_ramp_rem >= 0

    @property
    def stop_done(self) -> bool:
        return self._stop_ramp_rem == 0 and float(np.linalg.norm(self.last_c_cmd[:3])) < 1e-3

    def step_goal(self, c_raw: np.ndarray | None, advance: bool = True) -> np.ndarray:
        """Clip raw 3-D velocity command (or apply stop ramp) and return ``goal (3,)`` fp32."""
        if not advance:
            target = np.zeros(FREE_GOAL_DIM, dtype=np.float64)
        elif self._stop_ramp_rem >= 0:
            if self._stop_ramp_rem > 0:
                self._stop_ramp_rem -= 1
                u = 1.0 - (self._stop_ramp_rem / max(self._stop_ramp_total, 1))
                s = 0.5 + 0.5 * math.cos(math.pi * u)  # 1 -> 0 smoothly
                target = s * self._stop_ramp_v0
            else:
                target = np.zeros(FREE_GOAL_DIM, dtype=np.float64)
        elif c_raw is None:
            target = np.zeros(FREE_GOAL_DIM, dtype=np.float64)
        else:
            raw = np.asarray(c_raw, dtype=np.float64).reshape(-1)
            if raw.size < 3 or not np.all(np.isfinite(raw[:3])):
                target = np.zeros(FREE_GOAL_DIM, dtype=np.float64)
            else:
                target = np.array(
                    [
                        float(np.clip(raw[0], self.vx_min, self.vx_max)),
                        float(np.clip(raw[1], -self.vy_max, self.vy_max)),
                        float(np.clip(raw[2], -self.wz_max, self.wz_max)),
                    ],
                    dtype=np.float64,
                )
        self.last_c_cmd = target.copy()
        return target.astype(np.float32)


@dataclass
class DeployConfig:
    """Robot constants dumped from the training model by supermimic.deploy.export (deploy_config.json)."""

    joint_names: list[str]
    default_joint_pos: np.ndarray
    action_scale: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    effort_limit: np.ndarray
    joint_lower: np.ndarray  # hard MJCF range
    joint_upper: np.ndarray
    velocity_limit: np.ndarray
    soft_limit_factor: float = 0.9
    control_dt: float = 0.02
    obs_history: int = HISTORY
    goal_dim: int = FUTURE * GOAL_FEAT_DIM
    omni_walk: bool = False
    free_walk: bool = False
    elbow_soft_upper: float | None = None

    def __post_init__(self) -> None:
        if self.free_walk:
            if self.obs_history == HISTORY:
                self.obs_history = OMNI_HISTORY
            if self.goal_dim == FUTURE * GOAL_FEAT_DIM:
                self.goal_dim = FREE_GOAL_DIM
        elif self.omni_walk:
            if self.obs_history == HISTORY:
                self.obs_history = OMNI_HISTORY
            if self.goal_dim == FUTURE * GOAL_FEAT_DIM:
                self.goal_dim = OMNI_GOAL_DIM

    @classmethod
    def load(cls, path: str | Path) -> "DeployConfig":
        d = json.loads(Path(path).read_text())
        arr = lambda k: np.asarray(d[k], dtype=np.float64)  # noqa: E731
        free = bool(d.get("free_walk", False))
        omni = (not free) and bool(d.get("omni_walk", False))
        if free:
            default_hist = OMNI_HISTORY
            default_goal = FREE_GOAL_DIM
        elif omni:
            default_hist = OMNI_HISTORY
            default_goal = OMNI_GOAL_DIM
        else:
            default_hist = HISTORY
            default_goal = FUTURE * GOAL_FEAT_DIM
        elbow_raw = d.get("elbow_soft_upper", None)
        return cls(
            joint_names=list(d["joint_names"]),
            default_joint_pos=arr("default_joint_pos"),
            action_scale=arr("action_scale"),
            kp=arr("kp"),
            kd=arr("kd"),
            effort_limit=arr("effort_limit"),
            joint_lower=arr("joint_lower"),
            joint_upper=arr("joint_upper"),
            velocity_limit=arr("velocity_limit"),
            soft_limit_factor=float(d.get("soft_limit_factor", 0.9)),
            control_dt=float(d.get("control_dt", 0.02)),
            obs_history=int(d.get("obs_history", default_hist)),
            goal_dim=int(d.get("goal_dim", default_goal)),
            omni_walk=omni,
            free_walk=free,
            elbow_soft_upper=None if elbow_raw is None else float(elbow_raw),
        )

    @property
    def soft_lower(self) -> np.ndarray:
        mid, half = 0.5 * (self.joint_lower + self.joint_upper), 0.5 * (self.joint_upper - self.joint_lower)
        return mid - self.soft_limit_factor * half

    @property
    def soft_upper(self) -> np.ndarray:
        mid, half = 0.5 * (self.joint_lower + self.joint_upper), 0.5 * (self.joint_upper - self.joint_lower)
        up = mid + self.soft_limit_factor * half
        if self.elbow_soft_upper is not None:
            cap = float(self.elbow_soft_upper)
            for jname in ("left_elbow_joint", "right_elbow_joint"):
                if jname in self.joint_names:
                    idx = self.joint_names.index(jname)
                    up[idx] = min(up[idx], cap)
        return up


@dataclass
class Clip:
    """Precomputed per-clip reference (supermimic.deploy.export goal tables)."""

    name: str
    goal: np.ndarray  # (T, 68) goal features, fp32
    joint_pos: np.ndarray  # (T, 29) reference joint positions (start / end poses)
    proj_grav: np.ndarray  # (T, 3) reference pelvis projected gravity (abort check)

    @classmethod
    def load(cls, path: str | Path) -> "Clip":
        z = np.load(path)
        return cls(name=str(z["name"]), goal=z["goal"].astype(np.float32), joint_pos=z["joint_pos"].astype(np.float64), proj_grav=z["proj_grav"].astype(np.float64))

    @property
    def num_frames(self) -> int:
        return self.goal.shape[0]


@dataclass
class SafetyCfg:
    clamp_soft_limits: bool = False
    clamp_torque: bool = True
    torque_clamp_factor: float = 1.5
    max_tilt_err: float = 0.35  # rad between robot and reference pelvis gravity directions
    max_vel_frac: float = 0.8  # of the joint velocity limit
    max_abs_action: float = 50.0  # raw network output; |a| this large means something is badly wrong
    # V1 velocity-mode spin-out guard: world-vertical yaw divergence |wz_w - wz_cmd| > max_yaw_err for >= max_yaw_err_s.
    max_yaw_err: float = 3.0  # rad/s
    max_yaw_err_s: float = 0.20  # s


@dataclass
class StepResult:
    q_target: np.ndarray  # (29,) clamped joint targets to send
    action: np.ndarray  # (29,) raw network output (fed back as last action)
    frame: int  # reference frame the robot should be at after this step
    done: bool  # clip finished (or requested velocity stop-ramp completed)
    abort: str | None  # reason to drop to damping, or None
    n_clamped: int  # how many joints were clamped this step
    cmd_vel: np.ndarray | None = None  # (3,) active filtered [vx*, vy*, wz*] in velocity mode, else None


class OnnxPolicy:
    def __init__(self, path: str | Path, threads: int = 1):
        try:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
            self.backend = "onnxruntime"
        except ImportError:
            import onnx as onnx_lib
            from onnx.reference import ReferenceEvaluator

            self.sess = ReferenceEvaluator(onnx_lib.load(str(path)))
            self.backend = "onnx.reference"

    def __call__(self, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        out = self.sess.run(["action"], {"obs": obs[None].astype(np.float32), "goal": goal[None].astype(np.float32)})
        return out[0][0].astype(np.float64)


@dataclass
class DeployCore:
    cfg: DeployConfig
    policy: object  # callable (obs[930|1395], goal[680|692|3]) -> action[29]
    clip: Clip | OmniVelGoalSource | FreeVelGoalSource
    safety: SafetyCfg = field(default_factory=SafetyCfg)
    history_len: int | None = None

    def __post_init__(self):
        if self.history_len is None:
            self.history_len = int(self.cfg.obs_history)
        self.reset()

    @property
    def is_vel_mode(self) -> bool:
        return isinstance(self.clip, (OmniVelGoalSource, FreeVelGoalSource))

    # ------------------------------------------------------------------ state

    def reset(self, start_frame: int = 0) -> None:
        """Call right before the first policy step; the robot is assumed to be at `start_frame`."""
        self.frame = int(start_frame)
        self.last_action = np.zeros(NUM_JOINTS)
        self.hist: np.ndarray | None = None  # (history_len, 93), oldest first
        self._yaw_div_steps = 0
        if isinstance(self.clip, (OmniVelGoalSource, FreeVelGoalSource)):
            self.clip.reset()

    def obs_frame(self, q: np.ndarray, dq: np.ndarray, gyro: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
        return np.concatenate([q - self.cfg.default_joint_pos, dq, gyro, projected_gravity(quat_wxyz), self.last_action])

    def observation(self, q, dq, gyro, quat_wxyz) -> np.ndarray:
        """Push one frame into the history and return the flattened term-major (history_len * 93,) observation."""
        hlen = int(self.history_len or self.cfg.obs_history)
        f = self.obs_frame(np.asarray(q, float), np.asarray(dq, float), np.asarray(gyro, float), np.asarray(quat_wxyz, float))
        if self.hist is None:
            self.hist = np.repeat(f[None], hlen, axis=0)
        else:
            self.hist = np.concatenate([self.hist[1:], f[None]], axis=0)
        parts, o = [], 0
        for _, d in OBS_TERMS:
            parts.append(self.hist[:, o : o + d].reshape(-1))  # term-major: all hlen frames of one term
            o += d
        return np.concatenate(parts)

    def goal(self, cmd_vel: np.ndarray | None = None, advance: bool = True) -> np.ndarray:
        if isinstance(self.clip, (OmniVelGoalSource, FreeVelGoalSource)):
            return self.clip.step_goal(cmd_vel, advance=advance)
        last = self.clip.num_frames - 1
        idx = np.minimum(self.frame + 1 + np.arange(FUTURE), last)
        return self.clip.goal[idx].reshape(-1)

    # ------------------------------------------------------------------ step

    def switch_clip(self, clip: Clip | OmniVelGoalSource | FreeVelGoalSource, frame: int = 0) -> None:
        """Continue with another reference without resetting the observation history or the last action."""
        self.clip = clip
        self.frame = int(np.clip(frame, 0, max(clip.num_frames - 1, 0)))
        self._yaw_div_steps = 0

    def step(
        self,
        q,
        dq,
        gyro,
        quat_wxyz,
        advance: bool = True,
        cmd_vel: np.ndarray | None = None,
    ) -> StepResult:
        """advance=False keeps the reference fixed (standby on a static/zero-vel reference); done stays False."""
        q, dq, gyro = np.asarray(q, float), np.asarray(dq, float), np.asarray(gyro, float)
        quat_wxyz = np.asarray(quat_wxyz, float)
        g_vec = self.goal(cmd_vel=cmd_vel, advance=advance)
        active_cmd = self.clip.last_c_cmd[:3].copy() if isinstance(self.clip, (OmniVelGoalSource, FreeVelGoalSource)) else None

        abort = self._check(q, dq, gyro, quat_wxyz, active_cmd=active_cmd if advance else None)
        n = np.linalg.norm(quat_wxyz)
        obs = self.observation(q, dq, gyro, quat_wxyz / n if np.isfinite(n) and n > 0.5 else np.array([1.0, 0.0, 0.0, 0.0]))
        a = np.asarray(self.policy(obs, g_vec), float)
        if not np.all(np.isfinite(a)):
            abort = abort or "non-finite action"
            a = np.zeros(NUM_JOINTS)
        elif np.max(np.abs(a)) > self.safety.max_abs_action:
            abort = abort or f"action magnitude {np.max(np.abs(a)):.1f}"
        q_t, n_clamped = self.targets(a, q, dq)
        self.last_action = a
        if advance:
            self.frame += 1
        if isinstance(self.clip, (OmniVelGoalSource, FreeVelGoalSource)):
            done = bool(advance and self.clip.stopping and self.clip.stop_done)
        else:
            done = bool(advance and self.frame >= self.clip.num_frames - 1)
        return StepResult(
            q_target=q_t,
            action=a,
            frame=self.frame,
            done=done,
            abort=abort,
            n_clamped=n_clamped,
            cmd_vel=active_cmd,
        )

    def targets(self, a: np.ndarray, q: np.ndarray, dq: np.ndarray) -> tuple[np.ndarray, int]:
        c = self.cfg
        raw = a * c.action_scale + c.default_joint_pos
        q_t = raw.copy()
        if self.safety.clamp_torque:
            tau = self.safety.torque_clamp_factor * c.effort_limit
            lo = q + (-tau + c.kd * dq) / c.kp
            hi = q + (tau + c.kd * dq) / c.kp
            q_t = np.clip(q_t, lo, hi)
        if self.safety.clamp_soft_limits:
            q_t = np.clip(q_t, c.soft_lower, c.soft_upper)
        return q_t, int(np.count_nonzero(np.abs(q_t - raw) > 1e-9))

    def _check(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        gyro: np.ndarray,
        quat_wxyz: np.ndarray,
        active_cmd: np.ndarray | None = None,
    ) -> str | None:
        s = self.safety
        if not (np.all(np.isfinite(quat_wxyz)) and np.all(np.isfinite(gyro))):
            return "non-finite IMU"
        if abs(np.linalg.norm(quat_wxyz) - 1.0) > 0.05:
            return f"bad IMU quaternion norm {np.linalg.norm(quat_wxyz):.3f}"
        g_robot = projected_gravity(quat_wxyz / np.linalg.norm(quat_wxyz))
        pg = self.clip.proj_grav
        g_ref = pg[min(self.frame, len(pg) - 1)]
        cosang = float(np.clip(np.dot(g_robot, g_ref) / (np.linalg.norm(g_robot) * np.linalg.norm(g_ref) + 1e-9), -1.0, 1.0))
        tilt = float(np.arccos(cosang))
        if tilt > s.max_tilt_err:
            return f"tilt error {np.degrees(tilt):.0f} deg"
        over = np.abs(dq) > s.max_vel_frac * self.cfg.velocity_limit
        if np.any(over):
            j = int(np.argmax(np.abs(dq) / self.cfg.velocity_limit))
            return f"joint velocity {self.cfg.joint_names[j]} {dq[j]:.1f} rad/s"
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(dq))):
            return "non-finite state"
        if active_cmd is not None and np.isfinite(s.max_yaw_err) and s.max_yaw_err > 0.0:
            wz_w = world_yaw_rate(quat_wxyz, gyro)
            yaw_err = abs(wz_w - float(active_cmd[2]))
            if yaw_err > s.max_yaw_err:
                self._yaw_div_steps += 1
                need = max(1, int(round(s.max_yaw_err_s / max(self.cfg.control_dt, 1e-6))))
                if self._yaw_div_steps >= need:
                    return f"spin-out yaw divergence |wz={wz_w:.2f} - cmd={active_cmd[2]:.2f}| = {yaw_err:.2f} rad/s"
            else:
                self._yaw_div_steps = 0
        else:
            self._yaw_div_steps = 0
        return None


# Goal feature layout per frame (68): q-q0 [0:29] | dq [29:58] | proj grav [58:61] | ang vel body [61:64] |
# lin vel heading [64:67] | height [67].
_GOAL_RATE_COLS = np.r_[29:58, 61:67]


def static_clip(clip: Clip, frame: int) -> Clip:
    """A standing-still reference at one frame of `clip`: same pose, gravity and height, all rates zero."""
    frame = int(np.clip(frame, 0, clip.num_frames - 1))
    g = clip.goal[frame].copy()
    g[_GOAL_RATE_COLS] = 0.0
    return Clip(
        name=f"{clip.name}@{frame}_static",
        goal=np.repeat(g[None], 2, 0),
        joint_pos=np.repeat(clip.joint_pos[frame][None], 2, 0),
        proj_grav=np.repeat(clip.proj_grav[frame][None], 2, 0),
    )


def interpolate_pose(q_from: np.ndarray, q_to: np.ndarray, t: float, duration: float) -> np.ndarray:
    """Smooth (cosine) interpolation used to bring the robot to a clip's first-frame pose."""
    s = float(np.clip(t / max(duration, 1e-6), 0.0, 1.0))
    s = 0.5 - 0.5 * np.cos(np.pi * s)
    return q_from + s * (q_to - q_from)
