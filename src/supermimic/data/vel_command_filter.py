"""3-axis omnidirectional velocity command feasibility envelope (Pi_F), Schmitt stand-lock,
and causal 2nd-order critically damped slew/jerk filter (matched Torch & NumPy implementations).

Locked V1 Physics & Interface Contract:
  * Feasible command manifold Pi_F (passive Coulomb feasibility on mu_min = 0.25 without privileged mu):
      - Box bounds: vx in [-0.80, +1.40] m/s, vy in [-0.60, +0.60] m/s, wz in [-1.60, +1.60] rad/s
      - Asymmetric planar ellipse: (vx / vx_max(sign(vx)))^2 + (vy / 0.60)^2 <= 1.0
      - Stance twist cap: |vy| / 0.60 + 0.35 * |wz| / 1.60 <= 1.15
      - Centripetal cap: sqrt(vx^2 + vy^2) * |wz| <= 1.20 m/s^2
  * Combined with tangential slew cap ||dv*_xy||_2 <= 1.50 m/s^2:
      a_tot = sqrt(1.50^2 + 1.20^2) = 1.9209 m/s^2 < mu_min * g = 0.25 * 9.81 = 2.4525 m/s^2 (>21% margin).
  * Schmitt stand-lock hysteresis:
      - Enter stand-lock: |vx_raw|<0.06 & |vy_raw|<0.05 & |wz_raw|<0.10 held for 10 steps (0.20 s)
      - Exit stand-lock:  |vx_raw|>0.10 | |vy_raw|>0.08 | |wz_raw|>0.16
  * Output causal command feature (unscaled, 12-D):
      c_cmd = [v*_t (3), v*_{t+5} (3), dv*_t (3), sin(phi_t), cos(phi_t), m_walk_t]
    where v*_{t+5} is rolled 5 steps (0.10 s) forward causally through the deterministic filter
    holding c_raw constant (zero future oracle leak).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

CMD_VEL_DIM: int = 12
CMD_SCALE: tuple[float, ...] = (1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 2.0, 2.0, 4.0, 1.0, 1.0, 1.0)

# Feasibility manifold Pi_F constants
VX_MIN: float = -0.80
VX_MAX: float = 1.40
VY_MAX: float = 0.60
WZ_MAX: float = 1.60
TWIST_CAP: float = 1.15
TWIST_WZ_WEIGHT: float = 0.35
A_LAT_MAX: float = 1.20

# Filter & stand-lock constants
DEFAULT_DT: float = 0.02
DEFAULT_WN: float = 6.0
PREVIEW_STEPS: int = 5
DV_XY_MAX: float = 1.50
DWZ_MAX: float = 3.00
JERK_MAX: tuple[float, float, float] = (8.0, 6.0, 20.0)

STAND_ENTER_THR: tuple[float, float, float] = (0.06, 0.05, 0.10)
STAND_EXIT_THR: tuple[float, float, float] = (0.10, 0.08, 0.16)
STAND_ENTER_STEPS: int = 10
WALK_MASK_VEL_EPS: float = 0.03
WALK_MASK_WZ_EPS: float = 0.05
ZERO_SNAP_EPS: float = 1.0e-3

CADENCE_BASE_HZ: float = 1.70
CADENCE_SPEED_GAIN: float = 0.35


# ----------------------------------------------------------------------------- Feasibility projection Pi_F


def project_feasible_vel_numpy(c: np.ndarray) -> np.ndarray:
    """Single-pass idempotent projection onto Pi_F for NumPy arrays ``(..., 3)``."""
    arr = np.asarray(c, dtype=np.float64)
    orig_dtype = np.asarray(c).dtype
    vx = np.clip(arr[..., 0], VX_MIN, VX_MAX)
    vy = np.clip(arr[..., 1], -VY_MAX, VY_MAX)
    wz = np.clip(arr[..., 2], -WZ_MAX, WZ_MAX)

    # 1. Asymmetric planar speed ellipse
    vx_lim = np.where(vx >= 0.0, VX_MAX, -VX_MIN)
    ux = vx / vx_lim
    uy = vy / VY_MAX
    ell = np.hypot(ux, uy)
    scale = np.where(ell > 1.0, 1.0 / np.maximum(ell, 1.0e-12), 1.0)
    vx = vx * scale
    vy = vy * scale

    # 2. Stance hip/ankle twist cap: |vy|/0.60 + 0.35*|wz|/1.60 <= 1.15
    wz_twist_max = np.maximum(0.0, (TWIST_CAP - np.abs(vy) / VY_MAX) * (WZ_MAX / TWIST_WZ_WEIGHT))
    wz = np.clip(wz, -wz_twist_max, wz_twist_max)

    # 3. Centripetal friction-cone cap: sqrt(vx^2 + vy^2) * |wz| <= 1.20
    v_xy = np.hypot(vx, vy)
    wz_cent_max = np.where(v_xy > 1.0e-6, A_LAT_MAX / np.maximum(v_xy, 1.0e-6), WZ_MAX)
    wz = np.clip(wz, -wz_cent_max, wz_cent_max)

    out = np.stack([vx, vy, wz], axis=-1)
    if orig_dtype in (np.float32, np.float16):
        return out.astype(orig_dtype)
    return out


def project_feasible_vel_torch(c: torch.Tensor) -> torch.Tensor:
    """Single-pass idempotent projection onto Pi_F for Torch tensors ``(..., 3)``."""
    orig_dtype = c.dtype
    x = c.float() if orig_dtype in (torch.float16, torch.bfloat16) else c
    vx = x[..., 0].clamp(VX_MIN, VX_MAX)
    vy = x[..., 1].clamp(-VY_MAX, VY_MAX)
    wz = x[..., 2].clamp(-WZ_MAX, WZ_MAX)

    # 1. Asymmetric planar speed ellipse
    vx_lim = torch.where(vx >= 0.0, VX_MAX, -VX_MIN)
    ux = vx / vx_lim
    uy = vy / VY_MAX
    ell = torch.hypot(ux, uy)
    scale = torch.where(ell > 1.0, 1.0 / ell.clamp_min(1.0e-12), torch.ones_like(ell))
    vx = vx * scale
    vy = vy * scale

    # 2. Stance hip/ankle twist cap
    wz_twist_max = ((TWIST_CAP - vy.abs() / VY_MAX) * (WZ_MAX / TWIST_WZ_WEIGHT)).clamp_min(0.0)
    wz = torch.minimum(torch.maximum(wz, -wz_twist_max), wz_twist_max)

    # 3. Centripetal friction-cone cap
    v_xy = torch.hypot(vx, vy)
    wz_cent_max = torch.where(v_xy > 1.0e-6, A_LAT_MAX / v_xy.clamp_min(1.0e-6), torch.full_like(v_xy, WZ_MAX))
    wz = torch.minimum(torch.maximum(wz, -wz_cent_max), wz_cent_max)

    return torch.stack([vx, vy, wz], dim=-1).to(orig_dtype)


def project_feasible_vel(c: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Project arbitrary 3-axis command ``(..., 3)`` onto feasible locomotion manifold ``Pi_F``."""
    if isinstance(c, torch.Tensor):
        return project_feasible_vel_torch(c)
    return project_feasible_vel_numpy(c)


# ----------------------------------------------------------------------------- Torch batched command filter


@dataclass
class VelFilterStateTorch:
    """Immutable/functional state container for ``VelCommandFilterTorch`` (imagination-friendly)."""

    v: torch.Tensor  # (N, 3) filtered feasible velocity v*_t
    dv: torch.Tensor  # (N, 3) filtered acceleration dv*_t
    phi: torch.Tensor  # (N,) gait phase in [0, 2*pi)
    hold_count: torch.Tensor  # (N,) int32 consecutive steps inside stand enter deadzone
    stand_locked: torch.Tensor  # (N,) bool Schmitt stand-lock latch

    def clone(self) -> "VelFilterStateTorch":
        return VelFilterStateTorch(
            v=self.v.clone(),
            dv=self.dv.clone(),
            phi=self.phi.clone(),
            hold_count=self.hold_count.clone(),
            stand_locked=self.stand_locked.clone(),
        )


def _clamp_slew_torch(dv: torch.Tensor) -> torch.Tensor:
    dv_xy = dv[..., 0:2]
    a_xy = torch.hypot(dv_xy[..., 0], dv_xy[..., 1])
    scale = torch.where(a_xy > DV_XY_MAX, DV_XY_MAX / a_xy.clamp_min(1.0e-12), torch.ones_like(a_xy))
    dv_xy = dv_xy * scale.unsqueeze(-1)
    dwz = dv[..., 2:3].clamp(-DWZ_MAX, DWZ_MAX)
    return torch.cat([dv_xy, dwz], dim=-1)


def _dynamics_step_torch(
    v: torch.Tensor,
    dv: torch.Tensor,
    u_target: torch.Tensor,
    stand_locked: torch.Tensor,
    dt: float,
    wn: float,
    jerk_max: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One 50 Hz discrete step of the jerk- & slew-clamped 2nd-order critically damped filter on Pi_F."""
    jerk = (wn * wn) * (u_target - v) - (2.0 * wn) * dv
    jerk = torch.minimum(torch.maximum(jerk, -jerk_max), jerk_max)
    dv_cand = _clamp_slew_torch(dv + dt * jerk)
    v_next = project_feasible_vel_torch(v + dt * dv_cand)
    # Effective realized acceleration (anti-windup on Pi_F boundary, guaranteed <= slew cap).
    dv_next = _clamp_slew_torch((v_next - v) / dt)

    # Clean zero-snap once settled inside stand lock.
    settled = stand_locked & (torch.hypot(v_next[..., 0], v_next[..., 1]) < ZERO_SNAP_EPS) & (v_next[..., 2].abs() < ZERO_SNAP_EPS)
    v_next = torch.where(settled.unsqueeze(-1), torch.zeros_like(v_next), v_next)
    dv_next = torch.where(settled.unsqueeze(-1), torch.zeros_like(dv_next), dv_next)
    return v_next, dv_next


class VelCommandFilterTorch:
    """Batched GPU/CPU Torch 3-axis command filter with Schmitt stand-lock and 5-step causal preview."""

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        dt: float = DEFAULT_DT,
        wn: float = DEFAULT_WN,
        preview_steps: int = PREVIEW_STEPS,
    ):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dtype = dtype
        self.dt = float(dt)
        self.wn = float(wn)
        self.preview_steps = int(preview_steps)

        self._jerk_max = torch.tensor(JERK_MAX, dtype=dtype, device=self.device)
        self._enter_thr = torch.tensor(STAND_ENTER_THR, dtype=dtype, device=self.device)
        self._exit_thr = torch.tensor(STAND_EXIT_THR, dtype=dtype, device=self.device)

        self.v = torch.zeros(self.num_envs, 3, dtype=dtype, device=self.device)
        self.dv = torch.zeros(self.num_envs, 3, dtype=dtype, device=self.device)
        self.phi = torch.zeros(self.num_envs, dtype=dtype, device=self.device)
        self.hold_count = torch.full((self.num_envs,), STAND_ENTER_STEPS, dtype=torch.int32, device=self.device)
        self.stand_locked = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def get_state(self, env_ids: torch.Tensor | None = None) -> VelFilterStateTorch:
        if env_ids is None:
            return VelFilterStateTorch(
                v=self.v.clone(),
                dv=self.dv.clone(),
                phi=self.phi.clone(),
                hold_count=self.hold_count.clone(),
                stand_locked=self.stand_locked.clone(),
            )
        return VelFilterStateTorch(
            v=self.v[env_ids].clone(),
            dv=self.dv[env_ids].clone(),
            phi=self.phi[env_ids].clone(),
            hold_count=self.hold_count[env_ids].clone(),
            stand_locked=self.stand_locked[env_ids].clone(),
        )

    def set_state(self, state: VelFilterStateTorch, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.v.copy_(state.v)
            self.dv.copy_(state.dv)
            self.phi.copy_(state.phi)
            self.hold_count.copy_(state.hold_count)
            self.stand_locked.copy_(state.stand_locked)
        else:
            self.v[env_ids] = state.v
            self.dv[env_ids] = state.dv
            self.phi[env_ids] = state.phi
            self.hold_count[env_ids] = state.hold_count
            self.stand_locked[env_ids] = state.stand_locked

    def reset(
        self,
        env_ids: torch.Tensor | None = None,
        c_raw: torch.Tensor | None = None,
        init_to_target: bool = False,
        phi: torch.Tensor | None = None,
    ) -> None:
        """Reset selected environments. If ``c_raw`` is inside the enter deadzone, starts stand-locked."""
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = env_ids.to(device=self.device, dtype=torch.long)
        m = ids.numel()
        if m == 0:
            return
        if c_raw is None:
            raw = torch.zeros(m, 3, dtype=self.dtype, device=self.device)
        else:
            raw = c_raw.to(device=self.device, dtype=self.dtype)
            if raw.shape[0] == self.num_envs and m != self.num_envs:
                raw = raw[ids]

        in_enter = (raw.abs() < self._enter_thr).all(dim=-1)
        self.stand_locked[ids] = in_enter
        self.hold_count[ids] = torch.where(
            in_enter,
            torch.full((m,), STAND_ENTER_STEPS, dtype=torch.int32, device=self.device),
            torch.zeros(m, dtype=torch.int32, device=self.device),
        )
        if init_to_target:
            u0 = torch.where(in_enter.unsqueeze(-1), torch.zeros_like(raw), project_feasible_vel_torch(raw))
            self.v[ids] = u0
        else:
            self.v[ids] = 0.0
        self.dv[ids] = 0.0
        if phi is not None:
            p = phi.to(device=self.device, dtype=self.dtype)
            self.phi[ids] = p[ids] if (p.shape[0] == self.num_envs and m != self.num_envs) else p
        else:
            self.phi[ids] = 0.0

    def step_functional(
        self,
        state: VelFilterStateTorch,
        c_raw: torch.Tensor,
        step_phase: bool = True,
    ) -> tuple[VelFilterStateTorch, torch.Tensor]:
        """Stateless functional step (used both by ``step`` and by ``rollout_horizon`` in imagination)."""
        raw = c_raw.to(device=state.v.device, dtype=state.v.dtype)
        enter_thr = self._enter_thr.to(device=raw.device, dtype=raw.dtype)
        exit_thr = self._exit_thr.to(device=raw.device, dtype=raw.dtype)
        jerk_max = self._jerk_max.to(device=raw.device, dtype=raw.dtype)

        abs_raw = raw.abs()
        in_enter = (abs_raw < enter_thr).all(dim=-1)
        out_exit = (abs_raw > exit_thr).any(dim=-1)

        hold_next = torch.where(in_enter, (state.hold_count + 1).clamp_max(STAND_ENTER_STEPS), torch.zeros_like(state.hold_count))
        locked_next = torch.where(
            out_exit,
            torch.zeros_like(state.stand_locked),
            state.stand_locked | (hold_next >= STAND_ENTER_STEPS),
        )

        u_target = torch.where(locked_next.unsqueeze(-1), torch.zeros_like(raw), project_feasible_vel_torch(raw))
        v_t, dv_t = _dynamics_step_torch(state.v, state.dv, u_target, locked_next, self.dt, self.wn, jerk_max)

        # Walk mask m_walk = 0 only when stand-locked AND filtered speed has settled below walk threshold.
        settled_stand = locked_next & (torch.hypot(v_t[..., 0], v_t[..., 1]) < WALK_MASK_VEL_EPS) & (v_t[..., 2].abs() < WALK_MASK_WZ_EPS)
        m_walk = (~settled_stand).to(raw.dtype)

        # Advance gait phase when m_walk == 1; freeze cleanly when m_walk == 0.
        if step_phase:
            speed_xy = torch.hypot(v_t[..., 0], v_t[..., 1])
            freq = CADENCE_BASE_HZ + CADENCE_SPEED_GAIN * speed_xy
            dphi = m_walk * (2.0 * math.pi * self.dt) * freq
            phi_t = torch.remainder(state.phi + dphi, 2.0 * math.pi)
        else:
            phi_t = state.phi

        # Causal 5-step preview holding c_raw (hence locked_next & u_target) constant.
        vp, dvp = v_t, dv_t
        for _ in range(self.preview_steps):
            vp, dvp = _dynamics_step_torch(vp, dvp, u_target, locked_next, self.dt, self.wn, jerk_max)

        c_cmd = torch.cat(
            [
                v_t,
                vp,
                dv_t,
                torch.sin(phi_t).unsqueeze(-1),
                torch.cos(phi_t).unsqueeze(-1),
                m_walk.unsqueeze(-1),
            ],
            dim=-1,
        )
        new_state = VelFilterStateTorch(v=v_t, dv=dv_t, phi=phi_t, hold_count=hold_next, stand_locked=locked_next)
        return new_state, c_cmd

    def step(self, c_raw: torch.Tensor, step_phase: bool = True) -> torch.Tensor:
        """Advance internal filter state by one 50 Hz step and return unscaled ``c_cmd (N, 12)``."""
        cur = VelFilterStateTorch(self.v, self.dv, self.phi, self.hold_count, self.stand_locked)
        nxt, c_cmd = self.step_functional(cur, c_raw, step_phase=step_phase)
        self.v, self.dv, self.phi, self.hold_count, self.stand_locked = (
            nxt.v,
            nxt.dv,
            nxt.phi,
            nxt.hold_count,
            nxt.stand_locked,
        )
        return c_cmd


# ----------------------------------------------------------------------------- NumPy single-env deploy filter


def _clamp_slew_numpy(dv: np.ndarray) -> np.ndarray:
    out = dv.copy()
    a_xy = float(math.hypot(float(out[0]), float(out[1])))
    if a_xy > DV_XY_MAX:
        s = DV_XY_MAX / max(a_xy, 1.0e-12)
        out[0] *= s
        out[1] *= s
    out[2] = float(np.clip(out[2], -DWZ_MAX, DWZ_MAX))
    return out


def _dynamics_step_numpy(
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
    dv_cand = _clamp_slew_numpy(dv + dt * jerk)
    v_next = project_feasible_vel_numpy(v + dt * dv_cand)
    dv_next = _clamp_slew_numpy((v_next - v) / dt)
    if stand_locked and math.hypot(float(v_next[0]), float(v_next[1])) < ZERO_SNAP_EPS and abs(float(v_next[2])) < ZERO_SNAP_EPS:
        v_next = np.zeros(3, dtype=np.float64)
        dv_next = np.zeros(3, dtype=np.float64)
    return v_next, dv_next


class VelCommandFilterNumpy:
    """Pure-NumPy single-stream 3-axis command filter for ``DeployCore`` and ``g1_common.py``."""

    def __init__(
        self,
        dt: float = DEFAULT_DT,
        wn: float = DEFAULT_WN,
        preview_steps: int = PREVIEW_STEPS,
    ):
        self.dt = float(dt)
        self.wn = float(wn)
        self.preview_steps = int(preview_steps)
        self._jerk_max = np.asarray(JERK_MAX, dtype=np.float64)
        self._enter_thr = np.asarray(STAND_ENTER_THR, dtype=np.float64)
        self._exit_thr = np.asarray(STAND_EXIT_THR, dtype=np.float64)
        self.reset()

    def reset(self, c_raw: np.ndarray | None = None, init_to_target: bool = False, phi: float = 0.0) -> None:
        raw = np.zeros(3, dtype=np.float64) if c_raw is None else np.asarray(c_raw, dtype=np.float64).reshape(3)
        in_enter = bool(np.all(np.abs(raw) < self._enter_thr))
        self.stand_locked: bool = in_enter
        self.hold_count: int = STAND_ENTER_STEPS if in_enter else 0
        if init_to_target and not in_enter:
            self.v = project_feasible_vel_numpy(raw).astype(np.float64)
        else:
            self.v = np.zeros(3, dtype=np.float64)
        self.dv = np.zeros(3, dtype=np.float64)
        self.phi: float = float(phi) % (2.0 * math.pi)

    def step(self, c_raw: np.ndarray | tuple[float, float, float] | list[float], step_phase: bool = True) -> np.ndarray:
        """Advance filter by one 50 Hz step and return float32 ``c_cmd (12,)``."""
        raw = np.asarray(c_raw, dtype=np.float64).reshape(3)
        abs_raw = np.abs(raw)
        in_enter = bool(np.all(abs_raw < self._enter_thr))
        out_exit = bool(np.any(abs_raw > self._exit_thr))

        self.hold_count = min(self.hold_count + 1, STAND_ENTER_STEPS) if in_enter else 0
        if out_exit:
            self.stand_locked = False
        elif self.hold_count >= STAND_ENTER_STEPS:
            self.stand_locked = True

        u_target = np.zeros(3, dtype=np.float64) if self.stand_locked else project_feasible_vel_numpy(raw)
        self.v, self.dv = _dynamics_step_numpy(self.v, self.dv, u_target, self.stand_locked, self.dt, self.wn, self._jerk_max)

        settled_stand = (
            self.stand_locked
            and math.hypot(float(self.v[0]), float(self.v[1])) < WALK_MASK_VEL_EPS
            and abs(float(self.v[2])) < WALK_MASK_WZ_EPS
        )
        m_walk = 0.0 if settled_stand else 1.0

        if step_phase:
            speed_xy = math.hypot(float(self.v[0]), float(self.v[1]))
            freq = CADENCE_BASE_HZ + CADENCE_SPEED_GAIN * speed_xy
            self.phi = (self.phi + m_walk * (2.0 * math.pi * self.dt) * freq) % (2.0 * math.pi)

        vp, dvp = self.v.copy(), self.dv.copy()
        for _ in range(self.preview_steps):
            vp, dvp = _dynamics_step_numpy(vp, dvp, u_target, self.stand_locked, self.dt, self.wn, self._jerk_max)

        c_cmd = np.array(
            [
                self.v[0], self.v[1], self.v[2],
                vp[0], vp[1], vp[2],
                self.dv[0], self.dv[1], self.dv[2],
                math.sin(self.phi), math.cos(self.phi), m_walk,
            ],
            dtype=np.float32,
        )
        return c_cmd
