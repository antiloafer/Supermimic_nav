"""Minimal 3D raw velocity command sampler for Omni-Walk V2 (``free_walk``).

Replaces V1's 313-bin adaptive sampler, Pi_F projection, 2nd-order jerk filter,
Schmitt stand latch, gait phase clock, and 680-D motion synthesizer with raw
3D target velocity commands ``(vx*, vy*, wz*)``:

  * Exact L-R sagittal symmetry via paired ``(vx, +vy, +wz)`` / ``(vx, -vy, -wz)`` sampling;
  * Smooth curriculum velocity scaling ``set_curriculum(cmd_scale, agile_prob)``;
  * Mid-episode agile step jumps (35% emergency stop to 0, 65% sign reversal);
  * Grounded symmetric ``stand_ref_71`` spawn (+9 mm rough-flat Z clearance, 50% standing
    start / 50% mild velocity start matching cmd);
  * Virtual world-upright static root reference ``(env_origin_xy, stand_pelvis_z)``,
    ``[1, 0, 0, 0]`` for seamless termination & WorldModel compatibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul, sample_uniform

from supermimic.data.vel_synthesizer import build_symmetric_stand_ref71
from supermimic.envs.mdp.rewards import compute_omni_vel_error_vec, update_ema_vel_err

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

FREE_CMD_DIM: int = 3
VX_MIN: float = -0.80
VX_MAX: float = 1.40
VY_MAX: float = 0.60
WZ_MAX: float = 1.60


def _sample_fresh_half(
    n: int,
    *,
    cmd_scale: float,
    p_stand: float,
    p_1ax: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sample ``n`` base 3D commands ``(vx, vy, wz)`` without Pi_F or filtering."""
    c = torch.zeros((n, 3), device=device, dtype=dtype)
    if n == 0 or cmd_scale <= 0.0:
        return c

    s = float(cmd_scale)
    vx_lo, vx_hi = VX_MIN * s, VX_MAX * s
    vy_hi = VY_MAX * s
    wz_hi = WZ_MAX * s

    # Raw uniform draws across scaled box bounds
    vx_u = vx_lo + (vx_hi - vx_lo) * torch.rand(n, device=device, dtype=dtype)
    vy_u = (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * vy_hi
    wz_u = (2.0 * torch.rand(n, device=device, dtype=dtype) - 1.0) * wz_hi

    # Pure 1-axis draws avoid tiny near-zero deadband draws so 1-axis samples genuinely move
    min_vx = min(0.08, 0.5 * abs(vx_lo), 0.5 * vx_hi)
    p_neg_vx = abs(VX_MIN) / (VX_MAX - VX_MIN)
    vx_pos = min_vx + (vx_hi - min_vx) * torch.rand(n, device=device, dtype=dtype)
    vx_neg = -(min_vx + (abs(vx_lo) - min_vx) * torch.rand(n, device=device, dtype=dtype))
    vx_1ax = torch.where(torch.rand(n, device=device) < p_neg_vx, vx_neg, vx_pos)

    min_vy = min(0.08, 0.5 * vy_hi)
    vy_sign = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0).to(dtype)
    vy_1ax = vy_sign * (min_vy + (vy_hi - min_vy) * torch.rand(n, device=device, dtype=dtype))

    min_wz = min(0.12, 0.5 * wz_hi)
    wz_sign = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0).to(dtype)
    wz_1ax = wz_sign * (min_wz + (wz_hi - min_wz) * torch.rand(n, device=device, dtype=dtype))

    u = torch.rand(n, device=device)
    m_stand = u < p_stand
    m_1ax = (u >= p_stand) & (u < p_stand + p_1ax)
    m_23ax = u >= (p_stand + p_1ax)

    # Pure 1-axis: equal 1/3 split across vx, vy, wz
    ax_pick = torch.randint(0, 3, (n,), device=device)
    c_1ax = torch.stack(
        [
            torch.where(ax_pick == 0, vx_1ax, torch.zeros_like(vx_1ax)),
            torch.where(ax_pick == 1, vy_1ax, torch.zeros_like(vy_1ax)),
            torch.where(ax_pick == 2, wz_1ax, torch.zeros_like(wz_1ax)),
        ],
        dim=-1,
    )

    # 2/3-axis combinations: 50% 2-axis (equal split of 3 axis pairs), 50% full 3-axis
    is_3ax = torch.rand(n, device=device) < 0.5
    drop_pick = torch.randint(0, 3, (n,), device=device)
    c_2ax = torch.stack(
        [
            torch.where(drop_pick == 0, torch.zeros_like(vx_u), vx_u),
            torch.where(drop_pick == 1, torch.zeros_like(vy_u), vy_u),
            torch.where(drop_pick == 2, torch.zeros_like(wz_u), wz_u),
        ],
        dim=-1,
    )
    c_3ax = torch.stack([vx_u, vy_u, wz_u], dim=-1)
    c_23ax = torch.where(is_3ax.unsqueeze(-1), c_3ax, c_2ax)

    c = torch.where(m_1ax.unsqueeze(-1), c_1ax, c)
    c = torch.where(m_23ax.unsqueeze(-1), c_23ax, c)
    c = torch.where(m_stand.unsqueeze(-1), torch.zeros_like(c), c)
    return c


def sample_free_velocity_commands(
    n: int,
    *,
    cmd_scale: float = 1.0,
    agile_prob: float = 0.0,
    prev_cmd_raw: torch.Tensor | None = None,
    dt: float = 0.02,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``n`` L-R symmetric raw 3D velocity commands and hold durations (in steps).

    Mix (full curriculum ``agile_prob=0.15``):
      * 12% stand ``(0, 0, 0)``;
      * 38% pure 1-axis (equal split ``vx`` / ``vy`` / ``wz``);
      * 35% 2/3-axis combinations (50% when ``agile_prob=0`` or on reset);
      * ``agile_prob`` (0 -> 15%) mid-episode step jumps (35% emergency stop to 0,
        65% sign reversal ``(-0.75*vx, -vy, -wz)`` clamped to active scaled bounds).

    Fresh samples use paired ``(vx, +vy, +wz)`` and ``(vx, -vy, -wz)`` mirroring followed by
    a random permutation so every even batch has exact zero mean in ``vy`` and ``wz``.
    """
    dev = torch.device(device)
    if n == 0:
        return (
            torch.zeros((0, 3), device=dev, dtype=dtype),
            torch.zeros((0,), device=dev, dtype=torch.long),
        )

    s = max(0.0, float(cmd_scale))
    p_ag = float(min(max(0.0, agile_prob), 0.35)) if (prev_cmd_raw is not None and prev_cmd_raw.shape[0] == n) else 0.0
    p_non_ag = max(1.0e-6, 1.0 - p_ag)
    # Conditional slice probs inside the non-agile draw so overall mix is exact 12% stand / 38% 1-ax / (50%-p_ag) 2-3ax
    p_stand_cond = min(0.12 / p_non_ag, 1.0)
    p_1ax_cond = min(0.38 / p_non_ag, max(0.0, 1.0 - p_stand_cond))

    # Exact paired L-R symmetry on all fresh commands
    half = n // 2
    rem = n - 2 * half
    mirror_sign = torch.tensor([1.0, -1.0, -1.0], device=dev, dtype=dtype)
    if half > 0:
        c_half = _sample_fresh_half(
            half,
            cmd_scale=s,
            p_stand=p_stand_cond,
            p_1ax=p_1ax_cond,
            device=dev,
            dtype=dtype,
        )
        c_pair = torch.cat([c_half, c_half * mirror_sign], dim=0)
    else:
        c_pair = torch.zeros((0, 3), device=dev, dtype=dtype)

    if rem > 0:
        c_rem = _sample_fresh_half(
            rem,
            cmd_scale=s,
            p_stand=p_stand_cond,
            p_1ax=p_1ax_cond,
            device=dev,
            dtype=dtype,
        )
        c = torch.cat([c_pair, c_rem], dim=0)
    else:
        c = c_pair

    if n > 1:
        perm = torch.randperm(n, device=dev)
        c = c[perm]

    hold_s = 2.5 + 2.5 * torch.rand(n, device=dev, dtype=dtype)  # U[2.5, 5.0] s

    # Mid-episode agile step jumps (35% emergency stop to 0, 65% sign flip)
    if p_ag > 0.0 and prev_cmd_raw is not None and s > 0.0:
        prev = prev_cmd_raw.to(device=dev, dtype=dtype)
        prev_moving = (prev[:, :2].norm(dim=-1) > 0.05) | (prev[:, 2].abs() > 0.08)
        use_agile = (torch.rand(n, device=dev) < p_ag) & prev_moving
        if bool(use_agile.any()):
            is_stop = torch.rand(n, device=dev) < 0.35
            flipped = torch.stack(
                [
                    (-0.75 * prev[:, 0]).clamp(VX_MIN * s, VX_MAX * s),
                    (-prev[:, 1]).clamp(-VY_MAX * s, VY_MAX * s),
                    (-prev[:, 2]).clamp(-WZ_MAX * s, WZ_MAX * s),
                ],
                dim=-1,
            )
            ag_cmd = torch.where(is_stop.unsqueeze(-1), torch.zeros_like(c), flipped)
            c = torch.where(use_agile.unsqueeze(-1), ag_cmd, c)
            ag_hold = 1.5 + 1.5 * torch.rand(n, device=dev, dtype=dtype)  # U[1.5, 3.0] s
            hold_s = torch.where(use_agile, ag_hold, hold_s)

    hold_steps = (hold_s / float(dt)).round().long().clamp_min(1)
    return c, hold_steps


class FreeVelocityCommand(CommandTerm):
    """Raw 3D omnidirectional velocity command term for Omni-Walk V2 (``free_walk``)."""

    cfg: "FreeVelocityCommandCfg"
    _env: "ManagerBasedRlEnv"

    def __init__(self, cfg: "FreeVelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
        self.robot_root_body_index = self.robot.body_names.index(cfg.root_body_name)
        if cfg.body_names:
            self.body_indexes = torch.tensor(
                self.robot.find_bodies(cfg.body_names, preserve_order=True)[0],
                dtype=torch.long,
                device=self.device,
            )
        else:
            self.body_indexes = torch.tensor([self.robot_root_body_index], dtype=torch.long, device=self.device)

        default_joint_pos = self.robot.data.default_joint_pos[0].detach()
        self._locked = tuple(cfg.locked_joint_ids)
        if self._locked:
            from supermimic.envs.lock_waist import expand_joints, joint_slots

            slots = joint_slots(self.robot.joint_names)
            self._slots = torch.tensor(slots, dtype=torch.long, device=self.device)
            default_joint_pos = expand_joints(default_joint_pos, self._slots, 0.0)

        stand_ref_np, _ = build_symmetric_stand_ref71(default_joint_pos.cpu().numpy())
        self._stand_ref_71 = torch.as_tensor(stand_ref_np, dtype=torch.float32, device=self.device)
        self.stand_pelvis_z: float = float(cfg.stand_pelvis_z) if cfg.stand_pelvis_z is not None else float(stand_ref_np[2])

        n = self.num_envs
        self.cmd_scale: float = float(cfg.initial_cmd_scale)
        self.agile_prob: float = float(cfg.initial_agile_prob)
        self.cmd_raw = torch.zeros((n, FREE_CMD_DIM), dtype=torch.float32, device=self.device)
        self.steps_until_resample = torch.full((n,), 200, dtype=torch.long, device=self.device)
        self.ema_vel_err = torch.zeros((n, 3), dtype=torch.float32, device=self.device)
        self.clip_end = torch.zeros((n,), dtype=torch.bool, device=self.device)
        self.forced_cmd_raw: torch.Tensor | None = None
        self._frame = torch.zeros((n,), dtype=torch.long, device=self.device)
        self._root_z_offset = torch.tensor([0.0, 0.0, self.stand_pelvis_z], dtype=torch.float32, device=self.device)
        self._id_quat = torch.zeros((n, 4), dtype=torch.float32, device=self.device)
        self._id_quat[:, 0] = 1.0

        for k in ("error_lin_vel_xy", "error_ang_vel_z", "cmd_scale"):
            self.metrics[k] = torch.zeros(n, dtype=torch.float32, device=self.device)
        self.metrics["cmd_scale"][:] = self.cmd_scale

    # ------------------------------------------------------------------ Public API properties

    def _resolved_forced_cmd(self) -> torch.Tensor | None:
        if self.forced_cmd_raw is None:
            return None
        fc = self.forced_cmd_raw.to(device=self.device, dtype=torch.float32)
        if fc.dim() == 1:
            fc = fc.unsqueeze(0)
        if fc.shape[0] == 1 and self.num_envs > 1:
            fc = fc.expand(self.num_envs, FREE_CMD_DIM)
        return fc

    @property
    def command(self) -> torch.Tensor:
        return self.cmd_vel

    @property
    def cmd_vel(self) -> torch.Tensor:
        fc = self._resolved_forced_cmd()
        if fc is not None:
            return fc
        return self.cmd_raw

    @property
    def goal(self) -> torch.Tensor:
        return self.cmd_vel

    @property
    def walk_mask(self) -> torch.Tensor:
        v = self.cmd_vel
        return ((v[:, :2].norm(dim=-1) > 0.05) | (v[:, 2].abs() > 0.08)).to(v.dtype)

    @property
    def frame(self) -> torch.Tensor:
        return self._frame

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self._env.scene.env_origins + self._root_z_offset

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self._id_quat

    @property
    def robot_root_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.robot_root_body_index]

    @property
    def robot_root_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.robot_root_body_index]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.robot_anchor_body_index]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        if self._locked:
            from supermimic.envs.lock_waist import expand_joints

            return expand_joints(self.robot.data.joint_pos, self._slots, 0.0)
        return self.robot.data.joint_pos

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        if self._locked:
            from supermimic.envs.lock_waist import expand_joints

            return expand_joints(self.robot.data.joint_vel, self._slots, 0.0)
        return self.robot.data.joint_vel

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w[:, self.body_indexes]

    # ------------------------------------------------------------------ Curriculum hook

    def set_curriculum(self, cmd_scale: float, agile_prob: float) -> None:
        """Smoothly update velocity envelope scale and agile step-jump probability."""
        self.cmd_scale = float(max(0.0, cmd_scale))
        self.agile_prob = float(min(max(0.0, agile_prob), 0.5))
        self.metrics["cmd_scale"][:] = self.cmd_scale

    # ------------------------------------------------------------------ Reset & step lifecycle

    def _write_state_to_sim(self, env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel) -> None:
        if self._locked:
            joint_pos, joint_vel = joint_pos[:, self._slots], joint_vel[:, self._slots]
        limits = self.robot.data.soft_joint_pos_limits[env_ids]
        joint_pos = torch.clip(joint_pos, limits[:, :, 0], limits[:, :, 1])
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        root_state = torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1)
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
        self.robot.reset(env_ids=env_ids)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        m = env_ids.numel()
        fc = self._resolved_forced_cmd()
        if fc is not None:
            c_new = fc[env_ids]
            hold_new = torch.full((m,), 100_000, dtype=torch.long, device=self.device)
        else:
            c_new, hold_new = sample_free_velocity_commands(
                m,
                cmd_scale=self.cmd_scale,
                agile_prob=0.0,
                prev_cmd_raw=None,
                dt=self._env.step_dt,
                device=self.device,
            )

        self.cmd_raw[env_ids] = c_new
        self.steps_until_resample[env_ids] = hold_new
        self.ema_vel_err[env_ids] = 0.0
        self.clip_end[env_ids] = False

        # Grounded symmetric stand_ref_71 spawn + rough-flat Z clearance
        root_pos = self._stand_ref_71[0:3].unsqueeze(0).expand(m, 3).clone() + self._env.scene.env_origins[env_ids]
        root_pos[:, 2] += float(self.cfg.reset_z_offset)
        rand_yaw = (
            sample_uniform(-math.pi, math.pi, (m,), device=self.device)
            if self.cfg.random_heading_reset
            else torch.zeros(m, device=self.device)
        )
        zeros = torch.zeros_like(rand_yaw)
        root_ori = quat_from_euler_xyz(zeros, zeros, rand_yaw)

        root_lin_vel = torch.zeros((m, 3), dtype=torch.float32, device=self.device)
        root_ang_vel = torch.zeros((m, 3), dtype=torch.float32, device=self.device)

        # 50% standing start, 50% mild velocity start matching commanded velocity (disabled under forced_cmd_raw)
        if self.forced_cmd_raw is None and self.cfg.warm_start_prob > 0.0:
            is_moving = (c_new[:, :2].norm(dim=-1) > 0.05) | (c_new[:, 2].abs() > 0.08)
            warm = is_moving & (torch.rand(m, device=self.device) < float(self.cfg.warm_start_prob))
            if bool(warm.any()):
                frac = float(self.cfg.warm_start_vel_frac)
                v_h = torch.stack([frac * c_new[:, 0], frac * c_new[:, 1], zeros], dim=-1)
                v_w = quat_apply(root_ori, v_h)
                w_w = torch.stack([zeros, zeros, frac * c_new[:, 2]], dim=-1)
                root_lin_vel = torch.where(warm[:, None], v_w, root_lin_vel)
                root_ang_vel = torch.where(warm[:, None], w_w, root_ang_vel)

        joint_pos = self._stand_ref_71[7:36].unsqueeze(0).expand(m, 29).clone()
        joint_vel = torch.zeros((m, 29), dtype=torch.float32, device=self.device)

        keys = ["x", "y", "z", "roll", "pitch", "yaw"]
        if self.cfg.pose_range:
            ranges = torch.tensor([self.cfg.pose_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
            rs = sample_uniform(ranges[:, 0], ranges[:, 1], (m, 6), device=self.device)
            root_pos = root_pos + rs[:, 0:3]
            root_ori = quat_mul(quat_from_euler_xyz(rs[:, 3], rs[:, 4], rs[:, 5]), root_ori)
        if self.cfg.velocity_range:
            ranges = torch.tensor([self.cfg.velocity_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
            rs = sample_uniform(ranges[:, 0], ranges[:, 1], (m, 6), device=self.device)
            root_lin_vel = root_lin_vel + rs[:, 0:3]
            root_ang_vel = root_ang_vel + rs[:, 3:6]
        lo, hi = self.cfg.joint_position_range
        if hi > lo:
            joint_pos = joint_pos + sample_uniform(lo, hi, joint_pos.shape, device=self.device)

        self._write_state_to_sim(env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel)

    def _compute_vel_residual(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Instantaneous heading-frame linear & world-vertical yaw residual matching ``rewards.py``."""
        rq = self.robot_root_quat_w
        rv_w = self.robot.data.root_link_lin_vel_w
        rw_b = self.robot.data.root_link_ang_vel_b
        e_vec = compute_omni_vel_error_vec(rq, rv_w, rw_b, self.cmd_vel)
        ex = e_vec[:, 0]
        ey = e_vec[:, 1] / math.sqrt(1.5)
        ew = e_vec[:, 2] * 2.0
        return e_vec, torch.hypot(ex, ey), ew.abs()

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        fc = self._resolved_forced_cmd()
        if fc is not None:
            self.cmd_raw.copy_(fc)

        if env_ids is None:
            reset_buf = getattr(self._env, "reset_buf", None)
            active_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device) if reset_buf is None else ~reset_buf

            # 1. Causal EMA velocity residual update on active envs (alpha = 0.08)
            if bool(active_mask.any()):
                e_vec, _, _ = self._compute_vel_residual()
                self.ema_vel_err[active_mask] = update_ema_vel_err(
                    self.ema_vel_err[active_mask],
                    e_vec[active_mask],
                    alpha=float(self.cfg.ema_vel_alpha),
                )

            # 2. Mid-episode command resampling when hold timer expires
            self.steps_until_resample -= 1
            due = active_mask & (self.steps_until_resample <= 0) & (self.forced_cmd_raw is None)
            if bool(due.any()):
                due_ids = due.nonzero(as_tuple=False).squeeze(-1)
                c_new, hold_new = sample_free_velocity_commands(
                    due_ids.numel(),
                    cmd_scale=self.cmd_scale,
                    agile_prob=self.agile_prob,
                    prev_cmd_raw=self.cmd_raw[due_ids],
                    dt=self._env.step_dt,
                    device=self.device,
                )
                self.cmd_raw[due_ids] = c_new
                self.steps_until_resample[due_ids] = hold_new
        else:
            if env_ids.numel() > 0:
                e_vec, _, _ = self._compute_vel_residual()
                self.ema_vel_err[env_ids] = update_ema_vel_err(
                    self.ema_vel_err[env_ids],
                    e_vec[env_ids],
                    alpha=float(self.cfg.ema_vel_alpha),
                )

    def _update_metrics(self) -> None:
        _, err_xy, err_wz = self._compute_vel_residual()
        self.metrics["error_lin_vel_xy"] = err_xy
        self.metrics["error_ang_vel_z"] = err_wz
        self.metrics["cmd_scale"][:] = self.cmd_scale


@dataclass(kw_only=True)
class FreeVelocityCommandCfg(CommandTermCfg):
    entity_name: str = "robot"
    anchor_body_name: str = "torso_link"
    root_body_name: str = "pelvis"
    body_names: tuple[str, ...] = ()
    pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    joint_position_range: tuple[float, float] = (0.0, 0.0)
    reset_z_offset: float = 0.009  # +9 mm clearance over micro-roughness heightfield
    random_heading_reset: bool = True
    warm_start_prob: float = 0.50
    warm_start_vel_frac: float = 0.50
    ema_vel_alpha: float = 0.08
    initial_cmd_scale: float = 1.0
    initial_agile_prob: float = 0.0
    stand_pelvis_z: float | None = 0.757
    locked_joint_ids: tuple[int, ...] = ()
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: "ManagerBasedRlEnv") -> FreeVelocityCommand:
        return FreeVelocityCommand(self, env)
