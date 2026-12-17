"""Opt-in domain-randomization events (DEVIATIONS from the paper, all default off; tracking_env_cfg.make_env_cfg).

* ``joint_effort_limit_scale`` (reset): per env and episode, the actuator force range (effort limit) of the listed
  joints is the nominal one times s ~ U[lo, hi] (``--env.dr-knee-effort-scale``). mjlab's ``dr.effort_limits`` works on
  whole actuator groups (the G1 knee shares its group with the hip roll), so this selects single joints.
* ``PelvisPushWindow`` (step): with probability ``prob`` per episode, a constant world-frame force / torque on the pelvis
  for ``steps`` policy steps starting at a reference frame drawn from ``frames`` (clip-local frame index, optionally
  only on clips whose name contains one of ``clip_names``). Targets the real-vs-sim state gap before the lean35 landing
  seen in the real deploy logs: the real robot reaches frame ~722 with a different pelvis yaw rate / waist roll.
"""

from __future__ import annotations

import math
from contextlib import suppress
from typing import TYPE_CHECKING

import torch
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def joint_ctrl_ids(robot, joint_names: tuple[str, ...] | list[str]) -> list[int]:
    """Global (model) actuator ids driving the given joints."""
    by_joint: dict[str, int] = {}
    for act in robot.actuators:
        for name, cid in zip(act.target_names, act.global_ctrl_ids.tolist()):
            by_joint[name.split("/")[-1]] = int(cid)
    missing = [j for j in joint_names if j not in by_joint]
    if missing:
        raise ValueError(f"no actuator for joints {missing}")
    return [by_joint[j] for j in joint_names]


@requires_model_fields("actuator_forcerange")
def joint_effort_limit_scale(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    joint_names: tuple[str, ...],
    scale_range: tuple[float, float],
    entity_name: str = "robot",
) -> None:
    """actuator_forcerange of the listed joints := nominal * U[lo, hi] (one draw per env and joint)."""
    robot = env.scene[entity_name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    ids = torch.tensor(joint_ctrl_ids(robot, joint_names), dtype=torch.long, device=env.device)
    lo, hi = scale_range
    s = lo + (hi - lo) * torch.rand(len(env_ids), len(ids), device=env.device)
    default = env.sim.get_default_field("actuator_forcerange").to(env.device)  # (nu, 2)
    env.sim.model.actuator_forcerange[env_ids[:, None], ids[None, :]] = default[ids][None] * s[..., None]


class PelvisPushWindow:
    """Step event: per-episode pelvis wrench inside a clip-frame window (module docstring)."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        p = cfg.params
        self.env = env
        self.robot = env.scene[p.get("entity_name", "robot")]
        self.body_ids = [self.robot.body_names.index(p.get("body_name", "pelvis"))]
        n, dev = env.num_envs, env.device
        self.prob = float(p["prob"])
        self.frames = tuple(int(x) for x in p["frames"])
        self.steps = tuple(int(x) for x in p["steps"])
        self.force_max = torch.tensor(p["force_max"], dtype=torch.float32, device=dev)
        self.torque_max = torch.tensor(p["torque_max"], dtype=torch.float32, device=dev)
        self.clip_names = tuple(p.get("clip_names", ()) or ())
        assert self.frames[0] <= self.frames[1] and 1 <= self.steps[0] <= self.steps[1], (self.frames, self.steps)
        self.active = torch.zeros(n, dtype=torch.bool, device=dev)
        self.start = torch.zeros(n, dtype=torch.long, device=dev)
        self.dur = torch.ones(n, dtype=torch.long, device=dev)
        self.force = torch.zeros(n, 3, device=dev)
        self.torque = torch.zeros(n, 3, device=dev)
        self.on = torch.zeros(n, dtype=torch.bool, device=dev)  # wrench applied during the coming step (for tests/logs)
        self._clip_ok: torch.Tensor | None = None

    def _eligible_clips(self, lib) -> torch.Tensor:
        if self._clip_ok is None:
            ok = [not self.clip_names or any(s in c.name for s in self.clip_names) for c in lib.clips]
            if not any(ok):
                raise ValueError(f"dr push: no library clip matches {self.clip_names}")
            self._clip_ok = torch.tensor(ok, dtype=torch.bool, device=self.active.device)
        return self._clip_ok

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        ids = torch.arange(self.env.num_envs, device=self.active.device) if env_ids is None else env_ids
        m, dev = len(ids), self.active.device
        self.active[ids] = torch.rand(m, device=dev) < self.prob
        self.start[ids] = torch.randint(self.frames[0], self.frames[1] + 1, (m,), device=dev)
        self.dur[ids] = torch.randint(self.steps[0], self.steps[1] + 1, (m,), device=dev)
        self.force[ids] = (2 * torch.rand(m, 3, device=dev) - 1) * self.force_max
        self.torque[ids] = (2 * torch.rand(m, 3, device=dev) - 1) * self.torque_max
        self.on[ids] = False
        z = torch.zeros(m, 1, 3, device=dev)
        self.robot.write_external_wrench_to_sim(z, z, env_ids=ids, body_ids=self.body_ids)

    def __call__(self, env: ManagerBasedRlEnv, env_ids, **params) -> None:
        cmd = env.command_manager.get_term(params.get("command_name", "motion"))
        lib = cmd.library
        clip = lib.frame_clip[cmd.frame]
        local = cmd.frame - lib.clip_start[clip]
        on = self.active & self._eligible_clips(lib)[clip] & (local >= self.start) & (local < self.start + self.dur)
        self.on = on
        w = on[:, None].float()
        self.robot.write_external_wrench_to_sim((self.force * w)[:, None], (self.torque * w)[:, None], body_ids=self.body_ids)


class RandomVelocityImpulse:
    """Step event: periodic random instantaneous root velocity impulse for Omni-Walk V2 (``free_walk``).

    Each environment keeps a countdown timer ``steps_until_push ~ U[100, 225]`` steps (2.0..4.5 s @ 50 Hz).
    When ``push_scale > 0`` and the timer reaches 0:
      * Horizontal linear velocity impulse ``dv_xy`` at random angle ``theta ~ U[0, 2*pi)`` with
        magnitude ``U[0.25, 1.0] * dv_xy_max * push_scale`` (default ``dv_xy_max = 1.2 m/s``);
      * Body-frame 3-axis angular velocity impulse ``dw_b ~ U[-1, 1]^3 * dw_max * push_scale``
        (default ``dw_max = (1.2, 1.2, 1.5) rad/s``);
      * Written immediately via ``robot.write_root_link_velocity_to_sim`` and recorded in
        ``env._sm_push_step_mask (N,)`` so ``ReplayBuffer.window_mask(k)`` excludes pushed transitions
        while retaining all subsequent passive recovery steps for WorldModel training.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        p = cfg.params
        self.env = env
        self.robot = env.scene[p.get("entity_name", "robot")]
        n, dev = env.num_envs, env.device
        interval = p.get("interval_steps", (100, 225))
        self.interval_steps: tuple[int, int] = (int(interval[0]), int(interval[1]))
        assert 1 <= self.interval_steps[0] <= self.interval_steps[1], self.interval_steps
        self.dv_xy_max: float = max(0.0, float(p.get("dv_xy_max", 1.2)))
        dv_clamp_raw = p.get("dv_xy_clamp", None)
        self.dv_xy_clamp: float | None = None if dv_clamp_raw is None else max(0.0, float(dv_clamp_raw))
        if self.dv_xy_clamp is not None:
            self.dv_xy_max = min(self.dv_xy_max, self.dv_xy_clamp)
        dw_max_vals = [max(0.0, abs(float(x))) for x in p.get("dw_max", (1.2, 1.2, 1.5))]
        if len(dw_max_vals) != 3:
            raise ValueError(f"dw_max must have length 3, got {dw_max_vals!r}")
        dw_clamp_raw = p.get("dw_clamp", None)
        self.dw_clamp: tuple[float, float, float] | None = (
            None if dw_clamp_raw is None else tuple(max(0.0, float(x)) for x in dw_clamp_raw)
        )
        if self.dw_clamp is not None:
            if len(self.dw_clamp) != 3:
                raise ValueError(f"dw_clamp must have length 3, got {self.dw_clamp!r}")
            dw_max_vals = [min(v, c) for v, c in zip(dw_max_vals, self.dw_clamp, strict=True)]
        if self.dv_xy_clamp is not None and self.dv_xy_clamp <= 0.0:
            dw_max_vals = [0.0, 0.0, 0.0]
        self.dw_max = torch.tensor(dw_max_vals, dtype=torch.float32, device=dev).reshape(3)
        self._has_nonzero_impulse: bool = (self.dv_xy_max > 0.0) or bool(max(dw_max_vals) > 0.0)
        self.min_mag_frac: float = float(p.get("min_mag_frac", 0.25))
        self.push_scale: float = float(max(0.0, min(1.0, p.get("push_scale", 0.0))))
        self.enabled: bool = bool(p.get("enabled", True))
        self.command_name: str = str(p.get("command_name", "motion"))
        self.replan_on_push: bool = bool(p.get("replan_on_push", True))

        self.steps_until_push = self._sample_countdown(n)
        self.push_step_mask = torch.zeros(n, dtype=torch.bool, device=dev)
        env._sm_push_step_mask = self.push_step_mask
        env._sm_velocity_impulse = self

    def _sample_countdown(self, m: int) -> torch.Tensor:
        lo, hi = self.interval_steps
        return torch.randint(lo, hi + 1, (m,), dtype=torch.long, device=self.env.device)

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable velocity impulses cleanly (zeros ``push_step_mask`` when disabled)."""
        self.enabled = bool(enabled)
        if not self.enabled:
            self.push_step_mask.zero_()

    def set_push_scale(self, scale: float) -> None:
        """Set curriculum impulse scale in ``[0, 1]`` (``<= 0`` disables impulses cleanly)."""
        self.push_scale = float(max(0.0, min(1.0, scale)))
        if self.push_scale <= 0.0:
            self.push_step_mask.zero_()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        dev = self.env.device
        ids = (
            torch.arange(self.env.num_envs, device=dev, dtype=torch.long)
            if env_ids is None
            else env_ids.to(device=dev, dtype=torch.long)
        )
        if ids.numel() == 0:
            return
        self.steps_until_push[ids] = self._sample_countdown(ids.numel())
        self.push_step_mask[ids] = False

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None = None, **params) -> None:
        self.push_step_mask.zero_()
        env._sm_push_step_mask = self.push_step_mask
        if (not self.enabled) or (self.push_scale <= 0.0) or (not self._has_nonzero_impulse):
            return

        dev = env.device
        if env_ids is None:
            self.steps_until_push -= 1
            due = self.steps_until_push <= 0
        else:
            sel = env_ids.to(device=dev, dtype=torch.long)
            self.steps_until_push[sel] -= 1
            due = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
            due[sel] = self.steps_until_push[sel] <= 0

        reset_buf = getattr(env, "reset_buf", None)
        if reset_buf is not None:
            due &= ~reset_buf

        ids = due.nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() == 0:
            return

        m = ids.numel()
        s = self.push_scale
        theta = torch.rand(m, device=dev) * (2.0 * math.pi)
        mag = (self.min_mag_frac + (1.0 - self.min_mag_frac) * torch.rand(m, device=dev)) * (self.dv_xy_max * s)
        if self.dv_xy_clamp is not None:
            mag = mag.clamp(max=self.dv_xy_clamp)
        dv_xy = torch.stack([mag * torch.cos(theta), mag * torch.sin(theta)], dim=-1)  # (m, 2)
        dw_b = (2.0 * torch.rand(m, 3, device=dev) - 1.0) * (self.dw_max * s)  # (m, 3) body frame

        # Prefer reading fresh post-substep qpos/qvel (zero 1-substep staleness) when available on mjlab Entity;
        # fall back cleanly to root_link_vel_w / root_link_quat_w for lightweight mocks.
        if (
            hasattr(self.robot, "indexing")
            and hasattr(self.robot.data, "data")
            and hasattr(self.robot.data.data, "qvel")
            and hasattr(self.robot.data.data, "qpos")
        ):
            q_adr = self.robot.indexing.free_joint_q_adr
            v_adr = self.robot.indexing.free_joint_v_adr
            quat_w = self.robot.data.data.qpos[:][ids][:, q_adr[3:7]]
            qvel_root = self.robot.data.data.qvel[:][ids][:, v_adr]
            lin_w = qvel_root[:, 0:3].clone()
            ang_b = qvel_root[:, 3:6].clone()
            lin_w[:, 0:2] = lin_w[:, 0:2] + dv_xy
            ang_w = quat_apply(quat_w, ang_b + dw_b)
            v_new = torch.cat([lin_w, ang_w], dim=-1)
        else:
            v_new = self.robot.data.root_link_vel_w[ids].clone()
            quat_w = self.robot.data.root_link_quat_w[ids]
            v_new[:, 0:2] = v_new[:, 0:2] + dv_xy
            v_new[:, 3:6] = v_new[:, 3:6] + quat_apply(quat_w, dw_b)

        self.robot.write_root_link_velocity_to_sim(v_new, env_ids=ids)
        self.steps_until_push[ids] = self._sample_countdown(m)
        self.push_step_mask[ids] = True

        # Trigger synchronous 3D-LIPM DCM replanning (and DS-stop exit) if the command term supports it (Audit P1 #3).
        if (
            self.replan_on_push
            and hasattr(env, "command_manager")
            and self.command_name in env.command_manager.active_terms
        ):
            cmd = env.command_manager.get_term(self.command_name)
            replan_fn = getattr(cmd, "replan_on_push", None)
            if callable(replan_fn):
                replan_fn(ids, root_lin_vel_w=v_new[:, 0:3])


class StaggerInitialEpisodeLength:
    """One-shot step event staggering ``env.episode_length_buf`` on the first policy step (Audit §4 P2).

    Eliminates synchronous 500-step reset aliasing across vectorized envs while leaving small deterministic
    unit-test envs (``num_envs < min_envs``) untouched.
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        p = cfg.params
        self.env = env
        self.min_envs: int = int(p.get("min_envs", 8))
        self.applied: bool = False

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None and int(getattr(self.env, "common_step_counter", 0)) == 0:
            self.applied = False

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None = None, **_) -> None:
        if self.applied:
            return
        self.applied = True
        n = int(env.num_envs)
        max_len = int(getattr(env, "max_episode_length", 0))
        if n < self.min_envs or max_len <= 2:
            return
        offsets = torch.randint(0, max_len - 1, (n,), device=env.device, dtype=env.episode_length_buf.dtype)
        reset_buf = getattr(env, "reset_buf", None)
        if reset_buf is not None:
            env.episode_length_buf[:] = torch.where(reset_buf, env.episode_length_buf, offsets + 1)
        else:
            env.episode_length_buf[:] = offsets + 1


class FootstepTerminationStats:
    """Sync-free per-reason termination counter accumulator exposed on ``env._sm_term_counts`` for TB logging."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        self.env = env
        self.counts: dict[str, torch.Tensor] = {}
        env._sm_term_counts = self.counts
        env._sm_term_stats = self

    def reset_counters(self) -> None:
        for v in self.counts.values():
            v.zero_()

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        # Keep cumulative counts across auto-resets; only clear miss streak if stored on env.
        streak = getattr(self.env, "_sm_fs_td_miss_streak", None)
        if streak is not None:
            if env_ids is None:
                streak.zero_()
            else:
                streak[env_ids] = 0

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None = None, **_) -> None:
        tm = getattr(env, "termination_manager", None)
        if tm is None:
            return
        dev = env.device
        for name in getattr(tm, "active_terms", ()):
            mask = None
            with suppress(Exception):
                mask = tm.get_term(name)
            if not isinstance(mask, torch.Tensor):
                continue
            acc = self.counts.get(name)
            if acc is None:
                acc = torch.zeros((), dtype=torch.long, device=dev)
                self.counts[name] = acc
            acc.add_(mask.to(dtype=torch.long).sum())
        for key, buf_name in (("total_terminated", "reset_terminated"), ("total_timeout", "reset_time_outs")):
            buf = getattr(env, buf_name, None)
            if isinstance(buf, torch.Tensor):
                acc = self.counts.get(key)
                if acc is None:
                    acc = torch.zeros((), dtype=torch.long, device=dev)
                    self.counts[key] = acc
                acc.add_(buf.to(dtype=torch.long).sum())
