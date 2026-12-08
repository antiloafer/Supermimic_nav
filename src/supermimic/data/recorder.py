"""mjlab RecorderTerm that streams simulator transitions into a ReplayBuffer.

Hook usage (see ``mjlab/managers/recorder_manager.py``):

* ``record_post_reset(ids)``  fresh episode start: remember s_0, xi, target frame (+ omni command state).
* ``record_post_step()``      for envs that did not reset: write row (s_t, a_t, a_exec, xi, r, ...),
                              then remember s_{t+1} as the next row's state.
* ``record_pre_reset(ids)``   terminal step: write the last transition row plus a *terminal* row
                              holding s_{T+1} with its termination label; qpos/qvel are final here
                              even though derived kinematics are one substep stale.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg

from supermimic.data.replay_buffer import ReplayBuffer
from supermimic.envs.mdp.rewards import TrackingRewardCfg
from supermimic.envs.sim_context import XI_DIM, SimContext
from supermimic.envs.state_io import STATE_DIM, StateIO
from supermimic.world_model.state_spec import OMNI_XI_DIM

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_SIM_CTX_PARAMS = frozenset(inspect.signature(SimContext.__init__).parameters)


class ReplayRecorder(RecorderTerm):
    def __init__(self, cfg: ReplayRecorderCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self.omni_walk = bool(p.get("omni_walk", False))
        self.free_walk = bool(p.get("free_walk", False))
        self.footstep_walk = bool(p.get("footstep_walk", False))
        self._use_vel_ctx = self.omni_walk or self.free_walk or self.footstep_walk
        self.state_io = StateIO(env)
        ctx_kw = {"omni_walk": True} if (self._use_vel_ctx and "omni_walk" in _SIM_CTX_PARAMS) else {}
        self.ctx = SimContext(env, p["foot_geom_regex"], p.get("com_body_name", "torso_link"), **ctx_kw)
        self.command_name = p.get("command_name", "motion")
        self.action_name = p.get("action_name", "joint_pos")
        n = env.num_envs
        xi_dim = int(getattr(self.ctx, "xi_dim", getattr(self.ctx, "dim", OMNI_XI_DIM if self._use_vel_ctx else XI_DIM)))
        self.buffer = ReplayBuffer(
            n,
            int(p["capacity"]),
            STATE_DIM,
            29,
            xi_dim,
            env.device,
            omni_walk=self.omni_walk,
            free_walk=self.free_walk,
            footstep_walk=self.footstep_walk,
            support_lag_steps=p.get("support_lag_steps", TrackingRewardCfg.free_support_lag_steps),
        )
        self.prev_s = torch.zeros(n, STATE_DIM, device=env.device)
        self.prev_xi = torch.zeros(n, xi_dim, device=env.device)
        self.prev_frame = torch.zeros(n, dtype=torch.long, device=env.device)
        self.prev_clip = torch.zeros(n, dtype=torch.long, device=env.device)
        self.ep_start = torch.ones(n, dtype=torch.bool, device=env.device)
        self.prev_contacts: torch.Tensor | None = None
        if self.free_walk:
            self.prev_support_diff = torch.zeros(n, device=env.device)
        if self._use_vel_ctx:
            self.prev_ema_vel_err = torch.zeros(n, 3, device=env.device)
            self.prev_cmd_raw = torch.zeros(n, 3, device=env.device)
            self.prev_c_cmd = torch.zeros(n, 12, device=env.device)
            self.prev_ref_root_pos = torch.zeros(n, 3, device=env.device)
            self.prev_ref_root_quat = torch.zeros(n, 4, device=env.device)
            self.prev_ref_root_quat[:, 0] = 1.0
            self.prev_extra: dict[str, torch.Tensor] = {}
        self.enabled = True

    @property
    def command(self):
        return self._env.command_manager.get_term(self.command_name)

    @property
    def action_term(self):
        return self._env.action_manager.get_term(self.action_name)

    def _read_cmd_frame_clip(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cmd = self.command
        frame_all = getattr(cmd, "frame", None)
        if frame_all is None:
            z = torch.zeros(ids.numel(), dtype=torch.long, device=self._env.device)
            return z, z
        fr = frame_all[ids]
        lib = getattr(cmd, "library", None)
        cl = lib.frame_clip[fr] if (lib is not None and hasattr(lib, "frame_clip")) else torch.zeros_like(fr)
        return fr, cl

    def _remember(self, ids: torch.Tensor) -> None:
        cmd = self.command
        self.prev_s[ids] = self.state_io.read()[ids]
        self.prev_xi[ids] = self.ctx.read()[ids]
        fr, cl = self._read_cmd_frame_clip(ids)
        self.prev_frame[ids] = fr
        self.prev_clip[ids] = cl
        fc = getattr(self._env, "_sm_foot_contacts", None)
        if fc is not None:
            prev_c = getattr(self, "prev_contacts", None)
            if prev_c is None:
                prev_c = torch.zeros(self.prev_s.shape[0], fc.shape[-1], dtype=self.prev_s.dtype, device=self.prev_s.device)
                self.prev_contacts = prev_c
            prev_c[ids] = fc[ids].to(device=prev_c.device, dtype=prev_c.dtype)
        if self.free_walk:
            # Store the support measured by RewardManager for this reached state.
            # The command may already have been resampled by the post-step hook.
            tracker = getattr(self._env, "_sm_free_walk_reward_tracker", None)
            self.prev_support_diff[ids] = tracker.support_diff[ids] if tracker is not None else 0.0
        if self._use_vel_ctx:
            ema = getattr(cmd, "ema_vel_err", None)
            if ema is not None:
                self.prev_ema_vel_err[ids] = ema[ids]
            c_raw = (
                getattr(cmd, "cmd_vel", getattr(cmd, "cmd_raw", None))
                if self.free_walk
                else getattr(cmd, "cmd_raw", getattr(cmd, "cmd_vel", None))
            )
            if c_raw is not None:
                self.prev_cmd_raw[ids] = c_raw[ids]
            c_cmd = getattr(cmd, "c_cmd", None)
            if c_cmd is not None:
                self.prev_c_cmd[ids] = c_cmd[ids]
            rp = getattr(cmd, "root_pos_w", None)
            rq = getattr(cmd, "root_quat_w", None)
            if rp is not None and rq is not None:
                self.prev_ref_root_pos[ids] = rp[ids] - self.state_io.origins[ids]
                self.prev_ref_root_quat[ids] = rq[ids]
            # Prefer read-only view (avoids full-batch clones); rows are copied immediately into prev_extra[k][ids].
            state_fn = getattr(cmd, "imagination_state_view", None)
            if not callable(state_fn):
                state_fn = getattr(cmd, "imagination_state", getattr(cmd, "get_imagination_state", None))
            if callable(state_fn):
                st = state_fn()
                for k, v in st.items():
                    if k not in self.prev_extra:
                        self.prev_extra[k] = torch.zeros_like(v)
                    self.prev_extra[k][ids] = v[ids]

    def record_post_reset(self, env_ids: torch.Tensor) -> None:
        if not self.enabled:
            return
        # An explicit partial env.reset() has no pre-reset hook or terminal row.
        self.buffer.end_episode(env_ids[~self.ep_start[env_ids]])
        self._remember(env_ids)
        self.ep_start[env_ids] = True

    def _write_rows(self, ids: torch.Tensor, done: torch.Tensor) -> None:
        env = self._env
        omni_kw = {}
        if self._use_vel_ctx:
            omni_kw = dict(
                ema_vel_err=self.prev_ema_vel_err[ids],
                cmd_raw=self.prev_cmd_raw[ids],
                c_cmd=self.prev_c_cmd[ids] if self.omni_walk else None,
                ref_root_pos=self.prev_ref_root_pos[ids],
                ref_root_quat=self.prev_ref_root_quat[ids],
                extra_state={k: v[ids] for k, v in self.prev_extra.items()} if self.prev_extra else None,
            )
        push_mask = getattr(env, "_sm_push_step_mask", None)
        pushed = push_mask[ids] if push_mask is not None else None
        prev_c = getattr(self, "prev_contacts", None)
        contacts = prev_c[ids] if prev_c is not None else None
        self.buffer.add(
            ids,
            s=self.prev_s[ids],
            a=env.action_manager.action[ids],
            a_exec=self.action_term.executed_raw[ids],
            xi=self.prev_xi[ids],
            r=env.reward_buf[ids],
            done=done,
            frame=self.prev_frame[ids],
            clip=self.prev_clip[ids],
            terminal=torch.zeros_like(done, dtype=torch.bool),
            ep_start=self.ep_start[ids],
            pushed=pushed,
            support_diff=self.prev_support_diff[ids] if self.free_walk else None,
            contacts=contacts,
            **omni_kw,
        )
        self.ep_start[ids] = False

    def _read_base_terminated(self, env_ids: torch.Tensor, terminated: torch.Tensor) -> torch.Tensor | None:
        """Pure ``(root_height | root_tilt)`` label for ``TerminationHead`` supervision in ``footstep_walk``."""
        if not self.footstep_walk:
            return None
        tm = getattr(self._env, "termination_manager", None)
        if tm is None or not callable(getattr(tm, "get_term", None)):
            return None
        active = tuple(getattr(tm, "active_terms", ()))
        base_names = tuple(nm for nm in ("root_height", "root_tilt") if nm in active)
        if not base_names:
            return None
        base = torch.zeros(env_ids.numel(), dtype=torch.bool, device=terminated.device)
        for nm in base_names:
            term_val = tm.get_term(nm)
            if term_val is not None:
                base = base | term_val[env_ids].to(device=terminated.device, dtype=torch.bool)
        return (base & (terminated > 0.5)).to(dtype=terminated.dtype)

    def record_pre_reset(self, env_ids: torch.Tensor) -> None:
        if not self.enabled or env_ids.numel() == 0:
            return
        env = self._env
        terminated = env.reset_terminated[env_ids].float()
        term_base = self._read_base_terminated(env_ids, terminated)
        # Row T holds the *surviving* pre-terminal state s_T; ReplayBuffer.sample_windows
        # indexes done[1:] as the termination label of target states s_{t+1..t+k}, so only
        # the terminal row s_{T+1} below carries terminated (fixes 66.7% / 100% push FP).
        self._write_rows(env_ids, torch.zeros_like(terminated))
        # Terminal row: the state reached by the last action (no transition out of it).
        cmd = self.command
        s_next = self.state_io.read()[env_ids]
        zeros_a = torch.zeros(env_ids.numel(), 29, device=env.device)
        fr, cl = self._read_cmd_frame_clip(env_ids)
        omni_term_kw = {}
        if self.free_walk:
            omni_term_kw["support_diff"] = env._sm_free_walk_reward_tracker.support_diff[env_ids]
        if self._use_vel_ctx:
            rp = getattr(cmd, "root_pos_w", None)
            rq = getattr(cmd, "root_quat_w", None)
            if rp is not None and rq is not None:
                omni_term_kw["ref_root_pos"] = rp[env_ids] - self.state_io.origins[env_ids]
                omni_term_kw["ref_root_quat"] = rq[env_ids]
        fc_next = getattr(env, "_sm_foot_contacts", None)
        contacts_next = fc_next[env_ids] if fc_next is not None else None
        self.buffer.add(
            env_ids,
            s=s_next,
            a=zeros_a,
            a_exec=zeros_a,
            xi=self.prev_xi[env_ids],
            r=torch.zeros(env_ids.numel(), device=env.device),
            done=terminated,
            frame=fr,
            clip=cl,
            terminal=torch.ones(env_ids.numel(), dtype=torch.bool, device=env.device),
            ep_start=torch.zeros(env_ids.numel(), dtype=torch.bool, device=env.device),
            pushed=None,
            contacts=contacts_next,
            term_base=term_base,
            **omni_term_kw,
        )

    def record_post_step(self) -> None:
        if not self.enabled:
            return
        env = self._env
        mask = ~env.reset_buf
        ids = mask.nonzero().squeeze(-1)
        if ids.numel() == 0:
            return
        self._write_rows(ids, torch.zeros(ids.numel(), device=env.device))
        self._remember(ids)


@dataclass
class ReplayRecorderCfg(RecorderTermCfg):
    func: type = ReplayRecorder
    params: dict = field(default_factory=lambda: {"capacity": 1000, "foot_geom_regex": r"^(left|right)_foot[1-7]_collision$"})
