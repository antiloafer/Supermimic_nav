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
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg

from supermimic.data.replay_buffer import ReplayBuffer
from supermimic.data.step_outcome_buffer import (
    DEFAULT_STEP_OUTCOME_CAPACITY,
    DEFAULT_STEP_OUTCOME_THRESHOLDS,
    StepOutcomeAccumulator,
    StepOutcomeBatch,
    StepOutcomeBuffer,
    StepOutcomeThresholds,
    compute_step_feasible,
    sole_kinematics_from_ankles,
)
from supermimic.envs.mdp.rewards import TrackingRewardCfg
from supermimic.envs.sim_context import XI_DIM, SimContext
from supermimic.envs.state_io import STATE_DIM, StateIO
from supermimic.planner.types import G1_GRAVITY, G1_OMEGA_0, G1_RETARGET_PHI_MAX
from supermimic.world_model.state_spec import OMNI_XI_DIM

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_SIM_CTX_PARAMS = frozenset(inspect.signature(SimContext.__init__).parameters)
_REQUIRED_FOOTSTEP_PLAN_KEYS: tuple[str, ...] = ("mode", "p0_w", "p1_w", "psi1_w", "phi", "t1_dur")


def _has_footstep_plan(plan: dict[str, torch.Tensor] | None) -> bool:
    return isinstance(plan, dict) and all(k in plan for k in _REQUIRED_FOOTSTEP_PLAN_KEYS)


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
        step_outcome_cap = int(p.get("step_outcome_capacity", 0))
        record_step_outcomes = bool(p.get("record_step_outcomes", False)) or (step_outcome_cap > 0)
        self.step_outcomes: StepOutcomeBuffer | None = None
        self.step_accumulator: StepOutcomeAccumulator | None = None
        self._torque_ctrl_ids: torch.Tensor | None = None
        if self.footstep_walk and record_step_outcomes:
            from supermimic.envs.footstep_sampler import (
                compute_target_capture_point_xy as _fs_capture_point_xy,
            )

            cap = step_outcome_cap if step_outcome_cap > 0 else DEFAULT_STEP_OUTCOME_CAPACITY
            thresholds = p.get("step_outcome_thresholds", DEFAULT_STEP_OUTCOME_THRESHOLDS)
            policy_ckpt_sha = str(p.get("policy_ckpt_sha", ""))
            dt = float(p.get("step_outcome_dt", getattr(env, "step_dt", 0.02)))
            if "step_outcome_omega_0" in p:
                omega_0 = float(p["step_outcome_omega_0"])
            elif "stand_pelvis_z" in p:
                omega_0 = math.sqrt(G1_GRAVITY / max(float(p["stand_pelvis_z"]), 0.20))
            else:
                omega_0 = G1_OMEGA_0
            mid_phi_max = float(p.get("step_outcome_mid_swing_phi_max", G1_RETARGET_PHI_MAX))
            self.step_outcomes = StepOutcomeBuffer(
                cap,
                env.device,
                policy_ckpt_sha=policy_ckpt_sha,
                thresholds=thresholds,
            )
            self.step_accumulator = StepOutcomeAccumulator(
                n,
                self.step_outcomes,
                dt=dt,
                omega_0=omega_0,
                mid_swing_phi_max=mid_phi_max,
                capture_point_fn=_fs_capture_point_xy,
            )
            self._torque_ctrl_ids = self._resolve_torque_ctrl_ids(env)
        self.enabled = True

    @property
    def command(self):
        return self._env.command_manager.get_term(self.command_name)

    @property
    def action_term(self):
        return self._env.action_manager.get_term(self.action_name)

    @staticmethod
    def _resolve_torque_ctrl_ids(env: ManagerBasedRlEnv) -> torch.Tensor | None:
        sim = getattr(env, "sim", None)
        sim_data = getattr(sim, "data", None)
        sim_model = getattr(sim, "model", None)
        if getattr(sim_data, "actuator_force", None) is None or getattr(sim_model, "actuator_forcerange", None) is None:
            return None
        scene = getattr(env, "scene", None)
        if scene is None:
            return None
        try:
            robot = scene["robot"]
        except (KeyError, TypeError, AttributeError):
            return None
        indexing = getattr(robot, "indexing", None)
        ctrl_ids = getattr(indexing, "ctrl_ids", None)
        if ctrl_ids is None:
            return None
        ids = torch.as_tensor(ctrl_ids, dtype=torch.long, device=env.device).reshape(-1)
        return ids if ids.shape[0] > 0 else None

    @staticmethod
    def _get_cmd_extra_state_view(cmd) -> dict[str, torch.Tensor] | None:
        """Prefer read-only view (avoids full-batch clones); callers must copy/slice before storing."""
        state_fn = getattr(cmd, "imagination_state_view", None)
        if not callable(state_fn):
            state_fn = getattr(cmd, "imagination_state", getattr(cmd, "get_imagination_state", None))
        if not callable(state_fn):
            return None
        st = state_fn()
        return st if isinstance(st, dict) else None

    def _read_cmd_extra_state(self, cmd, ids: torch.Tensor) -> dict[str, torch.Tensor] | None:
        """Read live command ``extra_state`` sliced by ``ids``, falling back to ``self.prev_extra``."""
        prev_extra = getattr(self, "prev_extra", None)
        live = self._get_cmd_extra_state_view(cmd)
        if live is not None:
            out = {k: v[ids] for k, v in live.items()}
            if prev_extra:
                for k, v in prev_extra.items():
                    if k not in out:
                        out[k] = v[ids]
            return out if out else None
        if prev_extra:
            return {k: v[ids] for k, v in prev_extra.items()}
        return None

    def _read_torque_ratio(self, env_ids: torch.Tensor | None = None) -> torch.Tensor | None:
        """Zero-sync ``max_j(|tau_j| / tau_limit_j)`` from live ``sim.data.actuator_force`` and ``actuator_forcerange``."""
        ctrl_ids = getattr(self, "_torque_ctrl_ids", None)
        if ctrl_ids is None:
            return None
        sim = getattr(self._env, "sim", None)
        sim_data = getattr(sim, "data", None)
        sim_model = getattr(sim, "model", None)
        af_raw = getattr(sim_data, "actuator_force", None)
        fr_raw = getattr(sim_model, "actuator_forcerange", None)
        if af_raw is None or fr_raw is None:
            return None
        af = af_raw[:]
        fr = fr_raw[:]
        tau = af[:, ctrl_ids] if env_ids is None else af[env_ids][:, ctrl_ids]
        if fr.ndim == 2:
            lim = fr[ctrl_ids].abs().amax(dim=-1)
        elif fr.ndim == 3 and fr.shape[0] == 1:
            lim = fr[0, ctrl_ids].abs().amax(dim=-1)
        elif fr.ndim == 3:
            fr_sel = fr if env_ids is None else fr[env_ids]
            lim = fr_sel[:, ctrl_ids].abs().amax(dim=-1)
        else:
            return None
        lim = lim.to(device=tau.device, dtype=tau.dtype)
        ratios = torch.where(lim > 1.0e-6, tau.abs() / lim.clamp_min(1.0e-6), torch.zeros_like(tau))
        return ratios.amax(dim=-1).to(dtype=torch.float32)

    def _read_sole_kinematics(
        self,
        cmd,
        state: torch.Tensor,
        env_ids: torch.Tensor | None,
        *,
        prefer_fk: bool,
        need_vel: bool,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[torch.Tensor, torch.Tensor],
    ] | None:
        """Origin-free world sole poses and (optional) lever-arm transported linear velocities (zero sync).

        Uses FK on ``state`` when ``prefer_fk=True`` (e.g. ``record_pre_reset``, before ``sim.forward()``
        refreshes derived body kinematics) and live ``robot.data.body_link_*`` otherwise.
        """
        fk = getattr(cmd, "_fk", None)
        fk_l = getattr(cmd, "_fk_left_ankle_idx", None)
        fk_r = getattr(cmd, "_fk_right_ankle_idx", None)

        def _from_fk():
            if fk is None or fk_l is None or fk_r is None:
                return None
            qpos = state[:, :36].to(device=fk.device, dtype=fk.dtype)
            qvel = state[:, 36 : 36 + fk.nv].to(device=fk.device, dtype=fk.dtype) if (need_vel and state.shape[-1] >= 36 + fk.nv) else None
            out = fk(qpos, qvel)
            pos_l = out["pos"][:, int(fk_l), :]
            quat_l = out["quat"][:, int(fk_l), :]
            pos_r = out["pos"][:, int(fk_r), :]
            quat_r = out["quat"][:, int(fk_r), :]
            lin_l = out["lin_vel"][:, int(fk_l), :] if (need_vel and "lin_vel" in out) else None
            ang_l = out["ang_vel"][:, int(fk_l), :] if (need_vel and "ang_vel" in out) else None
            lin_r = out["lin_vel"][:, int(fk_r), :] if (need_vel and "lin_vel" in out) else None
            ang_r = out["ang_vel"][:, int(fk_r), :] if (need_vel and "ang_vel" in out) else None
            return sole_kinematics_from_ankles(pos_l, quat_l, pos_r, quat_r, lin_l, ang_l, lin_r, ang_r)

        def _from_robot():
            robot = getattr(cmd, "robot", None)
            rdata = getattr(robot, "data", None)
            pos_w = getattr(rdata, "body_link_pos_w", None)
            quat_w = getattr(rdata, "body_link_quat_w", None)
            l_idx = getattr(cmd, "left_ankle_idx", None)
            r_idx = getattr(cmd, "right_ankle_idx", None)
            if pos_w is None or quat_w is None or l_idx is None or r_idx is None:
                return None
            li, ri = int(l_idx), int(r_idx)
            origins = self.state_io.origins if env_ids is None else self.state_io.origins[env_ids]
            if env_ids is None:
                pos_l = pos_w[:, li, :] - origins
                quat_l = quat_w[:, li, :]
                pos_r = pos_w[:, ri, :] - origins
                quat_r = quat_w[:, ri, :]
            else:
                pos_sub = pos_w[env_ids]
                quat_sub = quat_w[env_ids]
                pos_l = pos_sub[:, li, :] - origins
                quat_l = quat_sub[:, li, :]
                pos_r = pos_sub[:, ri, :] - origins
                quat_r = quat_sub[:, ri, :]
            lin_l = ang_l = lin_r = ang_r = None
            if need_vel:
                lin_w = getattr(rdata, "body_link_lin_vel_w", None)
                ang_w = getattr(rdata, "body_link_ang_vel_w", None)
                if lin_w is not None:
                    if env_ids is None:
                        lin_l, lin_r = lin_w[:, li, :], lin_w[:, ri, :]
                    else:
                        lin_sub = lin_w[env_ids]
                        lin_l, lin_r = lin_sub[:, li, :], lin_sub[:, ri, :]
                    if ang_w is not None:
                        if env_ids is None:
                            ang_l, ang_r = ang_w[:, li, :], ang_w[:, ri, :]
                        else:
                            ang_sub = ang_w[env_ids]
                            ang_l, ang_r = ang_sub[:, li, :], ang_sub[:, ri, :]
            return sole_kinematics_from_ankles(pos_l, quat_l, pos_r, quat_r, lin_l, ang_l, lin_r, ang_r)

        if prefer_fk:
            res = _from_fk()
            return res if res is not None else _from_robot()
        res = _from_robot()
        return res if res is not None else _from_fk()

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
            st = self._get_cmd_extra_state_view(cmd)
            if st is not None:
                for k, v in st.items():
                    if k not in self.prev_extra:
                        self.prev_extra[k] = torch.zeros_like(v)
                    self.prev_extra[k][ids] = v[ids]

    def record_post_reset(self, env_ids: torch.Tensor) -> None:
        if not self.enabled or env_ids.numel() == 0:
            return
        # An explicit partial env.reset() has no pre-reset hook or terminal row.
        self.buffer.end_episode(env_ids[~self.ep_start[env_ids]])
        self._remember(env_ids)
        self.ep_start[env_ids] = True
        acc = getattr(self, "step_accumulator", None)
        if acc is not None:
            cmd = self.command
            if getattr(cmd, "forced_g_step", None) is not None:
                acc.clear(env_ids)
                return
            plan_all = self._get_cmd_extra_state_view(cmd)
            if not _has_footstep_plan(plan_all):
                acc.clear(env_ids)
                return
            assert plan_all is not None
            s_sub = self.prev_s[env_ids]
            kin = self._read_sole_kinematics(cmd, s_sub, env_ids, prefer_fk=False, need_vel=True)
            if kin is None:
                acc.clear(env_ids)
                return
            sole_poses, sole_vels = kin
            plan_sub = {k: v[env_ids] for k, v in plan_all.items()}
            fc = getattr(self._env, "_sm_foot_contacts", None)
            src_raw = getattr(cmd, "collect_step_source", None)
            step_source_sub = (
                {k: (None if v is None else v[env_ids]) for k, v in src_raw.items()}
                if isinstance(src_raw, dict)
                else None
            )
            acc.reset(
                env_ids,
                s_sub,
                plan_sub,
                sole_poses=sole_poses,
                sole_vels=sole_vels,
                xi=self.prev_xi[env_ids],
                foot_contacts=None if fc is None else fc[env_ids],
                step_source=step_source_sub,
            )

    def _write_rows(self, ids: torch.Tensor, done: torch.Tensor) -> None:
        env = self._env
        omni_kw = {}
        if self._use_vel_ctx:
            omni_kw = {
                "ema_vel_err": self.prev_ema_vel_err[ids],
                "cmd_raw": self.prev_cmd_raw[ids],
                "c_cmd": self.prev_c_cmd[ids] if self.omni_walk else None,
                "ref_root_pos": self.prev_ref_root_pos[ids],
                "ref_root_quat": self.prev_ref_root_quat[ids],
                "extra_state": {k: v[ids] for k, v in self.prev_extra.items()} if self.prev_extra else None,
            }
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
        extra_term: dict[str, torch.Tensor] | None = None
        if self.free_walk:
            omni_term_kw["support_diff"] = env._sm_free_walk_reward_tracker.support_diff[env_ids]
        if self._use_vel_ctx:
            ema = getattr(cmd, "ema_vel_err", None)
            prev_ema = getattr(self, "prev_ema_vel_err", None)
            if ema is not None:
                omni_term_kw["ema_vel_err"] = ema[env_ids]
            elif prev_ema is not None:
                omni_term_kw["ema_vel_err"] = prev_ema[env_ids]
            c_raw = (
                getattr(cmd, "cmd_vel", getattr(cmd, "cmd_raw", None))
                if self.free_walk
                else getattr(cmd, "cmd_raw", getattr(cmd, "cmd_vel", None))
            )
            prev_c_raw = getattr(self, "prev_cmd_raw", None)
            if c_raw is not None:
                omni_term_kw["cmd_raw"] = c_raw[env_ids]
            elif prev_c_raw is not None:
                omni_term_kw["cmd_raw"] = prev_c_raw[env_ids]
            if self.omni_walk:
                c_cmd = getattr(cmd, "c_cmd", None)
                prev_c_cmd = getattr(self, "prev_c_cmd", None)
                if c_cmd is not None:
                    omni_term_kw["c_cmd"] = c_cmd[env_ids]
                elif prev_c_cmd is not None:
                    omni_term_kw["c_cmd"] = prev_c_cmd[env_ids]
            rp = getattr(cmd, "root_pos_w", None)
            rq = getattr(cmd, "root_quat_w", None)
            if rp is not None and rq is not None:
                omni_term_kw["ref_root_pos"] = rp[env_ids] - self.state_io.origins[env_ids]
                omni_term_kw["ref_root_quat"] = rq[env_ids]
            extra_term = self._read_cmd_extra_state(cmd, env_ids)
            omni_term_kw["extra_state"] = extra_term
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
        acc = getattr(self, "step_accumulator", None)
        if acc is not None:
            if getattr(cmd, "forced_g_step", None) is not None:
                acc.clear(env_ids)
                return
            kin = self._read_sole_kinematics(cmd, s_next, env_ids, prefer_fk=True, need_vel=False)
            if kin is None:
                acc.clear(env_ids)
                return
            sole_poses, _ = kin
            push_mask = getattr(env, "_sm_push_step_mask", None)
            pushed_sub = push_mask[env_ids] if push_mask is not None else None
            plan_live = extra_term if _has_footstep_plan(extra_term) else None
            acc.pre_reset(
                env_ids,
                s_next,
                env.reset_terminated[env_ids],
                sole_poses=sole_poses,
                plan_live=plan_live,
                foot_contacts=contacts_next,
                pushed=pushed_sub,
                torque_ratio=self._read_torque_ratio(env_ids),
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
        acc = getattr(self, "step_accumulator", None)
        if acc is not None:
            cmd = self.command
            if getattr(cmd, "forced_g_step", None) is not None:
                acc.clear(ids)
                return
            plan_all = self._get_cmd_extra_state_view(cmd)
            if not _has_footstep_plan(plan_all):
                acc.clear(ids)
                return
            assert plan_all is not None
            kin = self._read_sole_kinematics(cmd, self.prev_s, None, prefer_fk=False, need_vel=True)
            if kin is None:
                acc.clear(ids)
                return
            sole_poses, sole_vels = kin
            fc = getattr(env, "_sm_foot_contacts", None)
            push_mask = getattr(env, "_sm_push_step_mask", None)
            src_raw = getattr(cmd, "collect_step_source", None)
            step_source = src_raw if isinstance(src_raw, dict) else None
            acc.step(
                self.prev_s,
                plan_all,
                sole_poses=sole_poses,
                sole_vels=sole_vels,
                survive_mask=mask,
                xi=self.prev_xi,
                foot_contacts=fc,
                pushed=push_mask,
                torque_ratio=self._read_torque_ratio(None),
                step_source=step_source,
            )


@dataclass
class ReplayRecorderCfg(RecorderTermCfg):
    func: type = ReplayRecorder
    params: dict = field(default_factory=lambda: {"capacity": 1000, "foot_geom_regex": r"^(left|right)_foot[1-7]_collision$"})


__all__ = [
    "DEFAULT_STEP_OUTCOME_THRESHOLDS",
    "ReplayRecorder",
    "ReplayRecorderCfg",
    "StepOutcomeAccumulator",
    "StepOutcomeBatch",
    "StepOutcomeBuffer",
    "StepOutcomeThresholds",
    "compute_step_feasible",
]
