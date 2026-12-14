"""GPU ring replay buffer laid out as [env, time].

Each row holds the state ``s_t`` at the start of a control step together with the
transition that followed it: clean action ``a_t``, executed action ``a_exec_t``, sim
context ``xi_t``, reward ``r_{t+1}``, the target frame/clip of that step and bookkeeping
flags. When an episode ends an extra *terminal* row is written that holds ``s_{T+1}``
(no transition out of it) and the termination label of that state, so k-step windows
can use it as their last target state and the termination head gets positive labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class WindowBatch:
    states: torch.Tensor  # (k+1, n, S)
    a_exec: torch.Tensor  # (k, n, A)
    a_clean: torch.Tensor  # (k, n, A)
    xi: torch.Tensor  # (n, X) context at the window start (constant inside an episode unless spatial patches)
    reward: torch.Tensor  # (k, n)
    done: torch.Tensor  # (k, n) termination label of states 1..k
    frame: torch.Tensor  # (k, n) target frame of each transition
    a_exec_prev: torch.Tensor | None = None  # (n, A) executed action preceding states[0] (0 at ep_start)
    xi_seq: torch.Tensor | None = None  # (k, n, X) per-step context when omni_walk=True
    ref_root_pos: torch.Tensor | None = None  # (k, n, 3) logged reference root pos when omni_walk=True
    ref_root_quat: torch.Tensor | None = None  # (k, n, 4) logged reference root quat when omni_walk=True
    contacts: torch.Tensor | None = None  # (k, n, 2) optional foot contact labels [c_L, c_R] of states 1..k
    term_base: torch.Tensor | None = None  # (k, n) optional pure (root_height | root_tilt) label of states 1..k
    extra_state: dict[str, torch.Tensor] | None = None  # (k+1, n, ...) optional per-row extra_state aligned with states


@dataclass
class StartBatch:
    state: torch.Tensor  # (n, S)
    xi: torch.Tensor  # (n, X)
    frame: torch.Tensor  # (n,) current target frame
    prev_action: torch.Tensor  # (n, A) clean action of the previous step (0 at episode start)
    hist_states: torch.Tensor  # (hist, n, S) states s_{t-hist+1..t} (backfilled at episode start)
    hist_actions: torch.Tensor  # (hist, n, A) clean actions a_{t-hist..t-1} aligned with hist_states' obs
    prev_prev_action: torch.Tensor | None = None  # (n, A) clean action a_{t-2} (0 at episode start)
    ema_vel_err: torch.Tensor | None = None  # (n, 3) causal EMA velocity error at step t
    cmd_raw: torch.Tensor | None = None  # (n, 3) raw target velocity command (vx, vy, wz)
    c_cmd: torch.Tensor | None = None  # (n, 12) causal command vector at step t
    synth_state: dict[str, torch.Tensor] | None = None  # optional synthesizer / filter state for rollout_horizon
    support_history: torch.Tensor | None = None  # (lag, n) d[t-lag+1..t], zero for unavailable rows


class ReplayBuffer:
    def __init__(
        self,
        num_envs: int,
        capacity: int,
        state_dim: int,
        act_dim: int,
        xi_dim: int,
        device,
        omni_walk: bool = False,
        free_walk: bool = False,
        footstep_walk: bool = False,
        support_lag_steps: int = 15,
    ):
        self.E, self.T = num_envs, capacity
        self.device = torch.device(device)
        self.free_walk = bool(free_walk)
        self.footstep_walk = bool(footstep_walk)
        self.omni_walk = bool(omni_walk or free_walk or footstep_walk or xi_dim == 41)
        E, T = num_envs, capacity
        f = lambda *shape: torch.zeros(E, T, *shape, device=self.device)
        self.s = f(state_dim)
        self.a = f(act_dim)
        self.a_exec = f(act_dim)
        self.xi = f(xi_dim)
        self.r = f()
        self.done = f()
        self.frame = torch.zeros(E, T, dtype=torch.long, device=self.device)
        self.clip = torch.zeros(E, T, dtype=torch.long, device=self.device)
        self.ep_id = torch.full((E, T), -1, dtype=torch.long, device=self.device)
        self.terminal = torch.zeros(E, T, dtype=torch.bool, device=self.device)
        self.ep_start = torch.zeros(E, T, dtype=torch.bool, device=self.device)
        self.valid = torch.zeros(E, T, dtype=torch.bool, device=self.device)
        self.pushed = torch.zeros(E, T, dtype=torch.bool, device=self.device)
        self.ptr = torch.zeros(E, dtype=torch.long, device=self.device)
        self.ep_counter = torch.zeros(E, dtype=torch.long, device=self.device)
        self.total_rows = 0
        self._window_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.pending_checks: list[dict] | None = None
        self._env_ar = torch.arange(E, device=self.device)
        self._has_ref_root = False
        self.contacts: torch.Tensor | None = None
        self.term_base: torch.Tensor | None = None
        self.extra_state: dict[str, torch.Tensor] = {}
        if self.free_walk:
            if support_lag_steps < 1:
                raise ValueError("support_lag_steps must be at least one control step")
            self.support_lag_steps = support_lag_steps
            self.support_diff = f()
        if self.omni_walk:
            self.ema_vel_err = f(3)
            self.cmd_raw = f(3)
            self.c_cmd = f(12)
            self.ref_root_pos = f(3)
            self.ref_root_quat = f(4)
            self.ref_root_quat[..., 0] = 1.0

    # ------------------------------------------------------------------ writes

    @torch.no_grad()
    def add(
        self,
        env_ids,
        s,
        a,
        a_exec,
        xi,
        r,
        done,
        frame,
        clip,
        terminal,
        ep_start,
        *,
        ema_vel_err: torch.Tensor | None = None,
        cmd_raw: torch.Tensor | None = None,
        c_cmd: torch.Tensor | None = None,
        ref_root_pos: torch.Tensor | None = None,
        ref_root_quat: torch.Tensor | None = None,
        extra_state: dict[str, torch.Tensor] | None = None,
        pushed: torch.Tensor | None = None,
        support_diff: torch.Tensor | None = None,
        contacts: torch.Tensor | None = None,
        term_base: torch.Tensor | None = None,
    ) -> None:
        self._window_cache.clear()
        if self.pending_checks is not None:
            # Include terminal rows that will already have been reset by env.step().
            self.pending_checks.append({"state": s, "action": a_exec, "reward": r, "xi": xi, "plan": extra_state})
        p = self.ptr[env_ids]
        self.s[env_ids, p] = s
        self.a[env_ids, p] = a
        self.a_exec[env_ids, p] = a_exec
        self.xi[env_ids, p] = xi
        self.r[env_ids, p] = r
        self.done[env_ids, p] = done
        self.frame[env_ids, p] = frame
        self.clip[env_ids, p] = clip
        self.ep_id[env_ids, p] = self.ep_counter[env_ids]
        self.terminal[env_ids, p] = terminal
        self.ep_start[env_ids, p] = ep_start
        self.valid[env_ids, p] = True
        if self.free_walk:
            self.support_diff[env_ids, p] = support_diff if support_diff is not None else 0.0
        if pushed is not None:
            self.pushed[env_ids, p] = pushed.to(device=self.device, dtype=torch.bool)
        else:
            self.pushed[env_ids, p] = False
        if contacts is not None:
            if self.contacts is None:
                self.contacts = torch.zeros(self.E, self.T, contacts.shape[-1], dtype=self.s.dtype, device=self.device)
            self.contacts[env_ids, p] = contacts.to(device=self.device, dtype=self.contacts.dtype)
        elif self.contacts is not None:
            self.contacts[env_ids, p] = 0.0
        if term_base is not None:
            if self.term_base is None:
                self.term_base = self.done.clone()
            self.term_base[env_ids, p] = term_base.to(device=self.device, dtype=self.term_base.dtype)
        elif self.term_base is not None:
            self.term_base[env_ids, p] = done
        if self.omni_walk:
            if ema_vel_err is not None:
                self.ema_vel_err[env_ids, p] = ema_vel_err
            if cmd_raw is not None:
                self.cmd_raw[env_ids, p] = cmd_raw
            if c_cmd is not None:
                self.c_cmd[env_ids, p] = c_cmd
            if ref_root_pos is not None and ref_root_quat is not None:
                self.ref_root_pos[env_ids, p] = ref_root_pos
                self.ref_root_quat[env_ids, p] = ref_root_quat
                self._has_ref_root = True
            if extra_state:
                for k, v in extra_state.items():
                    if k not in self.extra_state:
                        self.extra_state[k] = torch.zeros(self.E, self.T, *v.shape[1:], dtype=v.dtype, device=self.device)
                    buf_k = self.extra_state[k]
                    buf_k[env_ids, p] = v.to(device=self.device, dtype=buf_k.dtype)
                if len(extra_state) < len(self.extra_state):
                    for k, buf_k in self.extra_state.items():
                        if k not in extra_state:
                            buf_k[env_ids, p] = buf_k.new_zeros(())
            elif self.extra_state:
                for buf_k in self.extra_state.values():
                    buf_k[env_ids, p] = buf_k.new_zeros(())
        self.ptr[env_ids] = (p + 1) % self.T
        self.total_rows += int(env_ids.numel())

    @torch.no_grad()
    def end_episode(self, env_ids) -> None:
        self.ep_counter[env_ids] += 1

    @property
    def size(self) -> int:
        return int(self.valid.sum().item())

    # ------------------------------------------------------------------ sampling helpers

    def _rolled(self, x: torch.Tensor, j: int) -> torch.Tensor:
        """x[:, (t + j) % T] for every t."""
        return torch.roll(x, shifts=-j, dims=1) if j else x

    @torch.no_grad()
    def window_mask(self, k: int) -> torch.Tensor:
        """(E,T) True where rows t..t+k are valid, same episode, t..t+k-1 are non-terminal, and no transition was pushed."""
        ok = self.valid & ~self.terminal
        ep0 = self.ep_id
        for j in range(1, k + 1):
            v = self._rolled(self.valid, j) & (self._rolled(ep0, j) == ep0)
            if j < k:
                v &= ~self._rolled(self.terminal, j)
            ok &= v
        for j in range(k):
            ok &= ~self._rolled(self.pushed, j)
        t = torch.arange(self.T, device=self.device)[None, :]
        dist_to_ptr = (self.ptr[:, None] - t - 1) % self.T  # rows strictly before ptr: 0 = newest
        ok &= dist_to_ptr >= k
        return ok

    @torch.no_grad()
    def window_stats(self, k: int) -> torch.Tensor:
        """Number of eligible starts and occupied rows. Reuse the mask until the next write."""
        if k not in self._window_cache:
            mask = self.window_mask(k)
            self._window_cache[k] = (mask, torch.stack([mask.sum(), self.valid.sum()]))
        return self._window_cache[k][1]

    @torch.no_grad()
    def _sample_from_mask(self, mask: torch.Tensor, n: int, *, count=None) -> tuple[torch.Tensor, torch.Tensor]:
        flat = mask.reshape(-1)
        if int(flat.sum() if count is None else count) == 0:
            raise RuntimeError("replay buffer has no sampleable rows yet")
        idx = torch.multinomial(flat.float(), n, replacement=True)
        return idx // self.T, idx % self.T

    @torch.no_grad()
    def sample_windows(self, n: int, k: int, *, include_extra_state: bool = False) -> WindowBatch:
        if k in self._window_cache:
            mask, counts = self._window_cache[k]
            e, t = self._sample_from_mask(mask, n, count=counts[0])
        else:
            e, t = self._sample_from_mask(self.window_mask(k), n)
        offs = torch.arange(k + 1, device=self.device)
        tt = (t[None, :] + offs[:, None]) % self.T  # (k+1, n)
        ee = e[None, :].expand(k + 1, n)
        tprev = (t - 1) % self.T
        prev_ok = (
            (self.ep_id[e, tprev] == self.ep_id[e, t])
            & self.valid[e, tprev]
            & ~self.ep_start[e, t]
            & (t != self.ptr[e])
        )
        a_exec_prev = torch.where(prev_ok[..., None], self.a_exec[e, tprev], torch.zeros_like(self.a_exec[e, tprev]))
        extra_state = (
            {key: val[ee, tt] for key, val in self.extra_state.items()}
            if (include_extra_state and self.omni_walk and self.extra_state)
            else None
        )
        return WindowBatch(
            states=self.s[ee, tt],
            a_exec=self.a_exec[ee[:-1], tt[:-1]],
            a_clean=self.a[ee[:-1], tt[:-1]],
            xi=self.xi[e, t],
            reward=self.r[ee[:-1], tt[:-1]],
            done=self.done[ee[1:], tt[1:]],
            frame=self.frame[ee[:-1], tt[:-1]],
            a_exec_prev=a_exec_prev,
            xi_seq=self.xi[ee[:-1], tt[:-1]] if self.omni_walk else None,
            ref_root_pos=self.ref_root_pos[ee[:-1], tt[:-1]] if (self.omni_walk and self._has_ref_root) else None,
            ref_root_quat=self.ref_root_quat[ee[:-1], tt[:-1]] if (self.omni_walk and self._has_ref_root) else None,
            contacts=self.contacts[ee[1:], tt[1:]] if self.contacts is not None else None,
            term_base=self.term_base[ee[1:], tt[1:]] if self.term_base is not None else None,
            extra_state=extra_state,
        )

    @torch.no_grad()
    def sample_starts(self, n: int, hist: int) -> StartBatch:
        mask = self.valid & ~self.terminal
        t_idx = torch.arange(self.T, device=self.device)[None, :]
        dist_to_ptr = (self.ptr[:, None] - t_idx - 1) % self.T
        mask &= dist_to_ptr < self.T - hist - 1  # keep history rows from being overwritten underneath
        e, t = self._sample_from_mask(mask, n)
        offs = torch.arange(hist, device=self.device) - (hist - 1)  # -(hist-1) .. 0
        tt = (t[None, :] + offs[:, None]) % self.T  # (hist, n)
        ee = e[None, :].expand(hist, n)
        same_ep = (self.ep_id[ee, tt] == self.ep_id[e, t][None, :]) & self.valid[ee, tt]
        # Backfill: for rows outside the episode, use the first in-episode row of the window.
        first_ok = same_ep.float().argmax(dim=0)  # first True index per column (same_ep[-1] is always True)
        tt_fixed = torch.where(same_ep, tt, tt[first_ok, torch.arange(n, device=self.device)][None, :].expand(hist, n))
        hist_states = self.s[ee, tt_fixed]
        # Actions preceding each history state: a at row-1 if same episode else 0.
        tprev = (tt_fixed - 1) % self.T
        prev_ok = (self.ep_id[ee, tprev] == self.ep_id[e, t][None, :]) & self.valid[ee, tprev] & ~self.ep_start[ee, tt_fixed]
        hist_actions = torch.where(prev_ok[..., None], self.a[ee, tprev], torch.zeros_like(self.a[ee, tprev]))
        prev_prev_action = hist_actions[-2] if hist >= 2 else torch.zeros_like(hist_actions[-1])
        support_history = None
        if self.free_walk:
            back = torch.arange(self.support_lag_steps - 1, -1, -1, device=self.device)[:, None]
            slots = (t - back) % self.T
            # Across the write pointer, even matching episode IDs can refer to future states.
            available = (back + dist_to_ptr[e, t] < self.T) & self.valid[e, slots]
            available &= self.ep_id[e, slots] == self.ep_id[e, t]
            support_history = torch.where(available, self.support_diff[e, slots], 0.0)
        return StartBatch(
            state=self.s[e, t],
            xi=self.xi[e, t],
            frame=self.frame[e, t],
            prev_action=hist_actions[-1],
            hist_states=hist_states,
            hist_actions=hist_actions,
            prev_prev_action=prev_prev_action,
            ema_vel_err=self.ema_vel_err[e, t] if self.omni_walk else None,
            cmd_raw=self.cmd_raw[e, t] if self.omni_walk else None,
            c_cmd=self.c_cmd[e, t] if self.omni_walk else None,
            synth_state=({k: v[e, t] for k, v in self.extra_state.items()} if (self.omni_walk and self.extra_state) else None),
            support_history=support_history,
        )
