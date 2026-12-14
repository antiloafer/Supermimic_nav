"""World model: learned dynamics + learned termination head + analytic observation/reward heads."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from supermimic.kinematics.rotations import quat_apply, quat_normalize
from supermimic.world_model.dynamics import MLP, DynamicsMLP
from supermimic.world_model.heads import AnalyticHeads, ReferenceFrame
from supermimic.world_model.state_spec import OMNI_XI_DIM, StateSpec, StateSpecCfg

_SOLE_CENTER_OFFSET: tuple[float, float, float] = (0.04, 0.0, -0.035)


@dataclass
class WorldModelCfg:
    hidden: tuple[int, ...] = (2048, 2048, 2048)
    term_hidden: tuple[int, ...] = (64, 64)
    state_spec: StateSpecCfg = field(default_factory=StateSpecCfg)
    term_loss_weight: float = 1.0
    height_threshold: float = 0.25
    tilt_threshold: float = 0.8
    omni_walk: bool = False
    # Differentiable FK foot kinematics loss & learned foot contact head (disabled by default for legacy modes).
    fk_foot_loss_weight: float = 0.0
    fk_foot_pos_scale: float = 0.02
    fk_foot_vel_scale: float = 0.50
    fk_foot_yaw_scale: float = 0.15
    use_contact_head: bool = False
    contact_loss_weight: float = 0.0
    contact_hidden: tuple[int, ...] = (64, 64)

    def __post_init__(self) -> None:
        if self.omni_walk:
            self.state_spec.omni_walk = True
            self.state_spec.__post_init__()


class TerminationHead(nn.Module):
    """P(terminal | state, reference). Input: analytic termination features and their magnitudes."""

    def __init__(self, hidden=(64, 64), height_thr: float = 0.25, tilt_thr: float = 0.8):
        super().__init__()
        self.mlp = MLP(4, tuple(hidden), 1)
        self.register_buffer("scale", torch.tensor([1.0 / height_thr, 1.0 / tilt_thr]))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats (…, 2) = [height error, tilt error] -> logits (…,)"""
        x = feats * self.scale
        return self.mlp(torch.cat([x, x.abs()], dim=-1)).squeeze(-1)


class FootContactHead(nn.Module):
    """P(foot_contact | s_next) -> logits (…, 2) for [left, right] foot.

    Takes normalized canonical state features (71) plus sole vertical height and velocity
    ``[z_L, z_R, vz_L, vz_R]`` (4) = 75-D.
    """

    def __init__(self, hidden: tuple[int, ...] = (64, 64), z_scale: float = 0.05, vz_scale: float = 0.50):
        super().__init__()
        self.mlp = MLP(75, tuple(hidden), 2)
        self.register_buffer(
            "sole_scale",
            torch.tensor([1.0 / z_scale, 1.0 / z_scale, 1.0 / vz_scale, 1.0 / vz_scale]),
        )

    def forward(self, canon: torch.Tensor, sole_feats: torch.Tensor) -> torch.Tensor:
        """canon (…, 71), sole_feats (…, 4) = [z_L, z_R, vz_L, vz_R] -> logits (…, 2)."""
        x = torch.cat([canon, sole_feats * self.sole_scale], dim=-1)
        return self.mlp(x)


class WorldModel(nn.Module):
    def __init__(self, cfg: WorldModelCfg, heads: AnalyticHeads, device):
        super().__init__()
        self.cfg = cfg
        self.spec = StateSpec(cfg.state_spec, device)
        self.dynamics = DynamicsMLP(
            xi_dim=self.spec.xi_dim,
            hidden=cfg.hidden,
            use_prev_action=cfg.omni_walk,
        )
        self.term_head = TerminationHead(cfg.term_hidden, cfg.height_threshold, cfg.tilt_threshold)
        self.contact_head: FootContactHead | None = (
            FootContactHead(cfg.contact_hidden) if cfg.use_contact_head else None
        )
        self.register_buffer("_sole_offset", torch.tensor(_SOLE_CENTER_OFFSET), persistent=False)
        self.heads = heads  # analytic observation / reward / FK (no parameters)
        self.to(device)

    # ------------------------------------------------------------------ one step

    def step(
        self,
        s: torch.Tensor,
        action: torch.Tensor,
        xi: torch.Tensor,
        prev_action: torch.Tensor | None = None,
        clamp_vel: bool | None = None,
    ) -> torch.Tensor:
        """s_{t+1} = integrate(s_t, f(s_t, a_t, [a_{t-1},] xi))."""
        feat = self.spec.canonical(s)
        ap = self.spec.mask_action(prev_action) if prev_action is not None else None
        delta = self.dynamics(feat, self.spec.mask_action(action), self.spec.normalize_xi(xi), prev_action=ap)
        return self.spec.integrate(s, delta, clamp_vel=clamp_vel)

    def _sole_kinematics(
        self, bodies: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract L/R sole center ``(pos (...,2,3), vel (...,2,3), cos_yaw (...,2), sin_yaw (...,2))``."""
        al, ar = int(self.heads.ankle_indices[0]), int(self.heads.ankle_indices[1])
        idx = [al, ar]
        ank_pos = bodies["pos"][..., idx, :]
        ank_quat = quat_normalize(bodies["quat"][..., idx, :])
        ank_lin = bodies["lin_vel"][..., idx, :]
        ank_ang = bodies["ang_vel"][..., idx, :]
        off = self._sole_offset.to(device=ank_pos.device, dtype=ank_pos.dtype).expand_as(ank_pos)
        r_w = quat_apply(ank_quat, off)
        sole_pos = ank_pos + r_w
        sole_vel = ank_lin + torch.cross(ank_ang, r_w, dim=-1)
        qw, qx, qy, qz = ank_quat.unbind(-1)
        sy = 2.0 * (qw * qz + qx * qy)
        cy = 1.0 - 2.0 * (qy * qy + qz * qz)
        inv_n = torch.rsqrt(cy * cy + sy * sy + 1.0e-12)
        return sole_pos, sole_vel, cy * inv_n, sy * inv_n

    def _sole_kinematics_from_state(
        self, s_flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._sole_kinematics(self.heads.robot_bodies(s_flat))

    def _contact_logits_from_sole(
        self,
        s_next: torch.Tensor,
        sole_pos: torch.Tensor,
        sole_vel: torch.Tensor,
        roughness_amp: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        assert self.contact_head is not None
        z_sole = sole_pos[..., 2]
        if roughness_amp is not None:
            if isinstance(roughness_amp, torch.Tensor):
                r = roughness_amp.to(device=z_sole.device, dtype=z_sole.dtype)
                if r.dim() == z_sole.dim() - 1:
                    r = r.unsqueeze(-1)
                z_sole = z_sole - r
            else:
                z_sole = z_sole - float(roughness_amp)
        sole_feats = torch.cat([z_sole, sole_vel[..., 2]], dim=-1)
        canon = self.spec.canonical(s_next)
        return self.contact_head(canon, sole_feats)

    def contact_logits(
        self,
        s_next: torch.Tensor,
        bodies: dict[str, torch.Tensor] | None = None,
        *,
        roughness_amp: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Predict foot contact logits ``(..., 2)`` ``[c_L, c_R]`` from state ``s_next`` (reusing ``bodies`` if given)."""
        if self.contact_head is None:
            raise RuntimeError("contact_head is disabled (set WorldModelCfg.use_contact_head=True)")
        b = bodies if bodies is not None else self.heads.robot_bodies(s_next)
        sole_pos, sole_vel, _, _ = self._sole_kinematics(b)
        return self._contact_logits_from_sole(s_next, sole_pos, sole_vel, roughness_amp=roughness_amp)

    def termination_logits(self, s_next: torch.Tensor, ref: ReferenceFrame) -> torch.Tensor:
        # The pelvis is the free-joint body, so its pose is the state's root pose: no FK needed.
        feats = self.heads.termination_features(s_next[..., 0:3], s_next[..., 3:7], ref)
        return self.term_head(feats)

    # ------------------------------------------------------------------ Eq. 1

    def _loss_step(self, s, a, xi, s_true, done, ref_root_pos, ref_root_quat):
        """One autoregressive step of Eq. 1 (legacy 133-D): returns (s_next, sq_err (n,70), term_bce (n,), logits (n,))."""
        s_next = self.step(s, a, xi)
        e = self.spec.error_vector(s_next, s_true)
        feats = self.heads.termination_features(s_next[..., 0:3], s_next[..., 3:7], ReferenceFrame(None, None, None, None, ref_root_pos, ref_root_quat))
        logits = self.term_head(feats)
        bce = F.binary_cross_entropy_with_logits(logits, done, reduction="none")
        return s_next, e * e, bce, logits

    def _loss_step_omni(self, s, a, a_prev, xi, s_true, done, ref_root_pos, ref_root_quat):
        """One autoregressive step of Eq. 1 (omni 170-D with prev_action)."""
        s_next = self.step(s, a, xi, prev_action=a_prev)
        e = self.spec.error_vector(s_next, s_true)
        feats = self.heads.termination_features(s_next[..., 0:3], s_next[..., 3:7], ReferenceFrame(None, None, None, None, ref_root_pos, ref_root_quat))
        logits = self.term_head(feats)
        bce = F.binary_cross_entropy_with_logits(logits, done, reduction="none")
        return s_next, e * e, bce, logits

    def enable_compile(self, mode: str | None = "default") -> None:
        if mode and not os.access(Path.home(), os.W_OK):
            os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
            os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")
        compile_mode = None if mode == "default" else mode
        base = self._loss_step_omni if self.cfg.omni_walk else self._loss_step
        self._loss_step_fn = torch.compile(base, mode=compile_mode, dynamic=False) if mode else base
        need_fk = self.cfg.fk_foot_loss_weight > 0.0 or self.contact_head is not None
        self._sole_fk_fn = (
            torch.compile(self._sole_kinematics_from_state, mode=compile_mode, dynamic=False)
            if (mode and need_fk)
            else self._sole_kinematics_from_state
        )

    def window_loss(
        self,
        states: torch.Tensor,
        a_exec: torch.Tensor,
        xi: torch.Tensor,
        done: torch.Tensor,
        refs: list[ReferenceFrame],
        a_exec_prev: torch.Tensor | None = None,
        contacts: torch.Tensor | None = None,
        term_target: torch.Tensor | None = None,
        trace: dict | None = None,
        eager: bool = False,
    ):
        """k-step autoregressive loss.

        states: (k+1, n, 71) logged states; a_exec: (k, n, 29); xi: (n, X) or (k, n, X);
        done: (k, n) termination label of states 1..k; refs[j]: reference of transition j (for the
        termination features of state j+1); a_exec_prev: (n, 29) executed action preceding states[0];
        contacts: optional (k, n, 2) foot contact labels [c_L, c_R] in [0, 1] for states 1..k;
        term_target: optional (k, n) pure (root_height | root_tilt) label supervising ``term_head``
        (defaults to ``done`` when omitted).
        """
        k = a_exec.shape[0]
        n = states.shape[1]
        s = states[0]
        total_state = 0.0
        total_term = 0.0
        metrics = {}
        err_first = None
        err_last = None
        acc_num = 0.0
        base = self._loss_step_omni if self.cfg.omni_walk else self._loss_step
        step_fn = base if eager else getattr(self, "_loss_step_fn", None) or base
        zero_a = torch.zeros_like(a_exec[0]) if self.cfg.omni_walk and a_exec_prev is None else None
        use_fk_loss = self.cfg.fk_foot_loss_weight > 0.0
        use_contact = self.contact_head is not None
        use_contact_loss = use_contact and self.cfg.contact_loss_weight > 0.0
        need_fk = use_fk_loss or use_contact
        t_tgt = done if term_target is None else term_target
        pred_states: list[torch.Tensor] | None = [] if need_fk else None
        for j in range(k):
            xi_j = xi[j] if xi.dim() == 3 else xi
            if self.cfg.omni_walk:
                ap = (a_exec_prev if a_exec_prev is not None else zero_a) if j == 0 else a_exec[j - 1]
                s, sq, bce, logits = step_fn(s, a_exec[j], ap, xi_j, states[j + 1], t_tgt[j], refs[j].root_pos_w, refs[j].root_quat_w)
            else:
                s, sq, bce, logits = step_fn(s, a_exec[j], xi_j, states[j + 1], t_tgt[j], refs[j].root_pos_w, refs[j].root_quat_w)
            if trace is not None:
                trace.setdefault("predictions", []).append(s.detach())
                trace.setdefault("logits", []).append(logits.detach())
            if pred_states is not None:
                pred_states.append(s)
            total_state = total_state + sq.sum(-1).mean()
            total_term = total_term + bce.mean()
            with torch.no_grad():
                nse = sq.mean(-1).mean()
                if j == 0:
                    err_first = nse
                err_last = nse
                acc_num += ((logits > 0).float() == t_tgt[j]).float().mean()
        loss = total_state / k + self.cfg.term_loss_weight * total_term / k
        if need_fk:
            assert pred_states is not None
            kn = k * n
            fk_fn = (None if eager else getattr(self, "_sole_fk_fn", None)) or self._sole_kinematics_from_state
            s_pred_all = torch.stack(pred_states, dim=0)  # (k, n, 71)
            true_pos = true_vel = true_cos = true_sin = None
            if use_fk_loss or (use_contact and contacts is None):
                with torch.no_grad():
                    tp, tv, tc, ts = fk_fn(states[1:].reshape(kn, -1))
                    true_pos = tp.reshape(k, n, 2, 3)
                    true_vel = tv.reshape(k, n, 2, 3)
                    true_cos = tc.reshape(k, n, 2)
                    true_sin = ts.reshape(k, n, 2)
            with torch.set_grad_enabled(torch.is_grad_enabled() and use_fk_loss):
                pp, pv, pc, ps = fk_fn(s_pred_all.reshape(kn, -1))
                pred_pos = pp.reshape(k, n, 2, 3)
                pred_vel = pv.reshape(k, n, 2, 3)
                pred_cos = pc.reshape(k, n, 2)
                pred_sin = ps.reshape(k, n, 2)
            if use_fk_loss:
                assert true_pos is not None and true_vel is not None and true_cos is not None and true_sin is not None
                inv_pos = 1.0 / float(self.cfg.fk_foot_pos_scale)
                inv_vel = 1.0 / float(self.cfg.fk_foot_vel_scale)
                inv_yaw = 1.0 / float(self.cfg.fk_foot_yaw_scale)
                dp = (pred_pos - true_pos) * inv_pos
                dv = (pred_vel - true_vel) * inv_vel
                dc = (pred_cos - true_cos) * inv_yaw
                ds = (pred_sin - true_sin) * inv_yaw
                pos_mse = (dp * dp).mean()
                vel_mse = (dv * dv).mean()
                yaw_mse = 0.5 * ((dc * dc).mean() + (ds * ds).mean())
                fk_loss = pos_mse + vel_mse + yaw_mse
                loss = loss + self.cfg.fk_foot_loss_weight * fk_loss
                with torch.no_grad():
                    pos_err_m = torch.linalg.norm(pred_pos - true_pos, dim=-1).mean()
                metrics["fk_foot_loss"] = fk_loss.detach()
                metrics["fk_foot_pos_err_m"] = pos_err_m.detach()
            if use_contact:
                r_amp: torch.Tensor | None = None
                if self.spec.xi_dim == OMNI_XI_DIM and xi.shape[-1] == OMNI_XI_DIM:
                    r_amp = xi[..., 5] if xi.dim() == 3 else xi[..., 5].unsqueeze(0).expand(k, n)
                if contacts is not None:
                    c_tgt = contacts.to(device=states.device, dtype=states.dtype)
                else:
                    assert true_pos is not None and true_vel is not None
                    with torch.no_grad():
                        z_rel = true_pos[..., 2] - (r_amp.unsqueeze(-1) if r_amp is not None else 0.0)
                        c_tgt = ((z_rel < 0.015) & (true_vel[..., 2].abs() < 0.20)).to(dtype=states.dtype)
                with torch.set_grad_enabled(torch.is_grad_enabled() and use_contact_loss):
                    # Detach predicted dynamics/FK outputs so early random FootContactHead gradients
                    # cannot corrupt a warm-started DynamicsMLP backbone.
                    c_logits = self._contact_logits_from_sole(
                        s_pred_all.detach(),
                        pred_pos.detach(),
                        pred_vel.detach(),
                        roughness_amp=r_amp,
                    )
                    c_bce = F.binary_cross_entropy_with_logits(c_logits, c_tgt)
                if use_contact_loss:
                    loss = loss + self.cfg.contact_loss_weight * c_bce
                with torch.no_grad():
                    c_acc = ((c_logits > 0.0) == (c_tgt > 0.5)).float().mean()
                metrics["contact_bce"] = c_bce.detach()
                metrics["contact_acc"] = c_acc.detach()
        metrics.update(
            state_loss=(total_state / k).detach(),
            term_bce=(total_term / k).detach(),
            nse_1step=err_first.detach(),
            nse_kstep=err_last.detach(),
            term_acc=(acc_num / k).detach(),
        )
        return loss, metrics

    # ------------------------------------------------------------------ diagnostics

    @torch.no_grad()
    def rollout_error(
        self,
        states: torch.Tensor,
        a_exec: torch.Tensor,
        xi: torch.Tensor,
        a_exec_prev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Open-loop k-step normalised squared error per step (k,), averaged over the batch."""
        k = a_exec.shape[0]
        s = states[0]
        out = []
        zero_a = torch.zeros_like(a_exec[0]) if self.cfg.omni_walk and a_exec_prev is None else None
        for j in range(k):
            xi_j = xi[j] if xi.dim() == 3 else xi
            ap = ((a_exec_prev if a_exec_prev is not None else zero_a) if j == 0 else a_exec[j - 1]) if self.cfg.omni_walk else None
            s = self.step(s, a_exec[j], xi_j, prev_action=ap)
            out.append(self.spec.normalized_sq_error(s, states[j + 1]).mean())
        return torch.stack(out)
