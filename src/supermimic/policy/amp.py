"""Lower-body focused AMP (Adversarial Motion Priors) discriminator & trainer for Omni-Walk V2 (``free_walk``).

Features are 36-D and strictly limited to lower-body joints (legs ``0..11``) and pelvis/ankle locomotion rhythm
(NO waist ``12..14``, NO arms ``15..28``), so the policy receives a clean natural-gait prior on the legs while
upper-body posture and arm swing remain governed by world-upright and physical regularizers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import spectral_norm

from supermimic.kinematics.rotations import (
    heading_quat,
    projected_gravity,
    quat_apply_inverse,
    quat_normalize,
)
from supermimic.training.distributed import safe_optimizer_step
from supermimic.world_model.state_spec import STATE_DIM, StateSpec

AMP_FEAT_DIM: int = 36
AMP_TRANSITION_DIM: int = 2 * AMP_FEAT_DIM
AMP_LEG_JOINTS: int = 12


@dataclass
class AMPCfg:
    amp_library: Path | None = Path("data/library/amp_loco_v2.pt")
    hidden: tuple[int, ...] = (512, 256)
    lr: float = 1e-4
    gp_weight: float = 10.0
    batch_size: int = 2048
    batches_per_update: int = 4
    grad_clip: float = 1.0


def extract_amp_features(
    s: torch.Tensor,
    ankle_z: torch.Tensor,
    default_joint_pos: torch.Tensor,
) -> torch.Tensor:
    """Extract differentiable 36-D lower-body + pelvis rhythm features ``phi(s)`` from simulator state ``s (..., 71)``.

    Layout (36-D, heading- and xy-invariant; zero dependence on waist 12..14 or arms 15..28):
        ``[q_legs(12) - q0_legs(12), dq_legs(12) / 5.0, root_z(1), v_h(3), w_b(3) / 2.0, proj_grav(3), ankle_z(2)]``

    Args:
        s: Simulator state ``(..., 71)`` matching ``StateSpec.split(s)``:
            ``[root_pos(0:3), root_quat wxyz(3:7), joint_pos(7:36), root_lin_vel_w(36:39),
            root_ang_vel_b(39:42), joint_vel(42:71)]``.
        ankle_z: Left and right ankle link heights ``(..., 2)`` = ``[z_ankle_L, z_ankle_R]``.
        default_joint_pos: Default joint positions ``(29,)`` (or ``(..., 29)`` / ``(12,)``); only legs ``[:12]`` used.
    """
    if s.shape[-1] != STATE_DIM:
        raise ValueError(f"expected state trailing dim {STATE_DIM}, got {tuple(s.shape)}")
    if ankle_z.shape[-1] != 2 or ankle_z.shape[:-1] != s.shape[:-1]:
        raise ValueError(f"expected ankle_z shape {(*s.shape[:-1], 2)}, got {tuple(ankle_z.shape)}")
    if default_joint_pos.shape[-1] < AMP_LEG_JOINTS:
        raise ValueError(f"expected default_joint_pos trailing dim >= {AMP_LEG_JOINTS}, got {tuple(default_joint_pos.shape)}")

    p, q, qj, v_w, w_b, qd = StateSpec.split(s)
    q = quat_normalize(q)

    q0_legs = default_joint_pos[..., :AMP_LEG_JOINTS].to(device=s.device, dtype=s.dtype)
    q_legs = qj[..., :AMP_LEG_JOINTS] - q0_legs
    dq_legs = qd[..., :AMP_LEG_JOINTS] / 5.0
    root_z = p[..., 2:3]
    v_h = quat_apply_inverse(heading_quat(q), v_w)
    w_b_scaled = w_b / 2.0
    proj_grav = projected_gravity(q)
    az = ankle_z.to(device=s.device, dtype=s.dtype)

    return torch.cat([q_legs, dq_legs, root_z, v_h, w_b_scaled, proj_grav, az], dim=-1)


class AMPDiscriminator(nn.Module):
    """Spectral-normalized MLP discriminator over consecutive feature pairs ``[phi_t, phi_{t+1}] (..., 72)``."""

    def __init__(self, cfg: AMPCfg | None = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else AMPCfg()
        layers: list[nn.Module] = []
        d = AMP_TRANSITION_DIM
        for h in self.cfg.hidden:
            lin = nn.Linear(d, int(h))
            nn.init.zeros_(lin.bias)
            layers.append(spectral_norm(lin))
            layers.append(nn.SiLU())
            d = int(h)
        out = nn.Linear(d, 1)
        nn.init.zeros_(out.bias)
        layers.append(spectral_norm(out))
        self.net = nn.Sequential(*layers)

    def logits(self, phi_t: torch.Tensor, phi_tp1: torch.Tensor) -> torch.Tensor:
        """Unnormalized discriminator logits ``(...,)`` for transition pairs ``(phi_t, phi_{t+1})``."""
        if phi_t.shape[-1] != AMP_FEAT_DIM or phi_tp1.shape[-1] != AMP_FEAT_DIM:
            raise ValueError(
                f"expected phi trailing dim {AMP_FEAT_DIM}, got {tuple(phi_t.shape)} and {tuple(phi_tp1.shape)}"
            )
        x = torch.cat([phi_t, phi_tp1], dim=-1)
        return self.net(x).squeeze(-1)

    def forward(self, phi_t: torch.Tensor, phi_tp1: torch.Tensor) -> torch.Tensor:
        return self.logits(phi_t, phi_tp1)

    def reward(self, phi_t: torch.Tensor, phi_tp1: torch.Tensor) -> torch.Tensor:
        """Smooth bounded style reward ``sigmoid(D(phi_t, phi_{t+1}))`` in ``(0, 1)`` with finite BPTT gradients."""
        return torch.sigmoid(self.logits(phi_t, phi_tp1))


class AMPExpertBuffer:
    """Device-resident expert transition pool ``(phi_t, phi_{t+1})`` stored compactly (fp16) and sampled as fp32."""

    def __init__(
        self,
        path: str | Path | None = None,
        device: str | torch.device = "cpu",
        phi_t: torch.Tensor | None = None,
        phi_tp1: torch.Tensor | None = None,
    ):
        self.device = torch.device(device)
        self.meta: dict[str, Any] = {}

        if phi_t is not None or phi_tp1 is not None:
            if phi_t is None or phi_tp1 is None:
                raise ValueError("both phi_t and phi_tp1 must be provided together")
            t0 = torch.as_tensor(phi_t).detach().to(device=self.device)
            t1 = torch.as_tensor(phi_tp1).detach().to(device=self.device)
        elif path is not None:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"AMP expert library not found: {p}")
            pack = torch.load(p, map_location="cpu", weights_only=False)
            if "phi_t" not in pack or "phi_tp1" not in pack:
                raise KeyError(f"AMP library {p} must contain 'phi_t' and 'phi_tp1' keys")
            t0 = torch.as_tensor(pack["phi_t"]).detach().to(device=self.device)
            t1 = torch.as_tensor(pack["phi_tp1"]).detach().to(device=self.device)
            if isinstance(pack.get("meta"), dict):
                self.meta = dict(pack["meta"])
        else:
            raise ValueError("either path or (phi_t, phi_tp1) must be provided")

        if t0.ndim != 2 or t1.ndim != 2 or t0.shape != t1.shape or t0.shape[1] != AMP_FEAT_DIM or t0.shape[0] == 0:
            raise ValueError(
                f"expected non-empty matching (N, {AMP_FEAT_DIM}) tensors, got {tuple(t0.shape)} and {tuple(t1.shape)}"
            )
        self.phi_t = t0.contiguous()
        self.phi_tp1 = t1.contiguous()

    def __len__(self) -> int:
        return int(self.phi_t.shape[0])

    @torch.no_grad()
    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Uniformly sample ``batch_size`` expert transitions as fp32 tensors on ``self.device``."""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        idx = torch.randint(0, self.phi_t.shape[0], (batch_size,), device=self.device)
        return self.phi_t[idx].float(), self.phi_tp1[idx].float()


class AMPTrainer:
    """BCE + R1 gradient-penalty trainer for ``AMPDiscriminator`` synchronized across DDP ranks."""

    def __init__(self, disc: AMPDiscriminator, expert: AMPExpertBuffer, cfg: AMPCfg | None = None):
        self.guard = None
        self.disc = disc
        self.expert = expert
        self.cfg = cfg if cfg is not None else AMPCfg()
        self.opt = torch.optim.Adam(self.disc.parameters(), lr=self.cfg.lr)

    def set_lr(self, lr: float) -> None:
        for g in self.opt.param_groups:
            g["lr"] = float(lr)

    def state_dict(self) -> dict[str, Any]:
        return {
            "disc": self.disc.state_dict(),
            "opt": self.opt.state_dict(),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.disc.load_state_dict(sd["disc"])
        self.opt.load_state_dict(sd["opt"])

    def update(
        self,
        buffer: Any,
        fk_ankle_z_fn: Callable[[torch.Tensor], torch.Tensor],
        q0: torch.Tensor,
    ) -> dict[str, float]:
        """Run ``cfg.batches_per_update`` discriminator steps against policy transitions from ``buffer``."""
        self.disc.train()
        for p in self.disc.parameters():
            if not p.requires_grad:
                p.requires_grad_(True)

        p0 = next(self.disc.parameters())
        dev, dtype = p0.device, p0.dtype
        q0_d = q0.to(device=dev, dtype=dtype)

        agg: dict[str, torch.Tensor] = {}
        n_batches = max(1, int(self.cfg.batches_per_update))
        successes = 0
        for i in range(n_batches):
            w = buffer.sample_windows(self.cfg.batch_size, 1)
            with torch.no_grad():
                s_t = w.states[0].to(device=dev, dtype=dtype)
                s_tp1 = w.states[1].to(device=dev, dtype=dtype)
                az_t = fk_ankle_z_fn(s_t).to(device=dev, dtype=dtype)
                az_tp1 = fk_ankle_z_fn(s_tp1).to(device=dev, dtype=dtype)
                phi_pol_t = extract_amp_features(s_t, az_t, q0_d)
                phi_pol_tp1 = extract_amp_features(s_tp1, az_tp1, q0_d)

            phi_exp_t, phi_exp_tp1 = self.expert.sample(self.cfg.batch_size)
            phi_exp_t = phi_exp_t.to(device=dev, dtype=dtype).detach().requires_grad_(True)
            phi_exp_tp1 = phi_exp_tp1.to(device=dev, dtype=dtype).detach().requires_grad_(True)

            with parametrize.cached():
                d_exp = self.disc.logits(phi_exp_t, phi_exp_tp1)
                g_t, g_tp1 = torch.autograd.grad(
                    outputs=d_exp.sum(),
                    inputs=(phi_exp_t, phi_exp_tp1),
                    create_graph=self.cfg.gp_weight > 0.0,
                    retain_graph=True,
                )
                gp = (g_t.pow(2).sum(dim=-1) + g_tp1.pow(2).sum(dim=-1)).mean()
                d_pol = self.disc.logits(phi_pol_t, phi_pol_tp1)

            bce_exp = F.binary_cross_entropy_with_logits(d_exp, torch.ones_like(d_exp))
            bce_pol = F.binary_cross_entropy_with_logits(d_pol, torch.zeros_like(d_pol))
            loss = bce_exp + bce_pol + self.cfg.gp_weight * gp

            gn = safe_optimizer_step(
                loss, self.disc, self.opt, self.cfg.grad_clip, guard=self.guard, name="amp",
                minibatch=i, batch={"window": w, "expert": (phi_exp_t, phi_exp_tp1)},
                outputs={"policy_score": d_pol, "expert_score": d_exp, "gp": gp},
            )
            if gn is None:
                continue
            successes += 1

            metrics = {
                "loss": loss.detach(),
                "bce_exp": bce_exp.detach(),
                "bce_pol": bce_pol.detach(),
                "gp": gp.detach(),
                "score_exp": torch.sigmoid(d_exp.detach()).mean(),
                "score_pol": torch.sigmoid(d_pol.detach()).mean(),
                "grad_norm": torch.as_tensor(gn, device=dev).detach(),
            }
            for k, v in metrics.items():
                agg[k] = agg[k] + v if k in agg else v

        return {k: float(v) / successes for k, v in agg.items()}
