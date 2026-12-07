"""World-model fitting on k-step replay windows (paper Eq. 1, Table A.5)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from supermimic.data.replay_buffer import ReplayBuffer, WindowBatch
from supermimic.envs.mdp.motion_library import MotionLibrary
from supermimic.training.distributed import allreduce_grads
from supermimic.world_model.heads import ReferenceFrame
from supermimic.world_model.world_model import WorldModel


@dataclass
class WMTrainerCfg:
    window: int = 8
    batches_per_update: int = 10
    batch_size: int = 2048
    lr: float = 2e-4
    grad_clip: float = 1.0
    weight_decay: float = 0.0
    compile: str | None = "default"


def reference_at(lib: MotionLibrary, frame: torch.Tensor) -> ReferenceFrame:
    r = lib.ref(frame)
    b = lib.bodies(frame)
    return ReferenceFrame(b.pos_w, b.quat_w, b.lin_vel_w, b.ang_vel_w, r.root_pos_w, r.root_quat_w)


class WorldModelTrainer:
    def __init__(self, wm: WorldModel, lib: MotionLibrary | None, cfg: WMTrainerCfg):
        self.wm = wm
        self.lib = lib
        self.cfg = cfg
        backbone_params = list(wm.dynamics.parameters())
        backbone_ids = {id(p) for p in backbone_params}
        head_params = [p for p in wm.parameters() if id(p) not in backbone_ids]
        param_groups: list[dict] = [{"name": "backbone", "params": backbone_params, "lr": cfg.lr}]
        if head_params:
            param_groups.append({"name": "heads", "params": head_params, "lr": cfg.lr})
        opt_cls = torch.optim.AdamW if cfg.weight_decay > 0.0 else torch.optim.Adam
        self.opt = opt_cls(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
        wm.enable_compile(cfg.compile)

    def set_lr(self, lr: float, backbone_scale: float = 1.0) -> None:
        """Set optimizer LR; scales the ``dynamics`` backbone by ``backbone_scale`` while keeping heads at ``1.0 * lr``."""
        base_lr = float(lr)
        bb_scale = float(backbone_scale)
        for g in self.opt.param_groups:
            g["lr"] = base_lr if g.get("name") == "heads" else base_lr * bb_scale

    def loss_on(self, w: WindowBatch):
        k, n = w.frame.shape
        if w.ref_root_pos is not None and w.ref_root_quat is not None:
            refs = [ReferenceFrame(None, None, None, None, w.ref_root_pos[j], w.ref_root_quat[j]) for j in range(k)]
        else:
            assert self.lib is not None, "MotionLibrary required when WindowBatch lacks ref_root_pos/quat"
            r = self.lib.ref(w.frame.reshape(-1))
            refs = [ReferenceFrame(None, None, None, None, r.root_pos_w[j * n : (j + 1) * n], r.root_quat_w[j * n : (j + 1) * n]) for j in range(k)]
        xi_in = w.xi_seq if w.xi_seq is not None else w.xi
        contacts = getattr(w, "contacts", None)
        return self.wm.window_loss(
            w.states,
            w.a_exec,
            xi_in,
            w.done,
            refs,
            a_exec_prev=w.a_exec_prev,
            contacts=contacts,
        )

    def update(self, buffer: ReplayBuffer) -> dict[str, float]:
        agg: dict[str, torch.Tensor] = {}
        for _ in range(self.cfg.batches_per_update):
            w = buffer.sample_windows(self.cfg.batch_size, self.cfg.window)
            loss, m = self.loss_on(w)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            allreduce_grads(self.wm)
            gn = torch.nn.utils.clip_grad_norm_(self.wm.parameters(), self.cfg.grad_clip)
            self.opt.step()
            m["loss"] = loss.detach()
            m["grad_norm"] = gn.detach()
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
        # Single host sync per update (keeps the CPU queuing GPU work across minibatches).
        return {k: float(v) / self.cfg.batches_per_update for k, v in agg.items()}

    @torch.no_grad()
    def online_error(self, buffer: ReplayBuffer, n: int = 1024, k: int = 8) -> torch.Tensor:
        """k-step open-loop error on (recent) replay windows; (k,) tensor."""
        w = buffer.sample_windows(n, k)
        xi_in = w.xi_seq if w.xi_seq is not None else w.xi
        return self.wm.rollout_error(w.states, w.a_exec, xi_in, a_exec_prev=w.a_exec_prev)
