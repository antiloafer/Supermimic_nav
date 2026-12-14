"""World-model fitting on k-step replay windows (paper Eq. 1, Table A.5)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from supermimic.data.replay_buffer import ReplayBuffer, WindowBatch
from supermimic.envs.mdp.motion_library import MotionLibrary
from supermimic.training.distributed import nonfinite_flag, safe_optimizer_step
from supermimic.training.stability import rng_state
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
        self.guard = None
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

    def load_optimizer_state_dict(self, opt_state: dict) -> str:
        """Load ``wm_opt`` state dict, migrating legacy 1-group checkpoints cleanly into ``(backbone, heads)``."""
        old_groups = opt_state.get("param_groups") if isinstance(opt_state, dict) else None
        cur_groups = self.opt.param_groups
        if not isinstance(old_groups, list) or len(old_groups) == len(cur_groups):
            self.opt.load_state_dict(opt_state)
            return "loaded"
        if len(old_groups) != 1 or len(cur_groups) < 2:
            self.opt.load_state_dict(opt_state)
            return "loaded"

        old_g = old_groups[0]
        old_pids = list(old_g.get("params", ()))
        old_state = opt_state.get("state", {})
        cur_sd = self.opt.state_dict()

        # Map each parameter in current optimizer groups back to its index in legacy list(wm.parameters()).
        wm = getattr(self, "wm", None)
        legacy_idx_by_obj: dict[int, int] = (
            {id(p): i for i, p in enumerate(wm.parameters())} if wm is not None else {}
        )
        new_groups: list[dict] = []
        new_state: dict = {}
        seq_cursor = 0
        migrated = 0
        skipped = 0
        total_params = 0

        for g_live, g_sd in zip(cur_groups, cur_sd["param_groups"]):
            merged_g = dict(g_sd)
            for k, v in old_g.items():
                if k in ("params", "name", "decoupled_weight_decay"):
                    continue
                if k in merged_g:
                    merged_g[k] = v
            new_groups.append(merged_g)
            live_params = g_live["params"]
            sd_pids = g_sd["params"]
            total_params += len(live_params)
            for p_obj, new_pid in zip(live_params, sd_pids):
                old_idx = legacy_idx_by_obj.get(id(p_obj), seq_cursor)
                seq_cursor += 1
                if not (0 <= old_idx < len(old_pids)):
                    skipped += 1
                    continue
                old_pid = old_pids[old_idx]
                st_entry = old_state.get(old_pid)
                if st_entry is None:
                    continue
                if not isinstance(st_entry, dict):
                    skipped += 1
                    continue
                shape_ok = all(
                    (not torch.is_tensor(sv)) or sv.ndim == 0 or sv.shape == p_obj.shape
                    for sv in st_entry.values()
                )
                if not shape_ok:
                    skipped += 1
                    continue
                new_state[new_pid] = {
                    sk: (sv.clone() if torch.is_tensor(sv) else sv) for sk, sv in st_entry.items()
                }
                migrated += 1

        self.opt.load_state_dict({"state": new_state, "param_groups": new_groups})
        if skipped == 0 and len(old_pids) == total_params:
            return f"migrated 1->{len(cur_groups)} param groups ({migrated} states)"
        return (
            f"migrated 1->{len(cur_groups)} param groups "
            f"(partial: {migrated}/{total_params} states, skipped {skipped}, src_params={len(old_pids)})"
        )

    def set_lr(self, lr: float, backbone_scale: float = 1.0) -> None:
        """Set optimizer LR; scales the ``dynamics`` backbone by ``backbone_scale`` while keeping heads at ``1.0 * lr``."""
        base_lr = float(lr)
        bb_scale = float(backbone_scale)
        for g in self.opt.param_groups:
            g["lr"] = base_lr if g.get("name") == "heads" else base_lr * bb_scale

    def loss_on(self, w: WindowBatch, **kwargs):
        k, n = w.frame.shape
        if w.ref_root_pos is not None and w.ref_root_quat is not None:
            refs = [ReferenceFrame(None, None, None, None, w.ref_root_pos[j], w.ref_root_quat[j]) for j in range(k)]
        else:
            assert self.lib is not None, "MotionLibrary required when WindowBatch lacks ref_root_pos/quat"
            r = self.lib.ref(w.frame.reshape(-1))
            refs = [ReferenceFrame(None, None, None, None, r.root_pos_w[j * n : (j + 1) * n], r.root_quat_w[j * n : (j + 1) * n]) for j in range(k)]
        xi_in = w.xi_seq if w.xi_seq is not None else w.xi
        contacts = getattr(w, "contacts", None)
        term_base = getattr(w, "term_base", None)
        return self.wm.window_loss(
            w.states,
            w.a_exec,
            xi_in,
            w.done,
            refs,
            a_exec_prev=w.a_exec_prev,
            contacts=contacts,
            term_target=term_base,
            **kwargs,
        )

    def _diagnose(self, w):
        trace = {}
        loss, metrics = self.loss_on(w, trace=trace, eager=True)
        grads = torch.autograd.grad(loss, tuple(self.wm.parameters()), allow_unused=True)
        return {**{k: torch.stack(v) for k, v in trace.items()}, **metrics, "loss": loss, "grads": grads}

    def update(self, buffer: ReplayBuffer) -> dict[str, float]:
        agg: dict[str, torch.Tensor] = {}
        successes = 0
        checked = self.guard is not None and self.guard.check_finite
        for i in range(self.cfg.batches_per_update):
            w = buffer.sample_windows(self.cfg.batch_size, self.cfg.window)
            trace = {} if checked else None
            replay = None
            if checked and self.cfg.compile and not self.guard.dumped:
                replay = (rng_state(w.states.device), lambda w=w: self._diagnose(w))
            loss, m = self.loss_on(w, trace=trace) if checked else self.loss_on(w)
            outputs = {k: torch.stack(v) for k, v in trace.items()} if checked else {}
            outputs.update(m)
            gn = safe_optimizer_step(
                loss, self.wm, self.opt, self.cfg.grad_clip, guard=self.guard, name="wm",
                minibatch=i, batch=w, outputs=outputs, replay=replay,
                extra_bad=nonfinite_flag(outputs.values(), loss.device) if checked else None,
            )
            if gn is None:
                continue
            successes += 1
            m["loss"] = loss.detach()
            m["grad_norm"] = gn
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
        return {k: float(v) / successes for k, v in agg.items()}

    @torch.no_grad()
    def online_error(self, buffer: ReplayBuffer, n: int = 1024, k: int = 8) -> torch.Tensor:
        """k-step open-loop error on (recent) replay windows; (k,) tensor."""
        w = buffer.sample_windows(n, k)
        xi_in = w.xi_seq if w.xi_seq is not None else w.xi
        return self.wm.rollout_error(w.states, w.a_exec, xi_in, a_exec_prev=w.a_exec_prev)
