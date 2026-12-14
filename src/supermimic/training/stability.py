"""Footstep training safeguards. No dependency on the environment or network definitions."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
from collections import Counter
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from supermimic.training.distributed import nonfinite_flag, rank, reduce_tensor, world_size


@dataclass
class StabilityCfg:
    """Applied only to Footstep Walk training."""

    enabled: bool = True
    check_finite: bool = True
    max_consecutive_failures: int = 3
    imag_action_soft_clamp: bool = True
    imag_action_knee: float = 5.0
    imag_action_margin: float = 3.0
    imag_truncate: bool = True
    imag_survival_cutoff: float = 1e-4
    replay_guard: bool = True
    replay_empty_max_steps: int = 50
    dump_first_nonfinite: bool = True
    health_metrics: bool = True

    def __post_init__(self):
        if self.max_consecutive_failures < 1 or self.replay_empty_max_steps < 1:
            raise ValueError("Stability failure limits must be positive")
        if not 0 < self.imag_survival_cutoff <= 1:
            raise ValueError("imag_survival_cutoff must be in (0, 1]")
        if not (0 <= self.imag_action_knee < math.inf and 0 < self.imag_action_margin < math.inf):
            raise ValueError(
                "Action knee must be finite and nonnegative, margin finite and positive"
            )


class StabilityError(FloatingPointError):
    """Synchronized training stop. Never save a final checkpoint on this path."""


def atomic_save(data, path: Path):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(data, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def named_tensors(obj, prefix=""):
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point():
            yield prefix, obj.detach()
        return
    if isinstance(obj, float) and not math.isfinite(obj):
        yield prefix, torch.tensor(obj)
        return
    if is_dataclass(obj):
        items = ((f.name, getattr(obj, f.name)) for f in fields(obj))
    elif isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (list, tuple)):
        items = enumerate(obj)
    else:
        return
    for key, value in items:
        yield from named_tensors(value, f"{prefix}.{key}" if prefix else str(key))


def rng_state(device):
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def _restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def _anomalies(data):
    """Called only on the failure path. Time-major tensors describe rollout steps."""
    bad = []
    for key, x in named_tensors(data):
        mask = ~torch.isfinite(x)
        count = int(mask.sum())
        if not count:
            continue
        idx = list(np.unravel_index(int(mask.flatten().byte().argmax()), x.shape)) if x.ndim else []
        idx = [int(i) for i in idx]
        timed = len(idx) >= 2 and key.split(".")[-1] in {
            "states",
            "goals",
            "obs_hists",
            "raw_actions",
            "actions",
            "rewards",
            "survival",
            "dhat",
            "e_root",
            "xi_norms",
            "logits",
            "reward_components",
            "a_exec",
            "a_clean",
            "targets",
            "values",
            "predictions",
        }
        bad.append(
            {
                "tensor": key,
                "count": count,
                "index": idx,
                "rollout_step": idx[0] if timed else None,
                "sample": idx[1] if timed else idx[0] if idx else None,
            }
        )
    return sorted(
        bad, key=lambda b: b["rollout_step"] if b["rollout_step"] is not None else math.inf
    )


class StabilityGuard:
    """One guard per rank shared by WM, actor, critic and optional discriminator."""

    def __init__(self, cfg: StabilityCfg, device, log_dir=None, context=None):
        self.cfg = cfg
        self.device = device
        self.log_dir = log_dir
        self.context = context
        self.check_finite = cfg.enabled and cfg.check_finite
        self.metrics = cfg.enabled and cfg.health_metrics
        self.streak = Counter()
        self.failures = Counter()
        self.skipped = self.empty_streak = self.replay_skips = 0
        self.windows = self.min_windows = self.rows = 0
        self.dumped = False
        self.peaks = {}
        self.totals = {}
        self.samples = {}
        self.sample_rng = (
            torch.Generator(device=device).manual_seed(731 + rank()) if self.metrics else None
        )

    def check(self, stage, tensors, *, batch=None, force=False):
        if not (force or self.check_finite):
            return
        bad = nonfinite_flag((x for _, x in named_tensors(tensors)), self.device)
        if reduce_tensor(bad.int(), dist.ReduceOp.MAX):
            self.failure(stage, "nonfinite", outputs=tensors, batch=batch, fatal=True)

    def window_counts(self, buffer, k):
        counts = buffer.window_stats(k)
        minimum = reduce_tensor(counts[0].clone(), dist.ReduceOp.MIN)
        self.windows, self.rows, self.min_windows = torch.cat([counts, minimum.view(1)]).tolist()

    def replay_ready(self, buffer, k):
        self.window_counts(buffer, k)
        self.empty_streak = 0 if self.min_windows else self.empty_streak + 1
        if self.empty_streak >= self.cfg.replay_empty_max_steps:
            self.failure(
                "replay",
                "empty_windows",
                batch={
                    "ptr": buffer.ptr,
                    "valid": buffer.valid,
                    "terminal": buffer.terminal,
                    "ep_id": buffer.ep_id,
                    "pushed": buffer.pushed,
                },
                fatal=True,
            )
        return self.min_windows > 0

    def success(self, name, norm):
        self.streak[name] = 0
        if self.metrics:
            self._peak(("policy" if name == "actor" else name) + "/grad_norm_max", norm.detach())

    def failure(
        self,
        name,
        stage,
        *,
        fatal=False,
        minibatch=None,
        batch=None,
        module=None,
        opt=None,
        loss=None,
        outputs=None,
        norm=None,
        replay=None,
    ):
        self.streak[name] += 1
        self.skipped += 1
        fatal |= self.streak[name] >= self.cfg.max_consecutive_failures
        info = self.context() if self.context else {}
        info.update(
            rank=rank(),
            optimizer=name,
            stage=stage,
            minibatch=minibatch,
            consecutive=self.streak[name],
            fatal=fatal,
            valid_windows=self.windows,
            min_valid_windows=self.min_windows,
            empty_streak=self.empty_streak,
        )
        if opt is not None:
            info["lr"] = [g["lr"] for g in opt.param_groups]
        grads = {}
        if module is not None:
            grads = {k: p.grad for k, p in module.named_parameters() if p.grad is not None}
            if norm is None and grads:
                norm = torch.nn.utils.get_total_norm(list(grads.values()))
        info["grad_norm"] = (
            None if norm is None else float(norm) if torch.isfinite(norm) else str(float(norm))
        )
        data = {"outputs": outputs, "batch": batch, "loss": loss, "gradients": grads, "norm": norm}
        if stage == "model_or_optimizer":
            data.update(model=module.state_dict(), optimizer=opt.state_dict())
        anomalies = _anomalies(data)
        info["first"] = anomalies[0] if anomalies else None
        info["gradient_layer"] = next(
            (b["tensor"][10:] for b in anomalies if b["tensor"].startswith("gradients.")), None
        )
        if anomalies:
            self.failures[name] += 1
        message = (
            f"{name} {stage} on rank {rank()} (streak {self.streak[name]}, first={info['first']})"
        )
        print(f"[{'ERROR' if fatal else 'WARN'}] {message}", flush=True)
        if self.log_dir is not None:
            try:
                self._record(info, data, anomalies, replay)
            except Exception as exc:  # noqa: BLE001 - diagnostics must never desynchronize ranks
                # An I/O error on just one rank must not change collective ordering.
                print(f"[WARN] could not write diagnostics: {exc}", flush=True)
        if fatal:
            raise StabilityError(message)

    def _record(self, info, data, anomalies, replay):
        directory = Path(self.log_dir) / "diagnostics"
        directory.mkdir(exist_ok=True, parents=True)
        if self.dumped or not self.cfg.dump_first_nonfinite:
            with (directory / f"summary_rank{rank()}.jsonl").open("a") as f:
                print(json.dumps(info, default=str), file=f)
            return
        stem = directory / f"nonfinite_it{info.get('iteration', 0):05d}_rank{rank()}"
        if stem.with_suffix(".pt").exists():
            stem = stem.with_name(f"{stem.name}_{os.getpid()}")
        info["anomalies"] = anomalies
        current = rng_state(self.device)
        atomic_save(
            {
                **data,
                "rng": current,
                "pre_forward_rng": replay[0] if replay else None,
                "context": info,
            },
            stem.with_suffix(".pt"),
        )
        self.dumped = True
        if replay is not None:
            try:
                before, eager = replay
                _restore_rng(before, self.device)
                with torch.enable_grad():
                    reproduced = _anomalies(eager())
                info["eager"] = {
                    "status": "nonfinite" if reproduced else "not_reproduced",
                    "first": reproduced[0] if reproduced else None,
                }
            except Exception as exc:  # noqa: BLE001 - diagnostics must never desynchronize ranks
                info["eager"] = {"status": "not_reproduced", "error": str(exc)}
            finally:
                _restore_rng(current, self.device)
        stem.with_suffix(".json").write_text(json.dumps(info, indent=2, default=str))

    def _peak(self, tag, scalar):
        self.peaks[tag] = torch.maximum(self.peaks[tag], scalar) if tag in self.peaks else scalar

    def _sum(self, tag, value):
        self.totals[tag] = self.totals.get(tag, 0) + value

    @torch.no_grad()
    def actions(self, raw, safe=None, valid=None, survival=None):
        if not self.metrics:
            return
        sim = safe is None
        prefix = "train/sim_action" if sim else "policy/action_raw"
        x = raw.detach().abs()
        if valid is not None:
            x = x.masked_fill(~valid[..., None], 0)
        self._peak(prefix + "_abs_max", x.amax())
        # An independent RNG avoids both perturbing training and systematically sampling
        # the same joints when batch sizes are multiples of 1024.
        flat = x.flatten()
        ids = torch.randint(
            flat.numel(), (min(1024, flat.numel()),), device=x.device, generator=self.sample_rng
        )
        sample = flat[ids]
        if valid is not None:
            sample.masked_fill_(~valid.flatten()[ids // x.shape[-1]], -1)
        self.samples.setdefault(prefix, []).append(sample)
        if sim:
            return
        h, n, a = raw.shape
        count = valid.sum() if valid is not None else h * n
        self._sum("valid", count)
        self._sum("trajectories", n)
        self._sum("elements", count * a)
        self._sum(
            "clamped",
            (x > self.cfg.imag_action_knee).sum() if self.cfg.imag_action_soft_clamp else 0,
        )
        self._sum("dead", (survival[-1] < self.cfg.imag_survival_cutoff).sum())
        self._sum("safe_total", safe.detach().abs().sum())
        self._peak("policy/action_safe_abs_max", safe.detach().abs().amax())

    @torch.no_grad()
    def log(self, writer, iteration):
        if not self.metrics:
            return
        # Fixed keys and sample sizes even on ranks with no locally valid examples.
        zeros = torch.zeros((), device=self.device)
        peak_keys = [
            "wm/grad_norm_max",
            "policy/grad_norm_max",
            "critic/grad_norm_max",
            "amp/grad_norm_max",
            "policy/action_raw_abs_max",
            "policy/action_safe_abs_max",
            "train/sim_action_abs_max",
        ]
        peaks = torch.stack([self.peaks.get(k, zeros) for k in peak_keys])
        result = dict(zip(peak_keys, reduce_tensor(peaks, dist.ReduceOp.MAX).tolist()))
        counts = {
            "windows": self.windows,
            "rows": self.rows,
            **{f"health/nonfinite_{k}": self.failures[k] for k in ("wm", "actor", "critic", "amp")},
            **{
                k: self.totals.get(k, 0)
                for k in ("valid", "trajectories", "elements", "clamped", "dead", "safe_total")
            },
        }
        totals = torch.stack(
            [torch.as_tensor(x, device=self.device, dtype=torch.float64) for x in counts.values()]
        )
        sums = dict(zip(counts, reduce_tensor(totals).tolist()))
        result.update({k: v for k, v in sums.items() if k.startswith("health/")})
        # Synchronized decisions count once per logical update.
        result.update(
            {
                "health/skipped_updates": self.skipped,
                "health/consecutive_failures": max(self.streak.values(), default=0),
                "replay/valid_windows": sums["windows"],
                "replay/min_valid_windows": self.min_windows,
                "replay/valid_window_frac": sums["windows"] / max(1, sums["rows"]),
                "replay/skipped_updates": self.replay_skips,
                "replay/empty_streak": self.empty_streak,
            }
        )
        if sums["trajectories"]:
            result.update(
                {
                    "policy/action_clamp_frac": sums["clamped"] / max(1, sums["elements"]),
                    "policy/action_safe_abs_mean": sums["safe_total"] / max(1, sums["elements"]),
                    "policy/imag_dead_frac": sums["dead"] / sums["trajectories"],
                    "policy/imag_valid_horizon_mean": sums["valid"] / sums["trajectories"],
                }
            )
        for prefix in ("policy/action_raw", "train/sim_action"):
            samples = self.samples.get(prefix)
            if samples:
                x = torch.cat(samples)
                x = x[:: max(1, math.ceil(x.numel() / 16384))].contiguous()
                if world_size() > 1:
                    gathered = [torch.empty_like(x) for _ in range(world_size())]
                    dist.all_gather(gathered, x)
                    x = torch.cat(gathered)
                x = x[x >= 0]
                if x.numel():
                    result[prefix + "_abs_p999"] = float(torch.quantile(x.float(), 0.999))
        if writer is not None:
            for k, v in result.items():
                writer.add_scalar(k, v, iteration)
            for k, limit in (
                ("policy/action_raw_abs_max", 100),
                ("train/sim_action_abs_max", 100),
                ("policy/action_clamp_frac", 0.01),
                ("replay/valid_window_frac", 0.05),
            ):
                if k in result and (
                    result[k] < limit if k.startswith("replay/") else result[k] > limit
                ):
                    print(f"[WARN] iteration {iteration} {k}={result[k]:.6g}", flush=True)
        self.peaks.clear()
        self.totals.clear()
        self.samples.clear()
        return result
