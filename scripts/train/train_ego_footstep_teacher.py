#!/usr/bin/env python3
"""Phase 2 demonstration, BC, full-GPU physical PPO, and export entry points."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any


def _n_gpus() -> int:
    try:
        return len(os.listdir("/proc/driver/nvidia/gpus"))
    except OSError:
        return 0


def _pin_gpu_for_torchrun() -> None:
    """Pin each ``torchrun`` rank to its own physical GPU before CUDA/Warp initialize.

    MuJoCo Warp and mjlab always simulate on the first visible CUDA device, so
    ``CUDA_VISIBLE_DEVICES`` must be narrowed per ``LOCAL_RANK`` before importing
    ``torch`` or ``warp`` (matching ``supermimic.scripts.train``).
    """
    if "LOCAL_RANK" not in os.environ or os.environ.get("SM_GPU_PINNED") == "1":
        return
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
        return
    preset = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    avail = preset if preset else [str(i) for i in range(_n_gpus())]
    n_local = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    local_rank = int(os.environ["LOCAL_RANK"])
    if n_local <= len(avail) and (not preset or len(preset) > 1):
        os.environ["CUDA_VISIBLE_DEVICES"] = avail[local_rank]
        os.environ["SM_GPU_PINNED"] = "1"
        try:
            cores = sorted(os.sched_getaffinity(0))
            per = len(cores) // max(1, n_local)
            if per >= 2:
                os.sched_setaffinity(0, set(cores[local_rank * per : (local_rank + 1) * per]))
        except (OSError, ValueError):
            pass


_pin_gpu_for_torchrun()

import numpy as np
import torch

from supermimic.planner.ego_sampler_np import EGO_HIDDEN_DIM
from supermimic.policy.ego_footstep_net import (
    EgoFootstepSamplerNet,
    export_ego_teacher,
)
from supermimic.training.ego_ppo import EGO_TRAIN_MAX_STEPS

ROOT = Path(__file__).resolve().parents[2]
V3_CHECKPOINT = ROOT / "logs/footstep_walk_gen2_stable_2gpu/ckpt_0060000.pt"
LANDABILITY = ROOT / "logs/landability_gen2_stable_nopw/landability_ckpt.pt"
DEPLOY_CONFIG = ROOT / "deploy_artifacts/footstep_walk_gen2_stable_60k/deploy_config.json"


def _json_safe(obj: Any) -> Any:
    """Recursively convert Paths, NumPy values, and non-finite floats for strict JSON."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu()
        return _json_safe(t.item() if t.ndim == 0 else t.tolist())
    return str(obj)


def write_report(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(_json_safe(data), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_json_safe(record), allow_nan=False) + "\n")


def _optional_float(value: str) -> float | None:
    text = str(value).strip().lower()
    if text in ("none", "null", "off", "disable", "disabled"):
        return None
    val = float(text)
    if not math.isfinite(val):
        raise argparse.ArgumentTypeError(f"Expected finite float or 'none', got {value!r}")
    return None if val <= 0.0 else val


def save_teacher(model: EgoFootstepSamplerNet, path: Path, *, stage: str, **extra: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    payload = {
        "stage": str(stage),
        "obs_dim": int(model.obs_dim),
        "teacher": model.state_dict(),
        **extra,
    }
    torch.save(payload, temporary)
    temporary.replace(path)


def load_teacher(
    path: Path, device: str, *, warmstart: bool = False
) -> tuple[EgoFootstepSamplerNet, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = EgoFootstepSamplerNet(int(checkpoint["obs_dim"])).to(device)
    if warmstart:
        model.load_state_dict_warmstart(checkpoint["teacher"])
    else:
        model.load_state_dict(checkpoint["teacher"])
    return model, checkpoint


def save_rl_checkpoint(
    path: Path,
    *,
    model: EgoFootstepSamplerNet,
    critic: torch.nn.Module,
    ref_actor: EgoFootstepSamplerNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    update: int,
    w_kl_bc: float,
    best_score: float,
    best_update: int,
    ema_return: float | None,
    best_at_full_difficulty: bool = False,
    bc_checkpoint: Path | str | None = None,
    bc_checkpoint_sha256: str = "",
    policy_checkpoint_sha256: str = "",
    landability_checkpoint_sha256: str = "",
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Atomically save a full resumable Stage 2 RL checkpoint compatible with ``weights_only=True``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    payload: dict[str, Any] = {
        "stage": "rl",
        "obs_dim": int(model.obs_dim),
        "priv_dim": int(getattr(critic, "priv_dim", 32)),
        "hidden_dim": int(getattr(critic, "hidden_dim", EGO_HIDDEN_DIM)),
        "mlp_hidden": list(getattr(critic, "mlp_hidden", (256, 128))),
        "teacher": model.state_dict(),
        "critic": critic.state_dict(),
        "ref_actor": ref_actor.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "update": int(update),
        "w_kl_bc": float(w_kl_bc),
        "best_score": float(best_score),
        "best_update": int(best_update),
        "ema_return": None if ema_return is None else float(ema_return),
        "best_at_full_difficulty": bool(best_at_full_difficulty),
        "bc_checkpoint": None if bc_checkpoint is None else str(bc_checkpoint),
        "bc_checkpoint_sha256": str(bc_checkpoint_sha256),
        "policy_checkpoint_sha256": str(policy_checkpoint_sha256),
        "landability_checkpoint_sha256": str(landability_checkpoint_sha256),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, temporary)
    temporary.replace(path)


def _make_rl_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    schedule: str,
    total_updates: int,
    min_lr_ratio: float,
    actor_warmup_updates: int = 0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create a proportional actor/critic LR scheduler supporting cosine, constant, and actor warmup."""
    steps = max(1, int(total_updates))
    min_ratio = float(min_lr_ratio)
    warmup = max(0, int(actor_warmup_updates))

    def _base_mult(step_idx: int) -> float:
        if schedule != "cosine" or steps <= 1:
            return 1.0
        prog = min(1.0, max(0.0, float(step_idx) / float(steps - 1)))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    def _actor_mult(step_idx: int) -> float:
        mult = _base_mult(step_idx)
        if warmup > 0 and step_idx < warmup:
            mult *= 0.1 + 0.9 * (float(step_idx) / float(warmup))
        return mult

    if len(optimizer.param_groups) == 2 and warmup > 0:
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=[_actor_mult, _base_mult])
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_base_mult)


def load_rl_checkpoint(
    path: Path,
    *,
    device: str,
    lr_actor: float,
    lr_critic: float,
    lr_schedule: str,
    total_updates: int,
    min_lr_ratio: float,
    fallback_bc_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Load a Stage 2 RL checkpoint restoring actor, critic, frozen ref_actor, optimizer, and scheduler."""
    from supermimic.imagination.footstep_wm_backend import freeze_module
    from supermimic.training.ego_ppo import EGO_PRIV_STATE_DIM, EgoAsymmetricCritic

    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get("stage") != "rl":
        raise ValueError(f"Expected Stage 2 RL checkpoint for --resume, got stage={ckpt.get('stage')!r}")

    obs_dim = int(ckpt["obs_dim"])
    priv_dim = int(ckpt.get("priv_dim", EGO_PRIV_STATE_DIM))
    hidden_dim = int(ckpt.get("hidden_dim", EGO_HIDDEN_DIM))
    mlp_hidden = tuple(int(w) for w in ckpt.get("mlp_hidden", (256, 128)))

    model = EgoFootstepSamplerNet(obs_dim).to(device)
    model.load_state_dict(ckpt["teacher"])

    critic = EgoAsymmetricCritic(
        hidden_dim=hidden_dim, priv_dim=priv_dim, mlp_hidden=mlp_hidden
    ).to(device)
    if "critic" in ckpt:
        critic.load_state_dict(ckpt["critic"])

    ref_actor = EgoFootstepSamplerNet(obs_dim).to(device)
    if "ref_actor" in ckpt:
        ref_actor.load_state_dict(ckpt["ref_actor"])
    else:
        bc_src = ckpt.get("bc_checkpoint")
        bc_path = Path(bc_src) if bc_src else fallback_bc_checkpoint
        if bc_path is None or not bc_path.is_file():
            raise ValueError(
                f"Resume checkpoint {path} missing embedded 'ref_actor' state_dict and no valid "
                "BC checkpoint was found to reconstruct it."
            )
        bc_model, _ = load_teacher(bc_path, device)
        ref_actor.load_state_dict(bc_model.state_dict())
    freeze_module(ref_actor)

    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.parameters()), "lr": float(lr_actor)},
            {"params": list(critic.parameters()), "lr": float(lr_critic)},
        ]
    )
    scheduler = _make_rl_lr_scheduler(
        optimizer,
        schedule=lr_schedule,
        total_updates=total_updates,
        min_lr_ratio=min_lr_ratio,
    )
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
        # Re-align active param-group LRs with the current schedule & restored last_epoch.
        for pg, base_lr, fn in zip(
            optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas, strict=True
        ):
            pg["lr"] = float(base_lr * fn(scheduler.last_epoch))
        scheduler._last_lr = [float(pg["lr"]) for pg in optimizer.param_groups]

    start_update = int(ckpt.get("update", 0))
    return {
        "model": model,
        "critic": critic,
        "ref_actor": ref_actor,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "start_update": start_update,
        "w_kl_bc": float(ckpt.get("w_kl_bc", 0.015)),
        "best_score": float(ckpt.get("best_score", float("-inf"))),
        "best_update": int(ckpt.get("best_update", 0)),
        "ema_return": ckpt.get("ema_return"),
        "best_at_full_difficulty": bool(ckpt.get("best_at_full_difficulty", False)),
        "bc_checkpoint": ckpt.get("bc_checkpoint"),
        "bc_checkpoint_sha256": str(ckpt.get("bc_checkpoint_sha256", "")),
        "checkpoint": ckpt,
    }


def _export_named_teacher(
    model: EgoFootstepSamplerNet,
    out_dir: Path,
    *,
    stem: str = "teacher_best",
    verify: bool = True,
) -> dict[str, float | int]:
    """Export ``<stem>.npz`` and ``<stem>.onnx`` atomically without clobbering ``teacher.*``."""
    tmp_dir = out_dir / f"_{stem}_export"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    try:
        report = export_ego_teacher(model, tmp_dir, verify=verify)
        (tmp_dir / "teacher.npz").replace(out_dir / f"{stem}.npz")
        (tmp_dir / "teacher.onnx").replace(out_dir / f"{stem}.onnx")
        return report
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _demo_lengths(data: Mapping[str, np.ndarray]) -> dict[str, int]:
    mask = data["mask"]
    return {
        "max_demo_steps": int((mask & ~data["event"]).sum(axis=0).max()),
        "max_demo_decisions": int(mask.sum(axis=0).max()),
    }


def run_bc(args: argparse.Namespace) -> None:
    from supermimic.training.ego_imitation import imitation_loss

    t_start = time.perf_counter()
    with np.load(args.dataset, allow_pickle=False) as file:
        dataset = {key: file[key] for key in file.files}
    valid = dataset["validation"]
    model = EgoFootstepSamplerNet(int(dataset["obs_state"].shape[-1])).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(args.updates)),
        eta_min=float(args.lr) * float(args.min_lr_ratio),
    )
    rng = np.random.default_rng(args.seed)
    training = np.flatnonzero(~valid)
    validation = np.flatnonzero(valid)
    if len(training) == 0 or len(validation) == 0:
        raise ValueError("The demonstration dataset must contain both scene-seed splits")

    def make_batch(indices: np.ndarray) -> dict[str, torch.Tensor]:
        # A step can include extra decisions. Trim only the all-padding suffix.
        end = np.flatnonzero(dataset["mask"][:, indices].any(axis=1))[-1] + 1
        return {
            key: torch.as_tensor(
                x[:end, indices],
                device=args.device,
                dtype=(torch.float32 if key == "local_grid" else None),
            )
            for key, x in dataset.items()
            if x.ndim >= 2
        }

    def evaluate_validation() -> float:
        model.eval()
        with torch.inference_mode():
            val_losses = [
                float(
                    imitation_loss(
                        model,
                        make_batch(validation[i : i + args.batch]),
                        augment=False,
                    ).item()
                )
                for i in range(0, len(validation), args.batch)
            ]
        model.train()
        return float(np.mean(val_losses))

    losses: list[float] = []
    eval_history: list[dict[str, float | int]] = []
    best_val_loss = float("inf")
    best_update = 0
    best_state: dict[str, torch.Tensor] | None = None
    final_val_loss = float("inf")

    model.train()
    for update_idx in range(1, int(args.updates) + 1):
        indices = rng.choice(training, size=min(len(training), args.batch), replace=False)
        loss = imitation_loss(
            model,
            make_batch(indices),
            augment=True,
            obs_noise_std=float(args.obs_noise_std),
            xi_noise_std=float(args.xi_noise_std),
            xi_dropout_prob=float(args.xi_dropout_prob),
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = float(loss.item())
        losses.append(train_loss)

        if update_idx % int(args.eval_every) == 0 or update_idx == int(args.updates):
            val_loss = evaluate_validation()
            final_val_loss = val_loss
            elapsed_s = float(time.perf_counter() - t_start)
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                best_update = update_idx
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save_teacher(
                    model,
                    args.out / "stage1_best.pt",
                    stage="bc",
                    update=update_idx,
                    val_loss=val_loss,
                    best_val_loss=best_val_loss,
                )
            entry = {
                "update": update_idx,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": cur_lr,
                "elapsed_s": elapsed_s,
            }
            eval_history.append(entry)
            print(
                f"[bc update {update_idx:04d}/{args.updates}] "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"best_val={best_val_loss:.4f}@{best_update} "
                f"lr={cur_lr:.2e} elapsed={elapsed_s:.1f}s"
                + (" *" if improved else ""),
                flush=True,
            )

    save_teacher(
        model,
        args.out / "stage1_last.pt",
        stage="bc",
        update=int(args.updates),
        val_loss=final_val_loss,
        best_val_loss=best_val_loss,
        best_update=best_update,
    )
    if best_state is not None:
        model.load_state_dict({k: v.to(args.device) for k, v in best_state.items()})
    save_teacher(
        model,
        args.out / "stage1.pt",
        stage="bc",
        update=best_update,
        val_loss=best_val_loss,
        best_val_loss=best_val_loss,
        best_update=best_update,
    )

    total_elapsed_s = float(time.perf_counter() - t_start)
    metrics = {
        "bc_losses": losses,
        "validation_loss": final_val_loss,
        "best_val_loss": best_val_loss,
        "best_update": best_update,
        "eval_history": eval_history,
        "train_seeds": dataset["seed"][training].tolist(),
        "validation_seeds": dataset["seed"][validation].tolist(),
        "event_fraction": float(dataset["event"].sum() / dataset["mask"].sum()),
        **_demo_lengths(dataset),
        "elapsed_s": total_elapsed_s,
    }
    write_report(args.out / "bc.json", {**metrics, "args": vars(args)})
    print(
        json.dumps(
            {
                "stage": "bc",
                "updates": int(args.updates),
                "final_train_loss": losses[-1],
                "validation_loss": final_val_loss,
                "best_val_loss": best_val_loss,
                "best_update": best_update,
                "elapsed_s": total_elapsed_s,
            }
        ),
        flush=True,
    )


def _contact_obstacles(sim: Any, geom_ids: Any, batch: int) -> torch.Tensor:
    import warp as wp

    data = sim.wp_data
    contacts = data.contact
    device = wp.to_torch(contacts.worldid).device
    count = wp.to_torch(data.nacon).reshape(-1)[0]
    geom = wp.to_torch(contacts.geom)
    active = torch.arange(geom.shape[0], device=device) < count
    slots = (
        geom_ids
        if isinstance(geom_ids, torch.Tensor)
        else torch.as_tensor(geom_ids, device=device, dtype=geom.dtype)
    )
    if slots.device != device or slots.dtype != geom.dtype:
        slots = slots.to(device=device, dtype=geom.dtype)
    involved = ((geom >= slots.min()) & (geom <= slots.max())).any(dim=-1)
    worlds = wp.to_torch(contacts.worldid)
    counts = torch.zeros(batch, device=device)
    counts.scatter_add_(
        0,
        worlds.long().clamp(0, batch - 1),
        (active & involved & (wp.to_torch(contacts.dist) <= 0)).float(),
    )
    return counts


def _curriculum_progress(
    update_idx: int,
    total_updates: int,
    warmup_frac: float,
    ramp_frac: float,
) -> float:
    """Compute clamped ``[0, 1]`` curriculum progress for 0-based ``update_idx``."""
    frac = float(update_idx) / float(max(1, int(total_updates) - 1))
    raw = (frac - float(warmup_frac)) / max(float(ramp_frac), 1.0e-6)
    return float(min(1.0, max(0.0, raw)))


def _update_best_selection(
    *,
    mean_return: float,
    ema_return: float | None,
    ema_alpha: float,
    best_score: float,
    best_update: int,
    best_at_full_difficulty: bool,
    update_num: int,
    total_updates: int,
    cur_prog: float,
    curriculum_active: bool,
) -> tuple[float, float, int, bool, bool]:
    """Return ``(ema_return, best_score, best_update, best_at_full_difficulty, is_best)``."""
    reached_full = cur_prog >= 1.0 - 1.0e-6
    if curriculum_active:
        if reached_full and not best_at_full_difficulty:
            # First update at full difficulty: reset EMA & best tracker cleanly.
            new_ema = float(mean_return)
            return new_ema, new_ema, int(update_num), True, True
        new_ema = (
            float(mean_return)
            if ema_return is None
            else (1.0 - float(ema_alpha)) * float(ema_return)
            + float(ema_alpha) * float(mean_return)
        )
        if reached_full:
            if new_ema > float(best_score):
                return new_ema, new_ema, int(update_num), True, True
            return new_ema, float(best_score), int(best_update), True, False
        # Still ramping curriculum: do not lock mid-curriculum best unless final update fallback
        if int(update_num) >= int(total_updates) and int(best_update) == 0:
            return new_ema, new_ema, int(update_num), False, True
        return new_ema, float(best_score), int(best_update), bool(best_at_full_difficulty), False

    # No curriculum active (e.g. total_updates == 1 or identical start/end ranges or ramp=warmup=0)
    new_ema = (
        float(mean_return)
        if ema_return is None
        else (1.0 - float(ema_alpha)) * float(ema_return)
        + float(ema_alpha) * float(mean_return)
    )
    if new_ema > float(best_score):
        return (
            new_ema,
            new_ema,
            int(update_num),
            bool(best_at_full_difficulty or reached_full),
            True,
        )
    return (
        new_ema,
        float(best_score),
        int(best_update),
        bool(best_at_full_difficulty or reached_full),
        False,
    )


def _aggregate_rollout_report_ddp(
    report: Mapping[str, Any],
    *,
    device: str,
    world: int,
    global_batch: int,
    local_batch: int,
) -> dict[str, Any]:
    """Aggregate per-rank rollout ``report`` into exact global metrics across DDP ranks."""
    if world <= 1:
        out = dict(report)
        out["world_size"] = 1
        out["global_batch"] = int(global_batch)
        out["local_batch"] = int(local_batch)
        out["global_env_steps_per_s"] = float(report.get("env_steps_per_s", 0.0))
        return out

    import torch.distributed as dist

    from supermimic.training.distributed import reduce_tensor

    local_decisions = float(report.get("total_decisions", 0))
    local_within = float(report.get("within_step_decision_frac", 0.0)) * local_decisions
    local_cpa = float(report.get("cpa_midstep_decision_frac", 0.0)) * local_decisions
    local_esdf = float(report.get("esdf_midstep_decision_frac", 0.0)) * local_decisions
    local_vel_env = float(report.get("vel_env_nonzero_frac", 0.0)) * local_decisions
    local_vel_cell = float(report.get("vel_cell_nonzero_frac", 0.0)) * local_decisions
    local_vel_abs = float(report.get("vel_abs_nz_sum", 0.0))
    local_vel_cnt = float(report.get("vel_cnt_nz_sum", 0.0))
    local_pviol = float(report.get("plan_viol_rate", 0.0)) * local_decisions

    mean_keys = (
        "density_target_mean",
        "mean_touchdowns",
        "mean_decisions",
        "contact_rate",
        "contact_ticks_mean",
        "fall_rate",
        "goal_reach_rate",
        "completion_rate",
        "mean_return",
    )
    reward_comp = report.get("reward_components", {})
    comp_keys = sorted(reward_comp.keys())
    sum_vals: list[float] = [
        float(report.get("total_touchdowns", 0)),
        local_decisions,
        local_within,
        float(report.get("env_steps", 0)),
        float(report.get("env_steps_per_s", 0.0)),
        float(report.get("nonfinite_envs", 0)),
        local_pviol,
        local_cpa,
        local_esdf,
        local_vel_env,
        local_vel_cell,
        local_vel_abs,
        local_vel_cnt,
    ]
    sum_vals.extend(float(report.get(k, 0.0)) for k in mean_keys)
    sum_vals.extend(float(reward_comp.get(k, 0.0)) for k in comp_keys)

    sum_t = torch.tensor(sum_vals, device=device, dtype=torch.float64)
    reduce_tensor(sum_t, op=dist.ReduceOp.SUM)
    sum_list = sum_t.cpu().tolist()

    max_t = torch.tensor(
        [
            float(report.get("max_touchdowns", 0)),
            float(report.get("max_decisions_used", 0)),
            float(report.get("setup_time_s", 0.0)),
            float(report.get("rollout_time_s", 0.0)),
            float(report.get("total_time_s", 0.0)),
        ],
        device=device,
        dtype=torch.float64,
    )
    reduce_tensor(max_t, op=dist.ReduceOp.MAX)
    max_list = max_t.cpu().tolist()

    min_t = torch.tensor(
        [float(report.get("min_touchdowns", 0))], device=device, dtype=torch.float64
    )
    reduce_tensor(min_t, op=dist.ReduceOp.MIN)
    min_td = round(float(min_t[0].item()))

    inv_w = 1.0 / float(world)
    global_td = round(sum_list[0])
    global_dec = round(sum_list[1])
    global_within = float(sum_list[2])
    global_env_steps = round(sum_list[3])
    global_sps = round(float(sum_list[4]), 1)

    global_nonfinite = round(sum_list[5])
    global_pviol = float(sum_list[6])
    global_cpa = float(sum_list[7])
    global_esdf = float(sum_list[8])
    global_vel_env = float(sum_list[9])
    global_vel_cell = float(sum_list[10])
    global_vel_abs = float(sum_list[11])
    global_vel_cnt = float(sum_list[12])
    off = 13
    reduced_means: dict[str, float] = {}
    for idx, key in enumerate(mean_keys):
        reduced_means[key] = float(sum_list[off + idx]) * inv_w
    off += len(mean_keys)

    reduced_comp: dict[str, float] = {}
    for idx, key in enumerate(comp_keys):
        reduced_comp[key] = float(sum_list[off + idx]) * inv_w

    return {
        "batch": int(global_batch),
        "world_size": int(world),
        "global_batch": int(global_batch),
        "local_batch": int(local_batch),
        "steps_target": int(report.get("steps_target", 0)),
        "curriculum_progress": float(report.get("curriculum_progress", 0.0)),
        "density_target_mean": reduced_means["density_target_mean"],
        "total_touchdowns": global_td,
        "mean_touchdowns": reduced_means["mean_touchdowns"],
        "min_touchdowns": min_td,
        "max_touchdowns": round(max_list[0]),
        "total_decisions": global_dec,
        "mean_decisions": reduced_means["mean_decisions"],
        "decision_capacity": int(report["decision_capacity"]),
        "max_decisions_used": round(max_list[1]),
        "within_step_decision_frac": float(global_within / max(float(global_dec), 1.0)),
        "cpa_midstep_decision_frac": float(global_cpa / max(float(global_dec), 1.0)),
        "esdf_midstep_decision_frac": float(global_esdf / max(float(global_dec), 1.0)),
        "vel_env_nonzero_frac": float(global_vel_env / max(float(global_dec), 1.0)),
        "vel_cell_nonzero_frac": float(global_vel_cell / max(float(global_dec), 1.0)),
        "vel_nonzero_abs_mean": float(global_vel_abs / max(global_vel_cnt, 1.0)),
        "plan_viol_rate": float(global_pviol / max(float(global_dec), 1.0)),
        "contact_rate": reduced_means["contact_rate"],
        "contact_ticks_mean": reduced_means["contact_ticks_mean"],
        "fall_rate": reduced_means["fall_rate"],
        "nonfinite_envs": global_nonfinite,
        "goal_reach_rate": reduced_means["goal_reach_rate"],
        "completion_rate": reduced_means["completion_rate"],
        "mean_return": reduced_means["mean_return"],
        "reward_components": reduced_comp,
        "control_ticks": int(report.get("control_ticks", 0)),
        "env_steps": global_env_steps,
        "setup_time_s": round(float(max_list[2]), 4),
        "rollout_time_s": round(float(max_list[3]), 4),
        "total_time_s": round(float(max_list[4]), 4),
        "env_steps_per_s": global_sps,
        "global_env_steps_per_s": global_sps,
    }


def run_rl(args: argparse.Namespace) -> None:
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    import torch.distributed as dist

    from supermimic.imagination.footstep_wm_backend import (
        WorldModelRolloutBackend,
        build_live_footstep_env,
        compute_file_sha256,
        freeze_module,
        load_v3_models_from_checkpoint,
        load_validated_landability_head,
        snapshot_module_checksums,
        verify_module_unchanged,
    )
    from supermimic.training.distributed import (
        broadcast_params,
        finalize,
        init_distributed,
        reduce_tensor,
    )
    from supermimic.training.ego_physical_rollout import (
        LayoutPrefetcher,
        collect_physics_gpu,
        interpolate_curriculum_ranges,
    )
    from supermimic.training.ego_ppo import (
        EGO_PRIV_STATE_DIM,
        EgoAsymmetricCritic,
        EgoPPOConfig,
        ppo_update_batched,
    )

    rank, local_rank, world = init_distributed()
    is_ddp = world > 1
    is_main = rank == 0

    tb_writer: Any = None
    env: Any = None
    prefetcher: LayoutPrefetcher | None = None
    normal_exit = False

    try:
        device = (
            f"cuda:{local_rank}"
            if is_ddp and str(args.device).startswith("cuda")
            else str(args.device)
        )
        global_batch = int(args.batch)
        if global_batch % world != 0:
            raise ValueError(
                f"Global --batch ({global_batch}) must be divisible by world_size ({world})"
            )
        local_batch = global_batch // world
        layout_workers = min(16, max(4, (os.cpu_count() or 8) // (2 * world)))
        layout_workers = max(1, min(layout_workers, local_batch))

        density_range_start = (float(args.density_start_min), float(args.density_start_max))
        density_range_end = (float(args.density_end_min), float(args.density_end_max))
        curriculum_cfg: dict[str, Any] = {
            "density_range_start": [density_range_start[0], density_range_start[1]],
            "density_range_end": [density_range_end[0], density_range_end[1]],
            "warmup_frac": float(args.curriculum_warmup_frac),
            "ramp_frac": float(args.curriculum_ramp_frac),
        }

        curriculum_active = (
            int(args.updates) > 1
            and (
                float(args.curriculum_warmup_frac) > 0.0
                or float(args.curriculum_ramp_frac) > 0.0
            )
            and density_range_start != density_range_end
        )

        if is_main:
            args.out.mkdir(parents=True, exist_ok=True)
            print(
                f"[rl] world_size={world} global_batch={global_batch} "
                f"local_batch={local_batch} device={device} "
                f"layout_workers={layout_workers}/rank "
                f"density=({density_range_start[0]:.2f}..{density_range_start[1]:.2f}->"
                f"{density_range_end[0]:.2f}..{density_range_end[1]:.2f}) "
                f"warmup={args.curriculum_warmup_frac:.2f} ramp={args.curriculum_ramp_frac:.2f} "
                f"phys_dr={bool(args.physics_dr)}",
                flush=True,
            )

        t_start = time.perf_counter()
        resumed_from: Path | None = args.resume
        finetune_from: Path | None = getattr(args, "finetune_from", None)
        bc_checkpoint_path: Path | None = args.checkpoint
        bc_ckpt_sha = ""
        actor_warmup_updates = int(getattr(args, "actor_warmup_updates", 0))
        low_frac = float(getattr(args, "low_frac", 0.38))
        dyn_frac = float(getattr(args, "dyn_frac", 0.22))
        corridor_dyn_prob_start = float(getattr(args, "corridor_dyn_prob_start", 0.25))
        corridor_dyn_prob = float(getattr(args, "corridor_dyn_prob", 0.60))
        path_low_pillar_prob_start = float(getattr(args, "path_low_pillar_prob_start", 0.0))
        path_low_pillar_prob = float(getattr(args, "path_low_pillar_prob", 0.40))
        w_contact = float(getattr(args, "w_contact", 1.0))
        w_fall = float(getattr(args, "w_fall", 4.5))
        w_clr_phys_body = float(getattr(args, "w_clr_phys_body", 2.0))
        w_clr_phys_leg = float(getattr(args, "w_clr_phys_leg", 3.5))
        clr_phys_leg_thresh_m = float(getattr(args, "clr_phys_leg_thresh_m", 0.12))
        plan_foot_buffer_m = float(getattr(args, "plan_foot_buffer_m", 0.04))
        plan_front_emphasis = bool(getattr(args, "plan_front_emphasis", True))
        plan_rate_normalize = bool(getattr(args, "plan_rate_normalize", True))
        progress_speed_cap_mps = float(getattr(args, "progress_speed_cap_mps", 0.58))
        use_hwm_progress = bool(getattr(args, "use_hwm_progress", True))
        w_hesitation = float(getattr(args, "w_hesitation", 0.80))
        hesitation_speed_thresh_mps = float(getattr(args, "hesitation_speed_thresh_mps", 0.14))
        w_stall_window = float(getattr(args, "w_stall_window", 0.50))
        stall_window_s = float(getattr(args, "stall_window_s", 2.0))
        w_near_obs_stride = float(getattr(args, "w_near_obs_stride", 0.80))
        w_crossover_margin = float(getattr(args, "w_crossover_margin", 1.5))
        crossover_margin_thresh_m = float(getattr(args, "crossover_margin_thresh_m", 0.165))
        cpa_midstep_trigger = bool(getattr(args, "cpa_midstep_trigger", False))
        cpa_sigma_v = float(getattr(args, "cpa_sigma_v", 0.04))
        cpa_speed_thresh_mps = float(getattr(args, "cpa_speed_thresh_mps", 0.10))
        vel_noise_std = float(getattr(args, "vel_noise_std", 0.05))
        vel_drop_prob = float(getattr(args, "vel_drop_prob", 0.18))
        vel_warmstart_npz: Path | None = getattr(args, "vel_warmstart_npz", None)
        ft_expand_info: tuple[int, int] | None = None

        if resumed_from is not None and finetune_from is not None:
            raise ValueError("Specify at most one of --resume and --finetune-from")

        if resumed_from is not None:
            state = load_rl_checkpoint(
                resumed_from,
                device=device,
                lr_actor=args.lr,
                lr_critic=args.lr_critic,
                lr_schedule=args.lr_schedule,
                total_updates=args.updates,
                min_lr_ratio=args.min_lr_ratio,
                fallback_bc_checkpoint=bc_checkpoint_path,
            )
            model: EgoFootstepSamplerNet = state["model"]
            critic: EgoAsymmetricCritic = state["critic"]
            ref_actor: EgoFootstepSamplerNet = state["ref_actor"]
            optimizer: torch.optim.Optimizer = state["optimizer"]
            scheduler: torch.optim.lr_scheduler.LambdaLR = state["scheduler"]
            start_update = int(state["start_update"])
            cur_w_kl_bc = float(state["w_kl_bc"])
            best_score = float(state["best_score"])
            best_update = int(state["best_update"])
            ema_return: float | None = state["ema_return"]
            best_at_full_difficulty = bool(state["best_at_full_difficulty"])
            if state["bc_checkpoint"] is not None:
                bc_checkpoint_path = Path(state["bc_checkpoint"])
            bc_ckpt_sha = str(state["bc_checkpoint_sha256"])
        elif finetune_from is not None:
            ft_ckpt = torch.load(finetune_from, map_location=device, weights_only=True)
            if ft_ckpt.get("stage") != "rl":
                raise ValueError(
                    f"Expected Stage 2 RL checkpoint for --finetune-from, got stage={ft_ckpt.get('stage')!r}"
                )
            obs_dim_ft = int(ft_ckpt["obs_dim"])
            priv_dim_ft = int(ft_ckpt.get("priv_dim", EGO_PRIV_STATE_DIM))
            hidden_dim_ft = int(ft_ckpt.get("hidden_dim", EGO_HIDDEN_DIM))
            mlp_hidden_ft = tuple(int(w) for w in ft_ckpt.get("mlp_hidden", (256, 128)))
            model = EgoFootstepSamplerNet(obs_dim_ft).to(device)
            ft_expand_info = model.load_state_dict_warmstart(
                ft_ckpt["teacher"], vel_warmstart_npz=vel_warmstart_npz
            )
            critic = EgoAsymmetricCritic(
                hidden_dim=hidden_dim_ft, priv_dim=priv_dim_ft, mlp_hidden=mlp_hidden_ft
            ).to(device)
            if "critic" in ft_ckpt:
                critic.load_state_dict(ft_ckpt["critic"])
            # Anchor KL trust region to the pre-trained Stage 2 RL teacher (preserves docking & gait).
            ref_actor = freeze_module(deepcopy(model).to(device))
            bc_checkpoint_path = finetune_from
            bc_ckpt_sha = compute_file_sha256(finetune_from)
            optimizer = torch.optim.AdamW(
                [
                    {"params": list(model.parameters()), "lr": float(args.lr)},
                    {"params": list(critic.parameters()), "lr": float(args.lr_critic)},
                ]
            )
            scheduler = _make_rl_lr_scheduler(
                optimizer,
                schedule=args.lr_schedule,
                total_updates=args.updates,
                min_lr_ratio=args.min_lr_ratio,
                actor_warmup_updates=actor_warmup_updates,
            )
            start_update = 0
            cur_w_kl_bc = float(args.w_kl_bc)
            best_score = float("-inf")
            best_update = 0
            ema_return = None
            best_at_full_difficulty = False
        else:
            if bc_checkpoint_path is None:
                raise ValueError(
                    "Stage 2 RL requires --checkpoint (Stage 1 BC), --resume, or --finetune-from"
                )
            model, checkpoint = load_teacher(
                bc_checkpoint_path, device, warmstart=bool(getattr(args, "warmstart", False))
            )
            if checkpoint.get("stage") != "bc":
                raise ValueError(
                    f"Stage 2 expects a Stage 1 BC checkpoint, got stage={checkpoint.get('stage')!r}"
                )
            bc_ckpt_sha = compute_file_sha256(bc_checkpoint_path)
            ref_actor = freeze_module(deepcopy(model).to(device))
            critic = EgoAsymmetricCritic(
                hidden_dim=EGO_HIDDEN_DIM, priv_dim=EGO_PRIV_STATE_DIM
            ).to(device)
            optimizer = torch.optim.AdamW(
                [
                    {"params": list(model.parameters()), "lr": float(args.lr)},
                    {"params": list(critic.parameters()), "lr": float(args.lr_critic)},
                ]
            )
            scheduler = _make_rl_lr_scheduler(
                optimizer,
                schedule=args.lr_schedule,
                total_updates=args.updates,
                min_lr_ratio=args.min_lr_ratio,
                actor_warmup_updates=actor_warmup_updates,
            )
            start_update = 0
            cur_w_kl_bc = float(args.w_kl_bc)
            best_score = float("-inf")
            best_update = 0
            ema_return = None
            best_at_full_difficulty = False

        if is_ddp:
            broadcast_params(model, src=0)
            broadcast_params(critic, src=0)
            broadcast_params(ref_actor, src=0)
            meta = torch.tensor(
                [
                    float(start_update),
                    float(cur_w_kl_bc),
                    0.0 if not math.isfinite(best_score) else float(best_score),
                    1.0 if math.isfinite(best_score) else 0.0,
                    float(best_update),
                    0.0 if ema_return is None else float(ema_return),
                    0.0 if ema_return is None else 1.0,
                    1.0 if best_at_full_difficulty else 0.0,
                ],
                device=device,
                dtype=torch.float64,
            )
            dist.broadcast(meta, src=0)
            start_update = round(float(meta[0].item()))
            cur_w_kl_bc = float(meta[1].item())
            best_score = float(meta[2].item()) if float(meta[3].item()) > 0.5 else float("-inf")
            best_update = round(float(meta[4].item()))
            ema_return = float(meta[5].item()) if float(meta[6].item()) > 0.5 else None
            best_at_full_difficulty = float(meta[7].item()) > 0.5

        if resumed_from is not None and is_main:
            print(
                f"[rl] Resumed from {resumed_from} at update={start_update} "
                f"(w_kl_bc={cur_w_kl_bc:.4f}, best_score={best_score:.4f}@{best_update}); "
                "note: rl_metrics.jsonl is append-only on resume, deduplicate by 'update' when analyzing",
                flush=True,
            )
        elif finetune_from is not None and is_main:
            print(
                f"[rl] Fine-tuning from {finetune_from} (ref_actor anchored to source, "
                f"actor_warmup={actor_warmup_updates}, low_frac={low_frac:.2f}, dyn_frac={dyn_frac:.2f}, "
                f"corr_dyn={corridor_dyn_prob_start:.2f}->{corridor_dyn_prob:.2f}, "
                f"path_low={path_low_pillar_prob_start:.2f}->{path_low_pillar_prob:.2f}, "
                f"foot_buf={plan_foot_buffer_m:.2f}, front_emp={plan_front_emphasis}, "
                f"rate_norm={plan_rate_normalize}, v_cap={progress_speed_cap_mps:.2f}, "
                f"hwm={use_hwm_progress}, w_hes={w_hesitation:.2f}@{hesitation_speed_thresh_mps:.2f}, "
                f"stall_win={w_stall_window:.2f}@{stall_window_s:.1f}s, "
                f"w_stride={w_near_obs_stride:.2f}, w_xov={w_crossover_margin:.2f}@{crossover_margin_thresh_m:.3f}, "
                f"cpa_trig={cpa_midstep_trigger}(sig={cpa_sigma_v:.2f},v>={cpa_speed_thresh_mps:.2f}), "
                f"vel_dr=(n={vel_noise_std:.3f},drop={vel_drop_prob:.2f}), "
                f"conv0_expand={ft_expand_info}(vel_ws={vel_warmstart_npz}), "
                f"w_clr={args.w_clearance:.2f}, w_cnt={w_contact:.2f}, w_fall={w_fall:.2f}, "
                f"w_phys={w_clr_phys_body:.1f}/{w_clr_phys_leg:.1f}@{clr_phys_leg_thresh_m:.2f})",
                flush=True,
            )

        # Distinct per-rank RNG after bit-identical parameter broadcast.
        torch.manual_seed(int(args.seed) + rank * 997)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed(int(args.seed) + rank * 997)

        def _rank_seed(update_idx: int) -> int:
            return int(args.seed) + int(update_idx) * 10007 + int(rank) * 997

        def _submit_prefetch(update_idx: int) -> None:
            if prefetcher is None or update_idx >= int(args.updates):
                return
            prog = _curriculum_progress(
                update_idx,
                int(args.updates),
                float(args.curriculum_warmup_frac),
                float(args.curriculum_ramp_frac),
            )
            _, d_range = interpolate_curriculum_ranges(
                prog,
                density_range_start=density_range_start,
                density_range_end=density_range_end,
            )
            cur_corr = (1.0 - prog) * corridor_dyn_prob_start + prog * corridor_dyn_prob
            cur_low_p = (1.0 - prog) * path_low_pillar_prob_start + prog * path_low_pillar_prob
            prefetcher.submit(
                _rank_seed(update_idx),
                local_batch,
                density_range=d_range,
                low_frac=low_frac,
                dyn_frac=dyn_frac,
                corridor_dyn_prob=cur_corr,
                path_low_pillar_prob=cur_low_p,
            )

        prefetcher = LayoutPrefetcher(layout_workers=layout_workers)
        if start_update < int(args.updates):
            _submit_prefetch(start_update)

        assets = load_v3_models_from_checkpoint(args.policy, device=device)
        landability, _, land_sha = load_validated_landability_head(
            str(args.landability),
            no_landability=False,
            expected_policy_ckpt_sha=assets["policy_ckpt_sha"],
            require_sha_match=True,
            device=device,
        )
        world_model = WorldModelRolloutBackend(
            assets["wm"],
            assets["policy"],
            assets["heads"],
            assets["target_critic"],
            imag_step=assets["imag_step"],
        )

        world_snapshot = world_model.snapshot_checksums()
        policy_snapshot = snapshot_module_checksums(assets["policy"])
        land_snapshot = snapshot_module_checksums(landability)
        ref_snapshot = snapshot_module_checksums(ref_actor)

        def _verify_all_frozen() -> None:
            world_model.verify_unchanged(world_snapshot, raise_on_diff=True)
            verify_module_unchanged(
                assets["policy"], policy_snapshot, name="policy", raise_on_diff=True
            )
            verify_module_unchanged(
                landability, land_snapshot, name="landability", raise_on_diff=True
            )
            verify_module_unchanged(ref_actor, ref_snapshot, name="ref_actor", raise_on_diff=True)

        ppo_cfg = EgoPPOConfig(
            epochs=int(args.epochs),
            num_minibatches=int(args.num_minibatches),
            ent_coef_discrete=float(args.ent_coef_discrete),
            ent_coef_continuous=float(args.ent_coef_continuous),
            w_kl_bc=cur_w_kl_bc,
            kl_bc_target=args.kl_bc_target,
            terminal_kl_boost=args.terminal_kl_boost,
            terminal_kl_radius_m=args.terminal_kl_radius_m,
            target_kl=args.target_kl,
        )

        metrics_jsonl_path = args.out / "rl_metrics.jsonl"
        if is_main and resumed_from is None and metrics_jsonl_path.exists():
            metrics_jsonl_path.unlink()

        if is_main and args.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                tb_writer = SummaryWriter(log_dir=str(args.out / "tb"))
            except ImportError:
                print(
                    "[rl] WARNING: --tensorboard requested but tensorboard is not installed; skipping.",
                    flush=True,
                )

        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        env = build_live_footstep_env(
            assets["config"],
            num_envs=local_batch,
            device=device,
            seed=_rank_seed(start_update),
            ego_clutter=True,
            domain_randomization=bool(args.physics_dr),
            obs_noise=bool(args.physics_dr),
        )

        ppo_gen = torch.Generator(device=device)
        ppo_gen.manual_seed(int(args.seed) + 10_007 + start_update + rank * 997)

        ema_alpha = float(args.ema_alpha)
        save_every = int(args.save_every)
        freeze_check_every = max(1, min(10, save_every if save_every > 0 else 10))
        frozen_checks_count = 0

        best_export_report: dict[str, float | int] | None = None
        last_metrics: dict[str, Any] = {}
        rollout_times: list[float] = []
        ppo_times: list[float] = []
        update_times: list[float] = []
        total_env_steps = 0
        updates_ran = 0
        completed_updates = start_update

        for update_idx in range(start_update, int(args.updates)):
            update_num = update_idx + 1
            t_upd = time.perf_counter()

            cur_prog = _curriculum_progress(
                update_idx,
                int(args.updates),
                float(args.curriculum_warmup_frac),
                float(args.curriculum_ramp_frac),
            )
            _, cur_density_range = interpolate_curriculum_ranges(
                cur_prog,
                density_range_start=density_range_start,
                density_range_end=density_range_end,
            )

            # Prefetch update u+1 layouts in background while GPU runs update u rollout + PPO.
            _submit_prefetch(update_idx + 1)

            model.eval()
            critic.eval()
            rollout_batch, local_report = collect_physics_gpu(
                env,
                assets["policy"],
                world_model,
                landability,
                model,
                critic,
                seed=_rank_seed(update_idx),
                steps=int(args.steps),
                sensor_dr=bool(args.sensor_dr),
                contact_obstacles=None,
                w_wm=float(args.w_wm),
                w_landability=float(args.w_landability),
                w_clearance=float(args.w_clearance),
                w_contact=w_contact,
                w_fall=w_fall,
                w_clr_phys_body=w_clr_phys_body,
                w_clr_phys_leg=w_clr_phys_leg,
                clr_phys_leg_thresh_m=clr_phys_leg_thresh_m,
                plan_foot_buffer_m=plan_foot_buffer_m,
                plan_front_emphasis=plan_front_emphasis,
                plan_rate_normalize=plan_rate_normalize,
                progress_speed_cap_mps=progress_speed_cap_mps,
                use_hwm_progress=use_hwm_progress,
                w_hesitation=w_hesitation,
                hesitation_speed_thresh_mps=hesitation_speed_thresh_mps,
                w_stall_window=w_stall_window,
                stall_window_s=stall_window_s,
                w_near_obs_stride=w_near_obs_stride,
                w_crossover_margin=w_crossover_margin,
                crossover_margin_thresh_m=crossover_margin_thresh_m,
                cpa_midstep_trigger=cpa_midstep_trigger,
                cpa_sigma_v=cpa_sigma_v,
                cpa_speed_thresh_mps=cpa_speed_thresh_mps,
                vel_noise_std=vel_noise_std,
                vel_drop_prob=vel_drop_prob,
                low_frac=low_frac,
                dyn_frac=dyn_frac,
                corridor_dyn_prob=corridor_dyn_prob,
                path_low_pillar_prob=path_low_pillar_prob,
                corridor_dyn_prob_start=corridor_dyn_prob_start,
                path_low_pillar_prob_start=path_low_pillar_prob_start,
                include_tanh_jacobian=bool(ppo_cfg.include_tanh_jacobian),
                layout_workers=layout_workers,
                sync_debug=bool(args.sync_debug),
                checkpoint_config=args.deploy_config,
                curriculum_progress=cur_prog,
                density_range_start=density_range_start,
                density_range_end=density_range_end,
                layout_prefetch=prefetcher,
            )

            local_bad = int(
                int(local_report.get("total_touchdowns", 0)) == 0
                or int(local_report.get("total_decisions", 0)) == 0
            )
            if is_ddp:
                any_bad = int(
                    reduce_tensor(
                        torch.tensor(local_bad, device=device, dtype=torch.int64),
                        op=dist.ReduceOp.MAX,
                    ).item()
                )
            else:
                any_bad = local_bad

            report = _aggregate_rollout_report_ddp(
                local_report,
                device=device,
                world=world,
                global_batch=global_batch,
                local_batch=local_batch,
            )
            rollout_s = float(report.get("rollout_time_s", time.perf_counter() - t_upd))
            if any_bad:
                if is_main:
                    write_report(args.out / "rl_incomplete.json", report)
                raise RuntimeError(
                    f"Physical rollout at update {update_num} produced "
                    f"{report.get('total_touchdowns', 0)} touchdowns and "
                    f"{report.get('total_decisions', 0)} decisions"
                )

            lr_actor_cur = float(optimizer.param_groups[0]["lr"])
            lr_critic_cur = float(optimizer.param_groups[1]["lr"])

            t_ppo = time.perf_counter()
            model.train()
            critic.train()
            update_report = ppo_update_batched(
                model,
                critic,
                optimizer,
                rollout_batch,
                ref_actor=ref_actor,
                cfg=ppo_cfg,
                w_kl_bc=cur_w_kl_bc,
                generator=ppo_gen,
            )
            del rollout_batch
            ppo_s = float(time.perf_counter() - t_ppo)
            scheduler.step()
            cur_w_kl_bc = float(update_report["w_kl_bc"])
            completed_updates = update_num
            updates_ran += 1

            mean_return = float(report["mean_return"])
            ema_return, best_score, best_update, best_at_full_difficulty, is_best = (
                _update_best_selection(
                    mean_return=mean_return,
                    ema_return=ema_return,
                    ema_alpha=ema_alpha,
                    best_score=best_score,
                    best_update=best_update,
                    best_at_full_difficulty=best_at_full_difficulty,
                    update_num=update_num,
                    total_updates=int(args.updates),
                    cur_prog=float(cur_prog),
                    curriculum_active=curriculum_active,
                )
            )
            if is_ddp:
                best_state_t = torch.tensor(
                    [
                        1.0 if is_best else 0.0,
                        1.0 if best_at_full_difficulty else 0.0,
                        float(best_score),
                        float(best_update),
                        float(ema_return),
                    ],
                    device=device,
                    dtype=torch.float64,
                )
                dist.broadcast(best_state_t, src=0)
                is_best = bool(best_state_t[0].item() > 0.5)
                best_at_full_difficulty = bool(best_state_t[1].item() > 0.5)
                best_score = float(best_state_t[2].item())
                best_update = round(float(best_state_t[3].item()))
                ema_return = float(best_state_t[4].item())

            do_periodic_save = save_every > 0 and (update_num % save_every == 0)
            if is_best or do_periodic_save:
                if is_ddp:
                    dist.barrier()
                best_export_error = ""
                if is_main:
                    if is_best:
                        save_rl_checkpoint(
                            args.out / "stage2_best.pt",
                            model=model,
                            critic=critic,
                            ref_actor=ref_actor,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            update=completed_updates,
                            w_kl_bc=cur_w_kl_bc,
                            best_score=best_score,
                            best_update=best_update,
                            ema_return=ema_return,
                            best_at_full_difficulty=best_at_full_difficulty,
                            bc_checkpoint=bc_checkpoint_path,
                            bc_checkpoint_sha256=bc_ckpt_sha,
                            policy_checkpoint_sha256=assets["policy_ckpt_sha"],
                            landability_checkpoint_sha256=land_sha,
                            extra={
                                "is_best": True,
                                "world_size": world,
                                "global_batch": global_batch,
                                "local_batch": local_batch,
                            },
                        )
                        if args.export:
                            try:
                                best_export_report = _export_named_teacher(
                                    model, args.out, stem="teacher_best", verify=True
                                )
                            except Exception as exc:  # noqa: BLE001
                                best_export_error = f"{type(exc).__name__}: {exc}"
                                print(
                                    f"[rl update {update_num:04d}] ERROR: "
                                    f"teacher_best export failed: {best_export_error}",
                                    flush=True,
                                )
                    if do_periodic_save:
                        for ckpt_path in (
                            args.out / f"stage2_step{update_num:04d}.pt",
                            args.out / "stage2_latest.pt",
                        ):
                            save_rl_checkpoint(
                                ckpt_path,
                                model=model,
                                critic=critic,
                                ref_actor=ref_actor,
                                optimizer=optimizer,
                                scheduler=scheduler,
                                update=completed_updates,
                                w_kl_bc=cur_w_kl_bc,
                                best_score=best_score,
                                best_update=best_update,
                                ema_return=ema_return,
                                best_at_full_difficulty=best_at_full_difficulty,
                                bc_checkpoint=bc_checkpoint_path,
                                bc_checkpoint_sha256=bc_ckpt_sha,
                                policy_checkpoint_sha256=assets["policy_ckpt_sha"],
                                landability_checkpoint_sha256=land_sha,
                                extra={
                                    "world_size": world,
                                    "global_batch": global_batch,
                                    "local_batch": local_batch,
                                },
                            )
                if is_ddp:
                    dist.barrier()
                    err_flag = torch.tensor(
                        [1 if best_export_error else 0], device=device, dtype=torch.int64
                    )
                    dist.broadcast(err_flag, src=0)
                    if int(err_flag.item()) != 0:
                        raise RuntimeError(
                            f"teacher_best export failed on rank 0: {best_export_error}"
                            if is_main
                            else "teacher_best export failed on rank 0"
                        )
                elif best_export_error:
                    raise RuntimeError(f"teacher_best export failed: {best_export_error}")

            if (updates_ran % freeze_check_every == 0) or update_num == int(args.updates):
                _verify_all_frozen()
                frozen_checks_count += 1

            update_s = float(time.perf_counter() - t_upd)
            elapsed_s = float(time.perf_counter() - t_start)
            rollout_times.append(rollout_s)
            ppo_times.append(ppo_s)
            update_times.append(update_s)
            total_env_steps += int(report.get("env_steps", 0))

            row: dict[str, Any] = {
                "update": update_num,
                "world_size": world,
                "global_batch": global_batch,
                "local_batch": local_batch,
                "elapsed_s": elapsed_s,
                "update_time_s": update_s,
                "rollout_time_s": rollout_s,
                "ppo_time_s": ppo_s,
                "lr_actor": lr_actor_cur,
                "lr_critic": lr_critic_cur,
                "ema_return": float(ema_return),
                "best_score": best_score,
                "best_update": best_update,
                "is_best": is_best,
                "curriculum": {
                    **curriculum_cfg,
                    "progress": float(cur_prog),
                    "density_range": [float(cur_density_range[0]), float(cur_density_range[1])],
                },
                **report,
                **update_report,
            }
            last_metrics = row

            if is_main:
                append_jsonl(metrics_jsonl_path, row)

                if tb_writer is not None:
                    for key in (
                        "mean_return",
                        "mean_touchdowns",
                        "completion_rate",
                        "goal_reach_rate",
                        "contact_rate",
                        "fall_rate",
                        "nonfinite_envs",
                        "within_step_decision_frac",
                        "cpa_midstep_decision_frac",
                        "esdf_midstep_decision_frac",
                        "vel_env_nonzero_frac",
                        "vel_cell_nonzero_frac",
                        "vel_nonzero_abs_mean",
                        "env_steps_per_s",
                        "global_env_steps_per_s",
                        "curriculum_progress",
                        "density_target_mean",
                    ):
                        if key in report:
                            tb_writer.add_scalar(f"rollout/{key}", float(report[key]), update_num)
                    for rk, rv in report.get("reward_components", {}).items():
                        tb_writer.add_scalar(f"reward/{rk}", float(rv), update_num)
                    for pk, pv in update_report.items():
                        tb_writer.add_scalar(f"ppo/{pk}", float(pv), update_num)
                    tb_writer.add_scalar("train/ema_return", float(ema_return), update_num)
                    tb_writer.add_scalar("train/lr_actor", lr_actor_cur, update_num)
                    tb_writer.add_scalar("train/lr_critic", lr_critic_cur, update_num)

                print(
                    f"[rl update {update_num:04d}/{args.updates}] "
                    f"ret={mean_return:.3f} ema={ema_return:.3f} best={best_score:.3f}@{best_update} "
                    f"td={report.get('mean_touchdowns', 0.0):.2f} "
                    f"comp={report.get('completion_rate', 0.0):.2f} "
                    f"fall={report.get('fall_rate', 0.0):.2f} "
                    f"nonfinite={report.get('nonfinite_envs', 0)} "
                    f"cont={report.get('contact_rate', 0.0):.2f} "
                    f"pviol={report.get('plan_viol_rate', 0.0):.2f} "
                    f"intr={report.get('within_step_decision_frac', 0.0):.3f} "
                    f"(cpa={report.get('cpa_midstep_decision_frac', 0.0):.3f}/esdf={report.get('esdf_midstep_decision_frac', 0.0):.3f}) "
                    f"vel=({report.get('vel_env_nonzero_frac', 0.0):.2f}/{report.get('vel_cell_nonzero_frac', 0.0):.4f}/{report.get('vel_nonzero_abs_mean', 0.0):.3f}) "
                    f"kl_bc={update_report.get('kl_bc', 0.0):.4f} "
                    f"w_kl={cur_w_kl_bc:.3f} "
                    f"akl={update_report.get('approx_kl', 0.0):.4f} "
                    f"vloss={update_report.get('value_loss', 0.0):.3f} "
                    f"cur={cur_prog:.2f}(d={report.get('density_target_mean', 0.0):.2f}) "
                    f"lr={lr_actor_cur:.2e} "
                    f"dt={update_s:.2f}s (roll={rollout_s:.2f}s ppo={ppo_s:.2f}s "
                    f"sps={report.get('global_env_steps_per_s', 0.0):.0f})"
                    + (" *" if is_best else ""),
                    flush=True,
                )

        _verify_all_frozen()
        frozen_checks_count += 1

        peak_vram_gb: float | None = None
        if device.startswith("cuda") and torch.cuda.is_available():
            local_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0**3))
            if is_ddp:
                vram_t = torch.tensor([local_vram], device=device, dtype=torch.float64)
                reduce_tensor(vram_t, op=dist.ReduceOp.MAX)
                peak_vram_gb = float(vram_t[0].item())
            else:
                peak_vram_gb = local_vram

        if is_ddp:
            dist.barrier()

        final_export_error = ""
        if is_main:
            for ckpt_name in ("stage2_latest.pt", "stage2.pt"):
                save_rl_checkpoint(
                    args.out / ckpt_name,
                    model=model,
                    critic=critic,
                    ref_actor=ref_actor,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    update=completed_updates,
                    w_kl_bc=cur_w_kl_bc,
                    best_score=best_score,
                    best_update=best_update,
                    ema_return=ema_return,
                    best_at_full_difficulty=best_at_full_difficulty,
                    bc_checkpoint=bc_checkpoint_path,
                    bc_checkpoint_sha256=bc_ckpt_sha,
                    policy_checkpoint_sha256=assets["policy_ckpt_sha"],
                    landability_checkpoint_sha256=land_sha,
                    extra={
                        "world_size": world,
                        "global_batch": global_batch,
                        "local_batch": local_batch,
                    },
                )

            export_report: dict[str, float | int] | None = None
            if args.export:
                try:
                    export_report = export_ego_teacher(model, args.out, verify=True)
                except Exception as exc:  # noqa: BLE001
                    final_export_error = f"{type(exc).__name__}: {exc}"
                    print(
                        f"[rl final] ERROR: teacher export failed: {final_export_error}",
                        flush=True,
                    )

            total_elapsed_s = float(time.perf_counter() - t_start)
            global_env_steps_per_s = (
                float(total_env_steps / sum(rollout_times))
                if rollout_times and sum(rollout_times) > 0.0
                else 0.0
            )
            summary: dict[str, Any] = {
                "args": vars(args),
                "world_size": world,
                "global_batch": global_batch,
                "local_batch": local_batch,
                "global_env_steps_per_s": global_env_steps_per_s,
                "curriculum": curriculum_cfg,
                "layout_prefetch": {
                    "hits": prefetcher.hits if prefetcher is not None else 0,
                    "misses": prefetcher.misses if prefetcher is not None else 0,
                },
                "start_update": start_update,
                "updates_ran": updates_ran,
                "updates_completed": completed_updates,
                "resumed_from": str(resumed_from) if resumed_from is not None else None,
                "bc_checkpoint": str(bc_checkpoint_path) if bc_checkpoint_path is not None else None,
                "bc_checkpoint_sha256": bc_ckpt_sha,
                "policy_checkpoint_sha256": assets["policy_ckpt_sha"],
                "landability_checkpoint_sha256": land_sha,
                "frozen_verified": True,
                "frozen_checks_count": frozen_checks_count,
                "frozen_asset_tensor_sha256": {
                    **world_snapshot,
                    "policy": policy_snapshot,
                    "landability": land_snapshot,
                    "ref_actor": ref_snapshot,
                },
                "wm_horizon": 36 if float(args.w_wm) > 0.0 else 0,
                "final_w_kl_bc": cur_w_kl_bc,
                "best_update": best_update,
                "best_score": best_score if math.isfinite(best_score) else None,
                "best_at_full_difficulty": best_at_full_difficulty,
                "physics_dr": bool(args.physics_dr),
                "final_ema_return": ema_return,
                "final_metrics": last_metrics,
                "throughput": {
                    "total_elapsed_s": total_elapsed_s,
                    "mean_update_s": float(np.mean(update_times)) if update_times else 0.0,
                    "mean_rollout_s": float(np.mean(rollout_times)) if rollout_times else 0.0,
                    "mean_ppo_s": float(np.mean(ppo_times)) if ppo_times else 0.0,
                    "total_env_steps": total_env_steps,
                    "mean_env_steps_per_s": global_env_steps_per_s,
                    "global_env_steps_per_s": global_env_steps_per_s,
                    "peak_vram_gb": peak_vram_gb,
                },
                "export": export_report,
                "best_export": best_export_report,
                "artifacts": {
                    "stage2": str(args.out / "stage2.pt"),
                    "stage2_latest": str(args.out / "stage2_latest.pt"),
                    "stage2_best": str(args.out / "stage2_best.pt")
                    if (args.out / "stage2_best.pt").is_file()
                    else None,
                    "rl_metrics_jsonl": str(metrics_jsonl_path),
                    "teacher_npz": str(args.out / "teacher.npz")
                    if (args.out / "teacher.npz").is_file()
                    else None,
                    "teacher_onnx": str(args.out / "teacher.onnx")
                    if (args.out / "teacher.onnx").is_file()
                    else None,
                    "teacher_best_npz": str(args.out / "teacher_best.npz")
                    if (args.out / "teacher_best.npz").is_file()
                    else None,
                    "teacher_best_onnx": str(args.out / "teacher_best.onnx")
                    if (args.out / "teacher_best.onnx").is_file()
                    else None,
                },
            }
            write_report(args.out / "rl.json", summary)
            print(
                json.dumps(
                    {
                        "stage": "rl",
                        "world_size": world,
                        "global_batch": global_batch,
                        "local_batch": local_batch,
                        "updates_completed": completed_updates,
                        "best_update": best_update,
                        "best_score": summary["best_score"],
                        "final_ema_return": ema_return,
                        "final_w_kl_bc": cur_w_kl_bc,
                        "frozen_verified": True,
                        "throughput": summary["throughput"],
                    }
                ),
                flush=True,
            )

        if is_ddp:
            err_flag = torch.tensor(
                [1 if final_export_error else 0], device=device, dtype=torch.int64
            )
            dist.broadcast(err_flag, src=0)
            if int(err_flag.item()) != 0:
                raise RuntimeError(
                    f"final teacher export failed on rank 0: {final_export_error}"
                    if is_main
                    else "final teacher export failed on rank 0"
                )
        elif final_export_error:
            raise RuntimeError(f"final teacher export failed: {final_export_error}")

        normal_exit = True
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if tb_writer is not None:
            tb_writer.flush()
            tb_writer.close()
        if env is not None:
            env.close()
        if is_ddp:
            if normal_exit:
                dist.barrier()
            finalize()


def _behavior_fixture() -> EgoFootstepSamplerNet:
    """Fixed cruising proposals for repeatable terminal and safety-layer checks."""
    from supermimic.planner.footstep_sampler_np import physical_to_pretanh_np

    model = EgoFootstepSamplerNet()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        bias = model.head_out.bias.numpy()
        bias[:3] = (0.4, 0.3, 0.3)
        for means, yaw in zip(bias[3:75].reshape(3, 6, 4), (0.0, 0.12, -0.12), strict=True):
            means[:] = physical_to_pretanh_np(
                np.array((0.20, 0.24, yaw, 0.42), dtype=np.float32), sign_y=1.0
            )
        bias[75:147] = -2.0
        bias[147:165] = -6.0
        bias[-1] = -1.0
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--seed", type=int, default=19)
    common.add_argument("--device", default="cuda")
    commands = parser.add_subparsers(dest="stage", required=True)

    demos = commands.add_parser("collect", parents=[common])
    demos.add_argument("--sequences", type=int, default=20)
    demos.add_argument("--obs-dim", type=int, choices=(34, 40), default=40)
    demo_steps = range(8, EGO_TRAIN_MAX_STEPS + 1)
    demos.add_argument("--min-steps", type=int, choices=demo_steps, default=12)
    demos.add_argument("--max-steps", type=int, choices=demo_steps, default=EGO_TRAIN_MAX_STEPS)
    demos.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))

    bc = commands.add_parser("bc", parents=[common])
    bc.add_argument("--dataset", type=Path, required=True)
    bc.add_argument("--updates", type=int, default=100)
    bc.add_argument("--batch", type=int, default=8)
    bc.add_argument("--lr", type=float, default=8e-4)
    bc.add_argument("--min-lr-ratio", type=float, default=0.05)
    bc.add_argument("--eval-every", type=int, default=100)
    bc.add_argument("--obs-noise-std", type=float, default=0.0)
    bc.add_argument("--xi-noise-std", type=float, default=0.05)
    bc.add_argument("--xi-dropout-prob", type=float, default=0.15)

    rl = commands.add_parser("rl", parents=[common])
    rl.add_argument("--checkpoint", type=Path, default=None)
    rl.add_argument("--warmstart", action="store_true")
    rl.add_argument("--resume", type=Path, default=None)
    rl.add_argument("--finetune-from", type=Path, default=None)
    rl.add_argument("--actor-warmup-updates", type=int, default=0)
    rl.add_argument("--policy", type=Path, default=V3_CHECKPOINT)
    rl.add_argument("--landability", type=Path, default=LANDABILITY)
    rl.add_argument("--deploy-config", type=Path, default=DEPLOY_CONFIG)
    rl.add_argument(
        "--steps",
        type=int,
        choices=range(4, EGO_TRAIN_MAX_STEPS + 1),
        default=EGO_TRAIN_MAX_STEPS,
        help="Maximum foot touchdowns per environment in a rollout (default: %(default)s).",
    )
    rl.add_argument("--batch", type=int, default=512)
    rl.add_argument("--updates", type=int, default=400)
    rl.add_argument("--epochs", type=int, default=4)
    rl.add_argument("--num-minibatches", type=int, default=8)
    rl.add_argument("--lr", type=float, default=3e-5)
    rl.add_argument("--lr-critic", type=float, default=1e-4)
    rl.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    rl.add_argument("--min-lr-ratio", type=float, default=0.13)
    rl.add_argument("--w-kl-bc", type=float, default=0.015)
    rl.add_argument("--kl-bc-target", type=_optional_float, default=0.40)
    rl.add_argument("--terminal-kl-boost", type=float, default=6.0)
    rl.add_argument("--terminal-kl-radius-m", type=float, default=0.75)
    rl.add_argument("--ent-coef-discrete", type=float, default=0.005)
    rl.add_argument("--ent-coef-continuous", type=float, default=0.001)
    rl.add_argument("--target-kl", type=_optional_float, default=0.05)
    rl.add_argument("--w-wm", type=float, default=0.0)
    rl.add_argument("--w-landability", type=float, default=0.10)
    rl.add_argument("--w-clearance", type=float, default=1.65)
    rl.add_argument("--w-contact", type=float, default=1.0)
    rl.add_argument("--w-fall", type=float, default=4.5)
    rl.add_argument("--w-clr-phys-body", type=float, default=2.0)
    rl.add_argument("--w-clr-phys-leg", type=float, default=3.5)
    rl.add_argument("--clr-phys-leg-thresh-m", type=float, default=0.12)
    rl.add_argument("--plan-foot-buffer-m", type=float, default=0.04)
    rl.add_argument("--plan-front-emphasis", action=argparse.BooleanOptionalAction, default=True)
    rl.add_argument("--plan-rate-normalize", action=argparse.BooleanOptionalAction, default=True)
    rl.add_argument("--progress-speed-cap-mps", type=float, default=0.58)
    rl.add_argument("--use-hwm-progress", action=argparse.BooleanOptionalAction, default=True)
    rl.add_argument("--w-hesitation", type=float, default=0.80)
    rl.add_argument("--hesitation-speed-thresh-mps", type=float, default=0.14)
    rl.add_argument("--w-stall-window", type=float, default=0.50)
    rl.add_argument("--stall-window-s", type=float, default=2.0)
    rl.add_argument("--w-near-obs-stride", type=float, default=0.80)
    rl.add_argument("--w-crossover-margin", type=float, default=1.5)
    rl.add_argument("--crossover-margin-thresh-m", type=float, default=0.165)
    rl.add_argument("--cpa-midstep-trigger", action=argparse.BooleanOptionalAction, default=False)
    rl.add_argument("--cpa-sigma-v", type=float, default=0.04)
    rl.add_argument("--cpa-speed-thresh-mps", type=float, default=0.10)
    rl.add_argument("--vel-noise-std", type=float, default=0.05)
    rl.add_argument("--vel-drop-prob", type=float, default=0.18)
    rl.add_argument("--vel-warmstart-npz", type=Path, default=None)
    rl.add_argument("--low-frac", type=float, default=0.38)
    rl.add_argument("--dyn-frac", type=float, default=0.22)
    rl.add_argument("--corridor-dyn-prob-start", type=float, default=0.25)
    rl.add_argument("--corridor-dyn-prob", type=float, default=0.60)
    rl.add_argument("--path-low-pillar-prob-start", type=float, default=0.0)
    rl.add_argument("--path-low-pillar-prob", type=float, default=0.40)
    rl.add_argument("--save-every", type=int, default=25)
    rl.add_argument("--ema-alpha", type=float, default=0.2)
    rl.add_argument("--density-start-min", type=float, default=0.08)
    rl.add_argument("--density-start-max", type=float, default=0.30)
    rl.add_argument("--density-end-min", type=float, default=0.15)
    rl.add_argument("--density-end-max", type=float, default=0.42)
    rl.add_argument("--curriculum-warmup-frac", type=float, default=0.0)
    rl.add_argument("--curriculum-ramp-frac", type=float, default=0.45)
    rl.add_argument("--sensor-dr", action=argparse.BooleanOptionalAction, default=True)
    rl.add_argument("--physics-dr", action=argparse.BooleanOptionalAction, default=True)
    rl.add_argument("--export", action=argparse.BooleanOptionalAction, default=True)
    rl.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=False)
    rl.add_argument("--sync-debug", action=argparse.BooleanOptionalAction, default=False)

    export = commands.add_parser("export", parents=[common])
    export.add_argument("--warmstart", action="store_true")
    source = export.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--behavior-fixture", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Specify --device cpu for a small smoke run")
    for name in ("updates", "batch", "epochs", "workers", "eval_every", "num_minibatches"):
        if hasattr(args, name) and getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if hasattr(args, "save_every") and args.save_every < 0:
        parser.error("--save-every must be >= 0")
    if args.stage == "rl" and (
        not math.isfinite(args.terminal_kl_boost) or args.terminal_kl_boost < 1.0
    ):
        parser.error("--terminal-kl-boost must be finite and >= 1")
    for name in (
        "lr",
        "lr_critic",
        "terminal_kl_radius_m",
        "progress_speed_cap_mps",
        "stall_window_s",
    ):
        if hasattr(args, name):
            val = getattr(args, name)
            if not math.isfinite(val) or val <= 0:
                parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if hasattr(args, "min_lr_ratio") and (
        not math.isfinite(args.min_lr_ratio) or not (0.0 <= args.min_lr_ratio <= 1.0)
    ):
        parser.error("--min-lr-ratio must be in [0, 1]")
    if hasattr(args, "ema_alpha") and (
        not math.isfinite(args.ema_alpha) or not (0.0 < args.ema_alpha <= 1.0)
    ):
        parser.error("--ema-alpha must be in (0, 1]")
    for name in (
        "obs_noise_std",
        "xi_noise_std",
        "w_kl_bc",
        "ent_coef_discrete",
        "ent_coef_continuous",
        "w_wm",
        "w_landability",
        "w_clearance",
        "w_contact",
        "w_fall",
        "w_clr_phys_body",
        "w_clr_phys_leg",
        "clr_phys_leg_thresh_m",
        "plan_foot_buffer_m",
        "w_hesitation",
        "hesitation_speed_thresh_mps",
        "w_stall_window",
        "w_near_obs_stride",
        "w_crossover_margin",
        "crossover_margin_thresh_m",
        "cpa_sigma_v",
        "cpa_speed_thresh_mps",
        "vel_noise_std",
    ):
        if hasattr(args, name):
            val = getattr(args, name)
            if not math.isfinite(val) or val < 0.0:
                parser.error(f"--{name.replace('_', '-')} must be finite and >= 0")
    if hasattr(args, "actor_warmup_updates") and args.actor_warmup_updates < 0:
        parser.error("--actor-warmup-updates must be >= 0")
    for prob_name in (
        "low_frac",
        "dyn_frac",
        "corridor_dyn_prob_start",
        "corridor_dyn_prob",
        "path_low_pillar_prob_start",
        "path_low_pillar_prob",
        "vel_drop_prob",
    ):
        if hasattr(args, prob_name):
            val = getattr(args, prob_name)
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                parser.error(f"--{prob_name.replace('_', '-')} must be in [0, 1]")
    if hasattr(args, "xi_dropout_prob") and (
        not math.isfinite(args.xi_dropout_prob) or not (0.0 <= args.xi_dropout_prob <= 1.0)
    ):
        parser.error("--xi-dropout-prob must be in [0, 1]")
    for lo_name, hi_name in (
        ("density_start_min", "density_start_max"),
        ("density_end_min", "density_end_max"),
    ):
        if hasattr(args, lo_name) and hasattr(args, hi_name):
            lo = getattr(args, lo_name)
            hi = getattr(args, hi_name)
            if not math.isfinite(lo) or not math.isfinite(hi) or not (0.0 <= lo <= hi <= 1.0):
                parser.error(
                    f"--{lo_name.replace('_', '-')} and --{hi_name.replace('_', '-')} "
                    "must satisfy 0 <= min <= max <= 1"
                )
    for frac_name in ("curriculum_warmup_frac", "curriculum_ramp_frac"):
        if hasattr(args, frac_name):
            val = getattr(args, frac_name)
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                parser.error(f"--{frac_name.replace('_', '-')} must be in [0, 1]")

    if int(os.environ.get("RANK", "0")) == 0:
        args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.stage == "collect":
        from supermimic.training.ego_imitation import collect_demonstrations

        if args.sequences < 4:
            parser.error("--sequences must be >= 4")
        if args.min_steps > args.max_steps:
            parser.error("--min-steps must be no greater than --max-steps")
        t_start = time.perf_counter()
        data = collect_demonstrations(
            args.seed,
            args.sequences,
            args.obs_dim,
            args.device,
            min_steps=args.min_steps,
            max_steps=args.max_steps,
            workers=args.workers,
        )
        elapsed_s = float(time.perf_counter() - t_start)
        save_payload = {
            k: (v.astype(np.float16) if k == "local_grid" else v) for k, v in data.items()
        }
        np.savez_compressed(args.out / "demonstrations.npz", **save_payload)
        summary = {
            "args": vars(args),
            "sequences": int(args.sequences),
            "workers": int(args.workers),
            "elapsed_s": elapsed_s,
            "decisions": int(data["mask"].sum()),
            "events": int(data["event"].sum()),
            **_demo_lengths(data),
            "seeds": data["seed"].tolist(),
        }
        write_report(args.out / "collection.json", summary)
        print(
            json.dumps(
                {
                    "stage": "collect",
                    "sequences": int(args.sequences),
                    "workers": int(args.workers),
                    "decisions": summary["decisions"],
                    "events": summary["events"],
                    "elapsed_s": elapsed_s,
                }
            ),
            flush=True,
        )
    elif args.stage == "bc":
        run_bc(args)
    elif args.stage == "rl":
        if args.checkpoint is None and args.resume is None and args.finetune_from is None:
            parser.error(
                "rl requires --checkpoint (Stage 1 BC), --resume, or --finetune-from (Stage 2 RL)"
            )
        if args.resume is not None and args.finetune_from is not None:
            parser.error("Specify at most one of --resume and --finetune-from")
        run_rl(args)
    else:
        model = (
            _behavior_fixture()
            if args.behavior_fixture
            else load_teacher(
                args.checkpoint, args.device, warmstart=bool(getattr(args, "warmstart", False))
            )[0]
        )
        report = export_ego_teacher(model, args.out)
        write_report(args.out / "export.json", report)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
