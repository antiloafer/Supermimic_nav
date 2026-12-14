"""SuperMimic training loop (paper Algorithm A.1 + V1 omni-walk + V2 free_walk AMP & continuous curriculum)."""

from __future__ import annotations

import inspect
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from supermimic.config import AMPCfg, TrainConfig, cli_has_flag
from supermimic.data.motion_convert import load_g1_model
from supermimic.envs import SuperMimicEnvCfgArgs, make_default_omni_reward_cfg, make_env
from supermimic.envs.lock_waist import full_joint_constants
from supermimic.envs.mdp.motion_library import discover_npz
from supermimic.envs.mdp.rewards import TrackingRewardCfg, joint_torque_constants
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
from supermimic.imagination.policy_trainer import PolicyTrainer
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.policy.nets import (
    Critic,
    Policy,
    warmstart_footstep_from_free_walk_ckpt,
    warmstart_omni_from_mimic_ckpt,
    warmstart_wm_from_mimic_ckpt,
)
from supermimic.training.distributed import (
    allreduce_mean,
    broadcast_params,
    finalize,
    init_distributed,
)
from supermimic.training.schedule import (
    FootstepCurriculumCfg,
    FootstepSchedule,
    FreeWalkSchedule,
    Gen2MixedCmdCfg,
    Gen2MixedCmdRatios,
    compute_gen2_mixed_cmd_ratios,
    cosine_lr,
    footstep_walk_curriculum_at,
    free_walk_curriculum_at,
)
from supermimic.training.stability import StabilityGuard, atomic_save
from supermimic.world_model.heads import AnalyticHeads
from supermimic.world_model.wm_trainer import WorldModelTrainer
from supermimic.world_model.world_model import WorldModel

_ENV_CFG_FIELDS = frozenset(SuperMimicEnvCfgArgs.__dataclass_fields__)
_REW_CFG_FIELDS = frozenset(TrackingRewardCfg.__dataclass_fields__)
_JT_CONST_PARAMS = frozenset(inspect.signature(joint_torque_constants).parameters)
_WM_SET_LR_HAS_BACKBONE_SCALE = "backbone_scale" in inspect.signature(WorldModelTrainer.set_lr).parameters


def _resolve_amp_library(amp_library: Path | str | None) -> Path | None:
    """Normalize empty string or literal ``'none'`` to ``None`` so AMP is truly disabled."""
    if amp_library is None:
        return None
    text = str(amp_library).strip()
    if not text or text.lower() == "none":
        return None
    return Path(text)


def _cli_has_flag(prefix: str, field_name: str, argv: list[str] | tuple[str, ...] | None = None) -> bool:
    """Check whether tyro CLI argv explicitly set ``--<prefix>.<kebab>`` or ``--<prefix>.no-<kebab>``."""
    return cli_has_flag(prefix, field_name, argv=argv)


def _load_prior_resume_ckpt_metadata(resume_path: Path) -> dict | None:
    """Peek lightweight metadata from a resume checkpoint when sibling ``config.json`` is missing."""
    if not resume_path.is_file():
        return None
    try:
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError, EOFError, KeyError, TypeError):
        return None
    if not isinstance(ck, dict):
        return None
    prior: dict = {}
    if isinstance(ck.get("config"), dict):
        prior.update(ck["config"])
    if isinstance(ck.get("footstep_curriculum"), dict):
        prior["footstep_curriculum"] = ck["footstep_curriculum"]
    if isinstance(ck.get("gen2_mixed_cmd"), dict):
        prior["gen2_mixed_cmd"] = ck["gen2_mixed_cmd"]
    if isinstance(ck.get("stability"), dict):
        prior["stability"] = ck["stability"]
    if "amp" in ck:
        prior["_ckpt_has_amp"] = True
    return prior if prior else None


def _load_prior_resume_config(
    resume_path: Path,
    log_dir: Path,
    *,
    peek_ckpt: bool = False,
) -> dict | None:
    """Load sibling ``config.json`` next to a resume checkpoint (fallback ``log_dir/config.json``, and optionally ckpt)."""
    candidates = [resume_path.parent / "config.json"]
    log_cfg = log_dir / "config.json"
    if log_cfg != candidates[0]:
        candidates.append(log_cfg)
    prior: dict | None = None
    for cand in candidates:
        if cand.is_file():
            try:
                data = json.loads(cand.read_text())
                if isinstance(data, dict):
                    prior = data
                    break
            except (OSError, json.JSONDecodeError):
                continue
    if peek_ckpt and (prior is None or "footstep_curriculum" not in prior):
        ck_meta = _load_prior_resume_ckpt_metadata(resume_path)
        if ck_meta is not None:
            merged = dict(ck_meta)
            if prior is not None:
                merged.update(prior)
                if "footstep_curriculum" not in prior and "footstep_curriculum" in ck_meta:
                    merged["footstep_curriculum"] = ck_meta["footstep_curriculum"]
            prior = merged
    return prior


def _restore_resume_metadata(
    cfg: TrainConfig,
    prior: dict,
    argv: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Preserve prior warm-start paths, ``footstep_curriculum``, and ``amp.amp_library`` on ``--resume``."""
    restored: list[str] = []
    if cfg.warmstart_wm_ckpt is None and cfg.warmstart_free_ckpt is None and cfg.warmstart_ckpt is None:
        for key in ("warmstart_free_ckpt", "warmstart_wm_ckpt", "warmstart_ckpt"):
            val = prior.get(key)
            if val is not None and str(val).strip() and str(val).strip().lower() != "none":
                setattr(cfg, key, Path(str(val)))
                restored.append(f"{key}={val}")
                break
    stability = prior.get("stability")
    if cfg.footstep_walk and isinstance(stability, dict):
        for key in cfg.stability.__dataclass_fields__:
            if key in stability and not _cli_has_flag("stability", key, argv=argv):
                value = stability[key]
                if getattr(cfg.stability, key) != value:
                    setattr(cfg.stability, key, value)
                    restored.append(f"stability.{key}={value}")
        cfg.stability.__post_init__()
    prior_fc = prior.get("footstep_curriculum")
    if cfg.footstep_walk and isinstance(prior_fc, dict):
        defaults = FootstepCurriculumCfg()
        for fname in FootstepCurriculumCfg.__dataclass_fields__:
            if fname not in prior_fc:
                continue
            if _cli_has_flag("footstep-curriculum", fname, argv=argv):
                continue
            cur_val = getattr(cfg.footstep_curriculum, fname)
            def_val = getattr(defaults, fname)
            if cur_val != def_val:
                continue
            raw = prior_fc[fname]
            if isinstance(def_val, tuple) and isinstance(raw, (list, tuple)):
                raw = tuple(float(x) for x in raw)
            elif isinstance(def_val, bool):
                raw = bool(raw)
            elif isinstance(def_val, float):
                raw = float(raw)
            elif isinstance(def_val, int):
                raw = int(raw)
            if raw != cur_val:
                setattr(cfg.footstep_curriculum, fname, raw)
                restored.append(f"footstep_curriculum.{fname}={raw}")
    if cfg.footstep_walk and not _cli_has_flag("amp", "amp_library", argv=argv):
        cur_amp = _resolve_amp_library(cfg.amp.amp_library)
        prior_amp = prior.get("amp")
        if isinstance(prior_amp, dict) and "amp_library" in prior_amp:
            prior_lib = _resolve_amp_library(prior_amp["amp_library"])
            if cur_amp is None and prior_lib is not None:
                cfg.amp.amp_library = prior_lib
                restored.append(f"amp.amp_library={prior_lib}")
        elif cur_amp is None and prior.get("_ckpt_has_amp"):
            default_lib = _resolve_amp_library(AMPCfg().amp_library)
            if default_lib is not None:
                cfg.amp.amp_library = default_lib
                restored.append(f"amp.amp_library={default_lib}")
    prior_g2 = prior.get("gen2_mixed_cmd")
    if cfg.footstep_walk and isinstance(prior_g2, dict) and bool(prior_g2.get("enabled", False)):
        g2_defaults = Gen2MixedCmdCfg()
        g2_changed = False
        # Restore sampler_ckpt and ratios/hyperparams before enabled so __post_init__ stays valid.
        ordered_fields = [f for f in Gen2MixedCmdCfg.__dataclass_fields__ if f != "enabled"] + ["enabled"]
        for fname in ordered_fields:
            if fname not in prior_g2:
                continue
            if _cli_has_flag("gen2-mixed-cmd", fname, argv=argv):
                continue
            cur_val = getattr(cfg.gen2_mixed_cmd, fname)
            def_val = getattr(g2_defaults, fname)
            if cur_val != def_val:
                continue
            raw = prior_g2[fname]
            if fname == "sampler_ckpt":
                if raw is not None:
                    text = str(raw).strip()
                    raw = None if (not text or text.lower() == "none") else text
            elif isinstance(def_val, bool):
                raw = bool(raw)
            elif isinstance(def_val, float):
                raw = float(raw)
            elif isinstance(def_val, int):
                raw = int(raw)
            if raw != cur_val:
                setattr(cfg.gen2_mixed_cmd, fname, raw)
                restored.append(f"gen2_mixed_cmd.{fname}={raw}")
                g2_changed = True
        if g2_changed:
            cfg.gen2_mixed_cmd.__post_init__()
    return restored


def load_frozen_footstep_sampler(ckpt_path: str | Path, device: str | torch.device = "cpu"):
    """Load a frozen ``FootstepSamplerNet`` checkpoint in ``eval()`` mode with ``requires_grad=False``."""
    text = str(ckpt_path).strip() if ckpt_path is not None else ""
    if not text or text.lower() == "none":
        raise ValueError("gen2_mixed_cmd.sampler_ckpt must be a non-empty checkpoint path")
    src = Path(text)
    if not src.is_file():
        raise FileNotFoundError(f"Gen 2+ FootstepSamplerNet checkpoint not found: {src}")

    from supermimic.policy.footstep_planner_net import FootstepSamplerNet

    sampler = FootstepSamplerNet.from_checkpoint(src, map_location=device)
    sampler.eval()
    sampler.requires_grad_(False)
    return sampler


def setup_gen2_mixed_cmd_on_command(
    command,
    cfg: Gen2MixedCmdCfg,
    device: str | torch.device = "cpu",
):
    """Wire frozen ``FootstepSamplerNet`` into ``FootstepWalkCommand`` when ``cfg.enabled`` is True (no-op if OFF)."""
    if not cfg.enabled:
        return None
    if not cfg.sampler_ckpt:
        raise ValueError("Gen2MixedCmdCfg(enabled=True) requires a non-empty sampler_ckpt path")
    if not (hasattr(command, "configure_gen2_mixed_cmd") and callable(command.configure_gen2_mixed_cmd)):
        raise RuntimeError(
            "gen2_mixed_cmd.enabled=True requires a FootstepWalkCommand with configure_gen2_mixed_cmd()"
        )
    sampler = load_frozen_footstep_sampler(cfg.sampler_ckpt, device=device)
    command.configure_gen2_mixed_cmd(sampler, cfg)
    return sampler


def _log_gen2_mix_metrics(
    writer: SummaryWriter,
    ratios: Gen2MixedCmdRatios | None,
    command,
    step: int,
) -> None:
    """Log ``gen2/*`` mixture schedule ratios and live command bucket telemetry."""
    if ratios is not None:
        writer.add_scalar("gen2/ratio_learned", float(ratios.learned_path_ratio), step)
        writer.add_scalar("gen2/ratio_boundary", float(ratios.boundary_explore_ratio), step)
        writer.add_scalar("gen2/ratio_retarget_stop", float(ratios.retarget_stop_ratio), step)
        writer.add_scalar("gen2/ramp_alpha", float(ratios.ramp_alpha), step)
    fn = getattr(command, "gen2_mix_metrics", None)
    if callable(fn):
        m = fn()
        if isinstance(m, dict):
            for k, v in m.items():
                fv = float(v)
                if math.isfinite(fv):
                    writer.add_scalar(f"gen2/{k}", fv, step)


def _write_scalar_quantiles(writer: SummaryWriter, tag: str, arr: np.ndarray, step: int) -> None:
    if arr.size == 0:
        return
    q50, q90 = np.quantile(arr, (0.5, 0.9))
    writer.add_scalar(tag, float(arr.mean()), step)
    writer.add_scalar(f"{tag}_median", float(q50), step)
    writer.add_scalar(f"{tag}_p90", float(q90), step)


def _log_footstep_metrics(writer: SummaryWriter, metrics: dict[str, torch.Tensor], step: int) -> None:
    keys = [
        k
        for k in ("error_foot_xy", "error_foot_yaw", "error_td_xy", "error_td_yaw")
        if k in metrics
    ]
    if not keys:
        return
    if ("error_td_xy" in metrics or "error_td_yaw" in metrics) and "error_td_valid" in metrics:
        keys.append("error_td_valid")
    present = [(k, metrics[k].detach().reshape(-1).to(dtype=torch.float32)) for k in keys]
    first_t = present[0][1]
    n0, dev0 = first_t.numel(), first_t.device
    if n0 > 0 and all(t.numel() == n0 and t.device == dev0 for _, t in present):
        stacked = first_t.unsqueeze(0) if len(present) == 1 else torch.stack([t for _, t in present], dim=0)
        block = stacked.cpu().numpy()
        arrs = {k: block[i] for i, (k, _) in enumerate(present)}
    else:
        arrs = {k: (t.cpu().numpy() if t.numel() > 0 else np.empty(0, dtype=np.float32)) for k, t in present}
    for key in ("error_foot_xy", "error_foot_yaw"):
        if key in arrs:
            _write_scalar_quantiles(writer, f"footstep/{key}", arrs[key], step)
    td_valid = arrs["error_td_valid"] > 0.5 if "error_td_valid" in arrs else None
    for key in ("error_td_xy", "error_td_yaw"):
        if key not in arrs:
            continue
        vals = arrs[key]
        valid = np.isfinite(vals) if td_valid is None else (td_valid & np.isfinite(vals))
        if valid.any():
            _write_scalar_quantiles(writer, f"footstep/{key}", vals[valid], step)
    for extra_key in (
        "td_success_rate",
        "error_foot_xy_ds",
        "error_foot_xy_swing",
        "error_td_xy_pushed",
        "error_td_xy_unpushed",
        "ds_frac",
        "miss_rate",
        "td_miss_rate",
    ):
        if extra_key not in metrics:
            continue
        v = metrics[extra_key]
        if isinstance(v, torch.Tensor):
            vf = v.detach().reshape(-1).to(dtype=torch.float32)
            mask = torch.isfinite(vf)
            if mask.any():
                writer.add_scalar(f"footstep/{extra_key}", float(vf[mask].mean().item()), step)
        else:
            fv = float(v)
            if math.isfinite(fv):
                writer.add_scalar(f"footstep/{extra_key}", fv, step)


def _log_footstep_term_reasons(writer: SummaryWriter, env, extras: dict | None, step: int) -> None:
    """Log optional per-reason footstep termination breakdown from env counters or step extras."""
    logged: set[str] = set()
    for attr in ("footstep_term_counts", "_sm_term_counts", "termination_counts"):
        counts = getattr(env, attr, None)
        if isinstance(counts, dict) and counts:
            summary_keys = ("total_terminated", "total_timeout")
            reason_vals = {
                k: float(v.item() if isinstance(v, torch.Tensor) else v)
                for k, v in counts.items()
            }
            total = sum(val for k, val in reason_vals.items() if k not in summary_keys and math.isfinite(val))
            for k, val in reason_vals.items():
                if math.isfinite(val):
                    writer.add_scalar(f"footstep/term_{k}", val, step)
                    if total > 0.0 and k not in summary_keys:
                        writer.add_scalar(f"footstep/term_frac_{k}", val / total, step)
                    logged.add(str(k))
            break
    if isinstance(extras, dict):
        log_dict = extras.get("log")
        if isinstance(log_dict, dict):
            for k, v in log_dict.items():
                if not isinstance(k, str) or not k.startswith("Episode_Termination/"):
                    continue
                name = k.split("/", 1)[1]
                if name in logged:
                    continue
                val = float(v.item() if isinstance(v, torch.Tensor) else v)
                if math.isfinite(val):
                    writer.add_scalar(f"footstep/term_{name}", val, step)


class Trainer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        if int(bool(cfg.omni_walk)) + int(bool(cfg.free_walk)) + int(bool(cfg.footstep_walk)) > 1:
            raise ValueError("TrainConfig allows at most one of omni_walk, free_walk, footstep_walk")
        if cfg.warmstart_free_ckpt is not None and cfg.warmstart_wm_ckpt is not None:
            raise ValueError(
                "TrainConfig cannot set both warmstart_free_ckpt and warmstart_wm_ckpt; "
                "choose Tier B (--warmstart-free-ckpt) or Tier A (--warmstart-wm-ckpt)"
            )
        if cfg.warmstart_free_ckpt is not None and not cfg.footstep_walk:
            raise ValueError("--warmstart-free-ckpt requires footstep_walk=True (--footstep-walk)")
        if cfg.gen2_mixed_cmd.enabled:
            if not cfg.footstep_walk:
                raise ValueError("--gen2-mixed-cmd.enabled requires footstep_walk=True (--footstep-walk)")
            if not cfg.gen2_mixed_cmd.sampler_ckpt:
                raise ValueError("--gen2-mixed-cmd.enabled requires --gen2-mixed-cmd.sampler-ckpt")
        cfg.amp.amp_library = _resolve_amp_library(cfg.amp.amp_library)
        self.log_dir = Path(cfg.log_root) / cfg.run_name
        self._restored_resume_fields: list[str] = []
        cli_argv = getattr(cfg, "_cli_argv", None)
        if cfg.resume is not None:
            prior_cfg = _load_prior_resume_config(Path(cfg.resume), self.log_dir, peek_ckpt=cfg.footstep_walk)
            if prior_cfg is not None:
                self._restored_resume_fields = _restore_resume_metadata(cfg, prior_cfg, argv=cli_argv)
        if cfg.footstep_walk:
            cfg.apply_footstep_walk_preset()
            cfg.policy.history = cfg.env.obs_history
            cfg.policy_trainer.history = cfg.env.obs_history
            cfg.policy_trainer.stand_pelvis_z = cfg.env.stand_pelvis_z
            cfg.sync_footstep_push_cfg()
        elif cfg.free_walk:
            cfg.apply_free_walk_preset()
            cfg.policy.history = cfg.env.obs_history
            cfg.policy_trainer.history = cfg.env.obs_history
            cfg.policy_trainer.stand_pelvis_z = cfg.env.stand_pelvis_z
            cfg.policy_trainer.push_dv_xy_max = cfg.env.free_push_dv_xy
            cfg.policy_trainer.push_dw_max = cfg.env.free_push_dw
        elif cfg.omni_walk:
            cfg.apply_omni_walk_preset()
            cfg.policy.goal_dim = cfg.env.future_frames * 68 + cfg.policy.cmd_dim
            cfg.policy.history = cfg.env.obs_history
            cfg.policy_trainer.history = cfg.env.obs_history
        else:
            cfg.policy.goal_dim = cfg.env.future_frames * 68 + (9 if cfg.env.anchor_obs else 0)
        cfg.policy_trainer.anchor_obs = cfg.env.anchor_obs
        cfg.policy_trainer.imu_sat_prob = cfg.env.imu_sat_prob
        cfg.policy_trainer.imu_gyro_limit = cfg.env.imu_gyro_limit
        cfg.policy_trainer.imu_accel_k_max = cfg.env.imu_accel_k_max
        cfg.policy_trainer.imu_init_tilt_deg = cfg.env.imu_init_tilt_deg
        if cfg.env.lock_waist:
            from supermimic.envs.lock_waist import LOCKED_JOINT_IDS

            cfg.world_model.state_spec.locked_joints = LOCKED_JOINT_IDS
        else:
            assert not cfg.world_model.state_spec.locked_joints, "locked_joints without --env.lock-waist"
        self.rank, local_rank, self.world = init_distributed()
        self.is_main = self.rank == 0
        if self.world > 1:
            cfg.device = f"cuda:{local_rank}"
            # Paper: lr x sqrt(2) for 2 GPUs (each GPU keeps its own 4096 envs and buffer).
            cfg.wm_trainer.lr *= self.world**0.5
            cfg.policy_trainer.lr *= self.world**0.5
            cfg.policy_trainer.critic_lr *= self.world**0.5
            if cfg.free_walk or cfg.footstep_walk:
                cfg.amp.lr *= self.world**0.5
            if cfg.schedule.lr_constant is not None:
                cfg.schedule.lr_constant *= self.world**0.5
        torch.manual_seed(cfg.seed + 1000 * self.rank)
        self.device = cfg.device
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.log_dir / "tb")) if self.is_main else None

        if cfg.free_walk or cfg.footstep_walk:
            files: list[Path] = []
        elif cfg.data.library is not None:
            files = [cfg.data.library]
            cfg.env.compact_library = True
        else:
            files = discover_npz(cfg.data.npz_dir, limit=cfg.data.limit, names=cfg.data.clips, manifest=cfg.data.manifest)
        if not (cfg.free_walk or cfg.footstep_walk) and not files:
            raise FileNotFoundError(f"no clips under {cfg.data.npz_dir}")

        env_extra: dict = {}
        if "history_length" in _ENV_CFG_FIELDS:
            env_extra["history_length"] = cfg.env.obs_history
        if "omni_walk" in _ENV_CFG_FIELDS:
            env_extra["omni_walk"] = cfg.env.omni_walk
        if "free_walk" in _ENV_CFG_FIELDS:
            env_extra["free_walk"] = cfg.env.free_walk
        if "footstep_walk" in _ENV_CFG_FIELDS:
            env_extra["footstep_walk"] = cfg.env.footstep_walk
        if "free_push_enabled" in _ENV_CFG_FIELDS:
            env_extra["free_push_enabled"] = cfg.env.free_push_enabled
        if "free_push_dv_xy" in _ENV_CFG_FIELDS:
            env_extra["free_push_dv_xy"] = cfg.env.free_push_dv_xy
        if "footstep_push_dv_xy" in _ENV_CFG_FIELDS:
            env_extra["footstep_push_dv_xy"] = cfg.env.footstep_push_dv_xy
        if "footstep_push_dw_max" in _ENV_CFG_FIELDS:
            env_extra["footstep_push_dw_max"] = cfg.env.footstep_push_dw_max
        if "free_push_dw" in _ENV_CFG_FIELDS:
            env_extra["free_push_dw"] = cfg.env.free_push_dw
        if "elbow_soft_upper" in _ENV_CFG_FIELDS:
            env_extra["elbow_soft_upper"] = cfg.env.elbow_soft_upper
        if "stand_pelvis_z" in _ENV_CFG_FIELDS:
            env_extra["stand_pelvis_z"] = cfg.env.stand_pelvis_z
        if "obs_history" in _ENV_CFG_FIELDS:
            env_extra["obs_history"] = cfg.env.obs_history
        if "rough_flat" in _ENV_CFG_FIELDS:
            env_extra["rough_flat"] = cfg.env.rough_flat
        if "max_roughness_m" in _ENV_CFG_FIELDS:
            env_extra["max_roughness_m"] = cfg.env.max_roughness_m
        if "joint_torque_weight" in _ENV_CFG_FIELDS:
            env_extra["joint_torque_weight"] = cfg.env.joint_torque_weight
        if "joint_vel_hinge_weight" in _ENV_CFG_FIELDS:
            env_extra["joint_vel_hinge_weight"] = cfg.env.joint_vel_hinge_weight
        if "joint_vel_hinge_thr" in _ENV_CFG_FIELDS:
            env_extra["joint_vel_hinge_thr"] = cfg.env.joint_vel_hinge_thr
        if "unitree_hip_roll_effort" in _ENV_CFG_FIELDS:
            env_extra["unitree_hip_roll_effort"] = cfg.omni_walk or cfg.free_walk or cfg.footstep_walk

        extra_cmd_kw = (
            {}
            if (cfg.free_walk or cfg.footstep_walk)
            else dict(
                gmax_mode=cfg.env.sampler_gmax_mode,
                softmax_temp=cfg.env.sampler_softmax_temp,
                ema_alpha=cfg.env.sampler_ema_alpha,
                count_warmstart=cfg.env.sampler_count_warmstart,
                hard_clip_cap=cfg.env.sampler_hard_clip_cap,
                fail_reset_frac=cfg.env.fail_reset_frac,
                fail_reset_list=None if cfg.env.fail_reset_list is None else str(cfg.env.fail_reset_list),
                fail_reset_window_s=cfg.env.fail_reset_window_s,
                **(
                    {
                        "real_reset_prob": cfg.env.real_reset_prob,
                        "real_reset_file": str(cfg.env.real_reset_file),
                        "real_reset_vel": cfg.env.real_reset_vel,
                        "real_reset_dz": tuple(cfg.env.real_reset_dz),
                        "real_reset_dvz": cfg.env.real_reset_dvz,
                        "real_reset_tilt_deg": cfg.env.real_reset_tilt_deg,
                        "real_reset_joint_pos_noise": cfg.env.real_reset_joint_pos_noise,
                        "real_reset_joint_vel_noise": cfg.env.real_reset_joint_vel_noise,
                    }
                    if cfg.env.real_reset_file is not None
                    else {}
                ),
            )
        )

        env_cfg_args = SuperMimicEnvCfgArgs(
            npz_files=[str(f) for f in files],
            num_envs=cfg.env.num_envs,
            future_frames=cfg.env.future_frames,
            episode_length_s=cfg.env.episode_length_s,
            action_noise_std=cfg.env.action_noise_std,
            free_flight_weight=cfg.env.free_flight_weight,
            free_alternate_support_weight=cfg.env.free_alternate_support_weight,
            free_support_lag_steps=cfg.env.free_support_lag_steps,
            obs_noise=cfg.env.obs_noise,
            reset_noise=cfg.env.reset_noise,
            domain_randomization=cfg.env.domain_randomization,
            sampling_mode=cfg.env.sampling_mode,
            replay_capacity=cfg.env.replay_capacity,
            compact_library=cfg.env.compact_library,
            anchor_obs=cfg.env.anchor_obs,
            lock_waist=cfg.env.lock_waist,
            lock_waist_refs=cfg.env.lock_waist_refs,
            locked_action_weight=cfg.env.locked_action_weight,
            tilt_hinge_weight=cfg.env.tilt_hinge_weight,
            tilt_hinge_knee=cfg.env.tilt_hinge_knee,
            yaw_rate_hinge_weight=cfg.env.yaw_rate_hinge_weight,
            yaw_rate_hinge_thr=cfg.env.yaw_rate_hinge_thr,
            imu_sat_prob=cfg.env.imu_sat_prob,
            imu_gyro_limit=cfg.env.imu_gyro_limit,
            imu_accel_k_max=cfg.env.imu_accel_k_max,
            dr_kp_range=cfg.env.dr_kp_range,
            dr_torso_mass_add=cfg.env.dr_torso_mass_add,
            dr_action_delay_substeps=cfg.env.dr_action_delay_substeps,
            dr_knee_effort_scale=cfg.env.dr_knee_effort_scale,
            dr_push_prob=cfg.env.dr_push_prob,
            dr_push_frames=cfg.env.dr_push_frames,
            dr_push_steps=cfg.env.dr_push_steps,
            dr_push_force=cfg.env.dr_push_force,
            dr_push_torque=cfg.env.dr_push_torque,
            dr_push_clips=cfg.env.dr_push_clips,
            waist_coupling=cfg.env.waist_coupling,
            waist_coupling_k=cfg.env.waist_coupling_k,
            waist_coupling_c=cfg.env.waist_coupling_c,
            waist_roll_range=cfg.env.waist_roll_range,
            waist_roll_model_soft_limits=cfg.env.waist_roll_model_soft_limits,
            dr_waist_roll_damping=cfg.env.dr_waist_roll_damping,
            dr_waist_roll_friction=cfg.env.dr_waist_roll_friction,
            seed=cfg.seed + 1000 * self.rank,
            **env_extra,
            extra_command_kwargs=extra_cmd_kw,
        )
        if cfg.footstep_walk:
            from supermimic.envs import make_default_footstep_walk_reward_cfg

            locked_ids = tuple(cfg.world_model.state_spec.locked_joints) if cfg.env.lock_waist else ()
            env_cfg_args.footstep_walk_reward_cfg = make_default_footstep_walk_reward_cfg(env_cfg_args, locked_ids)
        elif cfg.free_walk:
            from supermimic.envs import make_default_free_walk_reward_cfg

            locked_ids = tuple(cfg.world_model.state_spec.locked_joints) if cfg.env.lock_waist else ()
            env_cfg_args.free_walk_reward_cfg = make_default_free_walk_reward_cfg(env_cfg_args, locked_ids)
        elif cfg.omni_walk:
            locked_ids = tuple(cfg.world_model.state_spec.locked_joints) if cfg.env.lock_waist else ()
            env_cfg_args.omni_reward_cfg = make_default_omni_reward_cfg(env_cfg_args, locked_ids)

        self.env = make_env(env_cfg_args, device=self.device)
        env = self.env
        self.command = env.command_manager.get_term("motion")
        self._gen2_sampler = None
        self._gen2_ratios: Gen2MixedCmdRatios | None = None
        if cfg.footstep_walk and cfg.gen2_mixed_cmd.enabled:
            self._gen2_sampler = setup_gen2_mixed_cmd_on_command(
                self.command,
                cfg.gen2_mixed_cmd,
                device=self.device,
            )
            if self.is_main:
                g2 = cfg.gen2_mixed_cmd
                print(
                    f"[INFO] enabled Gen 2+ mixed-command finetuning "
                    f"(learned={g2.learned_path_ratio:.2f}, boundary={g2.boundary_explore_ratio:.2f} "
                    f"[floor>={g2.min_boundary_explore_ratio:.2f}], retarget_stop={g2.retarget_stop_ratio:.2f}, "
                    f"replan_period_s={g2.replan_period_s:.3f}, ckpt={g2.sampler_ckpt})",
                    flush=True,
                )
        self.lib = getattr(self.command, "library", None)
        self.recorder = env.recorder_manager.get_term("replay")
        self.buffer = self.recorder.buffer
        robot = env.scene["robot"]

        fk = G1Kinematics(load_g1_model(), device=self.device)
        q0_full, soft_full = full_joint_constants(robot)
        self._q0_full = q0_full
        if cfg.footstep_walk and getattr(env_cfg_args, "footstep_walk_reward_cfg", None) is not None:
            reward_cfg = env_cfg_args.footstep_walk_reward_cfg
        elif cfg.free_walk and getattr(env_cfg_args, "free_walk_reward_cfg", None) is not None:
            reward_cfg = env_cfg_args.free_walk_reward_cfg
        elif cfg.omni_walk and env_cfg_args.omni_reward_cfg is not None:
            reward_cfg = env_cfg_args.omni_reward_cfg
        else:
            rew_kw = {
                "w_tilt_hinge": cfg.env.tilt_hinge_weight,
                "tilt_hinge_knee": cfg.env.tilt_hinge_knee,
                "w_joint_torque": cfg.env.joint_torque_weight,
            }
            if cfg.omni_walk and "omni_walk" in _REW_CFG_FIELDS:
                rew_kw["omni_walk"] = True
            if cfg.free_walk and "free_walk" in _REW_CFG_FIELDS:
                rew_kw["free_walk"] = True
            reward_cfg = TrackingRewardCfg(**rew_kw)
            if cfg.env.joint_vel_hinge_weight != 0.0:
                from supermimic.data.motion_convert import G1_JOINT_NAMES

                assert list(robot.joint_names) == list(G1_JOINT_NAMES) or cfg.env.lock_waist, "state joint order != G1_JOINT_NAMES"
                reward_cfg.w_joint_vel_hinge = cfg.env.joint_vel_hinge_weight
                reward_cfg.joint_vel_hinge_ids = tuple(G1_JOINT_NAMES.index(n) for n in cfg.env.joint_vel_hinge_joints)
                reward_cfg.joint_vel_hinge_thr = cfg.env.joint_vel_hinge_thr
            reward_cfg.w_yaw_rate_hinge = cfg.env.yaw_rate_hinge_weight
            reward_cfg.yaw_rate_hinge_thr = cfg.env.yaw_rate_hinge_thr
            if cfg.env.lock_waist:
                reward_cfg.locked_action_ids = cfg.world_model.state_spec.locked_joints
                reward_cfg.w_locked_action = cfg.env.locked_action_weight
        pd = None
        if reward_cfg.w_joint_torque != 0.0:
            jt_kw = (
                {"unitree_hip_roll_effort": True}
                if ((cfg.omni_walk or cfg.free_walk or cfg.footstep_walk) and "unitree_hip_roll_effort" in _JT_CONST_PARAMS)
                else {}
            )
            pd = joint_torque_constants(cfg.env.joint_torque_jw, cfg.env.joint_torque_jw_default, self.device, **jt_kw)
            assert torch.allclose(pd["q0"], q0_full.to(pd["q0"]), atol=1e-6), "mjlab default pose != robot default pose"
            if self.lib is not None and hasattr(self.lib, "default_joint_pos"):
                assert torch.allclose(pd["q0"], self.lib.default_joint_pos.to(pd["q0"]), atol=1e-6), "mjlab default pose != library q0"
        heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft_full, q0_full, reward_cfg, pd=pd)
        self.wm = WorldModel(cfg.world_model, heads, self.device)
        self.policy = Policy(cfg.policy).to(self.device)
        self.critic = Critic(cfg.critic, pcfg=cfg.policy).to(self.device)

        self.amp_expert = None
        self.amp_disc = None
        self.amp_trainer = None
        amp_lib = _resolve_amp_library(cfg.amp.amp_library)
        cfg.amp.amp_library = amp_lib
        if cfg.free_walk or (cfg.footstep_walk and amp_lib is not None):
            from supermimic.policy.amp import AMPDiscriminator, AMPExpertBuffer, AMPTrainer

            if amp_lib is None:
                raise ValueError("free_walk requires --amp.amp-library pointing to amp_loco_v2.pt")
            self.amp_expert = AMPExpertBuffer(amp_lib, device=self.device)
            self.amp_disc = AMPDiscriminator(cfg.amp).to(self.device)
            self.amp_trainer = AMPTrainer(self.amp_disc, self.amp_expert, cfg.amp)

        if cfg.footstep_walk and cfg.warmstart_free_ckpt is not None and cfg.resume is None:
            ws_info = warmstart_footstep_from_free_walk_ckpt(
                self.policy,
                self.wm,
                cfg.warmstart_free_ckpt,
                amp_disc=self.amp_disc,
            )
            if self.is_main:
                print(
                    f"[INFO] warm-started footstep_walk (Tier B: policy + 170-D WM + AMP) from {cfg.warmstart_free_ckpt}: {ws_info}",
                    flush=True,
                )
        elif cfg.free_walk or cfg.footstep_walk:
            wm_ws = cfg.warmstart_wm_ckpt or cfg.warmstart_ckpt
            if wm_ws is not None and cfg.resume is None:
                ws_info = warmstart_wm_from_mimic_ckpt(self.wm, wm_ws)
                if self.is_main:
                    print(f"[INFO] warm-started 170-D world model (only) from {wm_ws}: {ws_info}", flush=True)
        elif cfg.warmstart_ckpt is not None and cfg.resume is None:
            ws_info = warmstart_omni_from_mimic_ckpt(self.policy, self.wm, cfg.warmstart_ckpt)
            if self.is_main:
                print(f"[INFO] warm-started omni policy & world model from {cfg.warmstart_ckpt}: {ws_info}", flush=True)

        for m in (self.wm, self.policy, self.critic):
            broadcast_params(m)
        if self.amp_disc is not None:
            broadcast_params(self.amp_disc)

        goal_rollout_fn = self._make_goal_rollout_fn() if cfg.omni_walk else None
        self.wm_trainer = WorldModelTrainer(self.wm, self.lib, cfg.wm_trainer)
        self.policy_trainer = PolicyTrainer(
            self.wm,
            self.policy,
            self.critic,
            self.lib,
            cfg.policy_trainer,
            goal_rollout_fn=goal_rollout_fn,
            default_joint_pos=q0_full,
            amp_disc=self.amp_disc,
        )
        n_params = lambda m: sum(p.numel() for p in m.parameters())
        if self.is_main:
            amp_str = f", amp {n_params(self.amp_disc)/1e6:.3f}M" if self.amp_disc is not None else ""
            print(f"[INFO] params: world model {n_params(self.wm)/1e6:.2f}M, policy {n_params(self.policy)/1e6:.2f}M, critic {n_params(self.critic)/1e6:.3f}M{amp_str}")

        if self.lib is not None and hasattr(self.lib, "bin_end") and hasattr(self.lib, "clip_last"):
            self.tail_bins = self.lib.bin_end == self.lib.clip_last[self.lib.bin_clip] + 1
        else:
            self.tail_bins = None
        self.ep_reward_sum = torch.zeros(env.num_envs, device=self.device)
        self.ep_len = torch.zeros(env.num_envs, device=self.device)
        self.reward_cfg = reward_cfg
        self.max_step_reward = heads.reward_cfg.max_step_reward
        self.iteration = 0
        self.num_updates = 0
        self._utd_acc = 0.0
        self._curriculum_stage = 0
        self._free_schedule: FreeWalkSchedule | None = None
        self._footstep_schedule: FootstepSchedule | None = None
        if cfg.resume is not None:
            self.load(cfg.resume)
        self.guard = None
        if cfg.footstep_walk:
            guard = StabilityGuard(cfg.stability, self.device, self.log_dir, self._diagnostic_context)
            self.policy_trainer.guard = guard
            if cfg.stability.enabled:
                self.guard = self.wm_trainer.guard = guard
                if self.amp_trainer is not None:
                    self.amp_trainer.guard = guard
                if guard.check_finite:
                    self.buffer.pending_checks = []
                    guard.check("initial_state", self._training_state())
        self.start_iteration = self.iteration
        if self.is_main:
            if self._restored_resume_fields:
                print(
                    f"[INFO] preserved prior resume metadata: {', '.join(self._restored_resume_fields)}",
                    flush=True,
                )
            cfg_payload = asdict(cfg)
            cfg_payload["reward_cfg"] = asdict(self.reward_cfg)
            (self.log_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2, default=str))

    # ------------------------------------------------------------------ omni hooks

    def _make_goal_rollout_fn(self):
        cmd = self.command
        if hasattr(cmd, "imagination_rollout") and callable(cmd.imagination_rollout):
            return cmd.imagination_rollout
        if hasattr(cmd, "rollout_horizon") and callable(cmd.rollout_horizon):
            return cmd.rollout_horizon
        synth = getattr(cmd, "synthesizer", None)
        if synth is not None and hasattr(synth, "rollout_horizon"):
            def _roll(start, horizon: int, future_frames: int):
                st = start.synth_state or {}
                c_raw = start.cmd_raw if start.cmd_raw is not None else torch.zeros(start.state.shape[0], 3, device=start.state.device)
                return synth.rollout_horizon(st.get("synth"), st.get("filter"), c_raw, H=horizon, K=future_frames)
            return _roll
        return None

    def curriculum_stage_at(self, iteration: int) -> int:
        s1, s2, s3 = self.cfg.env.curriculum_stages
        if iteration < s1:
            return 1
        if iteration < s2:
            return 2
        if iteration < s3:
            return 3
        return 4

    @staticmethod
    def _iter_event_funcs(ev_mgr):
        seen: set[int] = set()
        mode_cfgs = getattr(ev_mgr, "_mode_term_cfgs", None)
        if isinstance(mode_cfgs, dict):
            for cfgs in mode_cfgs.values():
                for term in cfgs:
                    fn = getattr(term, "func", term)
                    if id(fn) not in seen:
                        seen.add(id(fn))
                        yield fn
        terms = getattr(ev_mgr, "_terms", None)
        if isinstance(terms, dict):
            for term in terms.values():
                fn = getattr(term, "func", term)
                if id(fn) not in seen:
                    seen.add(id(fn))
                    yield fn

    @torch.no_grad()
    def _fk_ankle_z(self, states: torch.Tensor) -> torch.Tensor:
        bodies = self.wm.heads.robot_bodies(states)
        al, ar = int(self.wm.heads.ankle_indices[0]), int(self.wm.heads.ankle_indices[1])
        return torch.stack([bodies["pos"][..., al, 2], bodies["pos"][..., ar, 2]], dim=-1)

    def _apply_curriculum(self, iteration: int) -> None:
        if self.cfg.schedule.action_noise_final is not None:
            u_noise = min(1.0, max(0.0, float(iteration) / float(max(1, self.cfg.schedule.total_iterations))))
            a0 = 0.50
            a1 = max(a0 + 1e-6, float(self.cfg.schedule.lr_decay_fraction))
            t_n = min(1.0, max(0.0, (u_noise - a0) / (a1 - a0)))
            s_n = 0.5 * (1.0 - math.cos(math.pi * t_n))
            noise_now = float(self.cfg.env.action_noise_std) + (
                float(self.cfg.schedule.action_noise_final) - float(self.cfg.env.action_noise_std)
            ) * s_n
            act_mgr = getattr(self.env, "action_manager", None)
            if act_mgr is not None and hasattr(act_mgr, "get_term"):
                try:
                    act_term = act_mgr.get_term("joint_pos")
                    if hasattr(act_term, "noise_std"):
                        act_term.noise_std = float(noise_now)
                except (KeyError, AttributeError):
                    pass
            self._action_noise_std_now = float(noise_now)
        else:
            self._action_noise_std_now = float(self.cfg.env.action_noise_std)

        if self.cfg.footstep_walk:
            sched = footstep_walk_curriculum_at(
                iteration,
                self.cfg.schedule.total_iterations,
                self.cfg.footstep_curriculum,
            )
            push_on = bool(self.cfg.footstep_curriculum.enable_push)
            push_scale = sched.push_scale if push_on else 0.0
            imag_push_prob = sched.imag_push_prob if push_on else 0.0
            w_amp = sched.w_amp if self.amp_disc is not None else 0.0
            self._footstep_schedule = FootstepSchedule(
                progress=sched.progress,
                phase=sched.phase,
                w_amp=float(w_amp),
                step_scale=sched.step_scale,
                retarget_prob=sched.retarget_prob,
                push_scale=float(push_scale),
                imag_push_prob=float(imag_push_prob),
                mu_range=sched.mu_range,
            )
            if hasattr(self.command, "set_curriculum") and callable(self.command.set_curriculum):
                self.command.set_curriculum(sched.step_scale, sched.retarget_prob)
            ev_mgr = getattr(self.env, "event_manager", None)
            if ev_mgr is not None:
                for fn in self._iter_event_funcs(ev_mgr):
                    if hasattr(fn, "set_push_scale") and callable(fn.set_push_scale):
                        fn.set_push_scale(push_scale)
            push_ev = getattr(self.env, "_sm_velocity_impulse", None)
            if push_ev is not None and hasattr(push_ev, "set_push_scale") and callable(push_ev.set_push_scale):
                push_ev.set_push_scale(push_scale)
            trib = getattr(self.env, "_sm_tribology", None)
            if trib is not None and hasattr(trib, "set_mu_range") and callable(trib.set_mu_range):
                trib.set_mu_range(sched.mu_range[0], sched.mu_range[1])
            self.policy_trainer.set_curriculum(
                w_amp,
                push_scale,
                imag_push_prob,
                step_scale=sched.step_scale,
                retarget_prob=sched.retarget_prob,
            )
            g2_cfg = getattr(self.cfg, "gen2_mixed_cmd", None)
            if g2_cfg is not None and g2_cfg.enabled:
                ratios = compute_gen2_mixed_cmd_ratios(
                    sched.progress,
                    g2_cfg,
                    iteration=iteration,
                    total_iterations=self.cfg.schedule.total_iterations,
                )
                self._gen2_ratios = ratios
                if hasattr(self.command, "set_gen2_mix_ratios") and callable(self.command.set_gen2_mix_ratios):
                    self.command.set_gen2_mix_ratios(
                        ratios.learned_path_ratio,
                        ratios.boundary_explore_ratio,
                        ratios.retarget_stop_ratio,
                    )
            if sched.phase != self._curriculum_stage:
                self._curriculum_stage = sched.phase
                if self.is_main:
                    print(
                        f"[INFO] footstep_walk curriculum entered Phase {sched.phase} at iteration {iteration} "
                        f"(w_amp={w_amp:.3f}, step_scale={sched.step_scale:.3f}, retarget={sched.retarget_prob:.3f}, "
                        f"push_on={push_on}, push_scale={push_scale:.3f}, imag_push={imag_push_prob:.3f}, mu={sched.mu_range})",
                        flush=True,
                    )
            return
        if self.cfg.free_walk:
            sched = free_walk_curriculum_at(iteration, self.cfg.schedule.total_iterations, self.cfg.free_curriculum)
            self._free_schedule = sched
            if hasattr(self.command, "set_curriculum") and callable(self.command.set_curriculum):
                self.command.set_curriculum(sched.cmd_scale, sched.agile_prob)
            ev_mgr = getattr(self.env, "event_manager", None)
            if ev_mgr is not None:
                for fn in self._iter_event_funcs(ev_mgr):
                    if hasattr(fn, "set_push_scale") and callable(fn.set_push_scale):
                        fn.set_push_scale(sched.push_scale)
            push_ev = getattr(self.env, "_sm_velocity_impulse", None)
            if push_ev is not None and hasattr(push_ev, "set_push_scale") and callable(push_ev.set_push_scale):
                push_ev.set_push_scale(sched.push_scale)
            trib = getattr(self.env, "_sm_tribology", None)
            if trib is not None and hasattr(trib, "set_mu_range") and callable(trib.set_mu_range):
                trib.set_mu_range(sched.mu_range[0], sched.mu_range[1])
            self.policy_trainer.set_curriculum(sched.w_amp, sched.push_scale, sched.imag_push_prob)
            if sched.phase != self._curriculum_stage:
                self._curriculum_stage = sched.phase
                if self.is_main:
                    print(
                        f"[INFO] free_walk curriculum entered Phase {sched.phase} at iteration {iteration} "
                        f"(w_amp={sched.w_amp:.3f}, cmd_scale={sched.cmd_scale:.3f}, agile={sched.agile_prob:.3f}, "
                        f"push_scale={sched.push_scale:.3f}, imag_push={sched.imag_push_prob:.3f}, mu={sched.mu_range})",
                        flush=True,
                    )
            return
        if not self.cfg.omni_walk:
            return
        stage = self.curriculum_stage_at(iteration)
        if stage == self._curriculum_stage:
            return
        self._curriculum_stage = stage
        for obj in (self.command, getattr(self.command, "sampler", None)):
            if obj is None:
                continue
            if hasattr(obj, "set_curriculum_stage") and callable(obj.set_curriculum_stage):
                obj.set_curriculum_stage(stage)
            elif hasattr(obj, "set_stage") and callable(obj.set_stage):
                obj.set_stage(stage)
            elif hasattr(obj, "maybe_advance_stage") and callable(obj.maybe_advance_stage):
                try:
                    obj.maybe_advance_stage(iteration)
                except TypeError:
                    pass
        trib = getattr(self.env, "_sm_tribology", None)
        if trib is not None and hasattr(trib, "set_curriculum_stage") and callable(trib.set_curriculum_stage):
            trib.set_curriculum_stage(stage)
        ev_mgr = getattr(self.env, "event_manager", None)
        if ev_mgr is not None:
            for fn in self._iter_event_funcs(ev_mgr):
                if hasattr(fn, "set_curriculum_stage") and callable(fn.set_curriculum_stage):
                    fn.set_curriculum_stage(stage)
        if self.is_main:
            if self.writer is not None:
                self.writer.add_scalar("curriculum/stage", stage, iteration)
            print(f"[INFO] omni_walk curriculum advanced to Stage {stage} at iteration {iteration}", flush=True)

    # ------------------------------------------------------------------ checkpoints

    def _diagnostic_context(self):
        return {
            "iteration": self.iteration, "update": self.num_updates, "learning_rates": self.effective_lrs(),
            "gen2": asdict(self._gen2_ratios) if self._gen2_ratios else None,
            "curriculum": asdict(self._footstep_schedule) if self._footstep_schedule else None,
        }

    def _training_state(self):
        amp_dict: dict = {}
        if self.amp_disc is not None:
            amp_dict["amp"] = self.amp_disc.state_dict()
        if self.amp_trainer is not None:
            opt = getattr(self.amp_trainer, "opt", None) or getattr(self.amp_trainer, "optimizer", None)
            if opt is not None:
                amp_dict["amp_opt"] = opt.state_dict()
            elif hasattr(self.amp_trainer, "state_dict"):
                amp_dict["amp_opt"] = self.amp_trainer.state_dict()
        extra_dict: dict = {}
        target_critic = getattr(self.policy_trainer, "target_critic", None)
        if target_critic is not None:
            extra_dict["target_critic"] = target_critic.state_dict()
        return {
            "wm": self.wm.state_dict(),
            "policy": self.policy.state_dict(),
            "critic": self.critic.state_dict(),
            "wm_opt": self.wm_trainer.opt.state_dict(),
            "policy_opt": self.policy_trainer.opt.state_dict(),
            "critic_opt": self.policy_trainer.critic_opt.state_dict(),
            **amp_dict,
            **extra_dict,
        }

    def save(self, name: str = "ckpt_latest.pt") -> None:
        guard = getattr(self, "guard", None)
        if not self.is_main and guard is None:
            return
        state = self._training_state()
        if guard is not None:
            guard.check("checkpoint", state, force=True)
        if not self.is_main:
            return
        sampler_dict = self.command.sampler_state() if hasattr(self.command, "sampler_state") else {}
        extra_dict = {}
        if self.cfg.footstep_walk:
            extra_dict["stability"] = asdict(self.cfg.stability)
            extra_dict["footstep_curriculum"] = asdict(self.cfg.footstep_curriculum)
            g2_cfg = getattr(self.cfg, "gen2_mixed_cmd", None)
            if g2_cfg is not None and g2_cfg.enabled:
                extra_dict["gen2_mixed_cmd"] = asdict(g2_cfg)
        reward_cfg = getattr(self, "reward_cfg", None)
        if reward_cfg is not None:
            extra_dict["reward_cfg"] = asdict(reward_cfg)
        save = atomic_save if guard is not None else torch.save
        save(
            {
                "iteration": self.iteration,
                "num_updates": self.num_updates,
                **state,
                **extra_dict,
                **sampler_dict,
                "config": asdict(self.cfg),
            },
            self.log_dir / name,
        )

    def load(self, path: Path) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.wm.load_state_dict(ck["wm"])
        self.policy.load_state_dict(ck["policy"])
        self.critic.load_state_dict(ck["critic"])
        if hasattr(self.wm_trainer, "load_optimizer_state_dict"):
            wm_opt_msg = self.wm_trainer.load_optimizer_state_dict(ck["wm_opt"])
            if self.is_main and wm_opt_msg != "loaded":
                print(f"[INFO] wm_opt state dict: {wm_opt_msg}", flush=True)
        else:
            self.wm_trainer.opt.load_state_dict(ck["wm_opt"])
        self.policy_trainer.opt.load_state_dict(ck["policy_opt"])
        self.policy_trainer.critic_opt.load_state_dict(ck["critic_opt"])
        target_critic = getattr(self.policy_trainer, "target_critic", None)
        if target_critic is not None:
            if "target_critic" in ck:
                target_critic.load_state_dict(ck["target_critic"])
                target_critic.eval()
                target_critic.requires_grad_(False)
            else:
                self.policy_trainer.sync_target_critic()
        ck_prior: dict = {}
        if isinstance(ck.get("config"), dict):
            ck_prior.update(ck["config"])
        if isinstance(ck.get("footstep_curriculum"), dict):
            ck_prior["footstep_curriculum"] = ck["footstep_curriculum"]
        if isinstance(ck.get("gen2_mixed_cmd"), dict):
            ck_prior["gen2_mixed_cmd"] = ck["gen2_mixed_cmd"]
        if isinstance(ck.get("stability"), dict):
            ck_prior["stability"] = ck["stability"]
        if ck_prior:
            cli_argv = getattr(self.cfg, "_cli_argv", None)
            extra_restored = _restore_resume_metadata(self.cfg, ck_prior, argv=cli_argv)
            if extra_restored:
                if hasattr(self, "_restored_resume_fields"):
                    self._restored_resume_fields.extend(extra_restored)
                if self.cfg.footstep_walk:
                    self.cfg.sync_footstep_push_cfg()
                    g2_cfg = getattr(self.cfg, "gen2_mixed_cmd", None)
                    if (
                        g2_cfg is not None
                        and g2_cfg.enabled
                        and getattr(self, "_gen2_sampler", None) is None
                        and hasattr(self, "command")
                        and hasattr(self.command, "configure_gen2_mixed_cmd")
                    ):
                        self._gen2_sampler = setup_gen2_mixed_cmd_on_command(
                            self.command,
                            g2_cfg,
                            device=self.device,
                        )
                    if self.is_main and self.cfg.footstep_curriculum.enable_push:
                        ev_mgr = getattr(getattr(self, "env", None), "event_manager", None)
                        has_sim_push = getattr(getattr(self, "env", None), "_sm_velocity_impulse", None) is not None or (
                            ev_mgr is not None
                            and any(hasattr(fn, "set_push_scale") for fn in self._iter_event_funcs(ev_mgr))
                        )
                        if ev_mgr is not None and not has_sim_push:
                            print(
                                "[WARN] enable_push=True restored in load() after env creation without RandomVelocityImpulse",
                                flush=True,
                            )
        if self.amp_disc is not None and "amp" in ck:
            self.amp_disc.load_state_dict(ck["amp"])
        if self.amp_trainer is not None and "amp_opt" in ck:
            opt = getattr(self.amp_trainer, "opt", None) or getattr(self.amp_trainer, "optimizer", None)
            if opt is not None and isinstance(ck["amp_opt"], dict) and "param_groups" in ck["amp_opt"]:
                opt.load_state_dict(ck["amp_opt"])
            elif hasattr(self.amp_trainer, "load_state_dict"):
                self.amp_trainer.load_state_dict(ck["amp_opt"])
        sampler = "no sampler state"
        if hasattr(self.command, "reset_sampler_state") and self.cfg.resume_reset_sampler:
            self.command.reset_sampler_state()
            nb = self.command.bin_return.shape[0] if hasattr(self.command, "bin_return") else 0
            sampler = f"sampler reset (over {nb} bins)"
        elif hasattr(self.command, "load_sampler_state"):
            sampler = self.command.load_sampler_state(ck)
        self.iteration = ck["iteration"]
        self.num_updates = ck["num_updates"]
        if self.is_main:
            print(f"[INFO] resumed from {path} at iteration {self.iteration}; {sampler}")

    # ------------------------------------------------------------------ learning rates

    def lr_at(self, iteration: int) -> tuple[float, float]:
        cfg, sch = self.cfg, self.cfg.schedule
        if sch.lr_constant is not None:
            lr_wm = float(sch.lr_constant)
            lr_pi = lr_wm * cfg.policy_trainer.lr / max(cfg.wm_trainer.lr, 1e-12)
            return lr_wm, lr_pi
        warmup_iters = (
            round(float(sch.lr_warmup_updates) / max(float(sch.updates_per_env_step), 1e-9))
            if sch.lr_warmup_updates > 0
            else 0
        )
        wm_final = sch.lr_final_ratio if sch.wm_lr_final_ratio is None else float(sch.wm_lr_final_ratio)
        lr_wm = cosine_lr(
            iteration,
            sch.total_iterations,
            cfg.wm_trainer.lr,
            wm_final,
            sch.lr_decay_fraction,
            warmup_steps=warmup_iters,
        )
        lr_pi = cosine_lr(
            iteration,
            sch.total_iterations,
            cfg.policy_trainer.lr,
            sch.lr_final_ratio,
            sch.lr_decay_fraction,
            warmup_steps=warmup_iters,
        )
        return lr_wm, lr_pi

    def apply_lr(self, iteration: int) -> float:
        lr_wm, lr_pi = self.lr_at(iteration)
        sch = self.cfg.schedule
        backbone_scale = (
            float(sch.wm_backbone_warmup_scale)
            if (sch.wm_backbone_warmup_iters > 0 and iteration < sch.wm_backbone_warmup_iters)
            else 1.0
        )
        if _WM_SET_LR_HAS_BACKBONE_SCALE:
            self.wm_trainer.set_lr(lr_wm, backbone_scale=backbone_scale)
        else:
            self.wm_trainer.set_lr(lr_wm)
        self.policy_trainer.set_lr(lr_pi)  # preserves critic_lr / lr ratio
        if self.amp_trainer is not None:
            lr_amp = lr_pi * self.cfg.amp.lr / max(self.cfg.policy_trainer.lr, 1e-12)
            self.amp_trainer.set_lr(lr_amp)
        return lr_wm

    def effective_lrs(self) -> dict[str, float]:
        lrs = {
            "world_model": self.wm_trainer.opt.param_groups[0]["lr"],
            "policy": self.policy_trainer.opt.param_groups[0]["lr"],
            "critic": self.policy_trainer.critic_opt.param_groups[0]["lr"],
        }
        if self.amp_trainer is not None:
            opt = getattr(self.amp_trainer, "opt", None) or getattr(self.amp_trainer, "optimizer", None)
            if opt is not None:
                lrs["amp"] = opt.param_groups[0]["lr"]
        return lrs

    # ------------------------------------------------------------------ main loop

    @torch.no_grad()
    def act(self, obs) -> torch.Tensor:
        return self.policy(obs["policy"], obs["goal"])

    def run(self) -> None:
        try:
            self._run()
        finally:
            # On failure release the process group without saving a final checkpoint.
            if self.writer is not None:
                self.writer.close()
            finalize()

    def _run(self) -> None:
        guard = self.guard
        cfg = self.cfg
        sch = cfg.schedule
        env = self.env
        self._apply_curriculum(self.iteration)
        obs, _ = env.reset()
        self.apply_lr(self.iteration)
        if self.is_main:
            mode = f"constant {sch.lr_constant:.3g}" if sch.lr_constant is not None else "cosine"
            lrs = ", ".join(f"{k} {v:.3g}" for k, v in self.effective_lrs().items())
            print(f"[INFO] lr schedule {mode}; effective lr at iteration {self.iteration}: {lrs}", flush=True)
        t_start = time.time()
        timers = {"sim": 0.0, "wm": 0.0, "policy": 0.0}
        if self.amp_trainer is not None:
            timers["amp"] = 0.0
        agg: dict[str, float] = {}
        agg_n = 0
        finished_returns: list[float] = []
        finished_lens: list[float] = []
        last_log = time.time()

        stop_at = sch.total_iterations
        if sch.stop_at_iteration is not None:
            stop_at = min(stop_at, sch.stop_at_iteration)
        while self.iteration < stop_at:
            self._apply_curriculum(self.iteration)
            # ---------------- (1) collect one vectorised env step
            t0 = time.perf_counter()
            action = self.act(obs)
            if guard is not None:
                guard.check("simulation_input", {"obs": obs, "action": action, "state": self.recorder.prev_s,
                                                 "xi": self.recorder.prev_xi})
                guard.actions(action)
            obs, rew, term, tout, extras = env.step(action)
            if guard is not None and guard.check_finite:
                guard.check("simulation_output", {"obs": obs, "reward": rew, "state": self.recorder.prev_s,
                                                   "xi": self.recorder.prev_xi, "rows": self.buffer.pending_checks},
                            batch={"action": action, "terminated": term, "timeout": tout})
                self.buffer.pending_checks.clear()
            self.ep_reward_sum += rew
            self.ep_len += 1
            done = term | tout
            if done.any():
                ids = done.nonzero().squeeze(-1)
                lens = self.ep_len[ids]
                norm_ret = self.ep_reward_sum[ids] / (self.max_step_reward * lens.clamp_min(1))
                finished_returns.extend(norm_ret.tolist())
                finished_lens.extend(lens.tolist())
                self.ep_reward_sum[ids] = 0.0
                self.ep_len[ids] = 0.0
            torch.cuda.synchronize()
            timers["sim"] += time.perf_counter() - t0
            self.iteration += 1

            # ---------------- (2)+(3) updates at the configured update-to-data ratio
            if self.iteration - self.start_iteration >= sch.warmup_iterations:
                self._utd_acc += sch.updates_per_env_step
                ready = True
                if guard is not None and guard.cfg.replay_guard and (self._utd_acc >= 1.0 or guard.empty_streak):
                    ready = guard.replay_ready(self.buffer, cfg.wm_trainer.window)
                while self._utd_acc >= 1.0:
                    self._utd_acc -= 1.0
                    if not ready:
                        guard.replay_skips += 1
                        continue
                    lr = self.apply_lr(self.iteration)
                    t0 = time.perf_counter()
                    m_wm = self.wm_trainer.update(self.buffer)
                    torch.cuda.synchronize()
                    timers["wm"] += time.perf_counter() - t0
                    m_amp = None
                    if self.amp_trainer is not None:
                        t0 = time.perf_counter()
                        m_amp = self.amp_trainer.update(self.buffer, self._fk_ankle_z, self._q0_full)
                        torch.cuda.synchronize()
                        timers["amp"] += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    critic_only = self.num_updates < sch.critic_warmup_updates
                    m_pi = {}
                    for _ in range(sch.policy_updates_per_wm_update):
                        m_pi = self.policy_trainer.update(self.buffer, critic_only=critic_only)
                    torch.cuda.synchronize()
                    timers["policy"] += time.perf_counter() - t0
                    if guard is not None and (not m_wm or (sch.policy_updates_per_wm_update and not m_pi)):
                        continue
                    self.num_updates += 1
                    for k, v in m_wm.items():
                        agg[f"wm/{k}"] = agg.get(f"wm/{k}", 0.0) + v
                    if m_amp is not None:
                        for k, v in m_amp.items():
                            agg[f"amp/{k}"] = agg.get(f"amp/{k}", 0.0) + v
                    for k, v in m_pi.items():
                        agg[f"policy/{k}"] = agg.get(f"policy/{k}", 0.0) + v
                    eff_lrs = self.effective_lrs()
                    agg["lr"] = lr
                    agg["lr/wm"] = eff_lrs["world_model"]
                    agg["lr/policy"] = eff_lrs["policy"]
                    agg["lr/critic"] = eff_lrs["critic"]
                    agg_n += 1

            # ---------------- logging / checkpoints
            if self.iteration % sch.log_interval == 0:
                it = self.iteration
                elapsed = time.time() - t_start
                if guard is not None and guard.metrics:
                    guard.window_counts(self.buffer, cfg.wm_trainer.window)
                    guard.log(self.writer, it)
                if self.world > 1:
                    tot = allreduce_mean(float(sum(finished_returns))) * self.world
                    cnt = allreduce_mean(float(len(finished_returns))) * self.world
                    finished_returns = [tot / cnt] if cnt > 0 else []
                    n_finished = round(cnt)
                else:
                    n_finished = len(finished_returns)
                if not self.is_main:
                    agg, agg_n = {}, 0
                    finished_returns, finished_lens = [], []
                    timers = {k: 0.0 for k in timers}
                elif agg_n > 0:
                    for k, v in agg.items():
                        no_avg = k == "lr" or k.startswith("lr/")
                        self.writer.add_scalar(k, v / (1 if no_avg else agg_n), it)
                if not self.is_main:
                    tr = float("nan")
                elif finished_returns:
                    tr = sum(finished_returns) / len(finished_returns)
                    self.writer.add_scalar("train/episode_norm_return", tr, it)
                    self.writer.add_scalar("train/episode_len", sum(finished_lens) / max(len(finished_lens), 1), it)
                else:
                    tr = float("nan")
                with torch.no_grad():
                    err = None
                    if (self.is_main and self.buffer.size > 2048
                            and (guard is None or self.buffer.window_stats(8)[0] > 0)):
                        err = self.wm_trainer.online_error(self.buffer, n=1024, k=8)
                    if guard is not None:
                        # Only rank zero evaluates, all ranks must participate in the stop decision.
                        guard.check("online_error", {"nse": err})
                    if err is not None:
                        self.writer.add_scalar("wm/online_nse_1step", float(err[0]), it)
                        self.writer.add_scalar("wm/online_nse_8step", float(err[-1]), it)
                if self.is_main:
                    for k, v in timers.items():
                        self.writer.add_scalar(f"time/{k}_s_per_iter", v / sch.log_interval, it)
                    self.writer.add_scalar("time/hours", elapsed / 3600, it)
                    self.writer.add_scalar("time/updates", self.num_updates, it)
                    if hasattr(self.command, "metrics") and "sampling_entropy" in self.command.metrics:
                        self.writer.add_scalar("sampler/entropy", float(self.command.metrics["sampling_entropy"][0]), it)
                    if hasattr(self.command, "bin_return"):
                        self.writer.add_scalar("sampler/bin_return_mean", float(self.command.bin_return.mean()), it)
                    if hasattr(self.command, "bin_visits"):
                        self.writer.add_scalar("sampler/visited_frac", float((self.command.bin_visits > 0).float().mean()), it)
                    elif hasattr(self.command, "sampler") and hasattr(self.command.sampler, "visits"):
                        self.writer.add_scalar("sampler/visited_frac", float((self.command.sampler.visits > 0).float().mean()), it)
                    if self.cfg.footstep_walk and self._footstep_schedule is not None:
                        fss = self._footstep_schedule
                        self.writer.add_scalar("curriculum/phase", fss.phase, it)
                        self.writer.add_scalar("curriculum/w_amp", fss.w_amp, it)
                        self.writer.add_scalar("curriculum/step_scale", fss.step_scale, it)
                        self.writer.add_scalar("curriculum/retarget_prob", fss.retarget_prob, it)
                        self.writer.add_scalar("curriculum/push_scale", fss.push_scale, it)
                        self.writer.add_scalar("curriculum/imag_push_prob", fss.imag_push_prob, it)
                        self.writer.add_scalar("curriculum/mu_lo", fss.mu_range[0], it)
                        self.writer.add_scalar("curriculum/mu_hi", fss.mu_range[1], it)
                        if self.cfg.schedule.action_noise_final is not None:
                            self.writer.add_scalar("curriculum/action_noise_std", self._action_noise_std_now, it)
                        if self.cfg.gen2_mixed_cmd.enabled:
                            _log_gen2_mix_metrics(
                                self.writer,
                                getattr(self, "_gen2_ratios", None),
                                self.command,
                                it,
                            )
                        _log_footstep_term_reasons(self.writer, env, extras, it)
                    if self.cfg.free_walk and self._free_schedule is not None:
                        fs = self._free_schedule
                        self.writer.add_scalar("curriculum/phase", fs.phase, it)
                        self.writer.add_scalar("curriculum/w_amp", fs.w_amp, it)
                        self.writer.add_scalar("curriculum/cmd_scale", fs.cmd_scale, it)
                        self.writer.add_scalar("curriculum/agile_prob", fs.agile_prob, it)
                        self.writer.add_scalar("curriculum/push_scale", fs.push_scale, it)
                        self.writer.add_scalar("curriculum/imag_push_prob", fs.imag_push_prob, it)
                        self.writer.add_scalar("curriculum/mu_lo", fs.mu_range[0], it)
                        self.writer.add_scalar("curriculum/mu_hi", fs.mu_range[1], it)
                    if hasattr(self.command, "metrics"):
                        if "error_lin_vel_xy" in self.command.metrics:
                            self.writer.add_scalar("omni/error_lin_vel_xy", float(self.command.metrics["error_lin_vel_xy"].mean()), it)
                        if "error_ang_vel_z" in self.command.metrics:
                            self.writer.add_scalar("omni/error_ang_vel_z", float(self.command.metrics["error_ang_vel_z"].mean()), it)
                        _log_footstep_metrics(self.writer, self.command.metrics, it)
                    if getattr(self.command.cfg, "sampling_mode", None) == "return" and hasattr(self.command, "hard_distribution") and self.tail_bins is not None:
                        hard = self.command.hard_distribution()
                        self.writer.add_scalar("sampler/hard_share_last_bin", float(hard[self.tail_bins].sum()), it)
                        per_clip = torch.zeros(self.lib.num_clips, device=self.device).index_add_(0, self.lib.bin_clip, hard)
                        self.writer.add_scalar("sampler/hard_share_top_clip", float(per_clip.max()), it)
                    dt_log = time.time() - last_log
                    last_log = time.time()
                    amp_info = ""
                    active_sched = self._footstep_schedule if self.cfg.footstep_walk else self._free_schedule
                    if self.amp_trainer is not None and active_sched is not None:
                        s_pol = agg.get("amp/score_pol", float("nan")) / max(agg_n, 1)
                        s_exp = agg.get("amp/score_exp", float("nan")) / max(agg_n, 1)
                        amp_info = f" | amp {s_pol:.2f}/{s_exp:.2f} w {active_sched.w_amp:.2f} push {active_sched.push_scale:.2f}"
                    msg = (
                        f"it {it} | {elapsed/3600:.2f} h | {sch.log_interval / dt_log:.1f} it/s | updates {self.num_updates} | "
                        f"train_ret {tr:.3f} (n={n_finished}) | "
                        f"wm nse1 {agg.get('wm/nse_1step', float('nan'))/max(agg_n,1):.4f} nse8 {(float(err[-1]) if err is not None else float('nan')):.4f} | "
                        f"imag_ret {agg.get('policy/imag_return_undisc', float('nan'))/max(agg_n,1):.3f} surv {agg.get('policy/imag_survival_H', float('nan'))/max(agg_n,1):.3f}{amp_info} | "
                        f"t sim/wm/pi {timers['sim']:.1f}/{timers['wm']:.1f}/{timers['policy']:.1f}s"
                    )
                    print(msg, flush=True)
                agg, agg_n = {}, 0
                finished_returns, finished_lens = [], []
                timers = {k: 0.0 for k in timers}
            if self.iteration % sch.checkpoint_interval == 0:
                self.save("ckpt_latest.pt")
                self.save(f"ckpt_{self.iteration:07d}.pt")
            if sch.max_hours is not None and self.iteration % sch.log_interval == 0:
                stop = float((time.time() - t_start) / 3600 > sch.max_hours)
                if self.world > 1:
                    stop = allreduce_mean(stop)
                if stop > 0:
                    if self.is_main:
                        print("[INFO] max_hours reached, stopping")
                    break
        self.save("ckpt_latest.pt")
