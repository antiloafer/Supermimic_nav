"""Push-recovery test (paper §4.3 / plan 5.2 + V1 omni_walk & V2 free_walk standing/walking pushes).

Auto-detects checkpoint mode from ``ckpt["config"]``:
  * Legacy clip-mimic checkpoints: tracks a synthetic static T-pose clip; at ``t = push_time_s`` a
    random-direction horizontal velocity impulse of ``speed`` m/s is added to the pelvis. Reports
    fall fraction, settle rate & settle time, plus posture/elbow diagnostics.
  * ``free_walk`` and ``omni_walk`` checkpoints: tests push recovery across standing ``(0, 0, 0)``
    and walking (``fwd (0.8, 0, 0)``, ``side (0, 0.4, 0)``) over ``speeds = (0.5, 1.0, 1.5, 2.0)`` m/s,
    reporting fall fraction, recovery/settle rate & time, ``max_tilt_deg``, ``torso_ang_vel_xy_rms``
    [rad/s], and ``max_elbow_rad`` (joints 18 & 25, flagging any ``> 1.57`` rad hyperextension).

Examples:
  uv run python scripts/eval_push.py --ckpt logs/e2/ckpt_latest.pt
  uv run python scripts/eval_push.py --ckpt /tmp/free_walk_smoke/ckpt_latest.pt --json-out /tmp/push.json
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import tyro

ELBOW_HYPEREXT_RAD = 1.57
VEL_PUSH_PROFILES: dict[str, tuple[float, float, float]] = {
    "stand": (0.0, 0.0, 0.0),
    "fwd": (0.8, 0.0, 0.0),
    "side": (0.0, 0.4, 0.0),
}
LEGACY_DEFAULT_SPEEDS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
VEL_DEFAULT_SPEEDS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)


def _detect_ckpt_mode(cfg: dict) -> str:
    env_cfg = cfg.get("env", {})
    pol_cfg = cfg.get("policy", {})
    if bool(cfg.get("free_walk", False) or pol_cfg.get("free_walk", False) or env_cfg.get("free_walk", False)):
        return "free_walk"
    if bool(cfg.get("omni_walk", False) or pol_cfg.get("omni_walk", False) or env_cfg.get("omni_walk", False)):
        return "omni_walk"
    return "legacy"


def _strip_nonfinite(obj):
    if isinstance(obj, dict):
        return {k: _strip_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strip_nonfinite(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _resolve_omni_library(cfg: dict, library: Path | None) -> Path:
    if library is not None:
        if not library.exists():
            raise FileNotFoundError(f"library path does not exist: {library}")
        return library
    cands: list[Path] = []
    cfg_lib = cfg.get("data", {}).get("library")
    if cfg_lib is not None:
        cands.append(Path(cfg_lib))
    cands.append(Path("data/library/loco_v1_compact.pt"))
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find omni_walk compact library; tried {[str(p) for p in cands]}. Pass --library.")


def _env_common_kwargs(cfg: dict) -> dict:
    from supermimic.deploy.waist_coupling import env_args as coupling_args
    from supermimic.deploy.waist_coupling import resolve_coupling

    env_cfg = cfg.get("env", {})
    lock = bool(env_cfg.get("lock_waist", False))
    kw: dict = dict(
        lock_waist=lock,
        lock_waist_refs=str(env_cfg.get("lock_waist_refs", "feasible")),
        **coupling_args(resolve_coupling(env_cfg)),
    )
    if env_cfg.get("waist_roll_range") is not None and not lock:
        kw["waist_roll_range"] = env_cfg["waist_roll_range"]
        kw["waist_roll_model_soft_limits"] = bool(env_cfg.get("waist_roll_model_soft_limits", False))
    return kw


def make_tpose_clip(out: Path, seconds: float = 20.0, fps: int = 50) -> Path:
    """Write a 50 Hz T-pose npz (standing still) via the converter's FK."""
    from supermimic.data.motion_convert import (
        G1_JOINT_NAMES,
        ResampledMotion,
        forward_kinematics,
        load_g1_model,
    )

    T = int(seconds * fps)
    q = np.zeros((T, len(G1_JOINT_NAMES)))
    q[:, G1_JOINT_NAMES.index("left_shoulder_roll_joint")] = 1.5
    q[:, G1_JOINT_NAMES.index("right_shoulder_roll_joint")] = -1.5
    motion = ResampledMotion(
        fps=fps,
        root_pos=np.tile(np.array([0.0, 0.0, 0.793]), (T, 1)),
        root_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (T, 1)),
        joint_pos=q,
        root_lin_vel_w=np.zeros((T, 3)),
        root_ang_vel_w=np.zeros((T, 3)),
        joint_vel=np.zeros((T, 29)),
    )
    model = load_g1_model()
    b = forward_kinematics(model, motion)
    np.savez(
        out,
        fps=np.array([fps], dtype=np.float32),
        joint_pos=q.astype(np.float32),
        joint_vel=np.zeros((T, 29), np.float32),
        body_pos_w=b.pos_w.astype(np.float32),
        body_quat_w=b.quat_w.astype(np.float32),
        body_lin_vel_w=b.lin_vel_w.astype(np.float32),
        body_ang_vel_w=b.ang_vel_w.astype(np.float32),
        joint_names=np.array(G1_JOINT_NAMES),
        body_names=np.array(b.body_names),
        source=np.array("synthetic_tpose"),
        input_fps=np.array([fps], dtype=np.float32),
    )
    return out


def _elbow_and_torso_indices(robot) -> tuple[list[int], int]:
    jnames = list(robot.joint_names)
    elbow_ids = [jnames.index("left_elbow_joint"), jnames.index("right_elbow_joint")]
    torso_idx = list(robot.body_names).index("torso_link")
    return elbow_ids, torso_idx


def _step_posture_metrics(robot, elbow_ids: list[int], torso_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-env ``(tilt_deg, torso_ang_vel_xy_sq, max_elbow_rad)``."""
    from supermimic.kinematics.rotations import projected_gravity, quat_apply_inverse

    pg = projected_gravity(robot.data.root_link_quat_w)
    tilt_deg = torch.rad2deg(torch.arccos((-pg[:, 2]).clamp(-1.0, 1.0)))
    t_quat = robot.data.body_link_quat_w[:, torso_idx]
    t_ang_w = robot.data.body_link_ang_vel_w[:, torso_idx]
    t_ang_b = quat_apply_inverse(t_quat, t_ang_w)
    torso_wxy_sq = (t_ang_b[:, :2] ** 2).sum(dim=-1)
    elbow_max = robot.data.joint_pos[:, elbow_ids].max(dim=-1).values
    return tilt_deg, torso_wxy_sq, elbow_max


def _robot_heading_vel(robot) -> torch.Tensor:
    """Return ``(N, 3)`` heading linear velocity ``(vx_h, vy_h)`` and world yaw rate ``wz_w``."""
    from supermimic.kinematics.rotations import heading_quat, quat_apply, quat_apply_inverse

    q = robot.data.root_link_quat_w
    v_w = robot.data.root_link_lin_vel_w
    w_b = robot.data.root_link_ang_vel_b
    v_h = quat_apply_inverse(heading_quat(q), v_w)
    wz_w = quat_apply(q, w_b)[:, 2]
    return torch.stack([v_h[:, 0], v_h[:, 1], wz_w], dim=-1)


@torch.no_grad()
def _eval_legacy_tpose(
    policy,
    cfg: dict,
    speeds: tuple[float, ...],
    num_envs: int,
    device: str,
    push_time_s: float,
    horizon_s: float,
    seed: int,
) -> list[dict]:
    from supermimic.envs import SuperMimicEnvCfgArgs, make_env

    tmp = Path(tempfile.mkdtemp()) / "tpose.npz"
    make_tpose_clip(tmp)
    args = SuperMimicEnvCfgArgs(
        npz_files=[str(tmp)],
        num_envs=num_envs,
        action_noise_std=0.0,
        obs_noise=False,
        reset_noise=False,
        domain_randomization=False,
        sampling_mode="start",
        record_transitions=False,
        episode_length_s=1e5,
        future_frames=cfg["env"]["future_frames"],
        anchor_obs=cfg["env"].get("anchor_obs", False),
        seed=seed,
    )
    env = make_env(args, device=device)
    try:
        robot = env.scene["robot"]
        cmd = env.command_manager.get_term("motion")
        elbow_ids, torso_idx = _elbow_and_torso_indices(robot)
        dt = env.step_dt
        rows: list[dict] = []
        gen = torch.Generator(device=device)
        for s_idx, speed in enumerate(speeds):
            gen.manual_seed(seed + 1009 * s_idx)
            obs, _ = env.reset()
            fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
            settle_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)
            calm = torch.zeros(num_envs, dtype=torch.long, device=device)
            max_tilt_env = torch.zeros(num_envs, device=device)
            max_elbow_env = torch.full((num_envs,), -1e9, device=device)
            torso_wxy_sq_sum = 0.0
            live_count = 0
            pushed = False
            for step in range(int(horizon_s / dt)):
                if not pushed and step * dt >= push_time_s:
                    ang = torch.rand(num_envs, generator=gen, device=device) * 2.0 * math.pi
                    v = robot.data.root_link_vel_w.clone()
                    v[:, 0] += speed * torch.cos(ang)
                    v[:, 1] += speed * torch.sin(ang)
                    robot.write_root_link_velocity_to_sim(v)
                    pushed = True
                act = policy(obs["policy"], obs["goal"])
                obs, _rew, term, tout, _ = env.step(act)
                live = ~fallen & ~term & ~tout
                fallen |= term
                if live.any():
                    tilt_deg, torso_wxy_sq, elbow_max = _step_posture_metrics(robot, elbow_ids, torso_idx)
                    max_tilt_env = torch.where(live, torch.maximum(max_tilt_env, tilt_deg), max_tilt_env)
                    max_elbow_env = torch.where(live, torch.maximum(max_elbow_env, elbow_max), max_elbow_env)
                    torso_wxy_sq_sum += float(torso_wxy_sq[live].sum().item())
                    live_count += int(live.sum().item())
                if pushed:
                    err = torch.norm(cmd.root_pos_w - cmd.robot_root_pos_w, dim=-1)
                    spd = torch.norm(robot.data.root_link_lin_vel_w, dim=-1)
                    ok = (err < 0.05) & (spd < 0.1) & ~fallen
                    calm = torch.where(ok, calm + 1, torch.zeros_like(calm))
                    newly = (calm >= int(0.5 / dt)) & (settle_step < 0)
                    settle_step[newly] = step
            settled = (settle_step >= 0) & ~fallen
            t_settle = settle_step[settled].float() * dt - push_time_s
            t_mean = float(t_settle.mean().item()) if settled.any() else float("nan")
            t_max = float(t_settle.max().item()) if settled.any() else float("nan")
            max_tilt = float(max_tilt_env.max().item())
            max_tilt_mean = float(max_tilt_env.mean().item())
            torso_rms = math.sqrt(torso_wxy_sq_sum / max(live_count, 1)) if live_count > 0 else float("nan")
            valid_elb = max_elbow_env > -1e8
            max_elbow = float(max_elbow_env[valid_elb].max().item()) if valid_elb.any() else float("nan")
            hyper_frac = float((max_elbow_env > ELBOW_HYPEREXT_RAD).float().mean().item())
            hyper = bool(math.isfinite(max_elbow) and max_elbow > ELBOW_HYPEREXT_RAD)
            flag = " [HYPEREXT >1.57!]" if hyper else ""
            print(
                f"push {speed:.1f} m/s: fell {fallen.float().mean():.2%}, settled {settled.float().mean():.2%}, "
                f"settle time mean {t_mean:.2f} s (max {t_max:.2f}), "
                f"max_tilt {max_tilt:.1f} deg, torso_wxy_rms {torso_rms:.3f} rad/s, "
                f"max_elbow {max_elbow:.3f} rad{flag}"
            )
            rows.append(
                {
                    "profile": "tpose",
                    "cmd_vel": [0.0, 0.0, 0.0],
                    "speed": float(speed),
                    "fall_frac": float(fallen.float().mean().item()),
                    "settle_frac": float(settled.float().mean().item()),
                    "settle_time_mean_s": t_mean,
                    "settle_time_max_s": t_max,
                    "max_tilt_deg": max_tilt,
                    "max_tilt_deg_mean": max_tilt_mean,
                    "torso_ang_vel_xy_rms": torso_rms,
                    "max_elbow_rad": max_elbow,
                    "elbow_hyperext": hyper,
                    "elbow_hyperext_frac": hyper_frac,
                }
            )
        return rows
    finally:
        env.close()


@torch.no_grad()
def _eval_vel_push(
    policy,
    cfg: dict,
    mode: str,
    speeds: tuple[float, ...],
    profile_names: list[str],
    num_envs: int,
    device: str,
    push_time_s: float,
    horizon_s: float,
    library: Path | None,
    rough_flat: bool,
    seed: int,
) -> list[dict]:
    from supermimic.envs import SuperMimicEnvCfgArgs, make_default_omni_reward_cfg, make_env
    from supermimic.envs.lock_waist import LOCKED_JOINT_IDS

    env_cfg = cfg.get("env", {})
    pol_cfg = cfg.get("policy", {})
    common_kw = _env_common_kwargs(cfg)
    locked_ids = LOCKED_JOINT_IDS if common_kw["lock_waist"] else ()
    obs_history = int(pol_cfg.get("history", env_cfg.get("obs_history", 15)))

    if mode == "free_walk":
        from supermimic.envs import make_default_free_walk_reward_cfg

        args = SuperMimicEnvCfgArgs(
            npz_files=[],
            num_envs=num_envs,
            future_frames=int(env_cfg.get("future_frames", 10)),
            obs_history=obs_history,
            episode_length_s=1.0e5,
            action_noise_std=0.0,
            obs_noise=False,
            reset_noise=False,
            domain_randomization=False,
            record_transitions=False,
            free_walk=True,
            free_push_enabled=False,
            rough_flat=rough_flat,
            max_roughness_m=float(env_cfg.get("max_roughness_m", 0.008)),
            elbow_soft_upper=float(env_cfg.get("elbow_soft_upper", 1.30)),
            stand_pelvis_z=float(env_cfg.get("stand_pelvis_z", 0.757)),
            seed=seed,
            extra_command_kwargs={
                "random_heading_reset": False,
                "reset_z_offset": 0.009 if rough_flat else 0.0,
            },
            **common_kw,
        )
        args.free_walk_reward_cfg = make_default_free_walk_reward_cfg(args, locked_ids)
    else:
        lib_path = _resolve_omni_library(cfg, library)
        args = SuperMimicEnvCfgArgs(
            npz_files=[str(lib_path)],
            num_envs=num_envs,
            future_frames=int(env_cfg.get("future_frames", 10)),
            obs_history=obs_history,
            episode_length_s=1.0e5,
            action_noise_std=0.0,
            obs_noise=False,
            reset_noise=False,
            domain_randomization=False,
            record_transitions=False,
            compact_library=True,
            omni_walk=True,
            rough_flat=rough_flat,
            max_roughness_m=float(env_cfg.get("max_roughness_m", 0.008)),
            seed=seed,
            extra_command_kwargs={
                "random_heading_reset": False,
                "reset_z_offset": 0.009 if rough_flat else 0.0,
            },
            **common_kw,
        )
        args.omni_reward_cfg = make_default_omni_reward_cfg(args, locked_ids)

    env = make_env(args, device=device)
    try:
        robot = env.scene["robot"]
        cmd = env.command_manager.get_term("motion")
        elbow_ids, torso_idx = _elbow_and_torso_indices(robot)
        dt = float(env.step_dt)
        settle_steps_needed = max(1, round(0.5 / dt))
        n_steps = max(1, round(horizon_s / dt))
        rows: list[dict] = []
        gen = torch.Generator(device=device)

        for p_idx, pname in enumerate(profile_names):
            vx_c, vy_c, wz_c = VEL_PUSH_PROFILES[pname]
            is_stand = (abs(vx_c) < 1e-6) and (abs(vy_c) < 1e-6) and (abs(wz_c) < 1e-6)
            v_xy_tol = 0.15 if is_stand else 0.20
            wz_tol = 0.25
            tilt_tol_deg = 12.0
            target_cmd = torch.tensor([[vx_c, vy_c, wz_c]], dtype=torch.float32, device=device).expand(num_envs, 3).clone()

            for s_idx, speed in enumerate(speeds):
                gen.manual_seed(seed + 1009 * s_idx + 97 * p_idx)
                cmd.forced_cmd_raw = target_cmd
                obs, _ = env.reset()
                cmd.forced_cmd_raw = target_cmd
                if hasattr(cmd, "cmd_raw"):
                    cmd.cmd_raw[:] = target_cmd

                fallen = torch.zeros(num_envs, dtype=torch.bool, device=device)
                settle_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)
                calm = torch.zeros(num_envs, dtype=torch.long, device=device)
                max_tilt_env = torch.zeros(num_envs, device=device)
                max_elbow_env = torch.full((num_envs,), -1e9, device=device)
                torso_wxy_sq_sum = 0.0
                live_count = 0
                pushed = False

                for step in range(n_steps):
                    cmd.forced_cmd_raw = target_cmd
                    if hasattr(cmd, "cmd_raw"):
                        cmd.cmd_raw[:] = target_cmd
                    if not pushed and step * dt >= push_time_s:
                        ang = torch.rand(num_envs, generator=gen, device=device) * 2.0 * math.pi
                        v = robot.data.root_link_vel_w.clone()
                        v[:, 0] += speed * torch.cos(ang)
                        v[:, 1] += speed * torch.sin(ang)
                        robot.write_root_link_velocity_to_sim(v)
                        pushed = True

                    g_in = target_cmd if mode == "free_walk" else obs["goal"]
                    act = policy(obs["policy"], g_in)
                    obs, _rew, term, tout, _ = env.step(act)
                    live = ~fallen & ~term & ~tout
                    fallen |= term

                    if live.any():
                        tilt_deg, torso_wxy_sq, elbow_max = _step_posture_metrics(robot, elbow_ids, torso_idx)
                        max_tilt_env = torch.where(live, torch.maximum(max_tilt_env, tilt_deg), max_tilt_env)
                        max_elbow_env = torch.where(live, torch.maximum(max_elbow_env, elbow_max), max_elbow_env)
                        torso_wxy_sq_sum += float(torso_wxy_sq[live].sum().item())
                        live_count += int(live.sum().item())

                        if pushed:
                            hvel = _robot_heading_vel(robot)
                            cmd_ref = cmd.cmd_vel if hasattr(cmd, "cmd_vel") else target_cmd
                            v_xy_err = torch.norm(hvel[:, :2] - cmd_ref[:, :2], dim=-1)
                            wz_err = torch.abs(hvel[:, 2] - cmd_ref[:, 2])
                            ok = (v_xy_err < v_xy_tol) & (wz_err < wz_tol) & (tilt_deg < tilt_tol_deg) & live
                            calm = torch.where(ok, calm + 1, torch.zeros_like(calm))
                            newly = (calm >= settle_steps_needed) & (settle_step < 0)
                            settle_step[newly] = step

                settled = (settle_step >= 0) & ~fallen
                t_settle = settle_step[settled].float() * dt - push_time_s
                t_mean = float(t_settle.mean().item()) if settled.any() else float("nan")
                t_max = float(t_settle.max().item()) if settled.any() else float("nan")
                max_tilt = float(max_tilt_env.max().item())
                max_tilt_mean = float(max_tilt_env.mean().item())
                max_tilt_p95 = float(torch.quantile(max_tilt_env, 0.95).item()) if num_envs > 0 else float("nan")
                torso_rms = math.sqrt(torso_wxy_sq_sum / max(live_count, 1)) if live_count > 0 else float("nan")
                valid_elb = max_elbow_env > -1e8
                max_elbow = float(max_elbow_env[valid_elb].max().item()) if valid_elb.any() else float("nan")
                hyper_frac = float((max_elbow_env > ELBOW_HYPEREXT_RAD).float().mean().item())
                hyper = bool(math.isfinite(max_elbow) and max_elbow > ELBOW_HYPEREXT_RAD)
                flag = " [HYPEREXT >1.57!]" if hyper else ""
                print(
                    f"[{mode}:{pname:5s}] push {speed:.1f} m/s: fell {fallen.float().mean():.2%}, "
                    f"settled {settled.float().mean():.2%}, settle_t {t_mean:.2f}s (max {t_max:.2f}s), "
                    f"max_tilt {max_tilt:.1f}deg (mean {max_tilt_mean:.1f}), "
                    f"torso_wxy_rms {torso_rms:.3f} rad/s, max_elbow {max_elbow:.3f} rad{flag}",
                    flush=True,
                )
                rows.append(
                    {
                        "profile": pname,
                        "cmd_vel": [vx_c, vy_c, wz_c],
                        "speed": float(speed),
                        "fall_frac": float(fallen.float().mean().item()),
                        "settle_frac": float(settled.float().mean().item()),
                        "settle_time_mean_s": t_mean,
                        "settle_time_max_s": t_max,
                        "max_tilt_deg": max_tilt,
                        "max_tilt_deg_mean": max_tilt_mean,
                        "max_tilt_deg_p95": max_tilt_p95,
                        "torso_ang_vel_xy_rms": torso_rms,
                        "max_elbow_rad": max_elbow,
                        "elbow_hyperext": hyper,
                        "elbow_hyperext_frac": hyper_frac,
                    }
                )
        return rows
    finally:
        env.close()


@torch.no_grad()
def main(
    ckpt: Path,
    speeds: tuple[float, ...] | None = None,
    profiles: list[str] | None = None,
    num_envs: int = 256,
    device: str = "cuda:0",
    push_time_s: float = 1.0,
    horizon_s: float = 8.0,
    library: Path | None = None,
    rough_flat: bool = False,
    seed: int = 0,
    json_out: Path | None = None,
) -> dict:
    from supermimic.eval.benchmark import load_policy_from_checkpoint

    policy, cfg = load_policy_from_checkpoint(ckpt, device)
    mode = _detect_ckpt_mode(cfg)
    eff_speeds = speeds if speeds is not None else (LEGACY_DEFAULT_SPEEDS if mode == "legacy" else VEL_DEFAULT_SPEEDS)

    if mode == "legacy":
        rows = _eval_legacy_tpose(policy, cfg, eff_speeds, num_envs, device, push_time_s, horizon_s, seed)
    else:
        prof_names = profiles if profiles else list(VEL_PUSH_PROFILES.keys())
        unknown = [p for p in prof_names if p not in VEL_PUSH_PROFILES]
        if unknown:
            raise ValueError(f"Unknown push profiles {unknown}; valid: {list(VEL_PUSH_PROFILES.keys())}")
        rows = _eval_vel_push(
            policy,
            cfg,
            mode,
            eff_speeds,
            prof_names,
            num_envs,
            device,
            push_time_s,
            horizon_s,
            library,
            rough_flat,
            seed,
        )

    any_hyper = any(r["elbow_hyperext"] for r in rows)
    max_elbow_all = max((r["max_elbow_rad"] for r in rows if math.isfinite(r["max_elbow_rad"])), default=float("nan"))
    report = {
        "ckpt": str(ckpt),
        "mode": mode,
        "num_envs": int(num_envs),
        "push_time_s": float(push_time_s),
        "horizon_s": float(horizon_s),
        "rough_flat": bool(rough_flat),
        "seed": int(seed),
        "speeds": [float(s) for s in eff_speeds],
        "max_elbow_rad": max_elbow_all,
        "elbow_hyperext_any": any_hyper,
        "results": rows,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(_strip_nonfinite(report), indent=2))
        print(f"wrote {json_out}", flush=True)
    return report


if __name__ == "__main__":
    tyro.cli(main)
