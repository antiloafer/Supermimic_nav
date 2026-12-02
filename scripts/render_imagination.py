"""Render World Model imagination rollouts from a .pt checkpoint to mp4 (headless, EGL).

Visual style mirrors ``scripts/render_video.py``:
  * ``--mode compare`` (default): solid robot = real simulator, translucent blue = World Model
    imagination rollout (optional translucent green = reference motion with ``--show-ref``).
    Use ``--reanchor-steps 0`` (default) for a continuous full-episode imagination rollout from
    t = 0, or ``--reanchor-steps 32`` to reset the World Model to the real robot every 32 steps
    (matching the 0.64 s training imagination horizon).
  * ``--mode pure``: runs purely inside the World Model (zero physics stepping after t = 0);
    solid robot = World Model imagination, translucent blue = reference motion (disable with
    ``--no-show-ref``).

Supports V2 ``free_walk=True`` (pure 3D velocity schedules, no synthesizer, optional live push),
V1 ``omni_walk=True`` (velocity schedules), and legacy ``omni_walk=False`` clip-mimic checkpoints
(LAFAN1 / Bones-SEED clips), detected automatically from ``ckpt["config"]``.

Examples:
  # Omni-walk: Real sim (solid) vs continuous closed-loop World Model imagination (blue ghost)
  MUJOCO_GL=egl uv run --offline python scripts/render_imagination.py \\
      --ckpt deploy_artifacts/ckpts/omni_walk_v1_93k.pt \\
      --out logs/videos/omni_walk_v1_93k_wm \\
      --tag wm93k --seconds 8

  # Omni-walk: 32-step re-anchored World Model imagination (exact training horizon)
  MUJOCO_GL=egl uv run --offline python scripts/render_imagination.py \\
      --ckpt deploy_artifacts/ckpts/omni_walk_v1_93k.pt \\
      --out logs/videos/omni_walk_v1_93k_wm32 \\
      --tag wm93k_h32 --reanchor-steps 32 --seconds 8

  # Omni-walk: Pure World Model imagination (solid) vs synthesized reference (blue ghost), no physics env
  MUJOCO_GL=egl uv run --offline python scripts/render_imagination.py \\
      --ckpt deploy_artifacts/ckpts/omni_walk_v1_93k.pt \\
      --mode pure --out logs/videos/omni_walk_v1_93k_wm_pure --tag wm93k_pure --seconds 8

  # Legacy LAFAN1 clip mimic: Real sim (solid) vs World Model imagination (blue ghost)
  MUJOCO_GL=egl uv run --offline python scripts/render_imagination.py \\
      --ckpt logs/lafan1_paper_2gpu/ckpt_latest.pt \\
      --clips dance1_subject1 --out logs/videos/lafan1_wm --tag lafan_wm --seconds 10
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
from typing import Literal

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import tyro

from supermimic.data.motion_convert import G1_JOINT_NAMES, g1_xml_path, load_g1_model
from supermimic.data.vel_command_filter import VelCommandFilterTorch
from supermimic.data.vel_synthesizer import VelocityMotionSynthesizerTorch, build_omni_index, build_symmetric_stand_ref71
from supermimic.deploy.export import constants_from_mjlab
from supermimic.deploy.waist_coupling import env_args as coupling_args, resolve_coupling
from supermimic.envs import SuperMimicEnvCfgArgs, make_default_omni_reward_cfg, make_env
from supermimic.envs.lock_waist import LOCKED_JOINT_IDS, full_joint_constants
from supermimic.envs.mdp.motion_library import MotionLibrary, discover_npz
from supermimic.envs.sim_context import OMNI_XI_DIM, XI_DIM, SimContext
from supermimic.envs.state_io import StateIO
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, FOOT_GEOM_REGEX, ROOT_BODY, TRACKED_BODIES
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import projected_gravity, quat_apply, quat_apply_inverse
from supermimic.policy.nets import Policy, PolicyCfg
from supermimic.world_model.heads import (
    AnalyticHeads,
    ReferenceFrame,
    analytic_observation,
    anchor_relative_obs,
    flatten_history_term_major,
)
from supermimic.world_model.state_spec import StateSpecCfg
from supermimic.world_model.world_model import WorldModel, WorldModelCfg

GHOST_RGBA = (0.35, 0.60, 1.00, 0.35)
REF_RGBA = (0.20, 0.85, 0.45, 0.28)
SIM_HZ = 50
SIM_DT = 1.0 / SIM_HZ


def _to_tuples(d: dict) -> dict:
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}


def parse_cmd_vel_schedule(txt: str) -> list[tuple[float, float, float, float]]:
    """Parse velocity schedule text: lines of ``vx vy wz`` (t=0) or ``t vx vy wz``."""
    rows: list[tuple[float, float, float, float]] = []
    for ln in txt.splitlines():
        parts = ln.split("#")[0].strip().split()
        if len(parts) == 3:
            rows.append((0.0, float(parts[0]), float(parts[1]), float(parts[2])))
        elif len(parts) >= 4:
            rows.append((float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
    rows.sort(key=lambda r: r[0])
    return rows


def eval_cmd_vel_schedule(rows: list[tuple[float, float, float, float]], t: float) -> tuple[float, float, float]:
    """Piecewise-constant lookup of ``(vx, vy, wz)`` at sim time ``t``."""
    if not rows:
        return 0.0, 0.0, 0.0
    cur = rows[0][1:]
    for rt, vx, vy, wz in rows:
        if t >= rt:
            cur = (vx, vy, wz)
        else:
            break
    return cur


def default_vel_schedules(duration_s: float) -> dict[str, list[tuple[float, float, float, float]]]:
    """Standard 6-profile omnidirectional suite matching ``scripts/deploy/sim2sim.py --cmd vel``."""
    return {
        "standby": [(0.0, 0.0, 0.0, 0.0)],
        "fwd": [(0.0, 0.80, 0.0, 0.0)],
        "bwd": [(0.0, -0.50, 0.0, 0.0)],
        "side_L": [(0.0, 0.0, 0.40, 0.0)],
        "turn_L": [(0.0, 0.0, 0.0, 1.00)],
        "compound": [(0.0, 0.70, 0.25, -0.60), (duration_s * 0.6, 0.0, 0.0, 0.0)],
    }


def _default_joint_constants(device: str, lock_waist: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """29-joint default pose and soft joint limits from mjlab constants (no physics env needed)."""
    c = constants_from_mjlab(list(G1_JOINT_NAMES))
    q0 = torch.as_tensor(c["default_joint_pos"], dtype=torch.float32, device=device)
    if lock_waist:
        q0[list(LOCKED_JOINT_IDS)] = 0.0
    m = load_g1_model()
    rng = torch.as_tensor(m.jnt_range[1:], dtype=torch.float32, device=device)
    mid, half = rng.mean(-1), 0.5 * (rng[:, 1] - rng[:, 0])
    soft = torch.stack([mid - 0.9 * half, mid + 0.9 * half], dim=-1)
    return q0, soft


def load_world_model_and_policy(ckpt: Path, device: str) -> tuple[WorldModel, Policy, dict, dict]:
    """Load both ``WorldModel`` and ``Policy`` (plus metadata) from a training ``.pt`` checkpoint."""
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    if "wm" not in ck or "policy" not in ck or "config" not in ck:
        raise KeyError(f"Checkpoint {ckpt} must contain 'wm', 'policy', and 'config'; got {sorted(ck.keys())}")
    cfg = ck["config"]
    env_cfg = cfg.get("env", {})
    pol_cfg = dict(cfg["policy"])
    free_walk = bool(cfg.get("free_walk", False) or pol_cfg.get("free_walk", False) or env_cfg.get("free_walk", False))
    omni_walk = (not free_walk) and bool(
        cfg.get("omni_walk", False) or pol_cfg.get("omni_walk", False) or env_cfg.get("omni_walk", False)
    )
    lock_waist = bool(env_cfg.get("lock_waist", False))

    valid_pfields = {f.name for f in dataclasses.fields(PolicyCfg)}
    if "free_walk" in valid_pfields and free_walk and "free_walk" not in pol_cfg:
        pol_cfg["free_walk"] = True
    if "omni_walk" in valid_pfields and omni_walk and "omni_walk" not in pol_cfg:
        pol_cfg["omni_walk"] = True
    pcfg = PolicyCfg(**{k: v for k, v in _to_tuples(pol_cfg).items() if k in valid_pfields})
    policy = Policy(pcfg).to(device)
    policy.load_state_dict(ck["policy"])
    policy.eval()

    wmc = dict(cfg["world_model"])
    ssc = _to_tuples(dict(wmc.pop("state_spec")))
    ss_cfg = StateSpecCfg(**ssc)
    wm_cfg = WorldModelCfg(**_to_tuples(wmc), state_spec=ss_cfg)

    q0_full, soft_full = _default_joint_constants(device, lock_waist=lock_waist)
    elbow_cap = float(env_cfg.get("elbow_soft_upper", 1.30)) if free_walk else None
    if elbow_cap is not None:
        soft_full[18, 1] = min(float(soft_full[18, 1].item()), elbow_cap)
        soft_full[25, 1] = min(float(soft_full[25, 1].item()), elbow_cap)
    fk = G1Kinematics(load_g1_model(), device=device)
    heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft_full, q0_full)
    wm = WorldModel(wm_cfg, heads, device)
    wm.load_state_dict(ck["wm"])
    wm.eval()

    obs_history = int(pol_cfg.get("history", env_cfg.get("obs_history", 15 if (omni_walk or free_walk) else 10)))
    meta = {
        "iteration": int(ck.get("iteration", -1)),
        "num_updates": int(ck.get("num_updates", -1)),
        "omni_walk": omni_walk,
        "free_walk": free_walk,
        "stand_pelvis_z": float(env_cfg.get("stand_pelvis_z", 0.757)),
        "elbow_soft_upper": elbow_cap,
        "lock_waist": lock_waist,
        "lock_waist_refs": str(env_cfg.get("lock_waist_refs", "feasible")),
        "anchor_obs": bool(env_cfg.get("anchor_obs", False)),
        "obs_history": obs_history,
        "future_frames": int(env_cfg.get("future_frames", 10)),
        "q0_full": q0_full,
    }
    return wm, policy, cfg, meta


def _nominal_xi(num_envs: int, omni_walk: bool, device: str) -> torch.Tensor:
    if omni_walk:
        xi = torch.zeros((num_envs, OMNI_XI_DIM), dtype=torch.float32, device=device)
        # Match flat deterministic training env defaults: [mu_L, mu_R, tor_L, tor_R, solref_tc, rough, kp, delay]
        xi[:, 0] = 1.0
        xi[:, 1] = 1.0
        xi[:, 2] = 0.005
        xi[:, 3] = 0.005
        xi[:, 4] = 0.02
        xi[:, 5] = 0.0
        xi[:, 6] = 1.0
        xi[:, 7] = 0.0
        return xi
    xi = torch.zeros((num_envs, XI_DIM), dtype=torch.float32, device=device)
    xi[:, 0] = 1.0
    return xi


def _apply_xi_overrides(xi: torch.Tensor, omni_walk: bool, mu_left: float | None, mu_right: float | None) -> torch.Tensor:
    out = xi.clone()
    if omni_walk:
        if mu_left is not None:
            out[:, 0] = float(mu_left)
            out[:, 2] = 0.005 * float(mu_left)
        if mu_right is not None:
            out[:, 1] = float(mu_right)
            out[:, 3] = 0.005 * float(mu_right)
    else:
        if mu_left is not None:
            out[:, 0] = float(mu_left)
        elif mu_right is not None:
            out[:, 0] = float(mu_right)
    return out


def _state_heading_vel(s: torch.Tensor) -> torch.Tensor:
    """(N, 71) state -> (N, 3) ``[vx_h, vy_h, wz_w]``."""
    q = s[..., 3:7]
    v_w = s[..., 36:39]
    w_b = s[..., 39:42]
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    vx_h = cy * v_w[..., 0] + sy * v_w[..., 1]
    vy_h = -sy * v_w[..., 0] + cy * v_w[..., 1]
    wz_w = quat_apply(q, w_b)[..., 2]
    return torch.stack([vx_h, vy_h, wz_w], dim=-1)


ELBOW_JOINT_IDS: tuple[int, int] = (
    G1_JOINT_NAMES.index("left_elbow_joint"),
    G1_JOINT_NAMES.index("right_elbow_joint"),
)


def _state_stability_metrics(wm: WorldModel, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(N, 71) state -> ``(tilt_deg, torso_ang_vel_xy_sq, max_elbow_rad)`` each ``(N,)``."""
    pg = projected_gravity(s[:, 3:7])
    tilt_deg = torch.rad2deg(torch.arccos((-pg[:, 2]).clamp(-1.0, 1.0)))
    bodies = wm.heads.robot_bodies(s)
    ai = wm.heads.anchor_index
    t_ang_b = quat_apply_inverse(bodies["quat"][:, ai], bodies["ang_vel"][:, ai])
    torso_wxy_sq = (t_ang_b[:, :2] ** 2).sum(dim=-1)
    elbow_max = s[:, [7 + ELBOW_JOINT_IDS[0], 7 + ELBOW_JOINT_IDS[1]]].max(dim=-1).values
    return tilt_deg, torso_wxy_sq, elbow_max


def _parse_push_spec(
    push_time_s: float | None,
    push_speed: float,
    push_angle_deg: float,
) -> tuple[int, float, float, dict] | None:
    if push_time_s is None:
        return None
    if push_time_s < 0.0:
        raise ValueError(f"push_time_s must be non-negative, got {push_time_s}")
    push_step = max(0, int(round(push_time_s / SIM_DT)))
    rad = math.radians(push_angle_deg)
    dv_x = float(push_speed * math.cos(rad))
    dv_y = float(push_speed * math.sin(rad))
    info = {
        "time_s": float(push_time_s),
        "step": int(push_step),
        "speed": float(push_speed),
        "angle_deg": float(push_angle_deg),
        "dv_xy": [round(dv_x, 4), round(dv_y, 4)],
    }
    return push_step, dv_x, dv_y, info


def _free_walk_wm_dhat(wm: WorldModel, s_imag: torch.Tensor, stand_z: float) -> torch.Tensor:
    if hasattr(wm.heads, "free_walk_termination_features"):
        feats = wm.heads.free_walk_termination_features(s_imag, stand_pelvis_z=stand_z)
        return torch.sigmoid(wm.term_head(feats))
    n = s_imag.shape[0]
    ref_pos = torch.zeros((n, 3), dtype=s_imag.dtype, device=s_imag.device)
    ref_pos[:, 2] = stand_z
    ref_quat = torch.zeros((n, 4), dtype=s_imag.dtype, device=s_imag.device)
    ref_quat[:, 0] = 1.0
    ref_cur = ReferenceFrame(None, None, None, None, ref_pos, ref_quat)
    return torch.sigmoid(wm.termination_logits(s_imag, ref_cur))


def _resolve_library_path(cfg: dict, library: Path | None) -> Path:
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


def _load_synth_source(lib_path: Path, q0_full: torch.Tensor, device: str) -> tuple[torch.Tensor, dict]:
    """Load ``(ref_71, index_dict)`` from either a compact ``.pt`` library or a deploy ``.npz`` table."""
    if lib_path.suffix == ".npz":
        d = dict(np.load(lib_path, allow_pickle=False))
        return torch.as_tensor(d["ref_71"], dtype=torch.float16, device=device), d
    lib = MotionLibrary([str(lib_path)], TRACKED_BODIES, q0_full, device=device, compact=True, store_dtype=torch.float16)
    pack = torch.load(lib_path, map_location="cpu", weights_only=False)
    if "bucket_table" in pack:
        return lib._ref, pack
    idx = build_omni_index(
        lib._ref,
        lib.clip_start.cpu().numpy(),
        lib.clip_len.cpu().numpy(),
        default_joint_pos=q0_full,
    )
    return lib._ref, idx


def _resolve_schedules(
    duration_s: float,
    profiles: list[str] | None,
    cmd_vel_file: Path | None,
) -> dict[str, list[tuple[float, float, float, float]]]:
    if cmd_vel_file is not None:
        if not cmd_vel_file.exists():
            raise FileNotFoundError(f"cmd_vel_file not found: {cmd_vel_file}")
        return {cmd_vel_file.stem: parse_cmd_vel_schedule(cmd_vel_file.read_text())}
    all_scheds = default_vel_schedules(duration_s)
    if not profiles:
        return all_scheds
    unknown = [p for p in profiles if p not in all_scheds]
    if unknown:
        raise ValueError(f"Unknown profiles {unknown}; valid: {list(all_scheds)}")
    return {p: all_scheds[p] for p in profiles}


def _env_common_kwargs(cfg: dict, lock_waist: bool | None, lock_waist_refs: str | None) -> dict:
    env_cfg = cfg.get("env", {})
    lock = bool(env_cfg.get("lock_waist", False)) if lock_waist is None else bool(lock_waist)
    refs = lock_waist_refs or str(env_cfg.get("lock_waist_refs", "feasible"))
    kw: dict = dict(
        lock_waist=lock,
        lock_waist_refs=refs,
        **coupling_args(resolve_coupling(env_cfg)),
    )
    if env_cfg.get("waist_roll_range") is not None and not lock:
        kw["waist_roll_range"] = env_cfg["waist_roll_range"]
        kw["waist_roll_model_soft_limits"] = bool(env_cfg.get("waist_roll_model_soft_limits", False))
    return kw


@torch.no_grad()
def rollout_omni_compare(
    wm: WorldModel,
    policy: Policy,
    cfg: dict,
    meta: dict,
    schedules: dict[str, list[tuple[float, float, float, float]]],
    max_steps: int,
    *,
    library: Path,
    action_mode: Literal["closed_loop", "open_loop"],
    reanchor_steps: int,
    rough_flat: bool,
    mu_left: float | None,
    mu_right: float | None,
    device: str,
    seed: int,
    lock_waist: bool | None,
    lock_waist_refs: str | None,
    push_time_s: float | None = None,
    push_speed: float = 1.0,
    push_angle_deg: float = 90.0,
) -> list[dict]:
    push_spec = _parse_push_spec(push_time_s, push_speed, push_angle_deg)
    names = list(schedules.keys())
    sched_list = [schedules[k] for k in names]
    n = len(names)
    common_kw = _env_common_kwargs(cfg, lock_waist, lock_waist_refs)
    args = SuperMimicEnvCfgArgs(
        npz_files=[str(library)],
        num_envs=n,
        future_frames=meta["future_frames"],
        obs_history=meta["obs_history"],
        episode_length_s=1.0e5,
        action_noise_std=0.0,
        obs_noise=False,
        reset_noise=False,
        domain_randomization=False,
        record_transitions=False,
        compact_library=True,
        omni_walk=True,
        rough_flat=rough_flat,
        max_roughness_m=float(cfg.get("env", {}).get("max_roughness_m", 0.008)),
        seed=seed,
        extra_command_kwargs={
            "random_heading_reset": False,
            "reset_z_offset": 0.009 if rough_flat else 0.0,
        },
        **common_kw,
    )
    locked_ids = LOCKED_JOINT_IDS if common_kw["lock_waist"] else ()
    args.omni_reward_cfg = make_default_omni_reward_cfg(args, locked_ids)

    env = make_env(args, device=device)
    try:
        robot = env.scene["robot"]
        cmd = env.command_manager.get_term("motion")
        # Always start cleanly from neutral standing at origin heading 0.
        cmd.forced_cmd_raw = torch.zeros(n, 3, device=device)
        obs, _ = env.reset()
        sio = StateIO(env)
        ctx = SimContext(env, FOOT_GEOM_REGEX, "torso_link", omni_walk=True)
        q0_full, _ = full_joint_constants(robot)
        origins = env.scene.env_origins

        s_real = sio.read()
        xi_real = ctx.read()
        xi_wm = _apply_xi_overrides(xi_real, True, mu_left, mu_right)

        H_obs = meta["obs_history"]
        a_prev_real = torch.zeros(n, 29, device=device)
        a_prev_imag = torch.zeros(n, 29, device=device)
        o0_real = analytic_observation(s_real, a_prev_real, xi_real, q0_full)
        o0_wm = analytic_observation(s_real, a_prev_imag, xi_wm, q0_full)
        hist_real = [o0_real.clone() for _ in range(H_obs)]
        hist_imag = [o0_wm.clone() for _ in range(H_obs)]
        s_imag = s_real.clone()

        active = torch.ones(n, dtype=torch.bool, device=device)
        fail_step = torch.full((n,), -1, dtype=torch.long, device=device)
        length = torch.zeros(n, dtype=torch.long, device=device)

        rt0, rw0, re0 = _state_stability_metrics(wm, s_real)
        it0, iw0, ie0 = _state_stability_metrics(wm, s_imag)
        robot_q: list[torch.Tensor] = [s_real[:, :36].cpu()]
        imag_q: list[torch.Tensor] = [s_imag[:, :36].cpu()]
        ref_q: list[torch.Tensor] = [
            torch.cat([cmd.root_pos_w - origins, cmd.root_quat_w, cmd.joint_pos], dim=-1).cpu()
        ]
        real_vel: list[torch.Tensor] = [_state_heading_vel(s_real).cpu()]
        imag_vel: list[torch.Tensor] = [_state_heading_vel(s_imag).cpu()]
        cmd_vel_log: list[torch.Tensor] = [cmd.cmd_vel.cpu()]
        nse_log: list[torch.Tensor] = [torch.zeros(n)]
        dhat_log: list[torch.Tensor] = [torch.zeros(n)]
        real_tilt_log: list[torch.Tensor] = [rt0.cpu()]
        real_wxy_log: list[torch.Tensor] = [rw0.cpu()]
        real_elbow_log: list[torch.Tensor] = [re0.cpu()]
        imag_tilt_log: list[torch.Tensor] = [it0.cpu()]
        imag_wxy_log: list[torch.Tensor] = [iw0.cpu()]
        imag_elbow_log: list[torch.Tensor] = [ie0.cpu()]
        reanchor_steps_log: list[int] = []

        for st in range(max_steps):
            t_s = st * SIM_DT
            c_rows = [eval_cmd_vel_schedule(sc, t_s) for sc in sched_list]
            c_raw_t = torch.tensor(c_rows, dtype=torch.float32, device=device)
            cmd.forced_cmd_raw = c_raw_t
            cmd.cmd_raw[:] = c_raw_t

            if reanchor_steps > 0 and st > 0 and (st % reanchor_steps == 0):
                s_imag = s_real.clone()
                hist_imag = [o.clone() for o in hist_real]
                a_prev_imag = a_prev_real.clone()
                reanchor_steps_log.append(st)

            if push_spec is not None and st == push_spec[0]:
                _, dv_x, dv_y, _ = push_spec
                v_rw = robot.data.root_link_vel_w.clone()
                v_rw[:, 0] += dv_x
                v_rw[:, 1] += dv_y
                robot.write_root_link_velocity_to_sim(v_rw)
                s_imag = s_imag.clone()
                s_imag[:, 36] += dv_x
                s_imag[:, 37] += dv_y

            g = obs["goal"]
            ref_cur = ReferenceFrame(None, None, None, None, cmd.root_pos_w - origins, cmd.root_quat_w)
            cmd_v_step = cmd.cmd_vel.clone()

            a_real = policy(obs["policy"], g)
            if action_mode == "closed_loop":
                obs_imag_flat = flatten_history_term_major(torch.stack(hist_imag, 0))
                a_imag = policy(obs_imag_flat, g)
            else:
                a_imag = a_real

            s_imag = wm.step(s_imag, a_imag, xi_wm, prev_action=a_prev_imag)
            dhat = torch.sigmoid(wm.termination_logits(s_imag, ref_cur))
            o_imag = analytic_observation(s_imag, a_imag, xi_wm, q0_full)
            hist_imag = hist_imag[1:] + [o_imag]
            a_prev_imag = a_imag

            obs, _rew, term, tout, _info = env.step(a_real)
            done = (term | tout) & active
            fail_step[term & active] = st + 1
            length[active & ~done] = st + 1

            s_real = sio.read()
            o_real = analytic_observation(s_real, a_real, xi_real, q0_full)
            hist_real = hist_real[1:] + [o_real]
            a_prev_real = a_real

            nse = wm.spec.normalized_sq_error(s_imag, s_real)
            rt, rw, re = _state_stability_metrics(wm, s_real)
            it, iw, ie = _state_stability_metrics(wm, s_imag)
            robot_q.append(s_real[:, :36].cpu())
            imag_q.append(s_imag[:, :36].cpu())
            ref_q.append(torch.cat([cmd.root_pos_w - origins, cmd.root_quat_w, cmd.joint_pos], dim=-1).cpu())
            real_vel.append(_state_heading_vel(s_real).cpu())
            imag_vel.append(_state_heading_vel(s_imag).cpu())
            cmd_vel_log.append(cmd_v_step.cpu())
            nse_log.append(nse.cpu())
            dhat_log.append(dhat.cpu())
            real_tilt_log.append(rt.cpu())
            real_wxy_log.append(rw.cpu())
            real_elbow_log.append(re.cpu())
            imag_tilt_log.append(it.cpu())
            imag_wxy_log.append(iw.cpu())
            imag_elbow_log.append(ie.cpu())

            active &= ~done
            if not active.any():
                break

        robot_q_t = torch.stack(robot_q, 1)
        imag_q_t = torch.stack(imag_q, 1)
        ref_q_t = torch.stack(ref_q, 1)
        real_vel_t = torch.stack(real_vel, 1)
        imag_vel_t = torch.stack(imag_vel, 1)
        cmd_vel_t = torch.stack(cmd_vel_log, 1)
        nse_t = torch.stack(nse_log, 1)
        dhat_t = torch.stack(dhat_log, 1)
        real_tilt_t = torch.stack(real_tilt_log, 1)
        real_wxy_t = torch.stack(real_wxy_log, 1)
        real_elbow_t = torch.stack(real_elbow_log, 1)
        imag_tilt_t = torch.stack(imag_tilt_log, 1)
        imag_wxy_t = torch.stack(imag_wxy_log, 1)
        imag_elbow_t = torch.stack(imag_elbow_log, 1)

        out = []
        for i, name in enumerate(names):
            L = int(length[i]) + 1
            out.append(
                {
                    "name": name,
                    "robot_q": robot_q_t[i, :L].numpy().astype(np.float64),
                    "imag_q": imag_q_t[i, :L].numpy().astype(np.float64),
                    "ref_q": ref_q_t[i, :L].numpy().astype(np.float64),
                    "real_vel": real_vel_t[i, :L].numpy().astype(np.float64),
                    "imag_vel": imag_vel_t[i, :L].numpy().astype(np.float64),
                    "cmd_vel": cmd_vel_t[i, :L].numpy().astype(np.float64),
                    "nse": nse_t[i, :L].numpy().astype(np.float64),
                    "dhat": dhat_t[i, :L].numpy().astype(np.float64),
                    "real_tilt_deg": real_tilt_t[i, :L].numpy().astype(np.float64),
                    "real_torso_wxy_sq": real_wxy_t[i, :L].numpy().astype(np.float64),
                    "real_elbow_max": real_elbow_t[i, :L].numpy().astype(np.float64),
                    "imag_tilt_deg": imag_tilt_t[i, :L].numpy().astype(np.float64),
                    "imag_torso_wxy_sq": imag_wxy_t[i, :L].numpy().astype(np.float64),
                    "imag_elbow_max": imag_elbow_t[i, :L].numpy().astype(np.float64),
                    "push": push_spec[3] if push_spec is not None else None,
                    "real_fail_step": int(fail_step[i]),
                    "reanchor_frames": reanchor_steps_log,
                }
            )
        return out
    finally:
        env.close()


@torch.no_grad()
def rollout_omni_pure(
    wm: WorldModel,
    policy: Policy,
    meta: dict,
    schedules: dict[str, list[tuple[float, float, float, float]]],
    max_steps: int,
    *,
    library: Path,
    mu_left: float | None,
    mu_right: float | None,
    device: str,
    push_time_s: float | None = None,
    push_speed: float = 1.0,
    push_angle_deg: float = 90.0,
) -> list[dict]:
    """Pure World Model imagination rollout for ``omni_walk=True`` (zero physics simulation)."""
    push_spec = _parse_push_spec(push_time_s, push_speed, push_angle_deg)
    names = list(schedules.keys())
    sched_list = [schedules[k] for k in names]
    n = len(names)
    q0_full = meta["q0_full"]

    ref_src, idx_dict = _load_synth_source(library, q0_full, device)
    cmd_filter = VelCommandFilterTorch(n, device=device, dt=SIM_DT)
    synth = VelocityMotionSynthesizerTorch(
        ref_src,
        idx_dict,
        num_envs=n,
        tracked_body_names=TRACKED_BODIES,
        device=device,
        future_frames=meta["future_frames"],
        store_fp16=True,
    )
    zero_cmd = torch.zeros(n, 3, device=device)
    cmd_filter.reset(c_raw=zero_cmd, init_to_target=False)
    st_f = cmd_filter.get_state()
    _, cc_init = cmd_filter.step_functional(st_f, zero_cmd, step_phase=False)
    synth.reset(c_cmd=cc_init, anchor_yaw=torch.zeros(n, device=device), deterministic=True)
    _, r71_init, _gk_init, goal = synth.step_functional(synth.get_state(), cc_init, deterministic=True)

    # Convert ref_71 world-frame root angular vel [39:42] to body-frame for WM 71-D state.
    s_imag = r71_init.clone()
    s_imag[:, 39:42] = quat_apply_inverse(s_imag[:, 3:7], r71_init[:, 39:42])
    if wm.spec.joint_mask is not None:
        s_imag[:, 7:36] = s_imag[:, 7:36] * wm.spec.joint_mask
        s_imag[:, 42:71] = s_imag[:, 42:71] * wm.spec.joint_mask

    xi_wm = _apply_xi_overrides(_nominal_xi(n, True, device), True, mu_left, mu_right)
    H_obs = meta["obs_history"]
    a_prev = torch.zeros(n, 29, device=device)
    o0 = analytic_observation(s_imag, a_prev, xi_wm, q0_full)
    hist = [o0.clone() for _ in range(H_obs)]

    it0, iw0, ie0 = _state_stability_metrics(wm, s_imag)
    imag_q: list[torch.Tensor] = [s_imag[:, :36].cpu()]
    ref_q: list[torch.Tensor] = [r71_init[:, :36].cpu()]
    imag_vel: list[torch.Tensor] = [_state_heading_vel(s_imag).cpu()]
    cmd_vel_log: list[torch.Tensor] = [cc_init[:, 0:3].cpu()]
    dhat_log: list[torch.Tensor] = [torch.zeros(n)]
    imag_tilt_log: list[torch.Tensor] = [it0.cpu()]
    imag_wxy_log: list[torch.Tensor] = [iw0.cpu()]
    imag_elbow_log: list[torch.Tensor] = [ie0.cpu()]
    r71_cur = r71_init
    cc_cur = cc_init

    for st in range(max_steps):
        t_s = st * SIM_DT
        c_rows = [eval_cmd_vel_schedule(sc, t_s) for sc in sched_list]
        c_raw_t = torch.tensor(c_rows, dtype=torch.float32, device=device)

        if push_spec is not None and st == push_spec[0]:
            _, dv_x, dv_y, _ = push_spec
            s_imag = s_imag.clone()
            s_imag[:, 36] += dv_x
            s_imag[:, 37] += dv_y

        ref_cur = ReferenceFrame(None, None, None, None, r71_cur[:, 0:3], r71_cur[:, 3:7])
        cmd_v_step = cc_cur[:, 0:3].clone()

        obs_flat = flatten_history_term_major(torch.stack(hist, 0))
        a_imag = policy(obs_flat, goal)
        s_imag = wm.step(s_imag, a_imag, xi_wm, prev_action=a_prev)
        dhat = torch.sigmoid(wm.termination_logits(s_imag, ref_cur))
        o_imag = analytic_observation(s_imag, a_imag, xi_wm, q0_full)
        hist = hist[1:] + [o_imag]
        a_prev = a_imag

        cc_cur = cmd_filter.step(c_raw_t, step_phase=True)
        r71_cur, _gk, goal = synth.step(cc_cur, deterministic=True)

        it, iw, ie = _state_stability_metrics(wm, s_imag)
        imag_q.append(s_imag[:, :36].cpu())
        ref_q.append(r71_cur[:, :36].cpu())
        imag_vel.append(_state_heading_vel(s_imag).cpu())
        cmd_vel_log.append(cmd_v_step.cpu())
        dhat_log.append(dhat.cpu())
        imag_tilt_log.append(it.cpu())
        imag_wxy_log.append(iw.cpu())
        imag_elbow_log.append(ie.cpu())

    imag_q_t = torch.stack(imag_q, 1)
    ref_q_t = torch.stack(ref_q, 1)
    imag_vel_t = torch.stack(imag_vel, 1)
    cmd_vel_t = torch.stack(cmd_vel_log, 1)
    dhat_t = torch.stack(dhat_log, 1)
    imag_tilt_t = torch.stack(imag_tilt_log, 1)
    imag_wxy_t = torch.stack(imag_wxy_log, 1)
    imag_elbow_t = torch.stack(imag_elbow_log, 1)

    out = []
    for i, name in enumerate(names):
        out.append(
            {
                "name": name,
                "robot_q": None,
                "imag_q": imag_q_t[i].numpy().astype(np.float64),
                "ref_q": ref_q_t[i].numpy().astype(np.float64),
                "real_vel": None,
                "imag_vel": imag_vel_t[i].numpy().astype(np.float64),
                "cmd_vel": cmd_vel_t[i].numpy().astype(np.float64),
                "nse": None,
                "dhat": dhat_t[i].numpy().astype(np.float64),
                "real_tilt_deg": None,
                "real_torso_wxy_sq": None,
                "real_elbow_max": None,
                "imag_tilt_deg": imag_tilt_t[i].numpy().astype(np.float64),
                "imag_torso_wxy_sq": imag_wxy_t[i].numpy().astype(np.float64),
                "imag_elbow_max": imag_elbow_t[i].numpy().astype(np.float64),
                "push": push_spec[3] if push_spec is not None else None,
                "real_fail_step": -1,
                "reanchor_frames": [],
            }
        )
    return out


@torch.no_grad()
def rollout_free_compare(
    wm: WorldModel,
    policy: Policy,
    cfg: dict,
    meta: dict,
    schedules: dict[str, list[tuple[float, float, float, float]]],
    max_steps: int,
    *,
    action_mode: Literal["closed_loop", "open_loop"],
    reanchor_steps: int,
    rough_flat: bool,
    mu_left: float | None,
    mu_right: float | None,
    device: str,
    seed: int,
    lock_waist: bool | None,
    lock_waist_refs: str | None,
    push_time_s: float | None = None,
    push_speed: float = 1.0,
    push_angle_deg: float = 90.0,
) -> list[dict]:
    """Real sim vs closed/open-loop 170-D WM imagination for ``free_walk=True`` (raw 3D cmd, NO Synthesizer)."""
    from supermimic.envs import make_default_free_walk_reward_cfg

    push_spec = _parse_push_spec(push_time_s, push_speed, push_angle_deg)
    names = list(schedules.keys())
    sched_list = [schedules[k] for k in names]
    n = len(names)
    env_cfg = cfg.get("env", {})
    common_kw = _env_common_kwargs(cfg, lock_waist, lock_waist_refs)
    stand_z = float(meta.get("stand_pelvis_z", env_cfg.get("stand_pelvis_z", 0.757)))
    args = SuperMimicEnvCfgArgs(
        npz_files=[],
        num_envs=n,
        future_frames=meta["future_frames"],
        obs_history=meta["obs_history"],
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
        stand_pelvis_z=stand_z,
        seed=seed,
        extra_command_kwargs={
            "random_heading_reset": False,
            "reset_z_offset": 0.009 if rough_flat else 0.0,
        },
        **common_kw,
    )
    locked_ids = LOCKED_JOINT_IDS if common_kw["lock_waist"] else ()
    args.free_walk_reward_cfg = make_default_free_walk_reward_cfg(args, locked_ids)

    env = make_env(args, device=device)
    try:
        robot = env.scene["robot"]
        cmd = env.command_manager.get_term("motion")
        cmd.forced_cmd_raw = torch.zeros(n, 3, device=device)
        obs, _ = env.reset()
        sio = StateIO(env)
        ctx = SimContext(env, FOOT_GEOM_REGEX, "torso_link", omni_walk=True)
        q0_full, _ = full_joint_constants(robot)

        s_real = sio.read()
        xi_real = ctx.read()
        xi_wm = _apply_xi_overrides(xi_real, True, mu_left, mu_right)

        H_obs = meta["obs_history"]
        a_prev_real = torch.zeros(n, 29, device=device)
        a_prev_imag = torch.zeros(n, 29, device=device)
        o0_real = analytic_observation(s_real, a_prev_real, xi_real, q0_full)
        o0_wm = analytic_observation(s_real, a_prev_imag, xi_wm, q0_full)
        hist_real = [o0_real.clone() for _ in range(H_obs)]
        hist_imag = [o0_wm.clone() for _ in range(H_obs)]
        s_imag = s_real.clone()

        active = torch.ones(n, dtype=torch.bool, device=device)
        fail_step = torch.full((n,), -1, dtype=torch.long, device=device)
        length = torch.zeros(n, dtype=torch.long, device=device)

        rt0, rw0, re0 = _state_stability_metrics(wm, s_real)
        it0, iw0, ie0 = _state_stability_metrics(wm, s_imag)
        robot_q: list[torch.Tensor] = [s_real[:, :36].cpu()]
        imag_q: list[torch.Tensor] = [s_imag[:, :36].cpu()]
        real_vel: list[torch.Tensor] = [_state_heading_vel(s_real).cpu()]
        imag_vel: list[torch.Tensor] = [_state_heading_vel(s_imag).cpu()]
        cmd_vel_log: list[torch.Tensor] = [torch.zeros(n, 3)]
        nse_log: list[torch.Tensor] = [torch.zeros(n)]
        dhat_log: list[torch.Tensor] = [torch.zeros(n)]
        real_tilt_log: list[torch.Tensor] = [rt0.cpu()]
        real_wxy_log: list[torch.Tensor] = [rw0.cpu()]
        real_elbow_log: list[torch.Tensor] = [re0.cpu()]
        imag_tilt_log: list[torch.Tensor] = [it0.cpu()]
        imag_wxy_log: list[torch.Tensor] = [iw0.cpu()]
        imag_elbow_log: list[torch.Tensor] = [ie0.cpu()]
        reanchor_steps_log: list[int] = []

        for st in range(max_steps):
            t_s = st * SIM_DT
            c_rows = [eval_cmd_vel_schedule(sc, t_s) for sc in sched_list]
            c_raw_t = torch.tensor(c_rows, dtype=torch.float32, device=device)
            cmd.forced_cmd_raw = c_raw_t
            if hasattr(cmd, "cmd_raw"):
                cmd.cmd_raw[:] = c_raw_t

            if reanchor_steps > 0 and st > 0 and (st % reanchor_steps == 0):
                s_imag = s_real.clone()
                hist_imag = [o.clone() for o in hist_real]
                a_prev_imag = a_prev_real.clone()
                reanchor_steps_log.append(st)

            if push_spec is not None and st == push_spec[0]:
                _, dv_x, dv_y, _ = push_spec
                v_rw = robot.data.root_link_vel_w.clone()
                v_rw[:, 0] += dv_x
                v_rw[:, 1] += dv_y
                robot.write_root_link_velocity_to_sim(v_rw)
                s_imag = s_imag.clone()
                s_imag[:, 36] += dv_x
                s_imag[:, 37] += dv_y

            g = c_raw_t
            a_real = policy(obs["policy"], g)
            if action_mode == "closed_loop":
                obs_imag_flat = flatten_history_term_major(torch.stack(hist_imag, 0))
                a_imag = policy(obs_imag_flat, g)
            else:
                a_imag = a_real

            s_imag = wm.step(s_imag, a_imag, xi_wm, prev_action=a_prev_imag)
            dhat = _free_walk_wm_dhat(wm, s_imag, stand_z)
            o_imag = analytic_observation(s_imag, a_imag, xi_wm, q0_full)
            hist_imag = hist_imag[1:] + [o_imag]
            a_prev_imag = a_imag

            obs, _rew, term, tout, _info = env.step(a_real)
            done = (term | tout) & active
            fail_step[term & active] = st + 1
            length[active & ~done] = st + 1

            s_real = sio.read()
            o_real = analytic_observation(s_real, a_real, xi_real, q0_full)
            hist_real = hist_real[1:] + [o_real]
            a_prev_real = a_real

            nse = wm.spec.normalized_sq_error(s_imag, s_real)
            rt, rw, re = _state_stability_metrics(wm, s_real)
            it, iw, ie = _state_stability_metrics(wm, s_imag)
            robot_q.append(s_real[:, :36].cpu())
            imag_q.append(s_imag[:, :36].cpu())
            real_vel.append(_state_heading_vel(s_real).cpu())
            imag_vel.append(_state_heading_vel(s_imag).cpu())
            cmd_vel_log.append(c_raw_t.cpu())
            nse_log.append(nse.cpu())
            dhat_log.append(dhat.cpu())
            real_tilt_log.append(rt.cpu())
            real_wxy_log.append(rw.cpu())
            real_elbow_log.append(re.cpu())
            imag_tilt_log.append(it.cpu())
            imag_wxy_log.append(iw.cpu())
            imag_elbow_log.append(ie.cpu())

            active &= ~done
            if not active.any():
                break

        robot_q_t = torch.stack(robot_q, 1)
        imag_q_t = torch.stack(imag_q, 1)
        real_vel_t = torch.stack(real_vel, 1)
        imag_vel_t = torch.stack(imag_vel, 1)
        cmd_vel_t = torch.stack(cmd_vel_log, 1)
        nse_t = torch.stack(nse_log, 1)
        dhat_t = torch.stack(dhat_log, 1)
        real_tilt_t = torch.stack(real_tilt_log, 1)
        real_wxy_t = torch.stack(real_wxy_log, 1)
        real_elbow_t = torch.stack(real_elbow_log, 1)
        imag_tilt_t = torch.stack(imag_tilt_log, 1)
        imag_wxy_t = torch.stack(imag_wxy_log, 1)
        imag_elbow_t = torch.stack(imag_elbow_log, 1)

        out = []
        for i, name in enumerate(names):
            L = int(length[i]) + 1
            out.append(
                {
                    "name": name,
                    "robot_q": robot_q_t[i, :L].numpy().astype(np.float64),
                    "imag_q": imag_q_t[i, :L].numpy().astype(np.float64),
                    "ref_q": None,
                    "real_vel": real_vel_t[i, :L].numpy().astype(np.float64),
                    "imag_vel": imag_vel_t[i, :L].numpy().astype(np.float64),
                    "cmd_vel": cmd_vel_t[i, :L].numpy().astype(np.float64),
                    "nse": nse_t[i, :L].numpy().astype(np.float64),
                    "dhat": dhat_t[i, :L].numpy().astype(np.float64),
                    "real_tilt_deg": real_tilt_t[i, :L].numpy().astype(np.float64),
                    "real_torso_wxy_sq": real_wxy_t[i, :L].numpy().astype(np.float64),
                    "real_elbow_max": real_elbow_t[i, :L].numpy().astype(np.float64),
                    "imag_tilt_deg": imag_tilt_t[i, :L].numpy().astype(np.float64),
                    "imag_torso_wxy_sq": imag_wxy_t[i, :L].numpy().astype(np.float64),
                    "imag_elbow_max": imag_elbow_t[i, :L].numpy().astype(np.float64),
                    "push": push_spec[3] if push_spec is not None else None,
                    "real_fail_step": int(fail_step[i]),
                    "reanchor_frames": reanchor_steps_log,
                }
            )
        return out
    finally:
        env.close()


@torch.no_grad()
def rollout_free_pure(
    wm: WorldModel,
    policy: Policy,
    meta: dict,
    schedules: dict[str, list[tuple[float, float, float, float]]],
    max_steps: int,
    *,
    mu_left: float | None,
    mu_right: float | None,
    device: str,
    push_time_s: float | None = None,
    push_speed: float = 1.0,
    push_angle_deg: float = 90.0,
) -> list[dict]:
    """Pure 170-D World Model imagination rollout for ``free_walk=True`` (grounded stand pose, NO physics env, NO Synthesizer)."""
    push_spec = _parse_push_spec(push_time_s, push_speed, push_angle_deg)
    names = list(schedules.keys())
    sched_list = [schedules[k] for k in names]
    n = len(names)
    q0_full = meta["q0_full"]

    stand_ref_71, _ = build_symmetric_stand_ref71(q0_full.detach().cpu().numpy())
    stand_z = float(meta.get("stand_pelvis_z", float(stand_ref_71[2])))
    s0 = torch.as_tensor(stand_ref_71, dtype=torch.float32, device=device)
    s0[2] = stand_z
    s_imag = s0[None, :].repeat(n, 1).clone()
    if wm.spec.joint_mask is not None:
        s_imag[:, 7:36] = s_imag[:, 7:36] * wm.spec.joint_mask
        s_imag[:, 42:71] = s_imag[:, 42:71] * wm.spec.joint_mask

    xi_wm = _apply_xi_overrides(_nominal_xi(n, True, device), True, mu_left, mu_right)
    H_obs = meta["obs_history"]
    a_prev = torch.zeros(n, 29, device=device)
    o0 = analytic_observation(s_imag, a_prev, xi_wm, q0_full)
    hist = [o0.clone() for _ in range(H_obs)]

    it0, iw0, ie0 = _state_stability_metrics(wm, s_imag)
    imag_q: list[torch.Tensor] = [s_imag[:, :36].cpu()]
    imag_vel: list[torch.Tensor] = [_state_heading_vel(s_imag).cpu()]
    cmd_vel_log: list[torch.Tensor] = [torch.zeros(n, 3)]
    dhat_log: list[torch.Tensor] = [torch.zeros(n)]
    imag_tilt_log: list[torch.Tensor] = [it0.cpu()]
    imag_wxy_log: list[torch.Tensor] = [iw0.cpu()]
    imag_elbow_log: list[torch.Tensor] = [ie0.cpu()]

    for st in range(max_steps):
        t_s = st * SIM_DT
        c_rows = [eval_cmd_vel_schedule(sc, t_s) for sc in sched_list]
        c_raw_t = torch.tensor(c_rows, dtype=torch.float32, device=device)

        if push_spec is not None and st == push_spec[0]:
            _, dv_x, dv_y, _ = push_spec
            s_imag = s_imag.clone()
            s_imag[:, 36] += dv_x
            s_imag[:, 37] += dv_y

        obs_flat = flatten_history_term_major(torch.stack(hist, 0))
        a_imag = policy(obs_flat, c_raw_t)
        s_imag = wm.step(s_imag, a_imag, xi_wm, prev_action=a_prev)
        dhat = _free_walk_wm_dhat(wm, s_imag, stand_z)
        o_imag = analytic_observation(s_imag, a_imag, xi_wm, q0_full)
        hist = hist[1:] + [o_imag]
        a_prev = a_imag

        it, iw, ie = _state_stability_metrics(wm, s_imag)
        imag_q.append(s_imag[:, :36].cpu())
        imag_vel.append(_state_heading_vel(s_imag).cpu())
        cmd_vel_log.append(c_raw_t.cpu())
        dhat_log.append(dhat.cpu())
        imag_tilt_log.append(it.cpu())
        imag_wxy_log.append(iw.cpu())
        imag_elbow_log.append(ie.cpu())

    imag_q_t = torch.stack(imag_q, 1)
    imag_vel_t = torch.stack(imag_vel, 1)
    cmd_vel_t = torch.stack(cmd_vel_log, 1)
    dhat_t = torch.stack(dhat_log, 1)
    imag_tilt_t = torch.stack(imag_tilt_log, 1)
    imag_wxy_t = torch.stack(imag_wxy_log, 1)
    imag_elbow_t = torch.stack(imag_elbow_log, 1)

    out = []
    for i, name in enumerate(names):
        out.append(
            {
                "name": name,
                "robot_q": None,
                "imag_q": imag_q_t[i].numpy().astype(np.float64),
                "ref_q": None,
                "real_vel": None,
                "imag_vel": imag_vel_t[i].numpy().astype(np.float64),
                "cmd_vel": cmd_vel_t[i].numpy().astype(np.float64),
                "nse": None,
                "dhat": dhat_t[i].numpy().astype(np.float64),
                "real_tilt_deg": None,
                "real_torso_wxy_sq": None,
                "real_elbow_max": None,
                "imag_tilt_deg": imag_tilt_t[i].numpy().astype(np.float64),
                "imag_torso_wxy_sq": imag_wxy_t[i].numpy().astype(np.float64),
                "imag_elbow_max": imag_elbow_t[i].numpy().astype(np.float64),
                "push": push_spec[3] if push_spec is not None else None,
                "real_fail_step": -1,
                "reanchor_frames": [],
            }
        )
    return out


def _legacy_goal(
    wm: WorldModel,
    lib: MotionLibrary,
    frame: torch.Tensor,
    s_for_anchor: torch.Tensor,
    future_frames: int,
    anchor_obs: bool,
) -> torch.Tensor:
    g = lib.goal_window(frame, future_frames)
    if not anchor_obs:
        return g
    ai = wm.heads.anchor_index
    b = wm.heads.robot_bodies(s_for_anchor)
    ref_b = lib.body_pos_w[frame, ai]
    ref_q = lib.body_quat_w[frame, ai]
    rel = anchor_relative_obs(b["pos"][..., ai, :], b["quat"][..., ai, :], ref_b, ref_q)
    return torch.cat([g, rel], dim=-1)


@torch.no_grad()
def rollout_clip_compare(
    wm: WorldModel,
    policy: Policy,
    cfg: dict,
    meta: dict,
    files: list[str],
    max_steps: int,
    *,
    action_mode: Literal["closed_loop", "open_loop"],
    reanchor_steps: int,
    mu_left: float | None,
    mu_right: float | None,
    device: str,
    seed: int,
    lock_waist: bool | None,
    lock_waist_refs: str | None,
) -> list[dict]:
    common_kw = _env_common_kwargs(cfg, lock_waist, lock_waist_refs)
    args = SuperMimicEnvCfgArgs(
        npz_files=files,
        num_envs=len(files),
        future_frames=meta["future_frames"],
        obs_history=meta["obs_history"],
        episode_length_s=1.0e5,
        action_noise_std=0.0,
        obs_noise=False,
        reset_noise=False,
        domain_randomization=False,
        sampling_mode="start",
        record_transitions=False,
        seed=seed,
        anchor_obs=meta["anchor_obs"],
        **common_kw,
    )
    env = make_env(args, device=device)
    try:
        cmd = env.command_manager.get_term("motion")
        lib = cmd.library
        n = lib.num_clips
        ids = torch.arange(n, device=device)
        cmd.forced_frame[:] = lib.clip_start[ids]
        obs, _ = env.reset()
        cmd.forced_frame[:] = lib.clip_start[ids]

        sio = StateIO(env)
        ctx = SimContext(env, FOOT_GEOM_REGEX, "torso_link", omni_walk=False)
        q0_full, _ = full_joint_constants(env.scene["robot"])
        origins = env.scene.env_origins

        s_real = sio.read()
        xi_real = ctx.read()
        xi_wm = _apply_xi_overrides(xi_real, False, mu_left, mu_right)
        H_obs = meta["obs_history"]
        a_prev_real = torch.zeros(n, 29, device=device)
        a_prev_imag = torch.zeros(n, 29, device=device)
        hist_real = [analytic_observation(s_real, a_prev_real, xi_real, q0_full) for _ in range(H_obs)]
        hist_imag = [analytic_observation(s_real, a_prev_imag, xi_wm, q0_full) for _ in range(H_obs)]
        s_imag = s_real.clone()

        active = torch.ones(n, dtype=torch.bool, device=device)
        fail_step = torch.full((n,), -1, dtype=torch.long, device=device)
        length = torch.zeros(n, dtype=torch.long, device=device)

        robot_q = [s_real[:, :36].cpu()]
        imag_q = [s_imag[:, :36].cpu()]
        ref_q = [torch.cat([cmd.root_pos_w - origins, cmd.root_quat_w, cmd.joint_pos], dim=-1).cpu()]
        nse_log = [torch.zeros(n)]
        dhat_log = [torch.zeros(n)]
        reanchor_steps_log: list[int] = []

        for st in range(max_steps):
            if reanchor_steps > 0 and st > 0 and (st % reanchor_steps == 0):
                s_imag = s_real.clone()
                hist_imag = [o.clone() for o in hist_real]
                a_prev_imag = a_prev_real.clone()
                reanchor_steps_log.append(st)

            frame_cur = cmd.frame.clone()
            ref_cur = ReferenceFrame(None, None, None, None, cmd.root_pos_w - origins, cmd.root_quat_w)

            a_real = policy(obs["policy"], obs["goal"])
            if action_mode == "closed_loop":
                g_imag = _legacy_goal(wm, lib, frame_cur, s_imag, meta["future_frames"], meta["anchor_obs"])
                obs_imag_flat = flatten_history_term_major(torch.stack(hist_imag, 0))
                a_imag = policy(obs_imag_flat, g_imag)
            else:
                a_imag = a_real

            s_imag = wm.step(s_imag, a_imag, xi_wm)
            dhat = torch.sigmoid(wm.termination_logits(s_imag, ref_cur))
            hist_imag = hist_imag[1:] + [analytic_observation(s_imag, a_imag, xi_wm, q0_full)]
            a_prev_imag = a_imag

            obs, _rew, term, tout, _info = env.step(a_real)
            done = (term | tout) & active
            fail_step[term & active] = st + 1
            length[active & ~done] = st + 1

            s_real = sio.read()
            hist_real = hist_real[1:] + [analytic_observation(s_real, a_real, xi_real, q0_full)]
            a_prev_real = a_real

            robot_q.append(s_real[:, :36].cpu())
            imag_q.append(s_imag[:, :36].cpu())
            ref_q.append(torch.cat([cmd.root_pos_w - origins, cmd.root_quat_w, cmd.joint_pos], dim=-1).cpu())
            nse_log.append(wm.spec.normalized_sq_error(s_imag, s_real).cpu())
            dhat_log.append(dhat.cpu())

            active &= ~done
            if not active.any():
                break

        robot_q_t = torch.stack(robot_q, 1)
        imag_q_t = torch.stack(imag_q, 1)
        ref_q_t = torch.stack(ref_q, 1)
        nse_t = torch.stack(nse_log, 1)
        dhat_t = torch.stack(dhat_log, 1)

        out = []
        for i, clip in enumerate(lib.clips):
            L = int(length[i]) + 1
            out.append(
                {
                    "name": clip.name,
                    "robot_q": robot_q_t[i, :L].numpy().astype(np.float64),
                    "imag_q": imag_q_t[i, :L].numpy().astype(np.float64),
                    "ref_q": ref_q_t[i, :L].numpy().astype(np.float64),
                    "real_vel": None,
                    "imag_vel": None,
                    "cmd_vel": None,
                    "nse": nse_t[i, :L].numpy().astype(np.float64),
                    "dhat": dhat_t[i, :L].numpy().astype(np.float64),
                    "real_fail_step": int(fail_step[i]),
                    "reanchor_frames": reanchor_steps_log,
                }
            )
        return out
    finally:
        env.close()


@torch.no_grad()
def rollout_clip_pure(
    wm: WorldModel,
    policy: Policy,
    meta: dict,
    files: list[str],
    max_steps: int,
    *,
    mu_left: float | None,
    mu_right: float | None,
    device: str,
) -> list[dict]:
    """Pure World Model imagination rollout for legacy clip-mimic checkpoints."""
    q0_full = meta["q0_full"]
    lib = MotionLibrary(files, TRACKED_BODIES, q0_full, device=device)
    n = lib.num_clips
    frame = lib.clip_start.clone()
    last = lib.last_frame_of(frame)
    qpos0, qvel0 = lib.ref_qpos_qvel(frame)
    s_imag = torch.cat([qpos0, qvel0], dim=-1)
    if wm.spec.joint_mask is not None:
        s_imag[:, 7:36] = s_imag[:, 7:36] * wm.spec.joint_mask
        s_imag[:, 42:71] = s_imag[:, 42:71] * wm.spec.joint_mask

    xi_wm = _apply_xi_overrides(_nominal_xi(n, False, device), False, mu_left, mu_right)
    H_obs = meta["obs_history"]
    a_prev = torch.zeros(n, 29, device=device)
    hist = [analytic_observation(s_imag, a_prev, xi_wm, q0_full) for _ in range(H_obs)]

    imag_q = [s_imag[:, :36].cpu()]
    ref_q = [qpos0.cpu()]
    dhat_log = [torch.zeros(n)]
    length = torch.zeros(n, dtype=torch.long, device=device)
    active = torch.ones(n, dtype=torch.bool, device=device)

    for st in range(max_steps):
        ref_pos = lib.root_pos_w[frame]
        ref_quat = lib.root_quat_w[frame]
        ref_cur = ReferenceFrame(None, None, None, None, ref_pos, ref_quat)
        g = _legacy_goal(wm, lib, frame, s_imag, meta["future_frames"], meta["anchor_obs"])
        obs_flat = flatten_history_term_major(torch.stack(hist, 0))
        a_imag = policy(obs_flat, g)
        s_imag = wm.step(s_imag, a_imag, xi_wm)
        dhat = torch.sigmoid(wm.termination_logits(s_imag, ref_cur))
        hist = hist[1:] + [analytic_observation(s_imag, a_imag, xi_wm, q0_full)]
        a_prev = a_imag

        at_end = frame >= last
        frame = torch.minimum(frame + 1, last)
        length[active & ~at_end] = st + 1

        rq, _ = lib.ref_qpos_qvel(frame)
        imag_q.append(s_imag[:, :36].cpu())
        ref_q.append(rq.cpu())
        dhat_log.append(dhat.cpu())

        active &= ~at_end
        if not active.any():
            break

    imag_q_t = torch.stack(imag_q, 1)
    ref_q_t = torch.stack(ref_q, 1)
    dhat_t = torch.stack(dhat_log, 1)

    out = []
    for i, clip in enumerate(lib.clips):
        L = int(length[i]) + 1
        out.append(
            {
                "name": clip.name,
                "robot_q": None,
                "imag_q": imag_q_t[i, :L].numpy().astype(np.float64),
                "ref_q": ref_q_t[i, :L].numpy().astype(np.float64),
                "real_vel": None,
                "imag_vel": None,
                "cmd_vel": None,
                "nse": None,
                "dhat": dhat_t[i, :L].numpy().astype(np.float64),
                "real_fail_step": -1,
                "reanchor_frames": [],
            }
        )
    return out


# ----------------------------------------------------------------------------- MuJoCo EGL Renderer


def build_scene(width: int, height: int) -> mujoco.MjModel:
    """Offscreen G1 scene matching ``scripts/render_video.py``."""
    spec = mujoco.MjSpec.from_file(str(g1_xml_path()))
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), int(width))
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), int(height))
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.add_texture(
        name="grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.92, 0.93, 0.94],
        rgb2=[0.80, 0.82, 0.85],
        width=512,
        height=512,
    )
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.93, 0.95, 0.97],
        rgb2=[0.78, 0.82, 0.87],
        width=512,
        height=3072,
    )
    mat = spec.add_material(name="grid")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [1, 1]
    mat.texuniform = True
    mat.reflectance = 0.0
    wb = spec.worldbody
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid", contype=0, conaffinity=0)
    wb.add_light(pos=[0, 0, 6], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True, diffuse=[0.7, 0.7, 0.7])
    wb.add_light(pos=[3, -3, 4], dir=[-1, 1, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False, diffuse=[0.3, 0.3, 0.3])
    return spec.compile()


def _yaw(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _sanitize_qpos(q: np.ndarray) -> np.ndarray:
    out = np.asarray(q, dtype=np.float64).copy()
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    out[:3] = np.clip(out[:3], -1.0e3, 1.0e3)
    qn = float(np.linalg.norm(out[3:7]))
    out[3:7] = out[3:7] / qn if qn > 1.0e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    out[7:] = np.clip(out[7:], -2.0 * math.pi, 2.0 * math.pi)
    return out


def _add_ghost(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    opt: mujoco.MjvOption,
    pert: mujoco.MjvPerturb,
    scn: mujoco.MjvScene,
    rgba: tuple[float, float, float, float],
) -> None:
    n0 = scn.ngeom
    mujoco.mjv_addGeoms(model, data, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
    for g in range(n0, scn.ngeom):
        scn.geoms[g].rgba[:] = rgba
        scn.geoms[g].matid = -1


def render_rollout(
    item: dict,
    model: mujoco.MjModel,
    path: Path,
    *,
    mode: Literal["compare", "pure"],
    show_ref: bool,
    width: int,
    height: int,
    fps: int,
    camera: Literal["fixed", "front", "follow"] = "fixed",
) -> int:
    """Render one rollout item to ``path`` (.mp4). Returns number of written frames."""
    renderer = mujoco.Renderer(model, height=height, width=width)
    d_solid = mujoco.MjData(model)
    d_blue = mujoco.MjData(model)
    d_green = mujoco.MjData(model)
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = 135.0, -14.0

    if mode == "compare":
        solid_traj = item["robot_q"]
        blue_traj = item["imag_q"]
        green_traj = item["ref_q"] if show_ref else None
    else:
        solid_traj = item["imag_q"]
        blue_traj = item["ref_q"] if show_ref else None
        green_traj = None

    if camera == "front":
        ref_for_az = item["ref_q"] if item["ref_q"] is not None else solid_traj
        yaw_arr = _yaw(ref_for_az[:, 3:7])
        cam.azimuth = float(np.degrees(np.angle(np.exp(1j * yaw_arr).mean()))) + 180.0

    stride = max(SIM_HZ // fps, 1)
    look = None
    az_smooth = cam.azimuth
    n_written = 0
    try:
        with imageio.get_writer(
            path,
            fps=SIM_HZ / stride,
            codec="libx264",
            pixelformat="yuv420p",
            quality=7,
            macro_block_size=8,
            ffmpeg_params=["-movflags", "+faststart"],
        ) as writer:
            for t in range(0, len(solid_traj), stride):
                qs = _sanitize_qpos(solid_traj[t])
                d_solid.qpos[:] = qs
                mujoco.mj_kinematics(model, d_solid)

                qb = None
                if blue_traj is not None:
                    qb = _sanitize_qpos(blue_traj[t])
                    d_blue.qpos[:] = qb
                    mujoco.mj_kinematics(model, d_blue)

                if green_traj is not None:
                    d_green.qpos[:] = _sanitize_qpos(green_traj[t])
                    mujoco.mj_kinematics(model, d_green)

                if qb is not None:
                    sep = float(np.linalg.norm(qs[:2] - qb[:2]))
                    # Keep camera anchored near the solid robot if an open-loop ghost diverges far away.
                    target = 0.5 * (qs[:3] + qb[:3]) if sep <= 8.0 else qs[:3].copy()
                else:
                    sep = 0.0
                    target = qs[:3].copy()
                target[2] = 0.8
                look = target if look is None else 0.75 * look + 0.25 * target
                cam.lookat[:] = look
                cam.distance = min(2.6 + 0.6 * min(sep, 10.0), 9.0)
                if camera == "follow":
                    az_t = float(np.degrees(_yaw(qs[3:7]))) + 135.0
                    diff = (az_t - az_smooth + 180.0) % 360.0 - 180.0
                    az_smooth += 0.15 * diff
                    cam.azimuth = az_smooth

                renderer.update_scene(d_solid, camera=cam, scene_option=opt)
                scn = renderer.scene
                if qb is not None:
                    _add_ghost(model, d_blue, opt, pert, scn, GHOST_RGBA)
                if green_traj is not None:
                    _add_ghost(model, d_green, opt, pert, scn, REF_RGBA)
                writer.append_data(renderer.render())
                n_written += 1
    finally:
        renderer.close()
    return n_written


def _summarize_item(
    item: dict,
    *,
    tag: str,
    ckpt: Path,
    meta: dict,
    mode: Literal["compare", "pure"],
    action_mode: Literal["closed_loop", "open_loop"],
    reanchor_steps: int,
    show_ref: bool,
    fps: int,
    width: int,
    height: int,
    num_frames: int,
) -> dict:
    stride = max(SIM_HZ // fps, 1)
    iq = item["imag_q"]
    rq = item["robot_q"]
    gq = item["ref_q"]
    dhat = item["dhat"]
    t_arr = np.arange(len(iq), dtype=np.float64) * SIM_DT

    wm_term_hits = np.nonzero(dhat > 0.5)[0]
    wm_fail_step = int(wm_term_hits[0]) if len(wm_term_hits) else -1

    summary: dict = {
        "tag": tag,
        "ckpt": str(ckpt),
        "iteration": meta["iteration"],
        "omni_walk": meta["omni_walk"],
        "free_walk": bool(meta.get("free_walk", False)),
        "mode": mode,
        "action_mode": action_mode if mode == "compare" else "closed_loop",
        "reanchor_steps": reanchor_steps if mode == "compare" else 0,
        "show_ref": show_ref,
        "legend": (
            {
                "solid": "real_sim",
                "blue_ghost": "world_model_imagination",
                **({"green_ghost": "reference"} if (show_ref and gq is not None) else {}),
            }
            if mode == "compare"
            else {
                "solid": "world_model_imagination",
                **({"blue_ghost": "reference"} if (show_ref and gq is not None) else {}),
            }
        ),
        "name": item["name"],
        "steps": len(iq) - 1,
        "fps": SIM_HZ / stride,
        "width": int(width),
        "height": int(height),
        "num_frames": int(num_frames),
        "real_fail_step": item["real_fail_step"],
        "wm_fail_step": wm_fail_step,
        "wm_term_prob_max": float(np.max(dhat)) if len(dhat) else 0.0,
        "min_imag_pelvis_z": float(np.min(iq[:, 2])) if len(iq) else 0.0,
        "reanchor_frames": item["reanchor_frames"],
    }
    if item.get("push") is not None:
        summary["push"] = item["push"]

    imag_tilt = item.get("imag_tilt_deg")
    imag_wxy_sq = item.get("imag_torso_wxy_sq")
    imag_elbow = item.get("imag_elbow_max")
    real_tilt = item.get("real_tilt_deg")
    real_wxy_sq = item.get("real_torso_wxy_sq")
    real_elbow = item.get("real_elbow_max")
    if imag_tilt is not None and len(imag_tilt):
        wm_max_tilt = float(np.max(imag_tilt))
        wm_torso_rms = float(np.sqrt(np.mean(imag_wxy_sq))) if imag_wxy_sq is not None and len(imag_wxy_sq) else None
        wm_max_elbow = float(np.max(imag_elbow)) if imag_elbow is not None and len(imag_elbow) else None
        summary["wm_max_tilt_deg"] = wm_max_tilt
        summary["wm_torso_ang_vel_xy_rms"] = wm_torso_rms
        summary["wm_max_elbow_rad"] = wm_max_elbow
        if real_tilt is not None and len(real_tilt):
            real_max_tilt = float(np.max(real_tilt))
            real_torso_rms = float(np.sqrt(np.mean(real_wxy_sq))) if real_wxy_sq is not None and len(real_wxy_sq) else None
            real_max_elbow = float(np.max(real_elbow)) if real_elbow is not None and len(real_elbow) else None
            summary["real_max_tilt_deg"] = real_max_tilt
            summary["real_torso_ang_vel_xy_rms"] = real_torso_rms
            summary["real_max_elbow_rad"] = real_max_elbow
            summary["max_tilt_deg"] = real_max_tilt
            summary["torso_ang_vel_xy_rms"] = real_torso_rms
            summary["max_elbow_rad"] = real_max_elbow
        else:
            summary["max_tilt_deg"] = wm_max_tilt
            summary["torso_ang_vel_xy_rms"] = wm_torso_rms
            summary["max_elbow_rad"] = wm_max_elbow
        if summary["max_elbow_rad"] is not None:
            summary["elbow_hyperext"] = bool(summary["max_elbow_rad"] > 1.57)

    if rq is not None:
        xy_err = np.linalg.norm(iq[:, :2] - rq[:, :2], axis=-1)
        z_err = np.abs(iq[:, 2] - rq[:, 2])
        yaw_err = np.degrees(np.abs(np.angle(np.exp(1j * (_yaw(iq[:, 3:7]) - _yaw(rq[:, 3:7]))))))
        j_rmse = np.sqrt(np.mean((iq[:, 7:36] - rq[:, 7:36]) ** 2, axis=-1))
        nse = item["nse"]
        summary.update(
            {
                "mean_nse": float(np.mean(nse[1:])) if len(nse) > 1 else 0.0,
                "nse_at_32": float(nse[32]) if len(nse) > 32 else None,
                "mean_xy_err_m": float(np.mean(xy_err)),
                "max_xy_err_m": float(np.max(xy_err)),
                "final_xy_err_m": float(xy_err[-1]),
                "mean_z_err_m": float(np.mean(z_err)),
                "mean_yaw_err_deg": float(np.mean(yaw_err)),
                "mean_joint_rmse_rad": float(np.mean(j_rmse)),
                "t": np.round(t_arr[::stride], 4).tolist(),
                "nse": np.round(nse[::stride], 4).tolist(),
                "xy_err_m": np.round(xy_err[::stride], 4).tolist(),
                "yaw_err_deg": np.round(yaw_err[::stride], 2).tolist(),
                "z_real": np.round(rq[::stride, 2], 4).tolist(),
                "z_imag": np.round(iq[::stride, 2], 4).tolist(),
                "wm_term_prob": np.round(dhat[::stride], 4).tolist(),
            }
        )
    else:
        xy_ref = np.linalg.norm(iq[:, :2] - gq[:, :2], axis=-1) if gq is not None else np.zeros(len(iq))
        summary.update(
            {
                "final_imag_xy": [round(float(iq[-1, 0]), 4), round(float(iq[-1, 1]), 4)],
                "mean_xy_vs_ref_m": float(np.mean(xy_ref)),
                "final_xy_vs_ref_m": float(xy_ref[-1]),
                "t": np.round(t_arr[::stride], 4).tolist(),
                "z_imag": np.round(iq[::stride, 2], 4).tolist(),
                "wm_term_prob": np.round(dhat[::stride], 4).tolist(),
            }
        )

    if item["cmd_vel"] is not None and item["imag_vel"] is not None:
        cv = item["cmd_vel"]
        iv = item["imag_vel"]
        sl = slice(min(25, len(cv) - 1), None)
        summary["wm_lin_vel_rmse"] = float(np.sqrt(np.mean(np.sum((iv[sl, :2] - cv[sl, :2]) ** 2, axis=-1))))
        summary["wm_yaw_vel_rmse"] = float(np.sqrt(np.mean((iv[sl, 2] - cv[sl, 2]) ** 2)))
        summary["cmd_vel"] = np.round(cv[::stride], 4).tolist()
        summary["wm_vel"] = np.round(iv[::stride], 4).tolist()
        if item["real_vel"] is not None:
            rv = item["real_vel"]
            summary["real_lin_vel_rmse"] = float(np.sqrt(np.mean(np.sum((rv[sl, :2] - cv[sl, :2]) ** 2, axis=-1))))
            summary["real_yaw_vel_rmse"] = float(np.sqrt(np.mean((rv[sl, 2] - cv[sl, 2]) ** 2)))
            summary["real_vel"] = np.round(rv[::stride], 4).tolist()

    return summary


def main(
    ckpt: Path,
    out: Path = Path("logs/videos/imagination"),
    tag: str = "wm",
    mode: Literal["compare", "pure"] = "compare",
    action_mode: Literal["closed_loop", "open_loop"] = "closed_loop",
    reanchor_steps: int = 0,
    seconds: float = 8.0,
    profiles: list[str] | None = None,
    cmd_vel_file: Path | None = None,
    clips: list[str] | None = None,
    npz_dir: Path = Path("data/npz/lafan1"),
    library: Path | None = None,
    show_ref: bool | None = None,
    rough_flat: bool = False,
    mu_left: float | None = None,
    mu_right: float | None = None,
    push_time_s: float | None = None,
    push_speed: float = 1.0,
    push_angle_deg: float = 90.0,
    width: int = 800,
    height: int = 450,
    fps: int = 25,
    camera: Literal["fixed", "front", "follow"] = "fixed",
    device: str = "cuda:0",
    seed: int = 0,
    lock_waist: bool | None = None,
    lock_waist_refs: str | None = None,
) -> list[dict]:
    """Render World Model imagination rollouts from ``ckpt`` to ``.mp4`` + sidecar ``.json``."""
    if mode == "pure":
        if reanchor_steps > 0:
            raise ValueError("--reanchor-steps > 0 requires --mode compare")
        if action_mode != "closed_loop":
            raise ValueError("--action-mode open_loop requires --mode compare")
    if seconds <= 0 or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"seconds/fps/width/height must be positive, got {seconds}/{fps}/{width}x{height}")
    if push_time_s is not None and push_time_s < 0.0:
        raise ValueError(f"push_time_s must be non-negative, got {push_time_s}")

    max_steps = max(1, int(round(seconds * SIM_HZ)))
    wm, policy, cfg, meta = load_world_model_and_policy(ckpt, device)
    use_ref = (mode == "pure" and not meta["free_walk"]) if show_ref is None else bool(show_ref)

    if meta["free_walk"]:
        schedules = _resolve_schedules(seconds, profiles, cmd_vel_file)
        if mode == "compare":
            items = rollout_free_compare(
                wm,
                policy,
                cfg,
                meta,
                schedules,
                max_steps,
                action_mode=action_mode,
                reanchor_steps=reanchor_steps,
                rough_flat=rough_flat,
                mu_left=mu_left,
                mu_right=mu_right,
                device=device,
                seed=seed,
                lock_waist=lock_waist,
                lock_waist_refs=lock_waist_refs,
                push_time_s=push_time_s,
                push_speed=push_speed,
                push_angle_deg=push_angle_deg,
            )
        else:
            items = rollout_free_pure(
                wm,
                policy,
                meta,
                schedules,
                max_steps,
                mu_left=mu_left,
                mu_right=mu_right,
                device=device,
                push_time_s=push_time_s,
                push_speed=push_speed,
                push_angle_deg=push_angle_deg,
            )
    elif meta["omni_walk"]:
        lib_path = _resolve_library_path(cfg, library)
        schedules = _resolve_schedules(seconds, profiles, cmd_vel_file)
        if mode == "compare":
            items = rollout_omni_compare(
                wm,
                policy,
                cfg,
                meta,
                schedules,
                max_steps,
                library=lib_path,
                action_mode=action_mode,
                reanchor_steps=reanchor_steps,
                rough_flat=rough_flat,
                mu_left=mu_left,
                mu_right=mu_right,
                device=device,
                seed=seed,
                lock_waist=lock_waist,
                lock_waist_refs=lock_waist_refs,
                push_time_s=push_time_s,
                push_speed=push_speed,
                push_angle_deg=push_angle_deg,
            )
        else:
            items = rollout_omni_pure(
                wm,
                policy,
                meta,
                schedules,
                max_steps,
                library=lib_path,
                mu_left=mu_left,
                mu_right=mu_right,
                device=device,
                push_time_s=push_time_s,
                push_speed=push_speed,
                push_angle_deg=push_angle_deg,
            )
    else:
        clip_names = clips or ["dance1_subject1"]
        files = [str(f) for f in discover_npz(npz_dir, names=clip_names)]
        if len(files) != len(clip_names):
            raise FileNotFoundError(f"found {len(files)} of {len(clip_names)} clips under {npz_dir}: {clip_names}")
        if mode == "compare":
            items = rollout_clip_compare(
                wm,
                policy,
                cfg,
                meta,
                files,
                max_steps,
                action_mode=action_mode,
                reanchor_steps=reanchor_steps,
                mu_left=mu_left,
                mu_right=mu_right,
                device=device,
                seed=seed,
                lock_waist=lock_waist,
                lock_waist_refs=lock_waist_refs,
            )
        else:
            items = rollout_clip_pure(
                wm,
                policy,
                meta,
                files,
                max_steps,
                mu_left=mu_left,
                mu_right=mu_right,
                device=device,
            )

    model = build_scene(width, height)
    out.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    for item in items:
        stem = f"{tag}__{item['name']}"
        mp4_path = out / f"{stem}.mp4"
        json_path = out / f"{stem}.json"
        n_frames = render_rollout(
            item,
            model,
            mp4_path,
            mode=mode,
            show_ref=use_ref,
            width=width,
            height=height,
            fps=fps,
            camera=camera,
        )
        summary = _summarize_item(
            item,
            tag=tag,
            ckpt=ckpt,
            meta=meta,
            mode=mode,
            action_mode=action_mode,
            reanchor_steps=reanchor_steps,
            show_ref=use_ref,
            fps=fps,
            width=width,
            height=height,
            num_frames=n_frames,
        )
        json_path.write_text(json.dumps(summary, indent=1))
        summaries.append(summary)
        stab_str = ""
        if "max_tilt_deg" in summary:
            tw = summary.get("torso_ang_vel_xy_rms")
            elb = summary.get("max_elbow_rad")
            tw_s = f"{tw:.3f}" if tw is not None else "n/a"
            elb_s = f"{elb:.3f}" if elb is not None else "n/a"
            stab_str = f" tilt={summary['max_tilt_deg']:.1f}deg wxy={tw_s} elb={elb_s}"
        if mode == "compare":
            nse32 = f"{summary['nse_at_32']:.3f}" if summary.get("nse_at_32") is not None else "n/a"
            vel_str = (
                f" real_v={summary['real_lin_vel_rmse']:.3f} wm_v={summary['wm_lin_vel_rmse']:.3f}"
                if "wm_lin_vel_rmse" in summary
                else ""
            )
            print(
                f"  WM[{mode}:{action_mode} H={reanchor_steps}] {stem:24s} steps={summary['steps']:4d} "
                f"nse_mean={summary['mean_nse']:.3f} nse@32={nse32} "
                f"xy_err={summary['mean_xy_err_m']:.3f}m (end {summary['final_xy_err_m']:.3f}m) "
                f"j_rmse={summary['mean_joint_rmse_rad']:.3f}rad dhat_max={summary['wm_term_prob_max']:.3f}{vel_str}{stab_str} "
                f"-> {mp4_path}",
                flush=True,
            )
        else:
            vel_str = (
                f" wm_lin_rmse={summary['wm_lin_vel_rmse']:.3f} wm_yaw_rmse={summary['wm_yaw_vel_rmse']:.3f}"
                if "wm_lin_vel_rmse" in summary
                else ""
            )
            print(
                f"  WM[pure] {stem:24s} steps={summary['steps']:4d} "
                f"min_z={summary['min_imag_pelvis_z']:.3f}m dhat_max={summary['wm_term_prob_max']:.3f}{vel_str}{stab_str} "
                f"-> {mp4_path}",
                flush=True,
            )
    return summaries


if __name__ == "__main__":
    tyro.cli(main)
