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

Supports discrete 17-D ``footstep_walk=True`` (scripted/custom/random stepping-stone sequences,
with ground target ``u_1``/``u_2`` footprint overlays and optional live push; default training
horizon is ``H = 36`` / 0.72 s), V2 ``free_walk=True`` (pure 3D velocity schedules, no synthesizer,
optional live push), V1 ``omni_walk=True`` (velocity schedules), and legacy ``omni_walk=False``
clip-mimic checkpoints (LAFAN1 / Bones-SEED clips), detected automatically from ``ckpt["config"]``.

Examples:
  # Footstep-walk: Real sim (solid) vs 36-step re-anchored 170-D World Model imagination (blue ghost)
  MUJOCO_GL=egl uv run python scripts/render_imagination.py \\
      --ckpt logs/footstep_walk_v2_2gpu/ckpt_0060000.pt \\
      --out logs/videos/footstep_walk_v2_wm --tag fs_v2_h36 --reanchor-steps 36 --seconds 8

  # Footstep-walk: Pure World Model imagination (zero physics env, runs on GPU or --device cpu)
  MUJOCO_GL=egl uv run python scripts/render_imagination.py \\
      --ckpt logs/footstep_walk_v2_2gpu/ckpt_0060000.pt \\
      --mode pure --out logs/videos/footstep_walk_v2_wm_pure --tag fs_v2_pure --seconds 8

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
from supermimic.data.vel_synthesizer import (
    VelocityMotionSynthesizerTorch,
    build_omni_index,
    build_symmetric_stand_ref71,
)
from supermimic.deploy.export import constants_from_mjlab
from supermimic.deploy.waist_coupling import env_args as coupling_args
from supermimic.deploy.waist_coupling import resolve_coupling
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
    footstep_walk = bool(
        cfg.get("footstep_walk", False) or pol_cfg.get("footstep_walk", False) or env_cfg.get("footstep_walk", False)
    )
    free_walk = (not footstep_walk) and bool(
        cfg.get("free_walk", False) or pol_cfg.get("free_walk", False) or env_cfg.get("free_walk", False)
    )
    omni_walk = (not footstep_walk) and (not free_walk) and bool(
        cfg.get("omni_walk", False) or pol_cfg.get("omni_walk", False) or env_cfg.get("omni_walk", False)
    )
    lock_waist = bool(env_cfg.get("lock_waist", False))

    valid_pfields = {f.name for f in dataclasses.fields(PolicyCfg)}
    if "footstep_walk" in valid_pfields and footstep_walk and "footstep_walk" not in pol_cfg:
        pol_cfg["footstep_walk"] = True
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
    elbow_cap = float(env_cfg.get("elbow_soft_upper", 1.30)) if (free_walk or footstep_walk) else None
    if elbow_cap is not None:
        soft_full[18, 1] = min(float(soft_full[18, 1].item()), elbow_cap)
        soft_full[25, 1] = min(float(soft_full[25, 1].item()), elbow_cap)
    fk = G1Kinematics(load_g1_model(), device=device)
    heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft_full, q0_full)
    wm = WorldModel(wm_cfg, heads, device)
    wm.load_state_dict(ck["wm"])
    wm.eval()

    obs_history = int(
        pol_cfg.get("history", env_cfg.get("obs_history", 15 if (omni_walk or free_walk or footstep_walk) else 10))
    )
    imag_horizon = int(cfg.get("policy_trainer", {}).get("horizon", 36 if footstep_walk else 32))
    meta = {
        "iteration": int(ck.get("iteration", -1)),
        "num_updates": int(ck.get("num_updates", -1)),
        "omni_walk": omni_walk,
        "free_walk": free_walk,
        "footstep_walk": footstep_walk,
        "imag_horizon": imag_horizon,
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
    push_step = max(0, round(push_time_s / SIM_DT))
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


# ------------------------------------------------------------------ Footstep-Walk (17-D g_step) Profiles & Rollouts

FS_DEFAULT_PROFILES: tuple[str, ...] = ("standby", "fwd", "bwd", "side_L", "turn_L", "compound")
FS_NOMINAL_WIDTH = 0.24
FS_DS_DWELL_MIN_S = 0.15
FS_SOLE_HALF_SIZE = np.array([0.08, 0.035, 0.003], dtype=np.float64)
FS_TOE_HALF_SIZE = np.array([0.012, 0.036, 0.0045], dtype=np.float64)


def _fs_wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def _fs_local_to_world(local_p: np.ndarray, dpsi: float, ref_p: np.ndarray, ref_psi: float) -> tuple[np.ndarray, float]:
    c, s = math.cos(ref_psi), math.sin(ref_psi)
    wx = float(ref_p[0]) + c * float(local_p[0]) - s * float(local_p[1])
    wy = float(ref_p[1]) + s * float(local_p[0]) + c * float(local_p[1])
    wz = float(ref_p[2]) + float(local_p[2])
    return np.array([wx, wy, wz], dtype=np.float64), _fs_wrap_pi(ref_psi + dpsi)


def _fs_turn_rel(swing_foot: int, dpsi: float, width: float = FS_NOMINAL_WIDTH) -> tuple[float, float]:
    sign = 1.0 if swing_foot == 0 else -1.0
    hw = 0.5 * width
    return float(-sign * hw * math.sin(dpsi)), float(sign * hw * (1.0 + math.cos(dpsi)))


def _fs_alt_specs(
    n_steps: int,
    dx: float,
    dpsi: float = 0.0,
    *,
    first_foot: int = 0,
    step_duration: float = 0.42,
    ds_duration: float = 0.05,
    close_stop: bool = True,
) -> list[dict]:
    specs: list[dict] = []
    ft = int(first_foot)
    for _ in range(max(0, int(n_steps))):
        tx, ty = _fs_turn_rel(ft, dpsi)
        specs.append({
            "foot": ft,
            "dx": float(dx + tx),
            "dy": float(ty),
            "dz": 0.0,
            "dpsi": float(dpsi),
            "step_duration": float(step_duration),
            "ds_duration": float(ds_duration),
            "is_stop": False,
        })
        ft = 1 - ft
    if close_stop:
        sign = 1.0 if ft == 0 else -1.0
        specs.append({
            "foot": ft,
            "dx": 0.0,
            "dy": float(sign * FS_NOMINAL_WIDTH),
            "dz": 0.0,
            "dpsi": 0.0,
            "step_duration": float(step_duration),
            "ds_duration": 0.25,
            "is_stop": True,
        })
    return specs


def _fs_lat_specs(
    n_pairs: int,
    direction: int,
    *,
    outward_y: float = 0.34,
    close_y: float = 0.22,
    step_duration: float = 0.44,
    ds_duration: float = 0.05,
    close_stop: bool = True,
) -> list[dict]:
    lead = 0 if direction > 0 else 1
    trail = 1 - lead
    s_lead = 1.0 if lead == 0 else -1.0
    specs: list[dict] = []
    for k in range(max(1, int(n_pairs))):
        specs.append({
            "foot": lead,
            "dx": 0.0,
            "dy": float(s_lead * outward_y),
            "dz": 0.0,
            "dpsi": 0.0,
            "step_duration": float(step_duration),
            "ds_duration": float(ds_duration),
            "is_stop": False,
        })
        is_last = close_stop and (k == n_pairs - 1)
        specs.append({
            "foot": trail,
            "dx": 0.0,
            "dy": float(-s_lead * (FS_NOMINAL_WIDTH if is_last else close_y)),
            "dz": 0.0,
            "dpsi": 0.0,
            "step_duration": float(step_duration),
            "ds_duration": 0.25 if is_last else float(ds_duration),
            "is_stop": bool(is_last),
        })
    return specs


def _parse_foot_tok(tok: object) -> int:
    if isinstance(tok, (int, np.integer)) and int(tok) in (0, 1):
        return int(tok)
    s = str(tok).strip().lower()
    if s in ("l", "left", "0"):
        return 0
    if s in ("r", "right", "1"):
        return 1
    raise ValueError(f"Invalid foot token {tok!r}; expected L/R, left/right, or 0/1")


def parse_footstep_schedule_file(path: Path) -> dict:
    """Parse ``.json`` (rel_queue / world_queue) or plain text ``L|R dx dy dz dpsi T_1 [T_DS [stop]]``."""
    txt = path.read_text().strip()
    if not txt:
        raise ValueError(f"Empty footstep file: {path}")
    if path.suffix.lower() == ".json" or txt.startswith(("{", "[")):
        data = json.loads(txt)
        if isinstance(data, list):
            if not data:
                raise ValueError(f"Empty step list in {path}")
            is_world = ("pos" in data[0]) or ("x" in data[0])
            data = {"kind": "world_queue" if is_world else "rel_queue", "steps": data}
        kind = str(data.get("kind", "rel_queue")).strip().lower()
        steps_in = data.get("steps", [])
        if kind not in ("rel_queue", "world_queue") or not steps_in:
            raise ValueError(f"render_imagination footstep_file supports non-empty rel_queue/world_queue, got kind={kind!r}")
        steps = []
        for s in steps_in:
            ft = _parse_foot_tok(s["foot"])
            if kind == "world_queue":
                p = s["pos"] if "pos" in s else [s["x"], s["y"], s.get("z", 0.0)]
                steps.append({
                    "foot": ft,
                    "pos": [float(p[0]), float(p[1]), float(p[2] if len(p) > 2 else 0.0)],
                    "yaw": float(s.get("yaw", 0.0)),
                    "step_duration": float(s.get("step_duration", 0.42)),
                    "ds_duration": float(s.get("ds_duration", 0.05)),
                    "is_stop": bool(s.get("is_stop", False)),
                })
            else:
                def_y = FS_NOMINAL_WIDTH if ft == 0 else -FS_NOMINAL_WIDTH
                steps.append({
                    "foot": ft,
                    "dx": float(s.get("dx", 0.0)),
                    "dy": float(s.get("dy", def_y)),
                    "dz": float(s.get("dz", 0.0)),
                    "dpsi": float(s.get("dpsi", 0.0)),
                    "step_duration": float(s.get("step_duration", 0.42)),
                    "ds_duration": float(s.get("ds_duration", 0.05)),
                    "is_stop": bool(s.get("is_stop", False)),
                })
        return {"kind": kind, "steps": steps, "init_dwell_s": float(data.get("init_dwell_s", 0.20))}

    steps = []
    for lineno, raw_ln in enumerate(txt.splitlines(), 1):
        ln = raw_ln.split("#", 1)[0].strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 6:
            raise ValueError(f"{path}:{lineno}: expected 'L|R dx dy dz dpsi T_1 [T_DS [stop]]', got {raw_ln!r}")
        steps.append({
            "foot": _parse_foot_tok(parts[0]),
            "dx": float(parts[1]),
            "dy": float(parts[2]),
            "dz": float(parts[3]),
            "dpsi": float(parts[4]),
            "step_duration": float(parts[5]),
            "ds_duration": float(parts[6]) if len(parts) >= 7 else 0.05,
            "is_stop": parts[7].lower() in ("1", "true", "stop", "yes") if len(parts) >= 8 else False,
        })
    if not steps:
        raise ValueError(f"No valid footstep rows in {path}")
    return {"kind": "rel_queue", "steps": steps, "init_dwell_s": 0.20}


def default_footstep_profiles(duration_s: float) -> dict[str, dict]:
    """Standard discrete footstep profiles (default 6 mirror ``default_vel_schedules`` + extra presets)."""
    n_fwd = max(4, int(max(0.0, duration_s - 1.6) // 0.47))
    n_bwd = max(4, int(max(0.0, duration_s - 1.6) // 0.49))
    n_lat = max(2, int(max(0.0, duration_s - 1.6) // 0.98))
    n_turn = max(4, int(max(0.0, duration_s - 1.6) // 0.49))

    comp_steps = (
        _fs_alt_specs(4, dx=0.25, dpsi=0.0, first_foot=0, step_duration=0.42, close_stop=False)
        + _fs_alt_specs(4, dx=0.20, dpsi=-0.18, first_foot=0, step_duration=0.44, close_stop=False)
        + _fs_lat_specs(2, direction=1, step_duration=0.44, close_stop=True)
    )
    seq_steps = (
        _fs_alt_specs(4, dx=0.25, dpsi=0.0, first_foot=0, step_duration=0.42, close_stop=False)
        + _fs_alt_specs(4, dx=0.22, dpsi=0.18, first_foot=0, step_duration=0.44, close_stop=False)
        + _fs_lat_specs(2, direction=1, step_duration=0.44, close_stop=False)
        + _fs_alt_specs(4, dx=0.0, dpsi=-0.18, first_foot=0, step_duration=0.44, close_stop=False)
        + _fs_alt_specs(4, dx=-0.15, dpsi=0.0, first_foot=0, step_duration=0.44, close_stop=True)
    )
    return {
        "standby": {"kind": "standby", "init_dwell_s": 0.0},
        "fwd": {"kind": "rel_queue", "steps": _fs_alt_specs(n_fwd, dx=0.26, step_duration=0.42), "init_dwell_s": 0.20},
        "bwd": {"kind": "rel_queue", "steps": _fs_alt_specs(n_bwd, dx=-0.16, step_duration=0.44), "init_dwell_s": 0.20},
        "side_L": {"kind": "rel_queue", "steps": _fs_lat_specs(n_lat, direction=1, step_duration=0.44), "init_dwell_s": 0.20},
        "side_R": {"kind": "rel_queue", "steps": _fs_lat_specs(n_lat, direction=-1, step_duration=0.44), "init_dwell_s": 0.20},
        "turn_L": {"kind": "rel_queue", "steps": _fs_alt_specs(n_turn, dx=0.0, dpsi=0.18, step_duration=0.44), "init_dwell_s": 0.20},
        "turn_R": {"kind": "rel_queue", "steps": _fs_alt_specs(n_turn, dx=0.0, dpsi=-0.18, step_duration=0.44), "init_dwell_s": 0.20},
        "compound": {"kind": "rel_queue", "steps": comp_steps, "init_dwell_s": 0.20},
        "sequence": {"kind": "rel_queue", "steps": seq_steps, "init_dwell_s": 0.40},
        "random": {"kind": "random", "init_dwell_s": 0.0},
    }


def _resolve_footstep_profiles(
    duration_s: float,
    profiles: list[str] | None,
    footstep_file: Path | None,
) -> dict[str, dict]:
    if footstep_file is not None:
        if not footstep_file.exists():
            raise FileNotFoundError(f"footstep_file not found: {footstep_file}")
        return {footstep_file.stem: parse_footstep_schedule_file(footstep_file)}
    all_p = default_footstep_profiles(duration_s)
    if not profiles:
        return {k: all_p[k] for k in FS_DEFAULT_PROFILES}
    if "all" in profiles:
        return all_p
    unknown = [p for p in profiles if p not in all_p]
    if unknown:
        raise ValueError(f"Unknown footstep profiles {unknown}; valid: {list(all_p)} or 'all'")
    return {p: all_p[p] for p in profiles}


def _build_scripted_fs_timeline(
    spec: dict,
    p_l0: np.ndarray,
    psi_l0: float,
    p_r0: np.ndarray,
    psi_r0: float,
    max_steps: int,
    *,
    step_scale: float = 1.0,
) -> tuple[dict[str, np.ndarray], list[tuple[int, np.ndarray, float]]]:
    """Pre-roll a deterministic world-frame target timeline of length ``max_steps + 1`` for one profile."""
    T1 = max_steps + 1
    mode = np.full((T1,), 2, dtype=np.int64)
    p0_w = np.zeros((T1, 3), dtype=np.float32)
    psi0_w = np.zeros((T1,), dtype=np.float32)
    p1_w = np.zeros((T1, 3), dtype=np.float32)
    psi1_w = np.zeros((T1,), dtype=np.float32)
    phi = np.ones((T1,), dtype=np.float32)
    t_rem = np.zeros((T1,), dtype=np.float32)
    p2_w = np.zeros((T1, 3), dtype=np.float32)
    psi2_w = np.zeros((T1,), dtype=np.float32)
    stop_flag_2 = np.ones((T1,), dtype=np.float32)
    t2_dur = np.full((T1,), 0.42, dtype=np.float32)
    step_idx_arr = np.full((T1,), -1, dtype=np.int64)

    cur_l = np.array([float(p_l0[0]), float(p_l0[1]), 0.0], dtype=np.float64)
    cur_r = np.array([float(p_r0[0]), float(p_r0[1]), 0.0], dtype=np.float64)
    cur_psi_l = float(psi_l0)
    cur_psi_r = float(psi_r0)

    def _fill_ds(t: int, pl: np.ndarray, psil: float, pr: np.ndarray, psir: float) -> None:
        mode[t] = 2
        p0_w[t] = pl
        psi0_w[t] = psil
        p1_w[t] = pr
        psi1_w[t] = psir
        phi[t] = 1.0
        t_rem[t] = 0.0
        p2_ds, _ = _fs_local_to_world(np.array([0.0, FS_NOMINAL_WIDTH, 0.0]), 0.0, pr, psir)
        p2_w[t] = p2_ds
        psi2_w[t] = psir
        stop_flag_2[t] = 1.0

    kind = str(spec["kind"])
    if kind == "standby":
        for t in range(T1):
            _fill_ds(t, cur_l, cur_psi_l, cur_r, cur_psi_r)
        return {
            "mode": mode, "p0_w": p0_w, "psi0_w": psi0_w, "p1_w": p1_w, "psi1_w": psi1_w,
            "phi": phi, "t_rem": t_rem, "p2_w": p2_w, "psi2_w": psi2_w,
            "stop_flag_2": stop_flag_2, "t2_dur": t2_dur, "step_idx": step_idx_arr,
        }, []

    # Materialize world steps
    from supermimic.planner.types import (
        G1_MAX_DPSI_INWARD,
        G1_MAX_DPSI_OUTWARD,
        G1_MAX_DX_BWD,
        G1_MAX_DX_FWD,
        G1_MAX_LATERAL_Y,
        G1_MIN_ANTI_CROSSOVER_Y,
        G1_STEP_T_MAX,
        G1_STEP_T_MIN,
        MODE_LEFT_SWING,
        MODE_RIGHT_SWING,
        clamp_u1_local_np,
        world_to_local_pose_np,
    )

    world_steps: list[dict] = []
    sc = float(np.clip(step_scale, 0.2, 1.25))
    min_y = max(0.16, G1_MIN_ANTI_CROSSOVER_Y + 0.02)
    tmp_l, tmp_psi_l = cur_l.copy(), cur_psi_l
    tmp_r, tmp_psi_r = cur_r.copy(), cur_psi_r
    for s in spec["steps"]:
        ft = int(s["foot"])
        t_sw = float(np.clip(float(s.get("step_duration", 0.42)), G1_STEP_T_MIN, G1_STEP_T_MAX))
        t_ds = float(max(0.0, float(s.get("ds_duration", 0.05))))
        is_stop = bool(s.get("is_stop", False))
        if kind == "world_queue":
            pw = np.asarray(s["pos"], dtype=np.float64).copy()
            psiw = _fs_wrap_pi(float(s["yaw"]))
        else:
            p_st, psi_st = (tmp_r, tmp_psi_r) if ft == 0 else (tmp_l, tmp_psi_l)
            sign = 1.0 if ft == 0 else -1.0
            eff_sc = 1.0 if is_stop else sc
            dz = float(s.get("dz", 0.0))
            dx_s = float(np.clip(float(s["dx"]) * eff_sc, -G1_MAX_DX_BWD, G1_MAX_DX_FWD))
            dpsi_s = sign * float(np.clip(sign * float(s["dpsi"]) * eff_sc, -G1_MAX_DPSI_INWARD, G1_MAX_DPSI_OUTWARD))
            extra_y = abs(float(s["dy"])) - FS_NOMINAL_WIDTH
            abs_y = float(np.clip(FS_NOMINAL_WIDTH + extra_y * eff_sc, min_y, G1_MAX_LATERAL_Y))
            dy_s = sign * abs_y
            pw_pre, psiw_pre = _fs_local_to_world(np.array([dx_s, dy_s, dz]), dpsi_s, p_st, psi_st)
            rev_p, _ = world_to_local_pose_np(p_st, psi_st, pw_pre, psiw_pre)
            if (-sign * rev_p[1]) < (G1_MIN_ANTI_CROSSOVER_Y + 0.01):
                dpsi_s = sign * float(np.clip(sign * dpsi_s, -G1_MAX_DPSI_INWARD, min(0.32, G1_MAX_DPSI_OUTWARD)))
                dy_s = sign * max(abs_y, FS_NOMINAL_WIDTH)
            sw_mode = MODE_LEFT_SWING if ft == 0 else MODE_RIGHT_SWING
            loc_c, dpsi_s = clamp_u1_local_np(sw_mode, np.array([dx_s, dy_s, dz], dtype=np.float64), dpsi_s)
            pw, psiw = _fs_local_to_world(loc_c, dpsi_s, p_st, psi_st)
            pw[2] = dz
        world_steps.append({"foot": ft, "pos": pw, "yaw": psiw, "t1": t_sw, "t_ds": t_ds, "is_stop": is_stop})
        if ft == 0:
            tmp_l, tmp_psi_l = pw.copy(), psiw
        else:
            tmp_r, tmp_psi_r = pw.copy(), psiw

    dwell = max(0, round(float(spec.get("init_dwell_s", 0.20)) / SIM_DT))
    q_idx = 0
    phi_cur = 0.0
    ds_rem = 0.0
    for t in range(T1):
        if t < dwell or q_idx >= len(world_steps):
            _fill_ds(t, cur_l, cur_psi_l, cur_r, cur_psi_r)
            continue
        s1 = world_steps[q_idx]
        ft = s1["foot"]
        if ds_rem > 1e-6:
            # Active DS dwell (T_DS >= FS_DS_DWELL_MIN_S): emit canonical MODE_DS_STOP
            # (never OOD swing mode in {0, 1} with phi=1.0, t_rem=0.0).
            _fill_ds(t, cur_l, cur_psi_l, cur_r, cur_psi_r)
            ds_rem = max(0.0, ds_rem - SIM_DT)
            if ds_rem <= 1e-6:
                q_idx = len(world_steps) if s1["is_stop"] else (q_idx + 1)
                phi_cur = 0.0
            continue
        p_st, psi_st = (cur_r, cur_psi_r) if ft == 0 else (cur_l, cur_psi_l)
        mode[t] = 0 if ft == 0 else 1
        p0_w[t] = p_st
        psi0_w[t] = psi_st
        p1_w[t] = s1["pos"]
        psi1_w[t] = s1["yaw"]
        phi_c = float(np.clip(phi_cur, 0.0, 1.0))
        phi[t] = phi_c
        t_rem[t] = (1.0 - phi_c) * s1["t1"]
        step_idx_arr[t] = q_idx
        if q_idx + 1 < len(world_steps) and not s1["is_stop"]:
            s2 = world_steps[q_idx + 1]
            p2_w[t] = s2["pos"]
            psi2_w[t] = s2["yaw"]
            stop_flag_2[t] = 1.0 if s2["is_stop"] else 0.0
            t2_dur[t] = s2["t1"]
        else:
            sign2 = -1.0 if ft == 0 else 1.0
            p2_c, _ = _fs_local_to_world(np.array([0.0, sign2 * FS_NOMINAL_WIDTH, 0.0]), 0.0, s1["pos"], s1["yaw"])
            p2_w[t] = p2_c
            psi2_w[t] = s1["yaw"]
            stop_flag_2[t] = 1.0
            t2_dur[t] = s1["t1"]

        phi_nxt = phi_cur + SIM_DT / s1["t1"]
        if phi_nxt >= 1.0 - 1e-9:
            if ft == 0:
                cur_l, cur_psi_l = s1["pos"].copy(), s1["yaw"]
            else:
                cur_r, cur_psi_r = s1["pos"].copy(), s1["yaw"]
            if s1["t_ds"] >= FS_DS_DWELL_MIN_S:
                ds_rem = float(s1["t_ds"])
                phi_cur = 1.0
            else:
                q_idx = len(world_steps) if s1["is_stop"] else (q_idx + 1)
                phi_cur = 0.0
        else:
            phi_cur = phi_nxt

    trail = [(ws["foot"], ws["pos"].copy(), float(ws["yaw"])) for ws in world_steps]
    return {
        "mode": mode, "p0_w": p0_w, "psi0_w": psi0_w, "p1_w": p1_w, "psi1_w": psi1_w,
        "phi": phi, "t_rem": t_rem, "p2_w": p2_w, "psi2_w": psi2_w,
        "stop_flag_2": stop_flag_2, "t2_dur": t2_dur, "step_idx": step_idx_arr,
    }, trail


def _compute_fs_td_errors(
    sole_l: np.ndarray,
    yaw_l: np.ndarray,
    sole_r: np.ndarray,
    yaw_r: np.ndarray,
    modes: np.ndarray,
    phis: np.ndarray,
    u1_w: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Compute world-frame touchdown XY [m] and yaw [deg] errors across completed swing steps."""
    xy_errs: list[float] = []
    yaw_errs: list[float] = []
    for t in range(1, len(modes)):
        pm, cm = int(modes[t - 1]), int(modes[t])
        if pm in (0, 1) and (cm != pm or float(phis[t]) < float(phis[t - 1]) - 0.25):
            p_sw = sole_l[t] if pm == 0 else sole_r[t]
            y_sw = float(yaw_l[t] if pm == 0 else yaw_r[t])
            tgt = u1_w[t - 1]
            xy_errs.append(float(math.hypot(float(p_sw[0]) - float(tgt[0]), float(p_sw[1]) - float(tgt[1]))))
            yaw_errs.append(float(math.degrees(abs(_fs_wrap_pi(y_sw - float(tgt[3]))))))
    return xy_errs, yaw_errs


@torch.no_grad()
def rollout_footstep_compare(
    wm: WorldModel,
    policy: Policy,
    cfg: dict,
    meta: dict,
    prof_specs: dict[str, dict],
    max_steps: int,
    *,
    action_mode: Literal["closed_loop", "open_loop"],
    reanchor_steps: int,
    rough_flat: bool,
    mu_left: float | None,
    mu_right: float | None,
    device: str,
    seed: int,
    step_scale: float = 1.0,
    lock_waist: bool | None = None,
    lock_waist_refs: str | None = None,
    push_time_s: float | None = None,
    push_speed: float = 1.0,
    push_angle_deg: float = 90.0,
) -> list[dict]:
    """Real sim vs closed/open-loop 170-D WM imagination for ``footstep_walk=True`` (17-D ``g_step``)."""
    from supermimic.envs import make_default_footstep_walk_reward_cfg
    from supermimic.envs.footstep_sampler import (
        FootstepStepTargets,
        build_footstep_goal_tensor,
        fk_sole_centers_and_yaw,
    )

    push_spec = _parse_push_spec(push_time_s, push_speed, push_angle_deg)
    names = list(prof_specs.keys())
    specs_list = [prof_specs[k] for k in names]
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
        footstep_walk=True,
        free_push_enabled=False,
        rough_flat=rough_flat,
        max_roughness_m=float(env_cfg.get("max_roughness_m", 0.008)),
        elbow_soft_upper=float(env_cfg.get("elbow_soft_upper", 1.30)),
        stand_pelvis_z=stand_z,
        seed=seed,
        extra_command_kwargs={
            "random_heading_reset": False,
            "reset_z_offset": 0.009 if rough_flat else 0.0,
            "ds_spawn_prob": 0.0,
            "initial_step_scale": float(np.clip(step_scale, 0.2, 1.0)),
            "initial_retarget_prob": 0.0,
        },
        **common_kw,
    )
    locked_ids = LOCKED_JOINT_IDS if common_kw["lock_waist"] else ()
    args.footstep_walk_reward_cfg = make_default_footstep_walk_reward_cfg(args, locked_ids)

    env = make_env(args, device=device)
    try:
        robot = env.scene["robot"]
        cmd = env.command_manager.get_term("motion")
        obs, _ = env.reset()
        sio = StateIO(env)
        ctx = SimContext(env, FOOT_GEOM_REGEX, "torso_link", omni_walk=True)
        q0_full, _ = full_joint_constants(robot)

        s_real = sio.read()
        xi_real = ctx.read()
        xi_wm = _apply_xi_overrides(xi_real, True, mu_left, mu_right)

        # Build per-env scripted timelines from grounded initial sole poses (except 'random' which follows cmd.plan)
        pl0, yl0, pr0, yr0 = fk_sole_centers_and_yaw(s_real, wm.heads.fk)
        timelines: list[dict[str, np.ndarray] | None] = []
        trails: list[list[tuple[int, np.ndarray, float]]] = []
        for i, sp in enumerate(specs_list):
            if sp["kind"] == "random":
                timelines.append(None)
                trails.append([])
            else:
                tl, tr = _build_scripted_fs_timeline(
                    sp,
                    pl0[i].cpu().numpy(),
                    float(yl0[i].item()),
                    pr0[i].cpu().numpy(),
                    float(yr0[i].item()),
                    max_steps,
                    step_scale=step_scale,
                )
                timelines.append(tl)
                trails.append(tr)

        def _targets_at(t: int) -> tuple[FootstepStepTargets, np.ndarray]:
            cmd_st = cmd.current_step_targets()
            m_t = cmd_st.mode.clone()
            p0_t = cmd_st.p0_w.clone()
            psi0_t = cmd_st.psi0_w.clone()
            p1_t = cmd_st.p1_w.clone()
            psi1_t = cmd_st.psi1_w.clone()
            phi_t = cmd_st.phi.clone()
            trem_t = cmd_st.t_rem.clone()
            p2_t = cmd_st.p2_w.clone()
            psi2_t = cmd_st.psi2_w.clone()
            sf2_t = cmd_st.stop_flag_2.clone()
            t2_t = cmd_st.t2_dur.clone()
            sidx = np.full((n,), -1, dtype=np.int64)
            for i, tl in enumerate(timelines):
                if tl is None:
                    continue
                tt = min(t, len(tl["mode"]) - 1)
                m_t[i] = int(tl["mode"][tt])
                p0_t[i] = torch.as_tensor(tl["p0_w"][tt], device=device)
                psi0_t[i] = float(tl["psi0_w"][tt])
                p1_t[i] = torch.as_tensor(tl["p1_w"][tt], device=device)
                psi1_t[i] = float(tl["psi1_w"][tt])
                phi_t[i] = float(tl["phi"][tt])
                trem_t[i] = float(tl["t_rem"][tt])
                p2_t[i] = torch.as_tensor(tl["p2_w"][tt], device=device)
                psi2_t[i] = float(tl["psi2_w"][tt])
                sf2_t[i] = float(tl["stop_flag_2"][tt])
                t2_t[i] = float(tl["t2_dur"][tt])
                sidx[i] = int(tl["step_idx"][tt])
            return FootstepStepTargets(m_t, p0_t, psi0_t, p1_t, psi1_t, phi_t, trem_t, p2_t, psi2_t, sf2_t, t2_t), sidx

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

        st0, sidx0 = _targets_at(0)
        rt0, rw0, re0 = _state_stability_metrics(wm, s_real)
        it0, iw0, ie0 = _state_stability_metrics(wm, s_imag)
        robot_q: list[torch.Tensor] = [s_real[:, :36].cpu()]
        imag_q: list[torch.Tensor] = [s_imag[:, :36].cpu()]
        nse_log: list[torch.Tensor] = [torch.zeros(n)]
        dhat_log: list[torch.Tensor] = [torch.zeros(n)]
        real_tilt_log: list[torch.Tensor] = [rt0.cpu()]
        real_wxy_log: list[torch.Tensor] = [rw0.cpu()]
        real_elbow_log: list[torch.Tensor] = [re0.cpu()]
        imag_tilt_log: list[torch.Tensor] = [it0.cpu()]
        imag_wxy_log: list[torch.Tensor] = [iw0.cpu()]
        imag_elbow_log: list[torch.Tensor] = [ie0.cpu()]
        mode_log: list[np.ndarray] = [st0.mode.cpu().numpy()]
        phi_log: list[np.ndarray] = [st0.phi.cpu().numpy()]
        u1_log: list[np.ndarray] = [np.concatenate([st0.p1_w.cpu().numpy(), st0.psi1_w.cpu().numpy()[:, None]], axis=-1)]
        u2_log: list[np.ndarray] = [np.concatenate([st0.p2_w.cpu().numpy(), st0.psi2_w.cpu().numpy()[:, None]], axis=-1)]
        sidx_log: list[np.ndarray] = [sidx0]
        r_pl_log: list[np.ndarray] = [pl0.cpu().numpy()]
        r_yl_log: list[np.ndarray] = [yl0.cpu().numpy()]
        r_pr_log: list[np.ndarray] = [pr0.cpu().numpy()]
        r_yr_log: list[np.ndarray] = [yr0.cpu().numpy()]
        i_pl_log: list[np.ndarray] = [pl0.cpu().numpy()]
        i_yl_log: list[np.ndarray] = [yl0.cpu().numpy()]
        i_pr_log: list[np.ndarray] = [pr0.cpu().numpy()]
        i_yr_log: list[np.ndarray] = [yr0.cpu().numpy()]
        reanchor_steps_log: list[int] = []

        for st in range(max_steps):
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

            st_t, _sidx_t = _targets_at(st)
            g_real = build_footstep_goal_tensor(s_real, st_t, wm.heads.fk)
            # Leave cmd.forced_g_step unset when any profile is 'random' so FootstepWalkCommand._update_command advances cmd.plan.
            if all(tl is not None for tl in timelines):
                cmd.forced_g_step = g_real

            a_real = policy(obs["policy"], g_real)
            if action_mode == "closed_loop":
                obs_imag_flat = flatten_history_term_major(torch.stack(hist_imag, 0))
                g_imag = build_footstep_goal_tensor(s_imag, st_t, wm.heads.fk)
                a_imag = policy(obs_imag_flat, g_imag)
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
            rpl, ryl, rpr, ryr = fk_sole_centers_and_yaw(s_real, wm.heads.fk)
            ipl, iyl, ipr, iyr = fk_sole_centers_and_yaw(s_imag, wm.heads.fk)
            st_nxt, sidx_nxt = _targets_at(st + 1)

            robot_q.append(s_real[:, :36].cpu())
            imag_q.append(s_imag[:, :36].cpu())
            nse_log.append(nse.cpu())
            dhat_log.append(dhat.cpu())
            real_tilt_log.append(rt.cpu())
            real_wxy_log.append(rw.cpu())
            real_elbow_log.append(re.cpu())
            imag_tilt_log.append(it.cpu())
            imag_wxy_log.append(iw.cpu())
            imag_elbow_log.append(ie.cpu())
            mode_log.append(st_nxt.mode.cpu().numpy())
            phi_log.append(st_nxt.phi.cpu().numpy())
            u1_log.append(np.concatenate([st_nxt.p1_w.cpu().numpy(), st_nxt.psi1_w.cpu().numpy()[:, None]], axis=-1))
            u2_log.append(np.concatenate([st_nxt.p2_w.cpu().numpy(), st_nxt.psi2_w.cpu().numpy()[:, None]], axis=-1))
            sidx_log.append(sidx_nxt)
            r_pl_log.append(rpl.cpu().numpy())
            r_yl_log.append(ryl.cpu().numpy())
            r_pr_log.append(rpr.cpu().numpy())
            r_yr_log.append(ryr.cpu().numpy())
            i_pl_log.append(ipl.cpu().numpy())
            i_yl_log.append(iyl.cpu().numpy())
            i_pr_log.append(ipr.cpu().numpy())
            i_yr_log.append(iyr.cpu().numpy())

            active &= ~done
            if not active.any():
                break

        robot_q_t = torch.stack(robot_q, 1)
        imag_q_t = torch.stack(imag_q, 1)
        nse_t = torch.stack(nse_log, 1)
        dhat_t = torch.stack(dhat_log, 1)
        real_tilt_t = torch.stack(real_tilt_log, 1)
        real_wxy_t = torch.stack(real_wxy_log, 1)
        real_elbow_t = torch.stack(real_elbow_log, 1)
        imag_tilt_t = torch.stack(imag_tilt_log, 1)
        imag_wxy_t = torch.stack(imag_wxy_log, 1)
        imag_elbow_t = torch.stack(imag_elbow_log, 1)
        mode_arr = np.stack(mode_log, axis=1)
        phi_arr = np.stack(phi_log, axis=1)
        u1_arr = np.stack(u1_log, axis=1)
        u2_arr = np.stack(u2_log, axis=1)
        sidx_arr = np.stack(sidx_log, axis=1)
        r_pl_a, r_yl_a = np.stack(r_pl_log, axis=1), np.stack(r_yl_log, axis=1)
        r_pr_a, r_yr_a = np.stack(r_pr_log, axis=1), np.stack(r_yr_log, axis=1)
        i_pl_a, i_yl_a = np.stack(i_pl_log, axis=1), np.stack(i_yl_log, axis=1)
        i_pr_a, i_yr_a = np.stack(i_pr_log, axis=1), np.stack(i_yr_log, axis=1)

        out = []
        for i, name in enumerate(names):
            L = int(length[i]) + 1
            r_td_xy, r_td_yaw = _compute_fs_td_errors(
                r_pl_a[i, :L], r_yl_a[i, :L], r_pr_a[i, :L], r_yr_a[i, :L],
                mode_arr[i, :L], phi_arr[i, :L], u1_arr[i, :L],
            )
            w_td_xy, w_td_yaw = _compute_fs_td_errors(
                i_pl_a[i, :L], i_yl_a[i, :L], i_pr_a[i, :L], i_yr_a[i, :L],
                mode_arr[i, :L], phi_arr[i, :L], u1_arr[i, :L],
            )
            out.append(
                {
                    "name": name,
                    "robot_q": robot_q_t[i, :L].numpy().astype(np.float64),
                    "imag_q": imag_q_t[i, :L].numpy().astype(np.float64),
                    "ref_q": None,
                    "real_vel": None,
                    "imag_vel": None,
                    "cmd_vel": None,
                    "nse": nse_t[i, :L].numpy().astype(np.float64),
                    "dhat": dhat_t[i, :L].numpy().astype(np.float64),
                    "real_tilt_deg": real_tilt_t[i, :L].numpy().astype(np.float64),
                    "real_torso_wxy_sq": real_wxy_t[i, :L].numpy().astype(np.float64),
                    "real_elbow_max": real_elbow_t[i, :L].numpy().astype(np.float64),
                    "imag_tilt_deg": imag_tilt_t[i, :L].numpy().astype(np.float64),
                    "imag_torso_wxy_sq": imag_wxy_t[i, :L].numpy().astype(np.float64),
                    "imag_elbow_max": imag_elbow_t[i, :L].numpy().astype(np.float64),
                    "fs_markers": {
                        "mode": mode_arr[i, :L],
                        "phi": phi_arr[i, :L],
                        "u1_w": u1_arr[i, :L].astype(np.float64),
                        "u2_w": u2_arr[i, :L].astype(np.float64),
                        "step_idx": sidx_arr[i, :L],
                        "trail": trails[i],
                    },
                    "real_td_xy_errs": r_td_xy,
                    "real_td_yaw_errs": r_td_yaw,
                    "imag_td_xy_errs": w_td_xy,
                    "imag_td_yaw_errs": w_td_yaw,
                    "push": push_spec[3] if push_spec is not None else None,
                    "real_fail_step": int(fail_step[i]),
                    "reanchor_frames": reanchor_steps_log,
                }
            )
        return out
    finally:
        env.close()


@torch.no_grad()
def rollout_footstep_pure(
    wm: WorldModel,
    policy: Policy,
    meta: dict,
    prof_specs: dict[str, dict],
    max_steps: int,
    *,
    mu_left: float | None,
    mu_right: float | None,
    device: str,
    seed: int = 0,
    step_scale: float = 1.0,
    push_time_s: float | None = None,
    push_speed: float = 1.0,
    push_angle_deg: float = 90.0,
) -> list[dict]:
    """Pure 170-D World Model imagination rollout for ``footstep_walk=True`` (zero physics env)."""
    from supermimic.envs.footstep_sampler import (
        FootstepStepTargets,
        build_footstep_goal_tensor,
        fk_sole_centers_and_yaw,
        init_plan_state_from_robot_state,
        rollout_footstep_horizon,
    )

    push_spec = _parse_push_spec(push_time_s, push_speed, push_angle_deg)
    names = list(prof_specs.keys())
    specs_list = [prof_specs[k] for k in names]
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

    pl0, yl0, pr0, yr0 = fk_sole_centers_and_yaw(s_imag, wm.heads.fk)
    timelines: list[dict[str, np.ndarray]] = []
    trails: list[list[tuple[int, np.ndarray, float]]] = []
    for i, sp in enumerate(specs_list):
        if sp["kind"] == "random":
            torch.manual_seed(int(seed) + i)
            plan0 = init_plan_state_from_robot_state(
                s_imag[i : i + 1], wm.heads.fk, step_scale=float(np.clip(step_scale, 0.2, 1.0)), ds_prob=0.10
            )
            ht = rollout_footstep_horizon(
                s_imag[i : i + 1],
                plan0,
                horizon=max_steps,
                dt=SIM_DT,
                fk=wm.heads.fk,
                step_scale=float(np.clip(step_scale, 0.2, 1.0)),
                retarget_prob=0.0,
            )
            timelines.append({
                "mode": ht.mode[:, 0].cpu().numpy(),
                "p0_w": ht.p0_w[:, 0].cpu().numpy(),
                "psi0_w": ht.psi0_w[:, 0].cpu().numpy(),
                "p1_w": ht.p1_w[:, 0].cpu().numpy(),
                "psi1_w": ht.psi1_w[:, 0].cpu().numpy(),
                "phi": ht.phi[:, 0].cpu().numpy(),
                "t_rem": ht.t_rem[:, 0].cpu().numpy(),
                "p2_w": ht.p2_w[:, 0].cpu().numpy(),
                "psi2_w": ht.psi2_w[:, 0].cpu().numpy(),
                "stop_flag_2": ht.stop_flag_2[:, 0].cpu().numpy(),
                "t2_dur": ht.t2_dur[:, 0].cpu().numpy(),
                "step_idx": np.full((max_steps + 1,), -1, dtype=np.int64),
            })
            trails.append([])
        else:
            tl, tr = _build_scripted_fs_timeline(
                sp,
                pl0[i].cpu().numpy(),
                float(yl0[i].item()),
                pr0[i].cpu().numpy(),
                float(yr0[i].item()),
                max_steps,
                step_scale=step_scale,
            )
            timelines.append(tl)
            trails.append(tr)

    # Stack pre-rolled (T+1, n, ...) timelines onto device
    mode_all = torch.as_tensor(np.stack([tl["mode"] for tl in timelines], axis=1), dtype=torch.long, device=device)
    p0_all = torch.as_tensor(np.stack([tl["p0_w"] for tl in timelines], axis=1), dtype=torch.float32, device=device)
    psi0_all = torch.as_tensor(np.stack([tl["psi0_w"] for tl in timelines], axis=1), dtype=torch.float32, device=device)
    p1_all = torch.as_tensor(np.stack([tl["p1_w"] for tl in timelines], axis=1), dtype=torch.float32, device=device)
    psi1_all = torch.as_tensor(np.stack([tl["psi1_w"] for tl in timelines], axis=1), dtype=torch.float32, device=device)
    phi_all = torch.as_tensor(np.stack([tl["phi"] for tl in timelines], axis=1), dtype=torch.float32, device=device)
    trem_all = torch.as_tensor(np.stack([tl["t_rem"] for tl in timelines], axis=1), dtype=torch.float32, device=device)
    p2_all = torch.as_tensor(np.stack([tl["p2_w"] for tl in timelines], axis=1), dtype=torch.float32, device=device)
    psi2_all = torch.as_tensor(np.stack([tl["psi2_w"] for tl in timelines], axis=1), dtype=torch.float32, device=device)
    sf2_all = torch.as_tensor(np.stack([tl["stop_flag_2"] for tl in timelines], axis=1), dtype=torch.float32, device=device)
    t2_all = torch.as_tensor(np.stack([tl["t2_dur"] for tl in timelines], axis=1), dtype=torch.float32, device=device)

    xi_wm = _apply_xi_overrides(_nominal_xi(n, True, device), True, mu_left, mu_right)
    H_obs = meta["obs_history"]
    a_prev = torch.zeros(n, 29, device=device)
    o0 = analytic_observation(s_imag, a_prev, xi_wm, q0_full)
    hist = [o0.clone() for _ in range(H_obs)]

    it0, iw0, ie0 = _state_stability_metrics(wm, s_imag)
    imag_q: list[torch.Tensor] = [s_imag[:, :36].cpu()]
    dhat_log: list[torch.Tensor] = [torch.zeros(n)]
    imag_tilt_log: list[torch.Tensor] = [it0.cpu()]
    imag_wxy_log: list[torch.Tensor] = [iw0.cpu()]
    imag_elbow_log: list[torch.Tensor] = [ie0.cpu()]
    i_pl_log: list[np.ndarray] = [pl0.cpu().numpy()]
    i_yl_log: list[np.ndarray] = [yl0.cpu().numpy()]
    i_pr_log: list[np.ndarray] = [pr0.cpu().numpy()]
    i_yr_log: list[np.ndarray] = [yr0.cpu().numpy()]

    for st in range(max_steps):
        if push_spec is not None and st == push_spec[0]:
            _, dv_x, dv_y, _ = push_spec
            s_imag = s_imag.clone()
            s_imag[:, 36] += dv_x
            s_imag[:, 37] += dv_y

        st_t = FootstepStepTargets(
            mode_all[st], p0_all[st], psi0_all[st], p1_all[st], psi1_all[st],
            phi_all[st], trem_all[st], p2_all[st], psi2_all[st], sf2_all[st], t2_all[st],
        )
        g_imag = build_footstep_goal_tensor(s_imag, st_t, wm.heads.fk)
        obs_flat = flatten_history_term_major(torch.stack(hist, 0))
        a_imag = policy(obs_flat, g_imag)
        s_imag = wm.step(s_imag, a_imag, xi_wm, prev_action=a_prev)
        dhat = _free_walk_wm_dhat(wm, s_imag, stand_z)
        o_imag = analytic_observation(s_imag, a_imag, xi_wm, q0_full)
        hist = hist[1:] + [o_imag]
        a_prev = a_imag

        it, iw, ie = _state_stability_metrics(wm, s_imag)
        ipl, iyl, ipr, iyr = fk_sole_centers_and_yaw(s_imag, wm.heads.fk)
        imag_q.append(s_imag[:, :36].cpu())
        dhat_log.append(dhat.cpu())
        imag_tilt_log.append(it.cpu())
        imag_wxy_log.append(iw.cpu())
        imag_elbow_log.append(ie.cpu())
        i_pl_log.append(ipl.cpu().numpy())
        i_yl_log.append(iyl.cpu().numpy())
        i_pr_log.append(ipr.cpu().numpy())
        i_yr_log.append(iyr.cpu().numpy())

    imag_q_t = torch.stack(imag_q, 1)
    dhat_t = torch.stack(dhat_log, 1)
    imag_tilt_t = torch.stack(imag_tilt_log, 1)
    imag_wxy_t = torch.stack(imag_wxy_log, 1)
    imag_elbow_t = torch.stack(imag_elbow_log, 1)
    i_pl_a, i_yl_a = np.stack(i_pl_log, axis=1), np.stack(i_yl_log, axis=1)
    i_pr_a, i_yr_a = np.stack(i_pr_log, axis=1), np.stack(i_yr_log, axis=1)

    out = []
    for i, name in enumerate(names):
        tl = timelines[i]
        u1_w = np.concatenate([tl["p1_w"], tl["psi1_w"][:, None]], axis=-1).astype(np.float64)
        u2_w = np.concatenate([tl["p2_w"], tl["psi2_w"][:, None]], axis=-1).astype(np.float64)
        w_td_xy, w_td_yaw = _compute_fs_td_errors(
            i_pl_a[i], i_yl_a[i], i_pr_a[i], i_yr_a[i],
            tl["mode"], tl["phi"], u1_w,
        )
        out.append(
            {
                "name": name,
                "robot_q": None,
                "imag_q": imag_q_t[i].numpy().astype(np.float64),
                "ref_q": None,
                "real_vel": None,
                "imag_vel": None,
                "cmd_vel": None,
                "nse": None,
                "dhat": dhat_t[i].numpy().astype(np.float64),
                "real_tilt_deg": None,
                "real_torso_wxy_sq": None,
                "real_elbow_max": None,
                "imag_tilt_deg": imag_tilt_t[i].numpy().astype(np.float64),
                "imag_torso_wxy_sq": imag_wxy_t[i].numpy().astype(np.float64),
                "imag_elbow_max": imag_elbow_t[i].numpy().astype(np.float64),
                "fs_markers": {
                    "mode": tl["mode"],
                    "phi": tl["phi"],
                    "u1_w": u1_w,
                    "u2_w": u2_w,
                    "step_idx": tl["step_idx"],
                    "trail": trails[i],
                },
                "real_td_xy_errs": None,
                "real_td_yaw_errs": None,
                "imag_td_xy_errs": w_td_xy,
                "imag_td_yaw_errs": w_td_yaw,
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


def _add_footprint_marker(
    scn: mujoco.MjvScene,
    pos_xyz: np.ndarray,
    yaw: float,
    rgba: tuple[float, float, float, float],
    *,
    z_offset: float = 0.003,
    with_toe_bar: bool = True,
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    p = np.array([float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2]) + z_offset], dtype=np.float64)
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, FS_SOLE_HALF_SIZE, p, rot, np.asarray(rgba, dtype=np.float32))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1
    if with_toe_bar and scn.ngeom < scn.maxgeom:
        p_toe = np.array([p[0] + 0.068 * c, p[1] + 0.068 * s, p[2] + 0.0015], dtype=np.float64)
        toe_rgba = np.array(
            [min(1.0, rgba[0] * 1.15 + 0.15), min(1.0, rgba[1] * 1.15 + 0.15), min(1.0, rgba[2] * 1.15 + 0.15), min(1.0, rgba[3] + 0.15)],
            dtype=np.float32,
        )
        gt = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(gt, mujoco.mjtGeom.mjGEOM_BOX, FS_TOE_HALF_SIZE, p_toe, rot, toe_rgba)
        gt.category = mujoco.mjtCatBit.mjCAT_DECOR
        scn.ngeom += 1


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
    cam.azimuth, cam.elevation = 135.0, (-22.0 if item.get("fs_markers") is not None else -14.0)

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
                fs_mk = item.get("fs_markers")
                if fs_mk is not None and t < len(fs_mk["mode"]):
                    m_f = int(fs_mk["mode"][t])
                    u1_f = fs_mk["u1_w"][t]
                    u2_f = fs_mk["u2_w"][t]
                    trail = fs_mk.get("trail") or []
                    sidx = int(fs_mk["step_idx"][t]) if "step_idx" in fs_mk else -1
                    if trail and sidx >= 0:
                        for ft_i, tp, ty in trail[sidx + 2 : sidx + 12]:
                            col = (0.15, 0.65, 1.0, 0.20) if ft_i == 0 else (1.0, 0.48, 0.12, 0.20)
                            _add_footprint_marker(scn, tp, ty, col, z_offset=0.0025, with_toe_bar=False)
                    if m_f in (0, 1):
                        u2_col = (1.0, 0.48, 0.12, 0.40) if m_f == 0 else (0.15, 0.65, 1.0, 0.40)
                        _add_footprint_marker(scn, u2_f[:3], float(u2_f[3]), u2_col, z_offset=0.003, with_toe_bar=True)
                    u1_col = (0.15, 0.65, 1.0, 0.80) if m_f == 0 else ((1.0, 0.48, 0.12, 0.80) if m_f == 1 else (0.20, 0.85, 0.35, 0.65))
                    _add_footprint_marker(scn, u1_f[:3], float(u1_f[3]), u1_col, z_offset=0.004, with_toe_bar=True)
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
        "footstep_walk": bool(meta.get("footstep_walk", False)),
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
                **({"nse_at_36": float(nse[36]) if len(nse) > 36 else None} if meta.get("footstep_walk", False) else {}),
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

    if item.get("fs_markers") is not None:
        fs_mk = item["fs_markers"]
        summary["legend"].update({
            "cyan_box": "left_foot_target_u1 (faint=u2/trail)",
            "orange_box": "right_foot_target_u1 (faint=u2/trail)",
            "green_box": "ds_stop_target",
        })
        w_xy = item.get("imag_td_xy_errs") or []
        w_yw = item.get("imag_td_yaw_errs") or []
        summary["wm_td_count"] = len(w_xy)
        summary["wm_td_xy_err_mean_m"] = float(np.mean(w_xy)) if w_xy else None
        summary["wm_td_xy_err_max_m"] = float(np.max(w_xy)) if w_xy else None
        summary["wm_td_yaw_err_mean_deg"] = float(np.mean(w_yw)) if w_yw else None
        r_xy = item.get("real_td_xy_errs")
        r_yw = item.get("real_td_yaw_errs")
        if r_xy is not None:
            summary["real_td_count"] = len(r_xy)
            summary["real_td_xy_err_mean_m"] = float(np.mean(r_xy)) if r_xy else None
            summary["real_td_xy_err_max_m"] = float(np.max(r_xy)) if r_xy else None
            summary["real_td_yaw_err_mean_deg"] = float(np.mean(r_yw)) if r_yw else None
        summary["fs_mode"] = [int(x) for x in fs_mk["mode"][::stride]]
        summary["fs_phi"] = np.round(fs_mk["phi"][::stride], 4).tolist()
        summary["target_u1_w"] = np.round(fs_mk["u1_w"][::stride], 4).tolist()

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
    footstep_file: Path | None = None,
    footstep_step_scale: float = 1.0,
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

    max_steps = max(1, round(seconds * SIM_HZ))
    wm, policy, cfg, meta = load_world_model_and_policy(ckpt, device)
    use_ref = (mode == "pure" and not meta["free_walk"] and not meta["footstep_walk"]) if show_ref is None else bool(show_ref)

    if meta["footstep_walk"]:
        fs_profiles = _resolve_footstep_profiles(seconds, profiles, footstep_file)
        if mode == "compare":
            items = rollout_footstep_compare(
                wm,
                policy,
                cfg,
                meta,
                fs_profiles,
                max_steps,
                action_mode=action_mode,
                reanchor_steps=reanchor_steps,
                rough_flat=rough_flat,
                mu_left=mu_left,
                mu_right=mu_right,
                device=device,
                seed=seed,
                step_scale=footstep_step_scale,
                lock_waist=lock_waist,
                lock_waist_refs=lock_waist_refs,
                push_time_s=push_time_s,
                push_speed=push_speed,
                push_angle_deg=push_angle_deg,
            )
        else:
            items = rollout_footstep_pure(
                wm,
                policy,
                meta,
                fs_profiles,
                max_steps,
                mu_left=mu_left,
                mu_right=mu_right,
                device=device,
                seed=seed,
                step_scale=footstep_step_scale,
                push_time_s=push_time_s,
                push_speed=push_speed,
                push_angle_deg=push_angle_deg,
            )
    elif meta["free_walk"]:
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
            nse_tag = "nse@36" if meta.get("footstep_walk", False) else "nse@32"
            nse_val = summary.get("nse_at_36") if meta.get("footstep_walk", False) else summary.get("nse_at_32")
            nse_str = f"{nse_val:.3f}" if nse_val is not None else "n/a"
            vel_str = (
                f" real_v={summary['real_lin_vel_rmse']:.3f} wm_v={summary['wm_lin_vel_rmse']:.3f}"
                if "wm_lin_vel_rmse" in summary
                else ""
            )
            fs_str = ""
            if meta.get("footstep_walk", False) and (summary.get("real_td_xy_err_mean_m") is not None or summary.get("wm_td_xy_err_mean_m") is not None):
                r_td = f"{summary['real_td_xy_err_mean_m']:.3f}m" if summary.get("real_td_xy_err_mean_m") is not None else "n/a"
                w_td = f"{summary['wm_td_xy_err_mean_m']:.3f}m" if summary.get("wm_td_xy_err_mean_m") is not None else "n/a"
                fs_str = f" td_xy(real={r_td},wm={w_td},n={summary.get('wm_td_count', 0)})"
            print(
                f"  WM[{mode}:{action_mode} H={reanchor_steps}] {stem:24s} steps={summary['steps']:4d} "
                f"nse_mean={summary['mean_nse']:.3f} {nse_tag}={nse_str} "
                f"xy_err={summary['mean_xy_err_m']:.3f}m (end {summary['final_xy_err_m']:.3f}m) "
                f"j_rmse={summary['mean_joint_rmse_rad']:.3f}rad dhat_max={summary['wm_term_prob_max']:.3f}{vel_str}{fs_str}{stab_str} "
                f"-> {mp4_path}",
                flush=True,
            )
        else:
            vel_str = (
                f" wm_lin_rmse={summary['wm_lin_vel_rmse']:.3f} wm_yaw_rmse={summary['wm_yaw_vel_rmse']:.3f}"
                if "wm_lin_vel_rmse" in summary
                else ""
            )
            fs_str = ""
            if meta.get("footstep_walk", False) and summary.get("wm_td_xy_err_mean_m") is not None:
                fs_str = f" wm_td={summary['wm_td_xy_err_mean_m']:.3f}m/{summary['wm_td_yaw_err_mean_deg']:.1f}deg(n={summary['wm_td_count']})"
            print(
                f"  WM[pure] {stem:24s} steps={summary['steps']:4d} "
                f"min_z={summary['min_imag_pelvis_z']:.3f}m dhat_max={summary['wm_term_prob_max']:.3f}{vel_str}{fs_str}{stab_str} "
                f"-> {mp4_path}",
                flush=True,
            )
    return summaries


if __name__ == "__main__":
    tyro.cli(main)
