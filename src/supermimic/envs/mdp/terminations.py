"""Paper terminations: root (pelvis) height deviation and tilt; clip end as time-out."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from supermimic.envs.mdp.commands import MultiClipMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def bad_root_height(env: ManagerBasedRlEnv, command_name: str, threshold: float = 0.25) -> torch.Tensor:
    cmd = cast(MultiClipMotionCommand, env.command_manager.get_term(command_name))
    return (cmd.root_pos_w[:, 2] - cmd.robot_root_pos_w[:, 2]).abs() > threshold


def bad_root_tilt(env: ManagerBasedRlEnv, command_name: str, threshold: float = 0.8) -> torch.Tensor:
    cmd = cast(MultiClipMotionCommand, env.command_manager.get_term(command_name))
    g = cmd.robot.data.gravity_vec_w
    ref = quat_apply_inverse(cmd.root_quat_w, g)[:, 2]
    rob = quat_apply_inverse(cmd.robot_root_quat_w, g)[:, 2]
    return (ref - rob).abs() > threshold


def clip_end(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    cmd = cast(MultiClipMotionCommand, env.command_manager.get_term(command_name))
    return cmd.clip_end


FOOTSTEP_UNDESIRABLE_CONTACT_BODIES: tuple[str, ...] = (
    "left_knee_link",
    "right_knee_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "torso_link",
)


def footstep_touchdown_miss(
    env: ManagerBasedRlEnv,
    command_name: str = "motion",
    threshold: float = 0.30,
    max_consecutive: int = 1,
) -> torch.Tensor:
    """Terminate ``footstep_walk`` envs on large touchdown XY miss (Audit §3.1 P1 #2).

    Evaluated inside ``TerminationManager.compute()`` BEFORE ``CommandManager.compute()`` re-anchors
    the plan on ``phi_next >= 1.0``, so missed touchdowns cannot be silently forgiven by re-anchoring.
    """
    from supermimic.envs.footstep_sampler import (
        MODE_DS_STOP,
        MODE_LEFT_SWING,
        STEP_T_MIN,
        sole_center_and_heading_from_ankle,
    )

    n, dev = env.num_envs, env.device
    if threshold <= 0.0:
        return torch.zeros(n, dtype=torch.bool, device=dev)
    cmd = env.command_manager.get_term(command_name)
    plan = getattr(cmd, "plan", None)
    if plan is None or getattr(cmd, "forced_g_step", None) is not None:
        return torch.zeros(n, dtype=torch.bool, device=dev)

    mode = plan["mode"]
    is_step = mode != MODE_DS_STOP
    dt = float(getattr(env, "step_dt", 0.02))
    phi_next = plan["phi"] + dt / plan["t1_dur"].clamp(min=STEP_T_MIN)
    td_mask = is_step & (phi_next >= 1.0 - 1.0e-6)

    origins = env.scene.env_origins
    pos_w = cmd.robot.data.body_link_pos_w
    quat_w = cmd.robot.data.body_link_quat_w
    p_l, _, _, _ = sole_center_and_heading_from_ankle(
        pos_w[:, cmd.left_ankle_idx, :] - origins,
        quat_w[:, cmd.left_ankle_idx, :],
    )
    p_r, _, _, _ = sole_center_and_heading_from_ankle(
        pos_w[:, cmd.right_ankle_idx, :] - origins,
        quat_w[:, cmd.right_ankle_idx, :],
    )
    is_l_sw = mode == MODE_LEFT_SWING
    p_sw = torch.where(is_l_sw.unsqueeze(-1), p_l, p_r)
    err_xy = torch.norm(p_sw[:, :2] - plan["p1_w"][:, :2], dim=-1)
    miss_now = td_mask & (err_xy > float(threshold))

    k_req = int(max(1, max_consecutive))
    if k_req <= 1:
        return miss_now

    streak = getattr(env, "_sm_fs_td_miss_streak", None)
    if streak is None or streak.shape[0] != n or streak.device != dev:
        streak = torch.zeros(n, dtype=torch.long, device=dev)
        env._sm_fs_td_miss_streak = streak
    ep_buf = getattr(env, "episode_length_buf", None)
    if ep_buf is not None:
        streak = torch.where(ep_buf <= 1, torch.zeros_like(streak), streak)
    streak = torch.where(td_mask, torch.where(miss_now, streak + 1, torch.zeros_like(streak)), streak)
    env._sm_fs_td_miss_streak = streak
    return streak >= k_req


def undesirable_body_contact(
    env: ManagerBasedRlEnv,
    body_names: tuple[str, ...] = FOOTSTEP_UNDESIRABLE_CONTACT_BODIES,
    min_height: float = 0.12,
    entity_name: str = "robot",
) -> torch.Tensor:
    """Terminate when knees, hands, elbows, or torso drop below ``min_height`` above local floor (Audit §3.1 P1 #2)."""
    n, dev = env.num_envs, env.device
    if min_height <= 0.0 or not body_names:
        return torch.zeros(n, dtype=torch.bool, device=dev)
    robot = env.scene[entity_name]
    cache: dict[tuple[str, tuple[str, ...]], torch.Tensor] = getattr(env, "_sm_undesirable_body_ids_cache", {})
    key = (entity_name, tuple(body_names))
    body_ids = cache.get(key)
    if body_ids is None or body_ids.device != dev:
        short_names = [nm.split("/")[-1] for nm in robot.body_names]
        idx_list = [short_names.index(bn) for bn in body_names if bn in short_names]
        body_ids = torch.tensor(idx_list, dtype=torch.long, device=dev)
        cache[key] = body_ids
        env._sm_undesirable_body_ids_cache = cache
    if body_ids.numel() == 0:
        return torch.zeros(n, dtype=torch.bool, device=dev)

    z_w = robot.data.body_link_pos_w[:, body_ids, 2]
    z_floor = env.scene.env_origins[:, 2:3]
    trib = getattr(env, "_sm_tribology", None)
    if trib is not None and hasattr(trib, "roughness_amp"):
        r_amp = trib.roughness_amp.to(device=dev, dtype=z_w.dtype).unsqueeze(-1)
        z_local = z_w - z_floor - r_amp
    else:
        z_local = z_w - z_floor
    return (z_local < float(min_height)).any(dim=-1)
