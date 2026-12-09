"""One imagined step as a single compiled function (plan 3.6: launch-overhead control).

``ImagStep`` bundles world-model dynamics, analytic FK reward, termination logits and the
next noise-free observation into one call so ``torch.compile`` can fuse the hundreds of
small kernels of the per-body FK loop. Reference quantities are passed as plain tensors
(already gathered from the motion library / velocity synthesizer) so the compiled graph has static shapes.
"""

from __future__ import annotations

import inspect
import math
import os
from dataclasses import fields as dataclass_fields
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any

import torch

from supermimic.envs.footstep_sampler import (
    GRAVITY_ACCEL,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    STEP_T_MIN,
    FootstepStepTargets,
    build_footstep_goal_tensor,
    compute_phase_interpolated_dcm_xy,
    compute_target_capture_point_xy,
    sole_center_and_heading_from_ankle,
)
from supermimic.envs.mdp.rewards import (
    FOOTSTEP_WALK_REWARD_NAMES as FOOTSTEP_WALK_REWARD_TERM_NAMES,
)
from supermimic.envs.mdp.rewards import (
    FREE_WALK_REWARD_NAMES as FREE_WALK_REWARD_TERM_NAMES,
)
from supermimic.kinematics.rotations import projected_gravity, quat_apply, quat_normalize
from supermimic.world_model.heads import (
    OBS_DIM,
    OBS_TERMS,
    AnalyticHeads,
    ReferenceFrame,
    analytic_observation,
    compute_vel_step_error,
    flatten_history_term_major,
)
from supermimic.world_model.world_model import WorldModel

try:
    from supermimic.envs.footstep_sampler import (
        footstep_plan_to_targets,
        replan_footstep_plan_on_push,
        step_footstep_plan_closed_loop,
        step_footstep_plan_queue_closed_loop,
    )
except ImportError:
    footstep_plan_to_targets = None  # type: ignore[assignment]
    replan_footstep_plan_on_push = None  # type: ignore[assignment]
    step_footstep_plan_closed_loop = None  # type: ignore[assignment]
    step_footstep_plan_queue_closed_loop = None  # type: ignore[assignment]

try:
    from supermimic.policy.amp import extract_amp_features as _extract_amp_features
except ImportError:
    _extract_amp_features = None

_WM_STEP_HAS_CLAMP_VEL: bool = "clamp_vel" in inspect.signature(WorldModel.step).parameters
_FS_REW_PARAMS: frozenset[str] = frozenset(inspect.signature(AnalyticHeads.footstep_walk_reward).parameters)
_FS_ERR_PARAMS: frozenset[str] = frozenset(inspect.signature(AnalyticHeads.footstep_error_features).parameters)
_FS_TARGET_FIELDS: frozenset[str] = frozenset(FootstepStepTargets.__dataclass_fields__)


def _pack_plan(plan: Any) -> tuple[tuple, tuple[torch.Tensor, ...]]:
    """Flatten a dict or dataclass footstep plan into static spec + dynamic tensor tuple for ``torch.compile``."""
    if isinstance(plan, dict):
        items = list(plan.items())
        kind = ("dict", None)
    elif is_dataclass(plan):
        items = [(f.name, getattr(plan, f.name)) for f in dataclass_fields(plan)]
        kind = ("dataclass", type(plan))
    else:
        raise TypeError(f"Unsupported footstep plan container type: {type(plan)!r}")
    tensor_keys: list[str] = []
    tensors: list[torch.Tensor] = []
    static_items: list[tuple[str, Any]] = []
    for k, v in items:
        if isinstance(v, torch.Tensor):
            tensor_keys.append(k)
            tensors.append(v)
        else:
            static_items.append((k, v))
    spec = (kind[0], kind[1], tuple(tensor_keys), tuple(static_items))
    return spec, tuple(tensors)


def _unpack_plan(spec: tuple, tensors: tuple[torch.Tensor, ...]) -> Any:
    kind, cls, tensor_keys, static_items = spec
    data = dict(static_items)
    for k, v in zip(tensor_keys, tensors):
        data[k] = v
    if kind == "dict":
        return data
    return cls(**data)


def _obs_hist_to_flat(obs_hist: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Validate and return flattened term-major policy observation history ``(B, H_hist * 93)``."""
    if obs_hist.ndim == 2:
        if obs_hist.shape[0] != batch_size or obs_hist.shape[1] < OBS_DIM or (obs_hist.shape[1] % OBS_DIM) != 0:
            raise ValueError(
                f"Expected 2-D term-major obs_hist shape ({batch_size}, H_hist*{OBS_DIM}), "
                f"got {tuple(obs_hist.shape)}"
            )
        return obs_hist
    if obs_hist.ndim == 3:
        if obs_hist.shape[0] < 1 or obs_hist.shape[1] != batch_size or obs_hist.shape[2] != OBS_DIM:
            raise ValueError(
                f"Expected 3-D obs_hist shape (H_hist>=1, {batch_size}, {OBS_DIM}), "
                f"got {tuple(obs_hist.shape)}"
            )
        return flatten_history_term_major(obs_hist)
    raise ValueError(f"Expected 2-D or 3-D obs_hist, got shape {tuple(obs_hist.shape)}")


def _shift_obs_hist(obs_hist: torch.Tensor, obs_new: torch.Tensor) -> torch.Tensor:
    """Drop the oldest frame and append ``obs_new (B, 93)`` preserving term-major 2-D or time-first 3-D layout."""
    if obs_hist.ndim == 3:
        return torch.cat([obs_hist[1:], obs_new.unsqueeze(0)], dim=0)
    h_len = obs_hist.shape[1] // OBS_DIM
    if h_len == 1:
        return obs_new
    chunks: list[torch.Tensor] = []
    hist_off = 0
    obs_off = 0
    for _, dim in OBS_TERMS:
        blk_len = h_len * dim
        chunks.append(obs_hist[:, hist_off + dim : hist_off + blk_len])
        chunks.append(obs_new[:, obs_off : obs_off + dim])
        hist_off += blk_len
        obs_off += dim
    return torch.cat(chunks, dim=-1)


def _extract_plan_tensors(spec: tuple, plan: Any) -> tuple[torch.Tensor, ...]:
    kind, _, tensor_keys, _ = spec
    if kind == "dict":
        return tuple(plan[k] for k in tensor_keys)
    return tuple(getattr(plan, k) for k in tensor_keys)


def _call_footstep_reward(
    heads: AnalyticHeads,
    s_next: torch.Tensor,
    a: torch.Tensor,
    a_prev: torch.Tensor,
    bodies: dict[str, torch.Tensor],
    *,
    mode: torch.Tensor,
    p0_w: torch.Tensor,
    psi0_w: torch.Tensor,
    p1_w: torch.Tensor,
    psi1_w: torch.Tensor,
    phi: torch.Tensor,
    p2_w: torch.Tensor,
    stop_flag_2: torch.Tensor,
    t2_dur: torch.Tensor,
    prev_prev_action: torch.Tensor | None,
    roughness_amp: torch.Tensor,
    stop_flag_1: torch.Tensor | None = None,
    t1_dur: torch.Tensor | None = None,
    imag_reward_min: float | None = None,
) -> dict[str, torch.Tensor]:
    kw: dict[str, Any] = {
        "mode": mode,
        "p0_w": p0_w,
        "psi0_w": psi0_w,
        "p1_w": p1_w,
        "psi1_w": psi1_w,
        "phi": phi,
        "p2_w": p2_w,
        "stop_flag_2": stop_flag_2,
        "t2_dur": t2_dur,
        "prev_prev_action": prev_prev_action,
        "roughness_amp": roughness_amp,
    }
    if "stop_flag_1" in _FS_REW_PARAMS:
        kw["stop_flag_1"] = stop_flag_1
    if "t1_dur" in _FS_REW_PARAMS:
        kw["t1_dur"] = t1_dur
    if "imag_reward_min" in _FS_REW_PARAMS:
        kw["imag_reward_min"] = imag_reward_min
    return heads.footstep_walk_reward(s_next, a, a_prev, bodies, **kw)


def call_footstep_error_features(
    heads: AnalyticHeads,
    s: torch.Tensor,
    targets_t: FootstepStepTargets,
    *,
    stand_pelvis_z: float,
    bodies: dict[str, torch.Tensor] | None = None,
    ankle_poses: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    prev_action: torch.Tensor | None = None,
    prev_prev_action: torch.Tensor | None = None,
    roughness_amp: torch.Tensor | float | None = None,
) -> torch.Tensor:
    kw: dict[str, Any] = {
        "stand_pelvis_z": stand_pelvis_z,
        "bodies": bodies,
        "ankle_poses": ankle_poses,
    }
    if "prev_action" in _FS_ERR_PARAMS:
        kw["prev_action"] = prev_action
    if "prev_prev_action" in _FS_ERR_PARAMS:
        kw["prev_prev_action"] = prev_prev_action
    if "roughness_amp" in _FS_ERR_PARAMS:
        kw["roughness_amp"] = roughness_amp
    return heads.footstep_error_features(s, targets_t, **kw)

REWARD_TERM_NAMES = (
    "motion_global_root_pos",
    "motion_global_root_ori",
    "motion_body_pos",
    "motion_body_ori",
    "motion_body_lin_vel",
    "motion_body_ang_vel",
    "action_rate_l2",
    "joint_limit",
    "locked_action_l2",  # identically 0 unless the robot is waist-locked
    "tilt_hinge",  # identically 0 unless --env.tilt-hinge-weight != 0
    "joint_torque",  # identically 0 unless --env.joint-torque-weight != 0
    "joint_vel_hinge",  # identically 0 unless --env.joint-vel-hinge-weight != 0
    "yaw_rate_hinge",  # identically 0 unless --env.yaw-rate-hinge-weight != 0
)

OMNI_REWARD_TERM_NAMES = REWARD_TERM_NAMES + (
    "omni_lin_vel",
    "omni_ang_vel",
    "omni_vel_win",
    "omni_upright",
    "omni_slip",
    "omni_clear",
    "omni_stand",
    "action_acc_l2",
    "yaw_err_hinge",
    "gyro_sat_hinge",
)


class ImagStep:
    def __init__(
        self,
        wm: WorldModel,
        default_joint_pos: torch.Tensor,
        compile_mode: str | None = None,
        omni_walk: bool | None = None,
        ema_alpha: float = 0.08,
        *,
        free_walk: bool = False,
        footstep_walk: bool = False,
        stand_pelvis_z: float = 0.757,
        imag_reward_min: float | None = None,
        td_miss_threshold: float = 0.30,
        body_contact_min_height: float = 0.12,
    ):
        n_modes = int(bool(omni_walk is True)) + int(bool(free_walk)) + int(bool(footstep_walk))
        if n_modes > 1:
            raise ValueError("ImagStep allows at most one of omni_walk, free_walk, footstep_walk")
        self.wm = wm
        self.q0 = default_joint_pos
        self.compile_mode = compile_mode
        self.free_walk = bool(free_walk)
        self.footstep_walk = bool(footstep_walk)
        self.omni_walk = (
            False
            if (self.free_walk or self.footstep_walk)
            else (wm.cfg.omni_walk if omni_walk is None else bool(omni_walk))
        )
        self.ema_alpha = float(ema_alpha)
        self.stand_pelvis_z = float(stand_pelvis_z)
        self.imag_reward_min = None if imag_reward_min is None else float(imag_reward_min)
        self.td_miss_threshold = float(td_miss_threshold)
        self.body_contact_min_height = float(body_contact_min_height)
        self._ankle_l = int(wm.heads.ankle_indices[0])
        self._ankle_r = int(wm.heads.ankle_indices[1])
        self._cl_step_cache: dict[tuple, tuple] = {}
        if self.footstep_walk:
            self.term_names = FOOTSTEP_WALK_REWARD_TERM_NAMES
            base = self._step_footstep_walk
        elif self.free_walk:
            self.term_names = FREE_WALK_REWARD_TERM_NAMES
            base = self._step_free_walk
        elif self.omni_walk:
            self.term_names = OMNI_REWARD_TERM_NAMES
            base = self._step_omni
        else:
            self.term_names = REWARD_TERM_NAMES
            base = self._step
        self._fn = base
        if compile_mode:
            if not os.access(Path.home(), os.W_OK):
                os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
                os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")
            mode = None if compile_mode == "default" else compile_mode
            self._fn = torch.compile(base, mode=mode, dynamic=False)

    def _step(self, s, a, a_prev, xi, ref_body_pos, ref_body_quat, ref_body_lin, ref_body_ang, ref_root_pos, ref_root_quat):
        ref = ReferenceFrame(ref_body_pos, ref_body_quat, ref_body_lin, ref_body_ang, ref_root_pos, ref_root_quat)
        s_next = self.wm.step(s, a, xi)
        bodies = self.wm.heads.robot_bodies(s_next)
        terms = self.wm.heads.reward(s_next, a, a_prev, ref, bodies)
        r = terms["total"]
        term_vec = torch.stack([terms[k] for k in REWARD_TERM_NAMES], dim=0)
        logits = self.wm.termination_logits(s_next, ref)
        obs_clean = analytic_observation(s_next, a, xi, self.q0)
        ai = self.wm.heads.anchor_index
        anchor_pose = torch.cat([bodies["pos"][..., ai, :], bodies["quat"][..., ai, :]], dim=-1)
        return s_next, r, term_vec, logits, obs_clean, anchor_pose

    def _step_omni(
        self,
        s,
        a,
        a_prev,
        a_prev_prev,
        xi,
        ema_vel_err,
        cmd_vel,
        walk_mask,
        ref_body_pos,
        ref_body_quat,
        ref_body_lin,
        ref_body_ang,
        ref_root_pos,
        ref_root_quat,
    ):
        ref = ReferenceFrame(ref_body_pos, ref_body_quat, ref_body_lin, ref_body_ang, ref_root_pos, ref_root_quat)
        s_next = self.wm.step(s, a, xi, prev_action=a_prev)
        e_v = compute_vel_step_error(s_next, cmd_vel)
        ema_next = (1.0 - self.ema_alpha) * ema_vel_err + self.ema_alpha * e_v
        bodies = self.wm.heads.robot_bodies(s_next)
        roughness_amp = xi[..., 5]
        terms = self.wm.heads.reward(
            s_next,
            a,
            a_prev,
            ref,
            bodies,
            cmd_vel=cmd_vel,
            walk_mask=walk_mask,
            ema_vel_err=ema_next,
            prev_prev_action=a_prev_prev,
            roughness_amp=roughness_amp,
        )
        r = terms["total"]
        zero_r = torch.zeros_like(r)
        term_vec = torch.stack([terms.get(k, zero_r) for k in OMNI_REWARD_TERM_NAMES], dim=0)
        logits = self.wm.termination_logits(s_next, ref)
        obs_clean = analytic_observation(s_next, a, xi, self.q0)
        ai = self.wm.heads.anchor_index
        anchor_pose = torch.cat([bodies["pos"][..., ai, :], bodies["quat"][..., ai, :]], dim=-1)
        e_vel_priv = self.wm.heads.vel_error_features(
            s_next,
            cmd_vel,
            ema_next,
            ref_root_pos[..., 2],
            roughness_amp=roughness_amp,
            ref_root_quat_w=ref_root_quat,
        )
        return s_next, r, term_vec, logits, obs_clean, anchor_pose, ema_next, e_vel_priv

    def _step_free_walk(
        self,
        s,
        a,
        a_prev,
        a_prev_prev,
        xi,
        ema_vel_err,
        cmd_vel,
        walk_mask,
        lagged_support_diff,
    ):
        s_next = self.wm.step(s, a, xi, prev_action=a_prev)
        e_v = compute_vel_step_error(s_next, cmd_vel)
        ema_next = (1.0 - self.ema_alpha) * ema_vel_err + self.ema_alpha * e_v
        bodies = self.wm.heads.robot_bodies(s_next)
        roughness_amp = xi[..., 5]
        terms, support_diff = self.wm.heads.free_walk_reward_with_support(
            s_next,
            a,
            a_prev,
            bodies,
            cmd_vel=cmd_vel,
            walk_mask=walk_mask,
            ema_vel_err=ema_next,
            prev_prev_action=a_prev_prev,
            roughness_amp=roughness_amp,
            lagged_support_diff=lagged_support_diff,
        )
        r = terms["total"]
        term_vec = torch.stack([terms[k] for k in FREE_WALK_REWARD_TERM_NAMES], dim=0)
        logits = self.wm.term_head(
            self.wm.heads.free_walk_termination_features(s_next, stand_pelvis_z=self.stand_pelvis_z)
        )
        obs_clean = analytic_observation(s_next, a, xi, self.q0)
        e_vel_priv = self.wm.heads.vel_error_features(
            s_next,
            cmd_vel,
            ema_next,
            self.stand_pelvis_z,
            roughness_amp=roughness_amp,
        )
        ankle_z = torch.stack(
            [bodies["pos"][..., self._ankle_l, 2], bodies["pos"][..., self._ankle_r, 2]],
            dim=-1,
        )
        return s_next, r, term_vec, logits, obs_clean, ema_next, e_vel_priv, ankle_z, support_diff

    def _wm_step_clamped(self, s: torch.Tensor, a: torch.Tensor, xi: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        if _WM_STEP_HAS_CLAMP_VEL:
            clamp_vel = bool(getattr(self.wm.spec.cfg, "soft_clamp_vel", False))
            return self.wm.step(s, a, xi, prev_action=a_prev, clamp_vel=clamp_vel)
        return self.wm.step(s, a, xi, prev_action=a_prev)

    def _get_footstep_cl_step_fn(self, spec: tuple, with_push: bool):
        key = (spec, bool(with_push))
        cached = self._cl_step_cache.get(key)
        if cached is not None:
            return cached

        def _eager_cl(
            s,
            a,
            a_prev,
            a_prev_prev,
            xi_t,
            xi_next,
            dt_t,
            step_scale_t,
            retarget_prob_t,
            push_mask,
            push_delta,
            *plan_vals,
        ):
            plan_t = _unpack_plan(spec, plan_vals)
            st_cur = footstep_plan_to_targets(plan_t)
            s_next = self._wm_step_clamped(s, a, xi_t, a_prev)
            bodies = self.wm.heads.robot_bodies(s_next)
            pos_l = bodies["pos"][..., self._ankle_l, :]
            quat_l = bodies["quat"][..., self._ankle_l, :]
            pos_r = bodies["pos"][..., self._ankle_r, :]
            quat_r = bodies["quat"][..., self._ankle_r, :]
            ankle_poses = (pos_l, quat_l, pos_r, quat_r)

            # 1-step timing: plan_t evaluates pre-push s_{t+1}.
            terms = _call_footstep_reward(
                self.wm.heads,
                s_next,
                a,
                a_prev,
                bodies,
                mode=st_cur.mode,
                p0_w=st_cur.p0_w,
                psi0_w=st_cur.psi0_w,
                p1_w=st_cur.p1_w,
                psi1_w=st_cur.psi1_w,
                phi=st_cur.phi,
                p2_w=st_cur.p2_w,
                stop_flag_2=st_cur.stop_flag_2,
                t2_dur=st_cur.t2_dur,
                stop_flag_1=getattr(st_cur, "stop_flag_1", None),
                t1_dur=getattr(st_cur, "t1_dur", None),
                prev_prev_action=a_prev_prev,
                roughness_amp=xi_t[..., 5],
                imag_reward_min=self.imag_reward_min,
            )
            r = terms["total"]
            term_vec = torch.stack([terms[k] for k in FOOTSTEP_WALK_REWARD_TERM_NAMES], dim=0)
            base_logits = self.wm.term_head(
                self.wm.heads.free_walk_termination_features(s_next, stand_pelvis_z=self.stand_pelvis_z)
            )
            logits = self.wm.heads.footstep_termination_logits(
                base_logits,
                bodies,
                mode=st_cur.mode,
                p1_w=st_cur.p1_w,
                phi=st_cur.phi,
                t1_dur=getattr(st_cur, "t1_dur", None),
                dt=dt_t,
                roughness_amp=xi_t[..., 5],
                td_miss_threshold=self.td_miss_threshold,
                body_contact_min_height=self.body_contact_min_height,
                ankle_poses=ankle_poses,
            )
            obs_clean = analytic_observation(s_next, a, xi_t, self.q0)

            # Advance footstep plan closed-loop using DETACHED live imagined sole poses so the policy
            # cannot hack targets via gradients while landing_xy/z/yaw gradients stay intact.
            with torch.no_grad():
                p_l_det, _, _, psi_l_det = sole_center_and_heading_from_ankle(pos_l.detach(), quat_l.detach())
                p_r_det, _, _, psi_r_det = sole_center_and_heading_from_ankle(pos_r.detach(), quat_r.detach())
                plan_next = step_footstep_plan_closed_loop(
                    plan_t,
                    dt_t,
                    p_l_det,
                    psi_l_det,
                    p_r_det,
                    psi_r_det,
                    step_scale=step_scale_t,
                    retarget_prob=retarget_prob_t,
                )

            if with_push:
                d_s = torch.where(push_mask.unsqueeze(-1), push_delta, torch.zeros_like(push_delta))
                s_next = s_next + d_s
                obs_clean = torch.cat(
                    [obs_clean[..., :58], obs_clean[..., 58:61] + d_s[..., 39:42], obs_clean[..., 61:]],
                    dim=-1,
                )
                dv_w = d_s[..., 36:39]
                dw_w = quat_apply(quat_normalize(s_next[..., 3:7]), d_s[..., 39:42])
                lin_vel_shifted = (
                    bodies["lin_vel"]
                    + dv_w.unsqueeze(-2)
                    + torch.cross(dw_w.unsqueeze(-2), bodies["pos"] - s_next[..., 0:3].unsqueeze(-2), dim=-1)
                )
                ang_vel_shifted = bodies["ang_vel"] + dw_w.unsqueeze(-2)
                bodies_next = {**bodies, "lin_vel": lin_vel_shifted, "ang_vel": ang_vel_shifted}
                with torch.no_grad():
                    plan_next = replan_footstep_plan_on_push(
                        plan_next,
                        push_mask,
                        s_next.detach(),
                        p_l_det,
                        psi_l_det,
                        p_r_det,
                        psi_r_det,
                        stand_pelvis_z=self.stand_pelvis_z,
                        step_scale=step_scale_t,
                    )
            else:
                bodies_next = bodies

            st_next = footstep_plan_to_targets(plan_next)
            g_next = build_footstep_goal_tensor(s_next, st_next, self.wm.heads.fk, ankle_poses=ankle_poses)
            e_step_priv = call_footstep_error_features(
                self.wm.heads,
                s_next,
                st_next,
                stand_pelvis_z=self.stand_pelvis_z,
                bodies=bodies_next,
                ankle_poses=ankle_poses,
                prev_action=a,
                prev_prev_action=a_prev,
                roughness_amp=xi_next[..., 5],
            )
            ankle_z = torch.stack([pos_l[..., 2], pos_r[..., 2]], dim=-1)
            next_plan_vals = _extract_plan_tensors(spec, plan_next)
            return (s_next, r, term_vec, logits, obs_clean, g_next, e_step_priv, ankle_z, *next_plan_vals)

        compiled_fn = _eager_cl
        if self.compile_mode:
            mode = None if self.compile_mode == "default" else self.compile_mode
            compiled_fn = torch.compile(_eager_cl, mode=mode, dynamic=False)
        entry = (compiled_fn, _eager_cl)
        self._cl_step_cache[key] = entry
        return entry

    def step_footstep_closed_loop(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        a_prev_prev: torch.Tensor,
        xi_t: torch.Tensor,
        xi_next: torch.Tensor,
        plan: Any,
        dt_t: torch.Tensor,
        step_scale_t: torch.Tensor,
        retarget_prob_t: torch.Tensor,
        *,
        push_mask: torch.Tensor | None = None,
        push_delta: torch.Tensor | None = None,
    ):
        """One closed-loop imagined footstep transition (single FK call, ``torch.compile``-friendly)."""
        if not self.footstep_walk:
            raise RuntimeError("step_footstep_closed_loop requires footstep_walk=True")
        if footstep_plan_to_targets is None or step_footstep_plan_closed_loop is None:
            raise RuntimeError(
                "Closed-loop footstep imagination requires footstep_plan_to_targets and "
                "step_footstep_plan_closed_loop in supermimic.envs.footstep_sampler"
            )
        with_push = push_mask is not None and push_delta is not None
        if with_push and replan_footstep_plan_on_push is None:
            raise RuntimeError(
                "Push-replanning footstep imagination requires replan_footstep_plan_on_push "
                "in supermimic.envs.footstep_sampler"
            )
        spec, plan_vals = _pack_plan(plan)
        fn, _ = self._get_footstep_cl_step_fn(spec, with_push)
        out = fn(
            s,
            a,
            a_prev,
            a_prev_prev,
            xi_t,
            xi_next,
            dt_t,
            step_scale_t,
            retarget_prob_t,
            push_mask,
            push_delta,
            *plan_vals,
        )
        plan_next = _unpack_plan(spec, out[8:])
        return out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7], plan_next

    def step_footstep_queue_closed_loop(
        self,
        s: torch.Tensor,
        obs_hist: torch.Tensor,
        prev_action: torch.Tensor,
        prev_prev_action: torch.Tensor | None,
        xi: torch.Tensor,
        xi_norm: torch.Tensor | None,
        q_plan: dict[str, torch.Tensor],
        *,
        policy: Any = None,
        heads: AnalyticHeads | None = None,
        action: torch.Tensor | None = None,
        g_t: torch.Tensor | None = None,
        obs_noise: torch.Tensor | None = None,
        amp_disc: Any = None,
        w_amp: float = 0.0,
        amp_phi_prev: torch.Tensor | None = None,
        dt: float | None = None,
        default_ds_hold_s: float = 0.60,
    ) -> dict[str, Any]:
        """One closed-loop imagined transition advancing an external ``K``-step footstep queue plan.

        Mirrors :meth:`step_footstep_closed_loop` using detached predicted live sole poses for SE(2)
        re-anchoring on touchdown (never falls back to open-loop ``_step_footstep_walk``). Pass the
        previous step's returned ``g_next`` as ``g_t`` (and ``amp_phi_next`` as ``amp_phi_prev`` when
        AMP is active) to keep strictly one FK call per tick.

        Touchdown metrics (``e_land_xy_tick``, ``e_land_yaw_tick``, ``e_dcm_tick``, ``td_mask``) are
        evaluated on ``s_{t+1}`` against the active **pre-pop** target ``(p1_w, psi1_w)`` before
        :func:`step_footstep_plan_queue_closed_loop` advances/pops the queue.
        """
        _ = xi_norm
        if not self.footstep_walk:
            raise RuntimeError("step_footstep_queue_closed_loop requires footstep_walk=True")
        if footstep_plan_to_targets is None or step_footstep_plan_queue_closed_loop is None:
            raise RuntimeError(
                "Closed-loop queue footstep imagination requires footstep_plan_to_targets and "
                "step_footstep_plan_queue_closed_loop in supermimic.envs.footstep_sampler"
            )
        heads_eff = self.wm.heads if heads is None else heads
        dt_f = float(self.wm.spec.dt) if dt is None else float(dt)
        batch_size = int(s.shape[0])
        al, ar = int(heads_eff.ankle_indices[0]), int(heads_eff.ankle_indices[1])

        st_cur = footstep_plan_to_targets(q_plan)
        use_amp = (amp_disc is not None) and (float(w_amp) > 0.0)
        need_cur_fk = (g_t is None) or (use_amp and amp_phi_prev is None)
        ankle_poses_cur = None
        if need_cur_fk:
            b_cur = heads_eff.robot_bodies(s)
            ankle_poses_cur = (
                b_cur["pos"][..., al, :],
                b_cur["quat"][..., al, :],
                b_cur["pos"][..., ar, :],
                b_cur["quat"][..., ar, :],
            )
        g_cur = (
            build_footstep_goal_tensor(s, st_cur, heads_eff.fk, ankle_poses=ankle_poses_cur)
            if g_t is None
            else g_t
        )

        obs_flat = _obs_hist_to_flat(obs_hist, batch_size)
        if action is None:
            pol = getattr(self, "policy", None) if policy is None else policy
            if pol is None:
                raise ValueError("Either policy or action must be provided to step_footstep_queue_closed_loop")
            act = pol(obs_flat, g_cur)
        else:
            act = action

        a_pp = torch.zeros_like(prev_action) if prev_prev_action is None else prev_prev_action
        s_next = self._wm_step_clamped(s, act, xi, prev_action)
        bodies = heads_eff.robot_bodies(s_next)
        pos_l = bodies["pos"][..., al, :]
        quat_l = bodies["quat"][..., al, :]
        pos_r = bodies["pos"][..., ar, :]
        quat_r = bodies["quat"][..., ar, :]
        ankle_poses = (pos_l, quat_l, pos_r, quat_r)

        roughness_amp = xi[..., 5]
        terms = _call_footstep_reward(
            heads_eff,
            s_next,
            act,
            prev_action,
            bodies,
            mode=st_cur.mode,
            p0_w=st_cur.p0_w,
            psi0_w=st_cur.psi0_w,
            p1_w=st_cur.p1_w,
            psi1_w=st_cur.psi1_w,
            phi=st_cur.phi,
            p2_w=st_cur.p2_w,
            stop_flag_2=st_cur.stop_flag_2,
            t2_dur=st_cur.t2_dur,
            stop_flag_1=getattr(st_cur, "stop_flag_1", None),
            t1_dur=getattr(st_cur, "t1_dur", None),
            prev_prev_action=a_pp,
            roughness_amp=roughness_amp,
            imag_reward_min=self.imag_reward_min,
        )
        r = terms["total"]
        term_vec = torch.stack([terms[k] for k in FOOTSTEP_WALK_REWARD_TERM_NAMES], dim=0)
        ankle_z = torch.stack([pos_l[..., 2], pos_r[..., 2]], dim=-1)

        amp_phi_next: torch.Tensor | None = None
        if use_amp:
            fn_amp = _extract_amp_features
            if fn_amp is None:
                from supermimic.policy.amp import extract_amp_features as fn_amp
            if amp_phi_prev is None:
                assert ankle_poses_cur is not None
                az_cur = torch.stack(
                    [ankle_poses_cur[0][..., 2].detach(), ankle_poses_cur[2][..., 2].detach()],
                    dim=-1,
                )
                phi_prev_eff = fn_amp(s.detach(), az_cur, self.q0)
            else:
                phi_prev_eff = amp_phi_prev
            amp_phi_next = fn_amp(s_next, ankle_z, self.q0)
            r = r + (dt_f * float(w_amp)) * amp_disc.reward(phi_prev_eff, amp_phi_next)

        base_logits = self.wm.term_head(
            heads_eff.free_walk_termination_features(s_next, stand_pelvis_z=self.stand_pelvis_z)
        )
        term_logit = heads_eff.footstep_termination_logits(
            base_logits,
            bodies,
            mode=st_cur.mode,
            p1_w=st_cur.p1_w,
            phi=st_cur.phi,
            t1_dur=getattr(st_cur, "t1_dur", None),
            dt=dt_f,
            roughness_amp=roughness_amp,
            td_miss_threshold=self.td_miss_threshold,
            body_contact_min_height=self.body_contact_min_height,
            ankle_poses=ankle_poses,
        )

        # Predicted live soles at s_{t+1} (detached before pre-pop diagnostics and closed-loop re-anchoring).
        with torch.no_grad():
            p_l_det, cos_l_det, sin_l_det, psi_l_det = sole_center_and_heading_from_ankle(
                pos_l.detach(), quat_l.detach()
            )
            p_r_det, cos_r_det, sin_r_det, psi_r_det = sole_center_and_heading_from_ankle(
                pos_r.detach(), quat_r.detach()
            )

            # Pre-pop touchdown mask & landing error against active st_cur target (p1_w, psi1_w).
            is_ds_cur = st_cur.mode == MODE_DS_STOP
            is_l_sw_cur = st_cur.mode == MODE_LEFT_SWING
            t1_eff = (
                torch.full_like(st_cur.phi, 0.42)
                if st_cur.t1_dur is None
                else st_cur.t1_dur.clamp(min=STEP_T_MIN)
            )
            phi_next = st_cur.phi + dt_f / t1_eff
            td_mask = (~is_ds_cur) & (phi_next >= 1.0 - 1.0e-6)

            p_sw_next = torch.where(is_l_sw_cur.unsqueeze(-1), p_l_det, p_r_det)
            cos_sw_next = torch.where(is_l_sw_cur, cos_l_det, cos_r_det)
            sin_sw_next = torch.where(is_l_sw_cur, sin_l_det, sin_r_det)
            c1_t = torch.cos(st_cur.psi1_w)
            s1_t = torch.sin(st_cur.psi1_w)
            e_land_xy_tick = torch.linalg.norm(p_sw_next[..., :2] - st_cur.p1_w[..., :2], dim=-1)
            e_land_yaw_tick = torch.atan2(
                sin_sw_next * c1_t - cos_sw_next * s1_t,
                cos_sw_next * c1_t + sin_sw_next * s1_t,
            ).abs()

            g_proj = projected_gravity(quat_normalize(s_next[..., 3:7].detach()))
            tilt_rad = torch.acos((-g_proj[..., 2]).clamp(-1.0, 1.0))

            slip_l = torch.linalg.norm(p_l_det[..., :2] - st_cur.p0_w[..., :2], dim=-1)
            slip_r_ds = torch.linalg.norm(p_r_det[..., :2] - st_cur.p1_w[..., :2], dim=-1)
            slip_r_sw = torch.linalg.norm(p_r_det[..., :2] - st_cur.p0_w[..., :2], dim=-1)
            stance_slip_tick = torch.where(
                is_ds_cur,
                torch.maximum(slip_l, slip_r_ds),
                torch.where(is_l_sw_cur, slip_r_sw, slip_l),
            )

            pd = getattr(heads_eff, "pd", None)
            if pd is not None:
                kp = pd["kp"].to(device=s_next.device, dtype=s_next.dtype)
                kd = pd["kd"].to(device=s_next.device, dtype=s_next.dtype)
                q0_pd = pd["q0"].to(device=s_next.device, dtype=s_next.dtype)
                scale_pd = pd["scale"].to(device=s_next.device, dtype=s_next.dtype)
                effort_pd = pd["effort"].to(device=s_next.device, dtype=s_next.dtype).clamp(min=1.0e-6)
                tau = kp * (q0_pd + scale_pd * act.detach() - s_next[..., 7:36].detach()) - kd * s_next[..., 42:71].detach()
                torque_ratio_tick = (tau.abs() / effort_pd).amax(dim=-1)
            else:
                torque_ratio_tick = torch.zeros_like(r)

            omega_0 = math.sqrt(GRAVITY_ACCEL / max(float(self.stand_pelvis_z), 0.20))
            xi_dcm_xy = s_next[..., 0:2].detach() + s_next[..., 36:38].detach() / omega_0
            p_cap_end_xy = compute_target_capture_point_xy(
                st_cur.mode,
                st_cur.p0_w,
                st_cur.p1_w,
                st_cur.p2_w,
                st_cur.stop_flag_2,
                st_cur.t2_dur,
                omega_0,
                stop_flag_1=st_cur.stop_flag_1,
            )
            phi_eval = torch.where(is_ds_cur | td_mask, torch.ones_like(phi_next), phi_next.clamp(0.0, 1.0))
            xi_tgt_xy = compute_phase_interpolated_dcm_xy(
                st_cur.mode,
                st_cur.p0_w,
                st_cur.p1_w,
                phi_eval,
                p_cap_end_xy,
                omega_0,
                t1_dur=st_cur.t1_dur,
            )
            e_dcm_tick = torch.linalg.norm(xi_dcm_xy - xi_tgt_xy, dim=-1)

            next_q_plan = step_footstep_plan_queue_closed_loop(
                q_plan,
                p_l_det,
                psi_l_det,
                p_r_det,
                psi_r_det,
                dt=dt_f,
                stand_pelvis_z=self.stand_pelvis_z,
                default_ds_hold_s=default_ds_hold_s,
            )

        st_next = footstep_plan_to_targets(next_q_plan)
        g_next = build_footstep_goal_tensor(s_next, st_next, heads_eff.fk, ankle_poses=ankle_poses)
        e_step_priv = call_footstep_error_features(
            heads_eff,
            s_next,
            st_next,
            stand_pelvis_z=self.stand_pelvis_z,
            bodies=bodies,
            ankle_poses=ankle_poses,
            prev_action=act,
            prev_prev_action=prev_action,
            roughness_amp=roughness_amp,
        )

        obs_clean = analytic_observation(s_next, act, xi, self.q0)
        obs_in = obs_clean if obs_noise is None else (obs_clean + obs_noise.to(device=obs_clean.device, dtype=obs_clean.dtype))
        next_obs_hist = _shift_obs_hist(obs_hist, obs_in)

        out: dict[str, Any] = {
            "e_land_xy_tick": e_land_xy_tick,
            "e_land_yaw_tick": e_land_yaw_tick,
            "td_mask": td_mask,
            "tilt_rad": tilt_rad,
            "stance_slip_tick": stance_slip_tick,
            "torque_ratio_tick": torque_ratio_tick,
            "e_dcm_tick": e_dcm_tick,
            "sole_l_pos": p_l_det,
            "sole_l_yaw": psi_l_det,
            "sole_r_pos": p_r_det,
            "sole_r_yaw": psi_r_det,
            "term_logit": term_logit,
            "reward": r,
            "e_step_priv": e_step_priv,
            "next_obs_hist": next_obs_hist,
            "action": act,
            "next_s": s_next,
            "next_q_plan": next_q_plan,
            "g_next": g_next,
            "g_cur": g_cur,
            "obs_clean": obs_clean,
            "term_vec": term_vec,
            "ankle_z": ankle_z,
            "mode_cur": st_cur.mode,
            "phi_cur": st_cur.phi,
            "p1_w_cur": st_cur.p1_w,
        }
        if amp_phi_next is not None:
            out["amp_phi_next"] = amp_phi_next
        return out

    def _step_footstep_walk(
        self,
        s,
        a,
        a_prev,
        a_prev_prev,
        xi,
        mode_t,
        p0_t,
        psi0_t,
        p1_t,
        psi1_t,
        phi_t,
        p2_t,
        stop2_t,
        t2_t,
        mode_n,
        p0_n,
        psi0_n,
        p1_n,
        psi1_n,
        phi_n,
        trem_n,
        p2_n,
        psi2_n,
        stop2_n,
        t2_n,
        stop1_t=None,
        t1_t=None,
        stop1_n=None,
        t1_n=None,
        ds_hold_n=None,
        ret_done_n=None,
        xi_next=None,
    ):
        s_next = self._wm_step_clamped(s, a, xi, a_prev)
        bodies = self.wm.heads.robot_bodies(s_next)
        ankle_poses = (
            bodies["pos"][..., self._ankle_l, :],
            bodies["quat"][..., self._ankle_l, :],
            bodies["pos"][..., self._ankle_r, :],
            bodies["quat"][..., self._ankle_r, :],
        )
        roughness_amp = xi[..., 5]
        roughness_next = roughness_amp if xi_next is None else xi_next[..., 5]
        terms = _call_footstep_reward(
            self.wm.heads,
            s_next,
            a,
            a_prev,
            bodies,
            mode=mode_t,
            p0_w=p0_t,
            psi0_w=psi0_t,
            p1_w=p1_t,
            psi1_w=psi1_t,
            phi=phi_t,
            p2_w=p2_t,
            stop_flag_2=stop2_t,
            t2_dur=t2_t,
            stop_flag_1=stop1_t,
            t1_dur=t1_t,
            prev_prev_action=a_prev_prev,
            roughness_amp=roughness_amp,
            imag_reward_min=self.imag_reward_min,
        )
        r = terms["total"]
        term_vec = torch.stack([terms[k] for k in FOOTSTEP_WALK_REWARD_TERM_NAMES], dim=0)
        base_logits = self.wm.term_head(
            self.wm.heads.free_walk_termination_features(s_next, stand_pelvis_z=self.stand_pelvis_z)
        )
        logits = self.wm.heads.footstep_termination_logits(
            base_logits,
            bodies,
            mode=mode_t,
            p1_w=p1_t,
            phi=phi_t,
            t1_dur=t1_t,
            dt=self.wm.spec.dt,
            roughness_amp=roughness_amp,
            td_miss_threshold=self.td_miss_threshold,
            body_contact_min_height=self.body_contact_min_height,
            ankle_poses=ankle_poses,
        )
        obs_clean = analytic_observation(s_next, a, xi, self.q0)
        tgt_kw: dict[str, Any] = {
            "mode": mode_n,
            "p0_w": p0_n,
            "psi0_w": psi0_n,
            "p1_w": p1_n,
            "psi1_w": psi1_n,
            "phi": phi_n,
            "t_rem": trem_n,
            "p2_w": p2_n,
            "psi2_w": psi2_n,
            "stop_flag_2": stop2_n,
            "t2_dur": t2_n,
        }
        if "stop_flag_1" in _FS_TARGET_FIELDS:
            tgt_kw["stop_flag_1"] = stop1_n
        if "t1_dur" in _FS_TARGET_FIELDS:
            tgt_kw["t1_dur"] = t1_n
        if "ds_hold_rem" in _FS_TARGET_FIELDS:
            tgt_kw["ds_hold_rem"] = ds_hold_n
        if "retarget_done" in _FS_TARGET_FIELDS:
            tgt_kw["retarget_done"] = ret_done_n
        targets_next = FootstepStepTargets(**tgt_kw)
        g_next = build_footstep_goal_tensor(s_next, targets_next, self.wm.heads.fk, ankle_poses=ankle_poses)
        e_step_priv = call_footstep_error_features(
            self.wm.heads,
            s_next,
            targets_next,
            stand_pelvis_z=self.stand_pelvis_z,
            bodies=bodies,
            ankle_poses=ankle_poses,
            prev_action=a,
            prev_prev_action=a_prev,
            roughness_amp=roughness_next,
        )
        ankle_z = torch.stack([ankle_poses[0][..., 2], ankle_poses[2][..., 2]], dim=-1)
        ankle_pos = torch.stack([ankle_poses[0], ankle_poses[2]], dim=-2)
        ankle_quat = torch.stack([ankle_poses[1], ankle_poses[3]], dim=-2)
        return s_next, r, term_vec, logits, obs_clean, g_next, e_step_priv, ankle_z, ankle_pos, ankle_quat

    def __call__(
        self,
        s,
        a,
        a_prev,
        xi,
        ref: ReferenceFrame | None = None,
        *,
        a_prev_prev=None,
        ema_vel_err=None,
        cmd_vel=None,
        walk_mask=None,
        lagged_support_diff=None,
        step_targets_t: FootstepStepTargets | None = None,
        step_targets_next: FootstepStepTargets | None = None,
        xi_next=None,
        return_ankle_pos: bool = False,
        return_ankle_poses: bool = False,
    ):
        """A Free-Walk call with a support lag also returns the reached state's support difference."""
        if self.footstep_walk:
            assert step_targets_t is not None and step_targets_next is not None
            result = self._fn(
                s,
                a,
                a_prev,
                a_prev_prev,
                xi,
                step_targets_t.mode,
                step_targets_t.p0_w,
                step_targets_t.psi0_w,
                step_targets_t.p1_w,
                step_targets_t.psi1_w,
                step_targets_t.phi,
                step_targets_t.p2_w,
                step_targets_t.stop_flag_2,
                step_targets_t.t2_dur,
                step_targets_next.mode,
                step_targets_next.p0_w,
                step_targets_next.psi0_w,
                step_targets_next.p1_w,
                step_targets_next.psi1_w,
                step_targets_next.phi,
                step_targets_next.t_rem,
                step_targets_next.p2_w,
                step_targets_next.psi2_w,
                step_targets_next.stop_flag_2,
                step_targets_next.t2_dur,
                getattr(step_targets_t, "stop_flag_1", None),
                getattr(step_targets_t, "t1_dur", None),
                getattr(step_targets_next, "stop_flag_1", None),
                getattr(step_targets_next, "t1_dur", None),
                getattr(step_targets_next, "ds_hold_rem", None),
                getattr(step_targets_next, "retarget_done", None),
                xi_next,
            )
            if return_ankle_poses:
                return result
            if return_ankle_pos:
                return result[:9]
            return result[:8]
        if self.free_walk:
            result = self._fn(s, a, a_prev, a_prev_prev, xi, ema_vel_err, cmd_vel, walk_mask, lagged_support_diff)
            return result if lagged_support_diff is not None else result[:-1]
        if not self.omni_walk:
            assert ref is not None
            return self._fn(s, a, a_prev, xi, ref.body_pos_w, ref.body_quat_w, ref.body_lin_vel_w, ref.body_ang_vel_w, ref.root_pos_w, ref.root_quat_w)
        assert ref is not None
        return self._fn(
            s,
            a,
            a_prev,
            a_prev_prev,
            xi,
            ema_vel_err,
            cmd_vel,
            walk_mask,
            ref.body_pos_w,
            ref.body_quat_w,
            ref.body_lin_vel_w,
            ref.body_ang_vel_w,
            ref.root_pos_w,
            ref.root_quat_w,
        )
