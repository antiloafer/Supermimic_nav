"""SuperMimic tracking & V1 omnidirectional locomotion environment on mjlab.

Default (``omni_walk=False``):
  * Exact paper / ``lean35kfs`` tracking environment (10-frame history, plane terrain, 33-D SimContext).

Omnidirectional walking mode (``omni_walk=True``):
  * 15-frame proprioceptive history (``obs_history=15`` -> 1395-D term-major, zero privileged leaks);
  * Foot collision capsules upgraded to ``condim=6`` with elliptic friction cones (``impratio=5.0``),
    paired with ``SpatialFootTribology`` (uniform + tile grid + split-mu), ``foot_contact_impedance``,
    ``foot_micro_geometry_dr``, and optional ``build_flat_roughness_terrain_cfg`` (``+-8 mm`` heightfields
    & tile seams with ``+9 mm`` reset Z-clearance, ``nconmax=80, njmax=384, ccd_iterations=50``);
  * Reconciled differentiable velocity/drift/slip/clearance/safety reward suite matching ``AnalyticHeads``;
  * Clean command-term hook automatically wiring ``OmniVelocityMotionCommandCfg`` when ``vel_commands.py``
    is present, with graceful fallback to ``MultiClipMotionCommandCfg`` for standalone env tests.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import torch
from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.tracking import mdp as track_mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from supermimic.data.recorder import ReplayRecorderCfg
from supermimic.envs.actions import NoisyJointPositionActionCfg
from supermimic.envs.footstep_sampler import FootstepWalkCommandCfg
from supermimic.envs.mdp import events as sm_ev
from supermimic.envs.mdp import observations as sm_obs
from supermimic.envs.mdp import rewards as sm_rew
from supermimic.envs.mdp import terminations as sm_term
from supermimic.envs.mdp.commands import MultiClipMotionCommandCfg
from supermimic.envs.mdp.free_vel_commands import FreeVelocityCommandCfg
from supermimic.envs.rough_tribology import (
    FEET_GROUND_CONTACT_SENSOR_NAME,
    FootGroundContactTracker,
    SpatialFootTribology,
    apply_foot_elliptic_condim6,
    build_feet_ground_contact_sensor_cfg,
    build_flat_roughness_terrain_cfg,
    compute_roughness_reset_z_clearance,
    foot_contact_impedance,
    foot_micro_geometry_dr,
    roughness_reset_z_clearance,
)


class QuietSimulationCfg(SimulationCfg):
    """SimulationCfg that disables MuJoCo Warp's per-step overflow printf (a kernel build-time constant,
    so it must be set before the CUDA graphs are captured)."""

    def apply_wp_opt(self, wp_opt) -> None:
        super().apply_wp_opt(wp_opt)
        wp_opt.warn_overflow = 0


TRACKED_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
ANCHOR_BODY = "torso_link"
ROOT_BODY = "pelvis"
FOOT_GEOM_REGEX = r"^(left|right)_foot[1-7]_collision$"


def _safe_clip_end(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    cmd = env.command_manager.get_term(command_name)
    ce = getattr(cmd, "clip_end", None)
    if ce is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return ce


@dataclass
class SuperMimicEnvCfgArgs:
    npz_files: list[str] = field(default_factory=list)
    num_envs: int = 4096
    future_frames: int = 10
    history_length: int = 10
    obs_history: int = 10  # V1 omni_walk configurable history (auto-upgrades to 15 when omni_walk=True if left at 10)
    episode_length_s: float = 10.0
    action_noise_std: float = 0.1
    obs_noise: bool = True
    reset_noise: bool = True
    domain_randomization: bool = True
    sampling_mode: str = "return"  # return | uniform | start
    replay_capacity: int = 1000
    record_transitions: bool = True
    seed: int | None = 0
    root_height_threshold: float = 0.25
    root_tilt_threshold: float = 0.8
    tilt_hinge_weight: float = 0.0  # DEVIATION when != 0: reward weight of max(0, tilt_err - knee) (mdp/rewards.py)
    tilt_hinge_knee: float = 0.21
    # DEVIATION when != 0: weight of -|w| max(0, |pelvis body-z ang vel| - thr)^2 (mdp/rewards.py yaw_rate_hinge)
    yaw_rate_hinge_weight: float = 0.0
    yaw_rate_hinge_thr: float = 7.5
    # DEVIATION when > 0: saturating-IMU observation model for base_ang_vel / projected_gravity (envs/imu_model.py)
    imu_sat_prob: float = 0.0
    imu_gyro_limit: float = 8.727
    imu_accel_k_max: float = 0.5
    # DEVIATION when set (default off): per-reset PD stiffness scale and extra torso mass [kg] (sim2sim G2 robustness axes)
    dr_kp_range: tuple[float, float] | None = None
    dr_torso_mass_add: tuple[float, float] | None = None
    dr_action_delay_substeps: int = 0  # DEVIATION when > 0: per-episode command latency 0..N physics substeps (envs/actions.py)
    # DEVIATION when set (default off): per-reset effort-limit (actuator force range) scale of the knee joints
    dr_knee_effort_scale: tuple[float, float] | None = None
    # DEVIATION when dr_push_prob > 0 (default off): per-episode pelvis force/torque inside a clip-frame window
    dr_push_prob: float = 0.0
    dr_push_frames: tuple[int, int] = (690, 730)
    dr_push_steps: tuple[int, int] = (2, 10)
    dr_push_force: tuple[float, float, float] = (60.0, 60.0, 30.0)
    dr_push_torque: tuple[float, float, float] = (8.0, 8.0, 8.0)
    dr_push_clips: tuple[str, ...] = ()
    joint_limit_weight: float = -2.0
    bin_frames: int = 50
    compact_library: bool = False
    anchor_obs: bool = False  # add BeyondMimic anchor-relative pose (9) to the goal group (plan D5 alt.)
    debug_vis: bool = False  # draw the reference ghost in the viewer (scripts/play.py)
    # Waist-locked robot (real G1 mode_machine 6):
    lock_waist: bool = False
    lock_waist_refs: str = "feasible"
    locked_action_weight: float = -0.1  # weight of sum(a_13^2 + a_14^2) when lock_waist (0 disables the term)
    # Real-G1 waist roll/pitch coupling |roll| + k |pitch| <= c as two limited fixed tendons in the robot MJCF:
    waist_coupling: bool = False
    waist_coupling_k: float = 1.4
    waist_coupling_c: float = 0.95
    # Widened waist-roll range & damping/friction DR:
    waist_roll_range: float | None = None
    waist_roll_model_soft_limits: bool = False
    dr_waist_roll_damping: tuple[float, float] | None = None
    dr_waist_roll_friction: tuple[float, float] | None = None
    # V1 Omnidirectional Agile Walking & flat-ground surface roughness flags (all default False -> 100% backward compatible):
    omni_walk: bool = False
    rough_flat: bool = False
    max_roughness_m: float = 0.008
    joint_torque_weight: float = 0.0
    joint_vel_hinge_weight: float = 0.0
    joint_vel_hinge_thr: float = 12.0
    unitree_hip_roll_effort: bool = False
    omni_reward_cfg: sm_rew.TrackingRewardCfg | None = None
    # V2 Free-Walk mode (default off -> 100% backward compatible with legacy & V1 omni_walk):
    free_walk: bool = False
    free_walk_reward_cfg: sm_rew.TrackingRewardCfg | None = None
    free_flight_weight: float = sm_rew.TrackingRewardCfg.w_free_flight
    free_alternate_support_weight: float = sm_rew.TrackingRewardCfg.w_free_alternate_support
    free_support_lag_steps: int = sm_rew.TrackingRewardCfg.free_support_lag_steps
    free_push_enabled: bool = True
    free_push_dv_xy: float = 1.2
    free_push_dw: tuple[float, float, float] = (1.2, 1.2, 1.5)
    elbow_soft_upper: float = 1.30
    stand_pelvis_z: float = 0.757
    # Discrete Footstep-Walk mode (default off -> 100% backward compatible):
    footstep_walk: bool = False
    footstep_walk_reward_cfg: sm_rew.TrackingRewardCfg | None = None
    footstep_push_dv_xy: float = 0.45
    footstep_push_dw_max: tuple[float, float, float] = (0.45, 0.45, 0.60)
    footstep_root_tilt_threshold: float = 0.36  # 1 - cos(50.2 deg), tightened from 0.8 (78.5 deg)
    footstep_td_miss_threshold: float = 0.30  # [m] touchdown XY miss termination (<= 0 disables)
    footstep_td_miss_consecutive: int = 1
    footstep_body_contact_min_height: float = 0.12  # [m] knee/hand/elbow/torso low-height termination (<= 0 disables)
    footstep_stagger_episode_length: bool = True
    extra_command_kwargs: dict = field(default_factory=dict)


def _resolve_obs_history(a: SuperMimicEnvCfgArgs) -> int:
    if a.obs_history != 10:
        return int(a.obs_history)
    if a.history_length != 10:
        return int(a.history_length)
    return 15 if (a.omni_walk or a.free_walk or a.footstep_walk) else 10


def _build_footstep_command_cfg(
    a: SuperMimicEnvCfgArgs,
    pose_range: dict,
    vel_range: dict,
    locked_ids: tuple[int, ...],
) -> FootstepWalkCommandCfg:
    """Build ``FootstepWalkCommandCfg`` for discrete 17-D ``footstep_walk`` mode."""
    base_kwargs = {
        "entity_name": "robot",
        "anchor_body_name": ANCHOR_BODY,
        "root_body_name": ROOT_BODY,
        "body_names": TRACKED_BODIES,
        "pose_range": pose_range if a.reset_noise else {},
        "velocity_range": vel_range if a.reset_noise else {},
        "joint_position_range": (-0.1, 0.1) if a.reset_noise else (0.0, 0.0),
        "stand_pelvis_z": float(a.stand_pelvis_z),
        "locked_joint_ids": locked_ids,
    }
    if a.rough_flat:
        base_kwargs["reset_z_offset"] = compute_roughness_reset_z_clearance(
            a.max_roughness_m, base_offset_m=FootstepWalkCommandCfg.reset_z_offset
        )
    valid_names = {f.name for f in dataclasses.fields(FootstepWalkCommandCfg)}
    for k, v in a.extra_command_kwargs.items():
        if k in valid_names:
            base_kwargs[k] = v
    if a.rough_flat:
        base_kwargs["reset_z_offset"] = compute_roughness_reset_z_clearance(
            a.max_roughness_m, base_offset_m=float(base_kwargs["reset_z_offset"])
        )
    return FootstepWalkCommandCfg(**base_kwargs)  # type: ignore[arg-type]


def _build_free_command_cfg(
    a: SuperMimicEnvCfgArgs,
    pose_range: dict,
    vel_range: dict,
    locked_ids: tuple[int, ...],
) -> FreeVelocityCommandCfg:
    """Build ``FreeVelocityCommandCfg`` for Omni-Walk V2 (no motion library / synthesizer)."""
    base_kwargs = {
        "entity_name": "robot",
        "anchor_body_name": ANCHOR_BODY,
        "root_body_name": ROOT_BODY,
        "body_names": TRACKED_BODIES,
        "pose_range": pose_range if a.reset_noise else {},
        "velocity_range": vel_range if a.reset_noise else {},
        "joint_position_range": (-0.1, 0.1) if a.reset_noise else (0.0, 0.0),
        "stand_pelvis_z": float(a.stand_pelvis_z),
        "locked_joint_ids": locked_ids,
    }
    valid_names = {f.name for f in dataclasses.fields(FreeVelocityCommandCfg)}
    for k, v in a.extra_command_kwargs.items():
        if k in valid_names:
            base_kwargs[k] = v
    return FreeVelocityCommandCfg(**base_kwargs)  # type: ignore[arg-type]


def _build_omni_command_cfg(
    a: SuperMimicEnvCfgArgs,
    pose_range: dict,
    vel_range: dict,
    locked_ids: tuple[int, ...],
):
    """Build ``OmniVelocityMotionCommandCfg`` from ``vel_commands.py`` if present, else fallback cleanly."""
    common_kwargs = dict(
        npz_files=[str(f) for f in a.npz_files],
        anchor_body_name=ANCHOR_BODY,
        root_body_name=ROOT_BODY,
        body_names=TRACKED_BODIES,
        entity_name="robot",
        future_frames=a.future_frames,
        bin_frames=a.bin_frames,
        pose_range=pose_range if a.reset_noise else {},
        velocity_range=vel_range if a.reset_noise else {},
        joint_position_range=(-0.1, 0.1) if a.reset_noise else (0.0, 0.0),
        sampling_mode=a.sampling_mode,
        compact_library=a.compact_library,
        locked_joint_ids=locked_ids,
        feasible_refs=a.lock_waist and a.lock_waist_refs == "feasible",
        debug_vis=a.debug_vis,
        **a.extra_command_kwargs,
    )
    if not a.omni_walk:
        return MultiClipMotionCommandCfg(**common_kwargs)  # type: ignore[arg-type]

    try:
        from supermimic.envs.mdp.vel_commands import OmniVelocityMotionCommandCfg  # type: ignore[import-not-found]
    except ImportError:
        return MultiClipMotionCommandCfg(**common_kwargs)  # type: ignore[arg-type]

    valid_names = {f.name for f in dataclasses.fields(OmniVelocityMotionCommandCfg)}
    filtered = {k: v for k, v in common_kwargs.items() if k in valid_names}
    if "max_step_reward" in valid_names and "max_step_reward" not in a.extra_command_kwargs:
        rcfg = a.omni_reward_cfg or make_default_omni_reward_cfg(a, locked_ids)
        filtered["max_step_reward"] = rcfg.max_step_reward
    for k, v in a.extra_command_kwargs.items():
        if k in valid_names:
            filtered[k] = v
    return OmniVelocityMotionCommandCfg(**filtered)


def make_default_omni_reward_cfg(
    a: SuperMimicEnvCfgArgs,
    locked_ids: tuple[int, ...] = (),
) -> sm_rew.TrackingRewardCfg:
    """Default reconciled V1 omnidirectional walking reward configuration."""
    leg_ids, leg_thrs = sm_rew.leg_joint_vel_hinge_spec(vel_frac=0.70, knee_cap=a.joint_vel_hinge_thr)
    return sm_rew.TrackingRewardCfg(
        omni_walk=True,
        w_body_pos=0.6,
        w_body_ori=0.5,
        w_body_lin_vel=0.4,
        w_body_ang_vel=0.3,
        w_root_pos=0.0,
        w_root_ori=0.0,
        w_action_rate=-0.12,
        w_action_acc=-0.05,
        w_joint_limit=a.joint_limit_weight,
        locked_action_ids=locked_ids,
        w_locked_action=a.locked_action_weight if a.lock_waist else 0.0,
        w_tilt_hinge=a.tilt_hinge_weight if a.tilt_hinge_weight != 0.0 else -15.0,
        tilt_hinge_knee=a.tilt_hinge_knee,
        w_joint_torque=a.joint_torque_weight if a.joint_torque_weight != 0.0 else -0.02,
        w_joint_vel_hinge=a.joint_vel_hinge_weight if a.joint_vel_hinge_weight != 0.0 else -0.05,
        joint_vel_hinge_ids=leg_ids,
        joint_vel_hinge_thr=a.joint_vel_hinge_thr,
        joint_vel_hinge_thrs=leg_thrs,
        w_yaw_rate_hinge=0.0,
        w_omni_lin_vel=1.0,
        w_omni_ang_vel=1.0,
        w_omni_vel_win=-2.5,
        w_omni_upright=1.0,
        w_omni_slip=-0.5,
        w_omni_clear=-12.0,
        w_omni_stand=-0.8,
        w_yaw_err_hinge=-0.15,
        yaw_err_hinge_thr=0.60,
        w_gyro_sat_hinge=-0.10,
        gyro_sat_thr=a.yaw_rate_hinge_thr if a.yaw_rate_hinge_thr > 0 else 7.5,
    )


def make_default_free_walk_reward_cfg(
    a: SuperMimicEnvCfgArgs,
    locked_ids: tuple[int, ...] = (),
) -> sm_rew.TrackingRewardCfg:
    """Default Omni-Walk V2 (``free_walk``) reward configuration (Section 4)."""
    leg_ids, leg_thrs = sm_rew.leg_joint_vel_hinge_spec(vel_frac=0.70, knee_cap=a.joint_vel_hinge_thr)
    return sm_rew.TrackingRewardCfg(
        free_walk=True,
        omni_walk=False,
        stand_pelvis_z=float(a.stand_pelvis_z),
        w_free_lin_vel=1.0,
        w_free_ang_vel=1.0,
        w_free_vel_win=-2.0,
        w_free_stand=-1.0,
        w_world_upright=1.0,
        w_torso_ang_vel_xy=-0.35,
        w_waist_posture=-0.8,
        w_tilt_hinge=a.tilt_hinge_weight if a.tilt_hinge_weight != 0.0 else -20.0,
        tilt_hinge_knee=a.tilt_hinge_knee,
        w_elbow_hyperext=-8.0,
        elbow_cap_rad=float(a.elbow_soft_upper),
        w_arm_posture=-0.6,
        w_free_slip=-0.6,
        w_free_clear=-12.0,
        w_free_flight=a.free_flight_weight,
        w_free_alternate_support=a.free_alternate_support_weight,
        free_support_lag_steps=a.free_support_lag_steps,
        w_base_z_vel=-0.5,
        w_leg_sym_reg=-0.15,
        w_joint_limit=a.joint_limit_weight,
        w_action_rate=-0.12,
        w_action_acc=-0.05,
        w_joint_torque=a.joint_torque_weight if a.joint_torque_weight != 0.0 else -0.02,
        w_joint_vel_hinge=a.joint_vel_hinge_weight if a.joint_vel_hinge_weight != 0.0 else -0.05,
        joint_vel_hinge_ids=leg_ids,
        joint_vel_hinge_thr=a.joint_vel_hinge_thr,
        joint_vel_hinge_thrs=leg_thrs,
        w_gyro_sat_hinge=-0.10,
        gyro_sat_thr=a.yaw_rate_hinge_thr if a.yaw_rate_hinge_thr > 0 else 7.5,
        locked_action_ids=locked_ids,
        w_locked_action=a.locked_action_weight if a.lock_waist else 0.0,
    )


def make_default_footstep_walk_reward_cfg(
    a: SuperMimicEnvCfgArgs,
    locked_ids: tuple[int, ...] = (),
) -> sm_rew.TrackingRewardCfg:
    """Default Discrete Footstep-Walk (``footstep_walk``) differentiable reward configuration."""
    leg_ids, leg_thrs = sm_rew.leg_joint_vel_hinge_spec(vel_frac=0.70, knee_cap=a.joint_vel_hinge_thr)
    return sm_rew.TrackingRewardCfg(
        footstep_walk=True,
        free_walk=False,
        omni_walk=False,
        stand_pelvis_z=float(a.stand_pelvis_z),
        w_footstep_xy=1.5,
        w_footstep_zyaw=1.5,
        w_footstep_stance=1.0,
        w_footstep_clear=-250.0,
        w_footstep_touchdown=-2.5,
        w_footstep_slip=-0.8,
        w_footstep_ds_stand=-1.2,
        w_footstep_flight=-2.0,
        w_footstep_pelvis_yaw=-0.35,
        w_footstep_leg_posture=-0.15,
        footstep_ds_land_scale=0.12,
        w_world_upright=1.0,
        w_torso_ang_vel_xy=-0.35,
        w_waist_posture=-0.8,
        w_tilt_hinge=a.tilt_hinge_weight if a.tilt_hinge_weight != 0.0 else -20.0,
        tilt_hinge_knee=a.tilt_hinge_knee,
        w_elbow_hyperext=-8.0,
        elbow_cap_rad=float(a.elbow_soft_upper),
        w_arm_posture=-0.6,
        w_base_z_vel=-0.5,
        w_joint_limit=a.joint_limit_weight,
        w_action_rate=-0.12,
        w_action_acc=-0.05,
        w_joint_torque=a.joint_torque_weight if a.joint_torque_weight != 0.0 else -0.02,
        w_joint_vel_hinge=a.joint_vel_hinge_weight if a.joint_vel_hinge_weight != 0.0 else -0.05,
        joint_vel_hinge_ids=leg_ids,
        joint_vel_hinge_thr=a.joint_vel_hinge_thr,
        joint_vel_hinge_thrs=leg_thrs,
        w_gyro_sat_hinge=-0.10,
        gyro_sat_thr=a.yaw_rate_hinge_thr if a.yaw_rate_hinge_thr > 0 else 7.5,
        locked_action_ids=locked_ids,
        w_locked_action=a.locked_action_weight if a.lock_waist else 0.0,
    )


def make_env_cfg(a: SuperMimicEnvCfgArgs) -> ManagerBasedRlEnvCfg:
    if int(bool(a.omni_walk)) + int(bool(a.free_walk)) + int(bool(a.footstep_walk)) > 1:
        raise ValueError("SuperMimicEnvCfgArgs allows at most one of omni_walk, free_walk, footstep_walk")
    # ---------------------------------------------------------------- observations
    hist_len = _resolve_obs_history(a)
    noise = (lambda lo, hi: Unoise(n_min=lo, n_max=hi)) if a.obs_noise else (lambda lo, hi: None)
    if a.lock_waist:
        from supermimic.envs.lock_waist import LOCKED_JOINT_IDS, NUM_JOINTS

        assert a.lock_waist_refs in ("feasible", "original"), a.lock_waist_refs
        jnoise = lambda h: noise(
            tuple(0.0 if i in LOCKED_JOINT_IDS else -h for i in range(NUM_JOINTS)),
            tuple(0.0 if i in LOCKED_JOINT_IDS else h for i in range(NUM_JOINTS)),
        )
        joint_obs = {
            "joint_pos": ObservationTermCfg(func=sm_obs.joint_pos_rel_full, params={"biased": True}, noise=jnoise(0.01)),
            "joint_vel": ObservationTermCfg(func=sm_obs.joint_vel_rel_full, noise=jnoise(0.5)),
        }
        locked_ids = LOCKED_JOINT_IDS
    else:
        joint_obs = {
            "joint_pos": ObservationTermCfg(func=base_mdp.joint_pos_rel, params={"biased": True}, noise=noise(-0.01, 0.01)),
            "joint_vel": ObservationTermCfg(func=base_mdp.joint_vel_rel, noise=noise(-0.5, 0.5)),
        }
        locked_ids = ()
    if a.imu_sat_prob > 0.0:
        from supermimic.envs.imu_model import ImuBaseAngVel, ImuProjectedGravity

        imu_params = {"prob": a.imu_sat_prob, "gyro_limit": a.imu_gyro_limit, "accel_k_max": a.imu_accel_k_max}
        ang_vel_func, gravity_func = ImuBaseAngVel, ImuProjectedGravity
    else:
        imu_params = {}
        ang_vel_func, gravity_func = base_mdp.base_ang_vel, base_mdp.projected_gravity
    policy_terms = {
        **joint_obs,
        "base_ang_vel": ObservationTermCfg(func=ang_vel_func, params=dict(imu_params), noise=noise(-0.2, 0.2)),
        "projected_gravity": ObservationTermCfg(func=gravity_func, params=dict(imu_params), noise=noise(-0.05, 0.05)),
        "actions": ObservationTermCfg(func=base_mdp.last_action),
    }
    observations = {
        "policy": ObservationGroupCfg(
            terms=policy_terms,
            concatenate_terms=True,
            enable_corruption=a.obs_noise,
            history_length=hist_len,
            flatten_history_dim=True,
        ),
        "goal": ObservationGroupCfg(
            terms={
                "future_frames": ObservationTermCfg(func=sm_obs.goal_future_frames, params={"command_name": "motion"}),
                **(
                    {
                        "anchor_pos": ObservationTermCfg(func=track_mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=noise(-0.25, 0.25)),
                        "anchor_ori": ObservationTermCfg(func=track_mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=noise(-0.05, 0.05)),
                    }
                    if (a.anchor_obs and not a.free_walk and not a.footstep_walk)
                    else {}
                ),
            },
            concatenate_terms=True,
            enable_corruption=a.obs_noise,
        ),
    }

    # ---------------------------------------------------------------- actions
    actions = {
        "joint_pos": NoisyJointPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            scale={k: v for k, v in G1_ACTION_SCALE.items() if not (a.lock_waist and k in ("waist_roll_joint", "waist_pitch_joint"))},
            use_default_offset=True,
            noise_std=a.action_noise_std,
            locked_joint_ids=locked_ids,
            delay_substeps_max=a.dr_action_delay_substeps if a.domain_randomization else 0,
        )
    }

    # ---------------------------------------------------------------- commands
    pose_range = {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01), "roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.2, 0.2)}
    vel_range = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.2, 0.2), "roll": (-0.52, 0.52), "pitch": (-0.52, 0.52), "yaw": (-0.78, 0.78)}
    commands = {
        "motion": (
            _build_footstep_command_cfg(a, pose_range, vel_range, locked_ids)
            if a.footstep_walk
            else (
                _build_free_command_cfg(a, pose_range, vel_range, locked_ids)
                if a.free_walk
                else _build_omni_command_cfg(a, pose_range, vel_range, locked_ids)
            )
        ),
    }

    # ---------------------------------------------------------------- events (plan D8 + V1/V2 roughness/tribology)
    use_omni_trib = bool(a.omni_walk or a.free_walk or a.footstep_walk or a.rough_flat)
    events: dict[str, EventTermCfg] = {}
    if a.domain_randomization:
        events["base_com"] = EventTermCfg(
            mode="startup",
            func=dr.body_com_offset,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
                "operation": "add",
                "ranges": {0: (-0.025, 0.025), 1: (-0.05, 0.05), 2: (-0.05, 0.05)},
            },
        )
        events["encoder_bias"] = EventTermCfg(
            mode="reset",
            func=dr.encoder_bias,
            params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.01, 0.01)},
        )
        if use_omni_trib:
            events["foot_tribology"] = EventTermCfg(
                mode="step",
                func=SpatialFootTribology,
                params={"foot_geom_regex": FOOT_GEOM_REGEX, "entity_name": "robot", "max_roughness_m": a.max_roughness_m},
            )
            events["foot_impedance"] = EventTermCfg(
                mode="reset",
                func=foot_contact_impedance,
                params={"foot_geom_regex": FOOT_GEOM_REGEX, "entity_name": "robot"},
            )
            events["foot_micro_geom"] = EventTermCfg(
                mode="reset",
                func=foot_micro_geometry_dr,
                params={"foot_geom_regex": FOOT_GEOM_REGEX, "entity_name": "robot"},
            )
        else:
            events["foot_friction"] = EventTermCfg(
                mode="reset",
                func=dr.geom_friction,
                params={
                    "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOM_REGEX),
                    "operation": "abs",
                    "ranges": (0.3, 1.2),
                    "shared_random": True,
                },
            )
        if a.dr_kp_range is not None:
            events["pd_gains"] = EventTermCfg(
                mode="reset",
                func=dr.pd_gains,
                params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)), "kp_range": tuple(a.dr_kp_range), "kd_range": (1.0, 1.0)},
            )
        if a.dr_torso_mass_add is not None:
            events["torso_mass"] = EventTermCfg(
                mode="reset",
                func=dr.body_mass,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)), "operation": "add", "ranges": tuple(a.dr_torso_mass_add)},
            )
        if a.dr_waist_roll_damping is not None:
            events["waist_roll_damping"] = EventTermCfg(
                mode="reset",
                func=dr.joint_damping,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=("waist_roll_joint",)), "operation": "abs", "ranges": tuple(a.dr_waist_roll_damping)},
            )
        if a.dr_waist_roll_friction is not None:
            events["waist_roll_friction"] = EventTermCfg(
                mode="reset",
                func=dr.joint_friction,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=("waist_roll_joint",)), "operation": "abs", "ranges": tuple(a.dr_waist_roll_friction)},
            )
        if a.dr_knee_effort_scale is not None:
            events["knee_effort"] = EventTermCfg(
                mode="reset",
                func=sm_ev.joint_effort_limit_scale,
                params={"joint_names": ("left_knee_joint", "right_knee_joint"), "scale_range": tuple(a.dr_knee_effort_scale)},
            )
        if a.dr_push_prob > 0.0:
            events["pelvis_push"] = EventTermCfg(
                mode="step",
                func=sm_ev.PelvisPushWindow,
                params={
                    "prob": a.dr_push_prob,
                    "frames": tuple(a.dr_push_frames),
                    "steps": tuple(a.dr_push_steps),
                    "force_max": tuple(a.dr_push_force),
                    "torque_max": tuple(a.dr_push_torque),
                    "clip_names": tuple(a.dr_push_clips),
                    "body_name": ROOT_BODY,
                    "command_name": "motion",
                },
            )
    else:
        events["foot_friction"] = EventTermCfg(
            mode="startup",
            func=dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOM_REGEX),
                "operation": "abs",
                "ranges": (1.0, 1.0),
                "shared_random": True,
            },
        )

    if use_omni_trib:
        events["foot_ground_contacts"] = EventTermCfg(
            mode="step",
            func=FootGroundContactTracker,
            params={"sensor_name": FEET_GROUND_CONTACT_SENSOR_NAME},
        )

    if a.rough_flat:
        events["roughness_z_clearance"] = EventTermCfg(
            mode="reset",
            func=roughness_reset_z_clearance,
            params={
                "z_clearance_m": compute_roughness_reset_z_clearance(a.max_roughness_m),
                "entity_name": "robot",
            },
        )

    if a.omni_walk:
        events["omni_reward_tracker_reset"] = EventTermCfg(
            mode="reset",
            func=sm_rew.reset_omni_reward_tracker,
            params={},
        )

    if a.free_walk:
        events["free_walk_reward_tracker_reset"] = EventTermCfg(
            mode="reset",
            func=sm_rew.reset_free_walk_reward_tracker,
            params={},
        )
        if a.free_push_enabled:
            events["random_velocity_impulse"] = EventTermCfg(
                mode="step",
                func=sm_ev.RandomVelocityImpulse,
                params={
                    "dv_xy_max": float(a.free_push_dv_xy),
                    "dw_max": tuple(float(x) for x in a.free_push_dw),
                    "entity_name": "robot",
                },
            )

    if a.footstep_walk:
        events["footstep_walk_reward_tracker_reset"] = EventTermCfg(
            mode="reset",
            func=sm_rew.reset_footstep_walk_reward_tracker,
            params={},
        )
        events["footstep_term_stats"] = EventTermCfg(
            mode="step",
            func=sm_ev.FootstepTerminationStats,
            params={},
        )
        if a.footstep_stagger_episode_length and a.reset_noise:
            events["footstep_stagger_episode_length"] = EventTermCfg(
                mode="step",
                func=sm_ev.StaggerInitialEpisodeLength,
                params={"min_envs": 8},
            )
        if a.free_push_enabled:
            fs_dv_cap = max(0.0, float(a.footstep_push_dv_xy))
            fs_dv_max = min(max(0.0, float(a.free_push_dv_xy)), fs_dv_cap)
            if fs_dv_max <= 0.0:
                fs_dw_clamp = (0.0, 0.0, 0.0)
                fs_dw_max = (0.0, 0.0, 0.0)
            else:
                fs_dw_clamp = tuple(max(0.0, float(c)) for c in a.footstep_push_dw_max)
                fs_dw_max = tuple(
                    min(max(0.0, float(x)), c)
                    for x, c in zip(a.free_push_dw, fs_dw_clamp, strict=True)
                )
            events["random_velocity_impulse"] = EventTermCfg(
                mode="step",
                func=sm_ev.RandomVelocityImpulse,
                params={
                    "dv_xy_max": fs_dv_max,
                    "dv_xy_clamp": fs_dv_cap,
                    "dw_max": fs_dw_max,
                    "dw_clamp": fs_dw_clamp,
                    "entity_name": "robot",
                    "command_name": "motion",
                    "replan_on_push": True,
                    "enabled": fs_dv_max > 0.0,
                },
            )

    # ---------------------------------------------------------------- rewards
    if a.footstep_walk:
        rcfg = a.footstep_walk_reward_cfg or make_default_footstep_walk_reward_cfg(a, locked_ids)
        fs_terms = (
            *sm_rew.FOOTSTEP_WALK_REWARD_NAMES,
            *(("locked_action_l2",) if (rcfg.w_locked_action != 0.0 and rcfg.locked_action_ids) else ()),
        )
        rewards = {
            tname: RewardTermCfg(
                func=sm_rew.footstep_walk_reward_term_unscaled,
                weight=1.0,
                params={
                    "term_name": tname,
                    "command_name": "motion",
                    "reward_cfg": rcfg,
                    "tracked_bodies": TRACKED_BODIES,
                },
            )
            for tname in fs_terms
        }
    elif a.free_walk:
        rcfg = a.free_walk_reward_cfg or make_default_free_walk_reward_cfg(a, locked_ids)
        rewards = {
            tname: RewardTermCfg(
                func=sm_rew.free_walk_reward_term_unscaled,
                weight=1.0,
                params={
                    "term_name": tname,
                    "command_name": "motion",
                    "reward_cfg": rcfg,
                    "tracked_bodies": TRACKED_BODIES,
                },
            )
            for tname in sm_rew.FREE_WALK_REWARD_NAMES
        }
    elif not a.omni_walk:
        rewards = {
            "motion_global_root_pos": RewardTermCfg(func=track_mdp.motion_global_anchor_position_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.3}),
            "motion_global_root_ori": RewardTermCfg(func=track_mdp.motion_global_anchor_orientation_error_exp, weight=0.5, params={"command_name": "motion", "std": 0.4}),
            "motion_body_pos": RewardTermCfg(func=track_mdp.motion_relative_body_position_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.3}),
            "motion_body_ori": RewardTermCfg(func=track_mdp.motion_relative_body_orientation_error_exp, weight=1.0, params={"command_name": "motion", "std": 0.4}),
            "motion_body_lin_vel": RewardTermCfg(func=track_mdp.motion_global_body_linear_velocity_error_exp, weight=1.0, params={"command_name": "motion", "std": 1.0}),
            "motion_body_ang_vel": RewardTermCfg(func=track_mdp.motion_global_body_angular_velocity_error_exp, weight=1.0, params={"command_name": "motion", "std": 3.14}),
            "action_rate_l2": RewardTermCfg(func=base_mdp.action_rate_l2, weight=-0.1),
            "joint_limit": RewardTermCfg(func=base_mdp.joint_pos_limits, weight=a.joint_limit_weight, params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))}),
        }
        if a.tilt_hinge_weight != 0.0:
            rewards["tilt_hinge"] = RewardTermCfg(func=sm_rew.tilt_hinge, weight=a.tilt_hinge_weight, params={"command_name": "motion", "knee": a.tilt_hinge_knee})
        if a.yaw_rate_hinge_weight != 0.0:
            rewards["yaw_rate_hinge"] = RewardTermCfg(func=sm_rew.yaw_rate_hinge, weight=-abs(a.yaw_rate_hinge_weight), params={"thr": a.yaw_rate_hinge_thr})
        if a.lock_waist and a.locked_action_weight != 0.0:
            rewards["locked_action_l2"] = RewardTermCfg(func=sm_rew.locked_action_l2, weight=a.locked_action_weight, params={"action_ids": locked_ids})
    else:
        rcfg = a.omni_reward_cfg or make_default_omni_reward_cfg(a, locked_ids)
        omni_terms = (
            "omni_lin_vel",
            "omni_ang_vel",
            "omni_vel_win",
            "omni_upright",
            "motion_body_pos",
            "motion_body_ori",
            "motion_body_lin_vel",
            "motion_body_ang_vel",
            "omni_slip",
            "omni_clear",
            "omni_stand",
            "action_rate_l2",
            "action_acc_l2",
            "joint_limit",
            "tilt_hinge",
            "joint_torque",
            "joint_vel_hinge",
            "yaw_err_hinge",
            "gyro_sat_hinge",
            *(("locked_action_l2",) if (a.lock_waist and a.locked_action_weight != 0.0) else ()),
        )
        rewards = {
            tname: RewardTermCfg(
                func=sm_rew.omni_reward_term_unscaled,
                weight=1.0,
                params={
                    "term_name": tname,
                    "command_name": "motion",
                    "reward_cfg": rcfg,
                    "tracked_bodies": TRACKED_BODIES,
                },
            )
            for tname in omni_terms
        }

    # ---------------------------------------------------------------- terminations
    tilt_thr = (
        float(a.footstep_root_tilt_threshold)
        if (a.footstep_walk and a.root_tilt_threshold == 0.8)
        else float(a.root_tilt_threshold)
    )
    terminations = {
        "time_out": TerminationTermCfg(func=base_mdp.time_out, time_out=True),
        "clip_end": TerminationTermCfg(
            func=_safe_clip_end if (a.omni_walk or a.free_walk or a.footstep_walk) else sm_term.clip_end,
            params={"command_name": "motion"},
            time_out=True,
        ),
        "root_height": TerminationTermCfg(func=sm_term.bad_root_height, params={"command_name": "motion", "threshold": a.root_height_threshold}),
        "root_tilt": TerminationTermCfg(func=sm_term.bad_root_tilt, params={"command_name": "motion", "threshold": tilt_thr}),
    }
    if a.footstep_walk:
        if a.footstep_td_miss_threshold > 0.0:
            terminations["footstep_td_miss"] = TerminationTermCfg(
                func=sm_term.footstep_touchdown_miss,
                params={
                    "command_name": "motion",
                    "threshold": float(a.footstep_td_miss_threshold),
                    "max_consecutive": int(a.footstep_td_miss_consecutive),
                },
            )
        if a.footstep_body_contact_min_height > 0.0:
            terminations["undesirable_body_contact"] = TerminationTermCfg(
                func=sm_term.undesirable_body_contact,
                params={
                    "body_names": sm_term.FOOTSTEP_UNDESIRABLE_CONTACT_BODIES,
                    "min_height": float(a.footstep_body_contact_min_height),
                    "entity_name": "robot",
                },
            )

    recorders = {}
    if a.record_transitions:
        recorders["replay"] = ReplayRecorderCfg(
            params={
                "capacity": a.replay_capacity,
                "foot_geom_regex": FOOT_GEOM_REGEX,
                "com_body_name": "torso_link",
                "omni_walk": a.omni_walk,
                "free_walk": a.free_walk,
                "footstep_walk": a.footstep_walk,
                **({"support_lag_steps": rcfg.free_support_lag_steps} if a.free_walk else {}),
            }
        )

    terrain_cfg = (
        build_flat_roughness_terrain_cfg(a.max_roughness_m)
        if a.rough_flat
        else TerrainEntityCfg(terrain_type="plane")
    )
    if use_omni_trib:
        sim_cfg = QuietSimulationCfg(
            nconmax=80,
            njmax=384,
            mujoco=MujocoCfg(
                timestep=0.005,
                iterations=10,
                ls_iterations=20,
                ccd_iterations=50,
                cone="elliptic",
                impratio=5.0,
            ),
        )
    else:
        sim_cfg = QuietSimulationCfg(
            nconmax=35,
            njmax=250,
            mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
        )

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=terrain_cfg,
            num_envs=a.num_envs,
            entities={
                "robot": robot_cfg(
                    a.lock_waist,
                    (a.waist_coupling_k, a.waist_coupling_c) if a.waist_coupling else None,
                    a.waist_roll_range,
                    elliptic_condim6=use_omni_trib,
                    template_z_clearance=(max(0.002, float(a.max_roughness_m)) * 2.0 + 0.010) if a.rough_flat else 0.0,
                )
            },
            sensors=(build_feet_ground_contact_sensor_cfg(),) if use_omni_trib else (),
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        recorders=recorders,
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot", body_name="torso_link", distance=2.8, fovy=55.0, elevation=-5.0, azimuth=120.0),
        sim=sim_cfg,
        decimation=4,
        episode_length_s=a.episode_length_s,
        seed=a.seed,
    )
    return cfg


def _apply_template_z_clearance(spec, dz: float):
    """Raise template root body Z on MjSpec so Simulation.__init__'s pre-reset mj_forward clears rough heightfields."""
    for b in spec.bodies:
        if (b.name or "").split("/")[-1] == ROOT_BODY:
            b.pos = [float(b.pos[0]), float(b.pos[1]), float(b.pos[2]) + float(dz)]
            return spec
    raise ValueError(f"_apply_template_z_clearance: body {ROOT_BODY!r} not found in MjSpec")


def robot_cfg(
    lock_waist: bool = False,
    waist_coupling: tuple[float, float] | None = None,
    waist_roll_range: float | None = None,
    elliptic_condim6: bool = False,
    template_z_clearance: float = 0.0,
):
    """G1 entity cfg with opt-in waist coupling, widened waist-roll range, and 6D elliptic foot contacts."""
    if lock_waist:
        if waist_coupling is not None:
            raise ValueError("--env.waist-coupling needs the unlocked waist (not --env.lock-waist)")
        if waist_roll_range is not None:
            raise ValueError("--env.waist-roll-range needs the unlocked waist (not --env.lock-waist)")
        from supermimic.envs.lock_waist import get_g1_lock_waist_robot_cfg

        cfg = get_g1_lock_waist_robot_cfg()
    else:
        cfg = get_g1_robot_cfg()
        if waist_coupling is not None:
            from supermimic.deploy.waist_coupling import add_waist_coupling

            base_spec_fn, (k, c) = cfg.spec_fn, waist_coupling
            cfg.spec_fn = lambda: add_waist_coupling(base_spec_fn(), k, c)
        if waist_roll_range is not None:
            from supermimic.deploy.waist_roll import set_waist_roll_range

            spec_fn_wr, r = cfg.spec_fn, float(waist_roll_range)
            cfg.spec_fn = lambda: set_waist_roll_range(spec_fn_wr(), r)
    if elliptic_condim6:
        spec_fn_c6 = cfg.spec_fn
        cfg.spec_fn = lambda: apply_foot_elliptic_condim6(spec_fn_c6(), FOOT_GEOM_REGEX, set_option=False)
    if template_z_clearance > 0.0:
        spec_fn_zc, dz = cfg.spec_fn, float(template_z_clearance)
        cfg.spec_fn = lambda: _apply_template_z_clearance(spec_fn_zc(), dz)
    return cfg


def keep_nominal_waist_roll_soft_limits(env: ManagerBasedRlEnv) -> None:
    """With a widened waist-roll range: reset the entity's waist-roll soft limits to nominal (+-0.52 x soft factor)."""
    from supermimic.deploy.waist_roll import NOMINAL_RANGE, ROLL

    robot = env.scene["robot"]
    names = [n.split("/")[-1] for n in robot.joint_names]
    j = names.index(ROLL)
    f = float(robot.cfg.articulation.soft_joint_pos_limit_factor)
    robot.data.soft_joint_pos_limits[:, j, 0] = -f * NOMINAL_RANGE
    robot.data.soft_joint_pos_limits[:, j, 1] = f * NOMINAL_RANGE


def apply_elbow_soft_upper_limit(env: ManagerBasedRlEnv, elbow_soft_upper: float = 1.30) -> None:
    """Asymmetrically tighten G1 left/right elbow soft upper limit to prevent hyperextension (> +1.57 rad)."""
    robot = env.scene["robot"]
    names = [n.split("/")[-1] for n in robot.joint_names]
    elbow_ids = [names.index(j) for j in ("left_elbow_joint", "right_elbow_joint") if j in names]
    if elbow_ids:
        robot.data.soft_joint_pos_limits[:, elbow_ids, 1] = float(elbow_soft_upper)


def make_env(a: SuperMimicEnvCfgArgs, device: str = "cuda:0") -> ManagerBasedRlEnv:
    from mjlab.utils.torch import configure_torch_backends

    configure_torch_backends()
    if a.lock_waist and (a.waist_roll_range is not None or a.dr_waist_roll_damping is not None or a.dr_waist_roll_friction is not None):
        raise ValueError("waist_roll_range / dr_waist_roll_* need the unlocked waist (not lock_waist)")
    env = ManagerBasedRlEnv(make_env_cfg(a), device=device)
    if a.waist_roll_range is not None and not a.waist_roll_model_soft_limits:
        keep_nominal_waist_roll_soft_limits(env)
    if a.free_walk or a.footstep_walk:
        apply_elbow_soft_upper_limit(env, a.elbow_soft_upper)
    return env
