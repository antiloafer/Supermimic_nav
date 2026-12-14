"""All training configuration in one dataclass tree (tyro-friendly)."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from supermimic.envs.mdp.rewards import TrackingRewardCfg
from supermimic.imagination.policy_trainer import PolicyTrainerCfg
from supermimic.imagination.sampler_rl_trainer import FootstepSamplerRLCfg
from supermimic.policy.footstep_planner_net import FootstepSamplerNetCfg
from supermimic.policy.nets import CriticCfg, PolicyCfg
from supermimic.training.schedule import (
    FootstepCurriculumCfg,
    FreeWalkCurriculumCfg,
    Gen2MixedCmdCfg,
)
from supermimic.training.stability import StabilityCfg
from supermimic.world_model.landability import LandabilityCfg
from supermimic.world_model.wm_trainer import WMTrainerCfg
from supermimic.world_model.world_model import WorldModelCfg

try:
    from supermimic.policy.amp import AMPCfg
except ImportError:
    @dataclass
    class AMPCfg:  # type: ignore[no-redef]
        amp_library: Path | None = Path("data/library/amp_loco_v2.pt")
        hidden: tuple[int, ...] = (512, 256)
        lr: float = 1e-4
        gp_weight: float = 10.0
        batch_size: int = 2048
        batches_per_update: int = 4
        grad_clip: float = 1.0


_DEFAULT_AMP_LIBRARY = Path("data/library/amp_loco_v2.pt")


def cli_has_flag(prefix: str, field_name: str, argv: Sequence[str] | None = None) -> bool:
    """Check whether tyro CLI argv explicitly set ``--<prefix>.<kebab>`` or ``--<prefix>.no-<kebab>``."""
    args = sys.argv[1:] if argv is None else argv
    p = prefix.replace("_", "-")
    f = field_name.replace("_", "-")
    targets = (f"--{p}.{f}", f"--{p}.no-{f}") if p else (f"--{f}", f"--no-{f}")
    for tok in args:
        head = tok.split("=", 1)[0].replace("_", "-")
        if head in targets:
            return True
    return False


def _detect_tyro_cli_argv() -> tuple[str, ...] | None:
    """Return active CLI argv tuple when constructed inside ``tyro.cli(...)``, else ``None``."""
    frame = inspect.currentframe()
    try:
        while frame is not None:
            mod = frame.f_globals.get("__name__", "")
            if mod.startswith("tyro") and frame.f_code.co_name == "cli" and "args" in frame.f_locals:
                raw_args = frame.f_locals["args"]
                if raw_args is None:
                    return tuple(sys.argv[1:])
                if isinstance(raw_args, Sequence) and not isinstance(raw_args, (str, bytes)):
                    return tuple(str(x) for x in raw_args)
                return ()
            frame = frame.f_back
        return None
    finally:
        del frame


@dataclass
class DataCfg:
    npz_dir: Path = Path("data/npz/lafan1")
    clips: list[str] | None = None  # None = all npz in npz_dir
    limit: int | None = None
    manifest: Path | None = None  # csv with name,keep (filter_bones_seed.py output)
    library: Path | None = None  # packed compact library (.pt from build_library.py); overrides npz_dir


@dataclass
class EnvCfg:
    num_envs: int = 4096
    episode_length_s: float = 10.0
    action_noise_std: float = 0.1
    obs_noise: bool = True
    reset_noise: bool = True
    domain_randomization: bool = True
    sampling_mode: str = "return"
    replay_capacity: int = 1000
    future_frames: int = 10
    compact_library: bool = False
    anchor_obs: bool = False
    # V1 Omnidirectional Agile Walking (default off: preserves 100% legacy behaviour).
    omni_walk: bool = False
    # V2 Free-Walk: pure 3D velocity command + lower-body AMP + dual impulse (default off).
    free_walk: bool = False
    # Discrete 17-D Footstep-Walk: stance-relative discrete footsteps + 84-D DCM Critic (default off).
    footstep_walk: bool = False
    free_flight_weight: float = TrackingRewardCfg.w_free_flight
    free_alternate_support_weight: float = TrackingRewardCfg.w_free_alternate_support
    free_support_lag_steps: int = TrackingRewardCfg.free_support_lag_steps
    free_push_enabled: bool = True
    free_push_dv_xy: float = 1.2
    footstep_push_dv_xy: float = 0.45  # capturable push limit when footstep_curriculum.enable_push=True
    footstep_push_dw_max: tuple[float, float, float] = (0.45, 0.45, 0.60)  # angular push cap aligned with root_tilt=0.36
    free_push_dw: tuple[float, float, float] = (1.2, 1.2, 1.5)
    elbow_soft_upper: float = 1.30
    stand_pelvis_z: float = 0.757
    obs_history: int = 10
    rough_flat: bool = False
    max_roughness_m: float = 0.008
    curriculum_stages: tuple[int, int, int] = (20_000, 30_000, 40_000)
    # Waist-locked G1 (real robot mode_machine 6, "g1_29dof_lock_waist_rev_1_0"): waist roll/pitch removed from the
    # simulated model, 29-d action/observation interface unchanged (actions 13/14 ignored, q/dq 13/14 read 0).
    lock_waist: bool = False
    lock_waist_refs: str = "feasible"  # feasible: ref waist roll/pitch (+ rates) = 0, bodies by FK | original
    locked_action_weight: float = -0.1  # reward weight of a_13^2 + a_14^2 (dt-scaled like every term)
    # DEVIATION from the paper when True (default off): real-G1 waist roll/pitch coupling (parallel linkage) as a physics
    # constraint |roll| + k |pitch| <= c (two limited fixed tendons, supermimic.deploy.waist_coupling; joint ranges
    # unchanged). k, c fitted on the real deploy logs (2026-10-26). Simulator only: world model / imagination unchanged
    # (the world model learns the constraint from the simulator transitions).
    waist_coupling: bool = False
    waist_coupling_k: float = 1.4
    waist_coupling_c: float = 0.95
    # DEVIATION from the paper when set (default off): waist_roll_joint range +-waist_roll_range [rad] in the simulator
    # MJCF instead of +-0.52 (the real G1 reaches |roll| 0.70; supermimic.deploy.waist_roll).
    waist_roll_range: float | None = None
    waist_roll_model_soft_limits: bool = False
    dr_waist_roll_damping: tuple[float, float] | None = None
    dr_waist_roll_friction: tuple[float, float] | None = None
    tilt_hinge_weight: float = 0.0
    tilt_hinge_knee: float = 0.21
    joint_torque_weight: float = 0.0
    joint_torque_jw: tuple[tuple[str, float], ...] = (
        ("waist_roll_joint", 2.0), ("waist_pitch_joint", 2.0), ("waist_yaw_joint", 1.0),
        ("left_knee_joint", 1.0), ("right_knee_joint", 1.0), ("left_hip_roll_joint", 0.5), ("right_hip_roll_joint", 0.5),
    )
    joint_torque_jw_default: float = 0.1
    joint_vel_hinge_weight: float = 0.0
    joint_vel_hinge_joints: tuple[str, ...] = ("left_knee_joint", "right_knee_joint")
    joint_vel_hinge_thr: float = 12.0
    yaw_rate_hinge_weight: float = 0.0
    yaw_rate_hinge_thr: float = 7.5
    imu_sat_prob: float = 0.0
    imu_gyro_limit: float = 8.727
    imu_accel_k_max: float = 0.5
    imu_init_tilt_deg: float = 8.0
    dr_kp_range: tuple[float, float] | None = None
    dr_torso_mass_add: tuple[float, float] | None = None
    dr_action_delay_substeps: int = 0
    dr_knee_effort_scale: tuple[float, float] | None = None
    dr_push_prob: float = 0.0
    dr_push_frames: tuple[int, int] = (690, 730)
    dr_push_steps: tuple[int, int] = (2, 10)
    dr_push_force: tuple[float, float, float] = (60.0, 60.0, 30.0)
    dr_push_torque: tuple[float, float, float] = (8.0, 8.0, 8.0)
    dr_push_clips: tuple[str, ...] = ()
    sampler_gmax_mode: str = "horizon"
    sampler_softmax_temp: float = 25.0
    sampler_ema_alpha: float = 0.05
    sampler_count_warmstart: bool = True
    sampler_hard_clip_cap: float = 0.0
    fail_reset_frac: float = 0.0
    fail_reset_list: Path | None = None
    fail_reset_window_s: float = 3.0
    real_reset_file: Path | None = None
    real_reset_prob: float = 0.0
    real_reset_vel: str = "mix"
    real_reset_dz: tuple[float, float] = (-0.01, 0.01)
    real_reset_dvz: float = 0.2
    real_reset_tilt_deg: float = 3.0
    real_reset_joint_pos_noise: float = 0.02
    real_reset_joint_vel_noise: float = 0.3

    def __post_init__(self) -> None:
        if int(bool(self.omni_walk)) + int(bool(self.free_walk)) + int(bool(self.footstep_walk)) > 1:
            raise ValueError("EnvCfg allows at most one of omni_walk, free_walk, footstep_walk")
        if (self.omni_walk or self.free_walk or self.footstep_walk) and self.obs_history == 10:
            self.obs_history = 15
        if self.fail_reset_frac > 0 and self.fail_reset_list is None:
            raise ValueError(f"--env.fail-reset-frac {self.fail_reset_frac} > 0 needs --env.fail-reset-list")
        if self.real_reset_prob > 0 and self.real_reset_file is None:
            raise ValueError(f"--env.real-reset-prob {self.real_reset_prob} > 0 needs --env.real-reset-file")
        if not 0.0 <= self.real_reset_prob <= 1.0 or not 0.0 <= self.dr_push_prob <= 1.0:
            raise ValueError("--env.real-reset-prob / --env.dr-push-prob must be in [0, 1]")
        if self.real_reset_vel not in ("clip", "foot", "mix"):
            raise ValueError(f"--env.real-reset-vel {self.real_reset_vel!r} not in clip|foot|mix")
        if self.waist_roll_range is not None and not self.waist_roll_range > 0:
            raise ValueError(f"--env.waist-roll-range {self.waist_roll_range} must be > 0")
        if self.lock_waist and (self.waist_roll_range is not None or self.dr_waist_roll_damping is not None or self.dr_waist_roll_friction is not None):
            raise ValueError("--env.waist-roll-range / --env.dr-waist-roll-* need the unlocked waist (not --env.lock-waist)")
        for n in ("dr_waist_roll_damping", "dr_waist_roll_friction"):
            r = getattr(self, n)
            if r is not None and not 0.0 <= r[0] <= r[1]:
                raise ValueError(f"--env.{n.replace('_', '-')} {r}: needs 0 <= lo <= hi")
        if not 0.0 <= self.imu_sat_prob <= 1.0:
            raise ValueError(f"--env.imu-sat-prob {self.imu_sat_prob} not in [0, 1]")


@dataclass
class ScheduleCfg:
    total_iterations: int = 320_000  # env steps (plan D12 reading A)
    updates_per_env_step: float = 0.4  # UTD
    policy_updates_per_wm_update: int = 1
    warmup_iterations: int = 40  # env steps before the first update (fills k-step windows)
    lr_final_ratio: float = 0.03
    wm_lr_final_ratio: float | None = None  # defaults to lr_final_ratio when None
    lr_decay_fraction: float = 250_000 / 320_000
    lr_warmup_updates: int = 0
    critic_warmup_updates: int = 0
    wm_backbone_warmup_iters: int = 0
    wm_backbone_warmup_scale: float = 1.0
    action_noise_final: float | None = None
    log_interval: int = 50  # iterations
    checkpoint_interval: int = 4000  # iterations
    max_hours: float | None = None
    stop_at_iteration: int | None = None  # Absolute stop only, independent of schedule progress.
    lr_constant: float | None = None


@dataclass
class TrainConfig:
    run_name: str = "debug"
    log_root: Path = Path("logs")
    seed: int = 0
    device: str = "cuda:0"
    data: DataCfg = field(default_factory=DataCfg)
    env: EnvCfg = field(default_factory=EnvCfg)
    world_model: WorldModelCfg = field(default_factory=WorldModelCfg)
    wm_trainer: WMTrainerCfg = field(default_factory=WMTrainerCfg)
    landability: LandabilityCfg = field(default_factory=LandabilityCfg)
    footstep_sampler: FootstepSamplerNetCfg = field(default_factory=FootstepSamplerNetCfg)
    footstep_sampler_rl: FootstepSamplerRLCfg = field(default_factory=FootstepSamplerRLCfg)
    policy: PolicyCfg = field(default_factory=PolicyCfg)
    critic: CriticCfg = field(default_factory=CriticCfg)
    policy_trainer: PolicyTrainerCfg = field(default_factory=PolicyTrainerCfg)
    schedule: ScheduleCfg = field(default_factory=ScheduleCfg)
    stability: StabilityCfg = field(default_factory=StabilityCfg)
    resume: Path | None = None
    resume_reset_sampler: bool = False
    # V1 Omnidirectional Agile Walking preset & layer-0 warm-start checkpoint.
    omni_walk: bool = False
    warmstart_ckpt: Path | None = None
    # V2 Free-Walk preset, lower-body AMP config, continuous curriculum, and WM-only warm-start checkpoint.
    free_walk: bool = False
    # Discrete 17-D Footstep-Walk preset and curriculum.
    footstep_walk: bool = False
    amp: AMPCfg = field(default_factory=AMPCfg)
    free_curriculum: FreeWalkCurriculumCfg = field(default_factory=FreeWalkCurriculumCfg)
    footstep_curriculum: FootstepCurriculumCfg = field(default_factory=FootstepCurriculumCfg)
    gen2_mixed_cmd: Gen2MixedCmdCfg = field(default_factory=Gen2MixedCmdCfg)
    warmstart_wm_ckpt: Path | None = None
    warmstart_free_ckpt: Path | None = None

    def apply_omni_walk_preset(self) -> None:
        if (
            self.free_walk
            or self.env.free_walk
            or self.policy.free_walk
            or self.critic.free_walk
            or self.policy_trainer.free_walk
            or self.footstep_walk
            or self.env.footstep_walk
            or self.policy.footstep_walk
            or self.critic.footstep_walk
            or self.policy_trainer.footstep_walk
        ):
            raise ValueError("omni_walk, free_walk, and footstep_walk are mutually exclusive")
        self.omni_walk = True
        self.env.omni_walk = True
        if self.env.obs_history == 10:
            self.env.obs_history = 15
        self.env.rough_flat = True
        if not self.env.lock_waist:
            self.env.waist_coupling = True
            if self.env.waist_roll_range is None:
                self.env.waist_roll_range = 0.72
            if self.env.dr_waist_roll_damping is None:
                self.env.dr_waist_roll_damping = (0.0, 3.6)
            if self.env.dr_waist_roll_friction is None:
                self.env.dr_waist_roll_friction = (0.0, 2.0)
        if self.env.dr_kp_range is None:
            self.env.dr_kp_range = (0.85, 1.15)
        if self.env.dr_torso_mass_add is None:
            self.env.dr_torso_mass_add = (0.0, 1.8)
        if self.env.dr_action_delay_substeps == 0:
            self.env.dr_action_delay_substeps = 4
        if self.env.imu_sat_prob == 0.0:
            self.env.imu_sat_prob = 0.75
        if self.env.tilt_hinge_weight == 0.0:
            self.env.tilt_hinge_weight = -20.0
        if self.env.joint_torque_weight == 0.0:
            self.env.joint_torque_weight = -0.02
        if self.env.joint_vel_hinge_weight == 0.0:
            self.env.joint_vel_hinge_weight = -0.05
        self.env.__post_init__()

        self.world_model.omni_walk = True
        self.world_model.__post_init__()

        self.policy.omni_walk = True
        self.policy.history = self.env.obs_history
        self.policy.goal_dim = self.env.future_frames * 68 + self.policy.cmd_dim
        self.policy.__post_init__()

        self.critic.omni_walk = True
        self.critic.__post_init__()

        self.policy_trainer.omni_walk = True
        self.policy_trainer.history = self.env.obs_history
        if self.policy_trainer.batch_size == 4096:
            self.policy_trainer.batch_size = 2048
        self.policy_trainer.__post_init__()

        if self.schedule.total_iterations == 320_000:
            self.schedule.total_iterations = 55_000

    def apply_free_walk_preset(self) -> None:
        if (
            self.omni_walk
            or self.env.omni_walk
            or self.policy.omni_walk
            or self.critic.omni_walk
            or self.policy_trainer.omni_walk
            or self.footstep_walk
            or self.env.footstep_walk
            or self.policy.footstep_walk
            or self.critic.footstep_walk
            or self.policy_trainer.footstep_walk
        ):
            raise ValueError("free_walk, omni_walk, and footstep_walk are mutually exclusive")
        self.free_walk = True
        self.env.free_walk = True
        if self.env.obs_history == 10:
            self.env.obs_history = 15
        self.env.rough_flat = True
        if not self.env.lock_waist:
            self.env.waist_coupling = True
            if self.env.waist_roll_range is None:
                self.env.waist_roll_range = 0.72
            if self.env.dr_waist_roll_damping is None:
                self.env.dr_waist_roll_damping = (0.0, 3.6)
            if self.env.dr_waist_roll_friction is None:
                self.env.dr_waist_roll_friction = (0.0, 2.0)
        if self.env.dr_kp_range is None:
            self.env.dr_kp_range = (0.85, 1.15)
        if self.env.dr_torso_mass_add is None:
            self.env.dr_torso_mass_add = (0.0, 1.8)
        if self.env.dr_action_delay_substeps == 0:
            self.env.dr_action_delay_substeps = 4
        if self.env.imu_sat_prob == 0.0:
            self.env.imu_sat_prob = 0.75
        if self.env.tilt_hinge_weight == 0.0:
            self.env.tilt_hinge_weight = -20.0
        if self.env.joint_torque_weight == 0.0:
            self.env.joint_torque_weight = -0.02
        if self.env.joint_vel_hinge_weight == 0.0:
            self.env.joint_vel_hinge_weight = -0.05
        self.env.__post_init__()

        # Shared 170-D WorldModel (41-D SimContext + prev_action).
        self.world_model.omni_walk = True
        self.world_model.__post_init__()

        self.policy.free_walk = True
        self.policy.history = self.env.obs_history
        self.policy.__post_init__()

        self.critic.free_walk = True
        self.critic.__post_init__()

        self.policy_trainer.free_walk = True
        self.policy_trainer.history = self.env.obs_history
        self.policy_trainer.stand_pelvis_z = self.env.stand_pelvis_z
        self.policy_trainer.push_dv_xy_max = self.env.free_push_dv_xy
        self.policy_trainer.push_dw_max = self.env.free_push_dw
        if self.policy_trainer.batch_size == 4096:
            self.policy_trainer.batch_size = 2048
        self.policy_trainer.__post_init__()

        if self.schedule.total_iterations == 320_000:
            self.schedule.total_iterations = 60_000

    def sync_footstep_push_cfg(self, argv: Sequence[str] | None = None) -> None:
        """Synchronize env & imagination push velocity/angular caps with ``footstep_curriculum.enable_push``."""
        cli_argv: tuple[str, ...] = tuple(str(x) for x in argv) if argv is not None else (getattr(self, "_cli_argv", None) or ())
        push_on = bool(self.footstep_curriculum.enable_push)
        if not cli_has_flag("env", "free_push_enabled", cli_argv):
            self.env.free_push_enabled = push_on
        dv_cap = max(0.0, float(self.env.footstep_push_dv_xy))
        if push_on:
            dv_eff = min(max(0.0, float(self.env.free_push_dv_xy)), dv_cap)
            self.env.free_push_dv_xy = dv_eff
        else:
            dv_eff = 0.0
        if push_on and dv_eff > 0.0:
            dw_eff = tuple(
                min(max(0.0, float(x)), max(0.0, float(c)))
                for x, c in zip(self.env.free_push_dw, self.env.footstep_push_dw_max)
            )
        else:
            dw_eff = (0.0, 0.0, 0.0)
        if not cli_has_flag("policy-trainer", "push_dv_xy_max", cli_argv):
            self.policy_trainer.push_dv_xy_max = float(dv_eff)
        if not cli_has_flag("policy-trainer", "push_dw_max", cli_argv):
            self.policy_trainer.push_dw_max = dw_eff

    def apply_footstep_walk_preset(self, argv: Sequence[str] | None = None) -> None:
        if (
            self.omni_walk
            or self.env.omni_walk
            or self.policy.omni_walk
            or self.critic.omni_walk
            or self.policy_trainer.omni_walk
            or self.free_walk
            or self.env.free_walk
            or self.policy.free_walk
            or self.critic.free_walk
            or self.policy_trainer.free_walk
        ):
            raise ValueError("footstep_walk, free_walk, and omni_walk are mutually exclusive")
        if argv is not None:
            cli_argv: tuple[str, ...] = tuple(str(x) for x in argv)
            self._cli_argv = cli_argv
        else:
            stored = getattr(self, "_cli_argv", None)
            cli_argv = () if stored is None else stored

        def _has(prefix: str, field_name: str) -> bool:
            return cli_has_flag(prefix, field_name, cli_argv)

        already_applied = bool(getattr(self, "_footstep_preset_applied", False))
        self.footstep_walk = True
        self.env.footstep_walk = True
        saved_obs_hist = self.env.obs_history
        if not already_applied:
            if not _has("env", "obs_history") and self.env.obs_history == 10:
                self.env.obs_history = 15
            if not _has("env", "rough_flat"):
                self.env.rough_flat = True
            if not self.env.lock_waist:
                if not _has("env", "waist_coupling"):
                    self.env.waist_coupling = True
                if not _has("env", "waist_roll_range") and self.env.waist_roll_range is None:
                    self.env.waist_roll_range = 0.72
                if not _has("env", "dr_waist_roll_damping") and self.env.dr_waist_roll_damping is None:
                    self.env.dr_waist_roll_damping = (0.0, 3.6)
                if not _has("env", "dr_waist_roll_friction") and self.env.dr_waist_roll_friction is None:
                    self.env.dr_waist_roll_friction = (0.0, 2.0)
            if not _has("env", "dr_kp_range") and self.env.dr_kp_range is None:
                self.env.dr_kp_range = (0.85, 1.15)
            if not _has("env", "dr_torso_mass_add") and self.env.dr_torso_mass_add is None:
                self.env.dr_torso_mass_add = (0.0, 1.8)
            if not _has("env", "dr_action_delay_substeps") and self.env.dr_action_delay_substeps == 0:
                self.env.dr_action_delay_substeps = 4
            if not _has("env", "imu_sat_prob") and self.env.imu_sat_prob == 0.0:
                self.env.imu_sat_prob = 0.75
            if not _has("env", "tilt_hinge_weight") and self.env.tilt_hinge_weight == 0.0:
                self.env.tilt_hinge_weight = -20.0
            if not _has("env", "joint_torque_weight") and self.env.joint_torque_weight == 0.0:
                self.env.joint_torque_weight = -0.02
            if not _has("env", "joint_vel_hinge_weight") and self.env.joint_vel_hinge_weight == 0.0:
                self.env.joint_vel_hinge_weight = -0.05
            # Align CLI default with train_footstep_walk.sh v3 (AMP OFF unless explicitly enabled).
            if not _has("amp", "amp_library") and self.amp.amp_library == _DEFAULT_AMP_LIBRARY:
                self.amp.amp_library = None
        # External push adaptation toggle (defaults to OFF for footstep_walk).
        self.sync_footstep_push_cfg(cli_argv)
        self.env.__post_init__()
        if _has("env", "obs_history") or already_applied:
            self.env.obs_history = saved_obs_hist

        # Shared task-agnostic 170-D WorldModel (41-D SimContext + prev_action) + Wave 1/2 stabilizers.
        self.world_model.omni_walk = True
        if not already_applied:
            if (
                hasattr(self.world_model, "tilt_threshold")
                and not _has("world-model", "tilt_threshold")
                and self.world_model.tilt_threshold == 0.8
            ):
                self.world_model.tilt_threshold = 0.36
            if hasattr(self.world_model.state_spec, "soft_clamp_vel") and not _has(
                "world-model.state-spec", "soft_clamp_vel"
            ):
                self.world_model.state_spec.soft_clamp_vel = True
            if (
                hasattr(self.world_model, "fk_foot_loss_weight")
                and not _has("world-model", "fk_foot_loss_weight")
                and self.world_model.fk_foot_loss_weight == 0.0
            ):
                self.world_model.fk_foot_loss_weight = 2.0
            if hasattr(self.world_model, "use_contact_head") and not _has("world-model", "use_contact_head"):
                self.world_model.use_contact_head = True
            if (
                hasattr(self.world_model, "contact_loss_weight")
                and not _has("world-model", "contact_loss_weight")
                and self.world_model.contact_loss_weight == 0.0
                and getattr(self.world_model, "use_contact_head", False)
            ):
                self.world_model.contact_loss_weight = 0.5
        self.world_model.__post_init__()
        if not already_applied:
            if not _has("wm-trainer", "window") and self.wm_trainer.window == 8:
                self.wm_trainer.window = 12
            if not _has("wm-trainer", "weight_decay") and self.wm_trainer.weight_decay == 0.0:
                self.wm_trainer.weight_decay = 1e-4

        self.policy.footstep_walk = True
        saved_pol_hist = self.policy.history if _has("policy", "history") else self.env.obs_history
        self.policy.history = saved_pol_hist
        self.policy.__post_init__()
        if _has("policy", "history") or _has("env", "obs_history") or already_applied:
            self.policy.history = saved_pol_hist

        self.critic.footstep_walk = True
        saved_critic_hidden = self.critic.hidden
        saved_critic_err = self.critic.err_dim
        saved_critic_xi = self.critic.xi_dim
        self.critic.__post_init__()
        if _has("critic", "hidden"):
            self.critic.hidden = saved_critic_hidden
        if _has("critic", "err_dim"):
            self.critic.err_dim = saved_critic_err
        if _has("critic", "xi_dim"):
            self.critic.xi_dim = saved_critic_xi

        self.policy_trainer.footstep_walk = True
        saved_pt_hist = self.policy_trainer.history if _has("policy-trainer", "history") else self.env.obs_history
        self.policy_trainer.history = saved_pt_hist
        self.policy_trainer.stand_pelvis_z = self.env.stand_pelvis_z
        saved_horizon = self.policy_trainer.horizon
        if not already_applied:
            if not _has("policy-trainer", "horizon") and self.policy_trainer.horizon == 32:
                self.policy_trainer.horizon = 36
            if not _has("policy-trainer", "batch_size") and self.policy_trainer.batch_size == 4096:
                self.policy_trainer.batch_size = 2048
            if not _has("policy-trainer", "critic_loss_type") and self.policy_trainer.critic_loss_type == "mse":
                self.policy_trainer.critic_loss_type = "smooth_l1"
            if not _has("policy-trainer", "weight_decay") and self.policy_trainer.weight_decay == 0.0:
                self.policy_trainer.weight_decay = 5e-4
            if not _has("policy-trainer", "imag_reward_min") and self.policy_trainer.imag_reward_min is None:
                self.policy_trainer.imag_reward_min = -0.25
            saved_horizon = self.policy_trainer.horizon
        self.policy_trainer.__post_init__()
        if _has("policy-trainer", "horizon") or already_applied:
            self.policy_trainer.horizon = saved_horizon
        if _has("policy-trainer", "history") or _has("env", "obs_history") or already_applied:
            self.policy_trainer.history = saved_pt_hist

        if not already_applied:
            if not _has("schedule", "lr_decay_fraction") and self.schedule.lr_decay_fraction == 250_000 / 320_000:
                self.schedule.lr_decay_fraction = 0.95
            if not _has("schedule", "lr_final_ratio") and self.schedule.lr_final_ratio == 0.03:
                self.schedule.lr_final_ratio = 0.10
            if not _has("schedule", "wm_lr_final_ratio") and self.schedule.wm_lr_final_ratio is None:
                self.schedule.wm_lr_final_ratio = 0.15
            if not _has("schedule", "lr_warmup_updates") and self.schedule.lr_warmup_updates == 0:
                self.schedule.lr_warmup_updates = 300
            if not _has("schedule", "critic_warmup_updates") and self.schedule.critic_warmup_updates == 0:
                self.schedule.critic_warmup_updates = 30
            if not _has("schedule", "wm_backbone_warmup_iters") and self.schedule.wm_backbone_warmup_iters == 0:
                self.schedule.wm_backbone_warmup_iters = 750
            if not _has("schedule", "wm_backbone_warmup_scale") and self.schedule.wm_backbone_warmup_scale == 1.0:
                self.schedule.wm_backbone_warmup_scale = 0.25
            if not _has("schedule", "action_noise_final") and self.schedule.action_noise_final is None:
                self.schedule.action_noise_final = 0.03
            if not _has("schedule", "total_iterations") and self.schedule.total_iterations == 320_000:
                self.schedule.total_iterations = 60_000
        self._footstep_preset_applied = True

    def __post_init__(self) -> None:
        want_omni = (
            self.omni_walk
            or self.env.omni_walk
            or self.policy.omni_walk
            or self.critic.omni_walk
            or self.policy_trainer.omni_walk
        )
        want_free = (
            self.free_walk
            or self.env.free_walk
            or self.policy.free_walk
            or self.critic.free_walk
            or self.policy_trainer.free_walk
        )
        want_footstep = (
            self.footstep_walk
            or self.env.footstep_walk
            or self.policy.footstep_walk
            or self.critic.footstep_walk
            or self.policy_trainer.footstep_walk
        )
        if int(bool(want_omni)) + int(bool(want_free)) + int(bool(want_footstep)) > 1:
            raise ValueError("TrainConfig allows at most one of omni_walk, free_walk, footstep_walk")
        if self.warmstart_free_ckpt is not None and self.warmstart_wm_ckpt is not None:
            raise ValueError(
                "TrainConfig cannot set both warmstart_free_ckpt and warmstart_wm_ckpt; "
                "choose Tier B (--warmstart-free-ckpt) or Tier A (--warmstart-wm-ckpt)"
            )
        if self.warmstart_free_ckpt is not None and not want_footstep:
            raise ValueError("--warmstart-free-ckpt requires footstep_walk=True (--footstep-walk)")
        if self.gen2_mixed_cmd.enabled:
            if not want_footstep:
                raise ValueError("--gen2-mixed-cmd.enabled requires footstep_walk=True (--footstep-walk)")
            if not self.gen2_mixed_cmd.sampler_ckpt:
                raise ValueError("--gen2-mixed-cmd.enabled requires --gen2-mixed-cmd.sampler-ckpt")
        if want_footstep:
            self.apply_footstep_walk_preset(argv=_detect_tyro_cli_argv())
        elif want_free:
            self.apply_free_walk_preset()
        elif want_omni:
            self.apply_omni_walk_preset()
